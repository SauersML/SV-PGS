"""The growth of 888 wild yeast strains as cohorts of the contest, with and without their structural variants.

    python -m benchmarks.yeast_strains build DATA COHORTS
    python -m benchmarks.yeast_strains ridge COHORTS FITS
    python -m benchmarks.contest fit --cohort COHORTS/fifth_* --methods svpgs --traits '*' --commit COMMIT --limit SECONDS --out FITS
    python -m benchmarks.yeast_strains read COHORTS FITS

The structural variants, the genes' copy numbers and the growth are those of Loegler et al., Nature 2025 (doi
10.1038/s41586-025-09637-0), the SNPs and short indels those of Peter et al., Nature 2018 (doi 10.1038/s41586-018-0030-5),
who sequenced the same strains. All are fetched into DATA, 6.2 GB. ``fifth_0`` to ``fifth_4`` each hold out a fifth of the
strains, near copies of each other always together, and beside each lies the same cohort without structural variants.
``read`` turns the fits into ``fits.tsv`` and ``errors.tsv`` of ``results/yeast_strains``, by the rules of its page, and
``benchmarks.summarize`` makes ``summary.tsv`` and ``traits.tsv`` from them.
"""
from __future__ import annotations

import argparse
import gzip
import io
import re
import tarfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import norm, rankdata

from benchmarks import contest, judge, yeast_crosses
from benchmarks.contest import records_of, write_cohort
from benchmarks.fetch import File, fetched
from benchmarks.prior_study.cohort import annotate
from benchmarks.prior_study.traits import study_table
from sv_pgs.dosage_store import CODES_PER_DOSAGE

ARMS = {"without": ".no_svs", "with": ""}
DRAWS, SWAPS = 2000, 4000
FALSE_DISCOVERY_RATE = 0.10
NOTABLE = 0.01
DEPOSIT, GENOMES = "https://zenodo.org/records/15698884/files", "http://1002genomes.u-strasbg.fr/files"
SOURCES = {
    "small": File(f"{GENOMES}/1011Matrix.gvcf.gz", "2025-03-31", 5_831_975_825, "037773254154e74c36f9cd19d4fee0e413cd371f699b80b234cca59690f3a37e"),
    "distances": File(f"{GENOMES}/1011DistanceMatrixBasedOnSNPs.tab.gz", "2025-03-31", 5_092_773, "140da4e5193584c01e60c554a2ba5075a542d925be540afe7c7a92b7377af928"),
    "structural": File(f"{DEPOSIT}/SVcalls.tar.gz", "2025-06-19", 30_773_357, "799b2259f22b7273114d7417949528d8e87c426a75ed5704deb209349c778488"),
    "traits": File(f"{DEPOSIT}/Phenotypes_8391Traits.tar.gz", "2025-06-19", 79_610_736, "c11089ce87dec5262f149be56df3bad2a2c075efab514607a46fd9d8bbd0077d"),
    "genes": File(f"{DEPOSIT}/GeneBasedPangenome.tar.gz", "2025-06-19", 203_407_270, "29eb47f5869ec39e02235c482e7c626627c00e53429c3b76b2cfd04c10996877"),
}
DEPTH, QUALITY, MISSING = 10, 20, 0.01  # the authors' filter of the SNPs and short indels
FREQUENCY, COMMON = 0.01, 0.05
CENTIMORGANS = 5_981 / 12_071_326  # a base's share of the genetic map, taken as even: the crosses' map over the reference's length
RELATED = 0.1  # percent of the bases that differ between two strains that must not be split
FIFTHS, COMPONENTS, SEED = 5, 10, 1086
KINDS = {"CONTR": "DEL", "TRA": "BND"}  # a contraction of a repeat is a deletion
UNPLACED = 17
MEASURED = 0.9  # the share of the traits that a strain needs
METHODS = {"svpgs": "SV-PGS", "ridge": "ridge"}
BLOCKS = 12  # of strains in each fifth, groups whole: what is drawn again and swapped
RESULTS = Path(__file__).with_name("results") / "yeast_strains"
FIELDS = ("chromosome", "pos", "end", "ref_len", "alt_len", "len_change", "symbolic", "svtype")


def coded(dosage: np.ndarray, known: np.ndarray | None = None) -> np.ndarray | None:
    """A record's dosages as a cohort stores them, the mean where one is not known; nothing if it is too rare."""
    mean = dosage.mean() if known is None else dosage[known].mean()
    if min(mean, 2 - mean) < 2 * FREQUENCY:
        return None
    return np.rint(CODES_PER_DOSAGE * (dosage if known is None else np.where(known, dosage, mean))).astype(np.uint8)


def small_variants(path: Path, strains: list[str]) -> Iterator[tuple[tuple, np.ndarray]]:
    """The fields and codes of each SNP and short indel, one record for each alternative allele."""
    from cyvcf2 import VCF

    vcf = VCF(str(path), samples=strains, threads=2)
    order = [vcf.samples.index(strain) for strain in strains]
    for record in vcf:
        alleles = record.genotype.array()[:, :2]
        known = (alleles >= 0).all(axis=1) & (record.gt_depths >= DEPTH) & (record.gt_quals >= QUALITY)
        if 1 - known.mean() >= MISSING:
            continue
        for number, alternative in enumerate(record.ALT, 1):
            if alternative != "*" and (codes := coded((alleles == number).sum(axis=1), known)) is not None:
                change = len(alternative) - len(record.REF)
                yield (int(record.CHROM.removeprefix("chromosome")), record.POS, record.POS + len(record.REF) - 1, len(record.REF), len(alternative), change, False, ""), codes[order]


def structural_variants(path: Path, strains: list[str]) -> Iterator[tuple[tuple, np.ndarray]]:
    """The fields and codes of each structural variant. The length of a translocation's arm is none of the variant's."""
    with tarfile.open(path) as archive, gzip.open(archive.extractfile("SVcalls/SV.1087Samples.vcf.gz"), "rt") as handle:
        for line in handle:
            if line.startswith("##"):
                continue
            cells = line.rstrip("\n").split("\t")
            if line.startswith("#"):
                order = [cells.index(strain) for strain in strains]
                continue
            codes = coded(np.array([cells[column].count("1") for column in order]))
            if codes is None:
                continue
            fields, position = dict(field.partition("=")[::2] for field in cells[7].split(";")), int(cells[1])
            length = 1 if fields["SVTYPE"] == "TRA" else abs(int(fields["SVLEN"]))
            kind = KINDS.get(fields["SVTYPE"], fields["SVTYPE"])
            yield (int(cells[0].removeprefix("chromosome")), position, int(fields.get("END", position)), 1, length, -length if kind == "DEL" else length, True, kind), codes


def copy_numbers(path: Path, strains: list[str]) -> Iterator[tuple[tuple, np.ndarray]]:
    """The fields and codes of the genes' copy numbers: for each gene and each depth of reads, whether a strain has more.
    PLINK packs four strains into a byte, two bits each: 0 is twice the first allele, 3 twice the second, and allele 1 is
    the greater depth. Genes that the reference lacks are on ``UNPLACED``."""
    with tarfile.open(path) as archive:
        table, people, packed = (archive.extractfile(f"SVcalls/full1086.CNVs.MAC1.plink.{ending}").read() for ending in ("bim", "fam", "bed"))
    names = ["_".join(dict.fromkeys(line.split()[:2])) for line in people.decode().splitlines()]  # AGA_1a is in two columns
    order, rows = [names.index(strain) for strain in strains], table.decode().splitlines()
    for line, record in zip(rows, np.frombuffer(packed[3:], dtype=np.uint8).reshape(len(rows), -1), strict=True):
        number, _, _, position, first, _ = line.split()
        pairs = np.unpackbits(record, bitorder="little").reshape(-1, 2)[order, 0]
        if (codes := coded(2 * (pairs == (0 if first == "1" else 1)))) is not None:
            yield (int(number), int(position), int(position), 1, 1, 1, True, "CNV"), codes


def ploidies(path: Path) -> dict[str, int]:
    """Each strain's sets of chromosomes, from the table of its genes' copies."""
    with tarfile.open(path) as archive, gzip.open(archive.extractfile("GeneBasedPangenome/full3048Sace_MatrixCNV.tsv.gz"), "rt") as handle:
        return dict(pd.read_csv(handle, sep="\t", usecols=["Strain", "Ploidy"]).drop_duplicates().itertuples(index=False))


def growth(path: Path) -> pd.DataFrame:
    """The strains' growth, [strains, traits]."""
    with tarfile.open(path) as archive:
        files = {Path(entry.name).stem: archive.extractfile(entry).read().decode() for entry in archive.getmembers() if "/GrowthTraits/" in entry.name and entry.name.endswith(".phen")}
    return pd.DataFrame({name: pd.Series({strain: value for strain, value in (line.split("\t") for line in text.splitlines())}) for name, text in sorted(files.items())}).apply(pd.to_numeric, errors="coerce")


def related(path: Path, strains: list[str]) -> np.ndarray:
    """The number of each strain's group: strains joined by a chain of pairs that differ in less than ``RELATED``."""
    distances = pd.read_csv(path, sep="\t", index_col=0).loc[strains, strains].to_numpy(dtype=np.float64)
    distances = (distances + distances.T) / 2
    np.fill_diagonal(distances, 0.0)
    return fcluster(linkage(squareform(distances, checks=False), "single"), RELATED, "distance")


def fifths(group: np.ndarray) -> np.ndarray:
    """The fifth each strain is held out in: groups in random order, each to the fifth that is smallest so far."""
    held_out, sizes = np.empty(group.size, dtype=np.int64), np.zeros(FIFTHS, dtype=np.int64)
    for number in np.random.default_rng(SEED).permutation(np.unique(group)):
        members = group == number
        held_out[members] = sizes.argmin()
        sizes[sizes.argmin()] += members.sum()
    return held_out


def normal_scores(values: np.ndarray) -> np.ndarray:
    """The normal quantile of each value's rank; what is missing stays so."""
    return norm.ppf((rankdata(values, nan_policy="omit") - 0.5) / np.count_nonzero(~np.isnan(values)))


def components(codes: np.ndarray) -> np.ndarray:
    """The strains' scores on the first principal components of the common SNPs and indels, at variance one."""
    kernel = np.zeros((codes.shape[1], codes.shape[1]))
    for start in range(0, codes.shape[0], 4096):
        dosages = codes[start : start + 4096].astype(np.float64)
        dosages = dosages[np.minimum(dosages.mean(axis=1), 2 * CODES_PER_DOSAGE - dosages.mean(axis=1)) >= 2 * CODES_PER_DOSAGE * COMMON]
        dosages -= dosages.mean(axis=1, keepdims=True)
        dosages /= dosages.std(axis=1, keepdims=True)
        kernel += dosages.T @ dosages
    return np.linalg.eigh(kernel)[1][:, -COMPONENTS:] * np.sqrt(codes.shape[1])


def build(data: Path, out: Path) -> None:
    data.mkdir(parents=True, exist_ok=True)
    paths = {name: fetched(file, data) for name, file in SOURCES.items()}
    annotation = {name: fetched(yeast_crosses.SOURCES[name], data) for name in ("repeats", "genes")}
    grown, ploidy = growth(paths["traits"]), ploidies(paths["genes"])
    with gzip.open(paths["distances"], "rt") as handle:
        sequenced = set(handle.readline().split()[1:])
    strains = sorted(set(grown.index[grown.notna().mean(axis=1) >= MEASURED]) & sequenced & set(ploidy))
    grown = grown.loc[strains]
    print(f"{len(strains)} strains; of the {grown.shape[1]} traits' values {grown.isna().to_numpy().mean():.2%} are missing, at most {grown.isna().mean().max():.1%} of a trait", flush=True)

    small = [*small_variants(paths["small"], strains)]
    large = [*structural_variants(paths["structural"], strains), *copy_numbers(paths["structural"], strains)]
    fields = pd.DataFrame([values for values, _ in small + large], columns=FIELDS)
    order = np.lexsort([fields["pos"], fields["chromosome"]])
    fields, codes = fields.iloc[order], np.array([codes for _, codes in small + large])[order]
    principal = components(np.array([codes for _, codes in small]))
    del small, large
    parts = []
    for number, part in fields.groupby("chromosome"):
        part = {name: part[name].to_numpy() for name in FIELDS} | {"cm": part["pos"].to_numpy() * CENTIMORGANS}
        ones = np.ones(part["pos"].size, dtype=np.int8)
        parts.append(part | {"cls": 3 * ones, "in_gene": ones == 1, "in_exon": ones == 1, "log_tss_distance": 0.0 * ones} if number == UNPLACED
                     else annotate(part, annotation["repeats"], annotation["genes"], f"chr{yeast_crosses.CHROMOSOMES[number - 1]}"))
    variants = {name: np.concatenate([part[name] for part in parts]) for name in parts[0] if name != "symbolic"}
    records = records_of(variants, study_table(variants, codes.mean(axis=1) / (2 * CODES_PER_DOSAGE)), variants["chromosome"], np.ones(codes.shape[0]), ("in_exon", "in_gene", "log_tss_distance"))

    group, own = related(paths["distances"], strains), np.array([ploidy[strain] for strain in strains])
    levels = np.unique(own)[1:]
    covariates = np.column_stack([own[:, None] == levels, principal]).astype(np.float64)
    names = [*(f"ploidy_{level}" for level in levels), *(f"component_{number}" for number in range(COMPONENTS))]
    held_out = fifths(group)
    print(f"{np.unique(group).size} groups of strains, the largest of {np.bincount(group).max()}; held out {np.bincount(held_out).tolist()}", flush=True)
    for fifth in range(FIFTHS):
        arranged = np.argsort(held_out == fifth, kind="stable")
        folder = out / f"fifth_{fifth}"
        # A value that is missing counts as an average one in the training, and ``read`` leaves it out.
        write_cohort(folder, lambda part, arranged=arranged: codes[part][:, arranged], np.arange(codes.shape[0]), records, variants["cls"], covariates[arranged], names,
                     int((held_out != fifth).sum()), {name: np.nan_to_num(normal_scores(grown[name].to_numpy()))[arranged] for name in grown}, ("", ".no_svs"))
        np.save(folder / "group.npy", group[arranged])
        np.savez(folder / "known.npz", **{name: grown[name].notna().to_numpy()[arranged] for name in grown})


def medium(trait: str) -> str:
    """What was added to or changed in a growth medium, by its first letters or its number: the same at every hour and dose."""
    return re.match(r"(?:SC|YPD|YNB|YP)(\d+|[a-z]{2,3})", trait, re.IGNORECASE)[1].lower()


def in_blocks(group: np.ndarray, blocks: int) -> np.ndarray:
    """The block of each strain: whole groups, the largest first, each to the block that is smallest so far."""
    numbers, label, counts = np.unique(group, return_inverse=True, return_counts=True)
    block, sizes = np.empty(numbers.size, dtype=np.int64), np.zeros(blocks, dtype=np.int64)
    for number in np.argsort(-counts, kind="stable"):
        block[number] = sizes.argmin()
        sizes[block[number]] += counts[number]
    return block[label]


def discoveries(p: np.ndarray) -> np.ndarray:
    """Which tests pass Benjamini and Hochberg's false discovery rate."""
    order = np.argsort(p)
    passed = np.flatnonzero(p[order] <= FALSE_DISCOVERY_RATE * np.arange(1, p.size + 1) / p.size)
    found = np.zeros(p.size, dtype=bool)
    found[order[: passed.max() + 1 if passed.size else 0]] = True
    return found


def judged(base: np.ndarray, drop: np.ndarray, group: np.ndarray) -> dict[str, np.ndarray]:
    """The gains of the traits and what is said of them, from the squared errors under the covariates alone and their drop once the SVs are there, both
    [blocks of strains, traits]. The first of the means is the estimate; the others come from blocks and from traits' groups drawn again, each with replacement."""
    rng, (blocks, count), groups = np.random.default_rng(0), base.shape, np.unique(group, return_inverse=True)[1]
    gain = drop.sum(axis=0) / base.sum(axis=0)
    drawn = rng.multinomial(blocks, np.full(blocks, 1 / blocks), DRAWS).astype(np.float64)
    gains, number = np.vstack([gain, (drawn @ drop) / (drawn @ base)]), groups.max() + 1
    weights = np.vstack([np.ones(count), rng.multinomial(number, np.full(number, 1 / number), DRAWS)[:, groups]])
    swapped = rng.choice([-1.0, 1.0], (SWAPS, blocks)) @ drop / base.sum(axis=0)
    return {"gain": gain, "p": (1 + np.sum(np.abs(swapped) >= np.abs(gain) - 1e-15, axis=0)) / (1 + SWAPS), "means": np.average(gains, weights=weights, axis=1),
            "chance_above": np.mean(swapped > NOTABLE, axis=1), "chance_below": np.mean(swapped < -NOTABLE, axis=1)}


def read(cohorts: Path, fits: Path, out: Path) -> None:
    """A row for each fit; and for each trait and method the squared errors in the held-out strains, by block of strains: of
    the covariates alone, and how much smaller the score's are with structural variants than without."""
    folders = [cohorts / f"fifth_{fifth}" for fifth in range(FIFTHS)]
    rows, errors = [], {}
    for fifth, folder in enumerate(folders):
        with np.load(folder / "people.npz") as people, np.load(folder / "traits.npz") as traits:
            held_out = ~people["training"]
            covariates, outcomes = people["covariates"][held_out], {name: traits[name][held_out] for name in traits.files}
        measured = np.load(folder / "known.npz")
        block = fifth * BLOCKS + in_blocks(np.load(folder / "group.npy")[held_out], BLOCKS)
        for trait, outcome in outcomes.items():
            text = contest.rows([folder.with_name(folder.name + ending) for ending in ARMS.values()], fits, list(METHODS), [trait])
            found = pd.read_csv(io.StringIO(text), sep="\t", dtype=str, keep_default_na=False)
            rows.append(found.assign(scenario=trait, seed=str(fifth), r2=found["trait_r2_of_all"]).drop(columns=["trait_r2_of_all", "auc", "cases", "log_loss"]))
            known = measured[trait][held_out]
            left = judge.beyond(covariates[known], outcome[known])
            for method in METHODS:
                scores = [fits / f"{folder.name}{ending}" / trait / f"{method}.npz" for ending in ARMS.values()]
                if all(path.exists() for path in scores):
                    without, with_them = ((left - judge.score_beyond(covariates[known], np.load(path)["genetic_mean"][known])) ** 2 for path in scores)
                    for quantity, values in {"covariates": left**2, "without": without, "gain": without - with_them}.items():
                        errors.setdefault((method, trait, quantity), np.full(FIFTHS * BLOCKS, np.nan))[fifth * BLOCKS : (fifth + 1) * BLOCKS] = np.bincount(block[known], values, minlength=(fifth + 1) * BLOCKS)[fifth * BLOCKS :]
    pd.concat(rows).to_csv(out / "fits.tsv", sep="\t", index=False)
    pd.DataFrame(errors, index=[f"block_{number}" for number in range(FIFTHS * BLOCKS)]).T.rename_axis(["method", "trait", "quantity"]).to_csv(out / "errors.tsv", sep="\t", float_format="%.3g")


def tables(folder: Path) -> dict[str, str]:
    """``summary.tsv``, what was found beside what was expected, and ``traits.tsv``, a row for each trait and method. A
    trait counts for a method if all its fits ended."""
    if not (folder / "errors.tsv").exists():
        return {}
    errors = pd.read_csv(folder / "errors.tsv", sep="\t", index_col=["method", "trait", "quantity"])
    predicted = pd.read_csv(folder / "predicted.tsv", sep="\t").rename(columns={"expected": "predicted", "low": "predicted_low", "high": "predicted_high"})
    lines, by_trait = [], []
    for method, called in METHODS.items():
        if method not in errors.index.get_level_values("method"):
            continue
        base, without, drop = (errors.loc[method].xs(quantity, level="quantity").dropna() for quantity in ("covariates", "without", "gain"))
        said = judged(base.to_numpy().T, drop.to_numpy().T, np.array([medium(trait) for trait in base.index]))
        gain, sure = said["gain"], discoveries(said["p"])
        explained = 1 - without.to_numpy().sum(axis=1) / base.to_numpy().sum(axis=1)
        by_trait.append(pd.DataFrame({"trait": base.index, "method": method, "explained_without": explained, "explained_with": explained + gain, "gain": gain, "p": said["p"], "sure": np.where(sure, "yes", "no")}))

        def say(quantity: str, value: float, draws: np.ndarray | None = None, kind: str = "") -> None:
            low, high = np.percentile(draws, [2.5, 97.5]) if draws is not None else (np.nan, np.nan)
            lines.append({"quantity": f"{called}: {quantity}", "value": value, "low": low, "high": high, "range": kind})

        chance = "95% of what chance gives, the two fits swapped within blocks of strains"
        say("traits with all fits", len(gain))
        say("variance explained without SVs, mean over traits", explained.mean())
        say("gain from SVs, mean over traits", gain.mean(), said["means"][1:], "95% interval, strains and media drawn again")
        say("gain from SVs, median over traits", np.median(gain))
        say("share of the traits with a sure gain", np.mean(sure & (gain > 0)))
        say("share of the traits with a sure loss", np.mean(sure & (gain < 0)))
        say(f"share of the traits that gain more than {NOTABLE}", np.mean(gain > NOTABLE), said["chance_above"], chance)
        say(f"share of the traits that lose more than {NOTABLE}", np.mean(gain < -NOTABLE), said["chance_below"], chance)
        say("share of the traits with a gain above 0", np.mean(gain > 0))
    summary = pd.DataFrame(lines).merge(predicted, on="quantity", how="outer", sort=False)
    return {name: table.to_csv(sep="\t", index=False, float_format="%.4g") for name, table in (("summary.tsv", summary), ("traits.tsv", pd.concat(by_trait).sort_values(["method", "p", "trait"])))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    for name, first, second in (("build", "data", "cohorts"), ("ridge", "cohorts", "fits"), ("read", "cohorts", "fits")):
        step = steps.add_parser(name)
        step.add_argument(first, type=Path)
        step.add_argument(second, type=Path)
    step.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.step == "build":
        build(args.data, args.cohorts)
    elif args.step == "ridge":
        for number, folder in enumerate(sorted(path.parent for path in args.cohorts.glob("fifth_*/people.npz"))):
            alike = np.zeros(np.count_nonzero(~np.load(folder / "people.npz")["training"]))
            print(pd.DataFrame(yeast_crosses.ridge(folder, args.fits, alike)).to_csv(sep="\t", index=False, header=number == 0, float_format="%.4f"), end="", flush=True)
    else:
        read(args.cohorts, args.fits, args.out)


if __name__ == "__main__":
    main()
