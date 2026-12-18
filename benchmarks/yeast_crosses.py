"""The growth of 13,950 offspring of 16 yeast crosses as cohorts of the contest: real genotypes and real traits, and not of people.

    python -m benchmarks.yeast_crosses build DATA COHORTS
    python -m benchmarks.yeast_crosses ridge COHORTS FITS
    python -m benchmarks.contest fit --cohort COHORTS/* --methods svpgs --traits '*' --commit COMMIT --limit SECONDS --out FITS
    python -m benchmarks.yeast_crosses read COHORTS FITS DATA

The data are those of Bloom et al., eLife 2019;8:e49212. ``build`` fetches them into DATA. The offspring are haploid, so a
record is there or not, 0 or 2 copies. The 16 crosses form a ring in which each of 16 parents has offspring with its two
neighbours. ``strains`` holds out a fifth of each cross, for every trait the same one. ``crosses_0`` to ``crosses_3`` each
hold out every fourth cross of the ring, whole, so that both parents of a held-out cross have other offspring in the
training; the traits take the four in turn. An outcome is counted from its cross's mean, and the crosses are covariates,
so what is predicted are the differences within a cross. ``simulated`` is a trait of our own on the same genotypes, half of
it from ``CAUSAL`` records drawn at random: there the true genetic value is known.

``ridge`` fits the contest's ridge regression to all traits of a cohort at once and prints, from the genotypes and the
training outcomes alone, the r2 that it should reach in the held-out offspring if its own model were true. ``read`` turns
the fits into ``fits.tsv`` and ``crosses.tsv`` of ``results/yeast_crosses``, beside what the authors' own model explains, and
``benchmarks.summarize`` makes the rest from them. ``read`` needs xlrd.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import platform
import re
import resource
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

from benchmarks import compare_commits, contest, methods
from benchmarks.contest import records_of, write_cohort
from benchmarks.machine import processor
from benchmarks.fetch import File, fetched
from benchmarks.prior_study.cohort import annotate
from benchmarks.prior_study.traits import study_table
from sv_pgs.dosage_store import CODES_PER_DOSAGE

UCSC = "http://hgdownload.soe.ucsc.edu/goldenPath/sacCer3/database"
SOURCES = {
    "authors": File("https://cdn.elifesciences.org/articles/49212/elife-49212-fig2-data1-v2.xls", "2019-11-08", 817_664, "ed791c009bf960dc6db6dea085fb28bdf5f4a2c6e4edad5e319b4f2c724eaa09"),
    "crosses": File("https://www.dropbox.com/sh/jqm7a11zz9laytd/AABaE0EfQxLH6ounPhJ7yYWya?dl=1", "2020-02-27", 841_495_961, "78ded0dbef051878f322b26c9fa6bc8f1768a5fdaf7ef83362260d8dde7c0a5d"),
    "genes": File(f"{UCSC}/sgdGene.txt.gz", "2011-10-06", 133_860, "52f8b74d483367dd835e3128e64631e8840f3eecfbe07504967953515d5e9f5f"),
    "repeats": File(f"{UCSC}/simpleRepeat.txt.gz", "2011-10-06", 55_104, "5c9b33ad87ea5da76f07b154a57a27277850e7cf37f501a6c599be26fccd3b80"),
}
RING = {
    "375": ("M22", "BYa"), "A": ("BYa", "RMx"), "376": ("RMx", "YPS163a"), "B": ("YPS163a", "YJM145x"), "377": ("YJM145x", "CLIB413a"), "393": ("CLIB413a", "YJM978x"),
    "381": ("YJM978x", "YJM454a"), "3008": ("YJM454a", "YPS1009x"), "2999": ("YPS1009x", "I14a"), "3000": ("I14a", "Y10x"), "3001": ("Y10x", "PW5a"), "3049": ("PW5a", "273614xa"),
    "3003": ("273614xa", "YJM981x"), "3004": ("YJM981x", "CBS2888a"), "3043": ("CBS2888a", "CLIB219x"), "3028": ("CLIB219x", "M22"),
}
"""The crosses and their parents, each beside the two that share a parent with it."""
CHROMOSOMES = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI")
REPEATED = ("YPD;;2", "YPD;;3")  # the control medium's second and third plates: the paper counts 38 traits
GROUPS, FIFTH, CAUSAL, SEED = 4, 0.2, 120, 2019
EXPLAINED = 1e-6
"""A record whose variance beyond the covariates is below this, in squared dosages, is told by them alone; what is left is rounding."""
MAP_SPACING = 10_000  # bases, about 4 cM: two crossovers in between are rare
SIMULATED = "simulated"
RESULTS = Path(__file__).with_name("results") / "yeast_crosses"


def member(archive: zipfile.ZipFile, name: str) -> gzip.GzipFile:
    """A gzipped file of the archive, whatever folder it is in."""
    return gzip.GzipFile(fileobj=archive.open(next(path for path in archive.namelist() if path.rpartition("/")[2] == name)))


def alleles_of(line: bytes) -> tuple[str, np.ndarray]:
    """An offspring's name and its alleles: 0 the reference, 1 and more the alternatives in their order, and -1 where the
    parents of its cross don't differ. The file has twice the allele less 1, and 0 where they don't."""
    text = np.frombuffer(line.rstrip(b"\n") + b"\t", dtype=np.uint8).astype(np.int16)
    tabs = np.flatnonzero(text == ord("\t"))
    before = text[tabs[1:] - 2]
    value = text[tabs[1:] - 1] - ord("0") + np.where((before >= ord("0")) & (before <= ord("9")), 10 * (before - ord("0")), 0)
    return line[: tabs[0]].decode(), np.where(before == ord("-"), 0, np.where(value == 0, -1, (value + 1) // 2)).astype(np.int8)


def structural(kind: str, info: str) -> tuple[int, int, str]:
    """The reference bases that a called deletion or duplication spans, the change in length, and what it is. A few bases
    deleted or doubled around new sequence are what an insertion leaves, most often that of a transposon."""
    fields = dict(field.partition("=")[::2] for field in info.split(";"))
    span, new = int(fields["SVLEN"]), int(fields["UNACCOUTED_SEQUENCE"])  # as the file spells it
    change = new - span if kind == "DEL" else new + span
    return span, change, "DEL" if change < 0 else "DUP" if kind == "DUP" and span > new else "INS"


def parents_sites(path: Path) -> dict[str, dict[str, tuple[np.ndarray, tuple[int, int, str] | None]]]:
    """By chromosome and the name that the offspring's files give a site: the allele that both parents of each cross have
    where they don't differ, which is that of either whose genotype is known, and the reference if neither is; and what
    ``structural`` says of a called structural variant."""
    sites: dict[str, dict[str, tuple[np.ndarray, tuple[int, int, str] | None]]] = {}
    with zipfile.ZipFile(path) as archive, member(archive, "parents_w_svar_sorted.vcf.gz") as handle:
        for line in handle:
            if line.startswith(b"##"):
                continue
            cells = line.decode().rstrip("\n").split("\t")
            if line.startswith(b"#"):
                left, right = (np.array([cells[9:].index(pair[side]) for pair in RING.values()]) for side in (0, 1))
                continue
            known = np.array([-1 if (allele := cell.partition(":")[0]) == "." else int(allele) for cell in cells[9:]], dtype=np.int8)
            called = cells[3] == "."
            sites.setdefault(cells[0], {})["_".join([cells[0], cells[1], "NA" if called else cells[3], cells[4]])] = (
                np.maximum(np.where(known[left] >= 0, known[left], known[right]), 0), structural(cells[4], cells[7]) if called else None)
    return sites


def genetic_map(position: np.ndarray, alleles: np.ndarray, cross: np.ndarray) -> np.ndarray:
    """The centimorgans of a chromosome's sites, 100 for each change from one parent's stretch to the other's per
    offspring, averaged over the crosses. ``alleles`` [sites, offspring] is -1 where a cross's parents don't differ. A site
    read wrongly in one offspring looks like two changes, so only sites ``MAP_SPACING`` apart are compared: with all of
    them the map had 14,083 cM, with these it has 5,981."""
    total = np.zeros(position.size)
    for number in range(len(RING)):
        own = alleles[:, cross == number]
        differ = np.flatnonzero(own[:, 0] >= 0)
        differ = differ[np.unique(np.append(np.searchsorted(position[differ], np.arange(0, position[differ[-1]], MAP_SPACING)), differ.size - 1))]
        first = own[differ] == own[differ, :1]
        changed = (first[1:] != first[:-1]).mean(axis=1)
        total += np.interp(position, position[differ], 100 * np.append(0.0, np.cumsum(np.minimum(changed, 1 - changed))))
    return total / len(RING)


def chromosome(task: tuple[Path, str, dict[str, tuple], list[str], np.ndarray, Path]) -> dict[str, np.ndarray]:
    """A chromosome's records, one for each alternative allele, and their codes [records, offspring] as a file in ``work``."""
    path, name, sites, offspring, cross, work = task
    with zipfile.ZipFile(path) as archive, member(archive, f"joint_biallelic_coding_{name}.tsv.gz") as handle:
        names = handle.readline().decode().rstrip("\n").split("\t")[1:]
        found, rows = zip(*(alleles_of(line) for line in handle))
    if list(found) != offspring:
        raise SystemExit(f"the offspring of {name} are not those of the traits")
    if missing := set(names) - set(sites):
        raise SystemExit(f"{len(missing)} sites of {name} are not in the parents' file, {min(missing)} for one")
    alleles = np.array(rows).T.copy()
    del rows
    parts = [site.split("_") for site in names]
    position = np.array([int(part[1]) for part in parts])
    if np.any(np.diff(position) < 0):
        raise SystemExit(f"the sites of {name} are not in order")
    centimorgans = genetic_map(position, alleles, cross)
    fields: dict[str, list] = {field: [] for field in ("pos", "end", "ref_len", "alt_len", "len_change", "cm", "symbolic", "svtype")}
    codes = []
    for site, (_, _, reference, alternatives) in enumerate(parts):
        shared, called = sites[names[site]]
        own = np.where(alleles[site] < 0, shared[cross], alleles[site])
        for number, alternative in enumerate(alternatives.split(","), 1):
            carries = own == number
            if alternative != "*" and 0 < np.count_nonzero(carries) < carries.size:  # a star is a deletion that has a record of its own
                codes.append(carries * np.uint8(2 * CODES_PER_DOSAGE))
                span, change, kind = called or (len(reference) - 1, len(alternative) - len(reference), "")
                lengths = (1, max(abs(change), 1)) if called else (len(reference), len(alternative))
                values = (position[site], position[site] + span, *lengths, change, centimorgans[site], called is not None, kind)
                for column, value in zip(fields.values(), values):
                    column.append(value)
    np.save(work / f"{name}.npy", np.array(codes))
    return {field: np.array(values) for field, values in fields.items()}


def within(cross: np.ndarray, values: np.ndarray, known: np.ndarray | None = None) -> np.ndarray:
    """``values`` less their cross's mean, over the offspring that are ``known`` where the cross has any."""
    left = np.empty(values.size)
    for number in np.unique(cross):
        members = cross == number
        counted = members if known is None or not (members & known).any() else members & known
        left[members] = values[members] - values[counted].mean()
    return left


def build(data: Path, out: Path, workers: int) -> None:
    data.mkdir(parents=True, exist_ok=True)
    paths = {name: fetched(file, data) for name, file in SOURCES.items()}
    with zipfile.ZipFile(paths["crosses"]) as archive:
        growth = pd.read_csv(member(archive, "phenotypes.tsv.gz"), sep="\t", index_col=0).drop(columns=list(REPEATED))
    offspring = list(growth.index)
    cross = np.array([list(RING).index(name[0] if name[0] in "AB" else name.partition("_")[0]) for name in offspring])
    names, sites = [f"chr{number}" for number in CHROMOSOMES], parents_sites(paths["crosses"])
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as work, ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(chromosome, [(paths["crosses"], name, sites[name], offspring, cross, Path(work)) for name in names]))
        codes = np.concatenate([np.load(Path(work) / f"{name}.npy") for name in names])
    lengths = [part["cm"].max() for part in parts]
    print(f"the genetic map has {sum(lengths):,.0f} cM, its chromosomes {min(lengths):,.0f} to {max(lengths):,.0f}", flush=True)
    counts = [part["pos"].size for part in parts]
    parts = [annotate(part, paths["repeats"], paths["genes"], name) for part, name in zip(parts, names)]
    variants = {field: np.concatenate([part[field] for part in parts]) for field in parts[0]}
    records = records_of(variants, study_table(variants, codes.mean(axis=1) / (2 * CODES_PER_DOSAGE)), np.repeat(np.arange(1, len(names) + 1), counts), np.ones(codes.shape[0]),
                         ("in_exon", "in_gene", "log_tss_distance"))

    rng = np.random.default_rng(SEED)
    causal = rng.choice(codes.shape[0], CAUSAL, replace=False)
    genetic = within(cross, rng.standard_normal(CAUSAL) @ codes[causal].astype(np.float64))
    genetic /= genetic.std()
    traits = {re.sub(r"[^A-Za-z0-9.]+", "_", name).strip("_"): growth[name].to_numpy(dtype=np.float64) for name in growth}
    simulated = {SIMULATED: genetic + rng.standard_normal(genetic.size)}

    fifth = np.zeros(cross.size, dtype=bool)
    for number in range(len(RING)):
        members = rng.permutation(np.flatnonzero(cross == number))
        fifth[members[: round(FIFTH * members.size)]] = True
    turns = [dict(list(traits.items())[group::GROUPS]) for group in range(GROUPS)]
    for folder, held_out, own in [("strains", fifth, traits), *((f"crosses_{group}", cross % GROUPS == group, turns[group]) for group in range(GROUPS))]:
        order = np.argsort(held_out, kind="stable")
        trained = np.unique(cross[~held_out])
        write_cohort(out / folder, lambda part, order=order: codes[part][:, order], np.arange(codes.shape[0]), records, variants["cls"], (cross[order, None] == trained[1:]).astype(np.float64),
                     [f"cross_{list(RING)[number]}" for number in trained[1:]], int((~held_out).sum()),
                     {**{name: within(cross, values, ~held_out)[order] for name, values in (own | simulated).items()}, f"genetic_{SIMULATED}": genetic[order]}, ("",))
        np.save(out / folder / "cross.npy", cross[order])


def ridge(cohort: Path, out: Path, group: np.ndarray, standardized: bool = False) -> list[dict]:
    """The scores of ``methods.ridge`` for all traits of a cohort, less their mean in each ``group`` of those held out, from
    one decomposition of the relationship; and for each trait its heritability within these groups and the r2 expected there.
    ``standardized``: one prior variance per standard deviation beyond the covariates, so that rare variants may act more strongly; it is ``ridge_standardized`` then.

    Given the training genotypes G of rank-one parts d with eigenvectors u, and the held-out ones' relationship t = K u,
    a score's variance is h^2 sum t^2 / (h d + 1 - h) in units of the outcome's, whatever the effects' distribution."""
    started = time.perf_counter()
    stored, people = np.load(cohort / "codes.npy", mmap_mode="r"), np.load(cohort / "people.npz")
    count = int(people["training"].sum())  # they come first
    basis = methods.covariate_basis(people["covariates"][:count]).astype(np.float32)
    held_out = (group[:, None] == np.unique(group)).astype(np.float32)
    held_out /= np.sqrt(held_out.sum(axis=0))
    kernel, between, own = np.zeros((count, count), dtype=np.float32), np.zeros((group.size, count), dtype=np.float32), np.zeros(group.size)
    for start in range(0, stored.shape[0], methods.CHUNK):
        dosages = np.asarray(stored[start : start + methods.CHUNK], dtype=np.float32) / np.float32(CODES_PER_DOSAGE)
        learned, scored = (part - (part @ mean) @ mean.T for part, mean in ((dosages[:, :count], basis), (dosages[:, count:], held_out)))
        if standardized:
            variance = np.einsum("ij,ij->i", learned, learned) / count
            weight = np.sqrt(np.divide(1, variance, out=np.zeros_like(variance), where=variance > EXPLAINED))[:, None]
            learned, scored = learned * weight, scored * weight
        kernel += learned.T @ learned
        between += scored.T @ learned
        own += np.einsum("ij,ij->j", scored, scored, dtype=np.float64)
    scale, values, vectors = methods.relationship(kernel, basis)
    turned = (between * np.float32(scale)) @ vectors.astype(np.float32)
    shared, squares, own_size = time.perf_counter() - started, np.sum(turned.astype(np.float64) ** 2, axis=0), scale * own.sum()
    machine = {"commit": compare_commits.git("rev-parse", "HEAD"), "cores": len(os.sched_getaffinity(0)), "limit": None, "python": platform.python_version(), "processor": processor()}
    expected = []
    with np.load(cohort / "traits.npz") as traits:
        for trait in (name for name in traits.files if not name.startswith("genetic")):
            rotated = vectors.T @ traits[trait][:count]
            heritability = methods.restricted_heritability(values, rotated)
            spread = heritability * values + 1 - heritability
            genetic, noise = heritability * own_size, (1 - heritability) * (own.size - held_out.shape[1])
            expected.append({"cohort": cohort.name, "trait": trait, "heritability": genetic / (genetic + noise), "expected": heritability**2 * np.sum(squares / spread) / (genetic + noise)})
            target = out / cohort.name / trait / f"ridge{'_standardized' * standardized}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez(target.with_suffix(".npz"), genetic_mean=heritability * (turned @ (rotated / spread)))
            target.write_text(json.dumps(machine | {"seconds": shared, "peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}, indent=1))
    return expected


def ridge_in_crosses(cohort: Path, out: Path, group: np.ndarray) -> None:
    """Ridge regression in each cross alone, as ``ridge_in_crosses``: a record may act differently in every one, but only the cross's own offspring say how much. Only for crosses
    with offspring in the training."""
    started = time.perf_counter()
    stored, training = np.load(cohort / "codes.npy", mmap_mode="r"), np.load(cohort / "people.npz")["training"]
    count, crosses = int(training.sum()), np.load(cohort / "cross.npy")
    members = {number: (np.flatnonzero(crosses[:count] == number), np.flatnonzero(group == number)) for number in np.unique(group)}
    kernels = {number: np.zeros((learned.size + scored.size, learned.size), dtype=np.float32) for number, (learned, scored) in members.items()}
    for start in range(0, stored.shape[0], methods.CHUNK):
        dosages = np.asarray(stored[start : start + methods.CHUNK], dtype=np.float32) / np.float32(CODES_PER_DOSAGE)
        for number, (learned, scored) in members.items():
            own = dosages[:, np.concatenate([learned, count + scored])]
            own -= own[:, : learned.size].mean(axis=1, keepdims=True)
            kernels[number] += own.T @ own[:, : learned.size]
    turned = {}
    for number, (learned, _) in members.items():
        basis = np.full((learned.size, 1), learned.size**-0.5)
        scale, values, vectors = methods.relationship(kernels[number][: learned.size], basis)
        turned[number] = values, vectors, scale * kernels[number][learned.size :] @ vectors
    shared = time.perf_counter() - started
    machine = {"commit": compare_commits.git("rev-parse", "HEAD"), "cores": len(os.sched_getaffinity(0)), "limit": None, "python": platform.python_version(), "processor": processor()}
    with np.load(cohort / "traits.npz") as traits:
        for trait in (name for name in traits.files if not name.startswith("genetic")):
            score = np.zeros(group.size)
            for number, (learned, scored) in members.items():
                values, vectors, between = turned[number]
                rotated = vectors.T @ traits[trait][learned]
                heritability = methods.restricted_heritability(values, rotated)
                score[scored] = heritability * (between @ (rotated / (heritability * values + 1 - heritability)))
            target = out / cohort.name / trait / "ridge_in_crosses.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez(target.with_suffix(".npz"), genetic_mean=score)
            target.write_text(json.dumps(machine | {"seconds": shared, "peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}, indent=1))


def cohorts_in(folder: Path) -> list[Path]:
    return sorted(path.parent for path in folder.glob("*/cross.npy"))


def published(path: Path) -> pd.Series:
    """The share of each cross's variance that the authors' loci explain in offspring left out, by trait and cross. They
    choose the loci in all crosses together, estimate their effects in each, and leave out a tenth of a cross at a time."""
    table = pd.read_excel(path, sheet_name="Additive QTL Model", dtype={"cross": str})
    traits = table["trait"].str.replace("%", "").str.replace(r"[^A-Za-z0-9.]+", "_", regex=True)
    return table.set_index([traits, "cross"])["joint_variance_explained_by_qtl (cross_validated)"].rename("authors")


def read(cohorts: Path, fits: Path, data: Path, out: Path) -> None:
    """A row for each fit, with the r2 and slope within the held-out offspring's crosses, and the share of each cross's
    variance that the fit's score explains; for ``strains`` also the authors' share."""
    rows, shares = [], []
    for cohort in cohorts_in(cohorts):
        held_out = ~np.load(cohort / "people.npz")["training"]
        cross, traits = np.load(cohort / "cross.npy")[held_out], np.load(cohort / "traits.npz")
        for result in sorted((fits / cohort.name).glob("*/*.json")):
            trait, method = result.parent.name, result.stem
            row = pd.read_csv(io.StringIO(contest.rows([cohort], fits, [method], [trait])), sep="\t", dtype=str, keep_default_na=False)
            row = row.drop(columns=["trait_r2_of_all", "auc", "cases", "log_loss"]).assign(scenario=trait, scored=cohort.name)
            if result.with_suffix(".npz").exists():
                outcome, score = within(cross, traits[trait][held_out]), within(cross, np.load(result.with_suffix(".npz"))["genetic_mean"])
                along, size = outcome @ score, score @ score
                row["r2"], row["slope"] = (f"{value:.6g}" for value in ((along * abs(along) / (size * (outcome @ outcome)), along / size) if size else (0.0, np.nan)))
                for number in np.unique(cross):
                    own = cross == number
                    shares.append({"cohort": cohort.name, "trait": trait, "cross": list(RING)[number], "method": method, "explained": 1 - np.sum((outcome[own] - score[own]) ** 2) / np.sum(outcome[own] ** 2)})
            rows.append(row)
    pd.concat(rows).to_csv(out / "fits.tsv", sep="\t", index=False)
    explained = pd.DataFrame(shares).pivot(index=["cohort", "trait", "cross"], columns="method", values="explained")
    authors = published(fetched(SOURCES["authors"], data))
    explained.join(pd.concat({"strains": authors}, names=["cohort"])).to_csv(out / "crosses.tsv", sep="\t", float_format="%.5f")


def tables(folder: Path) -> dict[str, str]:
    """``summary.tsv``, what was found beside what was expected, and ``traits.tsv``, one row for each trait and split."""
    if not (folder / "fits.tsv").exists():
        return {}
    fits, crosses, expected, predicted = (pd.read_csv(folder / f"{name}.tsv", sep="\t") for name in ("fits", "crosses", "expected", "predicted"))
    by_method = fits.pivot(index=["scored", "scenario"], columns="method", values=["r2", "slope", "seconds"])
    traits = expected.rename(columns={"expected": "ridge_expected"}).set_index(["cohort", "trait"])
    for method in ("ridge", "svpgs"):
        for measure in ("r2", "slope"):
            traits[f"{method}_{measure}"] = by_method[measure, method]
    traits["svpgs_seconds"] = by_method["seconds", "svpgs"]
    traits = traits.join(crosses.groupby(["cohort", "trait"])["authors"].mean().rename("authors_explained")).reset_index()
    lines = []

    def say(split: str, what: str, values: pd.Series | float) -> None:
        """A number, or the mean of independent ``values`` with its 95% interval."""
        line = {"quantity": f"{split}: {what}", "value": np.mean(values), "low": np.nan, "high": np.nan}
        if np.size(values) > 1:
            half = student.ppf(0.975, np.size(values) - 1) * np.std(values, ddof=1) / np.sqrt(np.size(values))
            line |= {"low": line["value"] - half, "high": line["value"] + half}
        lines.append(line)

    for split in ("strains", "crosses"):
        own, parts = (table[table["cohort"].str.startswith(split) & (table["trait"] != SIMULATED)].dropna(subset=both) for table, both in ((traits, ["ridge_r2", "svpgs_r2"]), (crosses, ["ridge", "svpgs"])))
        if own.empty:
            continue
        gain = parts["svpgs"] - parts["ridge"]
        say(split, "traits with both fits", float(len(own)))
        say(split, "ridge's r2, mean over traits", float(own["ridge_r2"].mean()))
        say(split, "SV-PGS's r2, mean over traits", float(own["svpgs_r2"].mean()))
        say(split, "ridge's r2 less the expected one, mean over traits", own["ridge_r2"] - own["ridge_expected"])
        say(split, "SV-PGS less ridge, share explained", gain.groupby(parts["cross"]).mean())
        say(split, f"traits for which SV-PGS explains more than ridge, of {len(own)}", float((gain.groupby(parts["trait"]).mean() > 0).sum()))
        say(split, "SV-PGS's seconds, median over traits", float(own["svpgs_seconds"].median()))
        if split == "strains":
            say(split, "the authors' loci, share explained", parts.groupby("cross")["authors"].mean())
            for method, name in (("ridge", "ridge"), ("svpgs", "SV-PGS")):
                say(split, f"{name} less the authors' loci, share explained", (parts[method] - parts["authors"]).groupby(parts["cross"]).mean())
    predicted = predicted.rename(columns={name: f"predicted{'' if name == 'expected' else '_' + name}" for name in ("expected", "low", "high")})
    summary = pd.DataFrame(lines).merge(predicted, on="quantity", how="outer", sort=False)
    return {name: table.to_csv(sep="\t", index=False, float_format="%.4g") for name, table in (("summary.tsv", summary), ("traits.tsv", traits))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    step = steps.add_parser("build")
    step.add_argument("data", type=Path)
    step.add_argument("cohorts", type=Path)
    step.add_argument("--workers", type=int, default=os.cpu_count())
    for name in ("ridge", "read"):
        step = steps.add_parser(name)
        step.add_argument("cohorts", type=Path)
        step.add_argument("fits", type=Path)
    step.add_argument("data", type=Path)
    step.add_argument("--out", type=Path, default=RESULTS)
    steps.choices["ridge"].add_argument("--as", dest="kind", choices=("per_dosage", "standardized", "in_crosses"), default="per_dosage", help="one prior variance per dosage or per standard deviation, or each cross alone")
    args = parser.parse_args()
    if args.step == "build":
        build(args.data, args.cohorts, args.workers)
    elif args.step == "read":
        read(args.cohorts, args.fits, args.data, args.out)
    else:
        for number, folder in enumerate(cohorts_in(args.cohorts)):
            held_out = ~np.load(folder / "people.npz")["training"]
            group = np.load(folder / "cross.npy")[held_out]
            if args.kind == "in_crosses":
                ridge_in_crosses(folder, args.fits, group)
                continue
            print(pd.DataFrame(ridge(folder, args.fits, group, args.kind == "standardized")).to_csv(sep="\t", index=False, header=number == 0, float_format="%.4f"), end="", flush=True)


if __name__ == "__main__":
    main()
