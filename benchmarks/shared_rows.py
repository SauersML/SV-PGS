"""How few different haplotypes and genotype rows do people carry in a short run of records?

    uv run --with msprime==1.4.5 python -m benchmarks.shared_rows simulated HISTORY OUT.tsv [--megabases 8] [--conversion]
    uv run --with cyvcf2 python -m benchmarks.shared_rows panel VCF PED OUT.tsv
    uv run python -m benchmarks.shared_rows codes CODES.npy OUT.tsv --name NAME

A product with the genotypes of n people over a run of w records needs one sum per person and then only the run's different
rows, so what it costs follows from their number. ``simulated`` counts them in haplotypes that a coalescent drew for 100,000 people
(HISTORY: ``ooa``, the cohorts' own, or ``growth``, Tennessen et al. 2012 with its fast recent growth), ``panel`` in the phased 1000
Genomes people, ``codes`` in a stored cohort without phase, which the table calls NAME. Each row of the table is the mean over the runs of one length.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import numba
import numpy as np

PEOPLE = 100_000
SUBSETS = (500, 2_500, 12_000, 30_000, PEOPLE)
ERRORS = (0.0, 1e-4, 1e-3)
"""The share of alleles that are read wrongly, each independently of all others."""
SHORTEST, LEVELS = 4, 10
COLUMNS = ("source", "records", "spacing", "people", "group", "error", "phase", "width", "runs", "rows", "largest")
"""``rows`` is the mean number of different rows of a run of ``width`` records and ``largest`` the mean share of the people (or haplotypes)
who have the commonest one."""


@numba.njit(nogil=True)
def _distinct(values):
    """The number of different values and the count of the commonest one."""
    ordered = np.sort(values)
    count = longest = run = 1
    for i in range(1, ordered.shape[0]):
        if ordered[i] != ordered[i - 1]:
            count += 1
            longest, run = max(longest, run), 0
        run += 1
    return count, max(longest, run)


@numba.njit(parallel=True, nogil=True)
def _count(alleles, keys, blocks, width, paired, levels, rows, largest):
    """Each run's row as a number: the sum of a random key over the alleles it carries, modulo 2^64. A run of twice the length adds two of
    them, and a person's genotype row the two haplotypes'."""
    haplotypes = alleles.shape[1]
    for block in numba.prange(blocks):
        held = np.empty((levels, haplotypes), np.uint64)
        for part in range(1 << (levels - 1)):
            first = block * (width << (levels - 1)) + part * width
            total = np.zeros(haplotypes, np.uint64)
            for record in range(first, first + width):
                for i in range(haplotypes):
                    total[i] += keys[record] * np.uint64(alleles[record, i])
            level = 0
            while True:
                values = total[0::2] + total[1::2] if paired else total
                found = _distinct(values)
                rows[level, block] += found[0]
                largest[level, block] += found[1] / values.shape[0]
                if level == levels - 1 or not (part >> level) & 1:
                    held[level] = total
                    break
                total += held[level]
                level += 1


def counted(alleles: np.ndarray, phased: bool, paired: bool) -> Iterator[tuple[int, int, float, float]]:
    """(width, runs, rows, largest) for runs of 4, 8, ... records of ``alleles`` [records, haplotypes], or [records, people] without phase."""
    levels = min(LEVELS, int(np.log2(alleles.shape[0] / SHORTEST)) + 1)
    blocks = alleles.shape[0] // (SHORTEST << (levels - 1))
    keys = np.random.default_rng(7).integers(1, 2**63, alleles.shape[0], dtype=np.uint64) * np.uint64(2) + np.uint64(1)
    rows, largest = np.zeros((levels, blocks)), np.zeros((levels, blocks))
    _count(alleles, keys, blocks, SHORTEST, paired, levels, rows, largest)
    for level in range(levels):
        runs = blocks << (levels - 1 - level)
        yield SHORTEST << level, runs, rows[level].sum() / runs, largest[level].sum() / runs


class Table:
    def __init__(self, path: Path) -> None:
        self.file = open(path, "w")
        self.line(COLUMNS)

    def line(self, values) -> None:
        text = "\t".join(f"{value:.6g}" if isinstance(value, float) else str(value) for value in values)
        print(text, file=self.file, flush=True)
        print(text, flush=True)

    def add(self, source, records, spacing, people, group, error, alleles, phased=True) -> None:
        for paired in (False, True) if phased else (False,):
            for found in counted(alleles, phased, paired):
                self.line((source, records, spacing, people, group, error, "haplotypes" if phased and not paired else "genotypes", *found))


def growth():
    """Africans and Europeans of Tennessen et al. 2012: bottlenecks, then growth by 1.66 and 1.95 % a generation for 205 generations."""
    import msprime

    model, recent, split = msprime.Demography(), 204.6, 920.0
    before = 1_032 * np.exp(0.00307 * (split - recent))
    model.add_population(name="YRI", initial_size=14_474 * np.exp(0.0166 * recent), growth_rate=0.0166)
    model.add_population(name="CEU", initial_size=before * np.exp(0.0195 * recent), growth_rate=0.0195)
    model.set_symmetric_migration_rate(["YRI", "CEU"], 2.5e-5)
    model.add_population_parameters_change(time=recent, population="YRI", initial_size=14_474, growth_rate=0)
    model.add_population_parameters_change(time=recent, population="CEU", initial_size=before, growth_rate=0.00307)
    model.add_population_parameters_change(time=split, population="CEU", initial_size=1_861, growth_rate=0)
    model.add_migration_rate_change(time=split, rate=15e-5)
    model.add_mass_migration(time=2_040, source="CEU", dest="YRI", proportion=1)
    model.add_migration_rate_change(time=2_040, rate=0)
    model.add_population_parameters_change(time=5_920, population="YRI", initial_size=7_310)
    return model


def simulated(history: str, megabases: float, conversion: bool, seed: int):
    """Positions, minor allele frequencies and alleles [records, haplotypes] of every common record and of one rare one for each two common, and
    each person's population; the people in random order."""
    import msprime

    from benchmarks.simulate import ANCESTRY, MINIMUM_MINOR_COUNT, demography, recombination_map

    rng = np.random.default_rng(seed)
    length = int(megabases * 1e6)
    shares = {"YRI": 0.25, "CEU": 0.75} if history == "growth" else ANCESTRY
    people = {name: round(share * PEOPLE) for name, share in shares.items()}
    model = growth() if history == "growth" else demography()
    # Gene conversion copies tracts of about 100 bases, so that a base takes part 5.9e-6 times a generation (Williams et al. 2015).
    copied = {"gene_conversion_rate": 5.9e-6 / 100, "gene_conversion_tract_length": 100} if conversion else {}
    rates = recombination_map(length, rng)
    trees = msprime.sim_ancestry(people, demography=model, recombination_rate=rates, random_seed=int(rng.integers(1, 2**31)), **copied)
    trees = msprime.sim_mutations(trees, rate=1.25e-8, model=msprime.BinaryMutationModel(), random_seed=int(rng.integers(1, 2**31)))
    print(f"# {trees.num_trees} trees, {trees.num_sites} sites", flush=True)
    counts = trees.sample_count_stat([trees.samples()], lambda count: count, 1, windows="sites", polarised=True, span_normalise=False, strict=False)[:, 0]
    minor = np.minimum(counts, 2 * PEOPLE - counts)
    common = np.flatnonzero(minor >= 0.01 * 2 * PEOPLE)
    rare = np.flatnonzero((minor >= MINIMUM_MINOR_COUNT) & (minor < 0.01 * 2 * PEOPLE))
    print(f"# {common.size} common and {rare.size} rare records on {megabases} Mb", flush=True)
    kept = np.sort(np.concatenate([common, rng.choice(rare, min(rare.size, common.size // 2), replace=False)]))
    trees = trees.delete_sites(np.setdiff1d(np.arange(trees.num_sites), kept))
    order = rng.permutation(PEOPLE)
    columns = np.column_stack([2 * order, 2 * order + 1]).ravel()
    alleles = np.empty((kept.size, 2 * PEOPLE), dtype=np.uint8)
    for variant in trees.variants(copy=False):
        alleles[variant.site.id] = variant.genotypes[columns]
    return trees.sites_position, minor[kept] / (2 * PEOPLE), alleles, np.repeat(list(people), list(people.values()))[order]


def with_errors(alleles: np.ndarray, share: float, rng: np.random.Generator) -> None:
    for row in alleles:
        wrong = rng.integers(0, row.size, rng.binomial(row.size, share))
        row[wrong] ^= 1


def spaced(positions: np.ndarray, chosen: np.ndarray, distance: float) -> np.ndarray:
    """Of the records ``chosen``, the first in every ``distance`` bases."""
    return chosen[np.unique(positions[chosen] // distance, return_index=True)[1]]


def run_simulated(history: str, megabases: float, conversion: bool, table: Table) -> None:
    rng = np.random.default_rng(3)
    positions, minor, alleles, group = simulated(history, megabases, conversion, 11)
    source = history + (" with gene conversion" if conversion else "")
    common = np.flatnonzero(minor >= 0.01)
    mixed = np.sort(np.concatenate([rng.choice(common, common.size // 2, replace=False), rng.choice(np.flatnonzero(minor < 0.01), common.size // 2 - 1, replace=False)]))
    sets = {"common": common, "common, one in 3 kb": spaced(positions, common, 3_000), "half rare": mixed}
    done = 0.0
    for error in ERRORS:
        with_errors(alleles, error - done, rng)
        done = error
        for name, rows in sets.items():
            for people in SUBSETS:
                if people < 12_000 and (error or name == "half rare"):
                    continue
                table.add(source, name, float(megabases * 1e6 / rows.size), people, "all", error, alleles[rows, : 2 * people])
        if not error:
            for people in (500,):
                members = np.flatnonzero(group == "CEU")[:people]
                table.add(source, "common", float(megabases * 1e6 / common.size), people, "Europeans", error, alleles[common][:, np.column_stack([2 * members, 2 * members + 1]).ravel()])


def run_panel(vcf: Path, ped: Path, table: Table) -> None:
    """Chromosome 22 from 25 to 33 Mb: the people without parents in the panel, and the Europeans among them."""
    from cyvcf2 import VCF

    from benchmarks.prior_study.cohort import read_founders

    founders, reader = read_founders(ped), VCF(str(vcf), threads=4)
    places = [place for place, name in enumerate(reader.samples) if name in founders]
    ancestry = np.array([founders[reader.samples[place]] for place in places])
    alleles, positions, repeated = [], [], set()
    for record in reader("chr22:25000001-33000000"):
        found = np.asarray(record.genotype.array())[places, :2]
        frequency = found.mean()
        if min(frequency, 1 - frequency) < 0.01 or (record.POS, record.ID) in repeated:
            continue
        repeated.add((record.POS, record.ID))
        alleles.append(found.ravel().astype(np.uint8))
        positions.append(record.POS)
    held, where = np.array(alleles), np.array(positions, dtype=float)
    print(f"# {held.shape} alleles, values {np.unique(held)}", flush=True)
    everyone = np.arange(where.size)
    for name, rows in {"common": everyone, "common, one in 500": spaced(where, everyone, 500), "common, one in 3 kb": spaced(where, everyone, 3_000)}.items():
        order = np.random.default_rng(3).permutation(len(places))
        for people, group, members in ((2_500, "all", order[:2_500]), (500, "all", order[:500]), (500, "Europeans", np.flatnonzero(ancestry == "EUR")[:500])):
            table.add("1000 Genomes", name, 8e6 / rows.size, people, group, 0.0, held[rows][:, np.column_stack([2 * members, 2 * members + 1]).ravel()])


def run_codes(path: Path, name: str, table: Table) -> None:
    """A stored cohort's codes (dosage x 127), its common records among the first 40,000: as they are, and where imputed ones aren't whole
    also rounded to whole genotypes."""
    codes = np.load(path, mmap_mode="r")
    codes = np.array(codes[:40_000, : min(PEOPLE, codes.shape[1])])
    frequency = np.array([row.mean() / 254 for row in codes])
    common = np.flatnonzero(np.minimum(frequency, 1 - frequency) >= 0.01)
    broken = np.array([np.mean(codes[row] % 127 != 0) for row in common])
    print(f"# {common.size} common records of {codes.shape}; codes that aren't whole: {broken.mean():.4f} of all, by record 50, 90, 99 % {np.quantile(broken, (0.5, 0.9, 0.99))}, "
          f"records without any {np.mean(broken == 0):.3f}", flush=True)
    sets = {"common": codes[common]}
    if broken.any():
        sets |= {"common, rounded": (codes[common] + np.uint8(63)) // 127, "common, imputed ones only": codes[common[broken > 0]],
                 "common, without the imputed": codes[common[broken == 0]]}
    for people in (*SUBSETS[2:], codes.shape[1]):
        if people <= codes.shape[1]:
            for records, held in sets.items():
                table.add(name, records, float("nan"), people, "all", 0.0, held[:, :people], phased=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    drawn = commands.add_parser("simulated")
    drawn.add_argument("history", choices=("ooa", "growth"))
    drawn.add_argument("out", type=Path)
    drawn.add_argument("--megabases", type=float, default=8.0)
    drawn.add_argument("--conversion", action="store_true")
    panel = commands.add_parser("panel")
    for name in ("vcf", "ped", "out"):
        panel.add_argument(name, type=Path)
    stored = commands.add_parser("codes")
    for name in ("codes", "out"):
        stored.add_argument(name, type=Path)
    stored.add_argument("--name", required=True)
    given = parser.parse_args()
    table = Table(given.out)
    if given.command == "simulated":
        run_simulated(given.history, given.megabases, given.conversion, table)
    elif given.command == "panel":
        run_panel(given.vcf, given.ped, table)
    else:
        run_codes(given.codes, given.name, table)


if __name__ == "__main__":
    main()
