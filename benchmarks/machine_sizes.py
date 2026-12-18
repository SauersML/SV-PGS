"""How many traits a machine fits at once, and whether their genotypes have room in memory, by the package's own count of a fit's memory. Nothing is fitted or measured here.

    python -m benchmarks.machine_sizes [--people 100000] [--machines 64 128 240] [--millions 1 2 5 10]

A trait that everybody in the fit has shares the tables of the records' correlations with the others; one that some people lack has tables of its own, and so takes far more. Each kind is
counted by itself. The genotypes' bytes a record are those that ``shared_codes`` packed 100,000 people into: imputed ones of a million records, 40 % of them with a minor allele at 1 % or more,
and ones that are all that frequent."""
from __future__ import annotations

import argparse
from functools import partial

from sv_pgs.fit_memory import GB, FitSize, Learning, kept_bytes, learned_bytes, learned_within, placed
from sv_pgs.law_learning import CHAINS as LEARNING_CHAINS
from sv_pgs.law_learning import STARTS
from sv_pgs.posterior_chains import CHAINS as SAMPLING_CHAINS

GENOTYPES = {"typical": 5_980, "all common": 13_800}
"""Bytes a record for 100,000 people."""
PLACES, TABLE = 330, 200
"""Bytes a record of what says where its codes are, and of the store's table. Both hardly depend on the people."""
ANNOTATIONS, COLUMNS, COVARIATES, CHROMOSOMES = 20, 20, 20, 22
MOST = 100
"""Traits in one go; nobody asked for more."""


def free_bytes(machine: float) -> int:
    """What a machine sold with so many GB has for a fit. By hand: a twentieth and 1 GB go to the system."""
    return round((0.95 * machine - 1.0) * GB)


def fits(people: int, records: int, genotypes: int, machine: float, threads: int, own: bool) -> tuple[int, bool, float]:
    """The traits at once (0: not even one), whether the genotypes are in memory, and the GB that one trait takes."""
    size = FitSize(
        people=people, covariates=COVARIATES, genotypes=round(genotypes * people / 100_000) * records, places=PLACES * records, table=TABLE * records, annotations=ANNOTATIONS,
        chromosomes=(records // CHROMOSOMES,) * CHROMOSOMES, threads=threads,
    )
    one = Learning(len(STARTS), LEARNING_CHAINS, COLUMNS, SAMPLING_CHAINS, own=int(own))

    def needed(size: FitSize, learning: Learning) -> int:
        return learned_bytes(size, learning) + kept_bytes(size, learning)

    free = free_bytes(machine)
    size = placed(size, partial(needed, learning=one), free, size.genotypes)
    if learned_bytes(size, one) > free:
        return 0, size.on_memory, learned_bytes(size, one) / GB
    most = learned_within(size, free, one._replace(traits=MOST, own=MOST if own else 0))
    return most.traits, size.on_memory, needed(size, one) / GB


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--people", type=int, default=100_000)
    parser.add_argument("--machines", type=float, nargs="+", default=[64, 128, 240])
    parser.add_argument("--millions", type=float, nargs="+", default=[1, 2, 5, 10])
    parser.add_argument("--threads", type=int, default=16)
    options = parser.parse_args()
    print("| Records | Genotypes | Machine | Traits that everybody has | Traits that some lack |\n|---|---|---|---|---|")
    for millions in options.millions:
        for name, genotypes in GENOTYPES.items():
            for machine in options.machines:
                cells = []
                for own in (False, True):
                    traits, on_memory, one = fits(options.people, round(millions * 10**6), genotypes, machine, options.threads, own)
                    where = "memory" if on_memory else "file"
                    cells.append(f"{traits if traits < MOST else f'{MOST} or more'} at once, {where} ({one:.0f} GB for one)" if traits else f"none ({one:.0f} GB for one)")
                print(f"| {millions:g} million | {name} | {machine:g} GB | {' | '.join(cells)} |")


if __name__ == "__main__":
    main()
