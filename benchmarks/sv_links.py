"""Are SVs linked to small variants in the simulated people of ``drivers`` as they are in people of real haplotypes?

    uv run --with msprime python -m benchmarks.sv_links FOLDER/panel --points 0 64 --workers 3 --out people.tsv

No fit. For each setting and both kinds of people: the largest r2 of every SV with a small variant of the study, among the people in
training, in bands of the SV's allele frequency. As many small variants, drawn at random, are asked the same against the same
others: what they show as well isn't about SVs. Records that don't vary among those people are left out, as in a fit.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from benchmarks import drivers, panel_people
from benchmarks.variant_effects import LINKS, best_r2

PEOPLE, RECORDS = ("simulated", "real haplotypes"), ("SVs", "small variants")
BANDS = (0.0, 0.01, 0.05, 0.5)
ROWS = ("all", *(f"{low:g} to {high:g}" for low, high in zip(BANDS, BANDS[1:])), "all, at the frequencies of the simulated SVs")


def linked(genotypes: np.ndarray, structural: np.ndarray, seed: int) -> np.ndarray:
    """How many SVs, and how many of as many small variants, are in each of BANDS and of LINKS [2, bands, links]."""
    varies = np.ptp(genotypes, axis=1) > 0
    genotypes, structural = genotypes[varies], structural[varies]
    control = np.zeros(structural.size, dtype=bool)
    control[np.random.default_rng(seed).choice(np.flatnonzero(~structural), structural.sum(), replace=False)] = True
    frequency = genotypes.mean(axis=1) / 2
    band = np.searchsorted(BANDS[1:-1], np.minimum(frequency, 1 - frequency), side="right")
    counts = np.zeros((2, len(BANDS) - 1, len(LINKS) - 1), dtype=np.int64)
    for table, asked in zip(counts, (structural, control)):
        nearest = best_r2(genotypes, asked, ~structural & ~control)
        np.add.at(table, (band[asked], np.searchsorted(LINKS[1:-1], nearest, side="right")), 1)
    return counts


def counted(point: int, panel: Path) -> np.ndarray:
    """``linked`` for both kinds of PEOPLE in one setting."""
    studies = (drivers.simulate(drivers.setting(point), point, given) for given in (None, panel_people.Panel(panel)))
    return np.array([linked(study.genotypes[:, : study.training], study.records["kind"] >= drivers.SVS, point) for study in studies])


def shares(counts: np.ndarray) -> np.ndarray:
    """The share of each of LINKS in each of ROWS [..., people, records, rows, links], from counts [..., people, records, bands, links]."""
    in_band = counts / counts.sum(axis=-1, keepdims=True)
    simulated = counts[..., :1, :1, :, :].sum(axis=-1, keepdims=True)
    alike = np.sum(in_band * simulated / simulated.sum(axis=-2, keepdims=True), axis=-2, keepdims=True)
    whole = counts.sum(axis=-2, keepdims=True)
    return np.concatenate([whole / whole.sum(axis=-1, keepdims=True), in_band, alike], axis=-2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--points", type=int, nargs=2, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    with ProcessPoolExecutor(arguments.workers) as pool:
        counts = np.array(list(pool.map(partial(counted, panel=arguments.panel), range(*arguments.points))))
    total = counts.sum(axis=0)
    values, without = shares(total), shares(total - counts)
    errors = np.sqrt((len(counts) - 1) * without.var(axis=0))
    names = [f"r2_{low:g}_to_{high:g}" for low, high in zip(LINKS, LINKS[1:])]
    lines = ["\t".join(["people", "records", "frequency", "number", *names, *(f"se_{name}" for name in names)])]
    for who, people in enumerate(PEOPLE):
        for what, records in enumerate(RECORDS):
            for row, words in enumerate(ROWS):
                number = total[who, what, row - 1].sum() if 0 < row < len(BANDS) else total[who, what].sum()
                lines.append("\t".join([people, records, words, str(number), *(f"{value:.4f}" for value in (*values[who, what, row], *errors[who, what, row]))]))
    arguments.out.write_text("\n".join(lines) + "\n")
    print(arguments.out.read_text())


if __name__ == "__main__":
    main()
