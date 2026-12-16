"""Simulated LD blocks as Gram matrices at several sample sizes, for comparisons with exact posteriors.

A quantitative trait's likelihood depends on the genotypes only through X'X, X'y and y'y, so a block of about a thousand
records at 100,000 people is a small dense problem, and new traits cost one Cholesky factor, not a pass over the people.
Blocks are independent regions of ``benchmarks.simulate``'s coalescent, with the ancestry means projected out.

    uv run --with msprime python -m benchmarks.exact_blocks --blocks 48 --out $TMPDIR/blocks.npz
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.simulate import ANCESTRY, chromosome, imputed, records_of

SIZES = (5_000, 20_000, 100_000)
TEST_PEOPLE = 20_000


def block(job: tuple[int, int, int]) -> dict[str, np.ndarray]:
    """One region: per sample size n, X'X of the columns standardized over the first n people with the ancestry means
    removed, which columns vary there, and the same for the test people; with every record's class and frequency."""
    seed, records, length = job
    rng = np.random.default_rng(seed)
    people = max(SIZES) + TEST_PEOPLE
    counts = {name: int(share * people) for name, share in ANCESTRY.items()}
    counts["CEU"] += people - sum(counts.values())
    order = rng.permutation(people)
    position, _map, alleles = chromosome(counts, length, records, order, int(rng.integers(2**31)))
    frequency = alleles.mean(axis=1)
    table = records_of(position, frequency, rng)
    codes = np.concatenate([
        imputed(alleles[first : first + 64], frequency[first : first + 64], table["quality"][first : first + 64], rng) for first in range(0, records, 64)
    ])
    del alleles
    ancestry = np.searchsorted(np.cumsum(list(counts.values())), order, side="right")
    out = {"kind": table["kind"], "frequency": frequency, "quality": table["quality"], "length": table["sv_length"]}
    for name, rows in [*((str(size), slice(0, size)) for size in SIZES), ("test", slice(max(SIZES), people))]:
        values = codes[:, rows].astype(np.float64)
        spread = values.std(axis=1)
        out[f"varies_{name}"] = spread > 0
        groups = ancestry[rows]
        for group in np.unique(groups):
            values[:, groups == group] -= values[:, groups == group].mean(axis=1, keepdims=True)
        values /= np.where(spread > 0, spread, 1.0)[:, None]
        out[f"gram_{name}"] = values @ values.T
        if name != "test":
            out[f"scale_{name}"] = spread / 127.0
    return out


def simulated_blocks(count: int, records: int, length: int, seed: int, workers: int) -> list[dict[str, np.ndarray]]:
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(block, [(seed * 1_000 + index, records, length) for index in range(count)]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blocks", type=int, default=48)
    parser.add_argument("--records", type=int, default=1_000)
    parser.add_argument("--length", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    blocks = simulated_blocks(arguments.blocks, arguments.records, arguments.length, arguments.seed, arguments.workers)
    np.savez(arguments.out, **{name: np.stack([values[name] for values in blocks]) for name in blocks[0]})


if __name__ == "__main__":
    main()
