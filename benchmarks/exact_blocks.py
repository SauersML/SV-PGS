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


def ancestries(people: int) -> dict[str, int]:
    counts = {name: int(share * people) for name, share in ANCESTRY.items()}
    counts["CEU"] += people - sum(counts.values())
    return counts


def region(rng: np.random.Generator, records: int, length: int, order: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """One region's dosages x 127 (records x people, ``order`` a permutation of them), its frequencies, and its records' table."""
    position, _map, alleles = chromosome(ancestries(order.size), length, records, order, int(rng.integers(2**31)))
    frequency = alleles.mean(axis=1)
    table = records_of(position, frequency, rng)
    return np.concatenate([
        imputed(alleles[first : first + 64], frequency[first : first + 64], table["quality"][first : first + 64], rng) for first in range(0, records, 64)
    ]), frequency, table


def standardized(codes: np.ndarray, ancestry: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The columns of standard deviation 1 with every ancestry's mean removed (records x people), and their old spread."""
    values = codes.astype(np.float64)
    spread = values.std(axis=1)
    for group in np.unique(ancestry):
        values[:, ancestry == group] -= values[:, ancestry == group].mean(axis=1, keepdims=True)
    values /= np.where(spread > 0, spread, 1.0)[:, None]
    return values, spread


def ancestry_of(order: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.cumsum(list(ancestries(order.size).values())), order, side="right")


def block(job: tuple[int, int, int]) -> dict[str, np.ndarray]:
    """One region: per sample size n, X'X of the columns standardized over the first n people with the ancestry means
    removed, which columns vary there, and the same for the test people; with every record's class and frequency."""
    seed, records, length = job
    rng = np.random.default_rng(seed)
    people = max(SIZES) + TEST_PEOPLE
    order = rng.permutation(people)
    codes, frequency, table = region(rng, records, length, order)
    ancestry = ancestry_of(order)
    out = {"kind": table["kind"], "frequency": frequency, "quality": table["quality"], "length": table["sv_length"]}
    for name, rows in [*((str(size), slice(0, size)) for size in SIZES), ("test", slice(max(SIZES), people))]:
        values, spread = standardized(codes[:, rows], ancestry[rows])
        out[f"varies_{name}"] = spread > 0
        out[f"gram_{name}"] = values @ values.T
        if name != "test":
            out[f"scale_{name}"] = spread / 127.0
    return out


def simulated_blocks(count: int, records: int, length: int, seed: int, workers: int) -> list[dict[str, np.ndarray]]:
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(block, [(seed * 1_000 + index, records, length) for index in range(count)]))


def mosaic_blocks(cohort: Path, count: int, records: int) -> list[dict[str, np.ndarray]]:
    """``count`` runs of ``records`` neighbouring records, evenly spread over a cohort of real haplotypes in mosaic (the
    folder holds ``observed_truth.npy``, uint8 dosage x 127 by record and person, ``samples.npz`` and ``study_table.npz``):
    the same Gram matrices as ``block``, with the ancestry group and proportions projected out. Records of 50 bp or more
    are structural. A run's LD reaches past its ends, so a trait must be drawn from the run's own records."""
    codes, samples, table = np.load(cohort / "observed_truth.npy", mmap_mode="r"), dict(np.load(cohort / "samples.npz")), dict(np.load(cohort / "study_table.npz"))
    training, test = np.flatnonzero(~samples["is_test"]), np.flatnonzero(samples["is_test"])
    print(f"{codes.shape[0]} records, {training.size} people to train and {test.size} to test in {cohort.name}", flush=True)
    group = samples["group"]
    ancestry = np.column_stack([np.ones(group.size), *(group == value for value in np.unique(group)[1:]), samples["realized_proportions"]]).astype(np.float64)
    people = {**{str(size): training[:size] for size in SIZES if size <= training.size}, "test": test}
    if training.size < max(SIZES):  # the largest size is then everybody there is, put on the scale of its name below
        people[str(max(SIZES))] = training
    print("people behind each size:", {name: rows.size for name, rows in people.items()}, flush=True)
    spaces = {}
    for name, rows in people.items():
        left, values, _right = np.linalg.svd(ancestry[rows], full_matrices=False)
        spaces[name] = left[:, values > 1e-8 * values[0]]
    blocks = []
    for first in np.linspace(0, codes.shape[0] - records, count).astype(int):
        run = slice(int(first), int(first) + records)
        dosage = np.asarray(codes[run])
        out = {"kind": np.where(table["sv_length"][run] >= 50, 3, 0), "frequency": table["frequency"][run], "length": table["sv_length"][run]}
        for name, rows in people.items():
            values = dosage[:, rows].astype(np.float64)
            spread = values.std(axis=1)
            values -= (values @ spaces[name]) @ spaces[name].T
            values /= np.where(spread > 0, spread, 1.0)[:, None]
            out[f"varies_{name}"] = (spread > 0) & (np.einsum("ij,ij->i", values, values) > 1e-6 * rows.size)
            # On the scale of the size that the name stands for: as much information as that many people give, with the LD of
            # the people who are there.
            out[f"gram_{name}"] = values @ values.T * ((TEST_PEOPLE if name == "test" else int(name)) / rows.size)
        blocks.append(out)
    return blocks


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
