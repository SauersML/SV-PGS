"""The annotations and true LD scores of a cohort's records.

    python -m benchmarks.bench_sim.annotations --dir <cohort/chr22> --chrom chr22 --refseq <UCSC ncbiRefSeqCurated> --repeats <UCSC simpleRepeat>

Writes annotations.npz: whether a record meets a gene and an exon, log(1 + bases) to the nearest gene start, whether it
meets a simple repeat and which (``repeat_locus``, -1 for none; repeats that touch are one), log(1 + bases) of its length
change (0 for an SNV), and its LD score.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from benchmarks.prior_study.cohort import SEED, gene_annotations, table_rows

LD_PEOPLE = 5000
LD_WINDOW_CM = 1.0
LD_MINIMUM_FREQUENCY = 0.01
BLOCK = 4096


def merged_intervals(path: Path, chrom: str) -> np.ndarray:
    """[2, loci]: the starts and ends of the simple repeats, those that overlap or touch joined."""
    merged: list[list[int]] = []
    for start, end in sorted((int(row[2]), int(row[3])) for row in table_rows(path, chrom, 1)):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return np.array(merged, dtype=np.int64).T


def standardized(genotypes: np.ndarray) -> np.ndarray:
    block = genotypes.astype(np.float32)
    block -= block.mean(axis=1, keepdims=True)
    scale = block.std(axis=1, keepdims=True)
    return np.divide(block, scale, out=np.zeros_like(block), where=scale > 0)


def ld_scores(genotypes: np.ndarray, cm: np.ndarray) -> np.ndarray:
    """1 for each record itself, plus its r2 with every other record within LD_WINDOW_CM whose minor allele frequency is at
    least LD_MINIMUM_FREQUENCY."""
    frequency = genotypes.mean(axis=1, dtype=np.float64) / 2.0
    common = np.flatnonzero(np.minimum(frequency, 1.0 - frequency) >= LD_MINIMUM_FREQUENCY)
    scores = np.ones(cm.size)
    for first in range(0, cm.size, BLOCK):
        rows = np.arange(first, min(first + BLOCK, cm.size))
        partners = common[np.searchsorted(cm[common], cm[rows[0]] - LD_WINDOW_CM) : np.searchsorted(cm[common], cm[rows[-1]] + LD_WINDOW_CM, side="right")]
        correlation = standardized(genotypes[rows]) @ standardized(genotypes[partners]).T / genotypes.shape[1]
        within = (np.abs(cm[rows, None] - cm[partners]) <= LD_WINDOW_CM) & (rows[:, None] != partners)
        scores[rows] += np.where(within, correlation * correlation, 0.0).sum(axis=1)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("dir", "refseq", "repeats"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--chrom", required=True)
    args = parser.parse_args()
    variants = np.load(args.dir / "variants.npz")
    span = variants["pos"] - 1, np.maximum(variants["end"], variants["pos"] + variants["ref_len"] - 1)
    starts, ends = merged_intervals(args.repeats, args.chrom)
    locus = np.searchsorted(starts, span[1], side="left") - 1
    truth = np.load(args.dir / "truth_G.npy", mmap_mode="r")
    people = np.sort(np.random.default_rng(SEED).choice(truth.shape[1], size=LD_PEOPLE, replace=False))
    genotypes = np.concatenate([np.asarray(truth[first:first + BLOCK])[:, people] for first in range(0, truth.shape[0], BLOCK)])
    np.savez(
        args.dir / "annotations.npz", in_repeat=variants["in_repeat"],
        repeat_locus=np.where((locus >= 0) & (ends[np.maximum(locus, 0)] > span[0]), locus, -1),
        log_sv_length=np.log1p(np.abs(variants["len_change"])) * (variants["cls"] >= 1), ld_score=ld_scores(genotypes, variants["cm"]),
        **gene_annotations(args.refseq, args.chrom, *span),
    )


if __name__ == "__main__":
    main()
