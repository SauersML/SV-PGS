"""The ancestry covariates of a measurement arm: the first ten principal components of its SNVs and indels, on a GPU.

    uv run --extra gpu python -m benchmarks.bench_sim.principal_components --cohort <cohort/chr22> --arm beagle

They are those of the training people's relationship matrix over the measured records outside repeats; the test people are
projected onto them. Writes pcs_<arm>.npz. The matrix takes 4 N^2 bytes of the GPU's memory, 10 GB for 50,000 people.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cupy as cp
import numpy as np
from cupyx.scipy.sparse.linalg import LinearOperator, eigsh

from benchmarks.bench_sim.harness import ARMS
from benchmarks.bench_sim.records import measured_records
from sv_pgs.dosage_store import CODES_PER_DOSAGE

COUNT = 10
SEED = 20260919
BLOCK_ROWS = 2048


def relationship(observed: np.ndarray, records: np.ndarray, train: cp.ndarray) -> cp.ndarray:
    """The mean over ``records`` (a mask) of x x', x a record's dosages standardized by the training people's moments."""
    total, count = cp.zeros((observed.shape[1], observed.shape[1]), dtype=cp.float32), 0
    for first in range(0, observed.shape[0], BLOCK_ROWS):
        block = cp.asarray(np.asarray(observed[first:first + BLOCK_ROWS]), dtype=cp.float32) / CODES_PER_DOSAGE
        mean, sd = block[:, train].mean(axis=1, keepdims=True), block[:, train].std(axis=1, keepdims=True)
        kept = (sd[:, 0] > 0) & cp.asarray(records[first:first + BLOCK_ROWS])
        block = (block[kept] - mean[kept]) / sd[kept]
        total += block.T @ block
        count += block.shape[0]
    total /= count
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--arm", choices=tuple(ARMS), required=True)
    args = parser.parse_args()
    is_test = np.load(args.cohort / "samples.npz")["is_test"]
    train, test = np.flatnonzero(~is_test), np.flatnonzero(is_test)
    train_gpu, test_gpu = cp.asarray(train), cp.asarray(test)
    records = measured_records(args.cohort) & (np.load(args.cohort / "variants.npz")["cls"] <= 1)
    matrix = relationship(np.load(args.cohort / ARMS[args.arm][0], mmap_mode="r"), records, train_gpu)
    within, across = matrix[train_gpu[:, None], train_gpu], matrix[test_gpu[:, None], train_gpu]
    del matrix
    cp.get_default_memory_pool().free_all_blocks()
    # Lanczos, since a dense decomposition of 40,000 people exceeds the workspace cuSOLVER can address.
    start = cp.asarray(np.random.default_rng(SEED).standard_normal(train.size).astype(np.float32))
    values, vectors = eigsh(LinearOperator(within.shape, matvec=lambda vector: within @ vector, dtype=cp.float32), k=COUNT, which="LA", v0=start)
    order = cp.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    residual = cp.linalg.norm(within @ vectors - vectors * values, axis=0) / values
    pcs = np.zeros((is_test.size, COUNT))
    pcs[train], pcs[test] = cp.asnumpy(vectors) * np.sqrt(train.size), cp.asnumpy(across @ vectors / values) * np.sqrt(train.size)
    np.savez(args.cohort / f"pcs_{args.arm}.npz", pcs=pcs)
    print(f"eigenvalues {cp.asnumpy(values).round(3).tolist()}, largest relative residual {float(residual.max()):.1e}", flush=True)


if __name__ == "__main__":
    main()
