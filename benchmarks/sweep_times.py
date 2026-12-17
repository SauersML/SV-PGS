"""Seconds that one sweep of a trait takes in one or more orders of the records, in one read of the genotypes.

    python -m benchmarks.sweep_times CODES.npy [--records 8192] [--copies 4] [--orders 1 8 64] [--covariates 20]

CODES.npy holds a cohort's codes [records, people], 0 to 254 for 0 to 2 copies. The records are repeated ``--copies`` times, so they don't
fit in the processor's cache. Every order visits the records of a block in a sequence of its own, as in a mode search; the first is the
file's. The trait is noise: how long a sweep takes doesn't depend on it.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numba
import numpy as np

from benchmarks.contest import processor
from sv_pgs.code_products import CodeBlockTile
from sv_pgs.device_sweep import PanelGrams, SweepLayout
from sv_pgs.dual_solve import covariate_whitener
from sv_pgs.host_kernels import one_processor_free
from sv_pgs.host_sweep import HostSweeps, sweep_block
from sv_pgs.product_statistics import BLOCK_RECORDS

CLASSES, NODES = 4, 48


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("codes", type=Path)
    parser.add_argument("--records", type=int, default=8192)
    parser.add_argument("--copies", type=int, default=4)
    parser.add_argument("--orders", type=int, nargs="+", default=[1, 8, 64])
    parser.add_argument("--covariates", type=int, default=20)
    parser.add_argument("--turns", type=int, default=2)
    args = parser.parse_args()
    codes = np.array(np.load(args.codes, mmap_mode="r")[: args.records])
    codes = (codes[codes.max(axis=1) > codes.min(axis=1)] - np.uint8(127)).view(np.int8)
    people, rng = codes.shape[1], np.random.default_rng(1)
    blocks = [codes[first : first + BLOCK_RECORDS] for first in range(0, codes.shape[0], BLOCK_RECORDS)]
    tiles = [CodeBlockTile(np.ascontiguousarray(own), own.mean(axis=1), own.std(axis=1), np, 1 << 26) for _copy in range(args.copies) for own in blocks]
    ends = np.cumsum([tile.host_codes.place.size for tile in tiles])
    bounds = [(int(end) - tile.host_codes.place.size, int(end)) for end, tile in zip(ends, tiles)]
    records = bounds[-1][1]
    covariates = np.column_stack([np.ones(people), rng.normal(size=(people, args.covariates - 1))])
    root = np.ones(people)
    factor = covariate_whitener(np, covariates)
    basis, residual = covariates @ factor, rng.normal(size=people)
    residual -= basis @ (basis.T @ residual)
    regressions = np.concatenate([tile.rmatmat(basis) for tile in tiles])
    density = rng.normal(size=(CLASSES, NODES))
    density -= np.log(np.exp(density).sum(axis=1, keepdims=True))
    grid, squares = np.broadcast_to(np.linspace(-16.0, -2.0, NODES), density.shape), people - (regressions**2).sum(axis=1)
    classes = rng.integers(0, CLASSES, records)
    print(f"{args.codes.stem}: {records} records, {people} people, {numba.get_num_threads()} threads, {processor()}", flush=True)

    def layout(order: int) -> SweepLayout:
        own = np.random.default_rng(order)
        members = [np.arange(*bound) if order == 0 else own.permutation(np.arange(*bound)) for bound in bounds]
        return SweepLayout(np, [0] * len(bounds), members, bounds, np.arange(records), np.ones(records), classes, lambda count: iter([(0, count)]), covariates)

    def begun(order: int) -> HostSweeps:
        return HostSweeps(
            layout(order), grams=[PanelGrams()], names=[0], masks=root[None], residuals=residual[None], log_density=density[None], grid=grid[None], log_scale=np.zeros((records, 1)),
            squares=squares[:, None], mean=np.zeros((records, 1)), covariate_factors=[factor], regressions=[regressions],
        )

    print("orders\tthe Grams\ta sweep, seconds per million records")
    for orders in args.orders:
        sweeps, seconds = [begun(order) for order in range(orders)], []
        for _turn in range(2 + args.turns):
            started = time.perf_counter()
            for one in sweeps:
                one.begin(np.ones(1))
            for (start, _stop), tile in zip(bounds, tiles):
                sweep_block(sweeps, start, tile)
            totals = [one.end()[1] for one in sweeps]
            seconds.append((time.perf_counter() - started) * 1e6 / records)
            assert np.isfinite(totals).all()
        first, *rest = seconds
        print("\t".join([str(orders), f"{first - np.median(rest):.2f}", *(f"{one:.2f}" for one in rest)]), flush=True)


if __name__ == "__main__":
    with one_processor_free():
        main()
