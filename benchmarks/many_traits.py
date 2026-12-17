"""Many traits of the same people as one job: what one trait costs beside others.

    uv run python -m benchmarks.many_traits sweeps [--people 30000] [--records 32768] [--traits 1 2 4 8 16 32]

``sweeps`` times one mean-field sweep of so many models over made-up codes on the host, all cores: a row for each number of
models, with the median seconds of five sweeps after the one that forms the panels' Grams.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

BLOCK = 8_192
"""The records of an LD block."""
COVARIATES, CLASSES, NODES = 8, 7, 138


def sweeps(people: int, records: int, traits: list[int]) -> None:
    from sv_pgs.code_products import CodeBlockTile
    from sv_pgs.device_sweep import PanelGrams, PanelSweeps, SweepLayout
    from sv_pgs.dual_solve import covariate_whitener
    from sv_pgs.host_kernels import one_processor_free
    from sv_pgs.host_sweep import CpuPanelKernels

    rng = np.random.default_rng(1)
    bounds = [(first, min(first + BLOCK, records)) for first in range(0, records, BLOCK)]
    tiles = []
    for first, last in bounds:
        codes = rng.integers(-127, 128, size=(last - first, people), dtype=np.int8)
        tiles.append(CodeBlockTile(codes, codes.mean(axis=1), codes.std(axis=1), np, 1 << 26))
    covariates = np.column_stack([np.ones(people), rng.normal(size=(people, COVARIATES - 1))])
    layout = SweepLayout(
        np, [0] * len(bounds), [np.arange(*bound) for bound in bounds], bounds, np.arange(records), np.ones(records), rng.integers(0, CLASSES, records),
        lambda count: iter([(0, count)]), covariates,
    )
    print("people\trecords\ttraits\tcores\tseconds\tseconds_a_trait\tseconds_grams")
    with one_processor_free():
        for models in traits:
            roots = np.sqrt(rng.uniform(0.05, 0.25, (models, people)))
            factors = [covariate_whitener(np, covariates * root[:, None]) for root in roots]
            residuals = rng.normal(size=(models, people)) * roots
            for root, factor, residual in zip(roots, factors, residuals):
                basis = (covariates * root[:, None]) @ factor
                residual -= basis @ (basis.T @ residual)
            density = rng.normal(size=(models, CLASSES, NODES))
            kept = PanelSweeps(
                np, CpuPanelKernels(), layout, grams=PanelGrams(), keys=[(model, b"") for model in range(models)], masks=roots, residuals=residuals,
                log_density=density - np.log(np.exp(density).sum(axis=2, keepdims=True)), grid=np.linspace(-16.0, -2.0, NODES), log_scale=np.zeros((records, models)),
                squares=np.repeat((roots * roots).sum(axis=1)[None, :], records, axis=0), mean=np.zeros((records, models)), covariate_factors=factors,
                gram_columns=lambda: BLOCK,
            )
            seconds = []
            for _sweep in range(6):
                started = time.perf_counter()
                kept.sweep(((first, last, tile, 0) for (first, last), tile in zip(bounds, tiles)), np.ones(models))
                seconds.append(time.perf_counter() - started)
            median = float(np.median(seconds[1:]))
            print(f"{people}\t{records}\t{models}\t{len(os.sched_getaffinity(0))}\t{median:.3f}\t{median / models:.4f}\t{seconds[0] - median:.2f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sweeping = commands.add_parser("sweeps")
    sweeping.add_argument("--people", type=int, default=30_000)
    sweeping.add_argument("--records", type=int, default=32_768)
    sweeping.add_argument("--traits", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    given = parser.parse_args()
    sweeps(given.people, given.records, given.traits)


if __name__ == "__main__":
    main()
