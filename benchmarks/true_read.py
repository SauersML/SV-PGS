"""One true read of a fit's genotypes from memory: X'R and X B in one pass, and the reads of one sweep.

    python -m benchmarks.true_read COHORT [--data dense] [--records 8192] [--copies 4] [--columns 1 100] [--models 1 100]

The products are those of ``code_products.CodeBlockTile``, a block of records at a time as in a fit. A sweep runs its own kernels
(``host_sweep``) panel by panel, without the update of the records' laws between two panels. The records are repeated
``--copies`` times, so they don't fit in the processor's cache. Nothing here depends on how a tile holds its codes: run at two
commits, the script compares their speed, and where the digests of the products agree, so does every bit.
"""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import numba
import numpy as np

from benchmarks.stored_size import CODES, case, histograms
from sv_pgs.code_products import CodeBlockTile
from sv_pgs.compiled import compiled
from sv_pgs.device_sweep import PANEL
from sv_pgs.host_kernels import _FOUR, _launch_blas, launch, one_processor_free
from sv_pgs.host_sweep import CpuPanelKernels, _few_models, _many_models


@compiled(nogil=True)
def _between(steps, panel, scaled, partials, products):
    """After a panel: its products added up over the samples, and the steps by which the residuals move with the next one."""
    for model in range(products.shape[0]):
        for member in range(panel.shape[0]):
            for block in range(partials.shape[1]):
                products[model, panel[member]] += partials[model, block, member]
        for member in range(scaled.shape[1]):
            scaled[model, member] = steps[model, panel[member]] if member < panel.shape[0] else 0.0


@compiled(parallel=True, nogil=True)
def _sweep(codes, place, size, members, steps, scaled, centre, no_steps, none, masks, residuals, partials, totals, products):
    """Each panel in turn: the residuals move by the steps of the panel before it, then ``products`` gets its records' with them."""
    models, samples = residuals.shape
    for first in range(0, members.shape[0] + PANEL, PANEL):
        moving, coming = members[max(first - PANEL, 0) : first], members[first : first + PANEL]
        for task in numba.prange(partials.shape[1]):
            block = np.int64(task)
            low, high = block * size, min((block + 1) * size, samples)
            own, mask, residual, partial, total = none[:, low:high], masks[:, low:high], residuals[:, low:high], partials[:, block], totals[:, block]
            if models <= _FOUR:
                _few_models(codes, place, moving, coming, scaled, centre, no_steps, own, low, high, mask, residual, partial, total)
            else:
                _many_models(codes, place, moving, coming, scaled, centre, no_steps, own, low, high, mask, residual, partial, total)
        _between(steps, coming, scaled, partials, products)


def _swept(tiles, start, steps, size):
    """The residuals and the products of one sweep over the tiles, and its seconds."""
    (models, people), (_, block) = start.shape, steps.shape
    residuals, products, blocks = start.copy(), np.zeros((models, block)), -(-people // size)
    fixed = np.zeros(models), np.zeros((models, 0)), np.zeros((0, people)), np.ones((models, people))
    partials, totals, begun = np.zeros((models, blocks, PANEL)), np.zeros((models, blocks)), time.perf_counter()
    for tile in tiles:
        held = tile.host_codes
        (launch if models <= _FOUR else _launch_blas)(
            _sweep, held.codes, held.place, size, np.arange(block), steps, np.zeros((models, PANEL)), *fixed, residuals, partials, totals, products
        )
    return residuals, products, time.perf_counter() - begun


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cohort", type=Path)
    parser.add_argument("--data", default="dense", choices=("dense", "sparse", "called"))
    parser.add_argument("--records", type=int, default=8192)
    parser.add_argument("--copies", type=int, default=4)
    parser.add_argument("--columns", type=int, nargs="+", default=[1, 100])
    parser.add_argument("--models", type=int, nargs="+", default=[1, 100])
    parser.add_argument("--turns", type=int, default=2)
    args = parser.parse_args()
    codes = np.array(case(args.cohort, args.data)[0][: args.records])
    codes = codes[codes.max(axis=1) > codes.min(axis=1)]
    (block, people), whole, counts = codes.shape, np.arange(CODES), histograms(codes)
    million, sums = 1e6 / (args.copies * block), counts @ whole
    mean, scale = sums / people - 127, np.sqrt(people * (counts @ whole**2) - sums**2) / people
    signed = (codes - np.uint8(127)).view(np.int8)

    CodeBlockTile(signed[:9], mean[:9], scale[:9], np, 1)  # compiles
    begun = time.perf_counter()
    tiles = [CodeBlockTile(signed, mean, scale, np, 1) for _ in range(args.copies)]
    print(f"{args.data}: {args.copies} times {block} records, {people} people, {numba.get_num_threads()} threads; made in {(time.perf_counter() - begun) * million:.1f} s per million", flush=True)
    rng = np.random.default_rng(1)
    print("data\tcolumns\tX'R\tX B, seconds per million records\tdigest of the products")
    for columns in args.columns:
        left, right = rng.standard_normal((people, columns)), rng.standard_normal((block, columns))
        for turn in range(1 + args.turns):
            image, digest = np.zeros_like(left), hashlib.sha256()
            marks = [time.perf_counter()]
            back = [tile.rmatmat(left) for tile in tiles]
            marks.append(time.perf_counter())
            for tile in tiles:
                tile.accumulate_matmat(right, image, np.finfo(np.float64).eps / 2)
            marks.append(time.perf_counter())
            for values in (*back, image):
                digest.update(np.ascontiguousarray(values).tobytes())
            if turn:  # the first compiles
                print("\t".join([args.data, str(columns), *(f"{seconds * million:.2f}" for seconds in np.diff(marks)), digest.hexdigest()[:16]]), flush=True)
    print("data\tmodels\ta sweep's reads, seconds per million records\tdigest of the residuals and products")
    size = CpuPanelKernels().threads(people)
    for models in args.models:
        start, steps = rng.standard_normal((models, people)), rng.standard_normal((models, block)) / people
        for turn in range(1 + args.turns):
            residuals, products, seconds = _swept(tiles, start, steps, size)
            if turn:
                digest = hashlib.sha256(residuals.tobytes() + products.tobytes()).hexdigest()[:16]
                print("\t".join([args.data, str(models), f"{seconds * million:.2f}", digest]), flush=True)


if __name__ == "__main__":
    with one_processor_free():
        main()
