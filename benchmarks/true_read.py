"""One true read of a fit's genotypes from memory, X'R and X B in one pass.

    python -m benchmarks.true_read COHORT [--data dense] [--records 8192] [--copies 4] [--columns 1 100]

The products are those of ``code_products.CodeBlockTile``, a block of records at a time as in a fit. The records are repeated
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
from sv_pgs.host_kernels import one_processor_free


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cohort", type=Path)
    parser.add_argument("--data", default="dense", choices=("dense", "sparse", "called"))
    parser.add_argument("--records", type=int, default=8192)
    parser.add_argument("--copies", type=int, default=4)
    parser.add_argument("--columns", type=int, nargs="+", default=[1, 100])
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


if __name__ == "__main__":
    with one_processor_free():
        main()
