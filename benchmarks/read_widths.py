"""What does a product with all genotypes cost by its number of columns?

    python -m benchmarks.read_widths PEOPLE RECORDS > times.tsv

One block of made-up genotypes as signed codes. ``X v`` and ``X' u`` are the two products that a fit's curvature is solved with, to float64's rounding.
Every width runs three times after a round that isn't counted, and the widths take turns."""
from __future__ import annotations

import sys
import time

import numba
import numpy as np

from sv_pgs.code_products import CodeBlockTile

WIDTHS = (1, 2, 5, 10, 25, 36, 64, 132, 264, 800, 3200)
ROUNDING = 0.5 * np.finfo(np.float64).eps


def main() -> None:
    people, records = int(sys.argv[1]), int(sys.argv[2])
    rng = np.random.default_rng(people)
    frequencies = np.exp(rng.uniform(np.log(0.005), np.log(0.5), records))
    codes = np.empty((records, people), dtype=np.int8)
    for row, frequency in zip(codes, frequencies):
        row[:] = 127 * ((rng.random((2, people), dtype=np.float32) < frequency).sum(axis=0).astype(np.int16) - 1)
    tile = CodeBlockTile(codes, codes.mean(axis=1), codes.std(axis=1), np, 1 << 30)
    del codes
    effects, samples = rng.standard_normal((records, max(WIDTHS))), rng.standard_normal((people, max(WIDTHS)))
    print("people\trecords\tthreads\tproduct\tcolumns\tturn\tseconds\tnanoseconds a thousand codes and column", flush=True)
    for turn in range(4):
        for width in WIDTHS if turn % 2 else WIDTHS[::-1]:
            values, people_side = np.ascontiguousarray(effects[:, :width]), np.ascontiguousarray(samples[:, :width])
            image = np.zeros((people, width))
            started = time.perf_counter()
            tile.accumulate_matmat(values, image, ROUNDING)
            forward = time.perf_counter() - started
            started = time.perf_counter()
            tile.rmatmat(tile.sample_operand(people_side, ROUNDING))
            back = time.perf_counter() - started
            for product, seconds in (("X v", forward), ("X' u", back)):
                if turn:
                    print(people, records, numba.get_num_threads(), product, width, turn, f"{seconds:.5f}", f"{1e12 * seconds / (people * records * width):.4f}", sep="\t", flush=True)


if __name__ == "__main__":
    main()
