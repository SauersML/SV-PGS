"""One true read of genotypes that lie in memory, X'R and X B in one pass, from each form they could lie in.

    python -m benchmarks.true_read COHORT [--data dense] [--records 8192] [--copies 4] [--columns 1 100]

The forms are the packed rows of ``benchmarks.packed_rows`` multiplied as they are ("packed"), the same rows unpacked to a byte per
entry ("packed to bytes"), the store's zstd chunks unpacked the same way ("zstd to bytes"), and the bytes themselves ("bytes"). What
is unpacked is unpacked once for both products, as many records at a time as give each thread one chunk. The records are repeated
``--copies`` times, so no form fits in the processor's cache. Every form is timed there and back again, and all products must agree.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba
import numpy as np
import zstandard

from benchmarks.packed_rows import Packed, _codes, pack
from benchmarks.stored_size import CODES, WHOLE, case, histograms
from sv_pgs.dosage_store import DEFAULT_INNER_CHUNK_ROWS as CHUNK, ZSTD_LEVEL
from sv_pgs.host_kernels import HostCodes, launch, one_processor_free


def as_packed(packed: Packed, left: np.ndarray, right: np.ndarray):
    """The products of one true read and the seconds of unpacking, of X'left and of X right."""
    begun = time.perf_counter()
    out = packed.back(left)
    between = time.perf_counter()
    image = np.zeros_like(left)
    packed.accumulate(right, image)
    return out, image, (0.0, between - begun, time.perf_counter() - between)


def as_bytes(unpack, piece: int, known, left: np.ndarray, right: np.ndarray):
    """The same by way of bytes: ``unpack(first, last, held)`` gives the centred codes of those records, in ``held`` or where they
    lie. ``known``: each record's mean, scale and number of carriers."""
    mean, scale, carriers = known
    out, image, held = np.empty_like(right), np.zeros_like(left), np.zeros((piece, left.shape[0]), np.int8)
    taken = np.zeros(3)
    for first in range(0, mean.size, piece):
        last = min(mean.size, first + piece)
        marks = [time.perf_counter()]
        block = HostCodes(unpack(first, last, held[: last - first]), left.shape[0], mean[first:last], scale[first:last])
        block.carriers = carriers[first:last]
        marks.append(time.perf_counter())
        out[first:last] = block.back(left)
        marks.append(time.perf_counter())
        block.accumulate(right[first:last], image)
        marks.append(time.perf_counter())
        taken += np.diff(marks)
    return out, image, taken


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cohort", type=Path)
    parser.add_argument("--data", default="dense", choices=("dense", "sparse", "called"))
    parser.add_argument("--records", type=int, default=8192)
    parser.add_argument("--copies", type=int, default=4)
    parser.add_argument("--columns", type=int, nargs="+", default=[1, 100])
    args = parser.parse_args()
    codes = case(args.cohort, args.data)[0][: args.records]
    codes = np.tile(codes[codes.max(axis=1) > codes.min(axis=1)], (args.copies, 1))
    (records, people), threads, million = codes.shape, numba.get_num_threads(), 1e6 / codes.shape[0]
    counts, whole = histograms(codes), np.arange(CODES)
    rows, sums = pack(codes, counts), counts @ whole
    mean, scale = sums / people, np.sqrt(people * (counts @ whole**2) - sums**2) / people
    packed = Packed(rows, (np.column_stack([np.tile(WHOLE, (records, 1)), rows.base]) - mean[:, None]) / scale[:, None], people)
    centred = (codes - np.uint8(127)).view(np.int8)
    known = mean - 127, scale, HostCodes(centred, people, mean - 127, scale).carriers

    with ThreadPoolExecutor(threads) as pool:
        starts = range(0, records, CHUNK)
        frames = list(pool.map(lambda first: zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(codes[first : first + CHUNK]), starts))

        def from_rows(first: int, last: int, held: np.ndarray) -> np.ndarray:
            launch(_codes, rows.data, rows.words, rows.kind[first:last], rows.base[first:last], rows.first[first : last + 1], rows.lists[first : last + 1], held.view(np.uint8))
            list(pool.map(centre, np.array_split(held.view(np.uint8), threads)))
            return held

        def centre(part: np.ndarray) -> None:
            np.subtract(part, 127, out=part)

        def from_zstd(first: int, last: int, held: np.ndarray) -> np.ndarray:
            def chunk(start: int) -> None:
                part = held[start - first : start - first + CHUNK].view(np.uint8)
                if zstandard.ZstdDecompressor().stream_reader(frames[start // CHUNK]).readinto(memoryview(part).cast("B")) != part.nbytes:
                    raise ValueError(f"the chunk of record {start} is short")
                centre(part)

            list(pool.map(chunk, range(first, last, CHUNK)))
            return held

        for name, unpack in (("packed to bytes", from_rows), ("zstd to bytes", from_zstd)):
            held = np.zeros((CHUNK * threads, people), np.int8)
            for first in range(0, records, len(held)):
                last = min(records, first + len(held))
                if not np.array_equal(unpack(first, last, held[: last - first]), centred[first:last]):
                    raise SystemExit(f"{name}: other codes came back")
        sizes = {"packed": rows.data.size, "packed to bytes": rows.data.size, "zstd to bytes": sum(map(len, frames)), "bytes": codes.size}
        del codes, held
        print(f"{args.data}: {records} records, {args.copies} times the same {records // args.copies}, {people} people, {threads} threads; GB per million records in memory: "
              + ", ".join(f"{name} {size * million / 1e9:.1f}" for name, size in sizes.items() if name != "packed to bytes"), flush=True)
        forms = {
            "packed": lambda left, right: as_packed(packed, left, right),
            "packed to bytes": lambda left, right: as_bytes(from_rows, CHUNK * threads, known, left, right),
            "zstd to bytes": lambda left, right: as_bytes(from_zstd, CHUNK * threads, known, left, right),
            "bytes": lambda left, right: as_bytes(lambda first, last, _held: centred[first:last], records, known, left, right),
        }
        rng = np.random.default_rng(1)
        print("form\tcolumns\tseconds per million records\tunpacking\tX'R\tX B")
        for columns in args.columns:
            left, right = rng.standard_normal((people, columns)), rng.standard_normal((records, columns))
            expected = forms["bytes"](left, right)[:2]
            for turn, name in enumerate((*forms, *forms, *reversed(forms))):
                *products, taken = forms[name](left, right)
                apart = max(np.abs(one - other).max() / np.abs(other).max() for one, other in zip(products, expected))
                if apart > 1e-9:
                    raise SystemExit(f"{name}, {columns} columns: the products are off by {apart:.1e} of their largest")
                if turn >= len(forms):  # the first round compiles
                    print("\t".join([name, str(columns), *(f"{seconds * million:.1f}" for seconds in (sum(taken), *taken))]), flush=True)


if __name__ == "__main__":
    with one_processor_free():
        main()
