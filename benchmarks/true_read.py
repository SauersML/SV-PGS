"""One true read of genotypes that lie in memory, X'R and X B in one pass, from each form they could lie in.

    python -m benchmarks.true_read COHORT [--data dense] [--records 8192] [--copies 4] [--columns 1 100]

The forms are ``sv_pgs.packed_codes`` ("packed"), the store's zstd chunks unpacked to a byte per entry, once for both products and
as many records at a time as give each thread one chunk ("zstd"), and the bytes themselves ("bytes"). The records are repeated
``--copies`` times, so no form fits in the processor's cache. Every form is timed there and back again, and all products must
agree. Packing is timed for everybody and for four people of five, as a fit's training people are.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba
import numpy as np
import zstandard

from benchmarks.stored_size import CODES, case, histograms
from sv_pgs.dosage_store import DEFAULT_INNER_CHUNK_ROWS as CHUNK, ZSTD_LEVEL
from sv_pgs.host_kernels import HostCodes, one_processor_free
from sv_pgs.packed_codes import PackedCodes, PackedRows


def packed(codes: np.ndarray, people: np.ndarray, copies: int) -> tuple[PackedCodes, float]:
    """The codes of ``people``, ``copies`` times one after the other, and the seconds that took."""
    records = codes.shape[0]
    form = PackedCodes(copies * records, people.size)
    begun = time.perf_counter()
    for copy in range(copies):
        form.put(copy * records, codes, people)
    return form, time.perf_counter() - begun


def as_packed(rows: PackedRows, left: np.ndarray, right: np.ndarray):
    """The products of one true read and the seconds of unpacking, of X'left and of X right."""
    begun = time.perf_counter()
    out = rows.back(left)
    between = time.perf_counter()
    image = np.zeros_like(left)
    rows.accumulate(right, image)
    return out, image, (0.0, between - begun, time.perf_counter() - between)


def as_bytes(unpack, piece: int, known, left: np.ndarray, right: np.ndarray):
    """The same by way of bytes: ``unpack(first, last, held)`` gives the signed codes of those records, in ``held`` or where they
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
    once = np.array(case(args.cohort, args.data)[0][: args.records])
    once = once[once.max(axis=1) > once.min(axis=1)]
    records, people = args.copies * once.shape[0], once.shape[1]
    threads, million, whole, counts = numba.get_num_threads(), 1e6 / records, np.arange(CODES), histograms(once)
    sums = counts @ whole
    mean, scale = (np.tile(values, args.copies) for values in (sums / people - 127, np.sqrt(people * (counts @ whole**2) - sums**2) / people))

    packed(once[:CHUNK], np.arange(people), 1)  # compiles
    some = np.sort(np.random.default_rng(2).permutation(people)[: 4 * people // 5])
    for name, chosen in (("four people of five", some), ("everybody", np.arange(people))):
        form, taken = packed(once, chosen, args.copies)
        print(f"{args.data}\tpacking {name}\t{taken * million:.1f} s per million records\t{form.nbytes * million / 1e9:.2f} GB per million\tkinds "
              + " ".join(f"{kind}: {np.mean(form.kind == kind):.2f}" for kind in np.unique(form.kind)), flush=True)
        if not np.array_equal(form.codes(np.arange(records - 512, records)), once[-512:, chosen]):
            raise SystemExit("other codes came back")
    rows = form.rows(np.arange(records), mean, scale)

    signed = np.tile((once - np.uint8(127)).view(np.int8), (args.copies, 1))
    known = mean, scale, HostCodes(signed, people, mean, scale).carriers
    with ThreadPoolExecutor(threads) as pool:
        frames = list(pool.map(lambda first: zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(np.ascontiguousarray(signed[first : first + CHUNK])), range(0, records, CHUNK)))

        def from_zstd(first: int, last: int, held: np.ndarray) -> np.ndarray:
            def chunk(start: int) -> None:
                part = memoryview(held[start - first : start - first + CHUNK]).cast("B")
                if zstandard.ZstdDecompressor().stream_reader(frames[start // CHUNK]).readinto(part) != part.nbytes:
                    raise ValueError(f"the chunk of record {start} is short")

            list(pool.map(chunk, range(first, last, CHUNK)))
            return held

        print(f"{args.data}: {records} records, {args.copies} times the same {once.shape[0]}, {people} people, {threads} threads; GB per million records in memory: "
              f"packed {form.nbytes * million / 1e9:.1f}, zstd {sum(map(len, frames)) * million / 1e9:.1f}, bytes {people / 1e3:.1f}", flush=True)
        forms = {
            "packed": lambda left, right: as_packed(rows, left, right),
            "zstd": lambda left, right: as_bytes(from_zstd, CHUNK * threads, known, left, right),
            "bytes": lambda left, right: as_bytes(lambda first, last, _held: signed[first:last], records, known, left, right),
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
