"""How much longer does a read of the genotypes take when they come from the disk?

    uv run python -m benchmarks.filed_genotypes FOLDER [--people 20000] [--records 32768] [--columns 8,32] [--rounds 2] [--natural]

The same simulated genotypes are held in memory alone and in a file of FOLDER (``sv_pgs.filed_arrays``). A read is what chains do with them, X'u and then X v for one piece of
records after another, with as many ``columns`` as chains. It is timed in turns: from memory alone, from the file while all of it is in memory, and from the file after
every byte of it was dropped, with reading ahead and without. ``--natural`` drops nothing and times the file alone, for one that is larger than the memory: then the system decides.
"""
from __future__ import annotations

import argparse
import ctypes
import mmap
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba
import numpy as np

from sv_pgs.compute_budget import usable_host_bytes
from sv_pgs.filed_arrays import _AT_ONCE, Disk, Filed
from sv_pgs.piece_sweeps import PIECE
from sv_pgs.product_statistics import BLOCK_RECORDS
from sv_pgs.shared_codes import SharedCodes
from sv_pgs.shared_rows import SharedRows
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from tests.budgets import cpu_budget

TYPES, FOUNDERS, STRETCH = 60, 2_000, 64
"""The founders' haplotypes over each stretch of records are copies of so many types."""
TOGETHER = 64
"""The people whose codes one task makes."""


@numba.njit(parallel=True, nogil=True)
def _mosaics(founders, seeds, at, switch, uncertain, codes):
    """Each person's two haplotypes copy a founder and go on to another at the rate ``switch``. A share ``uncertain`` of the codes lies between whole genotypes. ``at`` [2, people]: whom each one copies."""
    records, people = codes.shape
    for some in numba.prange(seeds.shape[0]):
        np.random.seed(seeds[some])
        for j in range(records):
            for i in range(some * TOGETHER, min((some + 1) * TOGETHER, people)):
                for which in range(2):
                    if np.random.random() < switch:
                        at[which, i] = np.random.randint(founders.shape[1])
                code = 127 * (np.int64(founders[j, at[0, i]]) + np.int64(founders[j, at[1, i]]))
                if np.random.random() < uncertain:
                    code = min(max(code + np.random.randint(-40, 41), 0), 254)
                codes[j, i] = code


def filled(people: int, records: int, held: list[SharedCodes], common: float, seed: int = 1) -> None:
    """The same genotypes of ``people`` in each of ``held``; a share ``common`` of the records has an allele that is not rare."""
    rng = np.random.default_rng(seed)
    at, types = rng.integers(0, FOUNDERS, (2, people)), rng.integers(0, TYPES, FOUNDERS)
    tile = np.empty((BLOCK_RECORDS, people), dtype=np.uint8)
    for start in range(0, records, BLOCK_RECORDS):
        count = min(BLOCK_RECORDS, records - start)
        frequency = np.where(rng.random(count) < common, rng.uniform(0.02, 0.5, count), 10.0 ** rng.uniform(-3.0, -1.7, count))
        alleles, founders = rng.random((count, TYPES)) < frequency[:, None], np.empty((count, FOUNDERS), dtype=np.uint8)
        for first in range(0, count, STRETCH):
            moved = rng.random(FOUNDERS) < 0.1
            types[moved] = rng.integers(0, TYPES, moved.sum())
            founders[first : first + STRETCH] = alleles[first : first + STRETCH][:, types]
        _mosaics(founders, rng.integers(0, 2**31, -(-people // TOGETHER)), at, 1.0 / 1_500.0, 0.01, tile[:count])
        for codes in held:
            codes.put(start, tile[:count].copy() if len(held) > 1 else tile[:count], np.arange(people))


def source_of(codes: SharedCodes) -> StoreGenotypeBlockSource:
    rows = [np.arange(start, min(start + BLOCK_RECORDS, codes.records)) for start in range(0, codes.records, BLOCK_RECORDS)]
    means = codes.sums / codes.people
    scales = np.sqrt(np.maximum(codes.squares / codes.people - means**2, 1.0))
    codes.positions = lambda own: own
    return StoreGenotypeBlockSource(codes, rows, rows, means, scales, cpu_budget(1 << 33), 1 << 26)


def one_read(source: StoreGenotypeBlockSource, left: np.ndarray) -> tuple[float, np.ndarray]:
    """Its seconds, and what it leaves of the people's columns ``left``: each piece's products move them before the next."""
    began, carried = time.perf_counter(), left.copy()
    for _number, tile in source.iter_tiles():
        rows = tile.host_codes
        for first in range(0, rows.place.size, PIECE):
            here = slice(first, first + PIECE)
            piece = SharedRows(rows.packed, rows.place[here], rows.means[here], rows.scales[here])
            piece.accumulate(piece.back(carried, None, np.float32) * (-1e-3 / rows.samples), carried)
    return time.perf_counter() - began, carried


def files(codes: SharedCodes) -> list[Filed]:
    return [part for part in vars(codes).values() if isinstance(part, Filed) and part.array.size]


def dropped(codes: SharedCodes) -> None:
    """Nothing of the files is in memory afterwards, by the system's own word for each page."""
    system, left, pages = ctypes.CDLL(None, use_errno=True), 0, 0
    for part in files(codes):
        part._memory.flush()
        part._memory.madvise(mmap.MADV_DONTNEED)
        os.posix_fadvise(part._file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        there = np.empty(-(-part.array.nbytes // mmap.PAGESIZE), dtype=np.uint8)
        if system.mincore(ctypes.c_void_p(part.array.ctypes.data), ctypes.c_size_t(part.array.nbytes), ctypes.c_void_p(there.ctypes.data)):
            raise OSError(ctypes.get_errno(), "the system doesn't say which pages are in memory")
        left, pages = left + np.count_nonzero(there & 1), pages + there.size
    if left > 0.01 * pages:
        raise SystemExit(f"{left / pages:.0%} of the files are still in memory, so nothing here would show the disk")


def from_disk() -> int:
    """The bytes that this process has had read from a disk so far."""
    return int(next(line for line in Path("/proc/self/io").read_text().splitlines() if line.startswith("read_bytes")).split()[1])


def mounted(folder: Path) -> str:
    device = os.stat(folder).st_dev
    name = f"{os.major(device)}:{os.minor(device)}"
    return next((line.split(" - ")[1].split()[0] for line in Path("/proc/self/mountinfo").read_text().splitlines() if line.split()[2] == name), "not found")


def processor() -> str:
    return next((line.split(":")[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")), platform.processor())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--people", type=int, default=20_000)
    parser.add_argument("--records", type=int, default=32_768)
    parser.add_argument("--columns", default="8,32")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--common", type=float, default=0.5)
    parser.add_argument("--natural", action="store_true")
    options = parser.parse_args()
    threads = len(os.sched_getaffinity(0))
    disk = Disk(options.folder, threads)
    print(f"# {processor()}, {threads} threads, load {os.getloadavg()[0]:.0f} of {os.cpu_count()}; the folder's disk: {mounted(options.folder)}, {usable_host_bytes() / 1e9:.0f} GB of memory free", flush=True)
    if disk.is_memory:
        raise SystemExit("this folder is memory itself, so nothing here can come from a disk")
    filed = SharedCodes(options.records, options.people, disk=disk)
    memory = None if options.natural else SharedCodes(options.records, options.people)
    began = time.perf_counter()
    filled(options.people, options.records, [filed] if memory is None else [filed, memory], options.common)
    held = filed.held
    print(f"# {options.people} people, {options.records} records: {held.codes / 1e9:.2f} GB of codes, {held.places / 1e9:.2f} GB that say where they are, made in {time.perf_counter() - began:.0f} s", flush=True)
    million, rng, ahead = 1e6 / options.records, np.random.default_rng(2), filed.ahead
    sources = {"file": source_of(filed)} | ({} if memory is None else {"memory": source_of(memory)})

    if not options.natural:
        for _again in range(2):
            dropped(filed)
            before, began = from_disk(), time.perf_counter()
            with ThreadPoolExecutor(threads) as pool:
                for part in files(filed):
                    for at in range(0, part.array.nbytes, _AT_ONCE):
                        pool.submit(part.read, at, _AT_ONCE)
            took, read = time.perf_counter() - began, from_disk() - before
            print(f"# the disk alone, {threads} threads of {_AT_ONCE >> 10} kB at a time: {read / 1e9:.2f} GB in {took:.2f} s, {read / 1e6 / took:.0f} MB/s", flush=True)

    print("columns\thow\tseconds\ts per million records\tGB from the disk", flush=True)
    for columns in map(int, options.columns.split(",")):
        left, found = rng.standard_normal((options.people, columns), dtype=np.float32), {}
        ways = ["file", "file"] if options.natural else ["memory", "in memory", "ahead", "not ahead", "not ahead", "ahead", "in memory", "memory"]
        one_read(sources["file"], left)  # compiles
        for way in ways * options.rounds:
            if way in ("ahead", "not ahead"):
                dropped(filed)
            filed.ahead = (lambda _records: None) if way == "not ahead" else ahead
            before = from_disk()
            seconds, result = one_read(sources["memory" if way == "memory" else "file"], left)
            name = {"memory": "memory alone", "in memory": "file, all in memory", "ahead": "file, dropped, read ahead", "not ahead": "file, dropped, not read ahead", "file": "file"}[way]
            print(f"{columns}\t{name}\t{seconds:.3f}\t{seconds * million:.2f}\t{(from_disk() - before) / 1e9:.2f}", flush=True)
            if not np.array_equal(found.setdefault("first", result), result):
                raise SystemExit(f"{name}: other bits than the first read")
    print(f"# the same bits in every read; {usable_host_bytes() / 1e9:.0f} GB of memory free after them", flush=True)


if __name__ == "__main__":
    main()
