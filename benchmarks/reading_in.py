"""Where does the time go between the store and a fit's first read of its genotypes, and what could the disk do?

    uv run python -m benchmarks.reading_in STORE FOLDER [--records 0] [--ways memory,file,file,memory]

STORE is a dosage store, of which the first ``--records`` count (0: all) for everybody. First its files are read as they are, after the system has dropped them, by as many
threads as there are processors: that is the disk's own speed. Then the package reads the codes from them (``StoreRowReader``), once from the disk and once more from the
system's memory, which leaves unpacking alone. Then the genotypes are brought in as a fit does it (``shared_codes``), held in memory or in a file of FOLDER, one way
after the other, with the seconds of each step. Every way has to hold the same codes.
"""
from __future__ import annotations

import argparse
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.filed_genotypes import from_disk, mounted, processor
from sv_pgs import shared_codes
from sv_pgs.dosage_store import DosageStore, StoreRowReader
from sv_pgs.shared_codes import GROUP, Disk, SharedCodes, read_together

PART = 1 << 20
STEPS = ("read", "_tally", "_write_plain", "_write_lists", "_share", "write", "the rest")
"""From the store; three passes over the codes that arrived; runs of records; to the file; and what no step names, such as copies from one array to another."""


def large_files(store: Path) -> list[Path]:
    return [path for path in sorted(store.rglob("*")) if path.is_file() and path.stat().st_size >= PART]


def dropped(paths: list[Path]) -> None:
    for path in paths:
        with path.open("rb") as file:
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def as_they_are(paths: list[Path], threads: int) -> tuple[int, float]:
    """The bytes of the files and the seconds it takes to read them."""
    files = [path.open("rb") for path in paths]
    began = time.perf_counter()
    with ThreadPoolExecutor(threads) as pool:
        asked = [pool.submit(os.pread, file.fileno(), PART, at) for file, path in zip(files, paths) for at in range(0, path.stat().st_size, PART)]
        read = sum(len(part.result()) for part in asked)
    seconds = time.perf_counter() - began
    for file in files:
        file.close()
    return read, seconds


def unpacked(store: DosageStore, records: int) -> float:
    """The seconds in which the package reads the codes and does nothing with them."""
    reader, piece = StoreRowReader(store), read_together(store, records)
    tile, began = np.empty((piece, store.n_samples), np.uint8), time.perf_counter()
    for start in range(0, records, piece):
        reader.read(np.arange(start, min(start + piece, records)), tile)
    return time.perf_counter() - began


def brought_in(store: DosageStore, records: int, disk: Disk | None) -> tuple[SharedCodes, float, Counter]:
    """The genotypes as a fit holds them, the seconds, and those of each of ``STEPS``."""
    spent, launch, read, write = Counter(), shared_codes.launch, StoreRowReader.read, Disk.write

    def timed(name: str, work, *arguments):
        began = time.perf_counter()
        result = work(*arguments)
        spent[name] += time.perf_counter() - began
        return result

    shared_codes.launch = lambda kernel, *arguments: timed(kernel.__name__, launch, kernel, *arguments)
    StoreRowReader.read = lambda *arguments: timed("read", read, *arguments)
    Disk.write = lambda *arguments: timed("write", write, *arguments)
    try:
        began, codes = time.perf_counter(), SharedCodes(records, store.n_samples, disk=disk)
        shared_codes._fill(codes, store, np.arange(records), np.arange(store.n_samples))
        seconds = time.perf_counter() - began
    finally:
        shared_codes.launch, StoreRowReader.read, Disk.write = launch, read, write
    spent["the rest"] = seconds - sum(spent.values())
    return codes, seconds, spent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("store", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--records", type=int, default=0)
    parser.add_argument("--ways", default="memory,file,file,memory")
    options = parser.parse_args()
    threads, store, paths = len(os.sched_getaffinity(0)), DosageStore.open(options.store), large_files(options.store)
    records = min(options.records or store.n_variants, store.n_variants)
    million = 1e6 / records
    print(f"# {processor()}, {threads} threads, load {os.getloadavg()[0]:.0f} of {os.cpu_count()}; {store.n_samples} people, {records} of {store.n_variants} records", flush=True)
    print(f"# the store's disk: {mounted(options.store)}, the folder's: {mounted(options.folder)}", flush=True)
    for _again in range(2):
        dropped(paths)
        before = from_disk()
        read, seconds = as_they_are(paths, threads)
        print(f"# the store's files as they are: {read / 1e9:.2f} GB in {seconds:.2f} s, {read / 1e6 / seconds:.0f} MB/s, {(from_disk() - before) / 1e9:.2f} GB of them from the disk", flush=True)
    brought_in(store, min(2 * GROUP, records), Disk(options.folder, threads))  # compiles
    for name, drop in (("from the disk", True), ("from the system's memory", False)):
        if drop:
            dropped(paths)
        seconds = unpacked(store, records)
        print(f"# the codes unpacked, {name}: {seconds:.1f} s, {seconds * million:.1f} per million records", flush=True)
    print("\t".join(("held in", "seconds", "per million records", *STEPS, "GB of codes", "load")), flush=True)
    first = None
    for way in options.ways.split(","):
        codes, seconds, spent = brought_in(store, records, Disk(options.folder, threads) if way == "file" else None)
        steps = "\t".join(f"{spent.pop(step, 0.0):.1f}" for step in STEPS)
        print(f"{way}\t{seconds:.1f}\t{seconds * million:.1f}\t{steps}\t{codes.held.codes / 1e9:.2f}\t{os.getloadavg()[0]:.0f}", flush=True)
        if spent:
            raise SystemExit(f"steps without a column: {sorted(spent)}")
        first = codes if first is None else first
        for name, mine, theirs in zip(codes.arrays._fields, codes.arrays, first.arrays):
            if not np.array_equal(mine, theirs):
                raise SystemExit(f"{way}: other codes than the first way holds, in {name}")
        del codes
    print("# the same codes each way", flush=True)


if __name__ == "__main__":
    main()
