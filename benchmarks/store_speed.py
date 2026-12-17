"""How fast a store's dosage codes come into memory, a byte each, from the disk and from the system's cache.

    python -m benchmarks.store_speed codes CODES.npy FOLDER [--records 16384] [--gigabytes 100] [--threads 16]
    python -m benchmarks.store_speed store STORE [--gigabytes 100] [--threads 16]

``codes`` writes the first records of a file of codes [records, people] as both kinds of array a store can have, over and over
up to ``--gigabytes``. It reads each back three times after the system's cache has let go of it and three times straight on,
from the cache where the file fits there, and deletes it. ``store`` reads a store that is there from its first record on and
prints the speed of every tenth of it. GB are 10^9 decoded bytes.
"""
from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from sv_pgs.dosage_store import DEFAULT_INNER_CHUNK_ROWS, CodeArray, dosage_array_directory, read_manifest, write_half_codes

TILE = 1024


def forget(folders: Iterable[Path]) -> None:
    """Ask the system to drop the files under ``folders`` from its cache."""
    for folder in folders:
        for path in folder.rglob("*"):
            if path.is_file():
                with open(path, "rb") as file:
                    os.fsync(file.fileno())
                    os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def read(arrays: list[CodeArray], pool: ThreadPoolExecutor, held: np.ndarray, first: int, last: int) -> None:
    """The records first to last into ``held``, one inner chunk a task."""
    def task(start: int) -> None:
        stop, column = min(start + DEFAULT_INNER_CHUNK_ROWS, last), 0
        for array in arrays:
            people = array.layout.sample_count
            array.read_rows_into(start, stop, held[start - first : stop - first, column : column + people])
            column += people

    list(pool.map(task, range(first, last, DEFAULT_INNER_CHUNK_ROWS)))


def pass_over(arrays: list[CodeArray], records: int, threads: int, held: np.ndarray) -> float:
    """Seconds to read ``records`` records, TILE of them at a time into the same memory."""
    with ThreadPoolExecutor(threads) as pool:
        begun = time.perf_counter()
        for first in range(0, records, TILE):
            read(arrays, pool, held, first, min(records, first + TILE))
        return time.perf_counter() - begun


def codes(path: Path, folder: Path, records: int, gigabytes: float, threads: int) -> None:
    source = np.array(np.load(path, mmap_mode="r")[:records])
    people = source.shape[1]
    records = max(source.shape[0], int(gigabytes * 1e9 / people))
    entries, last_tile = records * people, (records - 1) // TILE * TILE

    def tile(first: int) -> np.ndarray:
        return source[np.arange(first, min(records, first + TILE)) % source.shape[0]]

    held = np.zeros((TILE, people), np.uint8)
    print(f"{records} records, {source.shape[0]} of them different, {people} people, {np.mean(~np.isin(source[::16], (0, 127, 254))):.4f} of the codes not whole, {threads} threads, in {folder}", flush=True)
    for codec in ("raw", "zstd"):
        root = Path(tempfile.mkdtemp(prefix=f"{codec}.", dir=folder))
        begun = time.perf_counter()
        write_half_codes(root, 0, "chr1", records, people, map(tile, range(0, records, TILE)), codec=codec)
        written = time.perf_counter() - begun
        size = sum(file.stat().st_size for file in root.rglob("*") if file.is_file())
        print(f"WRITTEN\t{codec}\t{entries / written / 1e9:.2f} GB/s\t{size / entries:.3f} bytes an entry\t{size / records / 1e3:.1f} GB per million records", flush=True)
        array = CodeArray(dosage_array_directory(root, 0, "chr1"))
        for cold in (True, True, True, False, False, False):
            if cold:
                forget([root])
            taken = pass_over([array], records, threads, held)
            print(f"READ\t{codec}\t{'let go' if cold else 'straight on'}\t{entries / taken / 1e9:.2f} GB/s\t{1e6 / records * taken:.0f} s per million records", flush=True)
        if not np.array_equal(held[: records - last_tile], tile(last_tile)):
            raise SystemExit(f"{codec} gave other codes back")
        array.close()
        shutil.rmtree(root)


def store(root: Path, gigabytes: float, threads: int) -> None:
    manifest = read_manifest(root)
    chromosome, count, people = manifest["chromosomes"][0], manifest["record_counts"][0], sum(manifest["half_sample_counts"])
    folders = [dosage_array_directory(root, half, chromosome) for half in range(len(manifest["half_sample_counts"]))]
    arrays, held = [CodeArray(folder) for folder in folders], np.zeros((TILE, people), np.uint8)
    forget(folders)
    tiles = min(count // TILE, int(gigabytes * 1e9 / held.size))
    print(f"{arrays[0].layout.codec}, {count} records, {people} people, {threads} threads; memory {os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') / 1e9:.0f} GB", flush=True)
    with ThreadPoolExecutor(threads) as pool:
        for part in np.array_split(np.arange(tiles), 10):
            begun = time.perf_counter()
            for tile in part.tolist():
                read(arrays, pool, held, tile * TILE, (tile + 1) * TILE)
            taken = time.perf_counter() - begun
            print(f"READ\t{part.size * held.size / 1e9:.1f} GB\t{part.size * held.size / taken / 1e9:.2f} GB/s\t{1e6 / (part.size * TILE) * taken:.0f} s per million records", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("codes")
    first.add_argument("path", type=Path)
    first.add_argument("folder", type=Path)
    first.add_argument("--records", type=int, default=16_384)
    first.add_argument("--gigabytes", type=float, default=0, help="repeat the records up to this size")
    second = commands.add_parser("store")
    second.add_argument("root", type=Path)
    second.add_argument("--gigabytes", type=float, default=100)
    for command in (first, second):
        command.add_argument("--threads", type=int, default=len(os.sched_getaffinity(0)))
    args = parser.parse_args()
    if args.command == "codes":
        codes(args.path, args.folder, args.records, args.gigabytes, args.threads)
    else:
        store(args.root, args.gigabytes, args.threads)


if __name__ == "__main__":
    main()
