"""Where does the time go between the store and a fit's first sweep, and what could the disk do?

    uv run python -m benchmarks.reading_in STORE FOLDER [--records 0] [--ways memory,file,file,memory] [--seeds 0]

STORE is a dosage store, of which the first ``--records`` count (0: all) for everybody. First its files are read as they are, after the system has dropped them, by as many
threads as there are processors: that is the disk's own speed. Then the package reads the codes from them (``StoreRowReader``), once from the disk and once more from the
system's memory, which leaves unpacking alone. Then the genotypes are brought in as a fit does it (``shared_codes``), held in memory or in a file of FOLDER, one way
after the other, with the seconds of each step. Every way has to hold the same codes, whose arrays' sizes follow. Last come the other steps before the first sweep: the store's fingerprint, the guess of
the genotypes' size, their copy for a restart, written and read back from the disk, and Stage 0, of a group of traits and of one trait with ten covariates, each with the
seconds of all its threads together and the kernels and functions of Python that took the most of it.
With ``--seeds`` nothing is timed: it shows how far the two sums that a fit starts from move with the seed of Stage 0's random columns.
"""
from __future__ import annotations

import argparse
import cProfile
import os
import pstats
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

import numpy as np

from benchmarks.filed_genotypes import from_disk, mounted, processor
from sv_pgs import shared_codes, shared_rows
from sv_pgs.dosage_store import DosageStore, StoreRowReader
from sv_pgs.finished import Unit, tree_digest
from sv_pgs.shared_codes import GROUP, Disk, SharedCodes, TrainingCodes, held_bytes, read_together
from sv_pgs.store_block_source import compute_product_statistics
from tests.budgets import cpu_budget

PART = 1 << 20
STEPS = ("finish", "_tally", "_write_plain", "_write_lists", "_share", "_close_up", "write", "the rest")
"""Waiting for the store, whose next records are read during the other steps; three passes over the codes that arrived; runs of records, made and put in their place; to the file; and what no step names, such as copies from one array to another."""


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


@contextmanager
def timed(*places: tuple[ModuleType | type, str]) -> Iterator[Counter]:
    """The seconds of the calls of each of these functions meanwhile, those of ``launch`` by the kernel it launches."""
    spent, own = Counter(), [getattr(place, name) for place, name in places]

    def watched(name: str, work: Callable) -> Callable:
        def call(*arguments: Any) -> Any:
            began = time.perf_counter()
            result = work(*arguments)
            spent[arguments[0].__name__ if name == "launch" else name] += time.perf_counter() - began
            return result

        return call

    for (place, name), work in zip(places, own):
        setattr(place, name, watched(name, work))
    try:
        yield spent
    finally:
        for (place, name), work in zip(places, own):
            setattr(place, name, work)


def brought_in(store: DosageStore, records: int, folder: Path | None, threads: int) -> tuple[SharedCodes, float, Counter]:
    """The genotypes as a fit holds them, in memory or in files of ``folder`` that have no name afterwards, the seconds, and those of each of ``STEPS``."""
    with TemporaryDirectory(dir=folder) as own, timed((shared_codes, "launch"), (shared_codes, "finish"), (Disk, "write")) as spent:
        began, codes = time.perf_counter(), SharedCodes(records, store.n_samples, disk=None if folder is None else Disk(Path(own), threads))
        shared_codes._fill(codes, store, np.arange(records), np.arange(store.n_samples))
        seconds = time.perf_counter() - began
    spent["the rest"] = seconds - sum(spent.values())
    return codes, seconds, spent


def other_steps(store: DosageStore, records: int, threads: int, folder: Path) -> None:
    """The fit's other steps before its first sweep, and what takes the most of each. Of a function of Python it is its own time, that of the kernels it calls among it."""
    rng, rows, people = np.random.default_rng(1), np.arange(records), np.arange(store.n_samples)
    ones, budget, unit = np.ones((people.size, 1)), cpu_budget(cpu_threads=threads), Unit(folder / "kept", {})
    covariates, trait = np.column_stack([ones, rng.standard_normal((people.size, 10))]), rng.standard_normal((people.size, 1))

    def read_back() -> None:
        dropped(large_files(unit.place))
        TrainingCodes(store, rows, people, unit)

    codes = TrainingCodes(store, rows, people, unit)
    writing = [thread for thread in threading.enumerate() if thread.name == "keeping-genotypes"]  # none where so few are there already
    steps: dict[str, Callable[[], Any]] = {
        "written for a restart": lambda: [writer.join() for writer in writing],
        "read back after a stop": read_back,
        "the store's fingerprint": lambda: tree_digest(store.root),
        "the size judged": lambda: held_bytes(store, rows, people),
        "Stage 0 of a group": lambda: compute_product_statistics(store, codes, ones, np.zeros((people.size, 0)), 1, budget, budget.host_bytes // 2),
        "Stage 0 of a trait": lambda: compute_product_statistics(store, codes, covariates, trait, 1, budget, budget.host_bytes // 2),
    }
    print("\t".join(("step", "seconds", "per million records", "of all threads", "of it", "load")), flush=True)
    for name, work in steps.items():
        with timed((shared_codes, "launch"), (shared_rows, "launch"), (shared_codes, "finish")) as kernels:
            profile, began, busy = cProfile.Profile(), time.perf_counter(), time.process_time()
            profile.runcall(work)
            seconds, busy = time.perf_counter() - began, time.process_time() - busy
        own = {f"{Path(file).name}:{line} {function}": taken for (file, line, function), (_calls, _all, taken, *_rest) in pstats.Stats(profile).stats.items()}
        dearest = ", ".join(f"{what} {taken:.1f}" for found in (kernels, Counter(own)) for what, taken in found.most_common(8) if taken > 0.02 * seconds)
        print(f"{name}\t{seconds:.1f}\t{seconds * 1e6 / records:.1f}\t{busy:.1f}\t{dearest}\t{os.getloadavg()[0]:.0f}", flush=True)


def with_other_seeds(store: DosageStore, records: int, threads: int, seeds: int) -> None:
    """The sums of the columns' sizes, plain and weighted by the records' variances, for each seed, against their mean over all of them."""
    rng, people = np.random.default_rng(0), store.n_samples
    codes, budget = TrainingCodes(store, np.arange(records), np.arange(people)), cpu_budget(cpu_threads=threads)
    covariates, trait = np.column_stack([np.ones(people), rng.standard_normal((people, 10))]), rng.standard_normal((people, 1))

    def sums(seed: int) -> np.ndarray:
        found = compute_product_statistics(store, codes, covariates, trait, seed, budget, budget.host_bytes // 2)
        weights = np.bincount(found.ties.group, np.square(found.scales), found.ties.group_count)
        return np.array([found.square_columns.sum(), weights @ found.square_columns])

    found = np.array([sums(seed) for seed in range(1, seeds + 1)])
    print("seed\tsum\tweighted sum\n" + "\n".join(f"{seed}\t{plain:+.2%}\t{weighted:+.2%}" for seed, (plain, weighted) in enumerate(found / found.mean(axis=0) - 1, 1)))
    print(f"# off from their mean; {people} people, {records} records", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("store", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--records", type=int, default=0)
    parser.add_argument("--ways", default="memory,file,file,memory")
    parser.add_argument("--seeds", type=int, default=0)
    options = parser.parse_args()
    threads, store, paths = len(os.sched_getaffinity(0)), DosageStore.open(options.store), large_files(options.store)
    records = min(options.records or store.n_variants, store.n_variants)
    million = 1e6 / records
    if options.seeds:
        with_other_seeds(store, records, threads, options.seeds)
        return
    print(f"# {processor()}, {threads} threads, load {os.getloadavg()[0]:.0f} of {os.cpu_count()}; {store.n_samples} people, {records} of {store.n_variants} records", flush=True)
    print(f"# the store's disk: {mounted(options.store)}, the folder's: {mounted(options.folder)}", flush=True)
    for _again in range(2):
        dropped(paths)
        before = from_disk()
        read, seconds = as_they_are(paths, threads)
        print(f"# the store's files as they are: {read / 1e9:.2f} GB in {seconds:.2f} s, {read / 1e6 / seconds:.0f} MB/s, {(from_disk() - before) / 1e9:.2f} GB of them from the disk", flush=True)
    brought_in(store, min(2 * GROUP, records), options.folder, threads)  # compiles
    for name, drop in (("from the disk", True), ("from the system's memory", False)):
        if drop:
            dropped(paths)
        seconds = unpacked(store, records)
        print(f"# the codes unpacked, {name}: {seconds:.1f} s, {seconds * million:.1f} per million records", flush=True)
    print("\t".join(("held in", "seconds", "per million records", *STEPS, "GB of codes", "load")), flush=True)
    first = None
    for way in options.ways.split(","):
        codes, seconds, spent = brought_in(store, records, options.folder if way == "file" else None, threads)
        steps = "\t".join(f"{spent.pop(step, 0.0):.1f}" for step in STEPS)
        print(f"{way}\t{seconds:.1f}\t{seconds * million:.1f}\t{steps}\t{codes.held.codes / 1e9:.2f}\t{os.getloadavg()[0]:.0f}", flush=True)
        if spent:
            raise SystemExit(f"steps without a column: {sorted(spent)}")
        first = codes if first is None else first
        for name, mine, theirs in zip(codes.arrays._fields, codes.arrays, first.arrays):
            if not np.array_equal(mine, theirs):
                raise SystemExit(f"{way}: other codes than the first way holds, in {name}")
        del codes
    taken = {name: getattr(first.arrays, name).nbytes for name in ("near", "split", "rows", "table", "person", "code", "plain")}
    print("# the same codes each way. GB per million records: " + ", ".join(f"{name} {size * million / 1e9:.3f}" for name, size in taken.items())
          + f", places {first.held.places * million / 1e9:.3f}", flush=True)
    other_steps(store, records, threads, options.folder)


if __name__ == "__main__":
    main()
