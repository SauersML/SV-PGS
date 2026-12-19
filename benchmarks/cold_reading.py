"""Does asking the disk for the coming groups make a cold read faster? STORE is the only argument."""
import os, resource, statistics, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numba, numpy
from benchmarks.machine import processor
from sv_pgs import shared_codes
from sv_pgs.code_arrays import _pread_exact, scratch
from sv_pgs.dosage_store import DosageStore, StoreRowReader

GROUP, threads = shared_codes.GROUP, len(os.sched_getaffinity(0))
numba.set_num_threads(threads)
store = DosageStore.open(Path(sys.argv[1]))
people = numpy.arange(store.n_samples)
count = (store.n_variants - 8192) // 9 // GROUP * GROUP


def places(start, stop):
    """(descriptor, first byte, end) of the frames that hold the records from start to stop."""
    for chromosome, first, last, _ in store._chromosome_pieces(start, stop):
        for half in store._arrays:
            array = half[chromosome]
            rows = array.layout.inner_rows
            for index, low, high in array.shard_pieces(first, last):
                shard, one, end = array._shard(index), low // rows, -(-high // rows) - 1
                yield shard.descriptor, int(shard.chunk_offsets[one]), int(shard.chunk_offsets[end] + shard.chunk_sizes[end])


def advise(start, stop, advice):
    for descriptor, first, end in places(start, stop):
        os.posix_fadvise(descriptor, first, end - first, advice)


class Ahead(StoreRowReader):
    stop = 0

    def fill(self, rows, out):
        low = int(rows[0]) + threads * GROUP
        if low < Ahead.stop:
            advise(low, min(low + GROUP, Ahead.stop), os.POSIX_FADV_WILLNEED)
        super().fill(rows, out)


def raw(start):
    def one(low):
        for descriptor, first, end in places(low, min(low + GROUP, start + count)):
            _pread_exact(descriptor, [memoryview(scratch("raw", end - first))], first)

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(one, range(start, start + count, GROUP)))


def packed(reader):
    def run(start, records=count):
        Ahead.stop = start + records
        shared_codes.StoreRowReader = reader
        codes = shared_codes.SharedCodes(records, store.n_samples)
        shared_codes._fill(codes, store, numpy.arange(start, start + records), people)

    return run


def timed(run, start):
    used, began = resource.getrusage(resource.RUSAGE_SELF), time.perf_counter()
    run(start)
    seconds, after = time.perf_counter() - began, resource.getrusage(resource.RUSAGE_SELF)
    return seconds, (after.ru_utime + after.ru_stime - used.ru_utime - used.ru_stime) / seconds


print("#", processor(), threads, "threads, load", round(os.getloadavg()[0]), "of", os.cpu_count(), "; people", store.n_samples, "; records a turn", count, flush=True)
ways = {"disk alone": raw, "as it is": packed(StoreRowReader), "read ahead": packed(Ahead)}
packed(StoreRowReader)(store.n_variants - 8192, 8192)  # compiles
advise(0, store.n_variants, os.POSIX_FADV_DONTNEED)
found = {}
print("way\tGB\tcold s\tcold GB/s\tbusy\twarm s\tbusy\tload", flush=True)
for turn in range(3):
    names = list(ways)
    for place, name in enumerate(names[turn:] + names[:turn]):
        start = (3 * turn + place) * count
        size = sum(end - first for _, first, end in places(start, start + count)) / 1e9
        (cold, busy), (warm, busy_warm) = timed(ways[name], start), timed(ways[name], start)
        advise(start, start + count, os.POSIX_FADV_DONTNEED)
        found.setdefault(name, []).append((cold, warm))
        print(f"{name}\t{size:.2f}\t{cold:.2f}\t{size / cold:.2f}\t{busy:.1f}\t{warm:.2f}\t{busy_warm:.1f}\t{os.getloadavg()[0]:.0f}", flush=True)
for which, label in enumerate(("cold", "warm")):
    ratios = [numpy.log(a[which] / b[which]) for a, b in zip(found["read ahead"], found["as it is"])]
    print(label, "medians", *(f"{name} {statistics.median(pair[which] for pair in pairs):.2f}" for name, pairs in found.items()), sep="; ")
    print(f"{label}: read ahead against as it is {numpy.expm1(numpy.mean(ratios)):+.1%}, standard error {numpy.std(ratios, ddof=1) / 3 ** 0.5:.1%}")
