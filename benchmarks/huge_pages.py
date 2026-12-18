"""How long does a whole read take when the genotypes lie in huge pages, or are kept from them? STORE is the only argument."""
import mmap, os, statistics, sys, time
from pathlib import Path
import numpy as np
from benchmarks import filed_genotypes as made
from benchmarks.machine import processor
from sv_pgs.dosage_store import DosageStore
from sv_pgs.dual_solve import StreamedDualSource
from sv_pgs.shared_codes import Growing, SharedCodes, _fill

records, rounds, large = 65536, 14, 1 << 21
threads = len(os.sched_getaffinity(0))
store = DosageStore.open(Path(sys.argv[1]))
print("#", processor(), threads, "threads, load", round(os.getloadavg()[0]), "of", os.cpu_count(), flush=True)


def huge():
    return sum(int(line.split()[1]) for line in Path("/proc/self/smaps_rollup").read_text().splitlines() if line.startswith("AnonHugePages")) / 1e6


def moved(codes, advice):
    """Every array of the codes at a place of its own that begins with a huge page."""
    for part in vars(codes).values():
        if isinstance(part, Growing) and part.array.size:
            old = part.array
            memory = mmap.mmap(-1, old.nbytes + 2 * large, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            memory.madvise(advice)
            start = -np.frombuffer(memory, np.uint8).ctypes.data % large
            new = np.frombuffer(memory, dtype=old.dtype, count=old.size, offset=start)
            new[:] = old
            part._array, part._memory = new, memory


held, chains, before = {}, {}, huge()
for name, advice in (("as it is", None), ("huge", mmap.MADV_HUGEPAGE), ("small", mmap.MADV_NOHUGEPAGE)):
    codes = held[name] = SharedCodes(records, store.n_samples)
    _fill(codes, store, np.arange(records), np.arange(store.n_samples))
    began = huge()
    if advice is not None:
        moved(codes, advice)
    codes.arrays
    print("#", name, round(codes.held.codes / 1e9, 3), "GB of codes, of the new place in huge pages:", round(huge() - began, 3), "GB", flush=True)
noise = np.ones(4 * made.CHAINS)
for name, codes in held.items():
    chains[name] = made.chains_of(StreamedDualSource(made.source_of(codes)), 4)
    chains[name].read(noise)
found, last = {name: [] for name in chains}, {}
for turn in range(rounds):
    order = list(chains)[turn % 3 :] + list(chains)[: turn % 3]
    for name in (*order, *reversed(order)):
        began = time.perf_counter()
        last[name] = chains[name].read(noise)
        found[name].append(time.perf_counter() - began)
if any(not np.array_equal(last[name], last["huge"]) for name in last):
    raise SystemExit("other bits")
for name, seconds in found.items():
    print(name, "seconds", *(f"{s:.3f}" for s in seconds))
    ratios = [np.log(sum(seconds[2 * k : 2 * k + 2]) / sum(found["as it is"][2 * k : 2 * k + 2])) for k in range(rounds)]
    print(f"{name}: median {statistics.median(seconds):.3f} s, to as it is {np.mean(ratios):+.1%}, standard error {np.std(ratios, ddof=1) / rounds ** 0.5:.1%}", flush=True)
print("# the same bits; load", round(os.getloadavg()[0]), "; in huge pages in all:", round(huge() - before, 2), "GB")
