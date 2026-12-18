"""How long does packing take as it was, with longer pieces, and with the copy into the arrays that grow? STORE is the only argument."""
import hashlib, os, statistics, sys, time
from pathlib import Path
import numpy
from benchmarks.machine import processor
from sv_pgs import shared_codes, shared_codes_before
from sv_pgs.dosage_store import DosageStore

records = 262144
threads = len(os.sched_getaffinity(0))
store = DosageStore.open(Path(sys.argv[1]))
rows, people = numpy.arange(records), numpy.arange(store.n_samples)
now, short = shared_codes.read_together(store, 1 << 40), shared_codes_before.read_together(store, 1 << 40)


def filled(module, piece, count):
    module.read_together = lambda _store, many: min(many, piece)
    began = time.perf_counter()
    codes = module.SharedCodes(count, store.n_samples)
    module._fill(codes, store, rows[:count], people)
    seconds = time.perf_counter() - began
    digest = hashlib.sha256()
    for part in codes.arrays[:-1]:
        digest.update(numpy.ascontiguousarray(part).reshape(-1).view(numpy.uint8))
    return seconds, digest.hexdigest()


print("#", processor(), threads, "threads, load", round(os.getloadavg()[0]), "of", os.cpu_count(), "; people", store.n_samples, "; pieces", short, "and", now, flush=True)
ways = {"before": (shared_codes_before, short), "longer pieces": (shared_codes_before, now), "and a buffer": (shared_codes, now)}
for module, piece in ways.values():
    filled(module, piece, 8192)
filled(*ways["before"], records)
times, digests = {name: [] for name in ways}, set()
for turn in range(4):
    for name in (*ways, *reversed(ways)):
        seconds, digest = filled(*ways[name], records)
        times[name].append(seconds)
        digests.add(digest)
if len(digests) != 1:
    raise SystemExit("other codes")
for name, seconds in times.items():
    print(name, *(f"{s:.2f}" for s in seconds), "median", round(statistics.median(seconds), 2), flush=True)
for name, other in (("and a buffer", "longer pieces"), ("and a buffer", "before")):
    ratios = [numpy.log(sum(times[name][2 * k : 2 * k + 2]) / sum(times[other][2 * k : 2 * k + 2])) for k in range(4)]
    print(f"{name} against {other}: {numpy.mean(ratios):+.1%}, standard error {numpy.std(ratios, ddof=1) / 2:.1%}")
print("# the same codes; load", round(os.getloadavg()[0]))
