"""How long does packing take when each thread carries a group of records from the store to its packed form alone? STORE is the only argument."""
import hashlib, os, re, resource, statistics, sys, time
from pathlib import Path
import numpy
from benchmarks.machine import processor
from sv_pgs import shared_codes, shared_codes_before
from sv_pgs.dosage_store import DosageStore

records = 262144
threads = len(os.sched_getaffinity(0))
store = DosageStore.open(Path(sys.argv[1]))
rows, people = numpy.arange(records), numpy.arange(store.n_samples)


def held(name):
    return 1024 * int(re.search(rf"^{name}:\s+(\d+) kB", Path("/proc/self/status").read_text(), re.M)[1])


def filled(module, count):
    Path("/proc/self/clear_refs").write_text("5")  # the peak begins anew
    used, began = resource.getrusage(resource.RUSAGE_SELF), time.perf_counter()
    codes = module.SharedCodes(count, store.n_samples)
    module._fill(codes, store, rows[:count], people)
    seconds, after = time.perf_counter() - began, resource.getrusage(resource.RUSAGE_SELF)
    beside = held("VmHWM") - held("VmRSS")
    digest = hashlib.sha256()
    for part in codes.arrays[:-1]:
        digest.update(numpy.ascontiguousarray(part).reshape(-1).view(numpy.uint8))
    return seconds, (after.ru_utime + after.ru_stime - used.ru_utime - used.ru_stime) / seconds, beside, digest.hexdigest()


print("#", processor(), threads, "threads, load", round(os.getloadavg()[0]), "of", os.cpu_count(), "; people", store.n_samples, flush=True)
ways, digests, found = {"before": shared_codes_before, "a group a thread": shared_codes}, set(), {}
for module in ways.values():
    filled(module, 8192)  # compiles
filled(shared_codes_before, records)  # and the store is in the system's memory
print("way\tseconds\tbusy\tbeside the codes, GB\tload", flush=True)
for turn in range(3):
    for name in (*ways, *reversed(ways)):
        seconds, busy, beside, digest = filled(ways[name], records)
        found.setdefault(name, []).append(seconds)
        digests.add(digest)
        print(f"{name}\t{seconds:.2f}\t{busy:.1f}\t{beside / 1e9:.2f}\t{os.getloadavg()[0]:.0f}", flush=True)
if len(digests) != 1:
    raise SystemExit("other codes")
ratios = [numpy.log(sum(found["a group a thread"][2 * k : 2 * k + 2]) / sum(found["before"][2 * k : 2 * k + 2])) for k in range(3)]
print("medians", *(f"{name} {statistics.median(seconds):.2f}" for name, seconds in found.items()), sep="; ")
print(f"a group a thread against before: {numpy.expm1(numpy.mean(ratios)):+.1%}, standard error {numpy.std(ratios, ddof=1) / 3 ** 0.5:.1%}; the same codes")
