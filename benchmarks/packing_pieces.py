"""How long does packing take with 1, 2, 4 and 8 times as many records a piece, and with memory kept between pieces? STORE is the only argument."""
import hashlib, os, resource, sys, time
from pathlib import Path
import numpy
from benchmarks.machine import processor
from sv_pgs import shared_codes
from sv_pgs.dosage_store import DosageStore

records = 262144
threads = len(os.sched_getaffinity(0))
store = DosageStore.open(Path(sys.argv[1]))
rows, people = numpy.arange(records), numpy.arange(store.n_samples)
together = shared_codes.read_together
pieces = shared_codes.RUN // shared_codes._FEWEST


class Keeping:
    """NumPy, but the arrays of a piece's runs are those of the piece before."""

    def __init__(self):
        self.held = {}

    def __getattr__(self, name):
        return getattr(numpy, name)

    def empty(self, shape, dtype=float):
        if not isinstance(shape, tuple) or len(shape) < 3 or shape[1] != pieces:
            return numpy.empty(shape, dtype)
        key = shape[1:], numpy.dtype(dtype).str
        if key not in self.held or self.held[key].shape[0] < shape[0]:
            self.held[key] = numpy.empty((2 * shape[0], *shape[1:]), dtype)
        return self.held[key][: shape[0]]


def filled(count, times, keep):
    shared_codes.read_together = lambda own, many: min(many, times * together(own, 1 << 40))
    shared_codes.np = Keeping() if keep else numpy
    before, began = resource.getrusage(resource.RUSAGE_SELF), time.perf_counter()
    codes = shared_codes.SharedCodes(count, store.n_samples)
    shared_codes._fill(codes, store, rows[:count], people)
    seconds, after = time.perf_counter() - began, resource.getrusage(resource.RUSAGE_SELF)
    shared_codes.np = numpy
    return codes, seconds, after.ru_utime - before.ru_utime, after.ru_stime - before.ru_stime, after.ru_minflt - before.ru_minflt


print("#", processor(), threads, "threads, load", round(os.getloadavg()[0]), "of", os.cpu_count(), "; a piece is", together(store, 1 << 40), "records", flush=True)
filled(8192, 1, False)  # compiles
filled(records, 1, False)  # and the store is in the system's memory
found = None
ways = [(1, False), (1, True), (2, False), (4, False), (4, True), (8, False)]
print("records a piece\tmemory kept\tseconds\tbusy\tin the system's own work\tpage faults\tload", flush=True)
for times, keep in [*ways, *reversed(ways), *ways]:
    codes, seconds, user, system, faults = filled(records, times, keep)
    digest = hashlib.sha256()
    for part in codes.arrays[:-1]:
        digest.update(numpy.ascontiguousarray(part).reshape(-1).view(numpy.uint8))
    found = found or digest.hexdigest()
    if digest.hexdigest() != found:
        raise SystemExit("other codes")
    del codes
    print(f"{times * together(store, 1 << 40)}\t{keep}\t{seconds:.2f}\t{(user + system) / seconds:.1f}\t{system / seconds:.1f}\t{faults}\t{os.getloadavg()[0]:.0f}", flush=True)
