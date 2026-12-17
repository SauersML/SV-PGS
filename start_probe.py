"""start_probe.py OUT: a small measured and a small yes/no fit in this process: seconds until each part, and each kernel's compiling or loading."""
import json, os, sys, time
sys.path.insert(0, os.getcwd())
began = time.time()
import numpy as np
from numba.core import event
from sv_pgs import compiled
marks = [("numpy and numba", time.time() - began)]
stack, rows, loads = [], [], []

class Listen(event.Listener):
    def on_start(self, e): stack.append([time.perf_counter(), 0.0])
    def on_end(self, e):
        start, inner = stack.pop(); whole = time.perf_counter() - start
        if stack: stack[-1][1] += whole
        d = e.data["dispatcher"]
        rows.append((f"{d.py_func.__module__}.{d.py_func.__qualname__}", str(e.data["args"]), whole - inner, bool(d.targetoptions.get("parallel"))))
event.register("numba:compile", Listen())
real = compiled._VariantFiles.load_overload
def load(self, sig, context):
    start = time.perf_counter(); found = real(self, sig, context)
    if found is not None: loads.append((self._kernel, time.perf_counter() - start))
    return found
compiled._VariantFiles.load_overload = load
from benchmarks import drivers
marks.append(("our modules", time.time() - began))

def drawn(people, length, wanted, order, seed, early):
    rng = np.random.default_rng(seed)
    latent = rng.standard_normal((wanted, 2 * order.size), dtype=np.float32)
    for row in range(1, wanted): latent[row] = 0.9 * latent[row - 1] + np.sqrt(1 - 0.81) * latent[row]
    position = np.sort(rng.choice(np.arange(1, length), wanted, replace=False))
    return position, 1e-6 * position, (latent < rng.uniform(-1.5, 0, (wanted, 1))).astype(np.uint8)
drivers.chromosome = drawn
kept = {}
for name, people, records, cases in (("measured", 800, 300, 0.0), ("yes/no", 300, 200, 0.5), ("measured again", 800, 300, 0.0)):
    study = drivers.simulate(drivers.setting(0) | {"records": records, "people": people, "traits": 1, "cases": cases, "heritability": 0.3}, 1)
    before, start = (len(rows), len(loads)), time.time()
    path = f"{sys.argv[1]}.{name.replace('/', '')}.npz"
    try:
        from pathlib import Path
        with drivers.at_most(400): line, = drivers.package(study, False, Path(path))
        said = f"r2 {line['r2']:.6f}"
    except (Exception, drivers.Stopped) as error: said = f"{type(error).__name__}: {str(error)[:150]}"
    print(f"{name:15s} {time.time() - start:6.1f} s, of these compiling {sum(r[2] for r in rows[before[0]:]):6.1f} s ({len(rows) - before[0]} variants), loading {sum(l[1] for l in loads[before[1]:]):5.1f} s ({len(loads) - before[1]}); {said}", flush=True)
print("  ".join(f"{n} {s:.1f} s" for n, s in marks), f" whole {time.time() - began:.1f} s", flush=True)
json.dump({"compiled": rows, "loaded": loads, "marks": marks}, open(sys.argv[1] + ".json", "w"))
