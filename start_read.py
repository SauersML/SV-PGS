"""start_read.py A B: the kernels that cost most to compile in A, those compiled for several types, and whether A and B kept the same posteriors to the bit."""
import collections, json, sys
import numpy as np
a, b = sys.argv[1:3]; rows = json.load(open(a + ".json"))["compiled"]
by = collections.defaultdict(list)
for name, args, seconds, parallel in rows: by[name].append((seconds, args, parallel))
total = sum(r[2] for r in rows); print(f"{len(rows)} variants of {len(by)} kernels, {total:.1f} s by themselves; parallel ones {sum(r[2] for r in rows if r[3]):.1f} s; second and later variants {sum(sum(s for s, *_ in v) - max(s for s, *_ in v) for v in by.values()):.1f} s")
modules = collections.Counter()
for r in rows: modules[r[0].rsplit(".", 1)[0]] += r[2]
print("  ".join(f"{m} {s:.1f}" for m, s in modules.most_common(14)))
for name, v in sorted(by.items(), key=lambda kv: -sum(s for s, *_ in kv[1]))[:30]: print(f"{sum(s for s, *_ in v):6.1f} s  {len(v)} x  {'parallel ' if v[0][2] else ''}{name}")
print("-- several variants")
for name, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
    if len(v) > 1 and sum(s for s, *_ in v) > 1.5: print(name, *(f"\n   {s:5.1f} s {args[:330]}" for s, args, _ in v))
for name in ("measured", "yesno", "measured again"):
    with np.load(f"{a}.{name}.npz") as x, np.load(f"{b}.{name}.npz") as y:
        print(name, "the same to the bit" if x.files == y.files and all(x[k].tobytes() == y[k].tobytes() for k in x.files) else f"DIFFERS: {[k for k in x.files if k not in y.files or x[k].tobytes() != y[k].tobytes()]}")
