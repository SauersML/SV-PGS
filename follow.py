"""cost.py PEOPLE READINGS...: where the time of one measured trait goes, with made-up readings; a digest of everything it returns"""
import hashlib, os, sys, time
from collections import defaultdict
import numba, numpy as np
from all_of_us import phenotype_measurement as M
spent, calls, first, inside = defaultdict(float), defaultdict(int), {}, []
def timed(name, function, key=None):
    def run(*a, **k):
        label = key(*a) if key else name
        t = time.perf_counter(); inside.append(0.0)
        try: return function(*a, **k)
        finally:
            d = time.perf_counter() - t; below = inside.pop(); spent[label] += d - below; calls[label] += 1; first.setdefault(label, d)
            if inside: inside[-1] += d
    return run
M.launch = timed("launch", M.launch, lambda kernel, *_: "kernel " + kernel.__name__)
for name in ("_component_tables", "_noise_tables", "level_posterior", "_profiled", "_averaged", "laplace_evidence", "_some"): setattr(M, name, timed(name, getattr(M, name)))
sizes = []
inner = M._component_tables
def watched(log_heights, rates, extent, tolerance):
    out = inner(log_heights, rates, extent, tolerance); sizes.append((rates.shape[0], out[1].shape[0], out[0])); return out
M._component_tables = watched
trail, begun = [], time.perf_counter()
def followed(kernel, *a):
    t = time.perf_counter(); out = outer(kernel, *a); d = time.perf_counter() - t
    if kernel.__name__ == "_posterior_kernel":
        tables, count = a[7], a[8][6]; trail.append((d, tables.log_density.shape[0], tables.probabilities.shape[2], tables.features.shape[2], float(count.mean()), float(count.max()), float(tables.scale), float(a[3])))
    return out
outer, M.launch = M.launch, followed
def report():
    while True:
        time.sleep(120)
        if trail:
            r = np.array(trail); last = r[-1]
            print(f"   .. {time.perf_counter() - begun:5.0f} s: {len(r)} E-steps, kernel {r[:, 0].sum():.0f} s, tables {spent['_component_tables']:.0f} s in {calls['_component_tables']}; last: {last[0]:.3f} s, points {last[1]:.0f}, K {last[2]:.0f}, features {last[3]:.0f}, nodes a person {last[4]:.0f} (most {last[5]:.0f}), smallest sd {last[6]:.2e}, level sd {last[7] ** .5:.2e}; middle over all: points {np.median(r[:, 1]):.0f}, K {np.median(r[:, 2]):.0f}, nodes {np.median(r[:, 4]):.0f}", flush=True)
import threading; threading.Thread(target=report, daemon=True).start()
converged = M._Model.converge
def converge(self, state, log_smoothing, held=False):
    n, t, why = len(trail), time.perf_counter(), ""
    try: out = converged(self, state, log_smoothing, held); why = "converged"; return out
    except BaseException as e: why = f"{type(e).__name__}: {e}"; raise
    finally:
        if self.occasions.person_count > 0 or "NOT" in why or "rror" in why: print(f"      weight {log_smoothing[0]:.3f}: {why}, {len(trail) - n} E-steps, {time.perf_counter() - t:.1f} s" + (f", share {1 / (1 + np.exp(-out[0].log_ratio)):.4f}, V {self.evidence(out[0], out[1]):.4f}, penalized {self.penalized(out[0], out[1]):.4f}, Newton {self.ascent(out[0], out[1], log_smoothing, held)(0.0)[1]:.1e}, K {out[0].prior.grid_size}" if why == "converged" else ""), flush=True)
M._Model.converge = converge
fitted = M._Model.fit
def fit(self, start):
    t = time.perf_counter(); n = len(trail); out = None
    try: out = fitted(self, start); return out
    finally: print(f"   fit of {self.occasions.person_count} people at exponent {self.exponent:.4f}: {time.perf_counter() - t:.1f} s, {len(trail) - n} E-steps, {'none' if out is None else f'evidence {out[2]:.2f}, weight {out[0].hyperparameters.log_smoothing[0]:.2f}, K {out[0].prior.grid_size}'}", flush=True)
M._Model.fit = fit
def readings(people, mean, kind, seed=1):
    """As a hospital writes them: three decimals, one in 500 ten times too large; ``bp`` in whole numbers"""
    rng = np.random.default_rng(seed); J = np.maximum(rng.poisson(mean, people), 1); who = np.repeat(np.arange(people), J)
    age, woman, level = rng.uniform(20, 80, people)[who] + rng.uniform(0, 12, who.size), rng.integers(0, 2, people)[who], rng.standard_normal(people)[who]
    x = (age - age.mean()) / age.std(); noise = rng.standard_normal(who.size)
    y = {"wbc": 6.8 * np.exp(.22 * level) + .9 * noise, "ldl": 115 * np.exp(.25 * level) + 12 * noise, "bp": 124 + 12 * level + 9 * noise, "egfr": (.95 - .2 * woman) * np.exp(-.18 * level) + .06 * noise}[kind]
    y = np.where(rng.random(who.size) < .002, 10 * y, y); y = np.maximum(np.round(y, 0 if kind == "bp" else 3), .001 if kind != "bp" else 1.0)
    value, slope = y, np.ones(y.size)
    if kind == "egfr": value = 142 * (y / .8) ** -1.2 * .9938 ** age; slope = -1.2 * value / y
    return M.Occasions(who, value, np.column_stack([np.ones(who.size), x, x * x, woman]), y, slope)
if os.environ.get("REPLACE"): exec(open(os.environ["REPLACE"]).read())
print("threads", numba.get_num_threads(), "processors", len(os.sched_getaffinity(0)), flush=True)
for people, mean, kind in zip(map(int, sys.argv[1::3]), map(float, sys.argv[2::3]), sys.argv[3::3]):
    for store in (spent, calls, first): store.clear()
    sizes.clear(); o = readings(people, mean, kind); t = time.perf_counter(); f = M.fit_occasion_model(o); whole = time.perf_counter() - t
    digest = hashlib.sha256(b"".join(np.asarray(getattr(f, n)).tobytes() for n in ("exponent", "fixed_effects", "level_variance", "level_mean", "level_posterior_variance", "noise_second_moment", "log_likelihood", "log_evidence", "reliability", "repeatability", "repeatability_deviation"))).hexdigest()[:16]
    K, G, h = np.array(sizes).T
    print(f"== {kind}: {people} people, {o.values.size} readings: {whole:.1f} s, digest {digest}, lambda {f.exponent:.3f}, tables K {np.median(K):.0f}/{K.max():.0f} points {np.median(G):.0f}/{G.max():.0f} spacing 1/{1 / np.median(h):.0f}", flush=True)
    for name in sorted(spent, key=spent.get, reverse=True): print(f"   {name:28s} {spent[name]:8.1f} s in {calls[name]:5d} calls, first {first[name]:6.2f} s", flush=True)
