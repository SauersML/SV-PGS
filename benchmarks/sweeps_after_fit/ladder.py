"""ladder.py COHORT TRAIN H2 SCENARIOS SEEDS OUT LANES [ARMS] : which part of the package loses a binary trait of the contest?

learned   the package's binary fit, then the sweeps of continuation.py with every person's weight held.
          From that fit also one mean-field solution and the sweeps with the learned shape at the TRUE overall variance.
engine    the package's binary fit alone.
parts     that fit's prior taken apart: each record's variance and the density's shape, each its own or the true one.
sparse_start  the package's fit alone, begun at a density of a few large effects.
true_start    the package's fit alone, its annotated part begun beside the true prior.   These three also give V at every end (fit_ends.py).
oracle    the package with the true prior given, on the logit scale, then the sweeps under it."""
import json, os, subprocess, sys, tempfile, threading, time
from pathlib import Path
import numpy as np


def logit_factor(truth, covariates):
    """The logit's change per unit of the true genetic value: logistic regression in everybody, covariates beside it."""
    y = truth["phenotype"].astype(float); X = np.column_stack([truth["genetic_value"], covariates]); b = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1/(1+np.exp(-X @ b)); step = np.linalg.solve((X.T*(p*(1-p))) @ X, X.T @ (y-p)); b += step
        if np.abs(step).max() < 1e-10: return float(b[0])
    raise ArithmeticError("the logistic regression did not converge")


def one(root, train, name, out, arm):
    sys.path.insert(0, os.getcwd())
    import binary_package, contextlib, continuation, fit_ends, sampler
    from benchmarks.prior_study import arms
    from scipy.stats import norm
    from sv_pgs import full_data_fit, stage2_wiring
    from sv_pgs.scale_mixture_ep import class_log_density, log_scale
    T0 = time.time(); say = lambda *a: print(f"[{time.time()-T0:6.0f}s] {name} {arm}", *a, flush=True)
    cohort = arms.Cohort.open(root, "truth", train, *([0] if "train_seed" in arms.Cohort.open.__code__.co_varnames else [])); truth = dict(np.load(root/"study"/name/"truth.npz")); factor = logit_factor(truth, cohort.covariates)
    truth["nodes"] = truth["nodes"]+2*np.log(factor); scratch = tempfile.TemporaryDirectory(); folder = Path(scratch.name)/name; folder.mkdir(); np.savez(folder/"truth.npz", **truth); held = []
    ends, seen, production = [], {}, stage2_wiring.fit_full_data; changed = {}
    def fit_seen(**a): seen["statistics"] = a["statistics"]; return production(**a)
    if arm in ("parts", "sparse_start", "true_start"): changed["_timed_hyperparameters"] = fit_ends.measured(full_data_fit._timed_hyperparameters, say, ends)
    if arm == "true_start": changed["embed_hyperparameters"] = fit_ends.near_truth(truth, np.asarray(cohort.table["class_index"]), arms.CODES_PER_DOSAGE, seen, say)
    with arms.replaced(stage2_wiring, scoring_models=continuation.watched(stage2_wiring, held), fit_full_data=fit_seen), arms.replaced(full_data_fit, **changed) if changed else contextlib.nullcontext(): result = arms.fit_arm(cohort, [folder], {"oracle": "oracle", "sparse_start": "full_sparse_start"}.get(arm, "full"), False)[0]
    record = arms.assess(cohort, result); done = {"engine": {k: record.get(k) for k in ("r2", "slope", "coverage", "failed", "fit_seconds", "converged", "certified", "untried", "mixture_components", "bounds", "stages", "remaining_gain")}, "factor": factor, "ends": ends}; say("engine", json.dumps(done["engine"], default=str))
    if result["scores"] is None or np.std(result["scores"][0][:, 0]) == 0: say("no score to go on from"); return done
    if arm in ("engine", "sparse_start", "true_start"): done["variance"] = {"learned": float(np.sum(result["prior_variance"])), "ratio": np.nan}; return done
    fit, prior, rows, scales = held[-1]; learned = fit.hyperparameters[0]; sites = binary_package.people_sites(fit); assert abs(float(fit.noise_variance[0])-1.0) < 1e-9, fit.noise_variance
    true_variance = float(np.sum(scales**2/arms.CODES_PER_DOSAGE**2*np.exp(truth["log_scale"][rows])*(truth["weights"] @ np.exp(truth["nodes"]))[np.asarray(cohort.table["class_index"])[rows]])); own = float(np.sum(result["prior_variance"]))
    score = result["scores"][0][:, 0]; squares = np.sort(np.asarray(result["posterior_squares"]))[::-1]; g = truth["genetic_value"][cohort.test]
    done["score"] = {"variance over the true genetic value's": float(np.var(score)/(factor**2*np.var(g))), "share of the squared effects in the 10 largest records": float(squares[:10].sum()/squares.sum())}; say("score", json.dumps(done["score"]))
    done["variance"] = {"learned": own, "true": true_variance, "ratio": own/true_variance}; say("variance of the prior, all records", json.dumps(done["variance"]))
    C = cohort.covariates[cohort.training]; X = np.empty((rows.size, train), np.float32); means = np.empty(rows.size)
    for a in range(0, rows.size, 1000): x = np.asarray(cohort.codes[rows[a:a+1000]])[:, cohort.training].astype(np.float64); means[a:a+1000] = x.mean(1); X[a:a+1000] = (x-means[a:a+1000, None])/scales[a:a+1000, None]
    w = sites.weights; inner = np.linalg.inv((C.T*w) @ C); root_w = np.sqrt(w).astype(np.float32); cross = X.astype(np.float32) @ (C*w[:, None]).astype(np.float32); s = np.concatenate([X[a:a+1000].astype(np.float64) @ sites.pull for a in range(0, rows.size, 1000)])-cross.astype(float) @ (inner @ (C.T @ sites.pull)); X *= root_w
    G = np.empty((rows.size, rows.size), np.float32); left = (cross.astype(float) @ inner).astype(np.float32)
    for a in range(0, rows.size, 500): G[a:a+500] = X[a:a+500] @ X.T-left[a:a+500] @ cross.T
    del X
    classes = np.asarray(cohort.table["class_index"])[rows]; labels = cohort.table["class_labels"].size; width = norm.ppf(.5+.5*arms.INTERVAL); seen = {}
    def judge(mean, draws):
        effects = np.column_stack([mean, *draws]); parts = np.zeros((cohort.test.size, 1+labels, effects.shape[1]))
        for a in range(0, rows.size, 1000):
            x = (np.asarray(cohort.codes[rows[a:a+1000]])[:, cohort.test].astype(np.float64)-means[a:a+1000, None])/scales[a:a+1000, None]
            for c in np.unique(classes[a:a+1000]): m = classes[a:a+1000] == c; parts[:, 1+c] += x[m].T @ effects[a:a+1000][m]
        parts[:, 0] = parts[:, 1:].sum(1); m = parts[:, :, 0]; half = width*parts[:, :, 1:].std(2, ddof=1) if len(draws) > 1 else np.zeros_like(m)
        r = arms.assess(cohort, {**result, "scores": (m, m-half, m+half), "meta": {}}); seen["last"] = m[:, 0]; return {"r2": r["r2"], "slope": r["slope"], "coverage": r["coverage"] if len(draws) > 1 else None}
    theirs = result["scores"][0][:, 0]; judge(np.asarray(fit.member_mean)[:, 0], []); corr = np.corrcoef(theirs, seen["last"])[0, 1]; say(f"my copy of the package's score: correlation {corr:.6f}"); assert corr > .999, "not the package's score"
    if arm == "parts":
        grams = sampler.Grams(G[None], np.array([0, s.size])); b0 = np.asarray(fit.member_mean)[:, 0]
        own_density = (np.asarray(prior.log_variance_grid), np.ascontiguousarray(class_log_density(prior, learned.coefficients)), np.asarray(prior.class_index, np.int64)); own_scales = log_scale(prior, learned.coefficients)
        true_density = (np.asarray(truth["nodes"], float), np.ascontiguousarray(np.log(np.maximum(truth["weights"], 1e-300))), np.asarray(truth["class_index"], np.int64)[rows]); plain = 2*np.log(scales/arms.CODES_PER_DOSAGE); true_scales = plain+truth["log_scale"][rows]
        def sweeps(lu, density, count, b):
            """Posterior means, the summed posterior E beta^2 and the last state of ``count`` Gibbs sweeps from b, the first fifth dropped."""
            grid, logpi, cls = density; base, cv = np.empty((s.size, grid.size)), np.empty((s.size, grid.size)); sampler.tables(lu, grid, grams.diag, 1.0, base, cv); b = b.copy(); c = grams.field(s, b); state = np.random.default_rng([7]).integers(1, 2**63, (1, 4)).astype(np.uint64); resp, rb, var, kl, total, square = np.zeros((1, *logpi.shape)), np.zeros(s.size), np.zeros(s.size), np.zeros(1), np.zeros(s.size), 0.0
            for i in range(count):
                sampler.sweep(grams.G, grams.off, np.arange(s.size), c, b, logpi, cls, base, cv, 1.0, state, True, resp, rb, var, kl)
                if i >= count//5: total += rb; square += float(b @ b)
                if i % 50 == 0: c = grams.field(s, b)
            return total/(count-count//5), square/(count-count//5), b
        mean, target, last = sweeps(true_scales, true_density, 800, b0); done["true prior"] = {**judge(mean, []), "summed E beta^2 over the true prior's": 1.0}; say("true prior", json.dumps(done["true prior"]))
        mean, own_square, own_last = sweeps(own_scales, own_density, 800, b0); done["own prior"] = {**judge(mean, []), "summed E beta^2 over the true prior's": own_square/target}; say("own prior", json.dumps(done["own prior"]))
        for label, lu, density, b in (("own prior, level matched", own_scales, own_density, own_last), ("true scales, own density, level matched", true_scales, own_density, own_last), ("own scales, true density, level matched", own_scales, true_density, last), ("no scales, true density, level matched", plain, true_density, last)):
            low, high = -10.0, 10.0
            for _ in range(8):
                level = (low+high)/2; _, square, b = sweeps(lu+level, density, 200, b)
                if square < target: low = level
                else: high = level
            mean, square, _ = sweeps(lu+(low+high)/2, density, 800, b); done[label] = {**judge(mean, []), "level": (low+high)/2, "summed E beta^2 over the true prior's": square/target}; say(label, json.dumps(done[label]))
        scratch.cleanup(); return done
    done |= continuation.continued(held[-1], G, s, 0.0, train-np.linalg.matrix_rank(C), judge, say, 0, binary=True)
    if arm == "learned":
        coefficients = learned.coefficients; logpi, lu, grid, cls = class_log_density(prior, coefficients), log_scale(prior, coefficients), np.asarray(prior.log_variance_grid), np.asarray(prior.class_index, np.int64); grams = sampler.Grams(G[None], np.array([0, s.size])); start = np.asarray(fit.member_mean)[:, 0]
        def solve(shift, sweeps, sample):
            base, cv = np.empty((s.size, grid.size)), np.empty((s.size, grid.size)); sampler.tables(lu+shift, grid, grams.diag, 1.0, base, cv); b = start.copy(); c = grams.field(s, b); state = np.random.default_rng([7]).integers(1, 2**63, (1, 4)).astype(np.uint64); resp, rb, var, kl, total = np.zeros((1, *logpi.shape)), np.zeros(s.size), np.zeros(s.size), np.zeros(1), np.zeros(s.size)
            for t in range(sweeps):
                before = b.copy(); sampler.sweep(grams.G, grams.off, np.arange(s.size), c, b, logpi, cls, base, cv, 1.0, state, sample, resp, rb, var, kl)
                if sample and t >= sweeps//5: total += rb
                if t % 50 == 0: c = grams.field(s, b)
                if not sample and np.abs((b-before)*np.sqrt(grams.diag)).max() < 1e-4: break
            return total/(sweeps-sweeps//5) if sample else b, t+1
        for label, shift in (("learned variance", 0.0), ("true variance", -np.log(own/true_variance))):
            for words, sweeps, sample in (("one solution", 3000, False), ("sweeps", 1600, True)): e, t = solve(shift, sweeps, sample); done[f"{label}, {words}"] = {**judge(e, []), "sweeps": t}; say(f"{label}, {words}", json.dumps(done[f"{label}, {words}"], default=float))
    scratch.cleanup(); return done


def table(out, scenario, h2, seeds, arms):
    for arm in arms:
        got = {s: json.loads(f.read_text()) for s in sorted(seeds) if (f := out/f"{scenario}_h{h2}_s{s}_{arm}.json").exists()}; whole = {s: q for s, q in got.items() if len(q) > (3 if arm in ("engine", "sparse_start", "true_start") else 4)}
        print(f"== {scenario} {arm}: seeds with sweeps {sorted(whole)}, without {sorted(set(got)-set(whole))}, certified {[s for s, q in got.items() if q['engine'].get('certified')]}, prior variance over the true one {[round(q['variance']['ratio'], 3) for q in whole.values()]}: r2 | less the engine (SE) | slope | by seed", flush=True)
        print("   bounds by seed " + " ".join(f"{s}:{q['engine']['bounds'][-1]:.2f}" for s, q in got.items() if q["engine"].get("bounds")), flush=True)
        if arm in ("parts", "sparse_start", "true_start"): print("   V at the last end (decrement; above .5 the comparison is open) by seed " + " ".join(f"{s}:{q['ends'][-1].get('V')} ({q['ends'][-1].get('decrement')})" for s, q in got.items() if q.get("ends")), flush=True)
        for label in [k for k, v in next(iter(whole.values())).items() if isinstance(v, dict) and "r2" in v] if whole else ():
            r = np.array([q[label]["r2"] for q in whole.values()]); d = r-np.array([q["engine"]["r2"] for q in whole.values()]); print(f"   {label:44s} {r.mean():.4f} | {d.mean():+.4f} ({d.std(ddof=1)/d.size**.5 if d.size > 1 else np.nan:.4f}) | {np.mean([q[label]['slope'] for q in whole.values()]):.2f} | {' '.join(f'{v:.4f}' for v in r)}", flush=True)


if sys.argv[1] == "--one":
    root, train, name, out, arm = Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4], Path(sys.argv[5]), sys.argv[6]; done = one(root, train, name, out, arm); (out/f"{name}_{arm}.json").write_text(json.dumps(done, default=float))
else:
    root, train, h2, scenario, seeds, out, lanes = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], [int(v) for v in sys.argv[5].split(",")], Path(sys.argv[6]), int(sys.argv[7]); chosen = sys.argv[8].split(",") if len(sys.argv) > 8 else ["learned", "oracle"]; out.mkdir(parents=True, exist_ok=True)
    todo = [(f"{kind}_h{h2}_s{s}", arm) for arm in chosen for kind in scenario.split(",") for s in seeds]; total, bad, lock = len(todo), [], threading.Lock(); cores = sorted(os.sched_getaffinity(0)); k = len(cores)//lanes
    def lane(i):
        while True:
            with lock:
                if not todo: return
                name, arm = todo.pop(0)
            code = subprocess.run(["taskset", "-c", ",".join(map(str, cores[i*k:(i+1)*k])), sys.executable, __file__, "--one", root, train, name, str(out), arm], env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": str(k)}).returncode
            with lock:
                if code: bad.append((name, arm)); print("FAILED", name, arm, code, flush=True)
                for kind in scenario.split(","): table(out, kind, h2, seeds, chosen)
    threads = [threading.Thread(target=lane, args=(i,)) for i in range(lanes)]; [t.start() for t in threads]; [t.join() for t in threads]
    print(f"RESULT {total-len(bad)} of {total} fits done, failed: {bad}", flush=True); sys.exit(bool(bad))
