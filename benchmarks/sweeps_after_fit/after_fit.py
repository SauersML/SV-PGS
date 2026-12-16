"""A few hundred Gibbs sweeps after the package's own fit, its learned prior and noise held: does the score get better?

Every trait is fitted by the package as it is. The sweeps start from its mean effects and run over all records at once (one Gram matrix, no
blocks). A long chain from zero shows the exact posterior under the same prior. Judged by the harness of benchmarks/prior_study.
usage: after_fit.py COHORT TRAIN H2 SCENARIOS SEEDS OUT LANES [ARM]     (run from a checkout that has benchmarks/prior_study)
An ARM that ends in _linear fits a binary trait's zeros and ones as a quantitative trait; slope and coverage then mean nothing, r2 does."""
import json, os, subprocess, sys, threading, time, types
from pathlib import Path
import numpy as np


def one(root, train, name, out, arm):
    sys.path.insert(0, os.getcwd())
    import continuation
    from benchmarks.prior_study import arms
    from scipy.stats import norm
    from sv_pgs import stage2_wiring
    T0 = time.time(); say = lambda *a: print(f"[{time.time()-T0:6.0f}s] {name}", *a, flush=True)
    cohort = arms.Cohort.open(root, "truth", train, *([0] if "train_seed" in arms.Cohort.open.__code__.co_varnames else [])); folder = root/"study"/name; held = []
    if arm.endswith("_linear"): arms.TraitType = types.SimpleNamespace(BINARY=arms.TraitType.QUANTITATIVE, QUANTITATIVE=arms.TraitType.QUANTITATIVE)
    with arms.replaced(stage2_wiring, scoring_models=continuation.watched(stage2_wiring, held)): result = arms.fit_arm(cohort, [folder], arm.removesuffix("_linear"), False)[0]
    record = arms.assess(cohort, result); keep = lambda r: {k: r.get(k) for k in ("r2", "slope", "coverage", "failed", "fit_seconds", "converged", "certified", "untried", "mixture_components", "noise_variance")}
    done = {"engine": keep(record)}; say("engine", json.dumps(done["engine"]))
    if result["scores"] is None: return done
    fit, prior, rows, scales = held[-1]; learned = fit.hyperparameters[0]; assert np.allclose(arms.prior_second_moment(prior, learned), result["prior_variance"]), "not the prior the engine ended on"
    C = cohort.covariates[cohort.training]; Q = np.linalg.qr(C)[0]; n = train; X = np.empty((rows.size, n), np.float32); means = np.empty(rows.size)
    for a in range(0, rows.size, 1000): x = np.asarray(cohort.codes[rows[a:a+1000]])[:, cohort.training].astype(np.float64); means[a:a+1000] = x.mean(1); x = (x-means[a:a+1000, None])/scales[a:a+1000, None]; X[a:a+1000] = x-(x @ Q) @ Q.T
    G = np.empty((rows.size, rows.size), np.float32)
    for a in range(0, rows.size, 500): G[a:a+500] = X[a:a+500] @ X.T
    y = np.load(folder/"truth.npz")["phenotype"][cohort.training].astype(np.float64); y -= Q @ (Q.T @ y); s = np.concatenate([X[a:a+1000].astype(np.float64) @ y for a in range(0, rows.size, 1000)]); del X
    classes = np.asarray(cohort.table["class_index"])[rows]; labels = cohort.table["class_labels"].size; width = norm.ppf(.5+.5*arms.INTERVAL); scores = {}
    def judge(mean, draws):
        effects = np.column_stack([mean, *draws]); parts = np.zeros((cohort.test.size, 1+labels, effects.shape[1]))
        for a in range(0, rows.size, 1000):
            x = (np.asarray(cohort.codes[rows[a:a+1000]])[:, cohort.test].astype(np.float64)-means[a:a+1000, None])/scales[a:a+1000, None]
            for c in np.unique(classes[a:a+1000]): m = classes[a:a+1000] == c; parts[:, 1+c] += x[m].T @ effects[a:a+1000][m]
        parts[:, 0] = parts[:, 1:].sum(1); m = parts[:, :, 0]; w = width*parts[:, :, 1:].std(2, ddof=1) if len(draws) > 1 else np.zeros_like(m)
        r = arms.assess(cohort, {**result, "scores": (m, m-w, m+w), "meta": {}}); scores["last"] = m[:, 0]; return {"r2": r["r2"], "slope": r["slope"], "coverage": r["coverage"] if len(draws) > 1 else None, "score_variance": float(np.var(m[:, 0]))}
    theirs = result["scores"][0][:, 0]
    done["variance"] = {"learned": float(np.sum(result["prior_variance"]))}; say("variance of the learned prior, all records", done["variance"]["learned"])
    flat = np.std(theirs) == 0
    if flat: say("the package's score is constant; the sweeps go on from it all the same")
    judge(np.asarray(fit.member_mean)[:, 0], []); mine = scores["last"]; slope, corr = (1.0, 1.0) if flat else (np.cov(theirs, mine)[0, 1]/np.var(mine, ddof=1), np.corrcoef(theirs, mine)[0, 1])
    say(f"my copy of the package's score: correlation {corr:.6f}, slope {slope:.5f}"); assert corr > .9999 and abs(slope-1) < .005, "my copy of the package's score is not the package's"
    return {**done, **continuation.continued(held[-1], G, s, float(y @ y), n-np.linalg.matrix_rank(C), judge, say, int(os.environ.get("ACC_LONG", "3000")))}


def named(scenario, h2, seed): return f"{scenario}_h{h2}_s{seed}"


def table(out, scenarios, h2, seeds):
    for scenario in scenarios:
        got = {s: json.loads(f.read_text()) for s in seeds if (f := out/f"{named(scenario, h2, s)}.json").exists()}; whole = [q for q in got.values() if len(q) > 2]
        print(f"== {scenario}, h2 {h2}: {len(whole)} traits, {len(got)-len(whole)} more where the engine gave no score to continue: r2 | minus the package (SE) | slope | coverage | seconds", flush=True)
        for label in [k for k, v in whole[0].items() if isinstance(v, dict)] if whole else ():
            v = lambda k: np.array([np.nan if q[label].get(k) is None else q[label][k] for q in whole], float); d = v("r2")-np.array([q["engine"]["r2"] for q in whole]); n = d.size
            print(f"   {label:42s} {v('r2').mean():.4f} | {d.mean():+.4f} ({d.std(ddof=1)/np.sqrt(n) if n > 1 else np.nan:.4f}) | {v('slope').mean():.3f} | {v('coverage').mean():.3f} | {np.nanmean([q[label].get('seconds', q[label].get('fit_seconds', np.nan)) for q in whole]):.0f}", flush=True)


if sys.argv[1] == "--one":
    root, train, name, out, arm = Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4], Path(sys.argv[5]), sys.argv[6]; done = one(root, train, name, out, arm); (out/f"{name}.json").write_text(json.dumps(done))
else:
    root, train, h2, scenarios, seeds, out, lanes = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(","), [int(v) for v in sys.argv[5].split(",")], Path(sys.argv[6]), int(sys.argv[7]); arm = sys.argv[8] if len(sys.argv) > 8 else "full"; out = out/arm; out.mkdir(parents=True, exist_ok=True)
    todo = [named(scenario, h2, s) for s in seeds for scenario in scenarios]; total, bad, lock = len(todo), [], threading.Lock(); cores = sorted(os.sched_getaffinity(0)); k = len(cores)//lanes
    def lane(i):
        mine = ",".join(map(str, cores[i*k:(i+1)*k]))
        while True:
            with lock:
                if not todo: return
                name = todo.pop(0)
            code = subprocess.run(["taskset", "-c", mine, sys.executable, __file__, "--one", root, train, name, str(out), arm], env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": str(k)}).returncode
            with lock:
                if code: bad.append(name); print("FAILED", name, code, flush=True)
                table(out, scenarios, h2, seeds)
    threads = [threading.Thread(target=lane, args=(i,)) for i in range(lanes)]; [t.start() for t in threads]; [t.join() for t in threads]
    print(f"RESULT {total-len(bad)} of {total} traits done, failed: {bad}", flush=True); sys.exit(bool(bad))
