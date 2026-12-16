"""binary_package.py PREVALENCES SEEDS WORKERS : the package's own fit of the two-size binary traits of exact_binary.py (LD .9), then the sweeps of continuation.py.

Each trait twice: as a binary trait, and its zeros and ones as a quantitative one. The records are normal there; a store holds 8-bit codes, so they are rounded
to 254 steps of .047 standard deviations. For a binary fit every person's weight and response come back from the predictor moments that the fit keeps."""
import json, os, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
PEOPLE, RECORDS, STEPS, REACH = 2000, 400, 254, 6.0


def quadratic(X, C, weights, pull):
    """X'WX and X'(pull) with the covariates' effects integrated out."""
    XW = X*weights; inner = np.linalg.inv((C.T*weights) @ C); cross = XW @ C; return XW @ X.T-cross @ inner @ cross.T, X @ pull-cross @ inner @ (C.T @ pull)


def people_sites(fit):
    """Every person's weight and pull at the fit's end; over the modes of a mixture from its predictor's mean and variance."""
    from sv_pgs.binary_likelihood import BernoulliSites
    parts = [part[0] for part in fit.binary_components]; w = np.ones(len(parts))/len(parts) if fit.component_weights is None else fit.component_weights[:, 0]/fit.component_weights[:, 0].sum(); means = np.array([p.predictor_mean for p in parts])
    mean = w @ means; variance = w @ (np.array([p.predictor_variance for p in parts])+(means-mean)**2); return BernoulliSites.at(parts[0].labels, np.ones(mean.size, bool), mean, variance)


def one(job):
    sys.path.insert(0, os.getcwd())
    from threadpoolctl import threadpool_limits
    import continuation, exact_binary as eb, sampler
    from store_helper import _fit_one, write_store
    from sv_pgs import stage2_wiring
    from sv_pgs.compute_budget import detect_compute_budget
    from sv_pgs.config import TraitType, VariantClass
    prevalence, seed, route = job; T0 = time.time(); name = f"{prevalence:.0%} s{seed} {route}"; say = lambda *a: print(f"[{time.time()-T0:5.0f}s] {name}", *a, flush=True); out = {"prevalence": prevalence, "seed": seed, "route": route}
    with threadpool_limits(1):
        design, labels, effects, correlation, new, _ = eb.drawn(prevalence, 1.0, .9, "two", PEOPLE, RECORDS, seed); codes = np.clip(np.round((design[:, 1:].T+REACH)*STEPS/(2*REACH)), 0, STEPS).astype(np.uint8); age = np.random.default_rng([seed, 5]).standard_normal((PEOPLE, 1)); held = []
        production = stage2_wiring.scoring_models; stage2_wiring.scoring_models = continuation.watched(stage2_wiring, held)
        try:
            with tempfile.TemporaryDirectory() as scratch:
                position = 500*np.arange(RECORDS)+1; (Path(scratch)/"work").mkdir()
                with write_store(Path(scratch)/"store", chromosome="chr22", position=position, genetic_position_cm=position/1e6, reference_length=np.ones(RECORDS), alternate_length=np.ones(RECORDS), variant_class=np.full(RECORDS, list(VariantClass).index(VariantClass.SNV)),
                                 annotations={"quality": np.ones(RECORDS)}, annotation_legends={}, code_rows=lambda rows: np.ascontiguousarray(codes[rows]), sample_count=PEOPLE) as store:
                    fitted = _fit_one(store, age, ["age"], labels, TraitType.BINARY if route == "binary" else TraitType.QUANTITATIVE, Path(scratch)/"work", detect_compute_budget())
        finally: stage2_wiring.scoring_models = production
        fit, prior, rows, scales = held[-1]; seconds = time.time()-T0; per_code = STEPS/(2*REACH); truth = new[:, 1:] @ effects
        def judge(mean, draws, divide=scales):
            e = np.zeros((RECORDS, 1+len(draws))); e[rows] = np.column_stack([mean, *draws])/divide[:, None]*per_code; m = e[:, 0]; a, q = float(m @ correlation @ effects), float(m @ correlation @ m); inside = None
            if len(draws) > 1: score = new[:, 1:] @ e; inside = float(np.mean(np.abs(truth-score[:, 0]) < 1.6448536*score[:, 1:].std(1, ddof=1)))
            return {"r2": a*a/max(q*float(effects @ correlation @ effects), 1e-300), "slope": a/max(q, 1e-300), "coverage": inside}
        out["package"] = {**judge(np.asarray(fitted.coefficients), [], np.asarray(fitted.signed_scales)), "seconds": round(seconds, 1), "modes": len(fit.member_components or (1,))}; say("package", json.dumps(out["package"], default=float)); m0 = np.asarray(fit.member_mean)[:, 0]
        mine = judge(m0, []); assert np.array_equal(rows, fitted.store_rows) and abs(mine["r2"]-out["package"]["r2"]) < 1e-3 and abs(mine["slope"]-out["package"]["slope"]) < 1e-2*abs(out["package"]["slope"]), ("not the package's score", mine, out["package"])
        if out["package"]["r2"] < 1e-12: say("the package's score is empty: nothing to continue"); return out
        X = codes[rows].astype(np.float64)/scales[:, None]; C = np.column_stack([np.ones(PEOPLE), age]); X -= X.mean(1, keepdims=True); binary = route == "binary"
        if binary: sites = people_sites(fit); weights, pull = sites.weights, sites.pull
        else: weights, pull = np.ones(PEOPLE), labels
        G, s = quadratic(X, C, weights, pull); y = labels-C @ np.linalg.lstsq(C, labels, rcond=None)[0]; assert not binary or abs(float(fit.noise_variance[0])-1.0) < 1e-9, fit.noise_variance
        out |= continuation.continued(held[-1], G.astype(np.float32), s, float(y @ y), PEOPLE-2, judge, lambda *a: None, 20000, binary=binary); print("BINPKG", json.dumps(out, default=float), flush=True); return out


def main():
    os.environ["NUMBA_NUM_THREADS"] = str(max(1, len(os.sched_getaffinity(0))//int(sys.argv[3])))          # before any worker loads numba: each process gets its share
    jobs = [(float(q), int(s), route) for s in sys.argv[2].split(",") for q in sys.argv[1].split(",") for route in ("binary", "quantitative")]; bad, got = 0, []
    with ProcessPoolExecutor(int(sys.argv[3]), max_tasks_per_child=1) as pool:
        for job, f in [(j, pool.submit(one, j)) for j in jobs]:
            try: got.append(f.result())
            except Exception as e: bad += 1; print("FAILED", job, repr(e)[:700], flush=True)
    for q in sorted({j[0] for j in jobs}, reverse=True):
        for route in ("binary", "quantitative"):
            mine = [d for d in got if (d["prevalence"], d["route"]) == (q, route)]; whole = [d for d in mine if len(d) > 5]; print(f"== {q:.0%} cases, {route} route: {len(whole)} traits, {len(mine)-len(whole)} more with an empty score: r2 | minus the package (SE) | slope | coverage | seconds")
            for k in [k for k, v in whole[0].items() if isinstance(v, dict)] if whole else (): v = np.array([d[k]["r2"] for d in whole]); e = v-np.array([d["package"]["r2"] for d in whole]); c = [d[k]["coverage"] for d in whole]; print(f"   {k:44s} {v.mean():.3f} | {e.mean():+.3f} ({e.std(ddof=1)/len(e)**.5 if len(e) > 1 else np.nan:.3f}) | {np.mean([d[k]['slope'] for d in whole]):.2f} | {np.nan if None in c else np.mean(c):.3f} | {np.mean([d[k]['seconds'] for d in whole]):.1f}", flush=True)
    print(f"RESULT {len(got)} of {len(jobs)} fits done"); sys.exit(bool(bad))


if __name__ == "__main__":
    main()
