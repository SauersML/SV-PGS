"""dense_fit.py CAUSAL H2 SEEDS OUT LANES : sweeps from the package's own fit on the traits of benchmarks/shared_people.py whose exact answer is known.

The data, the package's fit and the accuracy are that script's own functions; I only listen to what passes through them. Coverage is the share
of its 20,000 test people whose true genetic value lies in the 90% range of the draws."""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np


def one(causal, h2, seed):
    sys.path.insert(0, os.getcwd())
    import continuation
    from benchmarks import shared_people
    from sv_pgs import stage2_wiring
    T0 = time.time(); say = lambda *a: print(f"[{time.time()-T0:6.0f}s] seed {seed}", *a, flush=True)
    held, passed, made = [], [], []; drawn, standardized = shared_people.drawn, shared_people.standardized
    def listen(*a): passed.append(standardized(*a)); return passed[-1]
    def keep(*a): made.append(drawn(*a)); return made[-1]
    shared_people.standardized, shared_people.drawn, stage2_wiring.scoring_models = listen, keep, continuation.watched(stage2_wiring, held)
    package = shared_people.by_the_package("dense", h2, causal, seed); problem, data = made[-1]; fit, prior, rows, scales = held[-1]
    (test, test_spread), (_, spread) = passed; test = test[(spread > 0) & (test_spread > 0)]; assert np.allclose(test @ test.T/test.shape[1], problem.tests[0]), "not the test people of the study"
    codes = data["codes"][rows].astype(np.float64); C = np.column_stack([data["ancestry"] == g for g in np.unique(data["ancestry"])]).astype(np.float64); Q = np.linalg.qr(C)[0]
    X = codes/scales[:, None]; X -= (X @ Q) @ Q.T; y = data["trait"]-Q @ (Q.T @ data["trait"]); to_study = data["spread"][rows]/scales; truth = problem.effects @ test
    def judge(mean, draws):
        effects = np.zeros((test.shape[0], 1+len(draws))); effects[rows] = np.column_stack([mean, *draws])*to_study[:, None]; r2, slope = problem.accuracy(effects[:, 0]); inside = None
        if len(draws) > 1: score = effects.T @ test; inside = float(np.mean(np.abs(truth-score[0]) < 1.6448536*score[1:].std(0, ddof=1)))
        return {"r2": r2, "slope": slope, "coverage": inside}
    done = {"engine": {"r2": package["r2_slope"][0], "slope": package["r2_slope"][1], "seconds": package["seconds"], "modes": len(fit.member_components or (1,))}}; say("engine", json.dumps(done["engine"], default=float))
    mine = judge(np.asarray(fit.member_mean)[:, 0], []); say("my copy of the package's score", json.dumps(mine, default=float)); assert abs(mine["r2"]-package["r2_slope"][0]) < 1e-4 and abs(mine["slope"]-package["r2_slope"][1]) < 1e-3
    return {**done, **continuation.continued(held[-1], (X @ X.T).astype(np.float32), X @ y, float(y @ y), data["trait"].size-C.shape[1], judge, say, 20000, 1-h2)}


def main():
    os.environ["NUMBA_NUM_THREADS"] = str(max(1, len(os.sched_getaffinity(0))//int(sys.argv[5])))          # before any worker loads numba: each process gets its share
    causal, h2 = map(float, sys.argv[1:3]); seeds = [int(s) for s in sys.argv[3].split(",")]; out = Path(sys.argv[4]); out.mkdir(parents=True, exist_ok=True); lanes = int(sys.argv[5]); bad = 0; got = {}
    with ProcessPoolExecutor(lanes, max_tasks_per_child=1) as pool:
        waiting = {s: pool.submit(one, causal, h2, s) for s in seeds}
        for s, f in waiting.items():
            try: got[s] = f.result(); (out/f"dense_{causal}_{h2}_s{s}.json").write_text(json.dumps(got[s], default=float))
            except Exception as e: bad += 1; print("FAILED seed", s, repr(e)[:600], flush=True)
    assert got, "no trait finished"; whole = list(got.values()); base = np.array([q["engine"]["r2"] for q in whole])
    print(f"== dense LD, {causal:.0%} causal, h2 {h2}: {len(whole)} traits, seeds {sorted(got)}: r2 | minus the package (SE) | slope | coverage | seconds | r2 by seed")
    for label in [k for k, v in whole[0].items() if isinstance(v, dict)]:
        v = np.array([q[label]["r2"] for q in whole]); d = v-base; c = [q[label].get("coverage") for q in whole]
        print(f"{label} | {v.mean():.3f} | {d.mean():+.3f} ({d.std(ddof=1)/len(d)**.5 if len(d) > 1 else np.nan:.3f}) | {np.mean([q[label]['slope'] for q in whole]):.2f} | {np.mean(c) if None not in c else np.nan:.3f} | {np.mean([q[label]['seconds'] for q in whole]):.0f} | {' '.join(f'{x:.3f}' for x in v)}")
    print("noise the package kept:", " ".join(f"{q['noise the package kept']:.3f}" for q in whole), "true", 1-h2, flush=True); sys.exit(bad > 0)


if __name__ == "__main__":
    main()
