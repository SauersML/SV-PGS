"""check_score.py THREADS: one_fit_score.left_out against few_cases' own formula, and against real refits with twice as many records as people."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import few_cases as fc
from one_fit_score import left_out


def data(seed, people, records, acting, cases):
    rng = np.random.default_rng([5, seed, acting]); B = fc.BLOCK; step = np.linalg.cholesky(fc.LD ** np.abs(np.subtract.outer(np.arange(B), np.arange(B)))); cut = rng.normal(size=records) * 0.7
    X = sum(((rng.normal(size=(people, records // B, B)) @ step.T).reshape(people, records) > cut).astype(float) for _ in range(2)); X = (X - X.mean(axis=0)) / X.std(axis=0)
    b = np.zeros(records); b[rng.choice(records, acting, replace=False)] = rng.normal(size=acting); g = X @ b; g = (g - g.mean()) * np.sqrt(0.6 / g.var()); y = np.zeros(people)
    chance = np.exp(g - np.log(np.exp(g).mean()) + np.log(cases / people)); y[rng.random(people) < np.minimum(chance, 1.0)] = 1.0; return X, y, rng


def scores(X, y, share):
    found = fc.fit(X, X**2, y, share, 0.6); m, a, v = found[7]; return found, left_out(X, np.ones((y.size, 1)), y, found[4], found[5], v, found[8])[0]


def one(job):
    seed, acting, share = job; X, y, rng = data(seed, 1000, 2000, acting, 100); out = [f"REFIT seed {seed} acting {acting} law {share}"]
    try:
        found, own = scores(X, y, share)
    except (ValueError, np.linalg.LinAlgError) as error:
        return job, None, out[0] + f" no score: {error}"
    ill, well = np.flatnonzero(y > 0.5)[:60], rng.choice(np.flatnonzero(y < 0.5), 60, replace=False); count = np.concatenate([np.full(ill.size, y.sum() / ill.size), np.full(60, (y < 0.5).sum() / 60)]); chosen = np.concatenate([ill, well]); real, inside = np.empty(chosen.size), np.ones(y.size, dtype=bool)
    for at, i in enumerate(chosen):
        inside[i] = False; again = fc.fit(X[inside], X[inside] ** 2, y[inside], share, 0.6, found[7])[7]; inside[i] = True; real[at] = fc.log_chance(np.array([again[1] + X[i] @ again[0]]), np.array([X[i] ** 2 @ again[2]]), y[i : i + 1])[0]
    return job, (float(count @ real), float(count @ own[chosen]), found[3]), out[0] + f" cases {int(y.sum())} converged {found[3]} real {count @ real:.2f} formula {count @ own[chosen]:.2f} fitted {count @ fc.log_chance(found[4], found[5], y)[chosen]:.2f}"


if __name__ == "__main__":
    X, y, _ = data(0, 1000, 400, 20, 100)
    for share in (1.0, 0.1, 0.01):
        found, own = scores(X, y, share); print("SAME", share, "largest difference between the two formulas", float(np.abs(own - found[2]).max()), flush=True)
    told = {}
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        for job, values, line in pool.map(one, [(seed, acting, share) for seed in range(3) for acting in (2000, 20) for share in (1.0, 0.1, 0.01)]):
            print(line, flush=True); told[job] = values
    for seed in range(3):
        for acting in (2000, 20):
            for a, b in ((1.0, 0.1), (1.0, 0.01), (0.1, 0.01)):
                x, z = told[seed, acting, a], told[seed, acting, b]
                if x and z:
                    print(f"GAP seed {seed} acting {acting} laws {a} and {b}: real {x[0] - z[0]:.2f} formula {x[1] - z[1]:.2f} miss {abs(x[0] - z[0] - x[1] + z[1]):.2f}", flush=True)
