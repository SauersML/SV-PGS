"""few_cases.py draw THREADS FIRST DRAWS | table FILE...: yes/no traits, one row each, with exact numbers of acting records and of cases expected: from which size on does choosing the prior pay?

(2,000 people in training, 4,000 held out, 400 records in blocks of 20 with LD .9, variance of the log odds .6, six priors: shares 1, .1, .01 at a
total of .15 and .6.) Exactly 400, 100, 20 or 4 records act, and the intercept moves by at most 1 a step (without that it ran away in a few fits
with 44 cases, whose scores then were no numbers).

Ways to use the six priors, all scored by r2 with the true genetic value of the held-out people:
one_V, one_score          the prior with the highest bound, or the highest leave-one-out score
equal, by_V, by_score     averages with weights equal, exp(V), exp(score)
calibrated                exp(score / 2.25): for two laws with |f_A - f_B|^2 = d the score's gap has mean d/2 either way and variance c^2 d, so the log odds of
                          "A is right" are gap / c^2; c^2 = 2.25 was measured before, on other traits
stacked                   weights that maximize the leave-one-out log score of the mixture of predictions, with a Dirichlet(2) prior on them
Beside them the measurement for the bound that was made before for the score only: for two laws, bias = mean of (gap - true gap) and c2 = its variance over the mean of
d, where the true gap is that of the expected log predictive probability of new outcomes for the same people; and r2 with exp(V / tau) and exp(score / tau) for TAUS.
``draw`` prints one line of JSON a trait: the r2 of every way, the six bounds, scores and true values and the 15 distances d. ``table`` puts the parts together: CELL rows are
means with the paired standard error against equal weights, NOISE rows the measurement.
"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numba import njit
from scipy.special import expit, logsumexp

N, HELD, P, BLOCK, LD, SIZE, NOISE = 2000, 4000, 400, 20, 0.9, 0.6, 2.25
CASES, ACTING, PRIORS = (44, 100, 200, 400, 800), (400, 100, 20, 4), [(share, total) for share in (1.0, 0.1, 0.01) for total in (0.15, 0.6)]
WAYS = ("one_V", "one_score", "equal", "by_V", "by_score", "calibrated", "stacked", "best_prior")
TAUS = (1.0, 1.5, 2.25, 3.5, 5.0, 10.0, 30.0)
nodes, weights = np.polynomial.hermite_e.hermegauss(32); weights = weights / weights.sum()


@njit(cache=False, nogil=True)
def sweeps(G, omega, field, beta, share, size, limit):
    """Passes over the effects for a fixed quadratic. ``field`` is its gradient at ``beta``; returns variances and each effect's divergence from the prior."""
    p = omega.size; var = np.zeros(p); lost = np.zeros(p); off = np.log(1.0 - share) if share < 1.0 else -1e300
    for turn in range(limit):
        most = 0.0
        for j in range(p):
            w = 1.0 / (1.0 / size + omega[j]); b = field[j] + omega[j] * beta[j]; on = np.log(share) - 0.5 * np.log1p(size * omega[j]) + 0.5 * w * b * b; top = max(on, off)
            total = np.exp(on - top) + np.exp(off - top); r = np.exp(on - top) / total; mean = r * w * b; second = r * (w + w * w * b * b); var[j] = second - mean * mean
            lost[j] = b * mean - 0.5 * omega[j] * second - top - np.log(total); move = mean - beta[j]; most = max(most, abs(move) * np.sqrt(omega[j])); row = G[j]
            for l in range(p):
                field[l] -= row[l] * move
            beta[j] = mean
        if most < 1e-9:
            break
    return var, lost


def spread_over(c, s):
    return c[:, None] + np.sqrt(np.maximum(s, 0.0))[:, None] * nodes


def averages(c, s):
    chance = expit(spread_over(c, s)); return chance @ weights, (chance * (1.0 - chance)) @ weights


def log_chance(c, s, y):
    """Log predictive probability of each outcome."""
    return np.log(np.maximum(expit(np.where(y > 0.5, 1.0, -1.0)[:, None] * spread_over(c, s)) @ weights, 1e-300))


def fit(X, X2, y, share, total, start=None):
    n, p = X.shape; size = total / (p * share); m, v, a = np.zeros(p), np.zeros(p), float(np.log(y.mean() / (1.0 - y.mean())))
    if start is not None:
        m, a, v = start[0].copy(), start[1], start[2].copy()
    past, done = None, False
    for turn in range(1000):
        c, s = a + X @ m, X2 @ v; chance, W = averages(c, s); all_W = W.sum(); step = (y - chance).sum() / all_W; a += float(np.clip(step, -1.0, 1.0))
        g = y - chance - W * step; centre = (W @ X) / all_W; Z = X - centre; G = Z.T @ (W[:, None] * Z); omega = W @ X2
        v, lost = sweeps(G, omega, Z.T @ g, m, share, size, 500); now = a + X @ m
        if past is not None and np.abs(now - past).max() < 1e-7:
            done = True; break
        past = now
    c, s = a + X @ m, X2 @ v; told = np.logaddexp(0.0, np.where(y > 0.5, -1.0, 1.0)[:, None] * spread_over(c, s)) @ weights
    chance, W = averages(c, s); Z = X - (W @ X) / W.sum(); inverse = Z.T @ (W[:, None] * Z); inverse[np.diag_indices(p)] += 1.0 / v - W @ X2
    u = np.einsum("ij,ij->i", Z, np.linalg.solve(inverse, Z.T).T) + 1.0 / W.sum(); left_out = c - (y - chance) * u / np.maximum(1.0 - W * u, 1e-6)
    return m, float(-told.sum() - lost.sum()), log_chance(left_out, s, y), done, c, s, W, (m, a, v), omega


def genetics(rng, acting):
    step = np.linalg.cholesky(LD ** np.abs(np.subtract.outer(np.arange(BLOCK), np.arange(BLOCK)))); cut = rng.normal(size=P) * 0.7
    X = sum(((rng.normal(size=(N + HELD, P // BLOCK, BLOCK)) @ step.T).reshape(N + HELD, P) > cut).astype(float) for _ in range(2)); X = (X - X[:N].mean(axis=0)) / X[:N].std(axis=0)
    b = np.zeros(P); b[rng.choice(P, acting, replace=False)] = rng.normal(size=acting); g = X @ b; return X, (g - g[:N].mean()) * np.sqrt(SIZE / g[:N].var())


def stacked(each):
    """The mode of the weights under a Dirichlet(2) prior, by EM."""
    w = np.full(each.shape[0], 1.0 / each.shape[0])
    for _ in range(2000):
        part = np.log(w)[:, None] + each; new = np.exp(part - logsumexp(part, axis=0)).sum(axis=1) + 1.0; new /= new.sum()
        if np.abs(new - w).max() < 1e-10:
            break
        w = new
    return w


def soft(v):
    w = np.exp(v - v.max()); return w / w.sum()


def draw(job):
    acting, cases, number = job; rng = np.random.default_rng([23, acting, cases, number]); X, g = genetics(rng, acting); low, high = -15.0, 5.0
    for _ in range(60):
        middle = (low + high) / 2.0; low, high = (middle, high) if expit(middle + g[:N]).sum() < cases else (low, middle)
    chance = expit(low + g[:N]); y = (rng.random(N) < chance).astype(float); X2 = X[:N] ** 2; found = [fit(X[:N], X2, y, *prior) for prior in PRIORS]
    held = np.array([X[N:] @ f[0] for f in found]); V, each = np.array([f[1] for f in found]), np.array([f[2] for f in found]); score = each.sum(axis=1)
    r2 = lambda f: float(np.corrcoef(f, g[N:])[0, 1] ** 2) if f.std() > 1e-12 else 0.0
    alone = [r2(h) for h in held]; finite = bool(np.isfinite(score).all() and np.isfinite(V).all())
    if not finite:
        return job, int(y.sum()), None, None, None, None, None
    row = {"one_V": alone[int(np.argmax(V))], "one_score": alone[int(np.argmax(score))], "equal": r2(held.mean(axis=0)), "by_V": r2(soft(V) @ held), "by_score": r2(soft(score) @ held),
           "calibrated": r2(soft(score / NOISE) @ held), "stacked": r2(stacked(each) @ held), "best_prior": max(alone)}
    ones = np.ones(N); truly = np.array([float((chance * log_chance(f[4], f[5], ones) + (1.0 - chance) * log_chance(f[4], f[5], 0.0 * ones)).sum()) for f in found]); far = []
    for i in range(6):
        for j in range(i + 1, 6):
            gap = found[i][4] - found[j][4]; far.append(float((found[i][6] * (gap - gap.mean()) ** 2).sum()))
    laws = {"V": V, "score": score, "true": truly, "d": np.array(far), "r2 by V": np.array([r2(soft(V / tau) @ held) for tau in TAUS]), "r2 by score": np.array([r2(soft(score / tau) @ held) for tau in TAUS])}
    return job, int(y.sum()), row, float(1.0 / np.sum(soft(score / NOISE) ** 2)), float(1.0 / np.sum(soft(V) ** 2)), sum(f[3] for f in found), laws


def table(files):
    cells, kept, lost = {}, {}, 0
    for file in files:
        for line in open(file):
            if not line.startswith("{"):
                continue
            row = json.loads(line); cell = (row["acting"], row["expected"])
            if row["ways"] is None:
                lost += 1; continue
            cells.setdefault(cell, []).append([row["ways"][way] for way in WAYS] + [row["used"], row["used by V"], row["converged"]]); kept.setdefault(cell, []).append(row["laws"])
    print("traits without a finite score:", lost); pairs = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    for cell in sorted(cells, key=lambda c: (-c[0], c[1])):
        rows = np.array(cells[cell]); count = len(rows); print("CELL acting", cell[0], "cases", cell[1], "traits", count, f"fits converged {rows[:, 10].sum() / 6 / count:.3f} equal {rows[:, 2].mean():.4f}")
        for base, name in ((2, "equal"), (1, "one_score"), (0, "one_V")):
            less = rows[:, :8] - rows[:, [base]]
            print("   less", name, *(f"{way} {less[:, i].mean():+.4f} ({less[:, i].std(ddof=1) / count ** 0.5:.4f})" for i, way in enumerate(WAYS) if i != base))
        laws = kept[cell]; far = np.array([r["d"] for r in laws]).mean(axis=0); true = np.array([r["true"] for r in laws])
        for name in ("V", "score"):
            value = np.array([r[name] for r in laws]); miss = np.array([(value[:, i] - value[:, j]) - (true[:, i] - true[:, j]) for i, j in pairs])
            c2, bias = miss.var(axis=1, ddof=1) / far, miss.mean(axis=1) / np.sqrt(far); by = np.array([r[f"r2 by {name}"] for r in laws]) - rows[:, [2]]
            print("   NOISE", name, f"c2 {np.median(c2):.2f} ({c2.min():.2f} to {c2.max():.2f}) bias over sqrt d {np.median(np.abs(bias)):.2f}, largest {np.abs(bias).max():.2f}; r2 less equal by tau", *(f"{tau}: {by[:, k].mean():+.4f}" for k, tau in enumerate(TAUS)))


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table(sys.argv[2:]); sys.exit()
    threads, first, draws = map(int, sys.argv[2:5])
    with ProcessPoolExecutor(threads) as pool:
        for job, ill, row, used, used_V, converged, laws in pool.map(draw, [(acting, cases, number) for number in range(first, first + draws) for acting in ACTING for cases in CASES], chunksize=2):
            print(json.dumps({"acting": job[0], "expected": job[1], "draw": job[2], "cases": ill, "ways": row, "used": used, "used by V": used_V, "converged": converged, "laws": laws and {k: np.round(v, 4).tolist() for k, v in laws.items()}}), flush=True)
