"""slope.py DRAWS: the leave-one-out score's slope in every number of the law at once, against central differences. Made-up data, dense matrices.

The law: log variance on a lattice, log density a quadratic plus a free value per node, a shift per annotation. The score is -n/2 log RSS - df with df = tr(S G),
the noise held. The slope takes one factorization and two solves: g = c1' M_eta + c2' v_eta (report, 7.2).
"""
import json, sys
import numpy as np

NODES = np.linspace(-16.0, 1.0, 69)


def posterior(omega, h, log_density, shift):
    """Each record's mean, variance, third cumulant, and node weights with each node's own mean and variance, on its shifted lattice."""
    t = np.exp(NODES[None, :] + shift[:, None]); own = t / (1.0 + omega[:, None] * t); mu = own * h[:, None]
    log_w = log_density[None, :] - 0.5 * np.log1p(omega[:, None] * t) + 0.5 * mu * h[:, None]
    log_w -= log_w.max(axis=1, keepdims=True); w = np.exp(log_w); w /= w.sum(axis=1, keepdims=True)
    M = np.sum(w * mu, axis=1); second = own + mu**2; v = np.sum(w * second, axis=1) - M**2
    third = np.sum(w * (mu**3 + 3 * mu * own), axis=1) - 3 * M * np.sum(w * second, axis=1) + 2 * M**3
    return M, v, third, w, mu, own, t


def fixed_point(G, xy, s, log_density, shift, start=None):
    p = xy.size; omega = np.diag(G).copy(); m = np.zeros(p) if start is None else start.copy(); C = G - np.diag(omega)
    for sweep in range(4000):
        moved = 0.0
        for j in range(p):
            h = xy[j] - C[j] @ m
            new = posterior(omega[j:j + 1], np.array([h]), log_density, shift[j:j + 1])[0][0]
            moved = max(moved, abs(new - m[j])); m[j] = new
        if moved < 1e-13:
            break
    return m, xy - C @ m, sweep


def score(X, y, G, s, log_density, shift, start=None, slope=None):
    n = y.size; omega = np.diag(G).copy(); xy = X.T @ y / s
    m, h, sweeps = fixed_point(G, xy, s, log_density, shift, start)
    M, v, third, w, mu, own, t = posterior(omega, h, log_density, shift)
    S = np.linalg.inv(np.diag(1.0 / v) + G - np.diag(omega)); r = y - X @ m; rss = float(r @ r); df = float(np.sum(S * G))
    value = -n / 2 * np.log(rss) - df
    if slope is None:
        return value, m
    a = S @ (X.T @ r / s) * (n * s / rss)
    b = np.einsum("ij,ij->i", S @ G, S) / v**2
    c = b * third / v
    c1, c2 = a / v + c - (S @ c) / v, -b
    # M_eta and v_eta for the log density at each node, and for each annotation's shift of the log variance.
    second = own + mu**2; mean_second = np.sum(w * second, axis=1)
    M_node = w * (mu - M[:, None]); v_node = w * (second - mean_second[:, None]) - 2 * M[:, None] * M_node
    nodes = c1 @ M_node + c2 @ v_node
    # d/d log t of each node's log weight, mean and variance.
    k = own / t; d_own = own * k; d_mu = mu * k; d_log = -0.5 * (1.0 - k) + 0.5 * d_mu * h[:, None]
    d_log = d_log - np.sum(w * d_log, axis=1, keepdims=True)
    M_shift = np.sum(w * (d_log * mu + d_mu), axis=1); v_shift = np.sum(w * (d_log * second + d_own + 2 * mu * d_mu), axis=1) - 2 * M * M_shift
    return value, m, nodes, slope.T @ (c1 * M_shift + c2 * v_shift), df, sweeps, float(np.linalg.eigvalsh(np.diag(1 / v) + G - np.diag(omega)).min())


def main(draws):
    worst = []
    for draw in range(draws):
        rng = np.random.default_rng([31, draw]); n, p, block = 600, 240, 40; rho = (0.9, 0.98, 0.5)[draw % 3]; share = (1.0, 0.1, 0.03)[(draw // 3) % 3]
        L = np.linalg.cholesky(rho ** np.abs(np.subtract.outer(np.arange(block), np.arange(block))))
        X = np.concatenate([rng.normal(size=(n, block)) @ L.T for _ in range(p // block)], axis=1); X -= X.mean(axis=0); X /= X.std(axis=0)
        beta = rng.normal(size=p) * (rng.random(p) < share); g = X @ beta; g *= np.sqrt(0.3) / g.std(); y = g + np.sqrt(0.7) * rng.normal(size=n); y -= y.mean()
        s = 0.7; G = X.T @ X / s; Z = np.column_stack([rng.random(p) < 0.2, rng.normal(size=p)]).astype(float); Z -= Z.mean(axis=0)
        place, width = (-6.0, 2.0) if draw % 2 else (-9.0, 3.5); log_density = -0.5 * ((NODES - place) / width) ** 2; effect = np.array([0.4, -0.2])
        value, m, nodes, annotations, df, sweeps, least = score(X, y, G, s, log_density, Z @ effect, slope=Z)
        z = (NODES - place) / width
        found = {"place": nodes @ (z / width), "width": nodes @ (z**2 / width), "node 40": nodes[40], "annotation 0": annotations[0], "annotation 1": annotations[1]}
        step = 1e-4

        def at(name, d):
            pl, wi, ld, ef = place, width, None, effect.copy()
            if name == "place": pl += d
            if name == "width": wi += d
            ld = -0.5 * ((NODES - pl) / wi) ** 2
            if name == "node 40": ld[40] += d
            if name.startswith("annotation"): ef[int(name[-1])] += d
            return score(X, y, G, s, ld, Z @ ef, start=m)[0]
        row = {}
        for name, slope in found.items():
            truth = (at(name, step) - at(name, -step)) / (2 * step); row[name] = [round(float(slope), 6), round(float(truth), 6)]
            worst.append(abs(slope - truth) / max(abs(truth), 1e-3))
        print("DRAW", draw, "LD", rho, "share", share, "df", round(df, 2), "sweeps", sweeps, "least eigenvalue", round(least, 3), json.dumps(row), flush=True)
    worst = np.array(worst)
    print("SLOPES", worst.size, "relative miss: median", float(np.median(worst)), "largest", float(worst.max()), "over 5 %:", int(np.sum(worst > 0.05)), flush=True)


main(int(sys.argv[1]))
