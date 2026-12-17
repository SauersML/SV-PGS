"""The law of the effects from every record's own test statistic and its LD, without a fit.

    python -m benchmarks.law_from_statistics COHORT OUT [TRAIT ...]    a cohort of ``law_test``; the laws go to OUT/laws, in its file format

z_j = x_j'y / |x_j| over the trait's standard deviation is a sum over the records k near j of (x_j'x_k / |x_j|) b_k plus a normal error. A record acts with chance p_k, its effect is then
N(0, s_k). So the characteristic function of z_j is exp(-t^2 / 2) prod_k [1 - p_k (1 - exp(-t^2 c_jk s_k / 2))], c_jk = (x_j'x_k)^2 / |x_j|^2 over the variance, and a Fourier sum gives the density
at z_j; far out, where the sum's rounding hides it, at most one record near j acts. log p_k (as log odds) and log s_k are linear in the annotations. The sum over j of the log density, each
weighing 1 / its LD score, is maximized with ordinary priors on the numbers. Its scale against a likelihood of independent records is measured on BLOCKS stretches of the genome, and the
numbers' errors are the sandwich's."""
import json, sys, time
from pathlib import Path
import numpy as np, numba as nb
from scipy.optimize import minimize
NEAR, REACH, BLOCKS = 0.01, 7.5, 40


@nb.njit(parallel=True, fastmath=True, cache=False)
def density(z, first, near, c, p, s, weight):
    """log density of each z_j [records], and the slopes of their weighted sum over p and log s."""
    count, threads = z.size, nb.get_num_threads(); value = np.zeros(count); by_p, by_s = np.zeros((threads, p.size)), np.zeros((threads, p.size))
    for j in nb.prange(count):
        me = nb.get_thread_id(); a, b = first[j], first[j + 1]; step = np.pi / (abs(z[j]) + 12.0); times = int(REACH / step) + 1; curve = np.empty(times)
        for i in range(times): t = (i + 1) * step; curve[i] = -0.5 * t * t
        for at in range(a, b):
            k = near[at]; q = 0.5 * c[at] * s[k]
            for i in range(times): t = (i + 1) * step; curve[i] += np.log1p(max(p[k] * np.expm1(-q * t * t), -1.0 + 1e-15))
        total = 0.5
        for i in range(times): curve[i] = np.exp(curve[i]) * np.cos((i + 1) * step * z[j]); total += curve[i]
        found = total * step / np.pi
        if found > 1e-9:
            value[j] = np.log(found)
            if weight[j] == 0.0: continue
            for at in range(a, b):
                k = near[at]; q = 0.5 * c[at] * s[k]; one = two = 0.0
                for i in range(times):
                    t = (i + 1) * step; e = np.exp(-q * t * t); part = curve[i] / max(1.0 + p[k] * (e - 1.0), 1e-15); one += part * (e - 1.0); two -= part * p[k] * e * q * t * t
                by_p[me, k] += weight[j] * one / total; by_s[me, k] += weight[j] * two / total
        else:
            none = 0.0; most = -0.5 * z[j] ** 2
            for at in range(a, b): none += np.log1p(-min(p[near[at]], 1.0 - 1e-12)); most = max(most, -0.5 * z[j] ** 2 / (1.0 + c[at] * s[near[at]]))
            sum_ = np.exp(-0.5 * z[j] ** 2 - most)
            for at in range(a, b): k = near[at]; u = 1.0 + c[at] * s[k]; o = p[k] / max(1.0 - p[k], 1e-12); sum_ += o / np.sqrt(u) * np.exp(-0.5 * z[j] ** 2 / u - most)
            value[j] = none + most + np.log(max(sum_, 1e-300)) - 0.9189385332046727
            for at in range(a, b):
                k = near[at]; u = 1.0 + c[at] * s[k]; left = max(1.0 - p[k], 1e-12); own = np.exp(-0.5 * z[j] ** 2 / u - most) / np.sqrt(u)
                by_p[me, k] += weight[j] * (-1.0 / left + own / left ** 2 / sum_); by_s[me, k] += weight[j] * p[k] / left * own / sum_ * 0.5 * (z[j] ** 2 / u - 1.0) * (u - 1.0) / u
    return value, by_p.sum(axis=0), by_s.sum(axis=0)


class Statistics:
    """What the law is learned from: each record's statistic and the records near it."""

    def __init__(self, gram, people: int, near: float = NEAR) -> None:
        square = np.asarray(gram.diagonal(), dtype=np.float64); self.there = square > 0; self.square, self.people = square, people; lists, moves, self.ld = [], [], np.ones(square.size)
        for j in range(square.size):
            if not self.there[j]: lists.append(np.empty(0, dtype=np.int64)); moves.append(np.empty(0)); continue
            row = np.square(np.asarray(gram[j], dtype=np.float64)); r2 = row / square[j] / np.maximum(square, 1.0); close = np.flatnonzero(r2 > near); lists.append(close); moves.append(row[close] / square[j]); self.ld[j] = max(1.0, r2[close].sum())
        self.first, self.near, self.moves = np.cumsum([0, *map(len, lists)]), np.concatenate(lists), np.concatenate(moves)

    def of(self, score, variance: float) -> None:
        """One trait's products with the records, and its variance beyond the covariates."""
        self.z = np.where(self.there, score / np.sqrt(np.maximum(self.square, 1.0) * variance), 0.0); self.c = self.moves / variance; self.weight = self.there / self.ld

    def terms(self, p, s) -> np.ndarray: return density(self.z, self.first, self.near, self.c, p, s, np.zeros(self.z.size))[0] * self.weight

    def blocks(self, p, s) -> np.ndarray: return np.array([part.sum() for part in np.array_split(self.terms(p, s), BLOCKS)])


def learned(statistics: Statistics, columns: np.ndarray, spread: np.ndarray, center: np.ndarray, width: np.ndarray, say=lambda *_: None) -> dict:
    """The numbers' most probable values and errors: log odds to act over (1, columns), then log variance per allele over (1, log spread, columns)."""
    shares, sizes = np.column_stack([np.ones(len(columns)), columns]), np.column_stack([np.ones(len(columns)), np.log(spread) - np.log(spread).mean(), columns]); cut = shares.shape[1]; scale = 1.0
    def law(x): return 1.0 / (1.0 + np.exp(-np.clip(shares @ x[:cut], -30, 30))), np.exp(np.clip(sizes @ x[cut:], -60, 10))
    def slope(x, weight):
        p, s = law(x); value, by_p, by_s = density(statistics.z, statistics.first, statistics.near, statistics.c, p, s, weight); return float(value @ weight), np.concatenate([(by_p * p * (1.0 - p)) @ shares, by_s @ sizes])
    def loss(x): value, grad = slope(x, statistics.weight); return -scale * value + 0.5 * np.sum(np.square((x - center) / width)), -scale * grad + (x - center) / width**2
    x, passes = center.copy(), 0
    for _round in range(3):
        found = minimize(loss, x, jac=True, method="L-BFGS-B", options={"maxiter": 200, "ftol": 1e-10, "gtol": 1e-3}); x, passes = found.x, passes + found.nfev
        own = np.array_split(np.arange(statistics.z.size), BLOCKS); parts = []
        for members in own: mask = np.zeros(statistics.z.size); mask[members] = statistics.weight[members]; parts.append(slope(x, mask)[1])
        parts = np.array(parts); J = BLOCKS * np.cov(parts.T); H = np.empty((x.size, x.size)); step = 1e-3 * np.maximum(width, 0.1)
        for i in range(x.size): up, down = x.copy(), x.copy(); up[i] += step[i]; down[i] -= step[i]; H[i] = (slope(down, statistics.weight)[1] - slope(up, statistics.weight)[1]) / (2 * step[i])
        H = 0.5 * (H + H.T); prior = np.diag(1.0 / width**2); values, vectors = np.linalg.eigh(H); H = (vectors * np.maximum(values, 0.0)) @ vectors.T
        # The scale at which the composite likelihood is worth as much as it knows: over the directions the data say something about.
        fresh = float(np.clip(np.trace(np.linalg.solve(H + prior, H)) / max(np.trace(np.linalg.solve(H + prior, J)), 1e-9), 0.05, 3.0)); say("round", _round, "loss", round(found.fun, 3), "passes", passes, "scale", round(scale, 3), "->", round(fresh, 3), found.message)
        if abs(np.log(fresh / scale)) < 0.05: break
        scale = fresh
    inverse = np.linalg.inv(scale * H + prior); covariance = inverse @ (scale**2 * J + prior) @ inverse; p, s = law(x)
    return {"x": x, "covariance": covariance, "p": p, "s": s, "passes": passes, "scale": scale, "converged": bool(found.success), "cut": cut}


def main() -> None:
    from benchmarks import law_test
    folder, out, wanted = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]; (out / "laws").mkdir(parents=True, exist_ok=True); began = time.time()
    gram, scores, records, spreads = np.load(folder / "gram.npy", mmap_mode="r"), np.load(folder / "scores.npz"), dict(np.load(folder / "records.npz")), np.load(folder / "spreads.npz"); per_code = law_test.CODES_PER_ALLELE**2
    people = int(np.load(folder / "people.npz")["training"].sum()); statistics = Statistics(gram, people); spread = np.maximum(spreads["spread"], 1e-6)
    print("NEAR", statistics.near.size / statistics.square.size, "a record; mean LD score", round(float(statistics.ld.mean()), 2), "seconds", round(time.time() - began, 1), flush=True)
    names = ["SV", *law_test.USEFUL, *law_test.USELESS]; columns = np.column_stack([records["kind"] >= law_test.STRUCTURAL, *(records[name].astype(np.float64) for name in names[1:])]).astype(np.float64); columns -= columns.mean(axis=0)
    for name in wanted or scores.files:
        trait = law_test.Trait(folder, name); statistics.of(scores[name], trait.variance); base = None
        for label in ("true", "no_annotation", "one_law"):
            path = folder / "laws" / f"{name}.{label}.npz"
            if not path.exists(): continue
            law = law_test.Law(path, trait.cases, trait.slope); chance = law.share[:, 1][law.kind]; size = law.variance[1] * law.scale / per_code
            versions = {label: 1.0} if label != "true" else {"true": 1.0, "true, share x .3": .3, "true, share x 3": 3.0, "true, share x 10": 10.0}
            for title, factor in versions.items():
                p = np.minimum(chance * factor, 1.0); blocks = statistics.blocks(p, size * chance / np.maximum(p, 1e-300)); base = blocks if base is None else base; d = blocks - base
                print("CRITERION", name, "|", title, "|", round(float(d.sum()), 3), "error", round(float(d.std(ddof=1) * BLOCKS**.5), 3), flush=True)
        for form, used in (("statistics", columns), ("statistics, no annotation", columns[:, :1])):
            started, many = time.time(), used.shape[1]; signal = max(float(np.mean(np.square(statistics.z[statistics.there]) * statistics.weight[statistics.there]) / np.mean(statistics.weight[statistics.there])) - 1.0, 0.02)
            start = np.log(signal * trait.variance / (0.005 * np.mean(statistics.square[statistics.there]) * np.mean(statistics.ld)))
            center, width = np.array([np.log(0.005), *np.zeros(many), start, -0.38, *np.zeros(many)]), np.array([2.0, 1.5, *np.full(many - 1, 1.0), 4.0, 0.5, 1.0, *np.full(many - 1, 0.5)])
            found = learned(statistics, used, spread, center, width, lambda *words: print("  ", name, form, *words, flush=True)); x, V, cut = found["x"], found["covariance"], found["cut"]
            sums = {"frequency": np.eye(x.size)[cut + 1], **{names[i]: np.eye(x.size)[1 + i] + np.eye(x.size)[cut + 2 + i] for i in range(many)}}
            middle = {key: float(row @ x) for key, row in sums.items()}; error = {key: float(np.sqrt(row @ V @ row)) for key, row in sums.items()}; as_factor = lambda key, value: value if key == "frequency" else float(np.exp(min(value, 50)))
            blocks = statistics.blocks(found["p"], found["s"]) - base if base is not None else np.zeros(BLOCKS)
            print("CRITERION", name, "|", form, "|", round(float(blocks.sum()), 3), "error", round(float(blocks.std(ddof=1) * BLOCKS**.5), 3), flush=True)
            print("LEARNED", json.dumps({"trait": name, "form": form, "acting": round(float(found["p"].sum()), 1), "explained": float(found["p"] * found["s"] * per_code @ spreads["left"]) / trait.slope**2, "seconds": round(time.time() - started, 1), "passes": found["passes"], "scale": round(found["scale"], 3), "converged": found["converged"],
                                         "factors": {key: [round(as_factor(key, middle[key] + shift * error[key]), 3) for shift in (0, -1.96, 1.96)] for key in sums}, "shares": np.round(x[:cut], 2).tolist(), "sizes": np.round(x[cut:], 2).tolist()}), flush=True)
            law_test.write_law(out / "laws" / f"{name}.{form.replace(', ', '_').replace(' ', '_')}.npz", np.column_stack([1.0 - found["p"], found["p"]]), np.arange(found["p"].size), np.array([0.0, 1.0]), found["s"] * per_code, "trait", label=form, commit="statistics", seconds=time.time() - started,
                               converged=found["converged"], names=np.array(list(sums)), low=np.array([as_factor(k, middle[k] - 1.96 * error[k]) for k in sums]), high=np.array([as_factor(k, middle[k] + 1.96 * error[k]) for k in sums]))


if __name__ == "__main__": main()
