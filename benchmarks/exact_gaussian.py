"""Empirical Bayes of a Gaussian prior with one variance per class: the exact marginal likelihood against the
mean-field evidence lower bound, on simulated LD blocks. Both are closed forms here, so nothing is a Monte Carlo number.

    uv run --with msprime python -m benchmarks.exact_gaussian --blocks 48
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import linalg
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from benchmarks.exact_blocks import SIZES, simulated_blocks


def solve(gram, score, variance, noise):
    """(mean, diagonal of the covariance, log|I + D G D / noise|, tr(G covariance)) at prior variances D^2."""
    root = np.sqrt(variance)
    core = gram * root[:, None] * root[None, :] / noise
    core[np.diag_indices_from(core)] += 1.0
    upper = linalg.cholesky(core, lower=False, overwrite_a=True, check_finite=False)
    inverse = linalg.lapack.dpotri(upper, lower=0)[0]
    diagonal = np.diag(inverse).copy()
    mean = root * linalg.cho_solve((upper, False), root * score / noise, check_finite=False)
    # tr(G S) = noise tr(I - core^-1).
    return mean, variance * diagonal, 2.0 * float(np.sum(np.log(np.diag(upper)))), noise * float(np.sum(1.0 - diagonal))


def negative_evidence(parameters, kind, grams, scores, classes, count, square, degrees, pool):
    """-(log evidence or its bound) and its gradient in (log variance per class, log noise)."""
    noise = float(np.exp(parameters[-1]))
    value = -0.5 * degrees * np.log(noise) - 0.5 * square / noise
    gradient = np.zeros(parameters.shape[0])
    expected = square

    def one(index):
        gram, score, member = grams[index], scores[index], classes[index]
        variance = np.exp(parameters[:-1])[member]
        mean, spread, log_determinant, trace = solve(gram, score, variance, noise)
        if kind == "bound":
            precision = np.diag(gram) / noise
            spread = variance / (1.0 + precision * variance)
            log_determinant = float(np.sum(np.log1p(precision * variance)))
            trace = float(np.sum(np.diag(gram) * spread))
        by_class = np.bincount(member, weights=0.5 * ((mean**2 + spread) / variance - 1.0), minlength=count)
        return 0.5 * float(mean @ score) / noise - 0.5 * log_determinant, by_class, float(mean @ (gram @ mean)) - 2.0 * float(mean @ score) + trace

    for part, by_class, residual in pool.map(one, range(len(grams))):
        value += part
        gradient[:-1] += by_class
        expected += residual
    gradient[-1] = -0.5 * degrees + 0.5 * expected / noise
    return -value, -gradient


def fit(kind, start, noise_range, *data):
    result = minimize(negative_evidence, start, args=(kind, *data), jac=True, method="L-BFGS-B", bounds=[(-40.0, 0.0)] * (start.shape[0] - 1) + [noise_range],
                      options={"maxiter": 200, "ftol": 1e-12, "gtol": 1e-3})
    return result.x, -result.fun


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blocks", type=int, default=48)
    parser.add_argument("--records", type=int, default=1_000)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()
    blocks = simulated_blocks(arguments.blocks, arguments.records, 500_000, 1, arguments.workers)
    structural = [(values["kind"] >= 3).astype(int) for values in blocks]
    print("columns: people, h2 simulated, seed, method, h2 fitted, share of the variance per structural record / per small record fitted (true 10),"
          " noise, exact log evidence below its maximum, squared correlation with the test people's genetic values", flush=True)
    with threadpool_limits(1), ThreadPoolExecutor(arguments.workers) as pool:
        for size in SIZES:
            varies = [values[f"varies_{size}"] & values["varies_test"] for values in blocks]
            grams = [values[f"gram_{size}"][np.ix_(keep, keep)] for values, keep in zip(blocks, varies)]
            tests = [values["gram_test"][np.ix_(keep, keep)] / 20_000 for values, keep in zip(blocks, varies)]
            classes = [kind[keep] for kind, keep in zip(structural, varies)]
            roots = [np.linalg.eigh(gram) for gram in grams]
            degrees = size - 3
            shares = np.array([sum(float(np.sum(np.diag(gram)[kind == c])) for gram, kind in zip(grams, classes)) / size for c in (0, 1)])
            for heritability in (0.007, 0.05, 0.3):
                base = heritability / (shares[0] + 10.0 * shares[1])
                truth = np.log([base, 10.0 * base])
                for seed in range(arguments.seeds):
                    rng = np.random.default_rng([size, int(1e4 * heritability), seed])
                    effects = [rng.normal(size=kind.shape[0]) * np.exp(0.5 * truth[kind]) for kind in classes]
                    noise_scores = [vectors @ (np.sqrt(np.maximum(values, 0.0)) * rng.normal(size=values.shape[0])) for values, vectors in roots]
                    noise = 1.0 - heritability
                    scores = [gram @ effect + np.sqrt(noise) * part for gram, effect, part in zip(grams, effects, noise_scores)]
                    # e'e: its part in the columns' span, and a chi-square for the rest of the people.
                    inside = sum(float(np.sum((vectors.T @ part)[values > 1e-6 * size] ** 2 / values[values > 1e-6 * size])) for (values, vectors), part in zip(roots, noise_scores))
                    rank = sum(int(np.sum(values > 1e-6 * size)) for values, _vectors in roots)
                    # Blocks taken as orthogonal span more than n dimensions at small n; the noise is then held at its true value.
                    held = rank >= degrees
                    rest = 0.0 if held else float(rng.chisquare(degrees - rank))
                    square = noise * (inside + rest) + sum(
                        float(effect @ (gram @ effect)) + 2.0 * np.sqrt(noise) * float(effect @ part) for gram, effect, part in zip(grams, effects, noise_scores)
                    )
                    data = grams, scores, classes, 2, square, degrees, pool
                    start = np.append(np.log(np.full(2, heritability / shares.sum())), np.log(noise))
                    noise_range = (np.log(noise), np.log(noise)) if held else (-5.0, 5.0)
                    best = None
                    for kind in ("exact", "bound", "truth"):
                        found = np.append(truth, np.log(noise)) if kind == "truth" else fit(kind, start, noise_range, *data)[0]
                        evidence = -negative_evidence(found, "exact", *data)[0]
                        best = evidence if best is None else best
                        means = [solve(gram, score, np.exp(found[:-1])[member], float(np.exp(found[-1])))[0] for gram, score, member in zip(grams, scores, classes)]
                        cross = sum(float(m @ (test @ b)) for m, test, b in zip(means, tests, effects))
                        own = sum(float(m @ (test @ m)) for m, test in zip(means, tests))
                        genetic = sum(float(b @ (test @ b)) for test, b in zip(tests, effects))
                        fitted = float(np.exp(found[:-1]) @ shares)
                        print(f"{size} {heritability} {seed} {kind:5s} h2 {fitted:.5f} enrichment {np.exp(found[1] - found[0]):.3g} noise {np.exp(found[-1]):.4f} "
                              f"evidence {evidence - best:.2f} r2 {cross**2 / max(own * genetic, 1e-300):.4f} slope {cross / max(own, 1e-300):.3f}", flush=True)


if __name__ == "__main__":
    main()
