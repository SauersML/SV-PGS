"""A Gaussian prior with one variance per class: the exact marginal likelihood and the mean field's evidence lower bound, both in
closed form, with their gradients and optima."""
from __future__ import annotations

import numpy as np
from scipy import linalg
from scipy.optimize import minimize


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
