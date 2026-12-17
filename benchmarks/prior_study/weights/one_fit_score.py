"""Everybody's log predictive probability from the others, from one solved fit of a yes/no trait, and the weights of several laws from it.

    c = predictor of the fit, covariates included; s = its variance, sum_j x_ij^2 v_j (as in the fit's own likelihood)
    A = diag(1/v - omega) + Z'WZ,  Z = the columns beyond the covariates in the metric W,  u_i = z_i'A^-1 z_i + the covariates' own part
    predictor without person i = c_i - g_i u_i / (1 - W_i u_i),  g_i = y_i - E chance_i,  W_i = E chance_i (1 - chance_i)

It is linear response of the mean field, first order in the person left out. The formula against real refits (2,000 people, 400 records with LD .9, eight data sets for
each number of cases), as the miss in the gap between two laws, in nats:
    laws with 100 % and 10 % acting   median .12, .10, .18, largest .33, .54, .72 at 44, 100, 400 cases
    one of the laws with 1 % acting   median .33, .94, .23, largest 8.2, 3.5, 1.3; more than one nat in 1, 4, 1 of the eight data sets
So with 1 % acting and about 100 cases, compare the cases with real refits first. Never tried with more records than people. The formula was checked in yesno.py; this
file is the same formula with covariates and has not been run yet.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit

NOISE = 2.25
"""var(score gap - true gap) / d for two laws: 1.9, 2.35, 2.5 in the median at 44, 100 and 400 cases."""
_nodes, _weights = np.polynomial.hermite_e.hermegauss(32)
_weights = _weights / _weights.sum()


def _over(c, s):
    return c[:, None] + np.sqrt(np.maximum(s, 0.0))[:, None] * _nodes


def left_out(X, Q, y, c, s, v, omega):
    """Each person's log predictive probability, and W. X [people, records] in the unit of ``v``, Q [people, covariates] with the intercept, y 0 or 1, v the effects'
    posterior variances, omega the precision of each effect's own pseudo-likelihood as the fit used it (here it was sum_i W_i x_ij^2)."""
    chance = expit(_over(c, s))
    mean, W = chance @ _weights, (chance * (1.0 - chance)) @ _weights
    inner = np.linalg.inv(Q.T @ (W[:, None] * Q))
    Z = X - Q @ (inner @ (Q.T @ (W[:, None] * X)))
    A = Z.T @ (W[:, None] * Z)
    A[np.diag_indices_from(A)] += 1.0 / v - omega
    # A Cholesky factor exists at a maximum of the bound. If it fails, the solution is a saddle and has no left-out score.
    u = np.einsum("ij,ij->i", Z, cho_solve(cho_factor(A, lower=True), Z.T).T) + np.einsum("ij,ij->i", Q @ inner, Q)
    if np.any(W * u >= 1.0):
        raise ValueError(f"{np.count_nonzero(W * u >= 1.0)} people carry their own prediction: first order doesn't hold")
    without = c - (y - mean) * u / (1.0 - W * u)
    return np.log(np.maximum(expit(np.where(y > 0.5, 1.0, -1.0)[:, None] * _over(without, s)) @ _weights, 1e-300)), W


def apart(c_a, c_b, W):
    """d of two laws: how far their predictors are apart. Laws with a small d are one law; count such a group once."""
    gap = c_a - c_b
    gap = gap - (W @ gap) / W.sum()
    return float(W @ gap**2)


def law_weights(scores, before=None):
    """The laws' weights exp(score / NOISE), times their weights beforehand (equal if None)."""
    log_weight = np.asarray(scores, dtype=np.float64) / NOISE + (0.0 if before is None else np.log(before))
    weight = np.exp(log_weight - log_weight.max())
    return weight / weight.sum()
