"""The numerical column space of a matrix, by the package's one rank rule, and the covariates' in columns that every later product can take."""
from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from sv_pgs._typing import F64Array


def column_space(columns: Any, rows: int | None = None, array_module: Any = np) -> tuple[Any, Any, Any]:
    """(Q, s, V), the thin SVD Q diag(s) V' of ``columns`` (n x k) without singular values at or below max(n, k) eps s_max (Golub
    and Van Loan 5.4.1): a model's rows can take its covariates' rank away, as men alone do to a sex indicator. V diag(s^-2) V' is
    (C'C)^+, without the Gram's squared condition number. ``rows`` is n where ``columns`` is the R factor of a QR."""
    left, singular, right = array_module.linalg.svd(array_module.asarray(columns, dtype=array_module.float64), full_matrices=False)
    kept = singular > max(rows or 0, *columns.shape) * np.finfo(np.float64).eps * singular[:1]
    return left[:, kept], singular[kept], right[kept].T


class CovariateBasis(NamedTuple):
    """The covariates' span in other ``columns`` [n, r]: the intercept, then orthogonal ones of mean 0 and variance 1. ``coefficients`` [k, r] are theirs in the
    covariates: ``columns`` = covariates @ ``coefficients``, so what b is for these, ``coefficients @ b`` is for the covariates."""

    columns: F64Array
    coefficients: F64Array


def covariate_basis(covariates: F64Array) -> CovariateBasis:
    """The basis of ``covariates`` [n, k], the intercept first. A covariate counts by how it varies between the people, whatever its unit and its mean: 7 + 1e-9 x
    is x here, which C'C would hold 20 digits below its largest entry. ``column_space``'s rule holds for each direction with the rounding of the values that make
    it up: one of no more than that is no direction."""
    samples, count = covariates.shape
    others, rounding = covariates[:, 1:], max(samples, count) * np.finfo(np.float64).eps
    means = others.mean(axis=0)
    centred = others - means
    off = centred.mean(axis=0)  # the first mean's own rounding, which is not small beside a covariate that hardly varies
    centred -= off
    spreads, sizes = np.linalg.norm(centred, axis=0), np.linalg.norm(others, axis=0)
    varies = np.flatnonzero(spreads > rounding * sizes)
    left, singular, right = np.linalg.svd(centred[:, varies] / spreads[varies], full_matrices=False)
    kept = singular > rounding * np.linalg.norm(right * (sizes[varies] / spreads[varies]), axis=1)
    left, singular, right = left[:, kept], singular[kept], right[kept].T
    root = np.sqrt(samples)
    own = np.zeros((count - 1, singular.size))
    own[varies] = root * right / singular / spreads[varies, None]
    coefficients = np.zeros((count, 1 + singular.size))
    coefficients[0, 0], coefficients[1:, 1:] = 1.0, own
    coefficients[0, 1:] = -(means @ own) - off @ own
    return CovariateBasis(np.column_stack([np.ones(samples), root * left]), coefficients)


def covariance_root(covariance: F64Array) -> F64Array:
    """S with S S' = ``covariance``, which has no negative direction but by rounding."""
    variances, axes = np.linalg.eigh(covariance)
    return axes * np.sqrt(np.maximum(variances, 0.0))
