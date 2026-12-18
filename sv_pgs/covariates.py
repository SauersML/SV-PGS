"""The covariates: their numerical column space by the package's one rank rule, in columns that every later product can take, and each
model's own where several are fitted side by side."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import Any, NamedTuple

import numpy as np

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.memory_broker import to_host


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


@dataclass(frozen=True)
class Adjusted:
    """One model's covariates, ``values[:, columns]`` in its own order, among the ``values`` [people, columns] of all models that share its reads; and what they are for
    ``everybody`` [people, k], the intercept first, also for those who don't count for the model."""

    values: Any
    columns: I64Array
    everybody: Any

    @property
    def own(self) -> Any:
        return self.values[:, self.columns]

    @cached_property
    def directions(self) -> F64Array:
        """``directions_among`` everybody alike."""
        return self.directions_among(np.ones(self.everybody.shape[0]))

    def directions_among(self, weights: F64Array) -> F64Array:
        """An orthonormal basis [n, directions] of how the covariates vary between people who count by their ``weights`` [n]: each person's row has the root of theirs in it, and what the
        covariates are on average, by these weights, is taken off before. People without a weight have 0."""
        people = weights > 0.0
        columns, share = covariate_basis(np.asarray(to_host(self.everybody), dtype=np.float64)[people]).columns[:, 1:], weights[people] / weights.sum()
        basis = column_space(np.sqrt(share)[:, None] * (columns - share @ columns))[0]
        directions = np.zeros((people.shape[0], basis.shape[1]))
        directions[people] = basis
        return directions

    @classmethod
    def alone(cls, covariates: Any) -> Adjusted:
        """Those of a model that shares its covariates with nobody."""
        return cls(covariates, np.arange(covariates.shape[1]), covariates)


def shared_covariates(
    covariates: F64Array, chosen: BoolArray, training: BoolArray, basis_of: Callable[[F64Array], CovariateBasis] = covariate_basis,
) -> tuple[tuple[Adjusted, F64Array], ...]:
    """Each model's covariates, the columns of ``covariates`` [people, k] that its row of ``chosen`` [models, k] names, the intercept first, for the people who
    count for it in ``training`` [people, models]: in the basis that these people give (``basis_of``), 0 for everybody else, and with that
    basis' coefficients. Nobody else has a part in it, so they have the same bits whichever models stand beside it."""
    values, everybody = list[F64Array](), dict[bytes, F64Array]()
    bases: dict[tuple[bytes, bytes], tuple[I64Array, F64Array]] = {}
    keys = [(own.tobytes(), row.tobytes()) for own, row in zip(training.T, chosen, strict=True)]
    for key, own, row in zip(keys, training.T, chosen, strict=True):
        if key[1] not in everybody:
            everybody[key[1]] = covariates[:, row]
        if key in bases:
            continue
        people = own if own.any() else ~own  # a model without people has no fit, whatever its basis
        basis, first = basis_of(covariates[people][:, row]), sum(columns.shape[1] for columns in values)
        values.append(np.zeros((covariates.shape[0], basis.columns.shape[1])))
        values[-1][people] = basis.columns
        bases[key] = np.arange(first, first + basis.columns.shape[1]), basis.coefficients
    together = np.column_stack(values)
    return tuple((Adjusted(together, columns, everybody[key[1]]), coefficients) for key, (columns, coefficients) in ((key, bases[key]) for key in keys))
