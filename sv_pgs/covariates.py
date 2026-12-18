"""The covariates: their numerical column space by the package's one rank rule, in columns that every later product can take, and each
model's own where several are fitted side by side; and what they leave of the people's values and of each record (``DualModels``,
``column_squares``)."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, NamedTuple

import numpy as np

from sv_pgs import host_kernels
from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.memory_broker import to_host
from sv_pgs.side_by_side import BlockWork, DualTile, DualTileSource, PassCount, joined, shares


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


def covariate_whitener(array_module: Any, weighted_covariates: Any) -> Any:
    """F (k x k) with F F' = (A'A)^+ on the numerical column space of A = W^1/2 C (n x k, ``column_space``), and zero columns for
    the directions a model's rows have lost. A F has orthonormal (or zero) columns, so H = A F F' A' is the projector onto A's
    column space and F F' A'y the minimum-norm coefficients. The SVD is R's, A = QR, so A's n x k left vectors are never formed."""
    rows, columns = weighted_covariates.shape
    _, singular, right = column_space(array_module.linalg.qr(weighted_covariates, mode="r"), rows, array_module)
    factor = array_module.zeros((columns, columns))
    factor[:, : singular.shape[0]] = right * (1.0 / singular)
    return factor


class DualModels:
    """Weights (n, M), site variances (p, M) and shared covariates (n, k) of every model.

    `covariate_factor` (M, k, k) holds each model's `covariate_whitener`: F_m F_m' = (C'W_m C)^+.
    """

    def __init__(self, weights: Any, variances: Any, covariates: Any, array_module: Any = np) -> None:
        self.array_module = array_module
        self.weights = array_module.asarray(weights, dtype=array_module.float64)
        self.variances = array_module.asarray(variances, dtype=array_module.float64)
        self.covariates = array_module.asarray(covariates, dtype=array_module.float64)
        if bool(array_module.any(self.variances < 0.0)):
            raise ValueError("site variances must be non-negative.")
        self.root_weights = array_module.sqrt(self.weights)
        self.covariate_factor = array_module.stack(
            [covariate_whitener(array_module, self.root_weights[:, model : model + 1] * self.covariates) for model in range(self.model_count)]
        )

    @classmethod
    def projectors(cls, weights: Any, variant_count: int, covariates: Any, array_module: Any = np) -> DualModels:
        """Every model without a site variance, for what only takes its covariates out. The zeros are one number."""
        return cls(weights, array_module.broadcast_to(array_module.zeros(()), (variant_count, weights.shape[1])), covariates, array_module)

    @property
    def model_count(self) -> int:
        return int(self.weights.shape[1])

    def covariate_solve(self, right: Any, column_models: Any) -> Any:
        """(C'W_m C)^+ r for each column r of `right` (k x columns), with m the column's model."""
        factor = self.covariate_factor[column_models]
        whitened = self.array_module.einsum("cab,ac->cb", factor, right)
        return self.array_module.einsum("cab,cb->ac", factor, whitened)

    def _complement(self, values: Any, column_models: Any, before: bool, after: bool) -> Any:
        """[W^1/2] (I - H) [W^1/2] v for every column, each factor where asked, in one new array.

        On the host the package's own threads form it. On a device neighbouring columns of one model go together: with A = W^1/2 C
        its weighted covariates, (I - H) w = w - A F F' A' w is two thin products and one pass over the columns, formed in place,
        so beside the result only the correction is held."""
        xp = self.array_module
        if xp is np:
            return host_kernels.complement(values, self.root_weights, column_models, self.covariates, self.covariate_factor, before, after)
        models = to_host(column_models)
        result = xp.empty_like(values, dtype=xp.float64)
        firsts = np.flatnonzero(np.diff(models, prepend=-1))
        for first, last in zip(firsts, np.append(firsts[1:], models.size)):
            model = int(models[first])
            root, factor = self.root_weights[:, model : model + 1], self.covariate_factor[model]
            covariates = root * self.covariates
            block = result[:, first:last]
            weighted = xp.multiply(root, values[:, first:last], out=block) if before else values[:, first:last]
            thin = factor @ (factor.T @ (covariates.T @ weighted))
            xp.subtract(weighted, covariates @ thin, out=block)
            if after:
                block *= root
        return result

    def complement(self, values: Any, column_models: Any) -> Any:
        """(I - H_m) v per column, with H_m the weighted covariate projector of the column's model."""
        return self._complement(values, column_models, False, False)

    def sample_to_design(self, values: Any, column_models: Any) -> Any:
        """The sample-side operand of X_b': Xt'v = X' [W^1/2 (I - H) v]."""
        return self._complement(values, column_models, False, True)

    def design_to_sample(self, image: Any, column_models: Any) -> Any:
        """Xt u = (I - H) W^1/2 [X u]."""
        return self._complement(image, column_models, True, False)


def column_squares(source: DualTileSource, models: DualModels, count: PassCount, regressions: F64Array | None = None) -> Any:
    """||xt_k||^2 for every variant and model, one read: x_k'W x_k - ||b_k||^2, b_k = F'(C'W x_k), F F' = (C'WC)^+; the b_k go into
    the host's ``regressions`` (variants, models, covariates) where it is given. A variant that the covariates span on a model's
    rows, as one that nobody there carries, has none: where the two terms differ by no more than their rounding, it is 0."""
    squares = source.together(_column_squares, (models, regressions))
    count.note(models.model_count * (1 + int(models.covariates.shape[1])), "column-squares")
    return squares


def whitened_regressions(array_module: Any, tile: DualTile, weighted_covariates: Any, factors: Sequence[Any]) -> list[Any]:
    """Each model's b_k = F'(C'W x_k) of a block's variants (variants, its covariates), from the models' W C side by side and their F."""
    crosses = shares(tile.rmatmat(weighted_covariates), factors)
    return [array_module.ascontiguousarray(own) @ factor for own, factor in zip(crosses, factors, strict=True)]


def _column_squares(source: DualTileSource, wanted: list[tuple[DualModels, F64Array | None]]) -> BlockWork:
    xp = source.array_module
    own_weights = [models.weights for models, _regressions in wanted]
    weights, factors = joined(xp, own_weights), [factor for models, _regressions in wanted for factor in models.covariate_factor]
    weighted_covariates = joined(xp, [models.weights[:, model : model + 1] * models.covariates for models, _regressions in wanted for model in range(models.model_count)])
    squares = np.empty((source.variant_count, int(weights.shape[1])))
    rounding = [(source.sample_count + int(factor.shape[1])) * np.finfo(np.float64).eps for factor in factors]

    def block(start: int, stop: int, tile: DualTile, shared: dict, _rows: dict) -> None:
        whitened = whitened_regressions(xp, tile, shared["weighted_covariates"], [shared["factor", model] for model in range(len(factors))])
        lengths = tile.weighted_column_squares(shared["weights"])
        for model, own in enumerate(whitened):
            whole = lengths[:, model]
            left = whole - xp.sum(own * own, axis=1)
            squares[start:stop, model] = to_host(xp.where(left > rounding[model] * whole, left, 0.0))
        following = iter(whitened)
        for models, regressions in wanted:
            for model, own in zip(range(models.model_count), following):
                if regressions is not None:
                    regressions[start:stop, model] = to_host(own)

    shared = {"weights": weights, "weighted_covariates": weighted_covariates, **{("factor", model): factor for model, factor in enumerate(factors)}}
    return BlockWork(block=block, shared=shared, answers=lambda: shares(xp.asarray(squares), own_weights))
