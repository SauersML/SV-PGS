"""What a mean-field solution's bound leaves out because it takes linked effects as independent, T = -1/2 log|J|, inside the search of a prior: a trial on small
data sets, with every pair of members, for priors without a scale design.

With O the data's precision off its diagonal and V the tilted variances at a fixed point, J = I + V^1/2 O V^1/2. Where the prior moves, the effects answer
together and the noise with them, so T's slope in the prior is sum_j [g_j dv_j + a_j dm_j] at fixed cavities, with g and a from one dense solve (``linked``).
Away from the fixed point T goes with the moves that the effects make: per effect g_j E(b - m_j)^2 + a_j (E b - m_j) less their values there."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from sv_pgs._typing import F64Array
from sv_pgs.scale_mixture import ScaleMixturePrior, class_log_density


refused = {"direction": 0, "pivot": 0}
"""Fixed points that are no maximum of the bound: where J has a direction that isn't down, and where the noise has none left."""
pivots: list[float] = []
"""The noise's own part of each solve, over the residual's dimension."""


@dataclass(frozen=True)
class Linked:
    """T at a fixed point, and per member and lattice node the node's log likelihood and what T moves by with all of the member's mass there."""

    term: float
    smallest: float
    log_likelihood: F64Array
    moves: F64Array


def slopes(
    precision: F64Array, dimension: float | None, mean: F64Array, variance: F64Array, shift: F64Array, third: F64Array, fourth: F64Array,
) -> tuple[float, float, F64Array, F64Array] | None:
    """T, J's smallest eigenvalue, and T's slopes in each effect's variance and mean at fixed cavities, the others' answer and the noise's included. ``precision``
    is Xp'Xp / sigma^2 over the members. None where the bound itself rises along a direction, of the means or of the means with the noise, so the point is no
    maximum. Without a ``dimension`` the noise is known: a yes/no trait, whose weights are held here, though they answer too.

    With dl = dlog sigma^2, u = h - w m, and p, q what -dl moves m and v by at fixed fields:
        (I + V O) dm + p dl = m_x,    dv = v_x - k O dm - q dl,    (n' + w'q) dl + (2u + O(k w))'dm = w'v_x,    dT = g'dv - (v'g) dl."""
    own = np.diag(precision).copy()
    links = precision.copy()
    np.fill_diagonal(links, 0.0)
    root = np.sqrt(variance)
    values = np.linalg.eigvalsh(np.eye(own.size) + root[:, None] * links * root)
    if not values[0] > 0.0:
        refused["direction"] += 1
        return None
    answer = np.linalg.solve(np.eye(own.size) + links * variance, links)  # (I + O V)^-1 O
    by_variance = -0.5 * np.diag(answer)
    fields = answer @ (by_variance * third)
    term = -0.5 * float(np.sum(np.log(values)))
    if dimension is None:
        return term, float(values[0]), by_variance, -fields
    mean_by_noise = variance * shift - 0.5 * (2.0 * mean * variance + third) * own
    variance_by_noise = third * shift - (mean * third + 0.5 * (fourth - np.square(variance))) * own
    pull = shift - own * mean
    of_noise = 2.0 * pull + answer @ (third * own - 2.0 * variance * pull)
    pivot = float(dimension + own @ variance_by_noise - mean_by_noise @ of_noise)
    pivots.append(pivot / dimension)
    if not pivot > 0.0:
        refused["pivot"] += 1
        return None
    noise = float(by_variance @ (variance_by_noise + variance) - mean_by_noise @ fields) / pivot
    return term, float(values[0]), by_variance - noise * own, noise * of_noise - fields


def linked(prior: ScaleMixturePrior, found: tuple[float, float, F64Array, F64Array], precision: F64Array, shift: F64Array, mean: F64Array, variance: F64Array) -> Linked:
    """``slopes``' answer as the search reads it: per member and node."""
    if prior.scale_size:
        raise NotImplementedError("the trial has no slopes in a scale design's coefficients")
    term, smallest, by_variance, by_mean = found
    node = np.exp(prior.log_variance_offset[:, None] + prior.log_variance_grid)
    left = 1.0 / (1.0 + precision[:, None] * node)
    spread = node * left
    away = shift[:, None] * spread - mean[:, None]
    return Linked(
        term, smallest, 0.5 * np.log(left) + 0.5 * np.square(shift)[:, None] * spread,
        by_variance[:, None] * (np.square(away) + spread - variance[:, None]) + by_mean[:, None] * away,
    )


def _shares(prior: ScaleMixturePrior, coefficients: F64Array, held: Linked) -> F64Array:
    eta = class_log_density(prior, coefficients)[prior.class_index] + held.log_likelihood
    eta -= np.max(eta, axis=1, keepdims=True)
    shares = np.exp(eta)
    return shares / np.sum(shares, axis=1, keepdims=True)


def value(prior: ScaleMixturePrior, coefficients: F64Array, held: Linked) -> float:
    """How far T stands at ``coefficients`` above the fixed point, by the moves of the effects with their cavities held."""
    return float(np.sum(_shares(prior, coefficients, held) * held.moves))


def added(prior: ScaleMixturePrior, coefficients: F64Array, held: Linked, objective: Any) -> Any:
    """The data's part of the objective with ``value``, its gradient and its Hessian in z."""
    shares = _shares(prior, coefficients, held)
    each = np.sum(shares * held.moves, axis=1, keepdims=True)
    weighed = shares * (held.moves - each)
    gradient, hessian = objective.gradient.copy(), objective.hessian.copy()
    for position, rows in enumerate(prior.class_rows):
        span = slice(position * prior.grid_size, (position + 1) * prior.grid_size)
        gradient[span] += np.sum(weighed[rows], axis=0)
        crossed = weighed[rows].T @ shares[rows]
        hessian[span, span] += np.diag(np.sum(weighed[rows], axis=0)) - crossed - crossed.T
    size = float(np.sum(np.abs(shares * held.moves)))
    return replace(
        objective, value=objective.value + float(np.sum(each)), gradient=gradient, hessian=hessian,
        rounding=objective.rounding + (prior.grid_size + prior.variant_count) * float(np.finfo(np.float64).eps) * size,
    )
