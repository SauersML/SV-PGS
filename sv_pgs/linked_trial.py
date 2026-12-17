"""What a mean-field solution's bound leaves out because it takes linked effects as independent, T = -1/2 log|J|, inside the search of a prior: a trial on small
data sets, with every pair of members.

With O the data's precision off its diagonal and V the tilted variances at a fixed point, J = I + V^1/2 O V^1/2. Where the prior moves, the effects answer
together and the noise with them, so T's slope in the prior is sum_j [g_j dv_j + a_j dm_j] at fixed cavities, with g and a from one dense solve (``linked``).
Away from the fixed point T goes with the moves that the effects make: per effect g_j E(b - m_j)^2 + a_j (E b - m_j) less their values there."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from sv_pgs._typing import F64Array
from sv_pgs.scale_mixture import ScaleMixturePrior, class_log_density, log_scale


refused = {"direction": 0, "pivot": 0}
"""Fixed points that are no maximum of the bound: where J has a direction that isn't down, and where the noise has none left."""
pivots: list[float] = []
"""The noise's own part of each solve, over the residual's dimension."""


@dataclass(frozen=True)
class Linked:
    """T at a fixed point, its slopes in each member's variance and mean, and the members' cavities and moments there."""

    term: float
    smallest: float
    by_variance: F64Array
    by_mean: F64Array
    precision: F64Array
    shift: F64Array
    mean: F64Array
    variance: F64Array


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
    """``slopes``' answer as the search reads it, with the members' cavities and their moments there."""
    return Linked(*found, precision, shift, mean, variance)


def _nodes(prior: ScaleMixturePrior, coefficients: F64Array, held: Linked, slopes_too: bool) -> tuple[F64Array, ...]:
    """Per member and node: the node's share, and what T moves by with all of the member's mass there. With ``slopes_too`` also how the node's log likelihood
    and that move change with the member's log scale, first and second derivative each."""
    node = np.exp(log_scale(prior, coefficients))[:, None] * np.exp(prior.log_variance_grid)
    left = 1.0 / (1.0 + held.precision[:, None] * node)
    spread = node * left
    square = np.square(held.shift)[:, None]
    away = held.shift[:, None] * spread - held.mean[:, None]
    by_variance, by_mean = held.by_variance[:, None], held.by_mean[:, None]
    moves = by_variance * (np.square(away) + spread - held.variance[:, None]) + by_mean * away
    eta = class_log_density(prior, coefficients)[prior.class_index] + 0.5 * np.log(left) + 0.5 * square * spread
    shares = np.exp(eta - np.max(eta, axis=1, keepdims=True))
    shares /= np.sum(shares, axis=1, keepdims=True)
    if not slopes_too:
        return shares, moves
    first = spread * left
    second = first * (2.0 * left - 1.0)
    pull = by_variance * (2.0 * held.shift[:, None] * away + 1.0) + by_mean * held.shift[:, None]
    return (
        shares, moves, 0.5 * (left - 1.0 + square * first), 0.5 * (square * second - left * (1.0 - left)),
        pull * first, pull * second + 2.0 * by_variance * square * np.square(first),
    )


def value(prior: ScaleMixturePrior, coefficients: F64Array, held: Linked) -> float:
    """How far T stands at ``coefficients`` above the fixed point, by the moves of the effects with their cavities held."""
    shares, moves = _nodes(prior, coefficients, held, False)
    return float(np.sum(shares * moves))


def added(prior: ScaleMixturePrior, coefficients: F64Array, held: Linked, objective: Any) -> Any:
    """The data's part of the objective with ``value``, its gradient and its Hessian in z: the nodes' log densities, then the scale design's coefficients.

    Per member F = sum_k r_k M_k with r_k proportional to exp(eta_k + L_k(s)), s its log scale and w_k = r_k (M_k - F):
        F_k = w_k,    F_s = sum_k [r_k M'_k + w_k L'_k],    F_kl = w_k 1(k = l) - r_k w_l - w_k r_l,    F_ks = w_k (L'_k - L'bar) + r_k (M'_k - F_s),
        F_ss = sum_k [r_k M''_k + w_k L''_k + r_k M'_k (L'_k - L'bar) + F_ks L'_k]."""
    shares, moves, likelihood, likelihood_bend, move, move_bend = _nodes(prior, coefficients, held, True)
    each = np.sum(shares * moves, axis=1, keepdims=True)
    weighed = shares * (moves - each)
    by_scale = np.sum(shares * move + weighed * likelihood, axis=1)
    apart = likelihood - np.sum(shares * likelihood, axis=1, keepdims=True)
    mixed = weighed * apart + shares * (move - by_scale[:, None])
    bend = np.sum(shares * move_bend + weighed * likelihood_bend + shares * move * apart + mixed * likelihood, axis=1)
    gradient, hessian = objective.gradient.copy(), objective.hessian.copy()
    scales, design = slice(prior.density_size, prior.density_size + prior.scale_size), prior.scale_design
    for position, rows in enumerate(prior.class_rows):
        span = slice(position * prior.grid_size, (position + 1) * prior.grid_size)
        gradient[span] += np.sum(weighed[rows], axis=0)
        crossed = weighed[rows].T @ shares[rows]
        hessian[span, span] += np.diag(np.sum(weighed[rows], axis=0)) - crossed - crossed.T
        between = mixed[rows].T @ design[rows]
        hessian[span, scales] += between
        hessian[scales, span] += between.T
    gradient[scales] += by_scale @ design
    hessian[scales, scales] += design.T @ (bend[:, None] * design)
    size = float(np.sum(np.abs(shares * moves)))
    return replace(
        objective, value=objective.value + float(np.sum(each)), gradient=gradient, hessian=hessian,
        rounding=objective.rounding + (prior.grid_size + prior.variant_count) * float(np.finfo(np.float64).eps) * size,
    )
