"""Many records' sum of log Z as a weighted sum over few.

A record enters its log normalizer only through s = log(u P) and a = h^2 / P (P > 0 its cavity precision, h its shift, u its
prior scale): with q_k = e^(s + t_k) at the lattice's nodes t_k and pi the class's masses,

    log Z(s, a) = log sum_k pi_k (1 + q_k)^-1/2 exp(a q_k / (2 (1 + q_k))).

So over a box of the (s, a) plane log Z is interpolated from its values at a tensor grid of Chebyshev points, and a sum over the
box's records is a sum over the grid's points, each weighted by its Lagrange polynomials summed over the records. The weights
depend on the records alone: one set serves log Z and its derivatives in log pi at every density.

The error is bounded for every density. For real s and a = alpha + i beta the terms of Z keep their size at alpha and their
phases lie in (0, beta / 2), so Z has no zero while |beta| < 2 pi. For real a >= 0 and s = x + i y, |y| < pi, the phases lie in
(-y / 2, a tan(y / 2) / 4), so Z has no zero while y / 2 + a tan(y / 2) / 4 < pi. Inside these strips log Z less a linear function
is analytic and bounded by M (``_signal_order``, ``_scale_order``), and n Chebyshev points on an interval whose Bernstein
ellipse of parameter rho lies in the strip interpolate it to 4 M rho^(1 - n) / (rho - 1) (Trefethen, Approximation Theory and
Approximation Practice, Theorem 8.2). The responsibilities pi_k (...) / Z are analytic in the same strips.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sv_pgs._typing import F64Array, I64Array


@dataclass(frozen=True)
class CondensedRecords:
    """Records whose weighted sum of log Z, with ``weight``, is the given ones' to the tolerance asked for: those that stay
    themselves, in their order, then the grids' points, at P = 1."""

    log_scale: F64Array
    precision: F64Array
    shift: F64Array
    weight: F64Array


def _fewest(half_width: float, height: float, bound: float, tolerance: float) -> int:
    """The Chebyshev points on an interval of ``half_width`` whose error is at most ``tolerance``, for a function that less a
    linear one is at most ``bound`` on the ellipse of this half-height. Two points at least, which keep the linear one."""
    rate = math.asinh(height / half_width)
    return max(2, math.ceil(1.0 + math.log(4.0 * bound / (math.expm1(rate) * tolerance)) / rate))


def _inside(tolerance: float) -> float:
    """The part of a strip's height the ellipses take. The count of points falls as the height grows and rises with the
    logarithm of the bound, which itself grows as the logarithm of the distance left to the strip's edge: the best distance
    is about the inverse of the count's own logarithm, and any distance gives a bound that holds."""
    return 1.0 - 1.0 / math.log(4.0 / tolerance)


def _signal_order(low: float, high: float, tolerance: float) -> int:
    """Points in a on [low, high]. log Z rises with a at a rate in (0, 1/2), so less its middle slope 1/4 it moves by at most
    1/4 of the distance; at height beta its size falls by at most log cos(beta / 4), and its phase, less beta / 4, is within
    beta / 4."""
    half_width = 0.5 * (high - low)
    if half_width == 0.0:
        return 1
    height = 2.0 * math.pi * _inside(tolerance)
    return _fewest(half_width, height, 0.25 * (math.hypot(half_width, height) + height) - math.log(math.cos(0.25 * height)), tolerance)


def _scale_order(low: float, high: float, largest: float, tolerance: float) -> int:
    """Points in s on [low, high] at every a in [0, ``largest``].

    With T = tan(y / 2): log Z moves with s at a rate in (-1/2, a / 8), so less its middle slope it moves by at most
    a / 16 + 1/4 of the distance, and that slope adds as much of the height. A term's size grows by at most
    cos(y / 2)^-1/2 exp(a T / 8) and falls by at most exp(-a T / 8), and the phases' spread y / 2 + a T / 4 lowers the sum's size
    by at most the cosine of its half. The spread is atan T + a T / 4, concave in T and at most (1 + a / 4) T, so Newton's
    steps from there to the height wanted stay below it."""
    half_width = 0.5 * (high - low)
    if half_width == 0.0:
        return 1
    wanted, quarter = math.pi * _inside(tolerance), 0.25 * largest
    tangent = wanted / (1.0 + quarter)
    for _ in range(2):
        tangent += (wanted - math.atan(tangent) - quarter * tangent) / (1.0 / (1.0 + tangent * tangent) + quarter)
    tangent = min(tangent, math.tan(0.5 * wanted))
    height = 2.0 * math.atan(tangent)
    spread = 0.5 * height + quarter * tangent
    bound = (
        0.25 * (1.0 + quarter) * (math.hypot(half_width, height) + height)
        - 0.5 * math.log(math.cos(0.5 * height)) - math.log(math.cos(0.5 * spread)) + 0.5 * quarter * tangent + spread
    )
    return _fewest(half_width, height, bound, tolerance)


@dataclass(frozen=True)
class _Box:
    records: I64Array
    scale_range: tuple[float, float]
    signal_range: tuple[float, float]
    # Points in s and in a, or none where the records themselves are fewer.
    orders: tuple[int, int] | None

    @property
    def size(self) -> int:
        return self.records.shape[0] if self.orders is None else self.orders[0] * self.orders[1]


def _box(scales: F64Array, signals: F64Array, records: I64Array, tolerance: float) -> _Box:
    """The smallest box of these records and its cheaper form. A tensor interpolation errs by at most the error in s plus
    that in a times the Lebesgue constant of the points in s, at most 1 + (2 / pi) log n."""
    s, a = scales[records], signals[records]
    scale_range, signal_range = (float(s.min()), float(s.max())), (float(a.min()), float(a.max()))
    orders = None
    in_scale = _scale_order(*scale_range, signal_range[1], 0.5 * tolerance)
    if in_scale < records.shape[0]:
        in_signal = _signal_order(*signal_range, 0.5 * tolerance / (1.0 + 2.0 / math.pi * math.log(in_scale)))
        if in_scale * in_signal < records.shape[0]:
            orders = in_scale, in_signal
    return _Box(records, scale_range, signal_range, orders)


def _halves(scales: F64Array, signals: F64Array, box: _Box, tolerance: float) -> list[_Box] | None:
    """The box cut across the axis whose halves are the smaller together; None where it is one point."""
    best = None
    for values, (low, high) in ((scales, box.scale_range), (signals, box.signal_range)):
        below = values[box.records] <= 0.5 * (low + high)
        if not below.all():
            halves = [_box(scales, signals, box.records[side], tolerance) for side in (below, ~below)]
            if best is None or sum(half.size for half in halves) < sum(half.size for half in best):
                best = halves
    return best


def _cover(scales: F64Array, signals: F64Array, box: _Box, tolerance: float) -> list[_Box]:
    """Boxes that hold the box's records with the fewest rows found: the box itself or its halves' covers."""
    halves = _halves(scales, signals, box, tolerance)
    if halves is None or (box.orders is None and all(half.orders is None for half in halves)):
        return [box]
    pieces = [piece for half in halves for piece in _cover(scales, signals, half, tolerance)]
    return pieces if sum(piece.size for piece in pieces) < box.size else [box]


def _lagrange(values: F64Array, low: float, high: float, order: int) -> tuple[F64Array, F64Array]:
    """``order`` Chebyshev points of the first kind on [low, high], and their Lagrange polynomials at ``values``
    (values x points), from the discrete orthogonality of the Chebyshev polynomials."""
    if order == 1:
        return np.array([0.5 * (low + high)]), np.ones((values.shape[0], 1))
    angles = np.pi * (np.arange(order) + 0.5) / order
    degrees = np.arange(order)
    half_width = 0.5 * (high - low)
    at_values = np.cos(np.arccos(np.clip((values - 0.5 * (low + high)) / half_width, -1.0, 1.0))[:, None] * degrees[None, :])
    at_points = np.cos(angles[:, None] * degrees[None, :])
    at_points[:, 0] = 0.5
    return 0.5 * (low + high) + half_width * np.cos(angles), at_values @ at_points.T * (2.0 / order)


def condense(log_scale: F64Array, precision: F64Array, shift: F64Array, tolerance: float) -> CondensedRecords:
    """The records of one class as fewer, weighted ones: for every density over the lattice the weighted sum of their log Z is
    the given records' sum, to ``tolerance`` a record. A record whose precision is not positive stays itself, and so
    does one in a box with fewer records than points."""
    positive = np.flatnonzero(precision > 0.0)
    scales, signals = np.zeros_like(log_scale), np.zeros_like(log_scale)
    scales[positive] = log_scale[positive] + np.log(precision[positive])
    signals[positive] = np.square(shift[positive]) / precision[positive]
    kept = [np.flatnonzero(~(precision > 0.0))]
    columns: list[tuple[F64Array, F64Array, F64Array]] = []
    if positive.shape[0]:
        for box in _cover(scales, signals, _box(scales, signals, positive, tolerance), tolerance):
            if box.orders is None:
                kept.append(box.records)
                continue
            points, in_scale = _lagrange(scales[box.records], *box.scale_range, box.orders[0])
            levels, in_signal = _lagrange(signals[box.records], *box.signal_range, box.orders[1])
            columns.append((np.repeat(points, levels.shape[0]), np.tile(levels, points.shape[0]), (in_scale.T @ in_signal).ravel()))
    rows = np.sort(np.concatenate(kept))
    nodes = [np.concatenate([column[part] for column in columns]) if columns else np.zeros(0) for part in range(3)]
    return CondensedRecords(
        log_scale=np.concatenate([log_scale[rows], nodes[0]]),
        precision=np.concatenate([precision[rows], np.ones(nodes[0].shape[0])]),
        shift=np.concatenate([shift[rows], np.sqrt(np.maximum(nodes[1], 0.0))]),
        weight=np.concatenate([np.ones(rows.shape[0]), nodes[2]]),
    )
