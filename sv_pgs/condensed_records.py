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


def _signal_order(low: float, high: float, tolerance: float) -> tuple[int, bool]:
    """Points in a on [low, high], and whether it is wider than the strip free of zeros. log Z rises with a at a rate in (0, 1/2), so less its middle slope 1/4 it moves by at most
    1/4 of the distance; at height beta its size falls by at most log cos(beta / 4), and its phase, less beta / 4, is within
    beta / 4."""
    half_width = 0.5 * (high - low)
    if half_width == 0.0:
        return 1, False
    height = 2.0 * math.pi * _inside(tolerance)
    bound = 0.25 * (math.hypot(half_width, height) + height) - math.log(math.cos(0.25 * height))
    return _fewest(half_width, height, bound, tolerance), half_width > height


def _scale_order(low: float, high: float, largest: float, tolerance: float) -> tuple[int, bool]:
    """Points in s on [low, high] at every a in [0, ``largest``], and whether it is wider than the strip free of zeros.

    With T = tan(y / 2): log Z moves with s at a rate in (-1/2, a / 8), so less its middle slope it moves by at most
    a / 16 + 1/4 of the distance, and that slope adds as much of the height. A term's size grows by at most
    cos(y / 2)^-1/2 exp(a T / 8) and falls by at most exp(-a T / 8), and the phases' spread y / 2 + a T / 4 lowers the sum's size
    by at most the cosine of its half. The spread is atan T + a T / 4, concave in T and at most (1 + a / 4) T, so Newton's
    steps from there to the height wanted stay below it."""
    half_width = 0.5 * (high - low)
    if half_width == 0.0:
        return 1, False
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
    return _fewest(half_width, height, bound, tolerance), half_width > height


@dataclass(frozen=True)
class _Box:
    records: I64Array
    scale_range: tuple[float, float]
    signal_range: tuple[float, float]
    # Points in s and in a, or none where the records themselves are no more.
    orders: tuple[int, int] | None

    @property
    def size(self) -> int:
        return self.records.shape[0] if self.orders is None else self.orders[0] * self.orders[1]


def _cover(scales: F64Array, signals: F64Array, records: I64Array, tolerance: float, margin: float = 0.0) -> list[_Box]:
    """Boxes that hold the records, each the smallest about its own, with few rows together: a box as it is or its halves'
    covers, whichever has fewer.

    A box is cut only while it is wider than the strip free of zeros. There the count of points is proportional to the width, so
    halves full of records cost what the box did and halves nearly empty cost less; below, the count hardly falls with
    the width. The cut across a comes first: a smaller largest a widens the strip in s. A tensor interpolation errs by at most
    the error in s plus that in a times the Lebesgue constant of the points in s, at most 1 + (2 / pi) log n. A box reaches ``margin``
    further in s than its records."""
    s, a = scales[records], signals[records]
    scale_range, signal_range = (float(s.min()), float(s.max())), (float(a.min()), float(a.max()))
    scale_wide = _scale_order(*scale_range, signal_range[1], 0.5 * tolerance)[1]
    scale_range = (scale_range[0] - margin, scale_range[1] + margin)
    in_scale = _scale_order(*scale_range, signal_range[1], 0.5 * tolerance)[0]
    in_signal, signal_wide = _signal_order(*signal_range, 0.5 * tolerance / (1.0 + 2.0 / math.pi * math.log(in_scale)))
    box = _Box(records, scale_range, signal_range, (in_scale, in_signal) if in_scale * in_signal < records.shape[0] else None)
    # two points an axis are the fewest of an interval with a width
    if box.size <= 4 or not (signal_wide or scale_wide):
        return [box]
    values, (low, high) = (a, signal_range) if signal_wide else (s, scale_range)
    below = values <= 0.5 * (low + high)
    pieces = [piece for side in (below, ~below) for piece in _cover(scales, signals, records[side], tolerance, margin)]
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
    grids = []
    for box in _cover(scales, signals, positive, tolerance) if positive.shape[0] else ():
        if box.orders is None:
            kept.append(box.records)
            continue
        points, in_scale = _lagrange(scales[box.records], *box.scale_range, box.orders[0])
        levels, in_signal = _lagrange(signals[box.records], *box.signal_range, box.orders[1])
        # a Chebyshev point next to a = 0 may round to below it
        roots = np.sqrt(np.maximum(levels, 0.0))
        grids.append((np.repeat(points, levels.shape[0]), np.ones(box.size), np.tile(roots, points.shape[0]), (in_scale.T @ in_signal).ravel()))
    rows = np.sort(np.concatenate(kept))
    themselves = log_scale[rows], precision[rows], shift[rows], np.ones(rows.shape[0])
    return CondensedRecords(*(np.concatenate(values) for values in zip(themselves, *grids)))


@dataclass(frozen=True)
class MovingBox:
    """Records of one class whose scales move while their signals stay, as they do with an annotation design's effects.

    At every place of the scales inside ``scale_range`` the sum of the records' log Z is the sum over the box's points (``log_scale`` and
    ``shift`` at P = 1) of ``weight`` times log Z there. The points stay, and so does what the lattice's nodes contribute at them; only the
    weights follow the scales. The error is ``condense``'s, at most the tolerance a record, at every such place and every density."""

    records: I64Array
    scale_range: tuple[float, float]
    log_scale: F64Array
    shift: F64Array
    _in_signal: F64Array

    def weight(self, scales: F64Array) -> F64Array | None:
        """The points' weights with the box's records at ``scales`` (log(u P)); None where one has left the box."""
        low, high = self.scale_range
        if np.any(scales < low) or np.any(scales > high):
            return None
        return (_lagrange(scales, low, high, self.log_scale.shape[0] // self._in_signal.shape[1])[1].T @ self._in_signal).ravel()

    def at_records(self, scales: F64Array, values: F64Array) -> F64Array:
        """A function of (s, a) given at the points, such as d log Z / ds, at each of the records: the transpose of ``weight``."""
        in_scale = _lagrange(scales, *self.scale_range, self.log_scale.shape[0] // self._in_signal.shape[1])[1]
        return np.sum((in_scale @ values.reshape(in_scale.shape[1], -1)) * self._in_signal, axis=1)


def moving_boxes(scales: F64Array, precision: F64Array, shift: F64Array, tolerance: float, margin: float) -> tuple[I64Array, list[MovingBox]]:
    """One class's records with their scales log(u P) free to move by ``margin`` either way: those that stay themselves, and the others' boxes."""
    positive = np.flatnonzero(precision > 0.0)
    signals = np.zeros_like(shift)
    signals[positive] = np.square(shift[positive]) / precision[positive]
    kept, boxes = [np.flatnonzero(~(precision > 0.0))], []
    for box in _cover(scales, signals, positive, tolerance, margin) if positive.shape[0] else ():
        if box.orders is None:
            kept.append(box.records)
            continue
        points = _lagrange(np.zeros(0), *box.scale_range, box.orders[0])[0]
        levels, in_signal = _lagrange(signals[box.records], *box.signal_range, box.orders[1])
        boxes.append(MovingBox(box.records, box.scale_range, np.repeat(points, levels.shape[0]), np.tile(np.sqrt(np.maximum(levels, 0.0)), points.shape[0]), in_signal))
    return np.sort(np.concatenate(kept)), boxes
