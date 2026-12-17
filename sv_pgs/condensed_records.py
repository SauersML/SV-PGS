"""Many records' sum of log Z as a weighted sum over few.

A record enters its log normalizer only through s = log(u P) and a = h^2 / P (P > 0 its cavity precision, h its shift, u its
prior scale): with q_k = e^(s + t_k) at the lattice's nodes t_k and pi the class's masses,

    log Z(s, a) = log sum_k pi_k (1 + q_k)^-1/2 exp(a q_k / (2 (1 + q_k))).

Over a box of the (s, a) plane log Z is interpolated at a tensor grid of Chebyshev points, so the box's records become the
grid's points, weighted by their summed Lagrange polynomials, for log Z and its derivatives in log pi at every density.

The error is bounded for every density. For real s and a = alpha + i beta the phases of Z's terms lie in (0, beta / 2), and for
real a >= 0 and s = x + i y in (-y / 2, a tan(y / 2) / 4): Z has no zero while their spread is below pi. In that strip log Z
less a linear function is bounded by M (``_signal_order``, ``_scale_order``), and n Chebyshev points interpolate it to
4 M rho^(1 - n) / (rho - 1), rho the Bernstein ellipse's parameter (Trefethen, Approximation Theory and Approximation
Practice, Theorem 8.2)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numba
import numpy as np

from sv_pgs._typing import F64Array, I64Array
from sv_pgs.compiled import compiled
from sv_pgs.host_kernels import row_kernel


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


def _scale_height(largest: float, tolerance: float) -> float:
    """The height in s of the ellipses, inside the strip free of zeros at every a in [0, ``largest``].

    With T = tan(y / 2) the phases' spread at height y is atan T + a T / 4, concave in T and at most (1 + a / 4) T, so Newton's steps from
    there to the height wanted stay below it."""
    wanted, quarter = math.pi * _inside(tolerance), 0.25 * largest
    tangent = wanted / (1.0 + quarter)
    for _ in range(2):
        tangent += (wanted - math.atan(tangent) - quarter * tangent) / (1.0 / (1.0 + tangent * tangent) + quarter)
    return 2.0 * math.atan(min(tangent, math.tan(0.5 * wanted)))


def _scale_order(low: float, high: float, largest: float, tolerance: float) -> tuple[int, bool]:
    """Points in s on [low, high] at every a in [0, ``largest``], and whether it is wider than the strip free of zeros.

    With T = tan(y / 2): log Z moves with s at a rate in (-1/2, a / 8), so less its middle slope it moves by at most
    a / 16 + 1/4 of the distance, and that slope adds as much of the height. A term's size grows by at most
    cos(y / 2)^-1/2 exp(a T / 8) and falls by at most exp(-a T / 8), and the phases' spread y / 2 + a T / 4 lowers the sum's size
    by at most the cosine of its half."""
    half_width = 0.5 * (high - low)
    if half_width == 0.0:
        return 1, False
    height, quarter = _scale_height(largest, tolerance), 0.25 * largest
    tangent = math.tan(0.5 * height)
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


def _cover(scales: F64Array, signals: F64Array, records: I64Array, tolerance: float) -> list[_Box]:
    """Boxes that hold the records with few rows together: a box as it is, or its halves' covers where they have fewer. It is cut
    only while wider than the strip free of zeros, first across a, since a smaller largest a widens the strip in s. A tensor
    interpolation errs by its error in s plus that in a times at most 1 + (2 / pi) log n, the Lebesgue constant in s."""
    s, a = scales[records], signals[records]
    scale_range, signal_range = (float(s.min()), float(s.max())), (float(a.min()), float(a.max()))
    in_scale, scale_wide = _scale_order(*scale_range, signal_range[1], 0.5 * tolerance)
    in_signal, signal_wide = _signal_order(*signal_range, 0.5 * tolerance / (1.0 + 2.0 / math.pi * math.log(in_scale)))
    box = _Box(records, scale_range, signal_range, (in_scale, in_signal) if in_scale * in_signal < records.shape[0] else None)
    # two points an axis are the fewest of an interval with a width
    if box.size <= 4 or not (signal_wide or scale_wide):
        return [box]
    values, (low, high) = (a, signal_range) if signal_wide else (s, scale_range)
    below = values <= 0.5 * (low + high)
    pieces = [piece for side in (below, ~below) for piece in _cover(scales, signals, records[side], tolerance)]
    return pieces if sum(piece.size for piece in pieces) < box.size else [box]


_MOMENT_PARTS = 64
"""The most sums the moments are added up in. Their number goes by the records alone, so the weights are the same for any number of threads."""


@compiled(error_model="numpy", fastmath={"contract"})
def _chebyshev(value, low, high, out):
    """out[d] = T_d at ``value`` on [low, high], by turning (cos, sin) through the angle once a degree: its rounding grows as the degree,
    that of the three-term recurrence at the interval's ends as its square."""
    cosine = min(1.0, max(-1.0, (value - 0.5 * (low + high)) / (0.5 * (high - low))))
    sine = np.sqrt((1.0 - cosine) * (1.0 + cosine))
    along, across = 1.0, 0.0
    out[0] = 1.0
    for degree in range(1, out.shape[0]):
        along, across = along * cosine - across * sine, across * cosine + along * sine
        out[degree] = along


@compiled(parallel=True, error_model="numpy", fastmath={"contract"})
def _moments(scales, signals, records, scale_range, signal_range, in_scale, in_signal):
    """[i, j]: the sum over the records of T_i in s times T_j in a."""
    count = records.shape[0]
    parts = min(_MOMENT_PARTS, count // 1024 + 1)
    sums = np.zeros((parts, in_scale, in_signal))
    for part in numba.prange(parts):
        first, second = np.empty(in_scale), np.empty(in_signal)
        for position in range(count * part // parts, count * (part + 1) // parts):
            record = records[position]
            _chebyshev(scales[record], scale_range[0], scale_range[1], first)
            _chebyshev(signals[record], signal_range[0], signal_range[1], second)
            for i in range(in_scale):
                into, factor = sums[part, i], first[i]
                for j in range(in_signal):
                    into[j] += factor * second[j]
    for part in range(1, parts):
        sums[0] += sums[part]
    return sums[0]


def _chebyshev_points(low: float, high: float, order: int) -> tuple[F64Array, F64Array]:
    """``order`` Chebyshev points of the first kind on [low, high], and the matrix (points x degrees) that takes the T_d at a value to
    the points' Lagrange polynomials there, from the discrete orthogonality of the Chebyshev polynomials."""
    angles = np.pi * (np.arange(order) + 0.5) / order
    polynomials = np.cos(angles[:, None] * np.arange(order)) * (2.0 / order)
    polynomials[:, 0] = 1.0 / order
    return 0.5 * (low + high) + 0.5 * (high - low) * np.cos(angles), polynomials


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
        points, from_scale = _chebyshev_points(*box.scale_range, box.orders[0])
        levels, from_signal = _chebyshev_points(*box.signal_range, box.orders[1])
        moments = row_kernel(_moments, box.records.shape[0] * box.size, scales, signals, box.records, box.scale_range, box.signal_range, *box.orders)
        # a Chebyshev point next to a = 0 may round to below it
        roots = np.sqrt(np.maximum(levels, 0.0))
        grids.append((np.repeat(points, levels.shape[0]), np.ones(box.size), np.tile(roots, points.shape[0]), (from_scale @ moments @ from_signal.T).ravel()))
    rows = np.sort(np.concatenate(kept))
    themselves = log_scale[rows], precision[rows], shift[rows], np.ones(rows.shape[0])
    return CondensedRecords(*(np.concatenate(values) for values in zip(themselves, *grids)))
