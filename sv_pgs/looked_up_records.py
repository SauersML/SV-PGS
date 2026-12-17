"""Every sum over the records of log Z and its derivatives, each record looked up in a table.

A record enters its log normalizer only through s = log(u P) and a = h^2 / P: u its prior scale, P its cavity precision, h its shift. During a plan a stays and s moves with the annotations' effects theta, s_j = o_j + log P_j + d_j' theta. So log Z of
a class at one density pi is a function of two numbers, held here in cells of the (s, a) plane by its values F at Chebyshev points, L and A
the points' Lagrange polynomials:

    log Z_j = sum_il L_i(s_j) A_l(a_j) F_il(pi),    F(pi) = log sum_k pi_k (1 + q_k)^-1/2 exp(a q_k / (2 (1 + q_k))),  q_k = e^(s + g_k).

The nodes are visited at the points alone. Read from the other side a record adds the weight L_i(s_j) A_l(a_j) to the points of its cell,
and the sum over the records is the weights' sum over the points, in every derivative: with W the weights, V = sum_j L_i'(s_j) A_l(a_j) d_j
and r, tau a point's responsibilities and their form with a covariance,

    d/d eta = sum W (r - pi)                          d2/d eta2 = sum W (diag r - r r' - diag pi + pi pi')
    d/d theta = sum V F                               d2/d eta d theta = sum r V'
    d2/d theta2 = sum_j (sum_il L_i''(s_j) A_l(a_j) F_il) d_j d_j'

These are the exact derivatives of the looked-up sum. Interpolation errs by at most ``bound`` over all records, at every density and every
theta. For real s and a = alpha + i beta the phases of Z's terms lie in (0, beta / 2), and for real a >= 0 and s = x + i y in
(-y / 2, a tan(y / 2) / 4): Z has no zero while their spread is below pi. In that strip log Z less a linear function is bounded by M
(``_signal_order``, ``_scale_order``), and n Chebyshev points interpolate it to 4 M rho^(1 - n) / (rho - 1), rho the Bernstein ellipse's
parameter (Trefethen, Approximation Theory and Approximation Practice, Theorem 8.2), wherever the cell lies.

A cell's n x m Chebyshev coefficients fall as rho_s^-i rho_a^-l, to the tolerance at i = n and at l = m, and so along i / n + l / m = 1. The
records are summed against the polynomials inside that line alone, half of them, and each evaluation adds to its error what the
coefficients beyond it could give at most: their sizes' sum, for each record of the cell.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal

import numba
import numpy as np

from sv_pgs._typing import F64Array, I64Array
from sv_pgs.compiled import compiled
from sv_pgs.host_kernels import launch

# These set the speed alone. The records of one cell multiplied together, whose products are sums over so many terms; those sorted by
# their cell together, whose design rows a core's second-level cache holds; the most parts summed apart, as many whatever the threads; and the
# rows whose products are one sum of so many terms.
_TOGETHER = 64
_NEAR = 4096
_PARTS = 64
_ROWS = 8
# exp(x) = 2^n exp(r) with n the whole number nearest to x / log 2, so |r| <= log(2) / 2, where the Taylor terms past r^13 / 13! are below
# 1e-17. The high part of log 2 has 24 bits, so n times it is exact. fp64 holds 52 bits below its leading one and, above them, the exponent
# plus 1023: n plus ``_TO_LOWEST_BITS`` has n + 1023 in its lowest bits.
_LOG_2_HIGH = float(np.float32(math.log(2.0)))
_LOG_2_LOW = float(Decimal(2).ln() - Decimal(_LOG_2_HIGH))
_PER_LOG_2 = 1.0 / math.log(2.0)
_EXP_TAYLOR = np.array([1.0 / math.factorial(order) for order in range(14)])
_FRACTION_BITS = 52
_EXPONENT_BIAS = 1023.0
_TO_LOWEST_BITS = 2.0**_FRACTION_BITS + _EXPONENT_BIAS
# What a pass over the records gives beside the weights W: nothing; the slope in theta; the slope's weights V and the curvature in theta.
_VALUE, _SLOPE, _CURVATURE = 0, 1, 2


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


def _scale_order(width: float, largest: float, tolerance: float) -> int:
    """Points in s on an interval of this ``width`` at every a in [0, ``largest``].

    With T = tan(y / 2): log Z moves with s at a rate in (-1/2, a / 8), so less its middle slope it moves by at most
    a / 16 + 1/4 of the distance, and that slope adds as much of the height. A term's size grows by at most
    cos(y / 2)^-1/2 exp(a T / 8) and falls by at most exp(-a T / 8), and the phases' spread y / 2 + a T / 4 lowers the sum's size
    by at most the cosine of its half."""
    half_width, height, quarter = 0.5 * width, _scale_height(largest, tolerance), 0.25 * largest
    tangent = math.tan(0.5 * height)
    spread = 0.5 * height + quarter * tangent
    bound = (
        0.25 * (1.0 + quarter) * (math.hypot(half_width, height) + height)
        - 0.5 * math.log(math.cos(0.5 * height)) - math.log(math.cos(0.5 * spread)) + 0.5 * quarter * tangent + spread
    )
    return _fewest(half_width, height, bound, tolerance)


@dataclass(frozen=True)
class _Stretch:
    """Records of one class whose a lie together: their range, and for each width in s that their cells may have, a cell's points in s and in a
    and the operations for each record and for each cell (``_operations``)."""

    records: I64Array
    signal_range: tuple[float, float]
    wide: bool
    widths: F64Array
    orders: I64Array
    costs: F64Array
    operations: float


def _operations(records, extent, widths: F64Array, costs: F64Array) -> F64Array:
    """The operations of one value and one curvature with cells of each width, where so many ``records`` span ``extent`` in s."""
    return records * costs[..., 0] + np.minimum(records, np.floor(extent / widths) + 1.0) * costs[..., 1]


def _kept(in_scale: int, in_signal: int) -> I64Array:
    """The degrees in s kept at each degree in a: those inside i / n + l / m = 1."""
    return np.array([-(-in_scale * (in_signal - degree) // in_signal) for degree in range(in_signal)])


def _stretch(place: F64Array, signal: F64Array, records: I64Array, tolerance: float, nodes: int, columns: int) -> _Stretch:
    """These records as one stretch, with every width of cells that may take the fewest operations for one value and one curvature.

    A record multiplies each kept polynomial by each design column, twice by itself, and its design row by itself; without a design it is
    visited once a plan. A point takes an exponential a node in each of the two, and multiplies half its responsibilities' products and them
    by the columns. The widths are powers of 2 from twice the strip free of zeros (beyond it the points per width are constant) down to
    where the third derivative in s keeps half of float64's digits: against its own size, 3! M / height^3, the rounding of n points' values
    grows by (n - 1)^6 / (5!! half_width^3) (Markov's inequality)."""
    s, a = place[records], signal[records]
    low, high = float(a.min()), float(a.max())
    height = _scale_height(high, 0.5 * tolerance)
    width, widths, orders, costs = 2.0 ** math.ceil(math.log2(2.0 * height) + 1.0), [], [], []
    while True:
        in_scale = _scale_order(width, high, 0.5 * tolerance)
        in_signal, wide = _signal_order(low, high, 0.5 * tolerance / (1.0 + 2.0 / math.pi * math.log(in_scale)))
        amplified = ((in_scale - 1) ** 2 * height / (0.5 * width)) ** 3 / (math.factorial(3) * 15.0)
        if widths and amplified * math.sqrt(np.finfo(np.float64).eps) > 1.0:
            break
        a_record = 2.0 * float(_kept(in_scale, in_signal).sum()) * (columns + 2) + columns * (columns + 1) if columns else 0.0
        a_point = nodes * (nodes + 2.0 * columns + 2.0 * 2.0 * _EXP_TAYLOR.shape[0])
        widths.append(width)
        orders.append((in_scale, in_signal))
        costs.append((a_record, in_scale * in_signal * a_point))
        width *= 0.5
    operations = _operations(records.shape[0], float(s.max() - s.min()), np.array(widths), np.array(costs))
    return _Stretch(records, (low, high), wide, np.array(widths), np.array(orders), np.array(costs), float(operations.min()))


def _stretches(place: F64Array, signal: F64Array, own: _Stretch, tolerance: float, nodes: int, columns: int) -> list[_Stretch]:
    """``own`` as it is, or cut in the middle of its range of a for as long as that takes fewer operations."""
    low, high = own.signal_range
    below = signal[own.records] <= 0.5 * (low + high)
    if low == high or below.all():
        return [own]
    halves = [_stretch(place, signal, own.records[side], tolerance, nodes, columns) for side in (below, ~below)]
    if not own.wide and sum(half.operations for half in halves) >= own.operations:
        return [own]
    pieces = [piece for half in halves for piece in _stretches(place, signal, half, tolerance, nodes, columns)]
    return pieces if sum(piece.operations for piece in pieces) < own.operations else [own]


@compiled(parallel=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _moved(offset, design, theta, parts, place):
    """Each record's s = o + d' theta, and each part's least and greatest."""
    ends = np.empty((parts.shape[0] - 1, 2))
    for part in numba.prange(parts.shape[0] - 1):
        low, high = np.inf, -np.inf
        for j in range(parts[part], parts[part + 1]):
            s = offset[j]
            for e in range(theta.shape[0]):
                s += design[j, e] * theta[e]
            place[j], low, high = s, min(low, s), max(high, s)
        ends[part, 0], ends[part, 1] = low, high
    return ends


@compiled(error_model="numpy")
def _entry(entries, distinct, start, number):
    """Where ``number`` stands in the hash table ``entries`` of a part's ``distinct`` cells, or the free entry where it belongs."""
    mask = entries.shape[0] - 1
    at = number & mask
    while entries[at] >= 0 and distinct[start + entries[at]] != number:
        at = (at + 1) & mask
    return at


@compiled(error_model="numpy")
def _tell_apart(cell, start, stop, distinct, counts):
    """Replace a part's cells by their places among its distinct ones, which go, with the records in each, to ``distinct`` and ``counts`` from
    ``start`` on. Returns how many there are. Time and memory go by the cells in use, not by their range."""
    entries, used = np.full(_TOGETHER, -1), 0
    for j in range(start, stop):
        at = _entry(entries, distinct, start, cell[j])
        if entries[at] < 0:
            entries[at], distinct[start + used], counts[start + used] = used, cell[j], 0
            used += 1
        cell[j] = entries[at]
        counts[start + cell[j]] += 1
        if 2 * used > entries.shape[0]:
            entries = np.full(2 * entries.shape[0], -1)
            for k in range(used):
                entries[_entry(entries, distinct, start, distinct[start + k])] = k
    return used


@compiled(parallel=True, error_model="numpy")
def _cells(parts, stretch_of, width, place, cell):
    """Each record's cell, as its place among the cells that hold records, which are in the order of the stretches and of s. Returns each of
    these cells' stretch, number and records, and each part's first and last."""
    count = parts.shape[0] - 1
    distinct, counts, used = np.empty(cell.shape[0], dtype=np.int64), np.empty(cell.shape[0], dtype=np.int64), np.empty(count, dtype=np.int64)
    for part in numba.prange(count):
        for j in range(parts[part], parts[part + 1]):
            cell[j] = np.int64(np.floor(place[j] / width[stretch_of[part]]))
        used[part] = _tell_apart(cell, parts[part], parts[part + 1], distinct, counts)
    most = used.sum()
    slot_stretch, slot_cell, slot_records = np.empty(most, dtype=np.int64), np.empty(most, dtype=np.int64), np.zeros(most, dtype=np.int64)
    reach, slots, first = np.empty((count, 2), dtype=np.int64), 0, 0
    while first < count:
        last, filled = first, 0
        every = np.empty(used[first:][stretch_of[first:] == stretch_of[first]].sum(), dtype=np.int64)
        while last < count and stretch_of[last] == stretch_of[first]:
            every[filled : filled + used[last]] = distinct[parts[last] : parts[last] + used[last]]
            filled += used[last]
            last += 1
        own = np.unique(every)
        slot_stretch[slots : slots + own.shape[0]], slot_cell[slots : slots + own.shape[0]] = stretch_of[first], own
        for part in range(first, last):
            reach[part, 0], reach[part, 1] = most, -1
            for k in range(parts[part], parts[part] + used[part]):
                slot = slots + np.searchsorted(own, distinct[k])
                slot_records[slot] += counts[k]
                distinct[k], reach[part, 0], reach[part, 1] = slot, min(reach[part, 0], slot), max(reach[part, 1], slot)
        slots, first = slots + own.shape[0], last
    for part in numba.prange(count):
        for j in range(parts[part], parts[part + 1]):
            cell[j] = distinct[parts[part] + cell[j]]
    return slot_stretch[:slots].copy(), slot_cell[:slots].copy(), slot_records[:slots].copy(), reach


@compiled(error_model="numpy", fastmath={"reassoc", "contract", "nnan", "nsz"})
def _responsibilities(logs, half, gone, roots, powers, power_bits, share):
    """log sum_k pi_k (1 + q_k)^-1/2 exp(a q_k / (2 (1 + q_k))) with ``half`` = a / 2, ``gone`` = q / (1 + q) and ``roots`` = (1 + q)^-1/2 (or,
    for the logarithm plus log c, c times that), and each term's part of the sum in ``share``. The largest exponent is taken out, so the sum is at least that node's root. No calls and no
    branches in the loops: they run in vector instructions."""
    most, total = -np.inf, 0.0
    for k in range(share.shape[0]):
        share[k] = logs[k] + half * gone[k]
        most = share[k] if share[k] > most else most
    lowest = -_EXPONENT_BIAS / _PER_LOG_2
    for k in range(share.shape[0]):
        x = share[k] - most
        x = x if x > lowest else lowest
        n = np.floor(x * _PER_LOG_2 + 0.5)
        r = (x - n * _LOG_2_HIGH) - n * _LOG_2_LOW
        exp_r = _EXP_TAYLOR[-1]
        for order in range(_EXP_TAYLOR.shape[0] - 2, -1, -1):
            exp_r = exp_r * r + _EXP_TAYLOR[order]
        share[k] = roots[k] * exp_r
        powers[k] = n + _TO_LOWEST_BITS
    for k in range(share.shape[0]):
        power_bits[k] <<= _FRACTION_BITS
    for k in range(share.shape[0]):
        share[k] *= powers[k]
        total += share[k]
    inverse = 1.0 / total
    for k in range(share.shape[0]):
        share[k] *= inverse
    return np.log(total) + most


@compiled(parallel=True, error_model="numpy")
def _at_points(slot_stretch, slot_cell, begin, width, middle, half_range, in_scale, in_signal, class_of, log_density, exp_grid, values, shares):
    """F and the responsibilities r at each point of the cells in use, the one place where the nodes are visited."""
    nodes = exp_grid.shape[0]
    for slot in numba.prange(slot_stretch.shape[0]):
        t = slot_stretch[slot]
        n, m, logs = in_scale[t], in_signal[t], log_density[class_of[t]]
        gone, roots, powers = np.empty(nodes), np.empty(nodes), np.empty(nodes)
        power_bits = powers.view(np.int64)
        for i in range(n):
            # 1 and q over e^high, so neither overflows at any s, and the roots times e^(high / 2)
            s = width[t] * (slot_cell[slot] + 0.5 + 0.5 * np.cos(np.pi * (i + 0.5) / n))
            high = max(s, 0.0)
            one, base = np.exp(-high), np.exp(s - high)
            for k in range(nodes):
                gone[k] = base * exp_grid[k] / (one + base * exp_grid[k])
                roots[k] = 1.0 / np.sqrt(one + base * exp_grid[k])
            for l in range(m):
                # a Chebyshev point next to a = 0 may round to below it
                half, point = 0.5 * max(middle[t] + half_range[t] * np.cos(np.pi * (l + 0.5) / m), 0.0), begin[slot] + i * m + l
                values[point] = _responsibilities(logs, half, gone, roots, powers, power_bits, shares[point]) - 0.5 * high


@compiled(error_model="numpy")
def _beyond(coefficients, kept, slot_stretch, slot_records, begin, in_scale, in_signal):
    """The most that the coefficients which are not kept could add to the sum over the records."""
    total = 0.0
    for slot in range(slot_stretch.shape[0]):
        t, sizes = slot_stretch[slot], 0.0
        for l in range(in_signal[t]):
            for i in range(kept[t, l], in_scale[t]):
                sizes += abs(coefficients[begin[slot] + i * in_signal[t] + l, 0])
        total += slot_records[slot] * sizes
    return total


@compiled(parallel=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _through(transforms, transposed, slot_stretch, begin, in_scale, in_signal, given, out):
    """Per cell the Chebyshev coefficients, in s and in a, of functions given at its points; ``transposed``, the points' weights from the
    records' sums against the Chebyshev polynomials."""
    for slot in numba.prange(slot_stretch.shape[0]):
        n, m = in_scale[slot_stretch[slot]], in_signal[slot_stretch[slot]]
        half_way = np.zeros((n * m, given.shape[1]))
        for i in range(n):
            for j in range(n):
                factor = transforms[n, j, i] if transposed else transforms[n, i, j]
                for l in range(m):
                    for e in range(given.shape[1]):
                        half_way[i * m + l, e] += factor * given[begin[slot] + j * m + l, e]
        for i in range(n):
            for l in range(m):
                into = out[begin[slot] + i * m + l]
                into[:] = 0.0
                for j in range(m):
                    factor = transforms[m, j, l] if transposed else transforms[m, l, j]
                    for e in range(given.shape[1]):
                        into[e] += factor * half_way[i * m + j, e]


@compiled(error_model="numpy", fastmath={"reassoc", "contract"})
def _gather(rows, number, width, n, m, wanted, place, level, design, basis, near, columns):
    """The records ``rows`` of one cell side by side: the Chebyshev polynomials at their s and as many derivatives in s as are ``wanted``
    (``basis[derivative, degree]``), those at their a (``near``) and, for any derivative, their design. Returns how many, filled with zeros to
    whole vectors."""
    count = rows.shape[0]
    full = (count + 7) // 8 * 8
    step = 2.0 / width
    for i in range(count):
        j = rows[i]
        basis[0, 1, i] = step * place[j] - 2.0 * number - 1.0
        near[0, i], near[1, i] = 1.0, level[j]
        if wanted != _VALUE:
            for e in range(design.shape[1]):
                columns[e, i] = design[j, e]
    for i in range(count, full):
        basis[0, 1, i], near[0, i], near[1, i] = 0.0, 0.0, 0.0
        columns[:, i] = 0.0
    for degree in range(2, m):
        for i in range(full):
            near[degree, i] = 2.0 * near[1, i] * near[degree - 1, i] - near[degree - 2, i]
    basis[0, 0, :full], basis[1:, 0, :full] = 1.0, 0.0
    basis[1, 1, :full], basis[2:, 1, :full] = step, 0.0
    for degree in range(2, n):
        for derivative in range(wanted + 1):
            lower, factor = max(derivative - 1, 0), 2.0 * derivative * step
            for i in range(full):
                basis[derivative, degree, i] = (
                    2.0 * basis[0, 1, i] * basis[derivative, degree - 1, i] - basis[derivative, degree - 2, i] + factor * basis[lower, degree - 1, i]
                )
    return full


@compiled(error_model="numpy", fastmath={"reassoc", "contract"})
def _add_products(work, own, columns, stop, full, out, row, start):
    """out[row, start + e] += sum_i work[own, i] columns[e, i] for e below ``stop``, ``_ROWS`` columns at a time. Here and below arrays are
    indexed whole: a view of a row is counted by Numba, which takes longer than the row's own sum."""
    for first in range(0, stop, _ROWS):
        q = r = s = t = u = v = w = x = 0.0
        for i in range(full):
            factor = work[own, i]
            q += factor * columns[first, i]
            r += factor * columns[first + 1, i]
            s += factor * columns[first + 2, i]
            t += factor * columns[first + 3, i]
            u += factor * columns[first + 4, i]
            v += factor * columns[first + 5, i]
            w += factor * columns[first + 6, i]
            x += factor * columns[first + 7, i]
        at = start + first
        out[row, at] += q
        out[row, at + 1] += r
        out[row, at + 2] += s
        out[row, at + 3] += t
        out[row, at + 4] += u
        out[row, at + 5] += v
        out[row, at + 6] += w
        out[row, at + 7] += x


@compiled(error_model="numpy", fastmath={"reassoc", "contract"})
def _combine(factors, row, start, columns, full, work, into):
    """work[into, i] = sum_e factors[row, start + e] columns[e, i], ``_ROWS`` columns at a time."""
    for i in range(full):
        work[into, i] = 0.0
    for first in range(0, columns.shape[0], _ROWS):
        at = start + first
        q, r, s, t = factors[row, at], factors[row, at + 1], factors[row, at + 2], factors[row, at + 3]
        u, v, w, x = factors[row, at + 4], factors[row, at + 5], factors[row, at + 6], factors[row, at + 7]
        for i in range(full):
            work[into, i] += (
                q * columns[first, i] + r * columns[first + 1, i] + s * columns[first + 2, i] + t * columns[first + 3, i]
                + u * columns[first + 4, i] + v * columns[first + 5, i] + w * columns[first + 6, i] + x * columns[first + 7, i]
            )


@compiled(error_model="numpy", fastmath={"reassoc", "contract"})
def _add_record_sums(full, m, kept, t, basis, near, columns, wanted, coefficients, at_point, out, at_sum, work, slopes, curvatures, part):
    """What ``_gather``'s records add to the sums of ``_record_sums``: ``at_point`` is their cell's first row of ``coefficients``, ``at_sum``
    of ``out``."""
    for i in range(full):
        work[0, i], work[1, i] = 0.0, 0.0
    for l in range(m):
        for degree in range(kept[t, l]):
            index, total = degree * m + l, 0.0
            for i in range(full):
                total += basis[0, degree, i] * near[l, i]
            out[at_sum + index, 0] += total
            if wanted == _VALUE or degree == 0:
                continue
            factor = coefficients[at_point + index, 0]
            if wanted == _SLOPE:
                for i in range(full):
                    work[0, i] += factor * basis[1, degree, i] * near[l, i]
                continue
            for i in range(full):
                work[2, i] = basis[1, degree, i] * near[l, i]
                work[1, i] += factor * basis[2, degree, i] * near[l, i]
            _add_products(work, 2, columns, columns.shape[0], full, out, at_sum + index, 1)
    if wanted == _SLOPE:
        _add_products(work, 0, columns, columns.shape[0], full, slopes, part, 0)
    if wanted == _CURVATURE:
        for e in range(columns.shape[0]):
            for i in range(full):
                work[2, i] = work[1, i] * columns[e, i]
            _add_products(work, 2, columns, (e // _ROWS + 1) * _ROWS, full, curvatures, part * columns.shape[0] + e, 0)


@compiled(error_model="numpy", fastmath={"reassoc", "contract"})
def _add_trace_sums(full, m, kept, t, basis, near, columns, covariance, coefficients, at_point, out, at_sum, work, slopes, part):
    """What ``_gather``'s records add to the sums of ``_record_sums`` for the trace gradient."""
    for i in range(full):
        work[0, i], work[1, i] = 0.0, 0.0
    for e in range(columns.shape[0]):
        _combine(covariance, e, 0, columns, full, work, 2)
        for i in range(full):
            work[0, i] += work[2, i] * columns[e, i]
    for l in range(m):
        for degree in range(1, kept[t, l]):
            index, total = degree * m + l, 0.0
            value, trace = coefficients[at_point + index, 0], coefficients[at_point + index, 1]
            _combine(coefficients, at_point + index, 2, columns, full, work, 2)
            for i in range(full):
                total += basis[2, degree, i] * near[l, i] * work[0, i]
                work[1, i] += near[l, i] * (
                    trace * basis[1, degree, i] + value * basis[3, degree, i] * work[0, i] + 2.0 * basis[2, degree, i] * work[2, i]
                )
            out[at_sum + index, 0] += total
    _add_products(work, 1, columns, columns.shape[0], full, slopes, part, 0)


@compiled(parallel=True, error_model="numpy")
def _record_sums(
    parts, stretch_of, width, in_scale, in_signal, kept, slot_cell, reach, begin, place, cell, level, design, wanted, covariance, coefficients,
):
    """The one pass over the records. ``wanted`` below ``_CURVATURE``: their sums against each cell's Chebyshev polynomials in s and in a,
    which are the weights W seen from the coefficients, and the slope in theta of the sum with these ``coefficients``. ``_CURVATURE``: beside W those of
    the derivative times each design column, V, and the curvature in theta. Above it: the sums of the second derivative times d' C d, C the
    ``covariance`` of theta, and the slope in theta of the form of all blocks (``LookedUpRecords.trace_gradient``). The design's columns count
    as filled with zeros to a multiple of ``_ROWS`` everywhere but in ``design`` itself."""
    count, size = parts.shape[0] - 1, (design.shape[1] + _ROWS - 1) // _ROWS * _ROWS
    each = 1 + size if wanted == _CURVATURE else 1
    room = np.zeros(count + 1, dtype=np.int64)
    for part in range(count):
        room[part + 1] = room[part] + begin[reach[part, 1] + 1] - begin[reach[part, 0]]
    apart, slopes, curvatures = np.zeros((room[-1], each)), np.zeros((count, size)), np.zeros((count * size, size))
    most = max(2, in_scale.max())
    for part in numba.prange(count):
        basis, near = np.empty((4, most, _TOGETHER)), np.empty((max(2, in_signal.max()), _TOGETHER))
        columns, work, order = np.zeros((size, _TOGETHER)), np.empty((3, _TOGETHER)), np.empty(_NEAR, dtype=np.int64)
        t = stretch_of[part]
        n, m = in_scale[t], in_signal[t]
        for start in range(parts[part], parts[part + 1], _NEAR):
            stop = min(start + _NEAR, parts[part + 1])
            low = cell[start:stop].min()
            ends = np.zeros(cell[start:stop].max() - low + 2, dtype=np.int64)
            for j in range(start, stop):
                ends[cell[j] - low + 1] += 1
            for c in range(1, ends.shape[0]):
                ends[c] += ends[c - 1]
            for j in range(start, stop):
                order[ends[cell[j] - low]] = j
                ends[cell[j] - low] += 1
            first = 0
            for c in range(ends.shape[0] - 1):
                if ends[c] == first:
                    continue
                slot = low + c
                at_sum = room[part] + begin[slot] - begin[reach[part, 0]]
                for these in range(first, ends[c], _TOGETHER):
                    rows = order[these : min(these + _TOGETHER, ends[c])]
                    full = _gather(rows, slot_cell[slot], width[t], n, m, wanted, place, level, design, basis, near, columns)
                    if wanted <= _CURVATURE:
                        _add_record_sums(full, m, kept, t, basis, near, columns, wanted, coefficients, begin[slot], apart, at_sum, work, slopes, curvatures, part)
                    else:
                        _add_trace_sums(full, m, kept, t, basis, near, columns, covariance, coefficients, begin[slot], apart, at_sum, work, slopes, part)
                first = ends[c]
    sums = np.zeros((begin[-1], each))
    for part in range(count):
        sums[begin[reach[part, 0]] : begin[reach[part, 1] + 1]] += apart[room[part] : room[part + 1]]
        if part:
            slopes[0] += slopes[part]
            curvatures[:size] += curvatures[part * size : (part + 1) * size]
    return sums, slopes[0], curvatures[:size]


@compiled(parallel=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _point_sums(tasks, masses, weights, shares, squares_too):
    """Over each class's points, with D = r - pi, W their weights and V the rest of their row: sum W D, and where ``squares_too`` the
    lower triangle of sum W D D' and sum D V'. ``tasks`` are (class, first point, end), summed apart and added in their order."""
    count, classes, nodes, size = tasks.shape[0], masses.shape[0], masses.shape[1], weights.shape[1] - 1
    squares = nodes if squares_too else 0
    summed, outer, cross = np.zeros((count, nodes)), np.zeros((count, squares, nodes)), np.zeros((count, squares, size))
    for task in numba.prange(count):
        position, start, stop = tasks[task]
        deviations, scaled, beside = np.empty((_ROWS, nodes)), np.empty((_ROWS, nodes)), np.empty((_ROWS, size))
        for first in range(start, stop, _ROWS):
            here = min(_ROWS, stop - first)
            deviations[here:], scaled[here:] = 0.0, 0.0
            for i in range(here):
                weight = weights[first + i, 0]
                for k in range(nodes):
                    deviations[i, k] = shares[first + i, k] - masses[position, k]
                    scaled[i, k] = weight * deviations[i, k]
                    summed[task, k] += scaled[i, k]
            if not squares_too:
                continue
            for i in range(_ROWS):
                for column in range(size):
                    beside[i, column] = weights[first + i, 1 + column] if i < here else 0.0
            for k in range(nodes):
                q, r, s, t = scaled[0, k], scaled[1, k], scaled[2, k], scaled[3, k]
                u, v, w, x = scaled[4, k], scaled[5, k], scaled[6, k], scaled[7, k]
                for l in range(k + 1):
                    outer[task, k, l] += (
                        q * deviations[0, l] + r * deviations[1, l] + s * deviations[2, l] + t * deviations[3, l]
                        + u * deviations[4, l] + v * deviations[5, l] + w * deviations[6, l] + x * deviations[7, l]
                    )
                q, r, s, t = deviations[0, k], deviations[1, k], deviations[2, k], deviations[3, k]
                u, v, w, x = deviations[4, k], deviations[5, k], deviations[6, k], deviations[7, k]
                for l in range(size):
                    cross[task, k, l] += (
                        q * beside[0, l] + r * beside[1, l] + s * beside[2, l] + t * beside[3, l]
                        + u * beside[4, l] + v * beside[5, l] + w * beside[6, l] + x * beside[7, l]
                    )
    in_class, outers, crosses = np.zeros((classes, nodes)), np.zeros((classes, squares, nodes)), np.zeros((classes, squares, size))
    for k in numba.prange(nodes):
        for task in range(count):
            position = tasks[task, 0]
            in_class[position, k] += summed[task, k]
            if squares_too:
                outers[position, k, : k + 1] += outer[task, k, : k + 1]
                crosses[position, k] += cross[task, k]
    return in_class, outers, crosses


@compiled(parallel=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _point_forms(tasks, within, between, shares, applied, tables):
    """At each point, with E and B its class's blocks ``within`` the densities and ``between`` them and theta: diag E - 2 E r (``applied``),
    and tau = diag(E)' r - r' E r and B' r (``tables`` from the second column on)."""
    nodes, size = within.shape[1], between.shape[2]
    whole = nodes // _ROWS * _ROWS
    for task in numba.prange(tasks.shape[0]):
        position, start, stop = tasks[task]
        product = np.empty(nodes)
        for point in range(start, stop):
            product[:] = 0.0
            for k in range(0, whole, _ROWS):
                q, r, s, t = shares[point, k], shares[point, k + 1], shares[point, k + 2], shares[point, k + 3]
                u, v, w, x = shares[point, k + 4], shares[point, k + 5], shares[point, k + 6], shares[point, k + 7]
                for l in range(nodes):
                    product[l] += (
                        q * within[position, k, l] + r * within[position, k + 1, l] + s * within[position, k + 2, l] + t * within[position, k + 3, l]
                        + u * within[position, k + 4, l] + v * within[position, k + 5, l] + w * within[position, k + 6, l] + x * within[position, k + 7, l]
                    )
            for k in range(whole, nodes):
                for l in range(nodes):
                    product[l] += shares[point, k] * within[position, k, l]
            tables[point, 1:], tau = 0.0, 0.0
            for k in range(nodes):
                share, own = shares[point, k], within[position, k, k]
                applied[point, k] = own - 2.0 * product[k]
                tau += share * (own - product[k])
                for column in range(size):
                    tables[point, 2 + column] += share * between[position, k, column]
            tables[point, 1] = tau


@compiled(parallel=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _point_slopes(tasks, between, weights, by_form, shares, applied):
    """Per class the gradient in eta of sum W tau + 2 sum r' B V + sum Q F over its points, Q ``by_form``."""
    count, nodes, size = tasks.shape[0], shares.shape[1], between.shape[2]
    apart = np.zeros((count, nodes))
    for task in numba.prange(count):
        position, start, stop = tasks[task]
        inner = np.empty(nodes)
        for point in range(start, stop):
            mean = 0.0
            for k in range(nodes):
                total = 0.0
                for column in range(size):
                    total += between[position, k, column] * weights[point, 1 + column]
                inner[k] = weights[point, 0] * applied[point, k] + 2.0 * total
                mean += shares[point, k] * inner[k]
            for k in range(nodes):
                apart[task, k] += shares[point, k] * (inner[k] - mean + by_form[point])
    found = np.zeros((between.shape[0], nodes))
    for task in range(count):
        found[tasks[task, 0]] += apart[task]
    return found


@dataclass
class _Place:
    """The records at one theta: each stretch's cells there, those that hold records, where each one's points begin and, once a pass over the
    records has made them, the points' weights W and V."""

    theta: F64Array
    width: F64Array
    in_scale: I64Array
    in_signal: I64Array
    kept: I64Array
    slot_stretch: I64Array
    slot_cell: I64Array
    slot_records: I64Array
    reach: I64Array
    begin: I64Array
    weights: F64Array | None = None


class LookedUpRecords:
    """The records of one prior and one cavity. ``bound`` holds for the value of the sum over all of them, in nats.

    A precision P is a column's own square over the noise, so it is 0 where the column is constant among a model's people or lies in the
    covariates' span. The data then say nothing about the effect (h = 0 too), and its log Z is 0 under every prior: it has no place here.

    ``log_scale`` are the records' log u at ``theta``, where the stretches are laid out. They serve every other theta too: at each one a
    stretch's cells have the width that takes the fewest operations for the range its records span there. All results are in the
    coordinates of the densities' logarithms, class after class, and of theta."""

    def __init__(
        self, class_rows: tuple[I64Array, ...], log_scale: F64Array, design: F64Array, theta: F64Array, grid: F64Array,
        precision: F64Array, shift: F64Array, tolerance: float,
    ) -> None:
        if not np.all(precision >= 0.0) or not np.any(precision):
            raise ValueError(f"of {precision.shape[0]} records' cavity precisions {int(np.sum(precision > 0.0))} are positive and {int(np.sum(~(precision >= 0.0)))} below 0 or no number")
        class_rows = tuple(rows[precision[rows] > 0.0] for rows in class_rows)
        # where P = 0 any number serves, no class holds the record
        precision = np.where(precision > 0.0, precision, 1.0)
        self.exp_grid, self.columns, self.classes = np.exp(grid), design.shape[1], len(class_rows)
        self.sizes, self.bound = np.array([rows.shape[0] for rows in class_rows]), tolerance * sum(rows.shape[0] for rows in class_rows)
        place, signal = log_scale + np.log(precision), np.square(shift) / precision
        found = [
            (position, piece) for position, rows in enumerate(class_rows) if rows.shape[0]
            for piece in _stretches(place, signal, _stretch(place, signal, rows, tolerance, grid.shape[0], self.columns), tolerance, grid.shape[0], self.columns)
        ]
        stretches = [piece for _position, piece in found]
        self.class_of = np.array([position for position, _piece in found])
        self.counts, options = np.array([piece.records.shape[0] for piece in stretches]), max(piece.widths.shape[0] for piece in stretches)
        self.widths, self.costs = np.ones((len(stretches), options)), np.full((len(stretches), options, 2), np.inf)
        self.in_scale, self.in_signal = (np.zeros((len(stretches), options), dtype=np.int64) for _axis in range(2))
        self.kept = np.zeros((len(stretches), options, max(int(piece.orders[:, 1].max()) for piece in stretches)), dtype=np.int64)
        for t, piece in enumerate(stretches):
            here = slice(piece.widths.shape[0])
            self.widths[t, here], self.costs[t, here], self.in_scale[t, here], self.in_signal[t, here] = piece.widths, piece.costs, *piece.orders.T
            for option, (in_scale, in_signal) in enumerate(piece.orders):
                self.kept[t, option, :in_signal] = _kept(in_scale, in_signal)
        order = np.concatenate([piece.records[np.argsort(place[piece.records])] for piece in stretches])
        low, high = np.array([piece.signal_range for piece in stretches]).T
        self.middle, self.half_range = 0.5 * (low + high), 0.5 * (high - low)
        # each record's a on its stretch's [-1, 1]
        stretch = np.repeat(np.arange(len(stretches)), self.counts)
        self.level = np.clip((signal[order] - self.middle[stretch]) / np.where(high > low, self.half_range, 1.0)[stretch], -1.0, 1.0)
        self.design = np.ascontiguousarray(design[order])
        self.offset = place[order] - self.design @ theta
        # no part holds records of two stretches
        parts, starts = min(_PARTS, order.shape[0] // _TOGETHER + 1), np.concatenate([[0], np.cumsum(self.counts)])
        self.parts = np.union1d(np.arange(parts + 1) * order.shape[0] // parts, starts)
        self.stretch_of = np.searchsorted(starts, self.parts[:-1], side="right") - 1
        self.place, self.cell = np.empty(order.shape[0]), np.empty(order.shape[0], dtype=np.int64)
        most = int(max(self.in_scale.max(), self.in_signal.max()))
        self.transforms = np.zeros((most + 1, most, most))
        for n in np.setdiff1d([self.in_scale, self.in_signal], [0]):
            degrees = np.arange(n)
            self.transforms[n, :n, :n] = np.cos(np.pi * degrees[:, None] * (degrees[None, :] + 0.5) / n) * (2.0 / n)
            self.transforms[n, 0] *= 0.5
        self.at: _Place | None = None
        self.shares = np.empty((0, grid.shape[0]))

    def _laid(self, offset: F64Array, design: F64Array, theta: F64Array) -> _Place:
        """The cells for the records at s = ``offset`` + ``design`` theta. The records' own places in them are held for the newest ones alone."""
        low, high = launch(_moved, offset, design, theta, self.parts, self.place).T
        every = np.arange(self.counts.shape[0])
        first = np.searchsorted(self.stretch_of, every)
        extent = np.maximum.reduceat(high, first) - np.minimum.reduceat(low, first)
        own = every, np.argmin(_operations(self.counts[:, None], extent[:, None], self.widths, self.costs), axis=1)
        width, in_scale, in_signal, kept = self.widths[own], self.in_scale[own], self.in_signal[own], self.kept[own]
        slots = launch(_cells, self.parts, self.stretch_of, width, self.place, self.cell)
        begin = np.concatenate([[0], np.cumsum((in_scale * in_signal)[slots[0]])])
        return _Place(theta, width, in_scale, in_signal, kept, *slots, begin)

    def _at(self, theta: F64Array) -> _Place:
        if self.at is None or not np.array_equal(self.at.theta, theta):
            self.at = self._laid(self.offset, self.design, np.array(theta, dtype=np.float64))
        return self.at

    def _points(self, at: _Place, log_density: F64Array) -> tuple[F64Array, F64Array, I64Array]:
        """F and r at the points of the cells in use, r in memory that the next call uses again; and the points as (class, first, end)."""
        count = int(at.begin[-1])
        if self.shares.shape[0] < count:
            self.shares = np.empty((count, self.exp_grid.shape[0]))
        values, shares = np.empty(count), self.shares[:count]
        launch(
            _at_points, at.slot_stretch, at.slot_cell, at.begin, at.width, self.middle, self.half_range, at.in_scale, at.in_signal,
            self.class_of, log_density, self.exp_grid, values, shares,
        )
        ends = at.begin[np.searchsorted(self.class_of[at.slot_stretch], np.arange(self.classes + 1))]
        step = -(-count // (_PARTS * _ROWS)) * _ROWS
        return values, shares, np.array([
            (position, first, min(first + step, stop)) for position, (start, stop) in enumerate(zip(ends[:-1], ends[1:])) for first in range(start, stop, step)
        ])

    def _through(self, at: _Place, given: F64Array, transposed: bool) -> F64Array:
        out = np.empty_like(given)
        launch(_through, self.transforms, transposed, at.slot_stretch, at.begin, at.in_scale, at.in_signal, given, out)
        return out

    def _sums(self, at: _Place, wanted: int, coefficients: F64Array, covariance: F64Array) -> tuple[F64Array, F64Array, F64Array]:
        wide = -(-self.columns // _ROWS) * _ROWS
        padded = np.zeros((wide, wide))
        padded[: self.columns, : self.columns] = covariance
        if coefficients.shape[1] > 1:
            coefficients = np.hstack([coefficients, np.zeros((coefficients.shape[0], wide - self.columns))])
        sums, slope, curvature = launch(
            _record_sums, self.parts, self.stretch_of, at.width, at.in_scale, at.in_signal, at.kept, at.slot_cell, at.reach,
            at.begin, self.place, self.cell, self.level, self.design, wanted, padded, coefficients,
        )
        sums = np.ascontiguousarray(sums[:, : 1 + self.columns])
        return self._through(at, sums, True), slope[: self.columns], curvature[: self.columns, : self.columns]

    def _weighed(self, at: _Place, values: F64Array, wanted: int) -> tuple[F64Array, float, F64Array, F64Array]:
        """The points' weights [W, V], the most by which the sum they give is off, and the slope and the curvature in theta. Without a design
        W is made once for all densities."""
        wanted = wanted if self.columns else _VALUE
        slope, curvature = np.zeros(self.columns), np.zeros((self.columns, self.columns))
        coefficients = self._through(at, values[:, None], False)
        if wanted != _VALUE or at.weights is None:
            at.weights, slope, curvature = self._sums(at, wanted, coefficients, np.zeros((self.columns, self.columns)))
        beyond = _beyond(coefficients, at.kept, at.slot_stretch, at.slot_records, at.begin, at.in_scale, at.in_signal)
        return at.weights, self.bound + beyond, slope, curvature

    def _value(self, at: _Place, log_density: F64Array) -> tuple[float, float]:
        values = self._points(at, log_density)[0]
        weights, error, _slope, _curvature = self._weighed(at, values, _VALUE)
        return float(weights[:, 0] @ values), error

    def value(self, log_density: F64Array, theta: F64Array) -> tuple[float, float]:
        """sum_j log Z_j, with ``log_density`` the classes' log pi, and the most by which it is off."""
        return self._value(self._at(theta), log_density)

    def along(self, log_densities: F64Array, theta: F64Array, direction: F64Array, steps: F64Array) -> tuple[F64Array, F64Array]:
        """``value`` at each theta + t ``direction`` for t in ``steps``, with each step's own ``log_densities``. A record moves by t times one number,
        its slope, and not at all where the direction leaves theta as it is: then its weights serve every step."""
        start, slope = np.empty_like(self.offset), np.empty_like(self.offset)
        launch(_moved, self.offset, self.design, np.array(theta, dtype=np.float64), self.parts, start)
        launch(_moved, np.zeros_like(self.offset), self.design, np.array(direction, dtype=np.float64), self.parts, slope)
        # the held records' places go to the line
        self.at, at, still, found = None, None, not slope.any(), np.empty((steps.shape[0], 2))
        for index, (step, log_density) in enumerate(zip(steps, log_densities)):
            if at is None or not still:
                at = self._laid(start, slope[:, None], np.array([step]))
            found[index] = self._value(at, log_density)
        return found[:, 0], found[:, 1]

    def objective(self, log_density: F64Array, theta: F64Array, hessian_too: bool = True) -> tuple[float, float, float, F64Array, F64Array]:
        """(sum_j log Z_j, the most by which it is off, the sum of its terms' sizes, its gradient and its Hessian); the Hessian zero unless it
        is asked for."""
        at = self._at(theta)
        values, shares, tasks = self._points(at, log_density)
        weights, error, slope, curvature = self._weighed(at, values, _CURVATURE if hessian_too else _SLOPE)
        masses, densities = np.exp(log_density), log_density.size
        summed, outer, cross = launch(_point_sums, tasks, masses, weights, shares, hessian_too)
        gradient, hessian = np.zeros(densities + self.columns), np.zeros((densities + self.columns,) * 2)
        gradient[:densities], gradient[densities:] = summed.ravel(), weights[:, 1:].T @ values if hessian_too else slope
        if hessian_too:
            for position, (total, mass) in enumerate(zip(summed, masses)):
                span, products = slice(position * mass.shape[0], (position + 1) * mass.shape[0]), outer[position]
                hessian[span, span] = np.diag(total) - np.tril(products) - np.tril(products, -1).T - np.outer(total, mass) - np.outer(mass, total)
                hessian[span, densities:], hessian[densities:, span] = cross[position], cross[position].T
            hessian[densities:, densities:] = np.tril(curvature) + np.tril(curvature, -1).T
        return float(weights[:, 0] @ values), error, float(np.abs(weights[:, 0]) @ np.abs(values)), gradient, hessian

    def trace_gradient(self, log_density: F64Array, theta: F64Array, covariance: F64Array) -> F64Array:
        """The gradient of tr(C H), H the Hessian of ``objective`` and C the fixed ``covariance``.

        With C's blocks E over a class's densities, B between them and theta and G over theta, and tau = diag(E)' r - r' E r at a point,
        tr(C H) = sum W tau + 2 sum r' B V + sum_j d_j' G d_j sum_il L_i''(s_j) A_l(a_j) F_il, less tau at pi for each record."""
        at = self._at(theta)
        values, shares, tasks = self._points(at, log_density)
        if at.weights is None or at.weights.shape[1] != 1 + self.columns:
            self._weighed(at, values, _CURVATURE)
        nodes, densities = log_density.shape[1], log_density.size
        spans = [slice(start, start + nodes) for start in range(0, densities, nodes)]
        within, between = np.stack([covariance[span, span] for span in spans]), np.stack([covariance[span, densities:] for span in spans])
        applied, tables = np.empty_like(shares), np.empty((values.shape[0], 2 + self.columns))
        tables[:, 0] = values
        launch(_point_forms, tasks, within, between, shares, applied, tables)
        gradient, by_form = np.zeros(densities + self.columns), np.zeros(values.shape[0])
        if self.columns:
            sums, gradient[densities:], _none = self._sums(at, _CURVATURE + 1, self._through(at, tables, False), np.ascontiguousarray(covariance[densities:, densities:]))
            by_form = sums[:, 0].copy()
        found = launch(_point_slopes, tasks, between, at.weights, by_form, shares, applied)
        for size, span, own, slopes, mass in zip(self.sizes, spans, within, found, np.exp(log_density)):
            at_mass = np.diag(own) - 2.0 * own @ mass
            gradient[span] = slopes - size * mass * (at_mass - mass @ at_mass)
        return gradient
