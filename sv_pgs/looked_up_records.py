"""Every sum over the records of log Z and its derivatives, each record looked up in a table.

A record enters its log normalizer only through s = log(u P) and a = h^2 / P (``condensed_records``): u its prior scale, P its cavity
precision, h its shift. During a plan a stays and s moves with the annotations' effects theta, s_j = o_j + log P_j + d_j' theta. So log Z of
a class at one density pi is a function of two numbers, held here in cells of the (s, a) plane by its values F at Chebyshev points, L and A
the points' Lagrange polynomials:

    log Z_j = sum_il L_i(s_j) A_l(a_j) F_il(pi),    F(pi) = log sum_k pi_k (1 + q_k)^-1/2 exp(a q_k / (2 (1 + q_k))),  q_k = e^(s + g_k).

The nodes are visited at the points alone, and a cell's points lie where they lie whatever theta is. So F and r at equal masses, F0 and r0,
are held for every cell once it is in use, and a density costs one product a node (one exponential where the terms are further apart than
float64 reaches):

    F(pi) = F0 + log sum_k r0_k pi_k,    r_k = r0_k pi_k / sum_l r0_l pi_l.

Read from the other side a record adds the weight L_i(s_j) A_l(a_j) to the points of its cell,
and the sum over the records is the weights' sum over the points, in every derivative: with W the weights, V = sum_j L_i'(s_j) A_l(a_j) d_j
and r, tau a point's responsibilities and their form with a covariance,

    d/d eta = sum W (r - pi)                          d2/d eta2 = sum W (diag r - r r' - diag pi + pi pi')
    d/d theta = sum V F                               d2/d eta d theta = sum r V'
    d2/d theta2 = sum_j (sum_il L_i''(s_j) A_l(a_j) F_il) d_j d_j'

These are the exact derivatives of the looked-up sum. Interpolation errs by at most ``bound`` over all records, at every density and every
theta: a cell's width and its points in s and in a come from ``condensed_records``' bounds, which hold wherever the cell lies.

Without annotations no record ever moves: the points and their weights are made once, and where there are fewer records than points the records
themselves are the points, each with weight 1.

Where theta has moved far, many cells hold a few records each. A value takes those records one by one.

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

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.compiled import compiled, launch
from sv_pgs.condensed_records import _scale_height, _scale_order, _signal_order

# These set the speed alone. The records of one cell multiplied together, whose products are sums over so many terms; those sorted by
# their cell together, whose design rows a core's second-level cache holds; the most parts summed apart, as many whatever the threads; the rows
# whose products are one sum of so many terms; the places looked up in one pass over the records; and the numbers held for the points or summed
# at once, where the design has fewer (a quarter of a gigabyte).
_TOGETHER = 64
_NEAR = 2048
_PARTS = 256
_ROWS = 8
_PLACES = 64
_HELD = 2**25
# A cell's number, from -2^39 on, beside its stretch and width in one whole number.
_KEY_BITS = 40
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
# log(2^n m) = n log 2 + 2 artanh f with m from sqrt(1/2) to sqrt(2) and f = (m - 1) / (m + 1), so f^2 <= 0.0295, where the Taylor terms past f^20 / 21
# are below 1e-17. The bits of x less those of sqrt(1/2), without the fraction's, are n.
_ARTANH_TAYLOR = np.array([2.0 / (2 * order + 1) for order in range(11)])
_ROOT_HALF_BITS = int(np.array(math.sqrt(0.5)).view(np.int64))
# What the second pass over the records gives: the slope in theta; the slope's weights V and the curvature in theta; the trace gradient's sums.
_SLOPE = 1
_CURVATURE = 2
_TRACE = 3


@dataclass(frozen=True)
class _Stretch:
    """Records of one class whose a lie together: their range, and for each width in s that their cells may have, a cell's points in s and in a
    and the operations they take (``_operations``). ``alone``: they are their own points."""

    records: I64Array
    alone: bool
    signal_range: tuple[float, float]
    wide: bool
    widths: F64Array
    orders: I64Array
    costs: F64Array
    operations: float


def _operations(records, extent, widths: F64Array, costs: F64Array) -> F64Array:
    """The operations of one value and one curvature with cells of each width, where so many ``records`` span ``extent`` in s: those for each
    record, for each cell that can hold one, and for each cell of the range."""
    cells = np.floor(extent / widths) + 1.0
    return records * costs[..., 0] + np.minimum(records, cells) * costs[..., 1] + cells * costs[..., 2]


def _kept(in_scale: int, in_signal: int) -> I64Array:
    """The degrees in s kept at each degree in a: those inside i / n + l / m = 1."""
    return np.array([-(-in_scale * (in_signal - degree) // in_signal) for degree in range(in_signal)])


def _stretch(place: F64Array, signal: F64Array, records: I64Array, tolerance: float, nodes: int, columns: int) -> _Stretch:
    """These records as one stretch, with every width of cells that may take the fewest operations for one value and one curvature.

    A record multiplies each kept polynomial by each design column, twice by itself, and its design row by itself; without a design it is
    visited once a plan, or takes what a point does as its own point. A point takes a product a node in each of the two, and multiplies half its responsibilities' products and them by
    the columns; what it holds is made once. The widths are powers of 2 from twice the strip free of zeros (beyond it the points per width are constant) down to
    where the third derivative in s keeps half of float64's digits: against its own size, 3! M / height^3, the rounding of n points' values
    grows by (n - 1)^6 / (5!! half_width^3) (Markov's inequality)."""
    s, a = place[records], signal[records]
    low, high = float(a.min()), float(a.max())
    height = _scale_height(high, 0.5 * tolerance)
    width, widths, orders, costs = 2.0 ** math.ceil(math.log2(2.0 * height) + 1.0), [], [], []
    while True:
        in_scale = _scale_order(0.0, width, high, 0.5 * tolerance)[0]
        in_signal, wide = _signal_order(low, high, 0.5 * tolerance / (1.0 + 2.0 / math.pi * math.log(in_scale)))
        amplified = ((in_scale - 1) ** 2 * height / (0.5 * width)) ** 3 / (math.factorial(3) * 15.0)
        if widths and amplified * math.sqrt(np.finfo(np.float64).eps) > 1.0:
            break
        a_record = 2.0 * float(_kept(in_scale, in_signal).sum()) * (columns + 2) + columns * (columns + 1) if columns else 0.0
        a_point = nodes * (nodes + 2.0 * columns + 2.0 * 2.0)
        widths.append(width)
        orders.append((in_scale, in_signal))
        # a cell without records costs its sums' zeros
        costs.append((a_record, in_scale * in_signal * a_point, in_scale * in_signal))
        width *= 0.5
    operations = float(_operations(records.shape[0], float(s.max() - s.min()), np.array(widths), np.array(costs)).min())
    own = math.inf if columns else records.shape[0] * a_point
    return _Stretch(records, own <= operations, (low, high), wide, np.array(widths), np.array(orders), np.array(costs), min(own, operations))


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


@compiled(_nrt=False, error_model="numpy", fastmath={"reassoc", "contract"})
def _add_products(work, own, columns, stop, full, out, row, start):
    """out[row, start + e] += sum_i work[own, i] columns[e, i] for e below ``stop``, ``_ROWS`` columns at a time. Here and below arrays are
    indexed whole: a view of a row is counted by Numba, which takes longer than the row's own sum. And what is called for every few records
    counts no references at all (``_nrt``): all threads would write to the counters of the arrays they share."""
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


@compiled(_nrt=False, error_model="numpy", fastmath={"reassoc", "contract"})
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


@compiled(_nrt=False, error_model="numpy")
def _by_cell(offset, start, count, moved, width, low, high, order, cell, ends):
    """Sort a batch of ``count`` records from ``start`` on by their cells. ``moved`` holds d' theta and gets s. A cell beyond ``low`` or ``high``, which
    only rounding can give, counts as that one. Returns the batch's lowest cell and how many follow from it on; where each one's records end in ``order``
    is in ``ends``. ``cell`` and ``ends`` are memory to work in."""
    lowest, highest = high, low
    for i in range(count):
        moved[0, i] += offset[start + i]
        cell[i] = min(max(np.int64(np.floor(moved[0, i] / width)), low), high)
        lowest, highest = min(lowest, cell[i]), max(highest, cell[i])
    cells = highest - lowest + 1
    for c in range(cells + 1):
        ends[c] = 0
    for i in range(count):
        ends[cell[i] - lowest + 1] += 1
    for c in range(1, cells + 1):
        ends[c] += ends[c - 1]
    for i in range(count):
        order[ends[cell[i] - lowest]] = i
        ends[cell[i] - lowest] += 1
    return lowest, cells


@compiled(_nrt=False, error_model="numpy", fastmath={"reassoc", "contract"})
def _polynomials(order, first, stop, start, moved, level, number, width, n, m, derivatives, basis, near):
    """The Chebyshev polynomials at the s and the a of the batch's records order[first : stop], all of cell ``number``: ``basis[derivative, degree]``
    with so many ``derivatives`` in s, and ``near[degree]``. Returns how many records, filled with zeros to whole vectors."""
    count = stop - first
    full = (count + 7) // 8 * 8
    step = 2.0 / width
    for i in range(count):
        basis[0, 1, i] = step * moved[0, order[first + i]] - 2.0 * number - 1.0
        near[0, i], near[1, i] = 1.0, level[start + order[first + i]]
    for i in range(count, full):
        basis[0, 1, i], near[0, i], near[1, i] = 0.0, 0.0, 0.0
    for degree in range(2, m):
        for i in range(full):
            near[degree, i] = 2.0 * near[1, i] * near[degree - 1, i] - near[degree - 2, i]
    basis[0, 0, :full], basis[1:, 0, :full] = 1.0, 0.0
    basis[1:2, 1, :full], basis[2:, 1, :full] = step, 0.0
    for degree in range(2, n):
        for derivative in range(derivatives + 1):
            lower, factor = max(derivative - 1, 0), 2.0 * derivative * step
            for i in range(full):
                basis[derivative, degree, i] = (
                    2.0 * basis[0, 1, i] * basis[derivative, degree - 1, i] - basis[derivative, degree - 2, i] + factor * basis[lower, degree - 1, i]
                )
    return full


@compiled(_nrt=False, error_model="numpy", fastmath={"reassoc", "contract"})
def _add_weights(full, m, kept, own, basis, near, sums, at_sum):
    """What ``_polynomials``' records add to the sums of ``_weigh``."""
    for l in range(m):
        for degree in range(kept[own, l]):
            total = 0.0
            for i in range(full):
                total += basis[0, degree, i] * near[l, i]
            sums[at_sum + degree * m + l] += total


@compiled(parallel=True, error_model="numpy")
def _weigh(shares, parts, stretch_of, offset, design, level, thetas, width, in_scale, in_signal, kept, lowest, highest, cell_room, sum_room, counts, sums):
    """The first pass over the records, for many ``thetas`` at once. For each part and theta, over its cells from ``lowest`` to ``highest``: the records
    in each (``counts``), and their ``sums`` against the cell's kept Chebyshev polynomials in s and in a, which are the weights W seen from the coefficients.
    Here and in ``_derive`` the design's columns count as filled with zeros to a multiple of ``_ROWS``, everywhere but in ``design`` itself, and a
    batch's columns lie a cache line further apart than a power of 2, or they would all compete for the same places in the cache."""
    places, stretches, most_cells = lowest.shape[1], in_scale.shape[0] // lowest.shape[1], (highest - lowest).max() + 1
    for worker in numba.prange(shares.shape[0] - 1):
        basis, near = np.empty((1, max(2, in_scale.max()), _TOGETHER)), np.empty((max(2, in_signal.max()), _TOGETHER))
        columns, moved, order = np.zeros((thetas.shape[1], _NEAR + _ROWS)), np.empty((1, _NEAR)), np.empty(_NEAR, dtype=np.int64)
        cell_of, ends = np.empty(_NEAR, dtype=np.int64), np.empty(most_cells + 1, dtype=np.int64)
        for part in range(shares[worker], shares[worker + 1]):
            for start in range(parts[part], parts[part + 1], _NEAR):
                count = min(_NEAR, parts[part + 1] - start)
                for i in range(count):
                    for e in range(design.shape[1]):
                        columns[e, i] = design[start + i, e]
                for place in range(places):
                    own, room = place * stretches + stretch_of[part], part * places + place
                    n, m = in_scale[own], in_signal[own]
                    _combine(thetas, place, 0, columns, count, moved, 0)
                    low, cells = _by_cell(offset, start, count, moved, width[own], lowest[part, place], highest[part, place], order, cell_of, ends)
                    first = 0
                    for c in range(cells):
                        if ends[c] == first:
                            continue
                        cell = low + c - lowest[part, place]
                        counts[cell_room[room] + cell] += ends[c] - first
                        for these in range(first, ends[c], _TOGETHER):
                            full = _polynomials(order, these, min(these + _TOGETHER, ends[c]), start, moved, level, low + c, width[own], n, m, 0, basis, near)
                            _add_weights(full, m, kept, own, basis, near, sums, sum_room[room] + cell * n * m)
                        first = ends[c]


@compiled(error_model="numpy")
def _in_use(stretch_of, in_scale, in_signal, lowest, highest, cell_room, sum_room, counts, sums):
    """The cells that hold records, in the order of the places, the stretches and s: for each its stretch (counted on over the places), its number, its
    records and where its points begin; for each stretch its lowest cell and where its cells begin in ``slot_of``; ``slot_of``; each part's first and last
    such cell; and the parts' ``sums`` added up."""
    parts, places = lowest.shape
    stretches = in_scale.shape[0] // places
    least, most = np.full(in_scale.shape[0], np.iinfo(np.int64).max), np.full(in_scale.shape[0], np.iinfo(np.int64).min)
    for part in range(parts):
        for place in range(places):
            own = place * stretches + stretch_of[part]
            least[own], most[own] = min(least[own], lowest[part, place]), max(most[own], highest[part, place])
    begins = np.zeros(in_scale.shape[0] + 1, dtype=np.int64)
    for own in range(in_scale.shape[0]):
        begins[own + 1] = begins[own] + most[own] - least[own] + 1
    held = np.zeros(begins[-1], dtype=np.int64)
    for part in range(parts):
        for place in range(places):
            own, room = place * stretches + stretch_of[part], part * places + place
            for cell in range(highest[part, place] - lowest[part, place] + 1):
                held[begins[own] + lowest[part, place] - least[own] + cell] += counts[cell_room[room] + cell]
    slots, slot_of = np.count_nonzero(held), np.full(held.shape[0], -1)
    slot_stretch, slot_cell, slot_records = np.empty(slots, dtype=np.int64), np.empty(slots, dtype=np.int64), np.empty(slots, dtype=np.int64)
    begin, slot = np.zeros(slots + 1, dtype=np.int64), 0
    for own in range(in_scale.shape[0]):
        for index in range(begins[own], begins[own + 1]):
            if held[index]:
                slot_of[index], slot_stretch[slot], slot_cell[slot], slot_records[slot] = slot, own, least[own] + index - begins[own], held[index]
                begin[slot + 1] = begin[slot] + in_scale[own] * in_signal[own]
                slot += 1
    weights, reach = np.zeros((begin[-1], 1)), np.empty((parts, places, 2), dtype=np.int64)
    for part in range(parts):
        for place in range(places):
            own, room = place * stretches + stretch_of[part], part * places + place
            size = in_scale[own] * in_signal[own]
            reach[part, place, 0], reach[part, place, 1] = slots, -1
            for cell in range(highest[part, place] - lowest[part, place] + 1):
                if counts[cell_room[room] + cell]:
                    slot = slot_of[begins[own] + lowest[part, place] - least[own] + cell]
                    reach[part, place, 0], reach[part, place, 1] = min(reach[part, place, 0], slot), max(reach[part, place, 1], slot)
                    for k in range(size):
                        weights[begin[slot] + k, 0] += sums[sum_room[room] + cell * size + k]
    return slot_stretch, slot_cell, slot_records, begin, least, begins, slot_of, reach, weights


@compiled(_nrt=False, error_model="numpy", fastmath={"reassoc", "contract", "nnan", "nsz"})
def _responsibilities(logs, half, gone, roots, powers, power_bits, share):
    """log sum_k pi_k (1 + q_k)^-1/2 exp(a q_k / (2 (1 + q_k))) with ``half`` = a / 2, ``gone`` = q / (1 + q) and ``roots`` = (1 + q)^-1/2 (or,
    for the logarithm plus log c, c times that; or the same from other factors), and each term's part of the sum in ``share``. The largest exponent is taken out, so the sum is at least that node's root. No calls and no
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


def _lattice(cell, width, middle, half_range, in_scale, in_signal, begin) -> tuple[F64Array, F64Array]:
    """The (s, a) of the points of these cells, each cell's from ``begin`` on; zero between them."""
    size = in_scale * in_signal
    s, a = np.zeros((2, int(begin[-1] + -(-size[-1] // _ROWS) * _ROWS)))
    for n, m in np.unique(np.stack([in_scale, in_signal], axis=1), axis=0):
        these = np.flatnonzero((in_scale == n) & (in_signal == m))
        at = begin[these, None] + np.arange(n * m)
        in_s, in_a = (np.cos(np.pi * (np.arange(count) + 0.5) / count) for count in (n, m))
        s[at] = np.repeat(width[these, None] * (cell[these, None] + 0.5 + 0.5 * in_s), m, axis=1)
        # a Chebyshev point next to a = 0 may round to below it
        a[at] = np.tile(np.maximum(middle[these, None] + half_range[these, None] * in_a, 0.0), n)
    return s, a


@compiled(parallel=True, error_model="numpy")
def _hold(s, a, wide, exp_grid, start, even, rows):
    """What the points (s, a) hold from ``start`` on: F and r at equal masses, or where ``wide`` nothing and the logarithms of F's terms. The one
    place where the nodes are visited."""
    nodes = exp_grid.shape[0]
    logs = np.zeros(nodes)
    for block in numba.prange((s.shape[0] + _ROWS - 1) // _ROWS):
        gone, roots, powers, share = np.empty(nodes), np.empty(nodes), np.empty(nodes), np.empty(nodes)
        power_bits = powers.view(np.int64)
        for point in range(block * _ROWS, min((block + 1) * _ROWS, s.shape[0])):
            # 1 and q over e^high, so neither overflows at any s, and the roots times e^(high / 2)
            high, half = max(s[point], 0.0), 0.5 * a[point]
            one, base = np.exp(-high), np.exp(s[point] - high)
            for k in range(nodes):
                gone[k] = base * exp_grid[k] / (one + base * exp_grid[k])
                roots[k] = 1.0 / np.sqrt(one + base * exp_grid[k])
            if wide[point]:
                even[start + point] = 0.0
                for k in range(nodes):
                    rows[start + point, k] = np.log(roots[k]) + half * gone[k] - 0.5 * high
            else:
                even[start + point] = _responsibilities(logs, half, gone, roots, powers, power_bits, share) - 0.5 * high
                for k in range(nodes):
                    rows[start + point, k] = share[k]


@compiled(_nrt=False, error_model="numpy", fastmath={"reassoc", "contract"})
def _with_masses(rows, start, count, masses, place, position, sums):
    """sums[i] = sum_k rows[start + i, k] masses[place, position, k], ``_ROWS`` rows at a time."""
    for first in range(0, count, _ROWS):
        at = start + first
        q = r = s = t = u = v = w = x = 0.0
        for k in range(rows.shape[1]):
            mass = masses[place, position, k]
            q += rows[at, k] * mass
            r += rows[at + 1, k] * mass
            s += rows[at + 2, k] * mass
            t += rows[at + 3, k] * mass
            u += rows[at + 4, k] * mass
            v += rows[at + 5, k] * mass
            w += rows[at + 6, k] * mass
            x += rows[at + 7, k] * mass
        sums[first], sums[first + 1], sums[first + 2], sums[first + 3] = q, r, s, t
        sums[first + 4], sums[first + 5], sums[first + 6], sums[first + 7] = u, v, w, x


@compiled(error_model="numpy")
def _logarithms(given, count, out):
    """The logarithms of given[: count]: no calls and no branches in the loops, so they run in vector instructions."""
    parts = np.empty(count)
    bits, part_bits = given.view(np.int64), parts.view(np.int64)
    for i in range(count):
        n = (bits[i] - _ROOT_HALF_BITS) >> _FRACTION_BITS
        part_bits[i] = bits[i] - (n << _FRACTION_BITS)
        out[i] = n
    for i in range(count):
        f = (parts[i] - 1.0) / (parts[i] + 1.0)
        square = f * f
        total = _ARTANH_TAYLOR[-1]
        for order in range(_ARTANH_TAYLOR.shape[0] - 2, -1, -1):
            total = total * square + _ARTANH_TAYLOR[order]
        out[i] = out[i] * _LOG_2_HIGH + (f * total + out[i] * _LOG_2_LOW)


@compiled(parallel=True, error_model="numpy")
def _at_points(slot_class, slot_rows, slot_wide, begin, log_density, tops, masses, even, rows, values, shares):
    """F and r at each point of the cells in use at one place."""
    nodes = rows.shape[1]
    ones = np.ones(nodes)
    for slot in numba.prange(slot_class.shape[0]):
        start, held, position = begin[slot], slot_rows[slot], slot_class[slot]
        count = begin[slot + 1] - start
        if slot_wide[slot]:
            logs, own, powers, share = log_density[position].copy(), np.empty(nodes), np.empty(nodes), np.empty(nodes)
            for i in range(count):
                for k in range(nodes):
                    own[k] = rows[held + i, k]
                values[start + i] = _responsibilities(logs, 1.0, own, ones, powers, powers.view(np.int64), share)
                for k in range(nodes):
                    shares[start + i, k] = share[k]
            continue
        sums, logs = np.empty(count + _ROWS), np.empty(count)
        _with_masses(rows, held, count, masses, 0, position, sums)
        _logarithms(sums, count, logs)
        for i in range(count):
            values[start + i], inverse = even[held + i] + logs[i] + tops[0, position], 1.0 / sums[i]
            for k in range(nodes):
                shares[start + i, k] = rows[held + i, k] * masses[0, position, k] * inverse


@compiled(parallel=True, error_model="numpy")
def _one_by_one(
    shares, parts, stretch_of, offset, design, level, thetas, width, middle, half_range, class_of, exp_grid, lowest, highest, least, begins, slot_of, sparse, any_sparse,
    first_of, density_of, log_densities, found,
):
    """``found`` [density, part]: log Z of the records in ``sparse`` cells, each visiting the nodes itself. The densities of a place are
    density_of[first_of[place] : first_of[place + 1]]."""
    places, stretches, nodes = lowest.shape[1], middle.shape[0], exp_grid.shape[0]
    for worker in numba.prange(shares.shape[0] - 1):
        columns, moved = np.zeros((thetas.shape[1], _NEAR + _ROWS)), np.empty((1, _NEAR))
        gone, roots, powers, share, logs = np.empty(nodes), np.empty(nodes), np.empty(nodes), np.empty(nodes), np.empty(nodes)
        power_bits = powers.view(np.int64)
        for part in range(shares[worker], shares[worker + 1]):
            if not any_sparse[part].any():
                continue
            t = stretch_of[part]
            for start in range(parts[part], parts[part + 1], _NEAR):
                count = min(_NEAR, parts[part + 1] - start)
                for i in range(count):
                    for e in range(design.shape[1]):
                        columns[e, i] = design[start + i, e]
                for place in range(places):
                    if not any_sparse[part, place]:
                        continue
                    own = place * stretches + t
                    _combine(thetas, place, 0, columns, count, moved, 0)
                    for i in range(count):
                        s = moved[0, i] + offset[start + i]
                        cell = min(max(np.int64(np.floor(s / width[own])), lowest[part, place]), highest[part, place])
                        if not sparse[slot_of[begins[own] + cell - least[own]]]:
                            continue
                        high, half = max(s, 0.0), 0.5 * max(middle[t] + half_range[t] * level[start + i], 0.0)
                        one, base = np.exp(-high), np.exp(s - high)
                        for k in range(nodes):
                            gone[k] = base * exp_grid[k] / (one + base * exp_grid[k])
                            roots[k] = 1.0 / np.sqrt(one + base * exp_grid[k])
                        for index in range(first_of[place], first_of[place + 1]):
                            density = density_of[index]
                            for k in range(nodes):
                                logs[k] = log_densities[density, class_of[t], k]
                            found[density, part] += _responsibilities(logs, half, gone, roots, powers, power_bits, share) - 0.5 * high


@compiled(parallel=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _totals(
    slots, density_of, slot_class, slot_rows, slot_wide, begin, log_densities, tops, masses, even, rows, given, slot_stretch, slot_records, in_scale, in_signal,
    kept, transforms, transform_at,
):
    """For each of ``slots`` with its density: the sum over the cell's records, and the most that the coefficients which are not kept could add. ``given``
    are the records' sums against the kept polynomials, which meet F's coefficients; or, where no cell has a stretch, the points' weights."""
    found, nodes = np.zeros((slots.shape[0], 2)), rows.shape[1]
    ones = np.ones(nodes)
    for index in numba.prange(slots.shape[0]):
        slot, density = slots[index], density_of[index]
        start, held, position = begin[slot], slot_rows[slot], slot_class[slot]
        count = begin[slot + 1] - start
        values = np.empty(count + _ROWS)
        if slot_wide[slot]:
            logs, own_row, powers, share = log_densities[density, position].copy(), np.empty(nodes), np.empty(nodes), np.empty(nodes)
            for i in range(count):
                for k in range(nodes):
                    own_row[k] = rows[held + i, k]
                values[i] = _responsibilities(logs, 1.0, own_row, ones, powers, powers.view(np.int64), share)
        else:
            sums = np.empty(count + _ROWS)
            _with_masses(rows, held, count, masses, density, position, sums)
            _logarithms(sums, count, values)
            for i in range(count):
                values[i] += even[held + i] + tops[density, position]
        total, beyond = 0.0, 0.0
        if slot_stretch.shape[0] == 0:
            for i in range(count):
                total += given[start + i, 0] * values[i]
            found[index, 0] = total
            continue
        own = slot_stretch[slot]
        n, m = in_scale[own], in_signal[own]
        in_s, in_a, half_way = transform_at[n], transform_at[m], np.empty(m)
        for i in range(n):
            half_way[:] = 0.0
            for j in range(n):
                factor = transforms[in_s + i * n + j]
                for k in range(m):
                    half_way[k] += factor * values[j * m + k]
            for l in range(m):
                coefficient = 0.0
                for k in range(m):
                    coefficient += transforms[in_a + l * m + k] * half_way[k]
                if i < kept[own, l]:
                    total += coefficient * given[start + i * m + l, 0]
                else:
                    beyond += abs(coefficient)
        found[index, 0], found[index, 1] = total, slot_records[slot] * beyond
    return found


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
def _through(transforms, transform_at, transposed, slot_stretch, begin, in_scale, in_signal, given, out):
    """Per cell the Chebyshev coefficients, in s and in a, of functions given at its points; ``transposed``, the points' weights from the
    records' sums against the Chebyshev polynomials."""
    each = given.shape[1]
    for slot in numba.prange(slot_stretch.shape[0]):
        n, m, start = in_scale[slot_stretch[slot]], in_signal[slot_stretch[slot]], begin[slot]
        in_s, in_a = transform_at[n], transform_at[m]
        # all functions at all points of one s are one row
        inside, half_way = np.empty((n, m * each)), np.zeros((n, m * each))
        for j in range(n):
            for l in range(m):
                for e in range(each):
                    inside[j, l * each + e] = given[start + j * m + l, e]
        for i in range(n):
            for j in range(n):
                factor = transforms[in_s + j * n + i] if transposed else transforms[in_s + i * n + j]
                for w in range(m * each):
                    half_way[i, w] += factor * inside[j, w]
        for i in range(n):
            for w in range(m * each):
                inside[i, w] = 0.0
            for l in range(m):
                for j in range(m):
                    factor = transforms[in_a + j * m + l] if transposed else transforms[in_a + l * m + j]
                    for e in range(each):
                        inside[i, l * each + e] += factor * half_way[i, j * each + e]
            for l in range(m):
                for e in range(each):
                    out[start + i * m + l, e] = inside[i, l * each + e]


@compiled(_nrt=False, error_model="numpy", fastmath={"reassoc", "contract"})
def _add_slopes(full, m, kept, own, basis, near, columns, wanted, coefficients, at_point, out, at_sum, work, slopes, curvatures, part):
    """What ``_polynomials``' records add to the sums of ``_derive`` for the gradient and the curvature: ``at_point`` is their cell's first row of
    ``coefficients``, ``at_sum`` of ``out``."""
    for i in range(full):
        work[0, i], work[1, i] = 0.0, 0.0
    for l in range(m):
        for degree in range(1, kept[own, l]):
            index = degree * m + l
            factor = coefficients[at_point + index, 0]
            if wanted == _SLOPE:
                for i in range(full):
                    work[0, i] += factor * basis[1, degree, i] * near[l, i]
                continue
            for i in range(full):
                work[2, i] = basis[1, degree, i] * near[l, i]
                work[1, i] += factor * basis[2, degree, i] * near[l, i]
            _add_products(work, 2, columns, columns.shape[0], full, out, at_sum + index, 0)
    if wanted == _SLOPE:
        _add_products(work, 0, columns, columns.shape[0], full, slopes, part, 0)
    if wanted == _CURVATURE:
        for e in range(columns.shape[0]):
            for i in range(full):
                work[2, i] = work[1, i] * columns[e, i]
            _add_products(work, 2, columns, (e // _ROWS + 1) * _ROWS, full, curvatures, part * columns.shape[0] + e, 0)


@compiled(_nrt=False, error_model="numpy", fastmath={"reassoc", "contract"})
def _add_trace_sums(full, m, kept, own, basis, near, columns, covariance, coefficients, at_point, out, at_sum, work, slopes, part):
    """What ``_polynomials``' records add to the sums of ``_derive`` for the trace gradient."""
    for i in range(full):
        work[0, i], work[1, i] = 0.0, 0.0
    for e in range(columns.shape[0]):
        _combine(covariance, e, 0, columns, full, work, 2)
        for i in range(full):
            work[0, i] += work[2, i] * columns[e, i]
    for l in range(m):
        for degree in range(1, kept[own, l]):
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
def _derive(
    shares, parts, stretch_of, offset, design, level, theta, width, in_scale, in_signal, kept, lowest, highest, least, begins, slot_of, reach, begin,
    wanted, covariance, coefficients, room, apart, slopes, curvatures,
):
    """The second pass over the records, at one place whose cells in use are known. ``_SLOPE``: the slope in theta of the sum with these
    ``coefficients``. ``_CURVATURE``: the records' sums of the derivative in s times each design column, V seen from the coefficients, and the curvature
    in theta. ``_TRACE``: the sums of the second derivative times d' C d, C the ``covariance`` of theta, and the slope in theta of the form of all blocks
    (``LookedUpRecords.trace_gradient``). ``apart``, from ``room`` on for each part, ``slopes`` and ``curvatures`` are zeros to sum each part's in."""
    count, size, most_cells = parts.shape[0] - 1, theta.shape[1], (highest - lowest).max() + 1
    for worker in numba.prange(shares.shape[0] - 1):
        basis, near = np.empty((wanted + 1, max(2, in_scale.max()), _TOGETHER)), np.empty((max(2, in_signal.max()), _TOGETHER))
        columns, moved, order = np.zeros((size, _NEAR + _ROWS)), np.empty((1, _NEAR)), np.empty(_NEAR, dtype=np.int64)
        cell_of, ends = np.empty(_NEAR, dtype=np.int64), np.empty(most_cells + 1, dtype=np.int64)
        near_columns, work = np.empty((size, _TOGETHER)), np.empty((3, _TOGETHER))
        for part in range(shares[worker], shares[worker + 1]):
            own = stretch_of[part]
            n, m = in_scale[own], in_signal[own]
            for start in range(parts[part], parts[part + 1], _NEAR):
                records = min(_NEAR, parts[part + 1] - start)
                for i in range(records):
                    for e in range(design.shape[1]):
                        columns[e, i] = design[start + i, e]
                _combine(theta, 0, 0, columns, records, moved, 0)
                low, cells = _by_cell(offset, start, records, moved, width[own], lowest[part, 0], highest[part, 0], order, cell_of, ends)
                first = 0
                for c in range(cells):
                    if ends[c] == first:
                        continue
                    slot = slot_of[begins[own] + low + c - least[own]]
                    at_sum = room[part] + begin[slot] - begin[reach[part, 0, 0]]
                    for these in range(first, ends[c], _TOGETHER):
                        stop = min(these + _TOGETHER, ends[c])
                        full = _polynomials(order, these, stop, start, moved, level, low + c, width[own], n, m, wanted, basis, near)
                        for e in range(size):
                            for i in range(full):
                                near_columns[e, i] = columns[e, order[these + i]] if these + i < stop else 0.0
                        if wanted == _TRACE:
                            _add_trace_sums(full, m, kept, own, basis, near, near_columns, covariance, coefficients, begin[slot], apart, at_sum, work, slopes, part)
                        else:
                            _add_slopes(full, m, kept, own, basis, near, near_columns, wanted, coefficients, begin[slot], apart, at_sum, work, slopes, curvatures, part)
                    first = ends[c]
    sums = np.zeros((begin[-1], apart.shape[1]))
    for part in range(count):
        sums[begin[reach[part, 0, 0]] : begin[reach[part, 0, 1] + 1]] += apart[room[part] : room[part + 1]]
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


def _masses(log_densities: F64Array) -> tuple[F64Array, F64Array]:
    """Each density's largest log mass, and its masses over the largest."""
    tops = log_densities.max(axis=2)
    return tops, np.exp(log_densities - tops[..., None])


@dataclass
class _Points:
    """The points of the cells in use: each cell's class, whether its points hold logarithms (``_hold``), and where its weights begin; the weights W, followed at a single place by V once a second pass over the records has made it."""

    slot_class: I64Array
    slot_wide: BoolArray
    begin: I64Array
    weights: F64Array | None


@dataclass
class _Places(_Points):
    """The records at some thetas. Each stretch's cells there, place after place, and which of its widths they have; for each part and place its lowest
    and highest cell; what ``_in_use`` finds, ``sums`` from which the weights W are made; and for each cell in use one number that names it at every
    place, and whether so few records are in it that a value takes them one by one."""

    thetas: F64Array
    option: I64Array
    width: F64Array
    in_scale: I64Array
    in_signal: I64Array
    kept: I64Array
    lowest: I64Array
    highest: I64Array
    slot_stretch: I64Array
    slot_cell: I64Array
    slot_records: I64Array
    least: I64Array
    begins: I64Array
    slot_of: I64Array
    reach: I64Array
    sums: F64Array
    slot_key: I64Array
    sparse: BoolArray


class LookedUpRecords:
    """The records of one prior and one cavity. ``bound`` holds for the value of the sum over all of them, in nats.

    ``log_scale`` are the records' log u at ``theta``, where the stretches are laid out. They serve every other theta too: at each one a
    stretch's cells have the width that takes the fewest operations for the range its records span there. All results are in the
    coordinates of the densities' logarithms, class after class, and of theta."""

    def __init__(
        self, class_rows: tuple[I64Array, ...], log_scale: F64Array, design: F64Array, theta: F64Array, grid: F64Array,
        precision: F64Array, shift: F64Array, tolerance: float,
    ) -> None:
        # With P = h = 0 log Z is 0 under every prior: such a record has no place in the table and needs none.
        informed = precision > 0.0
        lost = ~informed & ~((precision == 0.0) & (shift == 0.0))
        if np.any(lost):
            raise ValueError(f"{int(np.sum(lost))} records' cavities have no place in the table: a precision below 0, or a shift with precision 0")
        class_rows, precision = tuple(rows[informed[rows]] for rows in class_rows), np.where(informed, precision, 1.0)
        self.exp_grid, self.columns, self.classes = np.exp(grid), design.shape[1], len(class_rows)
        self.sizes, self.bound = np.array([rows.shape[0] for rows in class_rows]), tolerance * log_scale.shape[0]
        self.top = math.log(self.exp_grid.max())
        self.even, self.rows, self.shares = np.empty(0), np.empty((0, grid.shape[0])), np.empty((0, grid.shape[0]))
        place, signal = log_scale + np.log(precision), np.square(shift) / precision
        found = [
            (position, piece) for position, rows in enumerate(class_rows) if rows.shape[0]
            for piece in _stretches(place, signal, _stretch(place, signal, rows, tolerance, grid.shape[0], self.columns), tolerance, grid.shape[0], self.columns)
        ]
        stretches = [piece for _position, piece in found]
        # The matrix from values at n points to n coefficients, for each n that a stretch has, one after another; and where each begins. n can be hundreds.
        numbers = np.unique(np.concatenate([piece.orders.ravel() for piece in stretches]))
        self.transforms, self.transform_at = np.empty(int(np.sum(numbers**2))), np.zeros(int(numbers[-1]) + 1, dtype=np.int64)
        self.transform_at[numbers] = np.cumsum(numbers**2) - numbers**2
        for n in numbers:
            degrees, matrix = np.arange(n), self._transform(n)
            matrix[:] = np.cos(np.pi * degrees[:, None] * (degrees[None, :] + 0.5) / n) * (2.0 / n)
            matrix[0] *= 0.5
        self.at: _Points | None = None
        if not self.columns:
            self.at = self._still(found, place, signal)
            return
        self.class_of = np.array([position for position, _piece in found])
        self.counts, options = np.array([piece.records.shape[0] for piece in stretches]), max(piece.widths.shape[0] for piece in stretches)
        self.widths, self.costs = np.ones((len(stretches), options)), np.full((len(stretches), options, stretches[0].costs.shape[1]), np.inf)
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
        # in the same order, for ``looked_up_moves``: P, the likelihood's mean h / P, and a
        self.precision, self.centre, self.signal = precision[order], shift[order] / precision[order], signal[order]
        self.theta, self.offset = np.array(theta, dtype=np.float64), place[order] - self.design @ theta
        # no part holds records of two stretches
        parts, starts = min(_PARTS, order.shape[0] // _TOGETHER + 1), np.concatenate([[0], np.cumsum(self.counts)])
        self.parts = np.union1d(np.arange(parts + 1) * order.shape[0] // parts, starts)
        self.stretch_of = np.searchsorted(starts, self.parts[:-1], side="right") - 1
        # each part's range of s here and of each design column, which bound its s at every theta
        self.laid = tuple(ends.reduceat(place[order], self.parts[:-1]) for ends in (np.minimum, np.maximum))
        self.spans = tuple(ends.reduceat(self.design, self.parts[:-1], axis=0) for ends in (np.minimum, np.maximum))
        first = np.searchsorted(self.stretch_of, np.arange(len(stretches)))
        self.home = np.minimum.reduceat(self.laid[0], first), np.maximum.reduceat(self.laid[1], first)
        # the numbers held at most, those held, and where those of each cell known by its stretch, width and number begin
        self.most, self.held = max(_HELD, self.design.size), 0
        self.keys, self.begins = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    def _transform(self, n: int) -> F64Array:
        return self.transforms[self.transform_at[n] :][: n * n].reshape(n, n)

    def _apart(self, s, a) -> BoolArray:
        """Whether the terms of F at equal masses are so far apart that a product with a mass could fall below float64's least number and still count."""
        number = np.finfo(np.float64)
        return 0.5 * (np.logaddexp(0.0, s + self.top) + a) > math.log(number.eps / number.tiny) - 2.0 * math.log(self.exp_grid.shape[0])

    def _still(self, found: list[tuple[int, _Stretch]], place: F64Array, signal: F64Array) -> _Points:
        """The points of records that never move, and their weights."""
        cells, s, a, weights = [], [], [], []

        def add(position: int, *points: F64Array) -> None:
            for wide in (False, True):
                these = np.flatnonzero(self._apart(*points[:2]) == wide)
                for first in range(0, these.shape[0], _TOGETHER):
                    own = these[first : first + _TOGETHER]
                    full = np.zeros((len(points), -(-own.shape[0] // _ROWS) * _ROWS))
                    full[:, : own.shape[0]] = np.stack(points)[:, own]
                    cells.append((position, own.shape[0], full.shape[1], wide))
                    for into, values in zip((s, a, weights), full):
                        into.append(values)

        for position, piece in found:
            at_s, at_a = place[piece.records], signal[piece.records]
            if piece.alone:
                add(position, at_s, at_a, np.ones(at_s.shape[0]))
                continue
            option = int(np.argmin(_operations(at_s.shape[0], float(at_s.max() - at_s.min()), piece.widths, piece.costs)))
            width, (n, m), (low, high) = piece.widths[option], piece.orders[option], piece.signal_range
            number, half_range = np.floor(at_s / width), 0.5 * (high - low)
            level = np.clip((at_a - 0.5 * (low + high)) / (half_range or 1.0), -1.0, 1.0)
            for cell in np.unique(number):
                own, sums = np.flatnonzero(number == cell), np.zeros((n, m))
                for first in range(0, own.shape[0], _NEAR):
                    these = own[first : first + _NEAR]
                    inside = 2.0 / width * at_s[these] - 2.0 * cell - 1.0
                    sums += np.polynomial.chebyshev.chebvander(inside, n - 1).T @ np.polynomial.chebyshev.chebvander(level[these], m - 1)
                weight = self._transform(n).T @ sums @ self._transform(m)
                points = _lattice(np.array([cell]), np.array([width]), np.array([0.5 * (low + high)]), np.array([half_range]), np.array([n]), np.array([m]), np.array([0]))
                add(position, points[0][: n * m], points[1][: n * m], weight.ravel())
        classes, sizes, full, wide = (np.array(part) for part in zip(*cells))
        begin = np.concatenate([[0], np.cumsum(sizes)])
        rows = np.cumsum(full) - full
        self.even, self.rows = np.empty(int(full.sum())), np.empty((int(full.sum()), self.exp_grid.shape[0]))
        launch(_hold, np.concatenate(s), np.concatenate(a), np.repeat(wide, full), self.exp_grid, 0, self.even, self.rows)
        used = np.repeat(rows - begin[:-1], sizes) + np.arange(begin[-1])
        self.still = rows
        return _Points(classes, wide, begin, np.concatenate(weights)[used][:, None])

    def _shared(self, costs: F64Array) -> I64Array:
        """The first part of every thread, where each part costs so much: all take as long."""
        work = np.concatenate([[0.0], np.cumsum(np.diff(self.parts) + costs)])
        return np.searchsorted(work, work[-1] * np.linspace(0.0, 1.0, numba.get_num_threads() + 1))

    def _padded(self, columns: F64Array) -> F64Array:
        """With zeros to a multiple of ``_ROWS`` columns."""
        return np.ascontiguousarray(np.pad(columns, ((0, 0), (0, -columns.shape[1] % _ROWS))))

    def _look(self, thetas: F64Array) -> _Places:
        """The cells and the weights W at the first of ``thetas``, as many as one pass over the records takes."""
        steps, places = thetas - self.theta, thetas.shape[0]
        ends = [np.multiply.outer(side, np.ones(places)) for side in self.laid]
        for low, high, step in zip(*(span.T for span in self.spans), steps.T):
            ends[0] += np.minimum(np.outer(low, step), np.outer(high, step))
            ends[1] += np.maximum(np.outer(low, step), np.outer(high, step))
        every = np.arange(self.counts.shape[0])
        first = np.searchsorted(self.stretch_of, every)
        extent = (np.maximum.reduceat(ends[1], first, axis=0) - np.minimum.reduceat(ends[0], first, axis=0)).T
        own = np.tile(every, places), np.argmin(_operations(self.counts[:, None], extent[..., None], self.widths, self.costs), axis=2).ravel()
        width, in_scale, in_signal, kept = self.widths[own], self.in_scale[own], self.in_signal[own], self.kept[own]
        at = (np.arange(places) * every.shape[0])[None, :] + self.stretch_of[:, None]
        lowest, highest = (np.floor(side / width[at]).astype(np.int64) for side in ends)
        cells_at = highest - lowest + 1
        cell_room, sum_room = (np.concatenate([[0], np.cumsum(count)]) for count in (cells_at, cells_at * (in_scale * in_signal)[at]))
        # no more memory at once than may be held, unless one place alone needs it
        fit = np.count_nonzero(np.cumsum(np.diff(sum_room).reshape(cells_at.shape).sum(axis=0)) <= self.most)
        if places > max(fit, 1):
            return self._look(thetas[: max(fit, 1)])
        counts, sums = np.zeros(cell_room[-1], dtype=np.int64), np.zeros(sum_room[-1])
        launch(
            _weigh, self._shared(np.diff(self.parts) * self.costs[own][:, 0].reshape(places, -1).sum(axis=0)[self.stretch_of]), self.parts, self.stretch_of, self.offset, self.design, self.level, self._padded(thetas), width, in_scale, in_signal, kept,
            lowest, highest, cell_room, sum_room, counts, sums,
        )
        *slots, weights = _in_use(self.stretch_of, in_scale, in_signal, lowest, highest, cell_room, sum_room, counts, sums)
        slot_stretch, slot_cell, slot_records, begin, *others = slots
        stretch, own_width = slot_stretch % every.shape[0], width[slot_stretch]
        wide = self._apart(own_width * (slot_cell + 1.0), self.middle[stretch] + self.half_range[stretch])
        key = ((stretch * self.widths.shape[1] + own[1][slot_stretch]) << _KEY_BITS) + slot_cell + (1 << (_KEY_BITS - 1))
        # A record by itself takes an exponential a node, a held point a product. The cells about where the stretches were laid out stay in use, so
        # their points are held; those elsewhere would be made for this place.
        home = (own_width * (slot_cell + 1.0) >= self.home[0][stretch]) & (own_width * slot_cell <= self.home[1][stretch])
        sparse = slot_records * np.where(home, _EXP_TAYLOR.shape[0], 1) < np.diff(begin)
        return _Places(
            self.class_of[stretch], wide, begin, None, thetas, own[1], width, in_scale, in_signal, kept, lowest, highest, slot_stretch, slot_cell, slot_records,
            *others, weights, key, sparse,
        )

    def _rows(self, at: _Points, wanted: BoolArray | None = None, alone: bool = True) -> I64Array | None:
        """Where each cell's points begin among those held, made for the ``wanted`` cells which have none. None if that is more than may be held at
        once, unless one place ``alone`` needs it."""
        if not self.columns:
            return self.still
        wanted, nodes = np.arange(at.slot_key.shape[0]) if wanted is None else np.flatnonzero(wanted), self.exp_grid.shape[0]
        distinct, first, which = np.unique(at.slot_key[wanted], return_index=True, return_inverse=True)
        first = wanted[first]
        room = -(-np.diff(at.begin)[first] // _ROWS) * _ROWS
        if room.sum() * nodes > self.most and not alone:
            return None
        new = ~np.isin(distinct, self.keys)
        if (self.held + room[new].sum()) * nodes > self.most:
            self.held, self.keys, self.begins, new = 0, self.keys[:0], self.begins[:0], np.ones(distinct.shape[0], dtype=bool)
        if new.any():
            make, ends = first[new], self.held + np.cumsum(room[new])
            own, begins = at.slot_stretch[make], ends - room[new]
            t = own % self.counts.shape[0]
            if ends[-1] > self.rows.shape[0]:
                even, rows = np.empty(max(int(ends[-1]), 2 * self.held)), np.empty((max(int(ends[-1]), 2 * self.held), nodes))
                even[: self.held], rows[: self.held] = self.even[: self.held], self.rows[: self.held]
                self.even, self.rows = even, rows
            s, a = _lattice(at.slot_cell[make], at.width[own], self.middle[t], self.half_range[t], at.in_scale[own], at.in_signal[own], begins - self.held)
            launch(_hold, s, a, np.repeat(at.slot_wide[make], room[new]), self.exp_grid, self.held, self.even, self.rows)
            keys_held, all_begins = np.concatenate([self.keys, distinct[new]]), np.concatenate([self.begins, begins])
            order = np.argsort(keys_held)
            self.held, self.keys, self.begins = int(ends[-1]), keys_held[order], all_begins[order]
        found = np.full(at.slot_key.shape[0], -1)
        found[wanted] = self.begins[np.searchsorted(self.keys, distinct)][which]
        return found

    def points(self, theta: F64Array) -> int:
        """How many points the cells in use at ``theta`` have, each of which costs an evaluation what a record by itself would."""
        return int(self._place(theta).begin[-1])

    def _place(self, theta: F64Array) -> _Points:
        if self.columns and (self.at is None or not np.array_equal(self.at.thetas[0], theta)):
            self.at = self._look(np.array(theta, dtype=np.float64)[None])
        return self.at

    def _at(self, theta: F64Array) -> _Points:
        """The points at one place, with their weights."""
        at = self._place(theta)
        if at.weights is None:
            at.weights = self._through(at, at.sums, True)
        return at

    def _values_at(self, at: _Points, log_density: F64Array) -> tuple[F64Array, F64Array, I64Array]:
        """F and r at the points of the cells in use, r in memory that the next call uses again; and the points as (class, first, end)."""
        count = int(at.begin[-1])
        if self.shares.shape[0] < count:
            self.shares = np.empty((count, self.exp_grid.shape[0]))
        values, shares = np.empty(count), self.shares[:count]
        launch(_at_points, at.slot_class, self._rows(at), at.slot_wide, at.begin, log_density, *_masses(log_density[None]), self.even, self.rows, values, shares)
        ends = at.begin[np.searchsorted(at.slot_class, np.arange(self.classes + 1))]
        # enough points that their products outweigh the square of nodes each task sums them in
        step = max(-(-count // (_PARTS * _ROWS)), self.exp_grid.shape[0]) * _ROWS
        return values, shares, np.array([
            (position, first, min(first + step, stop)) for position, (start, stop) in enumerate(zip(ends[:-1], ends[1:])) for first in range(start, stop, step)
        ])

    def _through(self, at: _Places, given: F64Array, transposed: bool) -> F64Array:
        out = np.empty_like(given)
        launch(_through, self.transforms, self.transform_at, transposed, at.slot_stretch, at.begin, at.in_scale, at.in_signal, given, out)
        return out

    def _derived(self, at: _Places, wanted: int, coefficients: F64Array, covariance: F64Array) -> tuple[F64Array, F64Array, F64Array]:
        padded = self._padded(self._padded(covariance).T)
        if wanted == _TRACE:
            coefficients = np.hstack([coefficients[:, :2], self._padded(coefficients[:, 2:])])
        size, count = padded.shape[0], self.stretch_of.shape[0]
        room = np.concatenate([[0], np.cumsum(at.begin[at.reach[:, 0, 1] + 1] - at.begin[at.reach[:, 0, 0]])])
        sums, slope, curvature = launch(
            _derive, self._shared(np.diff(self.parts) * self.costs[self.stretch_of, at.option[self.stretch_of], 0]), self.parts, self.stretch_of, self.offset, self.design, self.level, self._padded(at.thetas), at.width, at.in_scale, at.in_signal, at.kept,
            at.lowest, at.highest, at.least, at.begins, at.slot_of, at.reach, at.begin, wanted, padded, coefficients,
            room, np.zeros((room[-1], size if wanted == _CURVATURE else 1)), np.zeros((count, size)), np.zeros((count * size, size)),
        )
        each = self.columns if wanted == _CURVATURE else 1
        return self._through(at, np.ascontiguousarray(sums[:, :each]), True), slope[: self.columns], curvature[: self.columns, : self.columns]

    def values(self, log_densities: F64Array, thetas: F64Array) -> tuple[F64Array, F64Array]:
        """sum_j log Z_j at each place, with the classes' log pi and the theta of that place, and the most by which each is off."""
        rows: dict[bytes, int] = {}
        which = np.array([rows.setdefault(theta.tobytes(), len(rows)) for theta in thetas])
        distinct = thetas[np.unique(which, return_index=True)[1]]
        found, masses, first, together = np.zeros((thetas.shape[0], 2)), _masses(log_densities), 0, _PLACES
        while first < distinct.shape[0]:
            at = self._place(distinct[0]) if distinct.shape[0] == 1 else self._look(distinct[first : first + together])
            if self.columns:
                places, dense = at.thetas.shape[0], ~at.sparse
                slot_places = np.searchsorted(at.slot_stretch, np.arange(places + 1) * self.counts.shape[0])
                tables, given = (at.slot_stretch, at.slot_records, at.in_scale, at.in_signal, at.kept), at.sums
            else:
                places, dense, slot_places = 1, np.ones(at.slot_class.shape[0], dtype=bool), np.array([0, at.slot_class.shape[0]])
                none = np.empty(0, dtype=np.int64)
                tables, given = (none, none, none, none, none.reshape(0, 0)), at.weights
            rows = self._rows(at, dense, places == 1)
            if rows is None:
                together = places // 2
                continue
            asked = np.flatnonzero((which >= first) & (which < first + places))
            asked = asked[np.argsort(which[asked], kind="stable")]
            slots = [span[dense[span]] for span in (np.arange(slot_places[place], slot_places[place + 1]) for place in which[asked] - first)]
            every, density_of = np.concatenate(slots), np.repeat(asked, [own.shape[0] for own in slots])
            # those with the same points follow each other, and a core reads the points once
            order = np.argsort(rows[every], kind="stable")
            totals = np.empty((every.shape[0], 2))
            totals[order] = launch(
                _totals, every[order], density_of[order], at.slot_class, rows, at.slot_wide, at.begin, log_densities, *masses, self.even, self.rows, given, *tables,
                self.transforms, self.transform_at,
            )
            for column in range(found.shape[1]):
                found[:, column] += np.bincount(density_of, totals[:, column], found.shape[0])
            if not dense.all():
                found[:, 0] += self._few(at, asked, np.searchsorted(which[asked] - first, np.arange(places + 1)), log_densities)
            first += places
        return found[:, 0], self.bound + found[:, 1]

    def _few(self, at: _Places, asked: I64Array, first_of: I64Array, log_densities: F64Array) -> F64Array:
        """The sum of log Z over the records in sparse cells, for the densities ``asked`` for."""
        records = np.concatenate([[0], np.cumsum(at.slot_records * at.sparse)])
        # how many a part's cells hold, its own and its neighbours'
        few = np.maximum(records[at.reach[:, :, 1] + 1] - records[np.minimum(at.reach[:, :, 0], at.reach[:, :, 1] + 1)], 0)
        found = np.zeros((log_densities.shape[0], few.shape[0]))
        launch(
            _one_by_one, self._shared(np.minimum(few, np.diff(self.parts)[:, None]).sum(axis=1)), self.parts, self.stretch_of, self.offset, self.design, self.level,
            self._padded(at.thetas), at.width, self.middle, self.half_range, self.class_of, self.exp_grid, at.lowest, at.highest, at.least, at.begins, at.slot_of,
            at.sparse, few > 0, first_of, asked, log_densities, found,
        )
        # along the rows, so that a density's sum is rounded alike whether it is asked for alone or with others
        return found.sum(axis=1)

    def objective(self, log_density: F64Array, theta: F64Array, hessian_too: bool = True) -> tuple[float, float, float, F64Array, F64Array]:
        """(sum_j log Z_j, the most by which it is off, the sum of its terms' sizes, its gradient and its Hessian); the Hessian zero unless it
        is asked for."""
        at = self._at(theta)
        values, shares, tasks = self._values_at(at, log_density)
        error, slope, curvature = self.bound, np.zeros(self.columns), np.zeros((self.columns, self.columns))
        if self.columns:
            coefficients = self._through(at, values[:, None], False)
            error += _beyond(coefficients, at.kept, at.slot_stretch, at.slot_records, at.begin, at.in_scale, at.in_signal)
            sums, slope, curvature = self._derived(at, _CURVATURE if hessian_too else _SLOPE, coefficients, curvature)
            if hessian_too:
                at.weights = np.hstack([at.weights[:, :1], sums])
        weights = at.weights if hessian_too else np.ascontiguousarray(at.weights[:, :1])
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
        values, shares, tasks = self._values_at(at, log_density)
        if at.weights.shape[1] != 1 + self.columns:
            at.weights = np.hstack([at.weights[:, :1], self._derived(at, _CURVATURE, self._through(at, values[:, None], False), np.zeros((self.columns, self.columns)))[0]])
        nodes, densities = log_density.shape[1], log_density.size
        spans = [slice(start, start + nodes) for start in range(0, densities, nodes)]
        within, between = np.stack([covariance[span, span] for span in spans]), np.stack([covariance[span, densities:] for span in spans])
        applied, tables = np.empty_like(shares), np.empty((values.shape[0], 2 + self.columns))
        tables[:, 0] = values
        launch(_point_forms, tasks, within, between, shares, applied, tables)
        gradient, by_form = np.zeros(densities + self.columns), np.zeros(values.shape[0])
        if self.columns:
            sums, gradient[densities:], _none = self._derived(at, _TRACE, self._through(at, tables, False), np.ascontiguousarray(covariance[densities:, densities:]))
            by_form = sums[:, 0].copy()
        found = launch(_point_slopes, tasks, between, at.weights, by_form, shares, applied)
        for size, span, own, slopes, mass in zip(self.sizes, spans, within, found, np.exp(log_density)):
            at_mass = np.diag(own) - 2.0 * own @ mass
            gradient[span] = slopes - size * mass * (at_mass - mass @ at_mass)
        return gradient
