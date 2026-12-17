"""Every sum over the records of log Z and its derivatives, each record looked up in a table.

A record enters its log normalizer only through s = log(u P) and a = h^2 / P (``condensed_records``): u its prior scale, P its cavity
precision, h its shift. During a plan a stays and s moves with the annotations' effects theta, s_j = o_j + log P_j + d_j' theta. So log Z of
a class at one density pi is a function of two numbers, held here in cells of the (s, a) plane by its values F at Chebyshev points, L and A
the points' Lagrange polynomials:

    log Z_j = sum_il L_i(s_j) A_l(a_j) F_il(pi),    F(pi) = log sum_k pi_k (1 + q_k)^-1/2 exp(a q_k / (2 (1 + q_k))),  q_k = e^(s + g_k).

The nodes are visited at the points alone. Read from the other side a record adds the weight L_i(s_j) A_l(a_j) to the points of its cell,
and the sum over the records is the weights' sum over the points, in every derivative: with W the weights, V = sum_j L_i'(s_j) A_l(a_j) d_j
and r, tau a point's responsibilities and their form with a covariance,

    d/d eta = sum W (r - pi)                          d2/d eta2 = sum W (diag r - r r' - diag pi + pi pi')
    d/d theta = sum V F                               d2/d eta d theta = sum r V'
    d2/d theta2 = sum_j (sum_il L_i''(s_j) A_l(a_j) F_il) d_j d_j'

These are the exact derivatives of the looked-up sum. It differs from the records' own sum by at most ``bound``, at every density and
every theta: a cell's width and its points in s and in a come from ``condensed_records``' bounds, which hold wherever the cell lies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numba
import numpy as np

from sv_pgs._typing import F64Array, I64Array
from sv_pgs.condensed_records import _scale_height, _scale_order, _signal_order
from sv_pgs.host_kernels import launch

# These set the speed alone. The records of one cell multiplied together, whose products are sums over so many terms; those sorted by
# their cell together, whose design rows a core's second-level cache holds; the most parts summed apart, as many whatever the threads; and the
# rows whose products are one sum of so many terms.
_TOGETHER = 64
_NEAR = 4096
_PARTS = 64
_ROWS = 8
# What a pass over the records gives beside the weights W: nothing; the slope in theta; the slope's weights V and the curvature in theta.
_VALUE, _SLOPE, _CURVATURE = 0, 1, 2


@dataclass(frozen=True)
class _Stretch:
    """Records of one class whose a lie together: their range, the width of their cells in s, and a cell's points in s and in a."""

    records: I64Array
    signal_range: tuple[float, float]
    width: float
    orders: tuple[int, int]
    operations: float
    wide: bool


def _stretch(place: F64Array, signal: F64Array, records: I64Array, tolerance: float, nodes: int, columns: int) -> _Stretch:
    """These records as one stretch, with the width of cells that takes the fewest operations for value, gradient and curvature.

    A record multiplies each point's weight by each design column and its design row by itself; without a design it is visited once a plan.
    A point multiplies its responsibilities by themselves and by the columns. The widths are powers of 2 from twice the strip free of zeros
    (beyond it the points per width are constant) down to where the third derivative in s keeps half of float64's digits: against its own
    size, 3! M / height^3, the rounding of n points' values grows by (n - 1)^6 / (5!! half_width^3) (Markov's inequality)."""
    s, a = place[records], signal[records]
    low, high = float(a.min()), float(a.max())
    extent, height = float(s.max() - s.min()), _scale_height(high, 0.5 * tolerance)
    width, best = 2.0 ** math.ceil(math.log2(2.0 * height) + 1.0), None
    while True:
        in_scale = _scale_order(0.0, width, high, 0.5 * tolerance)[0]
        in_signal, wide = _signal_order(low, high, 0.5 * tolerance / (1.0 + 2.0 / math.pi * math.log(in_scale)))
        amplified = ((in_scale - 1) ** 2 * height / (0.5 * width)) ** 3 / (math.factorial(3) * 15.0)
        if best is not None and amplified * math.sqrt(np.finfo(np.float64).eps) > 1.0:
            return best
        cells, points = min(records.shape[0], int(extent / width) + 1), in_scale * in_signal
        a_record = 2.0 * points * (columns + 1) + columns * (columns + 1) if columns else 0.0
        operations = records.shape[0] * a_record + cells * points * 2.0 * nodes * (nodes + columns + 1)
        if best is None or operations < best.operations:
            best = _Stretch(records, (low, high), width, (in_scale, in_signal), operations, wide)
        width *= 0.5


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


@numba.njit(cache=True, parallel=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _placed(offset, design, theta, parts, starts, width, place, cell):
    """Each record's s and the number of its cell in its stretch. Returns, over the cells that hold records, in the order of the stretches
    and of s: each one's stretch and number; per stretch where its cells begin in ``slot_of`` and its lowest number; ``slot_of``; and the
    first and last such cell of each part."""
    count, stretches = parts.shape[0] - 1, starts.shape[0] - 1
    lows, highs = np.full((count, stretches), np.iinfo(np.int64).max), np.full((count, stretches), np.iinfo(np.int64).min)
    first_stretch = np.searchsorted(starts, parts[:-1], side="right") - 1
    for part in numba.prange(count):
        t = first_stretch[part]
        for j in range(parts[part], parts[part + 1]):
            while j >= starts[t + 1]:
                t += 1
            s, row = offset[j], design[j]
            for e in range(theta.shape[0]):
                s += row[e] * theta[e]
            place[j] = s
            cell[j] = np.int64(np.floor(s / width[t]))
            lows[part, t], highs[part, t] = min(lows[part, t], cell[j]), max(highs[part, t], cell[j])
    lowest, begins = np.empty(stretches, dtype=np.int64), np.zeros(stretches + 1, dtype=np.int64)
    for t in range(stretches):
        lowest[t] = lows[:, t].min()
        begins[t + 1] = begins[t] + highs[:, t].max() - lowest[t] + 1
    held = np.zeros((count, begins[-1]), dtype=np.bool_)
    for part in numba.prange(count):
        t = first_stretch[part]
        for j in range(parts[part], parts[part + 1]):
            while j >= starts[t + 1]:
                t += 1
            held[part, begins[t] + cell[j] - lowest[t]] = True
    slot_of, slots = np.full(begins[-1], -1), 0
    for index in range(begins[-1]):
        if held[:, index].any():
            slot_of[index] = slots
            slots += 1
    slot_stretch, slot_cell = np.empty(slots, dtype=np.int64), np.empty(slots, dtype=np.int64)
    for t in range(stretches):
        for index in range(begins[t], begins[t + 1]):
            if slot_of[index] >= 0:
                slot_stretch[slot_of[index]], slot_cell[slot_of[index]] = t, lowest[t] + index - begins[t]
    reach = np.empty((count, 2), dtype=np.int64)
    for part in range(count):
        here = slot_of[np.flatnonzero(held[part])]
        reach[part, 0], reach[part, 1] = here[0], here[-1]
    return slot_stretch, slot_cell, begins, lowest, slot_of, reach


@numba.njit(cache=True, parallel=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _at_points(slot_stretch, slot_cell, begin, width, middle, half_range, in_scale, in_signal, class_of, log_density, exp_grid, values, shares):
    """F and the responsibilities r at each point of the cells in use, the one place where the nodes are visited."""
    for slot in numba.prange(slot_stretch.shape[0]):
        t = slot_stretch[slot]
        n, m, logs = in_scale[t], in_signal[t], log_density[class_of[t]]
        roots = np.empty(exp_grid.shape[0])
        for i in range(n):
            base = np.exp(width[t] * (slot_cell[slot] + 0.5 + 0.5 * np.cos(np.pi * (i + 0.5) / n)))
            for l in range(m):
                point = begin[slot] + i * m + l
                # a Chebyshev point next to a = 0 may round to below it
                half = 0.5 * max(middle[t] + half_range[t] * np.cos(np.pi * (l + 0.5) / m), 0.0)
                share, most, total = shares[point], -np.inf, 0.0
                for k in range(exp_grid.shape[0]):
                    ratio = base * exp_grid[k]
                    retained = 1.0 / (1.0 + ratio)
                    roots[k] = np.sqrt(retained)
                    share[k] = logs[k] + half * (ratio * retained)
                    most = max(most, share[k])
                for k in range(exp_grid.shape[0]):
                    share[k] = np.exp(share[k] - most) * roots[k]
                    total += share[k]
                for k in range(exp_grid.shape[0]):
                    share[k] /= total
                values[point] = np.log(total) + most


@numba.njit(cache=True, parallel=True, error_model="numpy", fastmath={"reassoc", "contract"})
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


@numba.njit(cache=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _gather(rows, number, width, n, m, wanted, place, level, design, basis, near, columns):
    """The records ``rows`` of one cell side by side: the Chebyshev polynomials at their s and as many derivatives in s as are ``wanted``
    (``basis[derivative, degree]``), those at their a (``near``) and, for any derivative, their design. Returns how many, filled with zeros to
    whole vectors."""
    count = rows.shape[0]
    full = (count + 7) // 8 * 8
    x, y, step = basis[0, 1], near[-1], 2.0 / width
    for i in range(count):
        j = rows[i]
        x[i] = step * place[j] - 2.0 * number - 1.0
        near[0, i], near[1, i], y[i] = 1.0, level[j], 2.0 * level[j]
        if wanted != _VALUE:
            for e in range(design.shape[1]):
                columns[e, i] = design[j, e]
    for i in range(count, full):
        x[i], near[0, i], near[1, i], y[i] = 0.0, 0.0, 0.0, 0.0
        columns[:, i] = 0.0
    for degree in range(2, m):
        into, last, before = near[degree], near[degree - 1], near[degree - 2]
        for i in range(full):
            into[i] = y[i] * last[i] - before[i]
    basis[0, 0, :full], basis[1:, 0, :full] = 1.0, 0.0
    basis[1, 1, :full], basis[2:, 1, :full] = step, 0.0
    for degree in range(2, n):
        for derivative in range(wanted + 1):
            into, last, before = basis[derivative, degree], basis[derivative, degree - 1], basis[derivative, degree - 2]
            lower, factor = basis[max(derivative - 1, 0), degree - 1], 2.0 * derivative * step
            for i in range(full):
                into[i] = 2.0 * x[i] * last[i] - before[i] + factor * lower[i]
    return full


@numba.njit(cache=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _add_record_sums(full, n, m, basis, near, columns, wanted, coefficients, out, work, slope, curvature):
    """What ``_gather``'s records add to the sums of ``_record_sums``."""
    size = columns.shape[0]
    first, second, both = work[0], work[1], work[2]
    first[:full], second[:full] = 0.0, 0.0
    for l in range(m):
        there = near[l]
        for degree in range(n):
            index, own = degree * m + l, basis[0, degree]
            into, total = out[index], 0.0
            for i in range(full):
                total += own[i] * there[i]
            into[0] += total
            if wanted == _VALUE or degree == 0:
                continue
            factor, own = coefficients[index, 0], basis[1, degree]
            if wanted == _SLOPE:
                for i in range(full):
                    first[i] += factor * own[i] * there[i]
                continue
            twice = basis[2, degree]
            for i in range(full):
                both[i] = own[i] * there[i]
                second[i] += factor * twice[i] * there[i]
            for e in range(size):
                column, total = columns[e], 0.0
                for i in range(full):
                    total += both[i] * column[i]
                into[1 + e] += total
    if wanted == _SLOPE:
        for e in range(size):
            column, total = columns[e], 0.0
            for i in range(full):
                total += first[i] * column[i]
            slope[e] += total
    if wanted == _CURVATURE:
        for e in range(size):
            column = columns[e]
            for i in range(full):
                both[i] = second[i] * column[i]
            for f in range(e + 1):
                other, total = columns[f], 0.0
                for i in range(full):
                    total += both[i] * other[i]
                curvature[e, f] += total


@numba.njit(cache=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _add_trace_sums(full, n, m, basis, near, columns, covariance, coefficients, out, work, slope):
    """What ``_gather``'s records add to the sums of ``_trace_sums``."""
    size = columns.shape[0]
    form, along, both = work[0], work[1], work[2]
    form[:full], along[:full] = 0.0, 0.0
    for e in range(size):
        column = columns[e]
        both[:full] = 0.0
        for f in range(size):
            factor, other = covariance[e, f], columns[f]
            for i in range(full):
                both[i] += factor * other[i]
        for i in range(full):
            form[i] += both[i] * column[i]
    for l in range(m):
        there = near[l]
        for degree in range(1, n):
            index = degree * m + l
            table, total = coefficients[index], 0.0
            once, twice, thrice = basis[1, degree], basis[2, degree], basis[3, degree]
            for i in range(full):
                both[i] = 2.0 * twice[i] * there[i]
                total += twice[i] * there[i] * form[i]
                along[i] += there[i] * (table[1] * once[i] + table[0] * thrice[i] * form[i])
            out[index, 0] += total
            for e in range(size):
                factor, column = table[2 + e], columns[e]
                for i in range(full):
                    along[i] += factor * both[i] * column[i]
    for e in range(size):
        column, total = columns[e], 0.0
        for i in range(full):
            total += along[i] * column[i]
        slope[e] += total


@numba.njit(cache=True, parallel=True, error_model="numpy")
def _record_sums(
    parts, starts, width, in_scale, in_signal, begins, lowest, slot_of, reach, begin, place, cell, level, design, wanted, covariance, coefficients,
):
    """The one pass over the records. ``wanted`` below ``_CURVATURE``: their sums against each cell's Chebyshev polynomials in s and in a,
    which are the weights W seen from the coefficients, and the slope in theta of the sum with these ``coefficients``. ``_CURVATURE``: beside W those of
    the derivative times each design column, V, and the curvature in theta. Above it: the sums of the second derivative times d' C d, C the
    ``covariance`` of theta, and the slope in theta of the form of all blocks (``LookedUpRecords.trace_gradient``)."""
    count, size = parts.shape[0] - 1, design.shape[1]
    each = 1 + size if wanted == _CURVATURE else 1
    room = np.zeros(count + 1, dtype=np.int64)
    for part in range(count):
        room[part + 1] = room[part] + begin[reach[part, 1] + 1] - begin[reach[part, 0]]
    apart, slopes, curvatures = np.zeros((room[-1], each)), np.zeros((count, size)), np.zeros((count, size, size))
    first_stretch, most = np.searchsorted(starts, parts[:-1], side="right") - 1, max(2, in_scale.max())
    for part in numba.prange(count):
        basis, near = np.empty((4, most, _TOGETHER)), np.empty((max(2, in_signal.max()) + 1, _TOGETHER))
        columns, work, order = np.empty((size, _TOGETHER)), np.empty((3, _TOGETHER)), np.empty(_NEAR, dtype=np.int64)
        t, start = first_stretch[part], parts[part]
        while start < parts[part + 1]:
            while start >= starts[t + 1]:
                t += 1
            stop = min(start + _NEAR, parts[part + 1], starts[t + 1])
            low = cell[start:stop].min()
            ends = np.zeros(cell[start:stop].max() - low + 2, dtype=np.int64)
            for j in range(start, stop):
                ends[cell[j] - low + 1] += 1
            for c in range(1, ends.shape[0]):
                ends[c] += ends[c - 1]
            for j in range(start, stop):
                order[ends[cell[j] - low]] = j
                ends[cell[j] - low] += 1
            n, m, first = in_scale[t], in_signal[t], 0
            for c in range(ends.shape[0] - 1):
                if ends[c] == first:
                    continue
                slot = slot_of[begins[t] + low + c - lowest[t]]
                table = coefficients[begin[slot] : begin[slot + 1]]
                into = apart[room[part] + begin[slot] - begin[reach[part, 0]] :][: n * m]
                for these in range(first, ends[c], _TOGETHER):
                    rows = order[these : min(these + _TOGETHER, ends[c])]
                    full = _gather(rows, low + c, width[t], n, m, wanted, place, level, design, basis, near, columns)
                    if wanted <= _CURVATURE:
                        _add_record_sums(full, n, m, basis, near, columns, wanted, table, into, work, slopes[part], curvatures[part])
                    else:
                        _add_trace_sums(full, n, m, basis, near, columns, covariance, table, into, work, slopes[part])
                first = ends[c]
            start = stop
    sums = np.zeros((begin[-1], each))
    for part in range(count):
        sums[begin[reach[part, 0]] : begin[reach[part, 1] + 1]] += apart[room[part] : room[part + 1]]
        if part:
            slopes[0] += slopes[part]
            curvatures[0] += curvatures[part]
    return sums, slopes[0], curvatures[0]


@numba.njit(cache=True, parallel=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _point_sums(tasks, masses, weights, shares, squares_too):
    """Over each class's points, with D = r - pi, W their weights and V the rest of their row: sum W D, and where ``squares_too`` the
    lower triangle of sum W D D' and sum D V'. ``tasks`` are (class, first point, end), summed apart and added in their order."""
    count, classes, nodes, size = tasks.shape[0], masses.shape[0], masses.shape[1], weights.shape[1] - 1
    squares = nodes if squares_too else 0
    summed, outer, cross = np.zeros((count, nodes)), np.zeros((count, squares, nodes)), np.zeros((count, squares, size))
    for task in numba.prange(count):
        position, start, stop = tasks[task]
        deviations, scaled, mass = np.empty((_ROWS, nodes)), np.empty((_ROWS, nodes)), masses[position]
        for first in range(start, stop, _ROWS):
            here = min(_ROWS, stop - first)
            deviations[here:], scaled[here:] = 0.0, 0.0
            for i in range(here):
                share, weight, own, other = shares[first + i], weights[first + i, 0], deviations[i], scaled[i]
                for k in range(nodes):
                    own[k] = share[k] - mass[k]
                    other[k] = weight * own[k]
                    summed[task, k] += other[k]
            if not squares_too:
                continue
            a, b, c, d, e, f, g, h = deviations
            for k in range(nodes):
                q, r, s, t, u, v, w, x = scaled[:, k]
                into = outer[task, k]
                for l in range(k + 1):
                    into[l] += q * a[l] + r * b[l] + s * c[l] + t * d[l] + u * e[l] + v * f[l] + w * g[l] + x * h[l]
            for i in range(here):
                own, beside = deviations[i], weights[first + i, 1:]
                for k in range(nodes):
                    into, factor = cross[task, k], own[k]
                    for column in range(size):
                        into[column] += factor * beside[column]
    in_class, outers, crosses = np.zeros((classes, nodes)), np.zeros((classes, squares, nodes)), np.zeros((classes, squares, size))
    for k in numba.prange(nodes):
        for task in range(count):
            position = tasks[task, 0]
            in_class[position, k] += summed[task, k]
            if squares_too:
                outers[position, k, : k + 1] += outer[task, k, : k + 1]
                crosses[position, k] += cross[task, k]
    return in_class, outers, crosses


@numba.njit(cache=True, parallel=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _point_forms(tasks, within, between, shares, applied, tables):
    """At each point, with E and B its class's blocks ``within`` the densities and ``between`` them and theta: diag E - 2 E r (``applied``),
    and tau = diag(E)' r - r' E r and B' r (``tables`` from the second column on)."""
    nodes, size = within.shape[1], between.shape[2]
    whole = nodes // _ROWS * _ROWS
    for task in numba.prange(tasks.shape[0]):
        position, start, stop = tasks[task]
        own, beside, product = within[position], between[position], np.empty(nodes)
        for point in range(start, stop):
            share, table = shares[point], tables[point]
            product[:] = 0.0
            for k in range(0, whole, _ROWS):
                q, r, s, t, u, v, w, x = share[k : k + _ROWS]
                a, b, c, d, e, f, g, h = own[k : k + _ROWS]
                for l in range(nodes):
                    product[l] += q * a[l] + r * b[l] + s * c[l] + t * d[l] + u * e[l] + v * f[l] + w * g[l] + x * h[l]
            for k in range(whole, nodes):
                for l in range(nodes):
                    product[l] += share[k] * own[k, l]
            table[1:], tau = 0.0, 0.0
            for k in range(nodes):
                applied[point, k] = own[k, k] - 2.0 * product[k]
                tau += share[k] * (own[k, k] - product[k])
                for column in range(size):
                    table[2 + column] += share[k] * beside[k, column]
            table[1] = tau


@numba.njit(cache=True, parallel=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _point_slopes(tasks, between, weights, by_form, shares, applied):
    """Per class the gradient in eta of sum W tau + 2 sum r' B V + sum Q F over its points, Q ``by_form``."""
    count, nodes, size = tasks.shape[0], shares.shape[1], between.shape[2]
    apart = np.zeros((count, nodes))
    for task in numba.prange(count):
        position, start, stop = tasks[task]
        beside, inner = between[position], np.empty(nodes)
        for point in range(start, stop):
            share, weight, mean = shares[point], weights[point], 0.0
            for k in range(nodes):
                total = 0.0
                for column in range(size):
                    total += beside[k, column] * weight[1 + column]
                inner[k] = weight[0] * applied[point, k] + 2.0 * total
                mean += share[k] * inner[k]
            for k in range(nodes):
                apart[task, k] += share[k] * (inner[k] - mean + by_form[point])
    found = np.zeros((between.shape[0], nodes))
    for task in range(count):
        found[tasks[task, 0]] += apart[task]
    return found


@dataclass
class _Place:
    """The records at one theta: their cells and, once a pass over the records has made them, the points' weights W and V."""

    theta: F64Array
    slots: tuple
    begin: I64Array
    weights: F64Array | None = None


class LookedUpRecords:
    """The records of one prior and one cavity. ``bound`` holds for the value of the sum over all of them, in nats.

    ``log_scale`` are the records' log u at ``theta``, where the tables are laid out; they serve every other theta too. All results are in the
    coordinates of the densities' logarithms, class after class, and of theta."""

    def __init__(
        self, class_rows: tuple[I64Array, ...], log_scale: F64Array, design: F64Array, theta: F64Array, grid: F64Array,
        precision: F64Array, shift: F64Array, tolerance: float,
    ) -> None:
        if not np.all(precision > 0.0):
            raise ValueError(f"{int(np.sum(~(precision > 0.0)))} records' cavity precisions are not positive: they have no place in the table")
        self.exp_grid, self.columns, self.classes = np.exp(grid), design.shape[1], len(class_rows)
        self.sizes, self.bound = np.array([rows.shape[0] for rows in class_rows]), tolerance * log_scale.shape[0]
        place, signal = log_scale + np.log(precision), np.square(shift) / precision
        found = [
            (position, piece) for position, rows in enumerate(class_rows) if rows.shape[0]
            for piece in _stretches(place, signal, _stretch(place, signal, rows, tolerance, grid.shape[0], self.columns), tolerance, grid.shape[0], self.columns)
        ]
        stretches = [piece for _position, piece in found]
        self.class_of = np.array([position for position, _piece in found])
        self.width = np.array([piece.width for piece in stretches])
        self.in_scale, self.in_signal = (np.array([piece.orders[axis] for piece in stretches]) for axis in (0, 1))
        counts = np.array([piece.records.shape[0] for piece in stretches])
        self.starts = np.concatenate([[0], np.cumsum(counts)])
        order = np.concatenate([piece.records[np.argsort(place[piece.records])] for piece in stretches])
        low, high = np.array([piece.signal_range for piece in stretches]).T
        self.middle, self.half_range = 0.5 * (low + high), 0.5 * (high - low)
        # each record's a on its stretch's [-1, 1]
        stretch = np.repeat(np.arange(len(stretches)), counts)
        self.level = np.clip((signal[order] - self.middle[stretch]) / np.where(high > low, self.half_range, 1.0)[stretch], -1.0, 1.0)
        self.design = np.ascontiguousarray(design[order])
        self.offset = place[order] - self.design @ theta
        parts = min(_PARTS, order.shape[0] // _TOGETHER + 1)
        self.parts = np.arange(parts + 1) * order.shape[0] // parts
        self.place, self.cell = np.empty(order.shape[0]), np.empty(order.shape[0], dtype=np.int64)
        most = int(max(self.in_scale.max(), self.in_signal.max()))
        self.transforms = np.zeros((most + 1, most, most))
        for n in np.unique([self.in_scale, self.in_signal]):
            degrees = np.arange(n)
            self.transforms[n, :n, :n] = np.cos(np.pi * degrees[:, None] * (degrees[None, :] + 0.5) / n) * (2.0 / n)
            self.transforms[n, 0] *= 0.5
        self.at: _Place | None = None
        self.shares = np.empty((0, grid.shape[0]))

    def _at(self, theta: F64Array) -> _Place:
        if self.at is None or not np.array_equal(self.at.theta, theta):
            theta = np.array(theta, dtype=np.float64)
            slots = launch(_placed, self.offset, self.design, theta, self.parts, self.starts, self.width, self.place, self.cell)
            stretch = slots[0]
            self.at = _Place(theta, slots, np.concatenate([[0], np.cumsum(self.in_scale[stretch] * self.in_signal[stretch])]))
        return self.at

    def _points(self, at: _Place, log_density: F64Array) -> tuple[F64Array, F64Array, I64Array]:
        """F and r at the points of the cells in use, r in memory that the next call uses again; and the points as (class, first, end)."""
        count = int(at.begin[-1])
        if self.shares.shape[0] < count:
            self.shares = np.empty((count, self.exp_grid.shape[0]))
        values, shares = np.empty(count), self.shares[:count]
        launch(_at_points, *at.slots[:2], at.begin, self.width, self.middle, self.half_range, self.in_scale, self.in_signal, self.class_of, log_density, self.exp_grid, values, shares)
        ends = at.begin[np.searchsorted(self.class_of[at.slots[0]], np.arange(self.classes + 1))]
        step = -(-count // (_PARTS * _ROWS)) * _ROWS
        return values, shares, np.array([
            (position, first, min(first + step, stop)) for position, (start, stop) in enumerate(zip(ends[:-1], ends[1:])) for first in range(start, stop, step)
        ])

    def _through(self, at: _Place, given: F64Array, transposed: bool) -> F64Array:
        out = np.empty_like(given)
        launch(_through, self.transforms, transposed, at.slots[0], at.begin, self.in_scale, self.in_signal, given, out)
        return out

    def _sums(self, at: _Place, wanted: int, coefficients: F64Array, covariance: F64Array) -> tuple[F64Array, F64Array, F64Array]:
        _stretch_of, _number, begins, lowest, slot_of, reach = at.slots
        sums, slope, curvature = launch(
            _record_sums, self.parts, self.starts, self.width, self.in_scale, self.in_signal, begins, lowest, slot_of, reach,
            at.begin, self.place, self.cell, self.level, self.design, wanted, covariance, coefficients,
        )
        return self._through(at, sums, True), slope, curvature

    def _weighed(self, at: _Place, values: F64Array, wanted: int) -> tuple[F64Array, F64Array, F64Array]:
        """The points' weights [W, V], the slope and the curvature in theta. Without a design W is made once for all densities."""
        wanted = wanted if self.columns else _VALUE
        slope, curvature = np.zeros(self.columns), np.zeros((self.columns, self.columns))
        if wanted != _VALUE or at.weights is None:
            coefficients = self._through(at, values[:, None], False)
            at.weights, slope, curvature = self._sums(at, wanted, coefficients, np.zeros((self.columns, self.columns)))
        return at.weights, slope, curvature

    def value(self, log_density: F64Array, theta: F64Array) -> float:
        """sum_j log Z_j, with ``log_density`` the classes' log pi."""
        at = self._at(theta)
        values = self._points(at, log_density)[0]
        return float(self._weighed(at, values, _VALUE)[0][:, 0] @ values)

    def objective(self, log_density: F64Array, theta: F64Array, hessian_too: bool = True) -> tuple[float, float, F64Array, F64Array]:
        """(sum_j log Z_j, the sum of its terms' sizes, its gradient and its Hessian); the Hessian zero unless it is asked for."""
        at = self._at(theta)
        values, shares, tasks = self._points(at, log_density)
        weights, slope, curvature = self._weighed(at, values, _CURVATURE if hessian_too else _SLOPE)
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
        return float(weights[:, 0] @ values), float(np.abs(weights[:, 0]) @ np.abs(values)), gradient, hessian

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
