"""How far the records' tilted means have moved from a fixed point, each record looked up in a table (``looked_up_records``).

With q_k = u P e^g_k, t_k = q_k / (1 + q_k) and r the responsibilities, a record's tilted mean and variance are

    m = (h / P) T,    v = U / P,    T = sum_k r_k t_k,    U = T + a sum_k r_k (t_k - T)^2,    a = h^2 / P,

and T and U, as log Z, are functions of s = log(u P) and a alone. So the nodes are visited at the table's points, and a record reads its T and U
and their slopes in s from its cell. Its move D from the fixed point is taken by itself, and squared then: the squares' own tables would leave the
rounding of m^2 where D is small. The derivatives are those of the looked-up numbers, with dT / d eta_k = r_k (t_k - T) and
dU / d eta_k = r_k ((t_k - T) + a ((t_k - T)^2 - sum_l r_l (t_l - T)^2)) at the points, against which the records' pulls are weighed as their
number is for log Z."""

from __future__ import annotations

from collections.abc import Iterator

import numba
import numpy as np

from sv_pgs._typing import F64Array
from sv_pgs.compiled import compiled, launch
from sv_pgs.host_kernels import cross, product
from sv_pgs.looked_up_records import _NEAR, _ROWS, _TOGETHER, LookedUpRecords, _add_products, _by_cell, _combine, _lattice, _polynomials

_TINY = float(np.finfo(np.float64).tiny)


@compiled(parallel=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _point_moments(shares, s, a, exp_grid, moments, by_mean, by_form):
    """T and U at each point and, unless these are empty, what a node's log mass moves them by."""
    count, nodes, moves_too = moments.shape[0], exp_grid.shape[0], by_mean.shape[0] > 0
    for block in numba.prange((count + _ROWS - 1) // _ROWS):
        gone = np.empty(nodes)
        for point in range(block * _ROWS, min((block + 1) * _ROWS, count)):
            high = max(s[point], 0.0)
            one, base = np.exp(-high), np.exp(s[point] - high)
            mean, spread = 0.0, 0.0
            for k in range(nodes):
                gone[k] = base * exp_grid[k] / (one + base * exp_grid[k])
                mean += shares[point, k] * gone[k]
            for k in range(nodes):
                spread += shares[point, k] * (gone[k] - mean) * (gone[k] - mean)
            moments[point, 0], moments[point, 1] = mean, mean + a[point] * spread
            if moves_too:
                for k in range(nodes):
                    by_mean[point, k] = shares[point, k] * (gone[k] - mean)
                    by_form[point, k] = by_mean[point, k] + a[point] * (by_mean[point, k] * (gone[k] - mean) - shares[point, k] * spread)


@compiled(_nrt=False, error_model="numpy", fastmath={"reassoc", "contract"})
def _add_read(full, m, kept, own, basis, near, coefficients, at_point, derivatives, work, inner):
    """work[f + derivative F, i]: the F functions with these ``coefficients`` at ``_polynomials``' records, and their derivatives in s."""
    functions = coefficients.shape[1]
    for row in range(functions * (derivatives + 1)):
        for i in range(full):
            work[row, i] = 0.0
    for l in range(m):
        for derivative in range(derivatives + 1):
            for f in range(functions):
                row = f + derivative * functions
                for i in range(full):
                    inner[0, i] = 0.0
                for degree in range(derivative, kept[own, l]):
                    factor = coefficients[at_point + degree * m + l, f]
                    for i in range(full):
                        inner[0, i] += factor * basis[derivative, degree, i]
                for i in range(full):
                    work[row, i] += inner[0, i] * near[l, i]


@compiled(parallel=True, error_model="numpy")
def _read(
    shares, parts, stretch_of, offset, design, level, theta, width, in_scale, in_signal, kept, lowest, highest, least, begins, slot_of, begin,
    coefficients, derivatives, found,
):
    """``found`` [record]: the functions with these ``coefficients`` at every record, and with ``derivatives`` 1 their slopes in s behind them."""
    most_cells = (highest - lowest).max() + 1
    for worker in numba.prange(shares.shape[0] - 1):
        basis, near = np.empty((derivatives + 1, max(2, in_scale.max()), _TOGETHER)), np.empty((max(2, in_signal.max()), _TOGETHER))
        columns, moved, order = np.zeros((theta.shape[1], _NEAR + _ROWS)), np.empty((1, _NEAR)), np.empty(_NEAR, dtype=np.int64)
        cell_of, ends = np.empty(_NEAR, dtype=np.int64), np.empty(most_cells + 1, dtype=np.int64)
        work, inner = np.empty((found.shape[1], _TOGETHER)), np.empty((1, _TOGETHER))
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
                    at_point = begin[slot_of[begins[own] + low + c - least[own]]]
                    for these in range(first, ends[c], _TOGETHER):
                        stop = min(these + _TOGETHER, ends[c])
                        full = _polynomials(order, these, stop, start, moved, level, low + c, width[own], n, m, derivatives, basis, near)
                        _add_read(full, m, kept, own, basis, near, coefficients, at_point, derivatives, work, inner)
                        for i in range(stop - these):
                            for row in range(found.shape[1]):
                                found[start + order[these + i], row] = work[row, i]
                    first = ends[c]


@compiled(parallel=True, error_model="numpy")
def _weigh_with(
    shares, parts, stretch_of, offset, design, level, theta, width, in_scale, in_signal, kept, lowest, highest, least, begins, slot_of, reach, begin,
    given, pulled, mixed, square, room, apart, slopes, curvatures,
):
    """The records' sums against their cells' kept polynomials, each record times its row of ``given`` and, behind these, ``mixed`` times its row of the
    design; and over all records the design times each column of ``pulled``, and ``square`` times its products. Without ``mixed`` neither of the
    last is asked for. ``apart``, from ``room`` on for each part, ``slopes`` and ``curvatures`` are zeros to sum each part's in."""
    count, size, most_cells = parts.shape[0] - 1, theta.shape[1], (highest - lowest).max() + 1
    ahead, sides, forms = (given.shape[1] + _ROWS - 1) // _ROWS * _ROWS, pulled.shape[1], mixed.shape[0] > 0
    for worker in numba.prange(shares.shape[0] - 1):
        basis, near = np.empty((1, max(2, in_scale.max()), _TOGETHER)), np.empty((max(2, in_signal.max()), _TOGETHER))
        columns, moved, order = np.zeros((size, _NEAR + _ROWS)), np.empty((1, _NEAR)), np.empty(_NEAR, dtype=np.int64)
        cell_of, ends = np.empty(_NEAR, dtype=np.int64), np.empty(most_cells + 1, dtype=np.int64)
        weighed, near_columns, work = np.zeros((apart.shape[1], _TOGETHER)), np.empty((size, _TOGETHER)), np.empty((1, _TOGETHER))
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
                    at_sum = room[part] + begin[slot_of[begins[own] + low + c - least[own]]] - begin[reach[part, 0, 0]]
                    for these in range(first, ends[c], _TOGETHER):
                        stop = min(these + _TOGETHER, ends[c])
                        full = _polynomials(order, these, stop, start, moved, level, low + c, width[own], n, m, 0, basis, near)
                        for i in range(full):
                            record = start + order[min(these + i, stop - 1)]
                            inside = 1.0 if these + i < stop else 0.0
                            for g in range(given.shape[1]):
                                weighed[g, i] = inside * given[record, g]
                            for e in range(size):
                                near_columns[e, i] = inside * columns[e, record - start]
                                if forms:
                                    weighed[ahead + e, i] = mixed[record] * near_columns[e, i]
                        for l in range(m):
                            for degree in range(kept[own, l]):
                                for i in range(full):
                                    work[0, i] = basis[0, degree, i] * near[l, i]
                                _add_products(work, 0, weighed, weighed.shape[0], full, apart, at_sum + degree * m + l, 0)
                        for side in range(sides):
                            for i in range(full):
                                work[0, i] = pulled[start + order[min(these + i, stop - 1)], side]
                            _add_products(work, 0, near_columns, size, full, slopes, part * sides + side, 0)
                        if forms:
                            for e in range(size):
                                for i in range(full):
                                    work[0, i] = square[start + order[min(these + i, stop - 1)]] * near_columns[e, i]
                                _add_products(work, 0, near_columns, (e // _ROWS + 1) * _ROWS, full, curvatures, part * size + e, 0)
                    first = ends[c]
    sums = np.zeros((begin[-1], apart.shape[1]))
    for part in range(count):
        sums[begin[reach[part, 0, 0]] : begin[reach[part, 0, 1] + 1]] += apart[room[part] : room[part + 1]]
        if part:
            slopes[:sides] += slopes[part * sides : (part + 1) * sides]
            if forms:
                curvatures[:size] += curvatures[part * size : (part + 1) * size]
    return sums, slopes[:sides], curvatures[:size]


@compiled(parallel=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _sums_of_moves(parts, centre, precision, mean, variance, moments, first):
    """D^2 over v_k and over v, D over v_k times each column of ``first``, and D^2 times P, summed over the records of each part and then over the parts."""
    count, sides = parts.shape[0] - 1, first.shape[1]
    apart = np.zeros((count, 2 + sides + 1))
    for part in numba.prange(count):
        for j in range(parts[part], parts[part + 1]):
            move = centre[j] * moments[j, 0] - mean[j]
            pull = move / variance[j]
            apart[part, 0] += pull * move
            apart[part, 1] += move * move / max(moments[j, 1] / precision[j], _TINY)
            for side in range(sides):
                apart[part, 2 + side] += pull * first[j, side]
            apart[part, 2 + sides] += precision[j] * move * move
    found = np.zeros(2 + sides + 1)
    for part in range(count):
        found += apart[part]
    return found


@compiled(parallel=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _pulls_of_moves(parts, centre, precision, mean, variance, moments, first, wanted, given, pulled, at_start):
    """For each row of ``wanted``, factors of ``_sums_of_moves``' four sums with one ``first``: the pulls on each record's T and, behind them, on its U
    (``given``), both times their slopes in s (``pulled``), and the pull on its first-order move (``at_start``)."""
    rows = wanted.shape[0]
    for part in numba.prange(parts.shape[0] - 1):
        for j in range(parts[part], parts[part + 1]):
            move, inverse, own = centre[j] * moments[j, 0] - mean[j], 1.0 / variance[j], 1.0 / max(moments[j, 1] / precision[j], _TINY)
            for row in range(rows):
                on_mean = 2.0 * move * (wanted[row, 0] * inverse + wanted[row, 1] * own + wanted[row, 3] * precision[j]) + wanted[row, 2] * inverse * first[j, 0]
                given[j, row], given[j, rows + row] = centre[j] * on_mean, -wanted[row, 1] * move * own * move * own / precision[j]
                pulled[j, row] = given[j, row] * moments[j, 2] + given[j, rows + row] * moments[j, 3]
                at_start[j, row] = centre[j] * wanted[row, 2] * inverse * move


class _Place:
    """T and U at one density and theta: at the points, and per record; with ``moves_too`` also their slopes in s and what the nodes' log masses move."""

    def __init__(self, table: LookedUpRecords, log_density: F64Array, theta: F64Array, moves_too: bool = True) -> None:
        self.table, self.at = table, table._at(theta)
        values, shares, _tasks = table._values_at(self.at, log_density)
        self.log_normalizer = float(self.at.weights[:, 0] @ values)
        own = self.at.slot_stretch
        s, self.signal = _lattice(
            self.at.slot_cell, self.at.width[own], table.middle[own], table.half_range[own], self.at.in_scale[own], self.at.in_signal[own], self.at.begin[:-1],
        )
        self.points, (self.by_mean, self.by_form) = np.empty((values.shape[0], 2)), np.empty((2, shares.shape[0] if moves_too else 0, shares.shape[1]))
        launch(_point_moments, shares, s, self.signal, table.exp_grid, self.points, self.by_mean, self.by_form)
        self.records = self.read(self.points, moves_too)

    def read(self, given: F64Array, slopes_too: bool = False) -> F64Array:
        """Functions given at the points, at every record, and with ``slopes_too`` their slopes in s behind them."""
        table, at = self.table, self.at
        found = np.empty((table.offset.shape[0], given.shape[1] * (1 + slopes_too)))
        launch(_read, *self._pass(), at.begin, table._through(at, np.ascontiguousarray(given), False), int(slopes_too), found)
        return found

    def _pass(self) -> tuple:
        table, at = self.table, self.at
        return (
            table._shared(np.diff(table.parts) * table.costs[table.stretch_of, at.option[table.stretch_of], 0]), table.parts, table.stretch_of, table.offset, table.design,
            table.level, table._padded(at.thetas), at.width, at.in_scale, at.in_signal, at.kept, at.lowest, at.highest, at.least, at.begins, at.slot_of,
        )

    def classes(self) -> Iterator[tuple[slice, slice]]:
        """Each class's points, and its place among the densities."""
        nodes = self.by_mean.shape[1]
        ends = self.at.begin[np.searchsorted(self.at.slot_class, np.arange(self.table.classes + 1))]
        for position, (start, stop) in enumerate(zip(ends[:-1], ends[1:])):
            yield slice(int(start), int(stop)), slice(position * nodes, (position + 1) * nodes)

    def _weigh(self, given: F64Array, pulled: F64Array, mixed: F64Array, square: F64Array) -> tuple[F64Array, F64Array, F64Array, F64Array]:
        """``_weigh_with``: at the points, the weights of ``given``'s columns and of the design times ``mixed``; and the two sums over all records."""
        table, at = self.table, self.at
        size, count = table.columns + -table.columns % _ROWS, table.stretch_of.shape[0]
        ahead = given.shape[1] + -given.shape[1] % _ROWS
        room = np.concatenate([[0], np.cumsum(at.begin[at.reach[:, 0, 1] + 1] - at.begin[at.reach[:, 0, 0]])])
        sums, slopes, curvature = launch(
            _weigh_with, *self._pass(), at.reach, at.begin, given, pulled, mixed, square, room,
            np.zeros((room[-1], ahead + (size if mixed.size else 0))), np.zeros((count * pulled.shape[1], size)), np.zeros((count * size if mixed.size else 0, size)),
        )
        weights = table._through(at, sums, True)
        return weights[:, : given.shape[1]], weights[:, ahead : ahead + table.columns], slopes[:, : table.columns], curvature[:, : table.columns]

    def pulled_back(self, given: F64Array, pulled: F64Array) -> tuple[F64Array, F64Array]:
        """The weights at the points of each column of ``given``, a number per record, and the design's sum with each column of ``pulled``."""
        weights, _mixed, slopes, _square = self._weigh(given, pulled, np.empty(0), np.empty(0))
        return weights, slopes

    def metric(self, against_own: float, alone: float) -> F64Array:
        """sum_j J_j' (``against_own`` / v_j + ``alone`` P_j) J_j in z, J_j the first-order moves of a record's mean."""
        densities, columns = self.table.classes * self.by_mean.shape[1], self.table.columns
        found = np.zeros((densities + columns,) * 2)
        if against_own == alone == 0.0:
            return found
        signal, form, slope = self.table.signal, np.maximum(self.records[:, 1], _TINY), self.records[:, 2]
        mixed = signal * (against_own / form + alone) * slope
        none = np.empty((form.shape[0], 0))
        _weights, weights, _slopes, square = self._weigh(none, none, mixed, mixed * slope)
        found[densities:, densities:] = np.tril(square[:columns]) + np.tril(square[:columns], -1).T
        count = self.points.shape[0]
        at_points = self.at.weights[:, 0] * self.signal[:count] * (against_own / np.maximum(self.points[:, 1], _TINY) + alone)
        for own, span in self.classes():
            if own.stop > own.start:
                found[span, span] = cross(at_points[own, None] * self.by_mean[own], self.by_mean[own])
                found[span, densities:] = cross(self.by_mean[own], weights[own])
        found[densities:, :densities] = found[:densities, densities:].T
        return 0.5 * (found + found.T)


class LookedUpMoves:
    """The fixed point x_k of a local model: the records' tilted means m_k and variances v_k there, the means' first-order moves J, and Q = J' V_k^-1 J in
    z. ``size`` is sum_j m_kj^2 / v_kj, at whose size a sum of moves is rounded. The records are ``table``'s, in its order; those it leaves out never
    move."""

    def __init__(self, table: LookedUpRecords, log_density: F64Array, theta: F64Array) -> None:
        self.table, self.place = table, _Place(table, log_density, theta)
        self.mean, self.variance = table.centre * self.place.records[:, 0], np.maximum(self.place.records[:, 1] / table.precision, _TINY)
        self.metric, self.size = self.place.metric(1.0, 0.0), float(np.sum(np.square(self.mean) / self.variance))

    def first_moves(self, directions_z: F64Array) -> F64Array:
        """J times each direction, a column of records each."""
        densities = directions_z.shape[0] - self.table.columns
        at_points = np.zeros((self.place.points.shape[0], directions_z.shape[1]))
        for own, span in self.place.classes():
            if own.stop > own.start:
                at_points[own] = product(self.place.by_mean[own], directions_z[span])
        along = self.place.read(at_points) + self.place.records[:, 2:3] * product(self.table.design, directions_z[densities:])
        return self.table.centre[:, None] * along

    def along(self, log_densities: F64Array, thetas: F64Array, first: F64Array) -> F64Array:
        """sum_j log Z_j and ``_sums_of_moves`` with ``first`` at each place, a column each."""
        found = np.empty((1 + 2 + first.shape[1] + 1, thetas.shape[0]))
        for step, (log_density, theta) in enumerate(zip(log_densities, thetas)):
            place = _Place(self.table, log_density, theta, moves_too=False)
            found[0, step], found[1:, step] = place.log_normalizer, self._sums(place, first)
        return found

    def _sums(self, place: _Place, first: F64Array) -> F64Array:
        table = self.table
        return launch(_sums_of_moves, table.parts, table.centre, table.precision, self.mean, self.variance, place.records, first)


class Moved:
    """The records' moves D from ``start`` to one place, ``away_z`` from it. ``sums``: over the records D^2 / v_k, D^2 / v, D D_1 / v_k and P D^2, D_1 = J ``away_z``."""

    def __init__(self, start: LookedUpMoves, log_density: F64Array, theta: F64Array, away_z: F64Array) -> None:
        self.start, self.place, self.first = start, _Place(start.table, log_density, theta), start.first_moves(away_z[:, None])
        self.sums: F64Array = start._sums(self.place, self.first)

    def gradients(self, wanted: F64Array) -> F64Array:
        """For each row of ``wanted`` the gradient in z of these factors times the four ``sums``."""
        table, start, (rows, count) = self.start.table, self.start, (wanted.shape[0], self.first.shape[0])
        given, pulled, at_start = np.empty((count, 2 * rows)), np.empty((count, rows)), np.empty((count, rows))
        launch(
            _pulls_of_moves, table.parts, table.centre, table.precision, start.mean, start.variance, self.place.records, self.first, np.ascontiguousarray(wanted),
            given, pulled, at_start,
        )
        weights, slopes = self.place.pulled_back(given, pulled)
        start_weights, start_slopes = start.place.pulled_back(at_start, at_start * start.place.records[:, 2:3])
        densities = table.classes * self.place.by_mean.shape[1]
        found = np.zeros((rows, densities + table.columns))
        found[:, densities:] = slopes + start_slopes
        for place, parts in ((self.place, ((weights[:, :rows], self.place.by_mean), (weights[:, rows:], self.place.by_form))), (start.place, ((start_weights, start.place.by_mean),))):
            for own, span in place.classes():
                if own.stop > own.start:
                    for weight, moves in parts:
                        found[:, span] += cross(weight[own], moves[own])
        return found
