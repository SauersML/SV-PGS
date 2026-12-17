"""The products with genotypes held by what people share (``shared_codes``).

A product adds the people of a row, then the rows of a part, and multiplies only the parts' small tables. Then come the lists, whose
entries say how far a person's code lies from the record's rule."""

from __future__ import annotations

from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from sv_pgs.compiled import compiled
from sv_pgs.host_kernels import _standardize, launch, workers_for
from sv_pgs.shared_codes import GROUP, PART, PARTS, SharedCodes

_WIDTHS = (64, 16, 4, 1)
_L64, _L16, _L4, _L1 = ((0,) * width for width in _WIDTHS)
"""The numbers of columns the kernels are compiled for. A tuple of that length tells them, so that every inner loop has a fixed length."""
_FAST = {"contract"}
"""No sum may change its order: a column has the same bits alone and beside others, whatever the number of lanes."""


@compiled(nogil=True)
def _whole(code):
    return -127 if code <= -64 else 127 if code >= 64 else 0


@compiled(nogil=True)
def _away(code, in_run, base, squared):
    """What a list entry adds to its variant's rule, both counted from the base; ``squared``: to the rule's square."""
    rule = _whole(code) if in_run else base
    return (code - base) ** 2 - (rule - base) ** 2 if squared else code - rule


@compiled(nogil=True, fastmath=_FAST)
def _add(target, place, source, lanes):
    """target[place[i]] += source[i]."""
    for i in range(place.shape[0]):
        row = np.int64(place[i])
        for k in range(len(lanes)):
            target[row, k] += source[i, k]


@compiled(nogil=True, fastmath=_FAST)
def _take(target, place, source, lanes):
    """target[i] += source[place[i]]."""
    for i in range(place.shape[0]):
        row = np.int64(place[i])
        for k in range(len(lanes)):
            target[i, k] += source[row, k]


@compiled(nogil=True, fastmath=_FAST)
def _to_parts(held, split, rows, sums, lanes):
    """The sum of every row of a run goes to its four parts."""
    for t in range(rows.shape[0]):
        four = split[np.int64(rows[t])]
        for q in range(PARTS):
            part = np.int64(four[q])
            for k in range(len(lanes)):
                sums[part, k] += held[t, k]


@compiled(nogil=True, fastmath=_FAST)
def _from_parts(values, split, rows, held, lanes):
    """The value of every row of a run is the sum of its four parts'."""
    for t in range(rows.shape[0]):
        four = split[np.int64(rows[t])]
        a, b, c, d = np.int64(four[0]), np.int64(four[1]), np.int64(four[2]), np.int64(four[3])
        for k in range(len(lanes)):
            held[t, k] = values[a, k] + values[b, k] + values[c, k] + values[d, k]


@compiled(nogil=True, fastmath=_FAST)
def _add_list(person, code, in_run, base, squared, tile, total, lanes):
    for e in range(person.shape[0]):
        i, away = np.int64(person[e]), np.float64(_away(np.int64(code[e]), in_run, base, squared))
        for k in range(len(lanes)):
            total[k] += away * tile[i, k]


@compiled(nogil=True, fastmath=_FAST)
def _take_list(person, code, in_run, base, squared, value, tile, lanes):
    for e in range(person.shape[0]):
        i, away = np.int64(person[e]), np.float64(_away(np.int64(code[e]), in_run, base, squared))
        for k in range(len(lanes)):
            tile[i, k] += away * value[k]


@compiled(nogil=True, fastmath=_FAST)
def _scale(target, value, source, lanes):
    for k in range(len(lanes)):
        target[k] += value * source[k]


@compiled(nogil=True)
def _back_group(form, g, squared, left, whole, shift, factor, column, out, lanes):
    """out[variant] = its factor times (its codes, or their squares, counted from its base and moved by its shift) times the columns of
    ``left`` from ``column`` on, for the group ``g``. ``whole``: the sums of the columns."""
    near, first, split, spot, rows, few, runs = form.near, form.first, form.split, form.spot, form.rows, form.few, form.runs
    table, edges, slot, person, code, counts = form.table, form.edges, form.slot, form.person, form.code, form.counts[g]
    begin, in_run, base, people = form.begin, form.in_run, form.base, form.people
    n, width, low, before = left.shape[0], len(lanes), g * GROUP, few[runs[g]]
    total = np.zeros((min(GROUP, base.shape[0] - low), width))
    sums, held, tile = np.zeros((few[runs[g + 1]] - before, width)), np.empty((people, width)), np.zeros((people, width))
    for b in range(counts.shape[0]):
        start, stop = b * people, min(n, (b + 1) * people)
        for i in range(stop - start):
            for k in range(min(width, left.shape[1] - column)):
                tile[i, k] = left[start + i, column + k]
        for u in range(runs[g], runs[g + 1]):
            here = rows[(spot[u, b]) : spot[u, b + 1]]
            held[: here.shape[0]] = 0.0
            _add(held, near[u, start:stop], tile, lanes)
            _to_parts(held, split[first[u] :], here, sums[few[u] - before :], lanes)
        e = begin[g, b]
        for v in range(total.shape[0]):
            end = e + np.int64(counts[b, v])
            _add_list(person[e:end], code[e:end], in_run[low + v], base[low + v], squared, tile, total[v], lanes)
            e = end
    for u in range(runs[g], runs[g + 1]):
        for q in range(PARTS):
            for t in range(edges[u, q], edges[u, q + 1]):
                for j in range(PART):
                    variant, value = slot[u, q * PART + j], np.float64(table[few[u] + t, j])
                    if variant >= 0:
                        _scale(total[variant - low], value * value if squared else value, sums[few[u] - before + t], lanes)
    for v in range(total.shape[0]):
        for k in range(min(width, out.shape[1] - column)):
            out[low + v, column + k] = (total[v, k] + shift[low + v] * whole[column + k]) * factor[low + v]


@compiled(nogil=True)
def _run_values(form, u, squared, right, factor, column, values, lanes):
    """values[row of a part] = that row, or its square, times the variants' factors and the columns of ``right`` from ``column`` on, for the run ``u``."""
    few, table, edges, slot = form.few, form.table, form.edges, form.slot
    held = np.zeros(len(lanes))
    for q in range(PARTS):
        for t in range(edges[u, q], edges[u, q + 1]):
            row = values[few[u] + t]
            row[:] = 0.0
            for j in range(PART):
                variant, value = slot[u, q * PART + j], np.float64(table[few[u] + t, j])
                if variant >= 0:
                    for k in range(min(held.shape[0], right.shape[1] - column)):
                        held[k] = right[variant, column + k] * factor[variant]
                    _scale(row, value * value if squared else value, held, lanes)


@compiled(nogil=True)
def _forward_block(form, b, squared, right, whole, factor, column, values, image, lanes):
    """image += all variants' codes, or their squares, counted from their base, times their factors and the columns of ``right`` from
    ``column`` on, plus ``whole``, for the block ``b`` of people."""
    near, first, split, spot, rows, few, runs = form.near, form.first, form.split, form.spot, form.rows, form.few, form.runs
    person, code, counts, begin, in_run, base, people = form.person, form.code, form.counts, form.begin, form.in_run, form.base, form.people
    width, start, stop = len(lanes), b * people, min(image.shape[0], (b + 1) * people)
    columns = min(width, image.shape[1] - column)
    tile, held, value = np.zeros((people, width)), np.empty((people, width)), np.zeros(width)
    for g in range(begin.shape[0]):
        for u in range(runs[g], runs[g + 1]):
            _from_parts(values[few[u] :], split[first[u] :], rows[(spot[u, b]) : spot[u, b + 1]], held, lanes)
            _take(tile, near[u, start:stop], held, lanes)
        e = begin[g, b]
        for v in range(g * GROUP, min(base.shape[0], (g + 1) * GROUP)):
            end = e + np.int64(counts[g, b, v - g * GROUP])
            if end > e:
                for k in range(columns):
                    value[k] = right[v, column + k] * factor[v]
                _take_list(person[e:end], code[e:end], in_run[v], base[v], squared, value, tile, lanes)
            e = end
    for i in range(stop - start):
        for k in range(columns):
            image[start + i, column + k] += tile[i, k] + whole[column + k]


@compiled(parallel=True, nogil=True)
def _sums(values, weights, sums, whole):
    """whole = the weights times the rows of ``values``, added up by groups of rows, in ``sums``, and then over the groups."""
    for g in numba.prange(sums.shape[0]):
        for row in range(g * GROUP, min(values.shape[0], (g + 1) * GROUP)):
            for k in range(values.shape[1]):
                sums[g, k] += weights[row] * values[row, k]
    for g in range(sums.shape[0]):
        for k in range(sums.shape[1]):
            whole[k] += sums[g, k]


@compiled(parallel=True, nogil=True)
def _back(form, squared, left, whole, shift, factor, wide, out):
    """All groups and tiles of columns, from one start of the threads: those take far longer to come together than to add, where other
    programs use the processors too. ``wide``: the tiles' first columns for each of the numbers of lanes."""
    groups = form.begin.shape[0]
    for task in numba.prange(groups * wide.shape[0]):
        g, column, width = np.int64(task) // wide.shape[0], wide[np.int64(task) % wide.shape[0], 0], wide[np.int64(task) % wide.shape[0], 1]
        if width == 64:
            _back_group(form, g, squared, left, whole, shift, factor, column, out, _L64)
        elif width == 16:
            _back_group(form, g, squared, left, whole, shift, factor, column, out, _L16)
        elif width == 4:
            _back_group(form, g, squared, left, whole, shift, factor, column, out, _L4)
        else:
            _back_group(form, g, squared, left, whole, shift, factor, column, out, _L1)


@compiled(parallel=True, nogil=True)
def _values(form, squared, right, factor, wide, at, values):
    """The parts' rows times the factors and ``right`` for all runs and tiles, each tile's from ``at`` on."""
    for task in numba.prange(form.slot.shape[0] * wide.shape[0]):
        u, c = np.int64(task) // wide.shape[0], np.int64(task) % wide.shape[0]
        column, width, held = wide[c, 0], wide[c, 1], values[at[c] : at[c + 1]]
        if width == 64:
            _run_values(form, u, squared, right, factor, column, held.reshape((-1, 64)), _L64)
        elif width == 16:
            _run_values(form, u, squared, right, factor, column, held.reshape((-1, 16)), _L16)
        elif width == 4:
            _run_values(form, u, squared, right, factor, column, held.reshape((-1, 4)), _L4)
        else:
            _run_values(form, u, squared, right, factor, column, held.reshape((-1, 1)), _L1)


@compiled(parallel=True, nogil=True)
def _forward(form, squared, right, whole, factor, wide, at, values, image):
    for task in numba.prange(form.counts.shape[1] * wide.shape[0]):
        b, c = np.int64(task) // wide.shape[0], np.int64(task) % wide.shape[0]
        column, width, held = wide[c, 0], wide[c, 1], values[at[c] : at[c + 1]]
        if width == 64:
            _forward_block(form, b, squared, right, whole, factor, column, held.reshape((-1, 64)), image, _L64)
        elif width == 16:
            _forward_block(form, b, squared, right, whole, factor, column, held.reshape((-1, 16)), image, _L16)
        elif width == 4:
            _forward_block(form, b, squared, right, whole, factor, column, held.reshape((-1, 4)), image, _L4)
        else:
            _forward_block(form, b, squared, right, whole, factor, column, held.reshape((-1, 1)), image, _L1)


class SharedRows:
    """The products of the records ``place`` of ``codes`` with their standardized genotypes x = (s - mean) / scale, for the signed codes s [p, n]: the
    interface of ``HostCodes``. All sums are fp64, in an order that depends neither on the threads nor on the columns beside one."""

    def __init__(self, codes: SharedCodes, place: NDArray[np.int64], means: NDArray[np.float64], scales: NDArray[np.float64]) -> None:
        if not np.array_equal(place, np.arange(codes.records)) or place.shape != means.shape:
            raise ValueError(f"{means.shape[0]} variants need a record each of the {codes.records}, in their order")
        self.packed, self.place, self.means, self.scales = codes, place, means, scales
        self.samples, self.size = codes.people, place.size * codes.people
        self._form = codes.arrays
        self._shift = self._form.base - means

    @staticmethod
    def _operand(values: Any, rows: int) -> NDArray[np.float64]:
        """``values`` as float64 [rows, K]; the kernels do not check their bounds."""
        operand = np.ascontiguousarray(values, dtype=np.float64)
        if operand.ndim != 2 or operand.shape[0] != rows:
            raise ValueError(f"the operand must be [{rows}, K]")
        return operand

    @staticmethod
    def _tiles(columns: int) -> NDArray[np.int64]:
        """The first column and the lanes of each tile. A wide tile takes little longer than a narrow one, so it is taken where more than half its lanes have a column."""
        tiles, column = [], 0
        while column < columns:
            width = next(width for width in _WIDTHS if width == 1 or 2 * (columns - column) > width)
            tiles.append((column, width))
            column += width
        return np.reshape(tiles, (-1, 2)).astype(np.int64)

    @staticmethod
    def _whole(values: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
        """The sum of the rows of ``values``, each times its weight."""
        whole = np.zeros(values.shape[1])
        launch(_sums, values, weights, np.zeros((-(-values.shape[0] // GROUP), values.shape[1])), whole)
        return whole

    def _counted(self, left: NDArray[np.float64], squared: bool, shift: NDArray[np.float64], factor: NDArray[np.float64]) -> NDArray[np.float64]:
        """(c + shift) * factor, for the codes c counted from each variant's base, or their squares: the products with ``left`` [p, K]."""
        out = np.empty((self.means.shape[0], left.shape[1]))
        with workers_for(self.size * left.shape[1]):
            launch(_back, self._form, squared, left, self._whole(left, np.ones(left.shape[0])), shift, factor, self._tiles(left.shape[1]), out)
        return out

    def _spread(self, right: NDArray[np.float64], squared: bool, shift: NDArray[np.float64], factor: NDArray[np.float64], image: NDArray[np.float64]) -> None:
        """image += ((c + shift) * factor) right, for the codes c counted from each variant's base, or their squares."""
        tiles = self._tiles(right.shape[1])
        at = np.cumsum([0, *(self._form.few[-1] * tiles[:, 1])])
        values = np.empty(at[-1])
        with workers_for(self.size * right.shape[1]):
            whole = self._whole(right, shift * factor)
            launch(_values, self._form, squared, right, factor, tiles, at, values)
            launch(_forward, self._form, squared, right, whole, factor, tiles, at, values, image)

    def back(self, left: Any) -> NDArray[np.float64]:
        """X' left [p, K] for left [n, K]."""
        return self._counted(self._operand(left, self.samples), False, self._shift, 1.0 / self.scales)

    def back_squared(self, weights: Any) -> NDArray[np.float64]:
        """(X * X)' weights [p, K] for weights [n, K]; (c + shift)^2 = c^2 + 2 shift (c + shift / 2)."""
        operand, factor = self._operand(weights, self.samples), 1.0 / np.square(self.scales)
        return self._counted(operand, True, 0.0 * factor, factor) + self._counted(operand, False, self._shift / 2.0, 2.0 * self._shift * factor)

    def accumulate(self, right: Any, image: NDArray[np.float64]) -> None:
        """image [n, K] += X right for right [p, K]."""
        operand = self._operand(right, self.means.shape[0])
        if image.shape != (self.samples, operand.shape[1]):
            raise ValueError(f"image must be [{self.samples}, {operand.shape[1]}]")
        self._spread(operand, False, self._shift, 1.0 / self.scales, image)

    def row_squares(self, weights: Any) -> NDArray[np.float64]:
        """(X * X) weights [n] for weights [p]."""
        operand, factor, image = self._operand(np.reshape(weights, (-1, 1)), self.means.shape[0]), 1.0 / np.square(self.scales), np.zeros((self.samples, 1))
        self._spread(operand, True, 0.0 * factor, factor, image)
        self._spread(operand, False, self._shift / 2.0, 2.0 * self._shift * factor, image)
        return image[:, 0]

    def codes(self, variants: Any) -> NDArray[np.int8]:
        """The codes [len(variants), n], as they were."""
        index = np.asarray(variants, dtype=np.int64)
        if index.size and not 0 <= index.min() <= index.max() < self.means.shape[0]:
            raise IndexError(f"variants must lie in [0, {self.means.shape[0]})")
        return self.packed.signed(self.place[index])

    def columns(self, variants: Any) -> NDArray[np.float64]:
        """The standardized columns X[:, variants], dense [n, len(variants)] and F-ordered."""
        index = np.asarray(variants, dtype=np.int64)
        out = np.empty((index.size, self.samples))
        with workers_for(out.size):
            launch(_standardize, self.codes(index), np.arange(index.size), self.means[index], self.scales[index], out)
        return out.T
