"""The products with genotypes held by what people share (``shared_codes``).

A product adds the people of a row, then the rows of a part, and multiplies only the parts' small tables. Then come the lists, whose
entries say how far a person's code lies from the record's rule. A record held as its codes is multiplied by them. All codes are counted
from the record's commonest one: a rare record's genotypes would else be small differences of large numbers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Any, NamedTuple

import numba
import numpy as np
from numpy.typing import NDArray

from sv_pgs.compiled import compiled
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.host_kernels import launch, workers_for
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.shared_codes import GROUP, PART, PARTS, PEOPLE, Shared, SharedCodes, stretch

_WIDTHS = (64, 16, 4, 1)
_L64, _L16, _L4, _L1 = ((0,) * width for width in _WIDTHS)
"""The numbers of columns the kernels are compiled for. A tuple of that length tells them, so that every inner loop has a fixed length."""
_FAST = {"contract"}
"""No sum may change its order: a column has the same bits alone and beside others, whatever the number of lanes."""
_STRETCH = 8
"""The blocks of people whose sums one task of ``_back`` makes, whatever the number of threads: a few groups of records alone would keep few of them at work."""


class Part(NamedTuple):
    """The groups that some records of the form lie in. Record j of ``groups[g]`` is variant ``mine[g, j]`` of the products, or none of them (-1). The
    group has the runs ``runs[start[g] : start[g + 1]]``, those with a variant in them; ``slot[r]`` are the variants of run ``runs[r]``, and ``ahead[r]``
    counts the parts' rows of the runs before it."""

    groups: NDArray[np.int64]
    mine: NDArray[np.int64]
    start: NDArray[np.int64]
    runs: NDArray[np.int64]
    slot: NDArray[np.int64]
    ahead: NDArray[np.int64]


def _part(form: Shared, place: NDArray[np.int64]) -> Part:
    groups, at = np.unique(place // GROUP, return_inverse=True)
    mine = np.full((groups.size, GROUP), -1)
    mine[at, place % GROUP] = np.arange(place.size)
    counts = form.runs[groups + 1] - form.runs[groups]
    runs, of = np.repeat(form.runs[groups] - np.cumsum(counts) + counts, counts) + np.arange(counts.sum()), np.repeat(np.arange(groups.size), counts)
    slot = np.where(form.slot[runs] < 0, -1, mine[of[:, None], form.slot[runs] % GROUP])
    used = slot.max(axis=1, initial=-1) >= 0
    runs, of, slot = runs[used], of[used], slot[used]
    return Part(groups, mine, np.searchsorted(of, np.arange(groups.size + 1)), runs, slot, np.cumsum([0, *(form.few[runs + 1] - form.few[runs])]))


@compiled(nogil=True)
def _whole(code):
    """The whole genotype nearest to a signed code."""
    return -CODES_PER_DOSAGE if 2 * code < -CODES_PER_DOSAGE else CODES_PER_DOSAGE if 2 * code > CODES_PER_DOSAGE else 0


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
def _add_codes(row, base, squared, tile, total, lanes):
    """total += the codes of a block's people, counted from the base, or their squares, times their rows of the tile."""
    for i in range(row.shape[0]):
        code = np.float64(row[i]) - base
        value = code * code if squared else code
        for k in range(len(lanes)):
            total[k] += value * tile[i, k]


@compiled(nogil=True, fastmath=_FAST)
def _take_codes(row, base, squared, value, tile, lanes):
    """Each person's row of the tile += their code, counted from the base, or its square, times ``value``."""
    for i in range(row.shape[0]):
        code = np.float64(row[i]) - base
        by = code * code if squared else code
        for k in range(len(lanes)):
            tile[i, k] += by * value[k]


@compiled(nogil=True, fastmath=_FAST)
def _scale(target, value, source, lanes):
    for k in range(len(lanes)):
        target[k] += value * source[k]


@compiled(nogil=True)
def _back_group(form, part, g, stretch_of, squared, left, column, scratch, lanes):
    """What the people of one stretch add to group ``g`` of the part, for the columns of ``left`` from ``column`` on: in ``scratch`` first each record's
    ``total`` from the lists, then the ``sums`` of the people at each row of the runs' parts."""
    n, width, people, group, mine = left.shape[0], len(lanes), form.people, part.groups[g], part.mine[g]
    low, before, total, sums = group * GROUP, part.ahead[part.start[g]], scratch[:GROUP], scratch[GROUP:]
    held, tile = np.empty((people, width)), np.zeros((people, width))
    scratch[:] = 0.0
    for b in range(stretch_of * _STRETCH, min((stretch_of + 1) * _STRETCH, form.counts.shape[1])):
        start, stop = b * people, min(n, (b + 1) * people)
        for i in range(stop - start):
            for k in range(min(width, left.shape[1] - column)):
                tile[i, k] = left[start + i, column + k]
        for r in range(part.start[g], part.start[g + 1]):
            u = part.runs[r]
            here = form.rows[form.spot[u, b] : form.spot[u, b + 1]]
            held[: here.shape[0]] = 0.0
            _add(held, form.near[u, start:stop], tile, lanes)
            _to_parts(held, form.split[form.first[u] :], here, sums[part.ahead[r] - before :], lanes)
        e = form.begin[group, b]
        for j in range(GROUP):
            end = e + np.int64(form.counts[group, b, j])
            if mine[j] >= 0 and form.line[low + j] >= 0:
                _add_codes(form.plain[form.line[low + j], start:stop], form.base[low + j], squared, tile, total[j], lanes)
            elif mine[j] >= 0:
                _add_list(form.person[e:end], form.code[e:end], form.in_run[low + j], form.base[low + j], squared, tile, total[j], lanes)
            e = end


@compiled(nogil=True)
def _back_out(form, part, g, squared, whole, shift, factor, column, scratch, out, lanes):
    """out[variant] = its factor times (its codes, or their squares, counted from its base and moved by its shift) times the columns from ``column``
    on, for the variants in group ``g`` of the part: the stretches' ``scratch`` [stretch, row, lane] added in their order. ``whole``: the sums of the columns."""
    width, mine = len(lanes), part.mine[g]
    low, before, total, sums = part.groups[g] * GROUP, part.ahead[part.start[g]], scratch[0, :GROUP], scratch[0, GROUP:]
    for s in range(1, scratch.shape[0]):
        for row in range(scratch.shape[1]):
            _scale(scratch[0, row], 1.0, scratch[s, row], lanes)
    for r in range(part.start[g], part.start[g + 1]):
        u = part.runs[r]
        for q in range(PARTS):
            for t in range(form.edges[u, q], form.edges[u, q + 1]):
                for j in range(PART):
                    if part.slot[r, q * PART + j] >= 0:
                        record = form.slot[u, q * PART + j]
                        value = np.float64(form.table[form.few[u] + t, j]) - form.base[record]
                        _scale(total[record - low], value * value if squared else value, sums[part.ahead[r] - before + t], lanes)
    for j in range(GROUP):
        if mine[j] >= 0:
            for k in range(min(width, out.shape[1] - column)):
                out[mine[j], column + k] = (total[j, k] + shift[mine[j]] * whole[column + k]) * factor[mine[j]]


@compiled(nogil=True)
def _rows(part, first, g):
    """The rows of scratch that a stretch of people takes for the groups from ``first`` to before ``g``, and for ``g`` itself."""
    begin, own = part.ahead[part.start[first]], part.ahead[part.start[g]]
    return own - begin + (g - first) * GROUP, part.ahead[part.start[g + 1]] - own + GROUP


@compiled(nogil=True)
def _run_values(form, part, r, squared, right, factor, column, values, lanes):
    """values[row of a part] = that row's codes, counted from their bases, or their squares, times the variants' factors and the columns of ``right`` from
    ``column`` on, for run ``r`` of the part."""
    u, held = part.runs[r], np.zeros(len(lanes))
    for q in range(PARTS):
        for t in range(form.edges[u, q], form.edges[u, q + 1]):
            row = values[part.ahead[r] + t]
            row[:] = 0.0
            for j in range(PART):
                variant = part.slot[r, q * PART + j]
                if variant >= 0:
                    value = np.float64(form.table[form.few[u] + t, j]) - form.base[form.slot[u, q * PART + j]]
                    for k in range(min(held.shape[0], right.shape[1] - column)):
                        held[k] = right[variant, column + k] * factor[variant]
                    _scale(row, value * value if squared else value, held, lanes)


@compiled(nogil=True)
def _forward_block(form, part, b, squared, right, whole, factor, column, values, image, lanes):
    """image += the variants' codes, or their squares, counted from their base, times their factors and the columns of ``right`` from
    ``column`` on, plus ``whole``, for the block ``b`` of people."""
    width, people = len(lanes), form.people
    start, stop, columns = b * people, min(image.shape[0], (b + 1) * people), min(width, image.shape[1] - column)
    tile, held, value = np.zeros((people, width)), np.empty((people, width)), np.zeros(width)
    for g in range(part.groups.shape[0]):
        for r in range(part.start[g], part.start[g + 1]):
            u = part.runs[r]
            _from_parts(values[part.ahead[r] :], form.split[form.first[u] :], form.rows[form.spot[u, b] : form.spot[u, b + 1]], held, lanes)
            _take(tile, form.near[u, start:stop], held, lanes)
        group, mine = part.groups[g], part.mine[g]
        e = form.begin[group, b]
        for j in range(GROUP):
            end = e + np.int64(form.counts[group, b, j])
            if mine[j] >= 0 and (end > e or form.line[group * GROUP + j] >= 0):
                for k in range(columns):
                    value[k] = right[mine[j], column + k] * factor[mine[j]]
                if form.line[group * GROUP + j] >= 0:
                    _take_codes(form.plain[form.line[group * GROUP + j], start:stop], form.base[group * GROUP + j], squared, value, tile, lanes)
                _take_list(form.person[e:end], form.code[e:end], form.in_run[group * GROUP + j], form.base[group * GROUP + j], squared, value, tile, lanes)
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
def _sum_columns(values, parts, sums):
    for task in numba.prange(parts.shape[0]):
        parts[task] = 0.0
        for i in range(np.int64(task) * PEOPLE, min((np.int64(task) + 1) * PEOPLE, values.shape[0])):
            for k in range(values.shape[1]):
                parts[task, k] += values[i, k]
    sums[:] = 0.0
    for task in range(parts.shape[0]):
        for k in range(values.shape[1]):
            sums[k] += parts[task, k]


def column_sums(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """The sums of the columns of ``values`` [people, K], added up by blocks of people and so the same on any number of threads."""
    sums = np.empty(values.shape[1])
    launch(_sum_columns, values, np.empty((-(-values.shape[0] // PEOPLE), values.shape[1])), sums)
    return sums


@compiled(parallel=True, nogil=True)
def _back(form, part, first, last, squared, left, whole, shift, factor, wide, at, scratch, out):
    """The groups ``first`` to ``last`` and all tiles of columns: first the sums of every stretch of people, then what they come to. ``wide``: each tile's
    first column and lanes. The scratch of a tile, a group and a stretch begins at ``at[tile] + lanes (stretches ahead + stretch) rows``."""
    tiles, stretches = wide.shape[0], -(-form.counts.shape[1] // _STRETCH)
    for task in numba.prange((last - first) * tiles * stretches):
        s, c, g = np.int64(task) % stretches, np.int64(task) // stretches % tiles, first + np.int64(task) // (stretches * tiles)
        ahead, rows = _rows(part, first, g)
        column, width = wide[c, 0], wide[c, 1]
        held = scratch[at[c] + width * (stretches * ahead + s * rows) :][: width * rows]
        if width == len(_L64):
            _back_group(form, part, g, s, squared, left, column, held.reshape((-1, len(_L64))), _L64)
        elif width == len(_L16):
            _back_group(form, part, g, s, squared, left, column, held.reshape((-1, len(_L16))), _L16)
        elif width == len(_L4):
            _back_group(form, part, g, s, squared, left, column, held.reshape((-1, len(_L4))), _L4)
        else:
            _back_group(form, part, g, s, squared, left, column, held.reshape((-1, 1)), _L1)
    for task in numba.prange((last - first) * tiles):
        c, g = np.int64(task) % tiles, first + np.int64(task) // tiles
        ahead, rows = _rows(part, first, g)
        column, width = wide[c, 0], wide[c, 1]
        held = scratch[at[c] + width * stretches * ahead :][: width * stretches * rows]
        if width == len(_L64):
            _back_out(form, part, g, squared, whole, shift, factor, column, held.reshape((stretches, -1, len(_L64))), out, _L64)
        elif width == len(_L16):
            _back_out(form, part, g, squared, whole, shift, factor, column, held.reshape((stretches, -1, len(_L16))), out, _L16)
        elif width == len(_L4):
            _back_out(form, part, g, squared, whole, shift, factor, column, held.reshape((stretches, -1, len(_L4))), out, _L4)
        else:
            _back_out(form, part, g, squared, whole, shift, factor, column, held.reshape((stretches, -1, 1)), out, _L1)


@compiled(parallel=True, nogil=True)
def _values(form, part, squared, right, factor, wide, at, values):
    """The parts' rows times the factors and ``right`` for all runs and tiles, each tile's from ``at`` on."""
    for task in numba.prange(part.runs.shape[0] * wide.shape[0]):
        r, c = np.int64(task) // wide.shape[0], np.int64(task) % wide.shape[0]
        column, width, held = wide[c, 0], wide[c, 1], values[at[c] : at[c + 1]]
        if width == len(_L64):
            _run_values(form, part, r, squared, right, factor, column, held.reshape((-1, len(_L64))), _L64)
        elif width == len(_L16):
            _run_values(form, part, r, squared, right, factor, column, held.reshape((-1, len(_L16))), _L16)
        elif width == len(_L4):
            _run_values(form, part, r, squared, right, factor, column, held.reshape((-1, len(_L4))), _L4)
        else:
            _run_values(form, part, r, squared, right, factor, column, held.reshape((-1, 1)), _L1)


@compiled(parallel=True, nogil=True)
def _forward(form, part, squared, right, whole, factor, wide, at, values, image):
    for task in numba.prange(form.counts.shape[1] * wide.shape[0]):
        b, c = np.int64(task) // wide.shape[0], np.int64(task) % wide.shape[0]
        column, width, held = wide[c, 0], wide[c, 1], values[at[c] : at[c + 1]]
        if width == len(_L64):
            _forward_block(form, part, b, squared, right, whole, factor, column, held.reshape((-1, len(_L64))), image, _L64)
        elif width == len(_L16):
            _forward_block(form, part, b, squared, right, whole, factor, column, held.reshape((-1, len(_L16))), image, _L16)
        elif width == len(_L4):
            _forward_block(form, part, b, squared, right, whole, factor, column, held.reshape((-1, len(_L4))), image, _L4)
        else:
            _forward_block(form, part, b, squared, right, whole, factor, column, held.reshape((-1, 1)), image, _L1)


@compiled(parallel=True, nogil=True)
def _standardize(form, place, means, scales, out):
    """out[r] = the standardized genotypes of record place[r]."""
    for r in numba.prange(place.shape[0]):
        row = stretch(form, place[r], 0, out.shape[1], np.empty(out.shape[1], np.int8))
        for i in range(out.shape[1]):
            out[r, i] = (np.float64(row[i]) - means[r]) / scales[r]


@contextmanager
def _scratch(count: int) -> Iterator[NDArray[np.float64]]:
    """Room for ``count`` numbers, asked of the ledger where there is one."""
    broker = current_broker()
    with nullcontext() if broker is None else broker.reserve(HOST, np.dtype(np.float64).itemsize * count, "the sums over people who share genotypes"):
        yield np.empty(count)


class SharedRows:
    """The products of the records ``place`` of ``codes`` with their standardized genotypes x = (s - mean) / scale, for the signed codes s [p, n]: a
    block's products on the host. All sums are fp64, in an order that depends neither on the threads nor on the columns beside one."""

    def __init__(self, codes: SharedCodes, place: NDArray[np.int64], means: NDArray[np.float64], scales: NDArray[np.float64]) -> None:
        # the kernels check no bounds
        if place.shape != means.shape or np.any((place < 0) | (place >= codes.records)) or np.unique(place).size != place.size:
            raise ValueError(f"{means.shape[0]} variants need a record each of the {codes.records}, all different")
        self.packed, self.place, self.means, self.scales = codes, place, means, scales
        self.samples, self.size = codes.people, place.size * codes.people
        self._form = codes.arrays
        self._part = _part(self._form, place)
        self._shift = self._form.base[place] - means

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
    def _turns(tiles: NDArray[np.int64], rows: int, room: int) -> tuple[list[NDArray[np.int64]], int]:
        """The tiles in turns, each with as many lanes as keep ``rows`` rows of scratch within ``room`` numbers, but a whole tile's at the least; and the
        numbers that ``rows`` rows take in the widest turn, or ``room`` if that is more. A column's bits don't depend on the turns."""
        ends, turns, first = np.cumsum(tiles[:, 1]), [], 0
        lanes = max(room // max(rows, 1), _WIDTHS[0])
        while first < tiles.shape[0]:
            last = int(np.searchsorted(ends, ends[first] - tiles[first, 1] + lanes, side="right"))
            turns.append(tiles[first:last])
            first = last
        return turns, max(room, rows * max((int(turn[:, 1].sum()) for turn in turns), default=0))

    @staticmethod
    def _whole(values: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
        """The sum of the rows of ``values``, each times its weight."""
        whole = np.zeros(values.shape[1])
        launch(_sums, values, weights, np.zeros((-(-values.shape[0] // GROUP), values.shape[1])), whole)
        return whole

    def _counted(
        self, left: NDArray[np.float64], squared: bool, shift: NDArray[np.float64], factor: NDArray[np.float64], whole: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """(c + shift) * factor, for the codes c counted from each variant's base, or their squares: the products with ``left`` [p, K]. As many columns and
        groups of records go at a time as keep the scratch within the size of ``left``, or what one group and a wide tile take where that is more."""
        out, tiles, part = np.empty((self.means.shape[0], left.shape[1])), self._tiles(left.shape[1]), self._part
        groups, stretches = part.groups.size, -(-self._form.counts.shape[1] // _STRETCH)
        ahead = stretches * (part.ahead[part.start] + GROUP * np.arange(groups + 1))  # rows of scratch
        turns, room = self._turns(tiles, int(np.diff(ahead).max(initial=0)), left.size)
        with workers_for(self.size * left.shape[1]), _scratch(min(room, int(ahead[-1] * tiles[:, 1].sum()))) as scratch:
            whole = column_sums(left) if whole is None else whole
            for turn in turns:
                lanes, first = np.cumsum(turn[:, 1]), 0
                while first < groups:
                    last = int(np.searchsorted(ahead, ahead[first] + room // lanes[-1], side="right")) - 1
                    at = (ahead[last] - ahead[first]) * (lanes - turn[:, 1])
                    launch(_back, self._form, part, first, last, squared, left, whole, shift, factor, turn, at, scratch, out)
                    first = last
        return out

    def _spread(self, right: NDArray[np.float64], squared: bool, shift: NDArray[np.float64], factor: NDArray[np.float64], image: NDArray[np.float64]) -> None:
        """image += ((c + shift) * factor) right, for the codes c counted from each variant's base, or their squares. As many columns go at a time as keep the
        values of the runs' rows within the size of ``image``, or a wide tile where they are more."""
        tiles, rows = self._tiles(right.shape[1]), int(self._part.ahead[-1])
        turns, room = self._turns(tiles, rows, image.size)
        with workers_for(self.size * right.shape[1]), _scratch(min(room, rows * int(tiles[:, 1].sum()))) as values:
            whole = self._whole(right, shift * factor)
            for turn in turns:
                at = np.cumsum([0, *(rows * turn[:, 1])])
                launch(_values, self._form, self._part, squared, right, factor, turn, at, values)
                launch(_forward, self._form, self._part, squared, right, whole, factor, turn, at, values, image)

    def back(self, left: Any, whole: NDArray[np.float64] | None = None) -> NDArray[np.float64]:
        """X' left [p, K] for left [n, K], and ``whole`` its columns' sums where the caller has them."""
        return self._counted(self._operand(left, self.samples), False, self._shift, 1.0 / self.scales, whole)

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

    def _index(self, variants: Any) -> NDArray[np.int64]:
        index = np.asarray(variants, dtype=np.int64)
        if index.size and not 0 <= index.min() <= index.max() < self.means.shape[0]:
            raise IndexError(f"variants must lie in [0, {self.means.shape[0]})")
        return index

    def codes(self, variants: Any) -> NDArray[np.int8]:
        """The codes [len(variants), n], as they were."""
        return self.packed.signed(self.place[self._index(variants)])

    def columns(self, variants: Any) -> NDArray[np.float64]:
        """The standardized columns X[:, variants], dense [n, len(variants)] and F-ordered."""
        index = self._index(variants)
        out = np.empty((index.size, self.samples))
        with workers_for(out.size):
            launch(_standardize, self._form, self.place[index], self.means[index], self.scales[index], out)
        return out.T
