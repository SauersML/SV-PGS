"""Genotypes held by what people share: rows of whole genotypes over short runs of variants, and lists of whatever differs from them.

Neighbouring variants have few different rows of genotypes, however many people there are: a person's row over 32 of them is a pair of
haplotypes that many others carry too. So a table of the different rows and each person's place in it hold a run. A dosage between
whole genotypes, and a carrier of a variant that hardly anybody carries, is one entry in a list.

Every variant has a rule that says what a person has unless a list says otherwise: the nearest whole genotype for a variant in a run,
its commonest code for any other. A variant belongs to a run where that shortens the lists by more than its part of the run costs.
Called and imputed genotypes are held in the same way, and every code is kept as it is.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from sv_pgs.compiled import compiled
from sv_pgs.host_kernels import _standardize, launch, workers_for

RUN = 32
"""The variants of a run. A person's place in its table is 2 bytes, a list entry 3."""
_PART = 8
"""The variants of a part of a run. A row of a run is held as the places of its four parts among the different rows of each part, so a
product adds the people of a row, then the rows of a part, and multiplies only the parts' small tables."""
_GROUP = 512
"""The variants a task of X' left takes, and whose lists stand together: by people first, then by variant."""
_PEOPLE = 1024
"""The most people a pass takes at a time: their part of 64 float64 columns fills half a core's second-level cache."""
_FEWEST = 128
_BLOCKS = 64
"""Fewer people are taken in smaller blocks, down to ``_FEWEST``, for about this many tasks of X right."""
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


@compiled(parallel=True, nogil=True)
def _tally(codes, place, samples, base, others, between):
    """Each variant's commonest code, and how many people have another one and none of the whole genotypes."""
    for task in numba.prange(place.shape[0]):
        row, many = codes[place[task]], np.zeros(256, np.int64)
        for i in range(samples):
            many[np.int64(row[i]) + 128] += 1
        commonest = np.argmax(many)
        base[task], others[task] = commonest - 128, samples - many[commonest]
        between[task] = samples - many[1] - many[128] - many[255]


@compiled(nogil=True)
def _genotypes(row, who):
    """Each person's place among the whole genotypes of a variant, numbered as they appear, and how many there are."""
    place, found = np.full(3, -1), 0
    for i in range(who.shape[0]):
        kind = _whole(np.int64(row[i])) // 127 + 1
        if place[kind] < 0:
            place[kind] = found
            found += 1
        who[i] = place[kind]
    return found


@compiled(nogil=True)
def _pairs(left, right, across, who, most):
    """Each person's place among the at most ``most`` different pairs of places, numbered as they appear, and how many there are."""
    bits = 4
    while (1 << bits) < 2 * most:
        bits += 1
    keys, places = np.full(1 << bits, -1, np.int64), np.empty(1 << bits, np.int64)
    found, last, shift = 0, (1 << bits) - 1, np.uint64(64 - bits)
    for i in range(who.shape[0]):
        key = np.int64(left[i]) * across + np.int64(right[i])
        at = np.int64((np.uint64(key) * np.uint64(0x9E3779B97F4A7C15)) >> shift)
        while keys[at] != key and keys[at] >= 0:
            at = (at + 1) & last
        if keys[at] < 0:
            keys[at], places[at] = key, found
            found += 1
        who[i] = places[at]
    return found


@compiled(nogil=True)
def _by_block(who, count, near, rows, ends, people):
    """The rows that occur in each block of people, in ``rows`` up to its end, and each person's place among them."""
    place, found = np.empty(count, np.int64), 0
    for b in range(ends.shape[0]):
        first = found
        place[:] = -1
        for i in range(b * people, min(who.shape[0], (b + 1) * people)):
            row = np.int64(who[i])
            if place[row] < 0:
                place[row] = found - first
                rows[found] = who[i]
                found += 1
            near[i] = place[row]
        ends[b] = found


@compiled(nogil=True)
def _list(codes, place, samples, in_run, base, person, code, counts, ends, people):
    """Whoever differs from the rule of a group's variants, by block of people and then by variant, and how many they are."""
    found = 0
    for b in range(ends.shape[0]):
        for v in range(place.shape[0]):
            row, before = codes[place[v]], found
            for i in range(b * people, min(samples, (b + 1) * people)):
                value = np.int64(row[i])
                if value != (_whole(value) if in_run[v] else base[v]):
                    person[found], code[found] = i - b * people, value
                    found += 1
            counts[b, v] = found - before
        ends[b] = found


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
        for q in range(RUN // _PART):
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
    near, first, split, spot, rows, few, table, edges, slot, runs, person, code, counts, begin, in_run, base, people = form
    n, width, low, before = left.shape[0], len(lanes), g * _GROUP, few[runs[g]]
    total = np.zeros((min(_GROUP, counts.shape[1] - low), width))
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
            end = e + np.int64(counts[b, low + v])
            _add_list(person[e:end], code[e:end], in_run[low + v], base[low + v], squared, tile, total[v], lanes)
            e = end
    for u in range(runs[g], runs[g + 1]):
        for q in range(RUN // _PART):
            for t in range(edges[u, q], edges[u, q + 1]):
                for j in range(_PART):
                    variant, value = slot[u, q * _PART + j], np.float64(table[few[u] + t, j])
                    if variant >= 0:
                        _scale(total[variant - low], value * value if squared else value, sums[few[u] - before + t], lanes)
    for v in range(total.shape[0]):
        for k in range(min(width, out.shape[1] - column)):
            out[low + v, column + k] = (total[v, k] + shift[low + v] * whole[column + k]) * factor[low + v]


@compiled(nogil=True)
def _run_values(form, u, squared, right, factor, column, values, lanes):
    """values[row of a part] = that row, or its square, times the variants' factors and the columns of ``right`` from ``column`` on, for the run ``u``."""
    few, table, edges, slot = form[5], form[6], form[7], form[8]
    held = np.zeros(len(lanes))
    for q in range(RUN // _PART):
        for t in range(edges[u, q], edges[u, q + 1]):
            row = values[few[u] + t]
            row[:] = 0.0
            for j in range(_PART):
                variant, value = slot[u, q * _PART + j], np.float64(table[few[u] + t, j])
                if variant >= 0:
                    for k in range(min(held.shape[0], right.shape[1] - column)):
                        held[k] = right[variant, column + k] * factor[variant]
                    _scale(row, value * value if squared else value, held, lanes)


@compiled(nogil=True)
def _forward_block(form, b, squared, right, whole, factor, column, values, image, lanes):
    """image += all variants' codes, or their squares, counted from their base, times their factors and the columns of ``right`` from
    ``column`` on, plus ``whole``, for the block ``b`` of people."""
    near, first, split, spot, rows, few, _, _, _, runs, person, code, counts, begin, in_run, base, people = form
    width, start, stop = len(lanes), b * people, min(image.shape[0], (b + 1) * people)
    columns = min(width, image.shape[1] - column)
    tile, held, value = np.zeros((people, width)), np.empty((people, width)), np.zeros(width)
    for g in range(begin.shape[0]):
        for u in range(runs[g], runs[g + 1]):
            _from_parts(values[few[u] :], split[first[u] :], rows[(spot[u, b]) : spot[u, b + 1]], held, lanes)
            _take(tile, near[u, start:stop], held, lanes)
        e = begin[g, b]
        for v in range(g * _GROUP, min(counts.shape[1], (g + 1) * _GROUP)):
            end = e + np.int64(counts[b, v])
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
        for row in range(g * _GROUP, min(values.shape[0], (g + 1) * _GROUP)):
            for k in range(values.shape[1]):
                sums[g, k] += weights[row] * values[row, k]
    for g in range(sums.shape[0]):
        for k in range(sums.shape[1]):
            whole[k] += sums[g, k]


@compiled(parallel=True, nogil=True)
def _back(form, squared, left, whole, shift, factor, wide, out):
    """All groups and tiles of columns, from one start of the threads: those take far longer to come together than to add, where other
    programs use the processors too. ``wide``: the tiles' first columns for each of the numbers of lanes."""
    groups = form[13].shape[0]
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
    for task in numba.prange(form[8].shape[0] * wide.shape[0]):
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
    for task in numba.prange(form[12].shape[0] * wide.shape[0]):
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


@compiled(nogil=True)
def stretch(form, seat, variant, start, stop, out):
    """The codes of the people start to stop, in ``out``. The few rows of a block of people are looked up once, not once a person."""
    near, first, split, spot, rows, few, table, _, _, _, person, code, counts, begin, _, base, people = form
    g, u, j, value = variant // _GROUP, seat[variant] // RUN, seat[variant] % RUN, np.empty(people, np.int8)
    for b in range(start // people, -(-stop // people)):
        zero = b * people
        low, high, e = max(start, zero), min(stop, zero + people), begin[g, b]
        part = out[low - start : high - start]
        if seat[variant] < 0:
            part[:] = base[variant]
        else:
            here, place = rows[(spot[u, b]) : spot[u, b + 1]], near[u, low:high]
            for t in range(here.shape[0]):
                value[t] = table[few[u] + np.int64(split[first[u] + np.int64(here[t]), j // _PART]), j % _PART]
            for i in range(part.shape[0]):
                part[i] = value[np.int64(place[i])]
        before = counts[b, g * _GROUP : variant]
        for other in range(before.shape[0]):
            e += np.int64(before[other])
        for at in range(e, e + np.int64(counts[b, variant])):
            who = zero + np.int64(person[at])
            if low <= who < high:
                out[who - start] = code[at]


@compiled(parallel=True, nogil=True)
def _decode(form, seat, variants, out):
    for task in numba.prange(variants.shape[0]):
        stretch(form, seat, variants[task], 0, out.shape[1], out[task])


def _run(codes: NDArray[np.int8], place: NDArray[np.int64], samples: int, blocks: int, people: int) -> tuple[NDArray[Any], ...]:
    """A run's places by person and by block, its rows as places of their parts, and the parts' tables with their borders."""
    halves = []
    for row in codes[place]:
        who = np.empty(samples, np.uint32)
        halves.append((who, _genotypes(row, who)))
    size, parts, tables = 1, [], []
    while size < RUN:
        pairs = []
        for (left, f), (right, g) in zip(halves[0::2], halves[1::2]):
            who = np.empty(samples, np.uint32)
            pairs.append((who, _pairs(left, right, g, who, min(samples, f * g))))
        halves, size = pairs + halves[2 * len(pairs) :], 2 * size
        if size == _PART:
            for at, (who, count) in enumerate(halves):
                held = codes[np.ix_(place[at * _PART : (at + 1) * _PART], _somebody(who, count))].T.astype(np.int64)
                table = np.zeros((count, _PART), np.int8)
                table[:, : held.shape[1]] = np.where(held >= 64, 127, np.where(held <= -64, -127, 0))
                parts.append(who)
                tables.append(table)
    who, count = halves[0]
    # a last run may have fewer parts: the others are one row of zeros
    tables += [np.zeros((1, _PART), np.int8)] * (RUN // _PART - len(tables))
    edges, somebody = np.cumsum([0, *(len(table) for table in tables)]), _somebody(who, count)
    split = np.empty((count, RUN // _PART), np.uint16)
    for q in range(RUN // _PART):
        split[:, q] = edges[q] + (parts[q][somebody] if q < len(parts) else 0)
    near, rows, ends = np.empty(samples, np.uint16), np.empty(min(samples, blocks * count), np.uint32), np.empty(blocks, np.int64)
    _by_block(who, count, near, rows, ends, people)
    return near, split, rows[: ends[-1]].copy(), ends, np.concatenate(tables), edges


def _people(samples: int) -> int:
    """The people of a block: a power of two."""
    people = _PEOPLE
    while people > _FEWEST and samples < _BLOCKS * people:
        people //= 2
    return people


def _somebody(who: NDArray[np.uint32], count: int) -> NDArray[np.int64]:
    """A person of each row."""
    person = np.empty(count, np.int64)
    person[who[::-1]] = np.arange(who.size)[::-1]
    return person


def _borders(ends: list[NDArray[np.int64]], blocks: int) -> NDArray[np.int64]:
    """Where each part's blocks begin and end once the parts stand one behind the other."""
    before = np.cumsum([0, *(each[-1] for each in ends)])[: len(ends), None]
    return np.hstack([before, before + np.reshape(ends, (-1, blocks))]).astype(np.int64)


class SharedRows:
    """The int8 codes s [p, n] of one block's variants, held by what people share, and the products with the standardized genotypes
    x = (s - mean) / scale: the interface of ``HostCodes``, whose ``codes``, ``samples`` and ``place`` these are made from.

    All sums are fp64, in an order that does not depend on the threads."""

    def __init__(
        self, codes: NDArray[np.int8], samples: int, means: NDArray[np.float64], scales: NDArray[np.float64], place: NDArray[np.int64] | None = None,
    ) -> None:
        place = np.arange(means.shape[0], dtype=np.int64) if place is None else np.ascontiguousarray(place, dtype=np.int64)
        # the kernels check no bounds
        if place.shape != means.shape or samples > codes.shape[1] or np.any((place < 0) | (place >= codes.shape[0])):
            raise ValueError(f"{means.shape[0]} variants of {samples} samples need a row each of the {codes.shape} codes")
        self.means, self.scales, self.samples, self.size = means, scales, int(samples), place.size * int(samples)
        people = _people(self.samples)
        blocks = -(-self.samples // people)
        base, others, between = (np.empty(place.size, np.int64) for _ in range(3))
        launch(_tally, codes, place, self.samples, base, others, between)
        in_run = others - between >= self.samples / RUN
        base[in_run] = 0
        entries, counts = np.where(in_run, between, others), np.empty((blocks, place.size), np.uint16)
        lows = range(0, place.size, _GROUP)
        members = [low + np.flatnonzero(in_run[low : low + _GROUP]) for low in lows]
        runs = [each[at : at + RUN] for each in members for at in range(0, each.size, RUN)]

        def lists(low: int) -> tuple[NDArray[Any], ...]:
            group = slice(low, low + _GROUP)
            person, code, ends = np.empty(entries[group].sum(), np.uint16), np.empty(entries[group].sum(), np.int8), np.empty(blocks, np.int64)
            _list(codes, place[group], self.samples, in_run[group], base[group], person, code, counts[:, group], ends, people)
            return person, code, ends

        with ThreadPoolExecutor(numba.get_num_threads()) as pool:
            listed = list(pool.map(lists, lows))
            shared = list(pool.map(lambda run: _run(codes, place[run], self.samples, blocks, people), runs))
        slot = np.full((len(runs), RUN), -1)
        for seats, run in zip(slot, runs):
            seats[: run.size] = run
        self._seat = np.full(place.size, -1)
        self._seat[slot[slot >= 0]] = np.flatnonzero(slot.ravel() >= 0)

        def joined(parts: list[tuple[NDArray[Any], ...]], at: int, kind: Any, *tail: int) -> NDArray[Any]:
            return np.concatenate([np.empty((0, *tail), kind), *(each[at] for each in parts)])

        self._form = (
            joined([(each[0][None],) for each in shared], 0, np.uint16, self.samples), np.cumsum([0, *(len(each[1]) for each in shared)]), joined(shared, 1, np.uint16, RUN // _PART),
            _borders([each[3] for each in shared], blocks), joined(shared, 2, np.uint32), np.cumsum([0, *(len(each[4]) for each in shared)]), joined(shared, 4, np.int8, _PART),
            np.reshape([each[5] for each in shared], (-1, RUN // _PART + 1)).astype(np.int64), slot, np.cumsum([0, *(-(-each.size // RUN) for each in members)]),
            joined(listed, 0, np.uint16), joined(listed, 1, np.int8), counts, _borders([each[2] for each in listed], blocks), in_run, base, people,
        )
        self._shift = base - means

    @property
    def bytes(self) -> int:
        return sum(np.asarray(part).nbytes for part in self._form)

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
        launch(_sums, values, weights, np.zeros((-(-values.shape[0] // _GROUP), values.shape[1])), whole)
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
        at = np.cumsum([0, *(self._form[5][-1] * tiles[:, 1])])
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
        out = np.empty((index.size, self.samples), np.int8)
        with workers_for(out.size):
            launch(_decode, self._form, self._seat, index, out)
        return out

    def columns(self, variants: Any) -> NDArray[np.float64]:
        """The standardized columns X[:, variants], dense [n, len(variants)] and F-ordered."""
        index = np.asarray(variants, dtype=np.int64)
        out = np.empty((index.size, self.samples))
        with workers_for(out.size):
            launch(_standardize, self.codes(index), np.arange(index.size), self.means[index], self.scales[index], out)
        return out.T
