"""The products with genotypes held by what people share (``shared_codes``).

A product adds the people of a row, then the rows of a part, and multiplies only the parts' small tables. Then come the lists, whose
entries say how far a person's code lies from the record's rule. A record held as its codes is multiplied by them. All codes are counted
from the record's commonest one: a rare record's genotypes would else be small differences of large numbers."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from functools import cached_property
from typing import Any, NamedTuple
from weakref import WeakKeyDictionary

import numba
import numpy as np
from llvmlite import ir
from numba.core import cgutils, types
from numba.core.typing import signature
from numba.extending import intrinsic
from numba.np import arrayobj
from numpy.typing import NDArray

from sv_pgs.compiled import compiled
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.host_kernels import _LINE, launch, workers_for
from sv_pgs.memory_broker import HOST, Lease, MemoryBroker, current_broker
from sv_pgs.shared_codes import _ROWS_OF_A_BLOCK, GROUP, PART, PARTS, PEOPLE, RUN, SharedCodes, stretch

# Columns multiplied at once: whole 64-byte cache lines of float64, or half a line; a column has the same bits in each, so it changes the time alone.
_WIDTHS = (64, 32, 16, 8, 4, 1)
_L64, _L32, _L16, _L8, _L4, _L1 = ((0,) * width for width in _WIDTHS)
"""The numbers of columns the kernels are compiled for. A tuple of that length tells them, so that every inner loop has a fixed length."""
# About how many sums of its own a product back is cut into: enough that most of 64 threads find work, and few enough that adding them up costs little beside
# making them; it orders the terms of a sum and changes nothing else.
_TASKS = 24
"""``_back`` adds people up in about so many tasks a tile, each with sums of its own: groups of records, and stretches of people where the groups are fewer."""
# Rows of 64 columns, 34 MB: the sums of about fifty groups of 512 records, one task each; it orders the terms of a sum and changes nothing else.
_ROOM = 65_536
"""The rows of one tile that the sums may always take, 34 MB. Up to so much is kept from one product to the next (``_Kept``)."""
# In how many stretches the people of a hand-over go, chosen by hand: three for each of 16 threads, so that few wait for the last. Each multiplies the parts' tables once more. It orders the terms of a sum
# and changes nothing else.
_STRETCHES = 48
"""``handed_over`` adds people up in at most so many tasks a tile, each with sums of its own."""
_FAST = {"contract"}
"""No sum may change its order: a column has the same bits alone and beside others, whatever the number of lanes."""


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


@compiled(nogil=True)
def _part(form, place):
    lowest, highest = form.seat.shape[0], -1
    for record in place:
        lowest, highest = min(lowest, record), max(highest, record)
    if place.shape[0] and (lowest < 0 or highest >= form.seat.shape[0]):
        raise ValueError("a variant's record is none of the form's")
    low = lowest // GROUP
    number = np.full(max(0, highest // GROUP + 1 - low), -1)
    for record in place:
        number[record // GROUP - low] = 0
    groups = np.flatnonzero(number == 0) + low
    number[groups - low] = np.arange(groups.shape[0])
    mine, start = np.full((groups.shape[0], GROUP), -1), np.zeros(groups.shape[0] + 1, np.int64)
    for variant in range(place.shape[0]):
        own = mine[number[place[variant] // GROUP - low]]
        if own[place[variant] % GROUP] >= 0:
            raise ValueError("two variants have the same record")
        own[place[variant] % GROUP] = variant
    most = 0
    for g in groups:
        most += form.runs[g + 1] - form.runs[g]
    runs, slot, ahead, count = np.empty(most, np.int64), np.empty((most, form.slot.shape[1]), np.int64), np.zeros(most + 1, np.int64), 0
    for g in range(groups.shape[0]):
        for u in range(form.runs[groups[g]], form.runs[groups[g] + 1]):
            used = False
            for s in range(slot.shape[1]):
                record = form.slot[u, s]
                slot[count, s] = -1 if record < 0 else mine[g, record % GROUP]
                used |= slot[count, s] >= 0
            if used:
                runs[count], ahead[count + 1] = u, ahead[count] + form.few[u + 1] - form.few[u]
                count += 1
        start[g + 1] = count
    return Part(groups, mine, start, runs[:count], slot[:count], ahead[: count + 1])


@compiled(nogil=True)
def _whole(code):
    """The whole genotype nearest to a signed code."""
    return -CODES_PER_DOSAGE if 2 * code < -CODES_PER_DOSAGE else CODES_PER_DOSAGE if 2 * code > CODES_PER_DOSAGE else 0


@compiled(nogil=True)
def _raised(value, power):
    found = value
    for _factor in range(power - 1):
        found *= value
    return found


MOST = np.iinfo(np.uint8).max
"""Two signed codes are never further apart."""


def _by_lane(powers, lanes):
    """[2 ``MOST`` + 1, lanes]: every difference of two codes, from -``MOST`` on, to the power of each lane. They are whole numbers and exact. A lane without a column has none."""
    by_lane = np.zeros((2 * MOST + 1, lanes))
    by_lane[:, : powers.size] = np.arange(-MOST, MOST + 1)[:, None] ** powers
    return by_lane


@compiled(nogil=True)
def _away(code, in_run, base, power):
    """What a list entry adds to the ``power`` of its variant's rule, both counted from the base."""
    rule = _whole(code) if in_run else base
    return _raised(code - base, power) - _raised(rule - base, power)


def _entry(context, builder, kind, array, at):
    """Where the entry ``at`` of an array with one axis lies."""
    return cgutils.get_item_pointer(context, builder, kind, arrayobj.make_array(kind)(context, builder, array), [at])


def _row(context, builder, kind, array, at, lanes):
    """Where the row ``at`` of an array [rows, lanes] lies, as one vector."""
    place = cgutils.get_item_pointer(context, builder, kind, arrayobj.make_array(kind)(context, builder, array), [at, context.get_constant(types.intp, 0)])
    return builder.bitcast(place, ir.VectorType(context.get_value_type(kind.dtype), lanes.count).as_pointer())


def _everywhere(builder, number, lanes):
    """A vector of nothing but ``number``."""
    word = ir.IntType(types.int32.bitwidth)
    nothing = ir.Constant(ir.VectorType(number.type, lanes.count), ir.Undefined)
    return builder.shuffle_vector(builder.insert_element(nothing, number, ir.Constant(word, 0)), nothing, ir.Constant(ir.VectorType(word, lanes.count), [0] * lanes.count))


def _bytes_of(kind):
    return kind.dtype.bitwidth // types.int8.bitwidth


def _factor(context, builder, kind, values, at, lanes):
    """The number ``values[at]`` in every lane, or the row there, which has one for each."""
    if kind.ndim > 1:
        return builder.load(_row(context, builder, kind, values, at, lanes), align=_bytes_of(kind))
    return _everywhere(builder, builder.load(_entry(context, builder, kind, values, at)), lanes)


# Each reads its rows, and writes the target's, as one vector, which the compiler cuts into the processor's own: by itself it can't know that two rows lie apart.
@intrinsic
def _put_vector(typingctx, target, t, value, source, s, lanes):
    """target[t] += value source[s]."""
    def generated(context, builder, signature, arguments):
        size, (own, at, (factor, _kind), other, of, _lanes) = _bytes_of(target), zip(arguments, signature.args)
        into, out_of = (_row(context, builder, kind, array, context.cast(builder, *place, types.intp), lanes) for (array, kind), place in ((own, at), (other, of)))
        product = builder.fmul(_everywhere(builder, factor, lanes), builder.load(out_of, align=size), flags=tuple(_FAST))
        builder.store(builder.fadd(builder.load(into, align=size), product, flags=tuple(_FAST)), into, align=size)
        return context.get_dummy_value()
    return types.void(target, t, target.dtype, source, s, lanes), generated


@intrinsic
def _put_row(typingctx, target, t, values, at, source, s, lanes):
    """target[t] += values[at] source[s], lane by lane."""
    def generated(context, builder, signature, arguments):
        size, (own, to, rows, which, other, of, _lanes) = _bytes_of(target), zip(arguments, signature.args)
        into, value, out_of = (_row(context, builder, kind, array, context.cast(builder, *place, types.intp), lanes) for (array, kind), place in ((own, to), (rows, which), (other, of)))
        product = builder.fmul(builder.load(value, align=size), builder.load(out_of, align=size), flags=tuple(_FAST))
        builder.store(builder.fadd(builder.load(into, align=size), product, flags=tuple(_FAST)), into, align=size)
        return context.get_dummy_value()
    return types.void(target, t, values, at, source, s, lanes), generated


@intrinsic
def _add_four(typingctx, target, t, source, places, lanes):
    """target[t] += (source[a] + source[b]) + (source[c] + source[d]) for the ``places`` a to d: the target is read and written once for all four."""
    def generated(context, builder, signature, arguments):
        size, ((own, kind), at, (rows, of_rows), (those, _kind), _lanes) = _bytes_of(target), zip(arguments, signature.args)
        four = (context.cast(builder, builder.extract_value(those, q), places.dtype, types.intp) for q in range(places.count))
        a, b, c, d = (builder.load(_row(context, builder, of_rows, rows, place, lanes), align=size) for place in four)
        into = _row(context, builder, kind, own, context.cast(builder, *at, types.intp), lanes)
        builder.store(builder.fadd(builder.load(into, align=size), builder.fadd(builder.fadd(a, b), builder.fadd(c, d))), into, align=size)
        return context.get_dummy_value()
    return types.void(target, t, source, places, lanes), generated


@intrinsic
def _add_rows(typingctx, target, t, values, source, places, lanes):
    """target[t] += the sum of values[e] source[places[e]] over all ``places``, values[e] a number or one for each lane. It stays in registers, the terms by turns in one of two, so that none waits for the one before to come back from memory."""
    def generated(context, builder, signature, arguments):
        size, one = _bytes_of(target), context.get_constant(types.intp, 1)
        (own, kind), at, (factors, of_factors), (rows, of_rows), (those, of_those), _lanes = zip(arguments, signature.args)
        into = _row(context, builder, kind, own, context.cast(builder, *at, types.intp), lanes)
        nothing = ir.Constant(ir.VectorType(context.get_value_type(target.dtype), lanes.count), None)
        halves = [cgutils.alloca_once_value(builder, nothing) for _half in range(2)]

        def term(e, half):
            place = context.cast(builder, builder.load(_entry(context, builder, of_those, those, e)), of_those.dtype, types.intp)
            value = _factor(context, builder, of_factors, factors, e, lanes)
            product = builder.fmul(value, builder.load(_row(context, builder, of_rows, rows, place, lanes), align=size), flags=tuple(_FAST))
            builder.store(builder.fadd(builder.load(half), product, flags=tuple(_FAST)), half)

        count = builder.extract_value(arrayobj.make_array(of_those)(context, builder, those).shape, 0)
        with cgutils.for_range(builder, builder.lshr(count, one)) as loop:
            first = builder.shl(loop.index, one)
            term(first, halves[0])
            term(builder.add(first, one), halves[1])
        with builder.if_then(builder.trunc(builder.and_(count, one), ir.IntType(1))):
            term(builder.sub(count, one), halves[0])
        builder.store(builder.fadd(builder.load(into, align=size), builder.fadd(*map(builder.load, halves))), into, align=size)
        return context.get_dummy_value()
    return types.void(target, t, values, source, places, lanes), generated


@compiled(nogil=True, fastmath=_FAST)
def _put(target, t, value, source, s, lanes):
    """target[t] += value source[s], in the rows' precision. The compiler makes vectors of the widest tile's loop by itself, a narrower one it takes number by number."""
    value = target.dtype.type(value)
    if len(_L64) > len(lanes) > 1:
        _put_vector(target, t, value, source, s, lanes)
    else:
        for k in range(len(lanes)):
            target[t, k] += value * source[s, k]


@compiled(nogil=True)
def _add(target, place, source, lanes):
    """target[place[i]] += source[i]."""
    for i in range(place.shape[0]):
        _put(target, np.int64(place[i]), 1.0, source, i, lanes)


@compiled(nogil=True)
def _take(target, place, source, lanes):
    """target[i] += source[place[i]]."""
    for i in range(place.shape[0]):
        _put(target, i, 1.0, source, np.int64(place[i]), lanes)


@compiled(nogil=True)
def _to_parts(held, split, rows, sums, lanes):
    """The sum of every row of a run goes to its four parts."""
    for t in range(rows.shape[0]):
        for q in range(PARTS):
            _put(sums, np.int64(split[np.int64(rows[t]), q]), 1.0, held, t, lanes)


@compiled(nogil=True)
def _from_parts(values, split, rows, held, lanes):
    """The value of every row of a run is the sum of its four parts'."""
    held[: rows.shape[0]] = 0.0
    for t in range(rows.shape[0]):
        row = np.int64(rows[t])
        _add_four(held, t, values, (np.int64(split[row, 0]), np.int64(split[row, 1]), np.int64(split[row, 2]), np.int64(split[row, 3])), lanes)


@compiled(nogil=True)
def _add_list(person, code, in_run, base, raised, tile, total, j, away, lanes):
    """total[j] += how far a list's people are from the rule times their rows of the tile, by ``raised`` (``_back``). ``away``: room for so many numbers, or for rows of them."""
    for e in range(person.shape[0]):
        if len(raised) == 0:
            away[e] = _away(np.int64(code[e]), in_run, base, 1)
        else:
            here, rule = MOST + np.int64(code[e]) - base, MOST + (_whole(np.int64(code[e])) if in_run else base) - base
            for k in range(len(lanes)):
                away[e, k] = raised[1][here, k] - raised[1][rule, k]
    _add_rows(total, j, away[: person.shape[0]], tile, person, lanes)


@compiled(nogil=True)
def _add_run(form, u, raised, sums, first, places, target, lanes):
    """target[places[s]] += the products of record s of run ``u`` with the rows of its parts, whose ``sums`` begin at ``first``. A place of -1: none. The records take turns, so none waits for its own last sum."""
    for q in range(PARTS):
        for t in range(form.edges[u, q], form.edges[u, q + 1]):
            for j in range(PART):
                if places[q * PART + j] >= 0:
                    code, base = form.table[form.few[u] + t, j], form.base[form.slot[u, q * PART + j]]
                    if len(raised) == 0:
                        _put(target, places[q * PART + j], np.float64(code) - base, sums, first + t, lanes)
                    else:
                        _put_row(target, places[q * PART + j], raised[1], MOST + np.int64(code) - base, sums, first + t, lanes)


@compiled(nogil=True)
def _take_list(person, code, in_run, base, power, value, tile, lanes):
    for e in range(person.shape[0]):
        _put(tile, np.int64(person[e]), np.float64(_away(np.int64(code[e]), in_run, base, power)), value, 0, lanes)


@compiled(nogil=True)
def _add_codes(row, base, raised, tile, total, j, lanes):
    """total[j] += the codes of a block's people, counted from the base, by ``raised`` (``_back``), times their rows of the tile."""
    for i in range(row.shape[0]):
        if len(raised) == 0:
            _put(total, j, np.float64(row[i]) - base, tile, i, lanes)
        else:
            _put_row(total, j, raised[1], MOST + np.int64(row[i]) - base, tile, i, lanes)


@compiled(nogil=True)
def _take_codes(row, base, power, value, tile, lanes):
    """Each person's row of the tile += the ``power`` of their code, counted from the base, times ``value``."""
    for i in range(row.shape[0]):
        _put(tile, i, _raised(np.float64(row[i]) - base, power), value, 0, lanes)


@compiled(nogil=True)
def _back_block(form, part, g, b, raised, tile, held, sums, total, lanes):
    """What the people of block ``b``, whose columns are the ``tile``, add for group ``g`` of the part: to the ``sums`` of the rows of its runs' parts and to
    the ``total`` of each record's list. ``held``: room for a tile."""
    group, mine, start = part.groups[g], part.mine[g], b * form.people
    if len(raised) == 0:
        away = np.empty(tile.shape[0], dtype=tile.dtype)
    else:
        away = np.empty(tile.shape, dtype=tile.dtype)
    low, before, stop = group * GROUP, part.ahead[part.start[g]], start + tile.shape[0]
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
            _add_codes(form.plain[form.line[low + j], start:stop], form.base[low + j], raised, tile, total, j, lanes)
        elif mine[j] >= 0:
            _add_list(form.person[e:end], form.code[e:end], form.in_run[low + j], form.base[low + j], raised, tile, total, j, away, lanes)
        e = end


@compiled(nogil=True)
def _back_people(form, part, g, first, last, raised, left, column, sums, total, lanes):
    """``_back_block`` for the blocks from ``first`` to ``last`` and the columns of ``left`` from ``column`` on, or those that are ``raised``, from nothing."""
    n, width, people = left.shape[0], len(lanes), form.people
    held, tile = np.empty((people, width), dtype=sums.dtype), np.zeros((people, width), dtype=sums.dtype)
    sums[:], total[:] = 0.0, 0.0
    for b in range(first, last):
        start, stop = b * people, min(n, (b + 1) * people)
        for i in range(stop - start):
            if len(raised) == 0:
                for k in range(min(width, left.shape[1] - column)):
                    tile[i, k] = left[start + i, column + k]
            else:
                for k in range(raised[0].shape[0]):
                    tile[i, k] = left[start + i, raised[0][k]]
        _back_block(form, part, g, b, raised, tile[: stop - start], held, sums, total, lanes)


@compiled(nogil=True)
def _add_stretches(sums, step, row, lanes):
    """The sums of all stretches of people for one row, ``step`` rows apart, added in the people's order."""
    for other in range(row + step, sums.shape[0], step):
        _put(sums, row, 1.0, sums, other, lanes)


@compiled(nogil=True)
def _back_out(shift, factor, column, variant, sums, row, whole, out, lanes):
    """out[variant] = its factor times (its codes, or a power of them, counted from its base and moved by its shift) times the columns from ``column`` on,
    whose sums are ``whole``."""
    for k in range(min(len(lanes), out.shape[1] - column)):
        out[variant, column + k] = (sums[row, k] + shift[variant] * whole[column + k]) * factor[variant]


@compiled(nogil=True)
def _back_run(form, part, r, raised, shift, factor, column, sums, step, whole, out, lanes):
    """The products of the variants of run ``r``: what the stretches have added for the rows of its parts times the parts' tables, and their lists."""
    u, g = part.runs[r], 0
    while part.start[g + 1] <= r:
        g += 1
    lists = part.ahead[-1] + g * GROUP - part.groups[g] * GROUP
    for t in range(part.ahead[r], part.ahead[r + 1]):
        _add_stretches(sums, step, t, lanes)
    places = np.where(part.slot[r] >= 0, lists + form.slot[u], -1)
    for row in places:
        if row >= 0:
            _add_stretches(sums, step, row, lanes)
    _add_run(form, u, raised, sums, part.ahead[r], places, sums, lanes)
    for variant, row in zip(part.slot[r], places):
        if variant >= 0:
            _back_out(shift, factor, column, variant, sums, row, whole, out, lanes)


@compiled(nogil=True)
def _back_lists(form, part, own, shift, factor, column, sums, step, whole, out, lanes):
    """The products of those variants among ``RUN`` neighbouring records that are in no run."""
    g, first = own // (GROUP // RUN), own % (GROUP // RUN) * RUN
    for j in range(first, first + RUN):
        if part.mine[g, j] >= 0 and form.seat[part.groups[g] * GROUP + j] < 0:
            row = part.ahead[-1] + g * GROUP + j
            _add_stretches(sums, step, row, lanes)
            _back_out(shift, factor, column, part.mine[g, j], sums, row, whole, out, lanes)


@compiled(nogil=True)
def _run_values(form, part, r, power, right, factor, column, values, lanes):
    """values[row of a part] = the ``power`` of that row's codes, counted from their bases, times the variants' factors and the columns of ``right`` from
    ``column`` on, for run ``r`` of the part."""
    u, held = part.runs[r], np.zeros((1, len(lanes)), dtype=values.dtype)
    for q in range(PARTS):
        for t in range(form.edges[u, q], form.edges[u, q + 1]):
            values[part.ahead[r] + t] = 0.0
            for j in range(PART):
                variant = part.slot[r, q * PART + j]
                if variant >= 0:
                    value = np.float64(form.table[form.few[u] + t, j]) - form.base[form.slot[u, q * PART + j]]
                    for k in range(min(held.shape[1], right.shape[1] - column)):
                        held[0, k] = right[variant, column + k] * factor[variant]
                    _put(values, part.ahead[r] + t, _raised(value, power), held, 0, lanes)


@compiled(nogil=True)
def _forward_block(form, part, b, power, right, factor, column, values, held, tile, lanes):
    """tile += the ``power`` of the variants' codes, counted from their base, times their factors and the columns of ``right`` from ``column`` on, for the
    people of block ``b``. ``values``: those of the parts' rows (``_run_values``), ``held``: room for the rows of four runs, which a person takes at once."""
    value, start = np.zeros((1, len(lanes)), dtype=tile.dtype), b * form.people
    stop, columns, runs, four = start + tile.shape[0], min(len(lanes), right.shape[1] - column), part.runs.shape[0], np.int64(form.people // _ROWS_OF_A_BLOCK)
    for first in range(0, runs, four):
        last = min(first + four, runs)
        for r in range(first, last):
            u, own = part.runs[r], held[(r - first) * _ROWS_OF_A_BLOCK :]
            _from_parts(values[part.ahead[r] :], form.split[form.first[u] :], form.rows[form.spot[u, b] : form.spot[u, b + 1]], own, lanes)
        if last - first == four:
            of_a, of_b = form.near[part.runs[first], start:stop], form.near[part.runs[first + 1], start:stop]
            of_c, of_d = form.near[part.runs[first + 2], start:stop], form.near[part.runs[first + 3], start:stop]
            of_b_from, of_c_from = np.int64(_ROWS_OF_A_BLOCK), np.int64(2 * _ROWS_OF_A_BLOCK)
            for i in range(tile.shape[0]):
                _add_four(tile, i, held, (np.int64(of_a[i]), of_b_from + of_b[i], of_c_from + of_c[i], of_b_from + of_c_from + of_d[i]), lanes)
        else:
            for r in range(first, last):
                _take(tile, form.near[part.runs[r], start:stop], held[(r - first) * _ROWS_OF_A_BLOCK :], lanes)
    for g in range(part.groups.shape[0]):
        group, mine = part.groups[g], part.mine[g]
        e = form.begin[group, b]
        for j in range(GROUP):
            end = e + np.int64(form.counts[group, b, j])
            if mine[j] >= 0 and (end > e or form.line[group * GROUP + j] >= 0):
                for k in range(columns):
                    value[0, k] = right[mine[j], column + k] * factor[mine[j]]
                if form.line[group * GROUP + j] >= 0:
                    _take_codes(form.plain[form.line[group * GROUP + j], start:stop], form.base[group * GROUP + j], power, value, tile, lanes)
                _take_list(form.person[e:end], form.code[e:end], form.in_run[group * GROUP + j], form.base[group * GROUP + j], power, value, tile, lanes)
            e = end


@compiled(nogil=True)
def _back_task(form, part, task, stretches, powers, left, shift, factor, column, sums, whole, out, lanes):
    """``task``: a stretch of people with a group, or behind all those a run, or behind all runs some records in none."""
    if len(powers) == 0:
        raised = powers
    else:
        raised = (powers[0][column : column + len(lanes)], powers[1][:, column : column + len(lanes)])
    groups, rows, runs = part.groups.shape[0], part.ahead[-1], part.runs.shape[0]
    g, s, step, after = task % groups, task // groups, rows + groups * GROUP, task - groups * (stretches.shape[0] - 1)
    if after < 0:
        own = sums[s * step : (s + 1) * step]
        _back_people(
            form, part, g, stretches[s], stretches[s + 1], raised, left, column, own[part.ahead[part.start[g]] : part.ahead[part.start[g + 1]]],
            own[rows + g * GROUP : rows + (g + 1) * GROUP], lanes,
        )
    elif after < runs:
        _back_run(form, part, after, raised, shift, factor, column, sums, step, whole, out, lanes)
    else:
        _back_lists(form, part, after - runs, shift, factor, column, sums, step, whole, out, lanes)


# Whole numbers that the threads of a kernel change while others read them; Numba has none. Whatever a thread wrote before ``add`` is there
# for a thread that has read their number with ``load``.
_BYTES = types.int64.bitwidth // types.int8.bitwidth


def _place(context, builder, kind, numbers, at):
    return cgutils.get_item_pointer(context, builder, kind, arrayobj.make_array(kind)(context, builder, numbers), [at])


@intrinsic
def load(_context, numbers, at):
    """numbers[at]."""

    def code(context, builder, kinds, values):
        return builder.load_atomic(_place(context, builder, kinds.args[0], values[0], values[1]), "acquire", _BYTES)

    return signature(types.int64, numbers, types.int64), code


@intrinsic
def add(_context, numbers, at, number):
    """numbers[at] += number, and what it was before."""

    def code(context, builder, kinds, values):
        return builder.atomic_rmw("add", _place(context, builder, kinds.args[0], values[0], values[1]), values[2], "acq_rel")

    return signature(types.int64, numbers, types.int64, types.int64), code


@intrinsic
def give_way(_context):
    """Lets another thread have the processor."""

    def code(context, builder, _kinds, _values):
        builder.call(cgutils.get_or_insert_function(builder.module, ir.FunctionType(ir.IntType(types.int32.bitwidth), []), "sched_yield"), [])
        return context.get_dummy_value()

    return signature(types.none), code


@compiled(nogil=True)
def _next(taken, first, last, home):
    """The next free of the tasks from ``first`` to ``last``, or -1. Each thread has its own share of them, the same people in every product, so that
    they stay in its cache; ``home`` begins with its own and then helps the others. ``taken`` counts what is gone of each share."""
    shares = taken.shape[0] // _LINE
    for beside in range(shares):
        at = (home + beside) % shares
        low, high = first + (last - first) * at // shares, first + (last - first) * (at + 1) // shares
        if load(taken, at * _LINE) < high - low:
            task = low + add(taken, at * _LINE, 1)
            if task < high:
                return task
    return -1


@compiled(nogil=True)
def _next_in_order(taken, ended, ends, home):
    """The next free task, or -1. They are of several kinds, each ``ends`` [kind] where the next one's begin, and none of a kind is given out before all of the kinds before it have ``ended``. ``taken`` [kind]
    is ``_next``'s."""
    first = 0
    for kind in range(ends.shape[0]):
        while load(ended, 0) < first:  # the last ones are in other threads' hands
            give_way()
        task = _next(taken[kind], first, ends[kind], home)
        if task >= 0:
            return task
        first = ends[kind]
    return -1


@compiled(parallel=True, nogil=True)
def _back(form, part, raised, left, shift, factor, stretches, wide, at, sums, whole, out, threads):
    """All groups, stretches of people and tiles of columns, from one start of the threads: those take far longer to come together than to add,
    where other programs use the processors too. ``wide``: each tile's first column and lanes, ``at`` its place in ``sums``. ``raised``:
    of each result its column of ``left`` and the powers of its lane (``_by_lane``), or () where each has its own column and all codes stay as they are. The compiler knows which by the length."""
    groups, tiles = part.groups.shape[0], wide.shape[0]
    adding = groups * (stretches.shape[0] - 1)
    before = adding * tiles
    ends = np.array([before, before + (part.runs.shape[0] + groups * (GROUP // RUN)) * tiles])
    taken, ended = np.zeros((ends.shape[0], threads * _LINE), np.int64), np.zeros(_LINE, np.int64)
    for thread in numba.prange(threads):
        while True:
            task = _next_in_order(taken, ended, ends, np.int64(thread))
            if task < 0:
                break
            # A thread's share of the first tasks are neighbouring people, for all tiles and groups.
            c, own = (task // groups % tiles, task // (groups * tiles) * groups + task % groups) if task < before else (task % tiles, task // tiles)
            column, width, held = wide[c, 0], wide[c, 1], sums[at[c] : at[c + 1]]
            if width == len(_L64):
                _back_task(form, part, own, stretches, raised, left, shift, factor, column, held.reshape((-1, len(_L64))), whole, out, _L64)
            elif width == len(_L32):
                _back_task(form, part, own, stretches, raised, left, shift, factor, column, held.reshape((-1, len(_L32))), whole, out, _L32)
            elif width == len(_L16):
                _back_task(form, part, own, stretches, raised, left, shift, factor, column, held.reshape((-1, len(_L16))), whole, out, _L16)
            elif width == len(_L8):
                _back_task(form, part, own, stretches, raised, left, shift, factor, column, held.reshape((-1, len(_L8))), whole, out, _L8)
            elif width == len(_L4):
                _back_task(form, part, own, stretches, raised, left, shift, factor, column, held.reshape((-1, len(_L4))), whole, out, _L4)
            else:
                _back_task(form, part, own, stretches, raised, left, shift, factor, column, held.reshape((-1, 1)), whole, out, _L1)
            add(ended, 0, 1)


@compiled(nogil=True)
def _forward_task(form, part, task, power, right, shift, factor, column, values, whole, image, lanes):
    """``task``: the parts' values of a run, behind all runs what everybody gets (``whole``), and behind that a block of people."""
    runs = part.runs.shape[0]
    if task < runs:
        _run_values(form, part, task, power, right, factor, column, values, lanes)
    elif task > runs:
        people, width = form.people, len(lanes)
        start = (task - runs - 1) * people
        tile, held = np.zeros((min(people, image.shape[0] - start), width), dtype=values.dtype), np.empty((people, width), dtype=values.dtype)
        _forward_block(form, part, task - runs - 1, power, right, factor, column, values, held, tile, lanes)
        for i in range(tile.shape[0]):
            for k in range(min(width, image.shape[1] - column)):
                image[start + i, column + k] += tile[i, k] + whole[column + k]
    else:
        for variant in part.mine.ravel():
            if variant >= 0:
                for k in range(column, min(column + len(lanes), whole.shape[0])):
                    whole[k] += shift[variant] * factor[variant] * right[variant, k]


@compiled(parallel=True, nogil=True)
def _forward(form, part, power, right, shift, factor, wide, at, values, image, threads):
    """All runs, blocks of people and tiles of columns, from one start of the threads. The arguments as in ``_back``."""
    first, blocks, whole = part.runs.shape[0] + 1, form.counts.shape[1], np.zeros(right.shape[1])
    ends = np.array([first * wide.shape[0], (first + blocks) * wide.shape[0]])
    taken, ended = np.zeros((ends.shape[0], threads * _LINE), np.int64), np.zeros(_LINE, np.int64)
    for thread in numba.prange(threads):
        while True:
            task = _next_in_order(taken, ended, ends, np.int64(thread))
            if task < 0:
                break
            c, own = task % wide.shape[0], task // wide.shape[0]
            column, width, held = wide[c, 0], wide[c, 1], values[at[c] : at[c + 1]]
            if width == len(_L64):
                _forward_task(form, part, own, power, right, shift, factor, column, held.reshape((-1, len(_L64))), whole, image, _L64)
            elif width == len(_L32):
                _forward_task(form, part, own, power, right, shift, factor, column, held.reshape((-1, len(_L32))), whole, image, _L32)
            elif width == len(_L16):
                _forward_task(form, part, own, power, right, shift, factor, column, held.reshape((-1, len(_L16))), whole, image, _L16)
            elif width == len(_L8):
                _forward_task(form, part, own, power, right, shift, factor, column, held.reshape((-1, len(_L8))), whole, image, _L8)
            elif width == len(_L4):
                _forward_task(form, part, own, power, right, shift, factor, column, held.reshape((-1, len(_L4))), whole, image, _L4)
            else:
                _forward_task(form, part, own, power, right, shift, factor, column, held.reshape((-1, 1)), whole, image, _L1)
            add(ended, 0, 1)


@compiled(nogil=True)
def _take_covariates(tile, image, people, which, covered, along, places, lanes):
    """tile -= w image - F b: what people count for in each column's trait, ``people`` [person, trait, 0], times the ``image``, less what the covariates explain of it, F behind w in the same rows, times
    ``along`` [trait, covariate, column], b in that trait's columns and 0 in the others. ``covered``: the traits that the columns have; ``places``: 0, 1 and so on."""
    for i in range(tile.shape[0]):
        for k in range(which.shape[0]):
            image[i, k] *= people[i, which[k], 0]
        _put(tile, i, -1.0, image, i, lanes)
        for trait in range(covered.shape[0]):
            _add_rows(tile, i, people[i, covered[trait], 1:], along[trait], places, lanes)


@compiled(nogil=True)
def _hand_over_people(form, leaving, right, scale, entering, s, blocks, column, carried, chosen, people, which, along, values, everybody, room, sums, found, lanes):
    """The people of the blocks from ``blocks`` [s] on in one tile of columns: first the steps of the records that are ``leaving``, then what the ``entering`` ones' products get from these people, in the rows
    of stretch ``s`` of ``found``. So a person's columns come from memory once."""
    most, width, columns, records = form.people, len(lanes), min(len(lanes), chosen.shape[0] - column), found.shape[0] // (blocks.shape[0] - 1)
    own, covered = which[chosen[column : column + columns]], np.unique(which[chosen[column : column + columns]])
    explained, places = np.zeros((covered.shape[0], along.shape[0], width), dtype=room.dtype), np.arange(along.shape[0])
    for k in range(columns):
        explained[np.searchsorted(covered, own[k]), :, k] = along[:, column + k]
    tile, image, held = room[:most], room[most : 2 * most], room[2 * most : 3 * most]
    rows, total = room[3 * most : 3 * most + entering.ahead[-1]], room[3 * most + entering.ahead[-1] :]
    rows[:], total[:], tile[:], sums[s, column : column + columns] = 0.0, 0.0, 0.0, 0.0
    for b in range(blocks[s], blocks[s + 1]):
        start, here = b * most, min(most, carried.shape[0] - b * most)
        for i in range(here):
            for k in range(columns):
                tile[i, k] = carried[start + i, chosen[column + k]]
        if leaving.groups.shape[0]:
            for i in range(here):
                for k in range(width):
                    image[i, k] = everybody[column + k] if k < columns else 0.0
            _forward_block(form, leaving, b, 1, right, scale, column, values, held, image[:here], lanes)
            _take_covariates(tile[:here], image, people[start : start + here], own, covered, explained, places, lanes)
            for i in range(here):
                for k in range(columns):
                    carried[start + i, chosen[column + k]] = tile[i, k]
        for i in range(here):
            for k in range(columns):
                sums[s, column + k] += tile[i, k]
        for g in range(entering.groups.shape[0]):
            _back_block(form, entering, g, b, (), tile[:here], held, rows[entering.ahead[entering.start[g]] :], total[g * GROUP :], lanes)
    into = found[s * records : (s + 1) * records]
    into[:] = 0.0
    for g in range(entering.groups.shape[0]):
        for j in range(GROUP):
            if entering.mine[g, j] >= 0:
                _put(into, entering.mine[g, j], 1.0, total, g * GROUP + j, lanes)
    for r in range(entering.runs.shape[0]):
        _add_run(form, entering.runs[r], (), rows, entering.ahead[r], entering.slot[r], into, lanes)


@compiled(nogil=True)
def _hand_over_task(form, leaving, right, lift, scale, entering, shift, factor, task, blocks, column, carried, chosen, people, which, along, values, everybody, room, sums, found, out, lanes):
    """``task``: the values of a leaving run, behind all those what everybody gets from the leaving records, then a stretch of people, and at last ``RUN`` products of all people."""
    runs, stretches, records = leaving.runs.shape[0], blocks.shape[0] - 1, shift.shape[0]
    after = task - runs - 1 - stretches
    if task < runs:
        _run_values(form, leaving, task, 1, right, scale, column, values, lanes)
    elif task == runs:
        for variant in range(right.shape[0]):
            for k in range(column, min(column + len(lanes), chosen.shape[0])):
                everybody[k] += lift[variant] * scale[variant] * right[variant, k]
    elif after < 0:
        _hand_over_people(form, leaving, right, scale, entering, task - runs - 1, blocks, column, carried, chosen, people, which, along, values, everybody, room, sums, found, lanes)
    else:
        whole = np.zeros(chosen.shape[0])
        for s in range(stretches):
            for k in range(column, min(column + len(lanes), chosen.shape[0])):
                whole[k] += sums[s, k]
        for variant in range(after * RUN, min(records, (after + 1) * RUN)):
            _add_stretches(found, records, variant, lanes)
            _back_out(shift, factor, column, variant, found, variant, whole, out, lanes)


@compiled(parallel=True, nogil=True)
def _hand_over(form, leaving, right, lift, scale, entering, shift, factor, blocks, wide, carried, chosen, people, which, along, values, everybody, room, sums, found, out, threads):
    """``handed_over`` from one start of the threads."""
    tiles, stretches, records, rows = wide.shape[0], blocks.shape[0] - 1, shift.shape[0], leaving.ahead[-1]
    first = leaving.runs.shape[0] + 1
    ends, each = np.array([first, first + stretches, first + stretches - (-records // RUN)]) * tiles, room.shape[0] // threads
    desks = each // np.max(wide[:, 1])
    taken, ended = np.zeros((ends.shape[0], threads * _LINE), np.int64), np.zeros(_LINE, np.int64)
    for thread in numba.prange(threads):
        while True:
            task = _next_in_order(taken, ended, ends, np.int64(thread))
            if task < 0:
                break
            column, width = wide[task % tiles, 0], wide[task % tiles, 1]
            last, desk = column + width, room[np.int64(thread) * each :]
            of_runs, desk, of_people = values[column * rows : last * rows], desk[: desks * width], found[column * stretches * records : last * stretches * records]
            if width == len(_L64):
                _hand_over_task(
                    form, leaving, right, lift, scale, entering, shift, factor, task // tiles, blocks, column, carried, chosen, people, which, along, of_runs.reshape((rows, len(_L64))), everybody,
                    desk.reshape((desks, len(_L64))), sums, of_people.reshape((stretches * records, len(_L64))), out, _L64,
                )
            elif width == len(_L32):
                _hand_over_task(
                    form, leaving, right, lift, scale, entering, shift, factor, task // tiles, blocks, column, carried, chosen, people, which, along, of_runs.reshape((rows, len(_L32))), everybody,
                    desk.reshape((desks, len(_L32))), sums, of_people.reshape((stretches * records, len(_L32))), out, _L32,
                )
            elif width == len(_L16):
                _hand_over_task(
                    form, leaving, right, lift, scale, entering, shift, factor, task // tiles, blocks, column, carried, chosen, people, which, along, of_runs.reshape((rows, len(_L16))), everybody,
                    desk.reshape((desks, len(_L16))), sums, of_people.reshape((stretches * records, len(_L16))), out, _L16,
                )
            elif width == len(_L8):
                _hand_over_task(
                    form, leaving, right, lift, scale, entering, shift, factor, task // tiles, blocks, column, carried, chosen, people, which, along, of_runs.reshape((rows, len(_L8))), everybody,
                    desk.reshape((desks, len(_L8))), sums, of_people.reshape((stretches * records, len(_L8))), out, _L8,
                )
            elif width == len(_L4):
                _hand_over_task(
                    form, leaving, right, lift, scale, entering, shift, factor, task // tiles, blocks, column, carried, chosen, people, which, along, of_runs.reshape((rows, len(_L4))), everybody,
                    desk.reshape((desks, len(_L4))), sums, of_people.reshape((stretches * records, len(_L4))), out, _L4,
                )
            else:
                _hand_over_task(
                    form, leaving, right, lift, scale, entering, shift, factor, task // tiles, blocks, column, carried, chosen, people, which, along, of_runs.reshape((rows, 1)), everybody,
                    desk.reshape((desks, 1)), sums, of_people.reshape((stretches * records, 1)), out, _L1,
                )
            add(ended, 0, 1)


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
def _standardize(form, place, means, scales, out):
    """out[r] = the standardized genotypes of record place[r]."""
    for r in numba.prange(place.shape[0]):
        row = stretch(form, place[r], 0, out.shape[1], np.empty(out.shape[1], np.int8))
        for i in range(out.shape[1]):
            out[r, i] = (np.float64(row[i]) - means[r]) / scales[r]


def _asked(broker: MemoryBroker | None, size: int) -> Lease | None:
    """The ledger's lease for ``size`` numbers, where there is a ledger."""
    return None if broker is None else broker.reserve(HOST, np.dtype(np.float64).itemsize * size, "the sums over people who share genotypes")


class _Kept:
    """Room for the sums of the products with some genotypes, the same in every product: the system clears new memory slowly. Several threads may have it at
    once, for a kernel fills and reads it in one go, and the kernels run one at a time (``launch``). It grows to what they need, and its lease on the ledger of
    the fit that uses it ends when the genotypes and the last such thread have let it go."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.ledger: MemoryBroker | None = None
        self.numbers: NDArray[np.float64] = np.empty(0)

    def of(self, size: int, broker: MemoryBroker | None) -> NDArray[np.float64]:
        """At least ``size`` numbers. The lock is held until the caller has them: another thread may be about to put larger ones in their place."""
        with self.lock:
            ledger = self.ledger if broker is None else broker
            if size > self.numbers.size or ledger is not self.ledger:
                size, self.numbers = max(size, self.numbers.size), np.empty(0)  # the old room goes first
                numbers = np.empty(size)  # takes no memory before the kernels write to it
                lease = _asked(ledger, size)
                if lease is not None:
                    lease.release_with(numbers)
                self.numbers, self.ledger = numbers, ledger
            return self.numbers


def sums_bytes(people: int, columns: int) -> int:
    """The most that the sums of a product with ``columns`` take beside its operands (``SharedRows._turns``)."""
    return np.dtype(np.float64).itemsize * max(people * columns, max(people, _ROOM) * _WIDTHS[0])


_kept: WeakKeyDictionary[SharedCodes, _Kept] = WeakKeyDictionary()


@contextmanager
def _scratch(codes: SharedCodes, size: int) -> Iterator[NDArray[np.float64]]:
    """Room for ``size`` numbers in a product with ``codes``: what is kept for them, or new memory for more than a tile's."""
    broker = current_broker()
    if size <= _ROOM * _WIDTHS[0]:
        yield _kept.setdefault(codes, _Kept()).of(size, broker)
    else:
        with _asked(broker, size) or nullcontext():
            yield np.empty(size)


class SharedRows:
    """The products of the records ``place`` of ``codes`` with their standardized genotypes x = (s - mean) / scale, for the signed codes s [p, n]: a
    block's products on the host. All sums have an order that depends neither on the threads nor on the columns beside one, and are fp64 unless a caller asks for fp32."""

    def __init__(self, codes: SharedCodes, place: NDArray[np.int64], means: NDArray[np.float64], scales: NDArray[np.float64]) -> None:
        if place.shape != means.shape:
            raise ValueError(f"{means.shape[0]} variants need a record each, not {place.shape[0]}")
        self.packed, self.place, self.means, self.scales = codes, place, means, scales
        self.samples, self.size = codes.people, place.size * codes.people
        self._form = codes.arrays

    @cached_property
    def _part(self) -> Any:
        """Where the records are in the codes. It is looked for at the first product: a read that only takes some of a block's records from here never needs the block's."""
        return _part(self._form, self.place)

    @cached_property
    def shift(self) -> NDArray[np.float64]:
        """How far each record's commonest code is from its mean, asked for as late."""
        return self._form.base[self.place] - self.means

    @staticmethod
    def _operand(values: Any, rows: int, kind: type[np.floating] = np.float64) -> NDArray[Any]:
        """``values`` as ``kind`` [rows, K]; the kernels do not check their bounds."""
        operand = np.ascontiguousarray(values, dtype=kind)
        if operand.ndim != 2 or operand.shape[0] != rows:
            raise ValueError(f"the operand must be [{rows}, K]")
        return operand

    @staticmethod
    def _tiles(columns: int) -> NDArray[np.int64]:
        """The first column and the lanes of each tile. A tile takes less time than two of half its lanes, so each is the narrowest that holds all columns left."""
        tiles, column = [], 0
        while column < columns:
            width = min((width for width in _WIDTHS if width >= columns - column), default=_WIDTHS[0])
            tiles.append((column, width))
            column += width
        return np.reshape(tiles, (-1, 2)).astype(np.int64)

    def _turns(self, columns: int) -> Iterator[tuple[Part, NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]]:
        """What goes together in a product: some of the groups, the ``stretches`` of people, some tiles of columns, and the place of each tile's sums. Those take
        no more room than the people's ``columns``, or ``_ROOM`` rows of one tile where that is more. Groups and people are cut in a way that depends on the
        records and the people alone, so the bits do too."""
        part, tiles, room = self._part, self._tiles(columns), max(self.samples, _ROOM)
        ahead, first = part.ahead[part.start] + GROUP * np.arange(part.start.size), 0
        while first < part.groups.size:
            last = max(first + 1, int(np.searchsorted(ahead, ahead[first] + room, side="right")) - 1)
            start, rows = part.start[first : last + 1], int(ahead[last] - ahead[first])
            runs, before = slice(start[0], start[-1]), part.ahead[start[0] : start[-1] + 1]
            own = Part(part.groups[first:last], part.mine[first:last], start - start[0], part.runs[runs], part.slot[runs], before - before[0])
            stretches = min(self._form.counts.shape[1], -(-_TASKS // (last - first)), max(1, room // rows))
            together = max(1, max(self.samples * columns, _ROOM * _WIDTHS[0]) // (rows * stretches * _WIDTHS[0]))
            for tile in range(0, tiles.shape[0], together):
                wide = tiles[tile : tile + together]
                yield own, np.linspace(0, self._form.counts.shape[1], stretches + 1).astype(np.int64), wide, np.cumsum([0, *(rows * stretches * wide[:, 1])])
            first = last

    def _counted(
        self, left: NDArray[np.float64], shift: NDArray[np.float64], factor: NDArray[np.float64], whole: NDArray[np.float64] | None = None, raised: tuple[NDArray[Any], ...] = (),
    ) -> NDArray[np.float64]:
        """(c + shift) * factor, for the codes c counted from each variant's base: the products with ``left`` [p, K], whose columns' sums are ``whole``, or with those of its columns that are ``raised`` (``_back``)."""
        columns = raised[0].size if raised else left.shape[1]
        out, turns = np.empty((self.means.shape[0], columns)), list(self._turns(columns))
        with workers_for(self.size * columns), _scratch(self.packed, max((int(at[-1]) for *_turn, at in turns), default=0)) as scratch:
            whole = column_sums(left) if whole is None else whole
            for part, stretches, wide, at in turns:
                launch(_back, self._form, part, raised, left, shift, factor, stretches, wide, at, scratch.view(left.dtype), whole, out, numba.get_num_threads())
        return out

    def _spread(self, right: NDArray[np.float64], power: int, shift: NDArray[np.float64], factor: NDArray[np.float64], image: NDArray[np.float64]) -> None:
        """image += ((c + shift) * factor) right, for the ``power`` c of the codes counted from each variant's base."""
        turns = list(self._turns(right.shape[1]))
        with workers_for(self.size * right.shape[1]), _scratch(self.packed, max((int(at[-1]) for *_turn, at in turns), default=0)) as values:
            for part, _stretches, wide, at in turns:
                launch(_forward, self._form, part, power, right, shift, factor, wide, at, values.view(image.dtype), image, numba.get_num_threads())

    def back(self, left: Any, whole: NDArray[np.float64] | None = None, kind: type[np.floating] = np.float64) -> NDArray[np.float64]:
        """X' left [p, K] for left [n, K], added up in the precision ``kind``, and ``whole`` its columns' sums where the caller has them."""
        return self._counted(self._operand(left, self.samples, kind), self.shift, 1.0 / self.scales, whole)

    def back_squared(self, weights: Any) -> NDArray[np.float64]:
        """(X * X)' weights [p, K] for weights [n, K]."""
        operand = self._operand(weights, self.samples)
        return self.back_and_squared(operand, operand.shape[1])[1]

    def back_and_squared(self, left: Any, count: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """X' left [p, K] for left [n, K] and (X * X)' times its first ``count`` columns, in one pass over the genotypes; (c + shift)^2 = c^2 + 2 shift (c + shift / 2)."""
        left = self._operand(left, self.samples)
        columns, whole = left.shape[1], column_sums(left)
        found = self.back_powers(left, np.append(np.arange(columns), np.arange(count)), np.repeat([1, 2], [columns, count]))
        shift, factor = self.shift[:, None], 1.0 / np.square(self.scales)[:, None]
        squared = found[:, columns:] * factor + (found[:, :count] + shift / 2.0 * whole[:count]) * (2.0 * shift * factor)
        return (found[:, :columns] + shift * whole) * (1.0 / self.scales)[:, None], squared

    def back_powers(self, left: Any, chosen: Any, powers: Any) -> NDArray[np.float64]:
        """C' left [p, K], for each of K results with its ``chosen`` column of ``left`` [n, columns] and with C to its one of the ``powers``, 1 to 4: the codes as they are counted here, from each variant's
        commonest one, which lies ``shift`` above its mean. A pass over the genotypes costs far more than a column in it, so what is wanted of a block's people belongs into one."""
        operand, chosen, powers = self._operand(left, self.samples), np.asarray(chosen, dtype=np.int64), np.asarray(powers, dtype=np.int64)
        if chosen.ndim != 1 or chosen.shape != powers.shape or not np.isin(chosen, np.arange(operand.shape[1])).all() or not np.isin(powers, (1, 2, 3, 4)).all():
            raise ValueError(f"each result needs one of the {operand.shape[1]} columns and a power from 1 to 4, not {chosen} and {powers}")
        lanes = int(self._tiles(powers.size)[:, 1].sum())
        return self._counted(operand, np.zeros(self.means.shape[0]), np.ones(self.means.shape[0]), np.zeros(powers.size), (chosen, _by_lane(powers, lanes)))

    def accumulate(self, right: Any, image: NDArray[Any]) -> None:
        """image [n, K] += X right for right [p, K], in the image's precision."""
        operand = self._operand(right, self.means.shape[0])
        if image.shape != (self.samples, operand.shape[1]):
            raise ValueError(f"image must be [{self.samples}, {operand.shape[1]}]")
        self._spread(operand, 1, self.shift, 1.0 / self.scales, image)

    def row_squares(self, weights: Any) -> NDArray[np.float64]:
        """(X * X) weights [n] for weights [p]."""
        operand, factor, image = self._operand(np.reshape(weights, (-1, 1)), self.means.shape[0]), 1.0 / np.square(self.scales), np.zeros((self.samples, 1))
        self._spread(operand, 2, 0.0 * factor, factor, image)
        self._spread(operand, 1, self.shift / 2.0, 2.0 * self.shift * factor, image)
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


def _nobody(rows: SharedRows) -> Part:
    """None of the records that ``rows``' genotypes hold."""
    return _part(rows._form, np.zeros(0, dtype=np.int64))


def handed_over(
    leaving: SharedRows | None, steps: NDArray[np.float64], entering: SharedRows | None, carried: NDArray[np.float32], chosen: NDArray[np.int64], people: NDArray[np.float32], which: NDArray[np.int64],
    along: NDArray[np.float32],
) -> NDArray[np.float64]:
    """One pass over the people: carried -= w (X ``steps``) - F ``along`` for the records that are ``leaving``, and what comes back is Y' carried for the ``entering`` ones [records, K], or None of either.
    ``carried`` [n, columns] has the K ``chosen`` columns among others. Column k is of the trait ``which`` [column]: ``people`` [n, trait, 0] is w, and behind it F, the covariates' directions as they are taken off."""
    known = entering if leaving is None else leaving
    if known is None or leaving is not None and entering is not None and leaving.packed is not entering.packed:
        raise ValueError("a pass over the people is for records of the same genotypes")
    nothing, none = _nobody(known), np.zeros(0)
    of_leaving, lift, scale = (nothing, none, none) if leaving is None else (leaving._part, leaving.shift, 1.0 / leaving.scales)
    of_entering, shift, factor = (nothing, none, none) if entering is None else (entering._part, entering.shift, 1.0 / entering.scales)
    steps = SharedRows._operand(steps, scale.size)
    if carried.shape[0] != known.samples or people.shape[0] != known.samples or steps.shape[1] != chosen.size or along.shape != (people.shape[2] - 1, chosen.size):
        raise ValueError(f"{carried.shape}, {people.shape}, {steps.shape} and {along.shape} don't fit {chosen.size} columns of {known.samples} people")
    wide, threads, form = SharedRows._tiles(chosen.size), numba.get_num_threads(), known._form
    lanes, blocks = int(wide[-1].sum()), form.counts.shape[1]
    stretches = np.linspace(0, blocks, min(blocks, _STRETCHES) + 1).astype(np.int64)
    # What the leaving runs' rows are worth, what each thread works on, and what each stretch adds to the products.
    of_runs, desk = lanes * int(of_leaving.ahead[-1]), int(wide[:, 1].max()) * (3 * form.people + int(of_entering.ahead[-1]) + of_entering.groups.size * GROUP)
    out, whole, sums = np.empty((factor.size, chosen.size)), np.zeros(chosen.size), np.zeros((stretches.size - 1, chosen.size))
    singles = np.dtype(np.float64).itemsize // np.dtype(np.float32).itemsize
    with workers_for(known.samples * (scale.size + factor.size) * chosen.size):
        # Kept whatever its size: every piece of a read asks for the same.
        size = -(-(of_runs + threads * desk + lanes * (stretches.size - 1) * factor.size) // singles)
        threads, room = numba.get_num_threads(), _kept.setdefault(known.packed, _Kept()).of(size, current_broker()).view(np.float32)
        values, desks, found = room[:of_runs], room[of_runs : of_runs + threads * desk], room[of_runs + threads * desk :]
        launch(
            _hand_over, form, of_leaving, steps, lift, scale, of_entering, shift, factor, stretches, wide, carried, chosen, people, which, along, values, whole, desks, sums,
            found[: lanes * (stretches.size - 1) * factor.size], out, threads,
        )
    return out
