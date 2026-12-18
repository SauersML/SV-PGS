"""The products of records with one another, and so their covariances, from genotypes held by what people share (``shared_codes``), in whole numbers.

S S' is a sum over people: person i adds s_ji to record j times their line s_.i of all the records' codes. A run's few rows share these additions. So
the lines of a block of people are added up by row, those sums by the rows of its parts, and only these are multiplied by the parts' small tables. Every
entry of a list adds its person's line once more, times how far their code lies from the record's rule. Only the records held as their codes are multiplied
with one another person by person.

People may count by a share of their own, a whole number. S W S' takes the lines times these over 127, rounded once to whole numbers of 14 bits (``_weigh``), and the s_ji as they are. A whole genotype's
code is -127, 0 or 127, so its line is whole: among whole genotypes S W S' is exact, and no direction has less than no variance. A code between is off by less than one part in 16,383 of what a person can
count, by chance and both signs alike. People without a share are passed over: only the others of a block, ``chosen``, have a line. What 32 bits hold is carried over whenever the next block's shares
could overflow it.

The lines are cut into slices of ``WIDE`` columns, so that a slice of a block's lines and the sums of it stay in a core's second-level cache. A run lies in one
slice, and only the slices from its own on are made: the rest of S S' is their mirror image. So the records in lists alone come first. A rare one's few
people give its products with all the others, and the runs, which take every person, have only one another left."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import Future
from typing import Any, NamedTuple

import numpy as np
from llvmlite import ir
from numba.core import cgutils, types
from numba.extending import intrinsic
from numba.np import arrayobj
from numpy.typing import NDArray

from sv_pgs.code_arrays import MAXIMUM_CODE
from sv_pgs.compiled import compiled
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.host_kernels import all_workers, each_alone
from sv_pgs.memory_broker import begin
from sv_pgs.shared_codes import _COPIES, _ROWS_OF_A_BLOCK, GROUP, PART, PARTS, PEOPLE, RUN, SIGNED_CODE_OFFSET
from sv_pgs.shared_rows import SharedRows, _away

WIDE = PARTS * 2 * RUN
"""The columns of a slice: the codes of a block's people there take 256 kB, and so do 256 rows' sums."""
_MOST = np.iinfo(np.int32).max // ((MAXIMUM_CODE - SIGNED_CODE_OFFSET) ** 2 * PEOPLE)
"""The blocks of people whose products 32 bits hold, whatever their codes."""
_FULL = np.iinfo(np.int16).max // (MAXIMUM_CODE - SIGNED_CODE_OFFSET)
"""The people whose codes 16 bits add up, whatever they are."""

DIGIT = MAXIMUM_CODE - SIGNED_CODE_OFFSET
"""The largest signed code, that of a whole genotype: times a share over this it is a whole number."""
_BITS = 7  # half of a line's 14, so that either half has 8 with its sign
_UPPER = 1 << _BITS
WHOLE = _UPPER * DIGIT + _UPPER // 2 - 1
"""The share of a person who counts in full: the largest number whose upper bits, rounded, are 127 and whose rest is below 64. So the products of a block of people have 32 bits with their signs, and those of either
half of a line the 24 that single precision holds."""
_CARRY = np.iinfo(np.uint16).bits
"""What is carried over counts in units of so many bits."""
_ROOM = (np.iinfo(np.int32).max - np.iinfo(np.uint16).max) // DIGIT
"""The shares that may come together before the products with their lines have to be carried over."""

# The golden section (sqrt(5) - 1) / 2, whose multiples lie most evenly between 0 and 1 (Knuth, The Art of Computer Programming, volume 3, section 6.4).
_NEXT = round(DIGIT * (np.sqrt(5.0) - 1.0) / 2.0)
"""From one person's offset to the next: the golden section of ``DIGIT``, which spreads those of any people who come after each other evenly. ``DIGIT`` is a prime, so all are used."""


_TOGETHER = 64
"""The columns whose sums a loop over people holds in registers at a time."""


def _sum_of(sign, by_factor):
    """An intrinsic for target[t] += or -= the sum of source[places[e]], times ``factors``[e] if ``by_factor``, for e from ``first`` to before ``last``, in all ``WIDE`` columns. The sums stay in
    registers, as numbers of the kind of ``held``: by itself the compiler reads and writes the target for each row, since it can't know that the rows lie apart."""

    def rows(_context, target, t, source, places, factors, first, last, held):
        def generated(context, builder, signature, arguments):
            (into, of_into), (at, _), (out_of, of_rows), (those, of_those), (times, of_times), (begin, _), (end, _), _held = zip(arguments, signature.args)
            wide, one, bytes_of = ir.VectorType(context.get_value_type(held), _TOGETHER), ir.IntType(types.int32.bitwidth), lambda kind: kind.dtype.bitwidth // types.int8.bitwidth

            def place_of(kind, array, *where):
                return cgutils.get_item_pointer(context, builder, kind, arrayobj.make_array(kind)(context, builder, array), where)

            def vector(kind, array, *where):
                return builder.bitcast(place_of(kind, array, *where), ir.VectorType(context.get_value_type(kind.dtype), _TOGETHER).as_pointer())

            def widened(values, kind):
                return values if values.type == kind else builder.sext(values, kind)

            total = cgutils.alloca_once(builder, wide)
            with cgutils.for_range(builder, context.get_constant(types.intp, WIDE // _TOGETHER)) as columns:
                column = builder.mul(columns.index, context.get_constant(types.intp, _TOGETHER))
                builder.store(ir.Constant(wide, None), total)
                with cgutils.for_range(builder, builder.sub(end, begin)) as each:
                    entry = builder.add(begin, each.index)
                    row = context.cast(builder, builder.load(place_of(of_those, those, entry)), of_those.dtype, types.intp)
                    term = widened(builder.load(vector(of_rows, out_of, row, column), align=bytes_of(of_rows)), wide)
                    if by_factor:
                        factor = context.cast(builder, builder.load(place_of(of_times, times, entry)), of_times.dtype, held)
                        nothing = ir.Constant(wide, ir.Undefined)
                        term = builder.mul(term, builder.shuffle_vector(builder.insert_element(nothing, factor, ir.Constant(one, 0)), nothing, ir.Constant(ir.VectorType(one, _TOGETHER), [0] * _TOGETHER)))
                    builder.store(builder.add(builder.load(total), term), total)
                goal, size = vector(of_into, into, at, column), bytes_of(of_into)
                old = builder.load(goal, align=size)
                builder.store((builder.add if sign > 0 else builder.sub)(old, widened(builder.load(total), old.type)), goal, align=size)
            return context.get_dummy_value()

        return types.void(target, types.intp, source, places, factors, types.intp, types.intp, held), generated

    return rows


_add_rows, _take_rows, _add_rows_times = intrinsic(_sum_of(1, False)), intrinsic(_sum_of(-1, False)), intrinsic(_sum_of(1, True))


class _Columns(NamedTuple):
    """The records of a product, as the kernel takes them: which these are, and where each has its ``column`` in the lines and each run its ``first`` one. ``shared`` of the ``slices`` come before those of the
    records held as their codes."""

    place: Any
    column: Any
    first: Any
    shared: int
    slices: int


def _columns(rows: SharedRows) -> _Columns:
    """Those of ``rows``.

    A run's columns are written with ``RUN`` codes at once, whatever it has of them here, so what comes next in its slice is written later."""
    form, part = rows.packed.arrays, rows._part
    alone, held = np.flatnonzero((form.seat[rows.place] < 0) & (form.line[rows.place] < 0)), np.flatnonzero(form.line[rows.place] >= 0)
    column, first, at = np.empty(rows.place.size, np.int64), np.empty(part.runs.size, np.int64), alone.size
    column[alone] = np.arange(alone.size)
    for run, slot in enumerate(part.slot):
        own = slot[slot >= 0]
        if at % WIDE + own.size > WIDE:
            at += -at % WIDE
        first[run], column[own] = at, at + np.arange(own.size)
        at += own.size
    shared = -(-at // WIDE)
    column[held] = shared * WIDE + np.arange(held.size)
    return _Columns(rows.place, column, first, shared, shared + -(-held.size // WIDE))


class _Order(NamedTuple):
    """How a block's people and rows go together in each run, the same for every slice of the lines: arrays with an axis for the runs first."""

    people: Any
    """[runs, people]: the chosen ones, row after row,"""
    ends: Any
    """[runs, rows + 1]: where each row's begin. A row that nobody asks for has none."""
    rows: Any
    """[runs, ``PARTS``, rows]: the rows with one of a part's own rows after those with another,"""
    parts: Any
    """[runs, ``PARTS``, rows + 1]: where those of each begin,"""
    found: Any
    """[runs, ``PARTS``] of so many. The first is the one that most people have: it is not asked for."""
    more: Any
    """[runs, ``RUN``, 2 rows]: which of these a record has more copies in than in the first, once for each,"""
    turn: Any
    """[runs, ``RUN``]: up to here, and"""
    less: Any
    """[runs, ``RUN``]: from there up to here in which it has fewer"""
    copies: Any
    """[runs, ``RUN``]: its copies in the first one, less one"""


@compiled(nogil=True)
def _order(runs, people):
    rows = _ROWS_OF_A_BLOCK
    return _Order(
        np.empty((runs, people), np.uint16), np.empty((runs, rows + 1), np.int64), np.empty((runs, PARTS, rows), np.uint16), np.empty((runs, PARTS, rows + 1), np.int64),
        np.empty((runs, PARTS), np.int64), np.empty((runs, RUN, 2 * rows), np.uint16), np.empty((runs, RUN), np.int64), np.empty((runs, RUN), np.int64), np.empty((runs, RUN), np.int32),
    )


@compiled(nogil=True)
def _put_in_order(form, part, b, chosen, seat, order):
    """The ``order`` of a block's ``chosen`` people. ``seat`` [rows of a part's table] is -1 everywhere, before and after."""
    count, own, which = np.empty(_ROWS_OF_A_BLOCK, np.int64), np.empty((PARTS, _ROWS_OF_A_BLOCK), np.int64), np.empty(_ROWS_OF_A_BLOCK, np.int64)
    asked, among, at = np.empty(_ROWS_OF_A_BLOCK, np.bool_), np.empty(_ROWS_OF_A_BLOCK, np.int64), np.empty(_ROWS_OF_A_BLOCK, np.int64)
    for r in range(part.runs.shape[0]):
        u = part.runs[r]
        here, near = form.rows[form.spot[u, b] : form.spot[u, b + 1]], form.near[u, b * form.people : (b + 1) * form.people]
        rows = here.shape[0]
        count[:rows], asked[:rows] = 0, False
        for i in range(chosen.shape[0]):
            count[np.int64(near[chosen[i]])] += 1
        for q in range(PARTS):
            found, slot = 0, part.slot[r, q * PART : (q + 1) * PART]
            order.found[r, q] = 0
            if slot.max() < 0:
                continue
            for t in range(rows):
                if count[t] > 0:
                    row = np.int64(form.split[form.first[u] + np.int64(here[t]), q])
                    if seat[row] < 0:
                        seat[row], which[found], among[found] = found, row, 0
                        found += 1
                    own[q, t] = seat[row]
                    among[seat[row]] += count[t]
            for p in range(found):
                seat[which[p]] = -1
            # The one that most people have comes first.
            most = 0
            for p in range(found):
                most = p if among[p] > among[most] else most
            which[0], which[most] = which[most], which[0]
            at[:found] = 0
            for t in range(rows):
                if count[t] > 0:
                    own[q, t] = 0 if own[q, t] == most else most if own[q, t] == 0 else own[q, t]
                    at[own[q, t]] += 1
                    asked[t] = asked[t] or own[q, t] > 0
            total = 0
            for p in range(found):
                order.parts[r, q, p] = total
                total, at[p] = total + at[p], total
            order.parts[r, q, found], order.found[r, q] = total, found
            for t in range(rows):
                if count[t] > 0:
                    order.rows[r, q, at[own[q, t]]] = t
                    at[own[q, t]] += 1
            for j in range(PART):
                if slot[j] >= 0:
                    table, s, turn = form.few[u], q * PART + j, 0
                    copies = np.int64(form.table[table + which[0], j]) // CODES_PER_DOSAGE
                    order.copies[r, s] = copies
                    for sign in (1, -1):
                        for p in range(1, found):
                            for _copy in range(sign * (np.int64(form.table[table + which[p], j]) // CODES_PER_DOSAGE - copies)):
                                order.more[r, s, turn] = p
                                turn += 1
                        if sign > 0:
                            order.turn[r, s] = turn
                    order.less[r, s] = turn
        total = 0
        for t in range(rows):
            order.ends[r, t] = at[t] = total
            total += count[t] if asked[t] else 0
        order.ends[r, rows:] = total
        for i in range(chosen.shape[0]):
            t = np.int64(near[chosen[i]])
            if asked[t]:
                order.people[r, at[t]] = i
                at[t] += 1


@compiled(nogil=True)
def _write_runs(form, part, first, b, chosen, lines):
    """The codes of a block's ``chosen`` people in the columns of the runs, by the runs' rules. All of a run's ``RUN`` codes are written at once, whatever it has of them here, so what comes next in
    its slice is written later."""
    start, own, column, codes = b * form.people, np.zeros((_ROWS_OF_A_BLOCK, RUN), np.int8), np.empty(RUN, np.int64), np.empty(RUN, np.int8)
    for r in range(first.shape[0]):
        u, held = part.runs[r], 0
        here, near = form.rows[form.spot[u, b] : form.spot[u, b + 1]], form.near[u, start : start + form.people]
        for s in range(RUN):
            if part.slot[r, s] >= 0:
                column[held] = s
                held += 1
        for t in range(here.shape[0]):
            row = form.first[u] + np.int64(here[t])
            for q in range(PARTS):
                table = form.few[u] + np.int64(form.split[row, q])
                for j in range(PART):
                    codes[q * PART + j] = form.table[table, j]
            if held == RUN:
                for k in range(RUN):
                    own[t, k] = codes[k]
            else:
                for k in range(held):
                    own[t, k] = codes[column[k]]
        tile, at = lines[first[r] // WIDE], first[r] % WIDE
        for i in range(chosen.shape[0]):
            row = np.int64(near[chosen[i]])
            for k in range(RUN):
                tile[i, at + k] = own[row, k]


@compiled(nogil=True)
def _write_lists(form, part, column, b, chosen, line_of, lines, whose, away, ends):
    """The codes that the lists of a block hold, over what the rules say, and those of the records held as their codes. ``line_of`` [people of a block]: -1 for one who isn't ``chosen``. The entries of
    those who are: ``whose`` line and how far it is ``away`` from the rule, up to ``ends`` [records + 1] for each record."""
    start, held, seen = b * form.people, 0, 0
    ends[0] = 0
    for g in range(part.groups.shape[0]):
        low, e = part.groups[g] * GROUP, form.begin[part.groups[g], b]
        for j in range(GROUP):
            end, variant = e + np.int64(form.counts[part.groups[g], b, j]), part.mine[g, j]
            if variant >= 0:
                tile, at = lines[column[variant] // WIDE], column[variant] % WIDE
                if form.line[low + j] >= 0:
                    codes = form.plain[form.line[low + j], start : start + form.people]
                    for i in range(chosen.shape[0]):
                        tile[i, at] = codes[chosen[i]]
                for entry in range(e, end):
                    i = line_of[np.int64(form.person[entry])]
                    if i >= 0:
                        tile[i, at] = form.code[entry]
                        whose[held], away[held] = i, _away(np.int64(form.code[entry]), form.in_run[low + j], form.base[low + j], 1)
                        held += 1
                seen += 1
                ends[seen] = held
            e = end


@compiled(nogil=True)
def _weigh(tile, shares, first, chosen, into):
    """The lines ``tile`` of the ``chosen`` people of a block, whose first is ``first``, times their ``shares`` over ``DIGIT``, in 16 bits. They are rounded
    from an offset of each person's own, on average over people to what they were, and with either sign alike. Single precision leaves less than a thousandth of a unit in a number below 2^14, and no line is
    nearer than half a 127th to where its rounding changes: so whole genotypes are exact."""
    for i in range(tile.shape[0]):
        person = first + chosen[i]
        share, offset = np.float32(shares[person]), np.float32((person * _NEXT % DIGIT - DIGIT // 2) / DIGIT)
        for k in range(WIDE):
            code = np.float32(tile[i, k])
            line = np.int32(np.rint(abs(code) * share / np.float32(DIGIT) + offset))
            into[i, k] = line if code >= 0 else -line


@compiled(nogil=True)
def _add_people(target, t, tile, people, first, last):
    """target[t] += the lines ``tile`` of ``people`` from ``first`` to before ``last``: codes as such 16 bits at a time, as many as these hold, lines with weights in 32, which hold a whole block."""
    if tile.itemsize == 1:
        for start in range(first, last, _FULL):
            _add_rows(target, t, tile, people, people, start, min(start + _FULL, last), np.int16(0))
    else:
        _add_rows(target, t, tile, people, people, first, last, np.int32(0))


@compiled(nogil=True)
def _add_run(order, slot, r, tile, every, held, few, total, target):
    """target[the run's own columns] += their codes, by the run's rule, times the lines of a block's people in one slice (``tile``), whose sum is ``every``. Every record has its copies in the row that most
    people have times that, and what the others have more or less. ``held`` and ``few`` [rows of a block, ``WIDE``]: the lines' sums by the run's rows and by those of a part."""
    column = 0
    for t in range(_ROWS_OF_A_BLOCK):
        first, last = order.ends[r, t], order.ends[r, t + 1]
        if first < last:
            held[t] = 0
            _add_people(held, t, tile, order.people[r], first, last)
        if last == order.ends[r, _ROWS_OF_A_BLOCK]:
            break
    for q in range(PARTS):
        for p in range(1, order.found[r, q]):
            few[p] = 0
            _add_rows(few, p, held, order.rows[r, q], order.rows[r, q], order.parts[r, q, p], order.parts[r, q, p + 1], np.int32(0))
        for s in range(q * PART, (q + 1) * PART):
            if slot[s] >= 0:
                copies = order.copies[r, s]
                for k in range(WIDE):
                    total[0, k] = copies * every[0, k]
                _add_rows(total, 0, few, order.more[r, s], order.more[r, s], 0, order.turn[r, s], np.int32(0))
                _take_rows(total, 0, few, order.more[r, s], order.more[r, s], order.turn[r, s], order.less[r, s], np.int32(0))
                for k in range(WIDE):
                    target[column, k] += np.int32(CODES_PER_DOSAGE) * total[0, k]
                column += 1


@compiled(nogil=True)
def _settle(form, at, lately, near, far, carries):
    """``near`` [columns, ``WIDE``] has the products with one slice of the lines since it was last settled. Here the records that are held in lists alone get their rules' part, times the lines' sums ``lately``. So every
    product is one of whole codes, which 32 bits hold, whatever came to more on the way. If it ``carries``, what is above 16 bits goes into ``far``, in units of these."""
    for variant in range(at.place.shape[0]):
        record, column = at.place[variant], at.column[variant]
        if column < near.shape[0] and form.seat[record] < 0 and form.line[record] < 0:
            for k in range(WIDE):
                near[column, k] += np.int32(np.int64(form.base[record]) * lately[k])
    lately[:] = 0
    if carries:
        for j in range(near.shape[0]):
            for k in range(WIDE):
                far[j, k] += near[j, k] >> np.int32(_CARRY)
                near[j, k] &= np.int32((1 << _CARRY) - 1)


@compiled(nogil=True)
def _add_held(single, tile, halves, heavy, product, target):
    """target[the columns of the records held as their codes] += these, ``single`` [slices, people, ``WIDE``], times the lines ``tile``, in as many ``halves`` as leave whole numbers in single precision."""
    people = tile.shape[0]
    for half in range(halves):
        worth = np.int32(_UPPER if half + 1 < halves else 1)
        for i in range(people):
            for k in range(WIDE):
                line = np.int32(tile[i, k])
                upper = (line + np.int32(_UPPER // 2)) >> np.int32(_BITS)
                heavy[i, k] = np.float32(line if halves == 1 else upper if half == 0 else line - np.int32(_UPPER) * upper)
        for t in range(single.shape[0]):
            # Below 2^24, up to which single precision holds every whole number.
            np.dot(single[t, :people].T, heavy[:people], product)
            for j in range(WIDE):
                for k in range(WIDE):
                    target[t * WIDE + j, k] += worth * np.int32(product[j, k])


@compiled(nogil=True)
def _add_slice(tile, people, s, at, part, order, everybody, records, whose, away, ends, single, heavy, product, held, few, every, total, target):
    """``target`` [columns up to the end of slice ``s``, ``WIDE``] += the codes of a block's ``people`` times their lines ``tile`` in that slice, and ``every`` = the sum of these."""
    every[0] = 0
    _add_people(every, 0, tile, everybody, 0, people)
    for r in range(at.first.shape[0]):
        if at.first[r] // WIDE <= s:
            _add_run(order, part.slot[r], r, tile, every, held, few, total, target[at.first[r] :])
    for j in range(records.shape[0]):
        if ends[j] < ends[j + 1] and records[j] // WIDE <= s:
            _add_rows_times(target, records[j], tile, whose, away, ends[j], ends[j + 1], np.int32(0))
    if s >= at.shared:
        _add_held(single[: s - at.shared + 1], tile[:people], 1 if tile.itemsize == 1 else 2, heavy, product, target[at.shared * WIDE :])


@compiled(nogil=True)
def _cross(form, part, at, shares, first, last, weighed, half, sums):
    """``half`` += the lower triangle of S W S', row after row, for the codes S of the records ``at`` their columns and W the ``shares`` over ``DIGIT`` of the people in the blocks from ``first`` to before ``last``, and ``sums`` += those
    of the lines W S'. ``weighed``: room for a block's lines with their weights, or none where everybody counts in full or not at all."""
    samples, slices, runs, carries = form.near.shape[1], at.slices, part.runs.shape[0], weighed.shape[0] > 0
    begin = np.arange(slices + 1) * np.arange(1, slices + 2) // 2 * WIDE
    near, far = np.zeros((begin[slices], WIDE), np.int32), np.zeros((begin[slices] if carries else 0, WIDE), np.int32)
    lines, whole, lately, rule = np.zeros((slices, form.people, WIDE + RUN), np.int8), np.zeros((slices, WIDE), np.int64), np.zeros((slices, WIDE), np.int64), np.zeros((slices, WIDE + RUN), np.int8)
    held, few, every, total = np.empty((_ROWS_OF_A_BLOCK, WIDE), np.int32), np.empty((_ROWS_OF_A_BLOCK, WIDE), np.int32), np.empty((1, WIDE), np.int32), np.empty((1, WIDE), np.int32)
    single, heavy = np.zeros((slices - at.shared, form.people, WIDE), np.float32), np.zeros((form.people, WIDE), np.float32)
    product, order, seat = np.empty((WIDE, WIDE), np.float32), _order(runs, form.people), np.full(PARTS * _COPIES**PART, -1)
    line_of, places, all_of_them = np.empty(form.people, np.int64), np.empty(form.people, np.int64), np.arange(form.people).astype(np.uint16)
    most, records, ruled, since = 0, np.empty(at.place.shape[0], np.int64), 0, np.int64(0)
    for g in range(part.groups.shape[0]):
        for b in range(first, last):
            most = max(most, np.int64(form.counts[part.groups[g], b].sum()))
    whose, away, ends = np.empty(most * part.groups.shape[0], np.uint16), np.empty(most * part.groups.shape[0], np.int16), np.empty(at.place.shape[0] + 1, np.int64)
    seen = 0
    for g in range(part.groups.shape[0]):
        for j in range(GROUP):
            if part.mine[g, j] >= 0:
                records[seen] = at.column[part.mine[g, j]]
                seen += 1
    for variant in range(at.place.shape[0]):
        record, column = at.place[variant], at.column[variant]
        if form.seat[record] < 0 and form.line[record] < 0:
            rule[column // WIDE, column % WIDE] = form.base[record]
            ruled = max(ruled, column // WIDE + 1)
    for b in range(first, last):
        people, coming = 0, np.int64(0)
        for i in range(min(form.people, samples - b * form.people)):
            line_of[i] = people if shares[b * form.people + i] > 0 else -1
            if line_of[i] >= 0:
                places[people] = i
                people, coming = people + 1, coming + shares[b * form.people + i]
        if people == 0:
            continue
        chosen = places[:people]
        if carries:
            if since + coming > _ROOM:
                for s in range(slices):
                    _settle(form, at, lately[s], near[begin[s] : begin[s + 1]], far[begin[s] : begin[s + 1]], True)
                since = 0
            since += coming
        for s in range(ruled):
            for i in range(people):
                lines[s, i] = rule[s]
        _write_runs(form, part, at.first, b, chosen, lines)
        _write_lists(form, part, at.column, b, chosen, line_of, lines, whose, away, ends)
        _put_in_order(form, part, b, chosen, seat, order)
        for t in range(slices - at.shared):
            for i in range(people):
                for k in range(WIDE):
                    single[t, i, k] = np.float32(lines[at.shared + t, i, k])
        for s in range(slices):
            if carries:
                _weigh(lines[s, :people], shares, b * form.people, chosen, weighed)
                _add_slice(weighed, people, s, at, part, order, all_of_them, records, whose, away, ends, single, heavy, product, held, few, every, total, near[begin[s] : begin[s + 1]])
            else:
                _add_slice(lines[s], people, s, at, part, order, all_of_them, records, whose, away, ends, single, heavy, product, held, few, every, total, near[begin[s] : begin[s + 1]])
            whole[s] += every[0]
            lately[s] += every[0]
    for s in range(slices):
        _settle(form, at, lately[s], near[begin[s] : begin[s + 1]], far[begin[s] : begin[s + 1]], carries)
    record_of = np.full(slices * WIDE, -1)
    for variant in range(at.place.shape[0]):
        record_of[at.column[variant]] = variant
        sums[variant] += np.float64(whole[at.column[variant] // WIDE, at.column[variant] % WIDE])
    for s in range(slices):
        for row in range((s + 1) * WIDE):
            one = record_of[row]
            if one >= 0:
                for k in range(max(row - s * WIDE, 0), WIDE):
                    other = record_of[s * WIDE + k]
                    if other >= 0:
                        low, high, found = min(one, other), max(one, other), np.int64(near[begin[s] + row, k])
                        if carries:
                            found += np.int64(far[begin[s] + row, k]) << _CARRY
                        half[high * (high + 1) // 2 + low] += found


class Crosses(NamedTuple):
    """S W S' for the signed codes S of some records and the people's weights W, and what the records' covariances take beside it (``covariance``). Where all count in full or not at all, W is 1 or 0. Else it is
    their shares over ``DIGIT``, so that all of this is in whole numbers. A correlation is the same in either unit."""

    half: Any
    """The lower triangle, row after row, in whole numbers."""
    sums: Any
    """S W's sums."""
    lines: Any
    """Those of the lines as the shares have rounded them."""
    order: Any
    """Of two records it is the later one's line that has the shares."""
    count: float
    """What the weights add up to."""


def cross_type(people: int) -> type:
    """What holds a product over so many ``people``, whatever their codes."""
    return np.int32 if people * (MAXIMUM_CODE - SIGNED_CODE_OFFSET) ** 2 <= np.iinfo(np.int32).max else np.int64


@compiled(nogil=True)
def covariance(own, j, k):
    """n S W S' - s s' of the records j and k, which isn't the later one in ``own``: n is the count and s are the sums. Over n^2 it is their covariance among these people. Exact for whole genotypes, and where a share is all or nothing."""
    left, right = (j, k) if own.order[j] <= own.order[k] else (k, j)
    return own.count * np.float64(own.half[j * (j + 1) // 2 + k]) - own.sums[left] * own.lines[right]


def all_or_nothing(shares: NDArray[np.int32]) -> bool:
    """Whether whoever counts at all counts in full."""
    return bool(((shares == 0) | (shares == WHOLE)).all())


def steps_of(weights: NDArray[np.float64]) -> tuple[NDArray[np.int32], float]:
    """The people's ``weights`` as shares, and the weight of one step. Whoever has a weight has a step at least: a case who seemed to be none has hardly any weight, but the likelihood's whole slope. The step has
    24 bits and a share 14, so a share times the step is exact, and what is in steps already stays as it is to the bit."""
    step = float(np.float32(weights.max() / WHOLE))
    return np.where(weights > 0.0, np.maximum(np.rint(weights / step), 1.0), 0.0).astype(np.int32), step


def count_of(shares: NDArray[np.int32]) -> float:
    """What the people's weights add up to, in the unit of ``Crosses``."""
    return float(np.count_nonzero(shares)) if all_or_nothing(shares) else float(shares.sum(dtype=np.int64)) / DIGIT


@compiled(nogil=True)
def _put_back(half, order, commonest, taken):
    """``half`` [lower triangle] with what the rounding of the later record's ``commonest`` code [records] has ``taken`` [records, codes] from its product with the other."""
    for j in range(order.shape[0]):
        for k in range(j + 1):
            left, right = (j, k) if order[j] <= order[k] else (k, j)
            half[j * (j + 1) // 2 + k] += np.int64(np.rint(taken[left, commonest[right]]))


def _taken(rows: SharedRows, codes: NDArray[np.int64], shares: NDArray[np.int32]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """S (W c - what ``_weigh`` makes of it) [records, codes] for the codes S of ``rows`` and a line that has the same one of ``codes`` for everybody, and what such a line lacks by itself [codes].

    Nearly everybody has a record's commonest code, and for all records with that code it is rounded alike. So without this back a record of a few people who weigh little would go together with all later
    ones, also those that it shares nobody with, and a table with such ties has directions of less than no variance, along which chains run off. A whole genotype's code loses nothing."""
    offsets = (np.arange(rows.samples, dtype=np.int64) * _NEXT % DIGIT)[:, None]
    full = np.abs(codes) * shares.astype(np.int64)[:, None]
    lost = (np.sign(codes) * (full - (full + offsets) // DIGIT * DIGIT)).astype(np.float64)
    # Whole numbers again, whatever the standardized products round.
    return np.rint(rows.back(lost) * rows.scales[:, None] + np.outer(rows.means, lost.sum(axis=0))) / DIGIT, lost.sum(axis=0) / DIGIT


class _Products:
    """The ``crosses`` of the records of ``rows`` while they are made: over some of the people at a time (``over``), then the ``whole`` of these parts. Either runs on one thread. What has parallel loops is done before."""

    def __init__(self, rows: SharedRows, shares: NDArray[np.int32] | None) -> None:
        self._rows, self._at, self._shares = rows, _columns(rows), np.full(rows.samples, WHOLE, np.int32) if shares is None else shares
        self._full, self.blocks = all_or_nothing(self._shares), -(-rows.samples // PEOPLE)
        if not self._full:
            codes, self._commonest = np.unique(rows.packed.arrays.base[rows.place], return_inverse=True)
            self._taken, self._of_lines = _taken(rows, codes.astype(np.int64), self._shares)
            # Whole numbers again, whatever the standardized products round.
            self._sums = np.rint(rows.back(self._shares[:, None].astype(np.float64))[:, 0] * rows.scales + rows.means * float(self._shares.sum(dtype=np.int64))) / DIGIT

    def over(self, first: int, last: int) -> tuple[NDArray[Any], NDArray[np.float64]]:
        """The lower triangle of the lines' products, and their sums, over the people in the blocks from ``first`` to before ``last``."""
        rows, records, step = self._rows, self._rows.place.size, _MOST if self._full else last - first
        half, sums = np.zeros(records * (records + 1) // 2, cross_type(rows.samples) if self._full else np.int64), np.zeros(records)
        room = np.empty((0 if self._full else PEOPLE, WIDE), np.int16)
        for start in range(first, last, step):
            _cross(rows.packed.arrays, rows._part, self._at, self._shares, start, min(start + step, last), room, half, sums)
        return half, sums

    def whole(self, parts: Sequence[tuple[NDArray[Any], NDArray[np.float64]]]) -> Crosses:
        """Everything from its ``parts``, which are whole numbers: the same however the people are cut. The first one is written over."""
        (half, lines), *others = parts
        for more, sums in others:
            half += more
            lines += sums
        if self._full:
            return Crosses(half, lines, lines, self._at.column, count_of(self._shares))
        _put_back(half, self._at.column, self._commonest, self._taken)
        lines += self._of_lines[self._commonest]
        return Crosses(half, self._sums, lines, self._at.column, count_of(self._shares))


_PARTS = 2
"""Chosen by hand: the parts for each thread in ``each_crosses``. With more the threads end closer together, but each part clears and adds up a triangle of its own. It changes the time alone."""
_AT_ONCE = 2
"""Chosen by hand: the products for each thread that are held at once. It changes the time and the memory alone."""


def each_crosses(asked: Sequence[tuple[SharedRows, NDArray[np.int32] | None]], then: Callable[[int, Crosses], Any]) -> list[Any]:
    """``then`` of the number and the ``crosses`` of each of ``asked``, some records and the people's shares. They are made side by side, each on one thread, and cut by people where there are fewer than
    keep all threads busy. ``then`` runs on such a thread too, so it may start no parallel loop."""
    workers, found = all_workers(), list[Any]()
    for start in range(0, len(asked), _AT_ONCE * workers):
        together = [_Products(*own) for own in asked[start : start + _AT_ONCE * workers]]
        cuts = 1 if workers == 1 else -(-_PARTS * workers // len(together))

        def finished(number: int, own: _Products, parts: list[Future[Any]]) -> Any:
            # All parts stand before this in the line, so those that it waits for are at work or done.
            return then(number, own.whole([part.result() for part in parts]))

        with each_alone() as threads:
            borders = [np.linspace(0, own.blocks, min(cuts, own.blocks) + 1).astype(np.int64).tolist() for own in together]
            parts = [[begin(threads, own.over, first, last) for first, last in zip(cut, cut[1:])] for own, cut in zip(together, borders)]
            done = [begin(threads, finished, start + number, *own) for number, own in enumerate(zip(together, parts))]
            del parts
            found += [one.result() for one in done]
    return found


def crosses(rows: SharedRows, shares: NDArray[np.int32] | None = None) -> Crosses:
    """Those of the records of ``rows``, where each person counts by their share [people] of ``WHOLE``, or everybody in full."""
    found, = each_crosses([(rows, shares)], lambda _number, own: own)
    return found


def without(everybody: Crosses, others: Crosses) -> Crosses:
    """Those of the people who are not among the ``others``, to the bit what ``crosses`` finds with these alone. Every share is all or nothing."""
    sums = everybody.sums - others.sums
    return Crosses(everybody.half - others.half, sums, sums, everybody.order, everybody.count - others.count)
