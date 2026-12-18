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
people give its products with all the others, and the runs, which take every person, have only one another left.

The records on the two sides of a product may also be different ones (``products_between``): then one side has the lines, the other adds them up, and all slices are made."""

from __future__ import annotations

from typing import Any, NamedTuple

import numba
import numpy as np
from numpy.typing import NDArray

from sv_pgs.code_arrays import MAXIMUM_CODE
from sv_pgs.compiled import compiled
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.host_kernels import _launch_blas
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


class _Side(NamedTuple):
    """The records of one side of a product, as the kernel takes them: which these are, and where each has its ``column`` in the lines and each run its ``first`` one. ``shared`` of the ``slices`` come
    before those of the records held as their codes. A parallel loop takes only tuples that hold no other, so the ``Part`` goes beside it."""

    place: Any
    column: Any
    first: Any
    shared: int
    slices: int


def _side(rows: SharedRows) -> _Side:
    """That of ``rows``.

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
    return _Side(rows.place, column, first, shared, shared + -(-held.size // WIDE))


class _Room(NamedTuple):
    """What a task needs for its sums, taken once: arrays that every run of every block of people took and gave back would have the threads wait for each other most of the time."""

    codes: Any
    """[rows of a block, ``RUN``]"""
    held: Any
    wide: Any
    few: Any
    """[rows of a block, ``WIDE``] all three: the sums of a run's rows, in 16 bits and what goes beyond, or in 32, and those of a part's"""
    many: Any
    over: Any
    there: Any
    which: Any
    """[rows of a block] all four"""
    seat: Any
    """[rows of a part's table], -1 everywhere between two parts"""
    total: Any
    having: Any
    product: Any
    """[``WIDE``, ``WIDE``]: that of two slices of the records held as their codes"""


@compiled(nogil=True)
def _room(held):
    rows = _ROWS_OF_A_BLOCK
    return _Room(
        np.empty((rows, RUN), np.int8), held, np.empty((rows, WIDE), np.int32), np.empty((rows, WIDE), np.int32), np.empty(rows, np.int64), np.empty(rows, np.bool_),
        np.empty(rows, np.bool_), np.empty(rows, np.int64), np.full(PARTS * _COPIES**PART, -1), np.empty(WIDE, np.int32), np.empty(_COPIES, np.int64),
        np.empty((WIDE, WIDE), np.float32),
    )


@compiled(nogil=True)
def _write_runs(form, part, first, b, chosen, own, lines):
    """The codes of a block's ``chosen`` people in the columns of the runs, by the runs' rules. ``own``: room for the codes of a run's rows."""
    start = b * form.people
    own[:] = 0
    for r in range(first.shape[0]):
        u, column = part.runs[r], 0
        here, near = form.rows[form.spot[u, b] : form.spot[u, b + 1]], form.near[u, start : start + form.people]
        for s in range(RUN):
            if part.slot[r, s] >= 0:
                for t in range(here.shape[0]):
                    own[t, column] = form.table[form.few[u] + np.int64(form.split[form.first[u] + np.int64(here[t]), s // PART]), s % PART]
                column += 1
        tile, at = lines[first[r] // WIDE], first[r] % WIDE
        for i in range(chosen.shape[0]):
            row = np.int64(near[chosen[i]])
            for k in range(RUN):
                tile[i, at + k] = own[row, k]


@compiled(nogil=True)
def _write_lists(form, part, column, b, chosen, line_of, lines):
    """The codes that the lists of a block hold, over what the rules say, and those of the records held as their codes. ``line_of`` [people of a block]: -1 for one who isn't ``chosen``."""
    start = b * form.people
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
            e = end


@compiled(nogil=True)
def _weigh(tile, shares, first, chosen, into):
    """The lines ``tile`` of the ``chosen`` people of a block, whose first is ``first``, times their ``shares`` over ``DIGIT``, in 16 bits; in 8 it is the codes themselves, of people who count in full. They are rounded
    from an offset of each person's own, on average over people to what they were, and with either sign alike. Single precision leaves less than a thousandth of a unit in a number below 2^14, and no line is
    nearer than half a 127th to where its rounding changes: so whole genotypes are exact."""
    if into.itemsize == tile.itemsize:
        for i in range(tile.shape[0]):  # numba copies a slice as such one by one
            for k in range(WIDE):
                into[i, k] = tile[i, k]
        return
    for i in range(tile.shape[0]):
        person = first + chosen[i]
        share, offset = np.float32(shares[person]), np.float32((person * _NEXT % DIGIT - DIGIT // 2) / DIGIT)
        for k in range(WIDE):
            code = np.float32(tile[i, k])
            line = np.int32(np.rint(abs(code) * share / np.float32(DIGIT) + offset))
            into[i, k] = line if code >= 0 else -line


@compiled(nogil=True)
def _add_people(near, chosen, tile, rows, room):
    """The sum of the lines ``tile`` of the ``chosen`` people in each of the first ``rows`` rows of the ``room``, in ``held`` and, where a row has more of them than 16 bits hold, in ``wide`` as well.
    Afterwards ``there`` says which rows have any, and ``over`` which have so many. Lines of 16 bits add up in 32, which hold a whole block."""
    held, wide, many, over, there = room.held, room.wide, room.many, room.over, room.there
    most = _FULL if held.itemsize == 2 else PEOPLE + 1
    many[:rows], over[:rows], there[:rows] = 0, False, False
    for i in range(chosen.shape[0]):
        row = np.int64(near[chosen[i]])
        if not there[row]:
            held[row], there[row] = 0, True
        for k in range(WIDE):
            held[row, k] += tile[i, k]
        many[row] += 1
        if many[row] == most:
            for k in range(WIDE):
                wide[row, k] = np.int32(held[row, k]) + (wide[row, k] if over[row] else np.int32(0))
            held[row], many[row], over[row] = 0, 0, True


@compiled(nogil=True)
def _add_run(form, part, r, b, chosen, tile, every, room, target):
    """target[the run's own columns] += their codes, by the run's rule, times the lines of a block's ``chosen`` people in one slice (``tile``), whose sum is ``every``."""
    u, start, column = part.runs[r], b * form.people, 0
    here = form.rows[form.spot[u, b] : form.spot[u, b + 1]]
    held, wide, few, over, there, which, seat, total, having = room.held, room.wide, room.few, room.over, room.there, room.which, room.seat, room.total, room.having
    _add_people(form.near[u, start : start + form.people], chosen, tile, here.shape[0], room)
    for q in range(PARTS):
        slot, found = part.slot[r, q * PART : (q + 1) * PART], 0
        if slot.max() < 0:
            continue
        for t in range(here.shape[0]):
            if not there[t]:
                continue
            row = np.int64(form.split[form.first[u] + np.int64(here[t]), q])
            if seat[row] < 0:
                seat[row], which[found], few[found] = found, row, 0
                found += 1
            to = seat[row]
            for k in range(WIDE):
                few[to, k] += np.int32(held[t, k])
            if over[t]:
                for k in range(WIDE):
                    few[to, k] += wide[t, k]
        for j in range(PART):
            if slot[j] >= 0:
                # Most rows have one number of copies, which all people count with first: only the others are left to add.
                having[:] = 0
                for t in range(found):
                    having[np.int64(form.table[form.few[u] + which[t], j]) // CODES_PER_DOSAGE + 1] += 1
                most = np.int32(np.argmax(having) - 1)
                for k in range(WIDE):
                    total[k] = most * every[k]
                for t in range(found):
                    more = np.int32(np.int64(form.table[form.few[u] + which[t], j]) // CODES_PER_DOSAGE - most)
                    if more != 0:
                        for k in range(WIDE):
                            total[k] += more * few[t, k]
                for k in range(WIDE):
                    target[column, k] += np.int32(CODES_PER_DOSAGE) * total[k]
                column += 1
        for t in range(found):
            seat[which[t]] = -1


@compiled(nogil=True)
def _add_lists(form, part, column, s, b, line_of, tile, target):
    """target[a record's column] += how far the codes in its list lie from its rule, times their people's lines in slice ``s``."""
    for g in range(part.groups.shape[0]):
        low, e = part.groups[g] * GROUP, form.begin[part.groups[g], b]
        for j in range(GROUP):
            end, variant = e + np.int64(form.counts[part.groups[g], b, j]), part.mine[g, j]
            if variant >= 0 and column[variant] // WIDE <= s:
                for entry in range(e, end):
                    i, row = line_of[np.int64(form.person[entry])], column[variant]
                    if i >= 0:
                        away = np.int32(_away(np.int64(form.code[entry]), form.in_run[low + j], form.base[low + j], 1))
                        for k in range(WIDE):
                            target[row, k] += away * np.int32(tile[i, k])
            e = end


@compiled(nogil=True)
def _settle(form, left, lately, near, far, carries):
    """``near`` [columns, ``WIDE``] has the products with one slice of the lines since it was last settled. Here the records that are held in lists alone get their rules' part, times the lines' sums ``lately``. So every
    product is one of whole codes, which 32 bits hold, whatever came to more on the way. If it ``carries``, what is above 16 bits goes into ``far``, in units of these."""
    for variant in range(left.place.shape[0]):
        record, column = left.place[variant], left.column[variant]
        if column < near.shape[0] and form.seat[record] < 0 and form.line[record] < 0:
            for k in range(WIDE):
                near[column, k] += np.int32(np.int64(form.base[record]) * lately[k])
    lately[:] = 0
    if carries:
        for j in range(near.shape[0]):
            for k in range(WIDE):
                far[j, k] += near[j, k] >> np.int32(_CARRY)
                near[j, k] &= np.int32((1 << _CARRY) - 1)


@compiled(parallel=True, nogil=True)
def _cross(form, left_part, left, right_part, right, same, shares, tiles, rows, parts, found, sums):
    """``found`` = S W R', row after row, for the codes S of the records on the ``left``, R of those on the ``right`` and W the people's ``shares`` over ``DIGIT``, and the ``sums`` of the lines W R'. Where both are the
    ``same`` records it is the lower triangle alone. Each task makes one of the ``parts`` [tasks, 1 or 2, slices, columns, ``WIDE``] from some blocks of people; the second half has what is carried over. ``tiles`` and
    ``rows``: each task's room for a block's lines and their sums by row, whose number of bits says whether the lines have weights."""
    samples, count, tasks, slices = form.near.shape[1], right.place.shape[0], np.int64(parts.shape[0]), right.slices
    held_left = left.slices - left.shared
    blocks, halves, carries = -(-samples // form.people), 1 if tiles.itemsize == 1 else 2, parts.shape[1] > 1
    wholes = np.zeros((tasks, slices, WIDE), np.int64)
    for task in numba.prange(tasks):
        own, lines, whole, weighed, since = parts[task, 0], np.zeros((slices, form.people, WIDE + RUN), np.int8), wholes[task], tiles[task], np.int64(0)
        lately, far = np.zeros((slices, WIDE), np.int64), parts[task, parts.shape[1] - 1]
        every, ruled, room, single = np.empty(WIDE, np.int32), 0, _room(rows[task]), np.zeros((held_left, form.people, WIDE), np.float32)
        beside = lines if same else np.zeros((left.slices if held_left > 0 else 0, form.people, WIDE + RUN), np.int8)
        heavy, line_of, places = np.zeros((form.people, WIDE), np.float32), np.empty(form.people, np.int64), np.empty(form.people, np.int64)
        rule = np.zeros((slices, WIDE + RUN), np.int8)
        for variant in range(count):
            record, column = right.place[variant], right.column[variant]
            if form.seat[record] < 0 and form.line[record] < 0:
                rule[column // WIDE, column % WIDE] = form.base[record]
                ruled = max(ruled, column // WIDE + 1)
        for half in range(parts.shape[1]):
            for s in range(slices):
                parts[task, half, s, : (s + 1 if same else left.slices) * WIDE] = 0
        for b in range(blocks * np.int64(task) // tasks, blocks * (np.int64(task) + 1) // tasks):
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
                        _settle(form, left, lately[s], own[s, : (s + 1 if same else left.slices) * WIDE], far[s], True)
                    since = 0
                since += coming
            for s in range(ruled):
                for i in range(people):
                    lines[s, i] = rule[s]
            _write_runs(form, right_part, right.first, b, chosen, room.codes, lines)
            _write_lists(form, right_part, right.column, b, chosen, line_of, lines)
            if held_left > 0 and not same:
                _write_lists(form, left_part, left.column, b, chosen, line_of, beside)
            for t in range(held_left):
                for i in range(people):
                    for k in range(WIDE):
                        single[t, i, k] = np.float32(beside[left.shared + t, i, k])
            for s in range(slices):
                tile = weighed[:people]
                _weigh(lines[s, :people], shares, b * form.people, chosen, tile)
                every[:] = 0
                for i in range(people):
                    for k in range(WIDE):
                        every[k] += np.int32(tile[i, k])
                whole[s] += every
                lately[s] += every
                last = s if same else left.slices - 1
                for r in range(left.first.shape[0]):
                    if left.first[r] // WIDE <= last:
                        _add_run(form, left_part, r, b, chosen, tile, every, room, own[s, left.first[r] :])
                _add_lists(form, left_part, left.column, last, b, line_of, tile, own[s])
                if last < left.shared or held_left == 0:
                    continue
                for half in range(halves):
                    worth = np.int32(_UPPER if half + 1 < halves else 1)
                    for i in range(people):
                        for k in range(WIDE):
                            line = np.int32(tile[i, k])
                            upper = (line + np.int32(_UPPER // 2)) >> np.int32(_BITS)
                            heavy[i, k] = np.float32(line if halves == 1 else upper if half == 0 else line - np.int32(_UPPER) * upper)
                    for t in range(last - left.shared + 1):
                        # Below 2^24, up to which single precision holds every whole number.
                        product = np.dot(single[t, :people].T, heavy[:people], room.product)
                        for j in range(WIDE):
                            for k in range(WIDE):
                                own[s, (left.shared + t) * WIDE + j, k] += worth * np.int32(product[j, k])
        for s in range(slices):
            _settle(form, left, lately[s], own[s, : (s + 1 if same else left.slices) * WIDE], far[s], carries)
    for variant in range(count):
        total = np.int64(0)
        for task in range(tasks):
            total += wholes[task, right.column[variant] // WIDE, right.column[variant] % WIDE]
        sums[variant] = np.float64(total)
    row_of, column_of = np.full(left.slices * WIDE, -1), np.full(slices * WIDE, -1)
    for variant in range(left.place.shape[0]):
        row_of[left.column[variant]] = variant
    for variant in range(count):
        column_of[right.column[variant]] = variant
    # The tasks' parts are far larger than a cache, so they are read as they lie: a row of a slice at a time.
    spots = WIDE * (slices * (slices + 1) // 2 if same else slices * left.slices)
    for task in numba.prange(tasks):
        added = np.empty(WIDE, np.int64)
        for spot in range(spots * np.int64(task) // tasks, spots * (np.int64(task) + 1) // tasks):
            s, row = 0, np.int64(spot)
            while row >= (s + 1 if same else left.slices) * WIDE:
                s, row = s + 1, row - (s + 1 if same else left.slices) * WIDE
            one = row_of[row]
            added[:] = 0
            if one >= 0:
                for other_task in range(tasks):
                    for k in range(WIDE):
                        added[k] += np.int64(parts[other_task, 0, s, row, k])
                    if carries:
                        for k in range(WIDE):
                            added[k] += np.int64(parts[other_task, 1, s, row, k]) << _CARRY
                for k in range(max(row - s * WIDE, 0) if same else 0, WIDE):
                    other = column_of[s * WIDE + k]
                    if other >= 0:
                        low, high = min(one, other), max(one, other)
                        found[high * (high + 1) // 2 + low if same else one * count + other] = added[k]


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


def _multiplied(rows: SharedRows, left: _Side, others: SharedRows, right: _Side, shares: NDArray[np.int32], found: NDArray[Any]) -> NDArray[np.float64]:
    """``_cross`` into ``found``, and the lines' sums. ``left`` is the side of ``rows``, whose genotypes hold both, and ``right`` that of the ``others``."""
    blocks, sums, full = -(-rows.samples // PEOPLE), np.empty(right.place.size), all_or_nothing(shares)
    tasks = max(min(numba.get_num_threads(), blocks), -(-blocks // _MOST) if full else 1)
    parts = np.empty((tasks, 1 if full else 2, right.slices, left.slices * WIDE, WIDE), np.int32)
    tiles, of_rows = np.empty((tasks, PEOPLE, WIDE), np.int8 if full else np.int16), np.empty((tasks, _ROWS_OF_A_BLOCK, WIDE), np.int16 if full else np.int32)
    _launch_blas(_cross, rows.packed.arrays, rows._part, left, others._part, right, left is right, shares, tiles, of_rows, parts, found, sums)
    return sums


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


def products_between(rows: SharedRows, others: SharedRows, shares: NDArray[np.int32] | None = None) -> NDArray[Any]:
    """S W R' for the signed codes S of ``rows`` and R of ``others`` [rows, others], in whole numbers, where each person counts by their share as in ``crosses``. The others' lines have the shares."""
    shares = np.full(rows.samples, WHOLE, np.int32) if shares is None else shares
    full = all_or_nothing(shares)
    found = np.empty((rows.place.size, others.place.size), cross_type(rows.samples) if full else np.int64)
    _multiplied(rows, _side(rows), others, _side(others), shares, found.reshape(-1))
    if full:
        return found
    codes, commonest = np.unique(others.packed.arrays.base[others.place], return_inverse=True)
    found += np.rint(_taken(rows, codes.astype(np.int64), shares)[0][:, commonest]).astype(np.int64)
    return found


def crosses(rows: SharedRows, shares: NDArray[np.int32] | None = None) -> Crosses:
    """Those of the records of ``rows``, where each person counts by their share [people] of ``WHOLE``, or everybody in full."""
    shares = np.full(rows.samples, WHOLE, np.int32) if shares is None else shares
    records, side, full = rows.place.size, _side(rows), all_or_nothing(shares)
    half = np.empty(records * (records + 1) // 2, cross_type(rows.samples) if full else np.int64)
    lines = _multiplied(rows, side, rows, side, shares, half)
    if full:
        return Crosses(half, lines, lines, side.column, count_of(shares))
    codes, commonest = np.unique(rows.packed.arrays.base[rows.place], return_inverse=True)
    taken, of_lines = _taken(rows, codes.astype(np.int64), shares)
    _put_back(half, side.column, commonest, taken)
    lines += of_lines[commonest]
    # Whole numbers again, whatever the standardized products round.
    sums = np.rint(rows.back(shares[:, None].astype(np.float64))[:, 0] * rows.scales + rows.means * float(shares.sum(dtype=np.int64))) / DIGIT
    return Crosses(half, sums, lines, side.column, count_of(shares))


def without(everybody: Crosses, others: Crosses) -> Crosses:
    """Those of the people who are not among the ``others``, to the bit what ``crosses`` finds with these alone. Every share is all or nothing."""
    sums = everybody.sums - others.sums
    return Crosses(everybody.half - others.half, sums, sums, everybody.order, everybody.count - others.count)
