"""The products of records with one another, and so their covariances, from genotypes held by what people share (``shared_codes``), in whole numbers.

S S' is a sum over people: person i adds s_ji to record j times their line s_.i of all the records' codes. A run's few rows share these additions. So
the lines of a block of people are added up by row, those sums by the rows of its parts, and only these are multiplied by the parts' small tables. Every
entry of a list adds its person's line once more, times how far their code lies from the record's rule. Only the records held as their codes are multiplied
with one another person by person.

People may count by a share of their own: S W S' takes the lines times these, as whole codes again (``_weigh``), and the s_ji as they are. So it costs what S S' does. What
the rounding adds to a line has nothing to do with the genotypes, and what it adds to all lines of a record comes off again with the mean. People without a share are passed over: only
the others of a block, ``chosen``, have lines.

Two records in lists alone meet only in the few people whom both lists name (``_cross_lists``), so these have no lines. The lines of the others are cut into slices of ``WIDE`` columns, so that a slice
of a block's lines and the sums of it stay in a core's second-level cache. A run lies in one slice, and only the slices from its own on are made: the rest of S S' is their mirror image. The records in
lists alone come first: a rare one's few people give its products with all the others, and the runs, which take every person, have only one another left.

The records on the two sides of a product may also be different ones (``products_between``). Of two of a kind the other side's then has the line, and else the one whose kind comes later."""

from __future__ import annotations

from typing import Any, NamedTuple

import numba
import numpy as np
from numpy.typing import NDArray

from sv_pgs.code_arrays import MAXIMUM_CODE
from sv_pgs.compiled import compiled
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.host_kernels import _launch_blas, launch
from sv_pgs.memory_broker import current_broker
from sv_pgs.shared_codes import _COPIES, _ROWS_OF_A_BLOCK, GROUP, PART, PARTS, PEOPLE, RUN, SIGNED_CODE_OFFSET
from sv_pgs.shared_rows import SharedRows, _away, _Kept, _kept

WIDE = PARTS * 2 * RUN
"""The columns of a slice: the codes of a block's people there take 256 kB, and so do 256 rows' sums."""
_MOST = np.iinfo(np.int32).max // ((MAXIMUM_CODE - SIGNED_CODE_OFFSET) ** 2 * PEOPLE)
"""The blocks of people whose products 32 bits hold, whatever their codes."""
_FULL = np.iinfo(np.int16).max // (MAXIMUM_CODE - SIGNED_CODE_OFFSET)
"""The people whose codes 16 bits add up, whatever they are."""

# A code of 8 bits times a share has 24, so with an offset it is exact in 32, and a person with a 65,536th of the largest weight still counts.
_SHARE_BITS = 16
WHOLE = 1 << _SHARE_BITS
"""The share of a person who counts in full. A code times a share has 24 bits."""

# The golden section (sqrt(5) - 1) / 2, whose multiples lie most evenly between 0 and 1 (Knuth, The Art of Computer Programming, volume 3, section 6.4).
_NEXT = round(WHOLE * (np.sqrt(5.0) - 1.0) / 2.0) | 1
"""From one person's offset to the next: the golden section of ``WHOLE``, which spreads those of any people who come after each other evenly, and odd, so that all are used."""


class _Side(NamedTuple):
    """The records of one side of a product, as the kernels take them: which these are, and each one's ``column``. First come those in lists ``alone``, whose variants these are, in the form's order; then the
    slices of the runs, of which each has its ``first`` column there; then those of the records held as their codes. ``shared`` of the ``slices`` are the runs'. A parallel loop takes only tuples that hold
    no other, so the ``Part`` goes beside it."""

    place: Any
    column: Any
    first: Any
    alone: Any
    shared: int
    slices: int

    @property
    def kind(self) -> NDArray[np.int64]:
        """0 for a record in lists alone, 1 for one in a run, 2 for one held as its codes."""
        return (self.column >= self.alone.size).astype(np.int64) + (self.column >= self.alone.size + self.shared * WIDE)


def _side(rows: SharedRows) -> _Side:
    """That of ``rows``.

    A run's columns are written with ``RUN`` codes at once, whatever it has of them here, so what comes next in its slice is written later."""
    form, part = rows.packed.arrays, rows._part
    alone, held = np.flatnonzero((form.seat[rows.place] < 0) & (form.line[rows.place] < 0)), np.flatnonzero(form.line[rows.place] >= 0)
    alone = alone[np.argsort(rows.place[alone])]
    column, first, at = np.empty(rows.place.size, np.int64), np.empty(part.runs.size, np.int64), 0
    column[alone] = np.arange(alone.size)
    for run, slot in enumerate(part.slot):
        own = slot[slot >= 0]
        if at % WIDE + own.size > WIDE:
            at += -at % WIDE
        first[run], column[own] = at, alone.size + at + np.arange(own.size)
        at += own.size
    shared = -(-at // WIDE)
    column[held] = alone.size + shared * WIDE + np.arange(held.size)
    return _Side(rows.place, column, first, alone, shared, shared + -(-held.size // WIDE))


@compiled(nogil=True)
def _write_runs(form, part, first, b, chosen, lines):
    """The codes of a block's ``chosen`` people in the columns of the runs, by the runs' rules."""
    own, start = np.zeros((_ROWS_OF_A_BLOCK, RUN), np.int8), b * form.people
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
def _write_lists(form, part, side, b, chosen, line_of, lines):
    """The codes that the lists of a block hold for the runs' records, over what the rules say, and those of the records held as their codes. ``line_of`` [people of a block]: -1 for one who isn't ``chosen``."""
    start = b * form.people
    for g in range(part.groups.shape[0]):
        low, e = part.groups[g] * GROUP, form.begin[part.groups[g], b]
        for j in range(GROUP):
            end, variant = e + np.int64(form.counts[part.groups[g], b, j]), part.mine[g, j]
            place = side.column[variant] - side.alone.shape[0] if variant >= 0 else -1
            if place >= 0:
                tile, at = lines[place // WIDE], place % WIDE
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
    """The lines ``tile`` of the ``chosen`` people of a block, whose first is ``first``, times their ``shares``, down to whole codes from an offset of each person's own: on average over people that is what it was, however
    small a share, and a person who counts in full or not at all has their line or none to the bit."""
    for i in range(tile.shape[0]):
        person = first + chosen[i]
        share, offset = shares[person], np.int32(person * _NEXT % WHOLE)
        for k in range(WIDE):
            into[i, k] = np.int8((np.int32(tile[i, k]) * share + offset) >> _SHARE_BITS)


@compiled(nogil=True)
def _add_people(near, chosen, tile, held, wide):
    """The sum of the lines ``tile`` of the ``chosen`` people in each row, in ``held`` and, where a row has more of them than 16 bits hold, in ``wide`` as well. What comes back: which rows have any, and
    which have so many."""
    many, over, there = np.zeros(held.shape[0], np.int64), np.zeros(held.shape[0], np.bool_), np.zeros(held.shape[0], np.bool_)
    for i in range(chosen.shape[0]):
        row = np.int64(near[chosen[i]])
        if not there[row]:
            held[row], there[row] = 0, True
        for k in range(WIDE):
            held[row, k] += np.int16(tile[i, k])
        many[row] += 1
        if many[row] == _FULL:
            for k in range(WIDE):
                wide[row, k] = np.int32(held[row, k]) + (wide[row, k] if over[row] else np.int32(0))
            held[row], many[row], over[row] = 0, 0, True
    return there, over


@compiled(nogil=True)
def _add_run(form, part, r, b, chosen, tile, every, seat, held, wide, few, target):
    """target[the run's own columns] += their codes, by the run's rule, times the lines of a block's ``chosen`` people in one slice (``tile``), whose sum is ``every``.
    ``seat`` is -1 everywhere, before and after; ``held``, ``wide`` and ``few`` are room for the sums of the run's rows and of a part's."""
    u, start, column = part.runs[r], b * form.people, 0
    here = form.rows[form.spot[u, b] : form.spot[u, b + 1]]
    there, over = _add_people(form.near[u, start : start + form.people], chosen, tile, held[: here.shape[0]], wide)
    which, total = np.empty(here.shape[0], np.int64), np.empty(WIDE, np.int32)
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
                having = np.zeros(_COPIES, np.int64)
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
def _add_lists(form, part, column, b, line_of, tile, target):
    """target[a record's column] += how far the codes in its list lie from its rule, times their people's lines in one slice, for the records that ``target`` has."""
    for g in range(part.groups.shape[0]):
        low, e = part.groups[g] * GROUP, form.begin[part.groups[g], b]
        for j in range(GROUP):
            end, variant = e + np.int64(form.counts[part.groups[g], b, j]), part.mine[g, j]
            if variant >= 0 and column[variant] < target.shape[0]:
                for entry in range(e, end):
                    i, row = line_of[np.int64(form.person[entry])], column[variant]
                    if i >= 0:
                        away = np.int32(_away(np.int64(form.code[entry]), form.in_run[low + j], form.base[low + j], 1))
                        for k in range(WIDE):
                            target[row, k] += away * np.int32(tile[i, k])
            e = end


@compiled(nogil=True)
def _entries_from(form, group, b, low):
    """Where the entries of a group's record ``low`` begin in a block of people."""
    e = form.begin[group, b]
    for j in range(low):
        e += np.int64(form.counts[group, b, j])
    return e


@compiled(parallel=True, nogil=True)
def _over_commonest(form, part, side, shares, over):
    """``over`` [the side's columns of records in lists alone]: what their lists have above their commonest codes, by the people's shares."""
    for g in numba.prange(part.groups.shape[0]):
        for b in range(form.counts.shape[1]):
            e = form.begin[part.groups[g], b]
            for j in range(GROUP):
                end, variant = e + np.int64(form.counts[part.groups[g], b, j]), part.mine[g, j]
                if variant >= 0 and side.column[variant] < side.alone.shape[0]:
                    for entry in range(e, end):
                        over[side.column[variant]] += (np.int64(form.code[entry]) - form.base[part.groups[g] * GROUP + j]) * np.int64(shares[b * form.people + np.int64(form.person[entry])])
                e = end


@compiled(parallel=True, nogil=True)
def _cross_lists(form, left_part, left, right_part, right, same, shares, over_left, over_right, found, sums):
    """In ``found`` [left, right] the products of the records in lists alone, S W R' as in ``_cross``, and the ``sums`` of R W: exact ones, of which a product is rounded once, to a whole number.

    A record is its commonest code for everybody, and for the people in its list something more, ``over_left`` and ``over_right`` in all. So a product of two is that of their commonest codes, that of either
    one's with what the other has ``over``, and that of the two lists, which only the people in both add to. Those are found by person: ``first``, ``whose`` and ``away`` are the left lists turned round."""
    samples, few, many, blocks = form.near.shape[1], left.alone.shape[0], right.alone.shape[0], form.counts.shape[1]
    first, each, count = np.zeros(samples + 1, np.int64), GROUP // RUN, np.int64(0)
    for person in range(samples):
        count += np.int64(shares[person])
    for block in numba.prange(blocks):
        b = np.int64(block)
        for g in range(left_part.groups.shape[0]):
            e = form.begin[left_part.groups[g], b]
            for j in range(GROUP):
                end, variant = e + np.int64(form.counts[left_part.groups[g], b, j]), left_part.mine[g, j]
                if variant >= 0 and left.column[variant] < few:
                    for entry in range(e, end):
                        first[b * form.people + np.int64(form.person[entry]) + 1] += 1
                e = end
    for person in range(samples):
        first[person + 1] += first[person]
    whose, away = np.empty(first[samples], np.int64), np.empty(first[samples], np.int64)
    for block in numba.prange(blocks):
        b = np.int64(block)
        free = first[b * form.people : (b + 1) * form.people].copy()
        for g in range(left_part.groups.shape[0]):
            low, e = left_part.groups[g] * GROUP, form.begin[left_part.groups[g], b]
            for j in range(GROUP):
                end, variant = e + np.int64(form.counts[left_part.groups[g], b, j]), left_part.mine[g, j]
                if variant >= 0 and left.column[variant] < few:
                    for entry in range(e, end):
                        i = np.int64(form.person[entry])
                        whose[free[i]], away[free[i]] = left.column[variant], np.int64(form.code[entry]) - form.base[low + j]
                        free[i] += 1
                e = end
    for task in numba.prange(right_part.groups.shape[0] * each):
        g, low = np.int64(task) // each, np.int64(task) % each * RUN
        group, mine, together = right_part.groups[g], right_part.mine[g, low : low + RUN], np.zeros((RUN, few), np.int64)
        for b in range(blocks):
            e, start = _entries_from(form, group, b, low), b * form.people
            for j in range(RUN):
                end, variant = e + np.int64(form.counts[group, b, low + j]), mine[j]
                if variant >= 0 and right.column[variant] < many:
                    base, last = form.base[group * GROUP + low + j], right.column[variant] if same else few - 1
                    for entry in range(e, end):
                        person = start + np.int64(form.person[entry])
                        more = (np.int64(form.code[entry]) - base) * np.int64(shares[person])
                        for at in range(first[person], first[person + 1]):
                            if whose[at] > last:
                                break
                            together[j, whose[at]] += away[at] * more
                e = end
        for j in range(RUN):
            variant = mine[j]
            if variant >= 0 and right.column[variant] < many:
                base, over = form.base[group * GROUP + low + j], over_right[right.column[variant]]
                sums[variant] = np.float64(base * count + over) / WHOLE
                for c in range(right.column[variant] + 1 if same else few):
                    one = left.alone[c]
                    own = form.base[left.place[one]]
                    whole = (own * (base * count + over) + base * over_left[c] + together[j, c] + WHOLE // 2) >> _SHARE_BITS
                    lower, higher = min(one, variant), max(one, variant)
                    found[higher * (higher + 1) // 2 + lower if same else one * right.place.shape[0] + variant] = whole


@compiled(parallel=True, nogil=True)
def _cross(form, left_part, left, right_part, right, same, down, exact, shares, taken, parts, step_left, step_right, found, sums):
    """``found`` [``step_left`` times the left record + ``step_right`` times the right one] = S W R' for the codes S of the records on the ``left``, R of those on the ``right`` that aren't in lists alone and the
    people's ``shares`` W, and the ``sums`` of the lines, which are R's, as the shares have rounded them: ``exact`` where everybody counts in full or not at all. Each slice has the products with the left records
    in the first ``down`` [slice] columns. Where both are the ``same`` records ``found`` is the lower triangle alone. Each task makes a part of its own from some blocks of people.

    ``taken`` [left records and one for the sums, commonest codes] is what the rounding of a commonest code takes from the products. Nearly everybody has it, so without that back any two records whose people
    weigh little would seem to go together, all of them with the same sign."""
    samples, tasks, slices, alone = form.near.shape[1], np.int64(parts.shape[0]), right.slices, left.alone.shape[0]
    before = np.zeros(slices + 1, np.int64)
    for s in range(slices):
        before[s + 1] = before[s] + down[s]
    held_left = max(np.int64(0), (down[slices - 1] - alone) // WIDE - left.shared)
    blocks = -(-samples // form.people)
    wholes = np.zeros((tasks, slices, WIDE), np.int32)
    for task in numba.prange(tasks):
        own, lines, whole, weighed = parts[task], np.empty((slices, form.people, WIDE + RUN), np.int8), wholes[task], np.empty((form.people, WIDE + RUN), np.int8)
        every, wide = np.empty(WIDE, np.int32), np.empty((_ROWS_OF_A_BLOCK, WIDE), np.int32)
        held, few = np.empty((_ROWS_OF_A_BLOCK, WIDE), np.int16), np.empty((_ROWS_OF_A_BLOCK, WIDE), np.int32)
        seat, single = np.full(PARTS * _COPIES**PART, -1), np.empty((held_left, form.people, WIDE), np.float32)
        beside = lines if same else np.empty((left.slices if held_left > 0 else 0, form.people, WIDE + RUN), np.int8)
        heavy, line_of, places = np.empty((form.people, WIDE), np.float32), np.empty(form.people, np.int64), np.empty(form.people, np.int64)
        own[:], lines[:], beside[:] = 0, 0, 0
        for b in range(blocks * np.int64(task) // tasks, blocks * (np.int64(task) + 1) // tasks):
            people = 0
            for i in range(min(form.people, samples - b * form.people)):
                line_of[i] = people if shares[b * form.people + i] > 0 else -1
                if line_of[i] >= 0:
                    places[people] = i
                    people += 1
            if people == 0:
                continue
            chosen = places[:people]
            _write_runs(form, right_part, right.first, b, chosen, lines)
            _write_lists(form, right_part, right, b, chosen, line_of, lines)
            if held_left > 0 and not same:
                _write_lists(form, left_part, left, b, chosen, line_of, beside)
            for t in range(held_left):
                for i in range(people):
                    for k in range(WIDE):
                        single[t, i, k] = np.float32(beside[left.shared + t, i, k])
            for s in range(slices):
                tile, target = lines[s, :people], own[before[s] * WIDE : before[s + 1] * WIDE].reshape((down[s], WIDE))
                if not exact:
                    _weigh(tile, shares, b * form.people, chosen, weighed)
                    tile = weighed[:people]
                every[:] = 0
                for i in range(people):
                    for k in range(WIDE):
                        every[k] += np.int32(tile[i, k])
                whole[s] += every
                for r in range(left.first.shape[0]):
                    if alone + left.first[r] < down[s]:
                        _add_run(form, left_part, r, b, chosen, tile, every, seat, held, wide, few, target[alone + left.first[r] :])
                _add_lists(form, left_part, left.column, b, line_of, tile, target)
                if alone + left.shared * WIDE >= down[s]:
                    continue
                for i in range(people):
                    for k in range(WIDE):
                        heavy[i, k] = np.float32(tile[i, k])
                for t in range((down[s] - alone) // WIDE - left.shared):
                    # Below 2^24, up to which single precision holds every whole number.
                    product = np.dot(single[t, :people].T, heavy[:people])
                    for j in range(WIDE):
                        for k in range(WIDE):
                            target[alone + (left.shared + t) * WIDE + j, k] += np.int32(product[j, k])
        for s in range(slices):
            for c in range(alone):
                for k in range(WIDE):
                    own[(before[s] + c) * WIDE + k] += np.int32(form.base[left.place[left.alone[c]]]) * whole[s, k]
    row_of, column_of = np.full(alone + left.slices * WIDE, -1), np.full(slices * WIDE, -1)
    for variant in range(left.place.shape[0]):
        row_of[left.column[variant]] = variant
    for variant in range(right.place.shape[0]):
        place = right.column[variant] - right.alone.shape[0]
        if place >= 0:
            column_of[place], total = variant, np.int64(0)
            for task in range(tasks):
                total += np.int64(wholes[task, place // WIDE, place % WIDE])
            sums[variant] = np.float64(total) + taken[left.place.shape[0], form.base[right.place[variant]] + SIGNED_CODE_OFFSET]
    # The tasks' parts are larger than a cache, so they are read as they lie: a row of a slice at a time.
    for spot in numba.prange(before[slices]):
        s, added = 0, np.zeros(WIDE, np.int64)
        while np.int64(spot) >= before[s + 1]:
            s += 1
        row = np.int64(spot) - before[s]
        one = row_of[row]
        if one >= 0:
            for task in range(tasks):
                for k in range(WIDE):
                    added[k] += np.int64(parts[task, np.int64(spot) * WIDE + k])
            for k in range(max(row - alone - s * WIDE, 0) if same else 0, WIDE):
                other = column_of[s * WIDE + k]
                if other >= 0:
                    low, high = min(one, other), max(one, other)
                    found[high * (high + 1) // 2 + low if same else step_left * one + step_right * other] = added[k] + np.int64(np.rint(taken[one, form.base[right.place[other]] + SIGNED_CODE_OFFSET]))


class Crosses(NamedTuple):
    """S W S' for the signed codes S of some records and the people's shares W, and what the records' covariances take beside it (``covariance``)."""

    half: Any
    """The lower triangle, row after row, in whole numbers."""
    sums: Any
    """S W's sums."""
    lines: Any
    """Those of the lines as the shares have rounded them."""
    order: Any
    """Of two records it is the later one's line that has the shares."""
    kind: Any
    """How the form holds each (``_Side``)."""
    count: float
    """What the shares add up to."""


def cross_type(people: int) -> type:
    """What holds a product over so many ``people``, whatever their codes."""
    return np.int32 if people * (MAXIMUM_CODE - SIGNED_CODE_OFFSET) ** 2 <= np.iinfo(np.int32).max else np.int64


@compiled(nogil=True)
def covariance(own, j, k):
    """n S W S' - s s' of the records j and k, which isn't the later one in ``own``: n is the count and s are the sums. Over n^2 it is their covariance among these people. Exact where a share is all or nothing."""
    left, right = (j, k) if own.order[j] <= own.order[k] else (k, j)
    return own.count * np.float64(own.half[j * (j + 1) // 2 + k]) - own.sums[left] * own.lines[right]


def all_or_nothing(shares: NDArray[np.int32]) -> bool:
    """Whether whoever counts at all counts in full."""
    return bool(((shares == 0) | (shares == WHOLE)).all())


def _tasks(people: int, threads: int) -> int:
    """In how many parts, each from blocks of people of its own, a product is made: one for each thread, and as many as it takes for 32 bits to hold a part."""
    blocks = -(-people // PEOPLE)
    return max(min(threads, blocks), -(-blocks // _MOST))


def parts_bytes(records: int, people: int, threads: int) -> int:
    """The host's bytes that the parts of a product among so many ``records`` take at the most. They lie in the room that the sums over people have too (``shared_rows.sums_bytes``), one for all who share the
    genotypes."""
    # The runs stay whole, so each slice of theirs but the last has more columns than leave place for one more run. The last of the slices may hold a single record's codes.
    filled, most, slices = WIDE - RUN + 1, 0, 1
    while (least := max(slices - 2, 0) * filled + min(slices, 2)) <= records:
        most, slices = max(most, slices * (records - least) + WIDE * (slices * (slices + 1) // 2)), slices + 1
    return np.dtype(np.int32).itemsize * _tasks(people, threads) * WIDE * most


def _taken(rows: SharedRows, codes: NDArray[np.int64], shares: NDArray[np.int32]) -> NDArray[np.float64]:
    """[records of ``rows`` and one for everybody's sum, signed codes]: S (W c - what ``_weigh`` makes of it) for the records' codes S and each c of the ``codes``, the only ones here that aren't 0."""
    found = np.zeros((rows.place.size + 1, 2 * SIGNED_CODE_OFFSET + 1))
    if not all_or_nothing(shares):
        offsets = np.arange(rows.samples, dtype=np.int64) * _NEXT % WHOLE
        # What is cut off below a whole one, less the person's offset.
        left = ((codes * shares.astype(np.int64)[:, None] + offsets[:, None]) % WHOLE - offsets[:, None]).astype(np.float64)
        # Whole numbers again, whatever the standardized products round.
        found[:-1, codes + SIGNED_CODE_OFFSET] = np.rint(rows.back(left) * rows.scales[:, None] + np.outer(rows.means, left.sum(axis=0))) / WHOLE
        found[-1, codes + SIGNED_CODE_OFFSET] = left.sum(axis=0) / WHOLE
    return found


def _multiplied(
    rows: SharedRows, left: _Side, others: SharedRows, right: _Side, down: NDArray[np.int64], shares: NDArray[np.int32], steps: tuple[int, int], found: NDArray[Any], sums: NDArray[np.float64],
) -> None:
    """``_cross`` into ``found`` and ``sums``. ``left`` is the side of ``rows``, whose genotypes hold both, and ``right`` that of the ``others``."""
    if not down.sum():
        return
    tasks, each, form = _tasks(rows.samples, numba.get_num_threads()), int(down.sum()) * WIDE, rows.packed.arrays
    taken = _taken(rows, np.unique(form.base[right.place[right.column >= right.alone.size]]), shares)
    singles = np.dtype(np.float64).itemsize // np.dtype(np.int32).itemsize
    parts = _kept.setdefault(rows.packed, _Kept()).of(-(-tasks * each // singles), current_broker()).view(np.int32)[: tasks * each].reshape(tasks, each)
    _launch_blas(
        _cross, form, rows._part, left, others._part, right, left is right, down, all_or_nothing(shares), shares, taken, parts, *steps, found, sums,
    )


def _multiplied_lists(rows: SharedRows, left: _Side, others: SharedRows, right: _Side, shares: NDArray[np.int32], found: NDArray[Any], sums: NDArray[np.float64]) -> None:
    """``_cross_lists`` likewise."""
    form, over = rows.packed.arrays, np.zeros(left.alone.size, np.int64)
    launch(_over_commonest, form, rows._part, left, shares, over)
    if left is right:
        beside = over
    else:
        beside = np.zeros(right.alone.size, np.int64)
        launch(_over_commonest, form, others._part, right, shares, beside)
    launch(_cross_lists, form, rows._part, left, others._part, right, left is right, shares, over, beside, found, sums)


def products_between(rows: SharedRows, others: SharedRows, shares: NDArray[np.int32] | None = None) -> NDArray[Any]:
    """S W R' for the signed codes S of ``rows`` and R of ``others`` [rows, others], in whole numbers, where each person counts by their share as in ``crosses``. The others' lines have the shares, but those of
    ``rows`` where their ``kind`` is a later one."""
    found, shares = np.empty((rows.place.size, others.place.size), cross_type(rows.samples)), np.full(rows.samples, WHOLE, np.int32) if shares is None else shares
    left, right, flat = _side(rows), _side(others), found.reshape(-1)
    _multiplied_lists(rows, left, others, right, shares, flat, np.empty(others.place.size))
    runs, codes = np.arange(right.slices) < right.shared, np.arange(left.slices) < left.shared
    _multiplied(rows, left, others, right, left.alone.size + WIDE * np.where(runs, left.shared, left.slices), shares, (others.place.size, 1), flat, np.empty(others.place.size))
    _multiplied(others, right, rows, left, right.alone.size + WIDE * np.where(codes, 0, right.shared), shares, (1, others.place.size), flat, np.empty(rows.place.size))
    return found


def crosses(rows: SharedRows, shares: NDArray[np.int32] | None = None) -> Crosses:
    """Those of the records of ``rows``, where each person counts by their share [people] of ``WHOLE``, or everybody in full."""
    exact = shares is None or all_or_nothing(shares)
    shares = np.full(rows.samples, WHOLE, np.int32) if shares is None else shares
    records, whole, side = rows.place.size, float(shares.sum(dtype=np.int64)), _side(rows)
    half, lines = np.empty(records * (records + 1) // 2, cross_type(rows.samples)), np.empty(records)
    _multiplied_lists(rows, side, rows, side, shares, half, lines)
    _multiplied(rows, side, rows, side, side.alone.size + WIDE * np.arange(1, side.slices + 1), shares, (0, 0), half, lines)
    # Whole numbers again, whatever the standardized products round.
    sums = lines if exact else np.rint(rows.back(shares[:, None].astype(np.float64))[:, 0] * rows.scales + rows.means * whole) / WHOLE
    return Crosses(half, sums, lines, side.column, side.kind, whole / WHOLE)


def without(everybody: Crosses, others: Crosses) -> Crosses:
    """Those of the people who are not among the ``others``, to the bit what ``crosses`` finds with these alone. Every share is all or nothing."""
    sums = everybody.sums - others.sums
    return Crosses(everybody.half - others.half, sums, sums, everybody.order, everybody.kind, everybody.count - others.count)
