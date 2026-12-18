"""The products of records with one another, and so their covariances, from genotypes held by what people share (``shared_codes``), in whole numbers.

S S' is a sum over people: person i adds s_ji to record j times their line s_.i of all the records' codes. A run's few rows share these additions. So
the lines of a block of people are added up by row, those sums by the rows of its parts, and only these are multiplied by the parts' small tables. Every
entry of a list adds its person's line once more, times how far their code lies from the record's rule. Only the records held as their codes are multiplied
with one another person by person.

People may count by a share of their own: S W S' takes the lines times these, as whole codes again (``_weigh``), and the s_ji as they are. So it costs what S S' does. What
the rounding adds to a line has nothing to do with the genotypes, and what it adds to all lines of a record comes off again with the mean. People without a share are passed over: only
the others of a block, ``chosen``, have lines.

The lines are cut into slices of ``WIDE`` columns, so that a slice of a block's lines and the sums of it stay in a core's second-level cache. A run lies in one
slice, and only the slices from its own on are made: the rest of S S' is their mirror image. So the records in lists alone come first. A rare one's few
people give its products with all the others, and the runs, which take every person, have only one another left."""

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

# A code of 8 bits times a share has 24, so with an offset it is exact in 32, and a person with a 65,536th of the largest weight still counts.
_SHARE_BITS = 16
WHOLE = 1 << _SHARE_BITS
"""The share of a person who counts in full. A code times a share has 24 bits."""

# The golden section (sqrt(5) - 1) / 2, whose multiples lie most evenly between 0 and 1 (Knuth, The Art of Computer Programming, volume 3, section 6.4).
_NEXT = round(WHOLE * (np.sqrt(5.0) - 1.0) / 2.0) | 1
"""From one person's offset to the next: the golden section of ``WHOLE``, which spreads those of any people who come after each other evenly, and odd, so that all are used."""


def _columns(rows: SharedRows) -> tuple[NDArray[np.int64], NDArray[np.int64], int, int]:
    """Each record's column in the lines, the first column of each run, and how many slices there are, without and with those of the records held as their codes.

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
    return column, first, shared, shared + -(-held.size // WIDE)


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


@compiled(parallel=True, nogil=True)
def _cross(form, part, place, column, first, shared, shares, parts, half, sums):
    """``half`` = the lower triangle of S W S', row after row, for the ``shares`` W of the people, and the ``sums`` of the lines as these have rounded them. Each task makes a part of its own from
    some blocks of people; ``shared`` slices come before those of the records held as their codes."""
    samples, count, tasks, slices = form.near.shape[1], place.shape[0], np.int64(parts.shape[0]), parts.shape[1]
    blocks = -(-samples // form.people)
    wholes = np.zeros((tasks, slices, WIDE), np.int32)
    for task in numba.prange(tasks):
        own, lines, whole, weighed = parts[task], np.zeros((slices, form.people, WIDE + RUN), np.int8), wholes[task], np.empty((form.people, WIDE), np.int8)
        every, ruled, wide = np.empty(WIDE, np.int32), 0, np.empty((_ROWS_OF_A_BLOCK, WIDE), np.int32)
        held, few = np.empty((_ROWS_OF_A_BLOCK, WIDE), np.int16), np.empty((_ROWS_OF_A_BLOCK, WIDE), np.int32)
        seat, single = np.full(PARTS * _COPIES**PART, -1), np.zeros((slices - shared, form.people, WIDE), np.float32)
        heavy, line_of, places = np.zeros((form.people, WIDE), np.float32), np.empty(form.people, np.int64), np.empty(form.people, np.int64)
        rule = np.zeros((slices, WIDE + RUN), np.int8)
        for variant in range(count):
            if form.seat[place[variant]] < 0 and form.line[place[variant]] < 0:
                rule[column[variant] // WIDE, column[variant] % WIDE] = form.base[place[variant]]
                ruled = max(ruled, column[variant] // WIDE + 1)
        for s in range(slices):
            own[s, : (s + 1) * WIDE] = 0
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
            for s in range(ruled):
                for i in range(people):
                    lines[s, i] = rule[s]
            _write_runs(form, part, first, b, chosen, lines)
            _write_lists(form, part, column, b, chosen, line_of, lines)
            for s in range(slices):
                tile = weighed[:people]
                _weigh(lines[s, :people], shares, b * form.people, chosen, tile)
                every[:] = 0
                for i in range(people):
                    for k in range(WIDE):
                        every[k] += np.int32(tile[i, k])
                whole[s] += every
                for r in range(first.shape[0]):
                    if first[r] // WIDE <= s:
                        _add_run(form, part, r, b, chosen, tile, every, seat, held, wide, few, own[s, first[r] :])
                _add_lists(form, part, column, s, b, line_of, tile, own[s])
                if s < shared:
                    continue
                for i in range(people):
                    for k in range(WIDE):
                        single[s - shared, i, k], heavy[i, k] = np.float32(lines[s, i, k]), np.float32(tile[i, k])
                for t in range(s - shared + 1):
                    # Below 2^24, up to which single precision holds every whole number.
                    product = np.dot(single[t, :people].T, heavy[:people])
                    for j in range(WIDE):
                        for k in range(WIDE):
                            own[s, (shared + t) * WIDE + j, k] += np.int32(product[j, k])
        for variant in range(count):
            if form.seat[place[variant]] < 0 and form.line[place[variant]] < 0:
                for s in range(column[variant] // WIDE, slices):
                    for k in range(WIDE):
                        own[s, column[variant], k] += np.int32(form.base[place[variant]]) * whole[s, k]
    for variant in range(count):
        total = np.int64(0)
        for task in range(tasks):
            total += np.int64(wholes[task, column[variant] // WIDE, column[variant] % WIDE])
        sums[variant] = np.float64(total)
    record = np.full(slices * WIDE, -1)
    for variant in range(count):
        record[column[variant]] = variant
    # The tasks' parts are far larger than a cache, so they are read as they lie: a row of a slice at a time.
    for spot in numba.prange(WIDE * (slices * (slices + 1) // 2)):
        s, row = 0, np.int64(spot)
        while row >= (s + 1) * WIDE:
            s, row = s + 1, row - (s + 1) * WIDE
        left, added = record[row], np.zeros(WIDE, np.int64)
        if left >= 0:
            for task in range(tasks):
                for k in range(WIDE):
                    added[k] += np.int64(parts[task, s, row, k])
            for k in range(max(row - s * WIDE, 0), WIDE):
                right = record[s * WIDE + k]
                if right >= 0:
                    low, high = min(left, right), max(left, right)
                    half[high * (high + 1) // 2 + low] = added[k]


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
    count: float
    """What the shares add up to."""


def cross_type(people: int) -> type:
    """What holds a product over so many ``people``, whatever their codes."""
    return np.int32 if people * (MAXIMUM_CODE - SIGNED_CODE_OFFSET) ** 2 <= np.iinfo(np.int32).max else np.int64


def cross_bytes(records: int, people: int) -> int:
    """The bytes of the ``Crosses`` of so many ``records``."""
    return np.dtype(cross_type(people)).itemsize * (records * (records + 1) // 2) + np.dtype(np.float64).itemsize * len(("sums", "lines", "order")) * records


@compiled(nogil=True)
def covariance(own, j, k):
    """n S W S' - s s' of the records j and k, which isn't the later one in ``own``: n is the count and s are the sums. Over n^2 it is their covariance among these people. Exact where a share is all or nothing."""
    left, right = (j, k) if own.order[j] <= own.order[k] else (k, j)
    return own.count * np.float64(own.half[j * (j + 1) // 2 + k]) - own.sums[left] * own.lines[right]


def all_or_nothing(shares: NDArray[np.int32]) -> bool:
    """Whether whoever counts at all counts in full."""
    return bool(((shares == 0) | (shares == WHOLE)).all())


def crosses(rows: SharedRows, shares: NDArray[np.int32] | None = None) -> Crosses:
    """Those of the records of ``rows``, where each person counts by their share [people] of ``WHOLE``, or everybody in full."""
    exact = shares is None or all_or_nothing(shares)
    shares = np.full(rows.samples, WHOLE, np.int32) if shares is None else shares
    records, whole, (column, first, shared, slices) = rows.place.size, float(shares.sum(dtype=np.int64)), _columns(rows)
    blocks = -(-rows.samples // PEOPLE)
    tasks = max(min(numba.get_num_threads(), blocks), -(-blocks // _MOST))
    parts, half, lines = np.empty((tasks, slices, slices * WIDE, WIDE), np.int32), np.empty(records * (records + 1) // 2, cross_type(rows.samples)), np.empty(records)
    _launch_blas(_cross, rows.packed.arrays, rows._part, rows.place, column, first, shared, shares, parts, half, lines)
    # Whole numbers again, whatever the standardized products round.
    sums = lines if exact else np.rint(rows.back(shares[:, None].astype(np.float64))[:, 0] * rows.scales + rows.means * whole) / WHOLE
    return Crosses(half, sums, lines, column, whole / WHOLE)


def without(everybody: Crosses, others: Crosses) -> Crosses:
    """Those of the people who are not among the ``others``, to the bit what ``crosses`` finds with these alone. Every share is all or nothing."""
    sums = everybody.sums - others.sums
    return Crosses(everybody.half - others.half, sums, sums, everybody.order, everybody.count - others.count)
