"""The products of records with one another, and so their covariances, from genotypes held by what people share (``shared_codes``), in whole numbers.

S S' is a sum over people: person i adds s_ji to record j times their line s_.i of all the records' codes. A run's few rows share these additions. So
the lines of a block of people are added up by row, those sums by the rows of its parts, and only these are multiplied by the parts' small tables. Every
entry of a list adds its person's line once more, times how far their code lies from the record's rule. Only the records held as their codes are multiplied
with one another person by person.

People may count by a share of their own: S W S' takes the lines times these, as whole codes again (``_weigh``), and the s_ji as they are. So it costs what S S' does. A share is a
number of 127ths, so a whole genotype's code, -127, 0 or 127, times it is a whole code: among whole genotypes S W S' is exact, and no direction has less than no variance. Codes between
are rounded, by chance and both signs alike. People without a share are passed over: only the others of a block, ``chosen``, have lines.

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

WHOLE = MAXIMUM_CODE - SIGNED_CODE_OFFSET
"""The share of a person who counts in full: the largest signed code, so that a whole genotype's code times a share over this is a whole code."""

# The multiples of an irrational number's fraction lie evenly between 0 and 1 (Weyl 1916). The shares themselves are rounded by those of the golden section (``piece_sweeps.shares_of``), and pairs of
# the two lie evenly in the square, so that one rounding knows nothing of the other.
_NEXT = round(WHOLE * (np.sqrt(2.0) - 1.0))
"""From one person's offset to the next, for codes between whole genotypes. ``WHOLE`` is a prime, so all offsets are used."""

# x // WHOLE is x * _OVER >> _DOWN for all x below 2^22 / 125 = 33,554, for WHOLE * _OVER is 2^22 + 125. The largest x here is 127 * 127 + 126 = 16,255, whose product has 30 bits.
_DOWN = 22
_OVER = -(-(1 << _DOWN) // WHOLE)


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
    """The lines ``tile`` of the ``chosen`` people of a block, whose first is ``first``, times their ``shares``, in whole codes. Whole genotypes stay exact, and so does whoever counts in full. A code between is
    rounded from an offset of each person's own, on average over people to what it was, and with either sign alike."""
    for i in range(tile.shape[0]):
        person = first + chosen[i]
        share, offset = shares[person], np.int32(person * _NEXT % WHOLE)
        for k in range(WIDE):
            code = np.int32(tile[i, k])
            size = ((abs(code) * share + offset) * np.int32(_OVER)) >> np.int32(_DOWN)
            into[i, k] = np.int8(size if code >= 0 else -size)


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
def _cross(form, left_part, left, right_part, right, same, shares, parts, found, sums):
    """``found`` = S W R', row after row, for the codes S of the records on the ``left``, R of those on the ``right`` and the people's ``shares`` W, and the ``sums`` of the lines, which are R's, as the shares
    have rounded them. Where both are the ``same`` records it is the lower triangle alone. Each task makes a part of its own from some blocks of people."""
    samples, count, tasks, slices = form.near.shape[1], right.place.shape[0], np.int64(parts.shape[0]), right.slices
    held_left = left.slices - left.shared
    blocks = -(-samples // form.people)
    wholes = np.zeros((tasks, slices, WIDE), np.int32)
    for task in numba.prange(tasks):
        own, lines, whole, weighed = parts[task], np.zeros((slices, form.people, WIDE + RUN), np.int8), wholes[task], np.empty((form.people, WIDE), np.int8)
        every, ruled, wide = np.empty(WIDE, np.int32), 0, np.empty((_ROWS_OF_A_BLOCK, WIDE), np.int32)
        held, few = np.empty((_ROWS_OF_A_BLOCK, WIDE), np.int16), np.empty((_ROWS_OF_A_BLOCK, WIDE), np.int32)
        seat, single = np.full(PARTS * _COPIES**PART, -1), np.zeros((held_left, form.people, WIDE), np.float32)
        beside = lines if same else np.zeros((left.slices if held_left > 0 else 0, form.people, WIDE + RUN), np.int8)
        heavy, line_of, places = np.zeros((form.people, WIDE), np.float32), np.empty(form.people, np.int64), np.empty(form.people, np.int64)
        rule = np.zeros((slices, WIDE + RUN), np.int8)
        for variant in range(count):
            record, column = right.place[variant], right.column[variant]
            if form.seat[record] < 0 and form.line[record] < 0:
                rule[column // WIDE, column % WIDE] = form.base[record]
                ruled = max(ruled, column // WIDE + 1)
        for s in range(slices):
            own[s, : (s + 1 if same else left.slices) * WIDE] = 0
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
            _write_runs(form, right_part, right.first, b, chosen, lines)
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
                last = s if same else left.slices - 1
                for r in range(left.first.shape[0]):
                    if left.first[r] // WIDE <= last:
                        _add_run(form, left_part, r, b, chosen, tile, every, seat, held, wide, few, own[s, left.first[r] :])
                _add_lists(form, left_part, left.column, last, b, line_of, tile, own[s])
                if last < left.shared or held_left == 0:
                    continue
                for i in range(people):
                    for k in range(WIDE):
                        heavy[i, k] = np.float32(tile[i, k])
                for t in range(last - left.shared + 1):
                    # Below 2^24, up to which single precision holds every whole number.
                    product = np.dot(single[t, :people].T, heavy[:people])
                    for j in range(WIDE):
                        for k in range(WIDE):
                            own[s, (left.shared + t) * WIDE + j, k] += np.int32(product[j, k])
        for variant in range(left.place.shape[0]):
            record, column = left.place[variant], left.column[variant]
            if form.seat[record] < 0 and form.line[record] < 0:
                for s in range(column // WIDE if same else 0, slices):
                    for k in range(WIDE):
                        own[s, column, k] += np.int32(form.base[record]) * whole[s, k]
    for variant in range(count):
        total = np.int64(0)
        for task in range(tasks):
            total += np.int64(wholes[task, right.column[variant] // WIDE, right.column[variant] % WIDE])
        sums[variant] = np.float64(total)
    row_of, column_of = np.full(left.slices * WIDE, -1), np.full(slices * WIDE, -1)
    for variant in range(left.place.shape[0]):
        row_of[left.column[variant]] = variant
    for variant in range(count):
        column_of[right.column[variant]] = variant
    # The tasks' parts are far larger than a cache, so they are read as they lie: a row of a slice at a time.
    for spot in numba.prange(WIDE * (slices * (slices + 1) // 2 if same else slices * left.slices)):
        s, row = 0, np.int64(spot)
        while row >= (s + 1 if same else left.slices) * WIDE:
            s, row = s + 1, row - (s + 1 if same else left.slices) * WIDE
        one, added = row_of[row], np.zeros(WIDE, np.int64)
        if one >= 0:
            for task in range(tasks):
                for k in range(WIDE):
                    added[k] += np.int64(parts[task, s, row, k])
            for k in range(max(row - s * WIDE, 0) if same else 0, WIDE):
                other = column_of[s * WIDE + k]
                if other >= 0:
                    low, high = min(one, other), max(one, other)
                    found[high * (high + 1) // 2 + low if same else one * count + other] = added[k]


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


@compiled(nogil=True)
def covariance(own, j, k):
    """n S W S' - s s' of the records j and k, which isn't the later one in ``own``: n is the count and s are the sums. Over n^2 it is their covariance among these people. Exact for whole genotypes, and where a share is all or nothing."""
    left, right = (j, k) if own.order[j] <= own.order[k] else (k, j)
    return own.count * np.float64(own.half[j * (j + 1) // 2 + k]) - own.sums[left] * own.lines[right]


def all_or_nothing(shares: NDArray[np.int32]) -> bool:
    """Whether whoever counts at all counts in full."""
    return bool(((shares == 0) | (shares == WHOLE)).all())


def _multiplied(rows: SharedRows, left: _Side, others: SharedRows, right: _Side, shares: NDArray[np.int32], found: NDArray[Any]) -> NDArray[np.float64]:
    """``_cross`` into ``found``, and the lines' sums. ``left`` is the side of ``rows``, whose genotypes hold both, and ``right`` that of the ``others``."""
    blocks, sums = -(-rows.samples // PEOPLE), np.empty(right.place.size)
    tasks = max(min(numba.get_num_threads(), blocks), -(-blocks // _MOST))
    parts = np.empty((tasks, right.slices, left.slices * WIDE, WIDE), np.int32)
    _launch_blas(_cross, rows.packed.arrays, rows._part, left, others._part, right, left is right, shares, parts, found, sums)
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
    offsets = (np.arange(rows.samples, dtype=np.int64) * _NEXT % WHOLE)[:, None]
    full = np.abs(codes) * shares.astype(np.int64)[:, None]
    lost = (np.sign(codes) * (full - (full + offsets) // WHOLE * WHOLE)).astype(np.float64)
    # Whole numbers again, whatever the standardized products round.
    return np.rint(rows.back(lost) * rows.scales[:, None] + np.outer(rows.means, lost.sum(axis=0))) / WHOLE, lost.sum(axis=0) / WHOLE


def products_between(rows: SharedRows, others: SharedRows, shares: NDArray[np.int32] | None = None) -> NDArray[Any]:
    """S W R' for the signed codes S of ``rows`` and R of ``others`` [rows, others], in whole numbers, where each person counts by their share as in ``crosses``. The others' lines have the shares."""
    found = np.empty((rows.place.size, others.place.size), cross_type(rows.samples))
    _multiplied(rows, _side(rows), others, _side(others), np.full(rows.samples, WHOLE, np.int32) if shares is None else shares, found.reshape(-1))
    if shares is not None and not all_or_nothing(shares):
        codes, commonest = np.unique(others.packed.arrays.base[others.place], return_inverse=True)
        found += np.rint(_taken(rows, codes, shares)[0][:, commonest]).astype(found.dtype)
    return found


def crosses(rows: SharedRows, shares: NDArray[np.int32] | None = None) -> Crosses:
    """Those of the records of ``rows``, where each person counts by their share [people] of ``WHOLE``, or everybody in full."""
    exact = shares is None or all_or_nothing(shares)
    shares = np.full(rows.samples, WHOLE, np.int32) if shares is None else shares
    records, whole, side = rows.place.size, float(shares.sum(dtype=np.int64)), _side(rows)
    half = np.empty(records * (records + 1) // 2, cross_type(rows.samples))
    lines = _multiplied(rows, side, rows, side, shares, half)
    if exact:
        return Crosses(half, lines, lines, side.column, whole / WHOLE)
    codes, commonest = np.unique(rows.packed.arrays.base[rows.place], return_inverse=True)
    taken, of_lines = _taken(rows, codes, shares)
    _put_back(half, side.column, commonest, taken)
    lines += of_lines[commonest]
    # Whole numbers again, whatever the standardized products round.
    sums = np.rint(rows.back(shares[:, None].astype(np.float64))[:, 0] * rows.scales + rows.means * whole) / WHOLE
    return Crosses(half, sums, lines, side.column, whole / WHOLE)


def without(everybody: Crosses, others: Crosses) -> Crosses:
    """Those of the people who are not among the ``others``, to the bit what ``crosses`` finds with these alone. Every share is all or nothing."""
    sums = everybody.sums - others.sums
    return Crosses(everybody.half - others.half, sums, sums, everybody.order, everybody.count - others.count)
