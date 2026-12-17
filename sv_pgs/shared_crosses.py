"""The products of records with one another, from genotypes held by what people share (``shared_codes``), exact in whole numbers.

S S' is a sum over people: person i adds s_ji to record j times their line s_.i of all the records' codes. A run's few rows share these additions. So
the lines of a block of people are added up by row, those sums by the rows of its parts, and only these are multiplied by the parts' small tables. Every
entry of a list adds its person's line once more, times how far their code lies from the record's rule. Only the records held as their codes are multiplied
with one another person by person.

The lines are cut into slices of ``WIDE`` columns, so that a slice of a block's lines and the sums of it stay in a core's second-level cache. A run lies in one
slice, and only the slices from its own on are made: the rest of S S' is their mirror image. So the records in lists alone come first. A rare one's few
people give its products with all the others, and the runs, which take every person, have only one another left."""

from __future__ import annotations

import numba
import numpy as np
from numpy.typing import NDArray

from sv_pgs.compiled import compiled
from sv_pgs.dosage_store import CODES_PER_DOSAGE, MAXIMUM_CODE
from sv_pgs.host_kernels import _launch_blas
from sv_pgs.shared_codes import _COPIES, _ROWS_OF_A_BLOCK, GROUP, PART, PARTS, PEOPLE, RUN, SIGNED_CODE_OFFSET
from sv_pgs.shared_rows import SharedRows, _away

WIDE = PARTS * 2 * RUN
"""The columns of a slice: the codes of a block's people there take 256 kB, and so do 256 rows' sums."""
_MOST = np.iinfo(np.int32).max // ((MAXIMUM_CODE - SIGNED_CODE_OFFSET) ** 2 * PEOPLE)
"""The blocks of people whose products 32 bits hold, whatever their codes."""
_FULL = np.iinfo(np.int16).max // (MAXIMUM_CODE - SIGNED_CODE_OFFSET)
"""The people whose codes 16 bits add up, whatever they are."""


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
def _write_runs(form, part, first, b, people, lines):
    """The codes of a block's people in the columns of the runs, by the runs' rules."""
    own, start = np.zeros((_ROWS_OF_A_BLOCK, RUN), np.int8), b * form.people
    for r in range(first.shape[0]):
        u, column = part.runs[r], 0
        here, near = form.rows[form.spot[u, b] : form.spot[u, b + 1]], form.near[u, start : start + people]
        for s in range(RUN):
            if part.slot[r, s] >= 0:
                for t in range(here.shape[0]):
                    own[t, column] = form.table[form.few[u] + np.int64(form.split[form.first[u] + np.int64(here[t]), s // PART]), s % PART]
                column += 1
        tile, at = lines[first[r] // WIDE], first[r] % WIDE
        for i in range(people):
            row = np.int64(near[i])
            for k in range(RUN):
                tile[i, at + k] = own[row, k]


@compiled(nogil=True)
def _write_lists(form, part, column, b, people, lines):
    """The codes that the lists of a block hold, over what the rules say, and those of the records held as their codes."""
    start = b * form.people
    for g in range(part.groups.shape[0]):
        low, e = part.groups[g] * GROUP, form.begin[part.groups[g], b]
        for j in range(GROUP):
            end, variant = e + np.int64(form.counts[part.groups[g], b, j]), part.mine[g, j]
            if variant >= 0:
                tile, at = lines[column[variant] // WIDE], column[variant] % WIDE
                if form.line[low + j] >= 0:
                    codes = form.plain[form.line[low + j], start : start + people]
                    for i in range(people):
                        tile[i, at] = codes[i]
                for entry in range(e, end):
                    tile[np.int64(form.person[entry]), at] = form.code[entry]
            e = end


@compiled(nogil=True)
def _add_people(near, tile, held, wide):
    """The sum of the lines ``tile`` of the people in each row, in ``held`` and, where a row has more people than 16 bits hold, in ``wide`` as well: whether it
    has is what comes back."""
    many, over = np.zeros(held.shape[0], np.int64), np.zeros(held.shape[0], np.bool_)
    held[:] = 0
    for i in range(near.shape[0]):
        row = np.int64(near[i])
        for k in range(WIDE):
            held[row, k] += np.int16(tile[i, k])
        many[row] += 1
        if many[row] == _FULL:
            for k in range(WIDE):
                wide[row, k] = np.int32(held[row, k]) + (wide[row, k] if over[row] else np.int32(0))
            held[row], many[row], over[row] = 0, 0, True
    return over


@compiled(nogil=True)
def _add_run(form, part, r, b, tile, every, seat, held, wide, few, target):
    """target[the run's own columns] += their codes, by the run's rule, times the lines of a block's people in one slice (``tile``), whose sum is ``every``.
    ``seat`` is -1 everywhere, before and after; ``held``, ``wide`` and ``few`` are room for the sums of the run's rows and of a part's."""
    u, start, column = part.runs[r], b * form.people, 0
    here = form.rows[form.spot[u, b] : form.spot[u, b + 1]]
    over = _add_people(form.near[u, start : start + tile.shape[0]], tile, held[: here.shape[0]], wide)
    which, total = np.empty(here.shape[0], np.int64), np.empty(WIDE, np.int32)
    for q in range(PARTS):
        slot, found = part.slot[r, q * PART : (q + 1) * PART], 0
        if slot.max() < 0:
            continue
        for t in range(here.shape[0]):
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
def _add_lists(form, part, column, s, b, tile, target):
    """target[a record's column] += how far the codes in its list lie from its rule, times their people's lines in slice ``s``."""
    for g in range(part.groups.shape[0]):
        low, e = part.groups[g] * GROUP, form.begin[part.groups[g], b]
        for j in range(GROUP):
            end, variant = e + np.int64(form.counts[part.groups[g], b, j]), part.mine[g, j]
            if variant >= 0 and column[variant] // WIDE <= s:
                for entry in range(e, end):
                    away = np.int32(_away(np.int64(form.code[entry]), form.in_run[low + j], form.base[low + j], False))
                    person, row = np.int64(form.person[entry]), column[variant]
                    for k in range(WIDE):
                        target[row, k] += away * np.int32(tile[person, k])
            e = end


@compiled(parallel=True, nogil=True)
def _crosses(form, part, place, column, first, shared, counted, parts, cross):
    """cross = S S' over the people who are ``counted``: everything goes by their lines, and the others' are 0. Each task makes a part of its own from some blocks of people; ``shared`` slices come before those of the records held as their codes."""
    samples, count, tasks, slices = form.near.shape[1], place.shape[0], np.int64(parts.shape[0]), parts.shape[1]
    blocks = -(-samples // form.people)
    for task in numba.prange(tasks):
        own, lines, whole = parts[task], np.zeros((slices, form.people, WIDE + RUN), np.int8), np.zeros((slices, WIDE), np.int32)
        every, ruled, wide = np.empty(WIDE, np.int32), 0, np.empty((_ROWS_OF_A_BLOCK, WIDE), np.int32)
        held, few = np.empty((_ROWS_OF_A_BLOCK, WIDE), np.int16), np.empty((_ROWS_OF_A_BLOCK, WIDE), np.int32)
        seat, single = np.full(PARTS * _COPIES**PART, -1), np.zeros((slices - shared, form.people, WIDE), np.float32)
        rule = np.zeros((slices, WIDE + RUN), np.int8)
        for variant in range(count):
            if form.seat[place[variant]] < 0 and form.line[place[variant]] < 0:
                rule[column[variant] // WIDE, column[variant] % WIDE] = form.base[place[variant]]
                ruled = max(ruled, column[variant] // WIDE + 1)
        for s in range(slices):
            own[s, : (s + 1) * WIDE] = 0
        for b in range(blocks * np.int64(task) // tasks, blocks * (np.int64(task) + 1) // tasks):
            people = min(form.people, samples - b * form.people)
            for s in range(ruled):
                for i in range(people):
                    lines[s, i] = rule[s]
            _write_runs(form, part, first, b, people, lines)
            _write_lists(form, part, column, b, people, lines)
            for i in range(people):
                if not counted[b * form.people + i]:
                    for s in range(slices):
                        lines[s, i] = 0
            for s in range(slices):
                tile = lines[s, :people]
                every[:] = 0
                for i in range(people):
                    for k in range(WIDE):
                        every[k] += np.int32(tile[i, k])
                whole[s] += every
                for r in range(first.shape[0]):
                    if first[r] // WIDE <= s:
                        _add_run(form, part, r, b, tile, every, seat, held, wide, few, own[s, first[r] :])
                _add_lists(form, part, column, s, b, tile, own[s])
            for s in range(slices - shared):
                single[s] = np.float32(0.0)
                for i in range(people):
                    for k in range(WIDE):
                        single[s, i, k] = np.float32(lines[shared + s, i, k])
                for t in range(s + 1):
                    # Below 2^24, up to which single precision holds every whole number.
                    product = np.dot(single[t].T, single[s])
                    for j in range(WIDE):
                        for k in range(WIDE):
                            own[shared + s, (shared + t) * WIDE + j, k] += np.int32(product[j, k])
        for variant in range(count):
            if form.seat[place[variant]] < 0 and form.line[place[variant]] < 0:
                for s in range(column[variant] // WIDE, slices):
                    for k in range(WIDE):
                        own[s, column[variant], k] += np.int32(form.base[place[variant]]) * whole[s, k]
    for row in numba.prange(count):
        j = np.int64(row)
        for k in range(count):
            left, right, total = column[j], column[k], np.int64(0)
            if left // WIDE > right // WIDE:
                left, right = right, left
            for task in range(tasks):
                total += np.int64(parts[task, right // WIDE, left, right % WIDE])
            cross[j, k] = np.float64(total)


def crosses(rows: SharedRows, people: NDArray[np.bool_] | None = None) -> NDArray[np.float64]:
    """S S' for the signed codes S of the records of ``rows``, over their ``people`` [n], or all."""
    column, first, shared, slices = _columns(rows)
    blocks = -(-rows.samples // PEOPLE)
    tasks = max(min(numba.get_num_threads(), blocks), -(-blocks // _MOST))
    parts, cross = np.empty((tasks, slices, slices * WIDE, WIDE), np.int32), np.empty((rows.place.size, rows.place.size))
    counted = np.ones(rows.samples, dtype=np.bool_) if people is None else people
    _launch_blas(_crosses, rows.packed.arrays, rows._part, rows.place, column, first, shared, counted, parts, cross)
    return cross
