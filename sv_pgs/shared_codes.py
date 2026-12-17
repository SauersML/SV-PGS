"""The codes of a store's records in memory without loss, held by what people share.

Neighbouring records have few different rows of genotypes, however many people there are: a person's row over 32 of them is a pair of
haplotypes that many others carry too. So a table of the different rows and each person's place in it hold a run of records. A dosage
between whole genotypes, and a carrier of a record that hardly anybody carries, is one entry in a list.

Every record has a rule that says what a person has unless a list says otherwise: the nearest whole genotype for a record in a run, its
commonest code for any other. A record belongs to a run where that shortens the lists by more than its part of the run costs.

A group of records needs no other group. So a store is read a few groups at a time, and none of it is ever held as a byte a code."""
from __future__ import annotations

from collections.abc import Callable
from functools import cached_property
from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from sv_pgs.compiled import compiled, launch
from sv_pgs.dosage_store import CODES_PER_DOSAGE, MAXIMUM_CODE, MISSING_CODE
from sv_pgs.genotype_buffers import SIGNED_CODE_OFFSET
from sv_pgs.packed_codes import _count, _FOUR, _Growing, _take

RUN = 32
"""The records of a run. A person's place in its table is 2 bytes, a list entry 3."""
PART = 8
"""The records of a part of a run. A row of a run is held as the places of its parts among the different rows of each part."""
PARTS = RUN // PART
GROUP = 512
"""The records whose runs and lists stand together: the lists by people first, then by record."""
_PEOPLE = 1024
"""The most people of a block: their part of 64 float64 columns fills half a core's second-level cache."""
_FEWEST = 128
_BLOCKS = 64
"""Fewer people are taken in smaller blocks, down to ``_FEWEST``, for about this many blocks."""
_COPIES = MAXIMUM_CODE // CODES_PER_DOSAGE + 1
"""The whole genotypes: 0, 1 and 2 copies. The rows of a part are numbers of ``PART`` digits to this base, 6,561 at the most."""
_HALF = CODES_PER_DOSAGE // 2
"""The most a code lies above the whole genotype that is nearest to it."""
_SPREAD = np.uint64(0x9E3779B97F4A7C15)
"""2^64 over the golden ratio: the upper half of a key's product with it says where the key stands (Knuth, volume 3, section 6.4)."""
_HALF_WORD = np.uint64(32)


def people_of_a_block(people: int) -> int:
    """How many people stand together in every list and table: a power of two."""
    size = _PEOPLE
    while size > _FEWEST and people < _BLOCKS * size:
        size //= 2
    return size


@compiled(nogil=True)
def _differs(code, in_run, most):
    return (code != 0) & (code != CODES_PER_DOSAGE) & (code != MAXIMUM_CODE) if in_run else code != most


@compiled(parallel=True, nogil=True)
def _tally(tile, columns, size, base, in_run, counts, missing, sums, squares):
    """The codes of the people ``columns`` go to the front of each row. From them each record's rule, how many people of each block differ
    from it, how many have no code, and the sums of its signed codes and their squares."""
    people = columns.shape[0]
    for task in numba.prange(tile.shape[0]):
        row = np.int64(task)
        line, many = tile[row, :people], np.empty((_FOUR, MISSING_CODE + 1), np.int64)
        if columns[people - 1] != people - 1:
            _take(tile[row], columns, line)
        _count(line, many)
        most, between, total, square = np.argmax(many[0]), people, np.int64(0), np.int64(0)
        for code in range(0, MAXIMUM_CODE + 1, CODES_PER_DOSAGE):
            between -= many[0, code]
        for code in range(MAXIMUM_CODE + 1):
            signed = code - SIGNED_CODE_OFFSET
            total += many[0, code] * signed
            square += many[0, code] * signed * signed
        shared = people - many[0, most] - between >= people / RUN
        in_run[row], base[row] = shared, 0 if shared else most - SIGNED_CODE_OFFSET
        missing[row], sums[row], squares[row] = many[0, MISSING_CODE], total, square
        for b in range(counts.shape[0]):
            found, part = 0, line[b * size : min(people, (b + 1) * size)]
            for i in range(part.shape[0]):
                found += _differs(part[i], shared, most)
            counts[b, row] = found


@compiled(parallel=True, nogil=True)
def _write_lists(tile, people, size, base, in_run, counts, at, person, code):
    """Whoever differs from a record's rule, each block's people from the entry ``at`` on."""
    for task in numba.prange(tile.shape[0]):
        row = np.int64(task)
        most = np.int64(base[row]) + SIGNED_CODE_OFFSET
        for b in range(counts.shape[0]):
            if not counts[b, row]:
                continue
            entry, part = at[b, row], tile[row, b * size : min(people, (b + 1) * size)]
            for i in range(part.shape[0]):
                if _differs(part[i], in_run[row], most):
                    person[entry], code[entry] = i, np.int64(part[i]) - SIGNED_CODE_OFFSET
                    entry += 1


@compiled(nogil=True)
def _add_digit(line, weight, keys):
    for i in range(keys.shape[0]):
        keys[i] += np.uint16(weight * ((line[i] > _HALF) + (line[i] > CODES_PER_DOSAGE + _HALF)))


@compiled(nogil=True)
def _rows_of_part(tile, records, place, table):
    """Each person's place among the different rows of a part's records (-1: none), numbered as they appear, and how many there are."""
    weight = 1
    place[:] = 0
    for record in records:
        if record >= 0:
            _add_digit(tile[record], weight, place)
            weight *= _COPIES
    number, found = np.full(weight, -1), 0
    for i in range(place.shape[0]):
        key = np.int64(place[i])
        if number[key] < 0:
            number[key], rest = found, key
            for j in range(records.shape[0]):
                table[found, j] = rest % _COPIES * CODES_PER_DOSAGE - SIGNED_CODE_OFFSET if records[j] >= 0 else 0
                rest //= _COPIES
            found += 1
        place[i] = number[key]
    return found


@compiled(nogil=True)
def _seat_of(seats, key):
    """Where ``key`` stands in ``seats`` [seats, (key, number)], or the free seat (-1) for it."""
    at = np.int64((np.uint64(key) * _SPREAD >> _HALF_WORD) * np.uint64(seats.shape[0]) >> _HALF_WORD)
    while seats[at, 0] != key and seats[at, 0] >= 0:
        at = at + 1 if at + 1 < seats.shape[0] else 0
    return at


@compiled(nogil=True)
def _pairs(left, right, across, who):
    """Each person's place among the different pairs of places, those on the right below ``across``, numbered as they appear, and how many there are."""
    seats, found = np.full((2, 2), -1), 0
    for i in range(who.shape[0]):
        key = np.int64(left[i]) * across + np.int64(right[i])
        at = _seat_of(seats, key)
        if seats[at, 0] < 0:
            if 2 * (found + 1) > seats.shape[0]:
                wider = np.full((2 * seats.shape[0], 2), -1)
                for old in range(seats.shape[0]):
                    if seats[old, 0] >= 0:
                        new = _seat_of(wider, seats[old, 0])
                        wider[new, 0], wider[new, 1] = seats[old, 0], seats[old, 1]
                seats = wider
                at = _seat_of(seats, key)
            seats[at, 0], seats[at, 1] = key, found
            found += 1
        who[i] = seats[at, 1]
    return found


@compiled(parallel=True, nogil=True)
def _share(tile, records, size, near, split, rows, table, edges, spot, found):
    """Each run's different rows as the places of their parts (``split``), the rows of its parts (``table``) with their borders (``edges``), the rows
    that occur in each block of people (``rows``) with theirs (``spot``), each person's place among those (``near``), and how many rows there are."""
    people = near.shape[1]
    for task in numba.prange(records.shape[0]):
        run = np.int64(task)
        parts, many, who = np.empty((PARTS, people), np.uint16), np.empty(PARTS, np.int64), np.empty((PARTS, people), np.uint32)
        edges[run, 0] = 0
        for q in range(PARTS):
            many[q] = _rows_of_part(tile, records[run, q * PART : (q + 1) * PART], parts[q], table[run, edges[run, q] :])
            edges[run, q + 1] = edges[run, q] + many[q]
        _pairs(parts[0], parts[1], many[1], who[0])
        found[run] = _pairs(who[0], who[1], _pairs(parts[2], parts[PARTS - 1], many[PARTS - 1], who[1]), who[2])
        seen, place, shown, written = np.full(found[run], -1), np.empty(found[run], np.int64), 0, 0
        spot[run, 0] = 0
        for b in range(spot.shape[1] - 1):
            for i in range(b * size, min(people, (b + 1) * size)):
                row = np.int64(who[2, i])
                if row == shown:
                    for q in range(PARTS):
                        split[run, row, q] = edges[run, q] + parts[q, i]
                    shown += 1
                if seen[row] != b:
                    seen[row], place[row], rows[run, written] = b, written - spot[run, b], row
                    written += 1
                near[run, i] = place[row]
            spot[run, b + 1] = written


class SharedCodes:
    """The codes [records, people] of a store's records, held by what people share; put a few whole groups at a time in the records' order,
    before any is read. Beside each record are the ``sums`` and ``squares`` of its signed codes.

    ``reserve`` is told what all of it takes, in bytes, before it grows."""

    def __init__(self, records: int, people: int, reserve: Callable[[int], None] = lambda _bytes: None) -> None:
        self.records, self.people, self.size, self._reserve = int(records), int(people), people_of_a_block(people), reserve
        blocks, groups = -(-self.people // self.size), -(-self.records // GROUP)
        most = groups * (GROUP // RUN)
        self._near, self._split, self._rows, self._table = _Growing(np.uint16), _Growing(np.uint16), _Growing(np.uint32), _Growing(np.int8)
        self._person, self._code, self._filled = _Growing(np.uint16), _Growing(np.int8), 0
        self._first, self._few, self._runs = np.zeros(most + 1, np.int64), np.zeros(most + 1, np.int64), np.zeros(groups + 1, np.int64)
        self._spot, self._edges, self._slot = np.empty((most, blocks + 1), np.int64), np.empty((most, PARTS + 1), np.int64), np.empty((most, RUN), np.int64)
        self._begin, self._counts = np.empty((groups, blocks + 1), np.int64), np.empty((blocks, self.records), np.uint16)
        self._in_run, self._base, self.seat = np.empty(self.records, np.bool_), np.empty(self.records, np.int64), np.full(self.records, -1)
        self.sums, self.squares = np.empty(self.records, np.int64), np.empty(self.records, np.int64)

    def _parts(self) -> tuple[Any, ...]:
        runs, groups = int(self._runs[-(-self._filled // GROUP)]), -(-self._filled // GROUP)
        return (
            self._near.array.reshape(runs, self.people), self._first[: runs + 1], self._split.array.reshape(-1, PARTS), self._spot[:runs], self._rows.array, self._few[: runs + 1],
            self._table.array.reshape(-1, PART), self._edges[:runs], self._slot[:runs], self._runs[: groups + 1], self._person.array, self._code.array, self._counts, self._begin[:groups],
            self._in_run, self._base, self.size,
        )

    @cached_property
    def form(self) -> tuple[Any, ...]:
        """The codes as the kernels of ``shared_rows`` take them."""
        if self._filled != self.records:
            raise ValueError(f"only {self._filled} of {self.records} records have been put")
        return self._parts()

    @property
    def nbytes(self) -> int:
        """What is held so far, and the arrays with an entry a record or a run."""
        grown = (part.array for part in (self._near, self._split, self._rows, self._table, self._person, self._code))
        fixed = self._first, self._few, self._runs, self._spot, self._edges, self._slot, self._begin, self._counts, self._in_run, self._base, self.seat, self.sums, self.squares
        return sum(part.nbytes for part in (*grown, *fixed))

    def put(self, start: int, tile: NDArray[np.uint8], columns: NDArray[np.int64]) -> None:
        """The records from ``start`` on, the next ones: the codes in ``tile``, a row each, of the people in its ascending ``columns``. The
        tile's rows are written over."""
        tile, stop = np.ascontiguousarray(tile), start + tile.shape[0]
        if start != self._filled or start % GROUP or stop > self.records or (stop % GROUP and stop != self.records):
            raise ValueError(f"the records {start} to {stop} are not the next whole groups of {GROUP} after {self._filled} of {self.records}")
        if columns.shape != (self.people,) or columns[0] < 0 or columns[-1] >= tile.shape[1] or np.any(np.diff(columns) <= 0):
            raise ValueError(f"{tile.shape} codes don't hold {self.people} ascending people")
        put, missing = slice(start, stop), np.empty(tile.shape[0], np.int64)
        base, in_run, counts = self._base[put], self._in_run[put], self._counts[:, put]
        launch(_tally, tile, columns, self.size, base, in_run, counts, missing, self.sums[put], self.squares[put])
        if missing.any():
            raise ValueError(f"record {start + int(np.argmax(missing))} has a code above {MAXIMUM_CODE} (missing)")
        self._list(start, tile, base, in_run, counts)
        self._run(start, tile, in_run)
        self._filled = stop

    def _list(self, start: int, tile: NDArray[np.uint8], base: NDArray[np.int64], in_run: NDArray[np.bool_], counts: NDArray[np.uint16]) -> None:
        at, entries = np.empty(counts.shape, np.int64), self._person.array.size
        for low in range(0, tile.shape[0], GROUP):
            own = counts[:, low : low + GROUP]
            ends = entries + np.cumsum(own, dtype=np.int64).reshape(own.shape)
            at[:, low : low + GROUP], begin = ends - own, self._begin[(start + low) // GROUP]
            begin[0], begin[1:] = entries, ends[:, -1]
            entries = int(ends[-1, -1])
        more = entries - self._person.array.size
        self._reserve(self.nbytes + more * (self._person.array.itemsize + self._code.array.itemsize))
        self._person.extend(more)
        self._code.extend(more)
        launch(_write_lists, tile, self.people, self.size, base, in_run, counts, at, self._person.array, self._code.array)

    def _run(self, start: int, tile: NDArray[np.uint8], in_run: NDArray[np.bool_]) -> None:
        before = runs = int(self._runs[start // GROUP])
        for low in range(0, tile.shape[0], GROUP):
            members = start + low + np.flatnonzero(in_run[low : low + GROUP])
            count = -(-members.size // RUN)
            slot = self._slot[runs : runs + count]
            slot[:] = -1
            slot.reshape(-1)[: members.size] = members
            self.seat[members] = RUN * runs + np.arange(members.size)
            runs += count
            self._runs[(start + low) // GROUP + 1] = runs
        new, more = slice(before, runs), runs - before
        if not more:
            return
        # The most there can be. Only what is written of it takes memory.
        split, rows = np.empty((more, self.people, PARTS), np.uint16), np.empty((more, self.people), np.uint32)
        table, found = np.empty((more, PARTS * _COPIES**PART, PART), np.int8), np.empty(more, np.int64)
        self._reserve(self.nbytes + more * self.people * self._near.array.itemsize)
        self._near.extend(more * self.people)
        near, edges, spot = self._near.array.reshape(-1, self.people)[new], self._edges[new], self._spot[new]
        launch(_share, tile, np.where(self._slot[new] >= 0, self._slot[new] - start, -1), self.size, near, split, rows, table, edges, spot, found)
        lengths = found, edges[:, -1], spot[:, -1].copy()
        held = (self._split, split, PARTS), (self._table, table, PART), (self._rows, rows, 1)
        self._reserve(self.nbytes + sum(int(length.sum()) * width * part.itemsize for length, (_, part, width) in zip(lengths, held)))
        spot += self._rows.array.size + (np.cumsum(lengths[2]) - lengths[2])[:, None]
        for border, length in ((self._first, found), (self._few, edges[:, -1])):
            border[before + 1 : runs + 1] = border[before] + np.cumsum(length)
        for length, (growing, part, width) in zip(lengths, held):
            at = growing.array.size
            growing.extend(int(length.sum()) * width)
            for run in range(more):
                size = int(length[run]) * width
                growing.array[at : at + size] = part[run, : length[run]].reshape(-1)
                at += size
