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
from typing import Any, NamedTuple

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
PEOPLE = 1024
"""The people of a block, who stand together in every list and table: their part of 64 float64 columns fills half a core's second-level cache."""
WARP = 32
"""The threads of a card that work in step. They read a word of 2-bit places each."""
WORD = 16
"""The people whose places are a word of 4 bytes."""
_COPIES = MAXIMUM_CODE // CODES_PER_DOSAGE + 1
"""The whole genotypes: 0, 1 and 2 copies. The rows of a part are numbers of ``PART`` digits to this base, 6,561 at the most."""
_HALF = CODES_PER_DOSAGE // 2
"""The most a code lies above the whole genotype that is nearest to it."""
_SPREAD = np.uint64(0x9E3779B97F4A7C15)
"""2^64 over the golden ratio: the upper half of a key's product with it says where the key stands (Knuth, volume 3, section 6.4)."""
_HALF_WORD = np.uint64(32)


class Places(NamedTuple):
    """Some records as a card takes them. ``words`` [record][group of WARP * WORD people][WARP] hold a person's copies in 2 bits, the first in the lowest,
    or ``_COPIES`` for a code between. Those codes, signed, stand in ``others`` in the order of the people, a record's from ``first`` [record] on, and ``ahead``
    [record][group] counts its ones in the groups before. ``first`` has one entry more, the last record's end."""

    first: Any
    words: Any
    ahead: Any
    others: Any


class Shared(NamedTuple):
    """What the kernels read. For run u ``near[u]`` is each person's place among the ``rows`` of their block (from ``spot[u, block]`` on), a row r is the
    places ``split[first[u] + r]`` of its parts, part q's rows are ``table[few[u] + edges[u, q] :]``, its records ``slot[u]`` (-1: none). Group g has the
    runs from ``runs[g]`` on, and in block b the list entries (``person`` of the block, ``code``) from ``begin[g, b]`` on, ``counts[g, b, j]`` for its record j.
    ``seat`` is a record's place among all slots (-1: in no run), ``base`` its commonest code outside a run and 0 in one."""

    near: NDArray[np.uint16]
    first: NDArray[np.int64]
    split: NDArray[np.uint16]
    spot: NDArray[np.int64]
    rows: NDArray[np.uint32]
    few: NDArray[np.int64]
    table: NDArray[np.int8]
    edges: NDArray[np.int64]
    slot: NDArray[np.int64]
    runs: NDArray[np.int64]
    person: NDArray[np.uint16]
    code: NDArray[np.int8]
    counts: NDArray[np.uint16]
    begin: NDArray[np.int64]
    in_run: NDArray[np.bool_]
    base: NDArray[np.int64]
    seat: NDArray[np.int64]
    people: int


@compiled(nogil=True)
def stretch(codes, record, start, stop, held):
    """The signed codes of the people start to stop, in ``held``. The few rows of a block of people are looked up once, not once a person."""
    out, value = held[: stop - start], np.empty(codes.people, np.int8)
    group, own, seat = record // GROUP, record % GROUP, codes.seat[record]
    u, q, j = seat // RUN, seat % RUN // PART, seat % PART
    for b in range(start // codes.people, -(-stop // codes.people)):
        zero = b * codes.people
        low, high = max(start, zero), min(stop, zero + codes.people)
        part = out[low - start : high - start]
        if seat < 0:
            part[:] = codes.base[record]
        else:
            here, place = codes.rows[codes.spot[u, b] : codes.spot[u, b + 1]], codes.near[u, low:high]
            for t in range(here.shape[0]):
                value[t] = codes.table[codes.few[u] + np.int64(codes.split[codes.first[u] + np.int64(here[t]), q]), j]
            for i in range(part.shape[0]):
                part[i] = value[np.int64(place[i])]
        entry, before = codes.begin[group, b], codes.counts[group, b, :own]
        for other in range(before.shape[0]):
            entry += np.int64(before[other])
        for at in range(entry, entry + np.int64(codes.counts[group, b, own])):
            person = zero + np.int64(codes.person[at])
            if low <= person < high:
                out[person - start] = codes.code[at]
    return out


@compiled(parallel=True, nogil=True)
def _signed(codes, records, people, out):
    for row in numba.prange(records.shape[0]):
        stretch(codes, records[row], 0, people, out[row])


@compiled(parallel=True, nogil=True)
def _places(codes, records, people, out):
    for k in numba.prange(records.shape[0]):
        words, ahead, at = out.words[k].reshape(-1), out.ahead[k], out.first[k]
        line = np.full(words.shape[0] * WORD, -SIGNED_CODE_OFFSET, np.int8)
        stretch(codes, records[k], 0, people, line)
        for w in range(words.shape[0]):
            if w % WARP == 0:
                ahead[w // WARP] = at - out.first[k]
            word, between, part = np.uint32(0), 0, line[w * WORD : (w + 1) * WORD]
            for i in range(WORD):
                code = np.int64(part[i]) + SIGNED_CODE_OFFSET
                other = _differs(code, True, 0)
                word |= np.uint32((_COPIES if other else code // CODES_PER_DOSAGE) << 2 * i)
                between += other
            words[w] = word
            if between:
                for i in range(WORD):
                    if _differs(np.int64(part[i]) + SIGNED_CODE_OFFSET, True, 0):
                        out.others[at] = part[i]
                        at += 1


@compiled(nogil=True)
def _differs(code, in_run, most):
    return (code != 0) & (code != CODES_PER_DOSAGE) & (code != MAXIMUM_CODE) if in_run else code != most


@compiled(parallel=True, nogil=True)
def _tally(tile, columns, base, in_run, counts, missing, fractions, sums, squares):
    """The codes of the people ``columns`` go to the front of each row. From them each record's rule, how many people of each block differ
    from it, how many have no code and how many no whole number of copies, and the sums of its signed codes and their squares."""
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
        missing[row], fractions[row], sums[row], squares[row] = many[0, MISSING_CODE], between, total, square
        for b in range(counts.shape[1]):
            found, part = 0, line[b * PEOPLE : min(people, (b + 1) * PEOPLE)]
            for i in range(part.shape[0]):
                found += _differs(part[i], shared, most)
            counts[row // GROUP, b, row % GROUP] = found


@compiled(parallel=True, nogil=True)
def _write_lists(tile, people, base, in_run, counts, at, person, code):
    """Whoever differs from a record's rule, each block's people from the entry ``at`` on."""
    for task in numba.prange(tile.shape[0]):
        row = np.int64(task)
        most, group, own = np.int64(base[row]) + SIGNED_CODE_OFFSET, row // GROUP, row % GROUP
        for b in range(counts.shape[1]):
            if not counts[group, b, own]:
                continue
            entry, part = at[group, b, own], tile[row, b * PEOPLE : min(people, (b + 1) * PEOPLE)]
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
def _share(tile, records, near, split, rows, table, edges, spot, found):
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
            for i in range(b * PEOPLE, min(people, (b + 1) * PEOPLE)):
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
    before any is read. Beside each record are the ``sums`` and ``squares`` of its signed codes and how many people have no whole number of copies
    (``fractions``).

    ``reserve`` is told what all of it takes, in bytes, before it grows."""

    def __init__(self, records: int, people: int, reserve: Callable[[int], None] = lambda _bytes: None) -> None:
        self.records, self.people, self._reserve = int(records), int(people), reserve
        blocks, groups = -(-self.people // PEOPLE), -(-self.records // GROUP)
        most = groups * (GROUP // RUN)
        self._near, self._split, self._rows, self._table = _Growing(np.uint16), _Growing(np.uint16), _Growing(np.uint32), _Growing(np.int8)
        self._person, self._code, self._filled = _Growing(np.uint16), _Growing(np.int8), 0
        self._first, self._few, self._runs = np.zeros(most + 1, np.int64), np.zeros(most + 1, np.int64), np.zeros(groups + 1, np.int64)
        self._spot, self._edges, self._slot = np.empty((most, blocks + 1), np.int64), np.empty((most, PARTS + 1), np.int64), np.empty((most, RUN), np.int64)
        self._begin, self._counts = np.empty((groups, blocks + 1), np.int64), np.zeros((groups, blocks, GROUP), np.uint16)
        self._in_run, self._base, self._seat = np.empty(self.records, np.bool_), np.empty(self.records, np.int64), np.full(self.records, -1)
        self.sums, self.squares, self.fractions = (np.empty(self.records, np.int64) for _ in range(3))

    @classmethod
    def of(cls, signed: NDArray[np.int8]) -> SharedCodes:
        """The signed codes [records, people] of a block."""
        codes = cls(*signed.shape)
        codes.put(0, signed.view(np.uint8) + np.uint8(SIGNED_CODE_OFFSET), np.arange(signed.shape[1]))
        return codes

    @cached_property
    def arrays(self) -> Shared:
        """The codes as the kernels take them."""
        if self._filled != self.records:
            raise ValueError(f"only {self._filled} of {self.records} records have been put")
        runs = int(self._runs[-1])
        return Shared(
            near=self._near.array.reshape(runs, self.people), first=self._first[: runs + 1], split=self._split.array.reshape(-1, PARTS), spot=self._spot[:runs],
            rows=self._rows.array, few=self._few[: runs + 1], table=self._table.array.reshape(-1, PART), edges=self._edges[:runs], slot=self._slot[:runs], runs=self._runs,
            person=self._person.array, code=self._code.array, counts=self._counts, begin=self._begin, in_run=self._in_run, base=self._base, seat=self._seat, people=PEOPLE,
        )

    @property
    def nbytes(self) -> int:
        """What is held so far, and the arrays with an entry a record or a run."""
        grown = (part.array for part in (self._near, self._split, self._rows, self._table, self._person, self._code))
        fixed = self._first, self._few, self._runs, self._spot, self._edges, self._slot, self._begin, self._counts, self._in_run, self._base, self._seat
        return sum(part.nbytes for part in (*grown, *fixed, self.sums, self.squares, self.fractions))

    def put(self, start: int, tile: NDArray[np.uint8], columns: NDArray[np.int64]) -> None:
        """The records from ``start`` on, the next ones: the codes in ``tile``, a row each, of the people in its ascending ``columns``. The
        tile's rows are written over."""
        tile, stop = np.ascontiguousarray(tile), start + tile.shape[0]
        if start != self._filled or start % GROUP or stop > self.records or (stop % GROUP and stop != self.records):
            raise ValueError(f"the records {start} to {stop} are not the next whole groups of {GROUP} after {self._filled} of {self.records}")
        if columns.shape != (self.people,) or columns[0] < 0 or columns[-1] >= tile.shape[1] or np.any(np.diff(columns) <= 0):
            raise ValueError(f"{tile.shape} codes don't hold {self.people} ascending people")
        put, missing = slice(start, stop), np.empty(tile.shape[0], np.int64)
        base, in_run = self._base[put], self._in_run[put]
        launch(_tally, tile, columns, base, in_run, self._counts[start // GROUP :], missing, self.fractions[put], self.sums[put], self.squares[put])
        if missing.any():
            raise ValueError(f"record {start + int(np.argmax(missing))} has a code above {MAXIMUM_CODE} (missing)")
        self._list(slice(start // GROUP, -(-stop // GROUP)), tile, base, in_run)
        self._run(start, tile, in_run)
        self._filled = stop

    def _list(self, groups: slice, tile: NDArray[np.uint8], base: NDArray[np.int64], in_run: NDArray[np.bool_]) -> None:
        counts, begin = self._counts[groups], self._begin[groups]
        ends = self._person.array.size + np.cumsum(counts, dtype=np.int64).reshape(counts.shape)
        at = ends - counts
        begin[:, 0], begin[:, 1:] = at[:, 0, 0], ends[:, :, -1]
        more = int(ends[-1, -1, -1]) - self._person.array.size
        self._reserve(self.nbytes + more * (self._person.array.itemsize + self._code.array.itemsize))
        self._person.extend(more)
        self._code.extend(more)
        launch(_write_lists, tile, self.people, base, in_run, counts, at, self._person.array, self._code.array)

    def _run(self, start: int, tile: NDArray[np.uint8], in_run: NDArray[np.bool_]) -> None:
        before = runs = int(self._runs[start // GROUP])
        for low in range(0, tile.shape[0], GROUP):
            members = start + low + np.flatnonzero(in_run[low : low + GROUP])
            count = -(-members.size // RUN)
            slot = self._slot[runs : runs + count]
            slot[:] = -1
            slot.reshape(-1)[: members.size] = members
            self._seat[members] = RUN * runs + np.arange(members.size)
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
        launch(_share, tile, np.where(self._slot[new] >= 0, self._slot[new] - start, -1), near, split, rows, table, edges, spot, found)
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

    def signed(self, records: NDArray[np.int64], out: NDArray[np.int8] | None = None) -> NDArray[np.int8]:
        """The codes less SIGNED_CODE_OFFSET of ``records``, a row each, in a new array or in the first columns of ``out``."""
        if out is None:
            out = np.empty((records.shape[0], self.people), dtype=np.int8)
        if out.shape[0] != records.shape[0] or out.shape[1] < self.people or np.any((records < 0) | (records >= self.records)):
            raise ValueError(f"{out.shape} has no row of {self.people} people for each of {records.shape[0]} records")
        launch(_signed, self.arrays, records, self.people, out)
        return out

    def places(self, records: NDArray[np.int64], out: Places) -> None:
        """``records`` as a card takes them, into ``out``, whose ``others`` have room for as many codes as these records have ``fractions``."""
        out.first[0] = 0
        np.cumsum(self.fractions[records], out=out.first[1:])
        launch(_places, self.arrays, records, self.people, out)
