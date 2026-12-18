"""The codes of a store's records in memory without loss, held by what people share.

Neighbouring records have few different rows of genotypes, however many people there are: a person's row over 32 of them is a pair of
haplotypes that many others carry too. So a table of the different rows and each person's place in it hold a run of records. A dosage
between whole genotypes, and a carrier of a record that hardly anybody carries, is one entry in a list.

Every record has a rule that says what a person has unless a list says otherwise: the nearest whole genotype for a record in a run, its
commonest code for any other. A record whose lists would take more than a byte a person either way is held as its codes.

A group of records needs no other group. So a store is read a few groups at a time, and none of it is ever held as a byte a code. And the codes themselves can lie on
a disk, from which the groups that a product needs next are read ``ahead``; what says where they are stays in memory."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import cached_property
from typing import Any, NamedTuple

import numba
import numpy as np
from numpy.typing import NDArray

from sv_pgs.code_arrays import MAXIMUM_CODE, MISSING_CODE
from sv_pgs.compiled import compiled, launch
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.filed_arrays import Disk, Filed, Growing

SIGNED_CODE_OFFSET = 127
"""``s = code - SIGNED_CODE_OFFSET`` lies in [-127, 127] for every stored code."""
RUN = 32
"""The most records of a run."""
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
_ENTRY = np.dtype(np.uint16).itemsize + np.dtype(np.int8).itemsize
"""The bytes of a list entry."""
_ROWS_OF_A_BLOCK = np.iinfo(np.uint8).max + 1
"""The most different rows of a run in a block of people: a byte says which one a person has. A run with more is halved."""
_ROWS_OF_ALL = np.iinfo(np.uint16).max + 1
"""The most in all blocks together, for the same reason: a row's number is 2 bytes."""
_FEWEST = PART // 2
"""A run is halved down to so many records at the most: four have 81 rows of whole genotypes and never too many."""
_COPIES = MAXIMUM_CODE // CODES_PER_DOSAGE + 1
"""The whole genotypes: 0, 1 and 2 copies. The rows of a part are numbers of ``PART`` digits to this base, 6,561 at the most."""
_HALF = CODES_PER_DOSAGE // 2
"""The most a code lies above the whole genotype that is nearest to it."""
_SPREAD = np.uint64(0x9E3779B97F4A7C15)
"""2^64 over the golden ratio: the upper half of a key's product with it says where the key stands (Knuth, volume 3, section 6.4)."""
_HALF_WORD = np.uint64(32)
_TABLES = 4
"""The tables ``_count`` counts in by turns."""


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
    ``seat`` is a record's place among all slots (-1: in no run), ``base`` its commonest code. Records with a ``line`` other
    than -1 are in neither: their codes are ``plain[line]``."""

    near: NDArray[np.uint8]
    first: NDArray[np.int64]
    split: NDArray[np.uint16]
    spot: NDArray[np.int64]
    rows: NDArray[np.uint16]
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
    line: NDArray[np.int64]
    plain: NDArray[np.int8]
    people: int


@compiled(nogil=True)
def stretch(codes, record, start, stop, held):
    """The signed codes of the people start to stop, in ``held``. The few rows of a block of people are looked up once, not once a person."""
    out, value = held[: stop - start], np.empty(_ROWS_OF_A_BLOCK, np.int8)
    if codes.line[record] >= 0:
        out[:] = codes.plain[codes.line[record], start:stop]
        return out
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
def _places(codes, records, start, stop, out):
    for k in numba.prange(records.shape[0]):
        # Numba leaves out what is written to an array it finds in the tuple, so each record's part is taken first.
        words, ahead, others, at = out.words[k].reshape(-1), out.ahead[k], out.others[out.first[k] : out.first[k + 1]], 0
        line = np.full(words.shape[0] * WORD, -SIGNED_CODE_OFFSET, np.int8)
        stretch(codes, records[k], start, stop, line)
        for w in range(words.shape[0]):
            if w % WARP == 0:
                ahead[w // WARP] = at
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
                        others[at] = part[i]
                        at += 1


@compiled(parallel=True, nogil=True)
def _count_between(codes, records, start, stop, counts):
    for k in numba.prange(records.shape[0]):
        line, between = np.empty(stop - start, np.int8), 0
        stretch(codes, records[k], start, stop, line)
        for i in range(stop - start):
            between += _differs(np.int64(line[i]) + SIGNED_CODE_OFFSET, True, 0)
        counts[k] = between


@compiled(nogil=True)
def _take(row, columns, line):
    for k in range(columns.shape[0]):
        line[k] = row[columns[k]]


@compiled(nogil=True)
def _count(line, counts):
    """counts[0, code] = the people with that code. Several tables, since a count can't rise twice in a row without waiting."""
    counts[:] = 0
    whole = line.shape[0] // _TABLES * _TABLES
    for k in range(0, whole, _TABLES):
        for table in range(_TABLES):
            counts[table, line[k + table]] += 1
    for k in range(whole, line.shape[0]):
        counts[0, line[k]] += 1
    for table in range(1, _TABLES):
        for code in range(counts.shape[1]):
            counts[0, code] += counts[table, code]


@compiled(nogil=True)
def _differs(code, in_run, most):
    return (code != 0) & (code != CODES_PER_DOSAGE) & (code != MAXIMUM_CODE) if in_run else code != most


@compiled(parallel=True, nogil=True)
def _tally(tile, columns, base, in_run, line_of, counts, missing, fractions, sums, squares):
    """The codes of the people ``columns`` go to the front of each row. From them each record's rule, how many people of each block differ
    from it, how many have no code and how many no whole number of copies, and the sums of its signed codes and their squares."""
    people = columns.shape[0]
    for task in numba.prange(tile.shape[0]):
        row = np.int64(task)
        line, many = tile[row, :people], np.empty((_TABLES, MISSING_CODE + 1), np.int64)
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
        # What the record takes in a run, in lists alone and as its codes, each in bytes times RUN.
        run, listed, plain = people + RUN * _ENTRY * between, RUN * _ENTRY * (people - many[0, most]), RUN * people
        whole, shared = plain < min(run, listed), run <= min(listed, plain)
        in_run[row], base[row], line_of[row] = shared, most - SIGNED_CODE_OFFSET, 0 if whole else -1
        missing[row], fractions[row], sums[row], squares[row] = many[0, MISSING_CODE], between, total, square
        for b in range(counts.shape[1]):
            found, part = 0, line[b * PEOPLE : min(people, (b + 1) * PEOPLE)]
            if not whole:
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


@compiled(parallel=True, nogil=True)
def _write_plain(tile, records, plain):
    for k in numba.prange(records.shape[0]):
        row, line = tile[records[k]], plain[k]
        for i in range(line.shape[0]):
            line[i] = np.int64(row[i]) - SIGNED_CODE_OFFSET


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


@compiled(nogil=True)
def _rows_of_run(tile, records, near, split, rows, table, edges, spot):
    """A run's different rows as the places of their parts (``split``), the rows of its parts (``table``) with their borders (``edges``), the rows that
    occur in each block of people (``rows``) with theirs (``spot``), each person's place among those (``near``), and how many there are; 0: too many."""
    people = near.shape[0]
    parts, many, who = np.empty((PARTS, people), np.uint16), np.empty(PARTS, np.int64), np.empty((PARTS, people), np.uint32)
    edges[0], spot[0] = 0, 0
    for q in range(PARTS):
        many[q] = _rows_of_part(tile, records[q * PART : (q + 1) * PART], parts[q], table[edges[q] :])
        edges[q + 1] = edges[q] + many[q]
    _pairs(parts[0], parts[1], many[1], who[0])
    found = _pairs(who[0], who[1], _pairs(parts[2], parts[PARTS - 1], many[PARTS - 1], who[1]), who[2])
    if found > _ROWS_OF_ALL:
        return 0
    seen, place, shown, written = np.full(found, -1), np.empty(found, np.int64), 0, 0
    for b in range(spot.shape[0] - 1):
        for i in range(b * PEOPLE, min(people, (b + 1) * PEOPLE)):
            row = np.int64(who[2, i])
            if seen[row] != b:
                if written - spot[b] == _ROWS_OF_A_BLOCK:
                    return 0
                seen[row], place[row], rows[written] = b, written - spot[b], row
                written += 1
                if row == shown:
                    for q in range(PARTS):
                        split[row, q] = edges[q] + parts[q, i]
                    shown += 1
            near[i] = place[row]
        spot[b + 1] = written
    return found


@compiled(parallel=True, nogil=True)
def _share(tile, members, slot, near, split, rows, table, edges, spot, found):
    """The runs [members, piece] that each 32 ``members`` (-1 at the end: none) come to. One with too many rows is halved, and its halves the same."""
    for task in numba.prange(members.shape[0]):
        run = np.int64(task)
        first, length, piece = 0, RUN, 0
        while first < RUN and members[run, first] >= 0:
            slot[run, piece] = -1
            slot[run, piece, :length] = members[run, first : first + length]
            found[run, piece] = _rows_of_run(
                tile, slot[run, piece], near[run, piece], split[run, piece], rows[run, piece], table[run, piece], edges[run, piece], spot[run, piece],
            )
            if found[run, piece]:
                first, piece = first + length, piece + 1
                length = first & -first  # the other half, or the next as long as the halves before together
            else:
                length //= 2


class Held(NamedTuple):
    """The bytes that some records' codes take."""

    codes: int
    """Read a group after another, from memory or a disk."""
    places: int
    """What says where they are, always in memory."""


class SharedCodes:
    """The codes [records, people] of a store's records, held by what people share; put a few whole groups at a time in the records' order,
    before any is read. Beside each record are the ``sums`` and ``squares`` of its signed codes and how many people have no whole number of copies
    (``fractions``).

    With a ``disk`` the codes lie there. ``reserve`` is told what all of it takes of the memory, in bytes, before it grows."""

    def __init__(self, records: int, people: int, reserve: Callable[[int], None] = lambda _bytes: None, disk: Disk | None = None) -> None:
        self.records, self.people, self._reserve, self._filled, self._disk = int(records), int(people), reserve, 0, disk

        def codes(dtype: Any) -> Growing:
            return Growing(dtype) if disk is None else Filed(dtype, disk)

        blocks, groups = -(-self.people // PEOPLE), -(-self.records // GROUP)
        self._near, self._split, self._rows, self._table = codes(np.uint8), codes(np.uint16), codes(np.uint16), codes(np.int8)
        self._person, self._code, self._plain = codes(np.uint16), codes(np.int8), codes(np.int8)
        self._first, self._few = Growing(np.int64), Growing(np.int64)
        self._spot, self._edges, self._slot = Growing(np.int64), Growing(np.int64), Growing(np.int64)
        self._first.extend(1)
        self._few.extend(1)
        self._runs, self._begin, self._counts = np.zeros(groups + 1, np.int64), np.empty((groups, blocks + 1), np.int64), np.zeros((groups, blocks, GROUP), np.uint16)
        self._in_run, self._seat, self._line = np.empty(self.records, np.bool_), np.full(self.records, -1), np.full(self.records, -1)
        self._base, self.fractions = np.empty(self.records, np.int64), np.empty(self.records, np.int64)
        self.sums, self.squares = np.empty(self.records, np.int64), np.empty(self.records, np.int64)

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
        return Shared(
            near=self._near.array.reshape(-1, self.people), first=self._first.array, split=self._split.array.reshape(-1, PARTS),
            spot=self._spot.array.reshape(-1, self._begin.shape[1]), rows=self._rows.array, few=self._few.array, table=self._table.array.reshape(-1, PART),
            edges=self._edges.array.reshape(-1, PARTS + 1), slot=self._slot.array.reshape(-1, RUN), runs=self._runs, person=self._person.array, code=self._code.array,
            counts=self._counts, begin=self._begin, in_run=self._in_run, base=self._base, seat=self._seat, line=self._line,
            plain=self._plain.array.reshape(-1, self.people), people=PEOPLE,
        )

    @property
    def nbytes(self) -> int:
        """What is held so far, and the arrays with an entry a record."""
        return sum(self.held)

    @property
    def held(self) -> Held:
        """``nbytes``, those of the codes and those that say where they are."""
        codes = sum(part.array.nbytes for part in (self._near, self._split, self._rows, self._table, self._person, self._code, self._plain))
        return Held(codes, sum(part.array.nbytes for part in self._growing) - codes + self._by_record)

    @property
    def _growing(self) -> list[Growing]:
        return [part for part in vars(self).values() if isinstance(part, Growing)]

    @property
    def _by_record(self) -> int:
        return sum(part.nbytes for part in vars(self).values() if isinstance(part, np.ndarray))

    def _grow(self, *wanted: tuple[Growing, int]) -> list[NDArray[Any]]:
        """The new ends of these arrays, so many entries each."""
        self._reserve(self._by_record + sum(part.takes(part.array.size) for part in self._growing) + sum(part.takes(int(count)) for part, count in wanted))
        for part, count in wanted:
            part.extend(int(count))
        return [part.array[part.array.size - int(count) :] for part, count in wanted]

    def put(self, start: int, tile: NDArray[np.uint8], columns: NDArray[np.int64]) -> None:
        """The records from ``start`` on, the next ones: the codes in ``tile``, a row each, of the people in its ascending ``columns``. The
        tile's rows are written over."""
        tile, stop = np.ascontiguousarray(tile), start + tile.shape[0]
        if start != self._filled or start % GROUP or stop > self.records or (stop % GROUP and stop != self.records):
            raise ValueError(f"the records {start} to {stop} are not the next whole groups of {GROUP} after {self._filled} of {self.records}")
        if columns.shape != (self.people,) or columns[0] < 0 or columns[-1] >= tile.shape[1] or np.any(np.diff(columns) <= 0):
            raise ValueError(f"{tile.shape} codes don't hold {self.people} ascending people")
        put, missing = slice(start, stop), np.empty(tile.shape[0], np.int64)
        base, in_run, line = self._base[put], self._in_run[put], self._line[put]
        launch(_tally, tile, columns, base, in_run, line, self._counts[start // GROUP :], missing, self.fractions[put], self.sums[put], self.squares[put])
        if missing.any():
            line[:] = -1
            raise ValueError(f"record {start + int(np.argmax(missing))} has a code above {MAXIMUM_CODE} (missing)")
        whole, held = np.flatnonzero(line >= 0), self._plain.array.size // self.people
        line[whole] = held + np.arange(whole.size)
        launch(_write_plain, tile, whole, self._grow((self._plain, whole.size * self.people))[0].reshape(-1, self.people))
        self._list(slice(start // GROUP, -(-stop // GROUP)), tile, base, in_run)
        self._run(start, tile, in_run)
        self._filled = stop

    def _list(self, groups: slice, tile: NDArray[np.uint8], base: NDArray[np.int64], in_run: NDArray[np.bool_]) -> None:
        counts, begin, before = self._counts[groups], self._begin[groups], self._person.array.size
        ends = before + np.cumsum(counts, dtype=np.int64).reshape(counts.shape)
        at = ends - counts
        begin[:, 0], begin[:, 1:] = at[:, 0, 0], ends[:, :, -1]
        more = int(ends[-1, -1, -1]) - before
        self._grow((self._person, more), (self._code, more))
        launch(_write_lists, tile, self.people, base, in_run, counts, at, self._person.array, self._code.array)

    def _run(self, start: int, tile: NDArray[np.uint8], in_run: NDArray[np.bool_]) -> None:
        own = [low + np.flatnonzero(in_run[low : low + GROUP]) for low in range(0, tile.shape[0], GROUP)]
        begun = np.cumsum([0, *(-(-records.size // RUN) for records in own)])
        members = np.full((begun[-1], RUN), -1)
        for records, first in zip(own, begun):
            members.reshape(-1)[first * RUN : first * RUN + records.size] = records
        # The most there can be. Only what is written of it takes memory.
        blocks, shape = self._begin.shape[1] - 1, (members.shape[0], RUN // _FEWEST)
        most = min(self.people, _ROWS_OF_A_BLOCK * blocks)
        slot, near, split = np.empty((*shape, RUN), np.int64), np.empty((*shape, self.people), np.uint8), np.empty((*shape, most, PARTS), np.uint16)
        rows, table = np.empty((*shape, most), np.uint16), np.empty((*shape, PARTS * min(self.people, _COPIES**PART), PART), np.int8)
        edges, spot, found = np.empty((*shape, PARTS + 1), np.int64), np.empty((*shape, blocks + 1), np.int64), np.zeros(shape, np.int64)
        launch(_share, tile, members, slot, near, split, rows, table, edges, spot, found)
        made, before = np.nonzero(found), int(self._runs[start // GROUP])
        self._runs[start // GROUP + 1 : start // GROUP + 1 + len(own)] = before + np.searchsorted(made[0], begun[1:])
        slot, edges, spot, found = slot[made], edges[made], spot[made], found[made]
        seats, there = RUN * (before + np.arange(found.size))[:, None] + np.arange(RUN), slot >= 0
        slot[there] += start
        self._seat[slot[there]] = seats[there]
        lengths = np.full(found.size, self.people), found * PARTS, spot[:, -1].copy(), edges[:, -1] * PART
        spot += self._rows.array.size + (np.cumsum(lengths[2]) - lengths[2])[:, None]
        first, few = self._first.array[-1] + np.cumsum(found), self._few.array[-1] + np.cumsum(edges[:, -1])
        of_runs = (self._slot, slot), (self._edges, edges), (self._spot, spot), (self._first, first), (self._few, few)
        of_rows = (self._near, near), (self._split, split), (self._rows, rows), (self._table, table)
        ends = self._grow(*((held, part.size) for held, part in of_runs), *((held, length.sum()) for (held, _), length in zip(of_rows, lengths)))
        for (_, part), end in zip(of_runs, ends):
            end[:] = part.reshape(-1)
        for (_, part), length, end in zip(of_rows, lengths, ends[len(of_runs) :]):
            stops = np.cumsum(length)
            for run, piece, size, stop in zip(*made, length, stops):
                end[stop - size : stop] = part[run, piece].reshape(-1)[:size]

    def ahead(self, records: NDArray[np.int64]) -> None:
        """A product with ``records`` comes next: the codes of their groups are read from the disk now, beside whatever else runs."""
        if self._disk is None or self._disk.is_memory:
            return
        groups = np.unique(records // GROUP)
        for own in np.split(groups, np.flatnonzero(np.diff(groups) != 1) + 1):
            if own.size:
                self._disk.ahead(self._codes_of(int(own[0]), int(own[-1]) + 1))

    def _codes_of(self, first: int, last: int) -> Iterator[tuple[Any, int, int]]:
        """Where the codes of the groups from ``first`` to before ``last`` lie: each array and the numbers of its entries."""
        run, end = self._runs[first], self._runs[last]
        lines = self._line[first * GROUP : last * GROUP]
        if end > run:
            spot = self._spot.array.reshape(-1, self._begin.shape[1])
            yield self._near, run * self.people, end * self.people
            yield self._split, self._first.array[run] * PARTS, self._first.array[end] * PARTS
            yield self._rows, spot[run, 0], spot[end - 1, -1]
            yield self._table, self._few.array[run] * PART, self._few.array[end] * PART
        for part in (self._person, self._code):
            yield part, self._begin[first, 0], self._begin[last - 1, -1]
        if (whole := lines[lines >= 0]).size:
            yield self._plain, whole[0] * self.people, (whole[-1] + 1) * self.people

    def signed(self, records: NDArray[np.int64], out: NDArray[np.int8] | None = None) -> NDArray[np.int8]:
        """The codes less SIGNED_CODE_OFFSET of ``records``, a row each, in a new array or in the first columns of ``out``."""
        if out is None:
            out = np.empty((records.shape[0], self.people), dtype=np.int8)
        if out.shape[0] != records.shape[0] or out.shape[1] < self.people or np.any((records < 0) | (records >= self.records)):
            raise ValueError(f"{out.shape} has no row of {self.people} people for each of {records.shape[0]} records")
        launch(_signed, self.arrays, records, self.people, out)
        return out

    def fractions_among(self, records: NDArray[np.int64], people: range) -> NDArray[np.int64]:
        """How many codes of each of ``records`` are no whole number of copies among ``people``."""
        found = self.fractions[records]
        if len(people) < self.people:
            some = np.flatnonzero(found)
            counts = np.empty(some.size, np.int64)
            launch(_count_between, self.arrays, records[some], people.start, people.stop, counts)
            found[some] = counts
        return found

    def places(self, records: NDArray[np.int64], out: Places, people: range) -> None:
        """``records`` as a card takes them for these ``people``, into ``out``, where ``first`` stands already, by their ``fractions_among`` them."""
        launch(_places, self.arrays, records, people.start, people.stop, out)


class HeldRecords(NamedTuple):
    """A source's records in their order: number i is number ``places`` [i] of the host's ``codes``, with ``means`` [i] and ``scales`` [i] on the host, and no packed piece crosses
    one of the ``borders``. ``devices`` are the source's cards. Of a single one ``packed`` are these records there, for all people (``packed_genotypes``), else None."""

    codes: SharedCodes
    places: NDArray[np.int64]
    borders: NDArray[np.int64]
    means: NDArray[np.float64]
    scales: NDArray[np.float64]
    devices: tuple[int, ...]
    packed: Any
