"""The codes of a store's records in memory without loss, held by what people share.

Neighbouring records have few different rows of genotypes, however many people there are: a person's row over 32 of them is a pair of
haplotypes that many others carry too. So a table of the different rows and each person's place in it hold a run of records. A dosage
between whole genotypes, and a carrier of a record that hardly anybody carries, is one entry in a list.

Every record has a rule that says what a person has unless a list says otherwise: the nearest whole genotype for a record in a run, its
commonest code for any other. A record whose lists would take more than a byte a person either way is held as its codes.

A group of records needs no other group. So a store is read a few groups at a time, and none of it is ever held as a byte a code. And the codes themselves can lie on
a disk, from which the groups that a product needs next are read ``ahead``; what says where they are stays in memory."""
from __future__ import annotations

import errno
import io
import math
import mmap
import os
import shutil
import sys
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from functools import cached_property
from pathlib import Path
from typing import Any, NamedTuple

import numba
import numpy as np
from numpy.typing import NDArray
from scipy.stats import t as student_t

from sv_pgs._typing import I64Array
from sv_pgs.code_arrays import MAXIMUM_CODE, MISSING_CODE, _pread_exact, scratch
from sv_pgs.codes_together import TOGETHER, lowest, ones, unlike
from sv_pgs.compiled import compiled, launch
from sv_pgs.dosage_store import CODES_PER_DOSAGE, DosageStore, StoreRowReader, finish
from sv_pgs.finished import Unit
from sv_pgs.memory_broker import HOST, TooLittleMemory, begin, current_broker
from sv_pgs.progress import GB, log, timing

# 8-bit store code offset.
SIGNED_CODE_OFFSET = 127
"""``s = code - SIGNED_CODE_OFFSET`` lies in [-127, 127] for every stored code."""
# Records whose rows are looked up at once: longer runs have more different rows, shorter ones a byte a person more often; it changes memory and time alone.
RUN = 32
"""The most records of a run."""
# Records with at most 3^8 = 6,561 rows of whole genotypes, whose numbers fit in 2 bytes; it changes memory and time alone.
PART = 8
"""The records of a part of a run. A row of a run is held as the places of its parts among the different rows of each part."""
PARTS = RUN // PART
# Records whose lists stand together, a block of people at a time; it changes memory and time alone.
GROUP = 512
"""The records whose runs and lists stand together: the lists by people first, then by record."""
PEOPLE = 1024
"""The people of a block, who stand together in every list and table: their part of 64 float64 columns fills half a core's second-level cache."""
# Threads of a warp on an NVIDIA card (CUDA C++ Programming Guide).
WARP = 32
"""The threads of a card that work in step. They read a word of 2-bit places each."""
# Places of 2 bits in a word of 32.
WORD = 16
"""The people whose places are a word of 4 bytes."""
_ENTRY = np.dtype(np.uint16).itemsize + np.dtype(np.int8).itemsize
"""The bytes of a list entry."""
_ROWS_OF_A_BLOCK = np.iinfo(np.uint8).max + 1
"""The most different rows of a run in a block of people: a byte says which one a person has. A run with more is halved."""
_ROWS_OF_ALL = np.iinfo(np.uint16).max + 1
"""The most in all blocks together, for the same reason: a row's number is 2 bytes."""
_FEWEST = PART // 2
"""The records whose copies fill a byte, at 2 bits each. A run is halved down to so many at the most: four have 81 rows of whole genotypes and never too many."""
_BYTE = np.iinfo(np.uint8).bits
_COPIES = MAXIMUM_CODE // CODES_PER_DOSAGE + 1
"""The whole genotypes: 0, 1 and 2 copies. The rows of a part are numbers of ``PART`` digits to this base, 6,561 at the most."""
_HALF = CODES_PER_DOSAGE // 2
"""The most a code lies above the whole genotype that is nearest to it."""
_SPREAD = np.uint64(0x9E3779B97F4A7C15)
"""2^64 over the golden ratio: the upper half of a key's product with it says where the key stands (Knuth, volume 3, section 6.4)."""
# Half the bits of a word of 64.
_HALF_WORD = np.uint64(32)
# Tables counted in by turns, so that no count waits for the one before; it changes the time alone.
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
                other = _between(code)
                word |= np.uint32((_COPIES if other else code // CODES_PER_DOSAGE) << 2 * i)
                between += other
            words[w] = word
            if between:
                for i in range(WORD):
                    if _between(np.int64(part[i]) + SIGNED_CODE_OFFSET):
                        others[at] = part[i]
                        at += 1


@compiled(parallel=True, nogil=True)
def _count_between(codes, records, start, stop, counts):
    for k in numba.prange(records.shape[0]):
        line, between = np.empty(stop - start, np.int8), 0
        stretch(codes, records[k], start, stop, line)
        for i in range(stop - start):
            between += _between(np.int64(line[i]) + SIGNED_CODE_OFFSET)
        counts[k] = between


@compiled(parallel=True, nogil=True)
def _add_up(codes, records, start, stop, sums):
    for k in numba.prange(records.shape[0]):
        sums[k] = stretch(codes, records[k], start, stop, np.empty(stop - start, np.int8)).sum()


@compiled(nogil=True)
def _take(row, columns, line):
    for k in range(columns.shape[0]):
        line[k] = row[columns[k]]


@compiled(nogil=True)
def _count(line, counts, whole):
    """counts[0, code] = the people with that code, and whole[b, copies] those of each block with so many whole copies. The others are looked at one by one and counted in
    several tables, since a count can't rise twice in a row without waiting."""
    counts[:] = 0
    whole[:] = 0
    for start in range(0, line.shape[0], TOGETHER):
        people, own = min(TOGETHER, line.shape[0] - start), whole[start // PEOPLE]
        not_none, not_one, not_two = unlike(line, start, 0), unlike(line, start, CODES_PER_DOSAGE), unlike(line, start, MAXIMUM_CODE)
        own[0] += people - ones(not_none)
        own[1] += people - ones(not_one)
        own[2] += people - ones(not_two)
        left = not_none & not_one & not_two
        while left != np.uint64(0):
            i = start + lowest(left)
            counts[i % _TABLES, line[i]] += 1
            left = left & (left - np.uint64(1))
    for table in range(1, _TABLES):
        for code in range(counts.shape[1]):
            counts[0, code] += counts[table, code]
    for b in range(whole.shape[0]):
        for copies in range(_COPIES):
            counts[0, copies * CODES_PER_DOSAGE] += whole[b, copies]


@compiled(nogil=True)
def _between(code):
    return (code != 0) & (code != CODES_PER_DOSAGE) & (code != MAXIMUM_CODE)


@compiled(nogil=True, forceinline=True)
def _apart(part, start, in_run, most):
    """The word of those among the ``TOGETHER`` people from ``start`` on who differ from the record's rule: in a run a whole number of copies, else the code ``most``."""
    if in_run:
        return unlike(part, start, 0) & unlike(part, start, CODES_PER_DOSAGE) & unlike(part, start, MAXIMUM_CODE)
    return unlike(part, start, most)


@compiled(nogil=True)
def _tally(tile, columns, base, in_run, line_of, counts, missing, fractions, sums, squares):
    """The codes of the people ``columns`` go to the front of each row of a group. From them each record's rule, how many people of each block differ
    from it, how many have no code and how many no whole number of copies, and the sums of its signed codes and their squares."""
    people = columns.shape[0]
    many, whole = np.empty((_TABLES, MISSING_CODE + 1), np.int64), np.empty((counts.shape[0], _COPIES), np.int64)
    for row in range(tile.shape[0]):
        line = tile[row, :people]
        if columns[people - 1] != people - 1:
            _take(tile[row], columns, line)
        _count(line, many, whole)
        most, between, total, square = np.argmax(many[0]), people, np.int64(0), np.int64(0)
        for code in range(0, MAXIMUM_CODE + 1, CODES_PER_DOSAGE):
            between -= many[0, code]
        for code in range(MAXIMUM_CODE + 1):
            signed = code - SIGNED_CODE_OFFSET
            total += many[0, code] * signed
            square += many[0, code] * signed * signed
        # What the record takes in a run, in lists alone and as its codes, each in bytes times RUN.
        run, listed, plain = people + RUN * _ENTRY * between, RUN * _ENTRY * (people - many[0, most]), RUN * people
        plainly, shared = plain < min(run, listed), run <= min(listed, plain)
        in_run[row], base[row], line_of[row] = shared, most - SIGNED_CODE_OFFSET, 0 if plainly else -1
        missing[row], fractions[row], sums[row], squares[row] = many[0, MISSING_CODE], between, total, square
        for b in range(counts.shape[0]):
            found, part = 0, line[b * PEOPLE : min(people, (b + 1) * PEOPLE)]
            if shared:
                found = part.shape[0] - whole[b].sum()
            elif not plainly:
                for start in range(0, part.shape[0], TOGETHER):
                    found += ones(unlike(part, start, most))
            counts[b, row] = found


@compiled(nogil=True)
def _write_lists(tile, people, base, in_run, counts, at, person, code):
    """Whoever differs from a record's rule, each block's people from the entry ``at`` on."""
    for row in range(tile.shape[0]):
        most = np.int64(base[row]) + SIGNED_CODE_OFFSET
        for b in range(counts.shape[0]):
            if not counts[b, row]:
                continue
            entry, part = at[b, row], tile[row, b * PEOPLE : min(people, (b + 1) * PEOPLE)]
            for start in range(0, part.shape[0], TOGETHER):
                left = _apart(part, start, in_run[row], most)
                while left != np.uint64(0):
                    i = start + lowest(left)
                    person[entry], code[entry] = i, np.int64(part[i]) - SIGNED_CODE_OFFSET
                    entry, left = entry + 1, left & (left - np.uint64(1))


@compiled(nogil=True)
def _write_plain(tile, records, plain):
    for k in range(records.shape[0]):
        row, line = tile[records[k]], plain[k]
        for i in range(line.shape[0]):
            line[i] = np.int64(row[i]) - SIGNED_CODE_OFFSET


@compiled(nogil=True)
def _copies_of(tile, records, rows):
    """Each person's copies of a run's ``records`` (-1: none), a byte for every ``_FEWEST`` of them, the first one's 2 bits lowest, in the lower half of ``rows``."""
    parts = RUN // _FEWEST
    rows[parts:] = 0
    for start in range(0, rows.shape[1], PEOPLE):
        for q in range(parts):
            copies = rows[parts + q, start : start + PEOPLE]
            for record in records[q * _FEWEST : (q + 1) * _FEWEST][::-1]:
                if record >= 0:
                    line = tile[record, start : start + PEOPLE]
                    for i in range(copies.shape[0]):
                        copies[i] = copies[i] << 2 | (line[i] > _HALF) + (line[i] > CODES_PER_DOSAGE + _HALF)


@compiled(nogil=True)
def _join(first, second, number, keys, rows):
    """``rows``: the number of each person's bytes in ``first`` and ``second`` among the different pairs of these people, as they appear. How many pairs there are; 0: more than ``keys`` has
    room for. ``number`` has -1 for every pair, before and afterwards."""
    many, fit = 0, True
    for i in range(rows.shape[0]):
        key = np.int64(first[i]) | np.int64(second[i]) << _BYTE
        if number[key] < 0:
            fit = many < keys.shape[0]
            if not fit:
                break
            keys[many], number[key] = key, many
            many += 1
        rows[i] = number[key]
    for k in range(many):
        number[keys[k]] = -1
    return many if fit else 0


@compiled(nogil=True)
def _nest(rows, number, keys, fits):
    """The rows of each half, quarter and so on of a run, a block of people at a time: number k from its halves 2 k and 2 k + 1, down to the bytes of copies. The run is number 1.
    Those are written that fit: no block has more than ``keys`` has room for."""
    fits[:] = True
    for start in range(0, rows.shape[1], PEOPLE):
        for k in range(fits.shape[0] - 1, 0, -1):
            halves = 2 * k >= fits.shape[0] or fits[2 * k] and fits[2 * k + 1]
            if fits[k]:
                here = rows[:, start : start + PEOPLE]
                fits[k] = halves and _join(here[2 * k], here[2 * k + 1], number, keys, here[k]) > 0


@compiled(nogil=True)
def _seat_of(seats, words, word):
    """Where the number of ``word`` among ``words`` stands in ``seats``, or the free seat (-1) for it."""
    at = np.int64((word * _SPREAD >> _HALF_WORD) * np.uint64(seats.shape[0]) >> _HALF_WORD)
    while seats[at] >= 0 and words[seats[at]] != word:
        at = at + 1 if at + 1 < seats.shape[0] else 0
    return at


@compiled(nogil=True)
def _different(rows, first, length, number, keys, near, own, spot, different):
    """The piece of a run (``_nest``) with ``length`` records from ``first`` on: each person's place among the rows of their block (``near``), these rows as numbers (``own``) among
    all ``different`` ones, as they appear, with the blocks' borders (``spot``), and how many are different; 0: too many."""
    copies, seats, found = rows[(RUN + first) // _FEWEST : (RUN + first + length) // _FEWEST], np.full(2, -1), 0
    spot[0] = 0
    for b in range(spot.shape[0] - 1):
        start, stop, many = b * PEOPLE, min(near.shape[0], (b + 1) * PEOPLE), 0
        if length == _FEWEST:
            _join(copies[0, start:stop], copies[0, start:stop], number, keys, near[start:stop])
        else:
            near[start:stop] = rows[(RUN + first) // length, start:stop]
        for i in range(start, stop):
            if near[i] == many:
                word = np.uint64(0)
                for q in range(copies.shape[0]):
                    word |= np.uint64(copies[q, i]) << np.uint64(_BYTE * q)
                seat = _seat_of(seats, different, word)
                if seats[seat] >= 0:
                    own[spot[b] + many] = seats[seat]
                elif found == _ROWS_OF_ALL:
                    return 0
                else:
                    seats[seat], different[found], own[spot[b] + many] = found, word, found
                    found += 1
                    if 2 * found > seats.shape[0]:
                        seats = np.full(2 * seats.shape[0], -1)
                        for before in range(found):
                            seats[_seat_of(seats, different, different[before])] = before
                many += 1
        spot[b + 1] = spot[b] + many
    return found


@compiled(nogil=True)
def _parts_of(different, records, split, table, edges):
    """The ``different`` rows of a run as the places of their parts (``split``), and the rows of its parts (``table``) with their borders (``edges``)."""
    number = np.empty(1 << 2 * PART, np.int16)
    edges[0] = 0
    for q in range(PARTS):
        number[:], many = -1, 0
        for row in range(different.shape[0]):
            part = np.int64(different[row] >> np.uint64(2 * PART * q)) & number.shape[0] - 1
            if number[part] < 0:
                number[part] = many
                for j in range(PART):
                    table[edges[q] + many, j] = (part >> 2 * j & _COPIES) * CODES_PER_DOSAGE - SIGNED_CODE_OFFSET if records[q * PART + j] >= 0 else 0
                many += 1
            split[row, q] = edges[q] + number[part]
        edges[q + 1] = edges[q] + many


@compiled(nogil=True)
def _share(tile, members, slot, near, split, rows, table, edges, spot, found):
    """The runs [members, piece] that each 32 ``members`` (-1 at the end: none) come to. One with too many rows is halved, and its halves the same."""
    people, parts = near.shape[2], RUN // _FEWEST
    nested, fits, different = np.empty((2 * parts, people), np.uint8), np.empty(parts, np.bool_), np.empty(min(people, _ROWS_OF_ALL), np.uint64)
    number, keys = np.full(1 << 2 * _BYTE, -1, np.int16), np.empty(_ROWS_OF_A_BLOCK, np.int64)
    for run in range(members.shape[0]):
        _copies_of(tile, members[run], nested)
        _nest(nested, number, keys, fits)
        first, length, piece = 0, RUN, 0
        while first < RUN and members[run, first] >= 0:
            many = 0
            if length == _FEWEST or fits[(RUN + first) // length]:
                many = _different(nested, first, length, number, keys, near[run, piece], rows[run, piece], spot[run, piece], different)
            if many:
                slot[run, piece] = -1
                slot[run, piece, :length] = members[run, first : first + length]
                _parts_of(different[:many], slot[run, piece], split[run, piece], table[run, piece], edges[run, piece])
                found[run, piece] = many
                first, piece = first + length, piece + 1
                length = first & -first  # the other half, or the next as long as the halves before together
            else:
                length //= 2


# A mebibyte: long enough that a disk is busy with reading and not with being asked, short enough that many threads share a block; it changes the time alone.
_AT_ONCE = 1 << 20
"""The bytes that a thread reads or writes at a time."""
# 64 MiB, which a disk takes a tenth of a second or so to write: that is the longest that memory the fit asks for is still waiting for the disk.
_SETTLED = 64 * _AT_ONCE
"""The bytes after which what is written beside a fit has to be on the disk."""
_CODES = "_near", "_split", "_rows", "_table", "_person", "_code", "_plain"
"""The arrays of ``SharedCodes`` that hold codes. The others say where in them a record's are."""


def _nearest(folder: Path) -> Path:
    """``folder``, or the nearest one above it that is there."""
    return next(place for place in (folder.absolute(), *folder.absolute().parents) if place.exists())


def free_bytes(folder: Path) -> int:
    """What the disk of ``folder`` has room for, which needn't be there yet."""
    return shutil.disk_usage(_nearest(folder)).free


def on_memory(folder: Path) -> bool:
    """Whether the files of ``folder``, which needn't be there yet, lie in memory and on no disk (Linux's tmpfs and ramfs)."""
    mounts = Path("/proc/self/mountinfo")
    if not mounts.exists():
        return False
    device = os.stat(_nearest(folder)).st_dev
    for line in mounts.read_text(encoding="utf-8").splitlines():
        mount, _, kind = line.partition(" - ")
        if mount.split()[2] == f"{os.major(device)}:{os.minor(device)}":
            return kind.split()[0] in ("tmpfs", "ramfs")
    return False


# Chosen by hand: an eighth. An array of a few GB then moves some dozens of times and not once a group. Pages that nobody has written to take no memory.
_SPARE = 8
"""An array that needs more room gets one part in so many beyond it."""


class Growing:
    """An array that grows at its end. Nobody is given a view of it meanwhile: one that somebody still holds, such as the frames of an exception that
    the compiler caught, would keep it from growing. Linux moves its pages without a second copy."""

    def __init__(self, dtype: Any, pool: ThreadPoolExecutor) -> None:
        self.dtype, self._size, self._pool = np.dtype(dtype), 0, pool
        self._memory: mmap.mmap | None = None
        self._copies = deque[Future[None]]()

    @property
    def array(self) -> NDArray[Any]:
        """All of it, for those who read it once it is whole."""
        self.wait()
        return np.empty(0, self.dtype) if self._memory is None else np.frombuffer(self._memory, self.dtype, self._size)

    @property
    def size(self) -> int:
        return self._size

    @property
    def nbytes(self) -> int:
        return self.size * self.dtype.itemsize

    def takes(self, count: int) -> int:
        """The bytes of memory that nobody can take away again, of ``count`` entries."""
        return count * self.dtype.itemsize

    def wait(self, left: int = 0) -> None:
        """At most ``left`` pieces of what it has are still being copied afterwards. What failed is an error here."""
        while len(self._copies) > left:
            self._copies.popleft().result()

    def grow(self, count: int) -> None:
        """It has ``count`` entries more, all zero."""
        before, held, after = self.nbytes, self._memory, (self._size + count) * self.dtype.itemsize
        if after > (0 if held is None else len(held)):
            self.wait()  # they are copied to where the memory is now
            room = after + after // _SPARE
            if held is not None and sys.platform == "linux":
                held.resize(room)
            else:
                self._memory = mmap.mmap(-1, room, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
                if held is not None:
                    self._memory[:before] = held[:before]
        self._size += count

    def has(self, entries: NDArray[Any]) -> None:
        """It has ``entries`` too, at its end. Threads copy them beside whatever else runs (``wait``)."""
        before, step = self._size, _AT_ONCE // self.dtype.itemsize
        self.grow(entries.size)

        def copied(start: int) -> None:
            part = entries[start : start + step]
            np.frombuffer(self._memory, self.dtype, part.size, (before + start) * self.dtype.itemsize)[:] = part

        self._copies.extend(self._pool.submit(copied, start) for start in range(0, entries.size, step))


def _head(dtype: np.dtype[Any], size: int) -> bytes:
    """What NumPy's file of an array of ``size`` entries begins with: as many bytes for any size."""
    head = io.BytesIO()
    np.lib.format.write_array_header_1_0(head, {"descr": np.lib.format.dtype_to_descr(dtype), "fortran_order": False, "shape": (size,)})
    return head.getvalue()


class Filed(Growing):
    """One in NumPy's file ``name`` on ``disk``, with what is there already. New entries are put together in memory and written in one go: threads
    that wrote them where the file is mapped would wait for a network disk at every page they come to."""

    def __init__(self, dtype: Any, disk: Disk, name: str) -> None:
        super().__init__(dtype, disk.pool)
        self._array = np.empty(0, self.dtype)
        # Neither emptied nor needed to be there; with the rights that any new file has.
        self._file = open(disk.folder / f"{name}.npy", "r+b", buffering=0, opener=lambda path, flags: os.open(path, flags | os.O_CREAT, 0o666))
        self._disk, self._begin = disk, len(_head(self.dtype, 0))
        self._size = max(os.fstat(self._file.fileno()).st_size - self._begin, 0) // self.dtype.itemsize

    @property
    def array(self) -> NDArray[Any]:
        self.wait()
        if self._array.size != self._size:
            self._memory = mmap.mmap(self._file.fileno(), self._begin + self.nbytes)
            self._array = np.frombuffer(self._memory, dtype=self.dtype, count=self._size, offset=self._begin)
        return self._array

    def takes(self, count: int) -> int:
        return super().takes(count) if self._disk.is_memory else 0

    def has(self, entries: NDArray[Any]) -> None:
        self._copies.extend(self._disk.write(self._file.fileno(), self._begin + self.nbytes, entries))
        self._size += entries.size

    def read(self, start: int, count: int) -> None:
        """``count`` bytes from ``start`` on are in the system's memory afterwards, where ``array`` finds them."""
        os.pread(self._file.fileno(), count, self._begin + start)

    def end(self) -> None:
        """It has all its entries, and its file says how many."""
        os.pwrite(self._file.fileno(), _head(self.dtype, self._size), 0)

    def settle(self) -> None:
        """All of it is on the disk afterwards, or an error."""
        os.fsync(self._file.fileno())


class Disk:
    """Where ``folder`` lies, and ``threads`` that read what comes next.

    Of a file the system keeps in memory what there is room for, and gives it up before anybody goes without. So what a fit reads may be
    larger than the machine's memory. It costs no time as long as what comes next is there before it is asked for: threads of their own wait
    for the disk while the processors work (``ahead``)."""

    def __init__(self, folder: Path, threads: int) -> None:
        self.folder, self.is_memory = folder, on_memory(folder)
        self.pool, self._asked = ThreadPoolExecutor(threads, thread_name_prefix="reading-ahead"), deque[Future[None]]()
        self._settling = deque[Future[None]]()
        self._one_at_a_time = threading.Lock()

    def write(self, file: int, start: int, entries: NDArray[Any]) -> list[Future[None]]:
        """``file`` has ``entries`` from the byte ``start`` on once these are done."""
        if not entries.size:
            return []
        whole = memoryview(entries).cast("B")
        # Whole pages: two threads in one page would wait for each other.
        cuts = [0, *range(-start % _AT_ONCE, len(whole), _AT_ONCE), len(whole)]

        def written(at: int, stop: int) -> None:
            try:
                while at < stop:
                    at += os.pwrite(file, whole[at:stop], start + at)
            except OSError as error:
                if error.errno not in (errno.ENOSPC, errno.EDQUOT):
                    raise
                raise TooLittleMemory(f"the disk of {self.folder} is full: the genotypes need {entries.nbytes / GB:.1f} GB more there") from error

        return [self.pool.submit(written, at, stop) for at, stop in zip(cuts[:-1], cuts[1:])]

    def settle(self, files: Iterable[Filed]) -> None:
        """``files`` are whole, and what was written to them goes to the disk now, beside whatever else runs. A disk that couldn't take it is an error at the next ``ahead``."""
        for file in files:
            file.wait()
            file.end()
            self._settling.append(self.pool.submit(file.settle))

    def ahead(self, parts: Iterable[tuple[Filed, int, int]]) -> None:
        """Of each of ``parts`` the entries from the first number to the second come to memory now, beside whatever else runs. A disk that couldn't read what was asked for before is an error here."""
        with self._one_at_a_time:  # each card of several asks from a thread of its own
            for begun in (self._settling, self._asked):
                while begun and begun[0].done():
                    begun.popleft().result()
        for part, first, last in parts:
            start, stop = first * part.dtype.itemsize, last * part.dtype.itemsize
            self._asked.extend(self.pool.submit(part.read, at, min(_AT_ONCE, stop - at)) for at in range(start, stop, _AT_ONCE))


class Held(NamedTuple):
    """The bytes that some records' codes take."""

    codes: int
    """Read a group after another, from memory or a disk."""
    places: int
    """What says where they are, always in memory."""


class _Group(NamedTuple):
    """What a group of records adds to each array that grows, by the array's name. Its numbers count from the group's own beginning until ``SharedCodes._add`` puts it behind the others."""

    plain: NDArray[np.int8]
    person: NDArray[np.uint16]
    code: NDArray[np.int8]
    slot: NDArray[np.int64]
    edges: NDArray[np.int64]
    spot: NDArray[np.int64]
    first: NDArray[np.int64]
    few: NDArray[np.int64]
    near: NDArray[np.uint8]
    split: NDArray[np.uint16]
    rows: NDArray[np.uint16]
    table: NDArray[np.int8]


def _room(name: str, dtype: Any, *shape: int) -> NDArray[Any]:
    """An array that this thread uses again for its next group, whose memory needn't be found and cleared once more."""
    return scratch(f"packing_{name}", math.prod(shape) * np.dtype(dtype).itemsize).view(dtype).reshape(shape)


class SharedCodes:
    """The codes [records, people] of a store's records, held by what people share; put a few whole groups at a time in the records' order,
    before any is read. Beside each record are the ``sums`` and ``squares`` of its signed codes and how many people have no whole number of copies
    (``fractions``).

    With a ``disk`` the codes lie there. ``reserve`` is told what all of it takes of the memory, in bytes, before it grows."""

    def __init__(self, records: int, people: int, reserve: Callable[[int], None] = lambda _bytes: None, disk: Disk | None = None) -> None:
        self.records, self.people, self._reserve, self._filled, self._disk = int(records), int(people), reserve, 0, disk

        pool = ThreadPoolExecutor(numba.get_num_threads(), thread_name_prefix="copying") if disk is None else disk.pool

        def codes(name: str, dtype: Any) -> Growing:
            return Growing(dtype, pool) if disk is None else Filed(dtype, disk, name)

        blocks, groups = -(-self.people // PEOPLE), -(-self.records // GROUP)
        self._near, self._split = codes("_near", np.uint8), codes("_split", np.uint16)
        self._rows, self._table = codes("_rows", np.uint16), codes("_table", np.int8)
        self._person, self._code, self._plain = codes("_person", np.uint16), codes("_code", np.int8), codes("_plain", np.int8)
        self._first, self._few = Growing(np.int64, pool), Growing(np.int64, pool)
        self._spot, self._edges, self._slot = Growing(np.int64, pool), Growing(np.int64, pool), Growing(np.int64, pool)
        self._first.grow(1)
        self._few.grow(1)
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
        codes = sum(getattr(self, name).nbytes for name in _CODES)
        return Held(codes, sum(part.nbytes for part in self._growing) - codes + self._by_record)

    @property
    def _growing(self) -> list[Growing]:
        return [part for part in vars(self).values() if isinstance(part, Growing)]

    @property
    def _by_record(self) -> int:
        return sum(part.nbytes for part in vars(self).values() if isinstance(part, np.ndarray))

    def put(self, start: int, tile: NDArray[np.uint8], columns: NDArray[np.int64]) -> None:
        """The records from ``start`` on, the next ones: the codes in ``tile``, a row each, of the people in its ascending ``columns``. The
        tile's rows are written over."""
        tile = np.ascontiguousarray(tile)
        self.pack(start, start + tile.shape[0], tile.shape[1], lambda low, high: tile[low - start : high - start], columns)

    def pack(self, start: int, stop: int, width: int, codes_of: Callable[[int, int], NDArray[np.uint8]], columns: NDArray[np.int64]) -> None:
        """The records from ``start`` to ``stop``, the next ones: ``codes_of`` gives those from one number to another, a row of ``width`` codes each, which are written over, and
        ``columns`` are the people. A thread takes a group from there to its packed form alone and waits for nobody, since no group needs another one. They are
        added in their order, so all is the same for any number of threads."""
        if start != self._filled or start % GROUP or stop > self.records or (stop % GROUP and stop != self.records):
            raise ValueError(f"the records {start} to {stop} are not the next whole groups of {GROUP} after {self._filled} of {self.records}")
        if columns.shape != (self.people,) or columns[0] < 0 or columns[-1] >= width or np.any(np.diff(columns) <= 0):
            raise ValueError(f"rows of {width} codes don't hold {self.people} ascending people")
        threads, under_way = numba.get_num_threads(), deque[Future[_Group]]()
        with ThreadPoolExecutor(threads, thread_name_prefix="packing") as pool:
            try:
                for low in range(start, stop, GROUP):
                    under_way.append(begin(pool, self._packed, low, min(low + GROUP, stop), codes_of, columns))
                    if len(under_way) > 2 * threads:
                        self._add(under_way.popleft().result(), threads)
                while under_way:
                    self._add(under_way.popleft().result(), threads)
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
        for part in self._growing:
            part.wait()
        if self._disk is not None and stop == self.records:
            self._disk.settle(part for part in self._growing if isinstance(part, Filed))

    def _packed(self, start: int, stop: int, codes_of: Callable[[int, int], NDArray[np.uint8]], columns: NDArray[np.int64]) -> _Group:
        """The group of the records from ``start`` to ``stop``."""
        tile, put, group = codes_of(start, stop), slice(start, stop), start // GROUP
        base, in_run, line, counts, missing = self._base[put], self._in_run[put], self._line[put], self._counts[group], np.empty(stop - start, np.int64)
        _tally(tile, columns, base, in_run, line, counts, missing, self.fractions[put], self.sums[put], self.squares[put])
        if missing.any():
            line[:] = -1
            raise ValueError(f"record {start + int(np.argmax(missing))} has a code above {MAXIMUM_CODE} (missing)")
        self._seat[put] = -1
        whole = np.flatnonzero(line >= 0)
        line[whole] = np.arange(whole.size)
        plain = np.empty((whole.size, self.people), np.int8)
        _write_plain(tile, whole, plain)
        ends = np.cumsum(counts, dtype=np.int64).reshape(counts.shape)
        self._begin[group, 0], self._begin[group, 1:] = 0, ends[:, -1]
        person, code = np.empty(ends[-1, -1], np.uint16), np.empty(ends[-1, -1], np.int8)
        _write_lists(tile, self.people, base, in_run, counts, ends - counts, person, code)
        return _Group(plain, person, code, *self._runs_of(start, tile, np.flatnonzero(in_run)))

    def _runs_of(self, start: int, tile: NDArray[np.uint8], records: NDArray[np.int64]) -> Iterator[NDArray[Any]]:
        """What ``_Group`` has of its ``records`` that are held in runs, from ``slot`` on. They get their seats among the group's own."""
        members = np.full((-(-records.size // RUN), RUN), -1)
        members.reshape(-1)[: records.size] = records
        # The most there can be. Only what is written of it takes memory.
        blocks, shape = self._begin.shape[1] - 1, (members.shape[0], RUN // _FEWEST)
        most = min(self.people, _ROWS_OF_A_BLOCK * blocks)
        near, split = _room("near", np.uint8, *shape, self.people), _room("split", np.uint16, *shape, most, PARTS)
        rows, table = _room("rows", np.uint16, *shape, most), _room("table", np.int8, *shape, PARTS * min(self.people, _COPIES**PART), PART)
        slot, edges, spot = (np.empty((*shape, many), np.int64) for many in (RUN, PARTS + 1, blocks + 1))
        found = np.zeros(shape, np.int64)
        _share(tile, members, slot, near, split, rows, table, edges, spot, found)
        made = np.nonzero(found)
        slot, edges, spot, found = slot[made], edges[made], spot[made], found[made]
        there = slot >= 0
        slot[there] += start
        self._seat[slot[there]] = np.flatnonzero(there)
        many, of_parts = spot[:, -1].copy(), edges[:, -1]
        spot += (np.cumsum(many) - many)[:, None]
        yield from (slot, edges, spot, np.cumsum(found), np.cumsum(of_parts))
        for part, sizes in (near, np.full(found.size, self.people)), (split, found * PARTS), (rows, many), (table, of_parts * PART):
            yield np.concatenate([part.reshape(-1)[:0], *(part[run, piece].reshape(-1)[:size] for run, piece, size in zip(*made, sizes))])

    def _add(self, group: _Group, copying: int) -> None:
        """``group`` is the next one. At most ``copying`` pieces of each array are still being copied afterwards."""
        put, number = slice(self._filled, self._filled + GROUP), self._filled // GROUP
        line, seat, runs = self._line[put], self._seat[put], int(self._runs[number])
        line[line >= 0] += self._plain.size // self.people
        seat[seat >= 0] += RUN * runs
        self._begin[number] += self._person.size
        self._runs[number + 1] = runs + group.first.size
        for part, before in (group.spot, self._rows.size), (group.first, self._split.size // PARTS), (group.few, self._table.size // PART):
            part += before
        wanted = [(getattr(self, f"_{name}"), part.reshape(-1)) for name, part in group._asdict().items()]
        self._reserve(self._by_record + sum(part.takes(part.size) for part in self._growing) + sum(held.takes(part.size) for held, part in wanted))
        for held, part in wanted:
            held.has(part)
            held.wait(copying)
        self._filled = min(put.stop, self.records)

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

    def signed(self, records: NDArray[np.int64]) -> NDArray[np.int8]:
        """The codes less SIGNED_CODE_OFFSET of ``records``, a row each."""
        if np.any((records < 0) | (records >= self.records)):
            raise ValueError(f"the records are 0 to {self.records - 1}")
        out = np.empty((records.shape[0], self.people), dtype=np.int8)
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

    def sums_among(self, records: NDArray[np.int64], people: range) -> NDArray[np.int64]:
        """The sum of the signed codes of each of ``records`` among ``people``."""
        found = self.sums[records]
        if len(people) < self.people:
            launch(_add_up, self.arrays, records, people.start, people.stop, found)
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


def reading_bytes(store: DosageStore, records: int) -> int:
    """What the store's codes take while so many ``records`` are packed: a group for each thread, and what it writes beside it."""
    # 2 bytes a code: one in the thread's tile, and one for the rest. Measured with 16 threads: 1.1 to 1.83 in all.
    return 2 * min(numba.get_num_threads(), -(-records // GROUP)) * GROUP * store.n_samples


def _fill(codes: SharedCodes, store: DosageStore, records: I64Array, columns: I64Array) -> None:
    """Pack ``records`` of the store."""
    broker, reader = current_broker(), StoreRowReader(store)
    reading = None if broker is None else broker.reserve(HOST, reading_bytes(store, records.shape[0]), "the genotypes being read")

    def read(start: int, stop: int) -> NDArray[np.uint8]:
        tile = _room("tile", np.uint8, stop - start, store.n_samples)
        reader.fill(records[start:stop], tile)
        return tile

    codes.pack(0, records.shape[0], store.n_samples, read, columns)
    if reading is not None:
        reading.release()


# Chosen by hand: 128 groups, for with 64 one of 18 samples of three stores came out more than a tenth too high; 8 parts, enough to see how far they lie apart, each with groups from everywhere; and .01, for one fit in a hundred finds more than it was told of, which what the count of a
# fit's memory has to spare still covers. Nobody needs any of them once the store says how large each group becomes.
_SAMPLE, _PARTS, _TOO_LOW = 128, 8, 0.01
"""The groups of records that judge the genotypes' size, into how many parts they go, and how often all of them may take more than that."""


def held_bytes(store: DosageStore, candidates: I64Array, columns: I64Array, unit: Unit | None = None, *, keep: bool = False) -> Held:
    """What the codes of all ``candidates`` take once they are held, judged by ``_SAMPLE`` of their groups, evenly spread,
    or by all where there are no more. Some judge too little as often as too much, and a fit that began by such a number could run out of memory: how far parts of them lie from
    one another says what has to be added. ``candidates`` and ``columns`` themselves stay as well. Told to ``keep`` the answer it writes it beside the ``unit``
    for the codes, and a fit that is taken up again has it from there, or from that unit, before anything of the store is read."""
    if unit is not None:
        judged = Unit(unit.place.with_name("size_of_genotypes"), unit.facts)
        if (record := unit.record()) is not None:
            codes = sum(record["files"][f"{name}.npy"] for name in _CODES)
            return Held(codes, sum(record["files"].values()) - codes + candidates.nbytes + columns.nbytes)
        if (record := judged.record()) is not None:
            return Held(**record["values"])
    groups = -(-candidates.shape[0] // GROUP)
    chosen = np.unique(np.linspace(0, groups - 1, min(groups, _SAMPLE)).astype(np.int64))

    def of_a_record(part: I64Array) -> tuple[float, float]:
        sample = np.concatenate([candidates[group * GROUP : (group + 1) * GROUP] for group in part])
        codes = SharedCodes(sample.shape[0], columns.shape[0])
        _fill(codes, store, sample, columns)
        return codes.held.codes / sample.shape[0], codes.held.places / sample.shape[0]

    parts = np.array([of_a_record(chosen[part::_PARTS]) for part in range(_PARTS)] if chosen.size < groups else [of_a_record(chosen)])
    codes_bytes, places = parts.mean(axis=0) * candidates.shape[0]
    if len(parts) > 1:
        codes_bytes += student_t.isf(_TOO_LOW, _PARTS - 1) * parts.sum(axis=1).std(ddof=1) / np.sqrt(_PARTS) * candidates.shape[0]
    found = Held(round(codes_bytes), round(places) + candidates.nbytes + columns.nbytes)
    if unit is not None and keep:
        with judged.make(**found._asdict()):
            pass  # all of it is in the record
    return found


def _bytes_of(part: Growing | NDArray[Any]) -> NDArray[np.uint8]:
    return (part.array if isinstance(part, Growing) else part).reshape(-1).view(np.uint8)


def _read(path: Path, start: int, out: memoryview) -> None:
    with path.open("rb", buffering=0) as file:
        _pread_exact(file.fileno(), [out], start)


def _keep(unit: Unit, making: ExitStack, folder: Path | None, parts: Mapping[str, NDArray[Any]], stopped: threading.Event) -> None:
    """``unit`` is whole afterwards, with a file for each of ``parts`` beside those that ``making`` it has put in its ``folder`` (None: nothing is there
    yet). The fit goes on meanwhile. Where the disk has no room, or the fit has ``stopped`` before, there is no unit, and a fit that is taken up again
    reads the store."""
    started, size = time.perf_counter(), sum(part.nbytes for part in parts.values())
    try:
        with making:
            if size > (free := free_bytes(unit.place)):
                raise OSError(errno.ENOSPC, f"they take {size / GB:.1f} GB, and {free / GB:.1f} GB are free", str(unit.place))
            folder = making.enter_context(unit.make()) if folder is None else folder
            for name, part in parts.items():
                with (folder / f"{name}.npy").open("wb") as file:
                    np.lib.format.write_array_header_1_0(file, np.lib.format.header_data_from_array_1_0(part))
                    for start in range(0, part.nbytes, _SETTLED):
                        if stopped.is_set():
                            raise InterruptedError("the fit has ended")
                        file.write(_bytes_of(part)[start : start + _SETTLED])
                        file.flush()
                        os.fsync(file.fileno())
        kept = sum(path.stat().st_size for path in unit.place.iterdir())
        log(f"the fit's genotypes are kept for a restart: {kept / GB:.1f} GB, whole after {time.perf_counter() - started:.0f} s beside the fit")
    except OSError as error:
        log(f"the fit's genotypes aren't kept for a restart, which would read the store again: {error}")


def _end(writer: threading.Thread, stopped: threading.Event) -> None:
    stopped.set()
    if writer is not threading.current_thread():
        writer.join()


class TrainingCodes(SharedCodes):
    """A fit's genotypes: the codes of the ascending store rows ``candidates`` for the people in the ascending store ``columns``, read once.

    Every step of a fit takes its genotypes from here, Stage 0 as well as each product of Stage 2, and none reads the store again. They stay
    in memory for the whole fit, and beside it they are written to ``unit`` (None: nowhere). Those not ``on_memory`` lie in the files of
    ``unit`` alone, and the fit reads them there. Either way a fit that is taken up again has them from there, to hold as it is told.
    The host's ledger is charged what they take of the memory, as they grow and for as long as they live."""

    def __init__(self, store: DosageStore, candidates: I64Array, columns: I64Array, unit: Unit | None = None, on_memory: bool = True) -> None:
        self.candidates, self.columns = np.asarray(candidates, dtype=np.int64), np.asarray(columns, dtype=np.int64)
        for name, chosen, most in (("candidates", self.candidates, store.n_variants), ("columns", self.columns, store.n_samples)):
            if chosen.ndim != 1 or not chosen.size or np.any(np.diff(chosen) <= 0) or np.any((chosen < 0) | (chosen >= most)):
                raise ValueError(f"{name} must be ascending, distinct and in the store")
        if unit is None and not on_memory:
            raise ValueError("genotypes that aren't held in memory need a unit to lie in")
        started, broker, threads = time.perf_counter(), current_broker(), int(store.reader_threads)
        there = unit is not None and unit.record() is not None
        with ExitStack() as making:
            folder = None
            if unit is not None and not on_memory:
                folder = unit.place if there else making.enter_context(unit.make())
            lease = None if broker is None else broker.reserve(HOST, 0, "the fit's genotypes")
            super().__init__(
                self.candidates.shape[0], self.columns.shape[0], (lambda _bytes: None) if lease is None else lease.resize,
                None if folder is None else Disk(folder, threads),
            )
            if lease is not None:
                lease.release_with(self)
            if unit is not None and there:
                self._load(unit.place, threads)
            else:
                _fill(self, store, self.candidates, self.columns)
            begun = making.pop_all()
        timing("genotype_read", time.perf_counter() - started, gb=self.nbytes / GB)
        if there:
            log("the fit's genotypes are those it had before it was stopped")
        if unit is not None and not there:
            stopped = threading.Event()
            parts = {name: part.array if isinstance(part, Growing) else part for name, part in self._parts().items() if not isinstance(part, Filed)}
            writer = threading.Thread(target=_keep, args=(unit, begun, folder, parts, stopped), name="keeping-genotypes", daemon=True)
            writer.start()
            weakref.finalize(self, _end, writer, stopped)

    def _parts(self) -> dict[str, Growing | NDArray[Any]]:
        """All that is held, by its name, but what the fit itself says."""
        return {name: part for name, part in vars(self).items() if isinstance(part, (Growing, np.ndarray)) and name not in ("candidates", "columns")}

    def _load(self, place: Path, threads: int) -> None:
        """What a fit of the same records and people wrote to ``place``, but not what is to stay there."""
        parts = {name: part for name, part in self._parts().items() if not isinstance(part, Filed)}
        saved = {name: np.load(place / f"{name}.npy", mmap_mode="r") for name in parts}
        self._reserve(self.candidates.nbytes + self.columns.nbytes + sum(part.nbytes for part in saved.values()))
        with ThreadPoolExecutor(threads, thread_name_prefix="genotypes") as pool:
            reads: list[Future[None]] = []
            for name, part in parts.items():
                if isinstance(part, Growing):
                    part.grow(saved[name].size - part.size)
                whole, path, first = memoryview(_bytes_of(part)), place / f"{name}.npy", saved[name].offset
                reads += [pool.submit(_read, path, first + start, whole[start : start + _AT_ONCE]) for start in range(0, len(whole), _AT_ONCE)]
            finish(reads)
        self._filled = self.records

    def positions(self, rows: I64Array) -> I64Array:
        """Where the store rows ``rows`` lie among the candidates."""
        found = np.searchsorted(self.candidates, rows)
        if np.any(self.candidates[np.minimum(found, self.candidates.shape[0] - 1)] != rows):
            raise ValueError("a record of a block is none of the fit's candidates")
        return found
