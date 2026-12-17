"""Genotype codes in memory without loss, each record in the smallest of three forms.

A record is a list of the people who don't have its most frequent code; or 2 bits a person for the codes of 0, 1 and 2 copies
beside a list of the people with another one; or a byte a person. A list names a person and a code in 4 bytes. A rare record is
a short list, and well imputed people have few codes between the whole ones. Any people and any records can be packed as they are
read (``PackedCodes.put``).

A kernel takes a stretch of a record's people as int8 codes in a buffer of its own (``stretch``), which stays in the core's cache.
It computes with those as it would with codes that lay there, so no result depends on the form a record has."""
from __future__ import annotations

import mmap
import sys
import threading
from typing import Any, NamedTuple

import numba
import numpy as np
from numpy.typing import NDArray

from sv_pgs.compiled import compiled, launch
from sv_pgs.dosage_store import CODES_PER_DOSAGE, MAXIMUM_CODE, MISSING_CODE
from sv_pgs.genotype_buffers import SIGNED_CODE_OFFSET

_BYTE = 8
"""The bits of a byte, and the kind of a record with a byte a person; the kinds 0 and 2 are the other forms."""

_FOUR = _BYTE // 2
"""The people in a byte of 2-bit places, and the bytes of a list's entry: a person's number times 256, plus the code."""

_LISTED = _FOUR - 1
"""The place of a person whose code is in the list; 0, 1 and 2 are their copies."""

_BOTH = 0x55
"""The low bit of each place in a byte: ``byte & byte >> 1`` has it where a place is ``_LISTED``."""

WARP = 32
"""The threads of a card that work in step."""

GROUP = WARP * 4 * _FOUR
"""The people whose places a warp reads at once, 16 in each thread's word of 4 bytes."""

_LINE = _BYTE * _BYTE
"""The bytes of a cache line, at whose multiples the rows begin."""

_PLACE = np.full(MISSING_CODE + 1, _LISTED, dtype=np.uint8)
_PLACE[: MAXIMUM_CODE + 1 : CODES_PER_DOSAGE] = np.arange(_LISTED)

_SIGNED = ((np.arange(MISSING_CODE + 1)[:, None] >> np.arange(0, _BYTE, 2) & _LISTED) * CODES_PER_DOSAGE - SIGNED_CODE_OFFSET).astype(np.int8).view(np.uint32)[:, 0]
"""The four signed codes of each byte of places, as one word."""


class Packed(NamedTuple):
    """What the kernels read: the rows' bytes and the lists' entries, and for each record its kind, its most frequent code, where its
    row begins, and where its list begins and ends."""

    data: NDArray[np.uint8]
    words: NDArray[np.uint32]
    kind: NDArray[np.uint8]
    base: NDArray[np.uint8]
    first: NDArray[np.int64]
    lists: NDArray[np.int64]


@compiled(nogil=True)
def room(people):
    """The length of a buffer that ``stretch`` can fill with that many people, in whole words."""
    return (people // _BYTE + 2) * _BYTE


@compiled(nogil=True)
def entry_of(word):
    """The person and the code of a list's entry."""
    return np.int64(word >> _BYTE), np.int64(word & MISSING_CODE)


@compiled(nogil=True)
def first_entry(words, low, high, person):
    """The first entry of the list low to high whose person isn't before ``person``."""
    while low < high:
        middle = (low + high) // 2
        if entry_of(words[middle])[0] < person:
            low = middle + 1
        else:
            high = middle
    return low


@compiled(nogil=True)
def stretch(codes, record, start, stop, held):
    """The codes less SIGNED_CODE_OFFSET of the people start to stop, in ``held`` (``room``)."""
    kind, at, before = codes.kind[record], codes.first[record], start % _FOUR
    out = held[before : before + stop - start]
    if kind == _BYTE:
        row = codes.data[at + start : at + stop]
        for i in range(out.shape[0]):
            out[i] = np.int64(row[i]) - SIGNED_CODE_OFFSET
    elif kind:
        row = codes.data[at + start // _FOUR : at + -(-stop // _FOUR)]
        fours = held[: _FOUR * row.shape[0]].view(np.uint32)
        for byte in range(row.shape[0]):
            fours[byte] = _SIGNED[row[byte]]
    else:
        out[:] = np.int8(np.int64(codes.base[record]) - SIGNED_CODE_OFFSET)
    last = codes.lists[record, 1]
    for entry in range(first_entry(codes.words, codes.lists[record, 0], last, start), last):
        person, code = entry_of(codes.words[entry])
        if person >= stop:
            break
        out[person - start] = code - SIGNED_CODE_OFFSET
    return out


@compiled(nogil=True)
def _take(row, columns, line):
    for k in range(columns.shape[0]):
        line[k] = row[columns[k]]


@compiled(nogil=True)
def _count(line, counts):
    """counts[0, code] = the people with that code. Four tables, since a count can't rise twice in a row without waiting."""
    counts[:] = 0
    whole = line.shape[0] // _FOUR * _FOUR
    for k in range(0, whole, _FOUR):
        for table in range(_FOUR):
            counts[table, line[k + table]] += 1
    for k in range(whole, line.shape[0]):
        counts[0, line[k]] += 1
    for table in range(1, _FOUR):
        for code in range(counts.shape[1]):
            counts[0, code] += counts[table, code]


@compiled(parallel=True, nogil=True)
def _plan(tile, columns, kind, base, named, homozygotes, fractions, sums, squares):
    """Each row's kind, its most frequent code, how many people its list names (-1 with a missing code), its people with 0 and with 2
    copies and with a fraction, and the sums of its signed codes and their squares, among the people ``columns``."""
    people = columns.shape[0]
    for row in numba.prange(tile.shape[0]):
        line, counts = np.empty(people, np.uint8), np.empty((_FOUR, MISSING_CODE + 1), np.int64)
        _take(tile[row], columns, line)
        _count(line, counts)
        most, broken, total, square = np.argmax(counts[0]), people, np.int64(0), np.int64(0)
        for code in range(0, MAXIMUM_CODE + 1, CODES_PER_DOSAGE):
            broken -= counts[0, code]
        for code in range(MAXIMUM_CODE + 1):
            signed = code - SIGNED_CODE_OFFSET
            total += counts[0, code] * signed
            square += counts[0, code] * signed * signed
        others = people - counts[0, most]
        alone, beside = _FOUR * others, -(-people // _FOUR) + _FOUR * broken
        if alone <= min(beside, people):
            kind[row], named[row] = 0, others
        elif beside <= people:
            kind[row], named[row] = 2, broken
        else:
            kind[row], named[row] = _BYTE, 0
        if counts[0, MISSING_CODE]:
            named[row] = -1
        base[row], fractions[row], sums[row], squares[row] = most, broken, total, square
        homozygotes[row, 0], homozygotes[row, 1] = counts[0, 0], counts[0, MAXIMUM_CODE]


@compiled(nogil=True)
def _pack_places(line, row, words):
    at = 0
    for byte in range(row.shape[0]):
        four = line[_FOUR * byte : _FOUR * byte + _FOUR]
        places = np.int64(_PLACE[four[0]]) | np.int64(_PLACE[four[1]]) << 2 | np.int64(_PLACE[four[2]]) << _FOUR | np.int64(_PLACE[four[3]]) << _FOUR + 2
        row[byte] = places
        if places & places >> 1 & _BOTH:
            for k in range(_FOUR):
                if _PLACE[four[k]] == _LISTED:
                    words[at] = (_FOUR * byte + k) << _BYTE | np.int64(four[k])
                    at += 1


@compiled(nogil=True)
def _pack_list(line, base, words):
    """The list of the people whose code isn't ``base``. Eight people who all have it are passed over at once."""
    at, eights = 0, line.view(np.uint64)
    same = np.full(_BYTE, base, np.uint8).view(np.uint64)[0]
    for eight in range(eights.shape[0]):
        if eights[eight] != same:
            for person in range(_BYTE * eight, _BYTE * eight + _BYTE):
                if line[person] != base:
                    words[at] = person << _BYTE | np.int64(line[person])
                    at += 1


@compiled(parallel=True, nogil=True)
def _pack(tile, columns, data, words, kind, base, first, lists):
    people = columns.shape[0]
    for row in numba.prange(tile.shape[0]):
        line = np.empty(-(-people // _BYTE) * _BYTE, np.uint8)
        _take(tile[row], columns, line)
        line[people:] = 0 if kind[row] else base[row]
        at, listed = first[row], words[lists[row, 0] : lists[row, 1]]
        if kind[row] == _BYTE:
            data[at : at + people] = line[:people]
        elif kind[row]:
            _pack_places(line, data[at : at + -(-people // _FOUR)], listed)
        else:
            _pack_list(line, base[row], listed)


@compiled(parallel=True, nogil=True)
def _signed(codes, records, people, out):
    for row in numba.prange(records.shape[0]):
        out[row, :people] = stretch(codes, records[row], 0, people, np.empty(room(people), np.int8))


class Places(NamedTuple):
    """Some records as a card takes them (``cuda/codes.cu``). ``words`` [record][group][WARP] hold 16 people each, 4 to a byte in 2-bit places as
    in a row of kind 2. The codes of the ``_LISTED`` ones, signed, stand in ``others``, a record's from ``first`` [record] on in the order of its
    people, and ``ahead`` [record][group] counts its ones in the groups before. ``first`` has one entry more, the last record's end."""

    first: Any
    words: Any
    ahead: Any
    others: Any


@compiled(parallel=True, nogil=True)
def _places(codes, records, people, out):
    for k in numba.prange(records.shape[0]):
        record, row, ahead = records[k], out.words[k].reshape(-1).view(np.uint8), out.ahead[k]
        others, at, kind, base = out.others[out.first[k] : out.first[k + 1]], 0, codes.kind[record], np.int64(_PLACE[codes.base[record]])
        ahead[:] = 0
        if kind == _BYTE or (kind == 0 and base == _LISTED):
            line = stretch(codes, record, 0, people, np.empty(room(people), np.int8))
            row[:] = 0
            for person in range(people):
                place = np.int64(_PLACE[np.int64(line[person]) + SIGNED_CODE_OFFSET])
                row[person // _FOUR] |= np.uint8(place << 2 * (person % _FOUR))
                if place == _LISTED:
                    others[at] = line[person]
                    ahead[person // GROUP] += 1
                    at += 1
        else:
            if kind:
                length = -(-people // _FOUR)
                row[:length] = codes.data[codes.first[record] : codes.first[record] + length]
                row[length:] = 0
            else:
                row[:] = np.uint8(base * _BOTH)
            for entry in range(codes.lists[record, 0], codes.lists[record, 1]):
                person, code = entry_of(codes.words[entry])
                place = np.int64(_PLACE[code])
                if kind == 0:
                    shift = 2 * (person % _FOUR)
                    row[person // _FOUR] = np.uint8(np.int64(row[person // _FOUR]) & ~(_LISTED << shift) | place << shift)
                if place == _LISTED:
                    others[at] = code - SIGNED_CODE_OFFSET
                    ahead[person // GROUP] += 1
                    at += 1
        before = 0
        for group in range(ahead.shape[0]):
            own = np.int64(ahead[group])
            ahead[group] = before
            before += own


class _Growing:
    """An array that grows at its end, and nothing may look at it meanwhile. Linux moves its pages without a second copy."""

    def __init__(self, dtype: Any) -> None:
        self.array = np.empty(0, dtype=dtype)
        self._memory: mmap.mmap | None = None

    def extend(self, count: int) -> None:
        dtype, size = self.array.dtype, self.array.size + count
        if not count:
            return
        if self._memory is not None and sys.platform == "linux":
            self.array = np.empty(0, dtype=dtype)  # a view of the old size would forbid the new one
            self._memory.resize(size * dtype.itemsize)
            self.array = np.frombuffer(self._memory, dtype=dtype, count=size)
        else:
            held, self._memory = self.array, mmap.mmap(-1, size * dtype.itemsize, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            self.array = np.frombuffer(self._memory, dtype=dtype, count=size)
            self.array[: held.size] = held


class PackedCodes:
    """The codes [records, people] of a store's records, packed; put a tile at a time, in any order, before any is read. Beside each
    record are the ``sums`` and ``squares`` of its signed codes and how many people have 0 and 2 copies (``homozygotes``) and no whole number
    of them (``fractions``)."""

    def __init__(self, records: int, people: int) -> None:
        self.people = int(people)
        self._data, self._words, self._filling = _Growing(np.uint8), _Growing(np.uint32), threading.Lock()
        self.kind, self.base = np.zeros(records, dtype=np.uint8), np.zeros(records, dtype=np.uint8)
        self.first, self.lists = np.zeros(records, dtype=np.int64), np.zeros((records, 2), dtype=np.int64)
        self.sums, self.squares = np.zeros(records, dtype=np.int64), np.zeros(records, dtype=np.int64)
        self.homozygotes, self.fractions = np.zeros((records, 2), dtype=np.int64), np.zeros(records, dtype=np.int64)

    @classmethod
    def of(cls, signed: NDArray[np.int8]) -> PackedCodes:
        """The signed codes [records, people] of a block, packed."""
        codes = cls(*signed.shape)
        codes.put(0, signed.view(np.uint8) + np.uint8(SIGNED_CODE_OFFSET), np.arange(signed.shape[1]))
        return codes

    @property
    def arrays(self) -> Packed:
        """The codes as the kernels take them."""
        return Packed(self._data.array, self._words.array, self.kind, self.base, self.first, self.lists)

    @property
    def nbytes(self) -> int:
        return sum(values.nbytes for values in (*self.arrays, self.sums, self.squares, self.homozygotes, self.fractions))

    def most(self, records: int) -> int:
        """The bytes that ``records`` more can add at the most: a byte a person each, in whole cache lines."""
        return records * -(-self.people // _LINE) * _LINE

    def put(self, start: int, tile: NDArray[np.uint8], columns: NDArray[np.int64]) -> None:
        """The records from ``start`` on: the codes in ``tile``, a row each, of the people in its ``columns``."""
        if columns.shape != (self.people,) or start < 0 or start + tile.shape[0] > self.kind.size or np.any((columns < 0) | (columns >= tile.shape[1])):
            raise ValueError(f"{tile.shape} codes don't hold {self.people} people for the records from {start} of {self.kind.size}")
        put, tile, named = slice(start, start + tile.shape[0]), np.ascontiguousarray(tile), np.empty(tile.shape[0], dtype=np.int64)
        kind, base = self.kind[put], self.base[put]
        launch(_plan, tile, columns, kind, base, named, self.homozygotes[put], self.fractions[put], self.sums[put], self.squares[put])
        if np.any(named < 0):
            raise ValueError(f"record {start + int(np.argmin(named))} has a code above {MAXIMUM_CODE} (missing)")
        lengths = -(-self.people * kind.astype(np.int64) // _BYTE)
        lengths = -(-lengths // _LINE) * _LINE
        with self._filling:
            self.first[put] = self._data.array.size + np.cumsum(lengths) - lengths
            self.lists[put] = self._words.array.size + np.stack([np.cumsum(named) - named, np.cumsum(named)], axis=1)
            self._data.extend(int(lengths.sum()))
            self._words.extend(int(named.sum()))
            launch(_pack, tile, columns, self._data.array, self._words.array, kind, base, self.first[put], self.lists[put])

    def signed(self, records: NDArray[np.int64], out: NDArray[np.int8] | None = None) -> NDArray[np.int8]:
        """The codes less SIGNED_CODE_OFFSET of ``records``, a row each, in a new array or in the first columns of ``out``."""
        if out is None:
            out = np.empty((records.shape[0], self.people), dtype=np.int8)
        if out.shape[0] != records.shape[0] or out.shape[1] < self.people or np.any((records < 0) | (records >= self.kind.size)):
            raise ValueError(f"{out.shape} has no row of {self.people} people for each of {records.shape[0]} records")
        launch(_signed, self.arrays, records, self.people, out)
        return out

    def places(self, records: NDArray[np.int64], out: Places) -> None:
        """``records`` as a card takes them, into ``out``, whose ``others`` have room for as many codes as these records have ``fractions``."""
        out.first[0] = 0
        np.cumsum(self.fractions[records], out=out.first[1:])
        launch(_places, self.arrays, records, self.people, out)
