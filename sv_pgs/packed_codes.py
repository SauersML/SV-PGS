"""Genotype codes held in memory without loss, each record in the smallest of three forms, and the products with them.

A record is a list of the people who don't have its most frequent code; or 2 bits a person for the codes of 0, 1 and 2 copies
beside a list of the people with another one; or a byte a person. A list names a person and a code in 4 bytes. A rare record is
a short list, and well imputed people have few codes between the whole ones.

The products unpack a block that fits a core's cache, multiply it with BLAS, and add what the lists differ by. A record needs no
other record, so any people and any records can be packed as they are read (``PackedCodes.put``)."""
from __future__ import annotations

import mmap
import threading
from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from sv_pgs.compiled import compiled
from sv_pgs.dosage_store import CODES_PER_DOSAGE, MAXIMUM_CODE, MISSING_CODE
from sv_pgs.genotype_buffers import SIGNED_CODE_OFFSET
from sv_pgs.host_kernels import _block_side, _launch_blas, _task_rows, launch, workers_for

_BYTE = 8
"""The bits of a byte, so the kind of a record with a byte a person; the kinds 0 and 2 are the other forms."""

_FOUR = _BYTE // 2
"""The people in a byte of 2-bit places, and the bytes of a list's entry: a person's number times 256, plus the code."""

_LISTED = _FOUR - 1
"""The place of a person whose code is in the list; 0, 1 and 2 are their copies."""

_BOTH = 0x55
"""The low bit of each place in a byte: ``byte & byte >> 1`` has it where a place is ``_LISTED``."""

_LINE = _BYTE * _BYTE
"""The bytes of a cache line, at whose multiples the rows begin."""

_PLACE = np.full(MISSING_CODE + 1, _LISTED, dtype=np.uint8)
_PLACE[: MAXIMUM_CODE + 1 : CODES_PER_DOSAGE] = np.arange(_LISTED)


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
def _plan(tile, columns, rows, kind, base, named):
    """Each row's kind, its most frequent code, and how many people its list names, among the people ``columns``."""
    people = columns.shape[0]
    for task in numba.prange(-(-tile.shape[0] // rows)):
        line, counts = np.empty(people, np.uint8), np.empty((_FOUR, MISSING_CODE + 1), np.int64)
        low = np.int64(task) * rows
        for row in range(low, min(tile.shape[0], low + rows)):
            _take(tile[row], columns, line)
            _count(line, counts)
            most = np.argmax(counts[0])
            others, broken = people - counts[0, most], people
            for code in range(0, MAXIMUM_CODE + 1, CODES_PER_DOSAGE):
                broken -= counts[0, code]
            base[row], alone, beside = most, _FOUR * others, -(-people // _FOUR) + _FOUR * broken
            if alone <= min(beside, people):
                kind[row], named[row] = 0, others
            elif beside <= people:
                kind[row], named[row] = 2, broken
            else:
                kind[row], named[row] = _BYTE, 0


@compiled(nogil=True)
def _pack_places(line, row, words):
    at = 0
    for byte in range(line.shape[0] // _FOUR):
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
def _pack(tile, columns, rows, data, words, kind, base, first, lists):
    people = columns.shape[0]
    for task in numba.prange(-(-tile.shape[0] // rows)):
        line = np.empty(-(-people // _BYTE) * _BYTE, np.uint8)
        low = np.int64(task) * rows
        for row in range(low, min(tile.shape[0], low + rows)):
            _take(tile[row], columns, line)
            line[people:] = 0 if kind[row] else base[row]
            listed = words[lists[row, 0] : lists[row, 1]]
            if kind[row] == _BYTE:
                data[first[row] : first[row] + people] = line[:people]
            elif kind[row]:
                _pack_places(line, data[first[row] : first[row] + line.shape[0] // _FOUR], listed)
            else:
                _pack_list(line, base[row], listed)


@compiled(parallel=True, nogil=True)
def _codes(data, words, kind, base, first, lists, offset, out):
    """out = the codes less ``offset``, modulo 256."""
    for row in numba.prange(kind.shape[0]):
        line, at = out[row], first[row]
        if kind[row] == _BYTE:
            for person in range(line.shape[0]):
                line[person] = data[at + person] - offset
        elif kind[row]:
            for person in range(line.shape[0]):
                line[person] = (data[at + person // _FOUR] >> 2 * (person % _FOUR) & _LISTED) * CODES_PER_DOSAGE - offset
        else:
            line[:] = np.int64(base[row]) - offset
        for entry in range(lists[row, 0], lists[row, 1]):
            line[words[entry] >> _BYTE] = np.int64(words[entry] & MISSING_CODE) - offset


@compiled(nogil=True)
def _unpack(data, at, kind, values, start, stop, squared, out):
    """The values of the people start to stop, a listed one's as if they had the base; ``start`` is a multiple of 4."""
    count = stop - start
    if kind == _BYTE:
        row = data[at + start : at + stop]
        for i in range(count):
            out[i] = values[0] + values[_FOUR] * row[i]
    else:
        row = data[at + start // _FOUR : at + -(-stop // _FOUR)]
        for byte in range(count // _FOUR):
            four, places = out[_FOUR * byte : _FOUR * byte + _FOUR], row[byte]
            four[0], four[1] = values[places & _LISTED], values[places >> 2 & _LISTED]
            four[2], four[3] = values[places >> _FOUR & _LISTED], values[places >> _FOUR + 2]
        for i in range(count // _FOUR * _FOUR, count):
            out[i] = values[row[i // _FOUR] >> 2 * (i % _FOUR) & _LISTED]
    if squared:
        for i in range(count):
            out[i] *= out[i]


@compiled(nogil=True)
def _change(word, values, squared):
    """What a list's entry adds to the value of the base."""
    value = values[0] + values[_FOUR] * (word & MISSING_CODE)
    return value * value - values[_LISTED] * values[_LISTED] if squared else value - values[_LISTED]


@compiled(nogil=True, fastmath={"reassoc", "contract"})
def _gather(words, at, end, stop, values, squared, left, out):
    """Adds the list's entries from ``at`` on, up to the person ``stop``; returns the first entry left over."""
    while at < end and words[at] >> _BYTE < stop:
        value, row = _change(words[at], values, squared), left[words[at] >> _BYTE]
        for k in range(out.shape[0]):
            out[k] += value * row[k]
        at += 1
    return at


@compiled(parallel=True, nogil=True)
def _back(data, words, kind, first, lists, values, squared, left, sums, rows, span, out):
    """out = X'left. A task goes through the people once, rows and lists together, so both find a span's part of ``left`` in the cache."""
    records, (people, columns) = kind.shape[0], left.shape
    for task in numba.prange(-(-records // rows)):
        low = np.int64(task) * rows
        high = min(records, low + rows)
        dense, reached = np.flatnonzero(kind[low:high]), lists[low:high, 0].copy()
        total, part, buffer = np.zeros((high - low, columns)), np.empty((dense.shape[0], columns)), np.empty(dense.shape[0] * span)
        for start in range(0, people, span):
            stop = min(people, start + span)
            if dense.shape[0]:
                block = buffer[: dense.shape[0] * (stop - start)].reshape((dense.shape[0], stop - start))
                for at in range(dense.shape[0]):
                    record = low + dense[at]
                    _unpack(data, first[record], kind[record], values[record], start, stop, squared, block[at])
                np.dot(block, left[start:stop], part)
                for at in range(dense.shape[0]):
                    total[dense[at]] += part[at]
            for row in range(high - low):
                reached[row] = _gather(words, reached[row], lists[low + row, 1], stop, values[low + row], squared, left, total[row])
        for row in range(high - low):
            common = values[low + row, _LISTED] if kind[low + row] == 0 else 0.0
            if squared:
                common *= common
            for k in range(columns):
                out[low + row, k] = total[row, k] + common * sums[k]


@compiled(nogil=True)
def _entry_of(words, low, high, person):
    """The first entry of the list low to high whose person isn't before ``person``."""
    while low < high:
        middle = (low + high) // 2
        if words[middle] >> _BYTE < person:
            low = middle + 1
        else:
            high = middle
    return low


@compiled(nogil=True, fastmath={"reassoc", "contract"})
def _spread(words, low, high, values, squared, start, right, out):
    for at in range(low, high):
        value, row = _change(words[at], values, squared), out[(words[at] >> _BYTE) - start]
        for k in range(right.shape[0]):
            row[k] += value * right[k]


@compiled(parallel=True, nogil=True)
def _forward(data, words, kind, first, lists, values, squared, right, rows, span, wide, image):
    """image += X right. A task of ``rows`` people has the rows' part, one of ``wide`` people the lists'."""
    people, columns = image.shape
    dense, listed = np.flatnonzero(kind), np.flatnonzero(lists[:, 1] > lists[:, 0])
    shift = np.zeros(columns)
    for record in np.flatnonzero(kind == 0):
        common = values[record, _LISTED]
        if squared:
            common *= common
        for k in range(columns):
            shift[k] += common * right[record, k]
    for task in numba.prange(-(-people // rows)):
        start = np.int64(task) * rows
        stop = min(people, start + rows)
        height = stop - start
        total, part = np.zeros((height, columns)), np.empty((height, columns))
        operand, buffer = np.empty((span, columns)), np.empty(span * height)
        for low in range(0, dense.shape[0], span):
            count = min(span, dense.shape[0] - low)
            block = buffer[: count * height].reshape((count, height))
            for at in range(count):
                record = dense[low + at]
                _unpack(data, first[record], kind[record], values[record], start, stop, squared, block[at])
                operand[at] = right[record]
            np.dot(block.T, operand[:count], part)
            total += part
        for i in range(height):
            for k in range(columns):
                image[start + i, k] += total[i, k] + shift[k]
    for task in numba.prange(-(-people // wide)):
        start = np.int64(task) * wide
        stop = min(people, start + wide)
        for record in listed:
            low = _entry_of(words, lists[record, 0], lists[record, 1], start)
            _spread(words, low, _entry_of(words, low, lists[record, 1], stop), values[record], squared, start, right[record], image[start:stop])


@compiled(parallel=True, nogil=True)
def _columns(data, words, kind, first, lists, values, out):
    for row in numba.prange(kind.shape[0]):
        if kind[row]:
            _unpack(data, first[row], kind[row], values[row], 0, out.shape[1], False, out[row])
        else:
            out[row] = values[row, _LISTED]
        for entry in range(lists[row, 0], lists[row, 1]):
            out[row, words[entry] >> _BYTE] = values[row, 0] + values[row, _FOUR] * (words[entry] & MISSING_CODE)


class _Growing:
    """An array that grows at its end without a second copy: the system moves its pages, and nothing may look at it meanwhile."""

    def __init__(self, dtype: Any) -> None:
        self.array = np.empty(0, dtype=dtype)
        self._memory: mmap.mmap | None = None

    def extend(self, count: int) -> None:
        dtype, size = self.array.dtype, self.array.size + count
        if not count:
            return
        self.array = np.empty(0, dtype=dtype)  # a view of the old size would forbid the new one
        if self._memory is None:
            self._memory = mmap.mmap(-1, size * dtype.itemsize, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        else:
            self._memory.resize(size * dtype.itemsize)
        self.array = np.frombuffer(self._memory, dtype=dtype, count=size)


class PackedCodes:
    """The uint8 codes [records, people] of a store, packed. Records are put a tile at a time, in any order; ``nbytes`` counts
    what they take so far."""

    def __init__(self, records: int, people: int) -> None:
        self.people = int(people)
        self._data, self._words = _Growing(np.uint8), _Growing(np.uint32)
        self.kind, self.base = np.zeros(records, dtype=np.uint8), np.zeros(records, dtype=np.uint8)
        self.first, self.lists = np.zeros(records, dtype=np.int64), np.zeros((records, 2), dtype=np.int64)
        self._filling = threading.Lock()

    @property
    def nbytes(self) -> int:
        return self._data.array.nbytes + self._words.array.nbytes + self.kind.nbytes + self.base.nbytes + self.first.nbytes + self.lists.nbytes

    def put(self, start: int, tile: NDArray[np.uint8], columns: NDArray[np.int64]) -> None:
        """The records from ``start`` on: the codes in ``tile``, a row each, of the people in its ``columns``."""
        if columns.shape != (self.people,) or start < 0 or start + tile.shape[0] > self.kind.size or np.any((columns < 0) | (columns >= tile.shape[1])):
            raise ValueError(f"{tile.shape} codes don't hold {self.people} people for the records from {start} of {self.kind.size}")
        put = slice(start, start + tile.shape[0])
        kind, base, named = self.kind[put], self.base[put], np.empty(tile.shape[0], dtype=np.int64)
        with self._filling:
            launch(_plan, tile, columns, _task_rows(tile.shape[0], _BYTE), kind, base, named)
            sizes = -(-(-(-self.people * kind.astype(np.int64) // _BYTE)) // _LINE) * _LINE
            rows, entries = self._data.array.size, self._words.array.size
            self.first[put] = rows + np.cumsum(sizes) - sizes
            self.lists[put] = entries + np.stack([np.cumsum(named) - named, np.cumsum(named)], axis=1)
            self._data.extend(int(sizes.sum()))
            self._words.extend(int(named.sum()))
            launch(_pack, tile, columns, _task_rows(tile.shape[0], _BYTE), self._data.array, self._words.array, kind, base, self.first[put], self.lists[put])

    def codes(self, records: NDArray[np.int64], offset: int = 0) -> NDArray[np.uint8]:
        """The codes [records, people] of ``records``, less ``offset`` modulo 256."""
        out = np.empty((records.shape[0], self.people), dtype=np.uint8)
        with workers_for(out.size):
            launch(_codes, self._data.array, self._words.array, self.kind[records], self.base[records], self.first[records], self.lists[records], offset, out)
        return out

    def rows(self, records: NDArray[np.int64], means: NDArray[np.float64], scales: NDArray[np.float64]) -> PackedRows:
        """The standardized genotypes of ``records``; ``means`` and ``scales`` are in signed-code units, as a block's are."""
        return PackedRows(self, records, means, scales)


class PackedRows:
    """Products with the standardized genotypes X [people, records] of some records of a ``PackedCodes``, read where they lie."""

    def __init__(self, codes: PackedCodes, records: NDArray[np.int64], means: NDArray[np.float64], scales: NDArray[np.float64]) -> None:
        if records.shape != means.shape or records.shape != scales.shape or np.any((records < 0) | (records >= codes.kind.size)):
            raise ValueError(f"{records.shape} records, {means.shape} means and {scales.shape} scales don't belong together")
        self.people, self.size = codes.people, records.size * codes.people
        # what the codes of 0, 1 and 2 copies and of the base stand for, and what one code more adds
        known = np.empty((records.size, _FOUR + 1))
        known[:, :_LISTED] = np.arange(_LISTED) * CODES_PER_DOSAGE
        known[:, _LISTED] = codes.base[records]
        known[:, :_FOUR] = (known[:, :_FOUR] - SIGNED_CODE_OFFSET - means[:, None]) / scales[:, None]
        known[:, _FOUR] = 1.0 / scales
        self._rows = codes._data.array, codes._words.array, codes.kind[records], codes.first[records], codes.lists[records], known

    def _operand(self, values: Any, rows: int) -> NDArray[np.float64]:
        operand = np.ascontiguousarray(values, dtype=np.float64)
        if operand.ndim != 2 or operand.shape[0] != rows:
            raise ValueError(f"the operand must be [{rows}, K]")  # the kernels check no bounds
        return operand

    def back(self, left: Any, squared: bool = False) -> NDArray[np.float64]:
        """X'left [records, K] for left [people, K], or (X * X)'left where ``squared``."""
        operand, side = self._operand(left, self.people), _block_side()
        out = np.empty((self._rows[2].size, operand.shape[1]))
        with workers_for(self.size * operand.shape[1]):
            _launch_blas(_back, *self._rows, squared, operand, operand.sum(axis=0), _task_rows(out.shape[0], side), side, out)
        return out

    def accumulate(self, right: Any, image: NDArray[np.float64], squared: bool = False) -> None:
        """image [people, K] += X right for right [records, K], or (X * X) right where ``squared``."""
        operand, side = self._operand(right, self._rows[2].size), _block_side()
        if image.shape != (self.people, operand.shape[1]):
            raise ValueError(f"image must be [{self.people}, {operand.shape[1]}]")
        with workers_for(self.size * operand.shape[1]):
            rows, wide = (-(-_task_rows(self.people, most) // _FOUR) * _FOUR for most in (side, self.people))
            _launch_blas(_forward, *self._rows, squared, operand, rows, side, wide, image)

    def columns(self, local: Any) -> NDArray[np.float64]:
        """The standardized genotypes X[:, local], dense and F-ordered."""
        index, (data, words, *of_records) = np.asarray(local, dtype=np.int64), self._rows
        out = np.empty((index.size, self.people))
        with workers_for(out.size):
            launch(_columns, data, words, *(values[index] for values in of_records), out)
        return out.T
