"""Records packed as ``benchmarks.stored_size`` plans them, written to one file and multiplied from there, against today's bytes.

    python -m benchmarks.packed_rows COHORT [--data dense] [--records 8192] [--folder DIR]

The file holds the rows of 2 or 8 bits a person, each at a multiple of LINE bytes, and then all lists, 4 bytes for each
person named: the person's number times 256, plus the code. A person named in a list has the place 3 in a row of 2 bits. Prints
how long packing, reading the file, unpacking it to today's bytes and the products take, and that the codes come back exactly.
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numba
import numpy as np

from benchmarks.stored_size import CODES, WHOLE, case, histograms, plan
from sv_pgs.compiled import compiled
from sv_pgs.host_kernels import HostCodes, _block_side, _launch_blas, _task_rows, launch

LINE = 64
FEW = 4
SLAB = 1024


class Rows(NamedTuple):
    """Packed records: the file's bytes, its lists, and for each record its kind, its most frequent code, and where its row and list begin."""

    data: np.ndarray
    words: np.ndarray
    kind: np.ndarray
    base: np.ndarray
    first: np.ndarray
    lists: np.ndarray


@compiled(parallel=True, nogil=True)
def _pack(codes, data, words, kind, base, first, lists):
    for row in numba.prange(kind.shape[0]):
        line, at, entry = codes[row], first[row], lists[row]
        if kind[row] == 8:
            data[at : at + line.shape[0]] = line
        elif kind[row] == 2:
            for start in range(0, line.shape[0], 4):
                byte = 0
                for person in range(start, min(start + 4, line.shape[0])):
                    code = np.int64(line[person])
                    place = code // 127 if code % 127 == 0 else 3
                    byte |= place << (2 * (person - start))
                    if place == 3:
                        words[entry] = person << 8 | code
                        entry += 1
                data[at + start // 4] = byte
        else:
            for person in range(line.shape[0]):
                if line[person] != base[row]:
                    words[entry] = person << 8 | np.int64(line[person])
                    entry += 1


@compiled(parallel=True, nogil=True)
def _codes(data, words, kind, base, first, lists, out):
    for row in numba.prange(kind.shape[0]):
        line, at = out[row], first[row]
        if kind[row] == 8:
            line[:] = data[at : at + line.shape[0]]
        elif kind[row] == 2:
            for start in range(0, line.shape[0], 4):
                byte = data[at + start // 4]
                for person in range(start, min(start + 4, line.shape[0])):
                    line[person] = (byte >> (2 * (person - start)) & 3) * 127 & 255
        else:
            line[:] = base[row]
        for entry in range(lists[row], lists[row + 1]):
            line[words[entry] >> 8] = words[entry] & 255


@compiled(nogil=True)
def _unpack(data, at, bits, values, start, stop, out):
    """The values of the people start to stop, one in a list as if it had the base; ``start`` is a multiple of 4."""
    count = stop - start
    if bits == 2:
        row = data[at + start // 4 : at + (stop + 3) // 4]
        for byte in range(count // 4):
            four = row[byte]
            out[4 * byte], out[4 * byte + 1], out[4 * byte + 2], out[4 * byte + 3] = values[four & 3], values[four >> 2 & 3], values[four >> 4 & 3], values[four >> 6]
        for i in range(count // 4 * 4, count):
            out[i] = values[row[i // 4] >> (2 * (i % 4)) & 3]
    else:
        row, zero, step = data[at + start : at + stop], values[0], (values[1] - values[0]) / 127
        for i in range(count):
            out[i] = zero + step * row[i]


@compiled(nogil=True)
def _place(words, low, high, person):
    """The first entry of the list low to high whose person isn't before ``person``."""
    while low < high:
        middle = (low + high) // 2
        if words[middle] >> 8 < person:
            low = middle + 1
        else:
            high = middle
    return low


@compiled(nogil=True, fastmath={"reassoc", "contract"})
def _gather(words, low, high, values, left, out):
    zero, step = values[0] - values[3], (values[1] - values[0]) / 127
    for at in range(low, high):
        value, row = zero + step * (words[at] & 255), left[words[at] >> 8]
        for k in range(out.shape[0]):
            out[k] += value * row[k]


@compiled(nogil=True, fastmath={"reassoc", "contract"})
def _spread(words, low, high, values, start, right, out):
    zero, step = values[0] - values[3], (values[1] - values[0]) / 127
    for at in range(low, high):
        value, row = zero + step * (words[at] & 255), out[(words[at] >> 8) - start]
        for k in range(right.shape[0]):
            row[k] += value * right[k]


@compiled(parallel=True, nogil=True)
def _back(data, kind, first, values, left, sums, rows, span, out):
    """out = X'left without what the lists add."""
    records, (people, columns) = kind.shape[0], left.shape
    for task in numba.prange(-(-records // rows)):
        low = np.int64(task) * rows
        high = min(records, low + rows)
        dense = low + np.flatnonzero(kind[low:high])
        total, part, buffer = np.zeros((dense.shape[0], columns)), np.empty((dense.shape[0], columns)), np.empty(dense.shape[0] * span)
        if dense.shape[0]:
            for start in range(0, people, span):
                stop = min(people, start + span)
                block = buffer[: dense.shape[0] * (stop - start)].reshape((dense.shape[0], stop - start))
                for at in range(dense.shape[0]):
                    record = dense[at]
                    _unpack(data, first[record], kind[record], values[record], start, stop, block[at])
                np.dot(block, left[start:stop], part)
                total += part
            for at in range(dense.shape[0]):
                out[dense[at]] = total[at]
        for record in range(low, high):
            if kind[record] == 0:
                for k in range(columns):
                    out[record, k] = values[record, 3] * sums[k]


@compiled(parallel=True, nogil=True)
def _back_lists(words, lists, values, left, workers, out):
    """out += the lists' part of X'left. A worker has the same people for every SLAB of records, so their rows of ``left`` stay in its cache."""
    records, (people, columns) = values.shape[0], left.shape
    wide, parts = -(-people // workers), np.empty((workers, SLAB, columns))
    for low in range(0, records, SLAB):
        count = min(SLAB, records - low)
        for worker in numba.prange(workers):
            start = worker * wide
            stop = min(people, start + wide)
            for row in range(count):
                parts[worker, row] = 0.0
                end = lists[low + row + 1]
                first = _place(words, lists[low + row], end, start)
                _gather(words, first, _place(words, first, end, stop), values[low + row], left, parts[worker, row])
        for row in numba.prange(count):
            for worker in range(workers):
                for k in range(columns):
                    out[low + row, k] += parts[worker, row, k]


@compiled(parallel=True, nogil=True)
def _forward(data, words, kind, first, lists, values, right, rows, span, wide, image):
    """image += X right. The lists go by ``wide`` people a task: each is searched for a task's first person."""
    people, columns = image.shape
    dense, listed = np.flatnonzero(kind), np.flatnonzero(lists[1:] > lists[:-1])
    shift = np.zeros(columns)
    for record in np.flatnonzero(kind == 0):
        for k in range(columns):
            shift[k] += values[record, 3] * right[record, k]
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
                _unpack(data, first[record], kind[record], values[record], start, stop, block[at])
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
            low = _place(words, lists[record], lists[record + 1], start)
            _spread(words, low, _place(words, low, lists[record + 1], stop), values[record], start, right[record], image[start:stop])


@compiled(nogil=True, fastmath={"reassoc", "contract"})
def _sums4(values, a, b, c, d, out):
    s = t = u = v = 0.0
    for i in range(values.shape[0]):
        s += values[i] * a[i]
        t += values[i] * b[i]
        u += values[i] * c[i]
        v += values[i] * d[i]
    out[0] += s
    out[1] += t
    out[2] += u
    out[3] += v


@compiled(nogil=True, fastmath={"reassoc", "contract"})
def _sums1(values, a, out):
    s = 0.0
    for i in range(values.shape[0]):
        s += values[i] * a[i]
    out[0] += s


@compiled(parallel=True, nogil=True)
def _back_few(data, words, kind, first, lists, values, turned, sums, rows, span, out):
    """out = X'turned' for ``turned`` [1 or 4, people]."""
    records, (width, people) = kind.shape[0], turned.shape
    for task in numba.prange(-(-records // rows)):
        low = np.int64(task) * rows
        high = min(records, low + rows)
        total, held = np.zeros((high - low, width)), np.empty(span)
        for start in range(0, people, span):
            stop = min(people, start + span)
            for record in range(low, high):
                if kind[record]:
                    _unpack(data, first[record], kind[record], values[record], start, stop, held)
                    if width == 1:
                        _sums1(held[: stop - start], turned[0, start:stop], total[record - low])
                    else:
                        a, b, c, d = turned[0, start:stop], turned[1, start:stop], turned[2, start:stop], turned[3, start:stop]
                        _sums4(held[: stop - start], a, b, c, d, total[record - low])
        for record in range(low, high):
            zero, step = values[record, 0] - values[record, 3], (values[record, 1] - values[record, 0]) / 127
            for at in range(lists[record], lists[record + 1]):
                value, person = zero + step * (words[at] & 255), words[at] >> 8
                for k in range(width):
                    total[record - low, k] += value * turned[k, person]
            for k in range(out.shape[1]):
                out[record, k] = total[record - low, k] + (values[record, 3] * sums[k] if kind[record] == 0 else 0.0)


class Packed:
    """Products with standardized genotypes [people, records] from their packed rows. ``values`` [records, 4]: what the codes 0, 127
    and 254 and the most frequent one stand for."""

    def __init__(self, rows: Rows, values: np.ndarray, people: int) -> None:
        self.rows, self.people = (rows.data, rows.words, rows.kind, rows.first, rows.lists, values), people

    def back(self, left: np.ndarray) -> np.ndarray:
        records = self.rows[2].size
        out, side = np.empty((records, left.shape[1])), _block_side()
        if left.shape[1] <= FEW:
            turned = np.zeros((1 if left.shape[1] == 1 else FEW, self.people))
            turned[: left.shape[1]] = left.T
            launch(_back_few, *self.rows, turned, turned.sum(axis=1), _task_rows(records, side), 1024, out)
        else:
            data, words, kind, first, lists, values = self.rows
            _launch_blas(_back, data, kind, first, values, left, left.sum(axis=0), _task_rows(records, side), side, out)
            launch(_back_lists, words, lists, values, left, numba.get_num_threads(), out)
        return out

    def accumulate(self, right: np.ndarray, image: np.ndarray) -> None:
        side = _block_side()
        rows = -(-_task_rows(self.people, side) // 8) * 8
        _launch_blas(_forward, *self.rows, right, rows, side, -(-self.people // (2 * numba.get_num_threads())), image)


def lined(size: int) -> np.ndarray:
    """Zeroed bytes that begin at a multiple of LINE."""
    held = np.zeros(size + LINE, np.uint8)
    held[::4096] = 0
    return held[-held.ctypes.data % LINE :][:size]


def pack(codes: np.ndarray, counts: np.ndarray) -> Rows:
    """The rows of codes [records, people], of which ``counts`` people have each code."""
    people, (_size, kind, named) = codes.shape[1], plan(counts)
    first = np.concatenate([[0], np.cumsum(-(-((people * kind + 7) // 8) // LINE) * LINE)])
    lists = np.concatenate([[0], np.cumsum(named)])
    data = lined(first[-1] + 4 * lists[-1])
    rows = Rows(data, data[first[-1] :].view(np.uint32), kind, counts.argmax(axis=1), first, lists)
    launch(_pack, codes, *rows)
    return rows


def seconds(call, turns: int = 3) -> str:
    """Every turn's milliseconds, after one that isn't counted."""
    call()
    taken = []
    for _ in range(turns):
        begun = time.perf_counter()
        call()
        taken.append(f"{1e3 * (time.perf_counter() - begun):.0f}")
    return " ".join(taken)


def read(path: Path, threads: int, cold: bool) -> tuple[np.ndarray, float]:
    """The file's bytes in memory and the seconds that took; ``cold``: after the system was asked to forget the file."""
    size, piece = path.stat().st_size, 1 << 24
    held = lined(size)
    with open(path, "rb", buffering=0) as file, ThreadPoolExecutor(threads) as pool:
        if cold:
            os.fsync(file.fileno())
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        begun = time.perf_counter()
        got = sum(pool.map(lambda start: os.preadv(file.fileno(), [memoryview(held)[start : start + piece]], start), range(0, size, piece)))
        taken = time.perf_counter() - begun
    if got != size:
        raise SystemExit(f"{got} of {size} bytes were read")
    return held, taken


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cohort", type=Path)
    parser.add_argument("--data", default="dense", choices=("dense", "sparse", "called"))
    parser.add_argument("--records", type=int, default=8192)
    parser.add_argument("--folder", type=Path, default=Path("."))
    args = parser.parse_args()
    codes = case(args.cohort, args.data)[0][: args.records]
    codes = codes[codes.max(axis=1) > codes.min(axis=1)]
    (records, people), threads = codes.shape, numba.get_num_threads()
    million = 1e6 / records
    pack(codes[:64], histograms(codes[:64]))
    begun = time.perf_counter()
    counts = histograms(codes)
    rows = pack(codes, counts)
    packing = time.perf_counter() - begun
    kinds = dict(zip(*(part.tolist() for part in np.unique(rows.kind, return_counts=True))))
    print(f"PACKED\t{args.data}\t{records} records\t{people} people\tkinds {kinds}\t{rows.data.size * million / 1e9:.2f} GB per million, "
          f"{4 * rows.lists[-1] * million / 1e9:.2f} of them lists\tpacked at {packing * million:.0f} s per million on {threads} threads", flush=True)
    for name, content in (("packed", rows.data), ("bytes", codes)):
        path = args.folder / f"{name}.bin"
        content.tofile(path)
        for cold in (True, False):
            held, taken = read(path, threads, cold)
            print(f"READ\t{name}\t{'from disk' if cold else 'from the cache'}\t{held.size / taken / 1e9:.2f} GB/s\t{taken * million:.1f} s per million", flush=True)
        if name == "packed":
            rows = rows._replace(data=held, words=held[rows.first[-1] :].view(np.uint32))
        path.unlink()
    again = np.empty_like(codes)
    taken = seconds(lambda: launch(_codes, *rows, again))
    if not np.array_equal(again, codes):
        raise SystemExit("other codes came back")
    print(f"UNPACKED\tto bytes, exactly\t{records} records in ms: {taken}", flush=True)
    whole = np.arange(CODES)
    sums = counts @ whole
    mean, scale = sums / people, np.sqrt(people * (counts @ whole**2) - sums**2) / people
    values = (np.column_stack([np.tile(WHOLE, (records, 1)), rows.base]) - mean[:, None]) / scale[:, None]
    packed = Packed(rows, values, people)
    rng = np.random.default_rng(1)
    today = HostCodes((codes.astype(np.int16) - 127).astype(np.int8), people, mean - 127, scale)
    check = np.arange(0, records, max(1, records // 64))
    x = (codes[check] - mean[check, None]) / scale[check, None]
    for columns in (1, 4, 32, 128):
        left, right = rng.standard_normal((people, columns)), rng.standard_normal((records, columns))
        apart = np.abs(packed.back(left)[check] - x @ left).max()
        some = np.zeros((records, columns))
        some[check] = right[check]
        image, old = np.zeros((people, columns)), np.zeros((people, columns))
        packed.accumulate(some, image)
        further = np.abs(image - x.T @ right[check]).max()
        if max(apart, further) > 1e-6:
            raise SystemExit(f"{columns} columns: the products are off by {apart:.1e} and {further:.1e}")
        print(f"PRODUCT\t{columns}\tX'L ms: bytes {seconds(lambda: today.back(left))}, packed {seconds(lambda: packed.back(left))}\t"
              f"X R ms: bytes {seconds(lambda: today.accumulate(right, old))}, packed {seconds(lambda: packed.accumulate(right, image))}\toff by {apart:.1e} {further:.1e}", flush=True)


if __name__ == "__main__":
    main()
