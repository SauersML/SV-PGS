"""Records packed as ``benchmarks.stored_size`` counts them, written to one file and multiplied from there, against today's bytes.

    python -m benchmarks.packed_rows COHORT --density dense --loss 1e-3 [--records 8192] [--folder DIR]

A file is the records' rows one after another, each at a multiple of 64 bytes: 2, 4 or 8 bits a person, or a sorted list
of 4 bytes for each person who hasn't the most frequent value (the person's number times 16, plus the value's place). A
table holds each record's standardized values, so a product needs no mean and no scale. Prints how long packing, reading
the file and the products take, and that the products agree with those of the same values as bytes.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numba
import numpy as np

from benchmarks.stored_size import CODES, LOSSES, histograms, plans
from sv_pgs.compiled import compiled
from sv_pgs.host_kernels import HostCodes, _block_side, _launch_blas, _task_rows, launch

LINE = 64
FEW = 4


@compiled(parallel=True, nogil=True)
def _sizes(counts, levels, kind, first):
    """``first`` [p + 1]: where each record's row begins."""
    people = counts[0].sum()
    size = np.zeros(kind.shape[0], np.int64)
    for row in numba.prange(kind.shape[0]):
        if kind[row]:
            size[row] = (people * kind[row] + 7) // 8
        else:
            for code in range(CODES):
                if levels[row, code]:
                    size[row] += 4 * counts[row, code]
    first[0] = 0
    for row in range(kind.shape[0]):
        first[row + 1] = first[row] + (size[row] + LINE - 1) // LINE * LINE


@compiled(parallel=True, nogil=True)
def _pack(codes, levels, kind, first, words, data):
    for row in numba.prange(kind.shape[0]):
        bits, at, level, line = kind[row], first[row], levels[row], codes[row]
        if bits == 0:
            at //= 4
            for person in range(line.shape[0]):
                if level[line[person]]:
                    words[at] = np.uint32(person) << np.uint32(4) | np.uint32(level[line[person]])
                    at += 1
        else:
            share = 8 // bits
            for start in range(0, line.shape[0], share):
                byte = 0
                for person in range(start, min(start + share, line.shape[0])):
                    byte |= level[line[person]] << (bits * (person - start))
                data[at + start // share] = byte


@compiled(nogil=True)
def _unpack(data, at, bits, table, start, stop, out):
    """The values of the people start to stop; ``start`` is a multiple of 4."""
    count = stop - start
    if bits == 2:
        row = data[at + start // 4 : at + (stop + 3) // 4]
        for byte in range(count // 4):
            four = row[byte]
            out[4 * byte], out[4 * byte + 1], out[4 * byte + 2], out[4 * byte + 3] = table[four & 3], table[four >> 2 & 3], table[four >> 4 & 3], table[four >> 6]
        for i in range(count // 4 * 4, count):
            out[i] = table[row[i // 4] >> (2 * (i % 4)) & 3]
    elif bits == 4:
        row = data[at + start // 2 : at + (stop + 1) // 2]
        for byte in range(count // 2):
            two = row[byte]
            out[2 * byte], out[2 * byte + 1] = table[two & 15], table[two >> 4]
        if count % 2:
            out[count - 1] = table[row[count // 2] & 15]
    else:
        row = data[at + start : at + stop]
        for i in range(count):
            out[i] = table[row[i]]


@compiled(nogil=True)
def _place(words, low, high, person):
    """The first entry of the list low to high whose person isn't before ``person``."""
    while low < high:
        middle = (low + high) // 2
        if words[middle] >> 4 < person:
            low = middle + 1
        else:
            high = middle
    return low


@compiled(nogil=True, fastmath={"reassoc", "contract"})
def _gather(words, low, high, table, left, out):
    for at in range(low, high):
        value, row = table[words[at] & 15] - table[0], left[words[at] >> 4]
        for k in range(out.shape[0]):
            out[k] += value * row[k]


@compiled(nogil=True, fastmath={"reassoc", "contract"})
def _spread(words, low, high, table, start, right, out):
    for at in range(low, high):
        value, row = table[words[at] & 15] - table[0], out[(words[at] >> 4) - start]
        for k in range(right.shape[0]):
            row[k] += value * right[k]


@compiled(parallel=True, nogil=True)
def _back(data, words, first, ends, kind, table, left, sums, rows, span, out):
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
                    _unpack(data, first[record], kind[record], table[record], start, stop, block[at])
                np.dot(block, left[start:stop], part)
                total += part
            for at in range(dense.shape[0]):
                out[dense[at]] = total[at]
        for record in range(low, high):
            if kind[record] == 0:
                for k in range(columns):
                    out[record, k] = table[record, 0] * sums[k]
                _gather(words, first[record] // 4, ends[record], table[record], left, out[record])


@compiled(parallel=True, nogil=True)
def _forward(data, words, first, ends, kind, table, right, rows, span, wide, image):
    """image += X right. The lists go by ``wide`` people a task: each is searched for a task's first person."""
    people, columns = image.shape
    dense, lists = np.flatnonzero(kind), np.flatnonzero(kind == 0)
    shift = np.zeros(columns)
    for record in lists:
        for k in range(columns):
            shift[k] += table[record, 0] * right[record, k]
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
                _unpack(data, first[record], kind[record], table[record], start, stop, block[at])
                operand[at] = right[record]
            np.dot(block.T, operand[:count], part)
            total += part
        for i in range(height):
            for k in range(columns):
                image[start + i, k] += total[i, k] + shift[k]
    for task in numba.prange(-(-people // wide)):
        start = np.int64(task) * wide
        stop = min(people, start + wide)
        for record in lists:
            low = _place(words, first[record] // 4, ends[record], start)
            _spread(words, low, _place(words, low, ends[record], stop), table[record], start, right[record], image[start:stop])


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
def _back_few(data, words, first, ends, kind, table, turned, sums, rows, span, out):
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
                    _unpack(data, first[record], kind[record], table[record], start, stop, held)
                    if width == 1:
                        _sums1(held[: stop - start], turned[0, start:stop], total[record - low])
                    else:
                        a, b, c, d = turned[0, start:stop], turned[1, start:stop], turned[2, start:stop], turned[3, start:stop]
                        _sums4(held[: stop - start], a, b, c, d, total[record - low])
        for record in range(low, high):
            if kind[record] == 0:
                for at in range(first[record] // 4, ends[record]):
                    value, person = table[record, words[at] & 15] - table[record, 0], words[at] >> 4
                    for k in range(width):
                        total[record - low, k] += value * turned[k, person]
                for k in range(width):
                    total[record - low, k] += table[record, 0] * sums[k]
            for k in range(out.shape[1]):
                out[record, k] = total[record - low, k]


class Packed:
    """Products with standardized genotypes [people, records] from their packed rows."""

    def __init__(self, data: np.ndarray, first: np.ndarray, ends: np.ndarray, kind: np.ndarray, table: np.ndarray, people: int) -> None:
        self.data, self.words, self.people = data, data.view(np.uint32), people
        self.first, self.ends, self.kind, self.table = first, ends, kind, table

    @property
    def _rows(self):
        return self.data, self.words, self.first, self.ends, self.kind, self.table

    def back(self, left: np.ndarray) -> np.ndarray:
        out, side = np.empty((self.kind.size, left.shape[1])), _block_side()
        if left.shape[1] <= FEW:
            turned = np.zeros((1 if left.shape[1] == 1 else FEW, self.people))
            turned[: left.shape[1]] = left.T
            launch(_back_few, *self._rows, turned, turned.sum(axis=1), _task_rows(out.shape[0], side), 1024, out)
        else:
            _launch_blas(_back, *self._rows, left, left.sum(axis=0), _task_rows(out.shape[0], side), side, out)
        return out

    def accumulate(self, right: np.ndarray, image: np.ndarray) -> None:
        side = _block_side()
        rows = -(-_task_rows(self.people, side) // 8) * 8
        wide = -(-self.people // (2 * numba.get_num_threads()))
        _launch_blas(_forward, *self._rows, right, rows, side, wide, image)


def pack(codes: np.ndarray, loss: float):
    """The rows of codes [records, people] at a loss of ``loss``, where each begins and its list ends, its kind, and its values, how many have each,
    and the place among them of every code."""
    counts, levels = histograms(codes), np.zeros((codes.shape[0], 1, 256), np.uint8)
    kind = plans(counts, levels, np.array([loss]))[:, 0, 1].astype(np.int64)
    levels = levels[:, 0]
    first, value = np.empty(kind.size + 1, np.int64), np.zeros((kind.size, 256))
    _sizes(counts, levels, kind, first)
    many = np.zeros((kind.size, 256))
    rows = np.arange(kind.size)[:, None]
    np.add.at(many, (rows, levels[:, :CODES]), counts)
    np.add.at(value, (rows, levels[:, :CODES]), counts * np.arange(CODES, dtype=float))
    np.divide(value, many, out=value, where=many > 0)
    data = np.zeros(first[-1] + LINE, np.uint8)
    data = data[-data.ctypes.data % LINE :][: first[-1]]
    launch(_pack, codes, levels, kind, first, data.view(np.uint32), data)
    ends = first[:-1] // 4 + np.where(kind == 0, codes.shape[1] - many[:, 0], 0).astype(np.int64)
    return data, first, ends, kind, value, many, levels


def seconds(call, turns: int = 3) -> str:
    """Every turn's milliseconds, the first after one that isn't counted."""
    call()
    taken = []
    for _ in range(turns):
        begun = time.perf_counter()
        call()
        taken.append(f"{1e3 * (time.perf_counter() - begun):.0f}")
    return " ".join(taken)


def read(path: Path, threads: int, cold: bool) -> tuple[np.ndarray, float]:
    """The file's bytes in memory and the seconds that took; ``cold``: after the system was asked to forget the file."""
    from concurrent.futures import ThreadPoolExecutor

    size, piece = path.stat().st_size, 1 << 24
    held = np.empty(size + LINE, np.uint8)
    held = held[-held.ctypes.data % LINE :][:size]
    held[:: 4096] = 0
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
    parser.add_argument("--density", default="dense")
    parser.add_argument("--loss", type=float, default=1e-3, choices=LOSSES.tolist())
    parser.add_argument("--records", type=int, default=8192)
    parser.add_argument("--folder", type=Path, default=Path("."))
    args = parser.parse_args()
    untyped = np.flatnonzero(~np.load(args.cohort / "records.npz")[args.density])[: args.records]
    codes = np.load(args.cohort / f"codes_{args.density}.npy", mmap_mode="r")[untyped]
    codes = codes[codes.max(axis=1) > codes.min(axis=1)]
    (records, people), threads = codes.shape, numba.get_num_threads()
    per_million = 1e6 / records
    pack(codes[:64], args.loss)
    begun = time.perf_counter()
    data, first, ends, kind, value, many, levels = pack(codes, args.loss)
    packing = time.perf_counter() - begun
    mean = (many * value).sum(axis=1) / people
    scale = np.sqrt((many * np.square(value - mean[:, None])).sum(axis=1) / people)
    print(f"PACKED\t{args.density}\t{records} records\t{people} people\tloss {args.loss}\tkinds {dict(zip(*(part.tolist() for part in np.unique(kind, return_counts=True))))}\t"
          f"{data.size * per_million / 1e9:.2f} GB per million\tpacked at {packing * per_million:.0f} s per million on {threads} threads", flush=True)
    for name, content in (("packed", data), ("bytes", codes)):
        path = args.folder / f"{name}.bin"
        content.tofile(path)
        for cold in (True, False):
            held, taken = read(path, threads, cold)
            print(f"READ\t{name}\t{'from disk' if cold else 'from the cache'}\t{held.size / taken / 1e9:.2f} GB/s\t{taken * per_million:.1f} s per million", flush=True)
        if name == "packed":
            data = held
        path.unlink()
    packed = Packed(data, first, ends, kind, (value - mean[:, None]) / scale[:, None], people)
    exact = np.take_along_axis(value, levels[:, :CODES].astype(np.int64), axis=1)
    rng = np.random.default_rng(1)
    today = HostCodes((codes.astype(np.int16) - 127).astype(np.int8), people, codes.mean(axis=1) - 127, codes.std(axis=1))
    check = np.arange(0, records, max(1, records // 64))
    x = np.stack([(exact[row][codes[row]] - mean[row]) / scale[row] for row in check])
    for columns in (1, 4, 32, 128):
        left, right = rng.standard_normal((people, columns)), rng.standard_normal((records, columns))
        apart = np.abs(packed.back(left)[check] - x @ left).max()
        some = np.zeros((records, columns))
        some[check] = right[check]
        image, old = np.zeros((people, columns)), np.zeros((people, columns))
        packed.accumulate(some, image)
        further = np.abs(image - x.T @ right[check]).max()
        print(f"PRODUCT\t{columns}\tX'L ms: bytes {seconds(lambda: today.back(left))}, packed {seconds(lambda: packed.back(left))}\t"
              f"X R ms: bytes {seconds(lambda: today.accumulate(right, old))}, packed {seconds(lambda: packed.accumulate(right, image))}\toff by {apart:.1e} {further:.1e}", flush=True)


if __name__ == "__main__":
    main()
