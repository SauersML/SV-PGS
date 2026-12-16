"""Numba kernels on the host: their scheduling, and the products of int8 genotype codes (``HostCodes``)."""
from __future__ import annotations

import math
import threading
import time
from functools import cache, cached_property
from pathlib import Path
from typing import Any

import numba
import numpy as np
import scipy.linalg.cython_blas  # noqa: F401  (the BLAS of Numba's np.dot, loaded before _blas looks for it)
from numpy.typing import NDArray
from threadpoolctl import ThreadpoolController


class _Schedules(threading.local):
    def __init__(self):
        self.choices = {}


_schedules = _Schedules()

# Numba's workqueue threading layer, its fallback where neither TBB nor GNU OpenMP is installed, is not thread-safe: two
# threads launching parallel kernels at once abort or crash the process. Every parallel launch holds this lock; each
# launch uses every worker anyway.
_LAUNCH = threading.Lock()


def launch(kernel, *arguments):
    """``kernel(*arguments)`` with no other parallel kernel running in the process."""
    with _LAUNCH:
        return kernel(*arguments)


def _one_worker(kernel, workers, arguments):
    numba.set_num_threads(1)
    try:
        return launch(kernel, *arguments)
    finally:
        numba.set_num_threads(workers)


def row_kernel(kernel, node_visits: int, *arguments):
    """``kernel(*arguments)`` on one worker or on the caller's pool, whichever ran faster for this shape of work.

    The first call of a shape warms up, then times both schedules and remembers the faster one. A shape is the kernel,
    the worker count, and the octave of ``node_visits`` and of every array extent: exact sizes would be timed again at
    nearly every call of a kernel whose step count changes. A kernel must overwrite its outputs completely, since a
    timing runs it three times. The arithmetic is the same in either schedule.
    """
    workers = numba.get_num_threads()
    if workers == 1:
        return launch(kernel, *arguments)
    shapes = tuple((tuple(int(extent).bit_length() for extent in argument.shape), argument.dtype.str) for argument in arguments if hasattr(argument, "shape"))
    key = (kernel, workers, int(node_visits).bit_length(), shapes)
    single = _schedules.choices.get(key)
    if single is None:
        launch(kernel, *arguments)  # compilation and pool initialization are not timed
        started = time.perf_counter()
        _one_worker(kernel, workers, arguments)
        single_seconds = time.perf_counter() - started
        started = time.perf_counter()
        result = launch(kernel, *arguments)
        parallel_seconds = time.perf_counter() - started
        _schedules.choices[key] = single_seconds < parallel_seconds
        return result
    return _one_worker(kernel, workers, arguments) if single else launch(kernel, *arguments)


@cache
def _blas() -> ThreadpoolController:
    """The process's BLAS libraries, the one Numba's ``np.dot`` calls (``cython_blas``, imported above) among them."""
    return ThreadpoolController()


@cache
def _block_side() -> int:
    """The side of a square float64 block that fills a core's second-level cache, in whole cache lines; one line
    where the kernel lists no such cache. It sets the products' speed, not what they compute."""
    size = 0
    for index in Path("/sys/devices/system/cpu/cpu0/cache").glob("index*"):
        if (index / "level").read_text().strip() == "2":
            size = int((index / "size").read_text().strip().removesuffix("K")) * 1024
    return max(1, math.isqrt(size // _LINE) // _LINE) * _LINE


_LINE = 8
"""The bytes of a word, and the float64 values of a cache line."""


def _task_rows(count: int, most: int) -> int:
    """Rows a task takes, at most ``most``: Numba gives every worker as many tasks, so each takes the same part of a
    worker's even share."""
    share = max(1, -(-count // numba.get_num_threads()))
    return -(-share // -(-share // most))


@numba.njit(parallel=True, nogil=True, cache=True)
def _count_carriers(codes, flipped, samples, out):
    for row in numba.prange(out.shape[0]):
        zero, count = 127 if flipped[row] else -127, 0
        for i in range(samples):
            count += codes[row, i] != zero
        out[row] = count


@numba.njit(nogil=True, cache=True)
def _carriers(codes, words, flipped, row, start, stop, value, index):
    """The nonzero u of variant ``row`` at samples start..stop and where they are; returns their count. A word that holds
    only the commoner homozygote is passed over whole."""
    zero = np.uint64(0x7F7F7F7F7F7F7F7F) if flipped else np.uint64(0x8181818181818181)
    sign, count, first = -1 if flipped else 1, 0, start
    while first < stop:
        last = min(first + _LINE, stop)
        if last - first == _LINE and first % _LINE == 0 and words[row, first // _LINE] == zero:
            first = last
            continue
        for i in range(first, last):
            minor = 127 + sign * np.int64(codes[row, i])
            value[count], index[count] = minor, i
            count += minor != 0
        first = last
    return count


@numba.njit(nogil=True, cache=True, fastmath={"reassoc", "contract"})
def _combine(value, index, count, operand, out, row):
    """out[row] += sum_t value[t] operand[index[t]] over t < count, four at a time."""
    at = 0
    while at + 4 <= count:
        v0, v1, v2, v3 = value[at], value[at + 1], value[at + 2], value[at + 3]
        i0, i1, i2, i3 = index[at], index[at + 1], index[at + 2], index[at + 3]
        for k in range(operand.shape[1]):
            out[row, k] += v0 * operand[i0, k] + v1 * operand[i1, k] + v2 * operand[i2, k] + v3 * operand[i3, k]
        at += 4
    while at < count:
        v0, i0 = value[at], index[at]
        for k in range(operand.shape[1]):
            out[row, k] += v0 * operand[i0, k]
        at += 1


@numba.njit(nogil=True, cache=True)
def _convert(codes, row, start, sign, shift, squared, out):
    """out[i] = sign s + shift for the variant's samples from ``start``, or its square."""
    for i in range(out.shape[0]):
        value = sign * np.float64(codes[row, start + i]) + shift
        out[i] = value * value if squared else value


@numba.njit(parallel=True, nogil=True, cache=True)
def _back(codes, words, flipped, minor, scale, listed, left, sums, squared, rows, span, out):
    """out = X'left, or (X * X)'left where ``squared``."""
    variants, (samples, columns) = minor.shape[0], left.shape
    for task in numba.prange(-(-variants // rows)):
        first = np.int64(task) * rows
        last = min(variants, first + rows)
        dense = 0
        for variant in range(first, last):
            dense += not listed[variant]
        total, part = np.zeros((last - first, columns)), np.empty((dense, columns))
        value, index, buffer = np.empty(span + 1), np.empty(span + 1, np.int64), np.empty(dense * span)
        for start in range(0, samples, span):
            stop = min(samples, start + span)
            block = buffer[: dense * (stop - start)].reshape((dense, stop - start))
            at = 0
            for variant in range(first, last):
                if listed[variant]:
                    count = _carriers(codes, words, flipped[variant], variant, start, stop, value, index)
                    _combine(value, index, count, left, total, variant - first)
                else:
                    shift = 127.0 - minor[variant] if squared else 127.0
                    _convert(codes, variant, start, -1.0 if flipped[variant] else 1.0, shift, squared, block[at])
                    at += 1
            if dense:
                np.dot(block, left[start:stop], part)
                at = 0
                for variant in range(first, last):
                    if not listed[variant]:
                        total[variant - first] += part[at]
                        at += 1
        for variant in range(first, last):
            for k in range(columns):
                if squared:
                    out[variant, k] = total[variant - first, k] / (scale[variant] * scale[variant])
                else:
                    out[variant, k] = (total[variant - first, k] - minor[variant] * sums[k]) / scale[variant]


@numba.njit(parallel=True, nogil=True, cache=True)
def _forward(codes, words, flipped, listed, dense, scaled, offset, rows, span, image):
    """image += U'scaled - offset; ``listed`` and ``dense`` name the variants of each kind."""
    samples, columns = image.shape
    for task in numba.prange(-(-samples // rows)):
        start = np.int64(task) * rows
        stop = min(samples, start + rows)
        height = stop - start
        total, part = np.zeros((height, columns)), np.empty((height, columns))
        operand, buffer = np.empty((span, columns)), np.empty(span * height)
        for first in range(0, dense.shape[0], span):
            count = min(span, dense.shape[0] - first)
            block = buffer[: count * height].reshape((count, height))
            for r in range(count):
                variant = dense[first + r]
                _convert(codes, variant, start, -1.0 if flipped[variant] else 1.0, 127.0, False, block[r])
                operand[r] = scaled[variant]
            np.dot(block.T, operand[:count], part)
            total += part
        # each sample's carried variants, gathered from the variants' carriers
        value, index = np.empty(height + 1), np.empty(height + 1, np.int64)
        values, variants, counts = np.empty((height, span)), np.empty((height, span), np.int64), np.empty(height, np.int64)
        for first in range(0, listed.shape[0], span):
            counts[:] = 0
            for variant in listed[first : min(first + span, listed.shape[0])]:
                for t in range(_carriers(codes, words, flipped[variant], variant, start, stop, value, index)):
                    i = index[t] - start
                    values[i, counts[i]], variants[i, counts[i]] = value[t], variant
                    counts[i] += 1
            for i in range(height):
                _combine(values[i], variants[i], counts[i], scaled, total, i)
        for i in range(height):
            for k in range(columns):
                image[start + i, k] += total[i, k] - offset[k]


@numba.njit(parallel=True, nogil=True, cache=True)
def _standardize(codes, variants, means, scales, out):
    """out[r] = the standardized genotypes of variant variants[r]."""
    for r in numba.prange(variants.shape[0]):
        row, target = codes[variants[r]], out[r]
        mean, scale = means[variants[r]], scales[variants[r]]
        for i in range(out.shape[1]):
            target[i] = (np.float64(row[i]) - mean) / scale


class HostCodes:
    """Products with one block's standardized genotypes x = (s - mean) / scale on the host, from its int8 codes s [p, n].

    Each variant is counted from its commoner homozygote: u = 127 + s where the mean is at most 0, else 127 - s, in
    [0, 254]. Then x = (u - m) / d with m = 127 - |mean| and d = +-scale. A variant that few samples carry (``listed``)
    enters a product by the list of its carriers. The other codes are converted to float64 a cache-sized block at a time
    and multiplied by BLAS, one thread a worker. The centring subtracts m, which is small for a rare variant, so little
    cancels. The sums are fp64 and exact but for their rounding.

    The transients of a product are a few such blocks a worker.
    """

    def __init__(self, codes: NDArray[np.int8], samples: int, means: NDArray[np.float64], scales: NDArray[np.float64]) -> None:
        self.codes, self.samples = np.ascontiguousarray(codes), int(samples)
        self.means, self.scales = means, scales
        self.flipped = means > 0.0
        self.minor, self.signed_scales = 127.0 - np.abs(means), np.where(self.flipped, -scales, scales)
        self.words = self.codes[:, : self.codes.shape[1] // _LINE * _LINE].view(np.uint64)

    @cached_property
    def listed(self) -> NDArray[np.bool_]:
        """The variants with at most a quarter of the samples as carriers: about where a list costs what a block does."""
        carriers = np.empty(self.means.shape[0], dtype=np.int64)
        launch(_count_carriers, self.codes, self.flipped, self.samples, carriers)
        return 4 * carriers <= self.samples

    @staticmethod
    def _operand(values: Any, rows: int) -> NDArray[np.float64]:
        """``values`` as C-contiguous float64 [rows, K]; the kernels do not check their bounds."""
        operand = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
        if operand.ndim != 2 or operand.shape[0] != rows:
            raise ValueError(f"the operand must be [{rows}, K]")
        return operand

    def _launch(self, kernel: Any, *arguments: Any) -> None:
        # inside the launch lock: a limit that another thread's outlived would restore one thread for good
        with _LAUNCH, _blas().limit(limits=1, user_api="blas"):
            kernel(self.codes, self.words, self.flipped, *arguments)

    def back(self, left: Any) -> NDArray[np.float64]:
        """X' left [p, K] for left [n, K]."""
        return self._back_product(self._operand(left, self.samples), self.listed, False)

    def back_squared(self, weights: Any) -> NDArray[np.float64]:
        """(X * X)' weights [p, K] for weights [n, K]."""
        return self._back_product(self._operand(weights, self.samples), np.zeros_like(self.flipped), True)

    def _back_product(self, operand: NDArray[np.float64], listed: NDArray[np.bool_], squared: bool) -> NDArray[np.float64]:
        out = np.empty((self.means.shape[0], operand.shape[1]))
        side = _block_side()
        self._launch(
            _back, self.minor, self.signed_scales, listed, operand, operand.sum(axis=0), squared, _task_rows(out.shape[0], side), side, out,
        )
        return out

    def accumulate(self, right: Any, image: NDArray[np.float64]) -> None:
        """image [n, K] += X right for right [p, K]."""
        scaled = self._operand(right, self.means.shape[0]) / self.signed_scales[:, None]
        if image.shape != (self.samples, scaled.shape[1]):
            raise ValueError(f"image must be [{self.samples}, {scaled.shape[1]}]")
        offset = (self.minor[:, None] * scaled).sum(axis=0)  # not a BLAS product: its threads would spin beside the kernel's
        side = _block_side()
        rows = -(-_task_rows(self.samples, side) // _LINE) * _LINE  # whole words of codes, which ``_carriers`` passes over
        self._launch(
            _forward, np.flatnonzero(self.listed), np.flatnonzero(~self.listed), scaled, offset, rows, side, image,
        )

    def columns(self, variants: Any) -> NDArray[np.float64]:
        """The standardized columns X[:, variants], dense [n, len(variants)] and F-ordered."""
        index = np.asarray(variants, dtype=np.int64)
        if index.size and not 0 <= index.min() <= index.max() < self.means.shape[0]:
            raise IndexError(f"variants must lie in [0, {self.means.shape[0]})")
        out = np.empty((index.shape[0], self.samples))
        launch(_standardize, self.codes, index, self.means, self.scales, out)
        return out.T
