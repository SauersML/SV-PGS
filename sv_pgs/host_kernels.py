"""Numba kernels on the host: their scheduling, the products of int8 genotype codes (``HostCodes``), those of dense blocks of
sample-side columns (``cross``, ``product``, ``add_product``, ``complement``), and products and solves with stored float32
matrices (``promoted_product``, ``solve_lower``)."""
from __future__ import annotations

import math
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from functools import cache, cached_property
from pathlib import Path
from typing import Any

import numba
import numpy as np
import scipy.linalg.cython_blas  # noqa: F401  (the BLAS of Numba's np.dot, loaded before _blas looks for it)
from numpy.typing import NDArray
from scipy.linalg.blas import dtrsm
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
    return ThreadpoolController().select(user_api="blas")


def _launch_blas(kernel, *arguments):
    """``launch`` for a kernel whose workers call BLAS, on one thread each."""
    # inside the launch lock: a limit that another thread's outlived would restore one thread for good
    with _LAUNCH, nullcontext() if all(library.num_threads == 1 for library in _blas().lib_controllers) else _blas().limit(limits=1):
        kernel(*arguments)


@contextmanager
def every_blas_thread() -> Iterator[None]:
    """BLAS on as many threads as the kernels have, for factorizations of seconds: its threads stay awake for a moment after a
    call, which would slow the kernels after a short one. No kernel can be launched inside."""
    with _LAUNCH, _blas().limit(limits=numba.get_num_threads()):
        yield


@contextmanager
def workers_for(products: int) -> Iterator[None]:
    """One worker for a kernel with no more multiplications than a core's second-level cache has bytes: that takes about as long
    as starting the others, and a launch lasts until the last of them has come."""
    workers = numba.get_num_threads()
    if workers == 1 or products > np.dtype(np.float64).itemsize * _block_side() ** 2:
        yield
        return
    numba.set_num_threads(1)
    try:
        yield
    finally:
        numba.set_num_threads(workers)


@cache
def _block_side() -> int:
    """The side of a square float64 block that fills a core's second-level cache (256 KiB where the system lists none), in
    whole cache lines. It sets the products' speed, not what they compute."""
    size = 1 << 18
    for index in Path("/sys/devices/system/cpu/cpu0/cache").glob("index*"):
        if (index / "level").read_text().strip() == "2":
            size = int((index / "size").read_text().strip().removesuffix("K")) * 1024
    return math.isqrt(size // _LINE) // _LINE * _LINE


_LINE = 8
"""The bytes of a word, and the float64 values of a cache line."""

_FEW = 4
"""The columns whose sums ``_dot4`` holds in registers while it passes over a variant's codes once, and the variants ``_add4`` adds
in one pass over the samples. A product with no more columns than that is made straight from the int8 codes."""


def _task_rows(count: int, most: int) -> int:
    """Rows a task takes, at most ``most``: Numba gives every worker as many tasks, so each takes the same part of a
    worker's even share."""
    share = max(1, -(-count // numba.get_num_threads()))
    return -(-share // -(-share // most))


@numba.njit(parallel=True, nogil=True, cache=True)
def _count_carriers(codes, flipped, samples, out):
    for variant in numba.prange(out.shape[0]):
        row, zero, count = codes[variant, :samples], 127 if flipped[variant] else -127, 0
        for i in range(samples):
            count += row[i] != zero
        out[variant] = count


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


@numba.njit(nogil=True, cache=True, fastmath={"reassoc", "contract"})
def _scatter(value, index, count, start, coefficients, out):
    """out[index[t] - start] += value[t] coefficients over t < count."""
    for t in range(count):
        minor, target = value[t], out[index[t] - start]
        for k in range(coefficients.shape[0]):
            target[k] += minor * coefficients[k]


@numba.njit(nogil=True, cache=True)
def _convert(codes, sign, shift, squared, out):
    """out[i] = sign codes[i] + shift, or its square."""
    for i in range(out.shape[0]):
        value = sign * np.float64(codes[i]) + shift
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
                    _convert(codes[variant, start:stop], -1.0 if flipped[variant] else 1.0, shift, squared, block[at])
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
                _convert(codes[variant, start:stop], -1.0 if flipped[variant] else 1.0, 127.0, False, block[r])
                operand[r] = scaled[variant]
            np.dot(block.T, operand[:count], part)
            total += part
        value, index = np.empty(height + 1), np.empty(height + 1, np.int64)
        for variant in listed:
            count = _carriers(codes, words, flipped[variant], variant, start, stop, value, index)
            _scatter(value, index, count, start, scaled[variant], total)
        for i in range(height):
            for k in range(columns):
                image[start + i, k] += total[i, k] - offset[k]


@numba.njit(nogil=True, cache=True, fastmath={"reassoc", "contract"})
def _dot2(codes, sign, a, b):
    """u'a and u'b for u = 127 + sign codes."""
    s = t = 0.0
    for i in range(codes.shape[0]):
        u = 127.0 + sign * np.float64(codes[i])
        s += u * a[i]
        t += u * b[i]
    return s, t


@numba.njit(nogil=True, cache=True, fastmath={"reassoc", "contract"})
def _dot4(codes, sign, a, b, c, d):
    s = t = v = w = 0.0
    for i in range(codes.shape[0]):
        u = 127.0 + sign * np.float64(codes[i])
        s += u * a[i]
        t += u * b[i]
        v += u * c[i]
        w += u * d[i]
    return s, t, v, w


@numba.njit(parallel=True, nogil=True, cache=True)
def _back_few(codes, flipped, minor, scale, left, sums, rows, span, out):
    """out = X'left' for the first columns of ``left`` [2 or 4, samples], a contiguous row a column."""
    variants, (width, samples) = out.shape[0], left.shape
    for task in numba.prange(-(-variants // rows)):
        first = np.int64(task) * rows
        last = min(variants, first + rows)
        total = np.zeros((last - first, width))
        for start in range(0, samples, span):
            stop = min(samples, start + span)
            for variant in range(first, last):
                row, sign, part = codes[variant, start:stop], -1.0 if flipped[variant] else 1.0, total[variant - first]
                if width == 2:
                    s, t = _dot2(row, sign, left[0, start:stop], left[1, start:stop])
                    part[0] += s
                    part[1] += t
                else:
                    s, t, v, w = _dot4(row, sign, left[0, start:stop], left[1, start:stop], left[2, start:stop], left[3, start:stop])
                    part[0] += s
                    part[1] += t
                    part[2] += v
                    part[3] += w
        for variant in range(first, last):
            for k in range(out.shape[1]):
                out[variant, k] = (total[variant - first, k] - minor[variant] * sums[k]) / scale[variant]


@numba.njit(nogil=True, cache=True, fastmath={"reassoc", "contract"})
def _add4(out, p, q, r, s, a, b, c, d, shift):
    """out += a p + b q + c r + d s + shift."""
    for i in range(out.shape[0]):
        out[i] += a * np.float64(p[i]) + b * np.float64(q[i]) + c * np.float64(r[i]) + d * np.float64(s[i]) + shift


@numba.njit(parallel=True, nogil=True, cache=True)
def _forward_few(codes, signed, shift, offset, rows, image):
    """image += U'scaled - offset for ``signed`` [K, variants, padded to fours] = +-scaled' and ``shift`` = 127 (each four's scaled' summed)."""
    (samples, columns), final = image.shape, codes.shape[0] - 1
    for task in numba.prange(-(-samples // rows)):
        start = np.int64(task) * rows
        stop = min(samples, start + rows)
        total = np.zeros((columns, stop - start))
        for four in range(shift.shape[1]):
            v = _FEW * four
            p, q, r, s = codes[v, start:stop], codes[min(v + 1, final), start:stop], codes[min(v + 2, final), start:stop], codes[min(v + 3, final), start:stop]
            for k in range(columns):
                _add4(total[k], p, q, r, s, signed[k, v], signed[k, v + 1], signed[k, v + 2], signed[k, v + 3], shift[k, four])
        for i in range(stop - start):
            for k in range(columns):
                image[start + i, k] += total[k, i] - offset[k]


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
    [0, 254]. Then x = (u - m) / d with m = 127 - |mean| and d = +-scale. The centring subtracts m, which is small for a
    rare variant, so little cancels. The sums are fp64 and exact but for their rounding.

    A product with at most ``_FEW`` columns reads every code once and multiplies it as it is (X right adds the 127 of
    ``_FEW`` variants to their sum in one term, so there a rare variant's 127 does cancel). With more columns, a
    variant that few samples carry (``_listed``) enters by the list of its carriers, and the other codes are converted to
    float64 a cache-sized block at a time and multiplied by BLAS, one thread a worker.

    The transients of a product are a few such blocks a worker.
    """

    def __init__(self, codes: NDArray[np.int8], samples: int, means: NDArray[np.float64], scales: NDArray[np.float64]) -> None:
        self.codes, self.samples = np.ascontiguousarray(codes), int(samples)
        self.means, self.scales = means, scales
        self.flipped = means > 0.0
        self.minor, self.signed_scales = 127.0 - np.abs(means), np.where(self.flipped, -scales, scales)
        self.words = self.codes[:, : self.codes.shape[1] // _LINE * _LINE].view(np.uint64)

    @cached_property
    def carriers(self) -> NDArray[np.int64]:
        """Each variant's samples other than the commoner homozygotes."""
        carriers = np.empty(self.means.shape[0], dtype=np.int64)
        with workers_for(self.codes.size):
            launch(_count_carriers, self.codes, self.flipped, self.samples, carriers)
        return carriers

    def _listed(self, columns: int) -> NDArray[np.bool_]:
        """The variants whose list costs less than their part of a block in a product with ``columns`` columns. A block multiplies
        every code by every column. A list does so for the carriers alone, at about twice the time a product, and finding a
        carrier takes about as long as multiplying it by 90 columns."""
        return 2 * self.carriers * (columns + 90) <= columns * self.samples

    @staticmethod
    def _operand(values: Any, rows: int) -> NDArray[np.float64]:
        """``values`` as float64 [rows, K]; the kernels do not check their bounds."""
        operand = np.asarray(values, dtype=np.float64)
        if operand.ndim != 2 or operand.shape[0] != rows:
            raise ValueError(f"the operand must be [{rows}, K]")
        return operand

    def back(self, left: Any) -> NDArray[np.float64]:
        """X' left [p, K] for left [n, K]."""
        operand = self._operand(left, self.samples)
        columns = operand.shape[1]
        if columns > _FEW:
            return self._back_product(operand, self._listed(columns), False)
        rows = np.zeros((2 if columns <= 2 else _FEW, self.samples))
        rows[:columns] = operand.T
        out = np.empty((self.means.shape[0], columns))
        with workers_for(self.codes.size * columns):
            launch(
                _back_few, self.codes, self.flipped, self.minor, self.signed_scales, rows, rows.sum(axis=1), _task_rows(out.shape[0], _block_side()), self._few_samples(), out,
            )
        return out

    @staticmethod
    def _few_samples() -> int:
        """The samples a pass with few columns takes at a time: their float64 rows fill half a core's cache."""
        return _block_side() ** 2 // (2 * _FEW)

    def back_squared(self, weights: Any) -> NDArray[np.float64]:
        """(X * X)' weights [p, K] for weights [n, K]."""
        return self._back_product(self._operand(weights, self.samples), np.zeros_like(self.flipped), True)

    def _back_product(self, operand: NDArray[np.float64], listed: NDArray[np.bool_], squared: bool) -> NDArray[np.float64]:
        operand, out = np.ascontiguousarray(operand), np.empty((self.means.shape[0], operand.shape[1]))
        side = _block_side()
        with workers_for(self.codes.size * operand.shape[1]):
            _launch_blas(
                _back, self.codes, self.words, self.flipped, self.minor, self.signed_scales, listed, operand, operand.sum(axis=0), squared, _task_rows(out.shape[0], side), side, out,
            )
        return out

    def accumulate(self, right: Any, image: NDArray[np.float64]) -> None:
        """image [n, K] += X right for right [p, K]."""
        operand = self._operand(right, self.means.shape[0])
        variants, columns = operand.shape
        if image.shape != (self.samples, columns):
            raise ValueError(f"image must be [{self.samples}, {columns}]")
        # The offsets are no BLAS products: its threads would spin beside the kernel's.
        if columns <= _FEW:
            signed = np.zeros((columns, -(-variants // _FEW) * _FEW))
            held = signed[:, :variants]
            np.divide(operand.T, self.signed_scales, out=held)
            offset = (self.minor * held).sum(axis=1)
            shift = 127.0 * signed.reshape(columns, signed.shape[1] // _FEW, _FEW).sum(axis=2)
            held[:, self.flipped] *= -1.0
            with workers_for(self.codes.size * columns):
                launch(_forward_few, self.codes, signed, shift, offset, _task_rows(self.samples, self._few_samples()), image)
            return
        scaled = np.ascontiguousarray(operand / self.signed_scales[:, None])
        offset, listed, side = (self.minor[:, None] * scaled).sum(axis=0), self._listed(columns), _block_side()
        with workers_for(self.codes.size * columns):
            rows = -(-_task_rows(self.samples, side) // _LINE) * _LINE  # whole words of codes, which ``_carriers`` passes over
            _launch_blas(
                _forward, self.codes, self.words, self.flipped, np.flatnonzero(listed), np.flatnonzero(~listed), scaled, offset, rows, side, image,
            )

    def columns(self, variants: Any) -> NDArray[np.float64]:
        """The standardized columns X[:, variants], dense [n, len(variants)] and F-ordered."""
        index = np.asarray(variants, dtype=np.int64)
        if index.size and not 0 <= index.min() <= index.max() < self.means.shape[0]:
            raise IndexError(f"variants must lie in [0, {self.means.shape[0]})")
        out = np.empty((index.shape[0], self.samples))
        with workers_for(out.size):
            launch(_standardize, self.codes, index, self.means, self.scales, out)
        return out.T


@numba.njit(parallel=True, nogil=True, cache=True)
def _cross(left, right, rows, parts, out):
    """out = left'right: each task's rows into its part, then the parts in the tasks' order."""
    for task in numba.prange(parts.shape[0]):
        start = np.int64(task) * rows
        stop = min(left.shape[0], start + rows)
        np.dot(left[start:stop].T, right[start:stop], parts[task])
    for i in numba.prange(out.shape[0]):
        out[i] = 0.0
        for task in range(parts.shape[0]):
            out[i] += parts[task, i]


@numba.njit(parallel=True, nogil=True, cache=True)
def _add_product(left, right, rows, index, out):
    """out[:, index] += left right."""
    for task in numba.prange(-(-left.shape[0] // rows)):
        start = np.int64(task) * rows
        stop = min(left.shape[0], start + rows)
        part = np.empty((stop - start, right.shape[1]))
        np.dot(left[start:stop], right, part)
        for i in range(stop - start):
            for k in range(index.shape[0]):
                out[start + i, index[k]] += part[i, k]


@numba.njit(parallel=True, nogil=True, cache=True)
def _complement(values, root, models, covariates, factors, before, after, rows, span, parts, out):
    """``complement``: each task's rows into its part of A'w, the parts added in the tasks' order, then w less A F F' of the sum."""
    (samples, columns), width = values.shape, covariates.shape[1]
    for task in numba.prange(parts.shape[0]):
        start = np.int64(task) * rows
        stop = min(samples, start + rows)
        held, part = np.empty(span * columns), np.empty((width, columns))
        parts[task] = 0.0
        for first in range(start, stop, span):
            last = min(stop, first + span)
            block = held[: (last - first) * columns].reshape((last - first, columns))
            for i in range(last - first):
                for k in range(columns):
                    weight = root[first + i, models[k]]
                    block[i, k] = weight * values[first + i, k] * (weight if before else 1.0)
            np.dot(covariates[first:last].T, block, part)
            parts[task] += part
    image, thin = np.zeros((width, columns)), np.zeros((width, columns))
    for task in range(parts.shape[0]):
        image += parts[task]
    for k in range(columns):
        factor = factors[models[k]]
        for direction in range(width):
            along = 0.0
            for c in range(width):
                along += factor[c, direction] * image[c, k]
            for c in range(width):
                thin[c, k] += factor[c, direction] * along
    for task in numba.prange(parts.shape[0]):
        start = np.int64(task) * rows
        stop = min(samples, start + rows)
        held = np.empty(span * columns)
        for first in range(start, stop, span):
            last = min(stop, first + span)
            block = held[: (last - first) * columns].reshape((last - first, columns))
            np.dot(covariates[first:last], thin, block)
            for i in range(last - first):
                for k in range(columns):
                    weight = root[first + i, models[k]]
                    projected = values[first + i, k] * (weight if before else 1.0) - weight * block[i, k]
                    out[first + i, k] = weight * projected if after else projected


@numba.njit(parallel=True, nogil=True, cache=True)
def _promoted(matrix, values, sizes, transposed, rows, span, out, magnitude):
    """``promoted_product``: each task's rows of the result, a cache-sized block of the matrix at a time; ``magnitude`` without rows is not formed."""
    depth, columns = values.shape
    for task in numba.prange(-(-out.shape[0] // rows)):
        first = np.int64(task) * rows
        last = min(out.shape[0], first + rows)
        height = last - first
        total, part, held = np.zeros((height, columns)), np.empty((height, columns)), np.empty(height * span)
        absolute = np.zeros((height if magnitude.shape[0] else 0, columns))
        for start in range(0, depth, span):
            stop = min(depth, start + span)
            if transposed:
                across = held[: (stop - start) * height].reshape((stop - start, height))
                for i in range(stop - start):
                    for j in range(height):
                        across[i, j] = matrix[start + i, first + j]
                np.dot(across.T, values[start:stop], part)
            else:
                along = held[: height * (stop - start)].reshape((height, stop - start))
                for i in range(height):
                    for j in range(stop - start):
                        along[i, j] = matrix[first + i, start + j]
                np.dot(along, values[start:stop], part)
            total += part
            if absolute.shape[0]:
                for t in range(height * (stop - start)):
                    held[t] = abs(held[t])
                if transposed:
                    np.dot(across.T, sizes[start:stop], part)
                else:
                    np.dot(along, sizes[start:stop], part)
                absolute += part
        out[first:last] = total
        if absolute.shape[0]:
            magnitude[first:last] = absolute


def cross(left: NDArray[np.float64], right: NDArray[np.float64]) -> NDArray[np.float64]:
    """left' right [K, L] for left [n, K] and right [n, L]."""
    (samples, first), second = left.shape, right.shape[1]
    if right.shape[0] != samples:
        raise ValueError(f"both operands must have {samples} rows")
    with workers_for(samples * first * second):
        # A worker's even share, and no more tasks than keep their parts together within the size of an operand.
        rows = max(-(-samples // numba.get_num_threads()), first, second, 1)
        parts, out = np.empty((-(-samples // rows), first, second)), np.empty((first, second))
        _launch_blas(_cross, np.ascontiguousarray(left), np.ascontiguousarray(right), rows, parts, out)
    return out


def add_product(left: NDArray[np.float64], right: NDArray[np.float64], out: NDArray[np.float64], columns: Any) -> None:
    """out[:, columns] += left right for left [n, K], right [K, L] and the L ``columns`` (each once) of out [n, C]."""
    index = np.arange(out.shape[1])[columns]
    if left.shape != (out.shape[0], right.shape[0]) or right.shape[1] != index.shape[0]:
        raise ValueError(f"{left.shape} times {right.shape} does not fit {index.shape[0]} columns of {out.shape[0]} rows")
    with workers_for(left.size * right.shape[1]):
        _launch_blas(_add_product, np.ascontiguousarray(left), np.ascontiguousarray(right), _task_rows(out.shape[0], _block_side()), index, out)


def product(left: NDArray[np.float64], right: NDArray[np.float64]) -> NDArray[np.float64]:
    """left right [n, L] for left [n, K] and right [K, L]."""
    out = np.zeros((left.shape[0], right.shape[1]))
    add_product(left, right, out, slice(None))
    return out


def complement(
    values: NDArray[np.float64], root: NDArray[np.float64], models: NDArray[np.int64], covariates: NDArray[np.float64], factors: NDArray[np.float64],
    before: bool, after: bool,
) -> NDArray[np.float64]:
    """[W^1/2] (I - A F F' A') [W^1/2] v for each column v of ``values`` [n, K], the outer factors where ``before`` and ``after``
    ask for them: A = W^1/2 C with ``covariates`` C [n, k], and W^1/2 a column of ``root`` [n, M] and F one of ``factors`` [M, k, k], those
    of the column's model in ``models`` [K]. The result lies in memory as ``values`` do."""
    values, models = np.asarray(values, dtype=np.float64), np.asarray(models, dtype=np.int64)
    if not values.flags.f_contiguous:
        values = np.ascontiguousarray(values)
    (samples, columns), width = values.shape, covariates.shape[1]
    if not root.shape[0] == covariates.shape[0] == samples or models.shape != (columns,) or np.any((models < 0) | (models >= root.shape[1])):
        raise ValueError(f"{columns} columns of {samples} rows need {samples} rows of weights and covariates and a model each")
    out = np.empty_like(values)
    with workers_for(2 * values.size * (width + 1)):
        rows = max(-(-samples // numba.get_num_threads()), 1)
        _launch_blas(
            _complement, values, np.ascontiguousarray(root), np.ascontiguousarray(models), np.ascontiguousarray(covariates), np.ascontiguousarray(factors),
            before, after, rows, _block_side(), np.empty((-(-samples // rows), width, columns)), out,
        )
    return out


def promoted_product(matrix: Any, values: NDArray[np.float64], transposed: bool = False, absolute: bool = False) -> Any:
    """matrix values in float64 for a stored float32 matrix and ``values`` [., K], or matrix' values where ``transposed``; with ``absolute``
    also |matrix| |values|."""
    matrix, values = np.asarray(matrix), np.ascontiguousarray(values, dtype=np.float64)
    depth, height = matrix.shape if transposed else matrix.shape[::-1]
    if values.ndim != 2 or values.shape[0] != depth:
        raise ValueError(f"the operand must be [{depth}, K]")
    out, side = np.empty((height, values.shape[1])), _block_side()
    magnitude = np.empty((height if absolute else 0, values.shape[1]))
    with workers_for(matrix.size * values.shape[1]):
        _launch_blas(_promoted, matrix, values, np.abs(values), transposed, _task_rows(height, side), side, out, magnitude)
    return (out, magnitude) if absolute else out


@numba.njit(parallel=True, nogil=True, cache=True)
def _scaled(matrix, rows, columns, out):
    for i in numba.prange(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = matrix[i, j] * rows[i] * columns[j]


def scaled(matrix: Any, rows: NDArray[np.float32], columns: NDArray[np.float32]) -> NDArray[np.float32]:
    """diag(rows) matrix diag(columns) in float32, C-ordered."""
    if matrix.shape != (rows.shape[0], columns.shape[0]):
        raise ValueError(f"a {matrix.shape} matrix needs a factor for each row and column")
    out = np.empty(matrix.shape, dtype=np.float32)
    with workers_for(out.size):
        launch(_scaled, matrix, rows, columns, out)
    return out


def solve_lower(lower: NDArray[np.float32], values: NDArray[np.float64], transposed: bool = False) -> None:
    """values = L^-1 values in place (L'^-1 values where ``transposed``) for values [n, K], in float64 with the stored float32 L (its
    lower triangle): a cache-sized corner at a time, and what lies beside it by the kernel of ``promoted_product``."""
    size, side, upper = lower.shape[0], _block_side(), lower.T
    for first in range(0, size, side)[:: -1 if transposed else 1]:
        last = min(first + side, size)
        beside = upper[first:last, last:]
        if transposed and last < size:
            values[first:last] -= promoted_product(beside, values[last:])
        values[first:last] = dtrsm(1.0, lower[first:last, first:last].astype(np.float64), values[first:last], lower=1, trans_a=int(transposed))
        if not transposed and last < size:
            values[last:] -= promoted_product(beside, values[first:last], transposed=True)
