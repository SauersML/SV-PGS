"""Numba kernels on the host: their scheduling, the products of dense blocks of sample-side columns (``cross``, ``product``,
``complement``), that of a stored float32 matrix (``promoted_product``), and exponentials and logarithms in single precision."""
from __future__ import annotations

import math
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from functools import cache
from pathlib import Path
from typing import Any

import numba
import numpy as np
import scipy.linalg.cython_blas  # noqa: F401  (the BLAS of Numba's np.dot, loaded before _blas looks for it)
from numpy.typing import NDArray
from threadpoolctl import ThreadpoolController

from sv_pgs.compiled import LAUNCH, compiled, launch

class _Schedules(threading.local):
    def __init__(self):
        self.choices = {}


_schedules = _Schedules()


def _one_worker(start, kernel, workers, arguments):
    numba.set_num_threads(1)
    try:
        return start(kernel, *arguments)
    finally:
        numba.set_num_threads(workers)


def row_kernel(kernel, node_visits: int, *arguments, blas: bool = False):
    """``kernel(*arguments)`` on one worker or on the caller's pool, whichever ran faster for this shape of work: the kernel, the
    worker count, and the octave of ``node_visits`` and of every array extent. A shape's first call warms up and times both, so a
    kernel must overwrite its outputs completely. The results are the same either way. ``blas``: its workers call BLAS."""
    start, workers = _launch_blas if blas else launch, numba.get_num_threads()
    if workers == 1:
        return start(kernel, *arguments)
    shapes = tuple((tuple(int(extent).bit_length() for extent in argument.shape), argument.dtype.str) for argument in arguments if hasattr(argument, "shape"))
    key = (kernel, workers, int(node_visits).bit_length(), shapes)
    single = _schedules.choices.get(key)
    if single is None:
        start(kernel, *arguments)  # compilation and pool initialization are not timed
        started = time.perf_counter()
        _one_worker(start, kernel, workers, arguments)
        single_seconds = time.perf_counter() - started
        started = time.perf_counter()
        result = start(kernel, *arguments)
        parallel_seconds = time.perf_counter() - started
        _schedules.choices[key] = single_seconds < parallel_seconds
        return result
    return _one_worker(start, kernel, workers, arguments) if single else start(kernel, *arguments)


@cache
def _blas() -> ThreadpoolController:
    """The process's BLAS libraries, the one Numba's ``np.dot`` calls (``cython_blas``, imported above) among them."""
    return ThreadpoolController().select(user_api="blas")


def _launch_blas(kernel, *arguments):
    """``launch`` for a kernel whose workers call BLAS, on one thread each."""
    # inside the launch lock: a limit that another thread's outlived would restore one thread for good
    with LAUNCH, nullcontext() if all(library.num_threads == 1 for library in _blas().lib_controllers) else _blas().limit(limits=1):
        return kernel(*arguments)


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


@contextmanager
def one_processor_free() -> Iterator[None]:
    """From four processors up, one fewer than the process may use for all that follows Numba's number of threads: the parallel
    kernels, and the BLAS calls on as many threads. Their threads wait for each other many times a call, so with one on every
    processor all of them wait whenever anything else needs one. On 16 processors a Cholesky factor of LD blocks took 6 s alone,
    with 16 threads as with 15; beside one busy process it took 76 to 126 s with 16 and 7 to 9 s with 15."""
    workers, processors = numba.get_num_threads(), len(os.sched_getaffinity(0))
    numba.set_num_threads(min(workers, processors - 1) if processors >= 4 else workers)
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

_ROWS = 64
"""The fewest rows a task of the BLAS products takes. No cut goes by the number of threads: the library chooses its instructions by a call's shape,
and so a product would end in other digits where a restarted fit, or one beside others, has other threads."""


@compiled(parallel=True, nogil=True)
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


@compiled(parallel=True, nogil=True)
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


@compiled(parallel=True, nogil=True)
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


@compiled(parallel=True, nogil=True)
def _promoted(matrix, values, transposed, rows, span, out):
    """``promoted_product``: each task's rows of the result, a cache-sized block of the matrix at a time."""
    depth, columns = values.shape
    for task in numba.prange(-(-out.shape[0] // rows)):
        first = np.int64(task) * rows
        last = min(out.shape[0], first + rows)
        height = last - first
        total, part, held = np.zeros((height, columns)), np.empty((height, columns)), np.empty(height * span)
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
        out[first:last] = total


@compiled(nogil=True)
def _by_place(place, count):
    """The rows by their places, those of one place in their own order, and where each place's begin."""
    starts = np.zeros(count + 1, dtype=np.int64)
    for row in range(place.shape[0]):
        starts[place[row] + 1] += 1
    for index in range(count):
        starts[index + 1] += starts[index]
    order, free = np.empty(place.shape[0], dtype=np.int64), starts.copy()
    for row in range(place.shape[0]):
        order[free[place[row]]] = row
        free[place[row]] += 1
    return order, starts


@compiled(parallel=True, nogil=True)
def _row_sums(order, starts, weight, values, span, out):
    for task in numba.prange(-(-out.shape[0] // span)):
        first = np.int64(task) * span
        for index in range(first, min(first + span, out.shape[0])):
            out[index] = 0.0
            for row in order[starts[index] : starts[index + 1]]:
                for column in range(values.shape[1]):
                    out[index, column] += weight[row] * values[row, column]


def row_sums(place: NDArray[np.int64], weight: NDArray[np.float64], values: NDArray[np.float64], count: int) -> NDArray[np.float64]:
    """The ``count`` sums [count, K] of weight_j values_j over the rows j of values [n, K] with one ``place``, added in the rows' order.
    Each worker makes whole rows: by strips of columns, every worker would meet the others at every page of the result."""
    if place.shape != weight.shape or values.shape[0] != place.shape[0] or np.any((place < 0) | (place >= count)):
        raise ValueError(f"{values.shape[0]} rows need a weight and a place below {count} each")
    out = np.empty((count, values.shape[1]))
    with workers_for(values.size):
        launch(_row_sums, *_by_place(place, count), weight, np.ascontiguousarray(values), _ROWS, out)
    return out


def cross(left: NDArray[np.float64], right: NDArray[np.float64]) -> NDArray[np.float64]:
    """left' right [K, L] for left [n, K] and right [n, L]."""
    (samples, first), second = left.shape, right.shape[1]
    if right.shape[0] != samples:
        raise ValueError(f"both operands must have {samples} rows")
    if not left.size * right.size:  # BLAS takes no operand without columns
        return np.zeros((first, second))
    with workers_for(samples * first * second):
        # No more tasks than keep their parts together within the size of an operand.
        rows = max(_block_side(), first, second)
        parts, out = np.empty((-(-samples // rows), first, second)), np.empty((first, second))
        _launch_blas(_cross, np.ascontiguousarray(left), np.ascontiguousarray(right), rows, parts, out)
    return out


def add_product(left: NDArray[np.float64], right: NDArray[np.float64], out: NDArray[np.float64], columns: Any) -> None:
    """out[:, columns] += left right for left [n, K], right [K, L] and the L ``columns`` (each once) of out [n, C]."""
    index = np.arange(out.shape[1])[columns]
    if left.shape != (out.shape[0], right.shape[0]) or right.shape[1] != index.shape[0]:
        raise ValueError(f"{left.shape} times {right.shape} does not fit {index.shape[0]} columns of {out.shape[0]} rows")
    if not left.size * right.size:
        return
    with workers_for(left.size * right.shape[1]):
        _launch_blas(_add_product, np.ascontiguousarray(left), np.ascontiguousarray(right), _ROWS, index, out)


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
        rows = _block_side()
        _launch_blas(
            _complement, values, np.ascontiguousarray(root), np.ascontiguousarray(models), np.ascontiguousarray(covariates), np.ascontiguousarray(factors),
            before, after, rows, _block_side(), np.empty((-(-samples // rows), width, columns)), out,
        )
    return out


def promoted_product(matrix: Any, values: NDArray[np.float64], transposed: bool = False) -> NDArray[np.float64]:
    """matrix values in float64 for a stored float32 matrix and ``values`` [., K], or matrix' values where ``transposed``."""
    matrix, values = np.asarray(matrix), np.ascontiguousarray(values, dtype=np.float64)
    depth, height = matrix.shape if transposed else matrix.shape[::-1]
    if values.ndim != 2 or values.shape[0] != depth:
        raise ValueError(f"the operand must be [{depth}, K]")
    out, side = np.empty((height, values.shape[1])), _block_side()
    with workers_for(matrix.size * values.shape[1]):
        _launch_blas(_promoted, matrix, values, transposed, _ROWS, side, out)
    return out


# Exponentials and logarithms of many numbers at once in single precision, right to the last digits. They have no branches, so a processor
# takes as many at a time as it has lanes.
_LOWEST = np.float32(np.ceil(np.log(np.finfo(np.float32).tiny)))
"""Below this an exponential counts as this one's, for beside a law's largest weight, near 1, it is nothing."""

_ROUNDS = np.float32(1.5 * 2.0**23)
"""Added to a small number it leaves the nearest whole one in the lowest bits."""

_PER_LN2, _LN2_HIGH, _LN2_LOW = np.float32(1.0 / np.log(2.0)), np.float32(0.693359375), np.float32(np.log(2.0) - 0.693359375)
"""log 2 in two parts: the first has 9 bits, so its product with an exponent is exact."""

_SERIES = tuple(np.float32(1.0 / factorial) for factorial in (2, 6, 24, 120, 720, 5040))
"""The terms of the exponential series from x^2 to x^7: the next is below the last digit where |x| is at most log 2 / 2."""

WIDEST = np.float32(80.0)
"""e to this power, and its inverse, are numbers of single precision."""

_ROOT_HALF = np.int32(0x3F3504F3)
"""The bits of 1 / sqrt(2), rounded down."""

_LOGARITHM = tuple(np.float32(value) for value in (
    7.0376836292e-2, -1.1514610310e-1, 1.1676998740e-1, -1.2420140846e-1, 1.4249322787e-1, -1.6668057665e-1, 2.0000714765e-1, -2.4999993993e-1, 3.3333331174e-1,
))
"""P in log(1 + x) = x - x^2 / 2 + x^3 P(x) from 1 / sqrt(2) to sqrt(2)."""


@compiled(nogil=True, fastmath={"contract"})
def _exponentials(values, powers):
    """values = e^values for values of at most 0, in single precision, as ``piece_sweeps._exponentials`` in double."""
    second, third, fourth, fifth, sixth, seventh = _SERIES
    one, bias = np.float32(1.0), np.int32(127)
    bits = powers.view(np.int32)
    for i in range(values.shape[0]):
        value = _LOWEST if values[i] < _LOWEST else values[i]
        powers[i] = value * _PER_LN2 + _ROUNDS
        whole = powers[i] - _ROUNDS
        x = (value - whole * _LN2_HIGH) - whole * _LN2_LOW
        values[i] = one + x * (one + x * (second + x * (third + x * (fourth + x * (fifth + x * (sixth + x * seventh))))))
    for i in range(values.shape[0]):
        bits[i] = np.int32((bits[i] + bias) << 23)
    for i in range(values.shape[0]):
        values[i] *= powers[i]


@compiled(nogil=True, error_model="numpy", fastmath={"contract"})
def _growths(values, powers):
    """values = e^values - 1 for values of at most ``WIDEST``, also where that is far below 1."""
    second, third, fourth, fifth, sixth, seventh = _SERIES
    one, bias, bits = np.float32(1.0), np.int32(127), powers.view(np.int32)
    for i in range(values.shape[0]):
        value = -WIDEST if values[i] < -WIDEST else values[i]
        powers[i] = value * _PER_LN2 + _ROUNDS
        whole = powers[i] - _ROUNDS
        x = (value - whole * _LN2_HIGH) - whole * _LN2_LOW
        values[i] = x * (one + x * (second + x * (third + x * (fourth + x * (fifth + x * (sixth + x * seventh))))))
    for i in range(values.shape[0]):
        bits[i] = np.int32((bits[i] + bias) << 23)
    for i in range(values.shape[0]):
        values[i] = values[i] * powers[i] + (powers[i] - one)


@compiled(nogil=True, error_model="numpy", fastmath={"contract"})
def _logarithms(values, powers, exponents):
    """values = log(1 + values) for values of at least -1/2, also where that is far below 1."""
    a, b, c, d, e, f, g, h, k = _LOGARITHM
    one, half, bits = np.float32(1.0), np.float32(0.5), powers.view(np.int32)
    for i in range(values.shape[0]):
        powers[i] = one + values[i]
        values[i] = (values[i] - (powers[i] - one)) / powers[i]  # what the sum has rounded away
    for i in range(values.shape[0]):
        exponents[i] = np.int32((bits[i] - _ROOT_HALF) >> 23)
    for i in range(values.shape[0]):
        bits[i] = np.int32(bits[i] - np.int32(exponents[i] << 23))
    for i in range(values.shape[0]):
        x, whole = (powers[i] - one) + values[i] * powers[i], np.float32(exponents[i])
        series = (((((((a * x + b) * x + c) * x + d) * x + e) * x + f) * x + g) * x + h) * x + k
        values[i] = (x + (x * x * (x * series) - half * x * x)) + whole * _LN2_LOW + whole * _LN2_HIGH
