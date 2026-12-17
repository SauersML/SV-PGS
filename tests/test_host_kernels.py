"""Host kernels: scheduling preserves results and the caller's mask; code products equal exact integer arithmetic."""
import os
import threading
from contextlib import suppress
from fractions import Fraction
from types import SimpleNamespace

import numba
import numpy as np
import pytest
from scipy.linalg import lapack

from sv_pgs import host_kernels
from sv_pgs.host_kernels import HostCodes, _count_carriers, launch, row_kernel
from sv_pgs.scale_mixture_ep import _LOST_BELOW, _moving_line_rows, _objective_rows


def test_kernel_schedule_is_measured_cached_and_restores_worker_mask(monkeypatch):
    workers = numba.get_num_threads()
    if workers == 1:
        pytest.skip("needs more than one configured Numba worker")
    ticks = iter([0., 1., 2., 5.])
    monkeypatch.setattr(host_kernels.time, "perf_counter", lambda: next(ticks))
    calls = []

    def kernel():
        calls.append(numba.get_num_threads())
        return False

    assert row_kernel(kernel, 1) is False
    assert calls == [workers, 1, workers]
    assert numba.get_num_threads() == workers
    assert row_kernel(kernel, 1) is False
    assert calls[-1] == 1
    assert numba.get_num_threads() == workers

    def fail():
        if numba.get_num_threads() == 1:
            raise ValueError("test failure")

    monkeypatch.setattr(host_kernels.time, "perf_counter", lambda: 0.)
    with pytest.raises(ValueError, match="test failure"):
        row_kernel(fail, 1)
    assert numba.get_num_threads() == workers


@pytest.mark.parametrize("processors, asked, threads", [(16, 16, 15), (4, 4, 3), (3, 3, 3), (1, 1, 1), (16, 2, 2)])
def test_a_fit_leaves_one_processor_free_from_four_up(monkeypatch, processors, asked, threads):
    """Never more threads than were asked for, and the caller's number again afterwards, whatever happens inside."""
    given = []
    monkeypatch.setattr(host_kernels.os, "sched_getaffinity", lambda _process: set(range(processors)), raising=False)
    monkeypatch.setattr(host_kernels.numba, "get_num_threads", lambda: asked)
    monkeypatch.setattr(host_kernels.numba, "set_num_threads", given.append)
    with pytest.raises(ValueError, match="test failure"), host_kernels.one_processor_free():
        assert given == [threads]
        raise ValueError("test failure")
    assert given == [threads, asked]


def _places() -> dict[int, set[int]]:
    """The processors each thread of this process may use."""
    return {int(thread): os.sched_getaffinity(int(thread)) for thread in os.listdir("/proc/self/task")}


@pytest.mark.parametrize("spare", [0, 1, 2])
def test_blas_threads_have_a_processor_each_during_a_factor_and_none_afterwards(monkeypatch, spare):
    """Where they leave at most one free; the factor is the same to the last bit as from threads that move."""
    processors = os.sched_getaffinity(0)
    if (workers := len(processors) - spare) < 2:
        pytest.skip("two threads need two processors")
    monkeypatch.setattr(host_kernels.numba, "get_num_threads", lambda: workers)
    square = np.random.default_rng(3).standard_normal((700, 700), dtype=np.float32)
    matrix = np.asfortranarray(square @ square.T + 700.0 * np.eye(700, dtype=np.float32))
    with host_kernels._blas().limit(limits=workers, user_api="blas"):
        free, _failed = lapack.spotrf(matrix, lower=1)
        before = _places()
    with pytest.raises(ValueError, match="test failure"), host_kernels.blas_on_every_worker():
        during = _places()
        held, _failed = lapack.spotrf(matrix, lower=1)
        raise ValueError("test failure")
    assert _places() == before
    np.testing.assert_array_equal(held, free)
    if spare == 2:
        assert during == before
        return
    libraries = [library for library in host_kernels._blas().lib_controllers if hasattr(library.dynlib, "openblas_setaffinity")]
    assert libraries, "the locked NumPy and SciPy bring an OpenBLAS that can place its threads"
    alone = {thread: places for thread, places in during.items() if len(places) == 1}
    assert len(alone) == 1 + len(libraries) * (workers - 1)
    assert len(set.union(*alone.values())) == workers and set.union(*alone.values()) <= processors


@pytest.mark.parametrize("rows", [16, 600])
def test_worker_scheduling_preserves_likelihood_rows_bitwise(rows):
    rng = np.random.default_rng(817)
    grid = np.linspace(-9., 4., 33)
    steps = np.linspace(-1., 1., 15)
    density = rng.normal(size=(steps.size, grid.size))
    density -= np.logaddexp.reduce(density, axis=1)[:, None]
    scales, slopes, shift = rng.normal(size=(3, rows))
    precision = np.exp(rng.normal(size=rows))
    # Exercise the log-space fallback as well as ordinary finite scales.
    scales[:2], slopes[:2] = [700., -760.], 0.
    args = (density, scales, slopes, steps, grid, precision, shift, _LOST_BELOW)
    expected, actual = np.empty((rows, steps.size)), np.empty((rows, steps.size))
    bad = _moving_line_rows(*args, expected)
    assert row_kernel(_moving_line_rows, rows * steps.size * grid.size, *args, actual) == bad
    np.testing.assert_array_equal(actual, expected)

    def outputs():
        return (np.empty((rows, grid.size + 1)), np.empty((rows, grid.size + 1)), np.empty(rows), np.empty(rows))

    expected_outputs, actual_outputs = outputs(), outputs()
    args = (density[0], np.exp(density[0]), grid, scales, precision, shift)
    bad = _objective_rows(*args, *expected_outputs)
    assert row_kernel(_objective_rows, rows * grid.size, *args, *actual_outputs) == bad
    for actual, expected in zip(actual_outputs, expected_outputs):
        np.testing.assert_array_equal(actual, expected)


def test_parallel_launches_from_several_threads_take_turns():
    """Several threads multiply code blocks at once. Under Numba's workqueue threading layer (macOS, or a Linux host
    without libgomp such as the Batch VM image) two overlapping launches abort the process."""
    rng = np.random.default_rng(0)
    block, left = _block(rng, 64, 500), rng.standard_normal((500, 3))
    expected = block.back(left)
    failures = []

    def multiply():
        for _ in range(50):
            if not np.array_equal(block.back(left), expected):
                failures.append("products differ")

    threads = [threading.Thread(target=multiply) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert failures == []


_POINT = 400
"""Binary places of the exact references' fixed point: every fp64 value the tests use is a whole number of 2^-400."""


def _exact(values):
    return np.array([int(Fraction(float(value)) * 2**_POINT) for value in values.ravel()], dtype=object).reshape(values.shape)


def _nearest(values, places):
    """The fp64 nearest to values / 2^places."""
    return np.array([float(Fraction(int(value), 2**places)) for value in values.ravel()]).reshape(values.shape)


def _block(rng, variants, samples):
    """Rare and common variants of both orientations, and rows at the ends of int8: every code, constant rows of either
    homozygote, one carrier among them, and codes alternating between the two ends. They lie scattered among other rows, in a
    wider array whose rows start at no whole word."""
    frequency = np.exp(rng.uniform(np.log(0.002), np.log(0.998), size=(variants, 1)))
    alleles = (rng.random((variants, samples)) < frequency).astype(np.int16) + (rng.random((variants, samples)) < frequency)
    codes = (127 * alleles - 127).astype(np.int8)
    ends = [rng.integers(-127, 128, samples), np.full(samples, 127), np.full(samples, -127), np.where(np.arange(samples) == samples // 2, -127, 127), np.where(np.arange(samples) % 2, 127, -127)]
    for row, values in zip(range(variants), ends):
        codes[row] = values
    scales, place = codes.std(axis=1), rng.permutation(variants + 3)[:variants]
    held = rng.integers(-127, 128, (variants + 3, samples + 5), dtype=np.int8)
    held[place, :samples] = codes
    return HostCodes(held, samples, codes.mean(axis=1), np.where(scales > 0, scales, 1.0), place)


def _operand(rng, rows, columns):
    return rng.standard_normal((rows, columns)) * 2.0 ** rng.integers(-60, 61, columns)


@pytest.mark.parametrize("side", [8, None])
@pytest.mark.parametrize("columns", [0, 1, 2, 3, 4, 5, 8, 9, 40])
@pytest.mark.parametrize("shape", [(1, 1), (3, 31), (5, 32), (37, 1001)])
def test_code_products_equal_exact_integer_arithmetic(monkeypatch, shape, columns, side):
    _assert_products_are_exact(monkeypatch, shape, columns, side)


@pytest.mark.parametrize("side", [256, 512])
def test_code_products_are_exact_one_row_past_a_block(monkeypatch, side):
    # The sides of 512 KiB and 2 MiB second-level caches, whichever this machine has.
    _assert_products_are_exact(monkeypatch, (side + 1, 2 * side + 1), 5, side)


def _assert_products_are_exact(monkeypatch, shape, columns, side):
    if side is not None:
        monkeypatch.setattr(host_kernels, "_block_side", lambda: side)
    rng = np.random.default_rng([columns, *shape])
    variants, samples = shape
    block = _block(rng, variants, samples)
    held = block.codes[block.place, :samples]
    codes, means, scales = held.astype(object), _exact(block.means), block.scales
    unit = np.finfo(np.float64).eps / 2
    # u and |mean| are at most 254 and 127 a sample; each sum rounds once a term, and a few operations surround it
    size = (np.abs(held.astype(np.float64)) + 127.0 + np.abs(block.means)[:, None]) / scales[:, None]

    left = _operand(rng, samples, columns)
    fixed = _exact(left)
    exact = _nearest(((codes @ fixed) << _POINT) - means[:, None] * fixed.sum(axis=0), 2 * _POINT) / scales[:, None]
    assert np.all(np.abs(block.back(left) - exact) <= (samples + 8) * unit * (size @ np.abs(left)))

    weights = rng.uniform(0.0, 1.0, (samples, columns)) * 2.0 ** rng.integers(-60, 61, columns)
    fixed = _exact(weights)
    deviations = (codes << _POINT) - means[:, None]
    exact = _nearest((deviations * deviations) @ fixed, 3 * _POINT) / np.square(scales)[:, None]
    # a deviation's own rounding is relative to the codes, not to it, so the bound carries the codes' size
    assert np.all(np.abs(block.back_squared(weights) - exact) <= (samples + 8) * unit * (np.square(size) @ weights))

    weights = rng.uniform(0.0, 1.0, variants) * 2.0 ** rng.integers(-60, 61)
    ratio = np.array([int(Fraction(float(value)) / Fraction(float(scale)) ** 2 * 2**_POINT) for value, scale in zip(weights, scales)], dtype=object)
    exact = _nearest((deviations * deviations).T @ ratio, 3 * _POINT)
    assert np.all(np.abs(block.row_squares(weights) - exact) <= (variants + 8) * unit * (np.square(size).T @ weights))

    right = _operand(rng, variants, columns)
    ratio = np.array([[int(Fraction(float(value)) / Fraction(float(scale)) * 2**_POINT) for value in row] for row, scale in zip(right, scales)], dtype=object)
    exact = _nearest(((codes.T @ ratio) << _POINT) - means @ ratio, 2 * _POINT)
    image = np.zeros((samples, columns))
    block.accumulate(right, image)
    assert np.all(np.abs(image - exact) <= (variants + 8) * unit * (size.T @ np.abs(right)))


@pytest.mark.parametrize("columns", [3, 40])
def test_code_products_scale_exactly_and_agree_with_one_workers(columns):
    rng = np.random.default_rng(columns)
    block = _block(rng, 70, 4097)
    left, right = rng.standard_normal((4097, columns)), rng.standard_normal((70, columns))

    def products(scale):
        image = np.zeros((4097, columns))
        block.accumulate(scale * right, image)
        return block.back(scale * left), block.back_squared(scale * np.abs(left)), image

    expected, workers = products(1.0), numba.get_num_threads()
    # a power of two moves no significand: the sums neither overflow nor lose bits near the ends of the fp64 range
    for scale in (2.0**960, 2.0**-900):
        for actual, value in zip(products(scale), expected):
            np.testing.assert_array_equal(actual, scale * value)
    # BLAS may add a block's edge rows in another order, and the workers' number sets where the edges are
    try:
        numba.set_num_threads(1)
        for actual, value in zip(products(1.0), expected):
            np.testing.assert_allclose(actual, value, rtol=0, atol=1e-13 * np.abs(value).max())
    finally:
        numba.set_num_threads(workers)


def test_operands_of_the_wrong_length_are_refused():
    rng = np.random.default_rng(3)
    block = _block(rng, 6, 40)
    for columns in (2, 9):
        with pytest.raises(ValueError, match="operand"):
            block.back(np.zeros((39, columns)))
        with pytest.raises(ValueError, match="operand"):
            block.accumulate(np.zeros((7, columns)), np.zeros((40, columns)))
        with pytest.raises(ValueError, match="image"):
            block.accumulate(np.zeros((6, columns)), np.zeros((39, columns)))
    with pytest.raises(ValueError, match="operand"):
        block.row_squares(np.zeros(7))
    for variant in (-1, 6):
        with pytest.raises(IndexError):
            block.columns([variant])


@pytest.mark.parametrize("side", [8, None])
@pytest.mark.parametrize("workers", [1, None])
@pytest.mark.parametrize("samples, first, second", [(0, 2, 3), (4, 0, 3), (4, 3, 0), (1, 1, 1), (7, 1, 5), (40, 90, 3), (401, 37, 64)])
def test_block_products_round_no_more_than_a_sum_does(monkeypatch, side, workers, samples, first, second):
    # The small side sends all but the least products to the kernels; with the machine's own they stay with BLAS.
    if side is not None:
        monkeypatch.setattr(host_kernels, "_block_side", lambda: side)
    rng = np.random.default_rng(samples + first)

    def block(rows, columns, order):
        values = rng.standard_normal((rows, columns)) * 2.0 ** rng.integers(-40, 40, (rows, columns))
        return {"C": values, "F": np.asfortranarray(values), "sliced": np.repeat(values, 2, axis=1)[:, ::2]}[order]

    def close(found, left, right):
        # n eps |A| |B|: what any order of summing n rounded products stays within
        exact = np.asarray(left, np.longdouble) @ np.asarray(right, np.longdouble)
        assert found.shape == exact.shape
        assert np.all(np.abs(found - exact) <= left.shape[1] * np.finfo(float).eps * (np.abs(left) @ np.abs(right)))

    all_workers = numba.get_num_threads()
    numba.set_num_threads(workers or all_workers)
    try:
        for order in ("C", "F", "sliced"):
            left, right, step = block(samples, first, order), block(samples, second, "C"), block(first, second, order)
            close(host_kernels.cross(left, right), left.T, right)
            out = np.zeros((samples, second + 2))
            host_kernels.add_product(left, step, out, np.arange(second)[::-1] + 1)
            close(out[:, 1 : second + 1][:, ::-1], left, step)
            assert not out[:, [0, -1]].any()
            host_kernels.add_product(left, -step, out, slice(second, 0, -1))
            assert not out.any()
    finally:
        numba.set_num_threads(all_workers)


@pytest.mark.parametrize("side", [8, None])
@pytest.mark.parametrize("samples, columns, width", [(1, 1, 1), (40, 1, 3), (401, 37, 5), (40, 0, 2)])
def test_the_projection_is_the_dense_projector_s_in_either_layout(monkeypatch, side, samples, columns, width):
    if side is not None:
        monkeypatch.setattr(host_kernels, "_block_side", lambda: side)
    rng = np.random.default_rng(samples + columns)
    root, covariates, values = rng.uniform(0.1, 2.0, (samples, 3)), rng.standard_normal((samples, width)), rng.standard_normal((samples, columns))
    models, factors = rng.integers(0, 3, columns), rng.standard_normal((3, width, width))
    for before in (False, True):
        for after in (False, True):
            expected = np.empty((samples, columns))
            for k, model in enumerate(models):
                weighted = root[:, model, None] * covariates @ factors[model]
                start = values[:, k] * root[:, model] ** before
                expected[:, k] = (start - weighted @ (weighted.T @ start)) * root[:, model] ** after
            size = 1.0 + np.max(np.abs(expected), initial=0.0)
            for order in "CF":
                held = np.array(values, order=order)
                found = host_kernels.complement(held, root, models, covariates, factors, before, after)
                assert found.flags.c_contiguous == held.flags.c_contiguous and found.flags.f_contiguous == held.flags.f_contiguous
                np.testing.assert_allclose(found, expected, rtol=0.0, atol=1e-11 * size)


@pytest.mark.parametrize("side", [8, None])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("rows, across, columns", [(1, 1, 1), (9, 40, 1), (301, 170, 6), (5, 7, 0)])
def test_a_stored_matrix_multiplies_in_double_precision(monkeypatch, side, transposed, rows, across, columns):
    if side is not None:
        monkeypatch.setattr(host_kernels, "_block_side", lambda: side)
    rng = np.random.default_rng(rows)
    matrix = rng.standard_normal((rows, across)).astype(np.float32)
    wide = (matrix.T if transposed else matrix).astype(np.longdouble)
    values = rng.standard_normal((wide.shape[1], columns))
    product, size = host_kernels.promoted_product(matrix, values, transposed, absolute=True)
    np.testing.assert_array_equal(host_kernels.promoted_product(matrix, values, transposed), product)
    # n eps |A| |B|: what any order of summing n rounded products stays within
    bound = wide.shape[1] * np.finfo(float).eps * (np.abs(wide) @ np.abs(values))
    assert product.shape == size.shape == bound.shape
    assert np.all(np.abs(product - wide @ values) <= bound) and np.all(np.abs(size - np.abs(wide) @ np.abs(values)) <= bound)


@pytest.mark.parametrize("size, columns", [(1, 1), (63, 3), (64, 1), (200, 13)])
def test_a_solve_with_a_stored_factor_is_the_substitution_s(monkeypatch, size, columns):
    """In both directions, over corners of 64, with a factor as LAPACK leaves it: what lies above its diagonal isn't read."""
    monkeypatch.setattr(host_kernels, "_block_side", lambda: 64)
    rng = np.random.default_rng([size, columns])
    stored = np.asfortranarray(rng.standard_normal((size, size)), dtype=np.float32)
    stored[np.arange(size), np.arange(size)] = 2.0 * np.sqrt(size)
    exact, right = np.tril(stored).astype(np.float64), rng.standard_normal((size, columns))
    for transposed in (False, True):
        found, matrix = right.copy(), exact.T if transposed else exact
        host_kernels.solve_lower(stored, found, transposed)
        # the backward error of a substitution: size eps |L| |x|
        assert np.all(np.abs(matrix @ found - right) <= 4 * size * np.finfo(float).eps * (np.abs(matrix) @ np.abs(found) + np.abs(right)))


def test_dense_products_without_columns_are_zero_or_empty():
    some, none = np.ones((5, 2)), np.empty((5, 0))
    assert host_kernels.cross(some, none).shape == (2, 0) and host_kernels.cross(none, some).shape == (0, 2)
    assert host_kernels.product(some, np.empty((2, 0))).shape == (5, 0)
    np.testing.assert_array_equal(host_kernels.product(none, np.empty((0, 3))), np.zeros((5, 3)))


def test_each_worker_of_a_launch_has_a_processor_of_its_own():
    """Where all but at most one of the processors work, and also after another number of workers. The calling thread is free again."""
    workers, processors = numba.get_num_threads(), os.sched_getaffinity(0)
    most = min(numba.config.NUMBA_NUM_THREADS, len(processors))
    if most < 3 or most < len(processors) - 1:
        pytest.skip("needs three processors, and Numba on all but one of them")
    codes = np.random.default_rng(0).integers(-127, 128, (64, 4096), dtype=np.int8)
    carriers = np.empty(64, dtype=np.int64)

    def alone() -> list[set[int]]:
        launch(_count_carriers, codes, np.arange(64), np.zeros(64, dtype=bool), 4096, carriers)
        assert os.sched_getaffinity(0) == processors
        own = []
        for task in os.listdir("/proc/self/task"):
            with suppress(ProcessLookupError):  # a thread that fewer workers no longer need has ended meanwhile
                own.append(os.sched_getaffinity(int(task)))
        return [places for places in own if len(places) == 1]

    try:
        for count in (most, most - 1, 1, most):
            numba.set_num_threads(count)
            found = alone()
            if count >= len(processors) - 1:
                assert len(found) >= count - 1 and len(set.union(*found)) == len(found)
    finally:
        numba.set_num_threads(workers)


def test_the_calling_thread_only_leaves_a_processor_that_is_another_worker_s(monkeypatch):
    """And may use all of them again before the kernel starts; from any other processor nothing is set."""
    moves, kept = [], host_kernels._Kept()
    kept.workers, kept.processors, kept.taken = 3, (2, 5, 6, 9), frozenset({5, 6})
    monkeypatch.setattr(host_kernels, "_kept", kept)
    monkeypatch.setattr(host_kernels.numba, "get_num_threads", lambda: 3)
    monkeypatch.setattr(host_kernels.os, "sched_setaffinity", lambda process, places: moves.append((process, places)), raising=False)
    for processor, expected in ((2, []), (9, []), (6, [(0, (2,)), (0, (2, 5, 6, 9))])):
        monkeypatch.setattr(host_kernels, "_libc", lambda here=processor: SimpleNamespace(sched_getcpu=lambda: here))
        launch(lambda: None)
        assert moves == expected
