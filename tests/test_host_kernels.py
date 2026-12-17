"""Host kernels: scheduling preserves results and the caller's mask; code products equal exact integer arithmetic."""
import os
import subprocess
import sys
import threading
from fractions import Fraction

import numba
import numpy as np
import pytest

from sv_pgs import host_kernels
from sv_pgs.host_kernels import row_kernel
from sv_pgs.scale_mixture_ep import _LOST_BELOW, _moving_line_rows, _objective_sums
from sv_pgs.shared_codes import SharedCodes
from sv_pgs.shared_rows import SharedRows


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


def test_a_kernel_gets_no_more_workers_than_it_has_tasks():
    workers, large = numba.get_num_threads(), 10**12
    for products, tasks, given in ((large, None, workers), (large, 1, 1), (large, 2, min(2, workers)), (large, workers + 1, workers), (1, workers, 1)):
        with host_kernels.workers_for(products, tasks):
            assert numba.get_num_threads() == given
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

    density -= np.logaddexp.reduce(density, axis=1)[:, None]
    args = (1, density, np.exp(density), grid, np.arange(rows), scales, precision, shift, rng.normal(size=(rows, 3)), True)
    numbers = _objective_sums(*args)
    for actual, expected in zip(row_kernel(_objective_sums, rows * grid.size, *args), numbers, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_parallel_launches_from_several_threads_take_turns():
    """Several threads multiply code blocks at once. Under Numba's workqueue threading layer (macOS, or a Linux host
    without libgomp such as the Batch VM image) two overlapping launches abort the process."""
    rng = np.random.default_rng(0)
    block, left = _block(rng, 64, 500)[0], rng.standard_normal((500, 3))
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
    homozygote, one carrier among them, codes alternating between the two ends, and calls with some fractions. They lie scattered
    among other records, taken from wider rows."""
    frequency = np.exp(rng.uniform(np.log(0.002), np.log(0.998), size=(variants, 1)))
    alleles = (rng.random((variants, samples)) < frequency).astype(np.int16) + (rng.random((variants, samples)) < frequency)
    codes = (127 * alleles - 127).astype(np.int8)
    ends = [rng.integers(-127, 128, samples), np.full(samples, 127), np.full(samples, -127), np.where(np.arange(samples) == samples // 2, -127, 127), np.where(np.arange(samples) % 2, 127, -127),
            np.where(rng.random(samples) < 0.05, rng.integers(-127, 128, samples), 127 * rng.binomial(2, 0.4, samples) - 127)]
    for row, values in zip(range(variants), ends):
        codes[row] = values
    scales, place = codes.std(axis=1), rng.permutation(variants + 3)[:variants]
    held = rng.integers(-127, 128, (variants + 3, samples + 5), dtype=np.int8)
    held[place, :samples] = codes
    means, scales = codes.mean(axis=1), np.where(scales > 0, scales, 1.0)
    shared = SharedCodes(variants + 3, samples)
    shared.put(0, held.view(np.uint8) + np.uint8(127), np.arange(samples))
    return SharedRows(shared, place, means, scales), codes


def _operand(rng, rows, columns):
    return rng.standard_normal((rows, columns)) * 2.0 ** rng.integers(-60, 61, columns)


@pytest.mark.parametrize("columns", [0, 1, 2, 3, 4, 5, 21, 70])
@pytest.mark.parametrize("shape", [(1, 1), (3, 31), (5, 32), (37, 1025)])
def test_code_products_equal_exact_integer_arithmetic(shape, columns):
    rng = np.random.default_rng([columns, *shape])
    variants, samples = shape
    block, held = _block(rng, variants, samples)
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


@pytest.mark.parametrize("shape", [(5, 32), (70, 4097), (600, 1500)])
def test_a_column_of_the_products_is_the_same_whichever_stand_beside_it(shape):
    rng = np.random.default_rng(shape)
    variants, samples = shape
    block, _ = _block(rng, variants, samples)
    left, right = _operand(rng, samples, 40), _operand(rng, variants, 40)

    def products(chosen):
        image = np.zeros((samples, len(chosen)))
        block.accumulate(right[:, chosen], image)
        return block.back(left[:, chosen]), block.back_squared(np.abs(left[:, chosen])), image

    whole = products(range(40))
    for first, count in ((0, 1), (7, 1), (1, 2), (5, 3), (2, 4), (9, 5), (3, 7), (0, 9), (11, 18), (1, 39)):
        chosen = list(range(first, first + count))
        for own, together in zip(products(chosen), whole):
            np.testing.assert_array_equal(own, together[:, chosen])


@pytest.mark.parametrize("columns", [3, 40])
def test_code_products_scale_exactly_and_agree_with_one_workers(columns):
    rng = np.random.default_rng(columns)
    block, _ = _block(rng, 70, 4097)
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
    try:
        numba.set_num_threads(1)
        for actual, value in zip(products(1.0), expected):
            np.testing.assert_array_equal(actual, value)
    finally:
        numba.set_num_threads(workers)


def test_operands_of_the_wrong_length_are_refused():
    rng = np.random.default_rng(3)
    block, _ = _block(rng, 6, 40)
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


def test_no_dense_product_goes_by_the_number_of_threads():
    """A restarted fit, or one beside others, may have another number: the last digits too stay what they were."""
    rng, workers = np.random.default_rng(21), numba.get_num_threads()
    left, right, thin = rng.standard_normal((5_003, 23)), rng.standard_normal((5_003, 9)), rng.standard_normal((23, 9))
    root, factors, stored = rng.random((5_003, 2)), rng.standard_normal((2, 23, 23)), rng.standard_normal((5_003, 301)).astype(np.float32)
    place, models = rng.integers(0, 700, 5_003), np.arange(9) % 2

    def products():
        return (
            host_kernels.cross(left, right), host_kernels.product(left, thin), host_kernels.complement(right, root, models, left, factors, True, True),
            host_kernels.promoted_product(stored, right, transposed=True), host_kernels.promoted_product(stored.T, right), host_kernels.row_sums(place, root[:, 0], right, 700),
        )

    found = products()
    try:
        for threads in range(1, workers):
            numba.set_num_threads(threads)
            for own, expected in zip(products(), found, strict=True):
                np.testing.assert_array_equal(own, expected)
    finally:
        numba.set_num_threads(workers)


def test_dense_products_without_columns_are_zero_or_empty():
    some, none = np.ones((5, 2)), np.empty((5, 0))
    assert host_kernels.cross(some, none).shape == (2, 0) and host_kernels.cross(none, some).shape == (0, 2)
    assert host_kernels.product(some, np.empty((2, 0))).shape == (5, 0)
    np.testing.assert_array_equal(host_kernels.product(none, np.empty((0, 3))), np.zeros((5, 3)))


@pytest.mark.parametrize("asked, used", [(None, "PASSIVE"), ("active", "ACTIVE")])
def test_threads_that_wait_for_each_other_sleep_unless_the_user_says_otherwise(asked: str | None, used: str) -> None:
    """In a session that has worked with NumPy before it imports the package, as a notebook has."""
    environment = {name: value for name, value in os.environ.items() if name != "OMP_WAIT_POLICY"} | {"OMP_DISPLAY_ENV": "true"}
    if asked is not None:
        environment["OMP_WAIT_POLICY"] = asked
    source = (
        "import numpy; import scipy.linalg; numpy.ones((300, 300)) @ numpy.ones((300, 300)); import numba; from sv_pgs import host_kernels; "
        "numba.get_num_threads(); print(numba.threading_layer())"
    )
    ran = subprocess.run([sys.executable, "-c", source], env=environment, capture_output=True, text=True, check=True)
    if ran.stdout.strip() != "omp":
        pytest.skip("Numba's threads are not OpenMP's here")
    assert f"OMP_WAIT_POLICY = '{used}'" in ran.stderr


@pytest.mark.parametrize("before, asked, late", [("", None, False), ("numba.get_num_threads(); ", None, True), ("numba.get_num_threads(); ", "passive", False)])
def test_the_package_knows_threads_that_were_started_before_it(before: str, asked: str | None, late: bool) -> None:
    environment = {name: value for name, value in os.environ.items() if name != "OMP_WAIT_POLICY"}
    if asked is not None:
        environment["OMP_WAIT_POLICY"] = asked
    source = f"import numba; {before}import sv_pgs; numba.get_num_threads(); print(numba.threading_layer(), sv_pgs.THREADS_STARTED_TOO_EARLY)"
    layer, found = subprocess.run([sys.executable, "-c", source], env=environment, capture_output=True, text=True, check=True).stdout.split()
    if layer != "omp":
        pytest.skip("Numba's threads are not OpenMP's here")
    assert found == str(late)
