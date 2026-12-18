"""Host kernels: scheduling preserves results and the caller's mask; code products equal exact integer arithmetic."""
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numba
import numpy as np
import pytest

from sv_pgs import host_kernels
from sv_pgs.shared_codes import SharedCodes
from sv_pgs.shared_rows import SharedRows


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


def test_no_dense_product_goes_by_the_number_of_threads():
    """A restarted fit, or one beside others, may have another number: the last digits too stay what they were."""
    rng, workers = np.random.default_rng(21), numba.get_num_threads()
    left, right, thin = rng.standard_normal((5_003, 23)), rng.standard_normal((5_003, 9)), rng.standard_normal((23, 9))
    root, factors = rng.random((5_003, 2)), rng.standard_normal((2, 23, 23))
    place, models = rng.integers(0, 700, 5_003), np.arange(9) % 2

    def products():
        return (
            host_kernels.cross(left, right), host_kernels.product(left, thin), host_kernels.complement(right, root, models, left, factors, True, True),
            host_kernels.row_sums(place, root[:, 0], right, 700),
        )

    found = products()
    try:
        for threads in range(1, workers):
            numba.set_num_threads(threads)
            for own, expected in zip(products(), found, strict=True):
                np.testing.assert_array_equal(own, expected)
    finally:
        numba.set_num_threads(workers)


@pytest.mark.skipif(
    not hasattr(os, "sched_setaffinity") or not 1 < numba.config.NUMBA_NUM_THREADS == len(os.sched_getaffinity(0)), reason="Linux gives threads their processors, and there has to be a thread for each",
)
def test_every_thread_of_a_whole_team_has_a_processor_of_its_own():
    """Also after a loop with fewer threads, which ends one. The calling thread has all of them back afterwards, also after an error, and so has whoever it starts."""
    processors, found = os.sched_getaffinity(0), []

    def started():
        """In a thread of its own, so that all the threads that come up are its team."""
        before = set(os.listdir("/proc/self/task"))
        for fewer in (False, True):
            if fewer:
                numba.set_num_threads(len(processors) - 1)
                host_kernels.launch(host_kernels._row_sums, np.zeros(1, dtype=np.int64), np.zeros(2, dtype=np.int64), np.ones(1), np.ones((1, 1)), 1, np.empty((1, 1)))
                numba.set_num_threads(len(processors))
            with pytest.raises(KeyError), host_kernels.whole_team():
                team = [os.sched_getaffinity(int(task)) for task in set(os.listdir("/proc/self/task")) - before]
                held = os.sched_getaffinity(0)
                raise KeyError
            with ThreadPoolExecutor(1) as pool:
                found.append((team, held, os.sched_getaffinity(0), pool.submit(os.sched_getaffinity, 0).result()))

    with ThreadPoolExecutor(1) as pool:
        pool.submit(started).result()
    assert len(found) == 2
    for team, held, caller, helper in found:
        assert sorted(map(sorted, team)) == [[place] for place in sorted(processors)[1:]]
        assert held == {min(processors)} and caller == helper == processors


@pytest.mark.skipif(numba.config.NUMBA_NUM_THREADS < 3, reason="needs a processor to leave free and two others")
def test_the_whole_team_has_the_thread_of_the_processor_left_free(monkeypatch):
    """Whoever asked for fewer workers keeps them."""
    every, before = numba.config.NUMBA_NUM_THREADS, numba.get_num_threads()
    monkeypatch.setattr(host_kernels.os, "sched_getaffinity", lambda _process: set(range(every)), raising=False)
    monkeypatch.setattr(host_kernels, "_LEAVES_ONE", 3)
    numba.set_num_threads(every)
    try:
        with host_kernels.one_processor_free():
            with host_kernels.whole_team():
                assert numba.get_num_threads() == every
            assert numba.get_num_threads() == every - 1
        numba.set_num_threads(every - 2)
        with host_kernels.whole_team():
            assert numba.get_num_threads() == every - 2
    finally:
        numba.set_num_threads(before)
