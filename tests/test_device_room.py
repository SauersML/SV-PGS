"""Kernel rows and lines where the device has less room than asked for, on CPU fakes: the pieces stay the same, only what is held changes."""
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from sv_pgs import scale_mixture_ep as engine
from tests.test_scale_mixture_ep import _problem, _hyperparameters, _WORKING_BYTES


def test_kernel_rows_refused_together_are_formed_a_piece_at_a_time(monkeypatch):
    prior, cavity = _problem(variant_count=60, seed=51, node_count=12)
    scales = engine.log_scale(prior, _hyperparameters(prior, 52).coefficients)
    original = engine._KernelRows
    calls, references = [], []

    def form(scale, grid, precision, shift):
        calls.append(len(scale))
        # The first class's rows are formed before the second's are refused.
        if len(calls) == 2:
            raise MemoryError("device room fell")
        result = original(scale, grid, precision, shift)
        references.append(weakref.ref(result))
        return result

    monkeypatch.setattr(engine, "_KernelRows", form)
    cache = {}
    token = engine._STEP_CACHE.set(cache)
    try:
        chunks = list(engine._kernel_chunks(prior, scales, cavity, _WORKING_BYTES))
    finally:
        engine._STEP_CACHE.reset(token)
    assert "rows" not in cache and references[0]() is None
    assert calls == [calls[0], calls[1]] * 2
    for (position, rows, actual), expected_rows in zip(chunks, prior.class_rows, strict=True):
        np.testing.assert_array_equal(rows, expected_rows)
        expected = original(scales[rows], prior.log_variance_grid, cavity.precision[rows], cavity.shift[rows])
        np.testing.assert_array_equal(actual.kernel, expected.kernel)


def test_kernel_rows_too_large_to_hold_together_are_formed_one_class_at_a_time(monkeypatch):
    classes = tuple(np.arange(group * 100, (group + 1) * 100) for group in range(10))
    prior = SimpleNamespace(class_rows=classes, scale_size=1, grid_size=4, log_variance_grid=np.linspace(-2, 2, 4))
    original = engine._KernelRows
    references = []

    def tracked(*arguments):
        value = original(*arguments)
        references.append(weakref.ref(value))
        return value

    monkeypatch.setattr(engine, "_KernelRows", tracked)
    token = engine._STEP_CACHE.set({})
    try:
        # Each class fits the budget; the ten together don't.
        iterator = engine._kernel_chunks(prior, np.zeros(1000), engine.Cavity(np.ones(1000), np.ones(1000)), 64000)
        for _ in classes:
            item = next(iterator)
            assert sum(reference() is not None for reference in references) <= 1
            del item
        assert "rows" not in engine._STEP_CACHE.get()
        iterator.close()
    finally:
        engine._STEP_CACHE.reset(token)


def test_a_refused_piece_ends_the_pass(monkeypatch):
    # A smaller piece would be another sum.
    prior, cavity = _problem(variant_count=6, seed=51, node_count=12)
    scales = engine.log_scale(prior, _hyperparameters(prior, 52).coefficients)
    calls = []

    def refused(scale, *arguments):
        calls.append(len(scale))
        raise MemoryError("a piece does not fit")

    monkeypatch.setattr(engine, "_KernelRows", refused)
    with pytest.raises(MemoryError, match="a piece does not fit"):
        list(engine._kernel_chunks(prior, scales, cavity, _WORKING_BYTES))
    assert calls == [prior.class_rows[0].size]


def _line_problem():
    prior, cavity = _problem(variant_count=60, seed=51, node_count=12)
    hyper = _hyperparameters(prior, 52, log_smoothing=1.0)
    directions = np.random.default_rng(73).normal(size=(prior.coefficient_size, 2))
    directions[prior.coefficient_size - prior.scale_size:] = 0.0
    requests = {0: np.array([-1.0, 0.0, 0.7]), 1: np.array([0.2, 0.5])}
    arguments = (prior, hyper.log_smoothing, hyper.coefficients, directions, cavity, _WORKING_BYTES)
    return arguments, requests


def test_lines_take_their_logs_in_the_products_own_memory(monkeypatch):
    arguments, requests = _line_problem()
    expected = engine._lines(*arguments)(requests)
    logs = []

    class Device:
        def __getattr__(self, name):
            return getattr(np, name)

        def log(self, values, out=None):
            assert out is values
            logs.append(values.shape)
            return np.log(values, out=out)

    monkeypatch.setattr(engine, "grantable", lambda _module, working_bytes, evicting=True: working_bytes)
    with engine.device_scope(Device()):
        actual = engine._lines(*arguments)(requests)
    for column in requests:
        np.testing.assert_allclose(actual[column], expected[column], rtol=1e-13, atol=1e-13)
    assert logs
