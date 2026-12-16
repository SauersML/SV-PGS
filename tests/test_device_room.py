"""Passes over the variants use current device room and recover from refused allocations on CPU fakes."""
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from sv_pgs import tilted_moments as engine
from tests.test_scale_mixture_ep import _problem, _hyperparameters, _WORKING_BYTES
from tests.test_memory_broker import _metered_device, _UNIT


def test_device_room_returns_idle_pool_blocks_but_does_not_count_resident_codes(monkeypatch):
    broker, allocate, state = _metered_device(1000)
    allocate(600)
    state.update(used=400, cached=200)
    dropped = []
    assert broker.admit("device0", 400 * _UNIT, "codes", lambda: dropped.append(True), allocated=True)
    monkeypatch.setattr(engine, "current_broker", lambda: broker)
    xp = SimpleNamespace(cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0)))
    with engine.device_scope(xp):
        assert engine._device_room(1000 * _UNIT) == 600 * _UNIT
        state["free"] -= 100
        assert engine._device_room(1000 * _UNIT) == 500 * _UNIT
        assert engine._device_room(_UNIT) == _UNIT
    assert not dropped and state["cached"] == 0
    assert engine._device_room(_WORKING_BYTES) == _WORKING_BYTES


def test_class_terms_retry_and_keep_the_smaller_size_for_later_classes(monkeypatch):
    prior, cavity = _problem(variant_count=60, seed=51, node_count=12)
    coefficients = _hyperparameters(prior, 52).coefficients
    original, calls = engine._components, []

    def form(density, scale, *arguments):
        calls.append(len(scale))
        if len(scale) > 3:
            raise MemoryError("device room fell")
        return original(density, scale, *arguments)

    monkeypatch.setattr(engine, "_components", form)
    chunks = list(engine._class_terms(prior, coefficients, cavity, _WORKING_BYTES))
    assert any(size > 3 for size in calls) and max(len(rows) for _, rows, _ in chunks) <= 3
    # The size a refusal left is kept: each class after the first starts at it.
    assert sum(size > 3 for size in calls) < len(calls) // 2
    density, scales = engine.class_log_density(prior, coefficients), engine.log_scale(prior, coefficients)
    for position, rows in enumerate(prior.class_rows):
        np.testing.assert_array_equal(np.concatenate([part for c, part, _ in chunks if c == position]), rows)
    for position, rows, actual in chunks:
        expected = original(density[position], scales[rows], prior.log_variance_grid, cavity.precision[rows], cavity.shift[rows])
        np.testing.assert_array_equal(actual.responsibility, expected.responsibility)


def test_class_terms_propagate_a_one_row_refusal(monkeypatch):
    prior, cavity = _problem(variant_count=6, seed=51, node_count=12)
    calls = []

    def refused(_density, scale, *_arguments):
        calls.append(len(scale))
        raise MemoryError("one row does not fit")

    monkeypatch.setattr(engine, "_components", refused)
    with pytest.raises(MemoryError, match="one row"):
        list(engine._class_terms(prior, _hyperparameters(prior, 52).coefficients, cavity, _WORKING_BYTES))
    assert calls[-1] == 1


def test_class_terms_use_the_current_room_in_each_pass_and_hold_one_chunk_at_a_time(monkeypatch):
    prior, cavity = _problem(variant_count=60, seed=51, node_count=12)
    coefficients = _hyperparameters(prior, 52).coefficients
    row_bytes = engine._ROW_INTERMEDIATES * prior.grid_size * np.dtype(np.float64).itemsize
    room, references = [4 * row_bytes], []
    monkeypatch.setattr(engine, "_device_room", lambda budget: room[0])
    for width in (4, 2):
        room[0], widest = width * row_bytes, 0
        for item in engine._class_terms(prior, coefficients, cavity, _WORKING_BYTES):
            references.append(weakref.ref(item[2]))
            widest = max(widest, len(item[1]))
            del item
            assert sum(reference() is not None for reference in references) <= 1
        assert widest == width
