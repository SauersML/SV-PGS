"""The fit's sweeps over wide blocks on a card (``wide_sweeps``): a solve ends where the host's does, and a model's sweeps don't depend on who joins."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sv_pgs import full_data_fit
from sv_pgs.device_sweep import MOMENTS
from sv_pgs.memory_broker import memory_scope
from sv_pgs.wide_sweeps import WideSweeps
from tests.test_sweep_models_cuda import DEVICE_COUNT, _cuda_budget, _store_oracles

pytestmark = pytest.mark.skipif(DEVICE_COUNT == 0, reason="needs a CUDA device")


def test_a_solve_ends_at_the_host_s_fixed_point(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(full_data_fit, "PanelSweeps", None)  # nothing goes in panels on the card
    budget = _cuda_budget(1)
    with memory_scope(budget):
        oracle_of, starts = _store_oracles(tmp_path, budget)
        device = oracle_of("cuda")
        device.draw_count = 1 << 14  # a solve ends within 3e-5 nats of its optimum
        assert all(point is not None for point in device(list(starts)))
        monkeypatch.undo()
        host = oracle_of("host")
        host.draw_count = device.draw_count
        assert all(point is not None for point in host(list(starts)))
    assert "residual_check" in capsys.readouterr().err
    # Two states this close to one optimum are at most sqrt(8 x 3e-5) = .016 posterior standard deviations apart, all effects together.
    apart = np.sqrt(np.sum((device.mean - host.mean) ** 2 / host.variance, axis=0))
    assert np.all(apart < 0.02), apart
    np.testing.assert_allclose(device.elbo, host.elbo, atol=1e-3)
    np.testing.assert_allclose(device.noise, host.noise, rtol=1e-4)
    for name in ("variance", "fourth"):
        np.testing.assert_allclose(getattr(device, name), getattr(host, name), rtol=0.05, err_msg=name)


def test_a_model_s_sweeps_are_the_same_whoever_joins_or_leaves(tmp_path: Path) -> None:
    budget = _cuda_budget(1)
    with memory_scope(budget):
        oracle_of, starts = _store_oracles(tmp_path, budget)
        alone, one, other = (oracle_of("cuda") for _oracle in range(3))
        source, own, their = alone.gaussian.source, {0: starts[0]}, {1: starts[1]}
        expected = [full_data_fit._sweep_each(source, [(alone, own)])[0] for _sweep in range(4)]
        found = [full_data_fit._sweep_each(source, [(one, own)])[0]]
        for _sweep in range(2):
            found.append(full_data_fit._sweep_each(source, [(other, their), (one, own)])[1])
        found.append(full_data_fit._sweep_each(source, [(one, own)])[0])
        assert isinstance(one._swept.sweeps, WideSweeps) and one._swept.sweeps.model_count == 1 and other._swept.sweeps.model_count == 2
        for wanted, got in zip(expected, found, strict=True):
            for values, others in zip(wanted, got, strict=True):
                np.testing.assert_allclose(others, values, rtol=1e-5)
        for oracle in (alone, one):
            oracle._fetch_moments()
        for name in MOMENTS:
            np.testing.assert_allclose(getattr(one, name)[:, 0], getattr(alone, name)[:, 0], rtol=1e-4, atol=1e-5 * np.abs(getattr(alone, name)[:, 0]).max(), err_msg=name)
