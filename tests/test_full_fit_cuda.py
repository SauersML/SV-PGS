"""A small whole fit on CUDA devices gives the host's scores, for a quantitative and a binary trait, over the samples and
over the summary band."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from sv_pgs import stage2_wiring
from sv_pgs.config import TraitType
from sv_pgs.fast_scoring import ScoringPlan, score_genetic
from tests.budgets import cpu_budget, pin_route
from tests.stores import SAMPLES, TRAINING, trait_store
from tests.test_sweep_models_cuda import DEVICE_COUNT, _cuda_budget

pytestmark = pytest.mark.skipif(DEVICE_COUNT == 0, reason="needs a CUDA device")


def _scores(store, covariates, targets, budget, work_dir: Path):
    training = np.zeros((SAMPLES, 2), dtype=bool)
    training[:TRAINING] = True
    fitted = stage2_wiring.fit_models(
        store=store, store_columns=np.arange(SAMPLES), covariates=covariates, covariate_columns=np.ones((2, 2), dtype=bool), targets=targets,
        training=training, trait_types=(TraitType.QUANTITATIVE, TraitType.BINARY), log_variance_offset=None, budget=budget, work_dir=work_dir,
        seed=1, draw_count=16,
    )
    return score_genetic(store, ScoringPlan.from_models(fitted.scoring), cpu_budget())


@pytest.mark.slow
@pytest.mark.parametrize("devices, route", [(1, "samples"), (2, "samples"), (1, "gram")])
def test_a_fit_on_cuda_devices_gives_the_host_s_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], devices: int, route: str
) -> None:
    if DEVICE_COUNT < devices:
        pytest.skip("needs two CUDA devices")
    pin_route(monkeypatch, route)
    store, covariate, quantitative, genetic = trait_store(tmp_path / "store", 7)
    binary = np.random.default_rng(8).random(SAMPLES) < expit(0.3 * covariate + 2.0 * genetic)
    problem = store, np.column_stack([np.ones(SAMPLES), covariate]), np.column_stack([quantitative, binary])
    host = _scores(*problem, cpu_budget(), tmp_path / "host")
    capsys.readouterr()
    device = _scores(*problem, _cuda_budget(devices), tmp_path / "device")
    log = capsys.readouterr().err
    assert f"run on CUDA devices {', '.join(map(str, range(devices)))}\n" in log
    assert ("band-accelerated full-data route" in log) == (route == "gram")
    # The codes fit in the devices' memory, so no pass after the first may read the store.
    assert "resident genotype codes are held on every device" in log and "store_read" not in log and "evicted" not in log
    assert np.all(host.means.std(axis=0) > 0.0)
    # A difference counts against what the fit itself leaves open: the posterior standard deviation of a person's score.
    # On two Tesla V100 the largest was 4.4e-8 of it, and 3.4e-8 of a variance, with one device and two, over both routes.
    # Both came from the binary trait. The bounds leave 200 times that for other devices and libraries.
    assert np.max(np.abs(device.means - host.means) / np.sqrt(host.variances)) < 1e-5
    np.testing.assert_allclose(device.variances, host.variances, rtol=1e-5)
