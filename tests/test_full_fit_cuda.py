"""A small whole fit on CUDA devices gives the host's scores, for a quantitative and a binary trait."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from sv_pgs import stage2_wiring
from sv_pgs.config import TraitType
from sv_pgs.fast_scoring import ScoringPlan, score_genetic
from tests.budgets import cpu_budget
from tests.stores import SAMPLES, TRAINING, trait_store
from tests.test_sweep_models_cuda import _cuda_budget

pytestmark = pytest.mark.cuda


def _scores(store, covariates, targets, budget, work_dir: Path, trait_types=(TraitType.QUANTITATIVE, TraitType.BINARY)):
    models = len(trait_types)
    training = np.zeros((SAMPLES, models), dtype=bool)
    training[:TRAINING] = True
    fitted = stage2_wiring.fit_models(
        store=store, store_columns=np.arange(SAMPLES), covariates=covariates, covariate_columns=np.ones((models, 2), dtype=bool), targets=targets,
        training=training, trait_types=trait_types, log_variance_offset=None, budget=budget, work_dir=work_dir,
        seed=1, draw_count=16,
    )
    return score_genetic(store, ScoringPlan.from_models(fitted.scoring), cpu_budget())


@pytest.mark.slow
def test_traits_side_by_side_on_a_card_are_each_the_trait_they_are_alone(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store, covariate, _quantitative, genetic = trait_store(tmp_path / "store", 7)
    odds = 0.3 * covariate + 2.0 * genetic
    traits = np.column_stack([np.random.default_rng(seed).random(SAMPLES) < expit(odds - rarer) for seed, rarer in ((8, 0.0), (9, 1.0), (10, 2.0))])
    covariates = np.column_stack([np.ones(SAMPLES), covariate])
    together = _scores(store, covariates, traits, _cuda_budget(1), tmp_path / "together", (TraitType.BINARY,) * 3)
    assert "3 models to fit, 3 side by side" in capsys.readouterr().err
    for trait in range(3):
        alone = _scores(store, covariates, traits[:, [trait]], _cuda_budget(1), tmp_path / f"alone{trait}", (TraitType.BINARY,))
        for values, own in ((together.means, alone.means), (together.variances, alone.variances)):
            np.testing.assert_allclose(values[:, trait], own[:, 0], rtol=1e-6, atol=1e-9)


@pytest.mark.slow
@pytest.mark.parametrize("devices", [1, pytest.param(2, marks=pytest.mark.cuda(2))])
def test_a_fit_on_cuda_devices_gives_the_host_s_scores(tmp_path: Path, capsys: pytest.CaptureFixture[str], devices: int) -> None:
    store, covariate, quantitative, genetic = trait_store(tmp_path / "store", 7)
    binary = np.random.default_rng(8).random(SAMPLES) < expit(0.3 * covariate + 2.0 * genetic)
    problem = store, np.column_stack([np.ones(SAMPLES), covariate]), np.column_stack([quantitative, binary])
    host = _scores(*problem, cpu_budget(), tmp_path / "host")
    capsys.readouterr()
    device = _scores(*problem, _cuda_budget(devices), tmp_path / "device")
    log = capsys.readouterr().err
    assert f"run on CUDA devices {', '.join(map(str, range(devices)))}\n" in log
    # The codes fit in the devices' memory, so no pass after the first may read the store.
    assert "resident genotype codes are held on every device" in log and "uploaded_read" not in log and "evicted" not in log
    assert np.all(host.means.std(axis=0) > 0.0)
    # A difference counts against what the fit itself leaves open: the posterior standard deviation of a person's score.
    # On two Tesla V100 the largest was 4.4e-8 of it, and 3.4e-8 of a variance, with one device and two.
    # Both came from the binary trait. The bounds leave 200 times that for other devices and libraries.
    assert np.max(np.abs(device.means - host.means) / np.sqrt(host.variances)) < 1e-5
    np.testing.assert_allclose(device.variances, host.variances, rtol=1e-5)
