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


def _scores(store, covariates, targets, budget, work_dir: Path, draws: int):
    training = np.zeros((SAMPLES, 2), dtype=bool)
    training[:TRAINING] = True
    fitted = stage2_wiring.fit_models(
        store=store, store_columns=np.arange(SAMPLES), covariates=covariates, covariate_columns=np.ones((2, 2), dtype=bool), targets=targets,
        training=training, trait_types=(TraitType.QUANTITATIVE, TraitType.BINARY), log_variance_offset=None, budget=budget, work_dir=work_dir,
        seed=1, draw_count=draws,
    )
    return score_genetic(store, ScoringPlan.from_models(fitted.scoring), cpu_budget())


@pytest.mark.slow
@pytest.mark.parametrize(("devices", "draws"), [(1, 256), pytest.param(2, 16, marks=pytest.mark.cuda(2))])
def test_a_fit_on_cuda_devices_gives_the_host_s_scores(tmp_path: Path, capsys: pytest.CaptureFixture[str], devices: int, draws: int) -> None:
    """Two devices sweep as the host does and end at its numbers. One card sweeps in wider blocks, another way to the same optimum, and either
    fit stops where its tolerance lets it."""
    store, covariate, quantitative, genetic = trait_store(tmp_path / "store", 7)
    binary = np.random.default_rng(8).random(SAMPLES) < expit(0.3 * covariate + 2.0 * genetic)
    problem = store, np.column_stack([np.ones(SAMPLES), covariate]), np.column_stack([quantitative, binary])
    host = _scores(*problem, cpu_budget(), tmp_path / "host", draws)
    capsys.readouterr()
    device = _scores(*problem, _cuda_budget(devices), tmp_path / "device", draws)
    log = capsys.readouterr().err
    assert f"run on CUDA devices {', '.join(map(str, range(devices)))}\n" in log
    # The codes fit in the devices' memory, so no pass after the first may read the store.
    assert "resident genotype codes are held on every device" in log and "uploaded_read" not in log and "evicted" not in log
    assert np.all(host.means.std(axis=0) > 0.0)
    # A difference counts against what the fit itself leaves open: the posterior standard deviation of a person's score.
    # On two Tesla V100 the largest was 4.4e-8 of it, and 3.4e-8 of a variance. Both came from the binary trait. The bounds leave 200
    # times that for other devices and libraries.
    # Where the ways differ, each fit ends with at most g = 0.5 / draws nats to gain. That is half its squared distance to the optimum in
    # posterior deviations, so no score is further than 1 / sqrt(draws) from there, and about a quarter of the square of a variance's
    # relative error. Two fits can be twice as far from each other. The same two ways on one processor were 0.102 and 0.0086 deviations
    # apart at 16 and 256 draws, and 0.29 and 0.023 of a variance.
    left = 0.5 / draws
    apart, spread = (1e-5, 1e-5) if devices > 1 else (2.0 * np.sqrt(2.0 * left), 4.0 * np.sqrt(left))
    assert np.max(np.abs(device.means - host.means) / np.sqrt(host.variances)) < apart
    np.testing.assert_allclose(device.variances, host.variances, rtol=spread)
