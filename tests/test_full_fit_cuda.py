"""Small whole fits of measured traits on CUDA devices give the host's scores but for chance."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sv_pgs import stage2_wiring
from sv_pgs.config import TraitType
from sv_pgs.fast_scoring import ScoringPlan, score_genetic
from tests.budgets import cpu_budget, detected_cards
from tests.stores import SAMPLES, TRAINING, trait_store

pytestmark = pytest.mark.cuda


DRAWS = 256


def _scores(store, covariates, targets, budget, work_dir: Path, trait_types):
    """Everybody's scores. Who has no target counts for no fit of that trait, and the people after the first ``TRAINING`` are held out from all."""
    training = np.isfinite(targets)
    training[TRAINING:] = False
    fitted = stage2_wiring.fit_models(
        store=store, store_columns=np.arange(SAMPLES), covariates=covariates, covariate_columns=np.ones((len(trait_types), covariates.shape[1]), dtype=bool), targets=targets,
        training=training, trait_types=trait_types, log_variance_offset=None, budget=budget, work_dir=work_dir,
        seed=1, draw_count=DRAWS,
    )
    return score_genetic(store, ScoringPlan.from_models(fitted.scoring), cpu_budget())


@pytest.mark.slow
@pytest.mark.parametrize("devices", [1, pytest.param(2, marks=pytest.mark.cuda(2))])
def test_measured_traits_that_learn_together_on_cuda_devices_have_the_host_s_scores_but_for_chance(tmp_path: Path, capsys: pytest.CaptureFixture[str], devices: int) -> None:
    """Some people lack the second trait. The chains on a card are others than the host's. If one in four of the 256 states that count tells something new, a score's mean is an eighth of its posterior
    deviation off by chance, on either side, and two of them .18 from each other."""
    store, covariate, measured, genetic = trait_store(tmp_path / "store", 7)
    generator = np.random.default_rng(9)
    lacked = np.where(generator.random(SAMPLES) < 0.05, np.nan, 0.6 * genetic + 0.8 * generator.standard_normal(SAMPLES))
    problem = store, np.column_stack([np.ones(SAMPLES), covariate]), np.column_stack([measured, lacked])
    host = _scores(*problem, cpu_budget(), tmp_path / "host", (TraitType.QUANTITATIVE,) * 2)
    capsys.readouterr()
    device = _scores(*problem, detected_cards(devices), tmp_path / "device", (TraitType.QUANTITATIVE,) * 2)
    assert "2 models to fit, 2 side by side" in capsys.readouterr().err
    apart = (device.means - host.means) / np.sqrt(host.variances)
    apart, wider = np.sqrt(np.mean(np.square(apart), axis=0)), device.variances.mean(axis=0) / host.variances.mean(axis=0)
    with capsys.disabled():
        print(f"\n{devices} device(s): scores {apart} posterior deviations from the host's, their variances {wider} of the host's")
    assert np.all(apart < 0.25) and np.all(np.abs(wider - 1.0) < 0.25)
