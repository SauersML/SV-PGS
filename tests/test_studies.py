"""``benchmarks.studies``: what a yes/no trait's prediction is worth after a study has calibrated it."""
import numpy as np
import pytest
from scipy.special import expit

from benchmarks import run
from benchmarks.contest import expected_auc, expected_log_loss
from benchmarks.studies import RISKS, Study, calibrated, without_the_score

TRAINING, CALIBRATION = 2_000, 4_000


def cohort(calibration: int, yes_no: bool = True) -> tuple[Study, np.ndarray]:
    """People whose log odds of being a case are a covariate and a score, and the held-out ones' true log odds."""
    rng, people = np.random.default_rng(4), TRAINING + CALIBRATION + 20_000
    covariate, score = rng.normal(size=(people, 1)), 0.7 * rng.normal(size=(people, 1))
    true = -2.0 + covariate + score
    study = Study(
        codes=np.zeros((1, people), dtype=np.uint8), genotypes=np.zeros((1, people), dtype=np.uint8), records={}, covariates=covariate, training=TRAINING, traits=(rng.random((people, 1)) < expit(true)).astype(float),
        genetic=score, risk=expit(true) if yes_no else None, causal=np.ones(1), variance=np.ones(1), spread=np.ones(1), noise=1.0, effects=np.ones((1, 1)), calibration=calibration,
    )
    return study, true[TRAINING:, 0]


def test_a_prediction_of_the_wrong_size_is_worth_what_the_truth_is_once_it_is_calibrated():
    study, true = cohort(CALIBRATION)
    found, others = calibrated(study, 0, 3.0 + 2.0 * true, True), slice(CALIBRATION, None)
    risk, alone = expit(true)[others], without_the_score(study, 0)[others]
    most = expected_log_loss(alone, risk) - expected_log_loss(true[others], risk)
    assert set(found) == set(RISKS)
    assert 0.95 * most < found["calibrated_saved"] <= most and found["calibrated_top"] == pytest.approx(1.0, abs=0.1)
    assert found["own_saved"] < 0.0 and found["own_top"] > 1.3
    assert found["auc_gain"] == pytest.approx(expected_auc(true[others], risk) - expected_auc(alone, risk), abs=1e-12) and found["auc_gain"] > 0.03


def test_what_isnt_known_has_no_number():
    study, true = cohort(CALIBRATION)
    assert set(calibrated(study, 0, true, False)) == {"calibrated_saved", "calibrated_top", "auc_gain"}
    study.traits[TRAINING : TRAINING + CALIBRATION] = 0.0  # no case to calibrate on
    assert set(calibrated(study, 0, true, True)) == {"auc_gain", "own_saved", "own_top"}
    assert calibrated(cohort(0)[0], 0, true, True) == {}


def test_only_a_yes_no_trait_is_fitted_as_numbers():
    with pytest.raises(ValueError, match="only a yes/no trait"):
        run.METHODS["as_numbers"](cohort(0, yes_no=False)[0], None, 1)
