"""The measurement model: residual variances and reliabilities from the reported r^2, and their pooling over groups."""
from __future__ import annotations

import numpy as np
import pytest

from all_of_us.measurement_model import MeasurementModel, group_measurement_model, pooled_measurement_model
from tests.phenotype_bounds import rounding_gamma


def test_a_column_is_the_calibrated_mean_it_claims_to_be() -> None:
    variance = np.array([0.4, 0.3, 0.2, 0.0])
    for corrupt in (1.5, np.nan):
        with pytest.raises(ValueError, match="outside it or undefined"):
            group_measurement_model(variance, np.array([0.9, corrupt, 0.5, 0.5]))
    reported = np.array([0.9, 0.5, 0.0, 0.5])
    model = group_measurement_model(variance, reported)
    assert model.certificate["records_without_cohort_variation"] == 1
    np.testing.assert_allclose(model.log_reliability, [np.log(0.9), np.log(0.5), -np.inf, -np.inf], rtol=1e-14)
    np.testing.assert_allclose(model.residual_variance[:2], variance[:2] * (1 - reported[:2]) / reported[:2], rtol=rounding_gamma(3))


@pytest.mark.parametrize("draws", [False, True])
def test_the_residual_variance_is_a_posterior_mean_s_and_a_draw_s_slope_is_low_by_the_root_of_its_r2(draws: bool) -> None:
    """Exact moments over every (genotype, column) pair: a genotype that is seen with probability 0.8, and else its mean or
    another draw from its law."""
    seen, frequency = 0.8, 0.3
    law = np.array([(1 - frequency) ** 2, 2 * frequency * (1 - frequency), frequency**2])
    genotype = np.repeat(np.arange(3.0), 6)
    column = np.concatenate([[value] * 3 + ([0.0, 1.0, 2.0] if draws else [2 * frequency] * 3) for value in range(3)])
    weight = np.concatenate([law[value] * np.r_[np.full(3, seen / 3), (1 - seen) * law] for value in range(3)])
    deviation, centred = column - weight @ column, genotype - weight @ genotype
    variance, covariance = weight @ deviation**2, weight @ (deviation * centred)
    reliability = covariance**2 / (variance * (weight @ centred**2))
    assert covariance / variance == pytest.approx(np.sqrt(reliability) if draws else 1.0, rel=1e-12)
    residual = group_measurement_model(np.array([variance]), np.array([reliability])).residual_variance[0]
    assert draws or residual == pytest.approx(weight @ (genotype - column) ** 2, rel=1e-12)


def test_the_pooled_model_is_the_stacked_cohorts() -> None:
    """The groups' models pooled by their moments, against the columns of every fitted person stacked."""
    rng = np.random.default_rng(41)
    sizes = np.array([700, 300, 0])
    residuals = np.array([[0.05, 0.2, np.inf], [0.05, 0.2, np.inf]])
    models = [MeasurementModel(residuals[:, group], np.zeros(2), {}) for group in range(3)]
    columns = [mean + rng.normal(0.0, 0.5, (2, size)) for mean, size in zip((0.4, 1.1), sizes)]
    columns = [np.vstack([column[0], np.full(column.shape[1], 1.0)]) for column in columns]
    means = np.column_stack([*(column.mean(axis=1) for column in columns), np.zeros(2)])
    variances = np.column_stack([*(column.var(axis=1) for column in columns), np.zeros(2)])
    pooled = pooled_measurement_model(models, means, variances, sizes)
    stacked = np.concatenate([column[0] for column in columns])
    residual = (700 * 0.05 + 300 * 0.2) / 1000
    np.testing.assert_allclose(pooled.log_reliability, [np.log(stacked.var() / (stacked.var() + residual)), -np.inf], rtol=1e-12)
    np.testing.assert_allclose(pooled.residual_variance, [residual, residual], rtol=1e-14)


def test_a_measurement_model_comes_back_as_it_was_saved(tmp_path) -> None:
    model = group_measurement_model(np.array([0.4, 0.3]), np.array([0.9, 0.5]))
    model.save(tmp_path / "model.npz")
    loaded = MeasurementModel.load(tmp_path / "model.npz")
    for name in ("residual_variance", "log_reliability"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(model, name))
    assert loaded.certificate == model.certificate
