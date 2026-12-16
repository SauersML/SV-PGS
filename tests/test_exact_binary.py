"""The binary study's sampler and approximations against integration, and its package arm against the arm of the same objective."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.special import expit, log_expit, logit, logsumexp

from benchmarks.exact_binary import GRID, SHAPES, approximate, highest, package, polya_gamma, sampled, scores
from sv_pgs import binary_likelihood


def test_the_series_has_the_polya_gamma_mean_and_variance():
    rng = np.random.default_rng(1)
    for tilt in (0.0, 1.0, 5.0):
        draws, size = polya_gamma(np.full(40_000, tilt), rng), max(tilt, 1e-3)
        variance = (np.sinh(size) - size) / (4.0 * size**3 * np.cosh(0.5 * size) ** 2)
        assert draws.mean() == pytest.approx(np.tanh(0.5 * size) / (2.0 * size), abs=5.0 * np.sqrt(variance / draws.size))
        assert draws.var() == pytest.approx(variance, rel=0.05)


def _integrated(records: np.ndarray, labels: np.ndarray, variance: float, shape: str, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(mean effects, their variances, E sum beta^2 / r) on a grid over the intercept and one or two effects."""
    shares, sizes = SHAPES[shape]
    points = np.stack([place.ravel() for place in np.meshgrid(*[axis] * records.shape[1], indexing="ij")], axis=1)
    prior = np.log(shares) - 0.5 * np.log(sizes * variance) - 0.5 * points[:, :, None] ** 2 / (sizes * variance)
    by_size = np.exp(prior - logsumexp(prior, axis=2, keepdims=True))
    side, predictor = np.where(labels > 0.5, 1.0, -1.0), points @ records.T
    likelihood = np.stack([log_expit(side * (predictor + intercept)).sum(axis=1) for intercept in logit(labels.mean()) + np.linspace(-1.2, 1.2, 25)])
    log_weight = logsumexp(likelihood, axis=0) + logsumexp(prior, axis=2).sum(axis=1)
    weight = np.exp(log_weight - logsumexp(log_weight))
    mean = weight @ points
    return mean, weight @ points**2 - mean**2, float(weight @ np.sum(points**2 * (by_size / sizes).sum(axis=2), axis=1))


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("prevalence", [0.5, 0.05])
def test_one_records_posterior_is_the_integral(prevalence, shape):
    rng = np.random.default_rng(2)
    records, variance = rng.normal(size=(600, 1)), 0.02
    labels = (rng.random(600) < expit(logit(prevalence) + 0.3 * records[:, 0])).astype(float)
    mean, spread, squares = _integrated(records, labels, variance, shape, np.linspace(-1.2, 1.2, 241))
    design = np.column_stack([np.ones(600), records])
    fit = sampled(design, labels, variance, 4_000, 3, shape)
    assert fit.squares == pytest.approx(squares, abs=5.0 * fit.error + 1e-5)
    assert fit.coefficients[1] == pytest.approx(mean[0], abs=0.1 * np.sqrt(spread[0]))
    expected, bound = (approximate(design, labels, variance, name, shape) for name in ("expected", "bound"))
    assert expected.squares == pytest.approx(squares, rel=0.06)
    assert expected.coefficients[1] == pytest.approx(mean[0], abs=0.1 * np.sqrt(spread[0]))
    if prevalence == 0.05 and shape == "one":
        assert bound.squares - bound.coefficients[1] ** 2 < 0.7 * spread[0]


def test_two_linked_records_of_two_sizes_have_the_integral():
    """The sizes are drawn one record at a time and the effects together: here every pair of sizes counts."""
    rng = np.random.default_rng(5)
    records = rng.normal(size=(300, 2))
    records[:, 1] = 0.8 * records[:, 0] + 0.6 * records[:, 1]
    labels = (rng.random(300) < expit(-0.7 + 0.5 * records[:, 0])).astype(float)
    mean, spread, squares = _integrated(records, labels, 0.04, "two", np.linspace(-1.4, 1.6, 101))
    fit = sampled(np.column_stack([np.ones(300), records]), labels, 0.04, 12_000, 6, "two")
    assert fit.squares == pytest.approx(squares, abs=5.0 * fit.error)
    np.testing.assert_allclose(fit.coefficients[1:], mean, atol=0.12 * np.sqrt(spread.max()))


def test_the_packages_own_ascent_is_the_arm_of_the_same_objective():
    """The variance it learns and its effects, at even labels, where both objectives learn something."""
    rng, count = np.random.default_rng(4), 60
    records = rng.normal(size=(900, count))
    labels = (rng.random(900) < expit(records @ (np.sqrt(1.5 / count) * rng.normal(size=count)))).astype(float)
    design = np.column_stack([np.ones(900), records])
    variance, effects, fit = package(design, labels)
    arm = "bound" if hasattr(binary_likelihood, "GaussianPriorStep") else "expected"
    slopes = np.array([0.5 * (approximate(design, labels, value / count, arm).squares * count / value - count) for value in GRID])
    learned, _height = highest(slopes)
    assert learned > 0.3
    assert count * variance == pytest.approx(learned, rel=0.03)
    np.testing.assert_allclose(effects, fit.coefficients[1:], atol=2e-3)
    np.testing.assert_allclose(effects, approximate(design, labels, variance, arm).coefficients[1:], atol=2e-3)


def test_the_true_risk_has_slope_one_and_a_halved_logit_has_slope_two():
    rng = np.random.default_rng(7)
    predictor = rng.normal(size=20_000) - 2.0
    truth = expit(predictor)
    cases = rng.random(truth.size) < truth
    found, halved = scores(truth, truth, cases), scores(expit(0.5 * predictor), truth, cases)
    assert found["slope"] == pytest.approx(1.0, abs=1e-6)
    assert halved["slope"] == pytest.approx(2.0, abs=1e-6)
    assert found["auc"] == halved["auc"]
    assert found["top"] == found["top_true"] == halved["top_true"]
    assert halved["bottom"] > 2.0 * halved["bottom_true"]
