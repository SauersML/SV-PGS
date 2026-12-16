"""The binary study's sampler and its two Gaussian posteriors against two-dimensional integration and the package's own bound."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.special import expit, log_expit, logsumexp

from benchmarks.exact_binary import GRID, approximate, highest, package, polya_gamma, sampled
from sv_pgs import binary_likelihood


def test_the_series_has_the_polya_gamma_mean_and_variance():
    rng = np.random.default_rng(1)
    for tilt in (0.0, 1.0, 5.0):
        draws, size = polya_gamma(np.full(40_000, tilt), rng), max(tilt, 1e-3)
        variance = (np.sinh(size) - size) / (4.0 * size**3 * np.cosh(0.5 * size) ** 2)
        assert draws.mean() == pytest.approx(np.tanh(0.5 * size) / (2.0 * size), abs=5.0 * np.sqrt(variance / draws.size))
        assert draws.var() == pytest.approx(variance, rel=0.05)


@pytest.mark.parametrize("prevalence", [0.5, 0.05])
def test_one_records_posterior_is_the_integral(prevalence):
    rng = np.random.default_rng(2)
    record, variance = rng.normal(size=600), 0.02
    labels = (rng.random(600) < expit(np.log(prevalence / (1.0 - prevalence)) + 0.2 * record)).astype(float)
    centre = np.log(labels.mean() / (1.0 - labels.mean()))
    slopes, intercepts = np.linspace(-0.9, 0.9, 181), centre + np.linspace(-1.5, 1.5, 121)
    predictor = intercepts[:, None, None] + slopes[None, :, None] * record
    log_joint = np.where(labels > 0.5, log_expit(predictor), log_expit(-predictor)).sum(axis=2) - 0.5 * slopes**2 / variance
    weight = np.exp(log_joint - logsumexp(log_joint)).sum(axis=0)
    mean, square = float(weight @ slopes), float(weight @ slopes**2)
    design = np.column_stack([np.ones(600), record])
    squares, error, effects = sampled(design, labels, variance, 4_000, 3)
    assert squares == pytest.approx(square, abs=5.0 * error + 1e-5)
    assert effects[0] == pytest.approx(mean, abs=0.004)
    squares, effects = approximate(design, labels, variance, "expected")
    assert squares - effects[0] ** 2 == pytest.approx(square - mean**2, rel=0.05)
    assert effects[0] == pytest.approx(mean, abs=0.1 * np.sqrt(square - mean**2))
    squares, effects = approximate(design, labels, variance, "bound")
    ratio = (squares - effects[0] ** 2) / (square - mean**2)
    assert ratio == pytest.approx(1.0, abs=0.05) if prevalence == 0.5 else ratio < 0.7


def test_the_packages_own_ascent_is_the_arm_of_the_same_objective():
    """The variance it learns and its effects, at even labels, where both objectives learn something."""
    rng, count = np.random.default_rng(4), 60
    records = rng.normal(size=(900, count))
    labels = (rng.random(900) < expit(records @ (np.sqrt(1.5 / count) * rng.normal(size=count)))).astype(float)
    design = np.column_stack([np.ones(900), records])
    variance, effects = package(design, labels)
    arm = "bound" if hasattr(binary_likelihood, "GaussianPriorStep") else "expected"
    slopes = np.array([0.5 * (approximate(design, labels, value / count, arm)[0] / (value / count) - count) for value in GRID])
    learned, _height = highest(slopes)
    assert learned > 0.3
    assert count * variance == pytest.approx(learned, rel=0.03)
    np.testing.assert_allclose(effects, approximate(design, labels, variance, arm)[1], atol=2e-3)
