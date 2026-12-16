"""The Bernoulli likelihood (``binary_likelihood``) against references that share none of its code: exact posteriors by
two-dimensional integration, adaptive quadrature, and dense algebra. Simulated data only."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import integrate, optimize
from scipy.special import expit, log_expit, logit

from sv_pgs.binary_likelihood import (
    BernoulliSites,
    GaussianStep,
    SeparatedLabels,
    ascertainment_offset,
    assert_no_separation,
    bernoulli_ascent,
    calibrated_shift,
    covariate_evidence,
    fit_binary_covariates,
)
from sv_pgs.fast_scoring import posterior_predictive_probability
from sv_pgs.held_out_comparison import logistic_recalibration_coefficients


def _dense_step(genotypes: np.ndarray, variance: float, bounds: list[float]):
    """The exact weighted Gaussian solve at a fixed prior variance, by dense joint algebra over (intercept, effects)."""
    features = np.column_stack([np.ones(genotypes.shape[0]), genotypes])
    prior = np.diag([0.0] + [1.0 / variance] * genotypes.shape[1])

    def step(sites: BernoulliSites) -> GaussianStep:
        covariance = np.linalg.inv(features.T @ (sites.weights[:, None] * features) + prior)
        effects = covariance @ (features.T @ sites.pull)
        mean, spread = features @ effects, np.einsum("ij,jk,ik->i", features, covariance, features)
        value = (
            -0.5 * float(np.sum(sites.weights * ((sites.response - mean) ** 2 + spread)))
            - 0.5 * float(np.sum(effects[1:] ** 2 + np.diag(covariance)[1:])) / variance
            - 0.5 * genotypes.shape[1] * np.log(2.0 * np.pi * variance)
            + 0.5 * features.shape[1] * (1.0 + np.log(2.0 * np.pi)) + 0.5 * np.linalg.slogdet(covariance)[1]
        )
        bounds.append(value + sites.constant())
        return GaussianStep(mean, spread, value, 1e-9, (effects, covariance))

    return step


def _exact(genotype: np.ndarray, labels: np.ndarray, variance: float) -> tuple[float, float, float]:
    """(log evidence, E beta, sd beta) of the logistic model with a flat intercept and beta ~ N(0, variance), on a grid."""
    levels, index = np.unique(genotype, return_inverse=True)
    counts, cases = np.bincount(index).astype(float), np.bincount(index, weights=labels)
    features = np.column_stack([np.ones(levels.shape[0]), levels])
    prior = np.diag([0.0, 1.0 / variance])

    def negative(point: np.ndarray) -> float:
        eta = features @ point
        return -float(cases @ eta + counts @ log_expit(-eta)) + 0.5 * point[1] ** 2 / variance

    peak = optimize.minimize(negative, np.array([logit(labels.mean()), 0.0]), method="BFGS").x
    chance = expit(features @ peak)
    root = np.linalg.cholesky(np.linalg.inv(features.T @ ((counts * chance * (1.0 - chance))[:, None] * features) + prior))
    axis = np.linspace(-9.0, 9.0, 241)
    offsets = np.array(np.meshgrid(axis, axis, indexing="ij")).reshape(2, -1)
    points = peak[:, None] + root @ offsets
    eta = features @ points
    log_density = cases @ eta + counts @ log_expit(-eta) - 0.5 * points[1] ** 2 / variance - 0.5 * np.log(2.0 * np.pi * variance)
    top = log_density.max()
    mass = np.exp(log_density - top)
    evidence = top + np.log(mass.sum() * (axis[1] - axis[0]) ** 2 * abs(np.linalg.det(root)))
    mass /= mass.sum()
    mean = float(mass @ points[1])
    return float(evidence), mean, float(np.sqrt(mass @ (points[1] - mean) ** 2))


@pytest.mark.parametrize("prevalence", [0.5, 0.02, 0.005])
@pytest.mark.parametrize("strength", [0.0, 5.0])
def test_one_variant_matches_the_exact_posterior_at_every_prevalence(prevalence: float, strength: float) -> None:
    """The Polya-Gamma bound's posterior sd was 0.41 of the exact one at 2% prevalence and 0.24 of it at 0.5%."""
    generator = np.random.default_rng(1)
    genotype = generator.binomial(2, 0.3, 20_000) - 0.6
    error = 1.0 / np.sqrt(20_000 * prevalence * (1.0 - prevalence) * 0.42)
    labels = (generator.random(20_000) < expit(logit(prevalence) + strength * error * genotype)).astype(float)
    variance = (4.0 * error) ** 2
    evidence, mean, spread = _exact(genotype, labels, variance)
    bounds: list[float] = []
    _sites, state, ascent = bernoulli_ascent(_dense_step(genotype[:, None], variance, bounds), BernoulliSites.start(labels), 1e-8)
    effects, covariance = state.detail
    assert effects[1] == pytest.approx(mean, abs=0.01 * error)
    assert np.sqrt(covariance[1, 1]) == pytest.approx(spread, rel=0.01)
    assert evidence - 0.01 <= ascent.bound <= evidence + 1e-6


def test_the_sites_hold_the_expected_log_likelihood_and_its_gradient() -> None:
    labels = np.array([1.0, 1.0, 0.0, 0.0, np.nan])
    mean, variance = np.array([0.3, -6.0, 1.5, 6.0, 2.0]), np.array([0.5, 4.0, 0.01, 9.0, 1.0])
    training = np.array([True, True, True, True, False])
    sites = BernoulliSites.at(labels, training, mean, variance)

    def expected(row: int, center: float, spread: float) -> float:
        sign, scale = 2.0 * labels[row] - 1.0, np.sqrt(spread)
        return integrate.quad(
            lambda z: log_expit(sign * (center + scale * z)) * np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi), -40.0, 40.0,
            points=[-center / scale] if abs(center / scale) < 40.0 else None, limit=400, epsabs=1e-13, epsrel=1e-13,
        )[0]

    for row in range(4):
        m, s = mean[row], variance[row]
        quadratic = sites.intercept[row] + sites.pull[row] * m - 0.5 * sites.weights[row] * (m * m + s)
        assert quadratic == pytest.approx(expected(row, m, s), rel=1e-10)
        step = 1e-4
        by_mean = (expected(row, m + step, s) - expected(row, m - step, s)) / (2.0 * step)
        by_variance = (expected(row, m, s + step * s) - expected(row, m, s - step * s)) / (2.0 * step * s)
        assert sites.pull[row] - sites.weights[row] * m == pytest.approx(by_mean, rel=1e-6)
        assert -0.5 * sites.weights[row] == pytest.approx(by_variance, rel=1e-5)
    assert sites.weights[4] == sites.pull[4] == sites.intercept[4] == sites.response[4] == 0.0


def test_the_ascent_never_lowers_the_objective_even_where_a_full_step_overshoots() -> None:
    """Three cases among 60 people that one variant nearly separates, under a wide prior: full steps alone overshoot."""
    generator = np.random.default_rng(3)
    genotype = generator.normal(size=(60, 1))
    labels = (genotype[:, 0] >= np.sort(genotype[:, 0])[-3]).astype(float)
    start = BernoulliSites.start(labels)
    solve = _dense_step(genotype, 1e4, [])
    accepted: list[float] = []

    def step(sites: BernoulliSites) -> GaussianStep:
        state = solve(sites)
        _new, correction, _pending = sites.updated(state.mean, state.variance)
        accepted.append(state.value + sites.constant() + float(correction.sum()))
        return state

    sites, state, ascent = bernoulli_ascent(step, start, 1e-8)
    assert ascent.bound == max(accepted)
    # The fixed point is L's own: the sites rebuilt at q's moments are the sites q solves.
    rebuilt = BernoulliSites.at(labels, np.ones(60, dtype=bool), state.mean, state.variance)
    np.testing.assert_allclose(sites.weights, rebuilt.weights, rtol=1e-3, atol=1e-6)


def test_the_null_model_is_calibrated_in_the_large_and_near_the_maximum_likelihood_fit() -> None:
    generator = np.random.default_rng(7)
    covariates = np.column_stack([np.ones(8000), generator.normal(size=8000)])
    labels = (generator.random(8000) < expit(-3.5 + 0.8 * covariates[:, 1])).astype(float)
    state, _ascent = fit_binary_covariates(covariates, labels, tolerance=1e-12)
    alpha, covariance = state.detail
    maximum = optimize.minimize(lambda a: -float(np.sum(log_expit((2.0 * labels - 1.0) * (covariates @ a)))), np.zeros(2), method="BFGS").x
    assert np.all(np.abs(alpha - maximum) < 0.2 * np.sqrt(np.diag(covariance)))
    # The flat intercept's stationarity: the predictive's mean is the prevalence with no shift.
    assert np.mean(posterior_predictive_probability(state.mean, state.variance, 0.0)) == pytest.approx(labels.mean(), rel=1e-6)
    assert calibrated_shift(state.mean, state.variance, labels) == pytest.approx(0.0, abs=1e-5)


def test_covariate_evidence_is_the_flat_prior_integral() -> None:
    generator = np.random.default_rng(2)
    covariates = np.column_stack([np.ones(40), generator.normal(size=(40, 2))])
    weights = generator.random(40) + 0.1
    expected = 1.5 * np.log(2.0 * np.pi) - 0.5 * np.linalg.slogdet(covariates.T @ (weights[:, None] * covariates))[1]
    assert covariate_evidence(weights, covariates) == pytest.approx(expected, rel=1e-12)
    # A dependent column adds no dimension (the rank rule).
    dependent = np.column_stack([covariates, covariates[:, 1]])
    singular = np.linalg.svd(np.sqrt(weights)[:, None] * dependent, compute_uv=False)
    assert covariate_evidence(weights, dependent) == pytest.approx(1.5 * np.log(2.0 * np.pi) - float(np.sum(np.log(singular[:3]))), rel=1e-12)


def test_separation_is_found_exactly_and_only_where_it_is() -> None:
    generator = np.random.default_rng(4)
    score = generator.normal(size=5000)
    ones = np.ones(5000)
    mixed = (generator.random(5000) < 0.02).astype(float)
    stratum = (generator.random(5000) < 0.3).astype(float)
    sex_limited = mixed * (1.0 - stratum)
    for covariates, labels in (
        (np.column_stack([ones, score]), (score > 0.0).astype(float)),
        (np.column_stack([ones, stratum]), sex_limited),
        # The same quasi-separation by a covariate in tiny units beside a large one.
        (np.column_stack([ones, 1e6 + 1e3 * score, 1e-9 * stratum]), sex_limited),
    ):
        with pytest.raises(SeparatedLabels):
            assert_no_separation(covariates, labels)
    assert_no_separation(np.column_stack([ones, score, stratum]), mixed)
    # A nearly constant covariate: its direction against the intercept fits every constraint to the solver's tolerance,
    # which was reported as a separation.
    assert_no_separation(np.column_stack([ones, -2.25 + 1e-9 * score]), mixed)
    assert_no_separation(np.column_stack([ones, np.full(5000, -2.25)]), mixed)
    assert_no_separation(np.zeros((5000, 0)), mixed)


def test_ascertainment_moves_the_intercept_by_the_prevalence_logits() -> None:
    """A case-control sample of a logistic population recovers the population intercept after the offset."""
    generator = np.random.default_rng(8)
    score = generator.normal(size=400_000)
    population = (generator.random(score.shape[0]) < expit(-3.0 + score)).astype(float)
    cases = np.flatnonzero(population == 1.0)
    rows = np.concatenate([cases, generator.choice(np.flatnonzero(population == 0.0), size=cases.shape[0], replace=False)])
    intercept, slope = logistic_recalibration_coefficients(score[rows], population[rows])
    standard_error = np.sqrt(4.0 / cases.shape[0])
    assert slope == pytest.approx(1.0, abs=4.0 * standard_error)
    assert intercept + ascertainment_offset(0.5, float(population.mean())) == pytest.approx(-3.0, abs=4.0 * standard_error)
    with pytest.raises(ValueError):
        ascertainment_offset(0.0, 0.1)
    mean, variance = generator.normal(size=2000) - 1.0, generator.random(2000)
    labels = (generator.random(2000) < 0.3).astype(float)
    shift = calibrated_shift(mean, variance, labels)
    assert float(np.mean(posterior_predictive_probability(mean, variance, shift))) == pytest.approx(labels.mean(), abs=1e-12)
    assert calibrated_shift(mean, variance, labels, population_prevalence=0.02) - shift == pytest.approx(logit(0.02) - logit(labels.mean()), rel=1e-12)
