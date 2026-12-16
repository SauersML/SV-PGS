"""The Bernoulli likelihood (``binary_likelihood``) against references that share none of its code: exact posteriors by
two-dimensional integration, adaptive quadrature, and dense algebra. Simulated data only."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pytest
from scipy import integrate, optimize
from scipy.special import expit, log_expit, logit

from sv_pgs.binary_likelihood import (
    BernoulliSites,
    GaussianStep,
    SeparatedLabels,
    SiteAscent,
    _trapezoid_rule,
    ascertainment_offset,
    assert_no_separation,
    bernoulli_ascent,
    covariate_evidence,
    fit_binary_covariates,
    posterior_predictive_probability,
    predictive_intercept_shift,
)
from sv_pgs.held_out_comparison import logistic_recalibration_coefficients
from tests.test_fast_scoring import gamma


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
    """Also where cases are rare, so that every person's weight p (1 - p) is far below the 1/4 of even odds."""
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


def test_the_new_sites_are_the_objectives_slope_at_every_moment_below_no_variance_too() -> None:
    """sum_i [l_i - site_i](m, s) moves with m and s by the difference of the two sites' coefficients, also where s < 0."""
    generator = np.random.default_rng(3)
    count = 60
    labels, rows = (generator.random(count) < 0.2).astype(float), np.ones(count, dtype=bool)
    held = BernoulliSites.at(labels, rows, generator.normal(size=count), generator.random(count))
    mean, variance = generator.normal(-1.0, 1.0, count), generator.uniform(-0.3, 0.6, count)
    new, _correction, gain = held.updated(mean, variance)
    slopes = new.pull - held.pull - (new.weights - held.weights) * mean, -0.5 * (new.weights - held.weights)
    assert gain >= 0.0
    for part, slope in enumerate(slopes):
        ends = []
        for step in (1e-5, -1e-5):
            moments = [mean.copy(), variance.copy()]
            moments[part] += step
            ends.append(held.updated(*moments)[1])
        np.testing.assert_allclose((ends[0] - ends[1]) / 2e-5, slope, atol=1e-8)


def test_the_ascent_converges_where_full_steps_lower_the_objective() -> None:
    """Three cases among 60 people that one variant nearly separates, under a wide prior."""
    generator = np.random.default_rng(3)
    genotype = generator.normal(size=(60, 1))
    labels = (genotype[:, 0] >= np.sort(genotype[:, 0])[-3]).astype(float)
    solve = _dense_step(genotype, 1e4, [])

    def objective(sites: BernoulliSites, state: GaussianStep) -> tuple[BernoulliSites, float]:
        proposal, correction, _pending = sites.updated(state.mean, state.variance)
        return proposal, state.value + sites.constant() + float(correction.sum())

    sites, undamped = BernoulliSites.start(labels), []
    for _ in range(20):
        sites, value = objective(sites, solve(sites))
        undamped.append(value)
    assert min(np.diff(undamped)) < -1e-3
    sites, state, ascent = bernoulli_ascent(solve, BernoulliSites.start(labels), 1e-8)
    assert ascent.bound == pytest.approx(objective(sites, state)[1], abs=1e-9)
    assert ascent.bound >= max(undamped) - 1e-8
    # The fixed point is L's own: the sites rebuilt at q's moments are the sites q solves.
    rebuilt = BernoulliSites.at(labels, np.ones(60, dtype=bool), state.mean, state.variance)
    np.testing.assert_allclose(sites.weights, rebuilt.weights, rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize("seed", range(5))
def test_the_ascent_ends_at_the_same_sites_where_its_value_is_known_only_roughly(seed: int) -> None:
    """Each solve's value errs by up to its rounding, which is far above what the last steps gain."""
    generator = np.random.default_rng(seed)
    genotypes = generator.normal(size=(200, 5))
    labels = (generator.random(200) < expit(-2.0 + genotypes @ np.full(5, 0.5))).astype(float)
    exactly, rounding = _dense_step(genotypes, 1.0, []), 1e-3
    roughly = lambda sites: exactly(sites)._replace(value=exactly(sites).value + generator.uniform(-0.5, 0.5) * rounding, rounding=rounding)
    sites, _state, ascent = bernoulli_ascent(exactly, BernoulliSites.start(labels), 1e-10)
    found, _state, rough = bernoulli_ascent(roughly, BernoulliSites.start(labels), 1e-7)
    assert abs(rough.bound - ascent.bound) <= rounding and rough.pending <= 1e-6
    np.testing.assert_allclose(found.weights, sites.weights, rtol=1e-3)


@pytest.mark.parametrize("error", [0.0, 0.03])
@pytest.mark.parametrize("seed", range(5))
def test_the_ascent_does_not_take_a_slow_direction_for_finished(seed: int, error: float) -> None:
    """L = -sum_i c_i x_i^2 / 2 with c = (1, .01), its slope seen with a relative ``error``: the first step ends the first direction and
    measures c = 1, and from there on every step gains less than the value resolves, with a tenth of a nat left in the second."""
    generator, bend = np.random.default_rng(seed), np.array([1.0, 0.01])
    rounding = 0.5 / 64

    def height(point: np.ndarray) -> float:
        return -0.5 * float(bend @ np.square(point))

    class Quadratic(NamedTuple):
        point: np.ndarray
        value: float

        def updated(self, _mean: np.ndarray, _variance: np.ndarray) -> tuple["Quadratic", np.ndarray, float]:
            slope = -bend * self.point * (1.0 + error * generator.normal(size=2))
            return Quadratic(self.point + slope, np.nan), np.array([height(self.point) - self.value]), 0.5 * float(slope @ slope)

        def toward(self, other: "Quadratic", _correction: np.ndarray, length: float) -> "Quadratic":
            step = length * (other.point - self.point)
            return Quadratic(self.point + step, height(self.point) + 0.5 * float(step @ step))

    start = np.sqrt(2.0 * np.array([1.0, 0.1]) / bend)
    sites, ascent = Quadratic(start, height(start)), SiteAscent(rounding**2)
    while (following := ascent.advance(sites, sites.value, rounding, (start, start), 0.0, lambda: None, lambda _state: None)) is not None:
        sites = following
    assert ascent.pending >= -height(sites.point) * (1.0 - 1e-6)
    assert error or ascent.pending <= rounding**2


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
    assert predictive_intercept_shift(state.mean, state.variance, labels) == pytest.approx(0.0, abs=1e-5)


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
        # The same quasi-separation by a covariate in small units beside a large one, still above the fit's rank rule.
        (np.column_stack([ones, 1e6 + 1e3 * score, 1e-3 * stratum]), sex_limited),
    ):
        with pytest.raises(SeparatedLabels):
            assert_no_separation(covariates, labels)
    assert_no_separation(np.column_stack([ones, score, stratum]), mixed)
    # A nearly constant covariate: its direction against the intercept fits every constraint to the solver's tolerance.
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


def exact_predictive(eta: float, variance: float) -> tuple[float, float]:
    """E[sigmoid(eta + sqrt(v) Z)] by adaptive quadrature over |z| <= 40 (the mass beyond is below 1e-340),
    split at the sigmoid's transition z = -eta / sqrt(v), with quad's error estimate."""
    spread = float(np.sqrt(variance))

    def integrand(standard_normal: float) -> float:
        return expit(eta + spread * standard_normal) * np.exp(-0.5 * standard_normal**2) / np.sqrt(2.0 * np.pi)

    breaks = [-40.0, 40.0] + ([float(np.clip(-eta / spread, -40.0, 40.0))] if spread > 0.0 else [])
    breaks = sorted(set(breaks))
    value = error = 0.0
    for low, high in zip(breaks[:-1], breaks[1:]):
        part, part_error = integrate.quad(integrand, low, high, epsabs=np.finfo(np.float64).eps, epsrel=0.0, limit=1000)
        value, error = value + part, error + part_error
    return value, error


def predictive_error_bound(variance: np.ndarray) -> np.ndarray:
    """2 eps of quadrature and truncation (see _trapezoid_rule), plus the rounding of a sum of 2K + 1
    terms of a few roundings each, all of total mass at most 1."""
    _step, half_width = _trapezoid_rule(np.asarray(variance, dtype=np.float64))
    return 2.0 * np.finfo(np.float64).eps + np.array([gamma(2 * int(width) + 9) for width in np.atleast_1d(half_width)])


def test_the_predictive_is_the_logistic_normal_integral_at_every_variance():
    linear_predictor = np.array([-4.0, -1.3, 0.0, 0.7, 3.2, -2.5, -3.0, 0.3, 2.0, -0.7])
    for variance_value in (0.0, 0.01, 0.5, 1.7, 4.0, 5.0, 30.0, 1e4):
        variance = np.full(linear_predictor.shape, variance_value)
        probability = posterior_predictive_probability(linear_predictor, variance, 0.25)
        bound = predictive_error_bound(variance)
        for eta, value, entry_bound in zip(linear_predictor + 0.25, probability, bound, strict=True):
            exact, quadrature_error = exact_predictive(float(eta), variance_value)
            assert abs(value - exact) <= entry_bound + quadrature_error


def test_the_predictive_completes_for_single_draw_variances_and_refuses_nan():
    random_generator = np.random.default_rng(12)
    linear_predictor = random_generator.normal(-1.5, 1.0, size=100_000)
    variance = 0.25 * random_generator.chisquare(1, size=100_000)
    probability = posterior_predictive_probability(linear_predictor, variance, 0.0)
    assert probability.shape == linear_predictor.shape
    assert np.all(np.isfinite(probability)) and np.all((probability > 0.0) & (probability < 1.0))
    with pytest.raises(ValueError, match="not finite"):
        posterior_predictive_probability(np.array([0.0, np.nan]), np.array([1.0, 1.0]), 0.0)


def test_predictive_intercept_shift_anchors_the_damped_mean_on_the_prevalence():
    random_generator = np.random.default_rng(6)
    linear_predictor = random_generator.normal(-1.5, 1.0, size=2000)
    variance = random_generator.uniform(0.0, 2.0, size=2000)
    targets = random_generator.binomial(1, 0.2, size=2000).astype(np.float64)

    shift = predictive_intercept_shift(linear_predictor, variance, targets)
    probability = posterior_predictive_probability(linear_predictor, variance, shift)

    # brentq resolves the shift to xtol + rtol |shift|, and sigmoid' <= 1/4 carries that to the mean
    eps = np.finfo(np.float64).eps
    prevalence = float(np.mean(targets))
    resolution = 4.0 * eps * min(prevalence, 1.0 - prevalence) + 4.0 * eps * abs(shift)
    bound = 0.25 * resolution + float(np.max(predictive_error_bound(variance))) + gamma(2000)
    assert abs(float(np.mean(probability)) - prevalence) <= bound


def test_predictive_intercept_shift_needs_cases_and_controls():
    with pytest.raises(ValueError, match="both cases and controls"):
        predictive_intercept_shift(np.zeros(4), np.zeros(4), np.zeros(4))
