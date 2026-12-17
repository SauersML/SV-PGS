"""The Bernoulli likelihood (``binary_likelihood``) against references that share none of its code: exact posteriors by
two-dimensional integration, adaptive quadrature, and dense algebra. Simulated data only."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import integrate, optimize, stats
from scipy.special import expit, log_expit, logit

from sv_pgs import binary_likelihood
from sv_pgs.binary_likelihood import (
    LOGISTIC_VARIANCE,
    SiteAscent,
    BernoulliSites,
    GaussianStep,
    OneLabel,
    _trapezoid_rule,
    bernoulli_ascent,
    covariate_evidence,
    fit_binary_covariates,
    logistic_expectations,
    normal_expectation,
    posterior_predictive_probability,
    predictive_intercept_shift,
)
from tests.test_fast_scoring import gamma


def _weak_prior(labels: np.ndarray, center, spread=0.0):
    """What the likelihood's weak prior expects a row at these moments to add, ``labels`` the training rows'."""
    return -0.5 * ((center - logit(labels.mean())) ** 2 + spread) / (labels.size * LOGISTIC_VARIANCE)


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
    """(log evidence, E beta, sd beta) of the logistic model with a flat intercept, beta ~ N(0, variance) and the weak prior, on a grid."""
    levels, index = np.unique(genotype, return_inverse=True)
    counts, cases = np.bincount(index).astype(float), np.bincount(index, weights=labels)
    features = np.column_stack([np.ones(levels.shape[0]), levels])
    prior = np.diag([0.0, 1.0 / variance])

    def negative(point: np.ndarray) -> float:
        eta = features @ point
        return -float(cases @ eta + counts @ (log_expit(-eta) + _weak_prior(labels, eta))) + 0.5 * point[1] ** 2 / variance

    peak = optimize.minimize(negative, np.array([logit(labels.mean()), 0.0]), method="BFGS").x
    chance = expit(features @ peak)
    root = np.linalg.cholesky(np.linalg.inv(features.T @ ((counts * chance * (1.0 - chance))[:, None] * features) + prior))
    axis = np.linspace(-9.0, 9.0, 241)
    offsets = np.array(np.meshgrid(axis, axis, indexing="ij")).reshape(2, -1)
    points = peak[:, None] + root @ offsets
    eta = features @ points
    log_density = cases @ eta + counts @ (log_expit(-eta) + _weak_prior(labels, eta)) - 0.5 * points[1] ** 2 / variance - 0.5 * np.log(2.0 * np.pi * variance)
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
        )[0] + _weak_prior(labels[training], center, spread)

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


def test_a_case_and_a_control_far_out_on_their_own_sides_have_mirrored_sites() -> None:
    """At a predictor of 45 the chance of the other label is e^-45, far below the rounding of 1 less the chance of a case's own. At even
    odds the weak prior adds to the weights alone."""
    sites = BernoulliSites.at(np.array([1.0, 0.0]), np.ones(2, dtype=bool), np.array([45.0, -45.0]), np.zeros(2))
    np.testing.assert_allclose(sites.pull, np.exp(-45.0) * np.array([46.0, -46.0]), rtol=1e-12)
    np.testing.assert_allclose(sites.intercept, np.exp(-45.0) * (0.5 * 45.0**2 - 46.0 * 45.0 - 1.0), rtol=1e-12)
    np.testing.assert_allclose(sites.weights, 0.5 / LOGISTIC_VARIANCE, rtol=1e-12)


@pytest.mark.parametrize("cases", [1, 20, 1000, 1999])
def test_the_start_is_a_bound_that_touches_the_likelihood_at_the_prevalence(cases: int) -> None:
    labels = (np.arange(2000) < cases).astype(float)
    sites, null, line = BernoulliSites.start(labels), logit(cases / 2000), np.linspace(-60.0, 60.0, 4001)
    assert np.ptp(sites.weights) == 0.0
    for row in (0, 1999):
        sign = 2.0 * labels[row] - 1.0

        def quadratic(eta):
            return sites.intercept[row] + sites.pull[row] * eta - 0.5 * sites.weights[row] * eta * eta

        assert np.all(quadratic(line) <= log_expit(sign * line) + _weak_prior(labels, line) + 1e-12 * (1.0 + sites.weights[row] * line * line))
        assert quadratic(null) == pytest.approx(log_expit(sign * null), rel=1e-12, abs=1e-12)
        assert sites.pull[row] - sites.weights[row] * null == pytest.approx(sign * expit(-sign * null), rel=1e-9)


def test_the_sites_below_the_likelihood_stay_below_it_and_under_its_expectation() -> None:
    labels, training = np.array([1.0, 0.0, 1.0, 0.0, 1.0, np.nan]), np.array([True, True, True, True, True, False])
    mean, variance = np.array([0.0, 1e-5, -8.0, 3.0, -2e4, 1.0]), np.array([0.0, 0.0, 9.0, 1e3, 1e8, 1.0])
    lower, tangent = BernoulliSites.below(labels, training, mean, variance), BernoulliSites.at(labels, training, mean, variance)
    line = np.concatenate([np.linspace(-60.0, 60.0, 2001), [-3e4, -900.0, 900.0, 3e4]])

    def quadratic(sites, row, first, second):
        return sites.intercept[row] + sites.pull[row] * first - 0.5 * sites.weights[row] * second

    for row in range(5):
        slack = 1e-12 * (1.0 + np.abs(line) + lower.weights[row] * line**2 + abs(lower.intercept[row]))
        assert np.all(quadratic(lower, row, line, line**2) <= log_expit((2.0 * labels[row] - 1.0) * line) + _weak_prior(labels[training], line) + slack)
        # ``at`` holds the expected log likelihood itself at the moments.
        second = mean[row] ** 2 + variance[row]
        expected = quadratic(tangent, row, mean[row], second)
        assert quadratic(lower, row, mean[row], second) <= expected + 1e-9 * (1.0 + abs(expected))
    assert lower.weights[5] == lower.pull[5] == lower.intercept[5] == 0.0


def test_the_first_solve_cannot_end_below_the_null_where_a_case_alone_carries_a_variant() -> None:
    """20 cases among 2,000 people, each with a variant of its own, under a wide prior. From the likelihood's own curvature at the
    prevalence (the start until December 2026) the first solve ends below the null, with effects of 50 on the log odds."""
    labels = (np.arange(2000) < 20).astype(float)
    genotypes = np.zeros((2000, 20))
    genotypes[np.arange(20), np.arange(20)] = 1.0
    everyone, prevalence = np.ones(2000, dtype=bool), labels.mean()
    null = float(np.sum(labels * np.log(prevalence) + (1.0 - labels) * np.log1p(-prevalence)))

    def after(sites: BernoulliSites) -> tuple[float, np.ndarray]:
        state = _dense_step(genotypes, 100.0, [])(sites)
        reached = BernoulliSites.at(labels, everyone, state.mean, state.variance)
        likelihood = reached.intercept + reached.pull * state.mean - 0.5 * reached.weights * (state.mean**2 + state.variance)
        effects, spread = state.detail[0][1:], np.diag(state.detail[1])[1:]
        return float(likelihood.sum() - 0.5 * np.sum((effects**2 + spread) / 100.0 - 1.0 - np.log(spread / 100.0))), effects

    objective, effects = after(BernoulliSites.start(labels))
    assert objective > null and np.abs(effects).max() < 10.0
    objective, effects = after(BernoulliSites.at(labels, everyone, np.full(2000, logit(prevalence)), np.zeros(2000)))
    assert objective < null and np.abs(effects).max() > 40.0


def test_the_ascent_converges_where_full_steps_lower_the_objective() -> None:
    """The three cases among 3,000 people and one other person carry a variant, under a wide prior. The first solve puts the carriers'
    predictors near 750. There the likelihood has no curvature and only the weak prior holds the other one's slope, so the next lands near -1,750."""
    labels, everybody = np.zeros(3_000), np.ones(3_000, dtype=bool)
    labels[:3] = 1.0
    solve = _dense_step((np.arange(3_000) < 4).astype(float)[:, None], 1e6, [])

    def objective(sites: BernoulliSites, state: GaussianStep) -> tuple[BernoulliSites, float]:
        proposal, correction, _pending = sites.updated(state.mean, state.variance)
        return proposal, state.value + sites.constant() + float(correction.sum())

    # From the likelihood's own curvature at the prevalence, which bounds nothing.
    tangent = BernoulliSites.at(labels, everybody, np.full(3_000, logit(labels.mean())), np.zeros(3_000))
    sites, undamped = tangent, []
    for _ in range(20):
        sites, value = objective(sites, solve(sites))
        undamped.append(value)
    assert min(np.diff(undamped)) < -1e-3
    from_the_bound = bernoulli_ascent(solve, BernoulliSites.start(labels), 1e-8)[2].bound
    sites, state, ascent = bernoulli_ascent(solve, tangent, 1e-8)
    assert from_the_bound == pytest.approx(ascent.bound, abs=1e-6)
    assert ascent.bound == pytest.approx(objective(sites, state)[1], abs=1e-9)
    assert ascent.bound >= max(undamped) - 1e-8
    # The fixed point is L's own: the sites rebuilt at q's moments are the sites q solves.
    rebuilt = BernoulliSites.at(labels, everybody, state.mean, state.variance)
    np.testing.assert_allclose(sites.weights, rebuilt.weights, rtol=1e-3, atol=1e-6)


def test_the_ascent_goes_on_where_a_full_step_leaves_the_likelihood_no_curvature() -> None:
    """Three cases among 3,000 people, all the carriers of one variant among them, under a wide prior. From the likelihood's own curvature at
    everybody's risk, which bounds nothing, the first solve puts the cases' predictors near 1,000."""
    labels, everybody = np.zeros(3_000), np.ones(3_000, dtype=bool)
    labels[:3] = 1.0
    solve = _dense_step(labels[:, None], 1e6, [])
    start = BernoulliSites.at(labels, everybody, np.full(3_000, logit(labels.mean())), np.zeros(3_000))
    first = solve(start)
    np.testing.assert_allclose(start.updated(first.mean, first.variance)[0].weights[:3], 1.0 / (3_000 * LOGISTIC_VARIANCE), rtol=1e-9)
    sites, state, ascent = bernoulli_ascent(solve, start, 1e-8)
    assert np.all(np.isfinite(state.mean)) and np.isfinite(ascent.bound)
    rebuilt = BernoulliSites.at(labels, everybody, state.mean, state.variance)
    np.testing.assert_allclose(sites.weights, rebuilt.weights, rtol=1e-2, atol=1e-6)
    # Nobody gains from a bound below the one at no effect.
    assert ascent.bound >= bernoulli_ascent(_dense_step(labels[:, None], 1e-6, []), start, 1e-8)[2].bound


EARLY_TOLERANCE = 1e-2


def _ascents_with_early_ends() -> tuple[float, list[SiteAscent | None]]:
    """The maximum of the same three cases, and for each of 20 seeds the ascent, None without an end after 200 solves, by a solver whose value is up to
    ``remaining`` below its maximum, by another amount at each solve, and which goes on until that is enough, as sweeps do."""
    generator = np.random.default_rng(3)
    genotype = generator.normal(size=(60, 1))
    labels = (genotype[:, 0] >= np.sort(genotype[:, 0])[-3]).astype(float)
    solve, ended = _dense_step(genotype, 1e4, []), []
    for seed in range(20):
        short, ascent, sites = np.random.default_rng(seed), SiteAscent(EARLY_TOLERANCE), BernoulliSites.start(labels)
        for _solve in range(200):
            state, remaining = solve(sites), 0.5 * EARLY_TOLERANCE * short.random()
            while not ascent.enough(state.value + sites.constant() - remaining, remaining, 1e-9, np.inf):
                remaining *= 0.5
            following = ascent.advance(
                sites, state.value + sites.constant() - remaining, 1e-9, (state.mean, state.variance), remaining, lambda: None, lambda _state: None, None,
            )
            if following is None:
                break
            sites = following
        ended.append(ascent if following is None else None)
    return bernoulli_ascent(solve, BernoulliSites.start(labels), 1e-8)[2].bound, ended


def test_a_solver_that_stops_early_does_not_shorten_the_steps_for_ever() -> None:
    maximum, ended = _ascents_with_early_ends()
    assert None not in ended
    assert all(ascent.bound <= maximum + 1e-8 for ascent in ended)


def test_a_solver_that_stops_early_ends_near_the_maximum() -> None:
    maximum, ended = _ascents_with_early_ends()
    assert all(ascent.bound >= maximum - 5.0 * EARLY_TOLERANCE for ascent in ended if ascent is not None)


def test_a_solve_at_its_maximum_ends_whatever_the_last_one_s_rate() -> None:
    """A rate of one says that steps take nothing of what is left; at the maximum no step can show another."""
    generator = np.random.default_rng(3)
    genotype = generator.normal(size=(60, 1))
    labels = (genotype[:, 0] >= np.sort(genotype[:, 0])[-3]).astype(float)
    solve = _dense_step(genotype, 1e4, [])
    sites, state, reached = bernoulli_ascent(solve, BernoulliSites.start(labels), 1e-12)
    ascent = SiteAscent(1e-8, rate=1.0)
    for _solve in range(60):
        state = solve(sites)
        value, rounding = state.value + sites.constant(), state.rounding + sites.rounding()
        following = ascent.advance(sites, value, rounding, (state.mean, state.variance), 0.0, lambda: None, lambda _state: None, None)
        if following is None:
            break
        sites = following
    assert following is None
    assert ascent.bound == pytest.approx(reached.bound, abs=1e-9)


def test_the_null_model_is_calibrated_in_the_large_and_near_the_maximum_likelihood_fit() -> None:
    generator = np.random.default_rng(7)
    covariates = np.column_stack([np.ones(8000), generator.normal(size=8000)])
    labels = (generator.random(8000) < expit(-3.5 + 0.8 * covariates[:, 1])).astype(float)
    state, _ascent = fit_binary_covariates(covariates, labels, tolerance=1e-12)
    alpha, covariance = state.detail
    maximum = optimize.minimize(lambda a: -float(np.sum(log_expit((2.0 * labels - 1.0) * (covariates @ a)))), np.zeros(2), method="BFGS").x
    assert np.all(np.abs(alpha - maximum) < 0.2 * np.sqrt(np.diag(covariance)))
    # The intercept's stationarity: the predictive's mean is the prevalence but for the weak prior's pull, and next to no shift is needed.
    pull = np.mean(state.mean - logit(labels.mean())) / (8000 * LOGISTIC_VARIANCE)
    assert labels.mean() - np.mean(posterior_predictive_probability(state.mean, state.variance, 0.0)) == pytest.approx(pull, rel=1e-3)
    assert predictive_intercept_shift(state.mean, state.variance, labels) == pytest.approx(0.0, abs=1e-3)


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


@pytest.mark.parametrize("cases", [1, 3, 10, 40])
def test_cases_that_all_share_a_covariate_s_value_have_the_exact_posterior_s_risks(cases: int) -> None:
    """2,000 people in two halves, every case in the first. The fit's mean risk in each half is the exact posterior's, by integration over both
    halves' log odds under the module's weak prior, within a third for the half without a case and a twentieth for the other."""
    labels, half = (np.arange(2000) < cases).astype(float), (np.arange(2000) < 1000).astype(float)
    state, _ascent = fit_binary_covariates(np.column_stack([np.ones(2000), half]), labels, tolerance=1e-10)
    risks = posterior_predictive_probability(state.mean, state.variance, 0.0)
    level, line = logit(labels.mean()), np.linspace(-60.0, 20.0, 400_001)
    for people, own in ((slice(0, 1000), cases), (slice(1000, 2000), 0)):
        log_density = own * line - 1000 * np.logaddexp(0.0, line) - 0.5 * 1000 * (line - level) ** 2 / (2000 * LOGISTIC_VARIANCE)
        density = np.exp(log_density - log_density.max())
        exact = float(density @ expit(line) / density.sum())
        assert np.ptp(risks[people]) < 1e-12 and risks[people][0] == pytest.approx(exact, rel=0.05 if own else 1.0 / 3.0)
    assert risks[-1] > 0.02 / 1000  # not a risk of nothing, for want of a case


def test_labels_that_a_line_separates_have_a_fit_and_labels_all_the_same_have_none() -> None:
    generator = np.random.default_rng(4)
    score, ones = generator.normal(size=5000), np.ones(5000)
    for covariates in (np.column_stack([ones, score]), np.column_stack([ones, 1e6 + 1e3 * score, 1e-3 * score**2])):
        state, ascent = fit_binary_covariates(covariates, (score > 0.0).astype(float), tolerance=1e-6)
        assert np.isfinite(ascent.bound) and np.corrcoef(state.mean, score)[0, 1] > 0.99
    for labels in (np.zeros(5000), ones):
        with pytest.raises(OneLabel):
            fit_binary_covariates(np.column_stack([ones, score]), labels, tolerance=1e-6)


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


@pytest.mark.parametrize("spread", [0.5, 3.0, 8.0, 10.0, 12.0, 38.0, 75.0, 76.0, 200.0])
def test_wide_and_narrow_predictors_have_the_same_expectations(spread: float) -> None:
    """The three expectations against an adaptive integral over the logistic law, E sigmoid' to its own size."""
    centers = np.array([-0.5, -0.45, -0.1, 0.0, 0.3, 0.5]) * min(spread * spread, 12.0 * spread)
    found = logistic_expectations(centers, np.full(centers.shape, spread * spread))
    for center, (chance, weight, softplus) in zip(centers, found.T):
        def over_the_logistic(term, absolute: float = 1e-14) -> float:
            return integrate.quad(
                lambda u: np.exp(log_expit(u) + log_expit(-u)) * term((center - u) / spread), -80.0, 80.0, points=[-20.0, 0.0, 20.0], limit=2000, epsabs=absolute, epsrel=1e-11,
            )[0]

        assert chance == pytest.approx(over_the_logistic(stats.norm.cdf), rel=1e-9, abs=1e-14)
        assert weight == pytest.approx(over_the_logistic(stats.norm.pdf, 0.0) / spread, rel=1e-9)
        assert softplus == pytest.approx(spread * over_the_logistic(lambda t: t * stats.norm.cdf(t) + stats.norm.pdf(t)), rel=1e-9, abs=1e-13 * (1.0 + spread + abs(center)))


def test_no_chance_is_above_one() -> None:
    """Of a predictor far above 0 the nodes' weights are all that is left, and they add up to 1 only to their rounding: a chance a
    little above 1 has a negative variance, and one such person ended the scores of everybody."""
    mean, variance = (grid.ravel() for grid in np.meshgrid(np.linspace(30.0, 200.0, 35), np.linspace(0.0, 40.0, 401)))
    chance = posterior_predictive_probability(mean, variance, 0.0)
    assert np.all((chance > 0.999) & (chance <= 1.0))


def test_an_enormous_uncertainty_takes_no_longer_than_a_wide_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """At a standard deviation of 1e8 the rule over the normal law has 3e9 nodes: a fit with 1 % cases stood in it for 53 minutes."""
    evaluated = []

    def counted(function, mean, variance):
        evaluated.append(int(_trapezoid_rule(variance)[1].max(initial=0)))
        return normal_expectation(function, mean, variance)

    monkeypatch.setattr(binary_likelihood, "normal_expectation", counted)
    mean, variance = np.array([-1e8, -900.0, -4.6, 0.0, 30.0, 1e8]), np.array([1e16, 1.0, 1e300, 1e16, 9.0, 1e16])
    chance, weight, _softplus = logistic_expectations(mean, variance)
    assert max(evaluated) < 1200 and np.all(np.isfinite(chance)) and np.all((chance >= 0.0) & (chance <= 1.0))
    # So wide a normal law is flat over the logistic one: E sigmoid' is its density at 0.
    np.testing.assert_allclose(weight[[0, 3, 5]], stats.norm.pdf([-1.0, 0.0, 1.0]) / 1e8, rtol=1e-7)
    np.testing.assert_allclose(chance[[0, 3, 5]], stats.norm.cdf([-1.0, 0.0, 1.0]), rtol=1e-7)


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
