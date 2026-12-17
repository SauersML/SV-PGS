"""phenotype_measurement: the exact level quadrature against brute force and closed forms, Louis' information,
the evidence, and gross errors, on simulated people."""
from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import textwrap
import warnings

import numba
import numpy as np
import pytest
from scipy import integrate
from scipy.special import logsumexp
from scipy.stats import multivariate_normal, norm
from threadpoolctl import threadpool_info, threadpool_limits

from all_of_us import phenotype_measurement
from all_of_us.phenotype_measurement import (
    EVIDENCE_TOLERANCE,
    LevelGrid,
    LevelPosterior,
    Occasions,
    PastMemoryBudget,
    _Model,
    _density_prior,
    _interpolate,
    _log_moduli,
    _noise_tables,
    _separated,
    box_cox,
    bracketed_maximum,
    fit_occasion_model,
    laplace_evidence,
    level_posterior,
    person_tolerance,
)
from sv_pgs.scale_mixture_ep import MixtureHyperparameters, ScaleMixturePrior, class_log_density, halved_lattice, spacing_bound
from tests.oracles import fit_at_exponent, level_posterior_at
from tests.phenotype_bounds import rounding_gamma, sampling_bound, variance_component_standard_errors

# Below every node's own share: exp of this is eps^2, so an absent node moves no moment at double precision.
_ABSENT = -2.0 * np.log(1.0 / np.finfo(np.float64).eps)


# The tables follow log f to half of double precision times this, or its rounding: below what second differences see.
_DIFFERENCED_TOLERANCE = 1e-6


def _as_recorded(person_index: np.ndarray, values: np.ndarray, design: np.ndarray) -> Occasions:
    """Occasions whose readings are their recorded values."""
    return Occasions(person_index=person_index, values=values, design=design, recorded=values, slopes=np.ones_like(values))


def _posterior(residuals: np.ndarray, *arguments) -> LevelPosterior:
    """``level_posterior`` for people with equally many occasions, a row each."""
    persons, occasions = residuals.shape
    return level_posterior(residuals.ravel(), occasions * np.arange(persons + 1), *arguments)


def _lattice(floor_variance: float, top_variance: float, count: int, occasions: int) -> ScaleMixturePrior:
    nodes = np.linspace(np.log(floor_variance), np.log(top_variance), count)
    return _density_prior(nodes, float(nodes[-1]), occasions)


def _density(prior: ScaleMixturePrior, masses: dict[int, float]) -> MixtureHyperparameters:
    """Hyperparameters whose lattice masses are ``masses`` (node -> mass) and absent elsewhere."""
    log_density = np.full(prior.grid_size, _ABSENT)
    for node, mass in masses.items():
        log_density[node] = np.log(mass)
    mapping = prior.coefficient_map[: prior.grid_size]
    coefficients = np.linalg.lstsq(mapping, log_density - log_density.mean(), rcond=None)[0]
    return MixtureHyperparameters(coefficients=coefficients, log_smoothing=np.zeros(len(prior.smoothing_blocks)))


def _node(prior: ScaleMixturePrior, variance: float) -> int:
    return int(np.argmin(np.abs(prior.log_variance_grid - np.log(variance))))


def _brute(residuals: np.ndarray, level_variance: float, masses: np.ndarray, variances: np.ndarray):
    """(log L, E[T], E[T^2]) by adaptive quadrature, and its own estimate of each moment's error."""

    def integrand(level: float, power: int) -> float:
        log_occasions = [logsumexp(np.log(masses) + norm.logpdf(residual - level, scale=np.sqrt(variances))) for residual in residuals]
        return level**power * float(np.exp(norm.logpdf(level, scale=np.sqrt(level_variance)) + np.sum(log_occasions)))

    results = [_integral(integrand, power, residuals) for power in (0, 1, 2)]
    (total, first, second), (total_error, first_error, second_error) = zip(*results)
    mean = first / total
    return (
        np.log(total), mean, second / total,
        np.array([total_error / total, (first_error + abs(mean) * total_error) / total, (second_error + second / total * total_error) / total]),
    )


def _moment_errors(tolerance: float, mean, second):
    """Bounds on the errors of E[T], E[T^2] and Var(T) when L, the integral of |T| F and that of T^2 F each have
    relative error at most ``tolerance``: E|T| <= |E T| + sd, and a ratio (I + d) / (L + e) moves by at most
    tolerance (|I| / L + |I| / L) / (1 - tolerance)."""
    scale = abs(mean) + np.sqrt(second - mean * mean)
    first_error = 2.0 * tolerance / (1.0 - tolerance) * scale
    second_error = 2.0 * tolerance / (1.0 - tolerance) * second
    return first_error, second_error, second_error + (2.0 * abs(mean) + first_error) * first_error


def test_box_cox_touches_the_reading_at_the_geometric_mean_whatever_the_exponent():
    values = np.geomspace(0.01, 1000.0, 201)
    centre = 100  # the geometric mean is the middle reading
    rounding = 2.0 * rounding_gamma(8)
    for exponent in (-0.5, 0.0, 0.5, 1.0, 2.0):
        transformed, log_jacobian = box_cox(values, exponent)
        assert np.all(np.diff(transformed) > 0.0)
        np.testing.assert_allclose(log_jacobian, (exponent - 1.0) * np.log(values / values[centre]), rtol=0.0, atol=rounding * np.log(1e5))
        assert transformed[centre] == pytest.approx(values[centre], rel=rounding * np.log(1e5))
        # Its slope there is 1, by a central difference in log y (the two neighbours leave the geometric mean in place).
        step = 1e-4
        above, below = box_cox(np.append(values, values[centre] * np.exp([step, -step])), exponent)[0][-2:]
        assert (above - below) / (2.0 * step * values[centre]) == pytest.approx(1.0, abs=step)
    np.testing.assert_allclose(box_cox(values, 1.0)[0], values, rtol=rounding * np.log(1e5))
    # Readings within 2 % of 90 leave the exponent free over tens: their powers of 90 squared would overflow.
    assert np.ptp(box_cox(np.linspace(88.0, 92.0, 9), 90.0)[0]) < 1e3


@pytest.mark.parametrize(
    "residuals",
    [
        [1.3, 48.0],  # one gross reading
        [3.0, 3.0],  # a duplicated pair: the integrand spikes at the shared value
        [0.4, -1.1, 2.0, 3.0, 3.0, 55.0],  # six occasions with a duplicate and a gross reading
    ],
)
def test_the_certified_quadrature_matches_brute_force(residuals):
    prior = _lattice(1.0 / 12.0, 5000.0, 40, 2)
    hyperparameters = _density(prior, {_node(prior, 1.0): 0.9, _node(prior, 1.0 / 12.0): 0.05, _node(prior, 2500.0): 0.05})
    masses = np.exp(class_log_density(prior, hyperparameters.coefficients)[0])
    variances = np.exp(prior.log_variance_grid)
    level_variance, tolerance = 4.0, person_tolerance(50_000)
    residual_array = np.array([residuals])
    posterior = _posterior(residual_array, level_variance, np.log(masses), variances, tolerance, None, True)
    log_likelihood, mean, second, brute_error = _brute(residual_array[0], level_variance, masses, variances)
    first_error, second_error, _variance_error = _moment_errors(tolerance, mean, second)
    # The certificate bounds L's relative error by the tolerance; the brute force adds its own error estimate.
    assert abs(posterior.log_likelihood[0] - log_likelihood) <= -np.log1p(-tolerance) + brute_error[0]
    assert abs(posterior.level_mean[0] - mean) <= first_error + brute_error[1]
    assert abs(posterior.level_second_moment[0] - second) <= second_error + brute_error[2]


@pytest.mark.parametrize("masses, variances", [([1.0 - 1e-6, 1e-6], [1.0, 1e6]), ([0.2, 0.5, 0.3], [0.01, 1.0, 1.5])])
def test_the_tables_give_the_components_sums_of_any_residual(masses, variances):
    # The first pair's shares switch within a hundredth of a residual's size, where log f alone turns more gently.
    masses, variances, tolerance = np.array(masses), np.array(variances), 1e-11
    tables = _noise_tables(np.log(masses), variances, 5000.0, np.array([0.0, 0.1]), tolerance, True)
    residuals = np.concatenate([np.random.default_rng(9).uniform(-12.0, 12.0, 4000), np.random.default_rng(10).uniform(-5000.0, 5000.0, 1000)])

    def looked_up(table: np.ndarray) -> np.ndarray:
        values = np.empty_like(residuals)
        _interpolate(residuals, tables.scale, tables.cells_per_unit, np.ascontiguousarray(table), values)
        return values

    terms = np.log(masses) + norm.logpdf(residuals[:, None], scale=np.sqrt(variances))
    log_density = logsumexp(terms, axis=1)
    shares = np.exp(terms - log_density[:, None])
    halves = 0.5 * np.square(residuals)[:, None] / variances
    np.testing.assert_allclose(looked_up(tables.log_density), log_density, rtol=1e-14, atol=2.0 * tolerance)
    for component in range(masses.size):
        np.testing.assert_allclose(looked_up(tables.probabilities[..., component]), shares[:, component], rtol=0.0, atol=2.0 * tolerance)
    np.testing.assert_allclose(looked_up(tables.precision), shares @ (1.0 / variances), rtol=0.0, atol=3.0 * tolerance / variances[0])
    score = np.sum(shares * halves, axis=1)
    # Var(e^2 / (2 s)) sums terms as large as the square of the largest, which bounds its rounding and the shares' error.
    scale = 1.0 + np.square(np.max(np.where(shares > 1e-12, halves, 0.0), axis=1))
    assert np.max(np.abs(looked_up(tables.features[..., -2]) - (score - 0.5)) / scale) <= 1e-9
    assert np.max(np.abs(looked_up(tables.features[..., -1]) - np.sum(shares * np.square(halves - score[:, None]), axis=1)) / scale) <= 1e-9


def test_a_speculative_point_with_no_level_variance_or_an_immense_one_is_rejected():
    """A step can take log tau^2 so low that its exponential is 0, or so high that the tables overflow."""
    person_index, values, _gross_values, design, _gross = _simulated(60, 4.0, 1.0, seed=15)
    model = _Model(_as_recorded(person_index, values, design), 1.0)
    start = model.start()
    grid = model.expectation(start, False, None).grid
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for log_ratio in (-1e4, 360.0, 1e4):
            assert model.trial(dataclasses.replace(start, log_ratio=log_ratio), grid) is None


def test_the_lower_end_of_the_weights_range_keeps_its_own_evidence(monkeypatch):
    # The Laplace evidence falls without end as the weight goes to 0, where only the log-likelihood would be left: a fit
    # moved there beat every other exponent's by the terms it lacked. Here the evidence rises all the way down.
    person_index, values, _gross_values, design, _gross = _simulated(60, 4.0, 1.0, seed=15)
    model = _Model(_as_recorded(person_index, values, design), 1.0)
    monkeypatch.setattr(_Model, "smoothing_range", lambda *_: (0.0, 5.0))
    monkeypatch.setattr(_Model, "evidence", lambda _model, state, _expectation: -float(state.hyperparameters.log_smoothing[0]))
    state, _expectation, evidence = model.fit(model.start())
    assert state.hyperparameters.log_smoothing[0] == evidence == 0.0


def test_the_sufficient_statistics_match_a_dense_grid_on_any_number_of_workers():
    # People with one to six occasions, some gross, against sums over every component on one fine grid in T.
    generator = np.random.default_rng(8)
    first = np.concatenate([[0], np.cumsum(generator.integers(1, 7, 50))])
    residuals = generator.normal(0.0, 2.0, 50)[np.repeat(np.arange(50), np.diff(first))] + generator.standard_t(2, first[-1])
    prior = _lattice(1.0 / 12.0, 5000.0, 40, 2)
    hyperparameters = _density(prior, {_node(prior, 1.0): 0.9, _node(prior, 1.0 / 12.0): 0.05, _node(prior, 2500.0): 0.05})
    log_masses, variances = class_log_density(prior, hyperparameters.coefficients)[0], np.exp(prior.log_variance_grid)
    arguments = (residuals, first, 4.0, log_masses, variances, 1e-9, None, True)
    posterior = level_posterior(*arguments)

    levels = np.linspace(-20.0, 20.0, 4001)  # steps of 0.01, a twenty-ninth of the narrowest component's width
    counts, missing = np.zeros(prior.grid_size), np.zeros((prior.grid_size, prior.grid_size))
    for person in range(50):
        own = slice(first[person], first[person + 1])
        joint = np.exp(log_masses) * norm.pdf(residuals[own][:, None, None] - levels[:, None], scale=np.sqrt(variances))
        occasions = joint.sum(axis=2)
        weights = norm.pdf(levels, scale=2.0) * np.prod(occasions, axis=0)
        assert posterior.log_likelihood[person] == pytest.approx(np.log(weights.sum() * 0.01), abs=1e-8)
        weights /= weights.sum()
        shares = joint / occasions[..., None]
        np.testing.assert_allclose(posterior.occasion_precision[own], (shares @ (1.0 / variances)) @ weights, rtol=1e-8)
        np.testing.assert_allclose(posterior.occasion_shift[own], (shares @ (1.0 / variances)) @ (weights * levels), rtol=1e-8, atol=1e-8)
        sums = shares.sum(axis=0)
        counts += weights @ sums
        missing += np.diag(weights @ sums) - np.einsum("n,jnk,jnl->kl", weights, shares, shares) + (sums.T * weights) @ sums - np.outer(weights @ sums, weights @ sums)
    np.testing.assert_allclose(posterior.counts, counts, rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(posterior.missing_information, missing, rtol=0.0, atol=1e-6)

    workers = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        alone = level_posterior(*arguments)
    finally:
        numba.set_num_threads(workers)
    for name in ("log_likelihood", "level_mean", "counts", "occasion_precision", "missing_information", "split_information", "level_covariance"):
        np.testing.assert_array_equal(getattr(alone, name), getattr(posterior, name))


@pytest.mark.parametrize("residuals", [[0.7], [1.3, 48.0], [3.0, 3.0], [0.4, -1.1, 2.0, 3.0, 3.0, 55.0]])
def test_the_modulus_bound_covers_the_mass_weighted_modulus(residuals):
    prior = _lattice(1.0 / 12.0, 5000.0, 12, 2)
    hyperparameters = _density(prior, {_node(prior, 1.0): 0.9, _node(prior, 1.0 / 12.0): 0.05, _node(prior, 2500.0): 0.05})
    masses = np.exp(class_log_density(prior, hyperparameters.coefficients)[0])
    variances = np.exp(prior.log_variance_grid)
    level_variance, residual_array = 4.0, np.array([residuals])
    for step, half_width in ((0.05, 0.3), (0.4, 0.05), (1.0, 1.0)):
        # Nodes over part of the line only, so the two tail bounds carry the rest.
        tables = _noise_tables(np.log(masses), variances, 100.0, np.array([0.0, half_width]), 1e-12, False)
        bound = np.empty(3)
        _log_moduli(residual_array[0], -3.0, step, int(np.ceil(9.0 / step)) + 1, level_variance, 1, tables, np.empty(3), bound)
        widened = masses * np.exp(0.5 * half_width**2 / variances)

        def integrand(level: float, power: int) -> float:
            occasions = np.prod([widened @ norm.pdf(residual - level, scale=np.sqrt(variances)) for residual in residuals])
            prior_factor = norm.pdf(level, scale=np.sqrt(level_variance)) * np.exp(0.5 * half_width**2 / level_variance)
            return (abs(level) + half_width) ** power * prior_factor * occasions

        for power in (0, 1, 2):
            value, error = _integral(integrand, power, residual_array[0])
            assert bound[power] >= np.log(value - error)


def _integral(integrand, power: int, residuals: np.ndarray) -> tuple[float, float]:
    """The integral over the line by adaptive quadrature, split at the readings where the integrand may spike,
    and its own error estimate."""
    low, high = float(residuals.min()), float(residuals.max())
    pieces = [integrate.quad(integrand, -np.inf, low, args=(power,), limit=1000, epsabs=0.0, epsrel=1e-12),
              integrate.quad(integrand, high, np.inf, args=(power,), limit=1000, epsabs=0.0, epsrel=1e-12)]
    if high > low:
        interior = sorted(set(residuals.tolist()) - {low, high})
        pieces.append(integrate.quad(integrand, low, high, args=(power,), points=interior or None, limit=1000, epsabs=0.0, epsrel=1e-12))
    values, errors = zip(*pieces)
    return float(sum(values)), float(sum(errors))


def test_a_one_point_noise_density_gives_the_dense_henderson_solution_and_evidence():
    generator = np.random.default_rng(2)
    counts = generator.integers(1, 6, 40)
    person_index = np.repeat(np.arange(40), counts)
    values = np.round(50.0 + generator.normal(0.0, 2.0, 40)[person_index] + generator.normal(0.0, 1.0, person_index.shape[0]), 1)
    design = np.ones((values.shape[0], 1))
    occasions = _as_recorded(person_index, values, design)
    level_variance = 4.0
    fixed_effects = np.array([np.mean(values)])
    prior = _lattice(0.1**2 / 12.0, 100.0, 50, values.shape[0])
    node = _node(prior, 1.0)
    noise = float(np.exp(prior.log_variance_grid[node]))
    fit = level_posterior_at(occasions, 1.0, fixed_effects, level_variance, prior, _density(prior, {node: 1.0}))

    residuals = values - fixed_effects[0]
    precision = 1.0 / level_variance + counts / noise
    mean = np.bincount(person_index, weights=residuals) / noise / precision
    first_error, _second_error, variance_error = _moment_errors(person_tolerance(40), mean, np.square(mean) + 1.0 / precision)
    np.testing.assert_array_less(np.abs(fit.level_mean - mean), first_error)
    np.testing.assert_array_less(np.abs(fit.level_second_moment - np.square(fit.level_mean) - 1.0 / precision), variance_error)
    evidence = sum(
        multivariate_normal(mean=np.zeros(int(count)), cov=noise * np.eye(int(count)) + level_variance).logpdf(residuals[person_index == person])
        for person, count in enumerate(counts)
    )
    # Each person's L to relative error 1 - e^(-1/(2n)), so the sum to 1/2 nat.
    assert abs(fit.log_likelihood.sum() - evidence) <= 0.5 + 2.0 * rounding_gamma(8) * abs(evidence)


def test_the_likelihood_is_a_density_over_the_transformed_reading():
    prior = _lattice(0.001, 4.0, 40, 1)
    hyperparameters = _density(prior, {_node(prior, 0.04): 0.8, _node(prior, 1.0): 0.2})
    log_masses, tolerance = class_log_density(prior, hyperparameters.coefficients)[0], 1e-9
    # A mixture of normals of standard deviation 0.54 and more: the trapezoid sum over readings half that apart, to 12
    # standard deviations of the wider, is its integral to rounding.
    readings = 0.25 * np.arange(-56, 57)
    posterior = _posterior(readings[:, None], 0.25, log_masses, np.exp(prior.log_variance_grid), tolerance, None, False)
    assert abs(0.25 * np.exp(posterior.log_likelihood).sum() - 1.0) <= tolerance


def _held_grid(first) -> LevelGrid:
    """``first``'s grid with half its admissible steps and twice its reaches: certified, and grown by none of the nearby
    densities a difference evaluates. Every likelihood on it is one trapezoid rule on the same centred nodes, a finite
    mixture, for which Louis' identity is exact."""
    grid = first.grid
    return LevelGrid(0.5 * first.admissible_step, first.level_mean, 2.0 * grid.lower_reach, 2.0 * grid.upper_reach, grid.half_width)


def _assert_curvature(information: np.ndarray, log_likelihood, base: np.ndarray, rounding: float) -> None:
    """``information`` is minus the Hessian of ``log_likelihood`` at ``base``, by central differences.

    Richardson: a central difference's error is O(h^2), so |D(h) - D(h/2)| 4/3 estimates D(h/2)'s; each of its four
    log-likelihoods rounds by at most ``rounding``, and the difference divides that by h^2."""

    def central(step: float) -> np.ndarray:
        shifts = step * np.eye(base.shape[0])
        return np.array([[
            log_likelihood(base + row + column) - log_likelihood(base + row - column)
            - log_likelihood(base - row + column) + log_likelihood(base - row - column)
            for column in shifts] for row in shifts]) / (4.0 * step * step)

    step = float(np.finfo(np.float64).eps ** 0.25)
    coarse, fine = central(step), central(0.5 * step)
    estimate = 4.0 / 3.0 * np.abs(coarse - fine) + 4.0 * rounding / (4.0 * (0.5 * step) ** 2)
    np.testing.assert_array_less(np.abs(-information - fine), estimate + 2.0 * rounding_gamma(16) * np.abs(information))


def _likelihood_rounding(prior: ScaleMixturePrior, residuals: np.ndarray, posterior) -> float:
    """gamma_n sum_i |l_i|, with the 4 (K + J) operations of a node's sum (an exp, a log, an add and a product per term)."""
    return rounding_gamma(4 * (prior.grid_size + residuals.shape[1])) * float(np.abs(posterior.log_likelihood).sum())


def test_louis_information_is_the_curvature_of_the_exact_log_likelihood():
    generator = np.random.default_rng(6)
    residuals = np.column_stack([generator.normal(0.0, 2.0, 30)] * 3) + generator.standard_t(3, (30, 3))
    prior = _lattice(0.05, 400.0, 12, 90)
    base = _density(prior, {node: 1.0 / prior.grid_size for node in range(prior.grid_size)}).coefficients
    variances = np.exp(prior.log_variance_grid)
    tolerance = _DIFFERENCED_TOLERANCE
    mapping = prior.coefficient_map[: prior.grid_size]

    def log_likelihood(coefficients: np.ndarray) -> float:
        log_masses = class_log_density(prior, coefficients)[0]
        return float(_posterior(residuals, 4.0, log_masses, variances, tolerance, fixed, False).log_likelihood.sum())

    log_masses = class_log_density(prior, base)[0]
    first = _posterior(residuals, 4.0, log_masses, variances, tolerance, None, False)
    fixed = _held_grid(first)
    posterior = _posterior(residuals, 4.0, log_masses, variances, tolerance, fixed, True)
    masses = np.exp(log_masses)
    louis = mapping.T @ (posterior.counts.sum() * (np.diag(masses) - np.outer(masses, masses)) - posterior.missing_information) @ mapping
    _assert_curvature(louis, log_likelihood, base, _likelihood_rounding(prior, residuals, posterior))

    # Fisher's identity: the counts' derivative in log tau^2 is their covariance with its score.
    step = float(np.finfo(np.float64).eps ** 0.25)
    above, below = (_posterior(residuals, 4.0 * np.exp(move), log_masses, variances, tolerance, fixed, False).counts for move in (step, -step))
    np.testing.assert_allclose(posterior.level_covariance, (above - below) / (2.0 * step), rtol=0.0, atol=1e-6)


def test_the_split_information_is_the_curvature_of_the_exact_log_likelihood():
    # Louis' 2 x 2 information for (log tau^2, a), a scaling every noise variance by e^a.
    generator = np.random.default_rng(12)
    residuals = generator.normal(0.0, 2.0, (40, 1)) + generator.normal(0.0, 1.0, (40, 3))
    prior = _lattice(0.05, 400.0, 12, 120)
    hyperparameters = _density(prior, {_node(prior, 1.0): 0.8, _node(prior, 4.0): 0.15, _node(prior, 100.0): 0.05})
    log_masses = class_log_density(prior, hyperparameters.coefficients)[0]
    variances = np.exp(prior.log_variance_grid)
    tolerance, level_variance = _DIFFERENCED_TOLERANCE, 4.0
    first = _posterior(residuals, level_variance, log_masses, variances, tolerance, None, True)
    fixed = _held_grid(first)
    posterior = _posterior(residuals, level_variance, log_masses, variances, tolerance, fixed, True)

    def log_likelihood(shift: np.ndarray) -> float:
        moved = level_variance * np.exp(shift[0]), log_masses, variances * np.exp(shift[1])
        return float(_posterior(residuals, *moved, tolerance, fixed, False).log_likelihood.sum())

    _assert_curvature(posterior.split_information, log_likelihood, np.zeros(2), _likelihood_rounding(prior, residuals, posterior))


def test_the_model_s_information_is_the_curvature_in_the_share_and_the_density():
    """The level's variance moves with the noise density at a fixed share, so u and the density's coefficients share curvature. Along u and
    two tilts of the log density, a linear and a quadratic one: ``information`` against differences of the exact log-likelihood."""
    person_index, values, _gross_values, design, _gross = _simulated(40, 4.0, 1.0, seed=23)
    model = _Model(_as_recorded(person_index, values, design), 1.0)
    model.relative_tolerance = _DIFFERENCED_TOLERANCE
    state = dataclasses.replace(model.start(), log_ratio=0.7)
    grid = _held_grid(model.expectation(state, True, None))
    posterior = model.expectation(state, True, grid)
    mapping = state.prior.coefficient_map[: state.prior.grid_size]
    place = np.linspace(-1.0, 1.0, state.prior.grid_size)
    tilts = np.linalg.lstsq(mapping, np.column_stack([place, np.square(place)]), rcond=None)[0]

    def log_likelihood(move: np.ndarray) -> float:
        density = MixtureHyperparameters(state.hyperparameters.coefficients + tilts @ move[1:], state.hyperparameters.log_smoothing)
        moved = dataclasses.replace(state, log_ratio=state.log_ratio + move[0], hyperparameters=density)
        return model.log_likelihood(model.expectation(moved, False, grid))

    by_density, curvature, by_level, across = model.information(state, posterior)
    along = mapping @ tilts
    information = np.block([[posterior.split_information[:1, :1], (across @ along)[None]], [(across @ along)[:, None], along.T @ curvature @ along]])
    residuals = model.residuals(state)[:, None]
    _assert_curvature(information, log_likelihood, np.zeros(3), _likelihood_rounding(state.prior, residuals, posterior))
    step = float(np.finfo(np.float64).eps ** 0.25)
    slopes = [(log_likelihood(move) - log_likelihood(-move)) / (2.0 * step) for move in step * np.eye(3)]
    np.testing.assert_allclose([by_level, *(along.T @ by_density)], slopes, rtol=0.0, atol=1e-5)


def test_one_step_takes_a_common_shift_of_all_readings_into_the_design_s_constant():
    """EM alone leaves the levels most of it, step after step: here 80 % and more."""
    person_index, values, _gross_values, design, _gross = _simulated(60, 4.0, 1.0, seed=15)
    model = _Model(_as_recorded(person_index, values, design), 1.0)
    np.testing.assert_allclose(design @ model.constant, 1.0, rtol=1e-12)
    # A column that is 1 for half of the people is no constant.
    assert _Model(_as_recorded(person_index, values, (person_index % 2.0)[:, None]), 1.0).constant is None
    start = model.start()
    shifted = dataclasses.replace(start, log_ratio=2.0, fixed_effects=start.fixed_effects - 5.0 * model.constant)
    reached, _gain = model.ascent(shifted, model.expectation(shifted, True, None), start.hyperparameters.log_smoothing, True)(0.0)
    assert np.mean(model.residuals(shifted)) == pytest.approx(5.0) and abs(np.mean(model.residuals(reached))) < 0.5


def test_the_average_over_the_share_is_that_of_a_far_finer_sum():
    person_index, values, _gross_values, design, _gross = _simulated(60, 4.0, 1.0, seed=15)
    model = _Model(_as_recorded(person_index, values, design), 1.0)
    state, expectation, evidence = model.fit(model.start())
    averaged = phenotype_measurement._averaged(model, state, expectation, evidence)
    log_values, shares, levels = [], [], []
    for move in np.linspace(-1.2, 1.2, 25):
        at, posterior, _certified = model.converge(dataclasses.replace(state, log_ratio=state.log_ratio + move), state.hyperparameters.log_smoothing, held=True)
        errors = np.square(model.residuals(at) - posterior.level_mean[person_index]) + (posterior.level_second_moment - np.square(posterior.level_mean))[person_index]
        log_values.append(model.penalized(at, posterior))
        shares.append(at.level_variance / (at.level_variance + np.mean(errors)))
        levels.append(posterior.level_mean)
    weights = np.exp(np.array(log_values) - logsumexp(log_values))
    assert max(weights[0], weights[-1]) < 1e-3
    mean = weights @ shares
    assert averaged.repeatability == pytest.approx(mean, abs=5e-3)
    assert averaged.repeatability_deviation == pytest.approx(np.sqrt(weights @ np.square(shares - mean)), rel=0.1)
    np.testing.assert_allclose(averaged.level_mean, weights @ levels, rtol=0.0, atol=0.02)


@pytest.mark.parametrize(
    ("evaluable", "certified", "message"),
    [(0, True, "the start weight's fit is not evaluable"), (10**9, False, "no penalty weight in the resolvable range")],
)
def test_a_fit_without_a_start_or_a_certified_weight_is_refused(monkeypatch, evaluable, certified, message):
    model, start, _tried = _with_weights(monkeypatch, evaluable, certified)
    with pytest.raises(FloatingPointError, match=message):
        model.fit(start)


def test_a_weight_that_cannot_be_evaluated_is_never_chosen_nor_tried_again(monkeypatch):
    model, start, tried = _with_weights(monkeypatch, 1, True)
    state, _expectation, evidence = model.fit(start)
    assert state.hyperparameters.log_smoothing[0] == tried[0] == 0.0 and np.isfinite(evidence)
    assert len(tried) > 2 and len(set(tried)) == len(tried)


def _with_weights(monkeypatch, evaluable: int, certified: bool) -> tuple[_Model, phenotype_measurement._State, list[float]]:
    """A model of which only the first ``evaluable`` penalty weights tried fit its size, none of them certified unless ``certified``; its
    start, and the weights tried."""
    person_index, values, _gross_values, design, _gross = _simulated(60, 4.0, 1.0, seed=15)
    model, converge, tried = _Model(_as_recorded(person_index, values, design), 1.0), _Model.converge, []

    def limited(model, state, log_smoothing, held=False):
        tried.append(float(log_smoothing[0]))
        if len(tried) > evaluable:
            raise PastMemoryBudget("too large")
        if certified:
            return converge(model, state, log_smoothing, held)
        return model._with_density(state, state.hyperparameters.coefficients, log_smoothing), model.expectation(state, True, None), False

    monkeypatch.setattr(_Model, "converge", limited)
    return model, model.start(), tried


def test_a_refined_lattice_past_its_limit_raises_before_it_is_built(monkeypatch):
    person_index, values, _gross_values, design, _gross = _simulated(60, 4.0, 1.0, seed=15)
    model = _Model(_as_recorded(person_index, values, design), 1.0)
    start = model.start()
    expectation = model.expectation(start, True, None)
    # So small a tolerance asks for a spacing several times finer than the start's.
    monkeypatch.setattr(phenotype_measurement, "EVIDENCE_TOLERANCE", 1e-300)
    assert model._refined(start, expectation).prior.grid_size > 2 * start.prior.grid_size
    # The tables of the lattice it starts from are within the limit, and only the matrices of the next one, as many rows as nodes, are not.
    check = phenotype_measurement._check_lattice

    def limited(rows, node_count):
        return check(1 << 20, 1 << 20) if rows == node_count == 2 * start.prior.grid_size else check(rows, node_count)

    monkeypatch.setattr(phenotype_measurement, "_check_lattice", limited)
    monkeypatch.setattr(phenotype_measurement, "halved_lattice", lambda *_: pytest.fail("the lattice past the limit is built"))
    with pytest.raises(PastMemoryBudget):
        model._refined(start, expectation)


def test_each_exponent_starts_from_the_nearest_one_fitted(monkeypatch):
    person_index, values, _gross_values, design, _gross = _simulated(60, 4.0, 1.0, seed=15)
    tried = []

    def fit(model, start):
        tried.append((model.exponent, start))
        return model.exponent, None, -4.0 * np.square(model.exponent - 5.3)

    monkeypatch.setattr(_Model, "fit", fit)
    monkeypatch.setattr(phenotype_measurement, "_carried", lambda origin, _model: origin)
    _model, (best, _expectation, _evidence), step = phenotype_measurement._profiled(_as_recorded(person_index, values, design), -7.0, 1.0, 1.0)
    exponents = [exponent for exponent, _start in tried]
    assert tried[0] == (1.0, -7.0) and len(tried) > 4
    for number, (exponent, start) in enumerate(tried[1:], start=1):
        assert abs(start - exponent) == min(abs(known - exponent) for known in exponents[:number])
    assert step == min(abs(exponent - best) for exponent in exponents if exponent != best)


def test_a_lattice_past_its_limit_raises_instead_of_allocating(monkeypatch):
    person_index, values, _gross_values, design, _gross = _simulated(60, 4.0, 1.0, seed=15)
    # Four kibibytes cannot hold the noise lattice's matrices, however few its nodes.
    monkeypatch.setattr(phenotype_measurement, "LATTICE_BYTES", 1 << 12)
    with pytest.raises(PastMemoryBudget):
        fit_at_exponent(_as_recorded(person_index, values, design), 1.0)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="RLIMIT_AS caps the address space on Linux")
def test_the_profile_fit_stays_within_its_limits():
    # The Box-Cox profile fit in a process whose address space is capped at what it maps after its imports plus
    # three times what the tables may take. The tables and the lattice's matrices each stay within that, and the third covers
    # the rest at this size; the kernels are compiled first, in a small fit. So an allocation past the plan fails the test as a MemoryError. The
    # data are the MCV-like occasions whose profile once reached an exponent needing a 19.5 GiB lattice.
    script = textwrap.dedent("""
        import resource
        import numpy as np
        from all_of_us import phenotype_measurement
        from all_of_us.phenotype_measurement import Occasions, fit_occasion_model
        budget = phenotype_measurement.LATTICE_BYTES = 1 << 27
        small = np.repeat(np.arange(20.0), 2) + np.tile([1.0, 1.5], 20)
        fit_occasion_model(Occasions(np.repeat(np.arange(20), 2), small, np.ones((40, 1)), small, np.ones(40)))
        with open("/proc/self/status") as status:
            mapped = next(int(line.split()[1]) * 1024 for line in status if line.startswith("VmSize:"))
        resource.setrlimit(resource.RLIMIT_AS, (mapped + 3 * budget, mapped + 3 * budget))
        generator = np.random.default_rng(7)
        counts = generator.integers(1, 7, 150)
        person_index = np.repeat(np.arange(150), counts)
        ages = generator.uniform(25.0, 80.0, person_index.shape[0])
        levels = generator.normal(0.0, 1.0, 150)
        values = np.round(90.0 + 0.03 * (ages - 50.0) + levels[person_index] + generator.normal(0.0, np.sqrt(2.0), person_index.shape[0]), 1)
        design = np.column_stack([np.ones_like(ages), ages - ages.mean()])
        fit = fit_occasion_model(Occasions(person_index=person_index, values=values, design=design, recorded=values, slopes=np.ones_like(values)))
        print(fit.exponent, fit.prior.grid_size)
    """)
    threads = {name: "1" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")}
    result = subprocess.run([sys.executable, "-c", script], env={**os.environ, **threads}, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr[-4000:]


def test_a_certified_rule_past_its_limit_raises_before_allocating(monkeypatch):
    # One reading, a narrow noise component and one 10^14 times wider, and a wide prior: the integrand is a sharp
    # peak on a plateau as wide as the wide component, and a uniform certified rule needs the peak's step across
    # all of it (the case that once asked for a 28 x 93.6M node grid). It must raise before building the grid.
    prior = _lattice(1e-4, 1e10, 20, 1)
    hyperparameters = _density(prior, {0: 0.5, prior.grid_size - 1: 0.5})
    log_masses = class_log_density(prior, hyperparameters.coefficients)[0]
    variances = np.exp(prior.log_variance_grid)
    monkeypatch.setattr(phenotype_measurement, "NODE_BYTES", 1 << 24)
    with pytest.raises(PastMemoryBudget):
        _posterior(np.array([[0.0]]), 1e10, log_masses, variances, 1e-6, None, False)


@pytest.mark.parametrize("vanishing", [1e-12, -1e-12])
def test_the_evidence_takes_no_sign_from_a_null_direction_without_curvature(vanishing):
    """The null space is profiled out, so a curvature there that is rounding of either sign leaves the evidence at the
    penalized block's own Laplace term. It was -inf at the negative one."""
    prior = _lattice(1e-2, 1e4, 20, 1)
    prior, _density_there = _separated(prior, _density(prior, {4: 1.0}))
    mapping, free, penalty = prior.coefficient_map[: prior.grid_size], prior.null_basis.shape[1], np.exp(1.5)
    data = np.diag(np.concatenate([[vanishing], np.ones(free - 1), np.linspace(1.0, 9.0, prior.coefficient_size - free)]))
    inverse = np.linalg.pinv(mapping)
    strengths = penalty * np.diag(prior.smoothing_blocks[0].matrix)
    expected = -7.0 + 0.5 * float(np.sum(np.log(strengths) - np.log(strengths + np.diag(data)[free:])))
    evidence = laplace_evidence(prior, np.array([1.5]), np.zeros(prior.coefficient_size), -7.0, inverse.T @ data @ inverse)
    np.testing.assert_allclose(evidence, expected, rtol=1e-9)


def test_a_trait_without_a_certified_fit_is_refused_by_name_of_what_failed(monkeypatch):
    person_index, values, _gross, design, _mask = _simulated(60, 4.0, 1.0, 15)

    def fit(model, start):
        raise FloatingPointError("no certified maximum")

    monkeypatch.setattr(_Model, "fit", fit)
    with pytest.raises(ValueError, match="no Box-Cox exponent reaches a certified maximum"):
        fit_occasion_model(_as_recorded(person_index, values, design))


def test_the_matrix_library_has_one_thread_in_the_fit_and_its_own_number_after_it(monkeypatch):
    person_index, values, _gross, design, _mask = _simulated(60, 4.0, 1.0, 15)

    def threads():
        return [library["num_threads"] for library in threadpool_info() if library["user_api"] == "blas"]

    seen = []

    def fit(model, start):
        seen.append(threads())
        return start, None, -np.square(model.exponent)

    monkeypatch.setattr(_Model, "fit", fit)
    monkeypatch.setattr(phenotype_measurement, "_averaged", lambda model, *_fit: model.exponent)
    with threadpool_limits(3, user_api="blas"):
        before = threads()
        fit_occasion_model(_as_recorded(person_index, values, design))
        assert threads() == before
    assert before and seen
    assert all(set(during) == {1} for during in seen)


def test_the_few_people_who_start_the_search_only_set_its_cost(monkeypatch):
    """They hold everyone's recording resolution and design, and the fit is the same to its tolerance from another start."""
    person_index, values, _gross, design, _mask = _simulated(400, 4.0, 1.0, 21)
    occasions = _as_recorded(person_index, values, design)
    few = phenotype_measurement._few(occasions)
    assert few.person_count < 40 and few.resolution == occasions.resolution
    # Of a hundred people two, whom the even spacing passes by, have readings a quarter apart, and one a column of the design alone.
    recorded, rare = np.arange(1.0, 101.0), np.zeros(100)
    recorded[57], rare[33] = 42.25, 1.0
    unusual = phenotype_measurement._few(_as_recorded(np.arange(100), recorded, np.column_stack([np.ones(100), np.arange(100.0) - 49.5, rare])))
    assert unusual.person_count < 20 and unusual.resolution == 0.25 and np.linalg.matrix_rank(unusual.design) == 3
    fitted = fit_occasion_model(occasions)
    monkeypatch.setattr(phenotype_measurement, "_few", lambda occasions: occasions)
    assert abs(fit_occasion_model(occasions).log_evidence - fitted.log_evidence) < EVIDENCE_TOLERANCE


def test_a_trial_step_far_past_the_present_nodes_is_refused_before_it_is_summed():
    """The limit is each person's own, and an E-step that is no trial has none. The lattice's smallest variance sets the step of every rule,
    so a reading with little noise needs few nodes, and one with much noise the same step over a far wider range."""
    residuals = np.random.default_rng(22).normal(0.0, 2.0, (30, 1))
    prior = _lattice(1e-6, 400.0, 24, 30)
    variances = np.exp(prior.log_variance_grid)
    little, much = (class_log_density(prior, _density(prior, {_node(prior, variance): 1.0}).coefficients)[0] for variance in (1e-5, 1.0))
    grid = _posterior(residuals, 4.0, little, variances, 1e-6, None, False).grid
    with pytest.raises(PastMemoryBudget):
        _posterior(residuals, 4.0, much, variances, 1e-6, grid, False, float(phenotype_measurement.TRIAL_NODES))
    assert np.all(np.isfinite(_posterior(residuals, 4.0, much, variances, 1e-6, grid, False).log_likelihood))


def _simulated(persons: int, level_variance: float, noise: float, seed: int, gross_share: float = 0.0):
    """Readings at 0.1 resolution around an age trend, and a copy with a share of them grossly wrong: half with
    an extra digit (x 10), half in mmol/L recorded as mg/dL (/ 18.016, glucose's molar mass over 10)."""
    generator = np.random.default_rng(seed)
    counts = generator.integers(1, 6, persons)
    person_index = np.repeat(np.arange(persons), counts)
    ages = generator.uniform(20.0, 80.0, person_index.shape[0])
    levels = generator.normal(0.0, np.sqrt(level_variance), persons)
    values = np.round(50.0 + 0.05 * (ages - 50.0) + levels[person_index] + generator.normal(0.0, np.sqrt(noise), person_index.shape[0]), 1)
    gross = generator.random(values.shape[0]) < gross_share
    factor = np.where(generator.random(values.shape[0]) < 0.5, 10.0, 1.0 / 18.016)
    design = np.column_stack([np.ones_like(ages), ages - ages.mean()])
    return person_index, values, np.where(gross, np.round(values * factor, 1), values), design, gross


def test_the_start_scales_the_deviations_of_the_repeated_occasions_only():
    """A singleton's J / (J - 1) is a division by zero, warning over a value the start never uses."""
    person_index, values, _gross, design, _mask = _simulated(60, 4.0, 1.0, 15)
    assert np.any(np.bincount(person_index) == 1)
    model = _Model(_as_recorded(person_index, values, design), 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        state = model.start()
    assert np.all(np.isfinite(state.hyperparameters.coefficients))


@pytest.mark.parametrize("scale", [1e2, 1e4, 1e7])
def test_the_bracketed_search_ends_within_its_tolerance_of_the_maximum(scale):
    # A curve that is no parabola, as sharp as a trait's evidence with that many occasions, and uncertified past 4.
    def curve(point: float) -> float:
        return -scale * (np.cosh(point - 0.37) - 1.0) * np.exp(0.3 * np.tanh(point)) if point < 4.0 else -np.inf

    for start in (-3.0, 1.0, 3.5):
        assert -EVIDENCE_TOLERANCE < curve(bracketed_maximum(curve, start, -np.inf, np.inf)) <= 0.0
    # Rising to an end of the range, the search returns that end.
    assert bracketed_maximum(curve, -2.0, -3.0, -1.0) == -1.0 and bracketed_maximum(curve, 1.0, 0.5, 2.0) == 0.5


def test_a_density_the_penalty_leaves_free_pays_no_penalty_at_a_large_weight(monkeypatch):
    """On a lattice eight times as fine as the start's, x' S x of a log-normal density, 0 in exact arithmetic, rounded
    to more nats than the likelihood has, and a large weight's evidence with it."""
    monkeypatch.setattr("all_of_us.phenotype_measurement.spacing_bound", lambda size, tolerance: spacing_bound(size, tolerance) / 8.0)
    generator = np.random.default_rng(7)
    person_index = np.repeat(np.arange(200), 5)
    noise = generator.normal(size=1000) * np.exp(generator.normal(0.0, 0.5, 1000))
    values = np.round(50.0 + generator.normal(0.0, 3.0, 200)[person_index] + noise, 1)
    model = _Model(_as_recorded(person_index, values, np.ones((1000, 1))), 1.0)
    start = model.start()
    expectation = model.expectation(start, True, None)
    lower, upper = model.smoothing_range(start, expectation)
    # There the weakest penalized direction is at the data's rounding, and at their curvature over half of double precision.
    mapping = start.prior.coefficient_map[: start.prior.grid_size]
    data, weakest = np.linalg.norm(mapping.T @ model.information(start, expectation)[1] @ mapping, 2), np.min(np.diag(start.prior.smoothing_blocks[0].matrix))
    eps = np.finfo(np.float64).eps
    np.testing.assert_allclose(weakest * np.exp([lower, upper]), [mapping.shape[1] * eps * data, data / np.sqrt(eps)], rtol=1e-9)
    weighted = model._with_density(start, start.hyperparameters.coefficients, np.array([upper]))
    # What is left beside the likelihood is the prior of the level's share, at one half here.
    assert start.log_ratio == 0.0
    assert model.penalized(weighted, expectation) == pytest.approx(model.log_likelihood(expectation) + np.log(0.25), abs=EVIDENCE_TOLERANCE)
    state, expectation, certified = model.converge(start, np.array([upper]))
    # At this end of the range the evidence is at its limit, the likelihood with that prior.
    limit = model.log_likelihood(expectation) + phenotype_measurement._log_share_prior(state.log_ratio)
    assert certified and model.evidence(state, expectation) == pytest.approx(limit, abs=EVIDENCE_TOLERANCE)


def test_the_fit_recovers_gaussian_data_within_sampling_error():
    level_variance, noise = 4.0, 1.0
    person_index, values, _gross_values, design, _gross = _simulated(300, level_variance, noise, seed=3)
    fit = fit_at_exponent(_as_recorded(person_index, values, design), 1.0)
    # One to five occasions per person leave little open of the level's share.
    assert fit.repeatability_deviation < 0.05
    # Maximum likelihood is efficient, so the Henderson III moment estimators' standard errors bound its own.
    between_error, within_error = variance_component_standard_errors(np.bincount(person_index), level_variance, noise)
    assert abs(fit.level_variance - level_variance) < sampling_bound(between_error)
    assert abs(fit.noise_second_moment - noise) < sampling_bound(within_error)


def test_gross_errors_are_downweighted_by_the_learned_density():
    noise = 1.0
    person_index, values, gross_values, design, gross = _simulated(300, 4.0, noise, seed=4, gross_share=0.04)
    occasions = _as_recorded(person_index, gross_values, design)
    fit = fit_at_exponent(occasions, 1.0)
    affected = np.unique(person_index[gross])
    assert affected.shape[0] > 0

    # At the fit's own parameters, each person's level without their gross readings (at the prior when none is
    # left) ...
    persons = person_index.max() + 1
    kept = ~gross
    remaining = np.unique(person_index[kept])
    without_mean, without_sd = np.zeros(persons), np.full(persons, np.sqrt(fit.level_variance))
    without = level_posterior_at(
        _as_recorded(np.searchsorted(remaining, person_index[kept]), values[kept], design[kept]),
        1.0, fit.fixed_effects, fit.level_variance, fit.prior, fit.hyperparameters,
    )
    without_mean[remaining], without_sd[remaining] = without.level_mean, np.sqrt(without.level_second_moment - np.square(without.level_mean))
    # ... is within one posterior standard deviation of their level with them: the learned density downweights them.
    np.testing.assert_array_less(np.abs(fit.level_mean[affected] - without_mean[affected]), without_sd[affected])
    residuals = gross_values - design @ fit.fixed_effects
    # The noise reported is that of the errors made, gross ones included, whatever the density's tail holds past them.
    errors = np.square(residuals - fit.level_mean[person_index])
    assert errors.mean() < fit.noise_second_moment < errors.mean() + fit.level_posterior_variance.max()
    # Gaussian noise of the simulated variance (the dense Henderson solution) moves every one of them by more.
    counts = np.bincount(person_index, minlength=persons)
    gaussian_mean = np.bincount(person_index, weights=residuals, minlength=persons) / noise / (1.0 / fit.level_variance + counts / noise)
    np.testing.assert_array_less(without_sd[affected], np.abs(gaussian_mean[affected] - without_mean[affected]))


def test_equal_rounded_readings_do_not_choose_the_transform():
    """Whole-number readings, normal as they are, with one gross error. A lattice from the smallest rounding variance let a
    density with a spike there win the log transform by its people's equal readings."""
    generator = np.random.default_rng(3)
    person_index = np.repeat(np.arange(300), 8)
    noise = generator.normal(size=2400) * np.exp(generator.normal(np.log(7.0), 0.4, 2400))
    values = np.maximum(np.round(75.0 + generator.normal(0.0, 9.0, 300)[person_index] + noise), 20.0)
    values[0] *= 10.0
    evidence = {}
    for exponent in (1.0, 0.0):
        model = _Model(_as_recorded(person_index, values, np.ones((2400, 1))), exponent)
        start = model.start()
        prior, grid = start.prior, start.prior.log_variance_grid
        widths = np.exp(box_cox(values, exponent)[1])
        for lattice in (grid, halved_lattice(prior, start.hyperparameters)[0].log_variance_grid):
            assert -0.5 * (np.log(2.0 * np.pi) + lattice[0]) <= -np.mean(np.log(widths))  # the densities' bound, a reading
        # From a density with a tenth of its mass at the lowest variances.
        bump = -0.5 * np.square((grid - grid[0]) / (2.0 * (grid[1] - grid[0])))
        log_masses = class_log_density(prior, start.hyperparameters.coefficients)[0]
        spiked = np.logaddexp(np.log(0.9) + log_masses, np.log(0.1) + bump - logsumexp(bump))
        coefficients = np.linalg.lstsq(prior.coefficient_map[: prior.grid_size], spiked - spiked.mean(), rcond=None)[0]
        state, expectation, _certified = model.converge(model._with_density(start, coefficients, np.zeros(1)), np.zeros(1))
        evidence[exponent] = model.evidence(state, expectation)
    assert evidence[1.0] > evidence[0.0] + EVIDENCE_TOLERANCE


def test_a_computed_reading_carries_its_recorded_values_resolution_through_its_derivative() -> None:
    # eGFR-like readings, a power of a value recorded to 0.01 times a term in a continuous age: the readings differ in
    # every digit, but the noise they resolve is the recorded rounding times the reading's derivative (§3.2).
    generator = np.random.default_rng(16)
    person_index = np.repeat(np.arange(40), 3)
    recorded = np.round(generator.uniform(0.6, 2.0, person_index.size), 2)
    values = 142.0 * recorded**-1.2 * 0.9938 ** generator.uniform(30.0, 80.0, person_index.size)
    occasions = Occasions(
        person_index=person_index, values=values, design=np.ones((values.size, 1)), recorded=recorded, slopes=-1.2 * values / recorded
    )
    assert occasions.resolution == pytest.approx(0.01)
    # At the log transform m + m log(y / m), m the geometric mean, a reading's rounding is m |dy/dx| delta / y = 1.2 m delta / x.
    widths = 1.2 * np.exp(np.mean(np.log(values))) * 0.01 / recorded
    assert _Model(occasions, 0.0).resolution_variance == pytest.approx(np.mean(np.square(widths)) / (2.0 * np.pi))


def test_readings_a_rounding_apart_are_one_reading_for_the_recording_resolution() -> None:
    # A same-day mean and a unit conversion write 0.15 and 167.64 a rounding away from the recorded values; those gaps
    # (3e-17, 3e-14) are not a recording resolution, which would put the lattice's floor near a variance of 1e-30.
    values = np.array([0.15, (0.1 + 0.2) / 2, 0.2, 0.25, 66 * 2.54, 167.64, 170.0])
    occasions = _as_recorded(np.arange(values.size) // 3, values, np.ones((values.size, 1)))
    assert occasions.resolution == pytest.approx(0.05)
    # Readings that differ only by rounding have no resolution to show.
    with pytest.raises(ValueError, match="two distinct values"):
        _as_recorded(np.array([0, 1]), np.array([0.15, (0.1 + 0.2) / 2]), np.ones((2, 1)))
