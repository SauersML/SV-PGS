"""phenotype_measurement: the levels' sums against brute force and closed forms, the likelihood's gradient, the climb's end, the number of noise
sizes, gross errors, and readings that would make a costly model endless, on simulated people."""
from __future__ import annotations

import numba
import numpy as np
import pytest
from scipy import integrate
from scipy.special import logsumexp
from scipy.stats import multivariate_normal, norm

from all_of_us import phenotype_measurement
from all_of_us.phenotype_measurement import FIT_TOLERANCE, LEAST_NOISE, Occasions, _level_step, _Model, box_cox, fit_occasion_model, level_posterior
from tests.oracles import fit_at_exponent, level_posterior_at
from tests.phenotype_bounds import (
    rounding_gamma,
    sampling_bound,
    variance_component_standard_errors,
)

# The usual noise and gross errors.
_SHARES, _VARIANCES = np.array([0.95, 0.05]), np.array([1.0, 2500.0])


def _as_recorded(person_index: np.ndarray, values: np.ndarray, design: np.ndarray) -> Occasions:
    """Occasions whose readings are their recorded values."""
    return Occasions(person_index=person_index, values=values, design=design, recorded=values, slopes=np.ones_like(values))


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


def _stated_error(persons: int) -> float:
    """What the step promises of each person's sum, relative to it: 2 exp(-2 pi^2 / c^2), and the same for the levels left out."""
    return 4.0 * float(np.exp(-2.0 * np.pi**2 / _level_step(persons) ** 2)) + rounding_gamma(100_000)


@pytest.mark.parametrize(
    "residuals",
    [
        [0.7],
        [1.3, 48.0],  # one gross reading
        [3.0, 3.0],  # a duplicated pair
        [0.4, -1.1, 2.0, 3.0, 3.0, 55.0],  # six occasions with a duplicate and a gross reading
        [-6.0, -6.1, 5.9, 6.2],  # two pairs that contradict each other: two peaks
    ],
)
@pytest.mark.parametrize("narrow", [1.0, 0.01])
def test_the_sums_over_levels_match_brute_force(residuals, narrow):
    level_variance, variances = 4.0, np.array([narrow, 2500.0])
    posterior = level_posterior(np.array(residuals), np.array([0, len(residuals)]), level_variance, np.log(_SHARES), variances)
    log_likelihood, mean, second, brute_error = _brute(np.array(residuals), level_variance, _SHARES, variances)
    # The second moment's sum has the factor 1 + (2 pi / c)^2 more of its own (its Fourier transform's second derivative).
    error = _stated_error(1) * (1.0 + (2.0 * np.pi / _level_step(1)) ** 2)
    first_error, second_error, _variance_error = _moment_errors(error, mean, second)
    assert abs(posterior.log_likelihood[0] - log_likelihood) <= error + brute_error[0]
    assert abs(posterior.level_mean[0] - mean) <= first_error + brute_error[1]
    assert abs(posterior.level_second_moment[0] - second) <= second_error + brute_error[2]


def test_the_readings_sums_match_a_dense_grid_on_any_number_of_workers():
    # People with one to six occasions, some gross, against sums on one fine grid in T.
    generator = np.random.default_rng(8)
    first = np.concatenate([[0], np.cumsum(generator.integers(1, 7, 50))])
    residuals = generator.normal(0.0, 2.0, 50)[np.repeat(np.arange(50), np.diff(first))] + generator.standard_t(2, first[-1])
    arguments = (residuals, first, 4.0, np.log(_SHARES), _VARIANCES)
    posterior = level_posterior(*arguments)
    levels = np.linspace(-20.0, 20.0, 4001)
    # Under a normal level of variance v at a distance d the step errs by the stated part of a sum of ones, by that of d + v 2 pi / step in a
    # sum of errors, and by that of its square + v in one of squares. That is 1 + 2 pi / c of the root of d^2 + v, the square's mean, and twice
    # 1 + (2 pi / c)^2 of it. Each sum is then divided by one of ones.
    wide, stated = 2.0 * np.pi / _level_step(50), 3.0 * _stated_error(50)
    # And levels of a weight below float64's rounding squared aren't summed: all that a very gross reading's narrow part may have.
    left_out = np.finfo(np.float64).eps ** 2 * levels.size * np.square(np.abs(residuals).max() + levels[-1])
    for person in range(50):
        own = slice(first[person], first[person + 1])
        errors = residuals[own][:, None] - levels
        joint = _SHARES * norm.pdf(errors[..., None], scale=np.sqrt(_VARIANCES))
        weights = norm.pdf(levels, scale=2.0) * np.prod(joint.sum(axis=2), axis=0)
        assert posterior.log_likelihood[person] == pytest.approx(np.log(weights.sum() * 0.01), abs=_stated_error(50))
        shares = joint / joint.sum(axis=2, keepdims=True) * (weights / weights.sum())[:, None]
        ones, squares = shares.sum(axis=1), np.sum(shares * np.square(errors)[..., None], axis=1)
        np.testing.assert_allclose(posterior.shares[:, own], ones.T, rtol=stated, atol=left_out)
        pull = np.sum(shares * errors[..., None] / _VARIANCES, axis=(1, 2))
        assert np.all(np.abs(posterior.pull[own] - pull) <= stated * (1.0 + wide) * np.sum(np.sqrt(ones * squares) / _VARIANCES, axis=1) + left_out)
        np.testing.assert_allclose(posterior.squares[:, own], squares.T, rtol=stated * (1.0 + wide**2), atol=left_out)
    workers = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        alone = level_posterior(*arguments)
    finally:
        numba.set_num_threads(workers)
    for one, other in zip(alone, posterior, strict=True):
        np.testing.assert_array_equal(one, other)


def test_noise_of_one_size_gives_the_dense_henderson_solution_and_evidence():
    generator = np.random.default_rng(2)
    counts = generator.integers(1, 6, 40)
    person_index = np.repeat(np.arange(40), counts)
    values = np.round(50.0 + generator.normal(0.0, 2.0, 40)[person_index] + generator.normal(0.0, 1.0, person_index.shape[0]), 1)
    level_variance, noise, fixed_effects = 4.0, 1.1, np.array([np.mean(values)])
    fit = level_posterior_at(_as_recorded(person_index, values, np.ones((values.size, 1))), 1.0, fixed_effects, level_variance, np.ones(1), np.array([noise]))
    residuals = values - fixed_effects[0]
    precision = 1.0 / level_variance + counts / noise
    mean = np.bincount(person_index, weights=residuals) / noise / precision
    tolerance = _stated_error(40) * (1.0 + (2.0 * np.pi / _level_step(40)) ** 2)
    first_error, _second_error, variance_error = _moment_errors(tolerance, mean, np.square(mean) + 1.0 / precision)
    np.testing.assert_array_less(np.abs(fit.level_mean - mean), first_error)
    np.testing.assert_array_less(np.abs(fit.level_second_moment - np.square(fit.level_mean) - 1.0 / precision), variance_error)
    evidence = sum(
        multivariate_normal(mean=np.zeros(int(count)), cov=noise * np.eye(int(count)) + level_variance).logpdf(residuals[person_index == person])
        for person, count in enumerate(counts)
    )
    assert abs(fit.log_likelihood.sum() - evidence) <= FIT_TOLERANCE**2 + 2.0 * rounding_gamma(1000) * abs(evidence)


def test_the_likelihood_is_a_density_over_the_transformed_reading():
    # A mixture of normals of standard deviation 0.54 and more: the trapezoid sum over readings half that apart, to 12
    # standard deviations of the wider, is its integral to rounding.
    readings = 0.25 * np.arange(-56, 57)
    posterior = level_posterior(readings, np.arange(readings.size + 1), 0.25, np.log([0.8, 0.2]), np.array([0.04, 1.0]))
    assert abs(0.25 * np.exp(posterior.log_likelihood).sum() - 1.0) <= _stated_error(readings.size)


def _begun(persons: int = 60, seed: int = 15, gross_share: float = 0.0) -> _Model:
    person_index, _values, gross_values, design, _gross = _simulated(persons, 4.0, 1.0, seed=seed, gross_share=gross_share)
    return _Model(_as_recorded(person_index, gross_values, design))


@pytest.mark.parametrize("exponent", [0.0, 0.6, 1.0])
@pytest.mark.parametrize("log_ratio", [1.0, 8.0])
def test_the_gradient_is_the_likelihoods_derivative(exponent, log_ratio):
    """In the covariates' effects, the exponent, the level's share and three noise sizes with their shares, by central differences. The
    readings' last digits bear on it too: with the exponent the rounding moves that is part of every size. At the larger ratio LEAST_NOISE
    does as well."""
    model = _begun(40, 23, gross_share=0.05)
    parameters, step = model.start(exponent), 1e-5
    for _more in range(2):
        parameters = model.grown(model.at(parameters))
    parameters[model.ratio_place] = log_ratio
    point = model.at(parameters)
    assert point.variances.size == 3
    for place in range(parameters.size):
        above, below = (model.at(parameters + sign * step * np.eye(parameters.size)[place]).value for sign in (1.0, -1.0))
        assert point.gradient[place] == pytest.approx((above - below) / (2.0 * step), rel=1e-4, abs=1e-2)


@pytest.mark.parametrize("gross_share", [0.0, 0.02])
def test_a_fit_ends_at_the_same_maximum_wherever_it_begins(gross_share):
    """Another start sets only the cost: another exponent, a level without variance, noise as narrow as the rounding. The number of noise sizes
    is the readings' too: one, and another one where some are gross."""
    model = _begun(300, 5, gross_share)
    reached = model.fit(model.start(1.0))
    assert reached.variances.size == 1 + (gross_share > 0.0)
    starts = [model.start(exponent) for exponent in (-2.0, 0.0, 3.0)] + [model.start(1.0) for _place in range(2)]
    starts[3][model.ratio_place], starts[4][model.ratio_place + 1] = -40.0, 0.0
    for start in starts:
        assert abs(model.fit(start).value - reached.value) < 4.0 * FIT_TOLERANCE, start


def test_a_noise_far_below_the_levels_variance_gets_a_further_size():
    """Two readings that are nearly one make the rounding, and the noise that begins there, a 1e-25th of the level's variance."""
    person_index, values, _gross_values, design, _gross = _simulated(200, 4.0, 1.0, seed=12)
    values[1] = values[0] + 1e-12
    model = _Model(_as_recorded(person_index, values, design))
    parameters = model.start(1.0)
    parameters[model.ratio_place + 1] = 0.0
    parameters[model.ratio_place] = np.log(4.0 / model.at(parameters).rounding)
    point = model.at(parameters)
    assert point.rounding < 1e-24 and point.level_variance == pytest.approx(4.0)
    assert np.all(np.isfinite(model.grown(point)))
    assert abs(model.fit(parameters).value - model.fit(model.start(1.0)).value) < 4.0 * FIT_TOLERANCE


def test_a_fit_that_ends_short_of_its_maximum_says_so(monkeypatch, caplog):
    model = _begun()
    fit_occasion_model(model.occasions)
    assert not caplog.records
    minimize = phenotype_measurement.scipy.optimize.minimize
    monkeypatch.setattr(phenotype_measurement.scipy.optimize, "minimize", lambda *given, **named: minimize(*given, **{**named, "options": named["options"] | {"maxiter": 1}}))
    model.climb(model.start(1.0))
    assert "may end short of its maximum" in caplog.text
    caplog.clear()

    def stuck(*given, **named):
        """At the maximum, where a line search finds nothing better."""
        ended = minimize(*given, **named)
        ended.success, ended.status, ended.message = False, 2, "ABNORMAL: "
        return ended

    monkeypatch.setattr(phenotype_measurement.scipy.optimize, "minimize", stuck)
    model.climb(model.start(1.0))
    assert "may end short of its maximum" not in caplog.text


@pytest.mark.parametrize(
    "shares, variances, ordinary",
    [
        ([1.0], [81.0], [True]),
        ([0.43, 0.57], [172.0, 124.0], [True, True]),  # heavier tails than a normal's
        ([0.005, 0.535, 0.46], [3500.0, 6.5, 65.0], [False, True, True]),
        ([0.973, 0.0002, 0.0268], [132.0, 1.8e9, 2.9e4], [True, False, False]),  # another unit, and typos
        ([0.2, 0.79, 0.01], [1.0, 1e6, 1e12], [True, True, False]),  # the most exact readings aren't most
    ],
)
def test_gross_errors_are_the_sizes_behind_a_valley(shares, variances, ordinary):
    assert phenotype_measurement._ordinary(np.log(shares), np.array(variances)).tolist() == ordinary


@pytest.mark.parametrize("oddity", ["ten million", "exact copies", "one person with most readings", "one reading each"])
def test_no_readings_make_a_fit_endless(oddity, monkeypatch):
    """What takes long is a sum over levels, and how many there are follows from a person's number of readings and the noise's share."""
    person_index, values, _gross_values, design, _gross = _simulated(200, 4.0, 1.0, seed=12)
    if oddity == "ten million":
        values[7] = 9_999_999.0
    if oddity == "exact copies":
        values = np.round(values[np.searchsorted(person_index, person_index)], 3)
        values[-1] += 0.001
    if oddity == "one person with most readings":
        person_index = np.minimum(person_index, 20)
    if oddity == "one reading each":
        person_index = np.arange(values.size)
    passes, at = [], _Model.at
    monkeypatch.setattr(_Model, "at", lambda model, parameters: passes.append(at(model, parameters)) or passes[-1])
    fit = fit_occasion_model(_as_recorded(person_index, values, design))
    assert np.isfinite(fit.log_evidence) and np.all(np.isfinite(fit.level_mean)) and np.all((fit.reliability > 0.0) & (fit.reliability < 1.0))
    assert all(point.level_variance * LEAST_NOISE <= point.variances.min() for point in passes) and len(passes) < 2_000


@pytest.mark.parametrize("oddity", ["more decimals", "two units"])
def test_a_trait_with_odd_readings_has_a_fit_that_follows_the_levels(oddity):
    """One reading in fifty written to four decimals more than the rest, or in a unit eighteen times smaller."""
    generator = np.random.default_rng(6)
    person_index = np.repeat(np.arange(400), generator.integers(1, 6, 400))
    level = generator.normal(size=400)
    exact = 100.0 * np.exp(0.2 * level[person_index]) + generator.normal(0.0, 8.0, person_index.size)
    odd, values = generator.random(exact.size) < 0.02, np.round(exact, 0)
    values[odd] = np.round(exact[odd], 4) if oddity == "more decimals" else np.round(exact[odd] / 18.016, 1)
    plain = fit_occasion_model(_as_recorded(person_index, np.round(exact, 0), np.ones((exact.size, 1))))
    fit = fit_occasion_model(_as_recorded(person_index, values, np.ones((exact.size, 1))))
    follows, best = (np.corrcoef(each.level_mean, level)[0, 1] ** 2 for each in (fit, plain))
    assert np.all((fit.reliability > 0.0) & (fit.reliability < 1.0)) and follows > best - 0.03


def test_the_average_begins_again_from_a_higher_maximum():
    """Where the point isn't the maximum, the climbs beside it, at other shares, find a higher one."""
    model = _begun()
    lower = model.climb(model.start(-1.0), (model.exponent_place,))
    averaged, right = (phenotype_measurement._averaged(model, point) for point in (lower, model.climb(model.start(1.0))))
    assert averaged.log_evidence > model.evidence(lower) + 1.0 and averaged.log_evidence == pytest.approx(right.log_evidence, abs=4.0 * FIT_TOLERANCE)
    np.testing.assert_allclose(averaged.level_mean, right.level_mean, atol=0.05)


def test_the_average_over_the_share_is_that_of_a_far_finer_sum():
    model = _begun()
    point = model.fit(model.start(1.0))
    averaged = phenotype_measurement._averaged(model, point)
    place, log_values, shares, levels = model.ratio_place, [], [], []
    for move in np.linspace(-1.2, 1.2, 25):
        moved = point.parameters.copy()
        moved[place] += move
        at = model.climb(moved, (place,))
        log_values.append(at.value)
        shares.append(at.level_variance / (at.level_variance + at.posterior.squares.sum() / model.occasions.values.size))
        levels.append(at.posterior.level_mean)
    weights = np.exp(np.array(log_values) - logsumexp(log_values))
    assert max(weights[0], weights[-1]) < 1e-3
    mean = weights @ shares
    assert averaged.repeatability == pytest.approx(mean, abs=5e-3)
    assert averaged.repeatability_deviation == pytest.approx(np.sqrt(weights @ np.square(shares - mean)), rel=0.1)
    np.testing.assert_allclose(averaged.level_mean, weights @ levels, rtol=0.0, atol=0.02)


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


def test_gross_errors_hardly_move_the_levels():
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
        1.0, fit.fixed_effects, fit.level_variance, fit.noise_shares, fit.noise_variances,
    )
    without_mean[remaining], without_sd[remaining] = without.level_mean, np.sqrt(without.level_second_moment - np.square(without.level_mean))
    # ... is within one posterior standard deviation of their level with them: the noise sizes downweight them.
    np.testing.assert_array_less(np.abs(fit.level_mean[affected] - without_mean[affected]), without_sd[affected])
    residuals = gross_values - design @ fit.fixed_effects
    np.testing.assert_array_equal(fit.gross_error > 0.5, gross)
    # The noise reported is that of the ordinary readings' errors.
    errors = np.square(residuals - fit.level_mean[person_index])[~gross]
    assert errors.mean() < fit.noise_second_moment < errors.mean() + fit.level_posterior_variance.max()
    # Gaussian noise of the simulated variance (the dense Henderson solution) moves every one of them by more.
    counts = np.bincount(person_index, minlength=persons)
    gaussian_mean = np.bincount(person_index, weights=residuals, minlength=persons) / noise / (1.0 / fit.level_variance + counts / noise)
    np.testing.assert_array_less(without_sd[affected], np.abs(gaussian_mean[affected] - without_mean[affected]))


def test_equal_rounded_readings_do_not_choose_the_transform():
    """Whole-number readings, normal as they are, with one gross error. Noise as narrow as the smallest rounding variance let a
    law with a spike there win the log transform by its people's equal readings."""
    generator = np.random.default_rng(3)
    person_index = np.repeat(np.arange(300), 8)
    noise = generator.normal(size=2400) * np.exp(generator.normal(np.log(7.0), 0.4, 2400))
    values = np.maximum(np.round(75.0 + generator.normal(0.0, 9.0, 300)[person_index] + noise), 20.0)
    values[0] *= 10.0
    model = _Model(_as_recorded(person_index, values, np.ones((2400, 1))))
    model.held = (model.exponent_place,)
    reached = {}
    for exponent in (1.0, 0.0):
        rounding = model._rounding(box_cox(values, exponent)[1]).mean()
        assert -0.5 * np.log(2.0 * np.pi * rounding) <= -np.mean(box_cox(values, exponent)[1])  # the densities' bound, a reading
        # From a law with a tenth of the readings at the lowest variance.
        spiked = np.append(model.start(exponent), [np.log(0.1 / 0.9), 0.0])
        reached[exponent] = model.evidence(model.fit(spiked))
    assert reached[1.0] > reached[0.0] + 0.5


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
    assert _Model(occasions)._rounding(box_cox(values, 0.0)[1]).mean() == pytest.approx(np.mean(np.square(widths)) / (2.0 * np.pi))


def test_readings_a_rounding_apart_are_one_reading_for_the_recording_resolution() -> None:
    # A same-day mean and a unit conversion write 0.15 and 167.64 a rounding away from the recorded values; those gaps
    # (3e-17, 3e-14) are not a recording resolution, which would put the noise's floor near a variance of 1e-30.
    values = np.array([0.15, (0.1 + 0.2) / 2, 0.2, 0.25, 66 * 2.54, 167.64, 170.0])
    occasions = _as_recorded(np.arange(values.size) // 3, values, np.ones((values.size, 1)))
    assert occasions.resolution == pytest.approx(0.05)
    # Readings that differ only by rounding have no resolution to show.
    with pytest.raises(ValueError, match="two distinct values"):
        _as_recorded(np.array([0, 1]), np.array([0.15, (0.1 + 0.2) / 2]), np.ones((2, 1)))
