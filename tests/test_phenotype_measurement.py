"""phenotype_measurement: the exact level quadrature against brute force and closed forms, the likelihood's gradient, the climb's end,
the number of noise sizes, and gross errors, on simulated people."""
from __future__ import annotations

import warnings
from dataclasses import replace

import numba
import numpy as np
import pytest
from scipy import integrate
from scipy.special import logsumexp
from scipy.stats import multivariate_normal, norm

from all_of_us import phenotype_measurement
from all_of_us.phenotype_measurement import (
    FIT_TOLERANCE, LevelGrid, LevelPosterior, Occasions, _Model, _Point, box_cox, fit_occasion_model, level_posterior,
    person_tolerance,
)
from tests.oracles import fit_at_exponent, level_posterior_at
from tests.phenotype_bounds import (
    rounding_gamma,
    sampling_bound,
    variance_component_standard_errors,
)

# The usual noise, a much narrower one, and gross errors.
_SHARES, _VARIANCES = np.array([0.9, 0.05, 0.05]), np.array([1.0, 1.0 / 12.0, 2500.0])


def _as_recorded(person_index: np.ndarray, values: np.ndarray, design: np.ndarray) -> Occasions:
    """Occasions whose readings are their recorded values."""
    return Occasions(person_index=person_index, values=values, design=design, recorded=values, slopes=np.ones_like(values))


def _posterior(residuals: np.ndarray, *arguments) -> LevelPosterior:
    """``level_posterior`` for people with equally many occasions, a row each."""
    persons, occasions = residuals.shape
    return level_posterior(residuals.ravel(), occasions * np.arange(persons + 1), *arguments)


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


@pytest.mark.parametrize(
    "residuals",
    [
        [1.3, 48.0],  # one gross reading
        [3.0, 3.0],  # a duplicated pair: the integrand spikes at the shared value
        [0.4, -1.1, 2.0, 3.0, 3.0, 55.0],  # six occasions with a duplicate and a gross reading
    ],
)
def test_the_certified_quadrature_matches_brute_force(residuals):
    level_variance, tolerance = 4.0, person_tolerance(50_000)
    residual_array = np.array([residuals])
    posterior = _posterior(residual_array, level_variance, np.log(_SHARES), _VARIANCES, tolerance, None)
    log_likelihood, mean, second, brute_error = _brute(residual_array[0], level_variance, _SHARES, _VARIANCES)
    first_error, second_error, _variance_error = _moment_errors(tolerance, mean, second)
    # The certificate bounds L's relative error by the tolerance; the brute force adds its own error estimate.
    assert abs(posterior.log_likelihood[0] - log_likelihood) <= -np.log1p(-tolerance) + brute_error[0]
    assert abs(posterior.level_mean[0] - mean) <= first_error + brute_error[1]
    assert abs(posterior.level_second_moment[0] - second) <= second_error + brute_error[2]


def _begun(persons: int = 60, seed: int = 15, exponent: float = 1.0) -> tuple[_Model, _Point]:
    person_index, values, _gross_values, design, _gross = _simulated(persons, 4.0, 1.0, seed=seed)
    model = _Model(_as_recorded(person_index, values, design))
    point = model.at(model.start(exponent), None)
    assert point is not None
    return model, point


def test_a_point_with_no_level_variance_or_an_immense_one_is_refused():
    """A step can take log tau^2 so low that its exponential is 0, or so high that it overflows. One a hundred and fifty orders of
    magnitude too high is a point like any other, and a bad one."""
    model, point = _begun()

    def moved(log_ratio: float) -> _Point | None:
        parameters = point.parameters.copy()
        parameters[model.ratio_place] = log_ratio
        return model.at(parameters, point.posterior.grid)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert moved(-1e4) is None and moved(1e4) is None
        immense = moved(360.0)
    assert immense is None or immense.value < point.value - 60.0 * 150.0


def test_the_sums_match_a_dense_grid_on_any_number_of_workers():
    # People with one to six occasions, some gross, against sums on one fine grid in T.
    generator = np.random.default_rng(8)
    first = np.concatenate([[0], np.cumsum(generator.integers(1, 7, 50))])
    residuals = generator.normal(0.0, 2.0, 50)[np.repeat(np.arange(50), np.diff(first))] + generator.standard_t(2, first[-1])
    arguments = (residuals, first, 4.0, np.log(_SHARES), _VARIANCES, 1e-9, None)
    posterior = level_posterior(*arguments)
    levels = np.linspace(-20.0, 20.0, 4001)  # steps of 0.01, a twenty-ninth of the narrowest noise's width
    for person in range(50):
        own = slice(first[person], first[person + 1])
        errors = residuals[own][:, None] - levels
        joint = _SHARES * norm.pdf(errors[..., None], scale=np.sqrt(_VARIANCES))
        weights = norm.pdf(levels, scale=2.0) * np.prod(joint.sum(axis=2), axis=0)
        assert posterior.log_likelihood[person] == pytest.approx(np.log(weights.sum() * 0.01), abs=1e-8)
        shares = joint / joint.sum(axis=2, keepdims=True) * (weights / weights.sum())[:, None]
        np.testing.assert_allclose(posterior.shares[:, own], shares.sum(axis=1).T, rtol=0.0, atol=1e-7)
        np.testing.assert_allclose(posterior.errors[:, own], np.sum(shares * errors[..., None], axis=1).T, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(posterior.squares[:, own], np.sum(shares * np.square(errors)[..., None], axis=1).T, rtol=1e-6, atol=1e-6)
    workers = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        alone = level_posterior(*arguments)
    finally:
        numba.set_num_threads(workers)
    for name in ("log_likelihood", "level_mean", "level_second_moment", "shares", "errors", "squares"):
        np.testing.assert_array_equal(getattr(alone, name), getattr(posterior, name))


@pytest.mark.parametrize("residuals", [[0.7], [1.3, 48.0], [3.0, 3.0], [0.4, -1.1, 2.0, 3.0, 3.0, 55.0]])
def test_every_start_of_the_rule_ends_within_the_tolerance(residuals):
    """The start sets only the cost: a step far too long, one far too short, nodes that close up too early or too late, reaches that miss
    the mass and a centre away from it."""
    arguments = 4.0, np.log([0.899, 0.05, 0.05, 1e-3]), np.append(_VARIANCES, 1e-6)
    exact = _posterior(np.array([residuals]), *arguments, 1e-10, None)
    for step, centre, reach, near in ((1.0, 0.0, 1.0, 1e-3), (0.02, 0.0, 1.0, 1e-3), (0.3, 0.0, 1.0, 100.0), (0.1, 0.0, 50.0, 1e15), (0.3, 0.0, 1.0, 1e-6), (0.3, 2.0, 1e-3, 0.1)):
        grid = LevelGrid(*np.array([[step], [centre], [reach], [reach], [near], [1.0]]))
        posterior = _posterior(np.array([residuals]), *arguments, 1e-5, grid)
        first_error, second_error, _variance_error = _moment_errors(1.1e-5, exact.level_mean, exact.level_second_moment)
        assert abs(posterior.log_likelihood[0] - exact.log_likelihood[0]) <= 1.1e-5
        assert np.all(np.abs(posterior.level_mean - exact.level_mean) <= first_error)
        assert np.all(np.abs(posterior.level_second_moment - exact.level_second_moment) <= second_error)


def test_how_near_a_reading_the_nodes_close_up_settles():
    """With wide noise nearly every distance does as well as the last. It grew at every step without end, and once the noise had a narrow
    size, a million nodes a person were too few."""
    residuals, grid, seen = np.array([[-10.0, 3.0]]), None, []
    for _step in range(60):
        grid = _posterior(residuals, 4.0, np.zeros(1), np.ones(1), 1e-6, grid).grid
        seen.append(float(grid.near[0]))
    assert len(set(seen[-10:])) == 1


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
    tolerance = person_tolerance(40) + rounding_gamma(1000)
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
    readings, tolerance = 0.25 * np.arange(-56, 57), 1e-9
    posterior = _posterior(readings[:, None], 0.25, np.log([0.8, 0.2]), np.array([0.04, 1.0]), tolerance, None)
    assert abs(0.25 * np.exp(posterior.log_likelihood).sum() - 1.0) <= tolerance + rounding_gamma(1000)


@pytest.mark.parametrize("exponent", [0.0, 0.6, 1.0])
def test_every_persons_score_is_the_derivative_of_their_log_likelihood(exponent, monkeypatch):
    """In the covariates' effects, the exponent, the level's share and three noise sizes with their shares, by central differences. The
    readings' last digits bear on it too: with the exponent the rounding moves that is part of every size."""
    monkeypatch.setattr(phenotype_measurement, "person_tolerance", lambda _count: 1e-12)  # below what the differences see
    person_index, _values, values, design, _gross = _simulated(40, 4.0, 1.0, seed=23, gross_share=0.05)
    occasions = _as_recorded(person_index, values, design)
    model = _Model(occasions)
    begun = model.at(model.start(exponent), None)
    for _more in range(2):
        begun = model.at(model.grown(begun), None)
    parameters, step = begun.parameters, 1e-5
    assert parameters.size == design.shape[1] + 7 and begun.variances.size == 3
    differences = np.empty((40, parameters.size))
    for place in range(parameters.size):
        moved = step * np.eye(parameters.size)[place]
        above, below = (model.at(parameters + sign * moved, begun.posterior.grid) for sign in (1.0, -1.0))
        differences[:, place] = (above.posterior.log_likelihood - below.posterior.log_likelihood) / (2.0 * step)
        assert begun.gradient[place] == pytest.approx((above.value - below.value) / (2.0 * step), rel=2e-4, abs=2e-3)
    # The box-cox transform's own log derivative belongs to a person's likelihood of their readings, and sums to 0 over all.
    differences[:, model.exponent_place] += np.bincount(person_index, weights=model.log_ratios)
    share = 1.0 / (1.0 + np.exp(-parameters[model.ratio_place]))
    products = differences.T @ differences
    products[model.ratio_place, model.ratio_place] += 2.0 * share * (1.0 - share)
    sizes = np.sqrt(np.outer(np.diag(products), np.diag(products)))
    np.testing.assert_allclose(begun.information / sizes, products / sizes, rtol=0.0, atol=1e-3)


def _promised(point: _Point, held: tuple[int, ...] = ()) -> float:
    """What Newton's step with the scores' products promises at ``point``."""
    free = np.setdiff1d(np.arange(point.parameters.size), held)
    information, gradient = point.information[np.ix_(free, free)], point.gradient[free]
    scale = 1.0 / np.sqrt(np.diag(information))
    return 0.5 * float((scale * gradient) @ np.linalg.pinv(scale[:, None] * information * scale, hermitian=True) @ (scale * gradient))


@pytest.mark.parametrize("exponent", [-2.0, 0.0, 1.0, 3.0])
def test_a_climb_ends_at_the_maximum_wherever_it_begins(exponent):
    """Another exponent to begin at sets only the cost. A climb that calls itself finished has nothing left to gain."""
    model, begun = _begun(300, 5, exponent)
    reached, nearest = model.climb(begun, ()), model.climb(_begun(300, 5, 1.0)[1], ())
    assert _promised(reached) < 4.0 * FIT_TOLERANCE
    assert abs(reached.value - nearest.value) < 4.0 * FIT_TOLERANCE


def test_the_ceiling_is_above_the_likelihood_and_refuses_a_step_astray_at_once(monkeypatch):
    """Noise as narrow as the rounding for everybody took a million nodes a person, to be refused afterwards."""
    model, begun = _begun(300, 5)
    generator = np.random.default_rng(2)
    residuals = generator.normal(0.0, 2.0, model.occasions.values.size)
    for level_variance, shares, variances in ((4.0, [1.0], [1.0]), (0.01, [0.9, 0.1], [1.0, 0.01]), (100.0, [0.5, 0.4, 0.1], [0.01, 1.0, 2500.0])):
        law = level_variance, np.log(shares), np.array(variances)
        exact = level_posterior(residuals, model.first, *law, 1e-8, None).log_likelihood.sum()
        assert exact <= model._ceiling(residuals, *law) + 1e-6
    monkeypatch.setattr(phenotype_measurement, "level_posterior", lambda *_: pytest.fail("integrals in vain"))
    astray = begun.parameters.copy()
    astray[model.ratio_place + 1] = -12.0
    assert model.at(astray, begun.posterior.grid, begun.value) is None


def test_a_climb_finds_its_way_back_from_a_level_without_variance():
    """There the likelihood hardly knows u, and its prior is a slope without curvature."""
    model, begun = _begun(300, 5)
    far = begun.parameters.copy()
    far[model.ratio_place] = -40.0
    reached = model.climb(model.at(far, None), ())
    assert abs(reached.value - model.climb(begun, ()).value) < 4.0 * FIT_TOLERANCE


def test_a_fit_that_ends_short_of_its_maximum_says_so(monkeypatch, caplog):
    """A climb whose every step is refused ends where it began, which is no maximum. One that reaches it says nothing."""
    model, begun = _begun(300, 5, 3.0)
    occasions = _begun()[0].occasions
    fit_occasion_model(occasions)
    assert model.climb(begun, ()).short == 0.0 and not caplog.records
    with monkeypatch.context() as patched:
        patched.setattr(_Model, "at", lambda *_: None)
        ended = model.climb(begun, ())
    assert ended.value == begun.value and ended.short > FIT_TOLERANCE
    climb = _Model.climb
    monkeypatch.setattr(_Model, "climb", lambda *arguments: replace(climb(*arguments), short=5.0))
    fit_occasion_model(occasions)
    assert "may end short of its maximum: its next step promised 5 nats" in caplog.text


def test_a_gross_error_is_found_from_a_fit_that_knew_of_none():
    """Forty people without one leave noise of a single size, as narrow as it is. Carried to three hundred, one of whom has a reading ten times too
    large, a law of sizes on a lattice stayed on its one node: each climb called itself finished, hundreds of nats below the maximum."""
    person_index, values, _gross_values, design, _gross = _simulated(300, 4.0, 1.0, seed=31)
    few = person_index < 40
    small, wrong = _Model(_as_recorded(person_index[few], values[few], design[few])), values.copy()
    wrong[-1] *= 10.0
    before = small.fit(small.start(1.0))
    assert before.variances.size == 1
    model = _Model(_as_recorded(person_index, wrong, design))
    for collapsed in (0.0, 60.0):  # the second as if its noise had shrunk to nothing beside the rounding
        begun = before.parameters.copy()
        begun[small.ratio_place + 1] -= collapsed
        point = model.fit(model.carried(small, begun))
        apart = model.fit(model.start(1.0))
        assert point.variances.size == apart.variances.size == 2 and abs(point.value - apart.value) < 4.0 * FIT_TOLERANCE
        assert _promised(point) < 4.0 * FIT_TOLERANCE
        assert np.exp(point.log_masses[1]) == pytest.approx(1.0 / values.size, rel=0.5) and point.variances[0] < 2.0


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


def test_the_average_over_the_share_is_that_of_a_far_finer_sum():
    model, begun = _begun()
    point = model.fit(begun.parameters)
    averaged = phenotype_measurement._averaged(model, point)
    place, log_values, shares, levels = model.ratio_place, [], [], []
    for move in np.linspace(-1.2, 1.2, 25):
        moved = point.parameters.copy()
        moved[place] += move
        at = model.climb(model.at(moved, point.posterior.grid), (place,))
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
    # The noise reported is that of the errors made, gross ones included, however the sizes share them.
    errors = np.square(residuals - fit.level_mean[person_index])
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
    evidence = {}
    for exponent in (1.0, 0.0):
        begun = model.at(model.start(exponent), None)
        assert -0.5 * np.log(2.0 * np.pi * begun.rounding) <= -np.mean(box_cox(values, exponent)[1])  # the densities' bound, a reading
        # From a law with a tenth of the readings at the lowest variance.
        spiked = np.append(begun.parameters, [np.log(0.1 / 0.9), np.log(begun.rounding) - 5.0])
        evidence[exponent] = model.evidence(model.fit(spiked))
    assert evidence[1.0] > evidence[0.0] + 0.5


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
    model = _Model(occasions)
    assert model.at(model.start(0.0), None).rounding == pytest.approx(np.mean(np.square(widths)) / (2.0 * np.pi))


def test_readings_a_rounding_apart_are_one_reading_for_the_recording_resolution() -> None:
    # A same-day mean and a unit conversion write 0.15 and 167.64 a rounding away from the recorded values; those gaps
    # (3e-17, 3e-14) are not a recording resolution, which would put the noise's floor near a variance of 1e-30.
    values = np.array([0.15, (0.1 + 0.2) / 2, 0.2, 0.25, 66 * 2.54, 167.64, 170.0])
    occasions = _as_recorded(np.arange(values.size) // 3, values, np.ones((values.size, 1)))
    assert occasions.resolution == pytest.approx(0.05)
    # Readings that differ only by rounding have no resolution to show.
    with pytest.raises(ValueError, match="two distinct values"):
        _as_recorded(np.array([0, 1]), np.array([0.15, (0.1 + 0.2) / 2]), np.ones((2, 1)))
