"""The looked-up records' sums against direct sums over every record, in long double or by the passes that visit each record."""
from __future__ import annotations

import numba
import numpy as np
import pytest

from sv_pgs import scale_mixture_ep as engine
from sv_pgs.looked_up_records import LookedUpRecords
from tests.oracles import INDEPENDENT_EFFECTS
from tests.test_scale_mixture_ep import _WORKING_BYTES, _hyperparameters, _objective_from_components, _problem

_EPSILON = float(np.finfo(np.float64).eps)


def _log_normalizers(log_density, grid, log_scales, precision, shift):
    """log Z of each record in long double."""
    log_density, grid, log_scales, precision, shift = (np.asarray(values, dtype=np.longdouble) for values in (log_density, grid, log_scales, precision, shift))
    variance = np.exp(log_scales[:, None] + grid[None, :])
    ratio = variance * precision[:, None]
    terms = log_density[None, :] - 0.5 * np.log1p(ratio) + 0.5 * np.square(shift)[:, None] * variance / (1.0 + ratio)
    top = terms.max(axis=1, keepdims=True)
    return np.log(np.exp(terms - top).sum(axis=1)) + top[:, 0]


def _densities(grid):
    """A narrow, a wide and a rough density, one mass alone, and two far apart with masses e^-40 to 1."""
    generator = np.random.default_rng(5)
    yield -0.5 * np.square((grid - grid[grid.size // 3]) / 0.2)
    yield -0.5 * np.square((grid - grid[grid.size // 2]) / 5.0)
    yield np.cumsum(generator.standard_normal(grid.size))
    yield np.where(np.arange(grid.size) == grid.size // 2, 0.0, -np.inf)
    yield np.where(np.arange(grid.size) == 3, 0.0, np.where(np.arange(grid.size) == grid.size - 4, -40.0, -np.inf))


def _table(prior, cavity, coefficients, tolerance):
    theta = (prior.coefficient_map @ coefficients)[prior.density_size :]
    return LookedUpRecords(
        prior.class_rows, engine.log_scale(prior, coefficients), prior.scale_design, theta, prior.log_variance_grid, cavity.precision, cavity.shift, tolerance,
    )


def _place(prior, coefficients):
    return engine.class_log_density(prior, coefficients), (prior.coefficient_map @ coefficients)[prior.density_size :]


def _moved(prior, coefficients, size, seed):
    """Coefficients at which some record's log scale has moved by ``size``."""
    step = np.random.default_rng(seed).standard_normal(prior.coefficient_size)
    move = np.abs(prior.scale_design @ (prior.coefficient_map @ step)[prior.density_size :]).max()
    return coefficients + size / move * step


@pytest.mark.parametrize("tolerance", [1e-8, 1e-11, 32 * _EPSILON])
def test_the_value_is_within_its_bound_at_every_density_and_scale(tolerance):
    """Strong signals too, a = h^2 / P up to several thousand, and scales that have moved since the tables were laid out: by up to 3, and by
    up to 1,000, where a prior variance is no longer a float64."""
    generator = np.random.default_rng(1)
    count, grid = 20000, np.linspace(-16.0, -1.0, 31)
    log_scale, precision = np.log(generator.uniform(0.01, 0.5, count)), 5000.0 * generator.uniform(0.8, 1.2, count)
    signal = np.square(generator.standard_normal(count)) * np.where(generator.random(count) < 0.02, 400.0, 1.0)
    shift, design = np.sqrt(signal * precision), generator.uniform(-1.0, 1.0, (count, 3))
    rows = (np.arange(count),)
    table = LookedUpRecords(rows, log_scale, design, np.zeros(3), grid, precision, shift, tolerance)
    assert table.bound == tolerance * count
    for theta in (np.zeros(3), np.array([1.0, -1.0, 1.0]), np.array([1000.0, 0.0, 0.0])):
        for log_density in _densities(grid):
            exact = _log_normalizers(log_density, grid, log_scale + design @ theta, precision, shift)
            value, error = table.value(log_density[None], theta)
            assert table.bound <= error <= 100 * table.bound
            # beside it the rounding of the points' values and weights: each a few operations a node or a degree
            rounding = 64 * _EPSILON * float(np.abs(exact).sum() + count)
            assert abs(float(value - exact.sum())) <= error + rounding


@pytest.mark.parametrize("offset_groups", [0, 3])
def test_value_gradient_and_hessian_are_the_records_own(offset_groups):
    prior, cavity = _problem(variant_count=3000, seed=3, offset_group_count=offset_groups)
    start = _hyperparameters(prior, 5).coefficients
    table = _table(prior, cavity, start, 1e-10)
    for coefficients in (start, _moved(prior, start, 0.2, 1), _moved(prior, start, 3.0, 2)):
        every = engine._data_objective(prior, coefficients, cavity, _WORKING_BYTES, np)
        value, error, magnitude, gradient, hessian = table.objective(*_place(prior, coefficients))
        assert abs(value - every.value) <= error + every.rounding
        assert magnitude >= abs(value)
        found = engine._Objective(value=value, gradient=gradient, hessian=hessian, magnitude=magnitude, rounding=0.0)
        engine._balance(prior, coefficients, found)
        # each derivative in s multiplies a cell's error by up to its points squared over its width
        np.testing.assert_allclose(gradient, every.gradient, atol=1e-8 * np.abs(every.gradient).max(), rtol=0.0)
        np.testing.assert_allclose(hessian, every.hessian, atol=1e-6 * np.abs(every.hessian).max(), rtol=0.0)
        alone = table.objective(*_place(prior, coefficients), hessian_too=False)
        assert abs(alone[0] - value) <= every.rounding and not alone[4].any()
        np.testing.assert_allclose(table.objective(*_place(prior, coefficients))[3], alone[3], atol=1e-9 * np.abs(gradient).max(), rtol=0.0)
        assert abs(table.value(*_place(prior, coefficients))[0] - value) <= every.rounding


def test_the_derivatives_are_those_of_the_looked_up_sum_itself():
    """A loose table's gradient and Hessian against differences of its own value and gradient, inside its cells."""
    prior, cavity = _problem(variant_count=400, seed=3)
    start = _hyperparameters(prior, 5).coefficients
    table = _table(prior, cavity, start, 1e-5)
    log_density, theta = _place(prior, start)
    _value, _error, _magnitude, gradient, hessian = table.objective(log_density, theta)
    direction, step = np.random.default_rng(2).standard_normal(theta.shape[0]), 1e-6
    ahead, behind = (table.objective(log_density, theta + sign * step * direction) for sign in (1.0, -1.0))
    slope = gradient[prior.density_size :] @ direction
    assert abs((ahead[0] - behind[0]) / (2.0 * step) - slope) <= 1e-6 * (1.0 + abs(slope))
    differences, expected = (ahead[3] - behind[3]) / (2.0 * step), hessian[:, prior.density_size :] @ direction
    np.testing.assert_allclose(differences, expected, atol=1e-5 * np.abs(expected).max(), rtol=0.0)


@pytest.mark.parametrize("annotated", [True, False])
def test_the_trace_gradient_is_the_records_own(annotated):
    prior, cavity = _problem(variant_count=2000, seed=4)
    if not annotated:
        prior = engine.without_annotations(prior)
    start = _hyperparameters(prior, 6).coefficients
    table = _table(prior, cavity, start, 1e-11)
    root = np.random.default_rng(9).standard_normal((prior.coefficient_size, prior.coefficient_size)) / prior.coefficient_size
    weight = root @ root.T
    covariance = prior.coefficient_map @ weight @ prior.coefficient_map.T
    for coefficients in (start, _moved(prior, start, 0.5, 1)) if annotated else (start,):
        every = engine._curvature_trace_gradient(prior, coefficients, cavity, weight, _WORKING_BYTES)
        ours = -prior.coefficient_map.T @ table.trace_gradient(*_place(prior, coefficients), covariance)
        np.testing.assert_allclose(ours, every, atol=1e-5 * np.abs(every).max(), rtol=0.0)


def test_the_result_does_not_depend_on_the_threads():
    prior, cavity = _problem(variant_count=3000, seed=3)
    start = _hyperparameters(prior, 5).coefficients
    workers = numba.get_num_threads()
    if workers == 1:
        pytest.skip("one thread alone")
    many = _table(prior, cavity, start, 1e-10).objective(*_place(prior, start))
    numba.set_num_threads(1)
    try:
        one = _table(prior, cavity, start, 1e-10).objective(*_place(prior, start))
    finally:
        numba.set_num_threads(workers)
    assert many[:3] == one[:3] and np.array_equal(many[3], one[3]) and np.array_equal(many[4], one[4])


def test_a_record_without_information_leaves_every_sum_as_it_is():
    """One constant among a model's people: P = 0, and h = 0 to rounding. Its log Z is 0 under every prior."""
    prior, cavity = _problem(variant_count=600, seed=3)
    start = _hyperparameters(prior, 5).coefficients
    log_density, theta = _place(prior, start)
    informed = np.arange(600) % 7 > 0
    precision, shift, scales = np.where(informed, cavity.precision, 0.0), np.where(informed, cavity.shift, 1e-13), engine.log_scale(prior, start)
    table = _table(prior, engine.Cavity(precision=precision, shift=shift), start, 1e-10)
    assert table.bound == 1e-10 * informed.sum()
    held = [np.intersect1d(rows, np.flatnonzero(informed)) for rows in prior.class_rows]
    direct = sum(
        _log_normalizers(density, prior.log_variance_grid, scales[rows], precision[rows], shift[rows]).sum() for density, rows in zip(log_density, held)
    )
    found = table.objective(log_density, theta)
    assert abs(float(found[0] - direct)) <= found[1] + 64 * _EPSILON * (found[2] + 600)
    places = np.cumsum(informed) - 1
    without = LookedUpRecords(
        tuple(places[rows] for rows in held), scales[informed], prior.scale_design[informed], theta, prior.log_variance_grid,
        precision[informed], shift[informed], 1e-10,
    )
    covariance = np.eye(found[3].shape[0])
    for ours, theirs in zip(
        (*found, table.trace_gradient(log_density, theta, covariance)), (*without.objective(log_density, theta), without.trace_gradient(log_density, theta, covariance))
    ):
        np.testing.assert_array_equal(ours, theirs)


@pytest.mark.parametrize("precision", [[1.0, -1.0], [1.0, np.nan], [0.0, 0.0]])
def test_precisions_that_no_column_has_are_refused(precision):
    with pytest.raises(ValueError, match="records' cavity precisions"):
        LookedUpRecords((np.arange(2),), np.zeros(2), np.zeros((2, 0)), np.zeros(0), np.linspace(-3.0, 0.0, 5), np.array(precision), np.ones(2), 1e-8)


def test_values_along_a_line_are_the_values_at_its_steps():
    prior, cavity = _problem(variant_count=3000, seed=3)
    start = _hyperparameters(prior, 5).coefficients
    table = _table(prior, cavity, start, 1e-10)
    moving, still = np.random.default_rng(4).standard_normal((2, prior.coefficient_size))
    still = still - np.linalg.pinv(prior.coefficient_map[prior.density_size :]) @ (prior.coefficient_map @ still)[prior.density_size :]
    steps = np.array([0.0, 0.5, -2.0, 30.0])
    for direction in (moving, still):
        densities = np.stack([_place(prior, start + step * direction)[0] for step in steps])
        slope = np.where(np.abs((prior.coefficient_map @ direction)[prior.density_size :]) < 1e-12, 0.0, (prior.coefficient_map @ direction)[prior.density_size :])
        theta = _place(prior, start)[1]
        values, errors = table.along(densities, theta, slope, steps)
        for step, density, value, error in zip(steps, densities, values, errors):
            here, bound = table.value(density, theta + step * slope)
            assert abs(value - here) <= error + bound + 1e-9 * abs(here)


def _plain_problem(count=20000):
    prior, cavity = _problem(variant_count=count, seed=61, node_count=24)
    prior = engine.without_annotations(prior)
    assert not prior.scale_size
    return prior, cavity, _hyperparameters(prior, 62, log_smoothing=1.0)


def test_the_objective_of_a_plain_prior_is_the_pass_over_every_record():
    prior, cavity, hyperparameters = _plain_problem()
    x = hyperparameters.coefficients
    direct = _objective_from_components(prior, x, cavity)
    for working_bytes in (_WORKING_BYTES, 1 << 14):
        few = engine._data_objective(prior, x, cavity, working_bytes)
        assert abs(few.value - direct.value) <= 2.0 * few.rounding
        assert abs(engine._data_value(prior, x, cavity, working_bytes) - direct.value) <= 2.0 * few.rounding
        np.testing.assert_allclose(few.gradient, direct.gradient, rtol=0.0, atol=1e-11 * np.max(np.abs(np.diag(direct.hessian))))
        np.testing.assert_allclose(few.hessian, direct.hessian, rtol=0.0, atol=1e-11 * np.max(np.abs(direct.hessian)))
    gradient_alone = engine._data_objective(prior, x, cavity, _WORKING_BYTES, hessian_too=False)
    np.testing.assert_array_equal(gradient_alone.gradient, engine._data_objective(prior, x, cavity, _WORKING_BYTES).gradient)
    assert not np.any(gradient_alone.hessian)


def test_the_curvature_trace_gradient_of_a_plain_prior_is_the_sum_over_every_record():
    prior, cavity, hyperparameters = _plain_problem()
    x, mapping = hyperparameters.coefficients, prior.coefficient_map
    root = np.random.default_rng(63).standard_normal((prior.coefficient_size, prior.coefficient_size))
    weight = root @ root.T / prior.coefficient_size
    step = 1e-5

    def trace_at(point):
        return -float(np.sum(weight * (mapping.T @ _objective_from_components(prior, point, cavity).hessian @ mapping)))

    numerical = np.array([(trace_at(x + step * unit) - trace_at(x - step * unit)) / (2.0 * step) for unit in np.eye(x.shape[0])])
    analytic = engine._curvature_trace_gradient(prior, x, cavity, weight, _WORKING_BYTES)
    np.testing.assert_allclose(analytic, numerical, rtol=1e-6, atol=1e-6 * np.max(np.abs(numerical)))


def test_the_lines_of_a_plain_prior_are_the_passes_over_every_record():
    # Also far out, where a density of few nodes leaves most records' sums below the normal range.
    prior, cavity, hyperparameters = _plain_problem()
    x, log_smoothing = hyperparameters.coefficients, hyperparameters.log_smoothing
    directions = np.random.default_rng(64).standard_normal((prior.coefficient_size, 3))
    requests = {0: np.linspace(-3.0, 3.0, 40), 1: np.array([0.0, 30.0]), 2: np.array([-300.0, 0.5, 300.0])}
    for working_bytes in (_WORKING_BYTES, 1 << 14):
        got = engine._lines(prior, log_smoothing, x, directions, cavity, working_bytes)(requests)
        for column, steps in requests.items():
            for value, t in zip(got[column], steps):
                point = x + t * directions[:, column]
                direct = _objective_from_components(prior, point, cavity)
                penalty = engine._penalty_value(prior, log_smoothing, point)[0]
                assert abs(value - (direct.value - penalty)) <= 1e-12 * (direct.magnitude + abs(penalty))


def test_a_hyper_step_of_many_records_is_certified():
    prior, cavity, hyperparameters = _plain_problem(5000)
    step = engine.hyper_step(prior, hyperparameters, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, 1.0 / 128.0)
    assert step is not None and np.isfinite(step.evidence)


class _NoDevice:
    """An array module none of whose functions may be called."""

    def __getattr__(self, name):
        raise AssertionError(f"a plain prior's records went to the device, to its {name}")


def test_a_plain_prior_stays_on_the_host_in_a_fit_on_a_device():
    # Their weights are the host's: rows formed on the device ended every device fit without annotations with a TypeError.
    prior, cavity, hyperparameters = _plain_problem()
    x = hyperparameters.coefficients
    directions = np.random.default_rng(64).standard_normal((x.shape[0], 2))

    def passes():
        objective = engine._data_objective(prior, x, cavity, _WORKING_BYTES)
        lines = engine._lines(prior, hyperparameters.log_smoothing, x, directions, cavity, _WORKING_BYTES)({0: np.array([-0.5, 1.0]), 1: np.array([0.3])})
        return [
            engine._data_value(prior, x, cavity, _WORKING_BYTES), objective.value, objective.gradient, objective.hessian,
            engine._curvature_trace_gradient(prior, x, cavity, np.eye(x.shape[0]), _WORKING_BYTES), lines[0], lines[1],
        ]

    expected = passes()
    with engine.device_scope(_NoDevice()):
        found = passes()
    for value, wanted in zip(found, expected, strict=True):
        np.testing.assert_array_equal(value, wanted)
