"""The looked-up records' sums against direct sums over every record, in long double or by the passes that visit each record."""
from __future__ import annotations

import numba
import numpy as np
import pytest

from sv_pgs import line_integrals, looked_up_records, prior_curvature, scale_mixture, tilted_laws
from sv_pgs.looked_up_records import LookedUpRecords
from tests.test_condensed_records import _densities, _log_normalizers
from tests.test_scale_mixture_ep import _WORKING_BYTES, _hyperparameters, _problem

_EPSILON = float(np.finfo(np.float64).eps)


def _table(prior, cavity, coefficients, tolerance):
    theta = (prior.coefficient_map @ coefficients)[prior.density_size :]
    return LookedUpRecords(
        prior.class_rows, scale_mixture.log_scale(prior, coefficients), prior.scale_design, theta, prior.log_variance_grid, cavity.precision, cavity.shift, tolerance,
    )


def _value(table, log_density, theta):
    (value,), (error,) = table.values(log_density[None], theta[None])
    return value, error


def _place(prior, coefficients):
    return scale_mixture.class_log_density(prior, coefficients), (prior.coefficient_map @ coefficients)[prior.density_size :]


def _moved(prior, coefficients, size, seed):
    """Coefficients at which some record's log scale has moved by ``size``."""
    step = np.random.default_rng(seed).standard_normal(prior.coefficient_size)
    move = np.abs(prior.scale_design @ (prior.coefficient_map @ step)[prior.density_size :]).max()
    return coefficients + size / move * step


def test_logarithms_are_those_of_the_library():
    """At every size a sum can have, next to 1 and at the ends of the range of the fraction."""
    given = np.concatenate([np.exp(np.random.default_rng(0).uniform(-700.0, 700.0, 1000)), 1.0 + np.linspace(-1e-3, 1e-3, 101), np.sqrt([0.5, 2.0]), [1.0, 0.5, 2.0]])
    given = np.concatenate([given, np.nextafter(given, 0.0), np.nextafter(given, np.inf)])
    out = np.empty(given.shape[0])
    looked_up_records._logarithms(given, given.shape[0], out)
    np.testing.assert_allclose(out, np.log(given), rtol=4 * _EPSILON, atol=0.0)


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
            value, error = _value(table, log_density[None], theta)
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
        every = tilted_laws._data_objective(prior, coefficients, cavity, _WORKING_BYTES, np)
        value, error, magnitude, gradient, hessian = table.objective(*_place(prior, coefficients))
        assert abs(value - every.value) <= error + every.rounding
        assert magnitude >= abs(value)
        found = tilted_laws._Objective(value=value, gradient=gradient, hessian=hessian, magnitude=magnitude, rounding=0.0)
        tilted_laws._balance(prior, coefficients, found)
        # each derivative in s multiplies a cell's error by up to its points squared over its width
        np.testing.assert_allclose(gradient, every.gradient, atol=1e-8 * np.abs(every.gradient).max(), rtol=0.0)
        np.testing.assert_allclose(hessian, every.hessian, atol=1e-6 * np.abs(every.hessian).max(), rtol=0.0)
        alone = table.objective(*_place(prior, coefficients), hessian_too=False)
        assert abs(alone[0] - value) <= every.rounding and not alone[4].any()
        np.testing.assert_allclose(table.objective(*_place(prior, coefficients))[3], alone[3], atol=1e-9 * np.abs(gradient).max(), rtol=0.0)
        assert abs(_value(table, *_place(prior, coefficients))[0] - value) <= every.rounding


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
        prior = scale_mixture.without_annotations(prior)
    start = _hyperparameters(prior, 6).coefficients
    table = _table(prior, cavity, start, 1e-11)
    root = np.random.default_rng(9).standard_normal((prior.coefficient_size, prior.coefficient_size)) / prior.coefficient_size
    weight = root @ root.T
    covariance = prior.coefficient_map @ weight @ prior.coefficient_map.T
    for coefficients in (start, _moved(prior, start, 0.5, 1)) if annotated else (start,):
        every = prior_curvature._curvature_trace_gradient(prior, coefficients, cavity, weight, _WORKING_BYTES)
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


def test_a_cavity_with_a_shift_and_no_precision_is_refused():
    with pytest.raises(ValueError, match="1 records' cavities have no place in the table"):
        LookedUpRecords((np.arange(2),), np.zeros(2), np.zeros((2, 0)), np.zeros(0), np.linspace(-3.0, 0.0, 5), np.array([1.0, 0.0]), np.ones(2), 1e-8)


@pytest.mark.parametrize("annotated", [True, False])
def test_a_plan_gets_the_same_from_the_table_as_from_every_record(monkeypatch, annotated):
    """The objective, a value, the trace gradient and the values along lines, some records without information among them, with the table taken
    whatever the number of its points; and no table where it has as many points as there are records."""
    prior, cavity = _problem(variant_count=2000, seed=4)
    informed = np.arange(2000) % 7 > 0
    cavity = tilted_laws.Cavity(np.where(informed, cavity.precision, 0.0), np.where(informed, cavity.shift, 0.0))
    if not annotated:
        prior = scale_mixture.without_annotations(prior)
    start = _hyperparameters(prior, 6)
    generator = np.random.default_rng(9)
    root = generator.standard_normal((prior.coefficient_size, prior.coefficient_size)) / prior.coefficient_size
    directions, steps = 0.1 * generator.standard_normal((prior.coefficient_size, 2)), {0: np.array([-1.0, 0.0, 0.5]), 1: np.array([0.3])}

    def sums():
        objective = tilted_laws._data_objective(prior, start.coefficients, cavity, _WORKING_BYTES)
        value = line_integrals._data_value(prior, start.coefficients, cavity, _WORKING_BYTES)
        trace = prior_curvature._curvature_trace_gradient(prior, start.coefficients, cavity, root @ root.T, _WORKING_BYTES)
        along = line_integrals._lines(prior, start.log_smoothing, start.coefficients, directions, cavity, _WORKING_BYTES)(steps)
        return objective, value, trace, along

    every, value, trace, along = sums()
    token = tilted_laws._STEP_CACHE.set({})
    try:
        monkeypatch.setattr(LookedUpRecords, "points", lambda table, theta: prior.variant_count)
        assert tilted_laws._looked_up(prior, start.coefficients, cavity) is None
        tilted_laws._STEP_CACHE.get().clear()
        monkeypatch.setattr(LookedUpRecords, "points", lambda table, theta: 0)
        assert tilted_laws._looked_up(prior, start.coefficients, cavity) is tilted_laws._looked_up(prior, start.coefficients, cavity) is not None
        ours, our_value, our_trace, our_along = sums()
    finally:
        tilted_laws._STEP_CACHE.reset(token)
    within = ours.looked_up + ours.rounding + every.rounding
    assert abs(ours.value - every.value) <= within and abs(our_value - value) <= within
    np.testing.assert_allclose(ours.gradient, every.gradient, atol=1e-8 * np.abs(every.gradient).max(), rtol=0.0)
    np.testing.assert_allclose(ours.hessian, every.hessian, atol=1e-6 * np.abs(every.hessian).max(), rtol=0.0)
    np.testing.assert_allclose(our_trace, trace, atol=1e-5 * np.abs(trace).max(), rtol=0.0)
    for column in steps:
        np.testing.assert_allclose(our_along[column], along[column], atol=2.0 * within, rtol=0.0)


@pytest.mark.parametrize("held", [looked_up_records._HELD, 1])
def test_many_places_at_once_give_each_place_its_own_value(monkeypatch, held):
    """Near and far, some with the same annotation effects at different densities, and more than one pass takes; also where so few points may be
    held that those of earlier places are made again."""
    monkeypatch.setattr(looked_up_records, "_PLACES", 3)
    monkeypatch.setattr(looked_up_records, "_HELD", held)
    prior, cavity = _problem(variant_count=3000, seed=3)
    start = _hyperparameters(prior, 5).coefficients
    table = _table(prior, cavity, start, 1e-10)
    places = [_place(prior, _moved(prior, start, size, seed)) for seed, size in enumerate((0.0, 0.5, 40.0, 2.0, 1.0))]
    places += [(density, places[1][1]) for density, _theta in places[2:4]]
    before = table.objective(*places[1])
    values, errors = table.values(np.stack([density for density, _theta in places]), np.stack([theta for _density, theta in places]))
    # far away the records are taken one by one, near by none
    assert table._look(places[2][1][None]).sparse.any() and not table._look(places[0][1][None]).sparse.all()
    for one, other in zip(before, table.objective(*places[1])):
        np.testing.assert_array_equal(one, other)
    for place, value, error in zip(places, values, errors):
        assert (value, error) == _value(_table(prior, cavity, start, 1e-10), *place)
