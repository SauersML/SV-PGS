"""The condensed records' sums against direct sums over every record, in long double or by the passes that visit each record."""
from __future__ import annotations

import functools

import numba
import numpy as np
import pytest

from sv_pgs import line_integrals, memory_broker, prior_curvature, prior_search, scale_mixture, tilted_laws
from sv_pgs.condensed_records import condense
from tests.engine_support import whole_derivatives
from tests.oracles import INDEPENDENT_EFFECTS
from tests.test_scale_mixture_ep import _WORKING_BYTES, _hyperparameters, _problem

_EPSILON = float(np.finfo(np.float64).eps)


def _log_normalizers(log_density, grid, log_scales, precision, shift):
    """log Z of each record in long double."""
    log_density, grid, log_scales, precision, shift = (np.asarray(values, dtype=np.longdouble) for values in (log_density, grid, log_scales, precision, shift))
    variance = np.exp(log_scales[:, None] + grid[None, :])
    ratio = variance * precision[:, None]
    terms = log_density[None, :] - 0.5 * np.log1p(ratio) + 0.5 * np.square(shift)[:, None] * variance / (1.0 + ratio)
    top = terms.max(axis=1, keepdims=True)
    return np.log(np.exp(terms - top).sum(axis=1)) + top[:, 0]


def _records(count, seed):
    """Records with strong and weak signals, h^2 / P up to several hundred, and a few whose cavity precision is not positive."""
    generator = np.random.default_rng(seed)
    log_scales = np.log(generator.uniform(0.01, 0.5, count))
    precision = 5000.0 * generator.uniform(0.8, 1.2, count)
    signal = np.square(generator.standard_normal(count)) * np.where(generator.random(count) < 0.02, 60.0, 1.0)
    precision[:5] = [0.0, -1e-3, -1e-2, -1e-1, -1.0]
    return log_scales, precision, np.sqrt(signal * np.abs(precision)) * generator.choice([-1.0, 1.0], count)


def _densities(grid):
    """A narrow, a wide and a rough density, one mass alone, and two far apart with masses e^-40 to 1."""
    generator = np.random.default_rng(5)
    yield -0.5 * np.square((grid - grid[grid.size // 3]) / 0.2)
    yield -0.5 * np.square((grid - grid[grid.size // 2]) / 5.0)
    yield np.cumsum(generator.standard_normal(grid.size))
    yield np.where(np.arange(grid.size) == grid.size // 2, 0.0, -np.inf)
    yield np.where(np.arange(grid.size) == 3, 0.0, np.where(np.arange(grid.size) == grid.size - 4, -40.0, -np.inf))


@pytest.mark.parametrize("tolerance", [1e-8, 1e-11, 32 * _EPSILON])
def test_the_weighted_sum_is_the_records_sum_at_every_density(tolerance):
    log_scales, precision, shift = _records(20000, 1)
    grid = np.linspace(-16.0, -1.0, 31)
    few = condense(log_scales, precision, shift, tolerance)
    assert few.weight.shape[0] < log_scales.shape[0] / 5
    assert np.count_nonzero(few.precision <= 0.0) == 5
    np.testing.assert_allclose(few.weight.sum(), log_scales.shape[0], rtol=1e-13)
    for log_density in _densities(grid):
        exact = _log_normalizers(log_density, grid, log_scales, precision, shift)
        ours = few.weight.astype(np.longdouble) @ _log_normalizers(log_density, grid, few.log_scale, few.precision, few.shift)
        # the bound asked for, and the rounding of the weights and the points: each a few operations a degree
        rounding = 64 * _EPSILON * float(np.abs(few.weight) @ np.abs(_log_normalizers(log_density, grid, few.log_scale, few.precision, few.shift)))
        assert abs(float(ours - exact.sum())) <= tolerance * log_scales.shape[0] + rounding


def test_strong_signals_do_not_keep_the_weak_ones_from_being_condensed():
    # h^2 / P up to about 2,000: one grid over the whole range would have more points than there are records.
    log_scales, precision, shift = _records(20000, 3)
    shift[100:140] = np.sqrt(np.linspace(100.0, 2000.0, 40) * precision[100:140])
    few = condense(log_scales, precision, shift, 32 * _EPSILON)
    assert few.weight.shape[0] < log_scales.shape[0] / 5


def test_few_or_equal_records():
    # Fewer records than points stay themselves, in their order; records all alike are one point with their number as weight.
    log_scales, precision, shift = _records(12, 2)
    few = condense(log_scales, precision, shift, 1e-12)
    for got, given in zip((few.log_scale, few.precision, few.shift, few.weight), (log_scales, precision, shift, np.ones(12))):
        np.testing.assert_array_equal(got, given)
    alike = condense(np.full(500, -2.0), np.full(500, 300.0), np.full(500, 40.0), 1e-12)
    assert alike.weight.tolist() == [500.0]
    np.testing.assert_allclose([alike.log_scale[0], alike.shift[0] ** 2], [-2.0 + np.log(300.0), 1600.0 / 300.0], rtol=1e-14)
    assert condense(np.zeros(0), np.zeros(0), np.zeros(0), 1e-12).weight.shape == (0,)
    # two adjacent numbers, whose middle rounds to one of them
    pair = condense(np.where(np.arange(500) % 2, 1.0, np.nextafter(1.0, 2.0)), np.ones(500), np.ones(500), 1e-12)
    np.testing.assert_allclose(pair.weight.sum(), 500.0, rtol=1e-13)


def _plain_problem(count=20000):
    prior, cavity = _problem(variant_count=count, seed=61, node_count=24)
    prior = scale_mixture.without_annotations(prior)
    assert not prior.scale_size
    return prior, cavity, _hyperparameters(prior, 62, log_smoothing=1.0)


def test_the_objective_over_condensed_records_is_the_pass_over_every_record(monkeypatch):
    prior, cavity, hyperparameters = _plain_problem()
    x = hyperparameters.coefficients
    records, _cavity, weights = tilted_laws._condensed(prior, x, cavity)
    assert weights.shape[0] < prior.variant_count / 2 and records.variant_count == weights.shape[0]
    direct = tilted_laws._host_objective(prior, x, cavity, True)
    for piece in (1 << 25, 1 << 14):
        monkeypatch.setattr(memory_broker, "HOST_PIECE_BYTES", piece)
        few = tilted_laws._data_objective(prior, x, cavity, _WORKING_BYTES)
        assert abs(few.value - direct.value) <= few.rounding + direct.rounding
        assert abs(line_integrals._data_value(prior, x, cavity, _WORKING_BYTES) - direct.value) <= few.rounding + direct.rounding
        np.testing.assert_allclose(few.gradient, direct.gradient, rtol=0.0, atol=1e-11 * np.max(np.abs(np.diag(direct.hessian))))
        np.testing.assert_allclose(few.hessian, direct.hessian, rtol=0.0, atol=1e-11 * np.max(np.abs(direct.hessian)))
    gradient_alone = tilted_laws._data_objective(prior, x, cavity, _WORKING_BYTES, hessian_too=False)
    np.testing.assert_array_equal(gradient_alone.gradient, tilted_laws._data_objective(prior, x, cavity, _WORKING_BYTES).gradient)
    assert not np.any(gradient_alone.hessian)


@pytest.mark.parametrize("count, nodes", [(1, 1), (7, 9), (16, 24), (803, 99)])
def test_the_weighted_squares_have_the_same_bits_on_any_number_of_threads(count, nodes):
    generator = np.random.default_rng(count)
    weight, rows = generator.standard_normal(count), generator.random((count, nodes))
    found = tilted_laws._weighted_squares(weight, rows)
    np.testing.assert_allclose(found, np.tril((weight[:, None] * rows).T @ rows), rtol=0.0, atol=count * _EPSILON * np.sum(np.abs(weight)))
    threads = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        np.testing.assert_array_equal(tilted_laws._weighted_squares(weight, rows), found)
    finally:
        numba.set_num_threads(threads)


def test_the_curvature_trace_gradient_over_condensed_records_is_the_sum_over_every_record():
    prior, cavity, hyperparameters = _plain_problem()
    x, mapping = hyperparameters.coefficients, prior.coefficient_map
    root = np.random.default_rng(63).standard_normal((prior.coefficient_size, prior.coefficient_size))
    weight = root @ root.T / prior.coefficient_size
    step = 1e-5

    def trace_at(point):
        return -float(np.sum(weight * (mapping.T @ tilted_laws._host_objective(prior, point, cavity, True).hessian @ mapping)))

    numerical = np.array([(trace_at(x + step * unit) - trace_at(x - step * unit)) / (2.0 * step) for unit in np.eye(x.shape[0])])
    analytic = prior_curvature._curvature_trace_gradient(prior, x, cavity, weight, _WORKING_BYTES)
    np.testing.assert_allclose(analytic, numerical, rtol=1e-6, atol=1e-6 * np.max(np.abs(numerical)))


def test_the_lines_over_condensed_records_are_the_passes_over_every_record(monkeypatch):
    # Also far out, where a density of few nodes leaves most records' sums below the normal range.
    prior, cavity, hyperparameters = _plain_problem()
    x, log_smoothing = hyperparameters.coefficients, hyperparameters.log_smoothing
    directions = np.random.default_rng(64).standard_normal((prior.coefficient_size, 3))
    requests = {0: np.linspace(-3.0, 3.0, 40), 1: np.array([0.0, 30.0]), 2: np.array([-300.0, 0.5, 300.0])}
    for piece in (1 << 25, 1 << 14):
        monkeypatch.setattr(memory_broker, "HOST_PIECE_BYTES", piece)
        got = line_integrals._lines(prior, log_smoothing, x, directions, cavity, _WORKING_BYTES)(requests)
        for column, steps in requests.items():
            for value, t in zip(got[column], steps):
                point = x + t * directions[:, column]
                direct = tilted_laws._host_objective(prior, point, cavity, False)
                penalty = scale_mixture._penalty_value(prior, log_smoothing, point)[0]
                assert abs(value - (direct.value - penalty)) <= 1e-12 * (direct.magnitude + abs(penalty)) + direct.rounding


def test_the_means_moves_over_condensed_records_are_the_sums_over_every_record():
    prior, cavity, hyperparameters = _plain_problem()
    x, mapping, generator = hyperparameters.coefficients, prior.coefficient_map, np.random.default_rng(65)
    center = mapping @ x
    start = prior_curvature._start_at(prior, center, cavity, _WORKING_BYTES)
    fields = whole_derivatives(prior, x, cavity, _WORKING_BYTES)[0]
    mean, variance, every = fields["mean"], fields["variance"], np.eye(center.shape[0])
    pieces = functools.partial(prior_curvature._derivative_pieces, prior, x, cavity, _WORKING_BYTES)
    first_order = prior_curvature._DensityMoves(pieces, prior, every).columns(every, np.ones(prior.variant_count), 0)
    metric = (first_order / variance[:, None]).T @ first_order
    np.testing.assert_allclose(start.metric, metric, rtol=1e-6, atol=1e-6 * np.max(np.abs(metric)))
    for length in (0.01, 1.0, 100.0):
        place = x + length * generator.standard_normal(x.shape[0])
        moments = tilted_laws.tilted_moments(prior, scale_mixture.MixtureHyperparameters(place, hyperparameters.log_smoothing), cavity, _WORKING_BYTES)
        moves, away = moments.mean - mean, mapping @ place - center
        sums = prior_curvature._move_sums(prior, place, away, cavity, _WORKING_BYTES, start)[0]
        first = first_order @ away
        wanted = [np.sum(moves**2 / variance), np.sum(moves**2 / moments.variance), np.sum(moves * first / variance), np.sum(cavity.precision * moves**2)]
        np.testing.assert_allclose(sums, wanted, rtol=1e-6)


def test_a_hyper_step_of_many_records_is_certified():
    prior, cavity, hyperparameters = _plain_problem(5000)
    assert tilted_laws._condensed(prior, hyperparameters.coefficients, cavity)[2].shape[0] < prior.variant_count
    step = prior_search.hyper_step(prior, hyperparameters, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, 1.0 / 128.0)
    assert step is not None and np.isfinite(step.evidence)


class _NoDevice:
    """An array module none of whose functions may be called."""

    def __getattr__(self, name):
        raise AssertionError(f"the condensed records went to the device, to its {name}")


def test_the_condensed_records_stay_on_the_host_in_a_fit_on_a_device():
    # Their weights are the host's: rows formed on the device ended every device fit without annotations with a TypeError.
    prior, cavity, hyperparameters = _plain_problem()
    x = hyperparameters.coefficients
    directions = np.random.default_rng(64).standard_normal((x.shape[0], 2))

    def passes():
        objective = tilted_laws._data_objective(prior, x, cavity, _WORKING_BYTES)
        lines = line_integrals._lines(prior, hyperparameters.log_smoothing, x, directions, cavity, _WORKING_BYTES)({0: np.array([-0.5, 1.0]), 1: np.array([0.3])})
        return [
            line_integrals._data_value(prior, x, cavity, _WORKING_BYTES), objective.value, objective.gradient, objective.hessian,
            prior_curvature._curvature_trace_gradient(prior, x, cavity, np.eye(x.shape[0]), _WORKING_BYTES), lines[0], lines[1],
        ]

    expected = passes()
    with tilted_laws.device_scope(_NoDevice()):
        found = passes()
    for value, wanted in zip(found, expected, strict=True):
        np.testing.assert_array_equal(value, wanted)
