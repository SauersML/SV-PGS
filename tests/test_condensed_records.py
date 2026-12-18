"""The condensed records' sums against direct sums over every record, in long double or by the passes that visit each record."""
from __future__ import annotations


import numpy as np

from sv_pgs import line_integrals, memory_broker, prior_curvature, scale_mixture, tilted_laws
from sv_pgs.condensed_records import condense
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


def test_strong_signals_do_not_keep_the_weak_ones_from_being_condensed():
    # h^2 / P up to about 2,000: one grid over the whole range would have more points than there are records.
    log_scales, precision, shift = _records(20000, 3)
    shift[100:140] = np.sqrt(np.linspace(100.0, 2000.0, 40) * precision[100:140])
    few = condense(log_scales, precision, shift, 32 * _EPSILON)
    assert few.weight.shape[0] < log_scales.shape[0] / 5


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
