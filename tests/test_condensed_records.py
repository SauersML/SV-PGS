"""The condensed records' sums against direct sums over every record, in long double or by the passes that visit each record."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs import scale_mixture_ep as engine
from sv_pgs.condensed_records import condense, moving_boxes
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


@pytest.mark.parametrize("tolerance, margin", [(1e-8, 0.5), (1e-11, 0.1), (1e-11, 2.0)])
def test_the_boxes_sum_follows_the_scales_at_every_density(tolerance, margin):
    log_scales, precision, shift = _records(20000, 1)
    grid, positive = np.linspace(-16.0, -1.0, 31), precision > 0.0
    log_scales, precision, shift = log_scales[positive], precision[positive], shift[positive]
    design = np.random.default_rng(2).standard_normal((log_scales.shape[0], 3))
    themselves, boxes = moving_boxes(log_scales + np.log(precision), precision, shift, tolerance, margin)
    assert np.array_equal(np.sort(np.concatenate([themselves] + [box.records for box in boxes])), np.arange(log_scales.shape[0]))
    points = sum(box.log_scale.shape[0] for box in boxes)
    assert points + themselves.shape[0] < log_scales.shape[0] / 4
    step = design @ np.array([0.3, -0.2, 0.1])
    for moved in (np.zeros_like(step), 0.99 * margin * step / np.max(np.abs(step)), -0.5 * margin * step / np.max(np.abs(step))):
        for log_density in _densities(grid):
            exact = _log_normalizers(log_density, grid, log_scales + moved, precision, shift)
            ours, size = np.sum(exact[themselves]), 0.0
            for box in boxes:
                weight = box.weight((log_scales + moved + np.log(precision))[box.records])
                there = _log_normalizers(log_density, grid, box.log_scale, np.ones_like(box.shift), box.shift)
                ours, size = ours + weight.astype(np.longdouble) @ there, size + float(np.abs(weight) @ np.abs(there))
            assert abs(float(ours - exact.sum())) <= tolerance * log_scales.shape[0] + 64 * _EPSILON * size
    assert boxes[0].weight(boxes[0].log_scale[:1] - 2.0 * (boxes[0].scale_range[1] - boxes[0].scale_range[0]) - 1.0) is None


def test_a_box_gives_each_record_the_slope_in_its_scale():
    log_scales, precision, shift = _records(20000, 1)
    grid, positive = np.linspace(-16.0, -1.0, 31), precision > 0.0
    log_scales, precision, shift = log_scales[positive], precision[positive], shift[positive]
    log_density = engine._log_normalized(np.random.default_rng(4).normal(size=grid.shape[0]), axis=0)

    def slopes(scales, own_precision, own_shift):
        terms = engine._KernelRows(scales, grid, own_precision, own_shift).components(log_density)
        return np.sum(terms.responsibility * terms.first, axis=1)

    _themselves, boxes = moving_boxes(log_scales + np.log(precision), precision, shift, 1e-10, 0.2)
    moved = log_scales + 0.19 * np.sin(np.arange(log_scales.shape[0]))
    for box in boxes:
        there = box.at_records((moved + np.log(precision))[box.records], slopes(box.log_scale, np.ones_like(box.shift), box.shift))
        np.testing.assert_allclose(there, slopes(moved[box.records], precision[box.records], shift[box.records]), atol=1e-7)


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


def _plain_problem():
    prior, cavity = _problem(variant_count=20000, seed=61, node_count=24)
    prior = engine.without_annotations(prior)
    assert not prior.scale_size
    return prior, cavity, _hyperparameters(prior, 62, log_smoothing=1.0)


def test_the_objective_over_condensed_records_is_the_pass_over_every_record():
    prior, cavity, hyperparameters = _plain_problem()
    x = hyperparameters.coefficients
    records, _cavity, weights = engine._condensed(prior, x, cavity)
    assert weights.shape[0] < prior.variant_count / 2 and records.variant_count == weights.shape[0]
    direct = engine._host_objective(prior, x, cavity, _WORKING_BYTES, True)
    for working_bytes in (_WORKING_BYTES, 1 << 14):
        few = engine._data_objective(prior, x, cavity, working_bytes)
        assert abs(few.value - direct.value) <= few.rounding + direct.rounding
        assert abs(engine._data_value(prior, x, cavity, working_bytes) - direct.value) <= few.rounding + direct.rounding
        np.testing.assert_allclose(few.gradient, direct.gradient, rtol=0.0, atol=1e-11 * np.max(np.abs(np.diag(direct.hessian))))
        np.testing.assert_allclose(few.hessian, direct.hessian, rtol=0.0, atol=1e-11 * np.max(np.abs(direct.hessian)))
    gradient_alone = engine._data_objective(prior, x, cavity, _WORKING_BYTES, hessian_too=False)
    np.testing.assert_array_equal(gradient_alone.gradient, engine._data_objective(prior, x, cavity, _WORKING_BYTES).gradient)
    assert not np.any(gradient_alone.hessian)


def test_the_curvature_trace_gradient_over_condensed_records_is_the_sum_over_every_record():
    prior, cavity, hyperparameters = _plain_problem()
    x, mapping = hyperparameters.coefficients, prior.coefficient_map
    root = np.random.default_rng(63).standard_normal((prior.coefficient_size, prior.coefficient_size))
    weight = root @ root.T / prior.coefficient_size
    step = 1e-5

    def trace_at(point):
        return -float(np.sum(weight * (mapping.T @ engine._host_objective(prior, point, cavity, _WORKING_BYTES, True).hessian @ mapping)))

    numerical = np.array([(trace_at(x + step * unit) - trace_at(x - step * unit)) / (2.0 * step) for unit in np.eye(x.shape[0])])
    analytic = engine._curvature_trace_gradient(prior, x, cavity, weight, _WORKING_BYTES)
    np.testing.assert_allclose(analytic, numerical, rtol=1e-6, atol=1e-6 * np.max(np.abs(numerical)))


def test_the_lines_over_condensed_records_are_the_passes_over_every_record():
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
                direct = engine._host_objective(prior, point, cavity, _WORKING_BYTES, False)
                penalty = engine._penalty_value(prior, log_smoothing, point)[0]
                assert abs(value - (direct.value - penalty)) <= 1e-12 * (direct.magnitude + abs(penalty)) + direct.rounding


def test_a_hyper_step_of_many_records_is_certified():
    prior, cavity, hyperparameters = _plain_problem()
    step = engine.hyper_step(prior, hyperparameters, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, 1.0 / 128.0)
    assert step is not None and np.isfinite(step.evidence)
