"""The variant-side empirical Bayes engine against references written independently of it.

References: quadrature of the tilted density, finite differences of the
objectives it differentiates analytically, and the REML maximum of a
Gaussian-prior regression for the noise update.
"""
from __future__ import annotations

import pathlib
import weakref
from functools import partial
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import ndtri

from sv_pgs import engine_kernels, line_integrals, prior_curvature, prior_evidence, prior_search, scale_mixture, tilted_laws
from sv_pgs import memory_broker
from sv_pgs.line_integrals import _data_value, _lines, _moving_line_rows
from sv_pgs.prior_curvature import CurvatureCorrection, _curvature_trace_gradient, curvature_correction
from sv_pgs.prior_evidence import _ascend_evidence, _corrected, _evidence, _laplace_corrections, _penalized, _restricted_prior, _smoothing_bounds
from sv_pgs.prior_search import FixedPoint, _newton_b, _proposal, fit_hyperparameters, hyper_step
from sv_pgs.scale_mixture import (
    AnnotationGroup, MixtureHyperparameters, _penalty_matrix, _penalty_value, _sum_to_zero_rows, class_log_density,
    derived_lattice, halved_lattice, initial_hyperparameters, kernel_floor, kernel_top, log_scale, moment_start,
    prior_second_moment, relattice, roughness_factor, scale_mixture_prior, spacing_bound,
)
from sv_pgs.tilted_laws import Cavity, _components, _data_objective, _kernel_terms, noise_gain, tilted_moments
from tests.engine_support import patch_engine
from tests.oracles import INDEPENDENT_EFFECTS, _line, _line_log_integral, _total_curvature, annotated_problem, dense_mean_field, dense_mean_field_coupling, dense_mean_field_curvature, independent_curvature, normal_means_point, quadrature_majorant_ratio

_WORKING_BYTES = 1 << 26
# The evidence resolution a fit certifies for a scorer with 64 posterior draws, 1/(2K) nats.
_EVIDENCE_TOLERANCE = 1.0 / 128.0
# The scenario's input: the tolerance on sum_j log Z_j that the derived lattices are built to (kernel_floor and
# spacing_bound), as Stage 0 builds production's to 1/(2K).
_LATTICE_TOLERANCE = 1e-3


def _second_difference(size: int) -> np.ndarray:
    difference = np.diff(np.eye(size), n=2, axis=0)
    return difference.T @ difference


def _data(variant_count: int, seed: int):
    """Two classes, a discrete annotation column and a three-column smooth, and normal-means cavities."""
    generator = np.random.default_rng(seed)
    class_index = (generator.random(variant_count) < 0.35).astype(np.int64)
    offset = np.log(generator.uniform(0.3, 1.0, variant_count))
    position = generator.uniform(-1.0, 1.0, variant_count)
    design = np.column_stack([(generator.random(variant_count) < 0.4).astype(np.float64), position, position**2, position**3])
    groups = (
        AnnotationGroup(columns=np.array([0]), penalty=np.eye(1)),
        AnnotationGroup(columns=np.array([1, 2, 3]), penalty=_second_difference(3)),
    )
    precision = generator.uniform(50.0, 400.0, variant_count)
    effect = np.where(generator.random(variant_count) < 0.3, generator.normal(0.0, 0.25, variant_count), 0.0)
    shift = precision * (effect + generator.standard_normal(variant_count) / np.sqrt(precision))
    return class_index, offset, design, groups, Cavity(precision=precision, shift=shift)


def _problem(*, variant_count: int, seed: int, node_count: int = 0, offset_group_count: int = 0):
    """With ``node_count`` a fixed lattice whose kernels are all active; otherwise the derived floor, top and spacing.
    With ``offset_group_count`` the variants are dealt round-robin into that many offset groups with learned levels."""
    class_index, offset, design, groups, cavity = _data(variant_count, seed)
    if node_count:
        nodes = np.linspace(np.log(1e-5), np.log(0.5), node_count)
        floor, top = nodes[0] - 1.0, nodes[-1]
    else:
        floor = kernel_floor(cavity.precision, cavity.shift, offset, _LATTICE_TOLERANCE)
        top = kernel_top(cavity.precision, cavity.shift, offset, floor)
        spacing = spacing_bound(float(variant_count), _LATTICE_TOLERANCE)
        nodes = np.arange(floor - 12.0 * spacing, top + 12.0 * spacing, spacing)
    prior = scale_mixture_prior(
        class_index=class_index,
        log_variance_offset=offset,
        annotation_design=design,
        annotation_groups=groups,
        nodes=nodes,
        floor=floor,
        top=top,
        offset_groups=np.arange(variant_count) % offset_group_count if offset_group_count else None,
    )
    return prior, cavity


def _hyperparameters(prior, seed: int, log_smoothing: float | None = None) -> MixtureHyperparameters:
    """The start density with a random perturbation of every coefficient, and random or given penalty weights."""
    generator = np.random.default_rng(seed)
    start = initial_hyperparameters(prior).coefficients
    coefficients = start + 0.3 * generator.standard_normal(prior.coefficient_size)
    count = len(prior.smoothing_blocks)
    weights = generator.uniform(-1.0, 2.0, count) if log_smoothing is None else np.full(count, log_smoothing)
    return MixtureHyperparameters(coefficients=coefficients, log_smoothing=weights)


def assert_tilted_moments_match_quadrature(prior, hyperparameters, cavity, moments) -> None:
    """Every effect's log Z, tilted mean and tilted variance against quadrature of the mixture times the cavity."""
    weights = np.exp(class_log_density(prior, hyperparameters.coefficients))
    scales = np.exp(log_scale(prior, hyperparameters.coefficients))
    for variant in range(prior.variant_count):
        variances = scales[variant] * np.exp(prior.log_variance_grid)
        mixture = weights[prior.class_index[variant]]
        precision, shift = cavity.precision[variant], cavity.shift[variant]
        center = shift / (precision + 1.0 / variances.max())
        width = 12.0 / np.sqrt(precision)

        def tilted(beta: float, power: int) -> float:
            prior_density = np.sum(mixture * np.exp(-0.5 * beta * beta / variances) / np.sqrt(2.0 * np.pi * variances))
            return beta**power * prior_density * np.exp(-0.5 * precision * beta * beta + shift * beta - 0.5 * shift * shift / precision)

        integrals = [
            quad(tilted, center - width, center + width, args=(power,), points=[0.0], limit=400, epsabs=0.0, epsrel=1e-12)[0]
            for power in (0, 1, 2)
        ]
        mean = integrals[1] / integrals[0]
        log_normalizer = np.log(integrals[0]) + 0.5 * shift * shift / precision
        np.testing.assert_allclose(moments.log_normalizer[variant], log_normalizer, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(moments.mean[variant], mean, rtol=1e-8, atol=1e-12)
        np.testing.assert_allclose(moments.variance[variant], integrals[2] / integrals[0] - mean * mean, rtol=1e-8)


@pytest.mark.parametrize("mean_square", [0.97, 1.02, 1.3, 4.0, 40.0])
def test_a_search_uphill_finds_the_best_variance_of_normal_means(mean_square):
    """2,000 values with that mean square, each N(0, 1 + e^t): their log evidence in t is largest at e^t = mean square - 1, in closed form,
    and without signal at the range's lower end. From starts all over a range as wide as a fit's, also far below where it is flat, the
    best place asked for is within the tolerance of it. The middle of what is left between a rise and a fall is never asked for twice in a row:
    it leaves half, and the last digit of that half would decide."""
    lowest, highest, tolerance = -31.0, 14.0, _EVIDENCE_TOLERANCE

    def evidence(place):
        ratio = float(np.exp(place))
        value = 1000.0 * (mean_square * ratio / (1.0 + ratio) - np.log1p(ratio))
        return value, 1000.0 * ratio * (mean_square / (1.0 + ratio) - 1.0) / (1.0 + ratio)

    best = evidence(np.log(mean_square - 1.0) if mean_square > 1.0 else lowest)[0]
    for start in np.linspace(lowest, highest, 181):
        search = prior_search._uphill(float(start), lowest, highest, 1.0, tolerance)
        place, values, rising, falling, middles = next(search), [], [], [], [False]
        while place is not None:
            assert lowest <= place <= highest
            middles.append(bool(rising and falling) and abs(place - 0.5 * (max(rising) + min(falling))) < 1e-12)
            assert not (middles[-2] and middles[-1]), f"from {start}: two middles in a row at {place}"
            values.append(evidence(place))
            (rising if values[-1][1] > 0.0 else falling).append(place)
            try:
                place = search.send(values[-1])
            except StopIteration:
                place = None
        assert max(values)[0] >= best - tolerance, f"from {start}: {best - max(values)[0]:.3g} short of the best"
        assert len(values) < 20, f"from {start}: {len(values)} places"


def test_tilted_moments_match_quadrature_of_the_mixture_times_the_cavity():
    prior, cavity = _problem(variant_count=12, seed=1, node_count=9)
    hyperparameters = _hyperparameters(prior, 2)
    assert_tilted_moments_match_quadrature(prior, hyperparameters, cavity, tilted_moments(prior, hyperparameters, cavity, _WORKING_BYTES))


def test_the_prior_second_moment_is_its_nodes_weighted_variance():
    prior, _cavity = _problem(variant_count=20, seed=5, node_count=7)
    hyperparameters = _hyperparameters(prior, 6)
    weights = np.exp(class_log_density(prior, hyperparameters.coefficients))
    scales = np.exp(log_scale(prior, hyperparameters.coefficients))
    expected = scales * (weights[prior.class_index] @ np.exp(prior.log_variance_grid))
    np.testing.assert_allclose(prior_second_moment(prior, hyperparameters), expected, rtol=1e-12)


@pytest.mark.parametrize("offset_group_count", [0, 3])
def test_penalized_gradient_and_hessian_match_finite_differences(offset_group_count):
    prior, cavity = _problem(variant_count=25, seed=9, node_count=8, offset_group_count=offset_group_count)
    hyperparameters = _hyperparameters(prior, 10)
    penalty = _penalty_matrix(prior, hyperparameters.log_smoothing)
    coefficients = hyperparameters.coefficients

    def evaluate(point):
        objective = _data_objective(prior, point, cavity, _WORKING_BYTES)
        return _penalized(prior, objective, hyperparameters.log_smoothing, penalty, cavity, _WORKING_BYTES, point)[:3]

    _value, gradient, hessian = evaluate(coefficients)
    step = 1e-6
    numerical_gradient = np.empty_like(coefficients)
    numerical_hessian = np.empty((coefficients.shape[0], coefficients.shape[0]))
    for coordinate, unit in enumerate(np.eye(coefficients.shape[0])):
        forward, backward = evaluate(coefficients + step * unit), evaluate(coefficients - step * unit)
        numerical_gradient[coordinate] = (forward[0] - backward[0]) / (2.0 * step)
        numerical_hessian[:, coordinate] = (forward[1] - backward[1]) / (2.0 * step)
    np.testing.assert_allclose(gradient, numerical_gradient, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(hessian, numerical_hessian, rtol=1e-5, atol=1e-5)


def test_component_derivatives_in_log_scale_match_finite_differences():
    prior, cavity = _problem(variant_count=15, seed=11, node_count=6)
    hyperparameters = _hyperparameters(prior, 12)
    log_density = class_log_density(prior, hyperparameters.coefficients)
    scales = log_scale(prior, hyperparameters.coefficients)

    def terms_at(variant: int, shift_in_log_scale: float):
        return _components(
            log_density[prior.class_index[variant]],
            scales[variant : variant + 1] + shift_in_log_scale,
            prior.log_variance_grid,
            cavity.precision[variant : variant + 1],
            cavity.shift[variant : variant + 1],
        )

    step, wide = 1e-4, 1e-2
    for variant in range(prior.variant_count):
        values = [terms_at(variant, multiple * step).log_normalizer[0] for multiple in (-1, 0, 1)]
        # A third difference divides rounding by step^3, so it takes a wider step (truncation O(wide^2)).
        outer = [terms_at(variant, multiple * wide).log_normalizer[0] for multiple in (-2, -1, 1, 2)]
        terms = terms_at(variant, 0.0)
        weights = terms.responsibility[0]
        mean_first = float(weights @ terms.first[0])
        centred = terms.first[0] - mean_first
        np.testing.assert_allclose(mean_first, (values[2] - values[0]) / (2.0 * step), rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(
            float(weights @ (centred**2 + terms.second[0])), (values[2] - 2.0 * values[1] + values[0]) / step**2, rtol=1e-5, atol=1e-6
        )
        third_cumulant = float(weights @ (centred**3 + 3.0 * centred * terms.second[0] + terms.third[0]))
        numerical_third = (outer[3] - 2.0 * outer[2] + 2.0 * outer[1] - outer[0]) / (2.0 * wide**3)
        np.testing.assert_allclose(third_cumulant, numerical_third, rtol=1e-3, atol=1e-4)


def test_roughness_factors_are_the_lattice_integrals_of_the_squared_derivatives():
    spacing = 0.05
    nodes = -2.0 + spacing * np.arange(101)
    for order in (1, 2, 3):
        factor = roughness_factor(nodes.shape[0], spacing, order)
        # Every polynomial below the order is in the null space; t^order has the constant difference order! h^order.
        for degree in range(order):
            np.testing.assert_allclose(factor @ nodes**degree, 0.0, atol=1e-6)
        expected = float(np.prod(np.arange(1, order + 1))) ** 2 * spacing * (nodes.shape[0] - order)
        np.testing.assert_allclose(np.sum(np.square(factor @ nodes**order)), expected, rtol=1e-6)
    # The K - 3 third differences are midpoint cells centred on t_1.5 .. t_(K-2.5): together [t_1, t_(K-2)].
    third = roughness_factor(nodes.shape[0], spacing, 3)
    start, stop = nodes[1], nodes[-2]
    exact = 0.5 * (stop - start) + 0.25 * (np.sin(2.0 * stop) - np.sin(2.0 * start))
    np.testing.assert_allclose(np.sum(np.square(third @ np.sin(nodes))), exact, rtol=2e-3)


def test_halving_the_lattice_keeps_every_class_density():
    class_index, offset, design, groups, _cavity = _data(30, 13)
    nodes = np.arange(-8.0, 3.0, 0.05)
    prior = scale_mixture_prior(
        class_index=class_index, log_variance_offset=offset, annotation_design=design, annotation_groups=groups,
        nodes=nodes, floor=nodes[0], top=nodes[-1],
    )
    # A smooth pooled shape that decays to e^-47 at the lattice ends, so the trapezoid sums have no end error.
    bump = -np.square((nodes + 2.5) / 0.8) + 0.3 * np.sin(2.0 * nodes)
    coefficients = np.zeros(prior.coefficient_size)
    coefficients[: prior.pooled_size] = prior.coefficient_map[: prior.grid_size, : prior.pooled_size].T @ (bump - bump.mean())
    hyperparameters = MixtureHyperparameters(coefficients=coefficients, log_smoothing=np.zeros(len(prior.smoothing_blocks)))
    finer, transferred = halved_lattice(prior, hyperparameters)
    fine_density = np.exp(class_log_density(finer, transferred.coefficients))
    # The children sit at different t's: compare against the same analytic density evaluated there.
    child_nodes = finer.log_variance_grid
    child_bump = -np.square((child_nodes + 2.5) / 0.8) + 0.3 * np.sin(2.0 * child_nodes)
    reference = np.exp(child_bump - np.max(child_bump))
    reference /= reference.sum()
    np.testing.assert_allclose(fine_density, np.broadcast_to(reference, fine_density.shape), rtol=2e-3, atol=1e-12)
    np.testing.assert_allclose(log_scale(finer, transferred.coefficients), log_scale(prior, hyperparameters.coefficients), atol=1e-12)


def test_halving_a_three_class_lattice_keeps_every_class_density():
    # The natural end conditions were scalars for a spline over C classes, which scipy accepted
    # only when C equalled their count (two).
    generator = np.random.default_rng(71)
    count = 90
    class_index = np.repeat(np.arange(3), count // 3)
    nodes = np.linspace(np.log(1e-5), np.log(0.5), 12)
    prior = scale_mixture_prior(
        class_index=class_index, log_variance_offset=np.log(generator.uniform(0.3, 1.0, count)), annotation_design=np.zeros((count, 0)),
        annotation_groups=(), nodes=nodes, floor=nodes[0] - 1.0, top=nodes[-1],
    )
    hyperparameters = _hyperparameters(prior, 72)
    finer, moved = halved_lattice(prior, hyperparameters)
    # Compare each class independently against its scalar natural spline at the child midpoints.
    # The midpoints differ from the old nodes; comparing every other value would test different t's.
    from scipy.interpolate import make_interp_spline

    child_nodes = finer.log_variance_grid
    inside = (child_nodes >= nodes[0]) & (child_nodes <= nodes[-1])
    fine = scale_mixture._density_and_scale(finer, moved.coefficients)[0][:, inside]
    coarse = scale_mixture._density_and_scale(prior, hyperparameters.coefficients)[0]
    natural = [(3, 0.0), (4, 0.0)]
    reference = np.asarray([
        make_interp_spline(nodes, values, k=5, bc_type=(natural, natural))(child_nodes[inside])
        for values in coarse
    ])
    np.testing.assert_allclose(np.diff(fine, axis=1), np.diff(reference, axis=1), rtol=1e-9, atol=1e-9)


def test_the_layout_is_a_shared_density_plus_class_deviations_and_the_annotations():
    prior, _cavity = _problem(variant_count=40, seed=7, node_count=12)
    hyperparameters = _hyperparameters(prior, 8)
    coefficients = hyperparameters.coefficients
    basis = prior.coefficient_map[: prior.grid_size, : prior.pooled_size]
    density = (prior.coefficient_map[: prior.density_size] @ coefficients).reshape(prior.class_count, prior.grid_size)
    pooled = basis @ coefficients[: prior.pooled_size]
    for class_position in range(prior.class_count):
        start = prior.pooled_size * (class_position + 1)
        np.testing.assert_allclose(density[class_position], pooled + basis @ coefficients[start : start + prior.pooled_size], atol=1e-12)
    theta = coefficients[prior.pooled_size * (prior.class_count + 1) :]
    np.testing.assert_allclose(log_scale(prior, coefficients), prior.log_variance_offset + prior.scale_design @ theta, atol=1e-12)
    # Profiled: eta_bar's location and width (inside its coordinates) only; the deviations are fully penalized, and
    # the smooth annotation's second-difference null space (two of its three columns) has its own learned ridge.
    assert prior.null_basis.shape[1] == 2
    np.testing.assert_allclose(prior.null_basis[prior.pooled_size :], 0.0, atol=1e-10)
    names = [block.name for block in prior.smoothing_blocks]
    assert names == [
        "pooled roughness", "class 0 deviation roughness", "class 1 deviation roughness",
        "deviation location and width", "annotation group 0", "annotation group 1", "annotation group 1 null space",
    ]
    (null_block,) = (block for block in prior.smoothing_blocks if block.name == "annotation group 1 null space")
    assert null_block.factor.shape[0] == 2
    np.testing.assert_allclose(null_block.factor @ _second_difference(3), 0.0, atol=1e-12)


@pytest.mark.parametrize("node_count", [8, 17, 33])
@pytest.mark.parametrize("offset_group_count", [0, 3])
def test_known_prior_null_space_matches_the_dense_penalty_reference(node_count, offset_group_count):
    prior, _ = _problem(variant_count=40, seed=7, node_count=node_count, offset_group_count=offset_group_count)
    penalty = np.zeros((prior.coefficient_size, prior.coefficient_size))
    for block in prior.smoothing_blocks:
        penalty[np.ix_(block.coordinates, block.coordinates)] += block.factor.T @ block.factor
    values, vectors = np.linalg.eigh(penalty)
    reference = vectors[:, :2]
    assert values[2] > 1e-10
    np.testing.assert_allclose(prior.null_basis.T @ prior.null_basis, np.eye(2), atol=1e-13)
    np.testing.assert_allclose(prior.null_basis @ prior.null_basis.T, reference @ reference.T, atol=2e-9)


def test_fine_lattice_does_not_turn_a_proper_annotation_penalty_into_a_profiled_direction():
    nodes = np.linspace(-1e-3, 1e-3, 17)
    prior = scale_mixture_prior(
        class_index=np.arange(40) % 2, log_variance_offset=np.zeros(40),
        annotation_design=np.arange(40, dtype=float)[:, None],
        annotation_groups=(AnnotationGroup(columns=np.array([0]), penalty=np.eye(1)),),
        nodes=nodes, floor=nodes[0], top=nodes[-1],
    )
    assert prior.null_basis.shape == (prior.coefficient_size, 2)
    np.testing.assert_array_equal(prior.null_basis[prior.pooled_size:], 0.0)


@pytest.mark.parametrize("offset_group_count", [0, 3])
def test_curvature_trace_gradient_matches_finite_differences(offset_group_count):
    prior, cavity = _problem(variant_count=30, seed=15, node_count=12, offset_group_count=offset_group_count)
    hyperparameters = _hyperparameters(prior, 16)
    coefficients = hyperparameters.coefficients
    mapping = prior.coefficient_map
    generator = np.random.default_rng(17)
    root = generator.standard_normal((prior.coefficient_size, prior.coefficient_size))
    weight = root @ root.T / prior.coefficient_size

    def trace_at(point):
        return -float(np.sum(weight * (mapping.T @ _data_objective(prior, point, cavity, _WORKING_BYTES).hessian @ mapping)))

    analytic = _curvature_trace_gradient(prior, coefficients, cavity, weight, _WORKING_BYTES)
    step = 1e-6
    numerical = np.array([(trace_at(coefficients + step * unit) - trace_at(coefficients - step * unit)) / (2.0 * step) for unit in np.eye(coefficients.shape[0])])
    np.testing.assert_allclose(analytic, numerical, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("offset_group_count", [0, 3])
def test_evidence_gradient_in_the_log_weights_matches_finite_differences(offset_group_count):
    # Also with a correction C = B - A that is not zero (a PSD one of the form M'(B_z - A_z)M): the gradient is the
    # B-evidence's own, with W_B in its trace terms, not the fixed-cavity form's.
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12, offset_group_count=offset_group_count)
    hyperparameters = _hyperparameters(prior, 18, log_smoothing=2.0)
    mapping = prior.coefficient_map
    for correction in (INDEPENDENT_EFFECTS, CurvatureCorrection(coefficient_map=mapping, matrix=mapping.T @ (0.3 * np.eye(mapping.shape[0])) @ mapping)):
        evidence = _evidence(prior, hyperparameters.log_smoothing, hyperparameters.coefficients, cavity, correction, _WORKING_BYTES, 0.0)
        assert evidence is not None and evidence.newton_decrement < 1e-12
        step = 1e-4
        numerical = []
        for unit in np.eye(hyperparameters.log_smoothing.shape[0]):
            forward = _evidence(prior, hyperparameters.log_smoothing + step * unit, evidence.coefficients, cavity, correction, _WORKING_BYTES, 0.0)
            backward = _evidence(prior, hyperparameters.log_smoothing - step * unit, evidence.coefficients, cavity, correction, _WORKING_BYTES, 0.0)
            numerical.append((forward.value - backward.value) / (2.0 * step))
        np.testing.assert_allclose(evidence.gradient, np.array(numerical), rtol=1e-5, atol=1e-7)


def test_hyper_step_reaches_a_maximum_of_the_evidence():
    prior, cavity = _problem(variant_count=150, seed=19)
    step = hyper_step(prior, initial_hyperparameters(prior), cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    fitted = step.hyperparameters
    infinite = frozenset(int(position) for position in np.flatnonzero(fitted.log_smoothing == np.inf))
    view, allowed = _restricted_prior(prior, infinite)
    weights = fitted.log_smoothing[np.isfinite(fitted.log_smoothing)]
    correction = INDEPENDENT_EFFECTS
    laplace = _evidence(view, weights, allowed.T @ fitted.coefficients, cavity, correction, _WORKING_BYTES, 0.0)
    assert laplace is not None and laplace.newton_decrement < 1e-10
    # Recomputations of this directional evidence approximation agree within its numerical tolerance.
    base = _corrected(view, weights, laplace, cavity, correction, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert base is not None and abs(step.evidence - base.value) <= _EVIDENCE_TOLERANCE
    for unit in np.eye(weights.shape[0]):
        for direction in (-1.0, 1.0):
            moved_weights = weights + direction * 0.05 * unit
            moved = _corrected(
                view, moved_weights, _evidence(view, moved_weights, base.coefficients, cavity, correction, _WORKING_BYTES, 0.0), cavity, correction,
                _WORKING_BYTES, _EVIDENCE_TOLERANCE,
            )
            # The step certifies that a nearby move gains at most the tolerance, and each computed V is certified to it:
            # the computed difference is at most three tolerances.
            assert moved is None or moved.value <= base.value + 3.0 * _EVIDENCE_TOLERANCE
    # The B-evidence's own stationarity is certified: a Newton step on its differences gains at most the tolerance.
    assert step.stationarity_gain <= _EVIDENCE_TOLERANCE


def test_the_fit_does_not_depend_on_the_lattice_spacing():
    prior, cavity = _problem(variant_count=150, seed=19)
    coarse = hyper_step(prior, initial_hyperparameters(prior), cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    finer, start = halved_lattice(prior, coarse.hyperparameters)
    # At the same hyperparameters the two lattices are quadratures of one model with the same floor: the spacing bound
    # holds the trapezoid error of sum_j log Z_j to the tolerance the lattice is built to on each, so the two sums
    # agree to twice it. (Two separate fits agree only as far as V, flat to the tolerance at its maximum, determines
    # the hyperparameters, so their means are not compared.)
    coarse_moments = tilted_moments(prior, coarse.hyperparameters, cavity, _WORKING_BYTES)
    transferred_moments = tilted_moments(finer, start, cavity, _WORKING_BYTES)
    assert abs(float(np.sum(transferred_moments.log_normalizer - coarse_moments.log_normalizer))) <= 2.0 * _LATTICE_TOLERANCE
    # This fixture's refitted directional objective agrees across the grids within the numerical tolerance.
    fine = hyper_step(finer, start, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    np.testing.assert_allclose(fine.evidence, coarse.evidence, atol=2.0 * _EVIDENCE_TOLERANCE)


@pytest.mark.parametrize("ratio", [1e-3, 0.5, 1.0, 2.0, 1e3])
def test_the_noise_gain_is_never_negative(ratio):
    assert noise_gain(0.5 * ratio, 0.5, 300, 10) >= 0.0


def test_the_floor_bounds_the_flat_kernel_error_and_the_top_is_the_largest_mode():
    generator = np.random.default_rng(23)
    precision = generator.uniform(10.0, 1000.0, 50)
    shift = precision * generator.normal(0.0, 0.3, 50)
    offset = np.log(generator.uniform(0.2, 1.0, 50))
    tolerance = 1e-4
    floor = kernel_floor(precision, shift, offset, tolerance)
    variance = np.exp(offset + floor)
    log_kernel = 0.5 * np.square(shift) * variance / (1.0 + variance * precision) - 0.5 * np.log1p(variance * precision)
    assert np.sum(np.abs(log_kernel)) <= tolerance
    bound = 0.5 * variance * np.abs(np.square(shift) - precision) + 0.25 * np.square(variance * precision)
    np.testing.assert_allclose(np.sum(bound), tolerance, rtol=1e-10)
    top = kernel_top(precision, shift, offset, floor)
    grid = np.linspace(top, top + 10.0, 200)
    kernel = np.exp(offset[:, None] + grid[None, :])
    values = 0.5 * np.square(shift)[:, None] * kernel / (1.0 + kernel * precision[:, None]) - 0.5 * np.log1p(kernel * precision[:, None])
    assert np.all(np.diff(values, axis=1) <= 1e-12)


def test_the_derived_spacing_certifies_the_lattice_sum():
    class_index, offset, _design, _groups, cavity = _data(80, 25)
    floor = kernel_floor(cavity.precision, cavity.shift, offset, 1e-3)
    top = kernel_top(cavity.precision, cavity.shift, offset, floor)
    centre, width = 0.5 * (floor + top), (top - floor) / 8.0
    extent = (centre - 8.0 * width, centre + 8.0 * width)

    def lattice_prior(spacing):
        nodes = np.arange(extent[0], extent[1], spacing)
        return scale_mixture_prior(
            class_index=np.zeros(class_index.shape[0], dtype=np.int64), log_variance_offset=offset,
            annotation_design=np.zeros((class_index.shape[0], 0)), annotation_groups=(), nodes=nodes, floor=floor, top=top,
        )

    def log_normal(prior):
        # The same continuous log-normal on every lattice.
        eta = -0.5 * np.square((prior.log_variance_grid - centre) / width)
        coefficients = np.zeros(prior.coefficient_size)
        coefficients[: prior.pooled_size] = prior.coefficient_map[: prior.grid_size, : prior.pooled_size].T @ (eta - eta.mean())
        return MixtureHyperparameters(coefficients=coefficients, log_smoothing=np.zeros(len(prior.smoothing_blocks)))

    tolerance = 1e-6
    reference_prior = lattice_prior((extent[1] - extent[0]) / 1000.0)
    spacing = spacing_bound(quadrature_majorant_ratio(reference_prior, log_normal(reference_prior), cavity, _WORKING_BYTES), tolerance)
    coarse_prior = lattice_prior(spacing)
    coarse = tilted_moments(coarse_prior, log_normal(coarse_prior), cavity, _WORKING_BYTES).log_normalizer
    reference = tilted_moments(reference_prior, log_normal(reference_prior), cavity, _WORKING_BYTES).log_normalizer
    assert np.sum(np.abs(coarse - reference)) <= tolerance


def test_the_derived_lattice_is_uniform_and_covers_the_kernel_range():
    _class_index, offset, _design, _groups, cavity = _data(60, 27)
    nodes, floor, top = derived_lattice(cavity.precision, cavity.shift, offset, 1e-3)
    assert floor == kernel_floor(cavity.precision, cavity.shift, offset, 1e-3)
    assert top == kernel_top(cavity.precision, cavity.shift, offset, floor)
    np.testing.assert_allclose(np.diff(nodes), spacing_bound(60.0, 1e-3), rtol=1e-12)
    assert nodes[0] <= floor - (top - floor) + 1e-12 and nodes[-1] >= top + (top - floor) - 1e-12


def test_relattice_extends_the_log_tails_linearly_and_keeps_the_density_inside():
    class_index, offset, design, groups, _cavity = _data(30, 29)
    nodes = np.arange(-8.0, 3.0, 0.05)
    prior = scale_mixture_prior(
        class_index=class_index, log_variance_offset=offset, annotation_design=design, annotation_groups=groups,
        nodes=nodes, floor=nodes[0], top=nodes[-1],
    )
    bump = -np.square((nodes + 2.5) / 0.8) + 0.3 * np.sin(2.0 * nodes)
    coefficients = np.zeros(prior.coefficient_size)
    coefficients[: prior.pooled_size] = prior.coefficient_map[: prior.grid_size, : prior.pooled_size].T @ (bump - bump.mean())
    hyperparameters = MixtureHyperparameters(coefficients=coefficients, log_smoothing=np.zeros(len(prior.smoothing_blocks)))
    wider = np.arange(-12.0, 6.0, 0.05)
    moved, transferred = relattice(prior, hyperparameters, wider, -9.0, 4.0)
    old_log_density = class_log_density(prior, hyperparameters.coefficients)
    new_log_density = class_log_density(moved, transferred.coefficients)
    inside = (wider >= nodes[0] - 1e-9) & (wider <= nodes[-1] + 1e-9)
    # Inside the old lattice the density per unit t is unchanged, up to the constant normalization shifts.
    difference = new_log_density[:, inside] - old_log_density[:, np.searchsorted(nodes, wider[inside] - 1e-9)]
    np.testing.assert_allclose(difference - difference[:, :1], 0.0, atol=1e-6)
    # Outside it the log density continues as the polynomial of degree ROUGHNESS_ORDER - 1 the end derivatives set
    # (the natural spline's own continuation, of no roughness): its differences of the roughness order vanish there.
    outside = np.flatnonzero(wider > nodes[-1] + 0.2)
    np.testing.assert_allclose(np.diff(new_log_density[:, outside], n=scale_mixture.ROUGHNESS_ORDER, axis=1), 0.0, atol=1e-8)
    assert moved.kernel_floor == -9.0 and moved.kernel_top == 4.0


def _block_residuals(prior, coefficients):
    return np.array([float(np.linalg.norm(block.factor @ coefficients[block.coordinates])) for block in prior.smoothing_blocks])


@pytest.mark.parametrize("curvature", [-0.3, 0.3])
def test_relattice_keeps_every_block_at_lambda_infinity_in_its_null_space(curvature):
    # A D3 block at lambda = infinity holds a quadratic log g; the transfer to a halved, a wider and a shifted lattice
    # must keep it one exactly, keep zero deviations zero (the least-squares transfer split a shared quadratic two
    # thirds pooled and one third per deviation, and the deviation functionals then penalized it), and leave the
    # density inside the old lattice unchanged.
    class_index, offset, design, groups, _cavity = _data(30, 29)
    nodes = np.arange(-8.0, 3.0, 0.25)
    prior = scale_mixture_prior(
        class_index=class_index, log_variance_offset=offset, annotation_design=design, annotation_groups=groups,
        nodes=nodes, floor=nodes[0], top=nodes[-1],
    )
    quadratic = curvature * np.square(nodes + 2.5) + 0.4 * nodes
    coefficients = np.zeros(prior.coefficient_size)
    coefficients[: prior.pooled_size] = prior.coefficient_map[: prior.grid_size, : prior.pooled_size].T @ (quadratic - quadratic.mean())
    hyperparameters = MixtureHyperparameters(coefficients=coefficients, log_smoothing=np.full(len(prior.smoothing_blocks), np.inf))
    scale = float(np.linalg.norm(coefficients))
    for moved, transferred in (
        halved_lattice(prior, hyperparameters),
        relattice(prior, hyperparameters, np.arange(-12.0, 7.0, 0.25), -12.0, 6.75),
        relattice(prior, hyperparameters, nodes + 2.0, nodes[0] + 2.0, nodes[-1] + 2.0),
    ):
        residuals = _block_residuals(moved, transferred.coefficients)
        assert np.all(residuals <= 64 * scale_mixture._EPSILON * moved.coefficient_size * scale * max(float(np.linalg.norm(block.factor)) for block in moved.smoothing_blocks))
        assert np.all(transferred.coefficients[moved.pooled_size : moved.pooled_size * (1 + moved.class_count)] == 0.0)
        new_nodes = moved.log_variance_grid
        inside = (new_nodes >= nodes[0] - 1e-9) & (new_nodes <= nodes[-1] + 1e-9)
        expected = curvature * np.square(new_nodes[inside] + 2.5) + 0.4 * new_nodes[inside]
        got = scale_mixture._density_and_scale(moved, transferred.coefficients)[0][0, inside]
        np.testing.assert_allclose(got - got.mean(), expected - expected.mean(), atol=1e-8)


def _log_normal_problem(seed: int):
    """One class, no annotations, effects whose variances are log-normal: the null model is the truth."""
    generator = np.random.default_rng(seed)
    variant_count = 400
    log_variance = generator.normal(np.log(0.02), 1.2, variant_count)
    precision = generator.uniform(100.0, 800.0, variant_count)
    effect = generator.standard_normal(variant_count) * np.exp(0.5 * log_variance)
    shift = precision * (effect + generator.standard_normal(variant_count) / np.sqrt(precision))
    offset = np.zeros(variant_count)
    nodes, floor, top = derived_lattice(precision, shift, offset, 1e-3)
    prior = scale_mixture_prior(
        class_index=np.zeros(variant_count, dtype=np.int64), log_variance_offset=offset, annotation_design=np.zeros((variant_count, 0)),
        annotation_groups=(), nodes=nodes, floor=floor, top=top,
    )
    return prior, Cavity(precision=precision, shift=shift)


def _best_log_normal(prior, cavity):
    """x of the log-normal density of most evidence, over a grid of places and widths."""
    nodes, basis = prior.log_variance_grid, prior.coefficient_map[: prior.grid_size, : prior.pooled_size]
    best, highest = None, -np.inf
    for centre in np.linspace(prior.kernel_floor, prior.kernel_top, 60):
        for width in np.exp(np.linspace(np.log(nodes[1] - nodes[0]), np.log(prior.kernel_top - prior.kernel_floor), 40)):
            log_density = -0.5 * np.square((nodes - centre) / width)
            candidate = np.zeros(prior.coefficient_size)
            candidate[: prior.pooled_size] = basis.T @ (log_density - log_density.mean())
            value = _data_value(prior, candidate, cavity, _WORKING_BYTES)
            if value > highest:
                best, highest = candidate, value
    return best


@pytest.mark.slow
def test_the_hyper_steps_evidence_is_at_least_the_exact_infinity_edges():
    prior, cavity = _log_normal_problem(33)
    step = hyper_step(prior, initial_hyperparameters(prior), cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    view, allowed = _restricted_prior(prior, frozenset({0}))
    start = _best_log_normal(prior, cavity)
    correction = INDEPENDENT_EFFECTS
    edge = _corrected(
        view, np.zeros(0), _evidence(view, np.zeros(0), allowed.T @ start, cavity, correction, _WORKING_BYTES, _EVIDENCE_TOLERANCE), cavity, correction,
        _WORKING_BYTES, _EVIDENCE_TOLERANCE,
    )
    assert edge is not None
    # Both are certified V, each to the tolerance.
    assert step.evidence >= edge.value - _EVIDENCE_TOLERANCE


@pytest.mark.parametrize("seed", (101, 202, 303))
def test_a_null_annotation_is_penalized_at_an_interior_optimum_or_the_infinity_edge(seed):
    # The lambda = 0 "edge" profiled a block under a flat prior, whose value bounds every proper-prior V; the search
    # took it and left a null annotation unpenalized. With the edge gone, every weight is either at the infinity edge
    # or inside its resolvable range, never below it.
    prior, cavity = annotated_problem(seed, effect=0.0)
    step = hyper_step(prior, initial_hyperparameters(prior), cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    weights = step.hyperparameters.log_smoothing
    assert not np.any(weights == -np.inf), weights
    bounds = _smoothing_bounds(prior, _data_objective(prior, initial_hyperparameters(prior).coefficients, cavity, _WORKING_BYTES))
    for weight, (lower, _upper) in zip(weights, bounds):
        assert weight == np.inf or weight >= lower, (weights, bounds)
    # The annotation's own weight stands above that end, where the penalty no longer sees the data.
    assert weights[1] > bounds[1][0]


def test_quadrature_corrections_are_the_exact_integrals_along_the_standardized_directions():
    prior, cavity = _problem(variant_count=60, seed=39, node_count=12)
    hyperparameters = _hyperparameters(prior, 40, log_smoothing=2.0)
    evidence = _evidence(prior, hyperparameters.log_smoothing, hyperparameters.coefficients, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, 0.0)
    assert evidence is not None
    corrections, _reached = _laplace_corrections(prior, hyperparameters.log_smoothing, evidence, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, 0.0)
    _value, directions = prior_evidence._standardized(prior, hyperparameters.log_smoothing, evidence.coefficients, cavity, _WORKING_BYTES)
    value = _data_value(prior, evidence.coefficients, cavity, _WORKING_BYTES) - _penalty_value(prior, hyperparameters.log_smoothing, evidence.coefficients)[0]
    steps = np.linspace(-12.0, 12.0, 4801)
    for index in np.argsort(-np.abs(corrections))[:3]:
        line = np.array([
            _data_value(prior, evidence.coefficients + step * directions[:, index], cavity, _WORKING_BYTES)
            - _penalty_value(prior, hyperparameters.log_smoothing, evidence.coefficients + step * directions[:, index])[0]
            for step in steps
        ])
        reference = np.log(np.trapz(np.exp(line - value), steps)) - 0.5 * np.log(2.0 * np.pi)
        np.testing.assert_allclose(corrections[index], reference, atol=1e-6)


def test_v_is_charged_the_error_its_integrals_reached_not_the_one_asked_for():
    # A certificate at a tolerance keeps that tolerance for what is left to gain: V's own error stays far below it.
    prior, cavity = _problem(variant_count=60, seed=39, node_count=12)
    hyperparameters = _hyperparameters(prior, 40, log_smoothing=2.0)
    evidence = _evidence(prior, hyperparameters.log_smoothing, hyperparameters.coefficients, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, 0.0)
    assert evidence is not None
    exact, *others = (
        prior_evidence._corrected(prior, hyperparameters.log_smoothing, evidence, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, tolerance) for tolerance in (0.0, 1.0, 0.1, 1.0 / 128.0)
    )
    for tolerance, corrected in zip((1.0, 0.1, 1.0 / 128.0), others):
        charged = corrected.error - evidence.error
        assert abs(corrected.value - exact.value) <= charged + exact.error - evidence.error
        assert charged < 0.25 * tolerance


@pytest.mark.parametrize("open_weights", ((4, 5), (1, 5), (2, 3), (0, 3)))
def test_v_is_never_above_what_the_data_can_gain(open_weights):
    """V is the log of a mean of exp(E) over priors, so it is at most the largest E, and no prior gains more than the best effects do in likelihood, l' Lambda^-1 l / 2. Here
    all the density's mass lies on variances the data can't see: E is 0, no effect moves, and the cavities held at that place promise five times what correlated
    columns can give together. Two weights are so small that V's lines run far out from there."""
    generator = np.random.default_rng(1)
    variant_count, people, nodes = 60, 300, np.linspace(np.log(1e-12), np.log(0.5), 12)
    position = generator.uniform(-1.0, 1.0, variant_count)
    prior = scale_mixture_prior(
        class_index=(generator.random(variant_count) < 0.35).astype(np.int64), log_variance_offset=np.log(generator.uniform(0.3, 1.0, variant_count)),
        annotation_design=np.column_stack([(generator.random(variant_count) < 0.4).astype(float), position, position**2, position**3]),
        annotation_groups=(AnnotationGroup(columns=np.array([0]), penalty=np.eye(1)), AnnotationGroup(columns=np.array([1, 2, 3]), penalty=np.eye(3))),
        nodes=nodes, floor=nodes[0] - 1.0, top=nodes[-1],
    )
    columns = generator.standard_normal((people, variant_count)) + 1.5 * np.repeat(generator.standard_normal((people, variant_count // 10)), 10, axis=1)
    columns = (columns - columns.mean(axis=0)) / columns.std(axis=0)
    effects = np.where(generator.random(variant_count) < 0.1, generator.normal(0.0, 0.2, variant_count), 0.0)
    outcome = columns @ effects + generator.standard_normal(people)
    likelihood, linear = columns.T @ columns, columns.T @ (outcome - outcome.mean())
    spacing = nodes[1] - nodes[0]
    place = scale_mixture.log_normal_hyperparameters(prior, nodes[0] - 3.0 * spacing, 0.3 * spacing)
    weights = np.full(len(prior.smoothing_blocks), np.inf)
    weights[list(open_weights)] = -3.15, -10.03
    cavity, moments = dense_mean_field(prior, place.coefficients, likelihood, linear, np.zeros(variant_count), _WORKING_BYTES)
    correction = prior_curvature.curvature_correction(
        prior, place.coefficients, cavity, dense_mean_field_curvature(likelihood, moments), _WORKING_BYTES, _EVIDENCE_TOLERANCE,
        dense_mean_field_coupling(likelihood, moments),
    )
    evidence = _data_value(prior, place.coefficients, cavity, _WORKING_BYTES)
    assert abs(evidence) < 1e-6, "no effect at all"
    state = prior_search._outer_state(prior, replace(place, log_smoothing=weights), _stub_point(prior, cavity, evidence_offset=0.0), correction, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    # No value at all would be an answer as well.
    assert state is None or state.value <= 0.5 * float(linear @ np.linalg.solve(likelihood, linear)) + state.error + _EVIDENCE_TOLERANCE


@pytest.mark.parametrize("measured", ([6.0, 2.0], [3.0, 3.5, 9.0, 9.0], [-0.5]))
def test_a_plan_searches_again_only_with_a_higher_coupling_and_ends_where_the_measured_v_holds(monkeypatch, measured):
    """V at a search's end is 10 less the coupling there. A search is repeated only where the measured coupling lowers its V, and always with the measured one."""
    searched = []

    def search(_prior, _hyperparameters, _cavity, correction, *_rest):
        searched.append(correction.ratio)
        ratio = measured[len(searched) - 1]
        return SimpleNamespace(evidence=10.0 - correction.ratio, measured=lambda: (ratio, SimpleNamespace(evidence=10.0 - ratio)))

    patch_engine(monkeypatch, "_searched_step", search)
    correction = CurvatureCorrection(coefficient_map=np.eye(1), matrix=np.zeros((1, 1)), coupling=lambda _means: 0.0)
    step = prior_search.hyper_step(None, None, None, correction, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    raised = [0.0, *(ratio for before, ratio in zip([0.0, *measured], measured) if ratio > before)]
    assert searched == raised[: len(searched)] and searched == sorted(searched)
    assert step.evidence == 10.0 - measured[len(searched) - 1] >= 10.0 - searched[-1] - _EVIDENCE_TOLERANCE


def test_the_kronrod_rule_is_quadpacks():
    # The embedded Gauss rule is the 7-point Gauss-Legendre rule, and the 15-point Kronrod rule integrates every
    # polynomial of degree 22 exactly (3 n + 1 for n = 7).
    nodes = np.concatenate([-line_integrals._KRONROD_NODES[:-1], line_integrals._KRONROD_NODES[::-1]])
    kronrod = np.concatenate([line_integrals._KRONROD_WEIGHTS[:-1], line_integrals._KRONROD_WEIGHTS[::-1]])
    gauss = np.concatenate([line_integrals._GAUSS_WEIGHTS[:-1], line_integrals._GAUSS_WEIGHTS[::-1]])
    gauss_nodes, gauss_weights = np.polynomial.legendre.leggauss(7)
    np.testing.assert_allclose(np.sort(nodes[gauss > 0.0]), np.sort(gauss_nodes), atol=1e-15)
    np.testing.assert_allclose(gauss[gauss > 0.0][np.argsort(nodes[gauss > 0.0])], gauss_weights[np.argsort(gauss_nodes)], atol=1e-15)
    for degree in range(23):
        exact = (1.0 - (-1.0) ** (degree + 1)) / (degree + 1)
        assert abs(float(kronrod @ nodes**degree) - exact) <= 1e-14


def test_the_line_values_are_the_penalized_objective_at_each_step(monkeypatch):
    # One batched pass along x + t b must give F - P at every step, also when the variants are cut into many chunks.
    prior, cavity = _problem(variant_count=60, seed=51, node_count=12)
    hyperparameters = _hyperparameters(prior, 52, log_smoothing=1.0)
    moving = 0.3 * np.random.default_rng(53).standard_normal(prior.coefficient_size)
    # A direction with no scale part keeps every kernel row: its steps are one product over the nodes.
    still = moving.copy()
    still[prior.coefficient_size - prior.scale_size :] = 0.0
    steps = np.array([-3.0, -0.4, 0.0, 0.9, 2.5])
    for piece, direction in ((1 << 25, moving), (1 << 12, moving), (1 << 25, still), (1 << 12, still)):
        monkeypatch.setattr(memory_broker, "HOST_PIECE_BYTES", piece)
        values = _line(prior, hyperparameters.log_smoothing, hyperparameters.coefficients, direction, cavity, _WORKING_BYTES)(steps)
        expected = np.array([
            _data_value(prior, hyperparameters.coefficients + step * direction, cavity, _WORKING_BYTES)
            - _penalty_value(prior, hyperparameters.log_smoothing, hyperparameters.coefficients + step * direction)[0]
            for step in steps
        ])
        np.testing.assert_allclose(values, expected, rtol=1e-12, atol=1e-12 * float(np.max(np.abs(expected))))


def test_the_line_integral_matches_a_tight_quadrature_to_its_share():
    prior, cavity = _problem(variant_count=60, seed=39, node_count=12)
    hyperparameters = _hyperparameters(prior, 40, log_smoothing=2.0)
    posterior = INDEPENDENT_EFFECTS
    evidence = _evidence(prior, hyperparameters.log_smoothing, hyperparameters.coefficients, cavity, posterior, _WORKING_BYTES, 0.0)
    assert evidence is not None
    corrections, _reached = _laplace_corrections(prior, hyperparameters.log_smoothing, evidence, cavity, posterior, _WORKING_BYTES, 0.0)
    _value, directions = prior_evidence._standardized(prior, hyperparameters.log_smoothing, evidence.coefficients, cavity, _WORKING_BYTES)
    value = evidence.penalized_value
    share = _EVIDENCE_TOLERANCE / 16.0
    for index in np.argsort(-np.abs(corrections))[:3]:
        direction = directions[:, index]
        found = _line_log_integral(prior, hyperparameters.log_smoothing, evidence.coefficients, direction, value, cavity, _WORKING_BYTES, share)

        def integrand(step: float) -> float:
            point = evidence.coefficients + step * direction
            return float(np.exp(
                _data_value(prior, point, cavity, _WORKING_BYTES) - _penalty_value(prior, hyperparameters.log_smoothing, point)[0] - value
            ))

        integral, _error = quad(integrand, -np.inf, np.inf, epsabs=0.0, epsrel=1e-12)
        assert abs(found - (np.log(integral) - 0.5 * np.log(2.0 * np.pi))) <= share


@pytest.mark.parametrize("seen_in", [1, 2])
def test_a_spike_on_one_rounds_node_costs_the_first_round_nothing_and_later_ones_the_handled_error(monkeypatch, seen_in):
    # A spike on a node inflates that round's total, and the next round misses it. The first round settles no interval, so
    # nothing is held to its total and the integral comes out right (the spike is 2e-4 of it). In the second round the rough
    # left half-line settles against the inflated total, which then falls below what the settled errors allow while every open
    # interval is within its share: an error the callers handle, where it was numpy's empty-concatenate ValueError.
    from types import SimpleNamespace

    nodes = np.concatenate([-line_integrals._KRONROD_NODES[:-1], line_integrals._KRONROD_NODES[::-1]])
    point = 0.5 + 0.5 * nodes[3] if seen_in == 1 else 0.75 + 0.25 * nodes[3]
    spike = (1.0 - point) / point

    def log_integrand(steps: np.ndarray) -> np.ndarray:
        # In logs, so that the right half-line is the subtracted Gaussian to the last bit: a rounding error left of it would
        # choose where the first round cuts that half-line, and another cut passes the spike by.
        base = -0.5 * np.square(np.where(steps < 0.0, steps / 0.02, steps))
        return np.logaddexp(base, np.log(1e5) - 0.5 * np.square((steps - spike) / 1e-9))

    def integral() -> float:
        return line_integrals._line_log_integrals(SimpleNamespace(density_size=1), None, None, np.zeros((1, 1)), 0.0, None, _WORKING_BYTES, 1e-3)[0][0]

    patch_engine(monkeypatch, "_lines", lambda *arguments: lambda steps: {column: log_integrand(step) for column, step in steps.items()})
    if seen_in == 1:
        assert integral() == pytest.approx(np.log(0.5 * (1.0 + 0.02)), abs=1e-3)
    else:
        with pytest.raises(FloatingPointError, match="settled against an earlier total"):
            integral()


def test_a_line_integral_whose_finite_nodes_sum_past_double_precision_raises_at_once(monkeypatch):
    # Every node's integrand is finite and their weighted sum is not: the error was nan, no interval ever settled, and
    # the open intervals doubled until they filled the working budget, which is the machine's memory in a real fit.
    from types import SimpleNamespace

    rounds = []

    def lines(steps: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
        rounds.append(len(steps))
        return {column: np.log(1.5e308) - 2.0 * np.log1p(np.abs(step)) for column, step in steps.items()}

    patch_engine(monkeypatch, "_lines", lambda *arguments: lines)
    with pytest.raises(FloatingPointError, match="rises past its value at x"):
        line_integrals._line_log_integrals(SimpleNamespace(density_size=1), None, None, np.zeros((1, 1)), 0.0, None, _WORKING_BYTES, 1e-3)
    assert rounds == [1]


def _rounds_of_lines(monkeypatch, height, share):
    """The log integral of exp(height(t)) over the unit Gaussian's, the error reached, and the rounds it took."""
    from types import SimpleNamespace

    rounds = []

    def lines(steps: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
        rounds.append(len(steps))
        with np.errstate(over="ignore"):
            return {column: height(step) for column, step in steps.items()}

    patch_engine(monkeypatch, "_lines", lambda *arguments: lines)
    logs, reached, _rules = line_integrals._line_log_integrals(SimpleNamespace(density_size=1), None, None, np.zeros((1, 1)), 0.0, None, _WORKING_BYTES, share)
    return float(logs[0]), float(reached[0]), len(rounds)


@pytest.mark.parametrize(("skew", "in_one_round"), [(0.001, True), (0.3, False)])
def test_a_line_integral_near_the_unit_gaussian_settles_in_one_round(monkeypatch, skew, in_one_round):
    # exp(-(e^(-a t) - 1 + a t) / a^2) has the unit Gaussian's curvature at 0, and its integral is Gamma(k) (e / k)^k / a
    # with k = 1 / a^2: over sqrt(2 pi), Stirling's series. Only its difference from the Gaussian is left to integrate.
    share = 1e-5
    found, reached, rounds = _rounds_of_lines(monkeypatch, lambda step: -(np.expm1(-skew * step) + skew * step) / skew**2, share)
    assert abs(found - (skew**2 / 12.0 - skew**6 / 360.0)) <= reached <= share
    assert (rounds == 1) == in_one_round


def test_a_line_integral_sees_cliffs_between_its_first_nodes(monkeypatch):
    # Cut off at -.3745 and at a place between the nodes .148 and .261, which the first round can't tell from any other
    # between them. QUADPACK's estimate for the joined half-lines passes through zero as the quartic grows: 2e-6 at .34,
    # where the first round is .077 off.
    share = 1e-4
    for right in np.linspace(0.15, 0.26, 12):
        for quartic in np.linspace(0.0, 0.5, 11):
            def height(step, right=right, quartic=quartic):
                return np.where((step > -0.3745) & (step < right), -0.5 * step**2 - quartic * step**4, -120.0 - 0.5 * step**2)

            exact, _error = quad(lambda step: float(np.exp(height(np.float64(step)))), -0.3745, right, epsabs=0.0, epsrel=1e-12)
            found, _reached, rounds = _rounds_of_lines(monkeypatch, height, share)
            assert rounds > 1
            assert abs(found - np.log(exact / np.sqrt(2.0 * np.pi))) <= share


@pytest.mark.xfail(strict=True, reason="known limit: the first round takes the integrand for monotone between two nodes")
def test_a_line_integral_sees_a_hill_between_its_first_nodes(monkeypatch):
    # A second hill of width .2 and height 1 at 5.25 adds a fifth of the unit Gaussian's integral. No line of a fitted
    # model has shown one; at width .4 none was missed.
    share = 1e-3
    found, _reached, _rounds = _rounds_of_lines(monkeypatch, lambda step: np.logaddexp(-0.5 * step**2, -0.5 * ((step - 5.25) / 0.2) ** 2), share)
    assert abs(found - np.log(1.2)) <= share


def test_a_non_finite_curvature_is_not_resolvably_positive_definite():
    # eigvalsh and cholesky pass a nan through without raising; solve_triangular's ValueError reached no handler.
    matrix = np.eye(3)
    matrix[1, 2] = matrix[2, 1] = np.nan
    with pytest.raises(np.linalg.LinAlgError, match="not finite"):
        prior_evidence._profiled_factor(matrix, np.zeros((3, 0)), np.eye(3))


@pytest.mark.parametrize("ratio", [1.0, 1e-9, 1e-18, 1e18])
def test_the_penalty_s_determinant_and_slopes_hold_for_weights_far_apart(ratio):
    # Weights 1 and r on the same coordinates, S = R'R + r I with RR' = [[2, 1], [1, 2]] of eigenvalues 1 and 3: |S| = r (r + 1) (r + 3).
    # At r = 1e-18 S itself, in double precision, is R'R: its determinant had lost r, 20.7 nats of V.
    from types import SimpleNamespace

    blocks = (
        scale_mixture.SmoothingBlock("rough", np.arange(3), np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])), scale_mixture.SmoothingBlock("whole", np.arange(3), np.eye(3)),
    )
    stacked = SimpleNamespace(smoothing_blocks=blocks, stacked_factors=np.vstack([block.factor for block in blocks]))
    determinant, slopes = prior_evidence._penalty_determinant(stacked, np.log([1.0, ratio]))
    assert determinant == pytest.approx(np.log(ratio) + np.log1p(ratio) + np.log(3.0 + ratio), rel=1e-12)
    np.testing.assert_allclose(slopes, [1.0 / (1.0 + ratio) + 3.0 / (3.0 + ratio), 1.0 + ratio / (1.0 + ratio) + ratio / (3.0 + ratio)], rtol=1e-9)


@pytest.mark.parametrize("infinite", [frozenset(), frozenset({1}), frozenset({0, 3})])
def test_a_square_stack_of_penalties_has_the_determinant_and_slopes_of_the_pivoted_factorization(infinite):
    # One more row of zeros changes neither S nor its determinant, and sends the same penalties through the pivoted QR.
    prior, _cavity = _problem(variant_count=60, seed=39, node_count=12)
    view, _allowed = _restricted_prior(prior, infinite)
    size, blocks = view.coefficient_size, view.smoothing_blocks
    assert view.stacked_factors.shape[0] == view.stacked_factors.shape[1] == size - view.null_basis.shape[1]
    weights = np.random.default_rng(3).uniform(-25.0, 25.0, len(blocks))
    longer = replace(view, smoothing_blocks=(*blocks, scale_mixture.SmoothingBlock("nothing", np.arange(size), np.zeros((1, size)))))
    determinant, slopes = prior_evidence._penalty_determinant(view, weights)
    reference, reference_slopes = prior_evidence._penalty_determinant(longer, np.append(weights, 0.0))
    assert determinant == pytest.approx(reference, rel=1e-11)
    np.testing.assert_allclose(slopes, reference_slopes[:-1], rtol=1e-9)
    assert reference_slopes[-1] == 0.0


@pytest.mark.parametrize("silent", [None, 1], ids=["all answer", "one has no value"])
def test_a_weight_whose_trials_have_no_value_was_not_tried(monkeypatch, silent):
    """Every weight starts at infinity, and V is a nat lower wherever a trial has a value. For one weight no start has one: what that weight would
    gain nobody knows, so the search leaves it out of those it tried."""
    prior, cavity = annotated_problem(101)
    start = initial_hyperparameters(prior)
    bounds = _smoothing_bounds(prior, _data_objective(prior, start.coefficients, cavity, _WORKING_BYTES))
    everything, edge_evidence = frozenset(range(len(bounds))), prior_evidence._edge_evidence

    def trial(view, weights, infinite, *arguments, screen=None, **keywords):
        if screen is None:
            return edge_evidence(view, weights, infinite, *arguments, **keywords)
        return None if everything - infinite == {silent} else screen - 1.0

    patch_engine(monkeypatch, "_edge_evidence", trial)
    weights, _coefficients, _evidence_there, tried = prior_evidence._maximize_evidence(
        prior, np.full(len(bounds), np.inf), start.coefficients, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, bounds, _EVIDENCE_TOLERANCE,
    )
    assert np.all(weights == np.inf) and tried == everything - {silent}


def test_a_weight_that_lost_with_a_smaller_coupling_is_tried_again_only_where_it_could_still_win(monkeypatch):
    """The first search tries every weight and each loses by a nat. With a larger coupling V is no higher anywhere: the second search needs no trial and ends as
    the first did, and where one trial had come higher than V is now, that weight alone is tried."""
    prior, cavity = annotated_problem(101)
    start = initial_hyperparameters(prior)
    bounds = _smoothing_bounds(prior, _data_objective(prior, start.coefficients, cavity, _WORKING_BYTES))
    everything, edge_evidence, asked = frozenset(range(len(bounds))), prior_evidence._edge_evidence, []

    def trial(view, weights, infinite, *arguments, screen=None, **keywords):
        if screen is None:
            return edge_evidence(view, weights, infinite, *arguments, **keywords)
        asked.append(infinite)
        return screen - 1.0

    patch_engine(monkeypatch, "_edge_evidence", trial)

    def searched(**known):
        asked.clear()
        weights, _coefficients, evidence, tried = prior_evidence._maximize_evidence(
            prior, np.full(len(bounds), np.inf), start.coefficients, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, bounds, _EVIDENCE_TOLERANCE, **known,
        )
        assert np.all(weights == np.inf) and tried == everything
        return evidence.value, set(asked)

    found, again = {}, {}
    singles = {everything - {position} for position in everything}
    value, first = searched(found=found)
    assert first == singles == set(found)
    assert searched(before=found, found=again) == (value, set()) and again == found
    near = everything - {1}
    assert searched(before=found | {near: value + 5.0}) == (value, {near})


def test_a_trial_below_its_screen_says_how_high_it_came():
    """A trial that loses answers with its Laplace V, the one the same place has without a screen; one above its screen answers as if there were none."""
    prior, cavity = _problem(variant_count=60, seed=39, node_count=12)
    hyperparameters = _hyperparameters(prior, 40, log_smoothing=2.0)
    arguments = (prior, hyperparameters.log_smoothing, hyperparameters.coefficients, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    best = prior_evidence._certified_evidence(*arguments)
    assert prior_evidence._certified_evidence(*arguments, screen=best.laplace_value) == best.laplace_value
    assert prior_evidence._certified_evidence(*arguments, screen=best.laplace_value - 1.0).value == best.value


def test_a_trait_with_no_effect_above_the_noise_still_gets_a_lattice_and_a_fit_start():
    # prior-terms' case: every single-variant likelihood is flat to the tolerance, so the kernel range is empty.
    generator = np.random.default_rng(71)
    count = 400
    precision = np.full(count, 4.0)
    shift = 4.0 * 0.1 * generator.standard_normal(count)
    frequency = generator.uniform(0.01, 0.5, count)
    offset = np.log(generator.uniform(0.3, 1.0, count)) + np.log(2.0 * frequency * (1.0 - frequency))
    nodes, floor, top = derived_lattice(precision, shift, offset, _LATTICE_TOLERANCE)
    assert nodes.shape[0] > scale_mixture.ROUGHNESS_ORDER
    prior = scale_mixture_prior(
        class_index=np.zeros(count, dtype=np.int64), log_variance_offset=offset, annotation_design=np.zeros((count, 0)),
        annotation_groups=(), nodes=nodes, floor=floor, top=top,
    )
    moments = tilted_moments(prior, initial_hyperparameters(prior), Cavity(precision=precision, shift=shift), _WORKING_BYTES)
    assert np.all(np.isfinite(moments.mean)) and np.all(moments.variance > 0.0)


def test_the_variance_matched_start_has_the_asked_prior_variances():
    prior, _cavity = _problem(variant_count=60, seed=39, node_count=12)
    nodes = prior.log_variance_grid
    offsets = np.exp(log_scale(prior, initial_hyperparameters(prior).coefficients))
    for mean_variance in (float(np.exp(nodes[2])), float(np.exp(0.5 * (nodes[0] + nodes[-1]))), float(np.exp(nodes[-3]))):
        start = initial_hyperparameters(prior, mean_variance)
        np.testing.assert_allclose(prior_second_moment(prior, start), mean_variance * offsets, rtol=1e-10)
    # Beyond the lattice's reach the centre stops at the nearer end.
    below = initial_hyperparameters(prior, float(np.exp(nodes[0] - 1.0)))
    assert np.all(prior_second_moment(prior, below) < np.exp(nodes[2]) * offsets)


def _moments(genotypes, target, weights):
    gram = genotypes.T @ genotypes
    return dict(
        target_square=float(target @ target), residual_dimension=float(genotypes.shape[0]), score_square=float(np.sum(np.square(genotypes.T @ target))),
        gram_trace=float(np.trace(gram)), weighted_diagonal=float(weights @ np.diag(gram)),
        weighted_square=float(weights @ np.sum(np.square(gram), axis=0)), gram_square=float(np.sum(np.square(gram))),
    )


def test_the_moment_start_splits_the_phenotypic_variance_and_tracks_the_heritability():
    generator = np.random.default_rng(61)
    samples, variants = 2000, 300
    genotypes = generator.standard_normal((samples, variants))
    weights = generator.uniform(0.5, 2.0, variants)
    for heritability in (0.2, 0.6):
        effects = generator.standard_normal(variants) * np.sqrt(weights)
        signal = genotypes @ effects
        noise = generator.standard_normal(samples) * np.sqrt(np.var(signal) * (1.0 - heritability) / heritability)
        start = moment_start(**_moments(genotypes, signal + noise, weights))
        total = float((signal + noise) @ (signal + noise)) / samples
        # The split is exact: the genetic variance never exceeds the phenotypic.
        np.testing.assert_allclose(start.genetic_variance + start.noise, total, rtol=1e-12)
        assert abs(start.heritability - heritability) <= 0.15
    # Under no signal the start stays within a few resolutions of zero, and never at it.
    null = moment_start(**_moments(genotypes, generator.standard_normal(samples), weights))
    assert null.resolution <= null.heritability <= 4.0 * null.resolution


def test_the_correction_slopes_are_the_corrected_evidences_own():
    # The corrections' slopes must be those of V's corrections as V computes them at every rho (x re-maximized, the
    # standardized directions re-derived), not of held directions, whose slope is six times too large here. The central difference of V's correction part, with x re-solved, is the reference.
    prior, cavity = annotated_problem(101)
    weights, evidence, interior = _ascended(prior, cavity)
    base = _corrected(prior, weights, _evidence(prior, weights, evidence.coefficients, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, 0.0),
                      cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert base is not None
    slopes, errors = prior_evidence._correction_slopes(prior, weights, base, interior, cavity, _WORKING_BYTES, prior_evidence._coarse_targets(base, interior, _EVIDENCE_TOLERANCE))
    step = 0.02
    for position in np.flatnonzero(interior):
        unit = np.zeros(weights.shape[0])
        unit[position] = step
        sides = []
        for sign in (1.0, -1.0):
            moved = _corrected(
                prior, weights + sign * unit,
                _evidence(prior, weights + sign * unit, base.coefficients + sign * step * base.responses[:, position], cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, 0.0),
                cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE,
            )
            assert moved is not None
            sides.append(moved.value - moved.laplace_value)
        reference = (sides[0] - sides[1]) / (2.0 * step)
        # The reference's own error: each side's quadratures (half the tolerance) over 2 h, and its truncation.
        assert abs(slopes[position] - reference) <= errors[position] + 0.5 * _EVIDENCE_TOLERANCE / step + 1e-3


def _ascended(prior, cavity):
    flat = initial_hyperparameters(prior).coefficients
    start = _corrected(prior, np.zeros(2), _evidence(prior, np.zeros(2), flat, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE),
                       cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    bounds = _smoothing_bounds(prior, _data_objective(prior, start.coefficients, cavity, _WORKING_BYTES))
    lower, upper = np.array([bound[0] for bound in bounds]), np.array([bound[1] for bound in bounds])
    weights, evidence = _ascend_evidence(prior, np.zeros(2), start, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, lower, upper, _EVIDENCE_TOLERANCE)
    return weights, evidence, (weights > lower) & (weights < upper)


def test_a_place_has_one_value_whatever_accuracy_is_asked_for():
    """The outer loop compares places valued at different accuracies. Here one direction's line integral corrects V by
    -.341, though the leading terms of its expansion nearly cancel: judged by those, a coarse V would leave it out."""
    from types import SimpleNamespace

    prior, cavity = annotated_problem(41)
    weights = np.full(len(prior.smoothing_blocks), -4.0)
    top = _evidence(prior, weights, initial_hyperparameters(prior).coefficients, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, 1e-6)
    place = MixtureHyperparameters(coefficients=top.coefficients, log_smoothing=weights)
    point = SimpleNamespace(cavity=cavity, evidence_offset=0.0)
    coarse, fine = (prior_search._outer_state(prior, place, point, INDEPENDENT_EFFECTS, _WORKING_BYTES, accuracy) for accuracy in (1.0 / 32.0, 1.0 / 2048.0))
    assert coarse.error + fine.error < 0.1  # small enough to see the direction
    assert abs(coarse.value - fine.value) <= coarse.error + fine.error


@pytest.mark.parametrize("seed", (101, 202, 303))
def test_the_weights_remaining_gain_covers_every_nearby_weight(seed):
    # 1/2 (|c| + E)^2 / s with an upper bound on |V''| understates the gain. At the point hyper_step certifies,
    # the best certified V over a neighbourhood of its interior weights must stay within the claimed remaining gain,
    # up to the two sides' certified tolerances. (The claim is a Newton decrement on the local model, so it is tested
    # where it certifies, not along the way.)
    prior, cavity = annotated_problem(seed)
    step = hyper_step(prior, initial_hyperparameters(prior), cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert step.stationarity_gain <= _EVIDENCE_TOLERANCE
    log_smoothing = step.hyperparameters.log_smoothing
    infinite = frozenset(int(position) for position in np.flatnonzero(log_smoothing == np.inf))
    view, allowed = _restricted_prior(prior, infinite)
    weights = log_smoothing[np.isfinite(log_smoothing)]
    coefficients = allowed.T @ step.hyperparameters.coefficients
    base = _corrected(view, weights, _evidence(view, weights, coefficients, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE),
                      cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert base is not None
    bounds = _smoothing_bounds(prior, _data_objective(prior, step.hyperparameters.coefficients, cavity, _WORKING_BYTES))
    lower = np.array([bound[0] for bound in bounds])[np.isfinite(log_smoothing)]
    upper = np.array([bound[1] for bound in bounds])[np.isfinite(log_smoothing)]
    interior = np.flatnonzero((weights > lower) & (weights < upper))
    if not interior.shape[0]:
        pytest.skip("every weight is at an edge or a bound of its range")
    gains = []
    for position in interior:
        for distance in (-1.0, -0.3, -0.1, 0.1, 0.3, 1.0):
            moved_weights = weights.copy()
            moved_weights[position] += distance
            moved = _corrected(
                view, moved_weights, _evidence(view, moved_weights, base.coefficients, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE),
                cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE,
            )
            if moved is not None:
                gains.append(moved.value - base.value)
    assert max(gains) <= step.stationarity_gain + 2.0 * _EVIDENCE_TOLERANCE, (max(gains), step.stationarity_gain)


def _one_variance_problem():
    """Effects that all have one variance, which lies between two nodes of the lattice."""
    variant_count, precision, variance = 400, 100.0, 0.04
    nodes = np.linspace(np.log(1e-4), 0.0, 12)
    prior = scale_mixture_prior(
        class_index=np.zeros(variant_count, np.int64), log_variance_offset=np.zeros(variant_count), annotation_design=np.zeros((variant_count, 0)),
        annotation_groups=(), nodes=nodes, floor=nodes[0] - 1.0, top=nodes[-1],
    )
    # Normal scores, whose tails are no heavier than one variance's.
    shift = precision * ndtri((np.arange(variant_count) + 0.5) / variant_count) * np.sqrt(variance + 1.0 / precision)
    cavity = Cavity(precision=np.full(variant_count, precision), shift=shift)
    return prior, cavity


def test_a_fit_whose_effects_have_one_variance_is_certified_at_the_narrowest_density():
    """The data want one variance, between two nodes. The best density on the lattice is then the narrowest, two neighbours in one ratio:
    the evidence has a limit along the width and no maximum. The search went there and found no value, because the sign of the
    curvature along the width is rounding's. The reference is the best mixture of two neighbouring nodes, found by itself."""
    prior, cavity = _one_variance_problem()

    def fixed_points(models):
        points = []
        for model in models:
            moments = tilted_moments(prior, model, cavity, _WORKING_BYTES)
            points.append(FixedPoint(
                cavity=cavity, curvature=independent_curvature, mean=moments.mean,
                precision_norm=lambda direction, variance=moments.variance: float(np.sum(np.square(direction) / variance)),
                effective_effects=float(np.sum(cavity.precision * moments.variance)),
            ))
        return points

    (fit,) = fit_hyperparameters(prior, [initial_hyperparameters(prior)], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    variances, precision, shift = np.exp(prior.log_variance_grid), cavity.precision[:, None], cavity.shift
    logs = -0.5 * np.log1p(variances * precision) + 0.5 * shift[:, None] ** 2 * variances / (1.0 + variances * precision)
    best = max(
        -float(minimize_scalar(
            lambda share, node=node: -np.sum(np.logaddexp(np.log(share) + logs[:, node], np.log1p(-share) + logs[:, node + 1])),
            bounds=(1e-9, 1.0 - 1e-9), method="bounded",
        ).fun)
        for node in range(variances.shape[0] - 1)
    )
    assert fit.certified, fit.refusal
    assert np.all(np.isinf(fit.hyperparameters.log_smoothing))
    assert abs(fit.step.evidence - best) <= _EVIDENCE_TOLERANCE, (fit.step.evidence, best)


def test_a_density_of_any_narrowness_has_the_evidence_of_its_limit():
    """The same data, at every density on the way to the narrowest. The curvature along the width falls through rounding there, and the
    evidence had a value or none by its sign; now each start ends at the limit."""
    prior, cavity = _one_variance_problem()
    view, allowed = prior_evidence._restricted_prior(prior, frozenset(range(len(prior.smoothing_blocks))))
    weights = np.zeros(0)
    start = allowed.T @ initial_hyperparameters(prior).coefficients
    narrow, objective = prior_evidence._maximize_coefficients(view, weights, start, cavity, _WORKING_BYTES, 0.0)
    values = []
    for size in np.geomspace(0.25, 16.0, 49):
        found = _evidence(view, weights, size * narrow, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, 0.0)
        assert found is not None, size
        values.append(found.laplace_value)
    np.testing.assert_allclose(values, objective.value, atol=1e-6)


def test_an_inner_step_is_never_taken_where_the_evidence_falls():
    """Data without effects, and densities one lattice spacing wide at each place. Where the density sees almost nothing its curvature is
    tiny, and the quadratic model's step runs thousands of units, to priors far worse than the start's. The effects are independent,
    so the objective with held cavities is the evidence itself, and what the step expects."""
    variant_count = 300
    nodes = np.linspace(np.log(1e-6), 0.0, 24)
    prior = scale_mixture_prior(
        class_index=np.zeros(variant_count, np.int64), log_variance_offset=np.zeros(variant_count), annotation_design=np.zeros((variant_count, 0)),
        annotation_groups=(), nodes=nodes, floor=nodes[0] - 1.0, top=nodes[-1],
    )
    precision = 50.0
    cavity = Cavity(precision=np.full(variant_count, precision), shift=np.sqrt(precision) * ndtri((np.arange(variant_count) + 0.5) / variant_count))
    spacing = float(nodes[1] - nodes[0])
    fell = 0
    for place in nodes[1:-1]:
        start = scale_mixture.log_normal_hyperparameters(prior, float(place), spacing)
        point = _stub_point(prior, cavity)
        newton = prior_search._newton_b(prior, start.log_smoothing, start.coefficients, point, INDEPENDENT_EFFECTS, _WORKING_BYTES)
        value = _data_value(prior, start.coefficients, cavity, _WORKING_BYTES)
        long = prior_search._trial(newton, _proposal(newton, 1e4)).coefficients
        fell += _data_value(prior, long, cavity, _WORKING_BYTES) < value - 1.0
        radius, step = prior_search._inner_step(newton, 1e4, lambda proposal: _data_value(prior, prior_search._trial(newton, proposal).coefficients, cavity, _WORKING_BYTES) >= value - 1e-9)
        assert 0.0 < np.linalg.norm(step) <= radius * (1.0 + 1e-9)
        assert _data_value(prior, prior_search._trial(newton, step).coefficients, cavity, _WORKING_BYTES) >= value - 1e-9, place
    assert fell > 0


@pytest.mark.parametrize("annotated", (False, True))
def test_the_curvature_of_a_density_on_one_node_is_not_rounding(annotated):
    """All but 1e-13 of the mass is on one node. That node's own curvature is a difference of sums of 5,000, whose rounding was larger than
    what is left, and V read its determinant from it. The reference takes the curvature from pairs of nodes, where nothing cancels."""
    generator = np.random.default_rng(5)
    variant_count, precision = 5000, 100.0
    nodes = np.linspace(np.log(1e-4), 0.0, 8)
    design = generator.uniform(-1.0, 1.0, (variant_count, 1 if annotated else 0))
    prior = scale_mixture_prior(
        class_index=np.zeros(variant_count, np.int64), log_variance_offset=np.zeros(variant_count), annotation_design=design,
        annotation_groups=(AnnotationGroup(columns=np.array([0]), penalty=np.eye(1)),) if annotated else (), nodes=nodes, floor=nodes[0] - 1.0, top=nodes[-1],
    )
    shift = precision * generator.normal(0.0, 0.2, variant_count)
    cavity = Cavity(precision=np.full(variant_count, precision), shift=shift)
    wanted = np.array([-34.0, -32.0, -31.0, -30.0, 0.0, -29.5, -31.0, -33.0])
    coefficients = np.linalg.lstsq(prior.coefficient_map, np.concatenate([wanted - np.mean(wanted), np.zeros(prior.scale_size)]), rcond=None)[0]
    log_density = class_log_density(prior, coefficients)[0]
    np.testing.assert_allclose(log_density - log_density[4], wanted, atol=1e-9)
    variances = np.exp(prior.log_variance_grid)
    logs = log_density - 0.5 * np.log1p(variances * precision) + 0.5 * shift[:, None] ** 2 * variances / (1.0 + variances * precision)
    responsibility = np.exp(logs - np.logaddexp.reduce(logs, axis=1)[:, None])
    density = np.exp(log_density)
    reference = variant_count * np.outer(density, density) - responsibility.T @ responsibility
    np.fill_diagonal(reference, 0.0)
    np.fill_diagonal(reference, -reference.sum(axis=1))
    light = np.sum(responsibility - density, axis=0)
    light[4] = 0.0
    light[4] = -light.sum()
    objective = _data_objective(prior, coefficients, cavity, _WORKING_BYTES)
    size = nodes.shape[0]
    np.testing.assert_allclose(objective.hessian[:size, :size], reference, rtol=0.0, atol=1e-9 * np.max(np.abs(reference)))
    np.testing.assert_allclose(objective.gradient[:size], light, rtol=0.0, atol=1e-9 * np.max(np.abs(light)))


def test_a_search_near_the_maximum_begins_with_a_step_that_moves_x():
    """What is left of the gradient lies on a stiff direction, and the soft one still has a gain: Cauchy's length is below x's
    resolution, and the search for x ended where it began, 2e-5 nats short. A direction without a resolved gain sets no length."""
    curvatures, gradient = np.array([1e8, 0.5, 1e-14]), np.array([1e-2, 5e-3, 1e-15])
    resolution, rounding = 1e-6, 1e-13
    radius = prior_evidence._first_radius(gradient, (curvatures, np.eye(3)), resolution, rounding)
    assert np.linalg.norm(gradient) ** 3 / np.sum(curvatures * gradient**2) < resolution
    np.testing.assert_allclose(radius, 0.01, rtol=1e-6)
    # Far from the maximum it is Cauchy's length, and with nothing to gain there is no step.
    np.testing.assert_allclose(prior_evidence._first_radius(np.array([0.0, 5.0, 0.0]), (curvatures, np.eye(3)), resolution, rounding), 10.0)
    assert prior_evidence._first_radius(np.array([1e-9, 1e-12, 0.0]), (curvatures, np.eye(3)), resolution, rounding) == 0.0


def test_x_asked_for_full_accuracy_reaches_its_maximum_from_nearby():
    """V is one function of the weights only where x reaches its maximum from wherever it starts. From a place found to the search's
    tolerance, the search asked for tolerance 0 returned that same place, and V differed by up to .017 nats with the start."""
    prior, cavity = annotated_problem(101)
    weights, evidence, _interior = _ascended(prior, cavity)
    exact = _evidence(prior, weights, evidence.coefficients, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, 0.0)
    values, axes = np.linalg.eigh(exact.precision)
    for size in (1e-2, 1e-3, 1e-4, 1e-5):
        # Short of the maximum by ``size`` in each direction's own units, as an earlier search leaves it.
        start = exact.coefficients + axes @ (size / np.sqrt(values))
        found = _evidence(prior, weights, start, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, 0.0)
        assert found.inner_decrement <= 1e-12, (size, found.inner_decrement)
        np.testing.assert_allclose(found.laplace_value, exact.laplace_value, atol=1e-6)


@pytest.mark.parametrize("seed", [101, 103, 107])
def test_the_curvature_of_a_check_is_that_of_the_evidence_itself(seed):
    """V at distances of .1 to .4 along each weight, x at its maximum each time, against the parabola of the check's slope and curvature.
    The corrections' second difference over 1e-4 stood in for their curvature: it was rounding, of either sign, and larger than V's own."""
    prior, cavity = annotated_problem(seed)
    weights, evidence, interior = _ascended(prior, cavity)
    precise = 1e-2 * _EVIDENCE_TOLERANCE

    def value(at, start):
        found = _corrected(prior, at, _evidence(prior, at, start, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, 0.0), cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, precise)
        assert found is not None
        return found.value

    # A search can stop beside a better place. Each one the check finds raises V by more than the tolerance, so this ends.
    better = weights, evidence
    while better is not None:
        weights, evidence = better
        base = _corrected(prior, weights, _evidence(prior, weights, evidence.coefficients, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, 0.0), cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, precise)
        assert base is not None
        check = prior_search._stationarity(prior, weights, base, interior, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
        better = check.better
    assert np.any(interior)
    for position in np.flatnonzero(interior):
        rows = []
        for step in (0.1, 0.2, 0.4):
            unit = step * (np.arange(weights.shape[0]) == position)
            ends = [value(weights + side * unit, base.coefficients + side * step * base.responses[:, position]) for side in (1.0, -1.0)]
            rows.append((2.0 * base.value - ends[0] - ends[1]) / step**2)
        # The three agree where V is a parabola this far; what they differ by is what a difference over a step leaves open.
        spread = max(rows) - min(rows)
        assert abs(check.curvature[position, position] - rows[1]) <= spread + 0.1 * abs(rows[1]) + 4.0 * precise / 0.2**2, (position, check.curvature[position, position], rows)


def test_a_check_on_the_way_measures_no_slope_beside_its_place_and_certifies_nothing(monkeypatch):
    """Where the search only wants a step, the corrections' slopes are taken at the place itself. The gain stays open, however flat V is there."""
    prior, cavity = annotated_problem(101)
    weights, evidence, interior = _ascended(prior, cavity)
    slopes, places = prior_evidence._correction_slopes, []
    patch_engine(monkeypatch, "_correction_slopes", lambda view, at, *rest: places.append(at.copy()) or slopes(view, at, *rest))
    arguments = (prior, weights, evidence, interior, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    light = prior_search._stationarity(*arguments, certifying=False)
    assert places and all(np.array_equal(place, weights) for place in places)
    assert light.better is None and light.gain == np.inf and np.all(np.isfinite(light.curvature))
    places.clear()
    full = prior_search._stationarity(*arguments)
    assert np.isfinite(full.gain) and any(not np.array_equal(place, weights) for place in places)
    np.testing.assert_array_equal(light.steps, full.steps)


def test_a_search_ends_by_a_measured_curvature(monkeypatch):
    prior, cavity = annotated_problem(101)
    stationarity, checks = prior_search._stationarity, []

    def recorded(*arguments, **keywords):
        found = stationarity(*arguments, **keywords)
        checks.append((keywords.get("certifying", True), found.gain))
        return found

    patch_engine(monkeypatch, "_stationarity", recorded)
    step = hyper_step(prior, initial_hyperparameters(prior), cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert not checks[0][0] and checks[-1] == (True, step.stationarity_gain) and np.isfinite(step.stationarity_gain)


def test_a_maximum_at_its_basins_fold_is_certified_one_sided(monkeypatch):
    # The basin ends just past the stop on the side the gradient climbs: the weight's gain is at most what V can climb
    # before the fold, and the curvature comes from the other side.
    prior, cavity = annotated_problem(101)
    weights, evidence, interior = _ascended(prior, cavity)
    position = int(np.flatnonzero(interior)[0])
    gradient = prior_search._full_gradient(prior, weights, evidence, interior, cavity, _WORKING_BYTES, prior_evidence._coarse_targets(evidence, interior, _EVIDENCE_TOLERANCE))[0]
    climb = 1.0 if gradient[position] >= 0.0 else -1.0
    corrected = prior_evidence._corrected

    def folded(view, trial_weights, trial, *rest):
        if climb * (trial_weights[position] - weights[position]) > 0.0:
            return None
        return corrected(view, trial_weights, trial, *rest)

    patch_engine(monkeypatch, "_corrected", folded)
    check = prior_search._stationarity(prior, weights, evidence, interior, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert check.better is None and check.folds[position] > 0.0
    reach = abs(check.gradient[position]) + check.error[position]
    assert check.gain >= reach * check.folds[position]
    assert np.isfinite(check.curvature[position, position])


def test_a_certifiably_better_side_is_taken_not_certified(monkeypatch):
    prior, cavity = annotated_problem(101)
    weights, evidence, interior = _ascended(prior, cavity)
    corrected = prior_evidence._corrected

    def lifted(view, trial_weights, trial, *rest):
        found = corrected(view, trial_weights, trial, *rest)
        if found is None or np.array_equal(trial_weights, weights):
            return found
        return replace(found, value=found.value + 1.0)

    patch_engine(monkeypatch, "_corrected", lifted)
    check = prior_search._stationarity(prior, weights, evidence, interior, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert check.better is not None and check.better[1].value > evidence.value + _EVIDENCE_TOLERANCE


def test_an_orthogonal_reparametrization_of_every_block_leaves_the_evidence_and_the_posterior_unchanged():
    # x = T x' with T orthogonal within each coefficient block: every log-determinant moves by log|det T| = 0,
    # so V and the tilted means must agree to rounding. A normalization or log-determinant error would not.
    prior, cavity = _problem(variant_count=60, seed=41, node_count=12)
    hyperparameters = _hyperparameters(prior, 42, log_smoothing=2.0)
    generator = np.random.default_rng(43)
    rotation = np.zeros((prior.coefficient_size, prior.coefficient_size))
    covered = np.zeros(prior.coefficient_size, dtype=bool)
    for block in prior.smoothing_blocks:
        coordinates = block.coordinates[~covered[block.coordinates]]
        if coordinates.size:
            rotation[np.ix_(coordinates, coordinates)] = np.linalg.qr(generator.standard_normal((coordinates.size, coordinates.size)))[0]
            covered[coordinates] = True
    rotation[np.ix_(~covered, ~covered)] = np.eye(int((~covered).sum()))
    rotated = replace(
        prior,
        coefficient_map=prior.coefficient_map @ rotation,
        smoothing_blocks=tuple(
            replace(block, factor=block.factor @ rotation[np.ix_(block.coordinates, block.coordinates)]) for block in prior.smoothing_blocks
        ),
        null_basis=rotation.T @ prior.null_basis,
    )
    original = _evidence(prior, hyperparameters.log_smoothing, hyperparameters.coefficients, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, 0.0)
    transformed = _evidence(rotated, hyperparameters.log_smoothing, rotation.T @ hyperparameters.coefficients, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, 0.0)
    assert original is not None and transformed is not None
    np.testing.assert_allclose(transformed.value, original.value, rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(transformed.gradient, original.gradient, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(rotation @ transformed.coefficients, original.coefficients, rtol=0.0, atol=1e-6)
    means = [
        tilted_moments(model, MixtureHyperparameters(evidence.coefficients, hyperparameters.log_smoothing), cavity, _WORKING_BYTES).mean
        for model, evidence in ((prior, original), (rotated, transformed))
    ]
    np.testing.assert_allclose(means[1], means[0], rtol=1e-8, atol=1e-12)


def test_total_curvature_matches_differences_of_the_evidence_gradient_between_fixed_points():
    generator = np.random.default_rng(45)
    variant_count, sample_count = 30, 400
    latent = generator.standard_normal((sample_count, variant_count))
    for column in range(1, variant_count):
        latent[:, column] = 0.6 * latent[:, column - 1] + 0.8 * latent[:, column]
    genotypes = (latent - latent.mean(axis=0)) / latent.std(axis=0)
    effects = np.where(generator.random(variant_count) < 0.3, generator.normal(0.0, 0.15, variant_count), 0.0)
    targets = genotypes @ effects + generator.standard_normal(sample_count)
    likelihood_precision, linear_term = genotypes.T @ genotypes, genotypes.T @ targets
    class_index, offset, design, groups, _cavity = _data(variant_count, 46)
    nodes = np.linspace(np.log(1e-4), np.log(0.2), 8)
    prior = scale_mixture_prior(
        class_index=class_index, log_variance_offset=offset, annotation_design=design, annotation_groups=groups, nodes=nodes, floor=nodes[0] - 1.0, top=nodes[-1],
    )
    coefficients = _hyperparameters(prior, 47).coefficients * 0.3 + initial_hyperparameters(prior).coefficients
    cavity, moments = dense_mean_field(prior, coefficients, likelihood_precision, linear_term, np.zeros(variant_count), _WORKING_BYTES)
    posterior = dense_mean_field_curvature(likelihood_precision, moments)
    analytic = _total_curvature(prior, coefficients, cavity, posterior, _WORKING_BYTES)
    mapping = prior.coefficient_map

    def evidence_gradient(point):
        point_cavity, _moments = dense_mean_field(prior, point, likelihood_precision, linear_term, moments.mean, _WORKING_BYTES)
        return mapping.T @ _data_objective(prior, point, point_cavity, _WORKING_BYTES).gradient

    step = 1e-5
    numerical = np.column_stack([
        -(evidence_gradient(coefficients + step * unit) - evidence_gradient(coefficients - step * unit)) / (2.0 * step)
        for unit in np.eye(coefficients.shape[0])
    ])
    numerical = 0.5 * (numerical + numerical.T)
    np.testing.assert_allclose(analytic, numerical, rtol=1e-5, atol=1e-5 * float(np.max(np.abs(numerical))))
    fixed_cavity = -(mapping.T @ _data_objective(prior, coefficients, cavity, _WORKING_BYTES).hessian @ mapping)
    assert np.max(np.abs(analytic - fixed_cavity)) > 1e-3 * float(np.max(np.abs(fixed_cavity)))

    # The correction is solved only on the directions a view asks for: first an edge's free coefficients, then the
    # released ones; on each it is the whole correction's restriction.
    whole = analytic + mapping.T @ _data_objective(prior, coefficients, cavity, _WORKING_BYTES).hessian @ mapping
    lazy = curvature_correction(prior, coefficients, cavity, posterior, _WORKING_BYTES, 1e-13 * coefficients.shape[0])
    view, allowed = _restricted_prior(prior, frozenset(range(len(prior.smoothing_blocks))))
    scale = float(np.max(np.abs(whole)))
    np.testing.assert_allclose(lazy.on(view.coefficient_map), allowed.T @ whole @ allowed, rtol=1e-8, atol=1e-8 * scale)
    # One direction per independent column of the view's map (M is not injective: eta_bar and the class deviations
    # overlap in z), and every coefficient once an edge is released.
    solved = lambda correction: correction._solved[0].shape[1]
    assert solved(lazy) == np.linalg.matrix_rank(view.coefficient_map) < np.linalg.matrix_rank(mapping)
    np.testing.assert_allclose(lazy.on(mapping), whole, rtol=1e-8, atol=1e-8 * scale)
    assert solved(lazy) == mapping.shape[1]

    # Solved coarsely and then tightened, it is the whole correction as well. The dense answer is exact whatever error it is
    # asked for; this one errs by just that.
    erring = lambda moves, count, error: ((1.0 + error) * posterior(moves, count, error)[0], error)
    coarse = curvature_correction(prior, coefficients, cavity, erring, _WORKING_BYTES, 0.1 * coefficients.shape[0])
    far = float(np.max(np.abs(coarse.on(mapping) - whole)))
    fine = coarse.tightened(1e-12)
    assert solved(fine) == solved(coarse) and fine.resolution == 1e-12 and np.isclose(coarse.resolution, 0.1)
    assert coarse.tightened(coarse.resolution) is coarse
    # An answer that missed what it was asked for is at float64's floor: a finer one would be the same solve again.
    floored = curvature_correction(prior, coefficients, cavity, lambda moves, count, error: (posterior(moves, count, error)[0], 0.3), _WORKING_BYTES, 0.1 * coefficients.shape[0])
    floored.on(mapping)
    assert floored.resolution == 0.3 and floored.tightened(1e-12) is floored

    def unanswered(_directions, _relative_tolerance):
        raise prior_curvature.NoResponse("no finer answer (the test's)")

    coarse._form = unanswered
    assert coarse.tightened(1e-12) is coarse
    # A value of V without an error has a C without one, so a share of zero asks for nothing.
    assert INDEPENDENT_EFFECTS.tightened(0.0) is INDEPENDENT_EFFECTS
    np.testing.assert_allclose(fine.on(mapping), whole, rtol=1e-8, atol=1e-8 * scale)
    assert far > 1e-6 * scale


def test_the_outer_step_never_certifies_where_the_total_curvature_is_indefinite(capsys):
    # A correction C = B - A of the form every real one has, M'(B_z - A_z)M, here with B_z = -A_z - I: then
    # B + S = S - A - M'M, a saddle. The Newton-B model reports it as indefinite with an infinite decrement (so no
    # certificate can be issued there), and its step is the trust-region maximizer of the model inside the radius.
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    hyperparameters = _hyperparameters(prior, 18, log_smoothing=2.0)
    penalty = _penalty_matrix(prior, hyperparameters.log_smoothing)
    objective = _data_objective(prior, hyperparameters.coefficients, cavity, _WORKING_BYTES)
    hessian = _penalized(prior, objective, hyperparameters.log_smoothing, penalty, cavity, _WORKING_BYTES, hyperparameters.coefficients)[2]
    mapping = prior.coefficient_map
    saddle = CurvatureCorrection(coefficient_map=mapping, matrix=mapping.T @ (2.0 * objective.hessian - np.eye(mapping.shape[0])) @ mapping)
    expected = -hessian + saddle.matrix
    assert np.linalg.eigvalsh(0.5 * (expected + expected.T))[0] < 0.0
    point = FixedPoint(
        cavity=cavity, curvature=independent_curvature, mean=np.zeros(prior.variant_count),
        precision_norm=lambda direction: float(direction @ direction), effective_effects=float(prior.variant_count),
    )
    newton = _newton_b(prior, hyperparameters.log_smoothing, hyperparameters.coefficients, point, saddle, _WORKING_BYTES)
    assert not newton.definite and newton.decrement == np.inf
    np.testing.assert_allclose(newton.total, 0.5 * (expected + expected.T), rtol=1e-10, atol=1e-10)
    radius = 0.5
    step = _proposal(newton, radius)
    assert np.linalg.norm(step) <= radius * (1.0 + 1e-12)
    # The model rises along the step: g's - s'(B + S)s / 2 > 0.
    assert float(newton.gradient @ step) - 0.5 * float(step @ newton.total @ step) > 0.0
    # The state there has no certified value, and the log names the test it failed.
    assert prior_search._outer_state(prior, hyperparameters, point, saddle, _WORKING_BYTES, _EVIDENCE_TOLERANCE) is None
    (line,) = [line for line in capsys.readouterr().err.splitlines() if "eb state: no certified value" in line]
    assert f"B + S has eigenvalues {np.linalg.eigvalsh(0.5 * (expected + expected.T))[0]:.3g} to " in line
    # Where B + S is not finite there is no value either, and naming that must not raise what the search does not catch.
    for bad in (np.nan, np.inf):
        broken = CurvatureCorrection(coefficient_map=mapping, matrix=np.full_like(saddle.matrix, bad))
        assert prior_search._outer_state(prior, hyperparameters, point, broken, _WORKING_BYTES, _EVIDENCE_TOLERANCE) is None
        assert "B + S is not finite" in capsys.readouterr().err


def test_the_outer_loop_refuses_a_trial_without_a_fixed_point_and_still_certifies():
    # Normal means: each effect's cavity is its own likelihood whatever the prior, so the exact fixed point is the
    # tilted law itself. The oracle has no fixed point at its second call (the first trial): the loop must refuse that
    # trial, count it, and go on to certify.
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    calls = []

    solved = []

    def fixed_points(hyperparameters):
        calls.append(len(calls))
        if len(calls) == 2:
            return [None] * len(hyperparameters)
        solved.append(np.array(hyperparameters[0].coefficients, copy=True))
        return [normal_means_point(prior, cavity, model, _WORKING_BYTES) for model in hyperparameters]

    (fit,) = fit_hyperparameters(prior, [initial_hyperparameters(prior)], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert fit.unresolved >= 1 and len(calls) > 2 and fit.certified
    # The oracle's last fixed point is the returned model's own.
    np.testing.assert_array_equal(solved[-1], fit.hyperparameters.coefficients)
    assert fit.remaining_gain <= _EVIDENCE_TOLERANCE
    assert fit.prediction_move <= fit.prediction_tolerance


def test_the_prediction_check_holds_each_block_to_its_own_budget():
    # Two independently scored blocks share x: each is held to its own KL budget. Normal means, as in the
    # refusal test; where every trial counts as a move of block 0 past its budget, none can certify, whatever block 1 does.
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    halves = (slice(0, 30), slice(30, 60))

    def fixed_points(hyperparameters, excess):
        points = []
        for model in hyperparameters:
            moments = tilted_moments(prior, model, cavity, _WORKING_BYTES)
            variance = moments.variance

            def norm(direction, variance=variance):
                moves = np.array([float(np.sum(np.square(direction[part]) / variance[part])) for part in halves])
                moves[0] += excess
                return moves

            effective = np.array([float(np.sum(cavity.precision[part] * variance[part])) for part in halves])
            points.append(FixedPoint(cavity=cavity, curvature=independent_curvature, mean=moments.mean, precision_norm=norm, effective_effects=effective))
        return points

    (fit,) = fit_hyperparameters(prior, [initial_hyperparameters(prior)], lambda h: fixed_points(h, 0.0), _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert fit.certified and fit.prediction_move <= fit.prediction_tolerance
    (starved,) = fit_hyperparameters(prior, [initial_hyperparameters(prior)], lambda h: fixed_points(h, 1.0), _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert not starved.certified


def test_an_empirical_bayes_with_no_certified_rise_ends_uncertified_at_its_no_progress_budget(monkeypatch):
    """A walk outside every basin (no state the loop reaches has a certified value) has no ending of its own until x halves to double precision: the no-progress
    budget ends it after ``EB_STALL_TRIALS`` trials, uncertified where it stands, with the reason as its certificate's
    refusal and the oracle at the point it returns."""
    # Normal means, whose exact fixed point is the tilted law itself; no state is certified. Each fixed point's moves
    # are inflated past the certificate's resolution, so no step reads as unmoved outside every basin (an ending of
    # its own, ``fixed point unmoved``) and only the budget can end the walk.
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    patch_engine(monkeypatch, "_outer_state", lambda *arguments, **keywords: None)
    patch_engine(monkeypatch, "EB_STALL_TRIALS", 3)
    solved: list = []

    def fixed_points(hyperparameters):
        solved.append(np.array(hyperparameters[0].coefficients, copy=True))
        points = [normal_means_point(prior, cavity, model, _WORKING_BYTES) for model in hyperparameters]
        return [replace(point, precision_norm=lambda direction, point=point: 1e6 * point.precision_norm(direction) + 1.0) for point in points]

    (fit,) = fit_hyperparameters(prior, [initial_hyperparameters(prior)], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert not fit.certified and fit.remaining_gain == np.inf and fit.prediction_move == np.inf
    assert "no certified rise of V in 3 trials" in fit.refusal and fit.refusal.endswith("it returns where it stood, uncertified")
    # The start's solve, the three trials, and at most one more, at the returned point.
    assert 4 <= len(solved) <= 5
    np.testing.assert_array_equal(solved[-1], fit.hyperparameters.coefficients)
    # A budget of no trials ends the search at its start.
    patch_engine(monkeypatch, "EB_STALL_TRIALS", 0)
    solved.clear()
    start = initial_hyperparameters(prior)
    (stopped,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert not stopped.certified and "no certified rise of V in 0 trials" in stopped.refusal
    assert len(solved) == 1 and stopped.iterations == 0
    np.testing.assert_array_equal(stopped.hyperparameters.coefficients, start.coefficients)


def test_a_plan_that_never_ends_costs_its_model_its_certificate_and_no_more(monkeypatch):
    """A plan has ``PLAN_PASSES`` passes over the records. The model whose plan spends them ends uncertified where it stands, and the
    other model's fit is the one it has alone."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    plan, endless = prior_search.hyper_step, []

    def fixed_points(hyperparameters):
        return [normal_means_point(prior, cavity, model, _WORKING_BYTES) for model in hyperparameters]

    def planned(view, hyperparameters, *arguments, **options):
        if not endless or hyperparameters.coefficients is not endless[0]:
            return plan(view, hyperparameters, *arguments, **options)
        while True:
            try:
                line_integrals._data_value(prior, hyperparameters.coefficients, cavity, _WORKING_BYTES)
            except (ArithmeticError, np.linalg.LinAlgError):
                pass

    patch_engine(monkeypatch, "hyper_step", planned)
    start = initial_hyperparameters(prior)
    (alone,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    stuck = initial_hyperparameters(prior)
    endless.append(stuck.coefficients)
    ended, other = fit_hyperparameters(prior, [stuck, start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert alone.certified and other.certified
    np.testing.assert_array_equal(other.hyperparameters.coefficients, alone.hyperparameters.coefficients)
    assert not ended.certified and f"its plan took {tilted_laws.PLAN_PASSES} passes over the records" in ended.refusal
    np.testing.assert_array_equal(ended.hyperparameters.coefficients, stuck.coefficients)


def test_a_density_below_the_kernel_floor_is_a_near_zero_effect_not_a_point_mass():
    # On a real gene's first outer trial, with every node below the floor given v = 0, a
    # class whose density sits there had tilted variance exactly 0, and its precision was infinite.
    prior, cavity = _problem(variant_count=60, seed=39, node_count=12)
    nodes = prior.log_variance_grid
    below = initial_hyperparameters(prior, float(np.exp(nodes[0])))
    moments = tilted_moments(prior, below, cavity, _WORKING_BYTES)
    assert np.all(np.isfinite(1.0 / moments.variance)) and np.all(np.isfinite(moments.mean))


def test_the_first_trust_region_trial_is_bounded_by_the_cauchy_step():
    # The first trust radius is the Cauchy step's length on |B + S|: a direction the data barely curve cannot send the
    # first trial off to the rounding floor's 1 / eps (|x| 1.3e4 on a real gene). An indefinite model
    # (the saddle correction of the outer-step test) steps inside it.
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    hyperparameters = _hyperparameters(prior, 18, log_smoothing=2.0)
    objective = _data_objective(prior, hyperparameters.coefficients, cavity, _WORKING_BYTES)
    mapping = prior.coefficient_map
    saddle = CurvatureCorrection(coefficient_map=mapping, matrix=mapping.T @ (2.0 * objective.hessian - np.eye(mapping.shape[0])) @ mapping)
    moments = tilted_moments(prior, hyperparameters, cavity, _WORKING_BYTES)
    point = FixedPoint(cavity=cavity, curvature=independent_curvature, mean=moments.mean,
                       precision_norm=lambda d: float(np.sum(np.square(d) / moments.variance)), effective_effects=1.0)
    newton = prior_search._newton_b(prior, hyperparameters.log_smoothing, hyperparameters.coefficients, point, saddle, _WORKING_BYTES)
    assert not newton.definite
    radius = prior_search._cauchy_radius(newton)
    assert 0.0 < radius <= float(np.linalg.norm(newton.gradient)) / float(np.min(np.abs(newton.eigenvalues)))
    assert float(np.linalg.norm(prior_search._proposal(newton, radius))) <= radius * (1.0 + 1e-9)


def test_a_joint_step_halved_with_no_certified_value_at_rho_hat_moves_its_weights_too(monkeypatch):
    """A refused joint step halved at rho-hat tends to (x_k, rho-hat) as the fraction falls, not to the certified state,
    so where V's formula has no certified value at rho-hat no halving need have one: on the whole-genome fits [real,
    aou-ws6 snv_indel] a polished state's step had none at fractions 1 to 0.0625, 45 minutes a trial, and halved on to
    x's resolution. Here every plan's step moves the finite weights down by one (x where the hyper step placed it), and
    V's formula has no certified value beyond 40% of that move: after one halving at rho-hat the halvings move the
    weights with x, toward the certified state, and reach a certified value."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start = replace(initial_hyperparameters(prior), log_smoothing=np.full(len(prior.smoothing_blocks), 2.0))
    # From weights 2.0 the fit walks 17 trials outside every basin, before any plan, with no certified rise of V; the
    # no-progress budget would end it there, before its first joint trial. Twice that walk.
    patch_engine(monkeypatch, "EB_STALL_TRIALS", 34)
    real_step, real_state = prior_search.hyper_step, prior_search._outer_state
    planned: dict[str, np.ndarray] = {}

    def step(view, hyperparameters, *arguments, **keywords):
        found = real_step(view, hyperparameters, *arguments, **keywords)
        weights = np.array(hyperparameters.log_smoothing, copy=True)
        planned["from"], planned["to"] = weights, np.where(np.isfinite(weights), weights - 1.0, weights)
        return replace(found, hyperparameters=MixtureHyperparameters(coefficients=found.hyperparameters.coefficients, log_smoothing=planned["to"]))

    def walled(view, hyperparameters, *arguments, **keywords):
        if planned:
            weights = hyperparameters.log_smoothing
            finite = np.isfinite(planned["from"]) & np.isfinite(weights)
            move = planned["to"][finite] - planned["from"][finite]
            if float((weights[finite] - planned["from"][finite]) @ move) > 0.4 * float(move @ move):
                return None
        return real_state(view, hyperparameters, *arguments, **keywords)

    patch_engine(monkeypatch, "hyper_step", step)
    patch_engine(monkeypatch, "_outer_state", walled)
    lines: list[str] = []
    patch_engine(monkeypatch, "log", lines.append)

    def fixed_points(hyperparameters):
        return [normal_means_point(prior, cavity, model, _WORKING_BYTES) for model in hyperparameters]

    fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    trials = [line for line in lines if " joint trial at fraction " in line]
    run = longest = 0
    for line in trials:
        run = run + 1 if line.endswith(": no certified value") and " (x and weights) " not in line else 0
        longest = max(longest, run)
    # The whole step and one halving at rho-hat (on 11470d5 the polished state's step had 27, to x's resolution).
    assert longest <= 2, "\n".join(trials)
    assert any(" (x and weights) " in line and line.endswith((": accepted", ": refused")) for line in trials), "\n".join(trials)


def test_the_density_sums_to_one_however_large_its_coefficients():
    # Two neighbouring nodes share the mass and every other lies 2e6 or more below them, so the log weights and their log
    # sum are of the size of 1e7. Rounded at that size, the density summed to one only to 1e-10.
    prior, cavity = _problem(variant_count=40, seed=48, node_count=10)
    bowl = -1e6 * np.square(np.arange(10) - 4.5)
    log_weights = np.concatenate([np.tile(bowl - bowl.mean(), prior.class_count), np.zeros(prior.scale_size)])
    coefficients = np.linalg.lstsq(prior.coefficient_map, log_weights, rcond=None)[0]
    density = np.exp(class_log_density(prior, coefficients))
    np.testing.assert_allclose(density[:, 4:6], 0.5, rtol=1e-6)
    np.testing.assert_allclose(density.sum(axis=1), 1.0, rtol=0.0, atol=10 * scale_mixture._EPSILON)
    # Every other weight is 0 in double precision, so the curvature along a direction d of the log weights is exactly
    # (d_4 - d_5)^2 (sum_j r_j (1 - r_j) - p / 4), r_j the share of node 4 in variant j's likelihood: none along a constant
    # or along the bowl itself, where the lost digits showed curvature of either sign.
    hessian = _data_objective(prior, coefficients, cavity, _WORKING_BYTES).hessian
    variance = np.exp(prior.log_variance_offset[:, None] + prior.log_variance_grid[None, 4:6])
    ratio = 1.0 + variance * cavity.precision[:, None]
    log_likelihood = 0.5 * np.square(cavity.shift)[:, None] * variance / ratio - 0.5 * np.log(ratio)
    share = 1.0 / (1.0 + np.exp(log_likelihood[:, 1] - log_likelihood[:, 0]))
    for position, rows in enumerate(prior.class_rows):
        block = hessian[10 * position : 10 * (position + 1), 10 * position : 10 * (position + 1)]
        between = np.sum(share[rows] * (1.0 - share[rows])) - 0.25 * rows.shape[0]
        rounding = 100 * rows.shape[0] * scale_mixture._EPSILON
        for direction in (np.ones(10), bowl / np.max(np.abs(bowl)), np.arange(10) / 9.0):
            exact = (direction[4] - direction[5]) ** 2 * between
            assert abs(direction @ block @ direction - exact) <= rounding + 1e-6 * abs(exact)
        assert between < -1e-3


def _two_windows():
    """Two windows of 40 variants at 1000 times the usual signal (tests/data/two_windows_strong_signal.provenance.json): the
    likelihood's precision and linear term, the lattice derived for them, and the prior of one class on a lattice."""
    data = np.load(pathlib.Path(__file__).resolve().parent / "data" / "two_windows_strong_signal.npz")
    likelihood_precision, linear_term = data["likelihood_precision"], data["linear_term"]
    count = linear_term.shape[0]
    offset = np.full(count, float(np.asarray(data["offset"]).ravel()[0]))
    nodes, floor, top = derived_lattice(np.diag(likelihood_precision), linear_term, offset, _EVIDENCE_TOLERANCE)

    def prior(lattice):
        return scale_mixture_prior(
            class_index=np.zeros(count, np.int64), log_variance_offset=offset, annotation_design=np.zeros((count, 0)), annotation_groups=(),
            nodes=lattice, floor=floor, top=top,
        )

    return likelihood_precision, linear_term, nodes, prior


def _dense_fixed_points(prior, likelihood_precision, linear_term):
    """The mean-field fixed point of a dense Gaussian likelihood exp(-b' Lambda b / 2 + l' b), warm between calls. Its evidence bound less
    sum_j log Z_j is (E b)' O (E b) / 2, O = Lambda off its diagonal."""
    apart = likelihood_precision - np.diag(np.diag(likelihood_precision))
    state = {"mean": np.zeros(linear_term.shape[0])}

    def fixed_points(hyperparameters):
        points = []
        for model in hyperparameters:
            cavity, moments = dense_mean_field(prior, model.coefficients, likelihood_precision, linear_term, state["mean"], _WORKING_BYTES)
            state["mean"] = moments.mean
            points.append(FixedPoint(
                cavity=cavity, curvature=dense_mean_field_curvature(likelihood_precision, moments), coupling=dense_mean_field_coupling(likelihood_precision, moments), mean=moments.mean,
                precision_norm=lambda direction, variance=moments.variance: float(np.sum(np.square(direction) / variance)),
                effective_effects=float(np.sum(cavity.precision * moments.variance)), evidence_offset=0.5 * float(moments.mean @ apart @ moments.mean),
            ))
        return points

    return fixed_points


def test_a_halved_lattice_does_not_alias_the_fitted_density():
    # A search without the engine's certificate found, on the halved lattice, densities narrower than one spacing, which
    # alias to a few atoms and lifted the objective from 23.59 to 24.27, above any continuous density. The engine's
    # certified fit must give the same evidence on the lattice and on its halving.
    likelihood_precision, linear_term, nodes, prior_on = _two_windows()
    values = []
    for lattice in (nodes, np.linspace(nodes[0], nodes[-1], 2 * nodes.shape[0] - 1)):
        prior = prior_on(lattice)
        (fit,) = fit_hyperparameters(prior, [initial_hyperparameters(prior)], _dense_fixed_points(prior, likelihood_precision, linear_term), 1 << 26, _EVIDENCE_TOLERANCE)
        values.append(fit.step.evidence)
        assert fit.remaining_gain <= _EVIDENCE_TOLERANCE
    assert abs(values[0] - values[1]) <= 2.0 * _EVIDENCE_TOLERANCE, values


def test_a_search_started_at_its_certified_optimum_certifies_again():
    """The outer loop continued from its own certified fit (an annotated search from the base fit, a lattice check's
    refit): its plan's step has zero length, whose joint trial is the state itself, so the remainder is known without
    a trial and the fit certifies, never ending "planned twice from one state" uncertified."""
    likelihood_precision, linear_term, nodes, prior_on = _two_windows()
    prior = prior_on(nodes)
    # One oracle, warm between the two searches, as the refit's oracle starts at the fit's own fixed point.
    fixed_points = _dense_fixed_points(prior, likelihood_precision, linear_term)
    (fit,) = fit_hyperparameters(prior, [initial_hyperparameters(prior)], fixed_points, 1 << 26, _EVIDENCE_TOLERANCE)
    assert fit.certified
    (again,) = fit_hyperparameters(prior, [fit.hyperparameters], fixed_points, 1 << 26, _EVIDENCE_TOLERANCE)
    assert again.certified and again.remaining_gain <= _EVIDENCE_TOLERANCE
    assert abs(again.step.evidence - fit.step.evidence) <= 2.0 * _EVIDENCE_TOLERANCE
    # Its first plan certifies: no joint trial had to measure the zero step's remainder (and be refused for its zero gain).
    assert again.halvings == 0 and len(again.history) == 1, (again.halvings, again.history)


def test_a_joint_trial_rises_on_vs_lower_bound_with_only_its_end_decrement_credited():
    """``_rises``: x short of its maximum leaves V above W, never below, so the end state's decrement is credited
    against the resolution (both states' errors), and the start's is not (V(rho_start) can lie above W_start by its
    whole error). A trial that realized 0.285 nats from a start whose error is 0.2 to an end whose error is 0.09, 0.085
    of it the end's decrement, was refused as a fall of 0.005 below the errors; V's lower bound rose by 0.08."""
    from sv_pgs.prior_search import _State, _rises

    def state(error, decrement):
        return _State(value=0.0, rest=0.0, gradient=np.zeros(1), fixed_curvature=np.zeros((1, 1)), correction=None, error=error, decrement=decrement)

    gain = 0.285
    for start_decrement in (0.0, 0.2):
        start = state(0.2, start_decrement)
        assert _rises(gain, start.error + 0.09, state(0.09, 0.085), _EVIDENCE_TOLERANCE)
        # Error that is not x's decrement (the determinant's and the corrections' move with x, rounding) is a fall.
        assert not _rises(gain, start.error + 0.09, state(0.09, 0.0), _EVIDENCE_TOLERANCE)
    # The credit never exceeds the end's own error: a gain the start's error alone takes stays refused.
    assert not _rises(0.15, 0.2 + 0.09, state(0.09, 0.085), _EVIDENCE_TOLERANCE)


def test_a_refused_unmeasured_trial_halves_only_where_its_quadratic_clears_the_state_error():
    """``_halved_reach``: the halvings of a refused joint step reach at most the quadratic through the state's slope
    and the whole step's predicted gain, at half the fraction or at the quadratic's peak before it. On LDL's
    whole-genome fit of small variants [real] the whole step from a state of error 3.75 predicted 4.964 and had no
    certified end, and its half step realized 3.684, refused on that error after one more fixed point and its
    curvature. With the slope of x's own Newton step (twice its decrement), or of the whole prediction's straight
    line, the quadratic reaches under the state's error at half the step, so no halving is tried; a slope well above
    the prediction (most of the step's gain in its first half) still halves."""
    from sv_pgs.prior_search import _halved_reach

    error, predicted = 3.75, 4.964
    for slope in (2.0 * error, 2.0 * predicted):
        reach = _halved_reach(slope, predicted, 1.0)
        assert reach == pytest.approx(0.5 * slope + 0.25 * (predicted - slope))
        assert reach < error + _EVIDENCE_TOLERANCE
    assert _halved_reach(20.0, predicted, 1.0) > error + _EVIDENCE_TOLERANCE
    # The peak where it falls before half the fraction: s^2 / (4 |c|) at f = s / (2 |c|) = 0.25.
    assert _halved_reach(20.0, -20.0, 1.0) == pytest.approx(2.5)
    # Each halving's own fraction, and never below zero.
    assert _halved_reach(2.0 * error, predicted, 0.5) == pytest.approx(0.25 * 2.0 * error + 0.0625 * (predicted - 2.0 * error))
    assert _halved_reach(-1.0, -2.0, 1.0) == 0.0


def test_the_trust_region_step_takes_the_hard_case_exactly():
    """More and Sorensen's hard case: g = 0 at an indefinite point (and g orthogonal to -H's lowest eigenvector) puts
    mu at -lambda_min, where the lowest eigenspace's shifted eigenvalue is 0. The step reaches the boundary along the
    lowest eigenvector, with no division by zero (speed-krylov's -W error run)."""
    import warnings

    from sv_pgs.prior_evidence import _trust_region_step

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        step = _trust_region_step(np.diag([-1.0, 2.0]), np.zeros(2), 1.0)
        np.testing.assert_allclose(np.abs(step), [1.0, 0.0], atol=1e-15)
        # g orthogonal to the lowest eigenvector, its own part inside the radius: the rest at mu = 1, then the boundary.
        step = _trust_region_step(np.diag([-1.0, 2.0]), np.array([0.0, 1.5]), 1.0)
        np.testing.assert_allclose(step[1], 0.5, rtol=1e-12)
        np.testing.assert_allclose(float(np.linalg.norm(step)), 1.0, rtol=1e-12)


def test_offset_group_levels_shift_every_variant_of_a_group_by_its_level_whatever_its_class():
    """Levels are gene-owned offsets, sum-to-zero over groups, never class-centred."""
    class_index = np.array([0, 1, 0, 1, 1, 0, 0, 1])
    groups = np.array([0, 0, 0, 1, 1, 1, 1, 0])
    nodes = np.linspace(np.log(1e-5), np.log(0.5), 8)
    prior = scale_mixture_prior(
        class_index=class_index, log_variance_offset=np.zeros(8), annotation_design=np.zeros((8, 0)), annotation_groups=(),
        nodes=nodes, floor=nodes[0] - 1.0, top=nodes[-1], offset_groups=groups,
    )
    assert prior.level_size == 1 and prior.smoothing_blocks[-1].name == "offset group levels"
    levels = np.array([0.7, -0.7])
    coefficients = np.zeros(prior.coefficient_size)
    coefficients[-1:] = _sum_to_zero_rows(np.arange(2), 2).T @ levels
    shift = log_scale(prior, coefficients) - log_scale(prior, np.zeros(prior.coefficient_size))
    np.testing.assert_allclose(shift, levels[groups], rtol=0.0, atol=8 * np.finfo(np.float64).eps)
    hyperparameters = MixtureHyperparameters(coefficients=coefficients, log_smoothing=np.zeros(len(prior.smoothing_blocks)))
    moved, moved_hyperparameters = relattice(prior, hyperparameters, np.linspace(nodes[0], nodes[-1], 12), nodes[0] - 1.0, nodes[-1])
    np.testing.assert_array_equal(moved.offset_groups, groups)
    moved_shift = log_scale(moved, moved_hyperparameters.coefficients) - log_scale(moved, np.zeros(moved.coefficient_size))
    np.testing.assert_allclose(moved_shift, levels[groups], rtol=0.0, atol=np.sqrt(np.finfo(np.float64).eps))


def test_offset_groups_that_do_not_connect_the_classes_are_refused():
    nodes = np.linspace(np.log(1e-5), np.log(0.5), 8)
    with pytest.raises(ValueError, match="connect the classes"):
        scale_mixture_prior(
            class_index=np.array([0, 0, 1, 1]), log_variance_offset=np.zeros(4), annotation_design=np.zeros((4, 0)), annotation_groups=(),
            nodes=nodes, floor=nodes[0] - 1.0, top=nodes[-1], offset_groups=np.array([0, 0, 1, 1]),
        )


def test_offset_group_levels_are_the_gathered_helmert_rows_and_many_groups_need_no_dense_indicator():
    """F18: the level design is each variant's group's row of the orthonormal sum-to-zero basis (no variant x group
    indicator, no group x group decomposition), and the identifiability test runs on grouped sums."""
    rng = np.random.default_rng(61)
    count, group_count = 3000, 400
    groups = rng.integers(0, group_count, count)
    classes = rng.integers(0, 2, count)
    nodes = np.linspace(np.log(1e-5), np.log(0.5), 8)
    prior = scale_mixture_prior(
        class_index=classes, log_variance_offset=np.zeros(count), annotation_design=np.zeros((count, 0)), annotation_groups=(),
        nodes=nodes, floor=nodes[0] - 1.0, top=nodes[-1], offset_groups=groups,
    )
    labels, group_of_row = np.unique(groups, return_inverse=True)
    np.testing.assert_array_equal(prior.scale_design, _sum_to_zero_rows(group_of_row, labels.shape[0]))
    # a level vector l = H c shifts every member of group g by l_g and sums to zero over the groups
    levels = rng.normal(size=prior.level_size)
    coefficients = np.zeros(prior.coefficient_size)
    coefficients[-prior.level_size :] = levels
    shift = scale_mixture.log_scale(prior, coefficients)
    per_group = np.array([shift[group_of_row == group][0] for group in range(labels.shape[0])])
    np.testing.assert_allclose(shift, per_group[group_of_row], atol=1e-14)
    np.testing.assert_allclose(per_group.sum(), 0.0, atol=1e-12)


def _checked(shape, count=50, nodes=np.linspace(-6.0, 2.0, 33), scale=30.0):
    """The lattice check of the log density ``shape`` of the nodes, for ``count`` effects of precision 50 whose shifts spread by ``scale``."""
    prior = scale_mixture_prior(
        class_index=np.zeros(count, dtype=np.int64), log_variance_offset=np.zeros(count), annotation_design=np.zeros((count, 0)),
        annotation_groups=(), nodes=nodes, floor=nodes[0] + 1.0, top=nodes[-1] - 1.0,
    )
    hyperparameters = MixtureHyperparameters(prior.coefficient_map[: prior.grid_size].T @ shape(nodes), np.zeros(len(prior.smoothing_blocks)))
    cavity = Cavity(precision=np.full(count, 50.0), shift=np.random.default_rng(7).normal(0.0, scale, count))
    return tilted_laws.lattice_check(prior, hyperparameters, cavity, 1 << 24, 64), prior, hyperparameters, cavity


def test_the_lattice_check_asks_for_a_longer_lattice_only_where_the_data_want_one():
    """A density well inside a fine lattice passes. One that rises to the top passes too where every effect is small: mass
    past the top would only take from the nodes the data see. With effects far past the top the data want it."""
    inside = _checked(lambda t: -0.5 * np.square((t + 2.0) / 0.7))[0]
    assert not inside.extend and not inside.refine, inside.record()
    assert not _checked(lambda t: 3.0 * t, scale=7.0)[0].extend
    assert not _checked(lambda t: 60.0 * np.square((t - 2.1) / 8.1), scale=7.0)[0].extend
    check, *state = _checked(lambda t: 3.0 * t, scale=600.0)
    assert check.extend
    # A lattice that ends where a larger effect is as good as another isn't extended, whatever the data want; a shorter one is.
    end = state[0].log_variance_grid[-1]
    assert not tilted_laws.lattice_check(*state, 1 << 24, 64, end).extend
    assert tilted_laws.lattice_check(*state, 1 << 24, 64, end + 1.0).extend


@pytest.mark.parametrize("scale", [30.0, 120.0, 600.0])
def test_no_mass_past_the_top_adds_more_than_the_check_allows(scale):
    """The gain the check states bounds that of every mixture of the density with one node past the top, and it is the slope
    toward the best of them."""
    check, prior, hyperparameters, cavity = _checked(lambda t: 0.5 * t, scale=scale)
    nodes = prior.log_variance_grid
    past = nodes[-1] + (nodes[1] - nodes[0]) * np.arange(1, nodes.shape[0])
    here = tilted_laws.tilted_moments(prior, hyperparameters, cavity, 1 << 24, np).log_normalizer
    variance = np.exp(past)[None, :]
    kept = 1.0 + variance * cavity.precision[:, None]
    ratio = np.exp(-0.5 * np.log(kept) + 0.5 * np.square(cavity.shift)[:, None] * variance / kept - here[:, None])
    gains = [np.sum(np.log1p(share * (ratio - 1.0)), axis=0).max() for share in np.geomspace(1e-7, 0.5, 60)]
    assert max(gains) <= check.gain_past_top + 1e-9
    np.testing.assert_allclose(check.gain_past_top, max(np.sum(ratio - 1.0, axis=0).max(), 0.0), rtol=1e-9)


def test_past_the_top_a_density_goes_on_as_its_polynomial_unless_that_still_rises_at_the_new_top():
    """Four classes: a parabola with its peak inside, one that turns past the top, one that rises to it, one with its peak
    past it. On the old nodes nothing changes; the second and the third stay at their lowest value past the top."""
    nodes = np.linspace(-6.0, 2.0, 33)
    prior = scale_mixture_prior(
        class_index=np.arange(8) % 4, log_variance_offset=np.zeros(8), annotation_design=np.zeros((8, 0)), annotation_groups=(),
        nodes=nodes, floor=-5.0, top=1.0,
    )

    def shapes(t):
        return np.stack([-np.square(t + 2.0), 0.9 * np.square(t - 3.5), 3.0 * t, -0.2 * np.square(t - 4.0)])

    values = shapes(nodes) - shapes(nodes).mean(axis=1, keepdims=True)
    parts = np.vstack([values.mean(axis=0), values - values.mean(axis=0)])
    coefficients = (parts @ prior.coefficient_map[: prior.grid_size, : prior.pooled_size]).ravel()
    moved, continued = scale_mixture.extended_lattice(prior, MixtureHyperparameters(coefficients, np.zeros(len(prior.smoothing_blocks))))
    wider = moved.log_variance_grid
    expected = shapes(wider)
    expected[1, wider > 3.5] = 0.0
    expected[2, wider > 2.0] = 6.0
    actual = class_log_density(moved, continued.coefficients)
    np.testing.assert_allclose(actual - actual[:, :1], expected - expected[:, :1], atol=1e-7)


def test_a_finite_log_variance_past_double_precision_keeps_its_finite_normalizer():
    # The audit's M18: at log v = 1000, P = 1, h = 0 the log normalizer is -1/2 log(1 + v P) = -500, not -inf.
    conditional, retained, ratio_retained, log_component, _signal = tilted_laws._kernel_terms(
        np.zeros((1, 1)), np.zeros(1), np.array([1000.0]), np.array([1.0]), np.array([0.0])
    )
    assert np.isfinite(log_component[0, 0]) and np.isclose(log_component[0, 0], -500.0, rtol=0.0, atol=1e-9)
    assert conditional[0, 0] == 1.0 and retained[0, 0] == 0.0 and ratio_retained[0, 0] == 1.0
    # With a shift the h^2 / (2P) term stays too.
    log_component = tilted_laws._kernel_terms(np.zeros((1, 1)), np.zeros(1), np.array([1000.0]), np.array([2.0]), np.array([3.0]))[3]
    assert np.isclose(log_component[0, 0], -0.5 * (1000.0 + np.log(2.0)) + 0.5 * 9.0 / 2.0, rtol=0.0, atol=1e-9)


def _objective_from_components(prior, coefficients, cavity):
    """(value, magnitude, gradient, Hessian) of ``_data_objective`` from each record's dense components."""
    grid_size, scale_span = prior.grid_size, slice(prior.density_size, prior.density_size + prior.scale_size)
    gradient = np.zeros(prior.density_size + prior.scale_size)
    hessian = np.zeros((gradient.shape[0], gradient.shape[0]))
    value = magnitude = 0.0
    for class_position, class_rows in enumerate(prior.class_rows):
        span, mass = slice(class_position * grid_size, (class_position + 1) * grid_size), np.exp(class_log_density(prior, coefficients))[class_position]
        gradient[span] -= class_rows.shape[0] * mass
        hessian[span, span] -= class_rows.shape[0] * (np.diag(mass) - np.outer(mass, mass))
    for class_position, rows, terms in tilted_laws._class_terms(prior, coefficients, cavity, _WORKING_BYTES):
        span, weights, design = slice(class_position * grid_size, (class_position + 1) * grid_size), terms.responsibility, prior.scale_design[rows]
        mean = np.sum(weights * terms.first, axis=1)
        centred = terms.first - mean[:, None]
        value += float(np.sum(terms.log_normalizer))
        magnitude += float(np.sum(np.abs(terms.log_normalizer)))
        gradient[span] += weights.sum(axis=0)
        gradient[scale_span] += design.T @ mean
        hessian[span, span] += np.diag(weights.sum(axis=0)) - weights.T @ weights
        hessian[span, scale_span] += (weights * centred).T @ design
        hessian[scale_span, scale_span] += design.T @ (np.sum(weights * (np.square(centred) + terms.second), axis=1)[:, None] * design)
    hessian[scale_span, : prior.density_size] = hessian[: prior.density_size, scale_span].T
    return SimpleNamespace(value=value, magnitude=magnitude, gradient=gradient, hessian=hessian)


def test_the_fused_host_objective_is_the_sum_of_the_components():
    """``_host_objective`` (one pass over the records, the device kernel's host twin) against the dense components' sums,
    value, gradient and Hessian, with an annotation scale design; and ``_data_value``'s fused
    pass against the rows' normalizers."""
    from sv_pgs.line_integrals import _data_value
    from sv_pgs.scale_mixture import class_log_density, log_scale
    from sv_pgs.tilted_laws import _host_objective, _kernel_chunks

    prior, cavity = _problem(variant_count=60, seed=51, node_count=12)
    assert prior.scale_size
    hyperparameters = _hyperparameters(prior, 52, log_smoothing=1.0)
    expected = _objective_from_components(prior, hyperparameters.coefficients, cavity)
    got = _host_objective(prior, hyperparameters.coefficients, cavity, True)
    np.testing.assert_allclose(got.value, expected.value, rtol=1e-12)
    np.testing.assert_allclose(got.magnitude, expected.magnitude, rtol=1e-12)
    scale = float(np.max(np.abs(expected.gradient)))
    np.testing.assert_allclose(got.gradient, expected.gradient, rtol=1e-12, atol=1e-12 * scale)
    scale = float(np.max(np.abs(expected.hessian)))
    np.testing.assert_allclose(got.hessian, expected.hessian, rtol=1e-12, atol=1e-12 * scale)
    log_density = class_log_density(prior, hyperparameters.coefficients)
    scales = log_scale(prior, hyperparameters.coefficients)
    held = sum(float(np.sum(rows.normalizers(log_density[c])[0])) for c, _r, rows in _kernel_chunks(prior, scales, cavity, _WORKING_BYTES))
    np.testing.assert_allclose(_data_value(prior, hyperparameters.coefficients, cavity, _WORKING_BYTES, np), held, rtol=1e-12)


@pytest.mark.parametrize("annotated", [True, False])
def test_the_search_sums_to_the_same_bits_with_any_memory(monkeypatch, annotated):
    """The objective, the value and the lines' sums over the same records with more and less memory, their kernel rows held or not. The pieces are
    the same ones, so every bit is."""
    monkeypatch.setattr(memory_broker, "HOST_PIECE_BYTES", 1 << 14)
    prior, cavity = _problem(variant_count=600, seed=51, node_count=12)
    if not annotated:
        prior = scale_mixture.without_annotations(prior)
    hyperparameters = _hyperparameters(prior, 52, log_smoothing=1.0)
    directions = np.eye(prior.coefficient_size)[:, [0, -1]]
    steps = {0: np.linspace(-1.0, 1.0, 7), 1: np.linspace(-0.5, 0.5, 5)}
    found = []
    for working_bytes in (1 << 14, 1 << 17, 1 << 20, 1 << 30):
        token = tilted_laws._STEP_CACHE.set({})
        try:
            objective = tilted_laws._data_objective(prior, hyperparameters.coefficients, cavity, working_bytes)
            value = line_integrals._data_value(prior, hyperparameters.coefficients, cavity, working_bytes)
            lines = line_integrals._lines(prior, hyperparameters.log_smoothing, hyperparameters.coefficients, directions, cavity, working_bytes)(steps)
        finally:
            tilted_laws._STEP_CACHE.reset(token)
        found.append(np.concatenate([[objective.value, value], objective.gradient, objective.hessian.ravel(), lines[0], lines[1]]))
    for other in found[1:]:
        np.testing.assert_array_equal(other, found[0])
    with pytest.raises(MemoryError, match="one piece of a sum .* of this machine's memory"):
        line_integrals._data_value(prior, hyperparameters.coefficients, cavity, 1 << 10)


def test_a_line_keeps_its_formed_rows_only_where_the_next_find_room(monkeypatch):
    """A ledger can hold more than the count of the rows foresees. Where the second class's piece then finds no room beside the first's formed rows, each
    pass forms its rows anew, to the same bits."""
    prior, cavity = _problem(variant_count=600, seed=51, node_count=12)
    assert prior.class_count > 1
    hyperparameters = _hyperparameters(prior, 52, log_smoothing=1.0)
    density_direction, steps = np.eye(prior.coefficient_size)[:, [0]], {0: np.linspace(-1.0, 1.0, 7)}
    roomy, short = (
        line_integrals._lines(prior, hyperparameters.log_smoothing, hyperparameters.coefficients, density_direction, cavity, _WORKING_BYTES) for _ in range(2)
    )
    expected, asked = roomy(steps)[0], []

    def second_time_none(_array_module, nbytes: int) -> int:
        asked.append(nbytes)
        return 0 if len(asked) == 2 else nbytes

    patch_engine(monkeypatch, "grantable", second_time_none)
    np.testing.assert_array_equal(short(steps)[0], expected)
    assert len(asked) > 2


def _reference_variant_derivatives(prior, coefficients, cavity):
    """The derivatives of ``_derivative_pieces``' docstring from the dense components, two-pass centred."""
    from sv_pgs.scale_mixture import class_log_density, log_scale
    from sv_pgs.tilted_laws import _KernelRows

    log_density = class_log_density(prior, coefficients)
    scales = log_scale(prior, coefficients)
    out = {name: np.empty(prior.variant_count) for name in (
        "mean", "second", "variance", "variance_by_shift", "mean_by_precision", "variance_by_precision", "mean_by_log_scale", "second_by_log_scale",
    )}
    by_mean = np.empty((prior.variant_count, prior.grid_size))
    by_second = np.empty((prior.variant_count, prior.grid_size))
    for class_position, rows in enumerate(prior.class_rows):
        kernel = _KernelRows(scales[rows], prior.log_variance_grid, cavity.precision[rows], cavity.shift[rows])
        terms = kernel.components(log_density[class_position])
        w, c, r = terms.responsibility, terms.conditional_variance, kernel.retained
        mu = cavity.shift[rows][:, None] * c
        raw = c + mu * mu
        ell = -0.5 * raw
        f = terms.first

        def expectation(values):
            return np.sum(w * values, axis=1)

        m, s2 = expectation(mu), expectation(raw)
        d, dr = mu - m[:, None], raw - s2[:, None]
        dl, df = ell - expectation(ell)[:, None], f - expectation(f)[:, None]
        m_p = expectation(dl * d) - expectation(mu * c)
        out["mean"][rows], out["second"][rows], out["variance"][rows] = m, s2, s2 - m * m
        out["variance_by_shift"][rows] = expectation(d**3) + 3.0 * expectation(c * d)
        out["mean_by_precision"][rows] = m_p
        out["variance_by_precision"][rows] = expectation(dl * dr) - expectation(c * c + 2.0 * mu * mu * c) - 2.0 * m * m_p
        out["mean_by_log_scale"][rows] = expectation(df * d) + expectation(mu * r)
        out["second_by_log_scale"][rows] = expectation(df * dr) + expectation((c + 2.0 * mu * mu) * r)
        by_mean[rows], by_second[rows] = w * d, w * dr
    return out, by_mean, by_second


def test_a_prior_on_another_lattice_shares_its_records() -> None:
    from sv_pgs.scale_mixture import halved_lattice, prior_over, prior_records

    prior, _cavity = _problem(variant_count=60, seed=51, node_count=12)
    moved, _start = halved_lattice(prior, _hyperparameters(prior, 52, log_smoothing=1.0))
    assert moved.grid_size == 2 * prior.grid_size and np.shares_memory(moved.scale_design, prior.scale_design) and moved.class_rows is prior.class_rows
    generator = np.random.default_rng(2)
    classes, design = np.repeat([1, 0, 1], 20), generator.standard_normal((60, 2))
    records = prior_records(classes, design)
    np.testing.assert_allclose(np.stack([records.design[classes == label].mean(axis=0) for label in (0, 1)]), 0.0, atol=1e-15)
    given = dict(annotation_groups=(), floor=prior.kernel_floor, top=prior.kernel_top, nodes=prior.log_variance_grid)
    with pytest.raises(ValueError, match="cover every design column"):
        prior_over(records, log_variance_offset=np.zeros(60), **given)
    for offset in np.zeros(60), generator.standard_normal(60):
        assert prior_over(prior_records(classes, design[:, :0]), log_variance_offset=offset, **given).class_index.dtype == np.int64


@pytest.mark.parametrize("together", [1, 7])
def test_the_fused_variant_derivatives_are_the_dense_components_moments(monkeypatch: pytest.MonkeyPatch, together: int) -> None:
    """``_derivative_pieces``' fused host pass (``_derivative_rows``) against the moments formed densely from the
    components, with an annotation scale design, in pieces of ``together`` records."""
    from sv_pgs import tilted_laws
    from sv_pgs.prior_curvature import _DERIVATIVE_FIELDS, _derivative_pieces

    prior, cavity = _problem(variant_count=60, seed=51, node_count=12)
    hyperparameters = _hyperparameters(prior, 52, log_smoothing=1.0)
    monkeypatch.setattr(tilted_laws, "piece_rows", lambda *_arguments: 1)
    fields, got = np.empty((60, len(_DERIVATIVE_FIELDS))), np.empty((2, 60, prior.grid_size))
    for position, rows, of_rows, *by_node in _derivative_pieces(prior, hyperparameters.coefficients, cavity, _WORKING_BYTES, together):
        assert rows.size == together or rows[-1] == prior.class_rows[position][-1] and rows.size <= together
        fields[rows], got[0, rows], got[1, rows] = of_rows, *by_node
    expected, by_mean, by_second = _reference_variant_derivatives(prior, hyperparameters.coefficients, cavity)
    for name, values in expected.items():
        scale = float(np.max(np.abs(values)))
        np.testing.assert_allclose(fields[:, _DERIVATIVE_FIELDS.index(name)], values, rtol=1e-10, atol=1e-10 * scale, err_msg=name)
    for values, expected_values in zip(got, (by_mean, by_second), strict=True):
        np.testing.assert_allclose(values, expected_values, rtol=1e-10, atol=1e-10 * float(np.max(np.abs(expected_values))))


def test_the_trust_radius_follows_the_models_measured_agreement():
    """``_next_radius``: a step that reached the radius goes to L / (2 e), e the model's measured relative error along
    it, where that is past doubling. An error >= 1/2 (measured, or the realized gain's resolution over the prediction)
    supports no longer step; a step short of the radius keeps it; a deviation within the gain's resolution doubles it;
    an undefined ratio (an unmeasured gain, or a prediction of no gain) keeps it."""
    from types import SimpleNamespace

    from sv_pgs.prior_search import _next_radius

    newton = SimpleNamespace(gradient=np.array([2.0, 0.0]), total=np.diag([1.0, 1.0]))
    proposal = np.array([1.0, 0.0])
    predicted = 2.0 - 0.5
    assert _next_radius(newton, proposal, 1.0, 1.0, predicted * 0.99, 1e-6) == pytest.approx(1.0 / (2.0 * 0.01))
    assert _next_radius(newton, proposal, 1.0, 1.0, predicted * 0.2, 1e-6) == 1.0
    assert _next_radius(newton, proposal, 1.0, 1.0, -predicted, 1e-6) == 1.0
    assert _next_radius(newton, proposal, 1.0, 1.0, predicted, predicted / 2) == 1.0
    # The model agrees with the realized gain to within its resolution: the error is unmeasured, so no extrapolation.
    assert _next_radius(newton, proposal, 1.0, 1.0, predicted, 0.03) == 2.0
    assert _next_radius(newton, proposal, 1.0, 1.0, predicted * (1.0 - 1e-12), 1e-15) == pytest.approx(1.0 / (2.0 * 1e-12), rel=1e-3)
    assert _next_radius(newton, proposal, 1.0, 1.0, predicted * (1.0 - 1e-15), 1e-12) == 2.0
    assert _next_radius(newton, proposal, 4.0, 1.0, predicted, 1e-6) == 4.0
    assert _next_radius(newton, proposal, 1.0, 1.0, np.nan, np.nan) == 1.0
    assert _next_radius(newton, proposal, 1.0, 1.0, predicted, np.inf) == 1.0
    # B + S curves the step down by more than g rises along it: the model predicts no gain, so the ratio is undefined.
    assert _next_radius(SimpleNamespace(gradient=np.array([1.0, 0.0]), total=np.diag([3.0, 1.0])), proposal, 1.0, 1.0, 0.5, 1e-6) == 1.0


def test_an_inner_step_is_accepted_only_where_its_trust_region_ratio_is_defined():
    """``_ratio_defined``: both gains finite and positive and their quotient finite. Two finite positive gains whose
    quotient overflows (a prediction of 1e-320 against a realized 1e-3) leave the ratio undefined, so the step is
    refused."""
    from sv_pgs.prior_search import _ratio_defined

    assert _ratio_defined(0.5, 1.0) and _ratio_defined(1e-300, 1e-300)
    assert not _ratio_defined(1e-3, 1e-320) and 1e-3 / 1e-320 == np.inf
    for realized, predicted in ((0.0, 1.0), (-1.0, 1.0), (np.nan, 1.0), (np.inf, 1.0), (1.0, 0.0), (1.0, -1.0), (1.0, np.nan), (1.0, np.inf)):
        assert not _ratio_defined(realized, predicted), (realized, predicted)


def test_the_moving_rows_kernel_is_the_log_sum_exp_of_the_kernel_terms():
    # The linear-term sum (one exponential and one square root a node) against the log-sum-exp of _kernel_terms, at
    # ordinary rows and at the edges it hands to the exact form: overflowing and underflowing scales, a near-improper
    # negative precision, a shift whose h^2 c / 2 dwarfs everything, and a density with -inf nodes.
    generator = np.random.default_rng(71)
    grid = np.linspace(-9.0, 4.0, 23)
    steps = np.array([-40.0, -2.0, -0.3, 0.0, 0.7, 3.0, 40.0])
    log_density = generator.normal(size=(steps.shape[0], grid.shape[0]))
    log_density[:, :3] = -np.inf
    log_density = scale_mixture._log_normalized(log_density, axis=1)
    rows = 40
    log_scales = generator.normal(scale=2.0, size=rows)
    slopes = generator.normal(scale=3.0, size=rows)
    precision = np.exp(generator.normal(scale=2.0, size=rows))
    shift = generator.normal(scale=3.0, size=rows) * np.sqrt(precision)
    log_scales[:3] = [700.0, -760.0, 40.0]
    slopes[:3] = [0.0, 0.0, 30.0]
    precision[3], log_scales[3], slopes[3] = -0.9 * np.exp(-grid[-1]), 0.0, 0.0
    shift[4] = 1e4
    out, means, variances = np.empty((3, rows, steps.shape[0]))
    assert not _moving_line_rows(log_density, log_scales, slopes, steps, grid, precision, shift, scale_mixture._LOST_BELOW, out, means, variances)
    for row in range(rows):
        scales_at = log_scales[row] + slopes[row] * steps
        for position, scale in enumerate(scales_at):
            conditional, _retained, _ratio_retained, terms, _signal = _kernel_terms(log_density[position], np.array([scale]), grid, precision[row : row + 1], shift[row : row + 1])
            expected = float(scale_mixture._log_sum_exp(terms, axis=1)[0])
            assert abs(out[row, position] - expected) <= 1e-13 * max(1.0, abs(expected)), (row, position, out[row, position], expected)
            mean = shift[row] * float(np.exp(terms[0] - expected) @ conditional[0])
            # The shares' own exponents are known to eps times the largest term, 1e8 at the largest shift.
            rounding = 1e-13 + 4.0 * np.finfo(np.float64).eps * abs(expected)
            assert abs(means[row, position] - mean) <= rounding * abs(mean), (row, position, means[row, position], mean)
            shares = np.exp(terms[0] - expected)
            variance = float(shares @ conditional[0]) + shift[row] ** 2 * float(shares @ np.square(conditional[0] - shares @ conditional[0]))
            # The spread is a difference of two terms of the squared mean's size.
            assert abs(variances[row, position] - variance) <= 4.0 * rounding * (variance + mean**2), (row, position, variances[row, position], variance)
    improper = precision.copy()
    improper[5] = -2.0 * np.exp(-(log_scales[5] + grid[0]))
    assert _moving_line_rows(log_density, log_scales, np.zeros(rows), steps, grid, improper, shift, scale_mixture._LOST_BELOW, out, means, variances)


def test_the_moving_rows_kernel_s_vector_exponential_is_exp_down_to_the_normal_range():
    # One node holds the density, so log Z is that node's own term, at every distance from the largest h^2 c / 2, 0 to 785 nats. A
    # limit of 0 keeps the linear sum also where the kernel would hand it to the exact form: the term is right or, below the normal
    # range, 0.
    nodes = np.linspace(-9.0, 4.0, 400)
    precision, shift = np.ones(1), np.full(1, 40.0)
    top = 0.5 * 40.0**2 / (1.0 + np.exp(-nodes[-1]))
    lost, (out, means, variances) = 0, np.empty((3, 1, 1))
    for node in range(nodes.shape[0]):
        alone = np.full((1, nodes.shape[0]), -np.inf)
        alone[0, node] = 0.0
        assert not _moving_line_rows(alone, np.zeros(1), np.zeros(1), np.zeros(1), nodes, precision, shift, 0.0, out, means, variances)
        expected = float(_kernel_terms(alone[0], np.zeros(1), nodes, precision, shift)[3][0, node])
        if out[0, 0] == -np.inf:
            lost += 1
            assert expected - top <= np.log(np.finfo(np.float64).tiny) + 1.0
        else:
            assert abs(out[0, 0] - expected) <= 1e-13 * max(1.0, abs(expected)), (node, out[0, 0], expected)
    assert 0 < lost < nodes.shape[0]


def test_the_batched_lines_are_each_lines_own_values(monkeypatch):
    # Directions that share their fixed rows share one GEMM over all their steps; each direction's values are its own
    # pass's, with a scale design (moving rows) and without, and in small pieces.
    prior, cavity = _problem(variant_count=60, seed=51, node_count=12)
    hyperparameters = _hyperparameters(prior, 52, log_smoothing=1.0)
    generator = np.random.default_rng(73)
    directions = 0.3 * generator.standard_normal((prior.coefficient_size, 4))
    directions[prior.coefficient_size - prior.scale_size :, :2] = 0.0
    requests = {column: generator.normal(scale=2.0, size=3 + column) for column in range(4)}
    for piece in (1 << 25, 1 << 12):
        monkeypatch.setattr(memory_broker, "HOST_PIECE_BYTES", piece)
        batched = _lines(prior, hyperparameters.log_smoothing, hyperparameters.coefficients, directions, cavity, _WORKING_BYTES)(requests)
        for column, steps in requests.items():
            alone = _line(prior, hyperparameters.log_smoothing, hyperparameters.coefficients, directions[:, column], cavity, _WORKING_BYTES)(steps)
            np.testing.assert_allclose(batched[column], alone, rtol=1e-13, atol=1e-13 * float(np.max(np.abs(alone))))


def test_a_record_s_responses_are_the_components():
    # What the annotated passes take from a record, against the dense components, at ordinary records and at the edges handed to the log
    # form: overflowing and underflowing scales, a v P of 1e142, a near-improper negative precision, a shift whose h^2 c / 2 dwarfs
    # everything and -inf density nodes.
    generator = np.random.default_rng(74)
    grid = np.linspace(-9.0, 4.0, 23)
    log_density = generator.normal(size=grid.shape[0])
    log_density[:3] = -np.inf
    log_density = scale_mixture._log_normalized(log_density, axis=0)
    rows = 40
    log_scales = generator.normal(scale=2.0, size=rows)
    precision = np.exp(generator.normal(scale=2.0, size=rows))
    shift = generator.normal(scale=3.0, size=rows) * np.sqrt(precision)
    log_scales[:3] = [700.0, -760.0, 300.0]
    precision[2] = 1e10
    precision[3], log_scales[3] = -0.9 * np.exp(-grid[-1]), 0.0
    shift[4] = 1e4
    responsibility, firsts, seconds, thirds = (np.empty((rows, grid.shape[0])) for _ in range(4))
    log_normalizer = np.empty(rows)
    for row in range(rows):
        log_normalizer[row], improper = tilted_laws._responses(
            0, log_density[None, :], np.exp(log_density)[None, :], grid, np.exp(grid), log_scales[row], precision[row], shift[row] ** 2,
            responsibility[row], np.empty(grid.shape[0]), firsts[row], seconds[row], thirds[row],
        )
        assert not improper
    terms = tilted_laws._KernelRows(log_scales, grid, precision, shift).components(log_density)
    for got, want in ((log_normalizer, terms.log_normalizer), (responsibility, terms.responsibility), (firsts, terms.first), (seconds, terms.second), (thirds, terms.third)):
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12 * float(np.max(np.abs(want))))


def test_a_state_is_itself_through_a_views_basis():
    # The hyper step returns x through its view's basis, x = K K'x, which moves its last bits: the outer loop's
    # zero-length test must read that as the state itself (its remainder then needs no trial), and a move of x or a
    # weight above half precision, or another edge, as a step.
    from sv_pgs.prior_search import _same_point

    prior, _cavity = _problem(variant_count=60, seed=51, node_count=12)
    hyperparameters = _hyperparameters(prior, 52, log_smoothing=1.0)
    _view, allowed = _restricted_prior(prior, frozenset({0}))
    x = allowed @ (allowed.T @ hyperparameters.coefficients)
    state = MixtureHyperparameters(coefficients=x, log_smoothing=np.where(np.arange(hyperparameters.log_smoothing.shape[0]) == 0, np.inf, hyperparameters.log_smoothing))
    returned = replace(state, coefficients=allowed @ (allowed.T @ x))
    assert _same_point(returned, state)
    assert not _same_point(replace(state, coefficients=x + 1e-6 * (1.0 + np.max(np.abs(x)))), state)
    moved = np.array(state.log_smoothing, copy=True)
    assert np.any(np.isfinite(moved))
    moved[np.flatnonzero(np.isfinite(moved))[0]] += 1e-6
    assert not _same_point(replace(state, log_smoothing=moved), state)
    freed = np.array(state.log_smoothing, copy=True)
    freed[0] = 1.0
    assert not _same_point(replace(state, log_smoothing=freed), state)


def test_inner_trust_agreement_uses_the_mode_objective_without_laplace_offsets():
    from types import SimpleNamespace
    from sv_pgs.prior_search import _inner_step_agreement, _next_radius
    hessian = np.array([[2., .3], [.3, 4.]])
    gradient = np.array([.2, -.1])
    step = np.array([1e-4, -1e-4])
    end_gradient = gradient - hessian @ step
    exact = float(gradient @ step - .5 * step @ hessian @ step)
    gain, rounding = _inner_step_agreement(gradient, end_gradient, step)
    assert gain == pytest.approx(exact, rel=1e-14)
    assert rounding < 1e-14 * abs(gain)
    length = float(np.linalg.norm(step))
    newton = SimpleNamespace(gradient=gradient, total=hessian)
    # A separate absolute evidence diagnostic must not freeze this accurately modelled local step.
    assert _next_radius(newton, step, length, length, gain, rounding) > length
    assert _next_radius(newton, step, length, length, gain, .02) == length


@pytest.mark.parametrize("node_count", [8, 17, 33])
@pytest.mark.parametrize("offset_group_count", [0, 3])
def test_all_infinite_constraints_use_the_exact_null_space_without_a_dense_decomposition(monkeypatch, node_count, offset_group_count):
    prior, cavity = _problem(variant_count=60, seed=13, node_count=node_count, offset_group_count=offset_group_count)
    constraints = []
    for block in prior.smoothing_blocks:
        embedded = np.zeros((block.factor.shape[0], prior.coefficient_size))
        embedded[:, block.coordinates] = block.factor
        constraints.append(embedded)
    constraint = np.vstack(constraints)
    _, singular, right = np.linalg.svd(constraint)
    rank = np.count_nonzero(singular > np.finfo(float).eps * max(constraint.shape) * singular[0])
    reference = right[rank:].T
    assert reference.shape[1] == 2

    def forbidden(*args, **kwargs):
        raise AssertionError("all-infinite restriction needs no dense SVD")

    monkeypatch.setattr(np.linalg, "svd", forbidden)
    view, allowed = _restricted_prior(prior, frozenset(range(len(prior.smoothing_blocks))))
    np.testing.assert_allclose(allowed @ allowed.T, reference @ reference.T, atol=2e-10)
    assert view.coefficient_size == 2 and not view.smoothing_blocks
    np.testing.assert_allclose(view.null_basis @ view.null_basis.T, np.eye(2), atol=1e-14)
    coefficients = np.array([0.3, -0.7])
    np.testing.assert_allclose(
        tilted_moments(view, MixtureHyperparameters(coefficients, np.zeros(0)), cavity, _WORKING_BYTES, np).log_normalizer,
        tilted_moments(prior, MixtureHyperparameters(allowed @ coefficients, np.full(len(prior.smoothing_blocks), np.inf)), cavity, _WORKING_BYTES, np).log_normalizer,
        atol=1e-13,
    )


@pytest.mark.parametrize("move", [scale_mixture.halved_lattice, scale_mixture.extended_lattice])
def test_all_infinite_transfer_agrees_with_dense_constraint_projection(monkeypatch, move):
    prior, _ = _problem(variant_count=60, seed=13, node_count=13, offset_group_count=3)
    coefficients = np.random.default_rng(23).normal(size=prior.coefficient_size)
    # First transfer unconstrained nodal functions; independently project the result onto the new constraints.
    finite = MixtureHyperparameters(coefficients, np.zeros(len(prior.smoothing_blocks)))
    moved, unconstrained = move(prior, finite)
    constraints = []
    for block in moved.smoothing_blocks:
        embedded = np.zeros((block.factor.shape[0], moved.coefficient_size))
        embedded[:, block.coordinates] = block.factor
        constraints.append(embedded)
    constraint = np.vstack(constraints)
    expected = unconstrained.coefficients - np.linalg.lstsq(constraint, constraint @ unconstrained.coefficients, rcond=None)[0]

    def forbidden(*args, **kwargs):
        raise AssertionError("all-infinite transfer needs no dense least-squares solve")

    monkeypatch.setattr(np.linalg, "lstsq", forbidden)
    _, actual = move(prior, MixtureHyperparameters(coefficients, np.full(len(prior.smoothing_blocks), np.inf)))
    np.testing.assert_allclose(actual.coefficients, expected, atol=2e-10)
    np.testing.assert_array_equal(actual.coefficients[moved.pooled_size:], 0.0)


@pytest.mark.parametrize("slope", [-0.7, 0.5])
def test_refinement_keeps_quadrature_boundaries_and_converges_to_the_same_truncated_density(slope):
    # Density remains nonzero at the finite interval's ends. Equal-weight midpoint quadrature must refine the same
    # interval; keeping the old end nodes instead moves its bounds and produces a first-order normalization drift.
    nodes = np.linspace(-8.0, -1.0, 33)
    prior = scale_mixture_prior(
        class_index=np.zeros(1, dtype=np.int64), log_variance_offset=np.zeros(1), annotation_design=np.zeros((1, 0)),
        annotation_groups=(), nodes=nodes, floor=-7.0, top=-1.0,
    )
    log_density = slope * nodes
    hyperparameters = MixtureHyperparameters(
        prior.coefficient_map.T @ (log_density - log_density.mean()), np.full(len(prior.smoothing_blocks), np.inf),
    )
    precision, shift = 50.0, 7.0
    cavity = Cavity(precision=np.array([precision]), shift=np.array([shift]))
    spacing = nodes[1] - nodes[0]
    lower, upper = nodes[0] - spacing / 2, nodes[-1] + spacing / 2

    def integrate(function):
        return quad(function, lower, upper, epsabs=1e-12, epsrel=1e-12)[0]

    def density(t):
        return np.exp(slope * t)

    def kernel(t):
        variance = np.exp(t)
        return np.exp(-0.5 * np.log1p(precision * variance) + 0.5 * shift**2 * variance / (1 + precision * variance))

    def conditional_mean(t):
        return shift * np.exp(t) / (1 + precision * np.exp(t))

    def conditional_variance(t):
        return np.exp(t) / (1 + precision * np.exp(t))

    normalizer = integrate(lambda t: density(t) * kernel(t))
    mean = integrate(lambda t: density(t) * kernel(t) * conditional_mean(t)) / normalizer
    variance = integrate(lambda t: density(t) * kernel(t) * (conditional_variance(t) + conditional_mean(t)**2)) / normalizer - mean**2
    reference = np.array([np.log(normalizer / integrate(density)), mean, variance])
    previous = None
    for level in range(4):
        grid = prior.log_variance_grid
        step = grid[1] - grid[0]
        np.testing.assert_allclose([grid[0] - step / 2, grid[-1] + step / 2], [lower, upper], rtol=0, atol=1e-13)
        assert prior.grid_size == 33 * 2**level
        got = tilted_moments(prior, hyperparameters, cavity, _WORKING_BYTES, np)
        error = np.abs(np.array([got.log_normalizer[0], got.mean[0], got.variance[0]]) - reference)
        if previous is not None:
            assert np.all(error < 0.27 * previous + 1e-13), (previous, error)
        previous = error
        prior, hyperparameters = halved_lattice(prior, hyperparameters)


@pytest.mark.parametrize("available", [True, False])
def test_derivative_chunk_reclaims_idle_memory_or_refuses_a_tiny_chunk(monkeypatch, available):
    """A full metered device with an idle cache still gives curvature a device-wide chunk. With those same bytes
    genuinely live it refuses before launching, rather than silently scheduling one kernel per variant."""
    from types import SimpleNamespace
    from contextvars import ContextVar
    from sv_pgs import memory_broker
    from sv_pgs.memory_broker import MemoryBroker, device_pool

    device = SimpleNamespace(id=0, attributes={"MultiProcessorCount": 4, "MaxThreadsPerMultiProcessor": 32})
    xp = SimpleNamespace(cuda=SimpleNamespace(Device=lambda: device, runtime=SimpleNamespace(getDevice=lambda: 0)))
    pool = device_pool(0)
    capacity = 1 << 20
    live = [capacity - 1]
    broker = MemoryBroker({pool: capacity}, meters={pool: lambda: live[0]})
    if available:
        def evict():
            live[0] = 0
        lease = broker.admit(pool, live[0], "old panels", evict, allocated=True)
        assert lease is not None
    monkeypatch.setattr(memory_broker, "_CURRENT", ContextVar("ledger", default=broker))
    with tilted_laws.device_scope(xp):
        if available:
            chunk, budget = prior_curvature._derivative_chunk(capacity, 146, 1000)
            assert chunk >= 128 and (1000 + chunk - 1) // chunk < 10
            assert budget == capacity and not lease.live
        else:
            with pytest.raises(MemoryError, match="EB derivative chunk"):
                prior_curvature._derivative_chunk(capacity, 146, 1000)


def test_the_device_kernels_set_their_error_flag_atomically():
    """Every thread that finds an improper cavity sets its launch's one error flag; plain stores of the same value from
    many threads race in CUDA's memory model, so each kernel's is an atomic exchange. ``node_terms`` marks its caller's
    local variable, by a plain store: an atomic on a thread's own memory faults the device. Read from the kernels' source
    here: they run only on a device (``test_engine_kernels_cuda``)."""
    helpers, *kernels = engine_kernels._SOURCE.split('extern "C" __global__ void ')
    assert len(kernels) == 3 and "*improper = 1" in helpers and "atomicExch(" not in helpers
    for kernel in kernels:
        assert kernel.count("atomicExch(improper, 1)") == 1 and "*improper = 1" not in kernel
        assert kernel.count("node_terms(") == kernel.count("&log_root, &bad)") > 0


def test_derivative_chunk_floor_respects_small_classes_and_working_budgets(monkeypatch):
    from types import SimpleNamespace
    from contextvars import ContextVar
    from sv_pgs import memory_broker
    from sv_pgs.memory_broker import MemoryBroker, device_pool

    device = SimpleNamespace(id=0, attributes={"MultiProcessorCount": 4, "MaxThreadsPerMultiProcessor": 32})
    xp = SimpleNamespace(cuda=SimpleNamespace(Device=lambda: device, runtime=SimpleNamespace(getDevice=lambda: 0)))
    broker = MemoryBroker({device_pool(0): 1 << 20}, meters={device_pool(0): lambda: 0})
    monkeypatch.setattr(memory_broker, "_CURRENT", ContextVar("ledger", default=broker))
    row_bytes = engine_kernels.derivative_row_bytes(146)
    with tilted_laws.device_scope(xp):
        assert prior_curvature._derivative_chunk(1 << 20, 146, 7)[0] == 7
        chunk, budget = prior_curvature._derivative_chunk(16 * row_bytes, 146, 1000)
        assert 1 < chunk < 128 and budget == 16 * row_bytes
        assert chunk * row_bytes < budget


@pytest.mark.parametrize("classes", [np.repeat([0, 1], 6), np.tile([0, 1], 6)], ids=["consecutive", "interleaved"])
@pytest.mark.parametrize("span", [5, 512])
def test_the_moves_of_the_moments_are_the_same_in_blocks_of_any_size(monkeypatch: pytest.MonkeyPatch, classes: np.ndarray, span: int) -> None:
    """Every variant once, with its own class's density derivatives and its row of the scale design, along each combination of the directions."""
    from types import SimpleNamespace

    generator = np.random.default_rng(6)
    by_density, design = generator.standard_normal((2, 12, 5)), generator.standard_normal((12, 3))
    values = generator.standard_normal((12, len(prior_curvature._DERIVATIVE_FIELDS)))
    fields = dict(zip(prior_curvature._DERIVATIVE_FIELDS, values.T, strict=True))
    prior = SimpleNamespace(
        class_rows=tuple(np.flatnonzero(classes == label) for label in (0, 1)), class_count=2, grid_size=5, density_size=10, scale_size=3, scale_design=design,
    )
    directions, combinations = generator.standard_normal((13, 4)), generator.standard_normal((4, 2))
    of_class = directions[:10].reshape(2, 5, 4)[classes]
    means, seconds = (
        np.einsum("jk,jks->js", by_node, of_class) + fields[name][:, None] * (design @ directions[10:])
        for by_node, name in zip(by_density, ("mean_by_log_scale", "second_by_log_scale"))
    )
    variances = seconds - 2.0 * fields["mean"][:, None] * means
    weight, by_mean, by_variance = generator.standard_normal((3, 12))
    patch_engine(monkeypatch, "_block_side", lambda: span)
    monkeypatch.setattr(prior_curvature, "HOST_PIECE_BYTES", 1)

    def pieces(together: int):
        """A card's pieces have several parts, as many as there is room for."""
        for position, of_class in enumerate(prior.class_rows):
            for start in range(0, of_class.size, parts * together):
                rows = of_class[start : start + parts * together]
                yield position, rows, values[rows], by_density[0][rows], by_density[1][rows]

    parts, answers = 1, []
    moves = prior_curvature._DensityMoves(pieces, prior, directions)
    for parts in (1, 2, 5):
        answers.append(moves.sums(weight, by_mean, by_variance))
    for again in answers[1:]:
        assert all(np.array_equal(one, other) for one, other in zip(answers[0], again, strict=True))
    square, pull = answers[0]
    np.testing.assert_allclose(square, means.T @ (weight[:, None] * means), atol=1e-12)
    np.testing.assert_allclose(pull, by_mean @ means + by_variance @ variances, atol=1e-12)
    columns = moves.columns(combinations, weight, 1)
    columns[:, 2] = 7.0
    np.testing.assert_allclose(columns[:, :2], weight[:, None] * (means @ combinations), atol=1e-13)
    np.testing.assert_array_equal(columns[:, 2], 7.0)


def test_checked_hyper_steps_compose_and_release_their_correction_without_cyclic_gc(monkeypatch):
    """Resolving V and tightening the weights keep each other's progress, but replacing a step leaves no recursive
    factory cycle holding its anchor, correction and derivative arrays until cyclic GC happens to run."""
    import gc
    from types import SimpleNamespace

    prior, cavity = _problem(variant_count=20, seed=91, node_count=9)
    correction = CurvatureCorrection()
    anchored = prior_curvature._anchored(prior, correction, np.zeros(prior.coefficient_map.shape[0]), cavity, _WORKING_BYTES)
    reference = weakref.ref(correction)
    check = prior_search._Stationarity(
        gradient=np.zeros(1), error=np.zeros(1), curvature=np.eye(1), steps=np.ones(1), folds=np.zeros(1), gain=1.0, better=None,
    )
    evidence = SimpleNamespace(coefficients=np.zeros(prior.coefficient_size), value=2.0, error=1.0)
    refined = SimpleNamespace(coefficients=evidence.coefficients, value=3.0, error=0.25)
    patch_engine(monkeypatch, "_stationarity", lambda *args: replace(check, gain=0.5))
    patch_engine(monkeypatch, "_evidence", lambda *args: refined)
    patch_engine(monkeypatch, "_corrected", lambda *args: refined)
    enabled = gc.isenabled()
    gc.disable()
    try:
        step = prior_search._checked_hyper_step(
            check, evidence, anchored, np.zeros(1), np.ones(1, dtype=bool), cavity, correction, _WORKING_BYTES,
            _EVIDENCE_TOLERANCE, np.eye(prior.coefficient_size), np.zeros(1), frozenset({0}),
        )
        del anchored, correction
        resolved = step.resolve(0.25, reference())
        tightened = resolved.tighten(0.5)
        assert tightened.evidence == 3.0 and tightened.evidence_error == 0.25 and tightened.stationarity_gain == 0.5
        again = tightened.resolve(0.25, reference())
        assert again.stationarity_gain == 0.5
        del step, resolved, tightened, again
        assert reference() is None
    finally:
        if enabled:
            gc.enable()


def test_the_weights_search_ends_where_v_has_two_values_at_one_place(monkeypatch):
    """V reads 1 where a move arrives and 0 when the place is read again, so every move between two places is a certain rise
    over the last reading. The search ends all the same, with the weights' gain as it was measured."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start = initial_hyperparameters(prior)
    count, size = len(prior.smoothing_blocks), start.coefficients.size
    here, checks = np.zeros(count), []

    def reading(value):
        return prior_evidence._Evidence(
            value=value, laplace_value=value, error=0.01, gradient=np.zeros(count), coefficients=start.coefficients, responses=np.zeros((size, count)),
            penalized_value=value, newton_decrement=0.0, magnitude=1.0, precision=np.eye(size), inner_decrement=0.0,
            effective_degrees=np.ones(count), penalty_sizes=np.ones(count),
        )

    def stationarity(view, weights, *arguments, certifying):
        checks.append(certifying)
        assert len(checks) < 20, "the search goes round"
        towards = 0.5 if np.array_equal(weights, here) else -0.5
        return prior_search._Stationarity(
            gradient=np.full(count, towards), error=np.zeros(count), curvature=np.eye(count), steps=np.ones(count), folds=np.zeros(count),
            gain=1.0, better=None,
        )

    patch_engine(monkeypatch, "_smoothing_bounds", lambda *arguments: [(-2.0, 2.0)] * count)
    patch_engine(monkeypatch, "_maximize_evidence", lambda *arguments: (here.copy(), start.coefficients, reading(0.0), frozenset()))
    patch_engine(monkeypatch, "_stationarity", stationarity)
    patch_engine(monkeypatch, "_certified_evidence", lambda *arguments: reading(1.0))
    patch_engine(monkeypatch, "_evidence", lambda *arguments: None)
    patch_engine(monkeypatch, "_corrected", lambda *arguments: reading(0.0))
    step = hyper_step(prior, start, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert checks == [False, False, True] and step.stationarity_gain == 1.0
    np.testing.assert_array_equal(step.hyperparameters.log_smoothing, here + 0.5)


def _stub_point(prior, cavity, **changes):
    """A fixed point for a stubbed engine: its cavity, and a posterior and mean nothing reads."""
    count = prior.variant_count
    point = FixedPoint(
        cavity=cavity, curvature=independent_curvature, mean=np.zeros(count), precision_norm=lambda direction: np.inf, effective_effects=0.0,
    )
    return replace(point, **changes)


def _stub_state(size, **changes):
    state = prior_search._State(
        value=0.0, rest=0.0, gradient=np.zeros(size), fixed_curvature=np.eye(size), correction=INDEPENDENT_EFFECTS, error=0.0, decrement=0.0,
    )
    return replace(state, **changes)


def _stub_step(hyperparameters, evidence, **changes):
    step = prior_search.HyperStep(
        hyperparameters=hyperparameters, evidence=evidence, smoothing_gradient=0.0, stationarity_steps=np.zeros(0), stationarity_errors=np.zeros(0),
        stationarity_gain=0.0,
    )
    return replace(step, **changes)


def _stub_newton(view, weights, coefficients, gradient, decrement, **changes):
    size = gradient.shape[0]
    newton = prior_search._NewtonB(
        view=view, allowed=np.eye(size), log_smoothing=weights, origin=coefficients, gradient=gradient, total=np.eye(size),
        eigenvectors=np.eye(size), eigenvalues=np.ones(size), definite=True, decrement=decrement,
    )
    return replace(newton, **changes)


def _stub_engine(monkeypatch, *, outer_state, hyper_step, newton, gradient=None):
    """The outer loop (``fit_hyperparameters``) on these in place of the engine's own evaluations, whose effects are independent."""
    patch_engine(monkeypatch, "curvature_correction", lambda *arguments: INDEPENDENT_EFFECTS)
    patch_engine(monkeypatch, "_outer_state", outer_state)
    patch_engine(monkeypatch, "hyper_step", hyper_step)
    patch_engine(monkeypatch, "_newton_b", newton)
    if gradient is not None:
        patch_engine(monkeypatch, "_penalized_gradient", gradient)


@pytest.mark.parametrize("fault", ["zero radius", "nan radius", "quadratic", "weights quadratic", "gradient", "spectrum", "proposal", "trial gradient", "boundary", "resolution"])
def test_an_inner_fault_ends_at_the_held_point_with_a_refusal(monkeypatch, fault):
    """A numeric fault returns an uncertified model with its reason. The oracle's last point is returned, including the
    density boundary where every derivative vanishes."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start = initial_hyperparameters(prior)
    size = start.coefficients.size
    solved = []
    restored = []

    def fixed_points(hyperparameters):
        solved.append(hyperparameters[0].coefficients.copy())
        assert len(solved) <= prior_search.EB_STALL_TRIALS + 2
        return [_stub_point(prior, cavity, restore=lambda: restored.append(True))]

    def no_hyper_step(*arguments, **keywords):
        if fault == "weights quadratic":
            raise np.linalg.LinAlgError("the test's weights quadratic failed")
        raise FloatingPointError("no certified maximum in the test")

    def newton(view, weights, coefficients, *arguments):
        if fault == "quadratic":
            raise np.linalg.LinAlgError("the test's quadratic failed")
        return _stub_newton(
            view, weights, coefficients, np.full(size, np.nan if fault == "gradient" else 1.0), 1.0,
            eigenvalues=np.full(size, np.nan if fault == "spectrum" else 1.0),
        )

    trial_gradient = np.full(size, {"trial gradient": np.nan, "boundary": 0.0}.get(fault, 1.0))
    _stub_engine(monkeypatch, outer_state=lambda *arguments: None, hyper_step=no_hyper_step, newton=newton, gradient=lambda *arguments: trial_gradient.copy())
    if fault in ("zero radius", "nan radius"):
        patch_engine(monkeypatch, "_cauchy_radius", lambda newton: 0.0 if fault == "zero radius" else np.nan)
    if fault in ("proposal", "resolution"):
        patch_engine(monkeypatch, "_proposal", lambda *arguments: np.full(size, np.nan if fault == "proposal" else 0.0))
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert not fit.certified and fit.remaining_gain == np.inf and fit.prediction_move == np.inf
    assert fit.iterations == (1 if fault == "boundary" else 0)
    reason = {
        "weights quadratic": "the test's weights quadratic failed",
        "zero radius": "trust radius 0", "nan radius": "trust radius nan", "quadratic": "the test's quadratic failed",
        "gradient": "quadratic model of the evidence at x is not finite", "spectrum": "quadratic model of the evidence at x is not finite",
        "proposal": "inner step at radius", "trial gradient": "inner trial's gradient is not finite",
        "boundary": "density collapsed to the family's boundary", "resolution": "no certified progress at the fixed point",
    }[fault]
    assert reason in fit.refusal
    evaluated = fault in ("trial gradient", "boundary", "resolution")
    assert len(solved) == (2 if fault == "boundary" else 3 if evaluated else 1)
    assert bool(restored) == evaluated
    if fault != "boundary":
        np.testing.assert_array_equal(fit.hyperparameters.coefficients, start.coefficients)
    np.testing.assert_array_equal(solved[-1], fit.hyperparameters.coefficients)


@pytest.mark.parametrize("start_kind", ["unplanned", "planned", "trial value", "trial error"])
def test_a_walk_that_never_held_a_certified_state_ascends_until_its_budget(monkeypatch, start_kind):
    """Until a model has held a certified state, its walk outside every basin is the search for a first one, bounded by
    the no-progress budget alone: it ascends whether or not its entering trials were planned with values, and a state
    whose value is not finite or whose error is infinite is no basin. Its fixed point moves at every step (else the walk
    ends as unmoved), so it ends at its budget, at the oracle's last point."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start = initial_hyperparameters(prior)
    size = start.coefficients.size
    solved, plans, state_calls = [], [], []

    def fixed_points(hyperparameters):
        solved.append(hyperparameters[0].coefficients.copy())
        assert len(solved) <= prior_search.EB_STALL_TRIALS + 2
        return [_stub_point(prior, cavity)]

    def outer_state(*arguments):
        state_calls.append(True)
        if len(state_calls) > 1 and start_kind in ("trial value", "trial error"):
            return _stub_state(
                size, value=np.nan if start_kind == "trial value" else 0.0, gradient=np.ones(size),
                error=np.inf if start_kind == "trial error" else 0.0, decrement=1.0,
            )
        return None

    def step(view, hyperparameters, *arguments, **keywords):
        plans.append(True)
        if start_kind == "unplanned" or len(plans) == 1:
            raise FloatingPointError("no evaluated hyper step yet")
        return _stub_step(hyperparameters, 0.0)

    patch_engine(monkeypatch, "EB_STALL_TRIALS", 3)
    _stub_engine(
        monkeypatch, outer_state=outer_state, hyper_step=step, gradient=lambda *arguments: np.ones(size),
        newton=lambda view, weights, coefficients, *arguments: _stub_newton(view, weights, coefficients, np.ones(size), 1.0),
    )
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert not fit.certified and fit.remaining_gain == np.inf and fit.prediction_move == np.inf
    assert "no certified rise of V in 3 trials" in fit.refusal
    assert "outside every basin" not in fit.refusal
    # Every inner trial was an ascent and was taken: the walk left the start.
    assert fit.iterations >= 1
    assert not np.array_equal(fit.hyperparameters.coefficients, start.coefficients)
    np.testing.assert_array_equal(solved[-1], fit.hyperparameters.coefficients)


@pytest.mark.parametrize("fall", [3.0, 0.6 * _EVIDENCE_TOLERANCE], ids=["one long fall", "many small falls"])
def test_a_walk_of_inner_steps_does_not_end_below_its_start(monkeypatch, fall):
    """E - P is sin(2 pi x) - fall x along the first coefficient and every Newton step from a whole x is one period: E
    rises at both ends of the step, so the trapezoid rule of the two gradients calls it an ascent, and falls by ``fall``
    between them. The oracle gives E's value, which says so: at once where the fall is above the tolerance, and at the
    second step where only the walk's sum is. The walk shortens its step then and finds the maximum of the period."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start = initial_hyperparameters(prior)
    size = start.coefficients.size
    first = np.eye(size)[0]

    def place(coefficients) -> float:
        return float(coefficients[0] - start.coefficients[0])

    def evidence(x: float) -> float:
        return float(np.sin(2.0 * np.pi * x) - fall * x)

    def gradient(coefficients) -> np.ndarray:
        return (2.0 * np.pi * np.cos(2.0 * np.pi * place(coefficients)) - fall) * first

    def fixed_points(hyperparameters):
        coefficients = hyperparameters[0].coefficients
        return [_stub_point(prior, cavity, evidence_offset=evidence(place(coefficients)) - _data_value(prior, coefficients, cavity, _WORKING_BYTES))]

    def no_hyper_step(*arguments, **keywords):
        raise FloatingPointError("no certified maximum in the test")

    def newton(view, weights, coefficients, *arguments):
        slope, curvature = gradient(coefficients), 2.0 * np.pi - fall
        return _stub_newton(
            view, weights, coefficients, slope, 0.5 * float(slope @ slope) / curvature, total=curvature * np.eye(size), eigenvalues=np.full(size, curvature),
        )

    _stub_engine(
        monkeypatch, outer_state=lambda *arguments: None, hyper_step=no_hyper_step, newton=newton,
        gradient=lambda view, weights, coefficients, *arguments: gradient(coefficients),
    )
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert fit.iterations >= 1
    assert evidence(place(fit.hyperparameters.coefficients)) > evidence(0.0)


def test_no_accepted_inner_step_lowers_the_evidence_of_one_effect_among_150_variants(monkeypatch):
    """One effect of five standard errors among 150 independent variants, from a start a tenth as wide as the estimates.
    Judged by the two ends' gradients alone, x took a step of length 165 that lost 4.06 nats, more than the start is
    below the maximum, and the fit had to climb back."""
    count = 150
    rng = np.random.default_rng([count, 1, 50, 6])
    precision = rng.uniform(100.0, 800.0, count)
    effect = np.zeros(count)
    effect[0] = 5.0 * rng.choice([-1.0, 1.0], 1)[0] / np.sqrt(precision[0])
    cavity = Cavity(precision=precision, shift=precision * effect + np.sqrt(precision) * rng.standard_normal(count))
    offset = np.zeros(count)
    nodes, floor, top = derived_lattice(cavity.precision, cavity.shift, offset, _LATTICE_TOLERANCE)
    prior = scale_mixture_prior(
        class_index=np.zeros(count, dtype=np.int64), log_variance_offset=offset, annotation_design=np.zeros((count, 0)), annotation_groups=(),
        nodes=nodes, floor=floor, top=top,
    )
    start = initial_hyperparameters(prior, 0.1 * float(np.mean(np.square(cavity.shift / cavity.precision))))
    ends, rises = [], []

    def fixed_points(hyperparameters):
        return [replace(normal_means_point(prior, cavity, hyperparameters[0], _WORKING_BYTES), evidence_offset=0.0)]

    def evidence(hyperparameters) -> float:
        finite = np.where(np.isfinite(hyperparameters.log_smoothing), hyperparameters.log_smoothing, -np.inf)
        value = _data_value(prior, hyperparameters.coefficients, cavity, _WORKING_BYTES)
        return value - _penalty_value(prior, finite, hyperparameters.coefficients)[0]

    def trial(newton, step, plain=prior_search._trial):
        ends[:] = plain(newton, np.zeros_like(step)), plain(newton, step)
        return ends[1]

    def log(line):
        if "inner step accepted" in line:
            rises.append(evidence(ends[1]) - evidence(ends[0]))

    patch_engine(monkeypatch, "_trial", trial)
    patch_engine(monkeypatch, "log", log)
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert fit.certified, fit.refusal
    assert rises and min(rises) >= -_EVIDENCE_TOLERANCE, rises


@pytest.mark.parametrize("later", [0.3, -0.3], ids=["won and lost again", "refused"])
def test_a_search_whose_polished_places_get_no_higher_ends(monkeypatch, later):
    """Every plan promises .3, and V is 0 wherever x is polished. "Won and lost again": each joint step brings the .3, and the
    polish from there loses it. "Refused": only the first joint step brings them, for good; every later one loses .3 and is
    refused, and then a step of x is accepted that changes nothing (100,000 simulated people: six such turns, until the
    run's time was up). An accepted step gives the search all its trials back, so it went round without end."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start = MixtureHyperparameters(coefficients=initial_hyperparameters(prior).coefficients, log_smoothing=np.zeros(len(prior.smoothing_blocks)))
    size, targets, solved = start.coefficients.size, [], []

    def aimed(coefficients):
        return next((index for index, target in enumerate(targets) if np.array_equal(coefficients, target)), None)

    def value(coefficients):
        index = aimed(coefficients)
        if later > 0.0:
            return 0.0 if index is None else later
        return 0.0 if index == 0 or (index is None and targets) else -0.3

    def fixed_points(hyperparameters):
        (asked,) = hyperparameters
        solved.append(asked.coefficients.copy())
        return [_stub_point(prior, cavity, precision_norm=lambda direction: 0.0, evidence_offset=0.0)]

    def outer_state(_prior, hyperparameters, *arguments):
        return _stub_state(size, value=value(hyperparameters.coefficients), error=0.01, decrement=0.01, offset=0.0)

    def planned(_prior, hyperparameters, *arguments, **options):
        assert len(targets) < 4 * prior_search.EB_STALL_TRIALS, "the search goes round"
        promised = value(hyperparameters.coefficients) + 0.3
        # Against the direction x's objective rises in, so no part of a refused step is worth a trial.
        targets.append(hyperparameters.coefficients - 1.0)
        return _stub_step(replace(hyperparameters, coefficients=targets[-1]), promised)

    def newton(view, weights, coefficients, *arguments):
        # x is at its maximum but after a joint trial, which leaves it one step away.
        decrement = 0.001 if aimed(solved[-1]) is None else 0.02
        return _stub_newton(view, weights, coefficients, np.full(size, np.sqrt(2.0 * decrement / size)), decrement)

    _stub_engine(monkeypatch, outer_state=outer_state, hyper_step=planned, newton=newton, gradient=lambda *arguments: np.full(size, 1e-6))
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert not fit.certified and "no certain rise of V over 8 polished places" in fit.refusal
    assert value(fit.hyperparameters.coefficients) == 0.0
    np.testing.assert_array_equal(solved[-1], fit.hyperparameters.coefficients)


@pytest.mark.parametrize(("fall", "certifies"), [(0.5, False), (0.5 * _EVIDENCE_TOLERANCE, True)])
def test_a_plan_that_ends_below_its_own_place_certifies_nothing(monkeypatch, fall, certifies):
    """The weights' search starts at the place and ends ``fall`` below it, and V falls as far on the way. A certain fall shows
    that the search missed the maximum of V's model, not that nothing is left to gain; added to the certificate as a
    prediction, it made up for any error and the lower end was returned as certified."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start = MixtureHyperparameters(coefficients=initial_hyperparameters(prior).coefficients, log_smoothing=np.zeros(len(prior.smoothing_blocks)))
    end = replace(start, coefficients=start.coefficients - 1.0)
    size = start.coefficients.size

    def fixed_points(hyperparameters):
        return [_stub_point(prior, cavity, precision_norm=lambda direction: 0.0, evidence_offset=0.0)]

    def outer_state(_prior, hyperparameters, *arguments):
        return _stub_state(size, value=0.0 if np.array_equal(hyperparameters.coefficients, start.coefficients) else -fall, error=1e-4, offset=0.0)

    _stub_engine(
        monkeypatch, outer_state=outer_state, hyper_step=lambda *arguments, **options: _stub_step(end, -fall), gradient=lambda *arguments: np.full(size, 1e-6),
        newton=lambda view, weights, coefficients, *arguments: _stub_newton(view, weights, coefficients, np.zeros(size), 0.0),
    )
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert fit.certified == certifies
    if not certifies:
        assert fit.remaining_gain == np.inf
        np.testing.assert_array_equal(fit.hyperparameters.coefficients, start.coefficients)


@pytest.mark.parametrize("step", [np.nan, np.inf])
def test_a_nonfinite_correction_step_has_unmeasured_slopes_without_line_integrals(monkeypatch, step):
    from types import SimpleNamespace

    evidence = SimpleNamespace(
        effective_degrees=np.ones(1), penalty_sizes=np.ones(1), magnitude=1.0, coefficients=np.zeros(1), responses=np.zeros((1, 1)),
    )
    view = SimpleNamespace(coefficient_size=1, null_basis=np.zeros((1, 0)))

    def no_integral(*arguments):
        pytest.fail("a non-finite difference step must not integrate a line")

    patch_engine(monkeypatch, "_line_log_integrals", no_integral)
    slopes, errors = prior_evidence._correction_slopes(
        view, np.zeros(1), evidence, np.ones(1, dtype=bool), None, _WORKING_BYTES, np.array([step]),
    )
    np.testing.assert_array_equal(slopes, np.zeros(1))
    np.testing.assert_array_equal(errors, np.full(1, np.inf))


def test_a_slope_with_a_fold_within_its_step_is_unmeasured_at_once(monkeypatch):
    """The first weight's basin ends 1e-7 above the state. Its slope was taken over ever shorter steps, each a pass over every line, until one
    fell short of the fold, and stated from there: on 10,560 records that took 678 s and left an error of 8e7."""
    prior, cavity = annotated_problem(101)
    weights, evidence, interior = _ascended(prior, cavity)
    assert np.count_nonzero(interior) > 1
    first, standardized, reached = int(np.flatnonzero(interior)[0]), prior_evidence._standardized, set()

    def folded(view, at, *arguments):
        length = float(at[first] - weights[first])
        reached.add(abs(length))
        return None if length > 1e-7 else standardized(view, at, *arguments)

    patch_engine(monkeypatch, "_standardized", folded)
    slopes, errors = prior_evidence._correction_slopes(prior, weights, evidence, interior, cavity, _WORKING_BYTES, prior_evidence._coarse_targets(evidence, interior, _EVIDENCE_TOLERANCE))
    assert slopes[first] == 0.0 and errors[first] == np.inf
    assert np.all(np.isfinite(errors[np.flatnonzero(interior)[1:]]))
    # The state itself, and one step to either side.
    assert len(reached) == 2, sorted(reached)


def test_the_weights_slopes_are_taken_where_x_only_approaches_its_maximum(monkeypatch):
    # Along a ray on which the objective only approaches its supremum, no request for x to double precision ends. The
    # base falls back to the decrement it has; its sides asked for more, failed at every step, and the check raised
    # that no basin was there. A request for V finer than the tolerance is refused here, as it is on such a ray: the
    # base's decrement, taken for an accuracy of V, is one.
    prior, cavity = annotated_problem(101)
    weights, ascended, interior = _ascended(prior, cavity)
    evidence = _corrected(
        prior, weights, _evidence(prior, weights, initial_hyperparameters(prior).coefficients, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE),
        cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE,
    )
    assert evidence is not None and evidence.inner_decrement > 0.0 and abs(evidence.value - ascended.value) <= evidence.error + ascended.error
    check = lambda: prior_search._stationarity(prior, weights, evidence, interior, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    resolved = check()
    solve = prior_evidence._evidence
    patch_engine(monkeypatch, "_evidence", lambda *arguments: None if arguments[6] < _EVIDENCE_TOLERANCE else solve(*arguments))
    approached = check()
    assert approached.better is None and np.all(approached.steps[interior] > 0.0) and not np.any(approached.folds)
    # A central difference of slopes known to E over a step h = (3 E / s)^(1/3) errs by at most 3 E / (2 h), its truncation a third of it.
    allowed = 1.5 * np.max((approached.error + resolved.error)[interior] / np.minimum(approached.steps, resolved.steps)[interior])
    inside = np.ix_(interior, interior)
    assert np.max(np.abs(approached.curvature[inside] - resolved.curvature[inside])) <= 2.0 * allowed


@pytest.mark.parametrize("step", [np.nan, np.inf])
def test_a_nonfinite_stationarity_step_ends_before_a_side_is_evaluated(monkeypatch, step):
    from types import SimpleNamespace

    evidence = SimpleNamespace(
        effective_degrees=np.ones(1), penalty_sizes=np.ones(1), magnitude=1.0, inner_decrement=step,
        coefficients=np.zeros(1), responses=np.zeros((1, 1)), gradient=np.zeros(1), value=0.0, error=0.0,
    )
    calls = []

    def at_base(view, weights, *arguments):
        calls.append(weights.copy())
        assert len(calls) == 1, "a non-finite stationarity step must not evaluate either side"
        return evidence

    patch_engine(monkeypatch, "_evidence", at_base)
    patch_engine(monkeypatch, "_corrected", lambda view, weights, value, *arguments: value)
    patch_engine(monkeypatch, "_full_gradient", lambda *arguments: (np.zeros(1), prior_search._laplace_gradient_error(evidence)))
    with pytest.raises(FloatingPointError, match="stationarity step is not finite"):
        prior_search._stationarity(None, np.zeros(1), evidence, np.ones(1, dtype=bool), None, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert len(calls) == 1


def test_an_ascent_above_the_datas_ceiling_ends_at_its_first_point_there(monkeypatch):
    # The local model's quadratic has no upper bound where its curvature is indefinite, and log Z has one: a point whose
    # objective is above it is refused, and so is every later one, so the ascent takes none beyond the first.
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start, mapping = initial_hyperparameters(prior), prior.coefficient_map
    outward = CurvatureCorrection(coefficient_map=mapping, matrix=-10.0 * mapping.T @ mapping)
    anchored = prior_curvature._anchored(prior, outward, np.zeros(mapping.shape[0]), cavity, _WORKING_BYTES)
    ceiling, penalized, above = prior_evidence._data_ceiling(cavity) + _EVIDENCE_TOLERANCE, prior_evidence._penalized, []

    def recorded(*arguments):
        result = penalized(*arguments)
        if result[0] > ceiling:
            above.append(arguments[-1])
        return result

    patch_engine(monkeypatch, "_penalized", recorded)
    weights = np.zeros(len(prior.smoothing_blocks))
    assert prior_evidence._evidence_once(anchored, weights, start.coefficients, cavity, outward, _WORKING_BYTES, _EVIDENCE_TOLERANCE) is None
    assert above and all(np.array_equal(point, above[0]) for point in above)


@pytest.mark.parametrize("search", ["coefficients", "weights"])
def test_a_nan_trust_radius_ends_the_local_ascent(monkeypatch, search):
    from types import SimpleNamespace

    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start = initial_hyperparameters(prior)

    def no_step(*arguments, **keywords):
        pytest.fail("a NaN radius must end the local ascent before a trust step")

    patch_engine(monkeypatch, "_trust_region_step", no_step)
    if search == "coefficients":
        objective = SimpleNamespace(rounding=0.0)
        size = start.coefficients.size
        patch_engine(monkeypatch, "_objective_ceiling", lambda *arguments: np.inf)
        patch_engine(monkeypatch, "_data_objective", lambda *arguments: objective)
        patch_engine(monkeypatch, "_penalized", lambda *arguments: (0.0, np.ones(size), -np.eye(size), None))
        monkeypatch.setattr(np.linalg, "norm", lambda *arguments, **keywords: np.nan)
        coefficients, returned = prior_evidence._maximize_coefficients(prior, start.log_smoothing, start.coefficients, cavity, _WORKING_BYTES, 0.0)
        np.testing.assert_array_equal(coefficients, start.coefficients)
        assert returned is objective
    else:
        evidence = SimpleNamespace(gradient=np.full(1, np.nan), magnitude=1.0)
        weights, returned = prior_evidence._ascend_evidence(
            prior, np.zeros(1), evidence, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES,
            np.full(1, -np.inf), np.full(1, np.inf), _EVIDENCE_TOLERANCE,
        )
        np.testing.assert_array_equal(weights, np.zeros(1))
        assert returned is evidence


@pytest.mark.parametrize("ending", ["unmoved", "quadratic", "budget"])
def test_a_polish_that_cannot_reenter_a_basin_returns_the_state_it_left(monkeypatch, ending):
    """A polish may leave a basin where its decrement is a sliver of the error, but a walk that ends uncertified out
    there returns the state it left: an unmoved fixed point outside every basin, a numeric fault or the no-progress
    budget each restore the oracle there before returning."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start = initial_hyperparameters(prior)
    size = start.coefficients.size
    solved = []
    state_calls, newton_calls = [], []
    state = _stub_state(size, gradient=np.ones(size), error=4.0, decrement=1.0)

    def fixed_points(hyperparameters):
        solved.append(hyperparameters[0].coefficients.copy())
        assert len(solved) <= prior_search.EB_STALL_TRIALS + 2
        return [_stub_point(prior, cavity, precision_norm=lambda direction: 0.0 if ending == "unmoved" else np.inf)]

    def outer_state(*arguments):
        state_calls.append(True)
        return state if len(state_calls) == 1 else None

    def newton(view, weights, coefficients, *arguments):
        newton_calls.append(True)
        if ending == "quadratic" and len(newton_calls) > 1:
            raise np.linalg.LinAlgError("the departed quadratic failed")
        return _stub_newton(view, weights, coefficients, np.ones(size), 1.0)

    _stub_engine(
        monkeypatch, outer_state=outer_state, hyper_step=lambda *arguments, **keywords: _stub_step(start, 0.0), newton=newton,
        gradient=lambda *arguments: np.ones(size),
    )
    if ending == "budget":
        patch_engine(monkeypatch, "EB_STALL_TRIALS", 1)
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert not fit.certified and fit.iterations == 1 and fit.remaining_gain == np.inf
    assert len(solved) == (4 if ending == "unmoved" else 3)
    assert {"unmoved": "fixed point unmoved outside every basin", "quadratic": "the departed quadratic failed", "budget": "no certified rise"}[ending] in fit.refusal
    np.testing.assert_array_equal(fit.hyperparameters.coefficients, start.coefficients)
    np.testing.assert_array_equal(solved[-1], start.coefficients)


def test_an_indefinite_step_with_no_certified_value_at_either_end_is_refused_and_shortened(monkeypatch):
    """Without a certified value a polish must not take steps on the mode objective's own ratio: its radius would grow
    until a trial's dual solve no longer fits. Here a polished state's plan frees block 0, V has no
    certified value anywhere with it free, and B + S is indefinite there: every step of the release's polish is
    refused, its radius shrinks at every refusal, and the fit ends at the state the release left."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    initial = initial_hyperparameters(prior)
    blocks = len(prior.smoothing_blocks)
    start = replace(initial, log_smoothing=np.where(np.arange(blocks) == 0, np.inf, np.full(blocks, 2.0)))
    size = start.coefficients.size
    solved, lines = [], []
    state = _stub_state(size, gradient=np.ones(size), error=1e-6, polished=True)

    def free(log_smoothing) -> bool:
        return bool(np.isfinite(log_smoothing[0]))

    def fixed_points(hyperparameters):
        solved.append(hyperparameters[0].coefficients.copy())
        assert len(solved) <= prior_search.EB_STALL_TRIALS + 4
        return [_stub_point(prior, cavity)]

    def outer_state(view, hyperparameters, *arguments):
        return None if free(hyperparameters.log_smoothing) else state

    def step(view, hyperparameters, *arguments, held_edges=frozenset(), **keywords):
        # The release of block 0, until it is held (``refused_releases``); then the state itself.
        released = 0 not in held_edges and not free(hyperparameters.log_smoothing)
        weights = np.where(np.arange(blocks) == 0, 2.0, hyperparameters.log_smoothing) if released else hyperparameters.log_smoothing
        return _stub_step(replace(hyperparameters, log_smoothing=weights), 1.0 if released else 0.0)

    def newton(view, weights, coefficients, *arguments):
        if not free(weights):
            return _stub_newton(view, weights, coefficients, np.zeros(size), 0.0)
        # At the freed weights B + S has a negative eigenvalue: the Newton decrement is infinite, the trust step's
        # predicted gain finite and positive, and the mode objective rises along it.
        eigenvalues = np.ones(size)
        eigenvalues[0] = -1.0
        return _stub_newton(view, weights, coefficients, np.ones(size), np.inf, total=np.diag(eigenvalues), eigenvalues=eigenvalues, definite=False)

    _stub_engine(monkeypatch, outer_state=outer_state, hyper_step=step, newton=newton, gradient=lambda *arguments: np.ones(size))
    patch_engine(monkeypatch, "log", lines.append)
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert any("(a release of blocks [0])" in line for line in lines), "\n".join(lines)
    accepted = [line for line in lines if "inner step accepted" in line]
    refused = [line for line in lines if "inner step refused" in line]
    assert not accepted, "\n".join(accepted)
    assert len(refused) >= 2 and all("decrement inf," in line and line.endswith("no certified value") for line in refused), "\n".join(refused)
    radii = [float(line.split("(radius ")[1].split(")")[0]) for line in refused]
    assert all(later < earlier for earlier, later in zip(radii, radii[1:])), radii
    # The release is undone: the fit stands at the state it left, block 0 at its edge.
    np.testing.assert_array_equal(fit.hyperparameters.coefficients, start.coefficients)
    np.testing.assert_array_equal(fit.hyperparameters.log_smoothing, start.log_smoothing)
    np.testing.assert_array_equal(solved[-1], start.coefficients)


@pytest.mark.parametrize("edge", [False, True], ids=["release", "edge"])
@pytest.mark.parametrize("promised, left", [(3.0, 3.0), (-0.9, 0.0)], ids=["gain", "loss"])
def test_a_refused_move_of_a_weight_that_nothing_judged_leaves_its_promise_open(monkeypatch, edge, promised, left):
    """The plan frees one penalty weight, or moves it to its edge, and nothing else has a gain. The move has no fixed
    point, so its promised gain was never measured: the fit ends where it stood, but uncertified, with that gain left. A
    promised loss takes nothing off."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    first = 0.0 if edge else np.inf
    start = replace(initial_hyperparameters(prior), log_smoothing=np.full(len(prior.smoothing_blocks), first))
    size, moved = start.coefficients.size, []

    def fixed_points(hyperparameters):
        moved.append(hyperparameters[0].log_smoothing[0] != first)
        return [None if moved[-1] else _stub_point(prior, cavity, precision_norm=lambda direction: 0.0)]

    def step(_prior, hyperparameters, *arguments, held_edges, held_finite, **keywords):
        moves = 0 not in (held_finite if edge else held_edges)
        weights = np.where((np.arange(start.log_smoothing.size) == 0) & moves, np.inf if edge else 0.0, first)
        return _stub_step(replace(hyperparameters, log_smoothing=weights), promised if moves else 0.0, tried=frozenset(range(len(names))) - held_edges)

    _stub_engine(
        monkeypatch, outer_state=lambda *arguments: _stub_state(size, polished=True), hyper_step=step,
        newton=lambda view, weights, coefficients, *arguments: _stub_newton(view, weights, coefficients, np.zeros(size), 0.0),
    )
    course, names = prior_search.Course(), [block.name for block in prior.smoothing_blocks]
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE, [course])
    assert course.tried == set(names) and course.refused == (set() if edge else {names[0]})
    assert sum(moved) == 1 and fit.hyperparameters.log_smoothing[0] == first
    np.testing.assert_array_equal(fit.hyperparameters.coefficients, start.coefficients)
    assert fit.remaining_gain == left and fit.certified == (left == 0.0)


def test_a_plan_after_a_refused_release_is_a_new_one(monkeypatch):
    """The first plan frees a penalty weight, which loses a nat at its own fixed point and is put back. The next plan, from
    the same state with that weight held, promises a nat by a move of x: it is tried, and the fit certifies where it leads."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start = initial_hyperparameters(prior)
    size, target, holds = start.coefficients.size, start.coefficients + 1.0, []

    def value(hyperparameters):
        return -1.0 if np.isfinite(hyperparameters.log_smoothing[0]) else float(np.array_equal(hyperparameters.coefficients, target))

    def fixed_points(hyperparameters):
        return [FixedPoint(
            cavity=cavity, curvature=independent_curvature, mean=np.zeros(prior.variant_count),
            precision_norm=lambda direction: 0.0, effective_effects=0.0, evidence_offset=0.0,
        )]

    def step(_prior, hyperparameters, *arguments, held_edges, **keywords):
        holds.append(0 in held_edges)
        freed = (np.arange(start.log_smoothing.size) == 0) & (not holds[-1])
        return prior_search.HyperStep(
            hyperparameters=MixtureHyperparameters(coefficients=target if holds[-1] else hyperparameters.coefficients, log_smoothing=np.where(freed, 0.0, np.inf)),
            evidence=1.0, evidence_error=0.0, smoothing_gradient=0.0, stationarity_steps=np.zeros(0), stationarity_errors=np.zeros(0), stationarity_gain=0.0,
        )

    patch_engine(monkeypatch, "curvature_correction", lambda *arguments: INDEPENDENT_EFFECTS)
    patch_engine(monkeypatch, "_outer_state", lambda _prior, hyperparameters, *arguments: prior_search._State(
        value=value(hyperparameters), rest=0.0, gradient=np.zeros(size), fixed_curvature=np.eye(size), correction=INDEPENDENT_EFFECTS, error=0.0, decrement=0.0,
        polished=True, offset=0.0,
    ))
    patch_engine(monkeypatch, "hyper_step", step)
    patch_engine(monkeypatch, "_newton_b", lambda view, weights, coefficients, *arguments: prior_search._NewtonB(
        view=view, allowed=np.eye(size), log_smoothing=weights, origin=coefficients, gradient=np.zeros(size), total=np.eye(size),
        eigenvectors=np.eye(size), eigenvalues=np.ones(size), definite=True, decrement=0.0,
    ))
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert fit.certified and holds == [False, True, True]
    np.testing.assert_array_equal(fit.hyperparameters.coefficients, target)
    np.testing.assert_array_equal(fit.hyperparameters.log_smoothing, start.log_smoothing)


@pytest.mark.parametrize("ends", (15.0, 1000.0))
def test_a_plan_is_solved_only_where_the_evidence_is_expected_to_rise(monkeypatch, ends):
    """The first plan frees a weight and places x 100 away, where V promises 50 nats. The evidence is expected to rise only up to ``ends``. Where that is nearer,
    the plan's place is never solved: x moves an eighth of the way. Else it is solved as planned. V says that this loses a nat, and the weight is closed again."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start = initial_hyperparameters(prior)
    size, far, seen = start.coefficients.size, start.coefficients + 100.0, []

    def moved(hyperparameters):
        return float(np.mean(hyperparameters.coefficients - start.coefficients))

    def fixed_points(models):
        seen.extend((bool(np.isfinite(model.log_smoothing[0])), moved(model)) for model in models)
        return [
            _stub_point(prior, cavity, precision_norm=lambda direction: 0.0, evidence_offset=0.0, rise=lambda other, here=moved(model): ends - moved(other) if moved(other) != here else 0.0)
            for model in models
        ]

    def step(_prior, hyperparameters, *arguments, held_edges, **keywords):
        if 0 in held_edges:
            return _stub_step(hyperparameters, 0.0)
        return _stub_step(MixtureHyperparameters(coefficients=far, log_smoothing=np.where(np.arange(start.log_smoothing.size) == 0, 0.0, np.inf)), 50.0)

    _stub_engine(
        monkeypatch, hyper_step=step, newton=lambda view, weights, coefficients, *arguments: _stub_newton(view, weights, coefficients, np.zeros(size), 0.0),
        outer_state=lambda _prior, hyperparameters, *arguments: _stub_state(size, value=-1.0 if np.isfinite(hyperparameters.log_smoothing[0]) else 0.0, polished=True, offset=0.0),
    )
    patch_engine(monkeypatch, "_penalty_value", lambda _prior, _weights, coefficients: (0.0, np.zeros(size)))
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert fit.certified, fit.refusal
    freed = [far_out for free, far_out in seen if free]
    np.testing.assert_allclose(freed, 12.5 if ends < 100.0 else 100.0)
    np.testing.assert_allclose(fit.hyperparameters.coefficients, start.coefficients, atol=1e-9)
    np.testing.assert_array_equal(fit.hyperparameters.log_smoothing, start.log_smoothing)


def test_a_place_is_made_exact_enough_for_the_trial_that_leaves_it(monkeypatch):
    """E - P falls from its maximum with half the squared distance of x, and a place's error with the distance itself. x starts so close that it counts as
    polished, but its place is known to ten tolerances only, and new weights promise five. The trial gains them, and could not be told from a
    fall: the search ended there."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    tolerance = _EVIDENCE_TOLERANCE
    start = MixtureHyperparameters(coefficients=initial_hyperparameters(prior).coefficients, log_smoothing=np.zeros(len(prior.smoothing_blocks)))
    size, better = start.coefficients.size, start.log_smoothing + 1.0
    tops = {start.log_smoothing.tobytes(): start.coefficients + np.sqrt(1.8 * tolerance / size), better.tobytes(): start.coefficients + 3.0}

    def left(weights, coefficients):
        return 0.5 * float(np.sum(np.square(tops[weights.tobytes()] - coefficients)))

    def height(weights):
        return 5.0 * tolerance * np.array_equal(weights, better)

    def outer_state(_prior, hyperparameters, *arguments):
        decrement = left(hyperparameters.log_smoothing, hyperparameters.coefficients)
        return _stub_state(
            size, value=height(hyperparameters.log_smoothing) - decrement, error=decrement + 9.1 * np.sqrt(tolerance * decrement / 0.9), decrement=decrement, offset=0.0,
        )

    def planned(_prior, _hyperparameters, *arguments, **options):
        return _stub_step(MixtureHyperparameters(coefficients=tops[better.tobytes()], log_smoothing=better), 5.0 * tolerance)

    def newton(view, weights, coefficients, *arguments):
        return _stub_newton(view, weights, coefficients, tops[weights.tobytes()] - coefficients, left(weights, coefficients))

    def offset(asked):
        """What makes E - P at the point the stubbed state's value: the steps of x are judged by it."""
        weights, coefficients = asked.log_smoothing, asked.coefficients
        own = _data_value(prior, coefficients, cavity, _WORKING_BYTES) - _penalty_value(prior, weights, coefficients)[0]
        return height(weights) - left(weights, coefficients) - own

    def fixed_points(hyperparameters):
        return [_stub_point(prior, cavity, precision_norm=lambda direction: 0.0, evidence_offset=offset(asked)) for asked in hyperparameters]

    first = outer_state(prior, start)
    assert first.decrement <= tolerance and first.error > 9.9 * tolerance
    _stub_engine(
        monkeypatch, outer_state=outer_state, hyper_step=planned, newton=newton,
        gradient=lambda _prior, weights, coefficients, *arguments: tops[weights.tobytes()] - coefficients,
    )
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, tolerance)
    np.testing.assert_array_equal(fit.hyperparameters.log_smoothing, better)
    assert fit.certified, fit.refusal


def test_a_polished_state_is_planned_again_at_its_own_fixed_point(monkeypatch):
    """Each solve of one place gives a cavity whose V is a nat lower and whose offset is a nat higher, so the evidence stands
    still. The first plan only finds x at its maximum; the next has to compare V at the cavity the state was made at."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start = initial_hyperparameters(prior)
    size, solved, planned = start.coefficients.size, [], []

    def fixed_points(hyperparameters):
        solved.append(replace(cavity))
        return [FixedPoint(
            cavity=solved[-1], curvature=independent_curvature, mean=np.zeros(prior.variant_count),
            precision_norm=lambda direction: 0.0, effective_effects=0.0, evidence_offset=float(len(solved)),
        )]

    def value(at):
        return -1.0 - next(place for place, other in enumerate(solved) if other is at)

    def step(_prior, hyperparameters, at, *arguments, **keywords):
        planned.append(value(at))
        return prior_search.HyperStep(
            hyperparameters=hyperparameters, evidence=planned[-1], evidence_error=0.0, smoothing_gradient=0.0, stationarity_steps=np.zeros(0),
            stationarity_errors=np.zeros(0), stationarity_gain=1.0 if len(planned) == 1 else 0.0,
        )

    patch_engine(monkeypatch, "curvature_correction", lambda *arguments: INDEPENDENT_EFFECTS)
    patch_engine(monkeypatch, "_outer_state", lambda _prior, _hyperparameters, point, *arguments: prior_search._State(
        value=value(point.cavity), rest=0.0, gradient=np.zeros(size), fixed_curvature=np.eye(size), correction=INDEPENDENT_EFFECTS, error=0.0, decrement=0.0,
        offset=point.evidence_offset,
    ))
    patch_engine(monkeypatch, "hyper_step", step)
    patch_engine(monkeypatch, "_newton_b", lambda view, weights, coefficients, *arguments: prior_search._NewtonB(
        view=view, allowed=np.eye(size), log_smoothing=weights, origin=coefficients, gradient=np.zeros(size), total=np.eye(size),
        eigenvectors=np.eye(size), eigenvalues=np.ones(size), definite=True, decrement=0.0,
    ))
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert planned[:2] == [-1.0, -1.0] and fit.certified and fit.remaining_gain == 0.0


@pytest.mark.parametrize("fall", (0.0, 10.0))
@pytest.mark.parametrize(("own", "weight"), [(np.inf, 0.0), (0.0, np.inf)], ids=["to a finite weight", "to infinity"])
def test_a_first_step_into_a_worse_basin_is_refused(monkeypatch, fall, own, weight):
    """The start has no certified value and the first plan places x elsewhere, where the value is certified and the evidence stands
    ``fall`` nats below the start's. Such a step was accepted whatever it lost."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start = initial_hyperparameters(prior)
    start = replace(start, log_smoothing=np.full_like(start.log_smoothing, own))
    size = start.coefficients.size
    placed = MixtureHyperparameters(coefficients=start.coefficients + 1e-6, log_smoothing=np.full_like(start.log_smoothing, weight))

    def stands(hyperparameters, place):
        return np.array_equal(hyperparameters.coefficients, place.coefficients)

    def fixed_points(hyperparameters):
        return [FixedPoint(
            cavity=cavity, curvature=independent_curvature, mean=np.zeros(prior.variant_count),
            precision_norm=lambda direction: 0.0, effective_effects=0.0, evidence_offset=-fall if stands(model, placed) else 0.0,
        ) for model in hyperparameters]

    slope = np.full(size, 1e-3)
    patch_engine(monkeypatch, "curvature_correction", lambda *arguments: INDEPENDENT_EFFECTS)
    patch_engine(monkeypatch, "_outer_state", lambda _prior, hyperparameters, *arguments: None if stands(hyperparameters, start) else prior_search._State(
        value=0.0, rest=0.0, gradient=slope, fixed_curvature=np.eye(size), correction=INDEPENDENT_EFFECTS, error=0.0, decrement=0.0, offset=0.0,
    ))
    patch_engine(monkeypatch, "hyper_step", lambda _prior, hyperparameters, *arguments, **keywords: prior_search.HyperStep(
        hyperparameters=placed if stands(hyperparameters, start) else hyperparameters, evidence=0.0, evidence_error=0.0, smoothing_gradient=0.0,
        stationarity_steps=np.zeros(0), stationarity_errors=np.zeros(0), stationarity_gain=0.0,
    ))
    patch_engine(monkeypatch, "_penalized_gradient", lambda *arguments: 0.5 * slope)
    patch_engine(monkeypatch, "_newton_b", lambda view, weights, coefficients, *arguments: prior_search._NewtonB(
        view=view, allowed=np.eye(size), log_smoothing=weights, origin=coefficients, gradient=slope, total=np.eye(size),
        eigenvectors=np.eye(size), eigenvalues=np.ones(size), definite=True, decrement=0.5 * float(slope @ slope),
    ))
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert fit.certified and stands(fit.hyperparameters, placed) == (fall == 0.0) and (fit.halvings > 0) == (fall > 0.0)


def test_a_plan_whose_end_has_no_value_leaves_its_promise_open(monkeypatch):
    """V is flat around the place where x stands, and the plan promises 5 nats further on. The whole step's end has no certified value, and
    half the step gains nothing yet. What lies beyond is not known, so the fit is not certified, and says what it was promised."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start = replace(initial_hyperparameters(prior), log_smoothing=np.zeros(len(prior.smoothing_blocks)))
    size, target, tried = start.coefficients.size, start.coefficients - 1.0, []

    def outer_state(_prior, hyperparameters, *arguments):
        tried.append(float(np.mean(start.coefficients - hyperparameters.coefficients)))
        return None if np.array_equal(hyperparameters.coefficients, target) else _stub_state(size, offset=0.0)

    _stub_engine(
        monkeypatch, outer_state=outer_state, gradient=lambda *arguments: np.zeros(size),
        hyper_step=lambda _prior, hyperparameters, *arguments, **options: _stub_step(replace(hyperparameters, coefficients=target), 5.0),
        newton=lambda view, weights, coefficients, *arguments: _stub_newton(view, weights, coefficients, np.zeros(size), 0.0),
    )
    patch_engine(monkeypatch, "_path_gain", lambda *arguments: (0.0, 0.0))
    fixed_point = _stub_point(prior, cavity, precision_norm=lambda direction: 0.0, evidence_offset=0.0)
    (fit,) = fit_hyperparameters(prior, [start], lambda hyperparameters: [fixed_point], _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert 1.0 in tried and 0.5 in tried
    assert not fit.certified and fit.remaining_gain >= 5.0
    np.testing.assert_array_equal(fit.hyperparameters.coefficients, start.coefficients)


def test_a_loop_that_ends_below_an_earlier_state_says_by_how_much(monkeypatch):
    """An inner step is judged on the gradient along it, so the evidence can stand lower after it: here 3 nats lower, each
    value certified to 0.001. The fit certifies there, and says that it ended 2.998 below a place it had."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start = initial_hyperparameters(prior)
    size, values = start.coefficients.size, {True: 5.0, False: 2.0}

    def value(hyperparameters):
        return values[np.array_equal(hyperparameters.coefficients, start.coefficients)]

    def fixed_points(hyperparameters):
        return [_stub_point(prior, cavity, precision_norm=lambda direction: 0.0, evidence_offset=0.0)]

    def step(_prior, hyperparameters, *arguments, **keywords):
        if value(hyperparameters) == values[True]:
            raise FloatingPointError("no maximum here: x takes an inner step first")
        return _stub_step(hyperparameters, values[False])

    slope = np.full(size, 0.1)
    _stub_engine(
        monkeypatch, hyper_step=step, gradient=lambda *arguments: 0.5 * slope,
        outer_state=lambda _prior, hyperparameters, *arguments: _stub_state(size, value=value(hyperparameters), gradient=slope, error=0.001, offset=0.0),
        newton=lambda view, weights, coefficients, *arguments: _stub_newton(view, weights, coefficients, slope, 0.5 * float(slope @ slope)),
    )
    patch_engine(monkeypatch, "_path_gain", lambda *arguments: (0.1, 0.0))
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert fit.certified and fit.iterations == 1 and fit.fell == pytest.approx(2.998, abs=1e-12)


def test_a_fit_can_certify_with_every_annotation_never_tried():
    """Normal means, whose fixed point is the tilted law itself. A plan holds every weight at infinity until x is at its
    maximum, and here the fit certifies before that: its certificate is right about the place it reached and says nothing
    about the annotations, which ``Course.tried`` tells apart from annotations that were tried and stayed out.
    Rounding decides which of these eight problems end so, so the first that does is enough."""

    def fixed_points(prior, cavity, hyperparameters):
        return [normal_means_point(prior, cavity, model, _WORKING_BYTES) for model in hyperparameters]

    def ended_so(seed):
        prior, cavity = _problem(variant_count=150, seed=seed)
        course = prior_search.Course()
        (fit,) = fit_hyperparameters(
            prior, [initial_hyperparameters(prior)], partial(fixed_points, prior, cavity), _WORKING_BYTES, _EVIDENCE_TOLERANCE, [course],
        )
        infinite = {block.name for block, weight in zip(prior.smoothing_blocks, fit.hyperparameters.log_smoothing) if weight == np.inf}
        annotations = {block.name for block in prior.smoothing_blocks if block.name.startswith("annotation")}
        return fit.certified and annotations and annotations <= infinite - course.tried

    assert any(ended_so(seed) for seed in range(19, 27))


def _line_problem(annotated):
    prior, cavity = _problem(variant_count=60, seed=51, node_count=12)
    if not annotated:
        prior = scale_mixture.without_annotations(prior)
    return prior, _hyperparameters(prior, 52, log_smoothing=1.0), cavity


def _moments_by_hand(prior, cavity, z):
    """sum_j log Z_j and every variant's tilted mean and variance at the prior z = M x, each by its own sum over the nodes."""
    density, scale = z[: prior.density_size].reshape(prior.class_count, prior.grid_size), z[prior.density_size :]
    logs, means, variances = np.empty((3, prior.variant_count))
    for variant in range(prior.variant_count):
        log_variance = prior.log_variance_offset[variant] + prior.scale_design[variant] @ scale + prior.log_variance_grid
        precision, shift, log_weights = cavity.precision[variant], cavity.shift[variant], density[prior.class_index[variant]]
        # c = v / (1 + v P), from its log: v overflows far out.
        conditional = np.exp(-np.logaddexp(-log_variance, np.log(precision)))
        terms = log_weights - 0.5 * np.logaddexp(0.0, log_variance + np.log(precision)) + 0.5 * shift**2 * conditional
        logs[variant] = np.logaddexp.reduce(terms) - np.logaddexp.reduce(log_weights)
        shares = np.exp(terms - np.logaddexp.reduce(terms))
        means[variant] = shift * (shares @ conditional)
        variances[variant] = shares @ conditional + shift**2 * (shares @ np.square(conditional - shares @ conditional))
    return float(np.sum(logs)), means, variances


def _response_by_hand(prior, cavity, center, matrix, place, ratio):
    """The response's term at one x from its definition, the first-order moves by a central difference at the fixed point."""
    away_z = prior.coefficient_map @ place - center
    away = place - np.linalg.lstsq(prior.coefficient_map, center, rcond=None)[0]
    response, step = float(away @ matrix @ away), 1e-4 / np.linalg.norm(away_z)
    first = (_moments_by_hand(prior, cavity, center + step * away_z)[1] - _moments_by_hand(prior, cavity, center - step * away_z)[1]) / (2.0 * step)
    (_at, means_k, variances_k), (_there, means, variances) = _moments_by_hand(prior, cavity, center), _moments_by_hand(prior, cavity, prior.coefficient_map @ place)
    first_moves, against_start, against_own = np.sum(first**2 / variances_k), np.sum((means - means_k) ** 2 / variances_k), np.sum((means - means_k) ** 2 / variances)
    explained = max(1.0 - float(np.sum((means - means_k - first) ** 2 / variances_k)) / first_moves, 0.0) ** 2
    known = 0.5 * response * against_start / (first_moves if response <= 0.0 else max(first_moves - response, 0.0) + response * against_start / against_own)
    coupled = ratio * float(cavity.precision @ (means - means_k) ** 2)
    return explained * known + (1.0 - explained) * 0.5 * (coupled if coupled < 0.0 else coupled / (1.0 + coupled / against_own))


def _responses_to_try(prior, x, cavity):
    """(a fixed point near x, a response along one direction there): a gain, a gain the penalty can't hold, a loss, and a loss of all the moves."""
    mapping, generator = prior.coefficient_map, np.random.default_rng(7)
    direction, other = generator.normal(size=(2, x.shape[0]))
    # A response lives on z = M x: two x with one z are one prior.
    reading = mapping.T @ (mapping @ direction) / np.sum(np.square(mapping @ direction))
    center = mapping @ (x - 0.3 * direction + 0.1 * other)
    along = mapping @ direction
    whole = float(along @ prior_curvature._start_at(prior, center, cavity, _WORKING_BYTES).metric @ along)
    return direction, [(center, size * np.outer(reading, reading)) for size in (-0.5 * whole, -3.0 * whole, 0.5 * whole, whole)]


def _with_response(prior, matrix, center, cavity, ratio):
    correction = CurvatureCorrection(coefficient_map=prior.coefficient_map, matrix=matrix, coupling=lambda _means: ratio)
    return prior_curvature._anchored(prior, correction, center, cavity, _WORKING_BYTES)


@pytest.mark.parametrize("ratio", [-0.6, 4.0])
@pytest.mark.parametrize("annotated", [False, True])
def test_a_line_and_a_place_take_the_response_at_the_moves_the_variants_make(annotated, ratio):
    # By its quadratic in t a response below zero gives the line a second hill of hundreds of nats at a step of a thousand, or lets it rise
    # for ever, and one above zero takes more than the moves can cost. The variants' moments have stopped moving long before.
    prior, hyperparameters, cavity = _line_problem(annotated)
    x, weights, mapping = hyperparameters.coefficients, hyperparameters.log_smoothing, prior.coefficient_map
    direction, responses = _responses_to_try(prior, x, cavity)
    steps = np.array([-3000.0, -40.0, -1.5, -0.2, 0.0, 0.3, 2.0, 60.0, 1000.0])
    data = np.array([_moments_by_hand(prior, cavity, mapping @ (x + step * direction))[0] for step in steps])
    penalties = np.array([scale_mixture._penalty_value(prior, weights, x + step * direction)[0] for step in steps])
    for center, matrix in responses:
        anchored = _with_response(prior, matrix, center, cavity, ratio)
        found = _lines(anchored, weights, x, direction[:, None], cavity, _WORKING_BYTES)({0: steps})[0] + penalties
        by_hand = np.array([_response_by_hand(prior, cavity, center, matrix, x + step * direction, ratio) for step in steps])
        rounding = 1e-6 * (1.0 + np.abs(by_hand)) + 1e-12 * penalties
        assert np.all(np.abs(found - (data - by_hand)) <= rounding), (found, data - by_hand)
        for step, term, value, penalty in zip(steps, by_hand, data, penalties):
            place = x + step * direction
            alone = prior_evidence._penalized_at(anchored, weights, place, cavity, _WORKING_BYTES) + penalty
            whole = prior_curvature._response(anchored, place, cavity, _WORKING_BYTES).value
            assert abs(alone - (value - term)) <= 1e-6 * (1.0 + abs(term)) + 1e-12 * penalty and abs(whole - term) <= 1e-6 * (1.0 + abs(term))


@pytest.mark.parametrize("ratio", [-0.6, 4.0])
@pytest.mark.parametrize("annotated", [False, True])
def test_the_response_s_gradient_and_its_share_s_are_their_differences(annotated, ratio):
    prior, hyperparameters, cavity = _line_problem(annotated)
    x, mapping = hyperparameters.coefficients, prior.coefficient_map
    direction, responses = _responses_to_try(prior, x, cavity)
    for center, matrix in responses:
        anchored = _with_response(prior, matrix, center, cavity, ratio)
        for place in (x, x + 3.0 * direction):
            here, step = prior_curvature._response(anchored, place, cavity, _WORKING_BYTES), 1e-5
            ends = [[prior_curvature._response(anchored, place + side * step * unit, cavity, _WORKING_BYTES) for side in (1.0, -1.0)] for unit in np.eye(x.shape[0])]
            for gradient, read in ((here.gradient, lambda end: end.value), (here.share_gradient, lambda end: float(prior_curvature._loss(end.moves, ratio, end.rounding).share))):
                numerical = np.array([(read(up) - read(down)) / (2.0 * step) for up, down in ends])
                np.testing.assert_allclose(gradient, numerical, rtol=1e-5, atol=1e-6 * (1.0 + np.max(np.abs(numerical))))


@pytest.mark.parametrize("annotated", [False, True])
def test_evidence_gradient_away_from_the_fixed_point_matches_finite_differences(annotated):
    # A plan takes x away from the fixed point its response was measured at. The response's curvature changes on the way, in V's determinant and in
    # what x_rho follows: a slope without that promised steps that V didn't give, and the weights' search went on for hundreds of them.
    prior, hyperparameters, cavity = _line_problem(annotated)
    x, weights = hyperparameters.coefficients, hyperparameters.log_smoothing
    left = []
    for center, matrix in _responses_to_try(prior, x, cavity)[1]:
        anchored = _with_response(prior, matrix, center, cavity, 4.0)
        correction = CurvatureCorrection(coefficient_map=prior.coefficient_map, matrix=matrix)
        evidence = _evidence(anchored, weights, x, cavity, correction, _WORKING_BYTES, 0.0)
        if evidence is None:
            continue
        there = prior_curvature._response(anchored, evidence.coefficients, cavity, _WORKING_BYTES)
        left.append(float(prior_curvature._loss(there.moves, 4.0, there.rounding).share))
        step, numerical = 1e-3, []
        for unit in np.eye(weights.shape[0]):
            ends = [_evidence(anchored, weights + side * step * unit, evidence.coefficients, cavity, correction, _WORKING_BYTES, 0.0) for side in (1.0, -1.0)]
            numerical.append((ends[0].value - ends[1].value) / (2.0 * step))
        np.testing.assert_allclose(evidence.gradient, np.array(numerical), rtol=1e-4, atol=1e-5)
    # The share of the measured response is 1 at its fixed point.
    assert len(left) > 1 and min(left) < 0.9, left


@pytest.mark.parametrize("annotated", [False, True])
def test_the_slope_a_search_ends_by_is_v_s_own_away_from_the_fixed_point(annotated):
    # Whatever the climb has learned on its way, the end is judged by Laplace's slope and the corrections' measured one: together the difference of the V
    # that every step was accepted on.
    prior, hyperparameters, cavity = _line_problem(annotated)
    x, weights, tolerance, step = hyperparameters.coefficients, hyperparameters.log_smoothing, 1e-4, 0.02
    compared = 0
    for center, matrix in _responses_to_try(prior, x, cavity)[1]:
        anchored = _with_response(prior, matrix, center, cavity, 4.0)
        correction = CurvatureCorrection(coefficient_map=prior.coefficient_map, matrix=matrix)

        def value(at, start):
            found = _evidence(anchored, at, start, cavity, correction, _WORKING_BYTES, 0.0)
            return None if found is None else _corrected(anchored, at, found, cavity, correction, _WORKING_BYTES, tolerance)

        base = value(weights, x)
        if base is None:
            continue
        slopes, errors = prior_evidence._correction_slopes(
            anchored, weights, base, np.ones(weights.shape[0], dtype=bool), cavity, _WORKING_BYTES, np.full(weights.shape[0], 1e-3),
        )
        for position, unit in enumerate(np.eye(weights.shape[0])):
            sides = [value(weights + side * step * unit, base.coefficients) for side in (1.0, -1.0)]
            if not np.isfinite(errors[position]) or None in sides:
                continue
            reference = (sides[0].value - sides[1].value) / (2.0 * step)
            assert abs(base.gradient[position] + slopes[position] - reference) <= errors[position] + tolerance / step + 1e-3
            compared += 1
    assert compared > 1


@pytest.mark.parametrize("annotated", [False, True])
def test_the_climb_over_the_weights_ends_at_v_s_maximum_and_not_in_ever_shorter_tries(annotated, monkeypatch):
    # V is Laplace's and the lines' corrections. A climb by Laplace's slope alone is promised a rise where V has its maximum, and shortens its step to 1e-8.
    prior, hyperparameters, cavity = _line_problem(annotated)
    x, weights, tolerance = hyperparameters.coefficients, hyperparameters.log_smoothing, 1e-2
    known, climbed = prior_evidence._certified_evidence, 0
    for center, matrix in _responses_to_try(prior, x, cavity)[1]:
        anchored = _with_response(prior, matrix, center, cavity, 4.0)
        correction = CurvatureCorrection(coefficient_map=prior.coefficient_map, matrix=matrix)
        start = known(anchored, weights, x, cavity, correction, _WORKING_BYTES, tolerance)
        if start is None:
            continue
        tried = []

        def recorded(view, at, *others, **named):
            tried.append(at.copy())
            return known(view, at, *others, **named)

        monkeypatch.setattr(prior_evidence, "_certified_evidence", recorded)
        lower, upper = weights - 6.0, weights + 6.0
        ended, evidence = prior_evidence._ascend_evidence(anchored, weights, start, cavity, correction, _WORKING_BYTES, lower, upper, tolerance)
        monkeypatch.setattr(prior_evidence, "_certified_evidence", known)
        climbed += bool(tried)
        assert evidence.value >= start.value
        assert min((float(np.min(np.linalg.norm(np.array(tried[:k]) - at, axis=1))) for k, at in enumerate(tried) if k), default=1.0) > 1e-4, tried
        for unit in np.eye(weights.shape[0]):
            for side in (-0.3, 0.3):
                beside = known(anchored, np.clip(ended + side * unit, lower, upper), evidence.coefficients, cavity, correction, _WORKING_BYTES, tolerance)
                assert beside is None or beside.value <= evidence.value + 3.0 * tolerance
    assert climbed


def test_the_response_s_term_has_no_jump_where_it_turns_from_a_gain_into_a_loss():
    generator = np.random.default_rng(3)
    for _ in range(50):
        first, against_start, against_own, alone = generator.uniform(0.2, 3.0, 4)
        along_first = generator.uniform(0.5, 1.0) * np.sqrt(first * against_start)
        gain, loss = (prior_curvature._loss(prior_curvature._Moves(side * 1e-9, first, against_start, against_own, along_first, alone), 0.7, 0.0) for side in (-1.0, 1.0))
        for name in ("value", "slopes", "share", "metrics"):
            np.testing.assert_allclose(getattr(gain, name), getattr(loss, name), rtol=1e-7, atol=1e-7, err_msg=name)


@pytest.mark.parametrize("annotated", [False, True])
def test_at_the_fixed_point_a_line_keeps_the_local_model_s_curvature(annotated):
    prior, hyperparameters, cavity = _line_problem(annotated)
    x, weights, mapping = hyperparameters.coefficients, hyperparameters.log_smoothing, prior.coefficient_map
    direction, responses = _responses_to_try(prior, x, cavity)
    without = prior_curvature._anchored(prior, INDEPENDENT_EFFECTS, mapping @ x, cavity, _WORKING_BYTES)
    step = 1e-3 / np.linalg.norm(direction)
    for _center, matrix in responses:
        with_response = _with_response(prior, matrix, mapping @ x, cavity, 4.0)
        lines = [_lines(model, weights, x, direction[:, None], cavity, _WORKING_BYTES)({0: np.array([-step, 0.0, step])})[0] for model in (without, with_response)]
        term = lines[0] - lines[1]
        assert abs(term[1]) <= 1e-9
        assert (term[0] + term[2]) / step**2 == pytest.approx(direction @ matrix @ direction, rel=1e-2)
