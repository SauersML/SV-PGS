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

import sv_pgs.scale_mixture_ep as engine
from sv_pgs import memory_broker
from sv_pgs.scale_mixture_ep import (
    _sum_to_zero_rows,
    CurvatureCorrection,
    FixedPoint,
    fit_hyperparameters,
    AnnotationGroup,
    Cavity,
    MixtureHyperparameters,
    _components,
    _data_objective,
    _evidence,
    _curvature_trace_gradient,
    _data_value,
    _corrected,
    _ascend_evidence,
    _laplace_corrections,
    _lines,
    _column_log_sums,
    _kernel_terms,
    _moving_line_rows,
    _maximize_coefficients,
    _penalized,
    _penalty_matrix,
    _proposal,
    _newton_b,
    _penalty_value,
    _restricted_prior,
    _smoothing_bounds,
    curvature_correction,
    class_log_density,
    derived_lattice,
    halved_lattice,
    relattice,
    hyper_step,
    initial_hyperparameters,
    moment_start,
    kernel_floor,
    kernel_top,
    log_scale,
    noise_gain,
    prior_second_moment,
    roughness_factor,
    scale_mixture_prior,
    spacing_bound,
    tilted_moments,
)
from tests.oracles import INDEPENDENT_EFFECTS, _line, _line_log_integral, _total_curvature, annotated_problem, dense_mean_field, dense_mean_field_curvature, independent_curvature, normal_means_point, quadrature_majorant_ratio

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
        search = engine._uphill(float(start), lowest, highest, 1.0, tolerance)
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
        return _penalized(prior, _data_objective(prior, point, cavity, _WORKING_BYTES), hyperparameters.log_smoothing, penalty, point)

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
    fine = engine._density_and_scale(finer, moved.coefficients)[0][:, inside]
    coarse = engine._density_and_scale(prior, hyperparameters.coefficients)[0]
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


def test_a_lattice_that_ends_below_its_records_still_carries_a_density():
    """No effect clears the noise, and the end lies below everything the records show: a lattice cut there had fewer nodes than a density needs."""
    precision, offset = np.array([40.0, 30.0, 25.0]), np.zeros(3)
    nodes, floor, top = derived_lattice(precision, np.zeros(3), offset, 1e-3, highest=-np.inf)
    assert floor == top and nodes.shape[0] > engine.ROUGHNESS_ORDER
    prior = scale_mixture_prior(
        class_index=np.zeros(3, np.int64), log_variance_offset=offset, annotation_design=np.zeros((3, 0)), annotation_groups=(), nodes=nodes, floor=floor, top=top,
    )
    assert prior.grid_size == nodes.shape[0]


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
    np.testing.assert_allclose(np.diff(new_log_density[:, outside], n=engine.ROUGHNESS_ORDER, axis=1), 0.0, atol=1e-8)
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
        assert np.all(residuals <= 64 * engine._EPSILON * moved.coefficient_size * scale * max(float(np.linalg.norm(block.factor)) for block in moved.smoothing_blocks))
        assert np.all(transferred.coefficients[moved.pooled_size : moved.pooled_size * (1 + moved.class_count)] == 0.0)
        new_nodes = moved.log_variance_grid
        inside = (new_nodes >= nodes[0] - 1e-9) & (new_nodes <= nodes[-1] + 1e-9)
        expected = curvature * np.square(new_nodes[inside] + 2.5) + 0.4 * new_nodes[inside]
        got = engine._density_and_scale(moved, transferred.coefficients)[0][0, inside]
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


def test_the_model_in_the_masses_is_the_objective_to_second_order():
    prior, cavity = _problem(variant_count=60, seed=39, node_count=12)
    x, mapping = _hyperparameters(prior, 40, log_smoothing=2.0).coefficients, prior.coefficient_map
    objective = _data_objective(prior, x, cavity, _WORKING_BYTES)
    model = engine._MassModel.about(prior, objective, x, 0.0)
    here, _metric = model.objective(x)
    size = np.linalg.norm(mapping.T @ objective.hessian @ mapping)
    assert here.value == pytest.approx(objective.value, rel=1e-13) and model.value(x) == here.value
    np.testing.assert_allclose(mapping.T @ here.gradient, mapping.T @ objective.gradient, rtol=0.0, atol=1e-11 * size)
    np.testing.assert_allclose(mapping.T @ here.hessian @ mapping, mapping.T @ objective.hessian @ mapping, rtol=0.0, atol=1e-11 * size)
    direction = np.random.default_rng(3).standard_normal(x.size)
    direction /= np.linalg.norm(direction)
    far, near = (abs(model.value(x + step * direction) - _data_value(prior, x + step * direction, cavity, _WORKING_BYTES)) for step in (0.1, 0.05))
    assert 6.0 < far / near < 10.0


def test_the_model_in_the_masses_has_the_derivatives_it_gives():
    prior, cavity = _problem(variant_count=60, seed=39, node_count=12)
    x, mapping = _hyperparameters(prior, 40, log_smoothing=2.0).coefficients, prior.coefficient_map
    model = engine._MassModel.about(prior, _data_objective(prior, x, cavity, _WORKING_BYTES), x, 0.5)
    place = x + 0.3 * np.random.default_rng(4).standard_normal(x.size)
    found, metric = model.objective(place)
    gradient, hessian, step = mapping.T @ found.gradient, mapping.T @ found.hessian @ mapping, 1e-5
    for column in np.eye(x.size):
        ahead, behind = model.objective(place + step * column)[0], model.objective(place - step * column)[0]
        assert (ahead.value - behind.value) / (2.0 * step) == pytest.approx(float(gradient @ column), abs=1e-6 * np.linalg.norm(gradient))
        np.testing.assert_allclose(mapping.T @ (ahead.gradient - behind.gradient) / (2.0 * step), hessian @ column, rtol=0.0, atol=1e-6 * np.linalg.norm(hessian))
    assert np.all(metric >= 0.0)


@pytest.mark.parametrize("log_weight", (-2.0, 4.0))
def test_a_maximization_from_the_flat_density_reads_the_records_a_few_times(monkeypatch, log_weight):
    """By steps in the log masses it took 34 to 207 passes with curvature and more without on problems like this one."""
    prior, cavity = _log_normal_problem(31)
    weights, passes, read = np.full(len(prior.smoothing_blocks), log_weight), [], engine._data_objective
    monkeypatch.setattr(engine, "_data_objective", lambda *arguments, **options: passes.append(None) or read(*arguments, **options))
    x, objective = _maximize_coefficients(prior, weights, initial_hyperparameters(prior).coefficients, cavity, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    _value, gradient, hessian = engine._penalized(prior, objective, weights, _penalty_matrix(prior, weights), x)
    assert np.linalg.eigvalsh(-hessian)[0] > 0.0 and 0.5 * float(gradient @ np.linalg.solve(-hessian, gradient)) <= _EVIDENCE_TOLERANCE
    assert len(passes) <= 10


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
    _value, directions = engine._standardized(prior, hyperparameters.log_smoothing, evidence.coefficients, cavity, _WORKING_BYTES)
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
        engine._corrected(prior, hyperparameters.log_smoothing, evidence, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, tolerance) for tolerance in (0.0, 1.0, 0.1, 1.0 / 128.0)
    )
    for tolerance, corrected in zip((1.0, 0.1, 1.0 / 128.0), others):
        charged = corrected.error - evidence.error
        assert abs(corrected.value - exact.value) <= charged + exact.error - evidence.error
        assert charged < 0.25 * tolerance


def test_the_kronrod_rule_is_quadpacks():
    # The embedded Gauss rule is the 7-point Gauss-Legendre rule, and the 15-point Kronrod rule integrates every
    # polynomial of degree 22 exactly (3 n + 1 for n = 7).
    nodes = np.concatenate([-engine._KRONROD_NODES[:-1], engine._KRONROD_NODES[::-1]])
    kronrod = np.concatenate([engine._KRONROD_WEIGHTS[:-1], engine._KRONROD_WEIGHTS[::-1]])
    gauss = np.concatenate([engine._GAUSS_WEIGHTS[:-1], engine._GAUSS_WEIGHTS[::-1]])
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
    _value, directions = engine._standardized(prior, hyperparameters.log_smoothing, evidence.coefficients, cavity, _WORKING_BYTES)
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

    nodes = np.concatenate([-engine._KRONROD_NODES[:-1], engine._KRONROD_NODES[::-1]])
    point = 0.5 + 0.5 * nodes[3] if seen_in == 1 else 0.75 + 0.25 * nodes[3]
    spike = (1.0 - point) / point

    def log_integrand(steps: np.ndarray) -> np.ndarray:
        # In logs, so that the right half-line is the subtracted Gaussian to the last bit: a rounding error left of it would
        # choose where the first round cuts that half-line, and another cut passes the spike by.
        base = -0.5 * np.square(np.where(steps < 0.0, steps / 0.02, steps))
        return np.logaddexp(base, np.log(1e5) - 0.5 * np.square((steps - spike) / 1e-9))

    def integral() -> float:
        return engine._line_log_integrals(SimpleNamespace(density_size=1), None, None, np.zeros((1, 1)), 0.0, None, _WORKING_BYTES, 1e-3)[0][0]

    monkeypatch.setattr(engine, "_lines", lambda *arguments: lambda steps: {column: log_integrand(step) for column, step in steps.items()})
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

    monkeypatch.setattr(engine, "_lines", lambda *arguments: lines)
    with pytest.raises(FloatingPointError, match="rises past its value at x"):
        engine._line_log_integrals(SimpleNamespace(density_size=1), None, None, np.zeros((1, 1)), 0.0, None, _WORKING_BYTES, 1e-3)
    assert rounds == [1]


def _rounds_of_lines(monkeypatch, height, share):
    """The log integral of exp(height(t)) over the unit Gaussian's, the error reached, and the rounds it took."""
    from types import SimpleNamespace

    rounds = []

    def lines(steps: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
        rounds.append(len(steps))
        with np.errstate(over="ignore"):
            return {column: height(step) for column, step in steps.items()}

    monkeypatch.setattr(engine, "_lines", lambda *arguments: lines)
    logs, reached, _rules = engine._line_log_integrals(SimpleNamespace(density_size=1), None, None, np.zeros((1, 1)), 0.0, None, _WORKING_BYTES, share)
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
        engine._profiled_factor(matrix, np.zeros((3, 0)), np.eye(3))


@pytest.mark.parametrize("ratio", [1.0, 1e-9, 1e-18, 1e18])
def test_the_penalty_s_determinant_and_slopes_hold_for_weights_far_apart(ratio):
    # Weights 1 and r on the same coordinates, S = R'R + r I with RR' = [[2, 1], [1, 2]] of eigenvalues 1 and 3: |S| = r (r + 1) (r + 3).
    # At r = 1e-18 S itself, in double precision, is R'R: its determinant had lost r, 20.7 nats of V.
    from types import SimpleNamespace

    blocks = (
        engine.SmoothingBlock("rough", np.arange(3), np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])), engine.SmoothingBlock("whole", np.arange(3), np.eye(3)),
    )
    stacked = SimpleNamespace(smoothing_blocks=blocks, stacked_factors=np.vstack([block.factor for block in blocks]))
    determinant, slopes = engine._penalty_determinant(stacked, np.log([1.0, ratio]))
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
    longer = replace(view, smoothing_blocks=(*blocks, engine.SmoothingBlock("nothing", np.arange(size), np.zeros((1, size)))))
    determinant, slopes = engine._penalty_determinant(view, weights)
    reference, reference_slopes = engine._penalty_determinant(longer, np.append(weights, 0.0))
    assert determinant == pytest.approx(reference, rel=1e-11)
    np.testing.assert_allclose(slopes, reference_slopes[:-1], rtol=1e-9)
    assert reference_slopes[-1] == 0.0


def test_a_trait_with_no_effect_above_the_noise_still_gets_a_lattice_and_a_fit_start():
    # prior-terms' case: every single-variant likelihood is flat to the tolerance, so the kernel range is empty.
    generator = np.random.default_rng(71)
    count = 400
    precision = np.full(count, 4.0)
    shift = 4.0 * 0.1 * generator.standard_normal(count)
    frequency = generator.uniform(0.01, 0.5, count)
    offset = np.log(generator.uniform(0.3, 1.0, count)) + np.log(2.0 * frequency * (1.0 - frequency))
    nodes, floor, top = derived_lattice(precision, shift, offset, _LATTICE_TOLERANCE)
    assert nodes.shape[0] > engine.ROUGHNESS_ORDER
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
    slopes, errors = engine._correction_slopes(prior, weights, base, interior, cavity, _WORKING_BYTES, engine._coarse_targets(base, interior, _EVIDENCE_TOLERANCE))
    step = 0.02
    for position in np.flatnonzero(interior):
        unit = np.zeros(weights.shape[0])
        unit[position] = step
        sides, reached = [], []
        for sign in (1.0, -1.0):
            moved = _corrected(
                prior, weights + sign * unit,
                _evidence(prior, weights + sign * unit, base.coefficients + sign * step * base.responses[:, position], cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, 0.0),
                cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, 1e-3 * step**2,
            )
            assert moved is not None
            sides.append(moved.value - moved.laplace_value)
            reached.append(moved.error)
        # The reference's own error: each side's, and its truncation.
        reference = (sides[0] - sides[1]) / (2.0 * step)
        assert abs(slopes[position] - reference) <= errors[position] + max(reached) / step + 1e-3


@pytest.mark.parametrize("seen", [True, False], ids=["near the edge", "nowhere"])
def test_a_trial_without_a_value_goes_on_towards_the_edge(monkeypatch, seen):
    """V has no value at the middle of any weight's range, only in its upper eighth: the weight is judged at the first place there. Where V has
    a value nowhere, the trials end short of the edge, and the weight has no answer."""
    prior, cavity = annotated_problem(101)
    start = initial_hyperparameters(prior)
    bounds = _smoothing_bounds(prior, _data_objective(prior, start.coefficients, cavity, _WORKING_BYTES))
    lower, upper = np.array(bounds).T
    edge_evidence, tried = engine._edge_evidence, {}

    def trial(view, weights, infinite, *arguments, screen=None, **keywords):
        if screen is None:
            return edge_evidence(view, weights, infinite, *arguments, **keywords)
        (position,) = set(range(len(bounds))) - infinite
        tried.setdefault(position, []).append(float(weights[position]))
        return screen - 1.0 if seen and upper[position] - weights[position] <= (upper - lower)[position] / 8.0 else None

    monkeypatch.setattr(engine, "_edge_evidence", trial)
    monkeypatch.setattr(engine, "_promised_places", lambda _prior, _weights, _infinite, asked, *arguments: [[] for _position in asked])
    weights, _coefficients, _evidence_there, found = engine._maximize_evidence(
        prior, np.full(len(bounds), np.inf), start.coefficients, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, bounds, _EVIDENCE_TOLERANCE,
    )
    assert np.all(weights == np.inf) and set(found) == set(tried) == set(range(len(bounds)))
    for position, (count, gained) in found.items():
        left = upper[position] - np.array(tried[position])
        assert left.size > 1 and np.allclose(left[1:], 0.5 * left[:-1])
        if seen:
            assert count == 1 and gained == pytest.approx(_EVIDENCE_TOLERANCE - 1.0)
        else:
            assert count == 0 and 0.0 < left[-1] <= 1.0 < left[-2]


def _ascended(prior, cavity):
    flat = initial_hyperparameters(prior).coefficients
    start = _corrected(prior, np.zeros(2), _evidence(prior, np.zeros(2), flat, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE),
                       cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    bounds = _smoothing_bounds(prior, _data_objective(prior, start.coefficients, cavity, _WORKING_BYTES))
    lower, upper = np.array([bound[0] for bound in bounds]), np.array([bound[1] for bound in bounds])
    weights, evidence = _ascend_evidence(prior, np.zeros(2), start, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, lower, upper, _EVIDENCE_TOLERANCE, flat)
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
    coarse, fine = (engine._outer_state(prior, place, point, INDEPENDENT_EFFECTS, _WORKING_BYTES, accuracy) for accuracy in (1.0 / 32.0, 1.0 / 2048.0))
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
    view, allowed = engine._restricted_prior(prior, frozenset(range(len(prior.smoothing_blocks))))
    weights = np.zeros(0)
    start = allowed.T @ initial_hyperparameters(prior).coefficients
    narrow, objective = engine._maximize_coefficients(view, weights, start, cavity, _WORKING_BYTES, 0.0)
    values = []
    for size in np.geomspace(0.25, 16.0, 49):
        found = _evidence(view, weights, size * narrow, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, 0.0)
        assert found is not None, size
        values.append(found.laplace_value)
    np.testing.assert_allclose(values, objective.value, atol=1e-6)


def test_an_inner_step_is_never_taken_where_the_evidence_with_held_cavities_falls():
    """Data without effects, and densities one lattice spacing wide at each place. Where the density sees almost nothing its curvature is
    tiny, and the quadratic model's step runs thousands of units, to priors far worse than the start's. The effects are independent,
    so the objective with held cavities is the evidence itself."""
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
        start = engine.log_normal_hyperparameters(prior, float(place), spacing)
        point = _stub_point(prior, cavity)
        newton = engine._newton_b(prior, start.log_smoothing, start.coefficients, point, INDEPENDENT_EFFECTS, _WORKING_BYTES)
        value = _data_value(prior, start.coefficients, cavity, _WORKING_BYTES)
        long = engine._trial(newton, _proposal(newton, 1e4)).coefficients
        fell += _data_value(prior, long, cavity, _WORKING_BYTES) < value - 1.0
        radius, step = engine._inner_step(newton, 1e4, cavity, _WORKING_BYTES)
        assert 0.0 < np.linalg.norm(step) <= radius * (1.0 + 1e-9)
        assert _data_value(prior, engine._trial(newton, step).coefficients, cavity, _WORKING_BYTES) >= value - 1e-9, place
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
    radius = engine._first_radius(gradient, (curvatures, np.eye(3)), resolution, rounding)
    assert np.linalg.norm(gradient) ** 3 / np.sum(curvatures * gradient**2) < resolution
    np.testing.assert_allclose(radius, 0.01, rtol=1e-6)
    # Far from the maximum it is Cauchy's length, and with nothing to gain there is no step.
    np.testing.assert_allclose(engine._first_radius(np.array([0.0, 5.0, 0.0]), (curvatures, np.eye(3)), resolution, rounding), 10.0)
    assert engine._first_radius(np.array([1e-9, 1e-12, 0.0]), (curvatures, np.eye(3)), resolution, rounding) == 0.0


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
        check = engine._stationarity(prior, weights, base, interior, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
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


def test_a_maximum_at_its_basins_fold_is_certified_one_sided(monkeypatch):
    # The basin ends just past the stop on the side the gradient climbs: the weight's gain is at most what V can climb
    # before the fold, and the curvature comes from the other side.
    prior, cavity = annotated_problem(101)
    weights, evidence, interior = _ascended(prior, cavity)
    position = int(np.flatnonzero(interior)[0])
    gradient = engine._full_gradient(prior, weights, evidence, interior, cavity, _WORKING_BYTES, engine._coarse_targets(evidence, interior, _EVIDENCE_TOLERANCE))[0]
    climb = 1.0 if gradient[position] >= 0.0 else -1.0
    corrected = engine._corrected

    def folded(view, trial_weights, trial, *rest):
        if climb * (trial_weights[position] - weights[position]) > 0.0:
            return None
        return corrected(view, trial_weights, trial, *rest)

    monkeypatch.setattr(engine, "_corrected", folded)
    check = engine._stationarity(prior, weights, evidence, interior, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert check.better is None and check.folds[position] > 0.0
    reach = abs(check.gradient[position]) + check.error[position]
    assert check.gain >= reach * check.folds[position]
    assert np.isfinite(check.curvature[position, position])


def test_a_certifiably_better_side_is_taken_not_certified(monkeypatch):
    prior, cavity = annotated_problem(101)
    weights, evidence, interior = _ascended(prior, cavity)
    corrected = engine._corrected

    def lifted(view, trial_weights, trial, *rest):
        found = corrected(view, trial_weights, trial, *rest)
        if found is None or np.array_equal(trial_weights, weights):
            return found
        return replace(found, value=found.value + 1.0)

    monkeypatch.setattr(engine, "_corrected", lifted)
    check = engine._stationarity(prior, weights, evidence, interior, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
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
        raise engine.NoResponse("no finer answer (the test's)")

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
    _value, _gradient, hessian = _penalized(prior, objective, hyperparameters.log_smoothing, penalty, hyperparameters.coefficients)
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
    assert engine._outer_state(prior, hyperparameters, point, saddle, _WORKING_BYTES, _EVIDENCE_TOLERANCE) is None
    (line,) = [line for line in capsys.readouterr().err.splitlines() if "eb state: no certified value" in line]
    assert f"B + S has eigenvalues {np.linalg.eigvalsh(0.5 * (expected + expected.T))[0]:.3g} to " in line
    # Where B + S is not finite there is no value either, and naming that must not raise what the search does not catch.
    for bad in (np.nan, np.inf):
        broken = CurvatureCorrection(coefficient_map=mapping, matrix=np.full_like(saddle.matrix, bad))
        assert engine._outer_state(prior, hyperparameters, point, broken, _WORKING_BYTES, _EVIDENCE_TOLERANCE) is None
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


def test_a_rise_that_only_the_errors_leave_open_is_judged_where_x_is_at_its_maximum(monkeypatch):
    """V's error has a part that falls with the root of x's decrement, three times it in a yes/no trait: a step to other weights ends where x is
    not at its maximum yet, and that part hid its rise. The fit has to end where it ends without it, certified."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)

    def fixed_points(hyperparameters):
        return [normal_means_point(prior, cavity, model, _WORKING_BYTES) for model in hyperparameters]

    (exact,) = fit_hyperparameters(prior, [initial_hyperparameters(prior)], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    state_at, lines = engine._outer_state, []

    def unsure(*arguments):
        state = state_at(*arguments)
        part = 0.0 if state is None else 3.0 * np.sqrt(max(state.decrement, 0.0))
        return None if state is None else replace(state, error=state.error + part, unsettled=state.unsettled + part)

    monkeypatch.setattr(engine, "_outer_state", unsure)
    monkeypatch.setattr(engine, "log", lines.append)
    (fit,) = fit_hyperparameters(prior, [initial_hyperparameters(prior)], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert exact.certified and fit.certified, (exact.refusal, fit.refusal)
    assert any("before V judges the step" in line for line in lines)
    assert fit.step.evidence == pytest.approx(exact.step.evidence, abs=2.0 * _EVIDENCE_TOLERANCE)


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
    monkeypatch.setattr(engine, "_outer_state", lambda *arguments, **keywords: None)
    monkeypatch.setattr(engine, "EB_STALL_TRIALS", 3)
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
    monkeypatch.setattr(engine, "EB_STALL_TRIALS", 0)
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
    plan, endless = engine.hyper_step, []

    def fixed_points(hyperparameters):
        return [normal_means_point(prior, cavity, model, _WORKING_BYTES) for model in hyperparameters]

    def planned(view, hyperparameters, *arguments, **options):
        if not endless or hyperparameters.coefficients is not endless[0]:
            return plan(view, hyperparameters, *arguments, **options)
        while True:
            try:
                engine._data_value(prior, hyperparameters.coefficients, cavity, _WORKING_BYTES)
            except (ArithmeticError, np.linalg.LinAlgError):
                pass

    monkeypatch.setattr(engine, "hyper_step", planned)
    start = initial_hyperparameters(prior)
    (alone,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    stuck = initial_hyperparameters(prior)
    endless.append(stuck.coefficients)
    ended, other = fit_hyperparameters(prior, [stuck, start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert alone.certified and other.certified
    np.testing.assert_array_equal(other.hyperparameters.coefficients, alone.hyperparameters.coefficients)
    assert not ended.certified and f"its plan took {engine.PLAN_PASSES} passes over the records" in ended.refusal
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
    newton = engine._newton_b(prior, hyperparameters.log_smoothing, hyperparameters.coefficients, point, saddle, _WORKING_BYTES)
    assert not newton.definite
    radius = engine._cauchy_radius(newton)
    assert 0.0 < radius <= float(np.linalg.norm(newton.gradient)) / float(np.min(np.abs(newton.eigenvalues)))
    assert float(np.linalg.norm(engine._proposal(newton, radius))) <= radius * (1.0 + 1e-9)


@pytest.mark.parametrize("known", [True, False], ids=["the evidence is known", "it isn't"])
def test_a_walk_outside_every_basin_goes_on_while_the_evidence_rises(known, monkeypatch):
    """From smoothing weights of 2 the first state with a value of V is further away than a no-progress budget of 2 reaches. Every step on the way
    raises the evidence, and where the fixed points say so the walk goes on to it. Where they don't, nothing shows a rise, and the budget ends it."""
    monkeypatch.setattr(engine, "EB_STALL_TRIALS", 2)
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start = replace(initial_hyperparameters(prior), log_smoothing=np.full(len(prior.smoothing_blocks), 2.0))

    def fixed_points(models):
        points = [normal_means_point(prior, cavity, model, _WORKING_BYTES) for model in models]
        return [replace(point, evidence_offset=0.0) for point in points] if known else points

    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    if known:
        assert fit.certified and fit.iterations > engine.EB_STALL_TRIALS, fit.refusal
    else:
        assert not fit.certified and "no certified rise of V in 2 trials" in fit.refusal and fit.remaining_gain == np.inf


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
    monkeypatch.setattr(engine, "EB_STALL_TRIALS", 34)
    real_step, real_state = engine.hyper_step, engine._outer_state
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

    monkeypatch.setattr(engine, "hyper_step", step)
    monkeypatch.setattr(engine, "_outer_state", walled)
    lines: list[str] = []
    monkeypatch.setattr(engine, "log", lines.append)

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
    np.testing.assert_allclose(density.sum(axis=1), 1.0, rtol=0.0, atol=10 * engine._EPSILON)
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
        rounding = 100 * rows.shape[0] * engine._EPSILON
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
                cavity=cavity, curvature=dense_mean_field_curvature(likelihood_precision, moments), mean=moments.mean,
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
    # Its first plan has nothing to move and its second asks the weight at infinity: no joint trial had to measure the zero step's
    # remainder (and be refused for its zero gain).
    assert np.any(fit.hyperparameters.log_smoothing == np.inf) and again.halvings == 0 and len(again.history) == 2, (again.halvings, again.history)


def test_a_joint_trial_rises_on_vs_lower_bound_with_only_its_end_decrement_credited():
    """``_rises``: x short of its maximum leaves V above W, never below, so the end state's decrement is credited
    against the resolution (both states' errors), and the start's is not (V(rho_start) can lie above W_start by its
    whole error). A trial that realized 0.285 nats from a start whose error is 0.2 to an end whose error is 0.09, 0.085
    of it the end's decrement, was refused as a fall of 0.005 below the errors; V's lower bound rose by 0.08."""
    from sv_pgs.scale_mixture_ep import _rises, _State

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
    from sv_pgs.scale_mixture_ep import _halved_reach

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

    from sv_pgs.scale_mixture_ep import _trust_region_step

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
    shift = engine.log_scale(prior, coefficients)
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
    return engine.lattice_check(prior, hyperparameters, cavity, 1 << 24, 64), prior, hyperparameters, cavity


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
    assert not engine.lattice_check(*state, 1 << 24, 64, end).extend
    assert engine.lattice_check(*state, 1 << 24, 64, end + 1.0).extend


@pytest.mark.parametrize("scale", [30.0, 120.0, 600.0])
def test_no_mass_past_the_top_adds_more_than_the_check_allows(scale):
    """The gain the check states bounds that of every mixture of the density with one node past the top, and it is the slope
    toward the best of them."""
    check, prior, hyperparameters, cavity = _checked(lambda t: 0.5 * t, scale=scale)
    nodes = prior.log_variance_grid
    past = nodes[-1] + (nodes[1] - nodes[0]) * np.arange(1, nodes.shape[0])
    here = engine.tilted_moments(prior, hyperparameters, cavity, 1 << 24, np).log_normalizer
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
    moved, continued = engine.extended_lattice(prior, MixtureHyperparameters(coefficients, np.zeros(len(prior.smoothing_blocks))))
    wider = moved.log_variance_grid
    expected = shapes(wider)
    expected[1, wider > 3.5] = 0.0
    expected[2, wider > 2.0] = 6.0
    actual = class_log_density(moved, continued.coefficients)
    np.testing.assert_allclose(actual - actual[:, :1], expected - expected[:, :1], atol=1e-7)


def test_a_finite_log_variance_past_double_precision_keeps_its_finite_normalizer():
    # The audit's M18: at log v = 1000, P = 1, h = 0 the log normalizer is -1/2 log(1 + v P) = -500, not -inf.
    conditional, retained, ratio_retained, log_component, _signal = engine._kernel_terms(
        np.zeros((1, 1)), np.zeros(1), np.array([1000.0]), np.array([1.0]), np.array([0.0])
    )
    assert np.isfinite(log_component[0, 0]) and np.isclose(log_component[0, 0], -500.0, rtol=0.0, atol=1e-9)
    assert conditional[0, 0] == 1.0 and retained[0, 0] == 0.0 and ratio_retained[0, 0] == 1.0
    # With a shift the h^2 / (2P) term stays too.
    log_component = engine._kernel_terms(np.zeros((1, 1)), np.zeros(1), np.array([1000.0]), np.array([2.0]), np.array([3.0]))[3]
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
    for class_position, rows, terms in engine._class_terms(prior, coefficients, cavity, _WORKING_BYTES):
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
    from sv_pgs.scale_mixture_ep import _host_objective, _data_value, _kernel_chunks, class_log_density, log_scale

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
        prior = engine.without_annotations(prior)
    hyperparameters = _hyperparameters(prior, 52, log_smoothing=1.0)
    directions = np.eye(prior.coefficient_size)[:, [0, -1]]
    steps = {0: np.linspace(-1.0, 1.0, 7), 1: np.linspace(-0.5, 0.5, 5)}
    found = []
    for working_bytes in (1 << 14, 1 << 17, 1 << 20, 1 << 30):
        token = engine._STEP_CACHE.set({})
        try:
            objective = engine._data_objective(prior, hyperparameters.coefficients, cavity, working_bytes)
            value = engine._data_value(prior, hyperparameters.coefficients, cavity, working_bytes)
            lines = engine._lines(prior, hyperparameters.log_smoothing, hyperparameters.coefficients, directions, cavity, working_bytes)(steps)
        finally:
            engine._STEP_CACHE.reset(token)
        found.append(np.concatenate([[objective.value, value], objective.gradient, objective.hessian.ravel(), lines[0], lines[1]]))
    for other in found[1:]:
        np.testing.assert_array_equal(other, found[0])
    with pytest.raises(MemoryError, match="one piece of a sum .* of this machine's memory"):
        engine._data_value(prior, hyperparameters.coefficients, cavity, 1 << 10)


def _reference_variant_derivatives(prior, coefficients, cavity):
    """The derivatives of ``_variant_derivatives``' docstring from the dense components, two-pass centred."""
    from sv_pgs.scale_mixture_ep import _KernelRows, class_log_density, log_scale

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


def test_the_fused_variant_derivatives_are_the_dense_components_moments():
    """``_variant_derivatives``' fused host pass (``_derivative_rows``) against the moments formed densely from the
    components, with an annotation scale design."""
    from sv_pgs.scale_mixture_ep import _variant_derivatives

    prior, cavity = _problem(variant_count=60, seed=51, node_count=12)
    hyperparameters = _hyperparameters(prior, 52, log_smoothing=1.0)
    got = _variant_derivatives(prior, hyperparameters.coefficients, cavity, _WORKING_BYTES)
    expected, by_mean, by_second = _reference_variant_derivatives(prior, hyperparameters.coefficients, cavity)
    for name, values in expected.items():
        scale = float(np.max(np.abs(values)))
        np.testing.assert_allclose(getattr(got, name), values, rtol=1e-10, atol=1e-10 * scale, err_msg=name)
    np.testing.assert_allclose(got.mean_by_density, by_mean, rtol=1e-10, atol=1e-10 * float(np.max(np.abs(by_mean))))
    np.testing.assert_allclose(got.second_by_density, by_second, rtol=1e-10, atol=1e-10 * float(np.max(np.abs(by_second))))


def test_the_trust_radius_follows_the_models_measured_agreement():
    """``_next_radius``: a step that reached the radius goes to L / (2 e), e the model's measured relative error along
    it, where that is past doubling. An error >= 1/2 (measured, or the realized gain's resolution over the prediction)
    supports no longer step; a step short of the radius keeps it; a deviation within the gain's resolution doubles it;
    an undefined ratio (an unmeasured gain, or a prediction of no gain) keeps it."""
    from types import SimpleNamespace

    from sv_pgs.scale_mixture_ep import _next_radius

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
    from sv_pgs.scale_mixture_ep import _ratio_defined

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
    log_density = engine._log_normalized(log_density, axis=1)
    rows = 40
    log_scales = generator.normal(scale=2.0, size=rows)
    slopes = generator.normal(scale=3.0, size=rows)
    precision = np.exp(generator.normal(scale=2.0, size=rows))
    shift = generator.normal(scale=3.0, size=rows) * np.sqrt(precision)
    log_scales[:3] = [700.0, -760.0, 40.0]
    slopes[:3] = [0.0, 0.0, 30.0]
    precision[3], log_scales[3], slopes[3] = -0.9 * np.exp(-grid[-1]), 0.0, 0.0
    shift[4] = 1e4
    out = np.empty((rows, steps.shape[0]))
    assert not _moving_line_rows(log_density, log_scales, slopes, steps, grid, precision, shift, engine._LOST_BELOW, out)
    for row in range(rows):
        scales_at = log_scales[row] + slopes[row] * steps
        for position, scale in enumerate(scales_at):
            terms = _kernel_terms(log_density[position], np.array([scale]), grid, precision[row : row + 1], shift[row : row + 1])[3]
            expected = float(engine._log_sum_exp(terms, axis=1)[0])
            assert abs(out[row, position] - expected) <= 1e-13 * max(1.0, abs(expected)), (row, position, out[row, position], expected)
    improper = precision.copy()
    improper[5] = -2.0 * np.exp(-(log_scales[5] + grid[0]))
    assert _moving_line_rows(log_density, log_scales, np.zeros(rows), steps, grid, improper, shift, engine._LOST_BELOW, out)


def test_the_moving_rows_kernel_s_vector_exponential_is_exp_down_to_the_normal_range():
    # One node holds the density, so log Z is that node's own term, at every distance from the largest h^2 c / 2, 0 to 785 nats. A
    # limit of 0 keeps the linear sum also where the kernel would hand it to the exact form: the term is right or, below the normal
    # range, 0.
    nodes = np.linspace(-9.0, 4.0, 400)
    precision, shift = np.ones(1), np.full(1, 40.0)
    top = 0.5 * 40.0**2 / (1.0 + np.exp(-nodes[-1]))
    lost, out = 0, np.empty((1, 1))
    for node in range(nodes.shape[0]):
        alone = np.full((1, nodes.shape[0]), -np.inf)
        alone[0, node] = 0.0
        assert not _moving_line_rows(alone, np.zeros(1), np.zeros(1), np.zeros(1), nodes, precision, shift, 0.0, out)
        expected = float(_kernel_terms(alone[0], np.zeros(1), nodes, precision, shift)[3][0, node])
        if out[0, 0] == -np.inf:
            lost += 1
            assert expected - top <= np.log(np.finfo(np.float64).tiny) + 1.0
        else:
            assert abs(out[0, 0] - expected) <= 1e-13 * max(1.0, abs(expected)), (node, out[0, 0], expected)
    assert 0 < lost < nodes.shape[0]


def test_the_column_log_sums_are_the_sums_of_the_logs():
    # Running products flushed at the square root of the normal range: the sums of the logs to rounding, with factors
    # small enough to be logged alone, and the lost flag where a term is below the threshold.
    generator = np.random.default_rng(72)
    products = np.exp(generator.uniform(-20.0, 4.6, size=(5000, 17)))
    products[7, 3] = 1e-200
    products[8:40, 5] = 1e-150
    out = np.zeros(products.shape[1])
    assert not _column_log_sums(products, engine._LOST_BELOW, out)
    expected = np.log(products).sum(axis=0)
    np.testing.assert_allclose(out, expected, rtol=0.0, atol=64 * np.finfo(np.float64).eps * np.abs(np.log(products)).sum(axis=0).max())
    products[9, 2] = 1e-300
    assert _column_log_sums(products, engine._LOST_BELOW, np.zeros(products.shape[1]))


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
    log_density = engine._log_normalized(log_density, axis=0)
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
        log_normalizer[row], improper = engine._responses(
            0, log_density[None, :], np.exp(log_density)[None, :], grid, np.exp(grid), log_scales[row], precision[row], shift[row] ** 2,
            responsibility[row], np.empty(grid.shape[0]), firsts[row], seconds[row], thirds[row],
        )
        assert not improper
    terms = engine._KernelRows(log_scales, grid, precision, shift).components(log_density)
    for got, want in ((log_normalizer, terms.log_normalizer), (responsibility, terms.responsibility), (firsts, terms.first), (seconds, terms.second), (thirds, terms.third)):
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12 * float(np.max(np.abs(want))))


def test_a_state_is_itself_through_a_views_basis():
    # The hyper step returns x through its view's basis, x = K K'x, which moves its last bits: the outer loop's
    # zero-length test must read that as the state itself (its remainder then needs no trial), and a move of x or a
    # weight above half precision, or another edge, as a step.
    from sv_pgs.scale_mixture_ep import _same_point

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
    from sv_pgs.scale_mixture_ep import _inner_step_agreement, _next_radius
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


@pytest.mark.parametrize("move", [engine.halved_lattice, engine.extended_lattice])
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
    with engine.device_scope(xp):
        if available:
            chunk, budget = engine._derivative_chunk(capacity, 146, 1000)
            assert chunk >= 128 and (1000 + chunk - 1) // chunk < 10
            assert budget == capacity and not lease.live
        else:
            with pytest.raises(MemoryError, match="EB derivative chunk"):
                engine._derivative_chunk(capacity, 146, 1000)


def test_the_device_kernels_set_their_error_flag_atomically():
    """Every thread that finds an improper cavity sets its launch's one error flag; plain stores of the same value from
    many threads race in CUDA's memory model, so each kernel's is an atomic exchange. ``node_terms`` marks its caller's
    local variable, by a plain store: an atomic on a thread's own memory faults the device. Read from the kernels' source
    here: they run only on a device (``test_engine_kernels_cuda``)."""
    helpers, *kernels = engine.engine_kernels._SOURCE.split('extern "C" __global__ void ')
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
    row_bytes = engine.engine_kernels.derivative_row_bytes(146)
    with engine.device_scope(xp):
        assert engine._derivative_chunk(1 << 20, 146, 7)[0] == 7
        chunk, budget = engine._derivative_chunk(16 * row_bytes, 146, 1000)
        assert 1 < chunk < 128 and budget == 16 * row_bytes
        assert chunk * row_bytes < budget


@pytest.mark.parametrize("classes", [np.repeat([0, 1], 6), np.tile([0, 1], 6)], ids=["consecutive", "interleaved"])
@pytest.mark.parametrize("piece", [1, 1 << 25])
def test_the_moves_of_the_moments_are_the_same_in_tiles_of_any_size(monkeypatch: pytest.MonkeyPatch, classes: np.ndarray, piece: int) -> None:
    """Every variant once, with its own class's density derivatives and its row of the scale design, along each combination of the directions."""
    from types import SimpleNamespace

    generator = np.random.default_rng(6)
    by_density, design = generator.standard_normal((2, 12, 5)), generator.standard_normal((12, 3))
    fields = {name: generator.standard_normal(12) for name in engine._DERIVATIVE_FIELDS}
    derivatives = engine._VariantDerivatives(mean_by_density=by_density[0], second_by_density=by_density[1], **fields)
    prior = SimpleNamespace(
        class_rows=tuple(np.flatnonzero(classes == label) for label in (0, 1)), class_count=2, grid_size=5, density_size=10, scale_size=3, scale_design=design,
    )
    directions, combinations = generator.standard_normal((13, 4)), generator.standard_normal((4, 2))
    along = directions @ combinations
    of_class = along[:10].reshape(2, 5, 2)[classes]
    means, seconds = (
        np.einsum("jk,jks->js", values, of_class) + fields[name][:, None] * (design @ along[10:])
        for values, name in zip(by_density, ("mean_by_log_scale", "second_by_log_scale"))
    )
    found, seen = np.zeros((2, 12, 2)), np.zeros(12, dtype=int)
    monkeypatch.setattr(memory_broker, "HOST_PIECE_BYTES", piece)
    for rows, tile_means, tile_variances in derivatives.moves(prior, directions, _WORKING_BYTES, combinations):
        found[0][rows], found[1][rows] = tile_means, tile_variances
        seen[rows] += 1
    np.testing.assert_array_equal(seen, 1)
    np.testing.assert_allclose(found[0], means, atol=1e-13)
    np.testing.assert_allclose(found[1], seconds - 2.0 * fields["mean"][:, None] * means, atol=1e-13)


def test_checked_hyper_steps_compose_and_release_their_correction_without_cyclic_gc(monkeypatch):
    """Resolving V and tightening the weights keep each other's progress, but replacing a step leaves no recursive
    factory cycle holding its anchor, correction and derivative arrays until cyclic GC happens to run."""
    import gc
    from types import SimpleNamespace

    prior, cavity = _problem(variant_count=20, seed=91, node_count=9)
    correction = CurvatureCorrection()
    anchored = engine._anchored(prior, correction, np.zeros(prior.coefficient_map.shape[0]))
    reference = weakref.ref(correction)
    check = engine._Stationarity(
        gradient=np.zeros(1), error=np.zeros(1), curvature=np.eye(1), steps=np.ones(1), folds=np.zeros(1), gain=1.0, better=None,
    )
    evidence = SimpleNamespace(coefficients=np.zeros(prior.coefficient_size), value=2.0, error=1.0)
    refined = SimpleNamespace(coefficients=evidence.coefficients, value=3.0, error=0.25)
    monkeypatch.setattr(engine, "_stationarity", lambda *args: replace(check, gain=0.5))
    monkeypatch.setattr(engine, "_evidence", lambda *args: refined)
    monkeypatch.setattr(engine, "_corrected", lambda *args: refined)
    enabled = gc.isenabled()
    gc.disable()
    try:
        step = engine._checked_hyper_step(
            check, evidence, anchored, np.zeros(1), np.ones(1, dtype=bool), cavity, correction, _WORKING_BYTES,
            _EVIDENCE_TOLERANCE, np.eye(prior.coefficient_size), np.zeros(1), {},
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
    over the last reading. The step back from the second place falls for certain nowhere, so it is taken; it does not lower the
    weights' decrement, so it is undone, and the search ends at the second place with the gain that was measured there."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start = initial_hyperparameters(prior)
    count, size = len(prior.smoothing_blocks), start.coefficients.size
    here, checks = np.zeros(count), []

    def reading(value):
        return engine._Evidence(
            value=value, laplace_value=value, error=0.01, gradient=np.zeros(count), coefficients=start.coefficients, responses=np.zeros((size, count)),
            penalized_value=value, newton_decrement=0.0, magnitude=1.0, precision=np.eye(size), inner_decrement=0.0,
            effective_degrees=np.ones(count), inner_error=0.0, penalty_sizes=np.ones(count),
        )

    def stationarity(view, weights, *arguments):
        checks.append(weights.copy())
        assert len(checks) < 20, "the search goes round"
        towards = 0.5 if np.array_equal(weights, here) else -0.5
        return engine._Stationarity(
            gradient=np.full(count, towards), error=np.zeros(count), curvature=np.eye(count), steps=np.ones(count), folds=np.zeros(count),
            gain=1.0, better=None,
        )

    monkeypatch.setattr(engine, "_smoothing_bounds", lambda *arguments: [(-2.0, 2.0)] * count)
    monkeypatch.setattr(engine, "_maximize_evidence", lambda *arguments: (here.copy(), start.coefficients, reading(0.0), {}))
    monkeypatch.setattr(engine, "_stationarity", stationarity)
    monkeypatch.setattr(engine, "_certified_evidence", lambda *arguments: reading(1.0))
    monkeypatch.setattr(engine, "_evidence", lambda *arguments: None)
    monkeypatch.setattr(engine, "_corrected", lambda *arguments: reading(0.0))
    step = hyper_step(prior, start, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert len(checks) == 3 and step.stationarity_gain == 1.0
    np.testing.assert_array_equal(step.hyperparameters.log_smoothing, here + 0.5)


def test_a_closed_weight_is_promised_a_gain_where_the_evidence_of_a_quadratic_objective_has_one(monkeypatch):
    prior, cavity = _problem(variant_count=60, seed=39, node_count=12)
    count, mapping, rng = len(prior.smoothing_blocks), prior.coefficient_map, np.random.default_rng(5)
    root, pull = rng.standard_normal((mapping.shape[0], mapping.shape[0])), 10.0 * rng.standard_normal(mapping.shape[0])
    information = root @ root.T

    def quadratic(_prior, coefficients, *_rest):
        moved = information @ (mapping @ coefficients)
        value = float((pull - 0.5 * moved) @ (mapping @ coefficients))
        return engine._Objective(value=value, gradient=pull - moved, hessian=-information, magnitude=abs(value), rounding=0.0, outer=np.zeros(0))

    monkeypatch.setattr(engine, "_data_objective", quadratic)
    curvature, slope = mapping.T @ information @ mapping, mapping.T @ pull

    def evidence(infinite, log_weight):
        view, allowed = _restricted_prior(prior, infinite)
        weights = np.full(len(view.smoothing_blocks), log_weight)
        data, own, free = allowed.T @ curvature @ allowed, allowed.T @ slope, view.null_basis
        total = data + _penalty_matrix(view, weights)
        determinants = engine._penalty_determinant(view, weights)[0] - np.linalg.slogdet(total)[1] + np.linalg.slogdet(free.T @ data @ free)[1]
        return 0.5 * float(own @ np.linalg.solve(total, own) + determinants)

    every = frozenset(range(count))
    _view, allowed = _restricted_prior(prior, every)
    edge = allowed @ np.linalg.solve(allowed.T @ curvature @ allowed, allowed.T @ slope)
    lower, upper = np.full(count, -8.5), np.full(count, 12.0)
    promised = engine._promised_places(prior, upper, every, range(count), edge, cavity, _WORKING_BYTES, lower, upper, _EVIDENCE_TOLERANCE)
    assert len(promised) == count and any(promised)
    grid = np.linspace(-8.5, 12.0, 2051)
    for position, places in enumerate(promised):
        gains = np.array([evidence(every - {position}, log_weight) for log_weight in grid]) - evidence(every, 0.0)
        best = grid[np.argmax(gains)]
        assert all(np.interp(place, grid, gains) > 0.0 for place in places)
        assert gains.max() <= _EVIDENCE_TOLERANCE or min(abs(best - place) for place in (1.75, *places)) <= 1.0


def test_a_direction_that_only_rounding_curves_promises_nothing(monkeypatch):
    prior, cavity = _problem(variant_count=60, seed=39, node_count=12)
    size, count = prior.coefficient_map.shape[0], len(prior.smoothing_blocks)
    noise = np.random.default_rng(6).uniform(-1e-15, 1e-15, (size, size + 1))
    monkeypatch.setattr(engine, "_data_objective", lambda *_arguments: engine._Objective(
        value=0.0, gradient=noise[:, 0], hessian=noise[:, 1:] + noise[:, 1:].T, magnitude=0.0, rounding=0.0, outer=np.zeros(0),
    ))
    lower, upper = np.full(count, -8.0), np.full(count, 12.0)
    promised = engine._promised_places(
        prior, upper, frozenset(range(count)), range(count), np.zeros(prior.coefficient_size), cavity, _WORKING_BYTES, lower, upper, _EVIDENCE_TOLERANCE,
    )
    assert not any(promised)


def _stub_point(prior, cavity, **changes):
    """A fixed point for a stubbed engine: its cavity, and a posterior and mean nothing reads."""
    count = prior.variant_count
    point = FixedPoint(
        cavity=cavity, curvature=independent_curvature, mean=np.zeros(count), precision_norm=lambda direction: np.inf, effective_effects=0.0,
    )
    return replace(point, **changes)


def _stub_state(size, **changes):
    state = engine._State(
        value=0.0, rest=0.0, gradient=np.zeros(size), fixed_curvature=np.eye(size), correction=INDEPENDENT_EFFECTS, error=0.0, decrement=0.0,
    )
    return replace(state, **changes)


def _stub_step(hyperparameters, evidence, held=frozenset(), **changes):
    """A step with nothing left to gain, in which every weight at infinity but the ``held`` ones was tried and lost a nat."""
    closed = {int(position): (1, -1.0) for position in np.flatnonzero(hyperparameters.log_smoothing == np.inf) if position not in held}
    step = engine.HyperStep(
        hyperparameters=hyperparameters, evidence=evidence, smoothing_gradient=0.0, stationarity_steps=np.zeros(0), stationarity_errors=np.zeros(0),
        stationarity_gain=0.0, closed=closed,
    )
    return replace(step, **changes)


def _stub_newton(view, weights, coefficients, gradient, decrement, **changes):
    size = gradient.shape[0]
    newton = engine._NewtonB(
        view=view, allowed=np.eye(size), log_smoothing=weights, origin=coefficients, gradient=gradient, total=np.eye(size),
        eigenvectors=np.eye(size), eigenvalues=np.ones(size), definite=True, decrement=decrement,
    )
    return replace(newton, **changes)


def _stub_engine(monkeypatch, *, outer_state, hyper_step, newton, gradient=None):
    """The outer loop (``fit_hyperparameters``) on these in place of the engine's own evaluations, whose effects are independent."""
    monkeypatch.setattr(engine, "curvature_correction", lambda *arguments: INDEPENDENT_EFFECTS)
    monkeypatch.setattr(engine, "_outer_state", outer_state)
    monkeypatch.setattr(engine, "hyper_step", hyper_step)
    monkeypatch.setattr(engine, "_newton_b", newton)
    if gradient is not None:
        monkeypatch.setattr(engine, "_penalized_gradient", gradient)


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
        assert len(solved) <= engine.EB_STALL_TRIALS + 2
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
        monkeypatch.setattr(engine, "_cauchy_radius", lambda newton: 0.0 if fault == "zero radius" else np.nan)
    if fault in ("proposal", "resolution"):
        monkeypatch.setattr(engine, "_proposal", lambda *arguments: np.full(size, np.nan if fault == "proposal" else 0.0))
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
        assert len(solved) <= engine.EB_STALL_TRIALS + 2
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

    monkeypatch.setattr(engine, "EB_STALL_TRIALS", 3)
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


def _independent_effects(count: int, signals: int, size: float, seed: int):
    """(prior, cavity): ``signals`` effects of ``size`` standard errors among ``count`` independent variants."""
    rng = np.random.default_rng([count, signals, int(10 * size), seed])
    precision = rng.uniform(100.0, 800.0, count)
    effect = np.zeros(count)
    effect[:signals] = size * rng.choice([-1.0, 1.0], signals) / np.sqrt(precision[:signals])
    cavity = Cavity(precision=precision, shift=precision * effect + np.sqrt(precision) * rng.standard_normal(count))
    offset = np.zeros(count)
    nodes, floor, top = derived_lattice(cavity.precision, cavity.shift, offset, _LATTICE_TOLERANCE)
    prior = scale_mixture_prior(
        class_index=np.zeros(count, dtype=np.int64), log_variance_offset=offset, annotation_design=np.zeros((count, 0)), annotation_groups=(),
        nodes=nodes, floor=floor, top=top,
    )
    return prior, cavity


def _normal_means(prior, cavity):
    """The fixed points of independent effects, with the evidence's value: the data's own cavities, whatever the prior."""
    return lambda models: [replace(normal_means_point(prior, cavity, model, _WORKING_BYTES), evidence_offset=0.0) for model in models]


@pytest.mark.parametrize("count, signals, size, seed", [(60, 4, 5.0, 3), (150, 1, 5.0, 5), (60, 1, 4.0, 0), (60, 4, 4.0, 2)])
def test_a_search_started_just_beside_its_maximum_certifies(count, signals, size, seed):
    """x starts with a decrement of nine tenths of the tolerance, so it counts as polished a Newton step or two from its
    maximum. In the first two cases the step there gains a little more than the tolerance, within the start's own error. In
    the other two V has less than the tolerance to gain, but the step moves the effects' posterior mean past its budget
    along x's nearly flat direction."""
    prior, cavity = _independent_effects(count, signals, size, seed)
    fixed_points = _normal_means(prior, cavity)
    (fit,) = fit_hyperparameters(prior, [initial_hyperparameters(prior)], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    weights = fit.hyperparameters.log_smoothing
    assert fit.certified and np.all(weights == np.inf)
    view, allowed = _restricted_prior(prior, frozenset(range(weights.shape[0])))
    top = allowed.T @ fit.hyperparameters.coefficients
    finite = np.zeros(0)
    _value, _gradient, hessian = _penalized(view, _data_objective(view, top, cavity, _WORKING_BYTES), finite, _penalty_matrix(view, finite), top)
    curvatures, directions = np.linalg.eigh(-hessian)
    aside = np.sqrt(2.0 * 0.9 * _EVIDENCE_TOLERANCE / curvatures[0]) * directions[:, 0]
    for start in (top - aside, top + aside):
        (again,) = fit_hyperparameters(
            prior, [MixtureHyperparameters(coefficients=allowed @ start, log_smoothing=weights)], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE,
        )
        assert again.certified, again.refusal
        assert abs(again.step.evidence - fit.step.evidence) <= 2.0 * _EVIDENCE_TOLERANCE


@pytest.mark.parametrize("seed", [408, 412])
def test_a_search_goes_on_while_a_cheap_step_is_left(seed):
    """At seed 408 x's decrement was 1e-5, but its remaining move still changed V's determinants by 0.009, over the tolerance.
    At seed 412 the weight's last Newton step gained 0.006 between two values known to 0.005 each."""
    prior, cavity = annotated_problem(seed)
    (fit,) = fit_hyperparameters(prior, [initial_hyperparameters(prior)], _normal_means(prior, cavity), _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert fit.certified, fit.refusal


def test_an_error_that_is_not_xs_own_asks_for_no_polish(monkeypatch):
    """x is exactly at its maximum, and V's error there, over the tolerance, is the line integrals' alone: no polish lowers it,
    and the fit ends uncertified with that error left."""
    prior, cavity = _independent_effects(60, 1, 4.0, 0)
    start = initial_hyperparameters(prior)
    size = start.coefficients.size
    state = engine._State(
        value=0.0, rest=0.0, gradient=np.zeros(size), fixed_curvature=np.eye(size), correction=INDEPENDENT_EFFECTS,
        error=2.0 * _EVIDENCE_TOLERANCE, decrement=0.0,
    )
    step = engine.HyperStep(
        hyperparameters=start, evidence=0.0, evidence_error=0.0, smoothing_gradient=0.0, stationarity_steps=np.zeros(0),
        stationarity_errors=np.zeros(0), stationarity_gain=0.0,
    )

    def newton(view, weights, coefficients, *arguments):
        return engine._NewtonB(
            view=view, allowed=np.eye(size), log_smoothing=weights, origin=coefficients, gradient=np.zeros(size), total=np.eye(size),
            eigenvectors=np.eye(size), eigenvalues=np.ones(size), definite=True, decrement=0.0,
        )

    monkeypatch.setattr(engine, "_outer_state", lambda *arguments: state)
    monkeypatch.setattr(engine, "hyper_step", lambda *arguments, **keywords: step)
    monkeypatch.setattr(engine, "_newton_b", newton)
    (fit,) = fit_hyperparameters(prior, [start], _normal_means(prior, cavity), _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert not fit.certified and fit.remaining_gain == 2.0 * _EVIDENCE_TOLERANCE


def test_no_accepted_inner_step_lowers_the_evidence_of_one_effect_among_150_variants(monkeypatch):
    """One effect of five standard errors among 150 independent variants, from a start a tenth as wide as the estimates.
    Judged by the two ends' gradients alone, x took a step of length 165 that lost 4.06 nats, more than the start is
    below the maximum, and the fit had to climb back."""
    prior, cavity = _independent_effects(150, 1, 5.0, 6)
    start = initial_hyperparameters(prior, 0.1 * float(np.mean(np.square(cavity.shift / cavity.precision))))
    ends, rises = [], []

    def evidence(hyperparameters) -> float:
        finite = np.where(np.isfinite(hyperparameters.log_smoothing), hyperparameters.log_smoothing, -np.inf)
        value = _data_value(prior, hyperparameters.coefficients, cavity, _WORKING_BYTES)
        return value - _penalty_value(prior, finite, hyperparameters.coefficients)[0]

    def trial(newton, step, plain=engine._trial):
        ends[:] = plain(newton, np.zeros_like(step)), plain(newton, step)
        return ends[1]

    def log(line):
        if "inner step accepted" in line:
            rises.append(evidence(ends[1]) - evidence(ends[0]))

    monkeypatch.setattr(engine, "_trial", trial)
    monkeypatch.setattr(engine, "log", log)
    (fit,) = fit_hyperparameters(prior, [start], _normal_means(prior, cavity), _WORKING_BYTES, _EVIDENCE_TOLERANCE)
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
        assert len(targets) < 4 * engine.EB_STALL_TRIALS, "the search goes round"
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

    monkeypatch.setattr(engine, "_line_log_integrals", no_integral)
    slopes, errors = engine._correction_slopes(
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
    first, standardized, reached = int(np.flatnonzero(interior)[0]), engine._standardized, set()

    def folded(view, at, *arguments):
        length = float(at[first] - weights[first])
        reached.add(abs(length))
        return None if length > 1e-7 else standardized(view, at, *arguments)

    monkeypatch.setattr(engine, "_standardized", folded)
    slopes, errors = engine._correction_slopes(prior, weights, evidence, interior, cavity, _WORKING_BYTES, engine._coarse_targets(evidence, interior, _EVIDENCE_TOLERANCE))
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
    check = lambda: engine._stationarity(prior, weights, evidence, interior, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    resolved = check()
    solve = engine._evidence
    monkeypatch.setattr(engine, "_evidence", lambda *arguments: None if arguments[6] < _EVIDENCE_TOLERANCE else solve(*arguments))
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

    monkeypatch.setattr(engine, "_evidence", at_base)
    monkeypatch.setattr(engine, "_corrected", lambda view, weights, value, *arguments: value)
    monkeypatch.setattr(engine, "_full_gradient", lambda *arguments: (np.zeros(1), engine._laplace_gradient_error(evidence)))
    with pytest.raises(FloatingPointError, match="stationarity step is not finite"):
        engine._stationarity(None, np.zeros(1), evidence, np.ones(1, dtype=bool), None, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert len(calls) == 1


def test_an_ascent_above_the_datas_ceiling_ends_at_its_first_point_there(monkeypatch):
    # The local model's quadratic has no upper bound where its curvature is indefinite, and log Z has one: a point whose
    # objective is above it is refused, and so is every later one, so the ascent takes none beyond the first.
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start, mapping = initial_hyperparameters(prior), prior.coefficient_map
    outward = CurvatureCorrection(coefficient_map=mapping, matrix=-10.0 * mapping.T @ mapping)
    anchored = engine._anchored(prior, outward, np.zeros(mapping.shape[0]))
    ceiling, penalized, above = engine._data_ceiling(cavity) + _EVIDENCE_TOLERANCE, engine._penalized, []

    def recorded(*arguments):
        result = penalized(*arguments)
        if result[0] > ceiling:
            above.append(arguments[-1])
        return result

    monkeypatch.setattr(engine, "_penalized", recorded)
    weights = np.zeros(len(prior.smoothing_blocks))
    assert engine._evidence_once(anchored, weights, start.coefficients, cavity, outward, _WORKING_BYTES, _EVIDENCE_TOLERANCE) is None
    assert above and all(np.array_equal(point, above[0]) for point in above)


@pytest.mark.parametrize("search", ["coefficients", "weights"])
def test_a_nan_trust_radius_ends_the_local_ascent(monkeypatch, search):
    from types import SimpleNamespace

    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start = initial_hyperparameters(prior)

    def no_step(*arguments, **keywords):
        pytest.fail("a NaN radius must end the local ascent before a trust step")

    monkeypatch.setattr(engine, "_trust_region_step", no_step)
    if search == "coefficients":
        objective = SimpleNamespace(rounding=0.0)
        size = start.coefficients.size
        monkeypatch.setattr(engine, "_objective_ceiling", lambda *arguments: np.inf)
        monkeypatch.setattr(engine, "_data_objective", lambda *arguments: objective)
        monkeypatch.setattr(engine, "_penalized", lambda *arguments: (0.0, np.ones(size), -np.eye(size)))
        monkeypatch.setattr(np.linalg, "norm", lambda *arguments, **keywords: np.nan)
        coefficients, returned = engine._maximize_coefficients(prior, start.log_smoothing, start.coefficients, cavity, _WORKING_BYTES, 0.0)
        np.testing.assert_array_equal(coefficients, start.coefficients)
        assert returned is objective
    else:
        evidence = SimpleNamespace(gradient=np.full(1, np.nan), magnitude=1.0)
        weights, returned = engine._ascend_evidence(
            prior, np.zeros(1), evidence, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES,
            np.full(1, -np.inf), np.full(1, np.inf), _EVIDENCE_TOLERANCE,
        )
        np.testing.assert_array_equal(weights, np.zeros(1))
        assert returned is evidence


@pytest.mark.parametrize("certified", [True, False])
def test_a_climb_crosses_a_flat_stretch_and_ends_where_its_trials_fail(monkeypatch, certified):
    """V = .2 w - .001 w^2 / 2 has 20 nats to gain, and the first step .02: the climb goes on to the top. Where no trial is certified, it
    ends once no step inside the radius promises the tolerance: radius .2, then .05, and at .0125 at most .0025 nats."""
    from types import SimpleNamespace

    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    trials = []

    def at(weights):
        w = float(weights[0])
        return SimpleNamespace(
            value=0.2 * w - 0.0005 * w * w, gradient=np.array([0.2 - 0.001 * w]), magnitude=0.0, coefficients=np.zeros(1), responses=np.zeros((1, 1)),
        )

    def trial(view, weights, *arguments):
        trials.append(float(weights[0]))
        return at(weights) if certified else None

    monkeypatch.setattr(engine, "_certified_evidence", trial)
    weights, evidence = engine._ascend_evidence(
        prior, np.zeros(1), at(np.zeros(1)), cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, np.full(1, -1000.0), np.full(1, 1000.0), _EVIDENCE_TOLERANCE,
    )
    if certified:
        assert evidence.value > 20.0 - _EVIDENCE_TOLERANCE
    else:
        np.testing.assert_allclose(trials, [0.2, 0.05])
        assert weights[0] == 0.0


@pytest.mark.parametrize("first_release", [True, False])
def test_the_fits_plan_opens_one_weight_at_a_time(monkeypatch, first_release):
    """Every weight starts at infinity and V rises by a nat with each that is opened. The fit's plan returns with the first one open, which
    alone may move; a search of its own opens all."""
    from types import SimpleNamespace

    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start = initial_hyperparameters(prior)
    count, moved = len(prior.smoothing_blocks), []
    assert count > 1

    def edge(view, weights, infinite, *arguments, **keywords):
        allowed = engine._restricted_prior(prior, frozenset(infinite))[1]
        return allowed, SimpleNamespace(value=-float(len(infinite)), coefficients=np.zeros(allowed.shape[1]))

    def climb(view, weights, evidence, cavity, correction, working_bytes, lower, upper, *arguments):
        moved.append(int(np.count_nonzero(lower < upper)))
        return weights, evidence

    monkeypatch.setattr(engine, "_edge_evidence", edge)
    monkeypatch.setattr(engine, "_ascend_evidence", climb)
    weights, _, evidence, _ = engine._maximize_evidence(
        prior, np.full(count, np.inf), start.coefficients, cavity, INDEPENDENT_EFFECTS, _WORKING_BYTES, [(-2.0, 2.0)] * count, _EVIDENCE_TOLERANCE,
        first_release=first_release,
    )
    opened = 1 if first_release else count
    assert np.count_nonzero(np.isfinite(weights)) == opened and evidence.value == opened - count
    assert not first_release or max(moved) <= 1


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
        assert len(solved) <= engine.EB_STALL_TRIALS + 2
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
        monkeypatch.setattr(engine, "EB_STALL_TRIALS", 1)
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
        assert len(solved) <= engine.EB_STALL_TRIALS + 4
        return [_stub_point(prior, cavity)]

    def outer_state(view, hyperparameters, *arguments):
        return None if free(hyperparameters.log_smoothing) else state

    def step(view, hyperparameters, *arguments, held_edges=frozenset(), **keywords):
        # The release of block 0, until it is held (``refusals``); then the state itself.
        released = 0 not in held_edges and not free(hyperparameters.log_smoothing)
        weights = np.where(np.arange(blocks) == 0, 2.0, hyperparameters.log_smoothing) if released else hyperparameters.log_smoothing
        return _stub_step(replace(hyperparameters, log_smoothing=weights), 1.0 if released else 0.0, held_edges)

    def newton(view, weights, coefficients, *arguments):
        if not free(weights):
            return _stub_newton(view, weights, coefficients, np.zeros(size), 0.0)
        # At the freed weights B + S has a negative eigenvalue: the Newton decrement is infinite, the trust step's
        # predicted gain finite and positive, and the mode objective rises along it.
        eigenvalues = np.ones(size)
        eigenvalues[0] = -1.0
        return _stub_newton(view, weights, coefficients, np.ones(size), np.inf, total=np.diag(eigenvalues), eigenvalues=eigenvalues, definite=False)

    _stub_engine(monkeypatch, outer_state=outer_state, hyper_step=step, newton=newton, gradient=lambda *arguments: np.ones(size))
    monkeypatch.setattr(engine, "log", lines.append)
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


@pytest.mark.parametrize("ending", ["higher", "slow", "lower", "nowhere", "once", "left"])
def test_a_release_is_followed_to_where_v_has_a_value(monkeypatch, ending):
    """The first plan frees block 0. From its fixed point the penalized evidence rises along one direction of x, through places
    where V has no value. Ten units out, V is 2 nats above the state the release left, and the release stands; or a nat below it,
    though the penalized evidence rose all the way, and the release falls. Where the rise ends without a V the release is taken
    back, block 1 is still tried, and as V rises with it, block 0 is asked again there: it leads nowhere again, so the result names it and
    is not certified. Or (``once``) it has nothing to offer there: that answer stands in ``Course.tried``, the fit is certified by it, and
    ``Course.refused`` still says that it was released and put back. Where only the release's own fixed point had a V
    and the polish left it, that one is judged. It is followed as far where the fixed point stands during the first, short steps."""
    slow, ending = ending == "slow", "higher" if ending == "slow" else ending
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    initial = initial_hyperparameters(prior)
    start = replace(initial, log_smoothing=np.full(len(prior.smoothing_blocks), np.inf))
    size, names, lines = start.coefficients.size, [block.name for block in prior.smoothing_blocks], []

    def free(weights, block) -> bool:
        return bool(np.isfinite(weights[block]))

    def along(coefficients) -> float:
        return float(coefficients[0] - start.coefficients[0])

    def value(hyperparameters) -> float | None:
        if not free(hyperparameters.log_smoothing, 0):
            return 1.0 if free(hyperparameters.log_smoothing, 1) else 0.0
        out = along(hyperparameters.coefficients)
        if ending == "left":
            return 5.0 if out == 0.0 else None
        return {"higher": 2.0, "lower": -1.0}.get(ending) if out >= 10.0 else None

    def evidence(view, weights, coefficients, point, working_bytes) -> float:
        out = min(along(coefficients), 1.0 if ending == "left" else 10.0 if ending in ("nowhere", "once") else np.inf)
        return out + 0.5 * out * out

    def gradient(view, weights, coefficients, *arguments):
        # The slope of that rise, so the step length grows with the model's agreement: 1, 2, 4 and 8 units.
        return np.eye(size)[0] * (1.0 + along(coefficients))

    def outer_state(view, hyperparameters, *arguments):
        found = value(hyperparameters)
        if found is None:
            return None
        rough = ending == "left" and free(hyperparameters.log_smoothing, 0)
        return _stub_state(size, value=found, offset=0.0, polished=True, error=1.0 if rough else 0.0, decrement=0.4 if rough else 0.0)

    def step(view, hyperparameters, *arguments, held_edges=frozenset(), **keywords):
        weights = np.array(hyperparameters.log_smoothing, copy=True)
        for block, promised in ((0, 5.0 if ending == "left" else 2.0), (1, 1.0)):
            asked = not free(weights, block) and not (ending == "once" and free(weights, 1))
            if block not in held_edges and not free(weights, 0) and asked:
                weights[block] = 2.0
                return _stub_step(replace(hyperparameters, log_smoothing=weights), promised + (value(hyperparameters) or 0.0))
        found = value(hyperparameters)
        return _stub_step(hyperparameters, np.nan if found is None else found, held_edges)

    def newton(view, weights, coefficients, *arguments):
        slope, eigenvalues = np.zeros(size), np.ones(size)
        found = value(MixtureHyperparameters(coefficients=coefficients, log_smoothing=weights))
        if found is not None:
            slope[0] = 1.0 if ending == "left" and free(weights, 0) else 0.0
            return _stub_newton(view, weights, coefficients, slope, 0.4 * slope[0])
        slope[0], eigenvalues[0] = 1.0 + along(coefficients), -1.0
        return _stub_newton(view, weights, coefficients, slope, np.inf, total=np.diag(eigenvalues), eigenvalues=eigenvalues, definite=False)

    _stub_engine(monkeypatch, outer_state=outer_state, hyper_step=step, newton=newton, gradient=gradient)
    monkeypatch.setattr(engine, "_penalized_evidence", evidence)
    monkeypatch.setattr(engine, "log", lines.append)

    def fixed_points(hyperparameters):
        out = along(hyperparameters[0].coefficients)
        mean = np.full(prior.variant_count, 0.0 if slow and out < 5.0 else out)
        return [_stub_point(prior, cavity, mean=mean, precision_norm=lambda move: float(move @ move), evidence_offset=0.0)]

    course = engine.Course()
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE, [course])
    told = "\n".join(lines) + "\n" + fit.refusal
    weights, out = fit.hyperparameters.log_smoothing, along(fit.hyperparameters.coefficients)
    assert free(weights, 0) == (ending in ("higher", "left")), told
    assert free(weights, 1) == (ending in ("lower", "nowhere", "once")), told
    assert out == pytest.approx({"higher": 15.0}.get(ending, 0.0)), told
    assert (f"freeing {names[0]} led to a place where V has no certified value" in fit.refusal) == (ending == "nowhere"), told
    if ending in ("nowhere", "left"):
        assert not fit.certified, told
    if ending in ("higher", "once"):
        assert fit.certified, told
    assert (names[0] in course.refused) == (ending in ("lower", "nowhere", "once")), told
    if ending == "once":
        assert course.tried[names[0]] == (1, -1.0), told


@pytest.mark.parametrize("edge", [False, True], ids=["release", "edge"])
@pytest.mark.parametrize("promised, left", [(3.0, 3.0), (-0.9, 0.0)], ids=["gain", "loss"])
def test_a_refused_move_of_a_weight_that_nothing_judged_leaves_its_promise_open(monkeypatch, edge, promised, left):
    """The plan frees one penalty weight, or moves it to its edge, and nothing else has a gain. The move has no fixed
    point, so its promised gain was never measured: the fit ends where it stood, but uncertified, with that gain left. A
    promised loss takes nothing off, but a weight that stands at infinity without any value elsewhere is no certified one."""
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
        return _stub_step(replace(hyperparameters, log_smoothing=weights), promised if moves else 0.0, held_edges)

    _stub_engine(
        monkeypatch, outer_state=lambda *arguments: _stub_state(size, polished=True), hyper_step=step,
        newton=lambda view, weights, coefficients, *arguments: _stub_newton(view, weights, coefficients, np.zeros(size), 0.0),
    )
    course, names = engine.Course(), [block.name for block in prior.smoothing_blocks]
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE, [course])
    assert set(course.tried) == ({names[0]} if edge else set(names[1:])) and course.refused == (set() if edge else {names[0]})
    assert sum(moved) == 1 and fit.hyperparameters.log_smoothing[0] == first
    np.testing.assert_array_equal(fit.hyperparameters.coefficients, start.coefficients)
    assert fit.remaining_gain == left and fit.certified == (edge and left == 0.0)
    assert edge or left or f"{names[0]} (no trial gave a value)" in fit.refusal


def test_a_plan_after_a_refused_release_is_a_new_one(monkeypatch):
    """The first plan frees a penalty weight, which loses a nat at its own fixed point and is put back. The next plan, from
    the same state with that weight held, promises a nat by a move of x: it is tried. V is a nat higher where it leads, so the weight is
    asked again there, and the fit certifies once it has nothing to offer."""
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
        freed = (np.arange(start.log_smoothing.size) == 0) & (len(holds) == 1)
        moved = MixtureHyperparameters(coefficients=target if holds[-1] else hyperparameters.coefficients, log_smoothing=np.where(freed, 0.0, np.inf))
        return _stub_step(moved, 1.0, held_edges)

    monkeypatch.setattr(engine, "curvature_correction", lambda *arguments: INDEPENDENT_EFFECTS)
    monkeypatch.setattr(engine, "_outer_state", lambda _prior, hyperparameters, *arguments: engine._State(
        value=value(hyperparameters), rest=0.0, gradient=np.zeros(size), fixed_curvature=np.eye(size), correction=INDEPENDENT_EFFECTS, error=0.0, decrement=0.0,
        polished=True, offset=0.0,
    ))
    monkeypatch.setattr(engine, "hyper_step", step)
    monkeypatch.setattr(engine, "_newton_b", lambda view, weights, coefficients, *arguments: engine._NewtonB(
        view=view, allowed=np.eye(size), log_smoothing=weights, origin=coefficients, gradient=np.zeros(size), total=np.eye(size),
        eigenvectors=np.eye(size), eigenvalues=np.ones(size), definite=True, decrement=0.0,
    ))
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert fit.certified and holds == [False, True, True, False]
    np.testing.assert_array_equal(fit.hyperparameters.coefficients, target)
    np.testing.assert_array_equal(fit.hyperparameters.log_smoothing, start.log_smoothing)


@pytest.mark.parametrize("together, heights, ends", [
    (False, {(): 0.0, (0,): -1.0, (1,): 2.0, (0, 1): 3.0}, (0, 1)), (False, {(): 0.0, (0,): -1.0, (1,): 2.0, (0, 1): 3.0}, (0, 1)),
    (True, {(): 0.0, (0,): -1.0, (1,): 2.0, (0, 1): -1.0}, (1,)), (True, {(): 0.0, (0,): -1.0, (1,): 2.0, (0, 1): -1.0}, (1,)),
    (True, {(): 0.0, (0,): -1.0, (1,): 2.0, (0, 1): None}, (1,)),
], ids=["later", "later, unpolished", "together", "together, left closed", "together, left closed, no value"])
def test_what_a_taken_back_release_gained_answers_only_for_its_own_place_and_weight(monkeypatch, request, together, heights, ends):
    """Two weights at infinity, the others open. Later: the first one loses a nat and is put back, the second gains two, and with that one free the first gains a
    nat: what it lost before says nothing any more, also where x is not at its maximum when nothing else is left to gain. Together: both are
    freed at once and lose, though the second alone gains two, also where the search tries the first alone and just leaves it closed, and
    where the two together have no fixed point to judge them by."""
    unpolished, closes = "unpolished" in request.node.name, "left closed" in request.node.name
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start = replace(initial_hyperparameters(prior), log_smoothing=np.where(np.arange(len(prior.smoothing_blocks)) < 2, np.inf, 0.0))
    size, names, target = start.coefficients.size, [block.name for block in prior.smoothing_blocks], start.coefficients + 1.0

    def reached(hyperparameters) -> bool:
        return np.array_equal(hyperparameters.coefficients, target)

    def opened(hyperparameters) -> tuple[int, ...]:
        return tuple(block for block in (0, 1) if np.isfinite(hyperparameters.log_smoothing[block]))

    def height(hyperparameters) -> float:
        return heights[opened(hyperparameters)] + 0.5 * reached(hyperparameters)

    def fixed_points(models):
        return [None if heights[opened(model)] is None else _stub_point(prior, cavity, precision_norm=lambda direction: 0.0) for model in models]

    def step(_prior, hyperparameters, *arguments, held_edges, **keywords):
        weights = np.array(hyperparameters.log_smoothing, copy=True)
        free = [block for block in (0, 1) if weights[block] == np.inf and block not in held_edges]
        if closes and free == [0]:
            free = []
        weights[free if together else free[:1]] = 0.0
        if unpolished and not free and np.isfinite(weights[1]) and not reached(hyperparameters):
            return _stub_step(replace(hyperparameters, coefficients=target), height(hyperparameters) + 0.5, held_edges)
        return _stub_step(replace(hyperparameters, log_smoothing=weights), 9.0 if free else height(hyperparameters), held_edges)

    _stub_engine(
        monkeypatch, hyper_step=step, outer_state=lambda _prior, hyperparameters, *arguments: _stub_state(
            size, value=height(hyperparameters), polished=not reached(hyperparameters), offset=0.0),
        newton=lambda view, weights, coefficients, *arguments: _stub_newton(view, weights, coefficients, np.zeros(size), 0.0),
    )
    course = engine.Course()
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE, [course])
    assert fit.certified, fit.refusal
    assert tuple(np.flatnonzero(np.isfinite(fit.hyperparameters.log_smoothing[:2]))) == ends
    if together and not closes:
        assert course.tried[names[0]] == (1, -3.0)
    assert reached(fit.hyperparameters) == unpolished


def test_a_fit_that_cannot_try_a_weight_says_so(monkeypatch):
    """Nothing is left to gain with the weights at infinity held there, but x is not polished, and its model has no maximum to polish it to. The
    fit ends there at once, uncertified, with the names of the weights nobody tried."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start = replace(initial_hyperparameters(prior), log_smoothing=np.full(len(prior.smoothing_blocks), np.inf))
    size, solved = start.coefficients.size, []

    def newton(view, weights, coefficients, *arguments):
        eigenvalues = np.ones(size)
        eigenvalues[0] = -1.0
        return _stub_newton(view, weights, coefficients, np.ones(size), np.inf, total=np.diag(eigenvalues), eigenvalues=eigenvalues, definite=False)

    def fixed_points(models):
        solved.append(models)
        return [_stub_point(prior, cavity, precision_norm=lambda direction: 0.0) for _model in models]

    _stub_engine(
        monkeypatch, outer_state=lambda *arguments: _stub_state(size), newton=newton,
        hyper_step=lambda _prior, hyperparameters, *arguments, held_edges, **keywords: _stub_step(hyperparameters, 0.0, held_edges),
    )
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert not fit.certified and len(solved) == 1
    assert all(f"{block.name} (no trial gave a value)" in fit.refusal for block in prior.smoothing_blocks), fit.refusal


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
        return _stub_step(hyperparameters, planned[-1], stationarity_gain=1.0 if len(planned) == 1 else 0.0)

    monkeypatch.setattr(engine, "curvature_correction", lambda *arguments: INDEPENDENT_EFFECTS)
    monkeypatch.setattr(engine, "_outer_state", lambda _prior, _hyperparameters, point, *arguments: engine._State(
        value=value(point.cavity), rest=0.0, gradient=np.zeros(size), fixed_curvature=np.eye(size), correction=INDEPENDENT_EFFECTS, error=0.0, decrement=0.0,
        offset=point.evidence_offset,
    ))
    monkeypatch.setattr(engine, "hyper_step", step)
    monkeypatch.setattr(engine, "_newton_b", lambda view, weights, coefficients, *arguments: engine._NewtonB(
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
    monkeypatch.setattr(engine, "curvature_correction", lambda *arguments: INDEPENDENT_EFFECTS)
    monkeypatch.setattr(engine, "_outer_state", lambda _prior, hyperparameters, *arguments: None if stands(hyperparameters, start) else engine._State(
        value=0.0, rest=0.0, gradient=slope, fixed_curvature=np.eye(size), correction=INDEPENDENT_EFFECTS, error=0.0, decrement=0.0, offset=0.0,
    ))
    monkeypatch.setattr(engine, "hyper_step", lambda _prior, hyperparameters, *arguments, **keywords: _stub_step(
        placed if stands(hyperparameters, start) else hyperparameters, 0.0
    ))
    monkeypatch.setattr(engine, "_penalized_gradient", lambda *arguments: 0.5 * slope)
    monkeypatch.setattr(engine, "_newton_b", lambda view, weights, coefficients, *arguments: engine._NewtonB(
        view=view, allowed=np.eye(size), log_smoothing=weights, origin=coefficients, gradient=slope, total=np.eye(size),
        eigenvectors=np.eye(size), eigenvalues=np.ones(size), definite=True, decrement=0.5 * float(slope @ slope),
    ))
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert fit.certified and stands(fit.hyperparameters, placed) == (fall == 0.0) and (fit.halvings > 0) == (fall > 0.0)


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
    monkeypatch.setattr(engine, "_path_gain", lambda *arguments: (0.1, 0.0))
    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert fit.certified and fit.iterations == 1 and fit.fell == pytest.approx(2.998, abs=1e-12)


def _most_gained_by_opening_one(prior, cavity, fit, place_count):
    """The most V rises where one weight that ``fit`` left at infinity stands at one of ``place_count`` places over its range, the other weights held."""
    ends = fit.hyperparameters
    point = normal_means_point(prior, cavity, ends, _WORKING_BYTES)
    correction = curvature_correction(prior, ends.coefficients, cavity, point.curvature, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    bounds = _smoothing_bounds(prior, _data_objective(prior, ends.coefficients, cavity, _WORKING_BYTES))
    closed = frozenset(int(position) for position in np.flatnonzero(ends.log_smoothing == np.inf))
    starts = [ends.coefficients, initial_hyperparameters(prior).coefficients]

    def height(weights, infinite):
        found = engine._edge_evidence(prior, weights, infinite, starts, cavity, correction, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
        return -np.inf if found is None else found[1].value

    held, gains = height(ends.log_smoothing, closed), [-np.inf]
    for position in closed:
        for place in np.linspace(*bounds[position], place_count):
            weights = ends.log_smoothing.copy()
            weights[position] = place
            gains.append(height(weights, closed - {position}) - held)
    return max(gains)


def test_a_certified_fit_has_tried_every_weight_and_leaves_none_with_a_gain():
    """Normal means, whose fixed point is the tilted law itself. A plan holds every weight at infinity until x is at its maximum, and on some
    of these eight problems nothing is left to gain before that. The fit then goes on until a plan was free to release them."""

    def fixed_points(prior, cavity, hyperparameters):
        return [normal_means_point(prior, cavity, model, _WORKING_BYTES) for model in hyperparameters]

    certified = 0
    for seed in range(19, 27):
        prior, cavity = _problem(variant_count=150, seed=seed)
        course = engine.Course()
        (fit,) = fit_hyperparameters(
            prior, [initial_hyperparameters(prior)], partial(fixed_points, prior, cavity), _WORKING_BYTES, _EVIDENCE_TOLERANCE, [course],
        )
        left = {block.name for block, weight in zip(prior.smoothing_blocks, fit.hyperparameters.log_smoothing) if weight == np.inf}
        assert fit.certified or fit.refusal
        if fit.certified:
            certified += 1
            assert all(course.tried[name][0] > 0 and course.tried[name][1] <= _EVIDENCE_TOLERANCE for name in left), (seed, course.tried)
            assert _most_gained_by_opening_one(prior, cavity, fit, 9) <= 2.0 * _EVIDENCE_TOLERANCE, seed
    assert certified


def test_an_annotation_that_matters_is_never_left_out_of_a_certified_fit():
    """600 effects whose variance grows e^4-fold along the annotation. The annotated search starts where the one without it ended, and there
    nothing is left to gain but the annotation, which is worth more than ten nats. Certifying at once, or after a search that never tried it, was wrong."""
    from benchmarks.prior_study import unlinked

    (plain, prior), cavity, _effect, _variance = unlinked.problem(2.0, 1.0, 514)
    start = initial_hyperparameters(plain)
    for searched in (plain, prior):
        start = engine.embed_hyperparameters(plain, searched, start) if searched is prior else start
        (fit,) = fit_hyperparameters(searched, [start], partial(unlinked.fixed_points, searched, cavity), _WORKING_BYTES, _EVIDENCE_TOLERANCE)
        start = fit.hyperparameters
    assert np.isfinite(start.log_smoothing[-1]), fit.refusal or "certified without the annotation"
    # The effects share one variance along the annotation, so the density ends on one node, and V sees its roughness only near the edge.
    assert fit.certified, fit.refusal
    assert _most_gained_by_opening_one(prior, cavity, fit, 17) <= 2.0 * _EVIDENCE_TOLERANCE


def test_a_search_over_the_range_finds_a_rise_behind_a_fall():
    """The function falls from its lower end, where a search uphill stays, and rises to its maximum further on."""
    lowest, highest, tolerance = -0.4, 4.2, _EVIDENCE_TOLERANCE

    def function(place):
        bump = 5.0 * np.exp(-np.square((place - 3.0) / 0.8))
        return bump - 0.1 * place, -2.0 * (place - 3.0) / 0.64 * bump - 0.1

    def reached(search):
        asked, values = next(search), []
        while asked is not None:
            assert lowest <= asked <= highest
            values.append(function(asked))
            try:
                asked = search.send(values[-1])
            except StopIteration:
                asked = None
        return max(values)[0]

    best = max(function(place)[0] for place in np.linspace(lowest, highest, 100_001))
    assert reached(engine._uphill(lowest, lowest, highest, 0.35, tolerance)) < best - 1.0
    assert reached(engine._over_range(lowest, highest, 0.7, tolerance)) >= best - tolerance


@pytest.mark.parametrize("share", [0.05, 1.0], ids=["few effects", "one variance"])
def test_the_first_stage_widens_its_density_where_that_has_more_evidence(share):
    """600 independent effects, 5% of them not zero, or all from one normal. The evidence over a log-normal's place and width is known at
    every pair. The first stage ends no lower than any width one spacing wide or more with its own mean; with few effects that is nats above
    the best single variance, where V has no value: the evidence curves upwards along the width there. At what is returned V has one. Every
    fixed point is asked for from the highest before it, and the oracle is left at the one returned."""
    generator = np.random.default_rng(31)
    count, precision = 600, 200.0
    effects = np.where(generator.random(count) < share, generator.normal(0.0, 0.05 / np.sqrt(share), count), 0.0)
    cavity = Cavity(precision=np.full(count, precision), shift=precision * effects + np.sqrt(precision) * generator.standard_normal(count))
    nodes = np.linspace(np.log(1e-6), np.log(4.0), 40)
    prior = scale_mixture_prior(
        class_index=np.zeros(count, np.int64), log_variance_offset=np.zeros(count), annotation_design=np.zeros((count, 0)), annotation_groups=(),
        nodes=nodes, floor=nodes[0] - 1.0, top=nodes[-1],
    )
    spacing = float(nodes[1] - nodes[0])
    solved, oracle_at = [], [None]

    def value(model):
        return engine._data_value(prior, model.coefficients, cavity, _WORKING_BYTES)

    def points(models):
        (model,) = models
        assert not solved or value(oracle_at[0]) == max(solved)
        solved.append(value(model))
        oracle_at[0] = model
        return [replace(normal_means_point(prior, cavity, model, _WORKING_BYTES), evidence_offset=0.0, restore=lambda: oracle_at.__setitem__(0, model))]

    def evidence(centre, width):
        return value(engine.log_normal_hyperparameters(prior, centre, width))

    def state(model):
        point = replace(normal_means_point(prior, cavity, model, _WORKING_BYTES), evidence_offset=0.0)
        return engine._outer_state(prior, model, point, INDEPENDENT_EFFECTS, _WORKING_BYTES, _EVIDENCE_TOLERANCE)

    (found,) = engine.fit_place(prior, [0.0025], points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert oracle_at[0] is found
    square, linear, _constant = np.polyfit(nodes, class_log_density(prior, found.coefficients)[0], 2)
    width = (-2.0 * square) ** -0.5
    mean, reached = linear * width * width + 0.5 * width * width, value(found)
    places = np.arange(nodes[0], nodes[-1], 0.1 * spacing)
    singles = [evidence(place, spacing) for place in places]
    widths = np.geomspace(spacing, nodes[-1] - nodes[0], 60)
    assert width >= spacing * (1.0 - 1e-6)
    assert reached >= max(evidence(mean - 0.5 * wide * wide, wide) for wide in widths) - 2.0 * _EVIDENCE_TOLERANCE
    assert reached >= max(singles) - 2.0 * _EVIDENCE_TOLERANCE
    if share < 1.0:
        assert width > 2.0 * spacing and reached > max(singles) + 1.0
        assert state(engine.log_normal_hyperparameters(prior, float(places[int(np.argmax(singles))]), spacing)) is None
        assert state(found) is not None
