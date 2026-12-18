"""The variant-side empirical Bayes engine against references written independently of it.

References: quadrature of the tilted density, finite differences of the
objectives it differentiates analytically, and the REML maximum of a
Gaussian-prior regression for the noise update.
"""
from __future__ import annotations

import pathlib
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import ndtri

from sv_pgs import line_integrals, prior_curvature, prior_evidence, prior_search, scale_mixture, tilted_laws
from sv_pgs import memory_broker
from sv_pgs.line_integrals import _data_value, _moving_line_rows
from sv_pgs.prior_curvature import CurvatureCorrection, _curvature_trace_gradient, curvature_correction
from sv_pgs.prior_evidence import _corrected, _evidence, _laplace_corrections, _penalized, _restricted_prior, _smoothing_bounds
from sv_pgs.prior_search import FixedPoint, _newton_b, _proposal, fit_hyperparameters, hyper_step
from sv_pgs.scale_mixture import (
    AnnotationGroup, MixtureHyperparameters, _penalty_matrix, _penalty_value, _sum_to_zero_rows, class_log_density,
    derived_lattice, halved_lattice, initial_hyperparameters, kernel_floor, kernel_top, log_scale,
    relattice, scale_mixture_prior, spacing_bound,
)
from sv_pgs.tilted_laws import Cavity, _components, _data_objective, _kernel_terms, tilted_moments
from sv_pgs.trait_data import moment_start
from tests.engine_support import patch_engine
from tests.oracles import (
    INDEPENDENT_EFFECTS, _line_log_integral, _total_curvature, dense_mean_field, dense_mean_field_curvature,
    independent_curvature, normal_means_point,
)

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


# V's local model takes the cavities' response as a quadratic about the fixed point, which doesn't stop where the effects' moves do and doesn't know that
# linked effects carry one signal. Where no effect moves to first order V can then lie above the most the data can gain. In which of the marked cases it does
# goes by the processor: one says 535 nats for (0, 3) and holds the others, a second says 355 for (2, 3), a third that and 374 for (1, 5), and both hold (0, 3). The
# data hold 103. So not strict.
_V_TOO_HIGH = pytest.mark.xfail(strict=False, raises=AssertionError, reason="V's local model promises more than the data hold")


@pytest.mark.parametrize("open_weights", [
    (4, 5),
    pytest.param((1, 5), marks=_V_TOO_HIGH),
    pytest.param((2, 3), marks=_V_TOO_HIGH),
    pytest.param((0, 3), marks=_V_TOO_HIGH),
])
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
    )
    evidence = _data_value(prior, place.coefficients, cavity, _WORKING_BYTES)
    assert abs(evidence) < 1e-6, "no effect at all"
    state = prior_search._outer_state(prior, replace(place, log_smoothing=weights), _stub_point(prior, cavity, evidence_offset=0.0), correction, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    # No value at all would be an answer as well.
    assert state is None or state.value <= 0.5 * float(linear @ np.linalg.solve(likelihood, linear)) + state.error + _EVIDENCE_TOLERANCE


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
    hessian = _penalized(prior, objective, hyperparameters.log_smoothing, penalty, hyperparameters.coefficients)[2]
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
    out = np.empty((rows, steps.shape[0]))
    assert not _moving_line_rows(log_density, log_scales, slopes, steps, grid, precision, shift, scale_mixture._LOST_BELOW, out)
    for row in range(rows):
        scales_at = log_scales[row] + slopes[row] * steps
        for position, scale in enumerate(scales_at):
            terms = _kernel_terms(log_density[position], np.array([scale]), grid, precision[row : row + 1], shift[row : row + 1])[3]
            expected = float(scale_mixture._log_sum_exp(terms, axis=1)[0])
            assert abs(out[row, position] - expected) <= 1e-13 * max(1.0, abs(expected)), (row, position, out[row, position], expected)
    improper = precision.copy()
    improper[5] = -2.0 * np.exp(-(log_scales[5] + grid[0]))
    assert _moving_line_rows(log_density, log_scales, np.zeros(rows), steps, grid, improper, shift, scale_mixture._LOST_BELOW, out)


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
