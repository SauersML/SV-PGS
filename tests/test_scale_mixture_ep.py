"""The variant-side EP-EB engine against references written independently of it.

References: quadrature of the tilted density, finite differences of the
objectives it differentiates analytically, and the REML maximum of a
Gaussian-prior regression for the noise update.
"""
from __future__ import annotations

import pathlib
import weakref
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

import sv_pgs.scale_mixture_ep as engine
import sv_pgs.tilted_moments as tilted
from sv_pgs.empirical_bayes import EB_STALL_TRIALS, FixedPoint, _state, _WorkingModel, fit_hyperparameters
from sv_pgs.prior_curvature import GaussianPosterior, TotalCurvature
from sv_pgs.scale_mixture_ep import (
    _sum_to_zero_rows,
    AnnotationGroup,
    Cavity,
    MixtureHyperparameters,
    class_log_density,
    derived_lattice,
    halved_lattice,
    relattice,
    initial_hyperparameters,
    moment_start,
    kernel_floor,
    kernel_top,
    log_scale,
    prior_second_moment,
    roughness_factor,
    scale_mixture_prior,
    spacing_bound,
)
from sv_pgs.tilted_moments import (
    _components,
    _data_objective,
    _curvature_trace_gradient,
    _data_value,
    _kernel_terms,
    moment_matched_prior_sites,
    noise_gain,
    noise_variance,
    site_targets,
    tilted_cumulants,
    tilted_moments,
)
from tests.oracles import (
    _total_curvature,
    cavities,
    diagonal_posterior,
    laplace_evidence,
    normal_means,
    normal_means_fit,
    quadrature_majorant_ratio,
)

_WORKING_BYTES = 1 << 20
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


def test_tilted_moments_match_quadrature_of_the_mixture_times_the_cavity():
    prior, cavity = _problem(variant_count=12, seed=1, node_count=9)
    hyperparameters = _hyperparameters(prior, 2)
    assert_tilted_moments_match_quadrature(prior, hyperparameters, cavity, tilted_moments(prior, hyperparameters, cavity, _WORKING_BYTES))


def test_a_site_update_gives_a_one_variant_posterior_the_exact_tilted_moments():
    prior, cavity = _problem(variant_count=30, seed=3, node_count=11)
    hyperparameters = _hyperparameters(prior, 4)
    old_precision, old_shift = moment_matched_prior_sites(prior, hyperparameters)
    # Orthogonal design: q's marginal is the likelihood times the site, so the cavity is the likelihood.
    posterior_variance = 1.0 / (cavity.precision + old_precision)
    posterior_mean = (cavity.shift + old_shift) * posterior_variance
    recovered = cavities(posterior_mean, posterior_variance, old_precision, old_shift)
    np.testing.assert_allclose(recovered.precision, cavity.precision, rtol=1e-12)
    np.testing.assert_allclose(recovered.shift, cavity.shift, rtol=1e-12)
    moments = tilted_moments(prior, hyperparameters, recovered, _WORKING_BYTES)
    new_precision, new_shift = site_targets(moments, recovered)
    variance = 1.0 / (cavity.precision + new_precision)
    np.testing.assert_allclose((cavity.shift + new_shift) * variance, moments.mean, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(variance, moments.variance, rtol=1e-10)


def test_moment_matched_prior_sites_carry_the_prior_second_moment():
    prior, _cavity = _problem(variant_count=20, seed=5, node_count=7)
    hyperparameters = _hyperparameters(prior, 6)
    precision, shift = moment_matched_prior_sites(prior, hyperparameters)
    weights = np.exp(class_log_density(prior, hyperparameters.coefficients))
    scales = np.exp(log_scale(prior, hyperparameters.coefficients))
    expected = scales * (weights[prior.class_index] @ np.exp(prior.log_variance_grid))
    np.testing.assert_allclose(prior_second_moment(prior, hyperparameters), expected, rtol=1e-12)
    np.testing.assert_allclose(precision, 1.0 / expected, rtol=1e-12)
    np.testing.assert_array_equal(shift, 0.0)


@pytest.mark.parametrize("offset_group_count", [0, 3])
def test_the_objectives_gradient_and_hessian_match_finite_differences(offset_group_count):
    prior, cavity = _problem(variant_count=25, seed=9, node_count=8, offset_group_count=offset_group_count)
    hyperparameters = _hyperparameters(prior, 10)
    coefficients, mapping = hyperparameters.coefficients, prior.coefficient_map

    def evaluate(point):
        objective = _data_objective(prior, point, cavity, _WORKING_BYTES)
        return objective.value, mapping.T @ objective.gradient, mapping.T @ objective.hessian @ mapping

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
    # review-mathbugs L-0: the natural end conditions were scalars for a spline over C classes, which scipy accepted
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


def test_the_fit_does_not_depend_on_the_lattice_spacing():
    prior, cavity = _problem(variant_count=150, seed=19)
    coarse = normal_means_fit(prior, initial_hyperparameters(prior), cavity, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    finer, start = halved_lattice(prior, coarse.hyperparameters)
    # At the same hyperparameters the two lattices are quadratures of one model with the same floor: the spacing bound
    # holds the trapezoid error of sum_j log Z_j to the tolerance the lattice is built to on each, so the two sums
    # agree to twice it. (Two separate fits agree only as far as V, flat to the tolerance at its maximum, determines
    # the hyperparameters, so their means are not compared.)
    coarse_moments = tilted_moments(prior, coarse.hyperparameters, cavity, _WORKING_BYTES)
    transferred_moments = tilted_moments(finer, start, cavity, _WORKING_BYTES)
    assert abs(float(np.sum(transferred_moments.log_normalizer - coarse_moments.log_normalizer))) <= 2.0 * _LATTICE_TOLERANCE
    # This fixture's refitted evidence agrees across the grids within the numerical tolerance.
    fine = normal_means_fit(finer, start, cavity, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    np.testing.assert_allclose(fine.evidence, coarse.evidence, atol=2.0 * _EVIDENCE_TOLERANCE)


def test_noise_update_reaches_the_reml_variance_of_a_gaussian_prior_regression():
    generator = np.random.default_rng(21)
    sample_count, variant_count = 150, 20
    genotypes = generator.standard_normal((sample_count, variant_count))
    covariates = np.column_stack([np.ones(sample_count), generator.standard_normal(sample_count)])
    site_precision = generator.uniform(2.0, 20.0, variant_count)
    targets = covariates @ np.array([1.0, -0.5]) + genotypes @ (generator.standard_normal(variant_count) / np.sqrt(site_precision))
    targets += 0.8 * generator.standard_normal(sample_count)
    projector = np.eye(sample_count) - covariates @ np.linalg.solve(covariates.T @ covariates, covariates.T)

    def negative_reml(log_variance: float) -> float:
        covariance = np.exp(log_variance) * np.eye(sample_count) + genotypes @ (genotypes.T / site_precision[:, None])
        inverse = np.linalg.inv(covariance)
        cross = covariates.T @ inverse @ covariates
        residual_projector = inverse - inverse @ covariates @ np.linalg.solve(cross, covariates.T @ inverse)
        return 0.5 * (np.linalg.slogdet(covariance)[1] + np.linalg.slogdet(cross)[1] + targets @ residual_projector @ targets)

    expected = np.exp(minimize_scalar(negative_reml, bounds=(-6.0, 3.0), method="bounded", options={"xatol": 1e-12}).x)
    variance = 1.0
    for _iteration in range(200):
        precision = genotypes.T @ projector @ genotypes / variance + np.diag(site_precision)
        covariance = np.linalg.inv(precision)
        mean = covariance @ (genotypes.T @ projector @ targets) / variance
        residual = projector @ (targets - genotypes @ mean)
        variance = noise_variance(
            residual_sum_of_squares=float(residual @ residual),
            sample_count=sample_count,
            covariate_count=covariates.shape[1],
            site_precision=site_precision,
            posterior_variance=np.diag(covariance),
            noise=variance,
        )
    # The reference maximizer is located to half of double precision in log variance.
    np.testing.assert_allclose(variance, expected, rtol=1e-6)


def test_the_noise_update_is_positive_and_its_gain_nonnegative_where_effects_outnumber_samples():
    # gamma near p = 400 exceeds n - k = 290: the MacKay form has no solution there, the stationarity form does.
    site_precision = np.full(400, 1e-8)
    posterior_variance = np.full(400, 1e-3)
    updated = noise_variance(
        residual_sum_of_squares=100.0, sample_count=300, covariate_count=10, site_precision=site_precision,
        posterior_variance=posterior_variance, noise=0.5,
    )
    assert updated > 0.0
    for ratio in (1e-3, 0.5, 1.0, 2.0, 1e3):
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


def test_tilted_cumulants_are_the_shift_derivatives_of_log_z():
    # kappa_n = d^n log Z_j / d h_j^n at the cavity: central differences of the tilted mean (kappa_1) in the shift.
    prior, cavity = _problem(variant_count=12, seed=1, node_count=9)
    hyperparameters = _hyperparameters(prior, 2)
    third, fourth = tilted_cumulants(prior, hyperparameters, cavity, _WORKING_BYTES)

    def variance_at(shift):
        return tilted_moments(prior, hyperparameters, Cavity(precision=cavity.precision, shift=shift), _WORKING_BYTES).variance

    step = 1e-3 * (1.0 + np.abs(cavity.shift))
    numeric_third = (variance_at(cavity.shift + step) - variance_at(cavity.shift - step)) / (2.0 * step)
    numeric_fourth = (variance_at(cavity.shift + step) - 2.0 * variance_at(cavity.shift) + variance_at(cavity.shift - step)) / np.square(step)
    np.testing.assert_allclose(third, numeric_third, rtol=1e-5, atol=1e-10)
    np.testing.assert_allclose(fourth, numeric_fourth, rtol=1e-3, atol=1e-8)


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


def _annotated_problem(seed: int):
    """One class, ten nodes and one annotation column that scales the effects (verify-engine's finding-3 case)."""
    generator = np.random.default_rng(seed)
    variant_count = 80
    nodes = np.linspace(np.log(1e-5), np.log(1.0), 10)
    position = generator.uniform(-1.0, 1.0, variant_count)
    offset = np.log(generator.uniform(0.2, 1.0, variant_count))
    prior = scale_mixture_prior(
        class_index=np.zeros(variant_count, np.int64), log_variance_offset=offset, annotation_design=position[:, None],
        annotation_groups=(AnnotationGroup(columns=np.array([0]), penalty=np.eye(1)),), nodes=nodes, floor=nodes[0] - 1.0, top=nodes[-1],
    )
    precision = generator.uniform(50.0, 400.0, variant_count)
    effect = np.where(generator.random(variant_count) < 0.4, generator.normal(0.0, 0.25, variant_count), 0.0) * np.exp(0.5 * position)
    shift = precision * (effect + generator.standard_normal(variant_count) / np.sqrt(precision))
    return prior, Cavity(precision=precision, shift=shift)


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
    models = []
    for model, coefficients in ((prior, hyperparameters.coefficients), (rotated, rotation.T @ hyperparameters.coefficients)):
        at = MixtureHyperparameters(coefficients, hyperparameters.log_smoothing)
        state = _state(model, at, normal_means(model, cavity, _WORKING_BYTES)([at])[0], _WORKING_BYTES, _EVIDENCE_TOLERANCE)
        models.append(_WorkingModel(model, state, np.eye(model.coefficient_size), _WORKING_BYTES).fit(hyperparameters.log_smoothing))
    original, transformed = models
    np.testing.assert_allclose(transformed.value, original.value, rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(transformed.gradient, original.gradient, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(rotation @ transformed.coordinates, original.coordinates, rtol=0.0, atol=1e-6)
    means = [
        tilted_moments(model, MixtureHyperparameters(fit.coordinates, hyperparameters.log_smoothing), cavity, _WORKING_BYTES).mean
        for model, fit in ((prior, original), (rotated, transformed))
    ]
    np.testing.assert_allclose(means[1], means[0], rtol=1e-8, atol=1e-12)


def _dense_ep(prior, coefficients, likelihood_precision, linear_term, sites):
    """Damped parallel EP on the dense Gaussian likelihood exp(-b' Lambda b / 2 + l' b), run to machine precision."""
    site_precision, site_shift = (np.array(part, copy=True) for part in sites)
    hyperparameters = MixtureHyperparameters(coefficients, np.zeros(len(prior.smoothing_blocks)))
    for _sweep in range(20000):
        covariance = np.linalg.inv(likelihood_precision + np.diag(site_precision))
        mean = covariance @ (linear_term + site_shift)
        cavity = cavities(mean, np.diag(covariance).copy(), site_precision, site_shift)
        target_precision, target_shift = site_targets(tilted_moments(prior, hyperparameters, cavity, _WORKING_BYTES), cavity)
        change = max(np.max(np.abs(target_precision - site_precision) / (1.0 + np.abs(site_precision))), np.max(np.abs(target_shift - site_shift) / (1.0 + np.abs(site_shift))))
        site_precision += 0.5 * (target_precision - site_precision)
        site_shift += 0.5 * (target_shift - site_shift)
        # The finite-difference derivative divides gradient error by 1e-5. A transient
        # stall below sqrt(eps) is not precise enough for this reference calculation.
        if change < 1e-14:
            return (site_precision, site_shift), covariance, cavity
    raise AssertionError("dense EP did not converge")


def test_total_curvature_matches_ep_resolved_differences_of_the_evidence_gradient():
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
    start = moment_matched_prior_sites(prior, MixtureHyperparameters(coefficients, np.zeros(len(prior.smoothing_blocks))))
    sites, covariance, cavity = _dense_ep(prior, coefficients, likelihood_precision, linear_term, start)
    posterior = GaussianPosterior(
        solve=lambda right, _relative_tolerance: covariance @ right, variance_jvp=lambda weights: -np.einsum("jk,kr,kj->jr", covariance, weights, covariance)
    )
    analytic = _total_curvature(prior, coefficients, cavity, posterior, _WORKING_BYTES, 1e-13)
    mapping = prior.coefficient_map

    def evidence_gradient(point):
        _sites, _covariance, point_cavity = _dense_ep(prior, point, likelihood_precision, linear_term, sites)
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

    # A posterior that solves the linear response exactly gives the same B as GMRES.
    squared = np.square(covariance)

    def linear_response(left, right, diagonal, weight, right_hand):
        matrix = np.eye(variant_count) - (np.eye(variant_count) - weight[:, None] * squared) @ (left[:, None] * covariance * right[None, :] + np.diag(diagonal))
        return np.linalg.solve(matrix, right_hand)

    exact = _total_curvature(prior, coefficients, cavity, replace(posterior, linear_response=linear_response), _WORKING_BYTES, 1e-13)
    np.testing.assert_allclose(exact, analytic, rtol=1e-9, atol=1e-9 * float(np.max(np.abs(analytic))))

    # B is solved only on the directions asked for: first two, then the rest; on each it is the whole matrix's restriction.
    lazy = TotalCurvature(prior, coefficients, cavity, posterior, _WORKING_BYTES, 1e-13 * coefficients.shape[0], -_data_objective(prior, coefficients, cavity, _WORKING_BYTES).hessian)
    scale = float(np.max(np.abs(analytic)))
    np.testing.assert_allclose(lazy.on(prior.null_basis), prior.null_basis.T @ analytic @ prior.null_basis, rtol=1e-8, atol=1e-8 * scale)
    assert lazy._basis.shape[1] == 2
    np.testing.assert_allclose(lazy.on(np.eye(coefficients.shape[0])), analytic, rtol=1e-8, atol=1e-8 * scale)
    assert lazy._basis.shape[1] == coefficients.shape[0]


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
        points = []
        for model in hyperparameters:
            moments = tilted_moments(prior, model, cavity, _WORKING_BYTES)
            points.append(FixedPoint(
                cavity=cavity, posterior=diagonal_posterior(moments.variance), mean=moments.mean,
                precision_norm=lambda direction, variance=moments.variance: float(np.sum(np.square(direction) / variance)),
                effective_effects=float(np.sum(cavity.precision * moments.variance)),
            ))
        return points

    (fit,) = fit_hyperparameters(prior, [initial_hyperparameters(prior)], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert fit.unresolved >= 1 and len(calls) > 2 and fit.certified
    # The oracle's last fixed point is the returned model's own (review-mathbugs E1).
    np.testing.assert_array_equal(solved[-1], fit.hyperparameters.coefficients)
    assert fit.remaining_gain <= _EVIDENCE_TOLERANCE
    assert fit.prediction_move <= fit.prediction_tolerance


def test_the_prediction_check_holds_each_block_to_its_own_budget():
    # Two independently scored blocks share x: each is held to its own KL budget (fit-api P1). Normal means, as in the
    # refusal test; with block 0's metric inflated past any budget, no step that moves its mean can certify.
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    halves = (slice(0, 30), slice(30, 60))

    def fixed_points(hyperparameters, inflation):
        points = []
        for model in hyperparameters:
            moments = tilted_moments(prior, model, cavity, _WORKING_BYTES)
            variance = moments.variance

            def norm(direction, variance=variance):
                moves = np.array([float(np.sum(np.square(direction[part]) / variance[part])) for part in halves])
                moves[0] *= inflation
                return moves

            effective = np.array([float(np.sum(cavity.precision[part] * variance[part])) for part in halves])
            points.append(FixedPoint(cavity=cavity, posterior=diagonal_posterior(variance), mean=moments.mean, precision_norm=norm, effective_effects=effective))
        return points

    (fit,) = fit_hyperparameters(prior, [initial_hyperparameters(prior)], lambda h: fixed_points(h, 1.0), _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert fit.certified and fit.prediction_move <= fit.prediction_tolerance
    inflation = 1.0 / float(np.finfo(np.float64).eps) ** 2
    (starved,) = fit_hyperparameters(prior, [initial_hyperparameters(prior)], lambda h: fixed_points(h, inflation), _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert not starved.certified


def test_a_density_below_the_kernel_floor_is_a_near_zero_effect_not_a_point_mass():
    # review-mathbugs N1 [real: gene 3 snv_sv's first outer trial]: with every node below the floor given v = 0, a
    # class whose density sits there had tilted variance exactly 0, so the site targets were tau = inf, nu = nan.
    prior, cavity = _problem(variant_count=60, seed=39, node_count=12)
    nodes = prior.log_variance_grid
    below = initial_hyperparameters(prior, float(np.exp(nodes[0])))
    moments = tilted_moments(prior, below, cavity, _WORKING_BYTES)
    assert np.all(moments.variance > 0.0) and np.all(np.isfinite(moments.mean))
    precision, shift = site_targets(moments, cavity)
    assert np.all(np.isfinite(precision)) and np.all(np.isfinite(shift))


def test_total_curvature_is_the_fixed_cavity_curvature_for_independent_effects():
    prior, cavity = _problem(variant_count=40, seed=48, node_count=10)
    coefficients = _hyperparameters(prior, 49).coefficients
    moments = tilted_moments(prior, MixtureHyperparameters(coefficients, np.zeros(len(prior.smoothing_blocks))), cavity, _WORKING_BYTES)
    analytic = _total_curvature(prior, coefficients, cavity, diagonal_posterior(moments.variance), _WORKING_BYTES, 1e-13)
    mapping = prior.coefficient_map
    fixed_cavity = -(mapping.T @ _data_objective(prior, coefficients, cavity, _WORKING_BYTES).hessian @ mapping)
    np.testing.assert_allclose(analytic, fixed_cavity, rtol=1e-9, atol=1e-9 * float(np.max(np.abs(fixed_cavity))))


_GAP_CASE = pathlib.Path(__file__).resolve().parent / "data" / "gap_v7_x1000_r0.npz"


def _dense_fixed_points(prior, likelihood_precision, linear_term):
    """The exact EP fixed point of a dense Gaussian likelihood exp(-b' Lambda b / 2 + l' b), warm between calls."""
    count = linear_term.shape[0]
    state = {"sites": None}

    def fixed_points(hyperparameters):
        points = []
        for model in hyperparameters:
            starts = ([state["sites"]] if state["sites"] is not None else []) + [moment_matched_prior_sites(prior, model)]
            for start in starts:
                try:
                    sites, covariance, cavity = _dense_ep(prior, model.coefficients, likelihood_precision, linear_term, start)
                    break
                except (AssertionError, FloatingPointError, np.linalg.LinAlgError):
                    continue
            else:
                points.append(None)
                continue
            state["sites"] = sites
            squared = np.square(covariance)

            def linear_response(left, right, diagonal, weight, right_hand, covariance=covariance, squared=squared):
                matrix = np.eye(count) - (np.eye(count) - weight[:, None] * squared) @ (left[:, None] * covariance * right[None, :] + np.diag(diagonal))
                return np.linalg.solve(matrix, right_hand)

            precision = likelihood_precision + np.diag(sites[0])
            points.append(FixedPoint(
                cavity=cavity,
                posterior=GaussianPosterior(solve=lambda right, _e, c=covariance: c @ right, variance_jvp=lambda w, s=squared: -(s @ w), linear_response=linear_response),
                mean=covariance @ (linear_term + sites[1]),
                precision_norm=lambda direction, a=precision: float(direction @ a @ direction),
                effective_effects=float(count - np.sum(sites[0] * np.diag(covariance))),
            ))
        return points

    return fixed_points


@pytest.mark.slow
def test_a_halved_lattice_does_not_alias_the_fitted_density_on_the_v7_gap_case():
    # oracle's finding [semi-real, bench-sim v7 x1000, 80 variants]: on the halved lattice its interior search found
    # densities narrower than one spacing, which alias to a few atoms and lifted the objective from 23.59 to 24.27, above
    # any continuous density. The engine's certified fit must give the same evidence on the lattice and on its halving.
    data = np.load(_GAP_CASE)
    likelihood_precision, linear_term = data["likelihood_precision"], data["linear_term"]
    count = linear_term.shape[0]
    offset = np.full(count, float(np.asarray(data["offset"]).ravel()[0]))
    nodes, floor, top = derived_lattice(np.diag(likelihood_precision), linear_term, offset, _EVIDENCE_TOLERANCE)
    values = []
    for lattice in (nodes, np.linspace(nodes[0], nodes[-1], 2 * nodes.shape[0] - 1)):
        prior = scale_mixture_prior(
            class_index=np.zeros(count, np.int64), log_variance_offset=offset, annotation_design=np.zeros((count, 0)), annotation_groups=(),
            nodes=lattice, floor=floor, top=top,
        )
        (fit,) = fit_hyperparameters(prior, [initial_hyperparameters(prior)], _dense_fixed_points(prior, likelihood_precision, linear_term), 1 << 26, _EVIDENCE_TOLERANCE)
        values.append(fit.evidence)
        assert fit.remaining_gain <= _EVIDENCE_TOLERANCE
    assert abs(values[0] - values[1]) <= 2.0 * _EVIDENCE_TOLERANCE, values


@pytest.mark.slow
def test_a_search_started_at_its_certified_optimum_certifies_again():
    """The outer loop continued from its own certified fit (an annotated search from the base fit, a lattice check's
    refit) certifies at its first step."""
    data = np.load(_GAP_CASE)
    likelihood_precision, linear_term = data["likelihood_precision"], data["linear_term"]
    count = linear_term.shape[0]
    offset = np.full(count, float(np.asarray(data["offset"]).ravel()[0]))
    nodes, floor, top = derived_lattice(np.diag(likelihood_precision), linear_term, offset, _EVIDENCE_TOLERANCE)
    prior = scale_mixture_prior(
        class_index=np.zeros(count, np.int64), log_variance_offset=offset, annotation_design=np.zeros((count, 0)), annotation_groups=(),
        nodes=nodes, floor=floor, top=top,
    )
    # One oracle, warm between the two searches, as the refit's oracle starts at the fit's own fixed point.
    fixed_points = _dense_fixed_points(prior, likelihood_precision, linear_term)
    (fit,) = fit_hyperparameters(prior, [initial_hyperparameters(prior)], fixed_points, 1 << 26, _EVIDENCE_TOLERANCE)
    assert fit.certified
    (again,) = fit_hyperparameters(prior, [fit.hyperparameters], fixed_points, 1 << 26, _EVIDENCE_TOLERANCE)
    assert again.certified and again.remaining_gain <= _EVIDENCE_TOLERANCE
    assert abs(again.evidence - fit.evidence) <= 2.0 * _EVIDENCE_TOLERANCE
    # Its first step certifies.
    assert again.halvings == 0 and len(again.history) == 1, (again.halvings, again.history)


def test_offset_group_levels_shift_every_variant_of_a_group_by_its_level_whatever_its_class():
    """review-mathbugs P2 (lead ruling): levels are gene-owned offsets, sum-to-zero over groups, never class-centred."""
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


def test_the_lattice_check_flags_mass_at_a_lattice_end_and_passes_a_contained_density():
    """F17: at a fitted state whose density rises to the lattice's top, the extended lattice changes the normalizers;
    a density well inside a fine lattice changes under neither refinement nor extension."""
    rng = np.random.default_rng(7)
    count = 50
    nodes = np.linspace(-6.0, 2.0, 33)
    prior = scale_mixture_prior(
        class_index=np.zeros(count, dtype=np.int64), log_variance_offset=np.zeros(count), annotation_design=np.zeros((count, 0)),
        annotation_groups=(), nodes=nodes, floor=nodes[0] + 1.0, top=nodes[-1] - 1.0,
    )
    cavity = Cavity(precision=np.full(count, 50.0), shift=rng.normal(0.0, 30.0, count))

    def at(log_density):
        coefficients = np.zeros(prior.coefficient_size)
        coefficients[: prior.pooled_size] = prior.coefficient_map[: prior.grid_size, : prior.pooled_size].T @ (log_density - log_density.mean())
        return MixtureHyperparameters(coefficients=coefficients, log_smoothing=np.zeros(len(prior.smoothing_blocks)))

    rising = tilted.lattice_check(prior, at(3.0 * nodes), cavity, 1 << 24, 64)
    assert rising.extend and rising.extended_log_normalizer > rising.tolerance
    contained = tilted.lattice_check(prior, at(-0.5 * ((nodes + 2.0) / 0.7) ** 2), cavity, 1 << 24, 64)
    assert not contained.extend and not contained.refine, contained.record()


def test_lattice_check_releases_each_comparison_prior_before_constructing_the_next(monkeypatch):
    prior, cavity = _problem(variant_count=30, seed=8, node_count=9)
    hyperparameters = initial_hyperparameters(prior)
    expected = tilted.lattice_check(prior, hyperparameters, cavity, _WORKING_BYTES, 64)
    previous = []

    def tracked(move):
        def invoke(*args):
            assert all(reference() is None for reference in previous), "the previous dense comparison prior is still live"
            moved, coefficients = move(*args)
            previous.append(weakref.ref(moved))
            return moved, coefficients
        return invoke

    monkeypatch.setattr(tilted, "halved_lattice", tracked(engine.halved_lattice))
    monkeypatch.setattr(tilted, "extended_lattice", tracked(engine.extended_lattice))
    actual = tilted.lattice_check(prior, hyperparameters, cavity, _WORKING_BYTES, 64)
    assert actual == expected
    assert len(previous) == 2 and all(reference() is None for reference in previous)


@pytest.mark.parametrize("move", [engine.halved_lattice, engine.extended_lattice])
def test_group_relattice_constructs_one_prior_and_preserves_separate_model_transfers(move):
    from sv_pgs.stage2_wiring import _move_lattice

    prior, _ = _problem(variant_count=30, seed=8, node_count=9)
    first = initial_hyperparameters(prior)
    second = MixtureHyperparameters(
        coefficients=np.random.default_rng(92).normal(size=prior.coefficient_size),
        log_smoothing=np.zeros(len(prior.smoothing_blocks)),
    )
    expected = [move(prior, hyperparameters) for hyperparameters in (first, second)]
    calls = []

    def counted(*args):
        calls.append(1)
        return move(*args)

    shared, transferred = _move_lattice(prior, [first, second], counted)
    assert len(calls) == 1
    for actual, (separate, reference) in zip(transferred, expected):
        np.testing.assert_array_equal(shared.coefficient_map, separate.coefficient_map)
        np.testing.assert_allclose(actual.coefficients, reference.coefficients, rtol=0, atol=0)
        np.testing.assert_array_equal(actual.log_smoothing, reference.log_smoothing)


def test_a_finite_log_variance_past_double_precision_keeps_its_finite_normalizer():
    # The audit's M18: at log v = 1000, P = 1, h = 0 the log normalizer is -1/2 log(1 + v P) = -500, not -inf.
    conditional, retained, ratio_retained, log_component, _signal = _kernel_terms(
        np.zeros((1, 1)), np.zeros(1), np.array([1000.0]), np.array([1.0]), np.array([0.0])
    )
    assert np.isfinite(log_component[0, 0]) and np.isclose(log_component[0, 0], -500.0, rtol=0.0, atol=1e-9)
    assert conditional[0, 0] == 1.0 and retained[0, 0] == 0.0 and ratio_retained[0, 0] == 1.0
    # With a shift the h^2 / (2P) term stays too.
    log_component = _kernel_terms(np.zeros((1, 1)), np.zeros(1), np.array([1000.0]), np.array([2.0]), np.array([3.0]))[3]
    assert np.isclose(log_component[0, 0], -0.5 * (1000.0 + np.log(2.0)) + 0.5 * 9.0 / 2.0, rtol=0.0, atol=1e-9)


def _reference_problems():
    yield "two classes, annotations", *_problem(variant_count=150, seed=19)
    yield "log-normal", *_log_normal_problem(33)
    for seed in (101, 202, 303):
        yield f"annotated {seed}", *_annotated_problem(seed)


@pytest.mark.parametrize("name", ["two classes, annotations", "log-normal", "annotated 101", "annotated 202", "annotated 303"])
def test_a_certified_fit_is_a_maximum_of_the_dense_evidence(name):
    """V from its definition (``laplace_evidence``: dense, x re-maximized at every weight) at the fit's weights is the V
    it reports, and no nearby weight, no other infinity edge and no release of a block raises it by more than the
    tolerance on each side."""
    prior, cavity = next((prior, cavity) for label, prior, cavity in _reference_problems() if label == name)
    fit = normal_means_fit(prior, initial_hyperparameters(prior), cavity, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert fit.certified, fit.refusal
    weights = fit.hyperparameters.log_smoothing
    value, coefficients = laplace_evidence(prior, weights, cavity, _WORKING_BYTES, fit.hyperparameters.coefficients)
    assert abs(fit.evidence - value) <= _EVIDENCE_TOLERANCE
    trials = {}
    for position, weight in enumerate(weights):
        # A block at infinity is released at every scale its penalty and the data can meet.
        for moved in ([np.inf, *(weight + np.array([-3.0, -1.0, -0.3, 0.3, 1.0, 3.0]))] if np.isfinite(weight) else np.linspace(-12.0, 12.0, 9)):
            trial = weights.copy()
            trial[position] = moved
            trials[(position, float(moved))] = laplace_evidence(prior, trial, cavity, _WORKING_BYTES, coefficients)[0] - value
    best = max(trials, key=trials.get)
    assert trials[best] <= 2.0 * _EVIDENCE_TOLERANCE, (weights, best, trials[best])


@pytest.mark.parametrize("offset_group_count", [0, 3])
def test_the_working_models_value_and_gradient_are_the_dense_evidences_at_its_state(offset_group_count):
    """At x's maximum for the state's weights the working model's V is the dense one, and so is its gradient in the log
    weights, though its curvature is held at the state: the curvature's own change with x enters through its slope."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12, offset_group_count=offset_group_count)
    weights = np.full(len(prior.smoothing_blocks), 2.0)

    def dense(at, start):
        return laplace_evidence(prior, at, cavity, _WORKING_BYTES, start)

    value, coefficients = dense(weights, initial_hyperparameters(prior).coefficients)
    at = MixtureHyperparameters(coefficients, weights)
    state = _state(prior, at, normal_means(prior, cavity, _WORKING_BYTES)([at])[0], _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    fit = _WorkingModel(prior, state, np.eye(prior.coefficient_size), _WORKING_BYTES).fit(weights)
    np.testing.assert_allclose(state.evidence + fit.value, value, rtol=0.0, atol=1e-7)
    step = 1e-3
    numerical = [(dense(weights + step * unit, coefficients)[0] - dense(weights - step * unit, coefficients)[0]) / (2.0 * step) for unit in np.eye(weights.shape[0])]
    np.testing.assert_allclose(fit.gradient, numerical, rtol=1e-4, atol=1e-5)


def test_the_null_model_is_fitted_to_its_global_maximum():
    """V at the fit is at least the log-normal limit's, whose V is the largest sum_j log Z_j over its centres and widths."""
    prior, cavity = _log_normal_problem(31)
    fit = normal_means_fit(prior, initial_hyperparameters(prior), cavity, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    nodes = prior.log_variance_grid
    basis = prior.coefficient_map[: prior.grid_size, : prior.pooled_size]
    brute = -np.inf
    for centre in np.linspace(prior.kernel_floor, prior.kernel_top, 60):
        for width in np.exp(np.linspace(np.log(nodes[1] - nodes[0]), np.log(prior.kernel_top - prior.kernel_floor), 40)):
            log_density = -0.5 * np.square((nodes - centre) / width)
            candidate = np.zeros(prior.coefficient_size)
            candidate[: prior.pooled_size] = basis.T @ (log_density - log_density.mean())
            brute = max(brute, _data_value(prior, candidate, cavity, _WORKING_BYTES))
    assert fit.evidence >= brute - _EVIDENCE_TOLERANCE


def test_an_indefinite_total_curvature_never_certifies():
    """Cavities that move against the prior strongly enough leave B + S a saddle in every direction. The step's quadratic
    then has no maximum of its own, and no fit ending there is a maximum of V."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    solve = normal_means(prior, cavity, _WORKING_BYTES)
    saddle = GaussianPosterior(cavity_response=lambda mean_by_z, _variance_by_z, _tolerance: (1e6 * mean_by_z, np.zeros_like(mean_by_z)))
    (fit,) = fit_hyperparameters(
        prior, [initial_hyperparameters(prior)], lambda models: [replace(point, posterior=saddle) for point in solve(models)], _WORKING_BYTES, _EVIDENCE_TOLERANCE,
    )
    assert not fit.certified and fit.refusal


def test_an_empirical_bayes_without_progress_ends_uncertified_where_it_stands():
    """No trial has a fixed point: the fit returns its start, uncertified and with its reason, after EB_STALL_TRIALS."""
    prior, cavity = _problem(variant_count=60, seed=17, node_count=12)
    start, solve, solved = initial_hyperparameters(prior), normal_means(prior, cavity, _WORKING_BYTES), []

    def fixed_points(models):
        solved.append(models[0])
        return solve(models) if models[0] is start or np.array_equal(models[0].coefficients, start.coefficients) else [None]

    (fit,) = fit_hyperparameters(prior, [start], fixed_points, _WORKING_BYTES, _EVIDENCE_TOLERANCE)
    assert not fit.certified and "no progress" in fit.refusal and fit.refusal.endswith("it returns where it stood, uncertified")
    assert fit.unresolved == fit.halvings == EB_STALL_TRIALS and fit.iterations == 0
    # The start, the refused trials, and the start again.
    assert len(solved) == EB_STALL_TRIALS + 2
    np.testing.assert_array_equal(solved[-1].coefficients, fit.hyperparameters.coefficients)
    np.testing.assert_array_equal(fit.hyperparameters.coefficients, start.coefficients)


def test_the_host_objective_is_the_components_sum_whatever_its_chunks():
    """``_host_objective`` (one fused pass per row) in one chunk and in small ones, and ``_data_value``, against the
    normalizers of the components; its derivatives are checked by differences above."""
    prior, cavity = _problem(variant_count=60, seed=51, node_count=12)
    assert prior.scale_size
    coefficients = _hyperparameters(prior, 52, log_smoothing=1.0).coefficients
    log_density, scales = class_log_density(prior, coefficients), log_scale(prior, coefficients)
    log_normalizers = np.concatenate([
        _components(log_density[c], scales[rows], prior.log_variance_grid, cavity.precision[rows], cavity.shift[rows]).log_normalizer
        for c, rows in enumerate(prior.class_rows)
    ])
    whole, chunked = (_data_objective(prior, coefficients, cavity, working_bytes) for working_bytes in (_WORKING_BYTES, 1 << 12))
    np.testing.assert_allclose([whole.value, _data_value(prior, coefficients, cavity, _WORKING_BYTES)], np.sum(log_normalizers), rtol=1e-12)
    np.testing.assert_allclose(whole.magnitude, np.sum(np.abs(log_normalizers)), rtol=1e-12)
    for name in ("value", "magnitude", "gradient", "hessian"):
        values = np.asarray(getattr(whole, name))
        np.testing.assert_allclose(getattr(chunked, name), values, rtol=1e-12, atol=1e-12 * float(np.max(np.abs(values))), err_msg=name)


def _reference_variant_derivatives(prior, coefficients, cavity):
    """The derivatives of ``_variant_derivatives``' docstring from the dense components, two-pass centred."""
    from sv_pgs.scale_mixture_ep import class_log_density, log_scale

    log_density = class_log_density(prior, coefficients)
    scales = log_scale(prior, coefficients)
    out = {name: np.empty(prior.variant_count) for name in (
        "mean", "second", "variance", "variance_by_shift", "mean_by_precision", "variance_by_precision", "mean_by_log_scale", "second_by_log_scale",
    )}
    by_mean = np.empty((prior.variant_count, prior.grid_size))
    by_second = np.empty((prior.variant_count, prior.grid_size))
    for class_position, rows in enumerate(prior.class_rows):
        terms = _components(log_density[class_position], scales[rows], prior.log_variance_grid, cavity.precision[rows], cavity.shift[rows])
        w, c, r = terms.responsibility, terms.conditional_variance, terms.retained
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
    from sv_pgs.tilted_moments import _variant_derivatives

    prior, cavity = _problem(variant_count=60, seed=51, node_count=12)
    hyperparameters = _hyperparameters(prior, 52, log_smoothing=1.0)
    got = _variant_derivatives(prior, hyperparameters.coefficients, cavity, _WORKING_BYTES)
    expected, by_mean, by_second = _reference_variant_derivatives(prior, hyperparameters.coefficients, cavity)
    for name, values in expected.items():
        scale = float(np.max(np.abs(values)))
        np.testing.assert_allclose(getattr(got, name), values, rtol=1e-10, atol=1e-10 * scale, err_msg=name)
    np.testing.assert_allclose(got.mean_by_density, by_mean, rtol=1e-10, atol=1e-10 * float(np.max(np.abs(by_mean))))
    np.testing.assert_allclose(got.second_by_density, by_second, rtol=1e-10, atol=1e-10 * float(np.max(np.abs(by_second))))


def test_the_objective_rows_linear_sum_is_the_log_form():
    # Every output of the host objective kernel's linear-term rows against the device's log-form row, at ordinary rows
    # and at the edges handed to the log form: overflowing and underflowing scales, a v P of 1e142, a
    # near-improper negative precision, a shift whose h^2 c / 2 dwarfs everything and -inf density nodes.
    from sv_pgs.tilted_moments import _objective_row_exact, _objective_rows

    generator = np.random.default_rng(74)
    grid = np.linspace(-9.0, 4.0, 23)
    log_density = generator.normal(size=grid.shape[0])
    log_density[:3] = -np.inf
    log_density -= float(engine._log_sum_exp(log_density, axis=0))
    density = np.exp(log_density)
    rows = 40
    log_scales = generator.normal(scale=2.0, size=rows)
    precision = np.exp(generator.normal(scale=2.0, size=rows))
    shift = generator.normal(scale=3.0, size=rows) * np.sqrt(precision)
    log_scales[:3] = [700.0, -760.0, 300.0]
    precision[2] = 1e10
    precision[3], log_scales[3] = -0.9 * np.exp(-grid[-1]), 0.0
    shift[4] = 1e4
    outputs = [np.empty((rows, grid.shape[0] + 1)), np.empty((rows, grid.shape[0] + 1)), np.empty(rows), np.empty(rows)]
    expected = [np.empty_like(output) for output in outputs]
    assert not _objective_rows(log_density, density, grid, log_scales, precision, shift, *outputs)
    tiny = np.finfo(np.float64).tiny
    for row in range(rows):
        assert not _objective_row_exact(row, log_density, density, grid, log_scales[row], precision[row], shift[row] ** 2, tiny, *expected)
    for got, want in zip(outputs, expected):
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12 * float(np.max(np.abs(want))))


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
    from sv_pgs.memory_broker import MemoryBroker, device_pool

    device = SimpleNamespace(id=0, attributes={"MultiProcessorCount": 4, "MaxThreadsPerMultiProcessor": 32})
    xp = SimpleNamespace(cuda=SimpleNamespace(Device=lambda: device))
    pool = device_pool(0)
    capacity = 1 << 20
    live = [capacity - 1]
    broker = MemoryBroker({pool: capacity}, meters={pool: lambda: live[0]})
    if available:
        def evict():
            live[0] = 0
        lease = broker.admit(pool, live[0], "old panels", evict, allocated=True)
        assert lease is not None
    monkeypatch.setattr(tilted, "current_broker", lambda: broker)
    with tilted.device_scope(xp):
        if available:
            chunk, budget = tilted._derivative_chunk(capacity, 146, 1000)
            assert chunk >= 128 and (1000 + chunk - 1) // chunk < 10
            assert budget == capacity and not lease.live
        else:
            with pytest.raises(MemoryError, match="EB derivative chunk"):
                tilted._derivative_chunk(capacity, 146, 1000)


def test_the_device_kernels_set_their_error_flag_atomically():
    """Every thread that finds an improper cavity sets its launch's one error flag; plain stores of the same value from
    many threads race in CUDA's memory model, so each is an atomic exchange (Codex EB review 14). Read from the
    kernels' source here: they run only on a device (``test_engine_kernels_cuda``)."""
    source = tilted.engine_kernels._SOURCE
    assert "*improper = 1" not in source
    assert source.count("atomicExch(improper, 1)") == 4


def test_derivative_chunk_floor_respects_small_classes_and_working_budgets(monkeypatch):
    from types import SimpleNamespace
    from sv_pgs.memory_broker import MemoryBroker, device_pool

    device = SimpleNamespace(id=0, attributes={"MultiProcessorCount": 4, "MaxThreadsPerMultiProcessor": 32})
    xp = SimpleNamespace(cuda=SimpleNamespace(Device=lambda: device))
    broker = MemoryBroker({device_pool(0): 1 << 20}, meters={device_pool(0): lambda: 0})
    monkeypatch.setattr(tilted, "current_broker", lambda: broker)
    row_bytes = tilted.engine_kernels.derivative_row_bytes(146)
    with tilted.device_scope(xp):
        assert tilted._derivative_chunk(1 << 20, 146, 7)[0] == 7
        chunk, budget = tilted._derivative_chunk(16 * row_bytes, 146, 1000)
        assert 1 < chunk < 128 and budget == 16 * row_bytes
        assert chunk * row_bytes < budget


@pytest.mark.parametrize("rows", [np.arange(12), np.arange(3, 9), np.arange(0, 12, 2)])
def test_density_blocks_share_contiguous_rows_and_preserve_interleaved_classes(rows):
    from types import SimpleNamespace

    values = np.arange(60, dtype=np.float64).reshape(12, 5)
    derivatives = tilted._VariantDerivatives(
        mean_by_density=values, second_by_density=values.copy(),
        **{name: np.zeros(12) for name in tilted._DERIVATIVE_FIELDS},
    )
    prior = SimpleNamespace(class_rows=(rows,))
    blocks = derivatives.density_blocks("mean_by_density", prior)
    np.testing.assert_array_equal(blocks[0], values[rows])
    assert blocks[0].flags.c_contiguous
    assert np.shares_memory(blocks[0], values) == bool(np.all(np.diff(rows) == 1))
    assert derivatives.density_blocks("mean_by_density", prior) is blocks
