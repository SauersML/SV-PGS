"""The dual Stage 2 E-step against dense linear algebra.

Every tolerance is a rounding bound: a quantity computed through a system of condition number
kappa in float64 carries relative error <= dimension * kappa * eps.
"""

from __future__ import annotations

import contextlib
import sys
import tracemalloc

import numpy as np
import pytest

from sv_pgs import dual_solve
from sv_pgs.memory_broker import HOST, MemoryBroker
from tests.oracles import DenseDualSource, covariance_products, mean_from_dual, rounded_operand
from tests.memory_budget import run_within_budget

EPS = np.finfo(np.float64).eps
MODEL_COUNT = 4


def _problem(seed: int, sample_count: int = 80, variant_count: int = 180, block: int = 30):
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((sample_count, variant_count))
    for start in range(0, variant_count, block):
        stop = min(start + block, variant_count)
        raw[:, start:stop] = np.cumsum(raw[:, start:stop], axis=1) / np.sqrt(np.arange(1, stop - start + 1))
    genotypes = (raw - raw.mean(0)) / raw.std(0)
    bounds = [(start, min(start + block, variant_count)) for start in range(0, variant_count, block)]
    covariates = np.column_stack([np.ones(sample_count), rng.standard_normal((sample_count, 2))])
    masks = np.ones((sample_count, MODEL_COUNT))
    masks[rng.permutation(sample_count)[: sample_count // 4], 1] = 0.0
    masks[rng.permutation(sample_count)[: sample_count // 4], 2] = 0.0
    noise = np.array([0.7, 0.9, 1.3, 1.0])
    weights = masks / noise[None, :]
    probability = 1.0 / (1.0 + np.exp(-rng.normal(-1.0, 1.0, sample_count)))
    weights[:, 3] = masks[:, 3] * probability * (1.0 - probability)
    variances = np.exp(rng.normal(-6.0, 2.0, (variant_count, MODEL_COUNT)))
    variances *= 0.4 / variances.sum(axis=0, keepdims=True)
    variances[rng.integers(0, variant_count, 3), 0] = 0.05
    prior_mean = rng.normal(0.0, 1.0, (variant_count, MODEL_COUNT)) * np.sqrt(variances)
    response = rng.standard_normal((sample_count, MODEL_COUNT))
    return genotypes, bounds, covariates, weights, variances, prior_mean, response


def _dense(genotypes, covariates, weights, variances, model):
    root = np.sqrt(weights[:, model])
    weighted_covariates = root[:, None] * covariates
    projector = np.eye(genotypes.shape[0]) - weighted_covariates @ np.linalg.pinv(weighted_covariates)
    design = projector @ (root[:, None] * genotypes)
    precision = design.T @ design + np.diag(1.0 / variances[:, model])
    operator = np.eye(genotypes.shape[0]) + design @ (variances[:, model][:, None] * design.T)
    return projector, design, precision, operator


def _setup(seed: int):
    genotypes, bounds, covariates, weights, variances, prior_mean, response = _problem(seed)
    source = DenseDualSource(genotypes, bounds)
    models = dual_solve.DualModels(weights, variances, covariates)
    return genotypes, source, models, covariates, weights, variances, prior_mean, response


def _solve_bound(right):
    """A bound float64 attains for the well-conditioned test systems: half its digits."""
    return np.linalg.norm(right, axis=0) * np.sqrt(EPS)


def _exact_solve(source, models, right, count):
    bound = _solve_bound(right)
    return dual_solve.certified_block_cg(source, models, right, np.zeros_like(right), np.arange(right.shape[1]), bound, count)


def test_the_dual_mean_is_the_posterior_mean_of_every_model() -> None:
    genotypes, source, models, covariates, weights, variances, prior_mean, response = _setup(1)
    right = dual_solve.mean_right_hand_side(models, response, genotypes @ prior_mean)
    count = dual_solve.PassCount()
    result = _exact_solve(source, models, right, count)
    mean = mean_from_dual(source, models, prior_mean, result.solution, count)
    for model in range(MODEL_COUNT):
        projector, design, precision, _operator = _dense(genotypes, covariates, weights, variances, model)
        root = np.sqrt(weights[:, model])
        exact = np.linalg.solve(precision, design.T @ (projector @ (root * response[:, model])) + prior_mean[:, model] / variances[:, model])
        error = mean[:, model] - exact
        assert np.sqrt(float(error @ precision @ error)) <= float(result.residual_norm[model]) * (1.0 + np.linalg.cond(precision) * EPS * genotypes.shape[1])


class _TwoPartSource(DenseDualSource):
    """A source whose map_reduce runs its blocks as two parts with their own images, summed in order."""

    def __init__(self, genotypes, bounds):
        super().__init__(genotypes, bounds)
        self.map_reduce_calls = 0

    def map_reduce(self, work, shared, rows, image_shape):
        self.map_reduce_calls += 1
        blocks = list(self.blocks())
        images = []
        for part in (blocks[: len(blocks) // 2], blocks[len(blocks) // 2 :]):
            image = np.zeros(image_shape)
            part_shared = dict(shared)
            for start, stop, tile in part:
                work(start, stop, tile, part_shared, {name: values[start:stop] for name, values in rows.items()}, image)
            images.append(image)
        return images[0] + images[1]


def test_the_operator_runs_through_the_sources_map_reduce() -> None:
    genotypes, bounds, covariates, weights, variances, prior_mean, response = _problem(19)
    models = dual_solve.DualModels(weights, variances, covariates)
    right = dual_solve.mean_right_hand_side(models, response, genotypes @ prior_mean)
    split_source = _TwoPartSource(genotypes, bounds)
    count = dual_solve.PassCount()
    split = dual_solve.certified_block_cg(split_source, models, right, np.zeros_like(right), np.arange(MODEL_COUNT), _solve_bound(right), count)
    assert split_source.map_reduce_calls == count.passes
    single = dual_solve.certified_block_cg(DenseDualSource(genotypes, bounds), models, right, np.zeros_like(right), np.arange(MODEL_COUNT), _solve_bound(right), dual_solve.PassCount())
    assert np.all(split.residual_norm <= _solve_bound(right))
    # Both solutions are certified to the bound, so they agree within twice it.
    assert np.all(np.linalg.norm(split.solution - single.solution, axis=0) <= 2.0 * _solve_bound(right) * (1.0 + genotypes.shape[0] * EPS))


def test_the_energy_error_equals_the_dual_residual_identity() -> None:
    genotypes, _source, _models, covariates, weights, variances, prior_mean, response = _setup(2)
    rng = np.random.default_rng(7)
    for model in range(MODEL_COUNT):
        projector, design, precision, operator = _dense(genotypes, covariates, weights, variances, model)
        root = np.sqrt(weights[:, model])
        right = projector @ (root * (response[:, model] - genotypes @ prior_mean[:, model]))
        exact_dual = np.linalg.solve(operator, right)
        iterate = exact_dual + rng.standard_normal(exact_dual.shape) * np.linalg.norm(exact_dual) / np.sqrt(exact_dual.size)
        residual = right - operator @ iterate
        mean_error = variances[:, model] * (design.T @ (iterate - exact_dual))
        energy = float(mean_error @ precision @ mean_error)
        identity = float(residual @ residual - residual @ np.linalg.solve(operator, residual))
        assert abs(energy - identity) <= np.linalg.cond(precision) * genotypes.shape[1] * EPS * max(energy, identity)
        assert energy <= float(residual @ residual) * (1.0 + np.linalg.cond(operator) * genotypes.shape[0] * EPS)


def test_held_out_prediction_error_is_bounded_by_the_dual_residual() -> None:
    genotypes, _source, _models, covariates, weights, variances, prior_mean, response = _setup(10)
    rng = np.random.default_rng(13)
    for model in (1, 2):
        held_out = weights[:, model] == 0
        projector, design, _precision, operator = _dense(genotypes, covariates, weights, variances, model)
        root = np.sqrt(weights[:, model])
        right = projector @ (root * (response[:, model] - genotypes @ prior_mean[:, model]))
        exact_dual = np.linalg.solve(operator, right)
        kernel = genotypes[held_out] @ (variances[:, model][:, None] * genotypes[held_out].T)
        top = float(np.linalg.eigvalsh(kernel)[-1])
        iterate = exact_dual + rng.standard_normal(exact_dual.shape) * np.linalg.norm(exact_dual) / np.sqrt(exact_dual.size)
        residual = right - operator @ iterate
        held_out_error = genotypes[held_out] @ (variances[:, model] * (design.T @ (iterate - exact_dual)))
        assert float(held_out_error @ held_out_error) <= 0.25 * top * float(residual @ residual) * (1.0 + np.linalg.cond(operator) * genotypes.shape[0] * EPS)


def test_a_fold_mask_is_the_posterior_of_its_training_rows() -> None:
    genotypes, source, models, covariates, weights, variances, prior_mean, response = _setup(3)
    right = dual_solve.mean_right_hand_side(models, response, genotypes @ prior_mean)
    count = dual_solve.PassCount()
    result = _exact_solve(source, models, right, count)
    mean = mean_from_dual(source, models, prior_mean, result.solution, count)
    rows = weights[:, 1] > 0
    projector = np.eye(rows.sum()) - covariates[rows] @ np.linalg.pinv(covariates[rows])
    root = np.sqrt(weights[rows, 1])
    design = projector @ (root[:, None] * genotypes[rows])
    precision = design.T @ design + np.diag(1.0 / variances[:, 1])
    exact = np.linalg.solve(precision, design.T @ (projector @ (root * response[rows, 1])) + prior_mean[:, 1] / variances[:, 1])
    error = mean[:, 1] - exact
    assert np.sqrt(float(error @ precision @ error)) <= float(result.residual_norm[1]) * (1.0 + np.linalg.cond(precision) * EPS * genotypes.shape[1])


def budgeted_solve(genotypes, bounds, weights, variances, covariates, right, column_models, bound):
    """A certified solve with the relaxed operand error, built and run inside the budget."""
    source = DenseDualSource(genotypes, bounds)
    models = dual_solve.DualModels(weights, variances, covariates)
    result = dual_solve.certified_block_cg(source, models, right, np.zeros_like(right), column_models, bound, dual_solve.PassCount(), relaxed=True)
    return result.residual_norm, result.iterations


def reserve(rows: int, columns: int) -> int:
    """Reserve, without writing, the float64 block a p-side Krylov state would hold."""
    return int(np.empty((rows, columns)).shape[0])


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the budget reads /proc/self/status")
def test_the_certified_solve_holds_only_sample_side_state() -> None:
    """The solve keeps O(n C) sample-side state and O(p_b C) per block, never a p x C array.

    The budget is a tenth of one p x C float64 block (the primal plan's Krylov state), which the
    problem makes 400 times its n x C one, so the solve fits only if nothing p-side is allocated;
    the same budget refuses a p x C reservation.
    """
    genotypes, bounds, covariates, weights, variances, _prior_mean, _response = _problem(71, sample_count=100, variant_count=40000, block=100)
    columns_per_model = 16
    column_models = np.repeat(np.arange(MODEL_COUNT), columns_per_model)
    models = dual_solve.DualModels(weights, variances, covariates)
    right = models.complement(np.random.default_rng(72).standard_normal((genotypes.shape[0], column_models.size)), column_models)
    bound = _solve_bound(right)
    primal_block = genotypes.shape[1] * column_models.size * np.dtype(np.float64).itemsize
    budget = primal_block // 10
    residual_norm, iterations = run_within_budget(
        budgeted_solve, genotypes, bounds, weights, variances, covariates, right, column_models, bound, working_bytes=budget
    )
    assert np.all(residual_norm <= bound)
    assert iterations > 0
    with pytest.raises(AssertionError, match="past its working_bytes budget"):
        run_within_budget(reserve, genotypes.shape[1], column_models.size, working_bytes=budget)


def test_matheron_draws_have_the_posterior_covariance_exactly() -> None:
    genotypes, _source, _models, covariates, weights, variances, _prior_mean, _response = _setup(4)
    for model in range(MODEL_COUNT):
        _projector, design, precision, operator = _dense(genotypes, covariates, weights, variances, model)
        root_variance = np.sqrt(variances[:, model])
        inverse_operator = np.linalg.inv(operator)
        prior_part = np.diag(root_variance) - variances[:, model][:, None] * (design.T @ inverse_operator @ design) * root_variance[None, :]
        sample_part = variances[:, model][:, None] * (design.T @ inverse_operator)
        covariance = prior_part @ prior_part.T + sample_part @ sample_part.T
        target = np.linalg.inv(precision)
        tolerance = np.linalg.cond(precision) * np.linalg.cond(operator) * genotypes.shape[1] * EPS * np.linalg.norm(target)
        assert np.linalg.norm(covariance - target) <= tolerance


def test_exact_marginals_are_the_dense_posterior_diagonal_with_negative_sites() -> None:
    from tests.oracles import exact_bulk_diagonal, exact_marginals, kernel_factor

    genotypes, bounds, covariates, training, noise, precision, shift, response, offsets, negative = _gaussian_problem(81)
    source = DenseDualSource(genotypes, bounds)
    gaussian = dual_solve.DualGaussian(source=source, training=training, targets=response, offsets=offsets, covariates=covariates, grams=_grams(bounds, True), probe_count=2, seed=13)
    gaussian.iterate(site_precision=precision, site_shift=shift, noise_variance=noise, error_bound=np.full(MODEL_COUNT, np.sqrt(EPS)), probe_residual_ratio=np.sqrt(EPS))
    assert set(negative) <= set(gaussian.bulk_solves[0].resolved)
    for model in range(MODEL_COUNT):
        posterior_precision, _mean, _alpha, _rss, design = _dense_gaussian(genotypes, covariates, training, noise, precision, shift, response, offsets, model)
        factor = kernel_factor(gaussian, model)
        marginals = exact_marginals(gaussian, model, factor)
        assert np.all(marginals > 0.0)
        rounding = np.linalg.cond(posterior_precision) * genotypes.shape[0] * EPS
        np.testing.assert_allclose(marginals, np.diag(np.linalg.inv(posterior_precision)), rtol=rounding, atol=0.0)
        # The same factor gives each sample's leverage xt_i' Sigma xt_i = 1 - Q_ii exactly, with
        # Q = K_S^-1 - Z_L core^-1 Z_L': the bulk diagonal minus the resolved term, added once.
        leverage = np.einsum("ij,ji->i", design, np.linalg.solve(posterior_precision, design.T))
        resolved_term = np.einsum("ij,ji->i", factor.resolved_solves, np.linalg.solve(factor.resolved_core, factor.resolved_solves.T)) if factor.resolved_solves.shape[1] else 0.0
        np.testing.assert_allclose(1.0 - (exact_bulk_diagonal(factor) - resolved_term), leverage, rtol=0.0, atol=rounding)


def test_relaxed_operand_error_keeps_the_exact_certificate() -> None:
    genotypes, source, models, covariates, weights, variances, prior_mean, response = _setup(6)
    right = dual_solve.mean_right_hand_side(models, response, genotypes @ prior_mean)
    bound = _solve_bound(right)
    count = dual_solve.PassCount()
    result = dual_solve.certified_block_cg(source, models, right, np.zeros_like(right), np.arange(MODEL_COUNT), bound, count, relaxed=True)
    assert np.all(result.residual_norm <= bound)
    assert result.relative_errors[0] == 0.0
    assert any(relative_error > 0.0 for relative_error in result.relative_errors[1:])
    exact = dual_solve.certified_block_cg(source, models, right, np.zeros_like(right), np.arange(MODEL_COUNT), bound, dual_solve.PassCount())
    assert all(relative_error == 0.0 for relative_error in exact.relative_errors)
    operators = [_dense(genotypes, covariates, weights, variances, model)[3] for model in range(MODEL_COUNT)]
    exact = right - np.column_stack([operators[model] @ result.solution[:, model] for model in range(MODEL_COUNT)])
    # Two float64 evaluations of b - S z differ by the rounding of S z: n eps ||S|| ||z|| per column.
    rounding = np.array([genotypes.shape[0] * EPS * np.linalg.norm(operators[model], 2) * np.linalg.norm(result.solution[:, model]) for model in range(MODEL_COUNT)])
    assert np.all(np.abs(np.linalg.norm(exact, axis=0) - result.residual_norm) <= rounding)


def test_rounded_operand_meets_its_normwise_bound_and_keeps_zeros() -> None:
    rng = np.random.default_rng(21)
    values = rng.standard_normal((500, 6)) * np.exp(rng.normal(0.0, 3.0, 6))[None, :]
    values[rng.random(values.shape) < 0.3] = 0.0
    for relative_error in (1e-1, 1e-3, 1e-6):
        rounded = rounded_operand(values, relative_error, np)
        assert np.all(np.linalg.norm(rounded - values, axis=0) <= relative_error * np.linalg.norm(values, axis=0))
        assert np.all(rounded[values == 0.0] == 0.0)
    np.testing.assert_array_equal(rounded_operand(values, 0.0, np), values)


def test_negative_sites_leave_exactly_that_many_negative_dual_eigenvalues() -> None:
    genotypes, _source, _models, covariates, weights, variances, _prior_mean, _response = _setup(8)
    _projector, design, _precision, _operator = _dense(genotypes, covariates, weights, variances, 0)
    site_precision = 1.0 / variances[:, 0]
    negative = np.argsort(variances[:, 0])[-2:]
    data = design.T @ design
    # Negative precisions that keep A positive definite: with A0 the precision without those sites
    # and B = (A0^-1)_JJ, A0 + diag(pi_J) stays PD iff 1 + pi lambda_max(B) > 0.
    site_precision[negative] = 0.0
    block = np.linalg.inv(data + np.diag(site_precision))[np.ix_(negative, negative)]
    site_precision[negative] = -0.5 / np.linalg.eigvalsh(block)[-1]
    assert np.linalg.eigvalsh(data + np.diag(site_precision))[0] > 0.0
    kernel = np.eye(genotypes.shape[0]) + design @ np.diag(1.0 / site_precision) @ design.T
    assert int(np.sum(np.linalg.eigvalsh(kernel) < 0.0)) == negative.size


def test_a_bound_below_float64_resolution_is_met_at_its_floor() -> None:
    genotypes, source, models, _covariates, _weights, _variances, prior_mean, response = _setup(14)
    right = dual_solve.mean_right_hand_side(models, response, genotypes @ prior_mean)
    count = dual_solve.PassCount()
    first = _exact_solve(source, models, right, count)
    result = dual_solve.certified_block_cg(source, models, right, first.solution, np.arange(MODEL_COUNT), np.zeros(MODEL_COUNT), count,
                                           operator_scale=first.operator_scale)
    # A zero bound becomes float64's floor, the rounding of forming b - S z, or the residual at which a column stopped
    # falling; the exact residual meets the bound reported.
    floor = EPS * (np.linalg.norm(right, axis=0) + (source.sample_count + source.variant_count) * result.operator_scale * np.linalg.norm(result.solution, axis=0))
    assert np.all(result.residual_bound >= floor)
    assert np.all(result.residual_bound > 0.0)
    assert np.all(result.residual_norm <= result.residual_bound)


def test_a_cycle_that_float64_cannot_finish_ends_at_the_floor() -> None:
    # One site 1e13 above the rest, left in the operator, and a bound its rounding hides: the recursive residual does not meet
    # it, and a cycle without an end went on for good.
    class LimitedReads(dual_solve.PassCount):
        def note(self, columns: int, relative_error: float, label: str) -> None:
            super().note(columns, relative_error, label)
            assert self.passes < 100 * source.sample_count

    genotypes, source, models, _covariates, _weights, _variances, prior_mean, response = _setup(61)
    models.variances[7] *= 1e13
    right = dual_solve.mean_right_hand_side(models, response, genotypes @ prior_mean)
    bound = _solve_bound(right)
    result = dual_solve.certified_block_cg(source, models, right, np.zeros_like(right), np.arange(MODEL_COUNT), bound, LimitedReads())
    assert np.all(result.residual_norm <= result.residual_bound) and np.all(result.residual_bound >= bound)


def test_a_cycle_goes_on_past_n_iterations_while_it_makes_progress() -> None:
    # Site variances over eight decades, none eliminated: float64 needs several times the n iterations of exact arithmetic,
    # and the residual rises for all of the first n. A cycle cut there leaves a residual above the one it began with, which
    # would read as float64's floor.
    rng = np.random.default_rng(3)
    sample_count, variant_count = 120, 240
    genotypes = rng.standard_normal((sample_count, variant_count))
    variances = 10.0 ** rng.uniform(0.0, 8.0, (variant_count, 1)) / sample_count
    source = DenseDualSource(genotypes, [(0, variant_count)])
    models = dual_solve.DualModels(np.ones((sample_count, 1)), variances, np.zeros((sample_count, 1)))
    right = rng.standard_normal((sample_count, 1))
    bound = 1e-5 * np.linalg.norm(right, axis=0)
    result = dual_solve.certified_block_cg(source, models, right, np.zeros_like(right), np.zeros(1, dtype=np.int64), bound, dual_solve.PassCount())
    assert result.iterations > sample_count
    np.testing.assert_array_equal(result.residual_bound, bound)
    exact = right - result.solution - genotypes @ (variances * (genotypes.T @ result.solution))
    rounding = 2 * EPS * (sample_count + variant_count) * np.linalg.norm(genotypes * np.sqrt(variances.T)) ** 2 * np.linalg.norm(result.solution)
    assert np.linalg.norm(exact) <= bound[0] + rounding


def test_resolved_design_pairs_each_column_with_its_site_in_the_given_order() -> None:
    genotypes, bounds, covariates, weights, variances, _prior_mean, _response = _problem(15)
    source = DenseDualSource(genotypes, bounds)
    models = dual_solve.DualModels(weights, variances, covariates)
    chosen = np.array([124, 28, 85, 3])
    sites = dual_solve.ResolvedSites({0: chosen}, {0: np.ones(chosen.size)}, {0: np.zeros(chosen.size)})
    prior_mean = np.random.default_rng(16).standard_normal((genotypes.shape[1], 2))
    count = dual_solve.PassCount()
    designs, image = dual_solve.resolved_design(source, models, sites, prior_mean, count)
    assert count.passes == 1
    np.testing.assert_allclose(image, genotypes @ prior_mean, rtol=1e-12)
    _projector, design, _precision, _operator = _dense(genotypes, covariates, weights, variances, 0)
    np.testing.assert_allclose(designs[0], design[:, chosen], rtol=0.0, atol=genotypes.shape[0] * EPS * np.abs(design).max())
    repeated = dual_solve.ResolvedSites({0: np.array([3, 3])}, {0: np.ones(2)}, {0: np.zeros(2)})
    with pytest.raises(ValueError, match="distinct"):
        dual_solve.resolved_design(source, models, repeated, prior_mean, count)

class _CodeTileSource:
    """A GenotypeBlockSource over code_products.CodeBlockTile tiles, as the store source streams them."""

    def __init__(self, codes, means, scales, bounds, array_module, workspace_bytes):
        from sv_pgs.code_products import CodeBlockTile

        self.array_module = array_module
        self.sample_count = int(codes.shape[1])
        self.block_variant_indices = [np.arange(start, stop) for start, stop in bounds]
        self._tiles = [
            CodeBlockTile(array_module.asarray(codes[start:stop]), means[start:stop], scales[start:stop], array_module, workspace_bytes)
            for start, stop in bounds
        ]

    def iter_tiles(self):
        yield from enumerate(self._tiles)


def _coded_problem(seed: int):
    genotypes, bounds, covariates, weights, variances, prior_mean, response = _problem(seed)
    rng = np.random.default_rng(seed)
    codes = np.clip(np.rint(rng.normal(0.0, 40.0, (genotypes.shape[1], genotypes.shape[0]))), -127, 127).astype(np.int8)
    means = codes.astype(np.float64).mean(axis=1)
    scales = codes.astype(np.float64).std(axis=1)
    standardized = (codes.astype(np.float64).T - means[None, :]) / scales[None, :]
    return standardized, codes, means, scales, bounds, covariates, weights, variances, prior_mean, response


def test_code_block_tiles_stream_through_the_same_certified_solve() -> None:
    standardized, codes, means, scales, bounds, covariates, weights, variances, prior_mean, response = _coded_problem(41)
    dense = DenseDualSource(standardized, bounds)
    streamed = dual_solve.StreamedDualSource(_CodeTileSource(codes, means, scales, bounds, np, 1 << 26))
    solutions = []
    for source in (dense, streamed):
        models = dual_solve.DualModels(weights, variances, covariates)
        right = dual_solve.mean_right_hand_side(models, response, standardized @ prior_mean)
        count = dual_solve.PassCount()
        bound = _solve_bound(right)
        result = dual_solve.certified_block_cg(source, models, right, np.zeros_like(right), np.arange(MODEL_COUNT), bound, count, relaxed=True)
        assert np.all(result.residual_norm <= bound)
        solutions.append((result.solution, bound))
    (dense_solution, bound), (streamed_solution, _bound) = solutions
    assert np.all(np.linalg.norm(dense_solution - streamed_solution, axis=0) <= 2.0 * bound * (1.0 + standardized.shape[0] * EPS))


def _gaussian_problem(seed: int):
    """Quantitative models on fold masks, with strong sites and, in model 0, two negative sites (A stays PD)."""
    genotypes, bounds, covariates, weights, variances, prior_mean, response = _problem(seed)
    rng = np.random.default_rng(seed + 100)
    training = (weights > 0).astype(np.float64)
    noise = np.array([0.7, 0.9, 1.3, 1.1])
    precision = 1.0 / variances
    negative = np.sort(np.argsort(variances[:, 0], kind="stable")[-2:])
    root = np.sqrt(training[:, 0] / noise[0])
    weighted_covariates = root[:, None] * covariates
    design = (root[:, None] * genotypes) - weighted_covariates @ np.linalg.lstsq(weighted_covariates, root[:, None] * genotypes, rcond=None)[0]
    data = design.T @ design
    precision[negative, 0] = 0.0
    block = np.linalg.inv(data + np.diag(precision[:, 0]))[np.ix_(negative, negative)]
    precision[negative, 0] = -0.5 / np.linalg.eigvalsh(block)[-1]
    shift = rng.standard_normal(precision.shape) * np.sqrt(np.abs(precision))
    offsets = rng.standard_normal(response.shape) * 0.1
    return genotypes, bounds, covariates, training, noise, precision, shift, response, offsets, negative


def _grams(bounds, adjacent):
    """Window blocks equal to the source's blocks; the maps read only the blocks and whether cross-Grams exist."""
    from sv_pgs.marginal_variances import BlockGrams

    blocks = tuple(np.arange(start, stop) for start, stop in bounds)
    within = tuple(np.zeros((block.size, block.size)) for block in blocks)
    next_cross = tuple(np.zeros((blocks[index].size, blocks[index + 1].size)) for index in range(len(blocks) - 1)) if adjacent else ()
    return BlockGrams(blocks=blocks, within=within, next_cross=next_cross)


def _dense_gaussian(genotypes, covariates, training, noise, precision, shift, response, offsets, model):
    weights = training[:, model] / noise[model]
    root = np.sqrt(weights)
    weighted_covariates = root[:, None] * covariates
    projector = np.eye(genotypes.shape[0]) - weighted_covariates @ np.linalg.pinv(weighted_covariates)
    design = projector @ (root[:, None] * genotypes)
    posterior_precision = design.T @ design + np.diag(precision[:, model])
    mean = np.linalg.solve(posterior_precision, design.T @ (projector @ (root * (response[:, model] - offsets[:, model]))) + shift[:, model])
    remainder = response[:, model] - offsets[:, model] - genotypes @ mean
    alpha = np.linalg.solve(covariates.T @ (weights[:, None] * covariates), covariates.T @ (weights * remainder))
    residual = remainder - covariates @ alpha
    return posterior_precision, mean, alpha, float(np.sum(training[:, model] * residual * residual)), design


def test_the_dual_gaussian_is_the_dense_posterior_with_strong_and_negative_sites() -> None:
    genotypes, bounds, covariates, training, noise, precision, shift, response, offsets, negative = _gaussian_problem(51)
    source = DenseDualSource(genotypes, bounds)
    gaussian = dual_solve.DualGaussian(source=source, training=training, targets=response, offsets=offsets, covariates=covariates, grams=_grams(bounds, True), probe_count=4, seed=3)
    scales = np.array([np.sqrt(float(_dense_gaussian(genotypes, covariates, training, noise, precision, shift, response, offsets, model)[1]
                                     @ _dense_gaussian(genotypes, covariates, training, noise, precision, shift, response, offsets, model)[0]
                                     @ _dense_gaussian(genotypes, covariates, training, noise, precision, shift, response, offsets, model)[1]))
                       for model in range(MODEL_COUNT)])
    error_bound = np.sqrt(EPS) * scales
    certificate = gaussian.iterate(site_precision=precision, site_shift=shift, noise_variance=noise, error_bound=error_bound, probe_residual_ratio=np.sqrt(EPS))
    assert np.all(certificate.error_bound <= error_bound)
    assert set(negative) <= set(gaussian.bulk_solves[0].resolved)
    rss = gaussian.residual_sum_of_squares()
    for model in range(MODEL_COUNT):
        posterior_precision, mean, alpha, residual_sum, _design = _dense_gaussian(genotypes, covariates, training, noise, precision, shift, response, offsets, model)
        error = gaussian.mean[:, model] - mean
        rounding = np.linalg.cond(posterior_precision) * genotypes.shape[1] * EPS * scales[model]
        assert np.sqrt(float(error @ posterior_precision @ error)) <= float(certificate.error_bound[model]) + rounding
        np.testing.assert_allclose(gaussian.alpha[:, model], alpha, rtol=0.0, atol=np.sqrt(EPS) * np.abs(alpha).max() * np.linalg.cond(posterior_precision))
        assert abs(rss[model] - residual_sum) <= np.sqrt(EPS) * residual_sum * np.linalg.cond(posterior_precision)


@pytest.mark.parametrize("weighted", [False, True])
def test_compact_training_rows_preserve_probes_and_posterior(weighted):
    genotypes, bounds, covariates, training, noise, precision, shift, response, offsets, _ = _gaussian_problem(51)
    # Compare the same one-model likelihood and site parameters with
    # zero-weight people present versus physically omitted from the operator.
    model = 1
    selected = np.flatnonzero(training[:, model])
    weights = training[:, model:model + 1] * np.random.default_rng(52).uniform(0.01, 0.25, (training.shape[0], 1))
    fitted = []
    for indices in (np.arange(training.shape[0]), selected):
        gaussian = dual_solve.DualGaussian(
            source=DenseDualSource(genotypes[indices], bounds), training=training[indices, model:model + 1],
            targets=response[indices, model:model + 1], offsets=offsets[indices, model:model + 1], covariates=covariates[indices],
            grams=_grams(bounds, True), probe_count=4, seed=3,
            probe_sample_indices=indices if indices.size != training.shape[0] else None,
            sample_weights=weights[indices] if weighted else None,
        )
        gaussian.iterate(site_precision=precision[:, model:model + 1], site_shift=shift[:, model:model + 1],
                         noise_variance=noise[model:model + 1], error_bound=np.array([np.sqrt(EPS)]), probe_residual_ratio=np.sqrt(EPS))
        fitted.append(gaussian)
    full, compact = fitted
    np.testing.assert_array_equal(compact.probes, full.probes[selected])
    np.testing.assert_allclose(compact.mean, full.mean, rtol=np.sqrt(EPS), atol=np.sqrt(EPS))
    np.testing.assert_allclose(compact.alpha, full.alpha, rtol=np.sqrt(EPS), atol=np.sqrt(EPS))
    np.testing.assert_allclose(compact.unit_squares, full.unit_squares, rtol=genotypes.shape[0] * EPS)
    np.testing.assert_allclose(compact.residual_sum_of_squares(), full.residual_sum_of_squares(), rtol=np.sqrt(EPS))


def test_selected_probe_prefix_keeps_original_sample_random_numbers():
    selected = np.array([0, 4, 19, 31, 67])
    for columns in (1, 7, 64):
        full = dual_solve._probe_signs(123, 100, columns)
        np.testing.assert_array_equal(dual_solve._probe_signs(123, selected.size, columns, selected), full[selected])


def test_the_dual_gaussian_refresh_quantities_match_the_dense_bulk_operator() -> None:
    genotypes, bounds, covariates, training, noise, precision, shift, response, offsets, _negative = _gaussian_problem(52)
    halves = [piece for start, stop in bounds for piece in ((start, (start + stop) // 2), ((start + stop) // 2, stop))]
    for window_bounds, adjacent in ((bounds, True), (halves, False), (halves, True)):
        _check_refresh_quantities(genotypes, bounds, covariates, training, noise, precision, shift, response, offsets, window_bounds, adjacent)


def _check_refresh_quantities(genotypes, bounds, covariates, training, noise, precision, shift, response, offsets, window_bounds, adjacent) -> None:
    source = DenseDualSource(genotypes, bounds)
    ratio = np.sqrt(EPS)
    grams = _grams(window_bounds, adjacent)
    gaussian = dual_solve.DualGaussian(source=source, training=training, targets=response, offsets=offsets, covariates=covariates, grams=grams, probe_count=3, seed=4)
    gaussian.iterate(site_precision=precision, site_shift=shift, noise_variance=noise, error_bound=np.full(MODEL_COUNT, np.sqrt(EPS)), probe_residual_ratio=ratio)
    for model, solve in enumerate(gaussian.bulk_solves):
        _precision, _mean, _alpha, _rss, design = _dense_gaussian(genotypes, covariates, training, noise, precision, shift, response, offsets, model)
        bulk = np.setdiff1d(np.arange(genotypes.shape[1]), solve.resolved)
        bulk_operator = np.eye(genotypes.shape[0]) + design[:, bulk] @ (design[:, bulk] / precision[bulk, model][None, :]).T
        inverse = np.linalg.inv(bulk_operator)
        conditioning = np.linalg.cond(bulk_operator)
        if solve.resolved.size:
            design_resolved = design[:, solve.resolved]
            core = np.diag(precision[solve.resolved, model]) + design_resolved.T @ inverse @ design_resolved
            np.testing.assert_allclose(solve.resolved_core, core, rtol=0.0, atol=ratio * conditioning * np.abs(core).max() * genotypes.shape[0])
            cross = design.T @ inverse @ design_resolved
            from sv_pgs.marginal_variances import BulkSolve, window_cross

            reference = window_cross(BulkSolve(solve.site_precision, solve.resolved, solve.resolved_core, cross, solve.bulk_trace,
                                               solve.bulk_square_trace, solve.kernel_square_trace, solve.sample_count), grams)
            for block in range(len(grams.blocks)):
                np.testing.assert_array_equal(solve.resolved_cross.positions[block], reference.positions[block])
                np.testing.assert_allclose(solve.resolved_cross.values[block], reference.values[block], rtol=0.0,
                                           atol=ratio * conditioning * np.abs(cross).max() * genotypes.shape[0])
        # Over the covariates' complement, where Xt's columns lie.
        basis, _triangle = np.linalg.qr(np.sqrt(training[:, model])[:, None] * covariates)
        probes = gaussian.probes[:, gaussian.probe_models == model]
        probes = probes - basis @ (basis.T @ probes)
        count = float(training[:, model].sum()) - covariates.shape[1]
        assert solve.sample_count == count
        exact_trace = float(np.sum(probes * (inverse @ probes))) / (probes.shape[1] * count)
        # Each probe's quadratic form is off by at most ||z|| ||r|| <= ratio ||z||^2 (S_S >= I).
        assert abs(solve.bulk_trace - exact_trace) <= ratio * float(np.sum(probes * probes)) / (probes.shape[1] * count) * (1.0 + conditioning * genotypes.shape[0] * EPS)


def test_a_small_residual_column_keeps_its_own_direction_in_the_block() -> None:
    """Columns solved to different bounds differ in size by orders: each is a direction, however small beside the largest;
    a zero column and a repeated one are not."""
    values = np.random.default_rng(62).standard_normal((50, 3))
    block = np.column_stack([values[:, 0], 1e-12 * values[:, 1], np.zeros(50), 1e-6 * values[:, 2], 3.0 * values[:, 0]])
    basis = dual_solve._orthonormal_block(np, block)
    assert basis.shape == (50, 3)
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=50 * np.sqrt(EPS))
    np.testing.assert_allclose(basis @ (basis.T @ values), values, atol=50 * np.sqrt(EPS))


def test_the_marginal_variances_keep_their_accuracy_with_many_covariates() -> None:
    """A quarter as many covariates as people: the variances' far field is a trace over the covariates' complement. Over
    every sample it came out larger by the covariates' share, and the variances too small."""
    from sv_pgs.marginal_variances import BlockGrams, marginal_variances

    generator = np.random.default_rng(61)
    samples, variants, count = 400, 1200, 100
    genotypes = generator.standard_normal((samples, variants))
    covariates = np.column_stack([np.ones(samples), generator.standard_normal((samples, count - 1))])
    basis, _triangle = np.linalg.qr(covariates)
    design = genotypes - basis @ (basis.T @ genotypes)
    bounds = [(start, start + 60) for start in range(0, variants, 60)]
    # Every site alike and none a spike, so the far field is what decides the variances.
    precision = np.full((variants, 1), float(variants))
    grams = BlockGrams(
        blocks=tuple(np.arange(start, stop) for start, stop in bounds),
        within=tuple(design[:, start:stop].T @ design[:, start:stop] for start, stop in bounds), next_cross=(),
    )
    gaussian = dual_solve.DualGaussian(
        source=DenseDualSource(genotypes, bounds), training=np.ones((samples, 1)), targets=generator.standard_normal((samples, 1)),
        offsets=np.zeros((samples, 1)), covariates=covariates, grams=grams, probe_count=64, seed=6,
    )
    gaussian.iterate(site_precision=precision, site_shift=np.zeros((variants, 1)), noise_variance=np.ones(1), error_bound=np.array([np.sqrt(EPS)]), probe_residual_ratio=np.sqrt(EPS))
    solve = gaussian.bulk_solves[0]
    kernel_inverse = np.linalg.inv(np.eye(samples) + design @ design.T / variants)
    complement = np.eye(samples) - basis @ basis.T
    dense_trace = float(np.sum(complement * kernel_inverse)) / (samples - count)
    # Five standard errors of a Rademacher trace estimate, whose variance is at most 2 ||K^-1||_F^2 per probe.
    noise = 5.0 * np.sqrt(2.0 * float(np.sum((complement @ kernel_inverse) ** 2)) / 64) / (samples - count)
    assert abs(solve.bulk_trace - dense_trace) <= noise
    dense = np.diag(np.linalg.inv(design.T @ design + np.diag(precision[:, 0])))
    information = 1.0 - dense * precision[:, 0]
    estimated = 1.0 - marginal_variances(solve, grams) * precision[:, 0]
    assert abs(np.sum(estimated) / np.sum(information) - 1.0) <= noise / dense_trace


def test_the_dual_gaussian_draws_have_the_posterior_covariance() -> None:
    genotypes, bounds, covariates, training, noise, precision, shift, response, offsets, _negative = _gaussian_problem(53)
    source = DenseDualSource(genotypes, bounds)
    gaussian = dual_solve.DualGaussian(source=source, training=training, targets=response, offsets=offsets, covariates=covariates, grams=_grams(bounds, True), probe_count=2, seed=5)
    gaussian.iterate(site_precision=precision, site_shift=shift, noise_variance=noise, error_bound=np.full(MODEL_COUNT, np.sqrt(EPS)), probe_residual_ratio=np.sqrt(EPS))
    model = 0
    resolved_count = gaussian.bulk_solves[model].resolved.size
    variant_count, sample_count = genotypes.shape[1], genotypes.shape[0]
    draw_count = resolved_count + variant_count + sample_count
    resolved_noise = {other: np.zeros((gaussian.bulk_solves[other].resolved.size, 0)) for other in range(MODEL_COUNT) if other != model and gaussian.bulk_solves[other].resolved.size}
    resolved_noise[model] = np.hstack([np.eye(resolved_count), np.zeros((resolved_count, variant_count + sample_count))])
    prior_noise = np.hstack([np.zeros((variant_count, resolved_count)), np.eye(variant_count), np.zeros((variant_count, sample_count))])
    sample_noise = np.hstack([np.zeros((sample_count, resolved_count + variant_count)), np.eye(sample_count)])
    draw_models = np.zeros(draw_count, dtype=np.int64)
    bound = np.linalg.norm(sample_noise, axis=0) * np.sqrt(EPS) + np.sqrt(EPS)
    draws, _norms = gaussian.draws_from_noise(prior_noise=prior_noise, sample_noise=sample_noise, resolved_noise=resolved_noise, draw_models=draw_models, error_bound=bound)
    draw_map = draws - gaussian.mean[:, [model]]
    posterior_precision = _dense_gaussian(genotypes, covariates, training, noise, precision, shift, response, offsets, model)[0]
    target = np.linalg.inv(posterior_precision)
    assert np.linalg.norm(draw_map @ draw_map.T - target) <= np.linalg.cond(posterior_precision) * np.sqrt(EPS) * np.linalg.norm(target)


def test_posterior_solve_is_the_dense_inverse_with_negative_sites() -> None:
    genotypes, bounds, covariates, training, noise, precision, shift, response, offsets, negative = _gaussian_problem(57)
    source = DenseDualSource(genotypes, bounds)
    gaussian = dual_solve.DualGaussian(source=source, training=training, targets=response, offsets=offsets, covariates=covariates, grams=_grams(bounds, True), probe_count=2, seed=7)
    gaussian.iterate(site_precision=precision, site_shift=shift, noise_variance=noise, error_bound=np.full(MODEL_COUNT, np.sqrt(EPS)), probe_residual_ratio=np.sqrt(EPS))
    rng = np.random.default_rng(58)
    right = rng.standard_normal((genotypes.shape[1], 5))
    for model in (0, 1):
        posterior_precision = _dense_gaussian(genotypes, covariates, training, noise, precision, shift, response, offsets, model)[0]
        exact = np.linalg.solve(posterior_precision, right)
        scale = np.sqrt(np.einsum("pc,pq,qc->c", exact, posterior_precision, exact))
        bound = np.sqrt(EPS) * scale
        solved, certificate = gaussian.posterior_solve(right, model, bound)
        assert np.all(certificate <= bound)
        error = solved - exact
        energy = np.sqrt(np.einsum("pc,pq,qc->c", error, posterior_precision, error))
        assert np.all(energy <= certificate + np.linalg.cond(posterior_precision) * genotypes.shape[1] * EPS * scale)
    assert set(negative) <= set(gaussian.bulk_solves[0].resolved)


def test_solves_sharing_z_l_refine_it_only_where_it_limits_the_certificate() -> None:
    # A Krylov loop around posterior_solve asks the same relative accuracy of ever smaller right-hand sides. Each
    # is the first one scaled, so every certificate scales with it: once Z_L suffices for the first, it suffices
    # for all, and refining Z_L on every miss (the bulk's included) would compound it down to float64's floor.
    genotypes, bounds, covariates, training, noise, precision, shift, response, offsets, _negative = _gaussian_problem(57)
    source = DenseDualSource(genotypes, bounds)
    gaussian = dual_solve.DualGaussian(source=source, training=training, targets=response, offsets=offsets, covariates=covariates, grams=_grams(bounds, True), probe_count=2, seed=7)
    gaussian.iterate(site_precision=precision, site_shift=shift, noise_variance=noise, error_bound=np.full(MODEL_COUNT, np.sqrt(EPS)), probe_residual_ratio=np.sqrt(EPS))
    posterior_precision = _dense_gaussian(genotypes, covariates, training, noise, precision, shift, response, offsets, 0)[0]
    right = np.random.default_rng(59).standard_normal((genotypes.shape[1], 3))
    exact = np.linalg.solve(posterior_precision, right)
    relative = np.sqrt(np.sqrt(EPS))
    bound = relative * np.sqrt(np.einsum("pc,pq,qc->c", exact, posterior_precision, exact))

    def refinements() -> int:
        return sum(1 for label, _columns, _error in gaussian.count.records if label.startswith("posterior-resolved"))

    gaussian.posterior_solve(right, 0, bound)
    after_first = refinements()
    for power in range(1, 60):
        scale = 0.5**power
        solved, certificate = gaussian.posterior_solve(scale * right, 0, scale * bound)
        assert np.all(certificate <= scale * bound)
        error = solved - scale * exact
        rounding = np.linalg.cond(posterior_precision) * genotypes.shape[1] * EPS * scale * bound / relative
        assert np.all(np.sqrt(np.einsum("pc,pq,qc->c", error, posterior_precision, error)) <= certificate + rounding)
    assert refinements() == after_first


def test_a_solve_refines_a_loosely_solved_z_l_until_it_meets_its_bound() -> None:
    # Correlated columns and flat sites, Z_L solved with an answer asked to 1e-2 and then read by one asked to 1e-5. The error
    # Z_L leaves in the resolved rows is Z_L's: charged to the solve's own residual, it left Z_L as it was and every column
    # 500 times off. A right side on the resolved sites alone, or nearly, needs no CG at all: its answer still has to be the
    # one of the refined Z_L, which its certificate is about.
    rng = np.random.default_rng(1)
    sample_count, variant_count = 400, 1200
    raw = np.zeros((sample_count, variant_count))
    state = rng.standard_normal(sample_count)
    for column in range(variant_count):
        state = 0.95 * state + np.sqrt(1.0 - 0.95**2) * rng.standard_normal(sample_count)
        raw[:, column] = state
    genotypes = (raw - raw.mean(0)) / raw.std(0)
    bounds = [(start, start + 100) for start in range(0, variant_count, 100)]
    precision = variant_count * np.exp(rng.standard_normal((variant_count, 1)))
    sites = rng.choice(variant_count, 15, replace=False)
    precision[sites] = -5.0
    everywhere = rng.standard_normal((variant_count, 6))
    on_sites = np.zeros_like(everywhere)
    on_sites[sites] = everywhere[sites]
    posterior_precision = genotypes.T @ genotypes + np.diag(precision[:, 0])
    gaussian = dual_solve.DualGaussian(
        source=DenseDualSource(genotypes, bounds), training=np.ones((sample_count, 1)), targets=np.zeros((sample_count, 1)),
        offsets=np.zeros((sample_count, 1)), covariates=np.ones((sample_count, 1)), grams=_grams(bounds, False), probe_count=0, seed=1,
    )
    for right in (everywhere, on_sites, on_sites + 1e-9 * everywhere):
        gaussian.iterate(site_precision=precision, noise_variance=np.ones(1), probe_residual_ratio=1e-2, indefinite_core=True)
        with pytest.raises(RuntimeError, match="posterior_solve"):
            gaussian.information_solve(right, 0, 1e-2)
        for values, relative in ((everywhere[:, :1], 1e-2), (right, 1e-5)):
            exact = np.linalg.solve(posterior_precision, values)
            scale = np.sqrt(np.sum(exact * values, axis=0))
            solved, certificate = gaussian.posterior_solve(values, 0, relative * scale)
            assert np.all(certificate <= relative * scale)
            error = solved - exact
            rounding = variant_count * np.linalg.cond(posterior_precision) * EPS * scale
            assert np.all(np.sqrt(np.sum(error * (posterior_precision @ error), axis=0)) <= certificate + rounding)


def test_a_posterior_bound_below_float64_resolution_returns_the_floors_certificate() -> None:
    genotypes, bounds, covariates, training, noise, precision, shift, response, offsets, _negative = _gaussian_problem(57)
    source = DenseDualSource(genotypes, bounds)
    gaussian = dual_solve.DualGaussian(source=source, training=training, targets=response, offsets=offsets, covariates=covariates, grams=_grams(bounds, True), probe_count=2, seed=7)
    gaussian.iterate(site_precision=precision, site_shift=shift, noise_variance=noise, error_bound=np.full(MODEL_COUNT, np.sqrt(EPS)), probe_residual_ratio=np.sqrt(EPS))
    posterior_precision = _dense_gaussian(genotypes, covariates, training, noise, precision, shift, response, offsets, 0)[0]
    right = np.random.default_rng(60).standard_normal((genotypes.shape[1], 2))
    exact = np.linalg.solve(posterior_precision, right)
    solved, certificate = gaussian.posterior_solve(right, 0, np.zeros(2))
    # No solve certifies a zero error; the answer is float64's best, with the certificate it has.
    assert np.all(np.isfinite(certificate)) and np.all(certificate > 0.0)
    scale = np.sqrt(np.einsum("pc,pq,qc->c", exact, posterior_precision, exact))
    assert np.all(certificate <= np.sqrt(EPS) * scale)
    error = solved - exact
    assert np.all(np.sqrt(np.einsum("pc,pq,qc->c", error, posterior_precision, error)) <= certificate + np.linalg.cond(posterior_precision) * genotypes.shape[1] * EPS * scale)


def test_the_recursive_share_minimizes_the_cycles_digit_passes() -> None:
    for log_ratio, rate, scale, samples in ((np.log(1e6), 0.3, 50.0, 60000), (np.log(10.0), 1.2, 5.0, 3000), (0.5, 0.05, 400.0, 100000)):
        share = dual_solve.recursive_share(log_ratio, rate, scale, samples)
        assert 0.0 < share < 1.0

        def cost(value):
            iterations = (log_ratio + np.log(1.0 / value)) / rate
            inverse_error = 2 * scale * iterations * np.sqrt(np.exp(log_ratio) * value) / (1.0 - value)
            return iterations * max(0.0, np.log(np.sqrt(samples) * inverse_error))

        grid = np.linspace(share / 2, (1.0 + share) / 2, 2001)
        best = grid[np.argmin([cost(value) for value in grid])]
        # The stationary point is the grid's minimizer to within the grid's spacing.
        assert abs(best - share) <= grid[1] - grid[0]


def test_information_solve_gives_the_bulk_back_products_and_coupling() -> None:
    genotypes, bounds, covariates, training, noise, precision, shift, response, offsets, _negative = _gaussian_problem(59)
    source = DenseDualSource(genotypes, bounds)
    gaussian = dual_solve.DualGaussian(source=source, training=training, targets=response, offsets=offsets, covariates=covariates, grams=_grams(bounds, True), probe_count=2, seed=8)
    gaussian.iterate(site_precision=precision, site_shift=shift, noise_variance=noise, error_bound=np.full(MODEL_COUNT, np.sqrt(EPS)), probe_residual_ratio=np.sqrt(EPS))
    rng = np.random.default_rng(60)
    probes = rng.choice(np.array([-1.0, 1.0]), size=(genotypes.shape[1], 3))
    for model in (0, 2):
        resolved = gaussian.bulk_solves[model].resolved
        _posterior, _mean, _alpha, _rss, design = _dense_gaussian(genotypes, covariates, training, noise, precision, shift, response, offsets, model)
        bulk = np.setdiff1d(np.arange(genotypes.shape[1]), resolved)
        variances = np.zeros(genotypes.shape[1])
        variances[bulk] = 1.0 / precision[bulk, model]
        kernel = np.eye(genotypes.shape[0]) + (design * variances[None, :]) @ design.T
        image = design @ (variances[:, None] * probes)
        inverse_image = np.linalg.solve(kernel, image)
        design_resolved = design[:, resolved]
        resolved_duals = np.linalg.solve(kernel, design_resolved)
        core = np.diag(precision[resolved, model]) + design_resolved.T @ resolved_duals
        coupling = resolved_duals.T @ image
        w = inverse_image - resolved_duals @ np.linalg.solve(core, coupling - probes[resolved]) if resolved.size else inverse_image
        expected = design.T @ w
        tolerance = np.sqrt(EPS)
        back_products, resolved_coupling, residual_norm = gaussian.information_solve(probes, model, tolerance)
        assert np.all(residual_norm <= tolerance)
        conditioning = np.linalg.cond(kernel) * (np.linalg.cond(core) if resolved.size else 1.0)
        np.testing.assert_allclose(back_products, expected, rtol=0.0, atol=conditioning * np.sqrt(EPS) * np.abs(expected).max() * genotypes.shape[0])
        if resolved.size:
            np.testing.assert_allclose(resolved_coupling, coupling, rtol=0.0, atol=conditioning * np.sqrt(EPS) * np.abs(coupling).max() * genotypes.shape[0])


def _rank_losing_problem(seed: int):
    """Covariates of full rank on the cohort that lose it on a model's rows: model 1 is sex-restricted
    (its sex indicator equals the intercept there, age x female is zero), and model 2's training rows
    miss every member of a rare level. Model 1 also holds two strong variants that differ only off its
    rows, so both are spikes with one direction between them."""
    genotypes, bounds, covariates, weights, variances, prior_mean, response = _problem(seed)
    rng = np.random.default_rng(seed + 200)
    sample_count = genotypes.shape[0]
    sex = (rng.random(sample_count) < 0.5).astype(np.float64)
    age = rng.normal(0.0, 1.0, sample_count)
    rare = np.zeros(sample_count)
    rare[rng.choice(np.flatnonzero(weights[:, 2] == 0), 3, replace=False)] = 1.0
    covariates = np.column_stack([covariates, sex, age * (1.0 - sex), rare])
    assert np.linalg.matrix_rank(covariates) == covariates.shape[1]
    weights[:, 1] *= sex
    first, second = 10, 70
    rows = weights[:, 1] > 0
    genotypes[rows, second] = genotypes[rows, first]
    genotypes[~rows, second] = rng.standard_normal(int((~rows).sum()))
    variances[[first, second], 1] = 0.05
    return genotypes, bounds, covariates, weights, variances, prior_mean, response


def test_covariates_that_lose_rank_on_a_models_rows_are_projected_on_their_column_space() -> None:
    genotypes, bounds, covariates, weights, variances, prior_mean, response = _rank_losing_problem(21)
    source = DenseDualSource(genotypes, bounds)
    models = dual_solve.DualModels(weights, variances, covariates)
    count = dual_solve.PassCount()
    squares = dual_solve.column_squares(source, models, count)
    right = dual_solve.mean_right_hand_side(models, response, genotypes @ prior_mean)
    result = _exact_solve(source, models, right, count)
    mean = mean_from_dual(source, models, prior_mean, result.solution, count)
    for model in range(MODEL_COUNT):
        projector, design, precision, _operator = _dense(genotypes, covariates, weights, variances, model)
        expected_squares = np.sum(design * design, axis=0)
        np.testing.assert_allclose(squares[:, model], expected_squares, rtol=0.0, atol=genotypes.shape[0] * np.sqrt(EPS) * expected_squares.max())
        root = np.sqrt(weights[:, model])
        exact = np.linalg.solve(precision, design.T @ (projector @ (root * response[:, model])) + prior_mean[:, model] / variances[:, model])
        error = mean[:, model] - exact
        assert np.sqrt(float(error @ precision @ error)) <= float(result.residual_norm[model]) * (1.0 + np.linalg.cond(precision) * EPS * genotypes.shape[1])


def test_the_dual_gaussian_takes_rank_losing_covariates_and_missing_targets_off_its_rows() -> None:
    genotypes, bounds, covariates, weights, variances, _prior_mean, response = _rank_losing_problem(22)
    rng = np.random.default_rng(23)
    training = (weights > 0).astype(np.float64)
    noise = np.array([0.7, 0.9, 1.3, 1.1])
    precision = 1.0 / variances
    shift = rng.standard_normal(precision.shape) * np.sqrt(precision)
    offsets = rng.standard_normal(response.shape) * 0.1
    targets = np.where(training > 0, response, np.nan)
    source = DenseDualSource(genotypes, bounds)
    gaussian = dual_solve.DualGaussian(source=source, training=training, targets=targets, offsets=offsets, covariates=covariates, grams=_grams(bounds, True), probe_count=2, seed=9)
    gaussian.iterate(site_precision=precision, site_shift=shift, noise_variance=noise, error_bound=np.full(MODEL_COUNT, np.sqrt(EPS)), probe_residual_ratio=np.sqrt(EPS))
    rss = gaussian.residual_sum_of_squares()
    for model in range(MODEL_COUNT):
        rows = training[:, model] > 0
        weights_model = training[:, model] / noise[model]
        root = np.sqrt(weights_model)
        weighted_covariates = root[:, None] * covariates
        projector = np.eye(genotypes.shape[0]) - weighted_covariates @ np.linalg.pinv(weighted_covariates)
        design = projector @ (root[:, None] * genotypes)
        posterior_precision = design.T @ design + np.diag(precision[:, model])
        mean = np.linalg.solve(posterior_precision, design.T @ (projector @ (root * (response[:, model] - offsets[:, model]))) + shift[:, model])
        remainder = response[:, model] - offsets[:, model] - genotypes @ mean
        alpha = np.linalg.pinv(weighted_covariates) @ (root * remainder)
        residual = remainder - covariates @ alpha
        conditioning = np.linalg.cond(posterior_precision)
        scale = np.sqrt(float(mean @ posterior_precision @ mean))
        error = gaussian.mean[:, model] - mean
        assert np.all(np.isfinite(gaussian.mean[:, model]))
        assert np.sqrt(float(error @ posterior_precision @ error)) <= np.sqrt(EPS) + conditioning * genotypes.shape[1] * EPS * scale
        # The coefficients are the minimum-norm ones: unique on the covariates' column space of the model's rows.
        np.testing.assert_allclose(gaussian.alpha[:, model], alpha, rtol=0.0, atol=np.sqrt(EPS) * np.abs(alpha).max() * conditioning)
        fitted = covariates[rows] @ alpha
        np.testing.assert_allclose((covariates @ gaussian.alpha[:, model])[rows], fitted, rtol=0.0, atol=np.sqrt(EPS) * np.abs(fitted).max() * conditioning)
        residual_sum = float(np.sum(training[:, model] * residual * residual))
        assert abs(rss[model] - residual_sum) <= np.sqrt(EPS) * residual_sum * conditioning


def test_missing_targets_off_a_models_rows_are_never_read() -> None:
    genotypes, bounds, covariates, training, noise, precision, shift, response, offsets, _negative = _gaussian_problem(61)
    source = DenseDualSource(genotypes, bounds)
    fits = []
    for targets in (np.where(training > 0, response, 0.0), np.where(training > 0, response, np.nan)):
        gaussian = dual_solve.DualGaussian(source=source, training=training, targets=targets, offsets=offsets, covariates=covariates, grams=_grams(bounds, True), probe_count=2, seed=10)
        gaussian.iterate(site_precision=precision, site_shift=shift, noise_variance=noise, error_bound=np.full(MODEL_COUNT, np.sqrt(EPS)), probe_residual_ratio=np.sqrt(EPS))
        fits.append((gaussian.mean, gaussian.alpha, gaussian.residual_sum_of_squares()))
    for filled, missing in zip(*fits):
        np.testing.assert_array_equal(missing, filled)
    with np.testing.assert_raises(ValueError):
        dual_solve.DualGaussian(source=source, training=training, targets=np.where(training > 0, np.nan, response), offsets=offsets, covariates=covariates, grams=_grams(bounds, True), probe_count=2, seed=10)


def test_a_residual_that_is_not_finite_is_never_certified() -> None:
    genotypes, source, models, _covariates, _weights, _variances, prior_mean, response = _setup(26)
    right = dual_solve.mean_right_hand_side(models, response, genotypes @ prior_mean)
    right[5, 1] = np.nan
    with np.testing.assert_raises(FloatingPointError):
        _exact_solve(source, models, right, dual_solve.PassCount())


def test_each_models_covariate_whitener_projects_onto_its_rows_covariates_when_they_lose_rank() -> None:
    # A model's rows can take the covariates' rank away (a sex-restricted trait, a fold without a level): W^1/2 C F, F
    # its whitener (F F' = (C'W C)^+), is still an orthonormal basis of W^1/2 C's columns, so its rows' squared norms
    # are the projector's diagonal.
    _genotypes, _bounds, covariates, weights, variances, _prior_mean, _response = _rank_losing_problem(24)
    training = (weights > 0).astype(np.float64)
    noise = np.array([0.7, 0.9, 1.3, 1.1])
    models = dual_solve.DualModels(training / noise[None, :], variances, covariates)
    for model in (1, 2):
        weighted_covariates = np.sqrt(training[:, model] / noise[model])[:, None] * covariates
        assert np.linalg.matrix_rank(weighted_covariates) < covariates.shape[1]
        projector = weighted_covariates @ np.linalg.pinv(weighted_covariates)
        whitened = weighted_covariates @ models.covariate_factor[model]
        np.testing.assert_allclose(np.sum(whitened * whitened, axis=1), np.diag(projector), rtol=0.0, atol=np.sqrt(EPS))


def _identity_draws(gaussian, model, variant_count, sample_count):
    """Unit noise columns, so the draws minus the mean are the draw map M itself."""
    resolved_count = gaussian.bulk_solves[model].resolved.size
    draw_count = resolved_count + variant_count + sample_count
    resolved_noise = {other: np.zeros((solve.resolved.size, 0)) for other, solve in enumerate(gaussian.bulk_solves) if other != model and solve.resolved.size}
    if resolved_count:
        resolved_noise[model] = np.hstack([np.eye(resolved_count), np.zeros((resolved_count, variant_count + sample_count))])
    prior_noise = np.hstack([np.zeros((variant_count, resolved_count)), np.eye(variant_count), np.zeros((variant_count, sample_count))])
    sample_noise = np.hstack([np.zeros((sample_count, resolved_count + variant_count)), np.eye(sample_count)])
    return prior_noise, sample_noise, resolved_noise, np.full(draw_count, model, dtype=np.int64)


def _draw_map_deviation(draw_map, posterior_precision):
    """||A^1/2 (M M' - A^-1) A^1/2||_2, the largest |eigenvalue| of M M' A - I (similar to the symmetric form)."""
    return float(np.max(np.abs(np.linalg.eigvals(draw_map @ (draw_map.T @ posterior_precision) - np.eye(posterior_precision.shape[0])))))


def test_the_draws_certificate_covers_the_resolved_sites_after_a_loose_refresh() -> None:
    # A refresh at a quarter of float64's digits leaves Z_L and the core that far from exact; draws asked for
    # sqrt(eps) must still meet it. With an exact map M (A^1/2 M M' A^1/2 = I) and columns off by at most their
    # A-norm certificates c, ||A^1/2 (M_hat M_hat' - A^-1) A^1/2|| <= 2 s + s^2 with s^2 = sum c^2.
    genotypes, bounds, covariates, training, noise, precision, shift, response, offsets, _negative = _gaussian_problem(53)
    source = DenseDualSource(genotypes, bounds)
    gaussian = dual_solve.DualGaussian(source=source, training=training, targets=response, offsets=offsets, covariates=covariates, grams=_grams(bounds, True), probe_count=2, seed=5)
    gaussian.iterate(site_precision=precision, site_shift=shift, noise_variance=noise, error_bound=np.full(MODEL_COUNT, EPS**0.25), probe_residual_ratio=EPS**0.25)
    model = 0
    assert gaussian.bulk_solves[model].resolved.size
    sample_count, variant_count = genotypes.shape
    prior_noise, sample_noise, resolved_noise, draw_models = _identity_draws(gaussian, model, variant_count, sample_count)
    bound = np.full(draw_models.size, np.sqrt(EPS))
    draws, certificates = gaussian.draws_from_noise(prior_noise=prior_noise, sample_noise=sample_noise, resolved_noise=resolved_noise, draw_models=draw_models, error_bound=bound)
    assert np.all(certificates <= bound)
    posterior_precision = _dense_gaussian(genotypes, covariates, training, noise, precision, shift, response, offsets, model)[0]
    spread = float(np.sqrt(np.sum(np.square(certificates))))
    rounding = draw_models.size * np.linalg.cond(posterior_precision) * EPS
    assert _draw_map_deviation(draws - gaussian.mean[:, [model]], posterior_precision) <= 2.0 * spread + spread * spread + rounding


def test_only_the_few_sites_far_above_the_rest_are_resolved() -> None:
    """With more people than variants, equal sites stay however strong a ridge makes them, and one, two or three sites far above
    the rest go, though two equal ones hide each other from any comparison with the others' spectrum. Each solve is the dense one."""
    rng = np.random.default_rng(67)
    sample_count, variant_count = 400, 100
    raw = rng.standard_normal((sample_count, variant_count))
    genotypes = (raw - raw.mean(0)) / raw.std(0)
    spike = 5.0
    bounds = [(0, 40), (40, variant_count)]
    training, noise = np.ones((sample_count, 1)), np.ones(1)
    for outliers, strength in (([], 1.0), ([3, 50, 98], 100.0), ([50], 1e8), ([3, 50], 1e8)):
        precision = np.full((variant_count, 1), sample_count / spike)
        precision[outliers] /= strength
        gaussian = dual_solve.DualGaussian(
            source=DenseDualSource(genotypes, bounds), training=training, targets=np.zeros((sample_count, 1)), offsets=np.zeros((sample_count, 1)),
            covariates=np.ones((sample_count, 1)), grams=_grams(bounds, True), probe_count=0, seed=1,
        )
        gaussian.iterate(site_precision=precision, noise_variance=noise, probe_residual_ratio=np.sqrt(EPS))
        assert gaussian.resolved_count == len(outliers)
        right = rng.standard_normal((variant_count, 2))
        posterior_precision = genotypes.T @ genotypes + np.diag(precision[:, 0])
        solution, certificate = gaussian.posterior_solve(right, 0, np.full(2, 1e-9))
        error = solution - np.linalg.solve(posterior_precision, right)
        rounding = variant_count * np.linalg.cond(posterior_precision) * EPS
        assert np.all(np.sqrt(np.sum(error * (posterior_precision @ error), axis=0)) <= certificate + rounding)


def test_the_resolved_sites_fit_the_ledger(monkeypatch) -> None:
    """Three sites far above 37 strong ones and memory for three more columns: the three strongest go and the solve is still the dense one.
    A solve as wide as the equal sites are many eliminates them all, unless the ledger is full."""
    assert [dual_solve.resolved_spikes(np.full(100, 5.0), columns, room, 400, np).size for columns, room in ((1, 100), (129, 100), (129, 0))] == [0, 100, 0]
    rng = np.random.default_rng(68)
    sample_count, variant_count = 300, 90
    raw = rng.standard_normal((sample_count, variant_count))
    genotypes = (raw - raw.mean(0)) / raw.std(0)
    precision = np.full((variant_count, 1), float(sample_count))
    precision[:40, 0] /= np.concatenate([np.geomspace(1e3, 1e4, 37), [1e8, 2e8, 3e8]])
    ledger: list[MemoryBroker] = []

    class ReservingSource(DenseDualSource):
        def blocks(self):
            with ledger[-1].reserve(HOST, 2 * 50 * sample_count, "a pass's codes") if ledger else contextlib.nullcontext():
                yield from super().blocks()

    source = ReservingSource(genotypes, [(0, 50), (50, variant_count)])
    gaussian = dual_solve.DualGaussian(
        source=source, training=np.ones((sample_count, 1)), targets=np.zeros((sample_count, 1)),
        offsets=np.zeros((sample_count, 1)), covariates=np.ones((sample_count, 1)), grams=_grams([(0, 50), (50, variant_count)], True), probe_count=0, seed=1,
    )
    gaussian.iterate(site_precision=precision, noise_variance=np.ones(1), probe_residual_ratio=np.sqrt(EPS))
    assert gaussian.resolved_count == 40
    pass_bytes, column_bytes = dual_solve.solve_bytes(source)
    ledger.append(MemoryBroker({HOST: pass_bytes + 3 * column_bytes}))
    monkeypatch.setattr(dual_solve, "current_broker", lambda: ledger[-1])
    gaussian.iterate(site_precision=precision, noise_variance=np.ones(1), probe_residual_ratio=np.sqrt(EPS))
    np.testing.assert_array_equal(gaussian._resolved[0], [37, 38, 39])
    twins = dual_solve.DualGaussian(
        source=source, training=np.ones((sample_count, 2)), targets=np.zeros((sample_count, 2)),
        offsets=np.zeros((sample_count, 2)), covariates=np.ones((sample_count, 1)), grams=_grams([(0, 50), (50, variant_count)], True), probe_count=0, seed=1,
    )
    # Room for the 40 columns that one model alone would take: two models get their three far sites each, not one all and one none.
    ledger.append(MemoryBroker({HOST: pass_bytes + 40 * column_bytes}))
    twins.iterate(site_precision=np.repeat(precision, 2, axis=1), noise_variance=np.ones(2), probe_residual_ratio=np.sqrt(EPS))
    assert [twins._resolved[model].tolist() for model in range(2)] == [[37, 38, 39], [37, 38, 39]]
    ledger.pop()
    with pytest.raises(MemoryError):  # every site must go, and there is room for three
        gaussian.iterate(site_precision=-precision, noise_variance=np.ones(1), probe_residual_ratio=np.sqrt(EPS), indefinite_core=True)
    right = rng.standard_normal((variant_count, 2))
    posterior_precision = genotypes.T @ genotypes + np.diag(precision[:, 0])
    solution, certificate = gaussian.posterior_solve(right, 0, np.full(2, 1e-6))
    error = solution - np.linalg.solve(posterior_precision, right)
    rounding = variant_count * np.linalg.cond(posterior_precision) * EPS
    assert np.all(np.sqrt(np.sum(error * (posterior_precision @ error), axis=0)) <= certificate + rounding)


@pytest.mark.parametrize("model_count", [1, 2])
@pytest.mark.parametrize("with_mean", [True, False])
def test_a_factor_holds_no_more_than_it_charges(monkeypatch, with_mean, model_count) -> None:
    """Two factors in a row, the second after a move of the sites, each formed with a mean or by the first response that reads it:
    their peak, and what stays, as tracemalloc counts them (every NumPy allocation), against the shared ledger's. A pass's
    bytes, and those of a response's own column, are the caller's to charge."""
    rng = np.random.default_rng(71)
    sample_count, variant_count, block = 6000, 48, 24
    raw = rng.standard_normal((sample_count, variant_count))
    genotypes = (raw - raw.mean(0)) / raw.std(0)
    bounds = [(start, start + block) for start in range(0, variant_count, block)]
    precision = np.full((variant_count, model_count), float(sample_count))
    precision[:30] /= np.geomspace(1e7, 1e8, 30)[:, None]
    broker = MemoryBroker({HOST: 1 << 40})
    monkeypatch.setattr(dual_solve, "current_broker", lambda: broker)
    shape = (sample_count, model_count)
    gaussian = dual_solve.DualGaussian(
        source=DenseDualSource(genotypes, bounds), training=np.ones(shape), targets=rng.standard_normal(shape), offsets=np.zeros(shape),
        covariates=np.ones((sample_count, 1)), grams=_grams(bounds, True), probe_count=0, seed=1,
    )
    own, uncharged = broker.held(HOST), sum(dual_solve.solve_bytes(gaussian.source))
    tracemalloc.start()
    try:
        for strength in (1.0, 3.0):
            tracemalloc.reset_peak()
            mean = {"site_shift": np.zeros((variant_count, model_count)), "error_bound": np.full(model_count, 1e-6)} if with_mean else {}
            gaussian.iterate(site_precision=precision / strength, noise_variance=np.ones(model_count), probe_residual_ratio=np.sqrt(EPS), **mean)
            for model in range(model_count):
                gaussian.posterior_solve(np.ones((variant_count, 1)), model, 1e-6)
            kept, peak = tracemalloc.get_traced_memory()
            assert gaussian.resolved_count == 30 * model_count
            assert peak <= broker.peak(HOST) - own + uncharged
            assert kept <= broker.held(HOST) - own + uncharged
    finally:
        tracemalloc.stop()
    del gaussian
    assert broker.held(HOST) == 0


def _all_resolved_problem(seed: int):
    """p < n with every site flat: each is resolved, so S_S = I exactly, and the data alone make the posterior proper."""
    rng = np.random.default_rng(seed)
    sample_count, variant_count, block = 40, 12, 6
    raw = rng.standard_normal((sample_count, variant_count))
    genotypes = (raw - raw.mean(0)) / raw.std(0)
    bounds = [(start, start + block) for start in range(0, variant_count, block)]
    covariates = np.column_stack([np.ones(sample_count), rng.standard_normal((sample_count, 2))])
    training = np.ones((sample_count, 1))
    noise = np.ones(1)
    precision = np.zeros((variant_count, 1))
    shift = rng.standard_normal((variant_count, 1))
    response = rng.standard_normal((sample_count, 1))
    offsets = np.zeros((sample_count, 1))
    return genotypes, bounds, covariates, training, noise, precision, shift, response, offsets


def test_an_identity_bulk_operator_solves_unit_draws_in_one_exact_step() -> None:
    # Every site resolved: S_S = I, and unit sample-noise columns are solved exactly by the first block step,
    # leaving a zero worst residual ratio (which the cycle's contraction estimate must not divide by).
    genotypes, bounds, covariates, training, noise, precision, shift, response, offsets = _all_resolved_problem(61)
    source = DenseDualSource(genotypes, bounds)
    gaussian = dual_solve.DualGaussian(source=source, training=training, targets=response, offsets=offsets, covariates=covariates, grams=_grams(bounds, True), probe_count=2, seed=9)
    gaussian.iterate(site_precision=precision, site_shift=shift, noise_variance=noise, error_bound=np.full(1, np.sqrt(EPS)), probe_residual_ratio=np.sqrt(EPS))
    sample_count, variant_count = genotypes.shape
    assert gaussian.bulk_solves[0].resolved.size == variant_count
    prior_noise, sample_noise, resolved_noise, draw_models = _identity_draws(gaussian, 0, variant_count, sample_count)
    bound = np.full(draw_models.size, np.sqrt(EPS))
    draws, certificates = gaussian.draws_from_noise(prior_noise=prior_noise, sample_noise=sample_noise, resolved_noise=resolved_noise, draw_models=draw_models, error_bound=bound)
    posterior_precision = _dense_gaussian(genotypes, covariates, training, noise, precision, shift, response, offsets, 0)[0]
    spread = float(np.sqrt(np.sum(np.square(certificates))))
    rounding = draw_models.size * np.linalg.cond(posterior_precision) * EPS
    assert _draw_map_deviation(draws - gaussian.mean[:, [0]], posterior_precision) <= 2.0 * spread + spread * spread + rounding


def test_an_infinite_information_tolerance_needs_no_solve() -> None:
    # information_solve_tolerance is +inf when every site is resolved; the bulk image is then zero, and its bound
    # must be 0, not inf * 0.
    genotypes, bounds, covariates, training, noise, precision, shift, response, offsets = _all_resolved_problem(63)
    source = DenseDualSource(genotypes, bounds)
    gaussian = dual_solve.DualGaussian(source=source, training=training, targets=response, offsets=offsets, covariates=covariates, grams=_grams(bounds, True), probe_count=2, seed=10)
    gaussian.iterate(site_precision=precision, site_shift=shift, noise_variance=noise, error_bound=np.full(1, np.sqrt(EPS)), probe_residual_ratio=np.sqrt(EPS))
    probes = np.random.default_rng(64).choice(np.array([-1.0, 1.0]), size=(genotypes.shape[1], 3))
    with np.errstate(invalid="raise", over="raise"):
        back_products, coupling, _residual_norm = gaussian.information_solve(probes, 0, np.inf)

    posterior_precision = _dense_gaussian(genotypes, covariates, training, noise, precision, shift, response, offsets, 0)[0]
    expected = np.linalg.solve(posterior_precision, probes)
    covariance = covariance_products(gaussian.bulk_solves[0], probes, back_products, coupling)
    np.testing.assert_allclose(covariance, expected, rtol=0.0, atol=np.linalg.cond(posterior_precision) * genotypes.shape[1] * EPS * np.abs(expected).max())


def test_information_products_stay_within_their_bound_after_a_loose_refresh() -> None:
    # A refresh at a quarter of float64's digits leaves Z_L that far off, and model 0's negative sites make its
    # core nearly singular; the returned bound on ||w_hat - w|| / ||u|| must cover the resolved correction too.
    # Xt'(w_hat - w) is then at most ||Xt||_2 times that bound times ||u|| per column.
    genotypes, bounds, covariates, training, noise, precision, shift, response, offsets, _negative = _gaussian_problem(59)
    source = DenseDualSource(genotypes, bounds)
    gaussian = dual_solve.DualGaussian(source=source, training=training, targets=response, offsets=offsets, covariates=covariates, grams=_grams(bounds, True), probe_count=2, seed=8)
    gaussian.iterate(site_precision=precision, site_shift=shift, noise_variance=noise, error_bound=np.full(MODEL_COUNT, EPS**0.25), probe_residual_ratio=EPS**0.25)
    model = 0
    resolved = gaussian.bulk_solves[model].resolved
    assert np.any(precision[resolved, model] < 0.0)
    probes = np.random.default_rng(60).choice(np.array([-1.0, 1.0]), size=(genotypes.shape[1], 3))
    _posterior, _mean, _alpha, _rss, design = _dense_gaussian(genotypes, covariates, training, noise, precision, shift, response, offsets, model)
    bulk = np.setdiff1d(np.arange(genotypes.shape[1]), resolved)
    variances = np.zeros(genotypes.shape[1])
    variances[bulk] = 1.0 / precision[bulk, model]
    kernel = np.eye(genotypes.shape[0]) + (design * variances[None, :]) @ design.T
    image = design @ (variances[:, None] * probes)
    resolved_duals = np.linalg.solve(kernel, design[:, resolved])
    core = np.diag(precision[resolved, model]) + design[:, resolved].T @ resolved_duals
    w = np.linalg.solve(kernel, image) - resolved_duals @ np.linalg.solve(core, resolved_duals.T @ image - probes[resolved])
    expected = design.T @ w
    tolerance = np.sqrt(EPS)
    back_products, _coupling, relative = gaussian.information_solve(probes, model, tolerance)
    assert np.all(relative <= tolerance)
    conditioning = np.linalg.cond(kernel) * np.linalg.cond(core)
    rounding = genotypes.shape[0] * conditioning * EPS * np.abs(expected).max()
    allowed = np.linalg.norm(design, 2) * relative * np.linalg.norm(image, axis=0) + rounding
    assert np.all(np.linalg.norm(back_products - expected, axis=0) <= allowed)


def test_an_indefinite_resolved_core_is_solved_exactly_on_the_linear_response_route() -> None:
    # A resolved core with a negative site: refused as a Gaussian's, factored as a linear response's (core = F J F'),
    # whose solve is core's own inverse and whose bound reads min |lambda|.
    rng = np.random.default_rng(3)
    design = rng.normal(size=(40, 4))
    duals = 0.1 * design
    # site -30 against a Gram diagonal near 0.1 x 40 = 4: the core has a negative eigenvalue
    precision = np.array([-30.0, 0.5, 1.0, -0.2])
    residual = np.zeros_like(design)
    with pytest.raises(np.linalg.LinAlgError):
        dual_solve.resolved_block(np, design, precision, duals, residual)
    block = dual_solve.resolved_block(np, design, precision, duals, residual, indefinite=True)
    assert block.indefinite
    right = rng.normal(size=(4, 3))
    np.testing.assert_allclose(dual_solve._core_solve(np, block, right), np.linalg.solve(block.core, right), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(block.factor @ np.diag(block.signs) @ block.factor.T, block.core, rtol=1e-12, atol=1e-12)
    lowest, _residual_norm, delta = dual_solve.core_bounds(np, block)
    assert lowest == pytest.approx(float(np.min(np.abs(np.linalg.eigvalsh(block.core)))), rel=1e-12)
    assert delta == 0.0
    # A PD core keeps its Cholesky factor and no signs.
    positive = dual_solve.resolved_block(np, design, np.abs(precision) + 1.0, duals, residual, indefinite=True)
    assert positive.signs is None and not positive.indefinite


def test_a_warm_started_posterior_solve_is_the_dense_inverse_and_takes_fewer_iterations() -> None:
    """``posterior_solve`` started from a previous solve's duals (``last_posterior_duals``) for the same right-hand
    sides at nearby sites: the answer meets its certificate against the dense inverse as a cold solve does, in no more
    CG iterations than the cold one."""
    genotypes, bounds, covariates, training, noise, precision, shift, response, offsets, _negative = _gaussian_problem(57)
    source = DenseDualSource(genotypes, bounds)
    gaussian = dual_solve.DualGaussian(source=source, training=training, targets=response, offsets=offsets, covariates=covariates, grams=_grams(bounds, True), probe_count=2, seed=7)
    rng = np.random.default_rng(58)
    right = rng.standard_normal((genotypes.shape[1], 5))
    gaussian.iterate(site_precision=precision, site_shift=shift, noise_variance=noise, error_bound=np.full(MODEL_COUNT, np.sqrt(EPS)), probe_residual_ratio=np.sqrt(EPS))
    model = 0
    posterior_precision = _dense_gaussian(genotypes, covariates, training, noise, precision, shift, response, offsets, model)[0]
    exact = np.linalg.solve(posterior_precision, right)
    bound = np.sqrt(EPS) * np.sqrt(np.einsum("pc,pq,qc->c", exact, posterior_precision, exact))
    gaussian.posterior_solve(right, model, bound)
    held = gaussian.last_posterior_duals.copy()
    nearby = precision * (1.0 + 1e-3)
    gaussian.iterate(site_precision=nearby, site_shift=shift, noise_variance=noise, error_bound=np.full(MODEL_COUNT, np.sqrt(EPS)), probe_residual_ratio=np.sqrt(EPS))
    posterior_precision = _dense_gaussian(genotypes, covariates, training, noise, nearby, shift, response, offsets, model)[0]
    exact = np.linalg.solve(posterior_precision, right)
    scale = np.sqrt(np.einsum("pc,pq,qc->c", exact, posterior_precision, exact))
    bound = np.sqrt(EPS) * scale
    passes = []
    for start in (None, held):
        before = gaussian.count.passes
        solved, certificate = gaussian.posterior_solve(right, model, bound, start)
        passes.append(gaussian.count.passes - before)
        assert np.all(certificate <= bound)
        error = solved - exact
        energy = np.sqrt(np.einsum("pc,pq,qc->c", error, posterior_precision, error))
        assert np.all(energy <= certificate + np.linalg.cond(posterior_precision) * genotypes.shape[1] * EPS * scale)
    assert passes[1] <= passes[0], passes
    # Where Z_L need not be refined, a solve reads the design once for its right-hand side, once per CG iteration, and once
    # for its exact residual and its answer together.
    before = gaussian.count.passes
    solved, certificate = gaussian.posterior_solve(right, model, 1e4 * bound)
    labels = [label for label, _columns, _error in gaussian.count.records[before:]]
    assert len(labels) > 2 and labels == ["resolved-design", *(f"posterior:{step}" for step in range(len(labels) - 2)), "posterior:exact"]
    error = solved - exact
    assert np.all(np.sqrt(np.einsum("pc,pq,qc->c", error, posterior_precision, error)) <= certificate * (1.0 + np.sqrt(EPS)))


def test_an_iterate_with_no_shift_leaves_the_factor_to_the_first_solve() -> None:
    """No ``site_shift`` (the mean-field route): ``iterate`` reads nothing. A model's first ``posterior_solve`` solves its
    resolved sites' columns with its own, one read to form them all, one per CG iteration and one for every exact residual
    and the answer; the next solve reads only its own columns. Each meets its certificate against the dense inverse, and the
    mean and its pieces are unset rather than left at an older iterate's."""
    genotypes, bounds, covariates, training, noise, precision, shift, response, offsets, _negative = _gaussian_problem(57)
    right = np.random.default_rng(58).standard_normal((genotypes.shape[1], 5))
    gaussian = dual_solve.DualGaussian(
        source=DenseDualSource(genotypes, bounds), training=training, targets=response, offsets=offsets, covariates=covariates,
        grams=_grams(bounds, True), probe_count=0, seed=7,
    )
    # Every site far above its column's square: none is a spike, and none is resolved.
    for sites in (precision, precision * (1.0 + 1e-3), np.full(precision.shape, 1e3 * float(np.max(gaussian.unit_squares / noise)))):
        reads = gaussian.count.passes
        gaussian.iterate(site_precision=sites, noise_variance=noise, probe_residual_ratio=np.sqrt(EPS), indefinite_core=True)
        assert gaussian.count.passes == reads
        for model in range(MODEL_COUNT):
            posterior_precision = _dense_gaussian(genotypes, covariates, training, noise, sites, shift, response, offsets, model)[0]
            for width in (gaussian._resolved[model].size, 0):
                before = len(gaussian.count.records)
                solved, certificate = gaussian.posterior_solve(right, model, np.full(right.shape[1], 1e-6))
                records = gaussian.count.records[before:]
                assert records[0][:2] == ("resolved-design", width + right.shape[1])
                assert records[-1][:2] == ("posterior:exact", width + right.shape[1])
                assert all(label.startswith("posterior:") for label, _columns, _error in records[1:])
                error = solved - np.linalg.solve(posterior_precision, right)
                assert np.all(certificate <= 1e-6)
                assert np.all(np.sqrt(np.sum(error * (posterior_precision @ error), axis=0)) <= 1e-6 * (1.0 + 1e-3))
    assert gaussian.resolved_count == 0
    assert gaussian.mean is None and gaussian.genetic_image is None and gaussian.alpha is None
    assert gaussian.linear_predictor is None and gaussian.bulk_solves == []


def test_a_single_models_complement_is_the_per_column_one() -> None:
    # Every column one model's takes the thin products (W^1/2 C) F F' (W^1/2 C)' v; columns of several models take the
    # per-column factors. Both are [W^1/2] (I - H_m) [W^1/2] v with H_m the dense projector, whatever the covariates' rank.
    _genotypes, _bounds, covariates, weights, variances, _prior_mean, _response = _rank_losing_problem(31)
    models = dual_solve.DualModels(weights, variances, covariates)
    values = np.random.default_rng(31).standard_normal((covariates.shape[0], 5))
    for model in range(weights.shape[1]):
        root = np.sqrt(weights[:, model])
        weighted = root[:, None] * covariates
        complement = np.eye(covariates.shape[0]) - weighted @ np.linalg.pinv(weighted)
        single = np.full(values.shape[1], model, dtype=np.int64)
        mixed = np.array([model, (model + 1) % weights.shape[1], model, model, model], dtype=np.int64)
        np.testing.assert_allclose(models.complement(values, single), complement @ values, rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(models.sample_to_design(values, single), root[:, None] * (complement @ values), rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(models.complement(values, mixed)[:, 0], (complement @ values)[:, 0], rtol=0.0, atol=1e-10)
