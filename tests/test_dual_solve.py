"""The dual Stage 2 E-step against dense linear algebra.

Every tolerance is a rounding bound: a quantity computed through a system of condition number
kappa in float64 carries relative error <= dimension * kappa * eps.
"""

from __future__ import annotations

import contextlib
import sys
import tracemalloc
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs import dual_solve
from sv_pgs.memory_broker import HOST, MemoryBroker
from sv_pgs.together import side_by_side
from tests.oracles import DenseDualSource, mean_from_dual, rounded_operand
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
    one_block = (genotypes[:, :100], bounds[:1], weights, variances[:100], covariates, right, column_models, bound)  # loads the kernels
    residual_norm, iterations = run_within_budget(
        budgeted_solve, genotypes, bounds, weights, variances, covariates, right, column_models, bound, working_bytes=budget, warmup=one_block
    )
    assert np.all(residual_norm <= bound)
    assert iterations > 0
    with pytest.raises(AssertionError, match="past its working_bytes budget"):
        run_within_budget(reserve, genotypes.shape[1], column_models.size, working_bytes=budget)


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
    genotypes, bounds, covariates, weights, variances, _prior_mean, _response = _problem(seed)
    training = (weights > 0).astype(np.float64)
    noise = np.array([0.7, 0.9, 1.3, 1.1])
    precision = 1.0 / variances
    negative = np.sort(np.argsort(variances[:, 0], kind="stable")[-2:])
    precision[negative, 0] = 0.0
    block = np.linalg.inv(_dense_precision(genotypes, covariates, training, noise, precision, 0))[np.ix_(negative, negative)]
    precision[negative, 0] = -0.5 / np.linalg.eigvalsh(block)[-1]
    return genotypes, bounds, covariates, training, noise, precision, negative


def _dense_precision(genotypes, covariates, training, noise, precision, model):
    """A = diag(tau) + Xt'Xt of one model, whatever its covariates' rank on its rows."""
    root = np.sqrt(training[:, model] / noise[model])
    weighted_covariates = root[:, None] * covariates
    design = root[:, None] * genotypes
    design -= weighted_covariates @ (np.linalg.pinv(weighted_covariates) @ design)
    return design.T @ design + np.diag(precision[:, model])


def _solver(genotypes, bounds, covariates, training, source=DenseDualSource, **options):
    return dual_solve.DualGaussian(
        source=source(genotypes, bounds), training=training, covariates=covariates, **{"targets": np.zeros(training.shape), **options},
    )


def _energy(posterior_precision, columns):
    """Each column's norm in the posterior precision."""
    return np.sqrt(np.sum(columns * (posterior_precision @ columns), axis=0))


def _check_solve(posterior_precision, right, solved, certificate) -> None:
    """Every column is within its certificate of the dense solve, up to the dense solve's own rounding."""
    exact = np.linalg.solve(posterior_precision, right)
    rounding = right.shape[0] * np.linalg.cond(posterior_precision) * EPS * _energy(posterior_precision, exact)
    assert np.all(_energy(posterior_precision, solved - exact) <= certificate + rounding)


def test_posterior_solve_is_the_dense_inverse_with_negative_sites() -> None:
    genotypes, bounds, covariates, training, noise, precision, negative = _gaussian_problem(57)
    gaussian = _solver(genotypes, bounds, covariates, training)
    gaussian.set_sites(site_precision=precision, noise_variance=noise)
    assert set(negative) <= set(gaussian._resolved[0])
    right = np.random.default_rng(58).standard_normal((genotypes.shape[1], 5))
    for model in range(MODEL_COUNT):
        posterior_precision = _dense_precision(genotypes, covariates, training, noise, precision, model)
        bound = np.sqrt(EPS) * _energy(posterior_precision, np.linalg.solve(posterior_precision, right))
        solved, certificate, _duals = gaussian.posterior_solve(right, model, bound)
        assert np.all(certificate <= bound)
        _check_solve(posterior_precision, right, solved, certificate)


@pytest.mark.parametrize("weighted", [False, True])
def test_leaving_out_people_without_weight_changes_no_solve(weighted) -> None:
    genotypes, bounds, covariates, training, noise, precision, _negative = _gaussian_problem(51)
    training, precision, noise = training[:, 1:2], precision[:, 1:2], noise[1:2]
    weights = training * np.random.default_rng(52).uniform(0.01, 0.25, training.shape) if weighted else training
    right = np.random.default_rng(53).standard_normal((genotypes.shape[1], 2))
    solved, squares = [], []
    for people in (np.arange(training.shape[0]), np.flatnonzero(training[:, 0])):
        gaussian = _solver(genotypes[people], bounds, covariates[people], training[people], sample_weights=weights[people])
        gaussian.set_sites(site_precision=precision, noise_variance=noise)
        solved.append(gaussian.posterior_solve(right, 0, np.sqrt(EPS))[0])
        squares.append(gaussian.unit_squares)
    np.testing.assert_allclose(squares[1], squares[0], rtol=genotypes.shape[0] * EPS)
    posterior_precision = _dense_precision(genotypes, covariates, weights, noise, precision, 0)
    for answer in solved:
        _check_solve(posterior_precision, right, answer, np.sqrt(EPS))


def test_solves_sharing_z_l_refine_it_only_where_it_limits_the_certificate() -> None:
    # A Krylov loop around posterior_solve asks the same relative accuracy of ever smaller right-hand sides. Each
    # is the first one scaled, so every certificate scales with it: once Z_L suffices for the first, it suffices
    # for all, and refining Z_L on every miss (the bulk's included) would compound it down to float64's floor.
    genotypes, bounds, covariates, training, noise, precision, _negative = _gaussian_problem(57)
    gaussian = _solver(genotypes, bounds, covariates, training)
    gaussian.set_sites(site_precision=precision, noise_variance=noise)
    posterior_precision = _dense_precision(genotypes, covariates, training, noise, precision, 0)
    right = np.random.default_rng(59).standard_normal((genotypes.shape[1], 3))
    bound = np.sqrt(np.sqrt(EPS)) * _energy(posterior_precision, np.linalg.solve(posterior_precision, right))

    def refinements() -> int:
        return sum(1 for label, _columns, _error in gaussian.count.records if label.startswith("posterior-resolved"))

    gaussian.posterior_solve(right, 0, bound)
    after_first = refinements()
    for power in range(1, 60):
        scale = 0.5**power
        solved, certificate, _duals = gaussian.posterior_solve(scale * right, 0, scale * bound)
        assert np.all(certificate <= scale * bound)
        _check_solve(posterior_precision, scale * right, solved, certificate)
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
    gaussian = _solver(genotypes, bounds, np.ones((sample_count, 1)), np.ones((sample_count, 1)))
    # Where such a right side is the model's first, its bound is far above its own dual right side and asks nothing of Z_L.
    for right in (everywhere, on_sites, on_sites + 1e-9 * everywhere):
        for first in ((everywhere[:, :1], 1e-2), (right, 0.1)):
            gaussian.set_sites(site_precision=precision, noise_variance=np.ones(1))
            for values, relative in (first, (right, 1e-5)):
                bound = relative * _energy(posterior_precision, np.linalg.solve(posterior_precision, values))
                solved, certificate, _duals = gaussian.posterior_solve(values, 0, bound)
                assert np.all(certificate <= bound)
                _check_solve(posterior_precision, values, solved, certificate)


@pytest.mark.parametrize("share", [1e-2, 1e-4, -1e-4])
@pytest.mark.parametrize("relative", [0.1, 1e-6])
def test_a_nearly_singular_core_gets_a_finite_certificate(share: float, relative: float) -> None:
    """One site whose precision nearly cancels what the data say: its core is ``share`` of the column's square. The answer is then
    large beside its dual right side, so a Z_L no better than the bound asks says nothing about the core."""
    rng = np.random.default_rng(5)
    genotypes = rng.standard_normal((60, 120))
    genotypes -= genotypes.mean(0)
    precision = 120 * np.exp(rng.standard_normal((120, 1)))
    others, column = genotypes[:, 1:], genotypes[:, 0]
    precision[0] = share * (column @ column) - column @ np.linalg.solve(np.eye(60) + (others / precision[1:, 0]) @ others.T, column)
    gaussian = _solver(genotypes, [(0, 60), (60, 120)], np.ones((60, 1)), np.ones((60, 1)))
    gaussian.set_sites(site_precision=precision, noise_variance=np.ones(1))
    total = genotypes.T @ genotypes + np.diag(precision[:, 0])
    values = rng.standard_normal((120, 3))
    exact = np.linalg.solve(total, values)
    # The certificate's norm: the bulk's own, and |core| on the eliminated sites.
    sites = gaussian._resolved[0]
    assert 0 in sites
    others = np.setdiff1d(np.arange(120), sites)
    rest = total[np.ix_(others, others)]
    across = np.linalg.solve(rest, total[np.ix_(others, sites)])
    levels, axes = np.linalg.eigh(total[np.ix_(sites, sites)] - total[np.ix_(sites, others)] @ across)

    def norm(difference: np.ndarray) -> np.ndarray:
        bulk = difference[others] + across @ difference[sites]
        return np.sqrt(np.sum(bulk * (rest @ bulk), axis=0) + np.abs(levels) @ np.square(axes.T @ difference[sites]))

    size = norm(exact)
    solved, certificate, _duals = gaussian.posterior_solve(values, 0, relative * size)
    assert np.all(certificate <= relative * size)
    assert np.all(norm(solved - exact) <= certificate + 120 * np.linalg.cond(total) * EPS * size)


@pytest.mark.parametrize(
    ("seed", "gap", "lowest", "relative"), [(2, 1e-4, False, 1e-3), (2, -1e-4, True, 1e-2), (5, -1e-4, True, 1e-2), (4, 1e-4, True, 1e-1)],
)
def test_a_first_solve_reaches_its_bound_though_its_certificate_rises_on_the_way(seed: int, gap: float, lowest: bool, relative: float) -> None:
    """Correlated columns and a core whose lowest eigenvalue is ``gap`` of what the data alone give it, with right sides that live on the
    eliminated sites. The model's first solve leaves Z_L loose, and a better Z_L brings the core nearer to singular: a certificate that
    did not fall across a round is not at float64's floor. Read as that, it ended these solves up to 6e4 times above their bounds."""
    rng = np.random.default_rng(seed)
    raw = np.zeros((200, 400))
    state = rng.standard_normal(200)
    for column in range(400):
        state = 0.9 * state + np.sqrt(1.0 - 0.9**2) * rng.standard_normal(200)
        raw[:, column] = state
    genotypes = (raw - raw.mean(0)) / raw.std(0)
    bounds = [(start, start + 50) for start in range(0, 400, 50)]
    precision = 400 * np.exp(rng.standard_normal(400))
    sites = np.sort(rng.choice(400, 8, replace=False))
    bulk = np.setdiff1d(np.arange(400), sites)
    schur = genotypes[:, sites].T @ np.linalg.solve(np.eye(200) + (genotypes[:, bulk] / precision[bulk]) @ genotypes[:, bulk].T, genotypes[:, sites])
    levels, axes = np.linalg.eigh(0.5 * (schur + schur.T))
    everywhere = rng.standard_normal((400, 3))[:, : 1 if lowest else 3]
    precision[sites] = -levels[0] * (1.0 - gap)
    right = 1e-3 * everywhere
    right[sites] += axes[:, :1] if lowest else everywhere[sites]
    bound = relative * np.sqrt(np.square(right).T @ (1.0 / np.maximum(precision + 200, 0.2)))
    gaussian = _solver(genotypes, bounds, np.ones((200, 1)), np.ones((200, 1)))
    gaussian.set_sites(site_precision=precision[:, None], noise_variance=np.ones(1))
    solved, certificate, _duals = gaussian.posterior_solve(right, 0, bound)
    assert np.all(certificate <= bound), certificate / bound
    total = genotypes.T @ genotypes + np.diag(precision)
    exact = np.linalg.solve(total, right)
    error = solved - exact
    rounding = 400 * np.linalg.cond(total) * EPS * np.sqrt(np.abs(np.sum(right * exact, axis=0)))
    assert np.all(np.sqrt(np.abs(np.sum(error * (total @ error), axis=0))) <= certificate + rounding)


def test_a_posterior_bound_below_float64_resolution_returns_the_floors_certificate() -> None:
    genotypes, bounds, covariates, training, noise, precision, _negative = _gaussian_problem(57)
    gaussian = _solver(genotypes, bounds, covariates, training)
    gaussian.set_sites(site_precision=precision, noise_variance=noise)
    posterior_precision = _dense_precision(genotypes, covariates, training, noise, precision, 0)
    right = np.random.default_rng(60).standard_normal((genotypes.shape[1], 2))
    solved, certificate, _duals = gaussian.posterior_solve(right, 0, np.zeros(2))
    # No solve certifies a zero error; the answer is float64's best, with the certificate it has.
    assert np.all(np.isfinite(certificate)) and np.all(certificate > 0.0)
    assert np.all(certificate <= np.sqrt(EPS) * _energy(posterior_precision, np.linalg.solve(posterior_precision, right)))
    _check_solve(posterior_precision, right, solved, certificate)


def test_a_small_residual_column_keeps_its_own_direction_in_the_block() -> None:
    """Columns solved to different bounds differ in size by orders: each is a direction, however small beside the largest;
    a zero column and a repeated one are not."""
    values = np.random.default_rng(62).standard_normal((50, 3))
    block = np.column_stack([values[:, 0], 1e-12 * values[:, 1], np.zeros(50), 1e-6 * values[:, 2], 3.0 * values[:, 0]])
    basis = dual_solve._orthonormal_block(np, block)
    assert basis.shape == (50, 3)
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=50 * np.sqrt(EPS))
    np.testing.assert_allclose(basis @ (basis.T @ values), values, atol=50 * np.sqrt(EPS))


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
    training = (weights > 0).astype(np.float64)
    noise, precision = np.array([0.7, 0.9, 1.3, 1.1]), 1.0 / variances
    gaussian = _solver(genotypes, bounds, covariates, training, targets=np.where(training > 0, response, np.nan))
    np.testing.assert_array_equal(gaussian.targets, np.where(training > 0, response, 0.0))
    with pytest.raises(ValueError, match="finite"):
        _solver(genotypes, bounds, covariates, training, targets=np.where(training > 0, np.nan, response))
    gaussian.set_sites(site_precision=precision, noise_variance=noise)
    right = np.random.default_rng(23).standard_normal((genotypes.shape[1], 2))
    for model in range(MODEL_COUNT):
        solved, certificate, _duals = gaussian.posterior_solve(right, model, np.sqrt(EPS))
        assert np.all(certificate <= np.sqrt(EPS))
        _check_solve(_dense_precision(genotypes, covariates, training, noise, precision, model), right, solved, certificate)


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


def test_only_the_few_sites_far_above_the_rest_are_resolved() -> None:
    """With more people than variants, equal sites stay however strong a ridge makes them, and one, two or three sites far above
    the rest go, though two equal ones hide each other from any comparison with the others' spectrum. Each solve is the dense one."""
    rng = np.random.default_rng(67)
    sample_count, variant_count = 400, 100
    raw = rng.standard_normal((sample_count, variant_count))
    genotypes = (raw - raw.mean(0)) / raw.std(0)
    spike = 5.0
    for outliers, strength in (([], 1.0), ([3, 50, 98], 100.0), ([50], 1e8), ([3, 50], 1e8)):
        precision = np.full((variant_count, 1), sample_count / spike)
        precision[outliers] /= strength
        gaussian = _solver(genotypes, [(0, 40), (40, variant_count)], np.ones((sample_count, 1)), np.ones((sample_count, 1)))
        gaussian.set_sites(site_precision=precision, noise_variance=np.ones(1))
        assert gaussian.resolved_count == len(outliers)
        right = rng.standard_normal((variant_count, 2))
        _check_solve(genotypes.T @ genotypes + np.diag(precision[:, 0]), right, *gaussian.posterior_solve(right, 0, np.full(2, 1e-9))[:2])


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

    def solver(model_count):
        return _solver(genotypes, [(0, 50), (50, variant_count)], np.ones((sample_count, 1)), np.ones((sample_count, model_count)), ReservingSource)

    gaussian, twins = solver(1), solver(2)
    gaussian.set_sites(site_precision=precision, noise_variance=np.ones(1))
    assert gaussian.resolved_count == 40
    pass_bytes, column_bytes = dual_solve.solve_bytes(gaussian.source)
    ledger.append(MemoryBroker({HOST: pass_bytes + 3 * column_bytes}))
    monkeypatch.setattr(dual_solve, "current_broker", lambda: ledger[-1])
    gaussian.set_sites(site_precision=precision, noise_variance=np.ones(1))
    np.testing.assert_array_equal(gaussian._resolved[0], [37, 38, 39])
    right = rng.standard_normal((variant_count, 2))
    _check_solve(genotypes.T @ genotypes + np.diag(precision[:, 0]), right, *gaussian.posterior_solve(right, 0, np.full(2, 1e-6))[:2])
    with pytest.raises(MemoryError):  # every site must go, and there is room for three
        gaussian.set_sites(site_precision=-precision, noise_variance=np.ones(1))
    # Room for the 40 columns that one model alone would take: two models get their three far sites each, not one all and one none.
    ledger.append(MemoryBroker({HOST: pass_bytes + 40 * column_bytes}))
    twins.set_sites(site_precision=np.repeat(precision, 2, axis=1), noise_variance=np.ones(2))
    assert [twins._resolved[model].tolist() for model in range(2)] == [[37, 38, 39], [37, 38, 39]]


@pytest.mark.parametrize("model_count", [1, 2])
def test_a_factor_holds_no_more_than_it_charges(monkeypatch, model_count) -> None:
    """Two factors in a row, the second after a move of the sites, each formed by the first response that reads it: their
    peak, and what stays, as tracemalloc counts them (every NumPy allocation), against the shared ledger's, the
    solver's own arrays included. A pass's bytes, and those of a response's own column, are the caller's to charge."""
    rng = np.random.default_rng(71)
    sample_count, variant_count, block = 6000, 48, 24
    raw = rng.standard_normal((sample_count, variant_count))
    genotypes = (raw - raw.mean(0)) / raw.std(0)
    bounds = [(start, start + block) for start in range(0, variant_count, block)]
    # 30 sites far above the others, which are too weak to be worth a column each.
    precision = np.full((variant_count, model_count), 10.0 * sample_count)
    precision[:30] /= np.geomspace(1e7, 1e8, 30)[:, None]
    shape, source = (sample_count, model_count), DenseDualSource(genotypes, bounds)
    arrays = dict(source=source, training=np.ones(shape), targets=np.zeros(shape), covariates=np.ones((sample_count, 1)))
    # The first solve of a process compiles its kernels, and tracemalloc would count the compiler's own objects.
    compiled = dual_solve.DualGaussian(**arrays)
    compiled.set_sites(site_precision=precision, noise_variance=np.ones(model_count))
    compiled.posterior_solve(np.ones((variant_count, 1)), 0, 1e-6)
    del compiled
    broker = MemoryBroker({HOST: 1 << 40})
    monkeypatch.setattr(dual_solve, "current_broker", lambda: broker)
    uncharged = sum(dual_solve.solve_bytes(source))
    tracemalloc.start()
    try:
        gaussian = dual_solve.DualGaussian(**arrays)
        for strength in (1.0, 3.0):
            tracemalloc.reset_peak()
            gaussian.set_sites(site_precision=precision / strength, noise_variance=np.ones(model_count))
            for model in range(model_count):
                gaussian.posterior_solve(np.ones((variant_count, 1)), model, 1e-6)
            kept, peak = tracemalloc.get_traced_memory()
            assert gaussian.resolved_count == 30 * model_count
            assert peak <= broker.peak(HOST) + uncharged
            assert kept <= broker.held(HOST) + uncharged
    finally:
        tracemalloc.stop()
    del gaussian
    assert broker.held(HOST) == 0


def test_an_identity_bulk_operator_is_solved_in_one_exact_step() -> None:
    # Fewer variants than people and every site flat: each is resolved and S_S = I, so the first block step leaves a zero worst
    # residual ratio, which the cycle's contraction estimate must not divide by.
    rng = np.random.default_rng(61)
    sample_count, variant_count = 40, 12
    raw = rng.standard_normal((sample_count, variant_count))
    genotypes = (raw - raw.mean(0)) / raw.std(0)
    covariates = np.column_stack([np.ones(sample_count), rng.standard_normal((sample_count, 2))])
    training, noise, precision = np.ones((sample_count, 1)), np.ones(1), np.zeros((variant_count, 1))
    gaussian = _solver(genotypes, [(0, 6), (6, variant_count)], covariates, training)
    gaussian.set_sites(site_precision=precision, noise_variance=noise)
    assert gaussian._resolved[0].size == variant_count
    right = rng.standard_normal((variant_count, 4))
    solved, certificate, _duals = gaussian.posterior_solve(right, 0, np.sqrt(EPS))
    assert np.all(certificate <= np.sqrt(EPS))
    _check_solve(_dense_precision(genotypes, covariates, training, noise, precision, 0), right, solved, certificate)


def test_an_indefinite_resolved_core_is_solved_exactly() -> None:
    # A linear response's core with a negative site, factored as F J F': its solve is core's own inverse and its bound reads
    # min |lambda|.
    rng = np.random.default_rng(3)
    design = rng.normal(size=(40, 4))
    duals = 0.1 * design
    # site -30 against a Gram diagonal near 0.1 x 40 = 4: the core has a negative eigenvalue
    precision = np.array([-30.0, 0.5, 1.0, -0.2])
    residual = np.zeros_like(design)
    block = dual_solve.resolved_block(np, design, precision, duals, residual)
    assert block.signs.min() == -1.0
    right = rng.normal(size=(4, 3))
    np.testing.assert_allclose(dual_solve._core_solve(np, block, right), np.linalg.solve(block.core, right), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(block.factor @ np.diag(block.signs) @ block.factor.T, block.core, rtol=1e-12, atol=1e-12)
    lowest, _residual_norm, delta = dual_solve.core_bounds(np, block)
    assert dual_solve.core_bounds(np, block) is block.bounds  # once per block
    assert lowest == pytest.approx(float(np.min(np.abs(np.linalg.eigvalsh(block.core)))), rel=1e-12)
    assert delta == 0.0
    # A positive definite core keeps its Cholesky factor and no signs, and a singular one has no solve.
    assert dual_solve.resolved_block(np, design, np.abs(precision) + 1.0, duals, residual).signs is None
    with pytest.raises(np.linalg.LinAlgError):
        dual_solve.resolved_block(np, np.zeros((40, 2)), np.array([1.0, 0.0]), np.zeros((40, 2)), residual)


def test_a_warm_started_posterior_solve_is_the_dense_inverse_and_takes_fewer_iterations() -> None:
    """``posterior_solve`` started from a previous solve's duals for the same right-hand
    sides at nearby sites: the answer meets its certificate against the dense inverse as a cold solve does, in no more
    CG iterations than the cold one."""
    genotypes, bounds, covariates, training, noise, precision, _negative = _gaussian_problem(57)
    gaussian = _solver(genotypes, bounds, covariates, training)
    right = np.random.default_rng(58).standard_normal((genotypes.shape[1], 5))
    held = None
    for sites in (precision, precision * (1.0 + 1e-3)):
        gaussian.set_sites(site_precision=sites, noise_variance=noise)
        posterior_precision = _dense_precision(genotypes, covariates, training, noise, sites, 0)
        bound = np.sqrt(EPS) * _energy(posterior_precision, np.linalg.solve(posterior_precision, right))
        # The first solve at the sites also solves their factor, which both compared solves then share.
        _solved, _certificate, duals = gaussian.posterior_solve(right, 0, bound)
        held = duals if held is None else held
    passes = []
    for start in (None, held):
        before = gaussian.count.passes
        solved, certificate, _duals = gaussian.posterior_solve(right, 0, bound, start)
        passes.append(gaussian.count.passes - before)
        assert np.all(certificate <= bound)
        _check_solve(posterior_precision, right, solved, certificate)
    assert passes[1] <= passes[0], passes


def test_the_first_solve_at_the_sites_solves_their_factor_with_its_own_columns() -> None:
    """``set_sites`` reads nothing. A model's first ``posterior_solve`` solves its resolved sites' columns with its own: one
    read to form them all, one per CG iteration and one for every exact residual and the answer. The next solve reads only
    its own columns. Each meets its certificate against the dense inverse."""
    genotypes, bounds, covariates, training, noise, precision, _negative = _gaussian_problem(57)
    right = np.random.default_rng(58).standard_normal((genotypes.shape[1], 5))
    gaussian = _solver(genotypes, bounds, covariates, training)
    # Every site far above its column's square: none is a spike, and none is resolved.
    for sites in (precision, precision * (1.0 + 1e-3), np.full(precision.shape, 1e3 * float(np.max(gaussian.unit_squares / noise)))):
        reads = gaussian.count.passes
        gaussian.set_sites(site_precision=sites, noise_variance=noise)
        assert gaussian.count.passes == reads
        for model in range(MODEL_COUNT):
            posterior_precision = _dense_precision(genotypes, covariates, training, noise, sites, model)
            for width in (gaussian._resolved[model].size, 0):
                before = len(gaussian.count.records)
                solved, certificate, _duals = gaussian.posterior_solve(right, model, np.full(right.shape[1], 1e-6))
                records = gaussian.count.records[before:]
                assert records[0][:2] == ("posterior:start", width + right.shape[1])
                assert records[-1][:2] == ("posterior:exact", width + right.shape[1])
                assert [label for label, _columns, _error in records[1:-1]] == [f"posterior:{step}" for step in range(len(records) - 2)]
                assert np.all(certificate <= 1e-6)
                _check_solve(posterior_precision, right, solved, certificate)
    assert gaussian.resolved_count == 0


@pytest.mark.parametrize("room", [None, 12])
def test_solves_side_by_side_share_their_reads_and_meet_their_own_bounds(monkeypatch, room) -> None:
    """Every model's first solve at the sites, with 2 to 5 columns of its own. Where the ledger has room for 12 columns, a read takes fewer solves."""
    genotypes, bounds, covariates, training, noise, precision, _negative = _gaussian_problem(57)
    gaussian = _solver(genotypes, bounds, covariates, training)
    rights = [np.random.default_rng(60 + model).standard_normal((genotypes.shape[1], 2 + model)) for model in range(MODEL_COUNT)]
    solves = [partial(gaussian.posterior_solve, right, model, np.full(right.shape[1], 1e-6)) for model, right in enumerate(rights)]

    def reads(run):
        gaussian.set_sites(site_precision=precision, noise_variance=noise)
        before = len(gaussian.count.records)
        with monkeypatch.context() as patch:
            if room is not None:
                pass_bytes, column_bytes = dual_solve.solve_bytes(gaussian.source)
                ledger = SimpleNamespace(reclaimable=lambda _pool: pass_bytes + room * column_bytes)
                patch.setattr(dual_solve, "_ledger", lambda _array_module: (ledger, "host"))
            return run(), gaussian.count.records[before:]

    _answers, alone = reads(lambda: [solve() for solve in solves])
    answers, shared = reads(lambda: side_by_side(solves))
    widths = [gaussian._resolved[model].size + right.shape[1] for model, right in enumerate(rights)]
    starts = [columns for label, columns, _error in shared if label == "posterior:start"]
    assert sum(starts) == sum(widths)
    if room is None:
        assert len(starts) == 1 and len(shared) < len(alone) / 2
    else:
        assert max(starts) <= max(room, *widths) and len(starts) > 1
    for model, (right, (solved, certificate, _duals)) in enumerate(zip(rights, answers)):
        assert np.all(certificate <= 1e-6)
        _check_solve(_dense_precision(genotypes, covariates, training, noise, precision, model), right, solved, certificate)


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
