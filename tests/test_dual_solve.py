"""The ridge solve in dual form, and each model's likelihood, against dense linear algebra.

Every tolerance is a rounding bound: a quantity computed through a system of condition number
kappa in float64 carries relative error <= dimension * kappa * eps.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from sv_pgs import dual_solve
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
    return dual_solve.certified_block_cg(source, models, right, np.arange(right.shape[1]), _solve_bound(right), count, "test")


def test_the_dual_mean_is_the_posterior_mean_of_every_model() -> None:
    genotypes, source, models, covariates, weights, variances, prior_mean, response = _setup(1)
    right = dual_solve.mean_right_hand_side(models, response, genotypes @ prior_mean)
    count = dual_solve.PassCount()
    solution, norms = _exact_solve(source, models, right, count)
    mean = mean_from_dual(source, models, prior_mean, solution, count)
    for model in range(MODEL_COUNT):
        projector, design, precision, _operator = _dense(genotypes, covariates, weights, variances, model)
        root = np.sqrt(weights[:, model])
        exact = np.linalg.solve(precision, design.T @ (projector @ (root * response[:, model])) + prior_mean[:, model] / variances[:, model])
        error = mean[:, model] - exact
        assert np.sqrt(float(error @ precision @ error)) <= float(norms[model]) * (1.0 + np.linalg.cond(precision) * EPS * genotypes.shape[1])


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
    split_source, count = _TwoPartSource(genotypes, bounds), dual_solve.PassCount()
    split, norms = _exact_solve(split_source, models, right, count)
    assert split_source.map_reduce_calls == count.passes
    single, _norms = _exact_solve(DenseDualSource(genotypes, bounds), models, right, dual_solve.PassCount())
    assert np.all(norms <= _solve_bound(right))
    # Both solutions are certified to the bound, so they agree within twice it.
    assert np.all(np.linalg.norm(split - single, axis=0) <= 2.0 * _solve_bound(right) * (1.0 + genotypes.shape[0] * EPS))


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
    solution, norms = _exact_solve(source, models, right, count)
    mean = mean_from_dual(source, models, prior_mean, solution, count)
    rows = weights[:, 1] > 0
    projector = np.eye(rows.sum()) - covariates[rows] @ np.linalg.pinv(covariates[rows])
    root = np.sqrt(weights[rows, 1])
    design = projector @ (root[:, None] * genotypes[rows])
    precision = design.T @ design + np.diag(1.0 / variances[:, 1])
    exact = np.linalg.solve(precision, design.T @ (projector @ (root * response[rows, 1])) + prior_mean[:, 1] / variances[:, 1])
    error = mean[:, 1] - exact
    assert np.sqrt(float(error @ precision @ error)) <= float(norms[1]) * (1.0 + np.linalg.cond(precision) * EPS * genotypes.shape[1])


def budgeted_solve(genotypes, bounds, weights, variances, covariates, right, column_models, bound):
    """A certified solve, built and run inside the budget."""
    source, count = DenseDualSource(genotypes, bounds), dual_solve.PassCount()
    models = dual_solve.DualModels(weights, variances, covariates)
    _solution, norms = dual_solve.certified_block_cg(source, models, right, column_models, bound, count, "test")
    return norms, count.passes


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
    residual_norm, passes = run_within_budget(
        budgeted_solve, genotypes, bounds, weights, variances, covariates, right, column_models, bound, working_bytes=budget, warmup=one_block
    )
    assert np.all(residual_norm <= bound)
    assert passes > 0
    with pytest.raises(AssertionError, match="past its working_bytes budget"):
        run_within_budget(reserve, genotypes.shape[1], column_models.size, working_bytes=budget)


def test_the_certificate_is_the_exact_residual() -> None:
    genotypes, source, models, covariates, weights, variances, prior_mean, response = _setup(6)
    right = dual_solve.mean_right_hand_side(models, response, genotypes @ prior_mean)
    solution, norms = _exact_solve(source, models, right, dual_solve.PassCount())
    assert np.all(norms <= _solve_bound(right))
    operators = [_dense(genotypes, covariates, weights, variances, model)[3] for model in range(MODEL_COUNT)]
    exact = right - np.column_stack([operators[model] @ solution[:, model] for model in range(MODEL_COUNT)])
    # Two float64 evaluations of b - S z differ by the rounding of S z: n eps ||S|| ||z|| per column.
    rounding = np.array([genotypes.shape[0] * EPS * np.linalg.norm(operators[model], 2) * np.linalg.norm(solution[:, model]) for model in range(MODEL_COUNT)])
    assert np.all(np.abs(np.linalg.norm(exact, axis=0) - norms) <= rounding)


def test_rounded_operand_meets_its_normwise_bound_and_keeps_zeros() -> None:
    rng = np.random.default_rng(21)
    values = rng.standard_normal((500, 6)) * np.exp(rng.normal(0.0, 3.0, 6))[None, :]
    values[rng.random(values.shape) < 0.3] = 0.0
    for relative_error in (1e-1, 1e-3, 1e-6):
        rounded = rounded_operand(values, relative_error, np)
        assert np.all(np.linalg.norm(rounded - values, axis=0) <= relative_error * np.linalg.norm(values, axis=0))
        assert np.all(rounded[values == 0.0] == 0.0)
    np.testing.assert_array_equal(rounded_operand(values, 0.0, np), values)


def _floor(genotypes, covariates, weights, variances, right, solution) -> np.ndarray:
    """What forming b - S z rounds off, per column."""
    top = np.array([np.linalg.norm(_dense(genotypes, covariates, weights, variances, model)[3], 2) for model in range(MODEL_COUNT)])
    return EPS * (np.linalg.norm(right, axis=0) + sum(genotypes.shape) * top * np.linalg.norm(solution, axis=0))


def test_a_bound_below_float64_resolution_is_met_at_its_floor() -> None:
    genotypes, source, models, covariates, weights, variances, prior_mean, response = _setup(14)
    right = dual_solve.mean_right_hand_side(models, response, genotypes @ prior_mean)
    solution, norms = dual_solve.certified_block_cg(source, models, right, np.arange(MODEL_COUNT), np.zeros(MODEL_COUNT), dual_solve.PassCount(), "test")
    assert np.all(norms <= _floor(genotypes, covariates, weights, variances, right, solution))


def test_a_cycle_that_float64_cannot_finish_ends_at_the_floor() -> None:
    # One site 1e13 above the rest, and a bound its rounding hides: the recursive residual does not meet it, and a cycle without
    # an end went on for good. Every read rounds off that much again.
    class LimitedReads(dual_solve.PassCount):
        def note(self, columns: int, label: str) -> None:
            super().note(columns, label)
            assert self.passes < 100 * source.sample_count

    genotypes, source, models, covariates, weights, variances, prior_mean, response = _setup(61)
    models.variances[7] *= 1e13
    right, count = dual_solve.mean_right_hand_side(models, response, genotypes @ prior_mean), LimitedReads()
    solution, norms = _exact_solve(source, models, right, count)
    assert np.all(norms <= np.maximum(_solve_bound(right), count.passes * _floor(genotypes, covariates, weights, np.asarray(models.variances), right, solution)))


def test_a_cycle_goes_on_past_n_iterations_while_it_makes_progress() -> None:
    # Site variances over eight decades: float64 needs several times the n iterations of exact arithmetic,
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
    count = dual_solve.PassCount()
    solution, norms = dual_solve.certified_block_cg(source, models, right, np.zeros(1, dtype=np.int64), bound, count, "test")
    assert count.passes > sample_count and norms <= bound
    exact = right - solution - genotypes @ (variances * (genotypes.T @ solution))
    rounding = 2 * EPS * (sample_count + variant_count) * np.linalg.norm(genotypes * np.sqrt(variances.T)) ** 2 * np.linalg.norm(solution)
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
        bound = _solve_bound(right)
        solution, norms = _exact_solve(source, models, right, dual_solve.PassCount())
        assert np.all(norms <= bound)
        solutions.append((solution, bound))
    (dense_solution, bound), (streamed_solution, _bound) = solutions
    assert np.all(np.linalg.norm(dense_solution - streamed_solution, axis=0) <= 2.0 * bound * (1.0 + standardized.shape[0] * EPS))


def test_a_small_residual_column_keeps_its_own_direction_in_the_block() -> None:
    """Columns solved to different bounds differ in size by orders: each is a direction, however small beside the largest;
    a zero column and a repeated one are not."""
    values = np.random.default_rng(62).standard_normal((50, 3))
    block = np.column_stack([values[:, 0], 1e-12 * values[:, 1], np.zeros(50), 1e-6 * values[:, 2], 3.0 * values[:, 0]])
    basis = dual_solve._orthonormal_block(np, block)
    assert basis.shape == (50, 3)
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=50 * np.sqrt(EPS))
    np.testing.assert_allclose(basis @ (basis.T @ values), values, atol=50 * np.sqrt(EPS))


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
    solution, norms = _exact_solve(source, models, right, count)
    mean = mean_from_dual(source, models, prior_mean, solution, count)
    for model in range(MODEL_COUNT):
        projector, design, precision, _operator = _dense(genotypes, covariates, weights, variances, model)
        expected_squares = np.sum(design * design, axis=0)
        np.testing.assert_allclose(squares[:, model], expected_squares, rtol=0.0, atol=genotypes.shape[0] * np.sqrt(EPS) * expected_squares.max())
        root = np.sqrt(weights[:, model])
        exact = np.linalg.solve(precision, design.T @ (projector @ (root * response[:, model])) + prior_mean[:, model] / variances[:, model])
        error = mean[:, model] - exact
        assert np.sqrt(float(error @ precision @ error)) <= float(norms[model]) * (1.0 + np.linalg.cond(precision) * EPS * genotypes.shape[1])


def test_the_likelihood_takes_rank_losing_covariates_and_missing_targets_off_its_rows() -> None:
    genotypes, bounds, covariates, weights, variances, _prior_mean, response = _rank_losing_problem(22)
    training, source = (weights > 0).astype(np.float64), DenseDualSource(genotypes, bounds)
    gaussian = dual_solve.DualGaussian(source=source, training=training, targets=np.where(training > 0, response, np.nan), covariates=covariates)
    np.testing.assert_array_equal(gaussian.targets, np.where(training > 0, response, 0.0))
    with pytest.raises(ValueError, match="finite"):
        dual_solve.DualGaussian(source=source, training=training, targets=np.where(training > 0, np.nan, response), covariates=covariates)
    for model in range(MODEL_COUNT):
        expected = np.sum(np.square(_dense(genotypes, covariates, training, variances, model)[1]), axis=0)
        np.testing.assert_allclose(gaussian.unit_squares[:, model], expected, rtol=0.0, atol=genotypes.shape[0] * np.sqrt(EPS) * expected.max())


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


def test_an_identity_operator_is_solved_in_one_exact_step() -> None:
    genotypes, bounds, covariates, weights, variances, _prior_mean, response = _problem(61)
    models, count = dual_solve.DualModels(weights, np.zeros_like(variances), covariates), dual_solve.PassCount()
    right = models.complement(response, np.arange(MODEL_COUNT))
    solution, _norms = _exact_solve(DenseDualSource(genotypes, bounds), models, right, count)
    np.testing.assert_allclose(solution, right, rtol=0.0, atol=np.sqrt(EPS) * np.max(np.abs(right)))
    assert [label for label, _columns in count.records] == ["test:0", "test:exact"]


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
