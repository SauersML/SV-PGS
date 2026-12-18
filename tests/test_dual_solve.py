"""The ridge solve in dual form, and each model's likelihood, against dense linear algebra.

Every tolerance is a rounding bound: a quantity computed through a system of condition number
kappa in float64 carries relative error <= dimension * kappa * eps.
"""

from __future__ import annotations


import numpy as np
import pytest

from sv_pgs import trait_data
from sv_pgs.covariates import DualModels
from tests.oracles import DenseDualSource, rounded_operand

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


def test_rounded_operand_meets_its_normwise_bound_and_keeps_zeros() -> None:
    rng = np.random.default_rng(21)
    values = rng.standard_normal((500, 6)) * np.exp(rng.normal(0.0, 3.0, 6))[None, :]
    values[rng.random(values.shape) < 0.3] = 0.0
    for relative_error in (1e-1, 1e-3, 1e-6):
        rounded = rounded_operand(values, relative_error, np)
        assert np.all(np.linalg.norm(rounded - values, axis=0) <= relative_error * np.linalg.norm(values, axis=0))
        assert np.all(rounded[values == 0.0] == 0.0)
    np.testing.assert_array_equal(rounded_operand(values, 0.0, np), values)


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

    def iter_tiles(self, looks_at=None):
        yield from enumerate(self._tiles)


def _coded_problem(seed: int):
    genotypes, bounds, covariates, weights, variances, prior_mean, response = _problem(seed)
    rng = np.random.default_rng(seed)
    codes = np.clip(np.rint(rng.normal(0.0, 40.0, (genotypes.shape[1], genotypes.shape[0]))), -127, 127).astype(np.int8)
    means = codes.astype(np.float64).mean(axis=1)
    scales = codes.astype(np.float64).std(axis=1)
    standardized = (codes.astype(np.float64).T - means[None, :]) / scales[None, :]
    return standardized, codes, means, scales, bounds, covariates, weights, variances, prior_mean, response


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


def test_the_likelihood_takes_rank_losing_covariates_and_missing_targets_off_its_rows() -> None:
    genotypes, bounds, covariates, weights, variances, _prior_mean, response = _rank_losing_problem(22)
    training, source = (weights > 0).astype(np.float64), DenseDualSource(genotypes, bounds)
    gaussian = trait_data.DualGaussian(source=source, training=training, targets=np.where(training > 0, response, np.nan), covariates=covariates)
    np.testing.assert_array_equal(gaussian.targets, np.where(training > 0, response, 0.0))
    with pytest.raises(ValueError, match="finite"):
        trait_data.DualGaussian(source=source, training=training, targets=np.where(training > 0, np.nan, response), covariates=covariates)
    for model in range(MODEL_COUNT):
        expected = np.sum(np.square(_dense(genotypes, covariates, training, variances, model)[1]), axis=0)
        np.testing.assert_allclose(gaussian.unit_squares[:, model], expected, rtol=0.0, atol=genotypes.shape[0] * np.sqrt(EPS) * expected.max())


def test_each_models_covariate_whitener_projects_onto_its_rows_covariates_when_they_lose_rank() -> None:
    # A model's rows can take the covariates' rank away (a sex-restricted trait, a fold without a level): W^1/2 C F, F
    # its whitener (F F' = (C'W C)^+), is still an orthonormal basis of W^1/2 C's columns, so its rows' squared norms
    # are the projector's diagonal.
    _genotypes, _bounds, covariates, weights, variances, _prior_mean, _response = _rank_losing_problem(24)
    training = (weights > 0).astype(np.float64)
    noise = np.array([0.7, 0.9, 1.3, 1.1])
    models = DualModels(training / noise[None, :], variances, covariates)
    for model in (1, 2):
        weighted_covariates = np.sqrt(training[:, model] / noise[model])[:, None] * covariates
        assert np.linalg.matrix_rank(weighted_covariates) < covariates.shape[1]
        projector = weighted_covariates @ np.linalg.pinv(weighted_covariates)
        whitened = weighted_covariates @ models.covariate_factor[model]
        np.testing.assert_allclose(np.sum(whitened * whitened, axis=1), np.diag(projector), rtol=0.0, atol=np.sqrt(EPS))
