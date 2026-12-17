"""Sweeps over wide blocks with the diseases' common correlation settle where coordinate ascent with exact products does."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.card_genotypes import CardGenotypes, People
from sv_pgs.card_sweep import CardSweeps, Laws
from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.mean_field import law_moments, node_terms

cupy = _try_import_cupy()
pytestmark = pytest.mark.skipif(cupy is None, reason="needs a CUDA device")

PEOPLE, PADDED, RECORDS, WIDTH, DISEASES, NODES = 3_900, 4_096, 600, 256, 3, 40


def _problem():
    """Records in runs of twenty that share ancestors, a fifth of them dosages, and diseases with 50, 10 and 2 % cases whose weights follow a covariate."""
    rng = np.random.default_rng(11)
    alleles = np.zeros((RECORDS, 2 * PADDED), dtype=np.int8)
    for record in range(RECORDS):
        fresh = rng.random(2 * PADDED) < rng.uniform(0.05, 0.5)
        alleles[record] = fresh if record % 20 == 0 else np.where(rng.random(2 * PADDED) < 0.9, alleles[record - 1], fresh)
    codes = 127 * (alleles[:, ::2] + alleles[:, 1::2] - 1)
    codes[::5] = np.clip(codes[::5] + rng.integers(-20, 21, codes[::5].shape), -127, 127)
    codes = codes.astype(np.int8)
    covariates = np.concatenate([np.ones((1, PADDED)), rng.standard_normal((2, PADDED))]).astype(np.float32)
    covariates[:, PEOPLE:] = 0.0
    chance = 1.0 / (1.0 + np.exp(-(np.log([[1.0], [0.11], [0.02]]) + np.array([[0.2], [1.0], [1.5]]) * covariates[1])))
    weights = (chance * (1.0 - chance)).astype(np.float32)
    weights[:, PEOPLE:] = 0.0
    means, scales = codes[:, :PEOPLE].mean(axis=1), codes[:, :PEOPLE].std(axis=1)
    design = (codes - means[:, None]) / scales[:, None]
    design[:, PEOPLE:] = 0.0
    effects = np.where(rng.random((DISEASES, RECORDS)) < 0.03, rng.normal(0.0, 0.3, (DISEASES, RECORDS)), 0.0)
    residuals = weights * (effects @ design) + np.sqrt(weights) * rng.standard_normal(weights.shape)
    return codes, means, scales, design, covariates, weights, residuals


def _exact(design, covariates, weights, residuals, squares, log_density, grid, passes):
    """Coordinate ascent, one record at a time with its exact product."""
    means, objective = np.zeros((RECORDS, DISEASES)), np.zeros(DISEASES)
    for disease in range(DISEASES):
        root = np.sqrt(weights[disease].astype(float))
        basis = np.linalg.qr((covariates * root).T)[0]
        rows = design * root
        rows = rows - (rows @ basis) @ basis.T
        residual = np.divide(residuals[disease], root, out=np.zeros(PADDED), where=root > 0.0)
        residual -= basis @ (basis.T @ residual)
        base, conditional = np.empty((RECORDS, NODES)), np.empty((RECORDS, NODES))
        node_terms(np.zeros(RECORDS), grid[None], squares[:, disease], np.zeros(RECORDS, dtype=np.int64), log_density[None], base, conditional)
        mean, scratch, divergence = means[:, disease], np.empty(NODES), np.zeros(RECORDS)
        for _pass in range(passes):
            for record in range(RECORDS):
                shift = rows[record] @ residual + squares[record, disease] * mean[record]
                normalizer, moved = law_moments(shift, base[record], conditional[record], scratch)[:2]
                residual -= (moved - mean[record]) * rows[record]
                mean[record] = moved
                divergence[record] = shift * moved - 0.5 * squares[record, disease] * moved**2 - normalizer
        objective[disease] = 0.5 * residual @ residual + divergence.sum()
    return means, objective


@pytest.mark.parametrize("stretches", (1, 8))
def test_the_sweeps_settle_where_exact_coordinate_ascent_does(stretches: int) -> None:
    codes, means, scales, design, covariates, weights, residuals = _problem()
    squares = np.empty((RECORDS, DISEASES))
    for disease, weight in enumerate(weights.astype(float)):
        cross = (design * weight) @ covariates.T
        squares[:, disease] = (design**2) @ weight - np.einsum("ij,jk,ik->i", cross, np.linalg.inv((covariates * weight) @ covariates.T), cross)
    grid = np.linspace(-14.0, -1.0, NODES)
    density = np.exp(-0.5 * (grid + 11.0) ** 2) + 0.03 * np.exp(-0.5 * (grid + 2.4) ** 2)
    density /= density.sum()
    genotypes = CardGenotypes(cupy, PEOPLE, WIDTH, DISEASES)
    for first in range(0, RECORDS, WIDTH):
        genotypes.load(first, codes[first : first + WIDTH, :PEOPLE], means[first : first + WIDTH], scales[first : first + WIDTH])
    assert sum(block.code_rows.size for block in genotypes.blocks) == RECORDS // 5
    state = People(cupy, cupy.asarray(covariates), cupy.asarray(weights), cupy.asarray(residuals.astype(np.float32)), np.arange(DISEASES))
    sweeps = CardSweeps(cupy, genotypes, cupy.asarray(covariates), WIDTH, stretches)
    sweeps.seat(DISEASES)
    shape = (RECORDS, DISEASES)
    laws = Laws(
        cupy.asarray(squares), cupy.zeros(shape), cupy.zeros(RECORDS, dtype=np.int32), cupy.asarray(np.broadcast_to(density, (DISEASES, 1, NODES)).astype(np.float32)),
        cupy.asarray(np.broadcast_to(np.exp(grid), (DISEASES, NODES)).astype(np.float32)), cupy.ones(DISEASES), cupy.zeros(shape), cupy.zeros(shape), cupy.zeros(shape),
        cupy.zeros(shape, dtype=np.float32),
    )
    genotypes.begin(state)
    start = state.residuals.get().astype(float)
    passes = 150
    for _pass in range(passes):
        sweeps.sweep(state, laws, 1, 1e-7)
    assert float(sweeps.largest.max()) < 1e-4
    wanted, _objective = _exact(design, covariates, weights, residuals, squares, np.log(density), grid, passes)
    found = laws.mean.get()
    scores, exact = design.T @ found, design.T @ wanted
    assert np.abs(scores - exact).max() <= 1e-3 * np.abs(exact).max()
    for disease, weight in enumerate(weights.astype(float)):
        own = covariates.astype(float)

        def free(values):
            return (values - weight * (own.T @ np.linalg.solve((own * weight) @ own.T, own @ values)))[:PEOPLE] / np.sqrt(weight[:PEOPLE])

        left = free(start[disease] - weight * scores[:, disease])
        np.testing.assert_allclose(free(state.residuals[disease].get().astype(float)), left, atol=1e-4 * np.abs(left).max())
