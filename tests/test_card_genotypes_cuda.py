"""The card's products with whole genotypes and dosages are the dense ones, and a column's don't depend on its company."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.card_genotypes import CardGenotypes, People
from sv_pgs.compute_budget import _try_import_cupy

cupy = _try_import_cupy()
pytestmark = pytest.mark.skipif(cupy is None, reason="needs a CUDA device")

PEOPLE, PADDED, WIDTH = 9_000, 9_216, 96
OWNER = np.array([0, 1, 2, 1, 0])


def _problem():
    rng = np.random.default_rng(5)
    whole = 127 * (rng.binomial(2, rng.uniform(0.02, 0.5, (WIDTH, 1)), (WIDTH, PADDED)) - 1)
    dosages = np.clip(127 * (rng.binomial(2, 0.2, (WIDTH, PADDED)) - 1) + rng.integers(-30, 31, (WIDTH, PADDED)), -127, 127)
    dosages[::3] = whole[::3]
    codes = [part.astype(np.int8) for part in (whole, dosages)]
    covariates = np.concatenate([np.ones((1, PADDED)), rng.standard_normal((3, PADDED))]).astype(np.float32)
    weights = rng.uniform(0.001, 0.25, (3, PADDED)).astype(np.float32)
    weights[:, PEOPLE:] = 0.0
    residuals = (weights[OWNER] * rng.standard_normal((5, PADDED)) * np.array([1.0, 1e-3, 1.0, 1e4, 1.0])[:, None]).astype(np.float32)
    return codes, covariates, weights, residuals, rng.standard_normal((2, 5, WIDTH)) * 0.01


def _run(codes, covariates, weights, residuals, steps, owner):
    card = CardGenotypes(cupy, PADDED, WIDTH, len(owner))
    moments = [(part[:, :PEOPLE].mean(axis=1), part[:, :PEOPLE].std(axis=1)) for part in codes]
    for number, part in enumerate(codes):
        card.load(number * WIDTH, cupy.asarray(part), *moments[number])
    state = People(cupy, cupy.asarray(covariates), cupy.asarray(weights), cupy.asarray(residuals), owner)
    card.begin(state)
    products, curvatures = [], []
    for block, step in zip(card.blocks, steps):
        out = cupy.empty((len(owner), WIDTH))
        card.open(block)
        card.back(block, state, out)
        products.append(out.get())
        card.there(block, cupy.asarray(step), state)
        curvatures.append(state.curvatures.get())
    card.back(card.blocks[-1], state, out)
    return [block.code_rows.size for block in card.blocks], products, curvatures, out.get(), state.residuals.get()


def test_the_products_are_the_dense_ones() -> None:
    codes, covariates, weights, residuals, steps = _problem()
    kept, products, curvatures, after, left = _run(codes, covariates, weights, residuals, steps, OWNER)
    assert kept == [0, WIDTH - WIDTH // 3]
    designs = [(part - part[:, :PEOPLE].mean(axis=1, keepdims=True)) / part[:, :PEOPLE].std(axis=1, keepdims=True) for part in codes]
    for column, disease in enumerate(OWNER):
        weight, own = weights[disease].astype(float), covariates.astype(float)
        inverse = np.linalg.inv((own * weight) @ own.T)

        def free(values):
            return values - weight * (own.T @ (inverse @ (own @ values)))

        residual = free(residuals[column].astype(float))
        for number, design in enumerate(designs):
            np.testing.assert_allclose(products[number][column], design @ residual, atol=3e-6 * np.linalg.norm(residual) * np.sqrt(PEOPLE))
            line = design.T @ steps[number][column]
            move = free(weight * line)
            np.testing.assert_allclose(curvatures[number][column], line @ move, rtol=1e-5)
            residual = residual - move
        np.testing.assert_allclose(after[column], designs[-1] @ residual, atol=3e-6 * np.linalg.norm(residual) * np.sqrt(PEOPLE))
        np.testing.assert_allclose(left[column], residual, atol=1e-5 * np.abs(residual).max())


def test_a_column_alone_has_the_same_bits() -> None:
    codes, covariates, weights, residuals, steps = _problem()
    codes = [codes[0], codes[0]]
    together = _run(codes, covariates, weights, residuals, steps, OWNER)
    alone = _run(codes, covariates, weights, residuals[2:3], steps[:, 2:3], OWNER[2:3])
    for one, other in zip((*together[1], *together[2], together[3], together[4]), (*alone[1], *alone[2], alone[3], alone[4])):
        np.testing.assert_array_equal(one[2], other[0])
