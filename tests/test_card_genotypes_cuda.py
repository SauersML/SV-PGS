"""The card's products with whole genotypes and dosages are the dense ones, and a column's don't depend on its company."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.card_genotypes import CardGenotypes, People
from sv_pgs.compute_budget import _try_import_cupy

cupy = _try_import_cupy()
pytestmark = pytest.mark.cuda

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


def _run(codes, covariates, weights, residuals, steps, owner, away=()):
    card = CardGenotypes(cupy, PEOPLE, WIDTH, len(owner))
    moments = [(part[:, :PEOPLE].mean(axis=1), part[:, :PEOPLE].std(axis=1)) for part in codes]
    for number, part in enumerate(codes):
        card.load(number * WIDTH, part[:, :PEOPLE], *moments[number])
    for number in away:
        card.blocks[number].leave()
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


@pytest.mark.parametrize("away", [(0, 1), (0,), (1,)])
def test_blocks_that_wait_in_the_host_s_memory_give_the_same_bits(away) -> None:
    problem = _problem()
    here, there = (_run(*problem, OWNER, places) for places in ((), away))
    for one, other in zip((*here[1], *here[2], here[3], here[4]), (*there[1], *there[2], there[3], there[4]), strict=True):
        np.testing.assert_array_equal(other, one)


def test_a_column_alone_has_the_same_bits() -> None:
    codes, covariates, weights, residuals, steps = _problem()
    codes = [codes[0], codes[0]]
    together = _run(codes, covariates, weights, residuals, steps, OWNER)
    alone = _run(codes, covariates, weights, residuals[2:3], steps[:, 2:3], OWNER[2:3])
    for one, other in zip((*together[1], *together[2], together[3], together[4]), (*alone[1], *alone[2], alone[3], alone[4])):
        np.testing.assert_array_equal(one[2], other[0])


@pytest.mark.parametrize("beside", ((1, 1), (2,)))
def test_the_squares_and_the_predictor_s_variance_are_exact_for_rare_alleles_too(beside: tuple[int, ...]) -> None:
    codes, covariates, weights, _residuals, _steps = _problem()
    rng = np.random.default_rng(6)
    for part, minus in ((codes[0], 1), (codes[1], -1)):  # one and five carriers of an allele, or everybody but them
        part[6] = -127 * minus
        part[6, rng.choice(PEOPLE, 1)] = 0
        part[7] = -127 * minus
        part[7, rng.choice(PEOPLE, 5, replace=False)] = 0
        part[8] = -127 * minus
        part[8, rng.choice(PEOPLE, 50, replace=False)] = 3
    codes[0][9] = np.where(covariates[1] > 0.0, 127, 0)
    covariates[2] = covariates[1] > 0.0
    assert PADDED == -(-PEOPLE // 512) * 512
    card = CardGenotypes(cupy, PEOPLE, max(beside) * WIDTH, 11)
    for number, part in enumerate(codes):
        card.load(number * WIDTH, part[:, :PEOPLE], part[:, :PEOPLE].mean(axis=1), part[:, :PEOPLE].std(axis=1))
    card.arrange(beside, np.arange(2 * WIDTH), np.ones(2 * WIDTH))
    state = People(cupy, cupy.asarray(covariates), cupy.asarray(weights), cupy.zeros((3, PADDED), dtype=np.float32), np.arange(3))
    out, regressions = cupy.full((2 * WIDTH, 3), np.nan), cupy.empty((2 * WIDTH, 3, 4), dtype=np.float32)
    card.squares(state, out, regressions)
    variance, spread = rng.gamma(0.1, 0.01, (2 * WIDTH, 3)), cupy.empty((3, PADDED))
    card.spread(state, cupy.asarray(variance), regressions, spread)
    every = np.concatenate(codes)[:, :PEOPLE].astype(float)
    design = (every - every.mean(axis=1, keepdims=True)) / every.std(axis=1, keepdims=True)
    wanted, all_of_it, spanned = (np.empty(out.shape) for _array in range(3))
    from_usual = every - 127.0 * np.rint(every.mean(axis=1, keepdims=True) / 127.0)
    assert not spread[:, PEOPLE:].any()
    for disease, weight in enumerate(weights[:, :PEOPLE].astype(float)):
        basis = np.linalg.qr((covariates[:, :PEOPLE] * np.sqrt(weight)).T)[0]
        rows = design * np.sqrt(weight)
        spanned[:, disease] = np.linalg.norm(rows @ basis, axis=1) * np.sqrt(rows**2 @ (basis**2).sum(axis=1))
        rows = rows - (rows @ basis) @ basis.T
        wanted[:, disease] = (rows**2).sum(axis=1)
        all_of_it[:, disease] = from_usual**2 @ weight / every.var(axis=1)
        exact = (variance[:, disease] @ rows**2 + (basis**2).sum(axis=1)) / weight
        # The covariates' columns are in one piece of eleven digits: the regressions b of all records at once, by the weights' columns, rounded up or down, and the
        # products with v b, to the nearest, half as much in the mean square. Of the root six times as much is allowed, for thousands of people, and 1e-5 for the rest.
        lines = covariates[:, :PEOPLE].astype(float)
        inverse = np.linalg.pinv((lines * weight) @ lines.T, rcond=1e-12, hermitian=True)
        tile, slopes = from_usual / every.std(axis=1, keepdims=True), (design * weight) @ lines.T @ inverse
        steps = 2.0 * variance[:, disease, None] * (design - slopes @ lines)
        rounded = sum(line**2 * ((variance[:, disease] * slope) ** 2 @ tile**2) * 4.0 for line, slope in zip(lines, slopes.T))
        for line, turned in zip(lines, inverse @ lines):
            rounded += 2.0 * turned**2 * np.einsum("ji,ji->i", steps, ((tile * (weight * line) ** 2) @ tile.T) @ steps)
        apart = np.abs(spread[disease, :PEOPLE].get() - exact) / (1e-5 * exact + 6.0 * 2.0**-11 / np.sqrt(3.0) * np.sqrt(rounded))
        assert np.all(apart <= 1.0), f"{apart.max():.2f} times what is allowed"
    assert not out[9].any()
    wanted[9] = 0.0
    # What single precision rounds: a weight's two pieces of 11 digits by at most two units, the scale's square by one, the mean's part by a half, and each
    # addition to w'x^2 by at most half a unit of the sum so far, together 1/6 sqrt(n) units in the root mean square over n terms of one sign. The
    # covariates' columns are in one piece, whose terms are rounded up or down by at most 2^-10 of themselves. Of both root mean squares four times as much
    # is allowed.
    units = 3.5 + 4.0 / 6.0 * np.sqrt(np.count_nonzero(from_usual, axis=1))
    allowed = units[:, None] * np.finfo(np.float32).eps * all_of_it + 4.0 * 2.0 * 2.0**-10 / np.sqrt(6.0) * spanned
    apart = np.abs(out.get() - wanted) / allowed
    assert np.all(apart <= 1.0), f"{apart.max():.2f} times what is allowed"
