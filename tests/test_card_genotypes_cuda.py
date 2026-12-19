"""The card's products with whole genotypes and dosages are the dense ones, and a column's don't depend on its company."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.card_genotypes import CardGenotypes, Covariates, People
from sv_pgs.card_shares import CHUNK, by_chunk
from sv_pgs.compute_budget import _try_import_cupy
from tests.packed import packed_genotypes

cupy = _try_import_cupy()
pytestmark = pytest.mark.cuda

PEOPLE, PADDED, WIDTH = 9_000, 9_216, 96
OWNER = np.array([0, 1, 2, 1, 0])


def _problem():
    """Whole genotypes and dosages, and three diseases that adjust for other covariates each: for all four, for the first two of them, and for others, without a
    fifth of the people."""
    rng = np.random.default_rng(5)
    whole = 127 * (rng.binomial(2, rng.uniform(0.02, 0.5, (WIDTH, 1)), (WIDTH, PADDED)) - 1)
    dosages = np.clip(127 * (rng.binomial(2, 0.2, (WIDTH, PADDED)) - 1) + rng.integers(-30, 31, (WIDTH, PADDED)), -127, 127)
    dosages[::3] = whole[::3]
    codes = [part.astype(np.int8) for part in (whole, dosages)]
    every, others = (np.concatenate([np.ones((1, PADDED)), rng.standard_normal((count, PADDED))]).astype(np.float32) for count in (3, 2))
    weights = rng.uniform(0.001, 0.25, (3, PADDED)).astype(np.float32)
    weights[:, PEOPLE:] = 0.0
    weights[2, ::5], others[:, ::5] = 0.0, 0.0
    covariates = [every, every[:2].copy(), others]
    residuals = (weights[OWNER] * rng.standard_normal((5, PADDED)) * np.array([1.0, 1e-3, 1.0, 1e4, 1.0])[:, None]).astype(np.float32)
    return codes, covariates, weights, residuals, rng.standard_normal((2, 5, WIDTH)) * 0.01


def _card(codes, groups, columns, borders=(), stays=True):
    """The parts of ``codes`` one after the other, in ``groups`` of blocks of WIDTH records."""
    own = np.concatenate(codes)[:, :PEOPLE]
    card = CardGenotypes(cupy, PEOPLE, packed_genotypes(cupy, own, borders, stays), own.mean(axis=1), own.std(axis=1), max(groups) * WIDTH, columns)
    card.arrange([[WIDTH] * count for count in groups], np.arange(len(own)), np.ones(len(own)))
    return card


def _on_card(covariates):
    return [Covariates(cupy, cupy.asarray(own)) for own in covariates]


def _run(codes, covariates, weights, residuals, steps, owner, borders=(), stays=True, directly=False):
    card = _card(codes, (1,) * len(codes), len(owner), borders, stays)
    state = People(cupy, _on_card(covariates), cupy.asarray(weights), cupy.asarray(residuals), owner)
    card.begin(state)
    products, curvatures = [], []
    back, there = (card.back_directly, card.there_directly) if directly else (card.back, card.there)
    for group, step in zip(card.groups, steps):
        out = cupy.empty((len(owner), WIDTH))
        if not directly:
            card.open_group(group)
        back(group, state, out)
        products.append(out.get())
        there(group, cupy.asarray(step), state)
        curvatures.append(state.curvatures.get())
    back(card.groups[-1], state, out)
    return [block.dosages for block in card.blocks], products, curvatures, out.get(), state.residuals.get()


@pytest.mark.parametrize("directly", (False, True))
def test_the_products_are_the_dense_ones(directly: bool) -> None:
    codes, covariates, weights, residuals, steps = _problem()
    kept, products, curvatures, after, left = _run(codes, covariates, weights, residuals, steps, OWNER, (50,), directly=directly)
    assert kept == [False, True]
    designs = [(part - part[:, :PEOPLE].mean(axis=1, keepdims=True)) / part[:, :PEOPLE].std(axis=1, keepdims=True) for part in codes]
    for column, disease in enumerate(OWNER):
        weight, own = weights[disease].astype(float), covariates[disease].astype(float)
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


@pytest.mark.parametrize(("borders", "stays", "directly"), (((5, WIDTH - 1, WIDTH + 40), True, False), ((5, WIDTH - 1, WIDTH + 40), False, False), ((), False, True)))
def test_genotypes_in_other_pieces_or_sent_anew_each_time_give_the_same_bits(borders: tuple[int, ...], stays: bool, directly: bool) -> None:
    problem = _problem()
    here, there = _run(*problem, OWNER, directly=directly), _run(*problem, OWNER, borders=borders, stays=stays, directly=directly)
    for one, other in zip((*here[1], *here[2], here[3], here[4]), (*there[1], *there[2], there[3], there[4]), strict=True):
        np.testing.assert_array_equal(other, one)


@pytest.mark.parametrize("directly", (False, True))
def test_a_column_alone_has_the_same_bits(directly: bool) -> None:
    codes, covariates, weights, residuals, steps = _problem()
    codes = codes if directly else [codes[0], codes[0]]
    together = _run(codes, covariates, weights, residuals, steps, OWNER, directly=directly)
    alone = _run(codes, covariates, weights, residuals[2:3], steps[:, 2:3], OWNER[2:3], directly=directly)
    for one, other in zip((*together[1], *together[2], together[3], together[4]), (*alone[1], *alone[2], alone[3], alone[4])):
        np.testing.assert_array_equal(one[2], other[0])


def test_a_pair_of_rows_has_the_same_sums_whatever_rows_stand_beside_it() -> None:
    rng = np.random.default_rng(7)
    one, other = rng.standard_normal((21, PADDED)).astype(np.float32), rng.standard_normal((22, PADDED))
    together = by_chunk(cupy, cupy.asarray(one), cupy.asarray(other)).get()
    dense = [one[:, start : start + CHUNK].astype(np.float64) @ other[:, start : start + CHUNK].T for start in range(0, PADDED, CHUNK)]
    np.testing.assert_allclose(together, dense, rtol=0.0, atol=CHUNK * np.finfo(np.float64).eps * np.abs(one).max() * np.abs(other).max())
    for rows, columns in ((slice(3, 4), slice(5, 6)), (slice(3, 4), slice(None)), (slice(2, 9), slice(4, 7))):
        np.testing.assert_array_equal(by_chunk(cupy, cupy.asarray(one[rows]), cupy.asarray(other[columns])).get(), together[:, rows, columns])


def test_the_tile_holds_every_record_s_values_and_their_powers() -> None:
    """Records of several pieces, some twice, some negated: a code c is (c + 127 s) / 127, or by 128 where one of the record's isn't whole, with the shift s
    that makes the usual genotype 0, and people past the last have 0. The two parts of the squares add up to them; third and fourth powers have float16's digits."""
    codes = np.concatenate(_problem()[0])[:, :PEOPLE]
    codes[3], codes[100] = -127, np.resize(np.arange(-127, 128), PEOPLE)
    rng = np.random.default_rng(8)
    variants, signs = np.concatenate([rng.permutation(2 * WIDTH), np.arange(WIDTH)]), np.where(rng.random(3 * WIDTH) < 0.5, -1, 1)
    card = CardGenotypes(cupy, PEOPLE, packed_genotypes(cupy, codes, (50, 120)), codes.mean(axis=1), codes.std(axis=1), 2 * WIDTH, 1)
    card.arrange([[WIDTH, WIDTH - 7], [WIDTH + 7]], variants, signs)
    own = signs[:, None] * codes[variants].astype(int)
    moved = own - 127 * np.rint(own.mean(axis=1, keepdims=True) / 127.0).astype(int)
    unit = np.where(np.any(own % 127, axis=1), 128.0, 127.0)
    for group in card.groups:
        here = slice(group.first, group.last)
        found = []
        for what in range(5):
            card.tile[...] = np.nan
            card.open_group(group, what)
            found.append(card.tile[: group.last - group.first].get().astype(float))
            assert not found[-1][:, PEOPLE:].any() and np.isnan(card.tile[group.last - group.first :].get()).all()
        wanted = moved[here] / unit[here, None]
        np.testing.assert_array_equal(found[0][:, :PEOPLE], wanted)
        np.testing.assert_array_equal((found[1] + found[2])[:, :PEOPLE], wanted**2)
        for power in (3, 4):
            np.testing.assert_allclose(found[power][:, :PEOPLE], wanted**power, rtol=2.0**-11, atol=2.0**-14)
        np.testing.assert_allclose(group.means.get(), wanted.mean(axis=1), atol=1e-7)
        np.testing.assert_allclose(group.scales.get(), wanted.std(axis=1), rtol=1e-6)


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
    codes[0][9] = np.where(covariates[0][1] > 0.0, 127, 0)
    covariates[0][2] = covariates[0][1] > 0.0
    assert PADDED == -(-PEOPLE // 512) * 512
    card = _card(codes, beside, 11)
    state = People(cupy, _on_card(covariates), cupy.asarray(weights), cupy.zeros((3, PADDED), dtype=np.float32), np.arange(3))
    out, regressions = cupy.full((2 * WIDTH, 3), np.nan), cupy.empty((2 * WIDTH, 3, 4), dtype=np.float32)
    for here, found, slopes in card.squares(state):
        out[here], regressions[here] = found, slopes
    variance = rng.gamma(0.1, 0.01, (2 * WIDTH, 3))
    spread = card.spread(state, lambda here: (cupy.asarray(variance[here]), regressions[here]))
    every = np.concatenate(codes)[:, :PEOPLE].astype(float)
    design = (every - every.mean(axis=1, keepdims=True)) / every.std(axis=1, keepdims=True)
    wanted, all_of_it, spanned = (np.empty(out.shape) for _array in range(3))
    from_usual = every - 127.0 * np.rint(every.mean(axis=1, keepdims=True) / 127.0)
    assert not spread[:, PEOPLE:].any()
    for disease, weight in enumerate(weights[:, :PEOPLE].astype(float)):
        basis = np.linalg.qr((covariates[disease][:, :PEOPLE] * np.sqrt(weight)).T)[0]
        rows = design * np.sqrt(weight)
        spanned[:, disease] = np.linalg.norm(rows @ basis, axis=1) * np.sqrt(rows**2 @ (basis**2).sum(axis=1))
        rows = rows - (rows @ basis) @ basis.T
        wanted[:, disease] = (rows**2).sum(axis=1)
        all_of_it[:, disease] = from_usual**2 @ weight / every.var(axis=1)
        exact = np.divide(variance[:, disease] @ rows**2 + (basis**2).sum(axis=1), weight, out=np.zeros(PEOPLE), where=weight > 0.0)
        # The covariates' columns are in one piece of eleven digits: the regressions b of all records at once, by the weights' columns, rounded up or down, and the
        # products with v b, to the nearest, half as much in the mean square. Of the root six times as much is allowed, for thousands of people, and 1e-5 for the rest.
        lines = covariates[disease][:, :PEOPLE].astype(float)
        inverse = np.linalg.pinv((lines * weight) @ lines.T, rcond=1e-12, hermitian=True)
        tile, slopes = from_usual / every.std(axis=1, keepdims=True), (design * weight) @ lines.T @ inverse
        steps = 2.0 * variance[:, disease, None] * (design - slopes @ lines)
        rounded = sum(line**2 * ((variance[:, disease] * slope) ** 2 @ tile**2) * 4.0 for line, slope in zip(lines, slopes.T))
        for line, turned in zip(lines, inverse @ lines):
            rounded += 2.0 * turned**2 * np.einsum("ji,ji->i", steps, ((tile * (weight * line) ** 2) @ tile.T) @ steps)
        counts = weight > 0.0
        found, allowed = spread[disease, :PEOPLE].get(), 1e-5 * exact + 6.0 * 2.0**-11 / np.sqrt(3.0) * np.sqrt(rounded)
        apart = np.abs(found - exact)[counts] / allowed[counts]
        assert np.all(apart <= 1.0), f"{apart.max():.2f} times what is allowed"
        assert not found[~counts].any()
    assert not out[9, 0]  # the first disease's covariates span it
    wanted[9, 0] = 0.0
    # What single precision rounds: a weight's two pieces of 11 digits by at most two units, the scale's square by one, the mean's part by a half, and each
    # addition to w'x^2 by at most half a unit of the sum so far, together 1/6 sqrt(n) units in the root mean square over n terms of one sign. The
    # covariates' columns are in one piece, whose terms are rounded up or down by at most 2^-10 of themselves. Of both root mean squares four times as much
    # is allowed.
    units = 3.5 + 4.0 / 6.0 * np.sqrt(np.count_nonzero(from_usual, axis=1))
    allowed = units[:, None] * np.finfo(np.float32).eps * all_of_it + 4.0 * 2.0 * 2.0**-10 / np.sqrt(6.0) * spanned
    apart = np.abs(out.get() - wanted) / allowed
    assert np.all(apart <= 1.0), f"{apart.max():.2f} times what is allowed"
