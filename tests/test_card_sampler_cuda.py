"""The card's draws come from the posterior: against its closed form where all effects have one variance, and against all combinations of nodes for a few linked records."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from sv_pgs.card_genotypes import Covariates, People
from sv_pgs.card_sampler import CardSampler, Layout, Prior, squares
from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.piece_sweeps import PIECE
from tests.packed import packed_genotypes

cupy = _try_import_cupy()
pytestmark = pytest.mark.cuda

PEOPLE, PADDED, TRAITS = 3_900, 4_096, 2


def _problem(records: int, seed: int):
    """Records in runs of eight that share nineteen twentieths of their alleles with the one before, and none across a border of either layout; every fifth has codes
    between whole genotypes. The first trait is measured, the second has people of unequal weight that follow a covariate. Codes, means, scales, covariates
    [.][person], weights, residuals, and for each trait its own rows [record][person] in the metric of its weights, free of the covariates."""
    rng = np.random.default_rng(seed)
    alleles = np.zeros((records, 2 * PEOPLE), dtype=np.int8)
    for record in range(records):
        fresh = rng.random(2 * PEOPLE) < rng.uniform(0.1, 0.5)
        alleles[record] = fresh if record % 8 == 0 else np.where(rng.random(2 * PEOPLE) < 0.95, alleles[record - 1], fresh)
    codes = 127 * (alleles[:, ::2] + alleles[:, 1::2] - 1)
    codes[::5] = np.clip(codes[::5] + rng.integers(-20, 21, codes[::5].shape), -127, 127)
    codes = codes.astype(np.int8)
    covariates = np.concatenate([np.ones((1, PEOPLE)), rng.standard_normal((2, PEOPLE))])
    weights = np.stack([np.ones(PEOPLE), 0.25 / np.cosh(0.6 * covariates[1]) ** 2])
    means, scales = codes.mean(axis=1), codes.std(axis=1)
    design, rows, residuals = (codes - means[:, None]) / scales[:, None], [], []
    for weight in weights:
        root = np.sqrt(weight)
        basis = np.linalg.qr((covariates * root).T)[0]
        own = design * root
        rows.append(own - (own @ basis) @ basis.T)
        effects = np.where(rng.random(records) < min(1.0, 8.0 / records), rng.normal(0.0, 5.0 / np.sqrt(PEOPLE), records), 0.0)
        residual = effects @ rows[-1] + rng.standard_normal(PEOPLE)
        residuals.append(residual - basis @ (basis.T @ residual))
    return codes, means, scales, covariates, weights, np.stack(residuals), rows


def _sampled(problem, density: np.ndarray, grid: np.ndarray, chains: int, burn: int, kept: int, beside: int = 1):
    """Each chain's average laws [3][record][trait][chain], the last effects [record][trait][chain], and how far r is from what the effects leave of its start."""
    codes, means, scales, covariates, weights, residuals, rows = problem

    def padded(values: np.ndarray) -> object:
        return cupy.asarray(np.pad(values, ((0, 0), (0, PADDED - PEOPLE))), dtype=np.float32)

    records, owner = codes.shape[0], np.repeat(np.arange(TRAITS), chains)
    packed = packed_genotypes(cupy, codes)
    layouts = [Layout(cupy, PEOPLE, packed, means, scales, owner.size, first, beside) for first in (PIECE, PIECE // 2)]
    state = People(cupy, [Covariates(cupy, padded(covariates))] * TRAITS, padded(weights), padded((np.sqrt(weights) * residuals)[owner]), owner)
    prior = Prior(
        squares(cupy, layouts[1], state), cupy.zeros((records, TRAITS)), cupy.zeros(records, dtype=np.int32), cupy.asarray(np.tile(density, (TRAITS, 1, 1)), dtype=np.float32),
        cupy.asarray(np.tile(np.exp(grid), (TRAITS, 1)), dtype=np.float32), cupy.ones(TRAITS),
    )
    np.testing.assert_allclose(prior.squares.get(), np.stack([np.sum(own**2, axis=1) for own in rows], axis=1), rtol=1e-5)
    sampler = CardSampler(cupy, layouts, state, prior, cupy.zeros((records, owner.size)), np.column_stack([owner, np.tile(np.arange(chains), TRAITS)]), 5)
    for number in range(burn + kept):
        sampler.sweep(number, number >= burn)
    effect, drift = sampler.effect.get(), []
    for trait, own in enumerate(rows):
        column, root = trait * chains, np.sqrt(weights[trait])
        left = state.residuals[column, :PEOPLE].get() / root
        drift.append(np.linalg.norm(left - (residuals[trait] - effect[:, column] @ own)) / np.linalg.norm(residuals[trait]))
    return sampler.averages().get().reshape(3, records, TRAITS, chains), effect.reshape(records, TRAITS, chains), np.array(drift)


@pytest.mark.parametrize("beside", (1, 2))
def test_with_one_variance_the_draws_have_the_closed_form_s_means_and_variances(beside: int) -> None:
    """Over two pieces, the borders of which move. What the chains differ by says how far their mean may be off."""
    records, chains, variance = PIECE + PIECE // 2, 64, 1e-3
    problem = _problem(records, 1)
    laws, effect, drift = _sampled(problem, np.ones(1), np.log([variance]), chains, 100, 300, beside)
    for trait, (own, residual) in enumerate(zip(problem[-1], problem[-2])):
        inverse = np.linalg.inv(own @ own.T + np.eye(records) / variance)
        mean = inverse @ (own @ residual)
        found, off = laws[0, :, trait].mean(axis=1), laws[0, :, trait].std(axis=1, ddof=1) / np.sqrt(chains)
        score = np.sqrt(np.mean(((found - mean) / off) ** 2))
        spread = np.mean(effect[:, trait].var(axis=1, ddof=1) / np.diagonal(inverse))
        print("beside", beside, "trait", trait, "off in standard errors", score, "chance of a mean", np.sqrt(np.mean(off**2) / np.mean(mean**2)), "variance over the exact one", spread, "drift", drift[trait])
        assert score <= 1.15 and abs(spread - 1.0) <= 0.03
    assert drift.max() <= 1e-5


def test_draws_of_nodes_give_a_few_linked_records_the_exact_means() -> None:
    """Six records of one run and six nodes: all 46,656 combinations, each with its own Gaussian."""
    chains, grid = 256, np.linspace(-14.0, -4.0, 6)
    density = np.array([0.5, 0.2, 0.1, 0.1, 0.06, 0.04])
    problem = _problem(6, 3)
    laws, _effect, _drift = _sampled(problem, density, grid, chains, 200, 2_000)
    places = np.array(list(itertools.product(range(grid.size), repeat=6)))
    variances, prior = np.exp(grid)[places], np.log(density)[places].sum(axis=1)
    for trait, (own, residual) in enumerate(zip(problem[-1], problem[-2])):
        score, gram = own @ residual, own @ own.T
        precision = gram + np.eye(6) / variances[:, None, :]
        means = np.linalg.solve(precision, np.broadcast_to(score, variances.shape)[..., None])[..., 0]
        weight = prior - 0.5 * np.linalg.slogdet(precision)[1] - 0.5 * np.log(variances).sum(axis=1) + 0.5 * means @ score
        weight = np.exp(weight - weight.max())
        mean = weight @ means / weight.sum()
        found, off = laws[0, :, trait].mean(axis=1), laws[0, :, trait].std(axis=1, ddof=1) / np.sqrt(chains)
        print("trait", trait, "exact", mean, "found", found, "off in standard errors", (found - mean) / off)
        assert np.abs((found - mean) / off).max() <= 4.0
