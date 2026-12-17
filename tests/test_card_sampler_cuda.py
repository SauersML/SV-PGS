"""The card's draws come from the posterior: against its closed form where all effects have one variance, and against all combinations of nodes for a few linked records."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from sv_pgs.card_genotypes import Covariates, People
from sv_pgs.card_sampler import CardSampler, Layout, Prior, squares
from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.piece_chains import SUMS
from sv_pgs.piece_sweeps import PIECE
from tests.packed import packed_genotypes

cupy = _try_import_cupy()
pytestmark = pytest.mark.cuda

PEOPLE, PADDED, TRAITS = 3_900, 4_096, 2


def _problem(records: int, seed: int):
    """Records in runs of eight that share nineteen twentieths of their alleles with the one before, and none across a border of either layout; every third counts the
    other allele, every fifth has codes between whole genotypes. The first trait is measured, the second has people of unequal weight that follow a covariate. Codes, means, scales, covariates
    [.][person], weights, residuals, and for each trait its own rows [record][person] in the metric of its weights, free of the covariates."""
    rng = np.random.default_rng(seed)
    alleles = np.zeros((records, 2 * PEOPLE), dtype=np.int8)
    for record in range(records):
        fresh = rng.random(2 * PEOPLE) < rng.uniform(0.1, 0.5)
        alleles[record] = fresh if record % 8 == 0 else np.where(rng.random(2 * PEOPLE) < 0.95, alleles[record - 1], fresh)
    codes = 127 * (alleles[:, ::2] + alleles[:, 1::2] - 1)
    codes[::5] = np.clip(codes[::5] + rng.integers(-20, 21, codes[::5].shape), -127, 127)
    codes[1::3] *= -1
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


def _sampled(problem, density: np.ndarray, grid: np.ndarray, log_scale: np.ndarray, chains: int, burn: int, kept: int, beside: int = 1):
    """``density`` [class][node], ``log_scale`` [record], the classes in turn. Each chain's averages [``SUMS``][record][trait][chain], the last effects [record][trait][chain], and how far r is from what the effects leave of its start."""
    codes, means, scales, covariates, weights, residuals, rows = problem

    def padded(values: np.ndarray) -> object:
        return cupy.asarray(np.pad(values, ((0, 0), (0, PADDED - PEOPLE))), dtype=np.float32)

    records, owner = codes.shape[0], np.repeat(np.arange(TRAITS), chains)
    packed = packed_genotypes(cupy, codes)
    layouts = [Layout(cupy, PEOPLE, packed, means, scales, owner.size, first, beside) for first in (PIECE, PIECE // 2)]
    state = People(cupy, [Covariates(cupy, padded(covariates))] * TRAITS, padded(weights), padded((np.sqrt(weights) * residuals)[owner]), owner)
    prior = Prior(
        squares(cupy, layouts[1], state), cupy.asarray(np.tile(log_scale[:, None], TRAITS)), cupy.arange(records, dtype=np.int32) % len(density), cupy.asarray(np.tile(density, (TRAITS, 1, 1)), dtype=np.float32),
        cupy.asarray(np.tile(np.exp(grid), (TRAITS, 1)), dtype=np.float32), cupy.ones(TRAITS),
    )
    np.testing.assert_allclose(prior.squares.get(), np.stack([np.sum(own**2, axis=1) for own in rows], axis=1), rtol=1e-5)
    sampler = CardSampler(cupy, layouts, state, prior, cupy.zeros((records, owner.size)), names=np.column_stack([owner, np.tile(np.arange(chains), TRAITS)]),
                          sets=np.arange(owner.size), passes=2, seed=5)
    for number in range(burn + kept):
        if number == burn:
            sampler.restart()
        sampler.read()
    assert sampler.visits.tolist() == [2 * kept] * owner.size
    effect, drift = sampler.effect.get(), []
    for trait, own in enumerate(rows):
        column, root = trait * chains, np.sqrt(weights[trait])
        left = state.residuals[column, :PEOPLE].get() / root
        drift.append(np.linalg.norm(left - (residuals[trait] - effect[:, column] @ own)) / np.linalg.norm(residuals[trait]))
    return sampler.sums.get().reshape(len(SUMS), records, TRAITS, chains) / (2 * kept), effect.reshape(records, TRAITS, chains), np.array(drift)


@pytest.mark.parametrize("beside", (1, 2))
def test_with_one_variance_the_draws_have_the_closed_form_s_means_and_variances(beside: int) -> None:
    """Over two pieces, the borders of which move. What the chains differ by says how far their mean may be off."""
    records, chains, variance = PIECE + PIECE // 2, 64, 1e-3
    problem, log_scale = _problem(records, 1), np.random.default_rng(2).normal(0.0, 0.5, records)
    laws, effect, drift = _sampled(problem, np.ones((1, 1)), np.log([variance]), log_scale, chains, 60, 200, beside)
    for trait, (own, residual) in enumerate(zip(problem[-1], problem[-2])):
        inverse = np.linalg.inv(own @ own.T + np.diag(np.exp(-log_scale) / variance))
        mean = inverse @ (own @ residual)
        found, off = laws[0, :, trait].mean(axis=1), laws[0, :, trait].std(axis=1, ddof=1) / np.sqrt(chains)
        score = np.sqrt(np.mean(((found - mean) / off) ** 2))
        held = np.mean((laws[2] + laws[1])[:, trait].mean(axis=1) - found**2) / np.mean(np.diagonal(inverse))
        spread = np.mean(effect[:, trait].var(axis=1, ddof=1) / np.diagonal(inverse))
        print("beside", beside, "trait", trait, "off in standard errors", score, "chance of a mean", np.sqrt(np.mean(off**2) / np.mean(mean**2)), "variance over the exact one", spread, "and from the laws", held, "drift", drift[trait])
        assert score <= 1.15 and abs(spread - 1.0) <= 0.03 and abs(held - 1.0) <= 0.02
    assert drift.max() <= 1e-5


def test_draws_of_nodes_and_trades_give_a_few_linked_records_the_exact_moments() -> None:
    """Six records of one run in two classes and six nodes: all 46,656 combinations, each with its own Gaussian."""
    chains, grid = 256, np.linspace(-14.0, -4.0, 6)
    density, log_scale = np.array([[0.5, 0.2, 0.1, 0.1, 0.06, 0.04], [0.8, 0.1, 0.05, 0.02, 0.02, 0.01]]), np.array([0.4, -0.3, 0.0, 0.6, -0.5, 0.2])
    problem, classes = _problem(6, 3), np.arange(6) % 2
    laws, _effect, _drift = _sampled(problem, density, grid, log_scale, chains, 200, 1_000)
    places = np.array(list(itertools.product(range(grid.size), repeat=6)))
    variances, prior = np.exp(grid[places] + log_scale), np.log(density)[classes, places].sum(axis=1)
    for trait, (own, residual) in enumerate(zip(problem[-1], problem[-2])):
        score, gram = own @ residual, own @ own.T
        inverse = np.linalg.inv(gram + np.eye(6) / variances[:, None, :])
        means = inverse @ score
        weight = prior + 0.5 * np.linalg.slogdet(inverse)[1] - 0.5 * np.log(variances).sum(axis=1) + 0.5 * means @ score
        weight = np.exp(weight - weight.max())
        weight /= weight.sum()
        for what, exact, each in (
            ("mean", weight @ means, laws[0]), ("second moment", weight @ (means**2 + np.diagonal(inverse, axis1=1, axis2=2)), laws[1] + laws[2]),
        ):
            found, off = each[:, trait].mean(axis=1), each[:, trait].std(axis=1, ddof=1) / np.sqrt(chains)
            print("trait", trait, what, "exact", exact, "found", found, "off in standard errors", (found - exact) / off)
            assert np.abs((found - exact) / off).max() <= 4.5
            assert off.max() <= 0.03 * np.abs(exact).max()
