"""The log odds that yes/no traits' likelihoods are written about on a card are the processors' (``yes_no_terms.about``), and so are the residuals that chains keep about them."""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sv_pgs.card_genotypes import Covariates
from sv_pgs.card_log_odds import LogOdds
from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.yes_no_terms import about
from tests.halves import in_halves, weighing

cupy = _try_import_cupy()
pytestmark = pytest.mark.cuda

PEOPLE, PADDED, CHAINS = 9_000, 9_216, 3


def test_log_odds_and_residuals_are_those_of_the_processors() -> None:
    """A disease of one person in 200, one of one in 25 whose cases a covariate separates from most others, and one of three in ten that a tenth of the people don't count for. More than one chunk of people.
    The chains turn twice, and are as far apart as a deviation of 1, .4 and 1.7 in log odds."""
    rng, everybody = np.random.default_rng(5), np.arange(PEOPLE)
    covariates = np.stack([np.ones(PEOPLE), rng.standard_normal(PEOPLE), rng.random(PEOPLE) < 0.3, np.where(everybody < 360, 1.0, rng.random(PEOPLE) < 0.01)])
    labels = np.stack([rng.random(PEOPLE) < 1.0 / (1.0 + np.exp(5.3 - 0.6 * covariates[1])), everybody < 360, rng.random(PEOPLE) < 1.0 / (1.0 + np.exp(0.9 + 0.8 * covariates[2]))]).astype(np.float64)
    labels[2, rng.random(PEOPLE) < 0.1] = np.nan
    counted, zeros = ~np.isnan(labels), np.nan_to_num(labels)

    def single(values: np.ndarray) -> Any:
        return cupy.asarray(np.pad(values, ((0, 0), (0, PADDED - PEOPLE))), dtype=np.float32)

    card = LogOdds(cupy, [Covariates(cupy, single(covariates))] * 3, labels)

    def weighed(references: list) -> list:
        """With the card's weights: they are the processors' but for the rounding of their roots to float16."""
        found = card.weights.get()[:, :PEOPLE].astype(np.float64)
        np.testing.assert_array_equal(in_halves(found), found)
        np.testing.assert_allclose(found, np.stack([own.weights for own in references]), rtol=1e-3)
        return [weighing(own, covariates.T, weights) for own, weights in zip(references, found, strict=True)]

    host = weighed([about(own, covariates.T, np.zeros(PEOPLE), here) for own, here in zip(zeros, counted, strict=True)])
    odds = np.stack([own.predictor + rng.normal(0.0, deviation, (CHAINS, PEOPLE)) for own, deviation in zip(host, (1.0, 0.4, 1.7), strict=True)]) * counted[:, None]

    def kept(references: list) -> np.ndarray:
        return np.concatenate([own.residuals(covariates.T, each) * np.sqrt(own.weights) for own, each in zip(references, odds, strict=True)])

    residuals = single(kept(host))
    for turn in range(3):
        bends = card.bends()
        for trait, own in enumerate(host):
            # A case with a chance of .002 has a residual near 1, of which single precision keeps 6e-8: 3e-5 in its log odds after a turn.
            first, second, third, fourth, _fifth = own.powers
            for name, found, expected, bar in (
                ("predictor", card.predictor[trait], own.predictor, 1e-4), ("weights", card.weights[trait], own.weights, 1e-6), ("pull", card.pull[trait], own.pull, 1e-6),
                ("third derivative", bends[0, trait], first - 3.0 * second + 2.0 * third, 1e-5), ("fourth derivative", bends[1, trait], first - 7.0 * second + 12.0 * third - 6.0 * fourth, 1e-5),
            ):
                np.testing.assert_allclose(found.get()[:PEOPLE], expected, atol=bar, err_msg=f"{name} of trait {trait} after {turn} turns")
                assert not found.get()[PEOPLE:].any()
        np.testing.assert_allclose(residuals.get()[:, :PEOPLE], kept(host), atol=2e-6, err_msg=f"after {turn} turns")
        assert not residuals.get()[:, PEOPLE:].any()
        if turn < 2:
            before = card.held(), card.variance[[1]], residuals.copy()
            card.turn(residuals)
            # What a chain's residuals say of its log odds has the covariates' best part about the old ones.
            odds = np.stack([own.predictors(np.divide(each, np.sqrt(own.weights), out=np.zeros_like(each), where=own.weights > 0.0)) for own, each in zip(host, kept(host).reshape(3, CHAINS, PEOPLE), strict=True)])
            variances = [each[:, here].var(axis=0, ddof=1).mean() for each, here in zip(odds, counted, strict=True)]
            np.testing.assert_allclose(card.variance, variances, rtol=1e-4)
            host = weighed([about(own, covariates.T, each.mean(axis=0), here, variance) for own, each, here, variance in zip(zeros, odds, counted, variances, strict=True)])
    # One of them turns alone, from what was held, as it does beside the others, who stay as they are.
    again, (held, variance, own) = LogOdds(cupy, [Covariates(cupy, single(covariates))] * 3, labels), before
    again.go_on(held, [0.0, variance[0], 0.0])
    alone, others = slice(CHAINS, 2 * CHAINS), [0, 2]
    again.only(slice(1, 2)).turn(own[alone])
    np.testing.assert_array_equal(again.held()[:, 1], card.held()[:, 1])
    np.testing.assert_array_equal(again.held()[:, others], held[:, others])
    np.testing.assert_array_equal(own.get()[alone], residuals.get()[alone])


def test_chains_at_one_place_have_no_variance() -> None:
    """Where a trait's effects are next to nothing its chains all have the same log odds. What rounding leaves of their spread must not be below 0, or the likelihood about them is no number."""
    rng, chains = np.random.default_rng(8), 16

    def single(values: np.ndarray) -> object:
        return cupy.asarray(np.pad(values, ((0, 0), (0, PADDED - PEOPLE))), dtype=np.float32)

    card = LogOdds(cupy, [Covariates(cupy, single(np.ones((1, PEOPLE))))] * 3, (rng.random((3, PEOPLE)) < 0.2).astype(np.float64))
    residuals = cupy.repeat(card.pull + card.weights * single(rng.normal(0.0, 1e-3, (3, PEOPLE))), chains, axis=0)
    for _turn in range(2):
        card.turn(residuals)
        np.testing.assert_array_equal(card.variance, 0.0)
        assert np.isfinite(card.held()).all() and np.isfinite(residuals.get()).all()
