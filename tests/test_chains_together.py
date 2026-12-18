"""Traits' chains side by side (``benchmarks.prior_study.chains_together``)."""
from __future__ import annotations

import numpy as np
import pytest

from benchmarks.prior_study import shared_effects
from benchmarks.prior_study.chains_together import inside, left_to_own, together
from benchmarks.prior_study.related_diseases import Study


def _data(copies: int, records: int, effects: np.ndarray, reach: np.ndarray, errors: np.ndarray, people: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """``gram`` and the scores [copies, traits, records] that ``effects`` [copies, traits, records] give, with chance errors of covariance gram x ``errors``; neighbours are in LD."""
    genotypes = rng.standard_normal((people, records))
    genotypes[:, 1:] += 0.7 * genotypes[:, :-1]
    gram, root = genotypes.T @ genotypes, np.linalg.cholesky(errors)
    noise = np.stack([root @ rng.standard_normal((len(reach), people)) @ genotypes for _copy in range(copies)])
    return gram.astype(np.float32), ((effects * reach[:, None]) @ gram + noise).astype(np.float32)


@pytest.mark.parametrize("private", [0.0, 0.5])
def test_with_known_relations_the_chains_give_the_exact_posterior(private: float) -> None:
    """Against the sampler that ``test_shared_effects`` compares with enumeration: every own and every private effect is a source there."""
    rng, curvature, slope = np.random.default_rng(1), np.array([0.25, 0.2, 0.1]), np.array([1.6, 1.7, 1.9])
    weight = np.array([[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [0.3, 0.5, 0.0]])
    errors = (0.3 + 0.7 * np.eye(3)) * np.sqrt(np.outer(curvature, curvature))
    often, variance, own = np.array([0.2, 0.3, 0.4, 0.2]), np.array([0.02, 0.04, 0.03, 0.02]), left_to_own(weight, np.full(3, private))
    truth = np.zeros((1, 3, 4))
    truth[0, :, 1], truth[0, 2, 3] = (0.2, 0.12, 0.1), -0.15
    gram, score = _data(1, 4, truth, curvature * slope, errors, 250, rng)
    whole = np.linalg.inv(np.eye(3) - weight)
    study = Study(score.transpose(0, 2, 1), errors, np.eye(3), np.empty(0), [])
    rows = 6 if private else 3
    sources = shared_effects.Sources(np.concatenate([whole.T, np.eye(3)])[:rows], np.concatenate([(1.0 - private) * own, private * own])[:rows])
    expected = shared_effects.told(gram, study, curvature, slope, np.zeros(3, dtype=np.int64), sources, often, variance, 1, sweeps=200_000)
    found = together(gram, score, errors, curvature * slope, often, variance, 2, sweeps=60_000, burn=200, given=weight, private=private)
    assert found.halves.mean(axis=0)[0] == pytest.approx(expected[0], abs=0.003)


def test_a_traits_variance_is_one_whatever_its_relatives_explain() -> None:
    weight = np.tril(np.random.default_rng(8).uniform(-0.24, 0.24, (5, 5)), -1)
    for private in (np.zeros(5), np.array([0.5, 0.1, 0.9, 0.3, 0.6])):
        own, whole = left_to_own(weight, private), np.linalg.inv(np.eye(5) - weight)
        np.testing.assert_allclose(np.diag((whole * own * (1.0 - private)) @ whole.T) + private * own, 1.0)


@pytest.mark.parametrize("shared", [0.0, 0.7])
def test_a_rare_trait_learns_from_its_relatives_and_unrelated_ones_lose_nothing(shared: float) -> None:
    """Eight traits in two families over 40 copies; the last two have a hundredth of the information of the first."""
    copies, records, people, rng = 40, 100, 1000, np.random.default_rng(3)
    traits, often, variance = 8, np.full(records, 0.05), np.full(records, 0.004)
    family, curvature = np.arange(traits) % 2, np.repeat([0.25, 0.1, 0.03, 0.0025], 2)

    def drawn(part: float, count: int) -> np.ndarray:
        return np.where(rng.random((copies, count, records)) < part * 0.05, rng.standard_normal((copies, count, records)) * np.sqrt(0.004), 0.0)

    truth = drawn(1.0 - shared, traits) + drawn(shared, 2)[:, family]
    gram, score = _data(copies, records, truth, curvature, np.diag(curvature), people, rng)
    alone = together(gram, score, np.diag(curvature), curvature, often, variance, 4, 300, 100, given=np.zeros((traits, traits)))
    found = together(gram, score, np.diag(curvature), curvature, often, variance, 4, 300, 100)

    def r2(effects: np.ndarray) -> np.ndarray:
        """With the true genetic values, over all copies."""
        across, own, true = (np.einsum("cti,ij,ctj->t", a, gram, b) for a, b in ((effects, truth), (effects, effects), (truth, truth)))
        return across**2 / np.maximum(own * true, 1e-300)

    gain = r2(found.halves.mean(axis=0)) - r2(alone.halves.mean(axis=0))
    if shared:
        study = Study(score.transpose(0, 2, 1), np.diag(curvature), np.eye(traits), np.empty(0), [])
        ceiling = shared_effects.told(gram, study, curvature, np.ones(traits), family, shared_effects.one_shared(traits // 2, shared), often, variance, 5)
        possible = r2(ceiling) - r2(alone.halves.mean(axis=0))
        assert np.all(gain[-2:] > 0.5 * possible[-2:]), (gain, possible)
        assert gain.min() > -0.01, gain
    else:
        assert np.abs(gain).max() < 0.02, gain
        assert np.abs(found.weight).max() < 0.1, found.weight


@pytest.mark.parametrize("shared", [0.2, 0.8])
def test_the_private_part_is_learned_and_intervals_hold_the_truth(shared: float) -> None:
    """Three traits with clear effects: what the first has for itself is what the two others don't show."""
    copies, records, people, traits, rng = 40, 100, 1000, 3, np.random.default_rng(6)
    often, variance, curvature = np.full(records, 0.05), np.full(records, 0.004), np.full(traits, 4.0)

    def drawn(part: float, count: int) -> np.ndarray:
        return np.where(rng.random((copies, count, records)) < part * 0.05, rng.standard_normal((copies, count, records)) * np.sqrt(0.004), 0.0)

    truth = drawn(1.0 - shared, traits) + drawn(shared, 1)
    gram, score = _data(copies, records, truth, curvature, np.diag(curvature), people, rng)
    given, watched = np.zeros((traits, traits)), rng.standard_normal((copies, 50, records)).astype(np.float32)
    given[1:, 0] = 1.0
    found = together(gram, score, np.diag(curvature), curvature, often, variance, 7, 400, 100, given=given, people=watched)
    assert found.private[0] == pytest.approx(1.0 - shared, abs=0.15)
    true = np.einsum("ctj,cpj->ctp", truth, watched)
    held = np.mean([inside(found.values[:, copy], true[copy]) for copy in range(copies)])
    assert 0.86 < held < 0.94
