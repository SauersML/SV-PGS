"""The ceiling's sampler against enumeration, and its matrices against the direct ones."""
import itertools

import numpy as np
import pytest
from scipy.special import digamma

from benchmarks.prior_study.ceiling import ALL_GIVEN, linked, posterior_mean
from benchmarks.prior_study.tagging import products


@pytest.mark.parametrize(("storage", "certain"), [(np.float32, []), (np.float64, []), (np.float64, [1]), (np.float64, [0, 1, 2, 3, 4])])
def test_the_posterior_of_linked_records_is_the_enumerated_one(storage, certain):
    rng = np.random.default_rng(3)
    people, records, noise = 60, 6, 0.8
    shared = rng.normal(size=(people, 2))
    values = shared[:, [0, 0, 0, 1, 1, 1]] + 0.3 * rng.normal(size=(people, records))
    score = values.T @ (values[:, 1] * 0.35 + np.sqrt(noise) * rng.normal(size=people))
    gram, causal, variance = values.T @ values, np.array([0.1, 0.2, 0.1, 0.05, 0.2, 0.0]), np.array([0.1, 0.05, 0.4, 0.1, 0.2, 0.3])
    causal[certain] = 1.0
    log_weights, means = [], []
    for present in itertools.product([False, True], repeat=records - 1):
        chosen, mean = np.flatnonzero(np.append(present, False)), np.zeros(records)
        precision = gram[np.ix_(chosen, chosen)] / noise + np.diag(1.0 / variance[chosen])
        solved = np.linalg.solve(precision, score[chosen] / noise)
        with np.errstate(divide="ignore"):  # a certain effect that is zero has no weight
            prior = np.log(causal[chosen]).sum() + np.log1p(-np.delete(causal, chosen)).sum()
        log_weights.append(0.5 * score[chosen] @ solved / noise - 0.5 * np.linalg.slogdet(precision)[1] - 0.5 * np.log(variance[chosen]).sum() + prior)
        mean[chosen] = solved
        means.append(mean)
    weights = np.exp(np.array(log_weights) - max(log_weights))
    exact = weights @ np.array(means) / weights.sum()
    chains = np.array([posterior_mean(gram.astype(storage), score, noise, causal, variance, *linked(gram), 1_000, 200_000, seed, ALL_GIVEN)[0] for seed in range(16)])
    error = chains.std(axis=0, ddof=1) / 4.0
    assert 5.0 * error.max() < 0.002 and np.all(np.abs(chains.mean(axis=0) - exact) <= 5.0 * error), (chains.mean(axis=0) - exact, error)
    assert np.abs(exact).max() > 0.1


def test_the_sampler_learns_the_share_and_the_variance_of_each_group():
    # Unlinked records whose effects the data tell exactly: the draws must be those of the two groups' own conjugate posteriors.
    rng = np.random.default_rng(11)
    records, people = 600, 1e8
    group = (np.arange(records) < 150).astype(np.int64)
    present = np.where(group == 1, np.arange(records) % 5 == 0, np.arange(records) % 50 == 0)
    level = np.where(group == 1, 1.0, 2.0)
    effects = np.where(present, np.sign(rng.normal(size=records)) * np.sqrt(level * np.where(group == 1, 9.0, 0.25)), 0.0)
    gram = np.diag(np.full(records, people))
    found = posterior_mean(gram, gram @ effects, 1.0, np.full(records, 0.05), level, *linked(gram), 200, 20_000, 2, group)
    np.testing.assert_allclose(found[0], effects, atol=1e-3)
    for g, size in ((0, 0.25), (1, 9.0)):
        members, seen = int(np.sum(group == g)), int(np.sum(present[group == g]))
        assert found[2][g, 0] == pytest.approx((1 + seen) / (2 + members), rel=0.02)
        # log of (2 + seen x size) / chi-square with 2 + seen degrees of freedom
        assert found[2][g, 1] == pytest.approx(np.log(2.0 + seen * size) - digamma(1.0 + seen / 2.0) - np.log(2.0), abs=0.02)


def test_the_products_are_those_of_the_residuals():
    rng = np.random.default_rng(6)
    genotypes, covariates = rng.binomial(2, 0.3, size=(700, 90)).astype(np.float32), np.column_stack([np.ones(90), rng.normal(size=(90, 2))])
    traits = rng.normal(size=(3, 90))
    left = np.eye(90) - covariates @ np.linalg.pinv(covariates)
    square, cross = products(genotypes, traits, covariates)
    np.testing.assert_allclose(square, genotypes @ left @ genotypes.T, atol=1e-10)
    np.testing.assert_allclose(cross, genotypes @ left @ traits.T, atol=1e-10)
