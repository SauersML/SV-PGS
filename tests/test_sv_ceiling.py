"""The ceiling's sampler against enumeration, and the formula for an SV's worth against its limits and a direct average."""
import itertools

import numpy as np

from benchmarks import sv_value
from benchmarks.prior_study.ceiling import left_by_ridge, linked, posterior_mean
from benchmarks.prior_study.tagging import products


def test_the_posterior_of_linked_records_is_the_enumerated_one():
    rng = np.random.default_rng(3)
    people, records, noise = 60, 6, 0.8
    shared = rng.normal(size=(people, 2))
    values = shared[:, [0, 0, 0, 1, 1, 1]] + 0.3 * rng.normal(size=(people, records))
    score = values.T @ (values[:, 1] * 0.35 + np.sqrt(noise) * rng.normal(size=people))
    gram, causal, variance = values.T @ values, np.array([0.1, 0.2, 0.1, 0.05, 0.2, 0.0]), np.array([0.1, 0.05, 0.4, 0.1, 0.2, 0.3])
    log_weights, means = [], []
    for present in itertools.product([False, True], repeat=records - 1):
        chosen, mean = np.flatnonzero(np.append(present, False)), np.zeros(records)
        precision = gram[np.ix_(chosen, chosen)] / noise + np.diag(1.0 / variance[chosen])
        solved = np.linalg.solve(precision, score[chosen] / noise)
        log_weights.append(0.5 * score[chosen] @ solved / noise - 0.5 * np.linalg.slogdet(precision)[1] - 0.5 * np.log(variance[chosen]).sum()
                           + np.log(causal[chosen]).sum() + np.log1p(-np.delete(causal, chosen)).sum())
        mean[chosen] = solved
        means.append(mean)
    weights = np.exp(np.array(log_weights) - max(log_weights))
    exact = weights @ np.array(means) / weights.sum()
    found = posterior_mean(gram, score, noise, causal, variance, *linked(gram), 1_000, 200_000, 1)[0]
    np.testing.assert_allclose(found, exact, atol=0.002)
    assert np.abs(exact).max() > 0.1


def test_the_learned_share_is_the_average_over_draws():
    rng, causal = np.random.default_rng(4), 0.05
    for signal in (0.5, 5.0, 50.0):
        effect = np.where(rng.random(2_000_000) < causal, rng.normal(size=2_000_000) * np.sqrt(signal), 0.0)
        seen = effect + rng.normal(size=effect.size)
        odds = causal / (1 - causal) / np.sqrt(1 + signal) * np.exp(0.5 * seen**2 * signal / (1 + signal))
        recovered = np.mean(effect * seen * signal / (1 + signal) * odds / (1 + odds)) / np.mean(effect**2)
        np.testing.assert_allclose(sv_value.learned(signal, causal), recovered, atol=0.01)
    np.testing.assert_allclose(sv_value.learned(3.0, 1.0), 0.75, rtol=1e-6)


def test_an_sv_is_worth_what_its_neighbours_do_not_predict():
    np.testing.assert_allclose(sv_value.known(0.4, 1.0), 1.0)
    np.testing.assert_allclose(sv_value.known(0.4, 0.0), 0.4)
    np.testing.assert_allclose(sv_value.gain(0.01, 0.4, 1.0, 1e9, 1.0, 0.01), 0.6 * 0.01, rtol=1e-3)
    # A measurement z* = sqrt(q) z + sqrt(1 - q) e beside a tag x with correlation sqrt(R2): the regression of z on both.
    tagging, quality = 0.7, 0.6
    both = np.array([[1.0, np.sqrt(tagging * quality)], [np.sqrt(tagging * quality), 1.0]])
    with_z = np.sqrt([tagging, quality])
    np.testing.assert_allclose(sv_value.known(tagging, quality), with_z @ np.linalg.solve(both, with_z))


def test_the_ridge_remainder_is_what_the_data_say_about_one_effect():
    rng = np.random.default_rng(5)
    values = rng.normal(size=(50, 4)) @ rng.normal(size=(4, 4)) + 0.5 * rng.normal(size=(50, 4))
    gram, variance, noise = values.T @ values, np.array([0.3, 0.1, 0.02, 0.2]), 0.7
    q1, q2 = left_by_ridge(gram, np.array([0]), np.arange(1, 4), noise / variance[1:])
    posterior = np.linalg.inv(gram / noise + np.diag(1.0 / variance))
    np.testing.assert_allclose(1.0 / posterior[0, 0], 1.0 / variance[0] + gram[0, 0] * q1[0] / noise)
    shrink = np.linalg.inv(np.eye(50) + values[:, 1:] * variance[1:] @ values[:, 1:].T / noise)
    np.testing.assert_allclose(q2[0], np.sum((shrink @ values[:, 0]) ** 2) / gram[0, 0])


def test_the_products_are_those_of_the_residuals():
    rng = np.random.default_rng(6)
    genotypes, covariates = rng.binomial(2, 0.3, size=(700, 90)).astype(np.float32), np.column_stack([np.ones(90), rng.normal(size=(90, 2))])
    traits = rng.normal(size=(3, 90))
    left = np.eye(90) - covariates @ np.linalg.pinv(covariates)
    square, cross = products(genotypes, traits, covariates)
    np.testing.assert_allclose(square, genotypes @ left @ genotypes.T, atol=1e-10)
    np.testing.assert_allclose(cross, genotypes @ left @ traits.T, atol=1e-10)
