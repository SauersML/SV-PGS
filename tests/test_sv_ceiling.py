"""The ceiling's sampler against enumeration, and its matrices against the direct ones."""
import itertools
from pathlib import Path

import numpy as np
import pytest
from scipy.special import digamma

from benchmarks.prior_study.ceiling import ALL_GIVEN, left_by_ridge, linked, one_causal, posterior_mean, told
from benchmarks.prior_study.ceiling_tables import recovered, tables
from benchmarks.prior_study.tagging import products, ridge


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


def test_the_ridge_remainder_is_what_the_data_say_about_one_effect():
    rng = np.random.default_rng(5)
    values = rng.normal(size=(50, 4)) @ rng.normal(size=(4, 4)) + 0.5 * rng.normal(size=(50, 4))
    gram, variance, noise = values.T @ values, np.array([0.3, 0.1, 0.02, 0.2]), 0.7
    q1, q2, weights = left_by_ridge(gram, np.array([0]), np.arange(1, 4), noise / variance[1:])
    posterior = np.linalg.inv(gram / noise + np.diag(1.0 / variance))
    np.testing.assert_allclose(1.0 / posterior[0, 0], 1.0 / variance[0] + gram[0, 0] * q1[0] / noise)
    shrink = np.linalg.inv(np.eye(50) + values[:, 1:] * variance[1:] @ values[:, 1:].T / noise)
    np.testing.assert_allclose(q2[0], np.sum((shrink @ values[:, 0]) ** 2) / gram[0, 0])


def test_one_causal_record_among_copies_and_alone():
    copies = one_causal(np.ones((4, 4)), np.full(4, 20.0), np.full(4, 0.01), 5.0, 2_000, 1)
    np.testing.assert_allclose(copies[2], 0.25)
    # alone, averaged over the effects' own distribution: the integral over what the data show
    nodes, weights = np.polynomial.hermite_e.hermegauss(40)
    for signal in (3.0, 30.0):
        strengths = nodes * np.sqrt(signal)
        shares = [one_causal(np.eye(1), np.array([signal]), np.array([0.01]), strength, 40_000, at)[0] for at, strength in enumerate(strengths)]
        seen = np.linspace(-12, 12, 20_001) * np.sqrt(1 + signal)
        there, absent = 0.01 * np.exp(-0.5 * seen**2 / (1 + signal)) / np.sqrt(1 + signal), 0.99 * np.exp(-0.5 * seen**2)
        expected = signal / (1 + signal) ** 2 * np.average(there / (there + absent) * seen**2, weights=there)
        np.testing.assert_allclose(weights * strengths**2 @ shares / (weights.sum() * signal), expected, atol=0.01)


def test_the_data_tell_the_same_with_the_others_averaged_over_or_in_the_ridge():
    """With normal effects for the others, the posterior of one effect needs only what the ridge leaves of its score."""
    rng, people, noise = np.random.default_rng(12), 400, 0.8
    genotypes = rng.standard_normal((5, people))
    genotypes[1] += 2.0 * genotypes[0]
    variance, causal, trait = np.array([0.05, 0.02, 0.01, 0.03, 0.02]), np.array([0.3]), rng.standard_normal(people)
    gram, score, others = genotypes @ genotypes.T, genotypes @ trait, np.arange(1, 5)
    (left,), _q2, weights = left_by_ridge(gram, np.array([0]), others, noise / variance[others])
    z = (score[0] - weights[:, 0] @ score[others]) / np.sqrt(noise * left * gram[0, 0])
    mean, present, _part = told(np.array([[z]]), np.array([variance[0] * left * gram[0, 0] / noise]), causal)
    without = noise * np.eye(people) + genotypes[others].T @ (variance[others, None] * genotypes[others])
    with_it = without + variance[0] * np.outer(genotypes[0], genotypes[0])
    density = [0.5 * -(np.linalg.slogdet(one)[1] + trait @ np.linalg.solve(one, trait)) for one in (with_it, without)]
    odds = causal[0] / (1.0 - causal[0]) * np.exp(density[0] - density[1])
    assert np.isclose(present[0], odds / (1.0 + odds))
    expected = present[0] * variance[0] * genotypes[0] @ np.linalg.solve(with_it, trait)
    assert np.isclose(mean[0] / np.sqrt(left * gram[0, 0] / noise), expected)


def test_the_products_are_those_of_the_residuals():
    rng = np.random.default_rng(6)
    genotypes, covariates = rng.binomial(2, 0.3, size=(700, 90)).astype(np.float32), np.column_stack([np.ones(90), rng.normal(size=(90, 2))])
    traits = rng.normal(size=(3, 90))
    left = np.eye(90) - covariates @ np.linalg.pinv(covariates)
    square, cross = products(genotypes, traits, covariates)
    np.testing.assert_allclose(square, genotypes @ left @ genotypes.T, atol=1e-10)
    np.testing.assert_allclose(cross, genotypes @ left @ traits.T, atol=1e-10)


def test_records_that_are_the_same_in_everybody_get_no_weight():
    rng = np.random.default_rng(7)
    genotypes, covariates = rng.binomial(2, 0.3, size=(40, 3_000)), np.column_stack([np.ones(3_000), rng.normal(size=(3_000, 4))])
    constant = np.arange(5, 25)
    genotypes[constant] = 2
    square, cross = products(genotypes, genotypes[:2], covariates)
    assert not square[constant].any() and not square[:, constant].any() and not cross[constant].any()
    weights = ridge(square, cross, 1e-4)
    assert not weights[constant].any()
    np.testing.assert_allclose(weights[:2, :2], np.eye(2), atol=0.01)


def test_the_pooled_tables_are_those_of_the_svs():
    results = Path(__file__).parents[1] / "benchmarks/results/ceilings"
    for name, content in tables(results).items():
        assert (results / name).read_text() == content


def test_an_sv_with_hardly_anything_of_its_own_hardly_counts():
    same = {"scenario": "sv", "heritability": "0.05", "trained": "all", "people": "1000", "people_x_h2": "20", "near_copies": "0", "others_causal": "0"}
    forms = dict.fromkeys(("strength_alone", "one_causal_record", "averaged_neighbours"), "0.5")
    svs = [{**same, **forms, "seed": "0", "r2_from_snps": "0.4", "weight": "0.012", "recovered": "0.75"},
           {**same, **forms, "seed": "1", "r2_from_snps": "0.9999", "weight": "0.000002", "recovered": "-30"}]
    whole = recovered(svs)[1][0]
    np.testing.assert_allclose(whole["recovered"], (0.012 * 0.75 - 0.000002 * 30) / 0.012002)
    np.testing.assert_allclose(whole["one_causal_record_off_by"], whole["recovered"] - 0.5)


def test_the_row_over_all_settings_pools_their_svs_by_weight():
    same = {"scenario": "sv", "trained": "all", "people": "1000", "r2_from_snps": "0.4", "near_copies": "1", "others_causal": "0"}
    forms = dict.fromkeys(("strength_alone", "one_causal_record", "averaged_neighbours"), "0.5")
    svs = [{**same, **forms, "seed": "0", "heritability": "0.05", "people_x_h2": "20", "weight": "0.012", "recovered": "0.75"},
           {**same, **forms, "seed": "1", "heritability": "0.005", "people_x_h2": "5", "weight": "0.004", "recovered": "0.25"}]
    rows = {(row["scenario"], row["heritability"], row["group"], row["value"]): row for row in recovered(svs)[1]}
    np.testing.assert_allclose(rows["all", "all", "all", ""]["recovered"], (0.012 * 0.75 + 0.004 * 0.25) / 0.016)
    assert rows["all", "all", "near copies of a strong SV", "some, can be told apart"]["svs"] == 1  # the weak one isn't strong
