"""The experiment on related diseases: its sampler against enumeration, and the weights that it learns from finished effects."""

import itertools

import numpy as np
import pytest

from benchmarks.prior_study import related_diseases


def test_every_rare_disease_has_one_common_relative() -> None:
    families = related_diseases.scenarios()["pair"].related
    counts = related_diseases.case_counts()
    assert np.sort(np.bincount(families))[-40:].tolist() == [2] * 40
    for cases in related_diseases.CASES:
        relatives = [counts[(families == families[rare]) & (np.arange(families.size) != rare)] for rare in np.flatnonzero(counts[:40] == cases)]
        assert all(own.size == 1 for own in relatives)
        assert min(relatives)[0] < 2000 and max(relatives)[0] > 18_000


def test_the_sampler_gives_the_exact_posterior_of_a_family() -> None:
    """Two related diseases with correlated chance errors beside one alone, four records in LD."""
    rng = np.random.default_rng(1)
    genotypes = rng.standard_normal((200, 4)) + 0.8 * rng.standard_normal((200, 1))
    gram, curvature = genotypes.T @ genotypes, np.array([0.25, 0.1, 0.2])
    errors = np.array([[1.0, 0.4, 0.0], [0.4, 1.0, 0.0], [0.0, 0.0, 1.0]]) * np.sqrt(np.outer(curvature, curvature))
    effects = np.array([[0.06, 0.05, 0.0], [0.05, 0.12, 0.0], [0.0, 0.0, 0.08]])
    share, variance = np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.5, 1.0, 1.5, 1.0])
    truth = np.array([[0.3, 0.4, 0.0], [0.0, 0.0, 0.2], [0.0, 0.0, 0.0], [-0.2, -0.3, 0.0]])
    score = gram @ (truth * curvature) + genotypes.T @ rng.standard_normal((200, 3)) @ np.linalg.cholesky(errors).T
    expected = np.zeros((3, 4))
    for own in ([0, 1], [2]):
        there = np.ix_(own, own)
        weight = np.linalg.solve(errors[there], np.diag(curvature[own]))
        precision, field = np.kron(gram, curvature[own][:, None] * weight), (score[:, own] @ weight).ravel()
        means, logs = [], []
        for state in itertools.product((False, True), repeat=4):
            chosen = np.flatnonzero(np.repeat(state, len(own)))
            prior = np.kron(np.diag(variance), effects[there])[np.ix_(chosen, chosen)]
            inner = precision[np.ix_(chosen, chosen)] + np.linalg.inv(prior)
            mean = np.zeros(field.size)
            mean[chosen] = np.linalg.solve(inner, field[chosen])
            means.append(mean)
            logs.append(np.log(np.where(state, share, 1.0 - share)).sum() + 0.5 * field @ mean - 0.5 * np.linalg.slogdet(inner)[1] - 0.5 * np.linalg.slogdet(prior)[1])
        chance = np.exp(np.array(logs) - max(logs))
        expected[own] = (chance @ np.array(means) / chance.sum()).reshape(4, len(own)).T
    found = related_diseases.posterior(gram.astype(np.float32), score[None], np.array([0, 0, 1]), errors, effects, curvature, share, variance, 1, sweeps=400_000)
    assert found[0] == pytest.approx(expected, abs=0.003)


def test_weights_find_relatives_and_not_diseases_that_only_occur_together() -> None:
    """Disease 0 is rare and shares effects with the common disease 10. Disease 1 is rare too and has nothing but its chance errors in
    common with disease 11. A score from the weights gains for the one and loses nothing for the other."""
    rng = np.random.default_rng(2)
    people, records, diseases, heritability = 100_000, 20_000, 30, 0.5
    share = np.where(np.arange(diseases) < 10, 0.002, 0.2)
    curvature, slope = share * (1.0 - share), related_diseases.odds_per_liability(share)
    effects = rng.standard_normal((records, diseases))
    effects[:, 0] = 0.6 * effects[:, 10] + 0.8 * effects[:, 0]
    effects *= np.sqrt(heritability / records)
    correlation = np.eye(diseases)
    correlation[1, 11] = correlation[11, 1] = 0.5
    noise = rng.standard_normal((records, diseases)) @ np.linalg.cholesky(correlation).T * np.sqrt(people * curvature)
    score = people * curvature * slope * effects + noise
    signal = people * curvature * slope**2 * heritability / records
    fitted = score / (people * curvature * slope) * signal / (1.0 + signal)
    covariance, cross = people * fitted.T @ fitted, fitted.T @ (score / slope)
    overlap = heritability * people / records * np.diag(covariance)
    seen = related_diseases.pairs(covariance, cross, overlap, correlation * np.sqrt(np.outer(curvature, curvature)), slope)
    weights, chances = related_diseases.combined(seen, diseases)

    def r2(values: np.ndarray) -> np.ndarray:
        return np.array([np.corrcoef(values[:, d], effects[:, d])[0, 1] ** 2 for d in range(diseases)])

    before, after = r2(fitted), r2(fitted @ weights.T)
    known = related_diseases.correlations(seen)
    assert known[0, 10] == pytest.approx(0.6, abs=0.15)
    known[0, 10] = known[10, 0] = 0.0
    assert np.abs(known - np.eye(diseases)).max() < 0.15
    assert chances[0, 10] > 0.99
    assert after[0] > 3.0 * before[0]
    assert chances[1, 11] < 0.2
    assert np.all(after[1:10] > before[1:10] - 0.002)
    assert np.all(after[11:] > before[11:] - 0.002)


def test_a_pooled_trait_is_one_like_any_other() -> None:
    """Two relatives and a disease that has none. The sum of the relatives' scores is gram x effects x curvature plus chance errors of covariance
    gram x curvature, with the effects that are their weighted average."""
    share, known = np.array([0.002, 0.2, 0.05]), np.array([[1.0, 0.6, 0.0], [0.6, 1.0, 0.0], [0.0, 0.0, 1.0]])
    curvature, slope = share * (1.0 - share), related_diseases.odds_per_liability(share)
    errors = np.array([[1.0, 0.1, 0.0], [0.1, 1.0, 0.0], [0.0, 0.0, 1.0]]) * np.sqrt(np.outer(curvature, curvature))
    weights, own, spread = related_diseases.pooled(known, errors, slope)
    assert weights.shape == (2, 3)
    assert np.diag(weights @ errors @ weights.T) == pytest.approx(own)
    # The scores without noise, for effects of 1 on the liability in all three diseases.
    assert weights @ (curvature * slope) == pytest.approx(own)
    # The rare disease gets most of the common one's information; less than all, for their chance errors are correlated.
    assert 20.0 * (curvature * slope**2)[0] < own[0] < (curvature * slope**2)[1]
    average = known[:2] * curvature * slope**2
    average /= average.sum(axis=1, keepdims=True)
    assert spread == pytest.approx(np.diag(average @ known @ average.T))
