"""The parts of the experiment on shared places, on small problems with a known answer."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from benchmarks.prior_study import shared_places


def _exact(gram: np.ndarray, score: np.ndarray, curvature: float, inclusion: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """E b by enumeration of which records have an effect."""
    means, logs = [], []
    for state in itertools.product((False, True), repeat=score.size):
        chosen = np.flatnonzero(state)
        precision = curvature * gram[np.ix_(chosen, chosen)] + np.diag(1.0 / variance[chosen])
        mean = np.zeros(score.size)
        mean[chosen] = np.linalg.solve(precision, score[chosen])
        means.append(mean)
        logs.append(np.log(np.where(state, inclusion, 1.0 - inclusion)).sum() + 0.5 * score @ mean - 0.5 * np.linalg.slogdet(precision)[1] - 0.5 * np.log(variance[chosen]).sum())
    weights = np.exp(np.array(logs) - max(logs))
    return weights @ np.array(means) / weights.sum()


def test_the_sampler_gives_the_exact_posterior_means() -> None:
    rng = np.random.default_rng(1)
    genotypes = rng.standard_normal((200, 6)) + 0.8 * rng.standard_normal((200, 1))
    gram = genotypes.T @ genotypes
    inclusion, variance = np.full(6, 0.2), np.linspace(0.05, 0.3, 6)
    score = 0.25 * gram @ np.array([0.3, 0, 0, 0, -0.2, 0]) + 0.5 * genotypes.T @ rng.standard_normal(200)
    sampled = shared_places.posterior_means(gram.astype(np.float32), score[None].astype(np.float32), np.array([0.25]), inclusion[None], variance, np.ones(1), 200_000, 1000, np.array([3]))
    assert sampled[0] == pytest.approx(_exact(gram, score, 0.25, inclusion, variance), abs=0.004)


def test_the_evidence_is_that_of_a_gaussian_place() -> None:
    rng = np.random.default_rng(2)
    root = rng.standard_normal((5, 5))
    ld, curvature, scale = root @ root.T, np.array([0.2]), np.array([0.7])
    values, vectors = np.linalg.eigh(ld)
    score = rng.standard_normal(5)
    found = shared_places.evidence((vectors.T @ score)[None, :, None], values[None], curvature, scale, np.eye(1), None)
    # Var(score) is k LD without an effect in the place, and k LD + scale (k LD)^2 with one.
    without, given = 0.2 * ld, 0.2 * ld + 0.7 * (0.2 * ld) @ (0.2 * ld)
    expected = 0.5 * (score @ np.linalg.solve(without, score) - score @ np.linalg.solve(given, score) + np.linalg.slogdet(without)[1] - np.linalg.slogdet(given)[1])
    assert found[0, 0] == pytest.approx(expected)


def test_cleaned_evidence_does_not_follow_the_target_s_chance_errors() -> None:
    """Two diseases with correlation .8 and no effects: a place's evidence for the second rises with the first one's, and no
    longer once it is cleaned."""
    rng = np.random.default_rng(3)
    correlation = np.array([[1.0, 0.8], [0.8, 1.0]])
    curvature, scale = np.array([0.1, 0.2]), np.array([3.0, 3.0])
    spectrum = np.ones((20_000, 10))
    projected = rng.standard_normal((20_000, 10, 2)) @ np.linalg.cholesky(correlation).T * np.sqrt(curvature)
    target = shared_places.evidence(projected, spectrum, curvature, scale, correlation, None)
    cleaned = shared_places.evidence(projected, spectrum, curvature, scale, correlation, 0)
    assert np.all(cleaned[:, 0] == 0.0)
    assert np.corrcoef(target[:, 0], target[:, 1])[0, 1] == pytest.approx(0.64, abs=0.03)
    assert abs(np.corrcoef(target[:, 0], cleaned[:, 1])[0, 1]) < 0.03


def test_popularity_is_learned_where_it_differs_and_flat_where_it_does_not() -> None:
    rng = np.random.default_rng(4)
    hub = rng.random(2000) < 0.1
    for high, low in ((0.9, 0.01), (0.1, 0.1)):
        active = rng.random((2000, 40)) < np.where(hub, high, low)[:, None]
        shift = 2.0 * active + rng.standard_normal(active.shape)  # the log evidence of a mean of 2 against 0 is 2 x - 2
        found = shared_places.popularity(2.0 * shift - 2.0)
        assert found[hub].mean() == pytest.approx(high, abs=0.05) and found[~hub].mean() == pytest.approx(low, abs=0.02)
