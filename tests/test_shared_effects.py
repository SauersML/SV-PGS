"""The simulation of traits that share part of their effects: its sampler against enumeration."""

import itertools

import numpy as np
import pytest

from benchmarks.prior_study import shared_effects
from benchmarks.prior_study.related_diseases import Study


def test_the_sampler_gives_the_exact_posterior_of_shared_and_own_effects() -> None:
    """Two families of two traits with correlated chance errors, three records in LD."""
    rng = np.random.default_rng(1)
    genotypes = rng.standard_normal((200, 3)) + 0.8 * rng.standard_normal((200, 1))
    gram, curvature, slope = genotypes.T @ genotypes, np.array([0.25, 0.1, 0.2, 0.15]), np.array([1.6, 1.9, 1.7, 1.8])
    family, part = np.array([0, 1, 0, 1]), 0.4
    correlation = np.where(np.equal.outer(family, family), 0.4, 0.0) + 0.6 * np.eye(4)
    errors = correlation * np.sqrt(np.outer(curvature, curvature))
    often, variance = np.array([0.2, 0.3, 0.4]), np.array([0.02, 0.04, 0.03])
    truth = np.array([[0.2, 0.0, 0.2, 0.0], [0.0, 0.1, 0.0, -0.2], [0.0, 0.0, -0.1, 0.0]])
    score = gram @ (truth * curvature * slope) + genotypes.T @ rng.standard_normal((200, 4)) @ np.linalg.cholesky(errors).T
    expected = np.zeros((4, 3))
    for own in ([0, 2], [1, 3]):
        # Sources: the first trait's own effects, the second's, the shared ones; each at every record.
        spread = np.kron(np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]), np.eye(3))
        weight = np.linalg.inv(errors[np.ix_(own, own)])
        lift = (curvature * slope)[own]
        precision = spread.T @ np.kron(weight * np.outer(lift, lift), gram) @ spread
        field = spread.T @ (lift[:, None] * (weight @ score[:, own].T)).ravel()
        chance = np.concatenate([often * (1.0 - part), often * (1.0 - part), often * part])
        means, logs = [], []
        for state in itertools.product((False, True), repeat=9):
            chosen = np.flatnonzero(state)
            inner = precision[np.ix_(chosen, chosen)] + np.diag(1.0 / np.tile(variance, 3)[chosen])
            mean = np.zeros(9)
            mean[chosen] = np.linalg.solve(inner, field[chosen])
            means.append(mean)
            logs.append(np.log(np.where(state, chance, 1.0 - chance)).sum() + 0.5 * field @ mean - 0.5 * np.linalg.slogdet(inner)[1] - 0.5 * np.log(np.tile(variance, 3)[chosen]).sum())
        weights = np.exp(np.array(logs) - max(logs))
        expected[own] = (spread @ (weights @ np.array(means) / weights.sum())).reshape(2, 3)
    study = Study(score[None], errors, correlation, np.empty(0), [])
    found = shared_effects.told(gram.astype(np.float32), study, curvature, slope, family, shared_effects.one_shared(2, part), often, variance, 1, sweeps=400_000)
    assert found[0] == pytest.approx(expected, abs=0.002)
