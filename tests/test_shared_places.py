"""The parts of the experiment on shared places, on small problems with a known answer."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from benchmarks.prior_study import shared_places


def _law(gram: np.ndarray, per_place: int, share: float, curvature: np.ndarray, scale: np.ndarray) -> shared_places.Law:
    records = len(gram)
    return shared_places.Law(gram.astype(np.float32), np.arange(records) // per_place, np.full(records, share), np.linspace(0.5, 1.5, records), curvature, scale)


def _exact(law: shared_places.Law, score: np.ndarray, q: np.ndarray, correlation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """E b [diseases, records] and P(active) [places, diseases] by enumeration of which effects there are; ``q`` [places, diseases]."""
    records, diseases = score.shape
    size = np.sqrt(law.curvature)
    inverse = np.linalg.inv(correlation * np.outer(size, size))
    k = np.repeat(law.curvature, records)
    precision = np.kron(inverse, law.gram.astype(np.float64)) * np.outer(k, k)
    field = k * (score @ inverse).T.ravel()
    variance = np.outer(law.scale, law.variance).ravel()
    means, logs, active = [], [], []
    for state in itertools.product((False, True), repeat=records * diseases):
        there = np.array(state).reshape(diseases, records)
        log_prior, chance = 0.0, np.ones(q.shape)
        for g, d in np.ndindex(q.shape):
            members = law.place == g
            pattern = q[g, d] * np.prod(np.where(there[d, members], law.share[members], 1.0 - law.share[members]))
            if not there[d, members].any():
                chance[g, d] = pattern / (pattern + 1.0 - q[g, d])
                pattern += 1.0 - q[g, d]
            log_prior += np.log(pattern)
        chosen = np.flatnonzero(state)
        inner = precision[np.ix_(chosen, chosen)] + np.diag(1.0 / variance[chosen])
        mean = np.zeros(k.size)
        mean[chosen] = np.linalg.solve(inner, field[chosen])
        means.append(mean)
        active.append(chance)
        logs.append(log_prior + 0.5 * field @ mean - 0.5 * np.linalg.slogdet(inner)[1] - 0.5 * np.log(variance[chosen]).sum())
    weights = np.exp(np.array(logs) - max(logs))
    weights /= weights.sum()
    return (weights @ np.array(means)).reshape(diseases, records), np.tensordot(weights, np.array(active), 1)


@pytest.mark.parametrize("r", [0.0, 0.6])
def test_the_sampler_gives_the_exact_posterior(r: float) -> None:
    """Two diseases, two places of two records in LD, with the diseases' chance errors correlated or not."""
    rng = np.random.default_rng(1)
    genotypes = rng.standard_normal((200, 4)) + 0.8 * rng.standard_normal((200, 1))
    law = _law(genotypes.T @ genotypes, 2, 0.4, np.array([0.25, 0.1]), np.array([0.06, 0.12]))
    correlation = np.array([[1.0, r], [r, 1.0]])
    errors = genotypes.T @ rng.standard_normal((200, 2)) @ np.linalg.cholesky(correlation).T * np.sqrt(law.curvature)
    score = law.gram @ (np.array([[0.3, 0.0], [0.0, 0.0], [0.0, 0.0], [-0.2, 0.4]]) * law.curvature) + errors
    q = np.array([[0.2, 0.2], [0.7, 0.5]])
    means, active = shared_places.posterior(law, score[None], q, np.arange(2), correlation if r else None, 1, sweeps=400_000)
    expected, chance = _exact(law, score, q, correlation)
    assert means[0] == pytest.approx(expected, abs=0.003)
    assert active == pytest.approx(chance, abs=0.005)


def test_the_places_are_learned_with_the_effects() -> None:
    """A tenth of 400 places is active in nine of ten diseases: with the kinds of places learned the effects come out closer to
    the truth than with the average place, and where every place is the same nothing is lost."""
    rng = np.random.default_rng(6)
    records, people, diseases = 200, 3000, 30
    genotypes = rng.standard_normal((people, records)).astype(np.float32)
    law = _law(genotypes.T @ genotypes, 10, 0.2, np.full(diseases, 0.2), np.full(diseases, 0.02))
    for high, low, gain in ((0.9, 0.01, 0.1), (0.1, 0.1, -0.02)):
        q = np.where(rng.random((20, 20)) < 0.1, high, low)
        active = rng.random((20, 20, diseases)) < q[:, :, None]
        there = active[:, law.place] & (rng.random((20, records, diseases)) < 0.2)
        effects = there * rng.standard_normal(there.shape) * np.sqrt(0.02 * law.variance)[None, :, None]
        errors = np.stack([genotypes.T @ rng.standard_normal((people, diseases)) for _copy in range(20)]) * np.sqrt(0.2)
        score = np.stack([law.gram @ (copy * 0.2) for copy in effects]) + errors
        grid = np.repeat(shared_places.GRID[:, None], diseases, axis=1)
        average = shared_places.posterior(law, score, np.full((1, diseases), 0.1), np.zeros(400, dtype=np.int64), None, 2, sweeps=400, burn=100)[0]
        learned = shared_places.posterior(law, score, grid, None, None, 2, sweeps=400, burn=100)[0]
        lost = [np.square(means - effects.transpose(0, 2, 1)).sum() / np.square(effects).sum() for means in (average, learned)]
        assert 1.0 - lost[1] / lost[0] > gain, (high, lost)


def test_popularity_is_learned_where_it_differs_and_flat_where_it_does_not() -> None:
    rng = np.random.default_rng(4)
    hub = rng.random(2000) < 0.1
    for high, low in ((0.9, 0.01), (0.1, 0.1)):
        active = rng.random((2000, 40)) < np.where(hub, high, low)[:, None]
        shift = 2.0 * active + rng.standard_normal(active.shape)  # the log evidence of a mean of 2 against 0 is 2 x - 2
        found = shared_places.popularity(2.0 * shift - 2.0)
        assert found[hub].mean() == pytest.approx(high, abs=0.05) and found[~hub].mean() == pytest.approx(low, abs=0.02)


def test_types_of_places_tell_groups_of_diseases_apart() -> None:
    """Four groups of ten diseases, each with its own tenth of the places: the average over all diseases hardly differs
    between the places, and the types find whose place it is."""
    rng = np.random.default_rng(5)
    own = rng.random((1000, 4)) < 0.1
    q = np.where(own, 0.8, 0.02)[:, np.arange(40) % 4]
    active = rng.random(q.shape) < q
    log_evidence = 4.0 * active - 2.0 + 2.0 * rng.standard_normal(q.shape)
    found, _learned = shared_places.typed_popularity(log_evidence)
    plain = np.stack([shared_places.popularity(np.delete(log_evidence, d, axis=1)) for d in range(40)], axis=1)
    assert found[q > 0.5].mean() > 0.6 and found[q < 0.5].mean() < 0.05
    assert plain[q > 0.5].mean() < 0.4
