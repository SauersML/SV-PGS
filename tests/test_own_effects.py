"""The small fit with effects of each ancestry's own: its bound never falls, and it finds effects that differ."""
from __future__ import annotations

import numpy as np

from benchmarks import own_effects


def study(rng, own_size):
    people, records = 3000, 40
    proportions = np.eye(2)[rng.integers(0, 2, people)]
    axes = np.column_stack([np.ones(people), proportions]).T
    dosages = rng.binomial(2, 0.4, (records, people)) - 0.8
    design = dosages[:, None, :] * axes[None]
    design = (design - design.mean(axis=2, keepdims=True)).astype(np.float32)
    effects = np.zeros((records, 3))
    effects[:8] = rng.standard_normal((8, 3)) * [0.2, own_size, own_size]
    outcome = np.einsum("vap,va->p", design, effects) + rng.standard_normal(people)
    return design, np.einsum("vap,vbp->vab", design, design, dtype=np.float64), outcome - outcome.mean(), effects


def test_the_bound_never_falls():
    design, grams, outcome, _ = study(np.random.default_rng(5), 0.2)
    for effects in (1, 3):
        _, learned = own_effects.fit(design[:, :effects], grams[:, :effects, :effects], outcome, outcome.size - 1, "test")
        assert learned["converged"]
        assert np.diff(learned["bounds"]).min() > -1e-2


def test_effects_that_differ_are_found_and_equal_ones_are_not_invented():
    ratios = []
    for size in (0.0, 0.2):
        design, grams, outcome, effects = study(np.random.default_rng(6), size)
        means, learned = own_effects.fit(design, grams, outcome, outcome.size - 1, "test")
        ratios.append(learned["ratio"])
        combined = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
        np.testing.assert_allclose(means @ combined.T, effects @ combined.T, atol=0.15)
    assert ratios[0] < 0.2 < ratios[1]
