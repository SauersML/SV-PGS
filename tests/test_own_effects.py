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


def test_a_sweep_never_lowers_the_bound():
    design, grams, outcome, _ = study(np.random.default_rng(5), 0.2)
    for effects in (1, 3):
        scales, weights, classes, sizes = np.array([1.0, 0.5, 0.5])[:effects], np.array([[0.5, 0.2, 0.2, 0.1], [0.1, 0.2, 0.2, 0.5]]), np.arange(40) % 2, np.linspace(0.5, 2, 40)
        residual, means, cavities, bounds = outcome.astype(np.float32), np.zeros((40, effects)), np.empty((40, effects)), []
        for _ in range(6):
            spread, bound = own_effects.sweep(design[:, :effects], grams[:, :effects, :effects].copy(), residual, means, 1.0, np.array([0.0, 1e-3, 1e-2, 0.1]), weights, scales, classes, sizes, cavities)
            bounds.append(bound - 0.5 * (float(residual @ residual) + spread))
        assert np.diff(bounds).min() > -1e-2
        assert bounds[-1] > bounds[0]


def test_the_best_prior_is_a_fixed_point_and_beats_a_fit_that_must_share_effects():
    design, grams, outcome, _ = study(np.random.default_rng(5), 0.2)
    shared, own = (own_effects.fit(design[:, :effects], grams[:, :effects, :effects], outcome, outcome.size - 1, "test")[2] for effects in (1, 3))
    assert shared["converged"] and own["converged"]
    assert own["bound"] > shared["bound"] + 3


def test_effects_that_differ_are_found_and_equal_ones_are_not_invented():
    combined = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    ratios, averaged = [], []
    for size in (0.0, 0.2):
        design, grams, outcome, effects = study(np.random.default_rng(6), size)
        for method in ("unlinked_effects", "own_after_shared", "own_averaged", "own_effects"):
            means, learned = own_effects.fitted(method, design, grams, outcome, outcome.size - 1, "test")
            assert learned["converged"]
            if "shares" in learned:
                averaged.append(learned["ratio"])
                means = np.tensordot(learned["shares"], means, 1)
            np.testing.assert_allclose(means @ combined.T, effects @ combined.T, atol=0.15)
        ratios.append(learned["ratio"])
    assert ratios[0] < 0.2 < ratios[1]
    assert averaged[0] < 0.2 < averaged[1]


def test_the_normal_regressions_invent_no_own_effects_and_come_closer_where_there_are_some():
    """Closer than the shared fit, not close: where a record's effects cancel, its variance there is too small for its own ones."""
    combined = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    for size in (0.0, 0.2):
        design, grams, outcome, effects = study(np.random.default_rng(6), size)
        solutions, learned = own_effects.fitted("own_normal", design, grams, outcome, outcome.size - 1, "test")
        found, shared = np.tensordot(learned["shares"], solutions, 1), solutions[0]
        assert learned["converged"]
        if size:
            assert learned["ratio"] > 0.2
            assert np.square((found - effects) @ combined.T).sum() < np.square((shared - effects) @ combined.T).sum()
        else:
            assert learned["ratio"] < 0.2
            np.testing.assert_allclose(found @ combined.T, effects @ combined.T, atol=0.15)


def test_the_normal_regressions_begin_at_the_shared_fit_and_their_evidence_is_the_exact_one():
    design, grams, outcome, _ = study(np.random.default_rng(6), 0.2)
    shared, _, _, (_, _, noise, _, cavities) = own_effects.fit(design[:, :1], grams[:, :1, :1], outcome, outcome.size - 1, "test")
    sizes = own_effects.normal_sizes(shared[:, 0], cavities[:, 0], grams[:, 0, 0] / noise)
    means, evidence, random = own_effects.normal_solutions(design, sizes, outcome, noise, 1, directions=20, probes=64)
    np.testing.assert_allclose(means[0, :, 0], shared[:, 0], atol=2e-3 * np.abs(shared).max())
    exact = []
    for ratio, found in zip(own_effects.RATIOS, means):
        columns, spread = design.reshape(-1, outcome.size).astype(np.float64), np.outer(sizes, [1.0, ratio, ratio]).ravel()
        system = np.eye(outcome.size) + (columns.T * spread) @ columns / noise
        dual = np.linalg.solve(system, outcome)
        np.testing.assert_allclose(found.ravel(), spread * (columns @ dual) / noise, atol=1e-3 * np.abs(shared).max())
        exact.append(-0.5 * outcome @ dual / noise - 0.5 * np.linalg.slogdet(system)[1])
    errors = (random - random[0]).std(axis=1, ddof=1) / 8
    assert (np.abs((evidence - evidence[0]) - (np.array(exact) - exact[0])) < 4 * errors + 0.02).all()
    assert exact[0] < max(exact)


def test_under_a_normal_prior_the_chain_has_the_exact_means_and_the_exact_slope_of_the_evidence():
    design, grams, outcome, _ = study(np.random.default_rng(6), 0.2)
    ratios, size, columns = (0.0, 0.1, 1.0), 0.02, design.reshape(-1, outcome.size).astype(np.float64)
    means, learned = own_effects.sampled(design, grams, outcome, outcome.size - 1, "test", ratios, (np.array([size]), np.ones(1), 1.0), burn=50, kept=400)

    def exact(ratio):
        spread = np.tile([size, size * ratio, size * ratio], 40)
        system = np.eye(outcome.size) + (columns.T * spread) @ columns
        dual = np.linalg.solve(system, outcome)
        return spread * (columns @ dual), -0.5 * outcome @ dual - 0.5 * np.linalg.slogdet(system)[1]

    for number, ratio in enumerate(ratios):
        np.testing.assert_allclose(means[number].ravel(), exact(ratio)[0], atol=0.004)
        if ratio:
            slope = (exact(ratio * np.exp(0.01))[1] - exact(ratio * np.exp(-0.01))[1]) / 0.02
            np.testing.assert_allclose(learned["slopes"][number], slope, atol=0.2)


def test_the_chain_finds_effects_that_differ_and_invents_none():
    combined = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    for size in (0.0, 0.2):
        design, grams, outcome, effects = study(np.random.default_rng(6), size)
        solutions, learned = own_effects.fitted("own_sampled", design, grams, outcome, outcome.size - 1, "test")
        found, shared = np.tensordot(learned["shares"], solutions, 1), solutions[0]
        np.testing.assert_allclose(found @ combined.T, effects @ combined.T, atol=0.15)
        np.testing.assert_array_equal(shared, own_effects.fitted("shared_sampled", design, grams, outcome, outcome.size - 1, "test")[0][0])
        assert learned["ratio"] > 0.2 if size else learned["ratio"] < 0.2
        if size:
            assert np.square((found - effects) @ combined.T).sum() < np.square((shared - effects) @ combined.T).sum()
