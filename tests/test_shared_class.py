"""Traits that learn a class's prior together learn it exactly."""

import numba
import numpy as np
import pytest

from benchmarks.prior_study.ceiling import CAUSAL, linked
from benchmarks.prior_study.own_class import TOGETHER, WIDTHS, learned_mean
from benchmarks.prior_study.shared_class import learn, shared_mean


@numba.njit
def _walk(rounds: int, seed: int, mixed: bool) -> np.ndarray:
    """Draws the effects of three traits from their prior and moves the prior's numbers given them, again and again."""
    np.random.seed(seed)
    place, sums, middle, wide = np.zeros((3, 2, 2)), np.zeros((3, 2, 3)), np.zeros(2), np.array([1.0, 1.0])
    seen, odd = np.empty((rounds, 10)), np.zeros(3, dtype=np.bool_)
    for at in range(rounds):
        for t in range(3):
            for g in range(2):
                odds, size = place[t, 0, 0] + g * place[t, 1, 0], place[t, 0, 1] + g * place[t, 1, 1]
                sums[t, g, 0] = 8.0 - 4.0 * g
                sums[t, g, 1] = np.random.binomial(8 - 4 * g, 1.0 / (1.0 + np.exp(-odds)))
                sums[t, g, 2] = np.exp(size) * np.random.chisquare(sums[t, g, 1]) if sums[t, g, 1] > 0 else 0.0
        learn(place, sums, middle, wide, odd, mixed)
        share = 1.0 / (1.0 + np.exp(-place[0, 0, 0]))
        near = abs(place[1, 1, 0]) < 1.0 if odd[1] else abs(place[1, 1, 0] - middle[0]) < wide[0]
        true = (place[0, 0, 1] < 0.0, middle[0] > 0.0, abs(middle[1]) < wide[1], near, wide[0] == WIDTHS[0], wide[1] == WIDTHS[2], odd[0], odd[0] and odd[1])
        seen[at, 0], seen[at, 1] = share, share**2
        for number, one in enumerate(true):
            seen[at, 2 + number] = 1.0 if one else 0.0
    return seen


@pytest.mark.parametrize("mixed", [False, True])
def test_the_steps_keep_the_prior_when_the_effects_are_drawn_from_it_each_time(mixed):
    """Then every number has its prior's law: a uniform share, a variance whose inverse is exponential, normal distances, four equally likely
    widths, and with ``mixed`` a uniform share of odd traits: one is odd with chance 1/2, two are with chance 1/3."""
    batches = _walk(200_000, 5, mixed).reshape(50, -1, 10).mean(axis=1)
    error = batches.std(axis=0, ddof=1) / np.sqrt(len(batches))
    expected = np.array([1 / 2, 1 / 3, np.exp(-1.0), 1 / 2, 0.68269, 0.68269, 1 / 4, 1 / 4, mixed / 2, mixed / 3])
    assert np.all(error < 0.02), error
    assert np.all(np.abs(batches.mean(axis=0) - expected) <= 5.0 * error), (batches.mean(axis=0) - expected, error)


def test_traits_whose_class_is_held_at_no_distance_have_one_prior_each():
    rng = np.random.default_rng(6)
    design = rng.standard_normal((400, 30))
    design[:, 1::2] = 0.8 * design[:, ::2] + 0.6 * design[:, 1::2]
    effects = np.where(rng.random((2, 30)) < 0.2, 0.2 * rng.standard_normal((2, 30)), 0.0)
    scores = (effects @ design.T + np.sqrt(0.8) * rng.standard_normal((2, 400))) @ design
    gram, group, level = design.T @ design, np.repeat([0, 1], [24, 6]), np.full(30, 0.02)
    single, places = gram.astype(np.float32), linked(gram)
    ours = np.array([shared_mean(single, scores, np.full(2, 0.8), np.tile(level, (2, 1)), group, np.zeros((2, 2)), False, False, *places, 500, 5_000, seed)[0] for seed in range(16)])
    alone = np.array([[learned_mean(single, score, 0.8, level, group, TOGETHER, *places, 500, 5_000, seed, CAUSAL)[0] for score in scores] for seed in range(100, 116)])
    error = np.sqrt((ours.var(axis=0, ddof=1) + alone.var(axis=0, ddof=1)) / 16)
    assert error.max() < 0.004
    assert np.all(np.abs(ours.mean(axis=0) - alone.mean(axis=0)) < 5.0 * error)
