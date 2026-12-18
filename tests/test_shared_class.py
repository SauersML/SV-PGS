"""Traits that learn a class's prior together learn it exactly."""

import numba
import numpy as np
import pytest

from benchmarks.prior_study.ceiling import linked
from benchmarks.prior_study.shared_class import ANY, CENTRE, HELD, ODDS_SPREAD, SIZE_SPREAD, WIDTHS, learn, shared_mean


@numba.njit
def _walk(rounds: int, seed: int, shape: bool, mixed: bool) -> np.ndarray:
    """Draws the effects of three traits from their prior and moves the prior's numbers given them, again and again."""
    np.random.seed(seed)
    place, sums, middle = np.zeros((3, 2, 2)), np.zeros((3, 2, 3)), np.array([[CENTRE, 0.0], [0.0, 0.0]])
    spread, reach = np.array([ODDS_SPREAD, 1.0]), np.array([ODDS_SPREAD, 1.0])
    seen, odd = np.empty((rounds, 11)), np.zeros(3, dtype=np.bool_)
    place[:, 0, 0] = CENTRE
    for at in range(rounds):
        for t in range(3):
            for g in range(2):
                odds, size = place[t, 0, 0] + g * place[t, 1, 0], place[t, 0, 1] + g * place[t, 1, 1]
                sums[t, g, 0] = 80.0 - 40.0 * g
                sums[t, g, 1] = np.random.binomial(80 - 40 * g, 1.0 / (1.0 + np.exp(-odds)))
                sums[t, g, 2] = np.exp(size) * np.random.chisquare(sums[t, g, 1]) if sums[t, g, 1] > 0 else 0.0
        learn(place, sums, middle, spread, reach, odd, shape, True, mixed)
        near = abs(place[1, 1, 0]) < 1.0 if odd[1] else abs(place[1, 1, 0] - middle[1, 0]) < spread[1]
        true = (abs(place[0, 0, 0] - middle[0, 0]) < spread[0], abs(place[0, 0, 1]) < SIZE_SPREAD, abs(middle[0, 0] - CENTRE) < reach[0], spread[0] == WIDTHS[0],
                middle[1, 0] > 0.0, abs(middle[1, 1]) < reach[1], near, spread[1] == WIDTHS[0], reach[1] == WIDTHS[2], odd[0], odd[0] and odd[1])
        for number, one in enumerate(true):
            seen[at, number] = 1.0 if one else 0.0
    return seen


@pytest.mark.parametrize(("shape", "mixed"), [(False, False), (True, False), (False, True)])
def test_the_steps_keep_the_prior_when_the_effects_are_drawn_from_it_each_time(shape, mixed):
    """Then every number has its prior's law: normal numbers lie within one standard deviation as often as they should, the four widths are equally
    likely, and with ``mixed`` the share of odd traits is uniform: one is odd with chance 1/2, two are with chance 1/3."""
    batches = _walk(400_000, 5, shape, mixed).reshape(50, -1, 11).mean(axis=1)
    error, inside = batches.std(axis=0, ddof=1) / np.sqrt(len(batches)), 0.6826895
    expected = np.array([inside, inside, inside if shape else 1.0, shape / 4, 1 / 2, inside, inside, 1 / 4, 1 / 4, mixed / 2, mixed / 3])
    assert np.all(error < 0.02), error
    assert np.all(np.abs(batches.mean(axis=0) - expected) <= 5.0 * error), (batches.mean(axis=0) - expected, error)


@pytest.mark.parametrize("wide", [HELD, ANY])
def test_the_chain_gives_what_integrals_give_for_unlinked_records(wide):
    """One trait whose records are independent: its two numbers and the class's distance can be integrated out on a lattice."""
    rng = np.random.default_rng(6)
    noise, people, level, group = 0.8, 400.0, np.full(30, 0.002), np.repeat([0, 1], [20, 10])
    effects = np.where(rng.random(30) < np.where(group == 1, 0.5, 0.2), np.where(group == 1, 0.15, 0.08) * rng.standard_normal(30), 0.0)
    score = people * effects + np.sqrt(people * noise) * rng.standard_normal(30)

    odds, size = CENTRE + np.arange(-18.0, 18.1, 0.3), np.arange(-18.0, 18.1, 0.3)
    share, variance = (1.0 / (1.0 + np.exp(-odds)))[:, None, None], (level * np.exp(size)[:, None])[None]
    left = variance / (1.0 + variance * people / noise)
    ratio = np.sqrt(left / variance) * np.exp(0.5 * left * (score / noise) ** 2)
    evidence = 1.0 - share + share * ratio
    means = share * ratio * left * (score / noise) / evidence
    of_group = [np.exp(np.log(evidence[:, :, group == g]).sum(axis=2)) for g in range(2)]
    before = np.outer(np.exp(-0.5 * ((odds - CENTRE) / ODDS_SPREAD) ** 2), np.exp(-0.5 * (size / SIZE_SPREAD) ** 2))
    apart = np.exp(-0.5 * ((size[:, None] - size) / wide) ** 2) if np.isfinite(wide) else np.eye(size.size)
    weights = before * of_group[0] * (apart @ of_group[1] @ apart), of_group[1] * (apart @ (before * of_group[0]) @ apart)
    expected = np.array([np.sum(weights[g] * means[:, :, j]) / np.sum(weights[g]) for j, g in enumerate(group)])

    gram = np.diag(np.full(30, people)).astype(np.float32)
    start = np.array([[[CENTRE, 0.0], [0.0, 0.0]]])
    found = np.array([shared_mean(gram, score[None], noise, level, group, start, wide, False, False, False, *linked(gram), 1_000, 20_000, seed)[0][0] for seed in range(16)])
    error = found.std(axis=0, ddof=1) / 4.0
    assert error.max() < 0.003, error.max()
    assert np.all(np.abs(found.mean(axis=0) - expected) < 5.0 * error + 1e-5), (found.mean(axis=0) - expected) / error
