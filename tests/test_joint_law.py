"""Effects and the numbers of their law in one chain (``benchmarks.averages.joint_law``)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from benchmarks.averages import joint_law
from sv_pgs.effect_law import MATTERS, PRIOR_SPREAD, SHARES, SPREAD, WIDTHS
from tests.test_averages import products_of


def test_where_the_data_say_nothing_the_law_goes_where_its_prior_does():
    """Every step of the law keeps the prior: effects are drawn anew from the law, the law from the effects, and nothing else is known."""
    records, columns, rounds = 40, np.random.default_rng(1).standard_normal((40, 2)), 6000
    centre = np.array([-1.0, 0.5, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0])

    def one(seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        law, kept = joint_law.LawChain(centre, centre, columns, np.zeros(records), rng), []
        for turn in range(rounds):
            numbers = law.numbers
            acts = rng.random(records) < 1.0 / (1.0 + np.exp(-(numbers[0] + columns @ numbers[4:6])))
            place = np.where(acts, numbers[1] + np.exp(numbers[2]) * SPREAD[rng.choice(SPREAD.size, records, p=SHARES)], numbers[3]) + columns @ numbers[6:]
            square = np.exp(place) * np.square(rng.standard_normal(records))
            square *= law.size(0.0, 0.0) ** 2
            if turn < rounds // 10:
                law.learn_axes(square)
            law.move(square)
            if turn >= rounds // 10:
                kept.append([*law.numbers, *(law.width > 0), *WIDTHS[law.width]])
        return np.array(kept)

    with ThreadPoolExecutor(4) as pool:
        found = np.stack(list(pool.map(one, range(8))))
    middles, error = found.mean(axis=(0, 1)), found.mean(axis=1).std(axis=0, ddof=1) / np.sqrt(8)
    width = 0.5 * WIDTHS[0] + 0.5 * MATTERS @ WIDTHS[1:]
    expected = np.concatenate([centre, [0.5, 0.5, width, width]])
    assert (np.abs(middles - expected) < 4.5 * error + 1e-3).all(), (middles, expected, error)
    np.testing.assert_allclose(found[:, :, :4].std(axis=(0, 1)), PRIOR_SPREAD, rtol=0.15)
    assert (error[:4] < 0.15 * PRIOR_SPREAD).all(), error


def test_a_chain_of_effects_and_law_finds_the_acting_records_and_leaves_noise_alone():
    rng, count = np.random.default_rng(8), 3000
    useful, noise = (rng.random(count) < 0.2 for _column in range(2))
    odds = np.log(0.03 / 0.97) + np.log(6.0) * (useful - 0.2)
    effect = (rng.random(count) < 1.0 / (1.0 + np.exp(-odds))) * rng.normal(0.0, 0.02, count)
    products, columns = products_of(effect, 100_000, rng), np.stack([useful - useful.mean(), noise - noise.mean()], axis=1)
    with ThreadPoolExecutor(4) as pool:
        found = joint_law.joint(products, columns, np.zeros(count), 90, 4, pool)
        middle = found["draws"].mean(axis=0)
        held = joint_law.joint(products, columns, np.zeros(count), 90, 4, pool, one=middle)
    low, high = np.quantile(found["draws"][:, 0], [0.025, 0.975])
    assert low < np.log(0.03 / 0.97) < high and high - low < 3.0, (low, high)
    assert found["matters"][0] > 0.9 > found["matters"][1], found["matters"]
    assert abs(found["noise"] - 1.0) < 0.03
    assert np.corrcoef(found["means"].mean(axis=0), effect)[0, 1] ** 2 > 0.8
    # One law that is held stays, and near the middle of those drawn it gives almost the same means.
    assert (held["draws"] == middle).all()
    assert np.corrcoef(found["means"].mean(axis=0), held["means"].mean(axis=0))[0, 1] > 0.98
    people = rng.standard_normal((count, 400)).astype(np.float32)
    for own in (found, held):
        assert own["states"].shape == (4 * joint_law.STATES, count)
        assert 0.8 < joint_law.inside(own["states"] @ people, effect @ people) < 0.99


def test_a_true_value_drawn_like_the_scores_lies_inside_as_often_as_said():
    draws = np.random.default_rng(2).standard_normal((13, 40_000))
    assert abs(joint_law.inside(draws[1:], draws[0]) - 0.95) < 0.005
