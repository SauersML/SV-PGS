"""Effects and the numbers of their law in one chain (``benchmarks.averages.joint_law``)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import ks_2samp

from benchmarks.averages import joint_law
from sv_pgs.effect_law import MATTERS, PRIOR_SPREAD, SHARES, SPREAD, WIDTHS, nodes_of
from sv_pgs.prior_average import law_heritability
from tests.test_averages import products_of


def test_where_the_data_say_nothing_the_law_goes_where_its_prior_does():
    """Every step of the law keeps the prior: effects are drawn anew from the law, the law from the effects, and nothing else is known."""
    records, columns, rounds = 40, np.random.default_rng(1).standard_normal((40, 2)), 6000
    centre = np.array([-1.0, 0.5, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0])

    def one(seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        law, kept = joint_law.LawChain(centre, joint_law.Prior(centre), columns, np.zeros(records), rng), []
        for turn in range(rounds):
            numbers = law.numbers
            acts = rng.random(records) < 1.0 / (1.0 + np.exp(-(numbers[0] + columns @ numbers[4:6])))
            place = np.where(acts, numbers[1] + np.exp(numbers[2]) * SPREAD[rng.choice(SPREAD.size, records, p=SHARES)], numbers[3]) + columns @ numbers[6:]
            square = np.exp(place) * np.square(rng.standard_normal(records))
            square *= law.size(0.0, 0.0) ** 2
            if turn < rounds // 10:
                law.look(square)
            law.move(square)
            law.carry(np.sqrt(square) * rng.choice([-1.0, 1.0], records), lambda _before, _after: 0.0)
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


def test_under_the_prior_of_the_share_the_size_of_all_effects_goes_where_it_says_whatever_else_the_law_is():
    rng, count = np.random.default_rng(4), 300
    products, columns, steps = products_of(np.zeros(count), 20_000, rng), rng.standard_normal((count, 2)), np.arange(-60.0, 60.0, 0.5)
    before, masses = joint_law.of_share(products, columns, np.zeros(count), middle=-2.0, width=1.5), []
    for odds, width, column in ((-6.0, 0.0, 0.0), (-2.0, 1.0, 0.7), (3.0, -0.5, -1.0)):
        numbers = np.array([odds, 0.0, width, 0.0, column, 0.0, 0.0, column])
        numbers[3] = np.log(0.05) + 0.5 * np.exp(2.0 * width) - np.logaddexp(0.0, -odds)
        others = -0.5 * np.square((numbers[[0, 2]] - before.centre[[0, 2]]) / PRIOR_SPREAD[[0, 2]]).sum()
        log, share = np.empty(steps.size), np.empty(steps.size)
        for at, step in enumerate(steps):
            moved = numbers + step * np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
            log[at] = before.of(moved) - others
            with np.errstate(all="ignore"):
                share[at] = law_heritability(nodes_of(moved, columns, np.zeros(count)), np.ones(count, dtype=bool))(-np.log(products.noise(np.zeros(1))))
        weight = np.exp(log)
        masses.append(weight.sum() * 0.5 / (1.5 * np.sqrt(2.0 * np.pi)))
        known = weight > 0.0
        middle = weight[known] @ share[known] / weight.sum()
        assert abs(middle + 2.0) < 0.02 and abs(np.sqrt(weight[known] @ np.square(share[known] - middle) / weight.sum()) - 1.5) < 0.02
    np.testing.assert_allclose(masses, 1.0, atol=0.01)


def test_effects_taken_along_at_their_ranks_have_the_other_law_and_come_back():
    rng, records = np.random.default_rng(3), 20_000

    def drawn(odds: float, middle: float, width: float, small: float) -> tuple[np.ndarray, tuple]:
        nodes, acts = np.exp(0.5 * (middle + width * SPREAD)), rng.random(records) < 1.0 / (1.0 + np.exp(-odds))
        deviation = np.where(acts, nodes[rng.choice(SPREAD.size, records, p=SHARES)], small)
        return 2.0 * deviation * rng.standard_normal(records), (np.full(records, odds), np.full(records, 2.0), nodes, small)

    (few, from_few), (many, to_many) = drawn(-5.0, 2.0, 1.0, 0.01), drawn(2.0, -3.0, 0.5, 0.05)
    there, back = np.empty(records), np.empty(records)
    assert joint_law.carried(few, *from_few, *to_many, there) and joint_law.carried(there, *to_many, *from_few, back)
    np.testing.assert_allclose(back, few, rtol=1e-6)
    assert (np.argsort(np.abs(few)) == np.argsort(np.abs(there))).all() and (np.sign(few) == np.sign(there)).all()
    assert ks_2samp(there, many).pvalue > 1e-3 > ks_2samp(few, many).pvalue


def test_an_effect_at_its_limit_gets_a_place_from_there_on_as_the_law_has_them():
    rng, records, least = np.random.default_rng(6), 40_000, 1.5
    centre = np.array([-1.0, -0.5, 0.0, -1.0, 0.0, 0.0])
    law = joint_law.LawChain(centre, joint_law.Prior(centre), np.zeros((records, 1)), np.full(records, 0.3), rng)
    _odds, scale, sds, small = law.laid(centre)
    acts = rng.random(records) < 1.0 / (1.0 + np.exp(1.0))
    drawn = scale * np.where(acts, sds[rng.choice(SPREAD.size, records, p=SHARES)], small) * rng.standard_normal(records)
    beyond = np.abs(drawn) >= least
    found = law.outward(np.clip(drawn, -least, least), np.full(records, least))
    assert (found[~beyond] == drawn[~beyond]).all() and (np.sign(found) == np.sign(drawn)).all()
    assert (np.abs(found[beyond]) >= least).all() and ks_2samp(np.abs(found[beyond]), np.abs(drawn[beyond])).pvalue > 1e-3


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
