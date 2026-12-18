"""Effects and the numbers of their law in one chain (``benchmarks.averages.joint_law``)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import ks_2samp

from benchmarks.averages import joint_law
from benchmarks.averages.learn_law import Products, each
from benchmarks.averages.yes_no import YesNo, constant_for
from sv_pgs.effect_law import MATTERS, PRIOR_SPREAD, SHARES, SPREAD, WIDTHS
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
            square *= law.size(lambda _factor: 0.0) ** 2
            if turn < rounds // 10:
                law.look(square)
            law.move(square)
            law.carry(np.sqrt(square) * rng.choice([-1.0, 1.0], records), lambda _effect: 0.0)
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


def test_a_yes_no_traits_constant_goes_along_with_all_effects_and_comes_back():
    """There and back it takes the same way, so that a change of all effects is decided by the answers' likelihood alone."""
    rng, people = np.random.default_rng(6), 500
    codes, covariates = (127 * rng.binomial(2, 0.3, (30, people))).astype(np.uint8), rng.standard_normal((people, 2))
    centred, values = codes - codes.mean(axis=1, keepdims=True), (rng.random(people) < 0.1).astype(float)
    products = YesNo.of(codes, covariates, values, (centred @ centred.T).astype(np.float32), chains=1)
    first, second = (scatter * products.noise(np.zeros(1)) / 127 * rng.standard_normal(30) for scatter in (0.1, 1.5))
    beside = products.design @ rng.standard_normal(3)
    here = joint_law.Answers(products, first, products.start(first)[1] + beside)
    odds = here.explained(second, here.of(second))
    there = joint_law.Answers(products, second, odds)
    np.testing.assert_allclose(there.beyond, here.beyond, atol=1e-6)
    np.testing.assert_allclose(there.explained(first, there.of(first)), products.start(first)[1] + beside, atol=1e-6)
    assert np.isclose(here.height(second, here.of(second)), values @ odds - np.logaddexp(0.0, odds).sum())
    # The answers want another constant beside large effects than beside small ones, and there is one beside any.
    assert np.abs((odds - products.given(second)) - (products.start(first)[1] + beside - products.given(first))).max() > 0.1
    for scatter in (0.1, 10.0, 1000.0):
        far = scatter * rng.standard_normal(people)
        assert np.isclose((1.0 / (1.0 + np.exp(-np.clip(far + constant_for(far, 7.0), -700.0, 700.0)))).sum(), 7.0, atol=1e-6)


def test_the_evidence_between_two_laws_is_the_records_own():
    """Unlinked records, so that each one's product with the trait has a density in closed form."""
    rng, count, people = np.random.default_rng(12), 300, 10_000_000
    scores = np.sqrt(people) * rng.standard_normal(count) * np.where(rng.random(count) < 0.1, 5.0, 1.0)
    products, columns, base = Products.of(np.diag(np.full(count, np.float32(people))), scores, float(people), people, 1), rng.standard_normal((count, 1)), np.zeros(count)
    here, there = np.array([-2.5, np.log(20.0 / people), -0.5, np.log(0.1 / people), 0.3, 0.0]), np.array([1.0, np.log(2.0 / people), 0.3, np.log(0.02 / people), 0.0, 0.3])

    def evidence(numbers: np.ndarray) -> float:
        chance, middle, width, small = each(numbers, columns, base)
        spread = people + people**2 * np.exp(np.column_stack([small, middle[:, None] + width * SPREAD]))
        return float(np.log((np.column_stack([1.0 - chance, chance[:, None] * SHARES]) * np.exp(-0.5 * scores[:, None] ** 2 / spread) / np.sqrt(spread)).sum(axis=1)).sum())

    ways = [np.mean([joint_law.walked(products, columns, base, products.start(), *ends, 150, 10_000_000 * seed) for seed in range(4)]) for ends in ((here, there), (there, here))]
    assert abs(evidence(there) - evidence(here)) > 5.0
    np.testing.assert_allclose(0.5 * (ways[0] - ways[1]), evidence(there) - evidence(here), atol=1.0)


def test_each_start_counts_by_its_weight_and_the_halves_share_no_chain():
    for few, of_few in ((1.0, 16), (0.75, 12), (0.5, 8), (0.0, 0)):
        own = joint_law.by_weight(16, few)
        assert sum(at % 2 == 0 for at in own) == of_few and not set(own[0::2]) & set(own[1::2])
    assert sorted(joint_law.by_weight(16, 0.5)) == list(range(16))


def test_a_chain_of_effects_and_law_finds_the_acting_records_and_leaves_noise_alone():
    rng, count = np.random.default_rng(8), 3000
    useful, noise = (rng.random(count) < 0.2 for _column in range(2))
    odds = np.log(0.03 / 0.97) + np.log(6.0) * (useful - 0.2)
    effect = (rng.random(count) < 1.0 / (1.0 + np.exp(-odds))) * rng.normal(0.0, 0.02, count)
    products, columns = products_of(effect, 100_000, rng), np.stack([useful - useful.mean(), noise - noise.mean()], axis=1)
    with ThreadPoolExecutor(4) as pool:
        found = joint_law.joint(products, columns, np.zeros(count), 300, 4, pool)
        middle = found["draws"].mean(axis=0)
        held = joint_law.joint(products, columns, np.zeros(count), 300, 4, pool, one=middle)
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
