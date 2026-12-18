"""Laws of the effects and what a sampler makes of them (``benchmarks.averages``), where the answer is known."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from benchmarks.averages import learn_law, reads_needed
from benchmarks.simulate import CODES_PER_ALLELE
from sv_pgs import effect_law


def test_the_nodes_of_a_law_give_the_slopes_of_the_sampler():
    """Records without a neighbour, so a sweep's slopes hold no chance: ``Nodes`` says in words of nodes what ``sampled`` calculates."""
    rng, count = np.random.default_rng(6), 40
    columns = np.stack([rng.standard_normal(count), rng.random(count) < 0.3], axis=1)
    numbers = np.array([-2.0, -9.0, 0.4, -13.0, 0.5, -1.0, 0.3, 0.8])
    omega, shift = rng.uniform(2e3, 5e4, count), rng.normal(0.0, 400.0, count)
    base = rng.normal(0.0, 0.5, count)
    nodes, law = effect_law.nodes_of(numbers, columns, base), learn_law.each(numbers, columns, base)
    slopes, _field, _mean = learn_law.sampled(np.diag(omega).astype(np.float32), shift, omega, 1.0, *law, np.zeros((0, 2), dtype=np.int64), np.zeros(count), 2, 0, 1)
    seen = np.exp(nodes.log_scale[:, None] + nodes.log_variance) * omega[:, None]
    share = seen / (1.0 + seen)
    weight = np.exp(nodes.log_weight) * np.where(nodes.acts, nodes.acting[:, None], 1.0 - nodes.acting[:, None]) * np.sqrt(1.0 - share) * np.exp(0.5 * share * np.square(shift)[:, None] / omega[:, None])
    weight /= weight.sum(axis=1, keepdims=True)
    inner = 0.5 * share * ((1.0 - share) * np.square(shift)[:, None] / omega[:, None] - 1.0)
    expected = np.stack([(weight * (rate + stretch * inner)).sum(axis=1) for rate, stretch in zip(nodes.rates, nodes.stretches)])
    expected[0] -= nodes.acting
    for half in slopes:
        np.testing.assert_allclose(half, expected, rtol=2e-3, atol=1e-3)


def test_a_record_that_hardly_varies_in_the_fit_has_the_variance_per_allele_of_one_carrier_there():
    """What a law gives per code, through ``Products``, with a steep number for the frequency: a genotype that varies mostly outside the fit isn't let off with an effect as large as chance makes
    it, and one that never varies in it has less than any other."""
    people, inside = 2000, np.array([0.3, 0.1, 3e-6, 0.5, 0.0])
    products = learn_law.Products.of(np.diag(inside * people * CODES_PER_ALLELE**2).astype(np.float32), np.zeros(inside.size), float(people), people, 1)
    spread = learn_law.spread_of(products.gram, people)
    np.testing.assert_allclose(spread, inside, rtol=1e-6)
    _design, columns, base = learn_law.columns_of({"annotation_names": np.array([], dtype=str), "kind": np.zeros(inside.size, dtype=np.int64), "sv_length": np.ones(inside.size)}, spread, people)
    numbers = np.array([-2.0, -9.0, 0.4, -13.0, 0.0, 0.0, 0.0, -1.5, 0.0, 0.0])
    _chance, middle, _width, _small = products.priors(learn_law.each(numbers, columns, base))(0)
    np.testing.assert_allclose(np.diff(middle[:4]), -2.0 * np.diff(np.log(np.maximum(inside[:4], (1.0 - 1.0 / people) / people))), rtol=1e-5)
    assert middle[4] < middle[:4].min()


@pytest.mark.parametrize("at_once", [1, 7, 1000])
def test_what_the_slopes_say_together_is_what_each_region_says(monkeypatch: pytest.MonkeyPatch, at_once: int) -> None:
    """Also where regions have fewer pieces than others, or only one."""
    monkeypatch.setattr(effect_law, "_AT_ONCE", at_once)
    rng = np.random.default_rng(2)
    counts = np.array([6, 1, 4, 6, 2, 6])
    given = np.arange(6) < counts[:, None]
    slopes = np.where(given[:, None, :, None], rng.normal(0.3, 1.0, (6, 2, 6, 8)), 0.0)
    own = [slopes[region, :, :count] for region, count in enumerate(counts)]
    middle, found = sum(one.sum(axis=1) for one in own) / counts.sum(), np.zeros((8, 8))
    for one in own:
        first, second = one - middle[:, None]
        found += first.T @ second + first[1:].T @ second[:-1] + first[:-1].T @ second[1:]
    apart = np.stack([(one[0] - one[1]).sum(axis=0) for one in own])
    slope, information, error = effect_law.said(slopes, given)
    np.testing.assert_allclose(slope, sum(one.sum(axis=1).mean(axis=0) for one in own), rtol=1e-12)
    np.testing.assert_allclose(information, 0.5 * (found + found.T), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(error, 0.25 * apart.T @ apart, rtol=1e-12)


def far_from_a_strong_trait_s_law(update: effect_law.Update, stretches: int, rounds: int) -> tuple[dict, float]:
    """What ``update`` finds in rounds of an eighth, and how much less evidence it has than the right law, in nats. The log evidence is a quadratic, worth 1 to 100,000 nats a step by direction, and the
    pieces' slopes scatter as each one's share of the information says."""
    rng, size = np.random.default_rng(4), update.numbers.size
    turned = np.linalg.qr(rng.normal(size=(size, size)))[0]
    whole, count = (turned * np.geomspace(1.0, 1e5, size)) @ turned.T, stretches * update.pieces
    top = update.numbers + np.concatenate([[1.0, -2.0, -0.5, -1.0], rng.normal(0.0, 0.5, size - 4)])
    root = np.linalg.cholesky(whole / count).T
    own, sets = rng.normal(size=(stretches, 1, update.pieces, size)) @ root, np.array_split(rng.permutation(stretches), 8)
    for turn in range(rounds):
        moved, slope = range(stretches) if turn == 0 else sets[turn % 8], whole @ (top - update.numbers) / count
        update.take(moved, [own[at] + slope + 0.5 * rng.normal(size=(2, update.pieces, size)) @ root for at in moved])
    found = update.found()
    away = found["numbers"] - effect_law.posterior(whole, whole @ top + own.sum(axis=(0, 1, 2)), update.centre, 2000, 1).mean
    return found, 0.5 * float(away @ whole @ away)


def test_rounds_of_an_eighth_come_to_a_strong_trait_s_law():
    # An eighth of the pieces alone leaves some of 28 numbers without information, and a step that believes it runs off,
    # as that of 8e8ae72e did on measured traits of 100,000 people.
    found, less = far_from_a_strong_trait_s_law(effect_law.Update("few", 4e-7, 12, 96, 130, 1), 96, 130)
    assert found["away"] < 1.0 and less < found["numbers"].size


def test_the_law_handed_out_is_one_among_those_that_the_rounds_ran_with():
    """The trait says next to nothing about its law, but the share that acts has a steep slope in every round, as while a law is on its way: the quadratic's best place is far beyond all rounds."""
    rng, update = np.random.default_rng(5), effect_law.Update("few", 1e-6, 2, 40, 20, 1)
    steady = 60.0 / (40 * update.pieces) * np.eye(update.numbers.size)[0]
    for _turn in range(20):
        update.take(range(40), steady + rng.normal(0.0, 1e-3, (40, 2, update.pieces, update.numbers.size)))
    found, ran = update.found(), np.array(update.by_round[-10:])
    assert found["away"] > 50.0
    assert (ran.min(axis=0) <= found["numbers"]).all() and (found["numbers"] <= ran.max(axis=0)).all()
    np.testing.assert_allclose(found["draws"].mean(axis=0), found["numbers"], atol=0.35)


def test_the_columns_posterior_is_the_sum_over_all_their_widths():
    """Two columns, one that matters and one with a slope of 2.3 standard errors by chance, linked with each other and with the trait's own numbers."""
    rng, centre = np.random.default_rng(4), np.array([-4.6, -7.0, 0.0, -12.0, 0.0, 0.0, 0.0, 0.0])
    root = rng.normal(0.0, 1.0, (40, 8)) * np.array([3.0, 3.0, 1.0, 0.1, 2.0, 0.7, 2.0, 0.7])
    matrix = root.T @ root
    linear = matrix @ (centre + np.array([0.3, -0.4, 0.2, 0.0, 1.2, 0.35, 0.8, 0.35]))
    pull, total, weight, matters = linear - matrix @ centre, np.zeros(8), 0.0, np.zeros(2)
    prior = np.concatenate([[0.0], np.log(effect_law.MATTERS)])
    for first, one in enumerate(effect_law.WIDTHS):
        for second, other in enumerate(effect_law.WIDTHS):
            precision = np.concatenate([effect_law.PRIOR_SPREAD**-2.0, np.tile(np.array([one, other]) ** -2.0, 2)])
            covariance = np.linalg.inv(matrix + np.diag(precision))
            count = (first > 0) + (second > 0)
            height = prior[first] + prior[second] + np.log([1 / 3, 1 / 6, 1 / 3][count]) + 0.5 * (np.log(precision).sum() + np.linalg.slogdet(covariance)[1] + pull @ covariance @ pull)
            own = np.exp(height - 0.5 * pull @ np.linalg.solve(matrix, pull))
            weight, total, matters = weight + own, total + own * (covariance @ pull), matters + own * np.array([first > 0, second > 0])
    found = effect_law.posterior(matrix, linear, centre, 8000, 1)
    np.testing.assert_allclose(found.mean, centre + total / weight, atol=0.02)
    np.testing.assert_allclose(found.matters, matters / weight, atol=0.03)
    np.testing.assert_allclose(found.draws.mean(axis=0), found.mean, atol=0.12)


def products_of(effect: np.ndarray, people: int, rng: np.random.Generator) -> learn_law.Products:
    """A trait's products with records in a row, each correlated by .6 with the next, for a noise variance of 1."""
    count = len(effect)
    gram = people * 0.6 ** np.abs(np.arange(count)[:, None] - np.arange(count)).astype(np.float32)
    left = rng.standard_normal(count)
    for record in range(1, count):
        left[record] = 0.6 * left[record - 1] + 0.8 * left[record]
    scores = gram @ effect + np.sqrt(people) * left
    return learn_law.Products.of(gram, scores, people + 2.0 * effect @ scores - effect @ (gram @ effect), people, 1)


def test_a_learned_law_finds_the_acting_records_and_leaves_noise_alone():
    rng, count = np.random.default_rng(8), 6000
    useful, noise = (rng.random(count) < 0.2 for _column in range(2))
    odds = np.log(0.03 / 0.97) + np.log(6.0) * (useful - 0.2)
    effect = (rng.random(count) < 1.0 / (1.0 + np.exp(-odds))) * rng.normal(0.0, 0.02, count)
    products = products_of(effect, 100_000, rng)
    columns = np.stack([useful - useful.mean(), noise - noise.mean()], axis=1)
    with ThreadPoolExecutor(4) as pool:
        for name, rounds, share in (("few", 40, 1), ("wide", 40, 1), ("wide", 65, 4)):
            found = learn_law.learn(products, columns, np.zeros(len(columns)), name, rounds, 40, pool, 3, share)
            told = learn_law.told(found, ["useful", "noise"])
            assert abs(told["log odds of acting"][0] - np.log(0.03 / 0.97)) < 0.7, told
            assert told["useful"]["factor"][1] > 1.5, told
            assert told["useful"]["matters"] > 0.9 > told["noise"]["matters"], told
            assert 1 / 1.3 < told["noise"]["factor"][0] < 1.3, told
            assert told["noise"]["factor"][1] < 1.0 < told["noise"]["factor"][2], told
            assert abs(found["way"][-1]["noise"] - 1.0) < 0.02, told


def test_the_packages_step_on_products_of_records_finds_the_exact_means_of_a_normal_law():
    rng, count, people, noise = np.random.default_rng(8), 300, 10_000, 1.0
    gram = (people * 0.8 ** np.abs(np.arange(count)[:, None] - np.arange(count))).astype(np.float32)
    scores = gram @ (0.03 * rng.standard_normal(count)) + np.linalg.cholesky(gram.astype(np.float64)) @ rng.standard_normal(count)
    variance = 0.0009
    law = reads_needed.Numbers(np.zeros(count, dtype=np.int64), np.diag(gram).astype(np.float64), np.zeros(count), np.log([[0.5, 0.5]]), np.log([[variance, variance]]), noise)
    exact = np.linalg.solve(gram.astype(np.float64) / noise + np.eye(count) / variance, scores / noise)
    boards = [reads_needed.pieces_of(gram, np.array(borders)) for borders in ([0, 100, 200, 300], [0, 50, 150, 250, 300])]
    solution, _reads = reads_needed.settled(gram, scores, law, boards[0])
    assert np.abs(solution - exact).max() < 1e-4
    chains = np.mean([means for turn, (means, _states, _seconds) in enumerate(reads_needed.sampled(gram, scores, law, boards, np.zeros(count), 4, 10, 220, 5)) if turn >= 20], axis=0)
    error = max(float((chains.std(axis=0, ddof=1) / 2.0).mean()), 1e-5)
    assert np.sqrt(np.mean(np.square(chains.mean(axis=0) - exact))) < 3.0 * error
