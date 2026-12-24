"""Laws of the effects and what a sampler makes of them (``benchmarks.averages``), where the answer is known."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from benchmarks.averages import learn_law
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


def evidence_at(numbers: np.ndarray, columns: np.ndarray, pulls: np.ndarray, people: float) -> tuple[float, np.ndarray, np.ndarray]:
    """The log evidence of records without a neighbour, whose standardized products are ``pulls``, with each one's exact slopes [records, numbers] and the second derivatives [numbers, numbers] of all."""
    law, count = effect_law.nodes_of(numbers, columns, np.zeros(pulls.size)), columns.shape[1]
    omega = people * np.exp(law.log_scale[:, None] + law.log_variance)
    share, square = omega / (1.0 + omega), np.square(pulls)[:, None]
    log = np.log(np.where(law.acts, law.acting[:, None], 1.0 - law.acting[:, None])) + law.log_weight + 0.5 * (square * share - np.log1p(omega))
    most = log.max(axis=1, keepdims=True)
    weights, evidence = np.exp(log - most), float((most[:, 0] + np.log(np.exp(log - most).sum(axis=1))).sum())
    weights /= weights.sum(axis=1, keepdims=True)
    once, twice = 0.5 * share * ((1.0 - share) * square - 1.0), 0.5 * share * (1.0 - share) * ((1.0 - 2.0 * share) * square - 1.0)
    own = law.rates[:, None] + law.stretches[:, None] * once
    own[0] -= law.acting[:, None]
    slopes = np.einsum("rjv,jv->rj", own, weights)
    bent = np.einsum("rjv,qjv,jv->rqj", own, own, weights) + np.einsum("rv,qv,jv->rqj", law.stretches, law.stretches, weights * twice) - np.einsum("rj,qj->rqj", slopes, slopes)
    bent[2, 2] += (law.stretches[2] * once * weights).sum(axis=1)  # a node's log variance is no straight line in the width
    bent[0, 0] -= law.acting * (1.0 - law.acting)
    spread = np.zeros((pulls.size, 4, 4 + 2 * count))
    spread[:, range(4), range(4)] = 1.0
    spread[:, 0, 4 : 4 + count] = columns
    spread[:, 1, 4 + count :] = spread[:, 3, 4 + count :] = columns
    return evidence, np.einsum("rj,jrn->jn", slopes, spread), np.einsum("jrn,rqj,jqm->nm", spread, bent, spread, optimize=True)


def test_two_starts_learn_one_law_where_the_evidence_bends_up_on_the_way():
    """10,000 people and records of a weak trait, a tenth of a rare kind of record acting with ten times the variance, with the evidence's exact slopes and curvature. Where it bends up, the step of 34cbc324
    was held by the prior alone: it promised 137,000 nats, and the two starts ended 11 nats apart."""
    rng, people, records, stretches, rounds = np.random.default_rng(1), 10_000, 10_000, 40, 65
    rare = rng.random(records) < 0.05
    effects = (rng.random(records) < np.where(rare, 0.1, 0.01)) * rng.normal(size=records) * np.where(rare, np.sqrt(10.0), 1.0)
    pulls = effects * np.sqrt(0.05 / np.sum(np.square(effects)) * people) + rng.normal(size=records)
    columns = np.column_stack([rng.normal(size=records), rare, rng.normal(size=(records, 6))])
    columns = (columns - columns.mean(axis=0)) / columns.std(axis=0)
    # The curvature that the test gives is that of the evidence.
    at, step = np.concatenate([effect_law.start("few", 5e-6, 0), np.full(16, 0.1)]), 1e-4
    numeric = [(evidence_at(at + go, columns, pulls, people)[1].sum(axis=0) - evidence_at(at - go, columns, pulls, people)[1].sum(axis=0)) / (2.0 * step) for go in step * np.eye(at.size)]
    exact = evidence_at(at, columns, pulls, people)[2]
    np.testing.assert_allclose(numeric, exact, atol=1e-6 * np.abs(exact).max())
    ends, regions = [], np.array_split(np.arange(records), stretches)
    for name in ("few", "many"):
        update, promised = effect_law.Update(name, 0.05 / records, columns.shape[1], stretches, rounds, 1), []
        for turn in range(rounds):
            moved, slopes, lacks = range(stretches) if turn == 0 else range(turn % 8, stretches, 8), [], []
            for region in moved:
                rows = regions[region]
                _evidence, own, bent = evidence_at(update.numbers, columns[rows], pulls[rows], people)
                pieces = np.add.reduceat(own, effect_law.borders_of(rows.size, update.pieces)[:-1], axis=0)
                slopes.append(np.stack([pieces, pieces]))
                lacks.append(np.outer(own.sum(axis=0), own.sum(axis=0)) + bent)
            promised.append(update.take(moved, slopes, lacks))
        found = update.found()
        # No trait of this heritability has more than people x heritability / 2 nats to give.
        assert max(promised) < 0.5 * people * 0.05 and found["away"] < 3.0
        ends.append(evidence_at(found["numbers"], columns, pulls, people)[0])
    assert min(ends) > 100.0 and abs(ends[0] - ends[1]) < 3.0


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
