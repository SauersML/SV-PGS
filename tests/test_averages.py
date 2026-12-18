"""The ways to average a posterior with many solutions (``benchmarks.averages``), where the answer is known."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from benchmarks.averages import law_slopes, learn_law, reads_needed, solvers
from benchmarks.simulate import CODES_PER_ALLELE
from sv_pgs import effect_law


def _problem(nodes: np.ndarray, weights: np.ndarray, records: int = 60, people: int = 150) -> solvers.Problem:
    rng = np.random.default_rng(5)
    columns = rng.standard_normal((records, people))
    for record in range(1, records, 3):
        columns[record] = 0.9 * columns[record - 1] + 0.436 * columns[record]
    trait = columns[::7].sum(axis=0) * 0.3 + rng.standard_normal(people)
    return solvers.Problem(columns @ columns.T, columns @ trait, np.log(weights)[None, :], np.zeros(records, dtype=np.int64), np.zeros(records), nodes, np.zeros(records))


@pytest.mark.parametrize("joint", [False, True])
def test_where_every_law_is_normal_the_corrected_average_is_the_exact_mean(joint):
    problem = _problem(np.log([0.05, 0.05]), np.array([0.5, 0.5]))
    exact = np.linalg.solve(problem.precision + 20.0 * np.eye(problem.count), problem.score)
    borders = np.array([0, 30, 60])
    plain = solvers.sampler(problem, borders, 2, 3, 1, 2, 1, joint=joint)[0]
    corrected = solvers.sampler(problem, borders, 2, 3, 1, 2, 1, joint=joint, average="whole")[0]
    assert np.abs(plain - exact).max() > 1e-3
    np.testing.assert_allclose(corrected, exact, atol=1e-10)


@pytest.mark.parametrize("average", ["sweeps", "joint", "pieces", "whole"])
def test_the_samplers_averages_agree_with_the_repositorys_exact_sampler(average):
    from benchmarks import gibbs

    problem = _problem(np.log([1e-6, 0.01, 0.3]), np.array([0.8, 0.1, 0.1]))
    variance = np.tile(np.exp(problem.nodes), (problem.count, 1))
    exact = gibbs.sample(problem.precision, problem.score, 1.0, problem.log_density, problem.class_index, variance, 20_000, 3).mean
    error = exact.std(axis=0, ddof=1) / np.sqrt(len(exact))
    found, chains, _last = solvers.sampler(problem, np.array([0, 30, 60]), 8, 10, 100, 1000, 2, joint=True, average=average)
    own = chains.std(axis=0, ddof=1) / np.sqrt(len(chains))
    assert np.abs(found - exact.mean(axis=0)).max() < 5.0 * np.sqrt(error**2 + own**2).max() + 1e-4


def test_slopes_integrate_to_the_evidence_of_normal_laws():
    rng = np.random.default_rng(4)
    base = rng.standard_normal((40, 3000))
    records = base + 0.8 * np.roll(base, 1, axis=0)
    records /= records.std(axis=1, keepdims=True)
    outcome = rng.normal(0.0, 0.03, 40) @ records + rng.standard_normal(3000)
    gram, products = records @ records.T, records @ outcome
    omega = np.diag(gram)

    def evidence(variance):
        matrix = np.eye(40) + variance * gram
        return 0.5 * variance * products @ np.linalg.solve(matrix, products) - 0.5 * np.linalg.slogdet(matrix)[1]

    laws = [law_slopes.pooled((np.full((40, 1), variance), np.ones((40, 1))), np.arange(40), omega) for variance in (2e-4, 2e-3)]
    pairs = np.argwhere(np.triu(np.abs(gram) > 0.3 * 3000, 1))
    slopes = [
        law_slopes.sampled(np.ascontiguousarray(gram, np.float32), products, omega, *law_slopes.between(*laws, at), pairs, np.zeros(40), 12_000, 2_000, seed)[2].mean()
        for seed, at in enumerate(law_slopes.path(products, omega))
    ]
    assert abs(law_slopes.STEP * sum(slopes) - (evidence(2e-3) - evidence(2e-4))) < 0.15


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


@pytest.mark.parametrize("farthest", [np.ones(12), np.geomspace(1.0, 10.0, 12)], ids=["columns within one", "columns up to ten"])
def test_rounds_of_an_eighth_come_to_a_strong_trait_s_law(farthest):
    # An eighth of the pieces alone leaves some of 28 numbers without information, and a step that believes it runs off,
    # as that of 8e8ae72e did on measured traits of 100,000 people. And the numbers make up for each other: a step whose parts are shortened one by one runs off as well.
    found, less = far_from_a_strong_trait_s_law(effect_law.Update("few", 4e-7, farthest, 96, 130, 1), 96, 130)
    assert found["away"] < 1.0 and less < found["numbers"].size


def test_the_law_handed_out_is_one_among_those_that_the_rounds_ran_with():
    """The trait says next to nothing about its law, but the share that acts has a steep slope in every round, as while a law is on its way: the quadratic's best place is far beyond all rounds."""
    rng, update = np.random.default_rng(5), effect_law.Update("few", 1e-6, np.ones(2), 40, 20, 1)
    steady = 60.0 / (40 * update.pieces) * np.eye(update.numbers.size)[0]
    for _turn in range(20):
        update.take(range(40), steady + rng.normal(0.0, 1e-3, (40, 2, update.pieces, update.numbers.size)))
    found, ran = update.found(), np.array(update.by_round[-10:])
    assert found["away"] > 50.0
    assert (ran.min(axis=0) <= found["numbers"]).all() and (found["numbers"] <= ran.max(axis=0)).all()
    np.testing.assert_allclose(found["draws"].mean(axis=0), found["numbers"], atol=0.35)


@pytest.mark.parametrize("start", ["few", "wide"])
def test_no_number_moves_a_record_s_law_by_more_than_one_in_a_round(start):
    """A column is 5.4 at one record, and every slope is steep: per unit of the column's numbers the law of that record moves 5.4 times as far."""
    rng = np.random.default_rng(3)
    columns = np.column_stack([rng.normal(size=500), np.append(rng.uniform(-1.0, 1.0, 499), 5.4)])
    farthest = effect_law.farthest_of(columns)
    np.testing.assert_allclose(farthest, np.abs(columns).max(axis=0))
    np.testing.assert_allclose(farthest, effect_law.farthest_of(effect_law.OwnColumns(columns[:, 0], columns[:, 1:])))
    update = effect_law.Update(start, 1e-6, farthest, 40, 4, 1)
    before = update.numbers
    update.take(range(40), 50.0 / update.pieces + rng.normal(0.0, 1e-3, (40, 2, update.pieces, before.size)))
    step = update.numbers - before
    # The log of a log-normal's mean has the slope width^2 in the log of its width. The columns don't hold these four up.
    assert np.isclose(np.abs(step[:4] * [1.0, 1.0, np.exp(2.0 * before[2]), 1.0]).max(), 1.0)
    for column in range(2):
        moved = np.abs(columns[:, column, None] * step[[4 + column, 6 + column]]).max()
        assert np.isclose(moved, 1.0), (column, moved)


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
