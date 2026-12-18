"""The ways to average a posterior with many solutions (``benchmarks.averages``), where the answer is known."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from benchmarks.averages import law_slopes, learn_law, reads_needed, same_people, solvers
from benchmarks.simulate import CODES_PER_ALLELE
from sv_pgs import effect_law
from sv_pgs.annotation_design import LawColumns
from sv_pgs.prior_average import law_excess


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


def test_a_prior_learned_again_finds_how_many_records_act():
    rng = np.random.default_rng(7)
    columns = rng.standard_normal((400, 2000))
    effects = np.where(rng.random(400) < 0.2, rng.standard_normal(400) * np.sqrt(0.05), 0.0)
    trait = effects @ columns + rng.standard_normal(2000)
    nodes = np.log([1e-8, 0.05])
    problem = solvers.Problem(columns @ columns.T, columns @ trait, np.log([[0.5, 0.5]]), np.zeros(400, dtype=np.int64), np.zeros(400), nodes, np.zeros(400))
    found = np.exp(solvers.relearned(problem, np.array([0, 200, 400]), 40, 1).log_density[0, 1])
    acting = np.count_nonzero(effects) / 400
    assert abs(found - acting) < 0.06


def test_the_sampler_inside_the_package_gives_the_posteriors_mean():
    """Under a law that it was given, so that there is one posterior."""
    from benchmarks import correctness
    from benchmarks.averages import problems

    setting = correctness.SETTINGS["strong_ld_0.05_causal_h0.2"]
    problem, rest = problems.of_correctness(setting, 2, "oracle")
    exact, chains, _last = solvers.sampler(problem, solvers.cuts(problem, 256), 8, 10, 60, 600, 1)
    score, found = (mean @ rest["scored"] for mean in (exact, rest["package"]))
    assert np.std(found - score) < 0.05 * np.std(score)


def test_every_version_s_score_is_judged_without_its_problem(tmp_path, capsys):
    """A learned trait's too, whose two starts' scores stand beside its own."""
    from benchmarks.averages import compare

    (row,) = compare.one((_folders(tmp_path, "learned"), "strong_ld_0.05_causal_h0.2", 2, None, 0, "learned", "full"))
    assert row["way"] == "learned" and row["settled"] in (True, False) and 0.1 < row["r2"] <= 1.0
    assert len(row["starts"]) == 2 and all(abs(own - row["r2"]) < 0.1 for own in row["starts"].values())
    compare.each_trait([row, {**row, "way": "before", "r2": row["r2"] - 0.02}], "before")
    assert "1 traits, mean +0.0200" in capsys.readouterr().out


def _folders(out, label):
    (out / f"rows {label}").mkdir(parents=True)
    return out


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


@pytest.mark.parametrize("chi_square", [1.0, 30.0, 120.0])
def test_the_path_between_two_laws_holds_all_that_one_record_can_gain(chi_square):
    omega, gram, pairs = np.array([1e5]), np.full((1, 1), 1e5, np.float32), np.empty((0, 2), dtype=np.int64)
    products = np.sqrt(chi_square * omega)
    laws = [(np.array([[1e-30, variance]]), np.array([[1.0 - chance, chance]])) for variance, chance in ((1e-7, 0.5), (1e-3, 0.01))]

    def evidence(law: law_slopes.Law) -> float:
        spread = 1.0 + law[0][0] * omega[0]
        return float(np.log(law[1][0] / np.sqrt(spread) @ np.exp(-0.5 * chi_square / spread)))

    for first, second in (laws, laws[::-1]):
        slopes = [law_slopes.sampled(gram, products, omega, *law_slopes.between(first, second, at), pairs, np.zeros(1), 20, 0, 1)[2].mean() for at in law_slopes.path(products, omega)]
        assert abs(law_slopes.STEP * sum(slopes) - (evidence(second) - evidence(first))) < 0.01


def test_a_given_log_normal_lies_where_the_packages_prior_has_it():
    deviation = np.sqrt(np.array([0.5, 0.02, 0.0]))
    variance, weight = law_slopes.normal_law(-17.1, 3.0, law_slopes.placed(deviation))
    expected = (variance * weight).sum(axis=1)
    np.testing.assert_allclose(expected[1] / expected[0], 0.02 / 0.5, rtol=1e-12)
    np.testing.assert_allclose(np.log(expected[0]), -17.1 + 4.5, atol=0.01)


def test_the_evidence_along_a_walk_is_the_sum_over_unlinked_records():
    rng, count, people, total = np.random.default_rng(5), 3000, 100_000, np.log(2e-5)
    offset = law_slopes.placed(np.sqrt(rng.uniform(0.02, 0.5, count)))
    sparse = np.full(count, 0.02), offset + total + np.log(50.0), 0.05, offset + total + np.log(50.0) - 16.0
    effect = (rng.random(count) < sparse[0]) * rng.standard_normal(count) * np.exp(0.5 * sparse[1])
    scores = people * effect + np.sqrt(people) * rng.standard_normal(count)
    products = learn_law.Products.of(people * np.eye(count, dtype=np.float32), scores, people * (1.0 + float(effect @ effect)), people, 1)
    laws, places = learn_law.walk([learn_law.log_normal(total - 4.5, 3.0, offset), learn_law.log_normal(total - 2.0, 2.0, offset), sparse])
    with ThreadPoolExecutor(4) as pool:
        found, _means, noises = learn_law.heights(products, laws, 5, 40, pool, 3)

    def exact(law: learn_law.Law) -> float:
        chance, middle, width, small = law
        variance = np.exp(np.column_stack([small, middle[:, None] + width * effect_law.SPREAD])) + noises[0] / people
        weight = np.column_stack([1.0 - chance, chance[:, None] * effect_law.SHARES])
        return float(np.log((weight * np.exp(-0.5 * np.square(scores / people)[:, None] / variance) / np.sqrt(variance)).sum(axis=1)).sum())

    for at in places[1:]:
        height, _error, sampling = learn_law.summed(found[at])
        assert abs(height - (exact(laws[at]) - exact(laws[0]))) < 1.5 + 4.0 * sampling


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


def test_frequency_moves_the_variance_per_allele_by_a_power():
    spread, names = np.array([1e-4, 1e-3, 0.012, 0.1, 0.5]), np.array([], dtype=str)
    records = {"annotation_names": names, "kind": np.zeros(spread.size, dtype=np.int64), "sv_length": np.array([1, 5, 40, 1, 1])}
    numbers = np.array([-2.0, -9.0, 0.4, -13.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0])
    _design, columns, base = learn_law.columns_of(records, spread)
    np.testing.assert_allclose(np.exp(base).mean(), 1.0)
    per_allele = learn_law.each(numbers, columns, base)[1] - np.log(spread)
    np.testing.assert_allclose(np.diff(per_allele), (0.2 - 0.5) * np.diff(np.log(spread)))


def test_a_record_that_hardly_varies_in_the_fit_has_the_variance_per_allele_of_its_frequency_there():
    """What a law gives per code, through ``Products``: a genotype that varies mostly outside the fit isn't let off with an effect as large as chance makes it."""
    people, inside = 2000, np.array([0.3, 0.1, 3e-6, 0.5])
    products = learn_law.Products.of(np.diag(inside * people * CODES_PER_ALLELE**2).astype(np.float32), np.zeros(inside.size), float(people), people, 1)
    spread = learn_law.spread_of(products.gram, people)
    np.testing.assert_allclose(spread, inside, rtol=1e-6)
    _design, columns, base = learn_law.columns_of({"annotation_names": np.array([], dtype=str), "kind": np.zeros(inside.size, dtype=np.int64), "sv_length": np.ones(inside.size)}, spread)
    numbers = np.array([-2.0, -9.0, 0.4, -13.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    _chance, middle, _width, _small = products.priors(learn_law.each(numbers, columns, base))(0)
    np.testing.assert_allclose(np.diff(middle), -0.5 * np.diff(np.log(inside)), rtol=1e-5)


def test_only_a_structural_variant_has_a_length():
    records = {"annotation_names": np.array([], dtype=str), "kind": np.array([0, 3, 4, 5, 6]), "sv_length": np.array([1, 5000, 100, 1000, 10000])}
    design, columns, _base = learn_law.columns_of(records, np.full(5, 0.3))
    assert design.names == ("frequency", "SV", "SV length")
    np.testing.assert_allclose(columns[:, 2], np.log([1.0, 1.0, 0.1, 1.0, 10.0]), atol=1e-12)


def test_a_prior_known_from_other_traits_keeps_its_middle_and_spread(tmp_path):
    names, rng = ["frequency", "SV", "in_exon"], np.random.default_rng(8)
    (tmp_path / "known.json").write_text('{"other": {}, "one": {"log odds of acting": [-6.0, 0.8], "log width": [0.5, 0.2], "SV": {"odds": [2.0, 0.3], "variance": [0.1, 0.2]}, '
                                           '"frequency": {"odds": [0.0, 0.1], "variance": [0.0, 0.15]}, "in_exon": {"odds": [1.5, 0.5], "variance": [0.0, 0.1]}}}')
    known, no = learn_law.known_of(tmp_path / "known.json", "one", names), np.nan
    np.testing.assert_array_equal(known, [[-6.0, no, 0.5, no, 0.0, 2.0, 1.5, 0.0, 0.1, 0.0], [0.8, no, 0.2, no, 0.1, 0.3, 0.5, 0.15, 0.2, 0.1]])
    update = effect_law.Update("few", 2e-6, 3, 4, 8, 1, known=known)
    # The acting records still have all of the expected variance, and a trait without a word about it has the prior of a trait on its own.
    np.testing.assert_allclose(np.exp(update.centre[1] + 0.5 * np.exp(2.0 * 0.5)) / (1.0 + np.exp(6.0)), 2e-6)
    alone = effect_law.Update("few", 2e-6, 3, 4, 8, 1, known=learn_law.known_of(tmp_path / "known.json", "other", names))
    np.testing.assert_array_equal(alone.centre, effect_law.Update("few", 2e-6, 3, 4, 8, 1).centre)
    # With every column known the posterior is one normal distribution.
    root = rng.normal(size=(10, 10))
    matrix, linear, centre = root @ root.T, rng.normal(0.0, 5.0, 10), update.centre
    precision = np.array([0.8, 3.0, 0.2, 3.0, *known[1, 4:]]) ** -2.0
    found = effect_law.posterior(matrix, linear, centre, 4000, 1, known[1])
    np.testing.assert_allclose(found.mean, np.linalg.solve(matrix + np.diag(precision), linear + precision * centre))
    np.testing.assert_allclose(found.draws.std(axis=0), np.sqrt(np.diag(np.linalg.inv(matrix + np.diag(precision)))), rtol=0.06)
    assert (found.matters == 1.0).all()


def test_an_answer_says_how_wide_the_prior_alone_leaves_each_factor():
    """Of three columns two are learned around 0, and one has a middle and a spread from outside. Nearly no record acts, so a factor is the sum of a column's two numbers."""
    size, no, rng = 10, np.nan, np.random.default_rng(3)
    known = np.full((2, size), no)
    known[:, [0, 6, 9]] = [[-20.0, 1.5, 0.3], [0.1, 0.8, 0.6]]
    update = effect_law.Update("few", 2e-6, 3, 4, 4, 1, known=known)
    for _round in range(4):
        update.take(range(4), [np.zeros((2, update.pieces, size))] * 4)
    middle, low, high = update.found()["prior"]
    np.testing.assert_allclose([middle[2], low[2], high[2]], [1.8, 1.8 - 1.96, 1.8 + 1.96], atol=0.15)
    mattering = np.where(rng.random(400_000) < 0.5, rng.choice(effect_law.WIDTHS[1:], 400_000, p=effect_law.MATTERS), effect_law.WIDTHS[0])
    expected = np.quantile(mattering * np.sqrt(2.0) * rng.standard_normal(400_000), [0.025, 0.975])
    np.testing.assert_allclose(middle[:2], 0.0, atol=0.15)
    np.testing.assert_allclose(np.stack([low[:2], high[:2]], axis=1), np.tile(expected, (2, 1)), rtol=0.2)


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


def records_of_a_law() -> tuple[effect_law.OwnColumns, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(2)
    return effect_law.OwnColumns(rng.normal(size=3000), rng.normal(size=(3000, 2))), rng.normal(0.0, 0.3, 3000), rng.random(3000) < 0.8


def test_how_far_a_law_expects_too_much_has_the_slope_of_small_differences():
    columns, base, own = records_of_a_law()
    numbers = np.array([-3.0, -5.0, 0.2, -9.0, 0.5, -0.3, 0.2, 0.4, 0.1, -0.2])
    excess_of = lambda numbers: law_excess(effect_law.nodes_of(numbers, columns, base), own, columns, 1.0)  # noqa: E731
    far, slope = excess_of(numbers)
    steps = 0.02 * np.eye(numbers.size)
    np.testing.assert_allclose(slope, [(excess_of(numbers + step)[0] - excess_of(numbers - step)[0]) / 0.04 for step in steps], rtol=0.03, atol=0.01)
    assert far > 0.0
    # A law that can't expect as much as the middle of the prior isn't held back at all.
    assert excess_of(numbers - np.array([0.0, 10.0, 0.0, 6.0, *np.zeros(6)])) is None


def test_the_law_handed_out_is_where_its_prior_and_the_trait_agree_on_what_it_expects():
    # Every piece says that more variance is better, by 2 nats a step in the log, and says it alike everywhere: only the priors hold the law.
    columns, base, own = records_of_a_law()
    known = np.full((2, 10), np.nan)
    known[:, 4:] = [[0.0], [0.5]]
    update = effect_law.Update("few", 1e-4, 3, 4, 4, 1, known=known)
    excess_of = lambda numbers: law_excess(effect_law.nodes_of(numbers, columns, base), own, columns, 1.0)  # noqa: E731
    push = np.zeros((2, update.pieces, 10))
    push[:, :, 1] = 2.0 / (4 * update.pieces)
    for _round in range(4):
        update.take(range(4), [push] * 4, excess_of(update.numbers))
    free, held = update.found()["numbers"], update.found(excess_of)["numbers"]
    np.testing.assert_allclose(free[1], update.centre[1] + 2.0 * effect_law.PRIOR_SPREAD[1] ** 2)
    far, slope = excess_of(held)
    assert far < 0.8 * excess_of(free)[0]
    precision = np.concatenate([effect_law.PRIOR_SPREAD, np.full(6, 0.5)]) ** -2.0
    np.testing.assert_allclose(2.0 * (np.arange(10) == 1) - precision * (held - update.centre) - far * slope, 0.0, atol=0.03)


def test_the_level_is_the_mean_of_what_the_products_allow():
    error = np.sqrt(2.0 * 5000.0)
    grid = np.linspace(0.0, 4000.0, 400_001)
    for above in (-150.0, 0.0, 60.0, 2000.0):
        log = -0.5 * np.square((grid - above) / error)
        weight = np.exp(log - log.max())
        np.testing.assert_allclose(effect_law.level_of(above, 5000.0, 1e4) * 5000.0 * 1e4, (weight @ grid) / weight.sum(), rtol=1e-3)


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


def laws_with_and_without_silent_columns(acting: float) -> tuple[dict, np.ndarray]:
    """What the learner finds for a trait with every second record of a store, a share ``acting`` of its useful ones having an effect. Four columns are the same in all of its records and
    "again" repeats "useful" there, but not in the store. And [with all columns, with "useful" alone; middle, scatter; a useful record, another; log odds of acting, log variance]."""
    rng, count = np.random.default_rng(12), 3000
    rows, useful, again, elsewhere = 2 * np.arange(count), *(rng.random((3, 2 * count)) < 0.2)
    again[rows], elsewhere[rows] = useful[rows], True
    structural, variance = np.arange(2 * count) % 8 == 1, np.full(2 * count, 0.3)
    law = LawColumns.of(variance, np.zeros(2 * count), structural, np.where(structural, 50.0 + np.arange(2 * count), 1.0), {"useful": useful, "again": again, "elsewhere": elsewhere}, {})
    assert law.names == ("frequency", "SV", "SV length", "useful", "again", "elsewhere")
    columns, base = (own[rows] for own in law.at(rows, variance[rows]))
    assert not np.ptp(columns[:, [0, 1, 2, 5]], axis=0).any() and np.ptp(columns[:, 3] - columns[:, 4]) < 1e-12
    products = products_of((rng.random(count) < np.where(useful[rows], acting, 0.07 * acting)) * rng.normal(0.0, 0.02, count), 100_000, rng)
    with ThreadPoolExecutor(4) as pool:
        found = learn_law.learn(products, columns, base, "few", 40, 40, pool, 3)
    centre = effect_law.Update("few", products.level(), len(law.names), len(products.stretches), 40, 3).centre
    two, laws = columns[[np.argmax(useful[rows]), np.argmin(useful[rows])]], []
    for kept in (np.arange(6), np.array([3])):
        numbers, none = np.concatenate([np.arange(4), 4 + kept, 10 + kept]), np.zeros((2, kept.size))
        # The quadratic without a column is the one where its numbers are held at 0.
        own = effect_law.posterior(found["matrix"][np.ix_(numbers, numbers)], found["linear"][numbers], centre[numbers], 8000, 1)
        to = np.stack([np.concatenate([np.tile(np.eye(4)[number], (2, 1)), *pair], axis=1) for number, pair in enumerate([(two[:, kept], none), (none, two[:, kept])])], axis=1)
        laws.append([to @ own.mean, (own.draws @ to.reshape(4, -1).T).std(axis=0).reshape(2, 2)])
    return found, np.array(laws)


def test_columns_that_say_nothing_of_a_trait_leave_every_record_s_law_as_it_is():
    found, (whole, alone) = laws_with_and_without_silent_columns(0.15)
    assert all(np.all(np.isfinite(found[part])) for part in ("numbers", "draws", "matrix", "linear", "chance"))
    assert np.all(np.abs(whole[0] - alone[0]) < 0.2 * alone[1]), (whole, alone)
    np.testing.assert_allclose(whole[1], alone[1], rtol=0.2)
    # Where few records act, a law's expected variance goes with the exponential of the two numbers' sum. The useful records' is seen to be larger with their column twice as well.
    assert whole[0][0].sum() - whole[0][1].sum() > np.log(1.5), whole



def test_the_chains_common_part_predicts_as_endless_chains_would():
    rng = np.random.default_rng(8)
    truth = rng.standard_normal(20_000)
    score = 0.6 * truth + 0.5 * rng.standard_normal(truth.size)
    chains = score + 0.4 * rng.standard_normal((4, truth.size))
    endless = same_people.r2_of(score[None], truth)
    assert same_people.r2_of(chains, truth) < endless - 0.01
    assert abs(same_people.noiseless(chains, truth) - endless) < 0.01
    assert same_people.less(chains, chains[:1], truth)[0] > 0.0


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
    for start in (solution, np.zeros(count)):
        chains = np.mean([means for turn, (means, _states, _seconds) in enumerate(reads_needed.sampled(gram, scores, law, boards, start, 4, 10, 220, 5)) if turn >= 20], axis=0)
        error = max(float((chains.std(axis=0, ddof=1) / 2.0).mean()), 1e-5)
        assert np.sqrt(np.mean(np.square(chains.mean(axis=0) - exact))) < 3.0 * error


def test_intervals_from_free_states_hold_nine_people_in_ten(capsys):
    rng, people = np.random.default_rng(11), 4000
    mean = 2.0 * rng.standard_normal(people)
    states = {way: mean + rng.standard_normal((12, 32, people)) for way in ("fitted", "moving")}
    reads_needed.planned("trait law", {way: mean + 0.1 * (own - mean) for way, own in states.items()}, states, mean + rng.standard_normal(people))
    told = [json.loads(line.split(" ", 4)[4]) for line in capsys.readouterr().out.splitlines()]
    assert len(told) == 2 and set(told[0]) == {"8 x (2+8)", "16 x (2+4)", "32 x (2+2)", "8 x (4+8)", "16 x (4+4)", "32 x (4+2)", "32 x (2+8)", "32 x (9+2)"}
    for plan in (own for way in told for own in way.values()):
        assert abs(plan["truth"] - 0.88) < 0.03 and abs(plan["draws"] - 0.88) < 0.02 and abs(plan["loss"]) < 0.002


def test_a_distance_from_the_limit_has_no_chance_in_it():
    rng, people = np.random.default_rng(3), 50_000
    limit = rng.standard_normal(people)
    chains = limit + 0.3 + 0.5 * rng.standard_normal((8, people))
    one, other = (limit + 0.2 * rng.standard_normal(people) for _half in range(2))
    assert abs(reads_needed.left_of(chains, one, other) / people - 0.09) < 0.005


def test_two_runs_effects_are_apart_only_by_what_isnt_chance():
    rng, count = np.random.default_rng(4), 50_000
    effects, moved = rng.standard_normal(count), np.arange(count) % 2 == 0
    first, second = (effects + 0.5 * moved * way + 0.3 * rng.standard_normal((2, count)) for way in (1.0, 0.0))
    assert abs(reads_needed.apart(first, second, moved) - 0.25) < 0.02
    assert abs(reads_needed.apart(first, second, ~moved)) < 0.02


def test_a_near_copy_is_seen_only_across_a_border():
    gram = np.eye(3000, dtype=np.float32)
    for one, other in ((10, 20), (1020, 1030), (2047, 2048)):
        gram[one, other] = gram[other, one] = -0.95
    assert np.flatnonzero(reads_needed.across(gram, np.array([0, 1024, 2048, 3000]))).tolist() == [1020, 1030, 2047, 2048]
