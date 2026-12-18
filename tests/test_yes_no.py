"""The exact likelihood of a yes/no trait in the learner from samples, against sums and chains over the people themselves."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.special import expit

from benchmarks import law_test
from benchmarks.averages import joint_law, law_by_size, learn_law, yes_no
from sv_pgs import effect_law
from sv_pgs.compiled import compiled


@compiled(error_model="numpy")
def _by_people(codes, values, design, variance, log_weight, reach, pairs, sweeps, seed):
    """Random walks of the log odds per code and of the covariates' slopes, and of what one of two linked records takes from the other, all people's answers looked at in every step: the effects' means in
    two halves."""
    np.random.seed(seed)
    count, people = codes.shape
    effect, slope, height, found, burn = np.zeros(count), np.zeros(design.shape[0]), np.zeros(people), np.zeros((2, count)), sweeps // 5
    height += np.log(values.mean() / (1.0 - values.mean()))
    for turn in range(sweeps):
        for place in range(count + design.shape[0] + pairs.shape[0]):
            linked = place >= count + design.shape[0]
            at = pairs[place - count - design.shape[0], 0] if linked else place
            other = pairs[place - count - design.shape[0], 1] if linked else -1
            inside = at < count
            column = codes[at] - codes[other] if linked else (codes[at] if inside else design[at - count])
            step = reach[at] * np.random.standard_normal() * (0.3 if np.random.random() < 0.3 else 2.0)
            change = 0.0
            for i in range(people):
                if column[i] != 0.0:
                    new = height[i] + step * column[i]
                    change += values[i] * step * column[i] - np.log1p(np.exp(new)) + np.log1p(np.exp(height[i]))
            if inside:
                for value, way in ((effect[at] + step, 1.0), (effect[at], -1.0)):
                    change += way * np.log(np.exp(log_weight[at] - 0.5 * value * value / variance[at]).sum())
            if linked:
                for value, way in ((effect[other] - step, 1.0), (effect[other], -1.0)):
                    change += way * np.log(np.exp(log_weight[other] - 0.5 * value * value / variance[other]).sum())
            if np.log(np.random.random()) < change:
                height += step * column
                if inside:
                    effect[at] += step
                    if linked:
                        effect[other] -= step
                else:
                    slope[at - count] += step
        if turn >= burn:
            found[2 * (turn - burn) // (sweeps - burn)] += effect
    return found / ((sweeps - burn) / 2)


def _cohort(folder, people):
    """People of two ancestries with 15 and 3 % cases. Four common records and ten rare ones of the first ancestry, among them copies and near copies; one rare record acts, and has a copy."""
    rng, times = np.random.default_rng(3), people // 1200
    first = np.arange(people) < 360 * times
    common = rng.binomial(2, 0.3, (4, people))
    common[1] = np.where(rng.random(people) < 0.85, common[0], common[1])
    rare = np.zeros((10, people), dtype=np.int64)
    for record in range(0, 10, 2):
        carriers = rng.choice(360 * times, (12 + 3 * record) * times, replace=False)
        rare[record, carriers] = 1
        rare[record + 1, carriers if record < 4 else carriers[3 * times :]] = 1
    codes = (np.concatenate([common, rare]) * 127).astype(np.uint8)
    odds = np.where(first, np.log(0.15 / 0.85), np.log(0.03 / 0.97)) + 0.5 * (common[2] - 0.6) + 2.2 * rare[0]
    values = (rng.random(people) < 1.0 / (1.0 + np.exp(-odds))).astype(float)
    np.save(folder / "codes.npy", codes)
    np.savez(folder / "people.npz", covariates=first[:, None].astype(float), training=np.ones(people, dtype=bool))
    np.savez(folder / "traits.npz", ill=values, genetic_ill=np.zeros(people), slope_ill=1.0)
    law_test.shared(folder)
    return codes.astype(float), values, np.stack([np.ones(people), first.astype(float)])


def _one_by_one(products, law, pool):
    return learn_law.means_of(products, [law], 1500, 5, pool)


def _side_by_side(products, law, pool):
    """``law_by_size``'s way: four chains of one draw, whose likelihood is read again twice about all their means."""
    count, stretches, of_draw = len(products.gram), len(products.stretches), [products]
    laws, reads, effects, explained = law_by_size.Laws(4, products), law_by_size.Reads([0] * 4, 1, count), np.zeros((4, count)), np.zeros((4, stretches))
    laws.put(range(4), range(stretches), law, slice(0, count))
    for part, rounds in enumerate((50, 100, 400)):
        of_draw = reads.again(of_draw, effects) if part else of_draw
        for turn in range(rounds):
            _slopes, means = law_by_size.swept(of_draw * 4, [of_draw[0].per_deviation()] * 4, laws, effects, explained, 0, 10, 1_000_000 * (1000 * part + turn), pool)
            reads.add(of_draw, means, effects, explained)
    return reads.total[0] / reads.rounds


def compared(folder, people=1200, sweeps=60_000, way=_one_by_one):
    """The effects' means on the log odds per standard error, from the products and from the people, and the latter's two halves."""
    codes, values, design = _cohort(folder, people)
    gram, count = np.load(folder / "gram.npy"), len(codes)
    law = np.full(count, 0.5), np.full(count, -9.0), 0.7, np.full(count, -12.0)
    with ThreadPoolExecutor(4) as pool:
        products = yes_no.YesNo.read(folder, law_test.Trait(folder, "ill"), gram, 1, pool)
        found = way(products, law, pool) / products.noise(np.zeros(1))
    own = np.exp(np.column_stack([law[3], law[1][:, None] + law[2] * effect_law.SPREAD]) + products.per_deviation()[:, None]) / np.square(products.weight * products.noise(np.zeros(1)))[:, None]
    log_weight = np.log(np.concatenate([[0.5], 0.5 * effect_law.SHARES])) - 0.5 * np.log(own)
    error = 1.0 / (products.weight * np.sqrt(np.diag(gram).astype(float) * products.noise(np.zeros(1))))
    halves = _by_people(codes, values, design, own, log_weight, np.concatenate([error, np.array([0.12, 0.25]) * np.sqrt(1200 / people)]), np.argwhere(np.triu(np.corrcoef(codes) > 0.6, 1)), sweeps, 7)
    return found / error, halves.mean(axis=0) / error, halves / error


@pytest.mark.parametrize("way", [_one_by_one, _side_by_side])
def test_the_means_are_those_of_a_chain_over_the_people(tmp_path, way):
    found, exact, halves = compared(tmp_path, way=way)
    assert np.abs(halves[0] - halves[1]).max() < 0.1
    np.testing.assert_allclose(found, exact, atol=0.12)


def test_where_the_people_decide_the_means_are_right_even_if_the_chain_s_own_likelihood_is_wrong(tmp_path):
    """With every record's own term 1.6 times too large the chain alone finds much too small effects."""
    shares = []

    def judged(products, law, pool):
        wrong = replace(products, bend=(1.6 * products.bend).astype(np.float32))
        alone.append(learn_law.means_of(wrong, [law], 1500, 5, pool))

        def one(seed):
            effect, total, rng = np.zeros(len(products.gram)), np.zeros(len(products.gram)), np.random.default_rng(seed)
            judge, taken = yes_no.Judge(wrong.asked()), np.zeros(2)
            for turn in range(3300):
                taken += joint_law.judged(wrong, wrong.priors(law), effect, judge, rng, 10_000_000 * seed + 100 * turn)
                total += wrong.per_code(effect) * (turn >= 300)
            assert len(judge.missed) == taken[1]
            shares.append(taken[0] / taken[1])
            return total / 3000

        right.append(np.mean(list(pool.map(one, range(1, 5))), axis=0))
        return right[0]

    alone, right = [], []
    found, exact, halves = compared(tmp_path, way=judged)
    assert np.abs(halves[0] - halves[1]).max() < 0.1
    np.testing.assert_allclose(found, exact, atol=0.15)
    strongest = np.abs(exact).argmax()
    assert abs(alone[0][strongest]) < 0.85 * abs(right[0][strongest])
    assert 0.05 < min(shares) and max(shares) < 0.95, shares


def test_all_effects_together_change_the_likelihood_as_the_people_say(tmp_path):
    codes, values, design = _cohort(tmp_path, 1200)
    gram, rng = np.load(tmp_path / "gram.npy"), np.random.default_rng(5)
    # Effects this far apart scatter people's log odds, and the products are averages over that, as in the chains that go by this rise.
    spread = (0.3 / 127.0) ** 2 * codes.var(axis=1).sum()
    with ThreadPoolExecutor(2) as pool:
        products = yes_no.YesNo.read(tmp_path, law_test.Trait(tmp_path, "ill"), gram, 1, pool, np.zeros(len(codes)), spread)
    noise = products.noise(np.zeros(1))

    def rise(before, after):
        ends = [products.of_code(odds * noise) for odds in (before, after)]
        return products.rise(noise, *ends, *(gram @ end.astype(np.float32) for end in ends))

    def of_people(odds):
        chance = yes_no.chances(values, design[1:].T, odds @ codes)[0][:, 1]
        return float(np.log(np.where(values > 0.0, chance, 1.0 - chance)).sum())

    for _pair in range(20):
        before, after = rng.normal(0.0, 0.3, (2, len(codes))) / 127.0
        found, right = rise(before, after), of_people(after) - of_people(before)
        assert abs(found - right) < 0.15 + 0.1 * abs(right), (found, right)
        np.testing.assert_allclose(rise(after, before), -found, atol=1e-5 * (1.0 + abs(found)))


def test_a_records_own_term_is_the_sum_over_its_people():
    rng, people = np.random.default_rng(4), 4000
    codes = np.stack([np.where(rng.random(people) < share, rng.integers(90, 255, people), rng.integers(0, 3, people)) for share in (0.003, 0.05, 0.6)]).astype(np.uint8)
    chance = 1.0 / (1.0 + np.exp(3.0 - 0.5 * rng.standard_normal(people)))
    weight = chance * (1.0 - chance)
    apart = codes - (codes @ weight / weight.sum())[:, None]
    information = np.square(apart) @ weight
    told = chance[:, None] ** np.arange(6)
    sums = yes_no.counted(codes, told)
    np.testing.assert_allclose(sums, [[told[own == code].sum(axis=0) for code in range(256)] for own in codes], atol=1e-9)
    bend = yes_no.bends(sums, information)
    for record in range(3):
        for far in (-6.03, -1.0, 0.31, 2.52, 7.77):
            reach = far / yes_no.units(information)[record] * apart[record]
            exact = minimize_scalar(lambda constant: float((np.log1p(chance * np.expm1(constant + reach)) - chance * (constant + reach)).sum()), bracket=(-0.1, 0.1)).fun
            assert abs(yes_no.lost(bend[record], far) - exact) < 0.01 * max(exact, 0.1)


def test_an_own_term_stays_right_where_a_few_carriers_are_likely_cases_already():
    """20 and 141 carriers, one in seven of them at a chance around .9 from effects of other records and the rest below 1 %, or all scattered by 1.5 log odds, and some or all of these out of reach of any
    effect, at chances whose powers are 0 in double precision: K from its table and from the people."""
    rng, people = np.random.default_rng(6), 20_000
    for carriers, few, out in ((20, True, 0), (141, True, 0), (141, False, 0), (141, False, 40), (141, False, 141)):
        reach = -4.8 + 0.4 * rng.standard_normal(people)
        reach[:carriers] = np.where(np.arange(carriers) < carriers / 7, 2.2, -5.0) + 0.5 * rng.standard_normal(carriers) if few else -4.8 + 1.5 * rng.standard_normal(carriers)
        reach[:out] = -150.0 - 100.0 * rng.random(out)
        chance, codes = expit(reach), np.zeros((1, people), dtype=np.uint8)
        codes[0, :carriers] = 127
        weight = chance * (1.0 - chance)
        information = np.square(codes - (codes @ weight / weight.sum())[:, None]) @ weight
        bend = yes_no.bends(yes_no.counted(codes, chance[:, None] ** np.arange(6)), information)[0]
        for odds in (-8.0, -3.0, -1.0, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0):
            shift = odds / 127.0 * codes[0]
            exact = minimize_scalar(lambda constant: float((np.logaddexp(np.log1p(-chance), np.log(chance) + constant + shift) - chance * (constant + shift)).sum()), bracket=(-0.1, 0.1)).fun
            assert abs(yes_no.lost(bend, odds / 127.0 * yes_no.units(information)[0]) - exact) < 0.05 + (0.02 if exact < 30.0 else 0.15) * exact


def test_a_likelihood_that_says_nothing_never_asks_for_a_wider_law():
    """One flat on both sides, and that of 20 carriers without a case, which is flat to one side: the slope in the law's log variance is 0 for the first and never above 0 for the second."""
    information, bend = _own_table(0.01, 100_000.0, np.array([20.0, 20.0]))
    bend[0], scale = 0.0, yes_no.units(information)
    scores = np.array([0.0, -127.0 * 0.2])
    most = yes_no.flat_from(bend, scores / scale) + yes_no.PAST / 127.0 * scale
    for log_variance in (0.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0):
        prior = yes_no.laid(information, scale, 20.0, (np.exp(log_variance) / np.square(scale))[:, None], np.ones((2, 1)), np.zeros(1))
        slopes, _field, means, _risen = yes_no.sampled(np.diag(information).astype(np.float32), scores, scores, 1.0, np.zeros((0, 2), dtype=np.int64), bend, most, *prior, np.zeros(2), 2, 0, 5)
        flat, one_sided = slopes[:, 3].mean(axis=0)
        assert abs(flat) < 1e-4
        assert one_sided < 1e-4
        assert np.isfinite(means).all()


def _read(folder, codes, values, covariates, pool):
    np.save(folder / "codes.npy", (codes * 127).astype(np.uint8))
    np.savez(folder / "people.npz", covariates=covariates, training=np.ones(values.size, dtype=bool))
    np.savez(folder / "traits.npz", ill=values, genetic_ill=np.zeros(values.size), slope_ill=1.0)
    law_test.shared(folder)
    return yes_no.YesNo.read(folder, law_test.Trait(folder, "ill"), np.load(folder / "gram.npy"), 1, pool)


def test_a_likelihood_is_flat_beside_covariates_where_all_carriers_are_cases_or_none_is(tmp_path):
    """Three records of one ancestry: 5 carriers who are all cases, 20 without a case, and a common one. Against the people's likelihood with the covariates fitted anew."""
    rng, people = np.random.default_rng(8), 3000
    covariates = np.column_stack([np.arange(people) < 300, rng.random(people)]).astype(float)
    values, codes = (rng.random(people) < 0.012 + 0.02 * covariates[:, 0]).astype(float), np.zeros((3, people))
    codes[0, :5], codes[1, 5:25], codes[2] = 1.0, 1.0, rng.random(people) < 0.3
    values[:5], values[5:25] = 1.0, 0.0
    with ThreadPoolExecutor(1) as pool:
        products = _read(tmp_path, codes, values, covariates, pool)
    information = products.noise(np.zeros(1)) * np.square(products.weight) * np.diag(products.gram)
    scale = yes_no.units(information) / 127.0

    def gained(score):
        chance = yes_no.chances(values, covariates, score)[0][:, 1]
        return float(np.log(np.where(values > 0.0, chance, 1.0 - chance)).sum())

    for record, odds in ((0, (-2.0, 1.0, 5.0, 20.0, 900.0)), (1, (-900.0, -20.0, -5.0, -1.0, 1.0)), (2, (-1.0, -0.3, 0.3, 1.0))):
        for effect in odds:
            own = effect / 127.0 * products.own[record] * products.weight[record] - yes_no.lost(products.bend[record], effect * scale[record])
            assert abs(own - gained(effect * codes[record]) + gained(np.zeros(people))) < 0.5
    counted = products.most / scale
    assert 6.0 < counted[0] < 11.0
    assert 3.0 <= counted[1] < 5.0
    assert counted[2] * scale[2] > 1000.0


def small(folder, seed, share, variance, people=90, count=200):
    """New people's scores from ``people`` with ``share`` cases and ``count`` records that all act, with a ``variance`` of the log odds between people: from the products and from a chain over the people."""
    rng = np.random.default_rng([9, seed])
    codes = rng.binomial(2, rng.uniform(0.1, 0.5, (count, 1)), (count, people + 400)).astype(float)
    odds = rng.standard_normal(count) @ ((codes - codes.mean(axis=1, keepdims=True)) / codes.std(axis=1, keepdims=True)) * np.sqrt(variance / count)
    risk, own = odds + rng.logistic(size=odds.size), codes[:, :people]
    values = (risk > np.quantile(risk, 1.0 - share))[:people].astype(float)
    folder.mkdir()
    with ThreadPoolExecutor(1) as pool:
        products = _read(folder, own, values, np.zeros((people, 0)), pool)
        noise = products.noise(np.zeros(1))
        middle = np.full(count, np.log(variance / count * noise**2))
        found = learn_law.means_of(products, [(np.full(count, 1.0 - 1e-12), middle, 1e-3, middle - 16.0)], 1500, 5, pool) / noise
    each, error = variance / count / (own * 127.0).var(axis=1), 1.0 / np.sqrt(noise * people * (own * 127.0).var(axis=1))
    exact = _by_people((own - own.mean(axis=1, keepdims=True)) * 127.0, values, np.ones((1, people)), each[:, None], np.zeros((count, 1)), np.append(np.minimum(error, np.sqrt(each)), 0.3), np.zeros((0, 2), dtype=np.int64), 30_000, seed)
    return found @ codes[:, people:], exact.mean(axis=0) @ codes[:, people:], exact @ codes[:, people:]


def test_a_common_traits_scores_are_as_large_as_a_chain_over_the_people_makes_them(tmp_path):
    """One person in five a case and a variance of 3 of the log odds: about the chains' mean alone the scores come out a tenth too small."""
    found, exact, _halves = (np.concatenate([part - part.mean() for part in parts]) for parts in zip(*[(ours, theirs, halves[0]) for ours, theirs, halves in (small(tmp_path / str(seed), seed, 0.2, 3.0) for seed in range(3))]))
    assert np.corrcoef(found, exact)[0, 1] > 0.99
    assert abs(found @ exact / (found @ found) - 1.0) < 0.03


def test_few_cases_and_many_rare_records_stay_numbers_under_a_wide_law(tmp_path):
    """40 cases, 200 records with 1 to 5 carriers, half of them copies of others, and 20 common ones, under the law that the start "wide" begins with."""
    rng, people = np.random.default_rng(9), 2000
    covariates, values = np.column_stack([np.arange(people) < 100, rng.standard_normal(people)]).astype(float), np.zeros(people)
    values[rng.choice(people, 40, replace=False)] = 1.0
    codes = np.zeros((220, people))
    for record in range(0, 200, 2):
        codes[record, rng.choice(np.flatnonzero(values) if record < 20 else people, 1 + record % 5, replace=False)] = 1.0
        codes[record + 1] = codes[record]
    codes[200:] = rng.random((20, people)) < 0.2
    mean = 1e-4
    law = np.full(220, 0.95), np.full(220, np.log(mean / 0.95) - 0.5 * 4.2**2), 4.2, np.full(220, np.log(0.05 * mean))
    with ThreadPoolExecutor(1) as pool:
        products = _read(tmp_path, codes, values, covariates, pool)
        odds = learn_law.means_of(products, [law], 60, 3, pool) / products.noise(np.zeros(1)) * 127.0
    assert np.isfinite(odds).all()
    assert np.abs(odds).max() < 20.0


def test_a_law_that_has_run_away_ends_with_its_reason():
    variance, weight = np.array([[1e-3, 1.0], [1e-3, np.inf], [np.nan, 1.0]]), np.full((3, 2), 0.5)
    with pytest.raises(ValueError, match="2 of 3 records an effect of no finite variance"):
        yes_no.laid(np.full(3, 1000.0), np.full(3, 200.0), 20.0, variance, weight, np.zeros(2))


def test_a_distance_that_is_not_a_number_is_looked_up_nowhere():
    """Its place would lie past the end of the table, where a program can die without a word."""
    assert np.isnan(yes_no.lost.py_func(np.zeros(2 * yes_no.HALF + 1, np.float32), np.nan))


def test_what_is_not_a_number_ends_the_fit_and_names_its_round_and_record(tmp_path):
    rng, people = np.random.default_rng(10), 2000
    codes, values = (rng.random((20, people)) < 0.2).astype(float), (rng.random(people) < 0.2).astype(float)
    law = np.full(20, 0.1), np.full(20, np.log(1e-3)), 1.0, np.full(20, np.log(1e-5))
    with ThreadPoolExecutor(1) as pool:
        products = _read(tmp_path, codes, values, rng.standard_normal((people, 1)), pool)
        broken = products.bend.copy()
        broken[7] = np.nan
        products = replace(products, bend=broken)
        for where, fit in (
            ("round 1 of 4", lambda: learn_law.learn(products, np.zeros((20, 1)), np.zeros(20), "few", 4, 8, pool, 3)),
            ("round 1 of 1 before the first law", lambda: learn_law.means_of(products, [law], 10, 3, pool)),
            ("law 1 of 1, round 1 of 5", lambda: learn_law.means_of(products, [law], 5, 3, pool)),
        ):
            with pytest.raises(ValueError, match=r"in 1 records, the first of them \[7\]") as raised:
                fit()
            assert raised.value.__notes__ == [where]


def test_linked_records_have_an_effect_equally_often_however_small_it_is_where_they_do_not_act():
    """Two linked records with the same product and chance to act. Their small variances differ by e^6, both far below what the points are apart, so nothing tells the records from each other."""
    count, products, small = 8, np.zeros(8), np.full(8, -30.0)
    gram = 1000.0 * np.eye(count, dtype=np.float32)
    gram[0, 1] = gram[1, 0] = 950.0
    products[:2], small[1] = 3.0 * np.sqrt(1000.0), -24.0
    prior = yes_no.laid(np.full(count, 1000.0), np.full(count, np.sqrt(1000.0)), 20.0, *yes_no.parts_of(np.full(count, 0.1), np.full(count, np.log(0.009)), 0.5, small))
    bend = np.ones((count, 2 * yes_no.HALF + 1), dtype=np.float32)
    slopes, _field, _means, _risen = yes_no.sampled(gram, products, products, 1.0, np.array([[0, 1]]), bend, np.full(count, np.inf), *prior, np.zeros(count), 41_000, 1_000, 5)
    acting = 0.1 + slopes[:, 0, :2].mean(axis=0)
    assert acting.min() > 0.2
    assert abs(acting[0] - acting[1]) < 0.05


def _own_term(share, people, carriers, odds):
    """K of a record with one allele in each of its carriers, for effects ``odds`` on the log odds, straight from the people; the constant by halving."""
    others, low, high = people - carriers, -np.abs(odds) - 1.0, np.abs(odds) + 1.0
    base = np.log(share) - np.log1p(-share)
    for _halving in range(100):
        constant = 0.5 * (low + high)
        above = others * (expit(base + constant) - share) + carriers * (expit(base + constant + odds) - share) > 0.0
        low, high = np.where(above, low, constant), np.where(above, constant, high)
    constant = 0.5 * (low + high)
    return sum(count * (np.logaddexp(np.log1p(-share), np.log(share) + reach) - share * reach) for count, reach in ((others, constant), (carriers, constant + odds)))


def _own_table(share, people, carriers):
    """K's curvature at zero per code, and its table."""
    counts, values = np.zeros((carriers.size, 256, 6)), (share * np.ones(carriers.size))[:, None] ** np.arange(6)
    counts[:, 0], counts[:, 127] = (people - carriers)[:, None] * values, carriers[:, None] * values
    information = share * (1.0 - share) * 127.0**2 * carriers * (1.0 - carriers / people)
    return information, yes_no.bends(counts, information)


def test_strong_and_very_rare_records_keep_their_likelihood_under_a_wide_law():
    """A common record 45 standard errors from zero, one that keeps its carriers from the disease, and rare ones, down to 5 carriers where one case in 2,000 is expected. Another common one, at 60, has
    a law of three quarters of a standard error, which gives its likelihood's best place no weight that a number could hold."""
    share, carriers, cases, wide = (np.array(values) for values in ((0.5, 0.01, 0.0005, 0.0005, 0.001, 0.05, 0.5), (40_000.0, 40_000.0, 5.0, 5.0, 100.0, 20.0, 40_000.0), (23_486.0, 100.0, 2.0, 2.0, 3.0, 0.0, 24_650.0), (0.26, 1.3, 1.0, 3.0, 1.0, 20.0, 0.01)))
    information, bend = _own_table(share, 100_000.0, carriers)
    count, scores, scale = carriers.size, 127.0 * (cases - share * carriers), yes_no.units(information)
    prior = yes_no.laid(information, scale, 60.0, np.square(wide / 127.0)[:, None], np.ones((count, 1)), np.zeros(1))
    _slopes, _field, means, _risen = yes_no.sampled(np.diag(information).astype(np.float32), scores, scores, 1.0, np.zeros((0, 2), dtype=np.int64), bend, np.full(count, np.inf), *prior, np.zeros(count), 20, 0, 5)
    for record in range(count):
        odds = np.linspace(-35.0, 35.0, 100_001) * wide[record]
        height = odds * scores[record] / 127.0 - _own_term(share[record], 100_000.0, carriers[record], odds) - 0.5 * np.square(odds / wide[record])
        weight = np.exp(height - height.max())
        mean = weight @ odds / weight.sum()
        spread = np.sqrt(weight @ np.square(odds - mean) / weight.sum())
        assert abs(127.0 * means[record] - mean) < 0.05 * spread


def test_means_and_slopes_are_right_for_small_effects_and_for_a_law_much_wider_than_a_flat_likelihood():
    """Unlinked records, so each one's conditional mean is its posterior mean, against fine sums over every part of the law: thousands of times narrower than a standard error up to many times wider."""
    share, carriers, cases = 0.01, np.array([20.0, 100.0, 200.0, 5000.0, 40_000.0]), np.array([1.0, 6.0, 0.0, 70.0, 520.0])
    count, noise, (information, bend) = len(carriers), share * (1.0 - share), _own_table(share, 100_000.0, carriers)
    omega, scores = information / noise**2, 127.0 * (cases - share * carriers) / noise
    gram, root = np.diag(information / noise).astype(np.float32), np.sqrt(omega)
    width, chance = 1.5, np.full(count, 0.3)
    for place, little in ((-13.0, 1e-9), (-5.0, 1e-5), (1.0, 1e-3)):
        middle, small = place - np.log(omega), np.log(little) - np.log(omega)
        prior = yes_no.laid(omega, yes_no.units(information) / noise, 20.0, *yes_no.parts_of(chance, middle, width, small))
        slopes, _field, means, _risen = yes_no.sampled(gram, scores, scores, noise, np.zeros((0, 2), dtype=np.int64), bend, np.full(count, np.inf), *prior, np.zeros(count), 20, 0, 5)
        even = np.arange(-9.0, 9.0001, 0.01)
        for record in range(count):
            shares, total, centre, turned = np.concatenate([[0.7], 0.3 * effect_law.SHARES]), 0.0, 0.0, np.zeros(2)
            for part, variance in enumerate(np.concatenate([[little], np.exp(place + width * effect_law.SPREAD)])):
                far_out = even * np.sqrt(variance)
                here = shares[part] * np.exp(-0.5 * even**2) * np.exp(far_out * scores[record] / root[record] - _own_term(share, 100_000.0, carriers[record], 127.0 * far_out / np.sqrt(information[record])))
                total, centre = total + here.sum(), centre + here @ far_out
                turned[int(part > 0)] += here @ (0.5 * (even**2 - 1.0))
            assert abs(means[record] * root[record] - centre / total) < 0.01 * max(abs(centre / total), 0.1 * np.exp(0.5 * place), 1e-4)
            np.testing.assert_allclose(slopes[:, [3, 1], record].mean(axis=0), turned / total, atol=0.01)


def test_a_given_law_of_many_parts_is_sampled_like_the_same_one_in_four_numbers(tmp_path):
    codes, _values, _design = _cohort(tmp_path, 1200)
    gram, trait, count = np.load(tmp_path / "gram.npy"), law_test.Trait(tmp_path, "ill"), len(codes)
    law = np.full(count, 0.5), np.full(count, -9.0), 0.7, np.full(count, -12.0)
    variance, weight, _along = yes_no.parts_of(*law)
    law_test.write_law(tmp_path / "given.npz", weight[:1], np.zeros(count, dtype=np.int64), variance[0], 127.0**2 * 1200 / np.diag(gram).astype(float), "trait")
    with ThreadPoolExecutor(1) as pool:
        products = yes_no.YesNo.read(tmp_path, trait, gram, 1, pool)
        own, given = (learn_law.means_of(products, [one], 40, 5, pool) for one in (law, learn_law.true_law(tmp_path / "given.npz", trait, products)))
    np.testing.assert_allclose(given, own, rtol=1e-3, atol=1e-3 * np.abs(own).max())
