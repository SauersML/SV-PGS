"""The chain of a yes/no trait in the learner from samples, against sums over the people and against another chain."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

from benchmarks import law_test
from benchmarks.averages import law_by_size, learn_law, yes_no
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
    """``law_by_size``'s way: four chains of one draw, each on its own."""
    count, chains, total = len(products.gram), [replace(products, chains=1)] * 4, np.zeros(len(products.gram))
    laws, (effects, odds) = law_by_size.Laws(4, products), law_by_size.started(chains)
    laws.put(range(4), range(len(products.stretches)), law, slice(0, count))
    for turn in range(500):
        _slopes, means = law_by_size.swept(chains, laws, effects, odds, 0, 10, 1_000_000 * turn, pool)
        total += means.mean(axis=0) / 450 if turn >= 50 else 0.0
    return total


def compared(folder, people=1200, sweeps=60_000, way=_one_by_one):
    """The effects' means on the log odds per standard error, from the products and from the people, and the latter's two halves."""
    codes, values, design = _cohort(folder, people)
    gram, count = np.load(folder / "gram.npy"), len(codes)
    law = learn_law.Law(np.full(count, 0.5), np.zeros(count), np.array([0.0, -9.0, np.log(0.7), -12.0, -1.0, 1.5]))
    with ThreadPoolExecutor(1) as pool:
        products = yes_no.YesNo.read(folder, law_test.Trait(folder, "ill"), gram)
        noise = products.noise(np.zeros(1))
        found = way(products, law, pool) / noise
    own = np.exp(law.nodes().log_variance + products.per_deviation()[:, None]) / noise**2
    log_weight = np.log(0.5) + law.nodes().log_weight - 0.5 * np.log(own)
    error = 1.0 / np.sqrt(np.diag(gram).astype(float) * noise)
    halves = _by_people(codes, values, design, own, log_weight, np.concatenate([error, np.array([0.12, 0.25]) * np.sqrt(1200 / people)]), np.argwhere(np.triu(np.corrcoef(codes) > 0.6, 1)), sweeps, 7)
    return found / error, halves.mean(axis=0) / error, halves / error


@pytest.mark.parametrize("way", [_one_by_one, _side_by_side])
def test_the_means_are_those_of_a_chain_over_the_people(tmp_path, way):
    found, exact, halves = compared(tmp_path, way=way)
    assert np.abs(halves[0] - halves[1]).max() < 0.1
    np.testing.assert_allclose(found, exact, atol=0.12)


def _read(folder, codes, values, covariates):
    np.save(folder / "codes.npy", (codes * 127).astype(np.uint8))
    np.savez(folder / "people.npz", covariates=covariates, training=np.ones(values.size, dtype=bool))
    np.savez(folder / "traits.npz", ill=values, genetic_ill=np.zeros(values.size), slope_ill=1.0)
    law_test.shared(folder)
    return yes_no.YesNo.read(folder, law_test.Trait(folder, "ill"), np.load(folder / "gram.npy"))


def small(folder, seed, share, variance, people=90, count=200):
    """New people's scores from ``people`` with ``share`` cases and ``count`` records that all act, with a ``variance`` of the log odds between people: from the products and from a chain over the people."""
    rng = np.random.default_rng([9, seed])
    codes = rng.binomial(2, rng.uniform(0.1, 0.5, (count, 1)), (count, people + 400)).astype(float)
    odds = rng.standard_normal(count) @ ((codes - codes.mean(axis=1, keepdims=True)) / codes.std(axis=1, keepdims=True)) * np.sqrt(variance / count)
    risk, own = odds + rng.logistic(size=odds.size), codes[:, :people]
    values = (risk > np.quantile(risk, 1.0 - share))[:people].astype(float)
    folder.mkdir()
    with ThreadPoolExecutor(1) as pool:
        products = _read(folder, own, values, np.zeros((people, 0)))
        noise = products.noise(np.zeros(1))
        middle = np.full(count, np.log(variance / count * noise**2))
        found = learn_law.means_of(products, [learn_law.Law(np.full(count, 1.0 - 1e-12), middle, learn_law.one_class(1e-3, -16.0))], 1500, 5, pool) / noise
    each, error = variance / count / (own * 127.0).var(axis=1), 1.0 / np.sqrt(noise * people * (own * 127.0).var(axis=1))
    exact = _by_people((own - own.mean(axis=1, keepdims=True)) * 127.0, values, np.ones((1, people)), each[:, None], np.zeros((count, 1)), np.append(np.minimum(error, np.sqrt(each)), 0.3), np.zeros((0, 2), dtype=np.int64), 30_000, seed)
    return found @ codes[:, people:], exact.mean(axis=0) @ codes[:, people:], exact @ codes[:, people:]


def test_a_common_traits_scores_are_as_large_as_a_chain_over_the_people_makes_them(tmp_path):
    """One person in five a case and a variance of 3 of the log odds."""
    found, exact, _halves = (np.concatenate([part - part.mean() for part in parts]) for parts in zip(*[(ours, theirs, halves[0]) for ours, theirs, halves in (small(tmp_path / str(seed), seed, 0.2, 3.0) for seed in range(3))]))
    assert np.corrcoef(found, exact)[0, 1] > 0.99
    assert abs(found @ exact / (found @ found) - 1.0) < 0.03


def test_few_cases_and_many_rare_records_stay_numbers_under_a_wide_law(tmp_path):
    """40 cases, 200 records with 1 to 5 carriers, half of them copies of others, and 20 common ones, under the law that the start "wide" begins with, of one class as yes/no traits have it."""
    rng, people = np.random.default_rng(9), 2000
    covariates, values = np.column_stack([np.arange(people) < 100, rng.standard_normal(people)]).astype(float), np.zeros(people)
    values[rng.choice(people, 40, replace=False)] = 1.0
    codes = np.zeros((220, people))
    for record in range(0, 200, 2):
        codes[record, rng.choice(np.flatnonzero(values) if record < 20 else people, 1 + record % 5, replace=False)] = 1.0
        codes[record + 1] = codes[record]
    codes[200:] = rng.random((20, people)) < 0.2
    mean = 1e-4
    law = learn_law.Law(np.full(220, 0.95), np.zeros(220), effect_law.start("wide", mean, 0, effect_law.trait_numbers(True)))
    with ThreadPoolExecutor(1) as pool:
        products = _read(tmp_path, codes, values, covariates)
        odds = learn_law.means_of(products, [law], 60, 3, pool) / products.noise(np.zeros(1)) * 127.0
    assert np.isfinite(odds).all()
    assert np.abs(odds).max() < 20.0


def test_what_is_not_a_number_ends_the_fit_and_names_its_round_and_record(tmp_path):
    rng, people = np.random.default_rng(10), 2000
    codes, values = (rng.random((20, people)) < 0.2).astype(float), (rng.random(people) < 0.2).astype(float)
    law = learn_law.Law(np.full(20, 0.1), np.full(20, np.log(1e-3)), learn_law.one_class(1.0, np.log(1e-2)))
    with ThreadPoolExecutor(1) as pool:
        products = _read(tmp_path, codes, values, rng.standard_normal((people, 1)))
        broken = products.middle.copy()
        broken[7] = np.nan
        products = replace(products, middle=broken)
        for where, fit in (
            ("round 1 of 4", lambda: learn_law.learn(products, np.zeros((20, 1)), np.zeros(20), "few", 4, 8, pool, 3)),
            ("law 1 of 1, round 1 of 5", lambda: learn_law.means_of(products, [law], 5, 3, pool)),
        ):
            with pytest.raises(ValueError, match=r"in 1 records, the first of them \[7\]") as raised:
                fit()
            assert raised.value.__notes__ == [where]


def test_a_given_law_of_many_parts_is_sampled_like_the_same_one_in_a_few_numbers(tmp_path):
    codes, _values, _design = _cohort(tmp_path, 1200)
    gram, trait, count = np.load(tmp_path / "gram.npy"), law_test.Trait(tmp_path, "ill"), len(codes)
    law = learn_law.Law(np.full(count, 0.5), np.zeros(count), np.array([0.0, -9.0, np.log(0.7), -12.0, -1.0, 1.5]))
    variance, weight, _rates, _stretches = yes_no.parts_of(law)
    law_test.write_law(tmp_path / "given.npz", weight[:1], np.zeros(count, dtype=np.int64), variance[0], 127.0**2 * 1200 / np.diag(gram).astype(float), "trait")
    with ThreadPoolExecutor(1) as pool:
        products = yes_no.YesNo.read(tmp_path, trait, gram)
        own, given = (learn_law.means_of(products, [one], 40, 5, pool) for one in (law, learn_law.true_law(tmp_path / "given.npz", trait, products)))
    np.testing.assert_allclose(given, own, rtol=1e-3, atol=1e-3 * np.abs(own).max())


def test_a_law_that_has_run_away_ends_with_its_reason(tmp_path):
    codes, _values, _design = _cohort(tmp_path, 1200)
    products, law = yes_no.YesNo.read(tmp_path, law_test.Trait(tmp_path, "ill"), np.load(tmp_path / "gram.npy")), np.full(len(codes), -9.0)
    law[:2] = 1000.0, np.nan
    with pytest.raises(ValueError, match="2 of 14 records an effect of no finite variance"):
        products.priors(learn_law.Law(np.full(len(codes), 0.5), law, learn_law.one_class(0.7, -3.0)))


def _one_record(people, carriers, cases_among_them, cases, law, sweeps, copies=1):
    """The means over many sweeps of the effect of a record with one allele in each carrier, on the log odds, and of its slopes in the law's own numbers; and the same as sums over the effect and the
    constant. ``law`` is one of the log odds: chance, log variance, width, log small variance, log odds of the second class and log ratio of its variance."""
    (chance, middle, width, *others), values, codes = law, np.zeros(people), np.zeros((copies, people), dtype=np.uint8)
    codes[:, :carriers], values[:cases_among_them], values[carriers : carriers + cases - cases_among_them] = 127, 1.0, 1.0
    apart = codes[0] - codes[0].mean()
    products = yes_no.YesNo.of(codes, np.zeros((people, 0)), values, np.full((copies, copies), apart @ apart, dtype=np.float32))
    noise = products.noise(np.zeros(1))
    to_unit = 2.0 * np.log(noise / 127.0) - products.per_deviation()[0]
    given = learn_law.Law(np.full(copies, chance), np.full(copies, to_unit), np.array([0.0, middle, np.log(width), *others]))
    with ThreadPoolExecutor(4) as pool:
        (slopes,), means = products.swept(products.priors(given), *products.start(), sweeps // 80, sweeps, 5, pool)
    constant = np.log(cases / (people - cases)) + np.linspace(-9.0, 9.0, 181) / np.sqrt(cases * (1.0 - cases / people))
    even, total, mean, turned = np.arange(-9.0, 9.0001, 0.02), 0.0, 0.0, np.zeros(len(effect_law.TRAIT))

    def height(effect):
        own = constant + effect[:, None]
        return (cases * constant - (people - carriers) * np.logaddexp(0.0, constant) + cases_among_them * effect[:, None] - carriers * np.logaddexp(0.0, own))

    top = height(np.linspace(-5.0, 10.0, 301)).max()
    acts, log_weight, log_variances, rates, stretches = effect_law.by_node(given.own)
    for share, log_variance, rate, stretch in zip(np.exp(log_weight) * np.where(acts, chance, 1.0 - chance), log_variances, rates.T, stretches.T, strict=True):
        effect = even * np.exp(0.5 * log_variance)
        here = share * np.exp(-0.5 * even**2) * np.exp(height(effect) - top).sum(axis=1)
        total, mean, slope = total + here.sum(), mean + here @ effect, 0.5 * here @ (even**2 - 1.0)
        turned += rate * here.sum() + stretch * slope
    return np.append(means * 127.0 / noise, slopes.mean(axis=0)[:, 0] + chance * np.eye(turned.size)[0]), np.append(mean, turned) / total


@pytest.mark.parametrize(("people", "carriers", "among_them", "cases", "law"), [
    (2000, 100, 7, 20, (0.003, 1.4, 0.3, -12.0, 0.0, 0.0)),  # as likely none as a strong one
    (2000, 10, 2, 20, (0.01, 0.5, 1.0, -8.0, -1.0, 1.5)),
    (2000, 60, 0, 40, (0.3, 0.5, 1.0, -8.0, 0.0, 0.0)),  # flat to one side
    (3000, 1200, 276, 600, (0.02, -4.0, 0.7, -9.0, -1.0, 2.5)),
])
def test_the_effect_of_one_record_and_its_slopes_are_the_sums_over_effect_and_constant(people, carriers, among_them, cases, law):
    found, exact = _one_record(people, carriers, among_them, cases, law, 40_000)
    assert 0.02 < exact[1] < 0.98
    np.testing.assert_allclose(found, exact, atol=0.03)


def test_copies_have_an_effect_equally_often_however_small_it_is_where_they_do_not_act():
    """Two records alike in all people, whose small variances differ by e^6. Both are far below a standard error, so nothing tells the records from each other."""
    people, values, codes = 2000, np.zeros(2000), np.zeros((2, 2000), dtype=np.uint8)
    codes[:, :200], values[:45], values[200:460] = 127, 1.0, 1.0
    products = yes_no.YesNo.of(codes, np.zeros((people, 0)), values, np.full((2, 2), np.square(codes[0] - codes[0].mean()).sum(), dtype=np.float32))
    to_unit = 2.0 * np.log(products.noise(np.zeros(1)) / 127.0) - products.per_deviation()[0]
    law = learn_law.Law(np.full(2, 0.05), np.full(2, to_unit), np.stack([learn_law.one_class(0.5, small) for small in (-16.0, -10.0)]))
    with ThreadPoolExecutor(4) as pool:
        (slopes,), _means = products.swept(products.priors(law), *products.start(), 200, 40_000, 5, pool)
    acting = 0.05 + slopes[:, 0].mean(axis=0)
    assert acting.min() > 0.2
    assert abs(acting[0] - acting[1]) < 0.05
