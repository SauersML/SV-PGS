"""The exact likelihood of a yes/no trait in the learner from samples, against sums and chains over the people themselves."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from benchmarks import law_test
from benchmarks.averages import learn_law, yes_no
from sv_pgs.compiled import compiled


@compiled(error_model="numpy")
def _by_people(codes, values, design, variance, log_weight, reach, sweeps, seed):
    """Random walks of the log odds per code and of the covariates' slopes, all people's answers looked at in every step: the effects' means in two halves."""
    np.random.seed(seed)
    count, people = codes.shape
    effect, slope, height, found, burn = np.zeros(count), np.zeros(design.shape[0]), np.zeros(people), np.zeros((2, count)), sweeps // 5
    height += np.log(values.mean() / (1.0 - values.mean()))
    for turn in range(sweeps):
        for at in range(count + design.shape[0]):
            inside = at < count
            column = codes[at] if inside else design[at - count]
            step = reach[at] * np.random.standard_normal() * (0.3 if np.random.random() < 0.3 else 2.0)
            change = 0.0
            for i in range(people):
                if column[i] != 0.0:
                    new = height[i] + step * column[i]
                    change += values[i] * step * column[i] - np.log1p(np.exp(new)) + np.log1p(np.exp(height[i]))
            if inside:
                for value, way in ((effect[at] + step, 1.0), (effect[at], -1.0)):
                    change += way * np.log(np.exp(log_weight[at] - 0.5 * value * value / variance[at]).sum())
            if np.log(np.random.random()) < change:
                height += step * column
                if inside:
                    effect[at] += step
                else:
                    slope[at - count] += step
        if turn >= burn:
            found[2 * (turn - burn) // (sweeps - burn)] += effect
    return found / ((sweeps - burn) / 2)


def _cohort(folder):
    """1,200 people of two ancestries with 15 and 3 % cases. Four common records and ten rare ones of the first ancestry, among them copies and near copies; one rare record acts, and has a copy."""
    rng, people = np.random.default_rng(3), 1200
    first = np.arange(people) < 360
    common = rng.binomial(2, 0.3, (4, people))
    common[1] = np.where(rng.random(people) < 0.85, common[0], common[1])
    rare = np.zeros((10, people), dtype=np.int64)
    for record in range(0, 10, 2):
        carriers = rng.choice(360, 12 + 3 * record, replace=False)
        rare[record, carriers] = 1
        rare[record + 1, carriers if record < 4 else carriers[3:]] = 1
    codes = (np.concatenate([common, rare]) * 127).astype(np.uint8)
    odds = np.where(first, np.log(0.15 / 0.85), np.log(0.03 / 0.97)) + 0.5 * (common[2] - 0.6) + 2.2 * rare[0]
    values = (rng.random(people) < 1.0 / (1.0 + np.exp(-odds))).astype(float)
    np.save(folder / "codes.npy", codes)
    np.savez(folder / "people.npz", covariates=first[:, None].astype(float), training=np.ones(people, dtype=bool))
    np.savez(folder / "traits.npz", ill=values, genetic_ill=np.zeros(people), slope_ill=1.0)
    law_test.shared(folder)
    return codes.astype(float), values, np.stack([np.ones(people), first.astype(float)])


def compared(folder):
    """The effects' means on the log odds per standard error, from the products and from the people, and the latter's two halves."""
    codes, values, design = _cohort(folder)
    gram, count = np.load(folder / "gram.npy"), len(codes)
    law = np.full(count, 0.5), np.full(count, -9.0), 0.7, np.full(count, -12.0)
    with ThreadPoolExecutor(1) as pool:
        products = yes_no.YesNo.read(folder, law_test.Trait(folder, "ill"), gram, 1, pool)
        found = products.per_code(learn_law.means_of(products, [law], 1500, 5, pool)) / products.noise(np.zeros(1))
    own = np.exp(np.column_stack([law[3], law[1][:, None] + law[2] * learn_law.SPREAD]) + products.per_deviation()[:, None]) / np.square(products.weight * products.noise(np.zeros(1)))[:, None]
    log_weight = np.log(np.concatenate([[0.5], 0.5 * learn_law.SHARES])) - 0.5 * np.log(own)
    error = 1.0 / (products.weight * np.sqrt(np.diag(gram).astype(float) * products.noise(np.zeros(1))))
    halves = _by_people(codes, values, design, own, log_weight, np.concatenate([error, [0.12, 0.25]]), 60_000, 7)
    return found / error, halves.mean(axis=0) / error, halves / error


def test_the_means_are_those_of_a_chain_over_the_people(tmp_path):
    found, exact, halves = compared(tmp_path)
    assert np.abs(halves[0] - halves[1]).max() < 0.1
    np.testing.assert_allclose(found, exact, atol=0.12)


def test_a_records_own_term_is_the_sum_over_its_people():
    rng, people = np.random.default_rng(4), 4000
    codes = np.stack([np.where(rng.random(people) < share, rng.integers(90, 255, people), rng.integers(0, 3, people)) for share in (0.003, 0.05, 0.6)]).astype(np.uint8)
    chance = 1.0 / (1.0 + np.exp(3.0 - 0.5 * rng.standard_normal(people)))
    weight = chance * (1.0 - chance)
    apart = codes - (codes @ weight / weight.sum())[:, None]
    information = np.square(apart) @ weight
    bend = yes_no.bends(yes_no.counted(codes, chance), information)
    for record in range(3):
        for far in (-6.03, -1.0, 0.31, 2.52, 7.77):
            reach = far / np.sqrt(information[record]) * apart[record]
            exact = float((np.log1p(chance * np.expm1(reach)) - chance * reach).sum())
            assert abs(yes_no.lost(bend[record], far) - exact) < 0.01 * max(exact, 0.1)


def test_linked_records_have_an_effect_equally_often_however_small_it_is_where_they_do_not_act():
    """Two linked records with the same product and chance to act. Their small variances differ by e^6, both far below what the points are apart, so nothing tells the records from each other."""
    count, products, small = 8, np.zeros(8), np.full(8, -30.0)
    gram = 1000.0 * np.eye(count, dtype=np.float32)
    gram[0, 1] = gram[1, 0] = 950.0
    products[:2], small[1] = 3.0 * np.sqrt(1000.0), -24.0
    slopes, _field, _means = yes_no.sampled(
        gram, products, products, np.full(count, 1000.0), 1.0, np.full(count, 0.1), np.full(count, np.log(0.009)), 0.5, small, np.array([[0, 1]]),
        np.ones((count, yes_no.KNOTS), dtype=np.float32), np.zeros(count), 41_000, 1_000, 5,
    )
    acting = 0.1 + slopes[:, 0, :2].mean(axis=0)
    assert acting.min() > 0.2
    assert abs(acting[0] - acting[1]) < 0.05
