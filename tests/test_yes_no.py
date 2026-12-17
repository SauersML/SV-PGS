"""The exact likelihood of a yes/no trait in the learner from samples, against sums and chains over the people themselves."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import minimize_scalar

from benchmarks import law_test
from benchmarks.averages import learn_law, yes_no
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


def compared(folder, people=1200, sweeps=60_000):
    """The effects' means on the log odds per standard error, from the products and from the people, and the latter's two halves."""
    codes, values, design = _cohort(folder, people)
    gram, count = np.load(folder / "gram.npy"), len(codes)
    law = np.full(count, 0.5), np.full(count, -9.0), 0.7, np.full(count, -12.0)
    with ThreadPoolExecutor(1) as pool:
        products = yes_no.YesNo.read(folder, law_test.Trait(folder, "ill"), gram, 1, pool)
        found = learn_law.means_of(products, [law], 1500, 5, pool) / products.noise(np.zeros(1))
    own = np.exp(np.column_stack([law[3], law[1][:, None] + law[2] * learn_law.SPREAD]) + products.per_deviation()[:, None]) / np.square(products.weight * products.noise(np.zeros(1)))[:, None]
    log_weight = np.log(np.concatenate([[0.5], 0.5 * learn_law.SHARES])) - 0.5 * np.log(own)
    error = 1.0 / (products.weight * np.sqrt(np.diag(gram).astype(float) * products.noise(np.zeros(1))))
    halves = _by_people(codes, values, design, own, log_weight, np.concatenate([error, np.array([0.12, 0.25]) * np.sqrt(1200 / people)]), np.argwhere(np.triu(np.corrcoef(codes) > 0.6, 1)), sweeps, 7)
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
    told = np.column_stack([np.ones(people), chance, chance * chance])
    sums = yes_no.counted(codes, told)
    np.testing.assert_allclose(sums, [[told[own == code].sum(axis=0) for code in range(256)] for own in codes], atol=1e-9)
    bend = yes_no.bends(sums, information)
    for record in range(3):
        for far in (-6.03, -1.0, 0.31, 2.52, 7.77):
            reach = far / np.sqrt(information[record]) * apart[record]
            exact = minimize_scalar(lambda constant: float((np.log1p(chance * np.expm1(constant + reach)) - chance * (constant + reach)).sum()), bracket=(-0.1, 0.1)).fun
            assert abs(yes_no.lost(bend[record], far) - exact) < 0.01 * max(exact, 0.1)


def test_an_own_term_stays_right_where_all_carriers_would_be_cases():
    """200 and 100 cases in 100,000 people and a record at .5 %: far out nearly nobody but its carriers can be a case, and a plain Newton step for the constant would run away."""
    share, people = np.array([200, 100]) / 100_000, np.array([99_002.5, 995.0, 2.5])
    counts, codes = np.zeros((2, 256, 3)), np.array([0.0, 127.0, 254.0])
    counts[:, [0, 127, 254]] = np.stack([np.stack([people, people * p, people * p * p], axis=1) for p in share])
    information = share * (1.0 - share) * (people @ np.square(codes - people @ codes / people.sum()))
    bend = yes_no.bends(counts, information)
    assert np.isfinite(bend).all()
    for record in range(2):
        for far in (-35.0, -12.0, 12.0, 20.0, 35.0):
            reach = far / np.sqrt(information[record]) * codes

            def height(constant):
                return float(people @ (np.log1p(share[record] * np.expm1(constant + reach)) - share[record] * (constant + reach)))

            exact = minimize_scalar(height, bounds=(-abs(reach[2]) - 1.0, abs(reach[2]) + 1.0), method="bounded", options={"xatol": 1e-9}).fun
            assert abs(yes_no.lost(bend[record], far) - exact) < 1e-3 * exact


def test_linked_records_have_an_effect_equally_often_however_small_it_is_where_they_do_not_act():
    """Two linked records with the same product and chance to act. Their small variances differ by e^6, both far below what the points are apart, so nothing tells the records from each other."""
    count, products, small = 8, np.zeros(8), np.full(8, -30.0)
    gram = 1000.0 * np.eye(count, dtype=np.float32)
    gram[0, 1] = gram[1, 0] = 950.0
    products[:2], small[1] = 3.0 * np.sqrt(1000.0), -24.0
    prior = yes_no.laid(np.full(count, 1000.0), 20.0, *yes_no.parts_of(np.full(count, 0.1), np.full(count, np.log(0.009)), 0.5, small))
    bend = np.ones((count, yes_no.KNOTS), dtype=np.float32)
    slopes, _field, _means = yes_no.sampled(gram, products, products, 1.0, np.array([[0, 1]]), bend, *prior, np.zeros(count), 41_000, 1_000, 5)
    acting = 0.1 + slopes[:, 0, :2].mean(axis=0)
    assert acting.min() > 0.2
    assert abs(acting[0] - acting[1]) < 0.05


def test_means_and_slopes_are_right_for_small_effects_and_for_a_law_much_wider_than_a_flat_likelihood():
    """Unlinked records, so each one's conditional mean is its posterior mean, against fine sums over every part of the law: thousands of times narrower than a standard error up to many times wider."""
    share, carriers, cases = 0.01, np.array([20.0, 100.0, 200.0, 5000.0, 40_000.0]), np.array([1.0, 6.0, 0.0, 70.0, 520.0])
    count, counts, values = len(carriers), np.zeros((len(carriers), 256, 3)), np.array([1.0, share, share * share])
    counts[:, 0], counts[:, 127] = (100_000.0 - carriers)[:, None] * values, carriers[:, None] * values
    information = share * (1.0 - share) * 127.0**2 * carriers * (1.0 - carriers / 100_000.0)
    bend, noise = yes_no.bends(counts, information), share * (1.0 - share)
    omega, scores = information / noise**2, 127.0 * (cases - share * carriers) / noise
    gram, root = np.diag(information / noise).astype(np.float32), np.sqrt(omega)
    width, chance = 1.5, np.full(count, 0.3)
    for place, little in ((-13.0, 1e-9), (-5.0, 1e-5), (1.0, 1e-3)):
        middle, small = place - np.log(omega), np.log(little) - np.log(omega)
        prior = yes_no.laid(omega, 20.0, *yes_no.parts_of(chance, middle, width, small))
        slopes, _field, means = yes_no.sampled(gram, scores, scores, noise, np.zeros((0, 2), dtype=np.int64), bend, *prior, np.zeros(count), 20, 0, 5)
        even = np.arange(-9.0, 9.0001, 0.01)
        for record in range(count):
            shares, total, centre, turned = np.concatenate([[0.7], 0.3 * learn_law.SHARES]), 0.0, 0.0, np.zeros(2)
            for part, variance in enumerate(np.concatenate([[little], np.exp(place + width * learn_law.SPREAD)])):
                far_out = even * np.sqrt(variance)
                here = shares[part] * np.exp(-0.5 * even**2) * np.exp([value * scores[record] / root[record] - yes_no.lost(bend[record], value) for value in far_out])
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
