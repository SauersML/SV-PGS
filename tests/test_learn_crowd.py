"""Laws that a crowd of traits learns together (``benchmarks.averages.learn_crowd``), where the answer is known."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from benchmarks import law_test
from benchmarks.averages import learn_crowd, learn_law
from benchmarks.averages.law_by_size import Laws, started, swept
from benchmarks.averages.shared_step import SPREAD, gathered, moved, shared
from sv_pgs.effect_law import PRIOR_SPREAD, TRAIT, Update, posterior

COLUMNS = 3
OWN = len(TRAIT)
SIZE = OWN + 2 * COLUMNS


def quadratics(traits: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each trait's log evidence -1/2 x'Mx + b'x as M and b, and the middle of its prior; the first column raises both of its numbers by 1 in all traits."""
    wide = rng.standard_normal((traits, SIZE, 40))
    matrix = np.einsum("tik,tjk->tij", wide, wide) / 6
    centre = np.column_stack([rng.normal(-5.0, 1.0, (traits, OWN)), np.zeros((traits, 2 * COLUMNS))])
    truth = centre + np.column_stack([rng.normal(0.0, 1.0, (traits, OWN)), np.tile([1.0, 0.0, 0.0], (traits, 2)) + rng.normal(0.0, np.repeat(SPREAD, COLUMNS), (traits, 2 * COLUMNS))])
    return matrix, np.einsum("tij,tj->ti", matrix, truth) + np.stack([np.linalg.cholesky(own) @ rng.standard_normal(SIZE) for own in matrix]), centre


def test_a_crowd_of_one_whose_trait_has_no_distance_of_its_own_learns_what_the_trait_does_alone():
    matrix, linear, centre = quadratics(1, np.random.default_rng(5))
    numbers = centre + 0.3
    together = shared(matrix, linear - np.einsum("tij,tj->ti", matrix, numbers), numbers, centre, 6000, 1, (1e-3, 1e-3))
    alone = posterior(matrix[0], linear[0], centre[0], 6000, 2)
    np.testing.assert_allclose(together.mean[0], alone.mean, atol=0.03)
    np.testing.assert_allclose(together.matters, alone.matters, atol=0.04)


def test_what_is_left_of_a_crowd_once_its_own_numbers_are_integrated_out_is_what_one_matrix_of_all_numbers_gives():
    traits, wide = 5, 0.7
    matrix, linear, centre = quadratics(traits, np.random.default_rng(6))
    pull, near = linear - np.einsum("tij,tj->ti", matrix, centre), np.repeat(SPREAD, COLUMNS) ** -2.0
    tied = np.concatenate([np.zeros(OWN), near])
    _covariance, whole, left = gathered(matrix, pull, np.concatenate([PRIOR_SPREAD**-2.0, near]), tied)
    everything, right = np.zeros((2 * COLUMNS + traits * SIZE,) * 2), np.zeros(2 * COLUMNS + traits * SIZE)
    everything[: 2 * COLUMNS, : 2 * COLUMNS] = np.diag(np.full(2 * COLUMNS, wide**-2.0) + traits * near)
    for trait in range(traits):
        own = 2 * COLUMNS + trait * SIZE + np.arange(SIZE)
        everything[np.ix_(own, own)], right[own] = matrix[trait] + np.diag(np.concatenate([PRIOR_SPREAD**-2.0, near])), pull[trait]
        everything[np.arange(2 * COLUMNS), own[OWN:]] = everything[own[OWN:], np.arange(2 * COLUMNS)] = -near
    np.testing.assert_allclose(np.linalg.solve(whole[OWN:, OWN:] + np.eye(2 * COLUMNS) / wide**2, left[OWN:]), np.linalg.solve(everything, right)[: 2 * COLUMNS], rtol=1e-9)


def test_where_the_rounds_rest_each_trait_s_slope_is_what_its_distance_costs_though_the_information_is_wrong():
    matrix, linear, centre = quadratics(5, np.random.default_rng(7))
    ends = []
    for wrong in (np.ones(5), np.array([0.6, 1.7, 1.0, 1.4, 0.7])):
        numbers, late = centre, []
        for turn in range(80):
            slope = linear - np.einsum("tij,tj->ti", matrix, numbers)
            found = shared(matrix * wrong[:, None, None], slope, numbers, centre, 200, turn)
            late.append((numbers, slope[:, OWN:], found.held))
            numbers = moved(numbers, found.mean, turn >= 40)
        numbers, slope, held = (np.mean(values, axis=0) for values in zip(*late[40:], strict=True))
        np.testing.assert_allclose(slope, held, atol=0.05)
        ends.append(numbers)
    np.testing.assert_allclose(*ends, atol=0.1)


def test_a_middle_for_the_common_part_moves_every_trait_that_says_nothing_there():
    numbers, middle = np.zeros((3, SIZE)), np.concatenate([np.zeros(OWN), np.arange(1.0, 2 * COLUMNS + 1.0)])
    found = shared(np.zeros((3, SIZE, SIZE)), numbers, numbers, np.tile(middle, (3, 1)), 4000, 1)
    np.testing.assert_allclose(found.mean, np.tile(middle, (3, 1)), atol=0.05)


def test_no_number_of_a_trait_moves_by_more_than_one_and_the_others_shrink_with_it():
    numbers = np.zeros((2, SIZE))
    mean = np.stack([np.full(SIZE, 0.5), np.linspace(0.0, 4.0, SIZE)])
    np.testing.assert_allclose(moved(numbers, mean, late=False), [mean[0], mean[1] / 4.0])
    np.testing.assert_allclose(moved(numbers, mean, late=True), [mean[0] / 2.0, mean[1] / 4.0])


def test_the_program_goes_from_a_cohort_s_files_to_laws_that_the_test_of_laws_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    rng, records, people, names = np.random.default_rng(9), 300, 1200, ["weak_0", "weak_1", "weak_2"]
    training, covariates = np.arange(people) < 1000, np.column_stack([np.ones(people), rng.standard_normal(people)])
    codes = 127.0 * rng.binomial(2, rng.uniform(0.05, 0.5, records), (people, records))
    traits = {name: codes @ (rng.normal(0.0, 0.002, records) * (rng.random(records) < 0.1)) + rng.standard_normal(people) for name in names}
    inside = covariates[training]
    beyond = codes[training] - inside @ np.linalg.lstsq(inside, codes[training], rcond=None)[0]
    np.savez(tmp_path / "records.npz", kind=np.zeros(records, dtype=np.int64), sv_length=np.zeros(records), annotation_names=np.array(["exon", "useless"]), exon=rng.random(records) < 0.2, useless=rng.standard_normal(records))
    np.savez(tmp_path / "people.npz", training=training, covariates=covariates)
    np.savez(tmp_path / "traits.npz", **traits)
    np.savez(tmp_path / "scores.npz", **{name: beyond.T @ trait[training] for name, trait in traits.items()})
    np.save(tmp_path / "gram.npy", (beyond.T @ beyond).astype(np.float32))
    monkeypatch.setattr("sys.argv", ["learn_crowd", str(tmp_path), str(tmp_path / "laws"), "--crowd", *names[:2], "--crowd", names[2], "--seeds", "4", "6", "--rounds", "4", "--sweeps", "8"])
    learn_crowd.main()
    assert capsys.readouterr().out.count("LEARNED") == 8
    for name in names:
        for start in learn_crowd.STARTS:
            for seed in (4, 6):
                law = law_test.Law(tmp_path / "laws" / f"{name}.{start}.{seed}.npz", None, 1.0)
                assert law.notes["label"] == f"crowd {seed}" + {"few": "", "many": " from many"}[start]
                assert law.expected.shape == (records,) and np.all(np.isfinite(law.expected)) and law.expected.min() > 0.0
    rounds = np.load(tmp_path / "laws" / "weak_0.many.6.rounds.npz")
    assert rounds["traits"].tolist() == names[:2] and rounds["numbers"].shape[:2] == (4, 2) and rounds["common"].shape == (4, 2 * rounds["names"].size)


def test_a_trait_alone_learns_in_all_rounds_what_today_s_learner_does():
    rng, count, people, rounds, sweeps = np.random.default_rng(12), 1500, 100_000, 40, 40
    marks = np.column_stack([rng.random(count) < 0.2, rng.standard_normal(count)]).astype(float)
    columns, base = marks - marks.mean(axis=0), np.zeros(count)
    effect = (rng.random(count) < 1.0 / (1.0 + np.exp(3.5 - np.log(6.0) * columns[:, 0]))) * rng.normal(0.0, 0.012, count)
    scores = people * effect + np.sqrt(people) * rng.standard_normal(count)
    products = [learn_law.Products.of(np.diag(np.full(count, float(people), np.float32)), scores, people + 2.0 * effect @ scores - people * effect @ effect, people, 1)]
    with ThreadPoolExecutor(4) as pool:
        few = learn_crowd.learn(products, [[0]], columns, base, [3], rounds, sweeps, pool, (1e-3, 1e-3))[0]
        update, laws, everywhere = Update("few", products[0].level(), 2, len(products[0].stretches), rounds, 5), Laws(1, products[0]), range(len(products[0].stretches))
        effects, explained = started(products)
        for turn in range(rounds):
            laws.put([0], everywhere, learn_law.each(update.numbers, columns, base), slice(0, count))
            slopes, _means = swept(products, laws, effects, explained, sweeps if turn == 0 else sweeps // 8, sweeps, 900_000_000 + 1_000_000 * turn, pool, columns, np.full((1, len(everywhere)), update.pieces))
            update.take(everywhere, [slopes[0, at] for at in everywhere])
    today = update.found()
    apart = (few.late("numbers")[0] - today["numbers"]) / today["draws"].std(axis=0)
    assert np.abs(apart).max() < 0.3, apart
    np.testing.assert_allclose(few.late("matters"), today["matters"], atol=0.15)


def test_a_crowd_of_weak_traits_finds_the_useful_column_and_leaves_the_other(tmp_path: Path):
    rng, count, people = np.random.default_rng(8), 1500, 100_000
    useful, noise = (rng.random(count) < 0.2 for _column in range(2))
    columns, base = np.stack([useful - useful.mean(), noise - noise.mean()], axis=1), np.zeros(count)
    gram = people * 0.6 ** np.abs(np.arange(count)[:, None] - np.arange(count)).astype(np.float32)
    products = []
    for _trait in range(8):
        effect = (rng.random(count) < 1.0 / (1.0 + np.exp(-(np.log(0.03 / 0.97) + np.log(6.0) * (useful - 0.2))))) * rng.normal(0.0, 0.012, count)
        left = rng.standard_normal(count)
        for record in range(1, count):
            left[record] = 0.6 * left[record - 1] + 0.8 * left[record]
        scores = gram @ effect + np.sqrt(people) * left
        products.append(learn_law.Products.of(gram, scores, people + 2.0 * effect @ scores - effect @ (gram @ effect), people, 1))
    products = [replace(products[0], scores=own.scores, square=own.square) for own in products]
    with ThreadPoolExecutor(4) as pool:
        crowds = learn_crowd.learn(products, [range(8)], columns, base, [3], 40, 40, pool)

    # What the evidence of one such trait says of the column's two numbers together errs by .54, over 160 of them with the law held at the truth, and by next to nothing on average.
    error = 0.54 / np.sqrt(8)
    for crowd in crowds:
        assert crowd.late("matters")[0] > 0.9 > crowd.late("matters")[1]
        assert np.abs(crowd.late("common")[[1, 3]]).max() < 0.3
        assert crowd.late("common")[[0, 2]].sum() == pytest.approx(np.log(6.0), abs=3.0 * error)
        assert crowd.unrest()[1] < 0.1
    numbers = crowds[0].late("numbers")[0]
    learn_crowd.written(tmp_path / "law.npz", numbers, columns, base, products[0])
    law, (chance, middle, width, _small) = np.load(tmp_path / "law.npz"), learn_law.each(numbers, columns, base)
    per_deviation = (law["share"] * law["variance"]).sum(axis=1) * law["scale"] / 127**2
    np.testing.assert_allclose(per_deviation, chance * np.exp(middle + 0.5 * width**2) + (1.0 - chance) * np.exp(numbers[3]), rtol=0.02)
