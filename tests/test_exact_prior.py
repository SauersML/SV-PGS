"""The exact evidence's integral between priors and the search for its optimum, on independent records: there the evidence is a
sum over records, and the sampler's conditional expectations are the exact ones."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import logsumexp

from benchmarks.exact_prior import NATS_LEFT, Evidence, LogNormalFamily, Problem, TwoLogNormalFamily, bent_metric, climb, climbed_again, curvature, finite_response, free_response, learn, linear_response, ridge
from sv_pgs.scale_mixture_ep import class_log_density


@pytest.mark.parametrize("large_share", [1.0, 0.02])
def test_the_exact_evidence_and_its_optimum_on_independent_records(large_share):
    rng, people, count, heritability = np.random.default_rng(3), 100_000, 600, 0.03
    squares, kind, noise = people * rng.uniform(0.02, 0.5, count), (np.arange(count) % 20 == 0).astype(np.int64), 1.0 - heritability
    effects = np.where(rng.random(count) < large_share, np.sqrt(heritability / (large_share * count)), 0.0) * rng.normal(size=count)
    score = squares * effects + np.sqrt(noise * squares) * rng.normal(size=count)
    with ThreadPoolExecutor(1) as pool:
        blocks = np.array_split(np.arange(count), 12)
        problem = Problem.given([np.diag(squares[block]) for block in blocks], [score[block] for block in blocks], [kind[block] for block in blocks], noise, people, pool)
        family = LogNormalFamily(problem)
        ratio = 1.0 + np.outer(squares / noise, np.exp(problem.prior.log_variance_grid))

        def evidence(parameters) -> float:
            prior = class_log_density(problem.prior, family.hyperparameters(parameters).coefficients)[kind]
            return float(logsumexp(prior - 0.5 * np.log(ratio) + 0.5 * (score**2 / (noise * squares))[:, None] * (1.0 - 1.0 / ratio), axis=1).sum())

        centre = np.log(heritability / count)
        narrow, wide = np.array([centre, -0.559] * 2), np.array([centre - 3.8, 1.203] * 2)
        change, _error, by_block = problem.evidence_change(narrow, wide, 10, 1, family)
        assert change == pytest.approx(evidence(wide) - evidence(narrow), abs=0.01)
        assert by_block.sum() == pytest.approx(change)
        found, _mean, left = climb(problem, family, wide, np.eye(4), 10, 60, 1)
        lower, upper = np.array(family.bounds).T
        highest = max(-minimize(lambda parameters: -evidence(parameters), np.clip(start, lower, upper), method="L-BFGS-B", bounds=family.bounds).fun for start in (found, narrow, wide))
        assert left[-1][0] <= NATS_LEFT
        assert evidence(found) >= highest - 0.01
        two = TwoLogNormalFamily(problem)
        for at in (*two.starts(centre), np.array([centre - 3.0, 0.5, 5.0, -0.3, -3.0, 1.5])):
            rows, slopes = two.densities(at)
            for slope, move in zip(slopes, 1e-5 * np.eye(at.size)):
                change = (two.densities(at + move)[0] - two.densities(at - move)[0]) / 2e-5
                np.testing.assert_allclose(slope, change, atol=1e-5 * (1.0 + np.abs(rows).max()))


def test_the_noise_learned_with_the_prior_on_independent_records():
    """The mean field is exact there, so the bound, its gradient and the exact slopes all have the closed form to meet."""
    rng, people, count, noise = np.random.default_rng(5), 3_000, 400, 0.7
    squares, kind = people * rng.uniform(0.2, 0.5, count), np.zeros(count, dtype=np.int64)
    score = squares * np.where(rng.random(count) < 0.1, np.sqrt(0.3 / (0.1 * count * 0.35)), 0.0) * rng.normal(size=count) + np.sqrt(noise * squares) * rng.normal(size=count)
    with ThreadPoolExecutor(1) as pool:
        blocks = np.array_split(np.arange(count), 4)
        problem = Problem.given([np.diag(squares[block]) for block in blocks], [score[block] for block in blocks], [kind[block] for block in blocks], noise, people, pool,
                                [np.eye(block.size) for block in blocks], np.ones(count))
        problem.degrees = float(people)
        problem.square = float(np.sum(score**2 / squares)) + noise * float(rng.chisquare(people - count))
        family = TwoLogNormalFamily(problem, True)

        def given(noise, log_prior, variance) -> float:
            ratio = 1.0 + np.outer(squares / noise, variance)
            by_record = logsumexp(log_prior - 0.5 * np.log(ratio) + 0.5 * (score**2 / (noise * squares))[:, None] * (1.0 - 1.0 / ratio), axis=1)
            return float(by_record.sum() - 0.5 * people * np.log(2.0 * np.pi * noise) - 0.5 * problem.square / noise)

        def evidence(parameters) -> float:
            prior = class_log_density(problem.prior, family.hyperparameters(parameters).coefficients)[kind]
            return given(float(np.exp(parameters[-1])), prior, np.exp(problem.prior.log_variance_grid))

        start, other = (np.append(shape, value) for shape, value in zip(family.starts(np.log(0.3 / count)), (np.log(0.9), np.log(0.6))))
        bound = Evidence(problem, family, "bound")
        value, gradient = bound.with_gradient(start)
        assert value == pytest.approx(evidence(start), abs=1e-3)
        moves = 1e-4 * np.eye(start.size)
        np.testing.assert_allclose(gradient, [(evidence(start + move) - evidence(start - move)) / 2e-4 for move in moves], atol=0.02)
        assert problem.exact_evidence(family.hyperparameters(start), 10, 1)[0] == pytest.approx(evidence(start), abs=0.01)
        assert problem.evidence_change(start, other, 10, 1, family)[0] == pytest.approx(evidence(other) - evidence(start), abs=0.02)
        found, _mean, left = climb(problem, family, start, curvature(bound, start), 10, 80, 1)
        lower, upper = np.array(family.bounds).T
        highest = max(-minimize(lambda parameters: -evidence(parameters), np.clip(at, lower, upper), method="L-BFGS-B", bounds=family.bounds).fun for at in (found, start, other))
        assert left[-1][0] <= NATS_LEFT
        assert evidence(found) >= highest - 0.01
        one_variance = ridge(problem)["ridge"]
        assert one_variance["exact_evidence"] == pytest.approx(given(one_variance["noise"], np.zeros(1), np.array([one_variance["h2"] / count])), abs=1e-6)


@pytest.mark.parametrize("linked", [0.0, 0.9])
def test_the_chance_ld_between_blocks_follows_from_the_blocks(linked):
    """Eight blocks in the same 1,000 people: the response over all records, whose chance LD the sum over blocks leaves out."""
    rng, people, noise = np.random.default_rng(7), 1_000, 0.6
    design = rng.normal(size=(people, 8, 75))
    for index in range(1, 75):
        design[:, :, index] = linked * design[:, :, index - 1] + np.sqrt(1.0 - linked**2) * design[:, :, index]
    design = design.reshape(people, -1)
    effects = np.sqrt(0.4 / 600) * rng.normal(size=600)
    with ThreadPoolExecutor(1) as pool:
        problem = Problem.given([design.T @ design], [design.T @ (design @ effects + np.sqrt(noise) * rng.normal(size=people))], [np.zeros(600, dtype=np.int64)], noise, people, pool)
        problem.parts, problem.rank = np.split(np.arange(600), 8), float(people)
        family, free = TwoLogNormalFamily(problem), Evidence(problem, TwoLogNormalFamily(problem), "free")
        for start in family.starts(np.log(0.4 / 600)):
            value = free.value(start)
            whole, by_block = (linear_response(free.points, parts)[0] for parts in (None, problem.parts))
            missing = whole - by_block
            assert missing > 1.0
            assert free_response(free.points, problem.parts, free.roots, problem.rank)[0] == pytest.approx(whole, abs=0.05 * missing)
            assert value == pytest.approx(free.points.evidence + whole, abs=0.05 * missing)


def test_the_finite_form_is_the_minimum_over_its_spreads():
    """Against a general optimizer from several starts, where the linear response is finite and where a pair of near copies is
    past its split; its slopes there against differences, in every variance and in the noise with the variances held; and
    without variance between the nodes it is the linear response."""
    rng, count = np.random.default_rng(4), 8
    design = rng.normal(size=(200, count))
    for level, split in ((0.3, False), (0.99, True)):
        design[:, 1] = level * design[:, 0] + np.sqrt(1.0 - level**2) * rng.normal(size=200)
        gram = design.T @ design
        within = 0.6 / np.diag(gram)
        between = np.where(np.arange(count) < 2, 3.0, 0.4) * within
        between[-1] = 0.0
        shift = np.full(count, 2.0)
        off = gram - np.diag(np.diag(gram))

        def height(logs):
            spreads = np.exp(logs)
            sign, value = np.linalg.slogdet(np.eye(count) + np.diag(within + between / spreads) @ off)
            root = np.sqrt(within + between / spreads)
            definite = np.linalg.eigvalsh(np.eye(count) + off * root[:, None] * root[None, :])[0] > 0.0
            return 0.5 * float(np.sum(spreads - 1.0 - logs)) - 0.5 * value if definite and sign > 0 else 1e6

        value, inverse, taken, spreads = finite_response(gram, 1.0, within * shift, within + between, shift)
        assert spreads[-1] == 1.0

        def difference(d_within, d_between, d_noise):
            up, down = (finite_response(gram, np.exp(step * d_noise), (within + step * d_within) * shift, within + between + step * (d_within + d_between), shift)[0] for step in (1e-3, -1e-3))
            return (up - down) / 2e-3

        slope = 0.5 * (inverse - 1.0) / taken
        for index in range(count):
            unit = within[index] * (np.arange(count) == index)
            assert difference(unit, 0.0, 0.0) == pytest.approx(slope[index] * within[index], abs=1e-4)
            if between[index] > 0.0:
                assert difference(0.0, unit, 0.0) == pytest.approx(slope[index] * within[index] / spreads[index], abs=1e-4)
        assert difference(0.0, 0.0, 1.0) == pytest.approx(0.5 * np.sum(1.0 - inverse), abs=1e-4)
        assert height(np.zeros(count)) == 1e6 if split else height(np.zeros(count)) > value
        assert height(np.log(spreads)) == pytest.approx(value, abs=1e-9)
        least = min(minimize(height, start, method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-10, "maxiter": 40_000, "maxfev": 40_000}).fun for start in (np.log(spreads), np.ones(count), np.full(count, 2.5)))
        assert value == pytest.approx(least, abs=1e-5)
        root = np.sqrt(within)
        alone = -0.5 * float(np.sum(np.log(np.linalg.eigvalsh(np.eye(count) + off * root[:, None] * root[None, :]))))
        assert finite_response(gram, 1.0, within * shift, within, shift)[0] == pytest.approx(alone, abs=1e-9)


@pytest.mark.parametrize("name", ["corrected", "finite", "by_part", "free"])
def test_the_corrected_evidences_gradient(name):
    """Against differences, in every parameter of the prior and in the log noise, on linked records with a few large effects."""
    rng, people, noise = np.random.default_rng(12), 500, 0.6
    design = rng.normal(size=(people, 4, 50))
    for index in range(1, 50):
        design[:, :, index] = 0.8 * design[:, :, index - 1] + 0.6 * design[:, :, index]
    design = design.reshape(people, -1)
    target = design @ np.where(rng.random(200) < 0.1, np.sqrt(0.4 / 20) * rng.normal(size=200), 0.0) + np.sqrt(noise) * rng.normal(size=people)
    with ThreadPoolExecutor(1) as pool:
        problem = Problem.given([design.T @ design], [design.T @ target], [np.zeros(200, dtype=np.int64)], noise, people, pool)
        problem.parts, problem.rank, problem.square, problem.degrees = np.split(np.arange(200), 4), float(people), float(target @ target), float(people)
        family = TwoLogNormalFamily(problem, True)
        evidence = Evidence(problem, family, name)
        evidence.points.tolerance = 1e-11
        at = np.append(family.starts(np.log(0.4 / 200))[1], np.log(0.7))
        _value, gradient = evidence.with_gradient(at)
        moves = 1e-3 * np.eye(at.size)
        differences = np.array([(evidence.value(at + move) - evidence.value(at - move)) / 2e-3 for move in moves])
        plain = Evidence(problem, family, "bound").with_gradient(at)[1]
        assert np.abs(gradient - plain).max() > 0.5
        np.testing.assert_allclose(gradient, differences, atol=2e-3 * np.abs(differences).max())


def test_an_arm_that_stopped_below_its_highest_optimum_climbs_again():
    """The corrected evidence's row is put at a prior far below its optimum: from the bound's prior it must reach what the
    ordinary search finds, and an arm that already stands highest must stay as it is."""
    rng, people, noise = np.random.default_rng(3), 1_000, 0.6
    design = rng.normal(size=(people, 60))
    for index in range(1, 60):
        design[:, index] = 0.8 * design[:, index - 1] + 0.6 * design[:, index]
    effects = np.where(rng.random(60) < 0.2, np.sqrt(0.4 / 12) * rng.normal(size=60), 0.0)
    target = design @ effects + np.sqrt(noise) * rng.normal(size=people)
    with ThreadPoolExecutor(1) as pool:
        problem = Problem.given([design.T @ design], [design.T @ target], [np.zeros(60, dtype=np.int64)], noise, people, pool, [design.T @ design / people], effects)
        family = LogNormalFamily(problem)
        starts = family.starts(np.log(0.4 / 60))
        found = {name: learn(problem, family, name, starts) for name in ("bound", "corrected")}
        rows, optima = {name: row for name, (row, _optimum) in found.items()}, {name: optimum for name, (_row, optimum) in found.items()}
        highest, poor = rows["corrected"]["own_evidence"], optima["corrected"] - 3.0 * (np.arange(optima["corrected"].size) == 0)
        rows["corrected"] = rows["corrected"] | {"own_evidence": Evidence(problem, family, "corrected").value(poor)}
        assert rows["corrected"]["own_evidence"] < highest - 0.5
        optima["corrected"], kept = poor, dict(rows["bound"])
        climbed_again(problem, family, rows, optima)
        assert rows["corrected"]["own_evidence"] == pytest.approx(highest, abs=2e-3)
        assert rows["corrected"]["climbed_again_by"][0] > 0.5
        assert Evidence(problem, family, "corrected").value(optima["corrected"]) == pytest.approx(highest, abs=2e-3)
        assert rows["bound"] == kept


def test_the_chance_ld_leaves_out_ld_across_a_block_border_and_refuses_an_indefinite_response():
    """Ten records at a block's end near copies of the next block's first ten: the blocks alone miss that LD, and hold it
    again once the two are one block. Where a block's part of R is not positive definite there is no number."""
    rng, people, noise = np.random.default_rng(8), 1_000, 0.6
    design = rng.normal(size=(people, 400))
    design[:, 50:60] = 0.95 * design[:, 40:50] + np.sqrt(1.0 - 0.95**2) * design[:, 50:60]
    gram = design.T @ design
    with ThreadPoolExecutor(1) as pool:
        problem = Problem.given([gram], [design.T @ rng.normal(size=people)], [np.zeros(400, dtype=np.int64)], noise, people, pool)
        points, parts = problem.points("bound"), np.split(np.arange(400), 8)
        points.variance[:] = 0.6 / points.squares * noise
        whole, _indefinite = linear_response(points)

        def of(parts):
            return free_response(points, parts, [np.linalg.cholesky(gram[np.ix_(part, part)]) for part in parts], float(people))[0]

        apart, joined = of(parts), of([np.arange(100), *parts[2:]])
        print(f"over all records {whole:.3f}, from the blocks {apart:.3f}, with the two linked blocks as one {joined:.3f}")
        assert abs(joined - whole) < 0.25 * (whole - apart)
        points.variance[40:60] = 1.2 / points.squares[40:60] * noise
        with pytest.raises(np.linalg.LinAlgError):
            of([np.arange(100), *parts[2:]])


def test_the_chance_ld_inside_the_sweeps_gives_the_exact_variances_and_evidence():
    """Unlinked records in the same people and a narrow prior, where the exact posterior is nearly the Gaussian one: the
    variances of the plain mean field are too small there and its evidence too low."""
    rng, people, count, noise = np.random.default_rng(9), 1_500, 900, 0.7
    design, effects = rng.normal(size=(people, count)), np.sqrt(0.3 / 900) * rng.normal(size=count)
    with ThreadPoolExecutor(1) as pool:
        problem = Problem.given([design.T @ design], [design.T @ (design @ effects + np.sqrt(noise) * rng.normal(size=people))], [np.zeros(count, dtype=np.int64)], noise, people, pool)
        problem.parts, problem.rank = np.split(np.arange(count), 9), float(people)
        family = LogNormalFamily(problem)
        at = np.array([np.log(0.3 / count), family.widths[0]])
        values, bound, inside = family.hyperparameters(at), Evidence(problem, family, "bound"), Evidence(problem, family, "inside")
        lower, higher = bound.value(at), inside.value(at)
        found = problem.exact(values, 400, 1)[0]
        mean = np.mean([chain.mean[0] for chain in found], axis=0)
        variance = np.mean([chain.second[0] for chain in found], axis=0) - mean**2
        exact, _error = problem.exact_evidence(values, 20, 1)
        assert np.mean(inside.points.variance) == pytest.approx(np.mean(variance), rel=0.02)
        assert np.mean(bound.points.variance) < 0.97 * np.mean(variance)
        assert higher == pytest.approx(exact, abs=0.1 * (exact - lower))
        assert np.max(np.abs(inside.points.mean - mean) / np.sqrt(variance)) < 0.3
        problem.parts = [np.arange(count)]  # one block has no others to hear from: t is 1
        assert Evidence(problem, family, "inside").value(at) == pytest.approx(Evidence(problem, family, "corrected").value(at), abs=1e-3)


@pytest.mark.parametrize("fall", [2.0, 0.15, 0.0, -1.0, -30.0])
def test_the_climbs_curvature_stays_positive_definite(fall):
    metric, move = np.array([[2.0, 0.5], [0.5, 1.0]]), np.array([0.3, -0.7])
    length = move @ metric @ move
    bend = fall * length * np.array([1.0, -1.0]) / (np.array([1.0, -1.0]) @ move)  # the slope falls by ``fall`` times what ``metric`` foretells
    new = bent_metric(metric, move, bend)
    assert np.linalg.eigvalsh(new)[0] > 0.0
    assert move @ new @ move == pytest.approx(max(fall, 0.2) * length)
