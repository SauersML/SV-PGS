"""The exact evidence's integral between priors and the search for its optimum, on independent records: there the evidence is a
sum over records, and the sampler's conditional expectations are the exact ones."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import logsumexp

from benchmarks.exact_prior import NATS_LEFT, LogNormalFamily, Problem, TwoLogNormalFamily, bent_metric, climb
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


@pytest.mark.parametrize("fall", [2.0, 0.15, 0.0, -1.0, -30.0])
def test_the_climbs_curvature_stays_positive_definite(fall):
    metric, move = np.array([[2.0, 0.5], [0.5, 1.0]]), np.array([0.3, -0.7])
    length = move @ metric @ move
    bend = fall * length * np.array([1.0, -1.0]) / (np.array([1.0, -1.0]) @ move)  # the slope falls by ``fall`` times what ``metric`` foretells
    new = bent_metric(metric, move, bend)
    assert np.linalg.eigvalsh(new)[0] > 0.0
    assert move @ new @ move == pytest.approx(max(fall, 0.2) * length)
