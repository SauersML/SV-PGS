"""The weights of published scores (``benchmarks.published_weights``) against sums over their whole posterior, and what the chains of a yes/no trait make of the log odds that they give."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit
from scipy.stats import t as student

from benchmarks.published_weights import WIDE, WORTH, said, spread_of, weights_of
from sv_pgs.law_learning import CHAINS, PASSES, STARTS, Starts
from sv_pgs.memory_broker import memory_scope
from sv_pgs.yes_no_terms import about
from tests.budgets import cpu_budget
from tests.test_law_learning import Made


def _people(rng: np.random.Generator, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    side = rng.standard_normal(count)
    return np.column_stack([np.ones(count), side]), 3.0 * rng.standard_normal(count) + side, rng.random(count) < 0.9


@pytest.mark.parametrize(("cases", "weight"), [(0.005, 0.5), (0.005, 0.0), (0.05, 0.2)])
def test_a_yes_no_traits_weight_is_its_posterior_mean(cases: float, weight: float) -> None:
    """One trait and one score: the sum over all weights, with the exact likelihood, 0 as likely before as not, and Student's law for how large another one is."""
    rng = np.random.default_rng(3)
    covariates, score, counted = _people(rng, 20_000)
    unit = score / spread_of(score[:, None])
    labels = (rng.random(score.size) < expit(np.log(cases) + weight * unit + 0.3 * covariates[:, 1])).astype(np.float64)
    found = weights_of([said(labels, covariates, score[:, None], counted, yes_no=True)], score[:, None], 2_000, 5)

    def height(at: float) -> float:
        odds = about(labels, covariates, at * unit, counted).predictor[counted]
        return float(-np.logaddexp(0.0, (1.0 - 2.0 * labels[counted]) * odds).sum())

    grid = np.linspace(-1.5, 1.5, 301)
    heights = np.array([height(at) for at in grid]) + student.logpdf(grid, WORTH, scale=WIDE)
    nothing = height(0.0)
    some = np.exp(heights - nothing) * (grid[1] - grid[0])
    chance = some.sum() / (1.0 + some.sum())
    mean = (some @ grid) / (1.0 + some.sum())
    spread = np.sqrt((some @ grid**2) / (1.0 + some.sum()) - mean**2)
    per_unit = found.mean[0, 0] * spread_of(score[:, None])[0]
    assert abs(found.chance[0, 0] - chance) < 0.03
    assert abs(per_unit - mean) < 0.05 * spread + 0.003
    assert abs(found.draws[0, 0].std() * spread_of(score[:, None])[0] / spread - 1.0) < 0.1


def test_a_measured_traits_weight_is_on_its_own_values() -> None:
    rng = np.random.default_rng(4)
    covariates, score, counted = _people(rng, 5_000)
    values = 7.0 * (0.1 * score + 0.5 * covariates[:, 1] + rng.standard_normal(score.size))
    values[~counted] = 1e6  # nobody reads them
    found = weights_of([said(values, covariates, score[:, None], counted, yes_no=False)], score[:, None], 200, 5)
    assert found.chance[0, 0] > 0.99
    assert abs(found.mean[0, 0] - 0.7) < 3.0 * 7.0 / (3.0 * np.sqrt(4_500.0))


def test_studies_of_something_else_cost_little() -> None:
    """Forty diseases with 100 cases and twelve studies, each of one of the first twelve diseases. Nobody says which: a weight three standard errors from 0 among 480 can be either. So what the others lose is
    held against what the first ones win, a twentieth of it. Over the seeds 6 to 10 they lost .0017 to .0102, .0054 on average."""
    rng, people = np.random.default_rng(6), 20_000
    covariates, scores = np.ones((people, 1)), rng.standard_normal((people, 12))
    asked = []
    for disease in range(40):
        score = 0.5 * scores[:, disease] if disease < 12 else np.zeros(people)
        labels = (rng.random(people) < expit(np.log(0.005) + score)).astype(np.float64)
        asked.append(said(labels, covariates, scores, np.ones(people, dtype=bool), yes_no=True))
    found = weights_of(asked, scores, 200, 7)
    right = np.zeros((40, 12))
    right[range(12), range(12)] = 0.5
    # The score's error in variance, a disease at a time. Without any study it is .25 for the first and 0 for the others.
    error = np.square(found.mean - right).sum(axis=1)
    assert error[:12].mean() < 0.05
    assert error[12:].mean() < (0.25 - error[:12].mean()) / 20.0


def test_the_chains_begin_at_what_is_known(tmp_path: Path) -> None:
    """The likelihood of a yes/no trait stands at the given log odds with the covariates' best part beside them, and there its chains have no effects."""
    with memory_scope(cpu_budget()):
        made = Made(tmp_path / "store", "among the others")
        outside = np.linspace(-1.0, 1.0, made.training.size)
        trait = made.trait(yes_no=True, outside=outside)
        starts = Starts(trait, made.columns, made.base, len(STARTS), CHAINS, PASSES, 3)
        there = about(trait.labels, trait.gaussian.adjusted.own, outside, made.training)
        for chain in starts.explained():
            np.testing.assert_allclose(chain[made.training], there.predictor[made.training], atol=1e-6)
        with pytest.raises(ValueError, match="comes off its values"):
            made.trait(outside=outside)
