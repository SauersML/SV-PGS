"""Held-out comparison tests (all_of_us.held_out_comparison), with the size gate that checks their null calibration.

The null-calibration checks simulate frozen scores on a held-out set, the situation the primary SV-PGS claim meets.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy import special, stats

from all_of_us import output_tables
from all_of_us import report
from all_of_us.config import ARMS
from all_of_us.held_out_comparison import (
    Measured, auc, auc_components, covariance, cross_fitted_stack, logistic_recalibration_coefficients, mean_of, meta_analysis,
    partial_r2_interval, partial_r2s, relative_gain, summand, weighted_sum,
)
from all_of_us.output_tables import read_table
from all_of_us.probability_calibration import FrozenCalibration, proper_scores
from sv_pgs._typing import NDArray
from sv_pgs.config import TraitType
from tests.oracles import partial_r2


def size_gate(null_z: NDArray, alpha: float = 0.05) -> bool:
    """Gate G13: the one-sided test's rejections at `alpha` among the null replicates are not
    significantly more than an `alpha` share of them, by the exact one-sided binomial test at the
    same `alpha`."""
    null_z = np.asarray(null_z)
    rejections = int(np.sum(null_z > stats.norm.isf(alpha)))
    return float(stats.binom.sf(rejections - 1, null_z.shape[0], alpha)) > alpha


def _r2_gain(outcome: NDArray, baseline: NDArray, candidate: NDArray, covariates: NDArray | None = None, families: NDArray | None = None) -> Measured:
    people = outcome.shape[0]
    first, second = partial_r2s(
        outcome, np.vstack([baseline, candidate]), np.ones((people, 1)) if covariates is None else covariates, np.arange(people) if families is None else families
    )
    return second - first


def _likelihood_gain(labels: NDArray, baseline: NDArray, candidate: NDArray) -> Measured:
    first, second = (mean_of(proper_scores(labels, logits)["log_loss"], np.arange(labels.shape[0])) for logits in (baseline, candidate))
    return first - second


def test_the_gain_in_r2_is_the_difference_of_squared_correlations():
    rng = np.random.default_rng(0)
    outcome = rng.standard_normal(500)
    baseline = outcome + rng.standard_normal(500) * 2.0
    candidate = outcome + rng.standard_normal(500) * 1.5
    comparison = _r2_gain(outcome, baseline, candidate)
    expected = np.corrcoef(outcome, candidate)[0, 1] ** 2 - np.corrcoef(outcome, baseline)[0, 1] ** 2
    assert comparison.estimate == pytest.approx(expected, rel=1e-12)
    assert comparison.z_score > 0.0


def test_the_gain_in_r2_holds_size_for_equally_accurate_frozen_scores():
    rng = np.random.default_rng(1)
    z_scores = []
    for _ in range(400):
        genetic = rng.standard_normal(2000) * 0.3
        outcome = genetic + rng.standard_normal(2000)
        baseline = genetic + rng.standard_normal(2000) * 0.3
        candidate = genetic + rng.standard_normal(2000) * 0.3
        z_scores.append(_r2_gain(outcome, baseline, candidate).z_score)
    z_scores = np.asarray(z_scores)
    assert 0.85 < float(np.std(z_scores)) < 1.15
    assert size_gate(z_scores)


@pytest.mark.parametrize("people, family", [(43, 1), (120, 3)])
def test_the_delta_partial_r2_error_is_the_estimates_spread_with_many_covariates(people: int, family: int):
    """21 covariates leave 22 of 43 people's directions: an error that divides by all 43 is 0.70 of the estimates' spread."""
    rng = np.random.default_rng(3)
    families = np.arange(people) // family
    found = []
    for _ in range(1500):
        covariates = np.column_stack([np.ones(people), rng.standard_normal((people, 20))])
        structure = covariates.sum(axis=1)

        def series() -> NDArray:
            return rng.standard_normal(families[-1] + 1)[families] + rng.standard_normal(people)

        genetic = series()
        outcome, baseline = genetic + series() + 0.3 * structure, genetic + series() + 0.1 * structure
        found.append(_r2_gain(outcome, baseline, 0.7 * baseline + 0.5 * genetic + 0.3 * series(), covariates, families))
    spread = np.std([result.estimate for result in found], ddof=1)
    assert np.sqrt(np.mean([result.standard_error**2 for result in found])) == pytest.approx(spread, rel=0.1)
    assert np.isnan(_r2_gain(outcome[:21], baseline[:21], genetic[:21], covariates[:21], families[:21]).standard_error)


def _held_out_disease(rng: np.random.Generator, people: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A liability, the disease it thresholds with noise, and which people are reserved to calibrate (the rest are
    evaluated), as the workspace reserves development families for its frozen calibration."""
    liability = rng.standard_normal(people)
    labels = (liability + rng.standard_normal(people) > 1.0).astype(float)
    return liability, labels, np.arange(people) % 2 == 0


def _frozen(labels: np.ndarray, score: np.ndarray, reserved: np.ndarray) -> np.ndarray:
    """The evaluated people's logits under a calibration fitted on the reserved people alone."""
    return FrozenCalibration.fit(score[reserved], labels[reserved]).logits(score[~reserved])


def test_the_frozen_log_likelihood_gain_favours_the_more_informative_score_and_holds_size():
    rng = np.random.default_rng(4)
    null_z = []
    for _ in range(200):
        liability, labels, reserved = _held_out_disease(rng, 6000)
        baseline = _frozen(labels, liability + rng.standard_normal(6000), reserved)
        candidate = _frozen(labels, liability + rng.standard_normal(6000), reserved)
        null_z.append(_likelihood_gain(labels[~reserved], baseline, candidate).z_score)
    assert size_gate(np.asarray(null_z))
    liability, labels, reserved = _held_out_disease(rng, 10000)
    better = _likelihood_gain(
        labels[~reserved], _frozen(labels, liability + rng.standard_normal(10000) * 2.0, reserved), _frozen(labels, liability, reserved)
    )
    assert better.z_score > 3.0


def test_a_negated_candidate_loses_log_likelihood_under_frozen_calibration():
    """Recalibrating each score on the labels it is scored on gave a candidate that negates the baseline exactly the
    baseline's log likelihood. Calibrated on reserved people, with a slope that cannot reverse a score, it keeps none of
    the baseline's information, and a candidate negated among the evaluated people alone loses there as well."""
    rng = np.random.default_rng(12)
    liability, labels, reserved = _held_out_disease(rng, 10000)
    baseline = liability + rng.standard_normal(10000)

    def recalibrated_on_its_own_labels(score: np.ndarray) -> float:
        intercept, slope = logistic_recalibration_coefficients(score, labels)
        return float(np.mean(proper_scores(labels, intercept + slope * score)["log_loss"]))

    assert recalibrated_on_its_own_labels(-baseline) == pytest.approx(recalibrated_on_its_own_labels(baseline), rel=1e-12)
    baseline_logits = _frozen(labels, baseline, reserved)
    negated = _likelihood_gain(labels[~reserved], baseline_logits, _frozen(labels, -baseline, reserved))
    assert negated.estimate < 0.0 and negated.z_score < -5.0
    calibration = FrozenCalibration.fit(-baseline, labels)
    assert calibration.slope == 0.0 and special.expit(calibration.intercept) == pytest.approx(labels.mean())
    flipped = np.where(reserved, baseline, -baseline)
    in_evaluation = _likelihood_gain(labels[~reserved], baseline_logits, _frozen(labels, flipped, reserved))
    assert in_evaluation.estimate < 0.0 and in_evaluation.z_score < -5.0


def test_logistic_recalibration_terminates_at_the_same_maximum_for_small_offset_samples():
    # A shape that once stalled: n = 30, prevalence near 0.2, spread 0.1, far offsets. Each fit must
    # return, and its log-likelihood in the centred score's coordinates must reach the centred fit's
    # to within the rounding of evaluating it (gamma_{n+3} of the summed magnitudes).
    unit_roundoff = np.finfo(np.float64).eps / 2.0
    for seed in range(40):
        rng = np.random.default_rng([30, seed])
        centered = rng.standard_normal(30)
        labels = (rng.random(30) < special.expit(-1.4 + 1.5 * centered)).astype(float)
        positive = labels == 1.0
        if not positive.any() or positive.all() or centered[positive].min() >= centered[~positive].max():
            continue

        def centred_log_likelihood(intercept: float, slope: float) -> tuple[float, float]:
            linear = intercept + slope * centered
            terms = labels * linear - np.logaddexp(0.0, linear)
            return float(np.sum(terms)), float(np.sum(np.abs(terms)))

        reference, magnitude = centred_log_likelihood(*logistic_recalibration_coefficients(centered, labels))
        for offset in (1e3, -1e6):
            intercept, slope = logistic_recalibration_coefficients(offset + 0.1 * centered, labels)
            value, _ = centred_log_likelihood(intercept + slope * offset, 0.1 * slope)
            count = 30 + 3
            assert value >= reference - 2.0 * count * unit_roundoff / (1.0 - count * unit_roundoff) * magnitude


def _two_scores(rng: np.random.Generator, people: int, columns: int, strength: float) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """An outcome, two scores that correlate at 0.8 and have a partial r^2 of ``strength`` with it each, covariates, and families, a fifth of the people in pairs."""
    families = np.r_[np.arange(people // 5) // 2, np.arange(people // 5, people)]

    def normal() -> NDArray:
        return np.sqrt(0.5) * rng.standard_normal(people)[families] + np.sqrt(0.5) * rng.standard_normal(people)

    covariates = np.column_stack([np.ones(people), rng.standard_normal((people, columns - 1))])
    shared = np.sqrt(0.8) * normal()
    scores = np.vstack([shared + np.sqrt(0.2) * normal() for _score in range(2)])
    weight = np.sqrt(strength) / 1.8
    outcome = weight * scores.sum(axis=0) + np.sqrt(1.0 - 2.0 * weight * np.sqrt(strength)) * normal() + covariates[:, 1]
    return outcome, scores, covariates, families


def test_partial_r2s_are_the_least_squares_ones_and_numbers_of_other_families_are_independent() -> None:
    outcome, scores, covariates, families = _two_scores(np.random.default_rng(3), 500, 6, 0.05)
    baseline, candidate = partial_r2s(outcome, scores, covariates, families)
    assert [baseline.estimate, candidate.estimate] == pytest.approx([partial_r2(outcome, score, covariates) for score in scores], rel=1e-10)
    # The same people in two halves: each half's families are its own, so their numbers are independent and a mean's variance is a quarter of the sum.
    halves = [partial_r2s(outcome[rows], scores[:1, rows], covariates[rows], families[rows])[0] for rows in (np.arange(250), np.arange(250, 500))]
    between = covariance(halves)
    assert between[0, 1] == 0.0 and weighted_sum(halves, (0.5, 0.5)).standard_error ** 2 == pytest.approx(np.trace(between) / 4.0, rel=1e-12)
    # A score that is one number, or that the covariates give, has no partial r^2.
    assert all(np.isnan(found.estimate) for found in partial_r2s(outcome, np.vstack([np.full(500, 0.3), covariates @ np.arange(6.0)]), covariates, families))


def test_the_covariance_of_two_traits_gains_is_that_of_the_differences_of_squared_normal_errors() -> None:
    """With S the covariance of the arms' correlations r and A = diag(-1, 1): 4 r'A S A r + 2 tr(A S A S'). Weak scores have mostly the second term."""
    rng = np.random.default_rng(17)
    people = 400
    families = np.arange(people) // 2
    gains, correlations, sums = [], [], []
    for strength in (0.0, 0.02):
        outcome, scores, _covariates, _families = _two_scores(rng, people, 2, strength)
        baseline, candidate = partial_r2s(outcome, scores, np.ones((people, 1)), families)
        gains.append(candidate - baseline)
        values = np.vstack([outcome, scores])
        values = (values - values.mean(axis=1, keepdims=True)) / values.std(axis=1, keepdims=True)
        correlation = values[1:] @ values[0] / people
        influence = values[1:] * values[0] - correlation[:, None] / 2.0 * (values[1:] ** 2 + values[0] ** 2)
        correlations.append(correlation)
        sums.append(influence.reshape(2, people // 2, 2).sum(axis=2) / people * np.sqrt(people / 2 / (people / 2 - 1)))
    signs = np.diag([-1.0, 1.0])
    expected = np.empty((2, 2))
    for first in range(2):
        for second in range(2):
            between = sums[first] @ sums[second].T
            signed = signs @ between @ signs
            expected[first, second] = 4.0 * correlations[first] @ signed @ correlations[second] + 2.0 * np.trace(signed @ between.T)
    np.testing.assert_allclose(covariance(gains), expected, rtol=1e-9)
    # A score against itself differs by nothing, with no error.
    assert (gains[0] - gains[0]).standard_error == 0.0 and (gains[0] - gains[0]).z_score == 0.0


@pytest.mark.parametrize("people, columns, strength", [(1000, 6, 0.0), (1000, 6, 0.004), (1000, 6, 0.1), (43, 21, 0.0), (43, 21, 0.2)])
def test_the_intervals_of_a_partial_r2_and_of_a_ratio_hold_the_truth(people: int, columns: int, strength: float) -> None:
    """At 95 % of the time, 0 included, where the score predicts nothing; and the ratio of two equally good scores is 1. A correlation z errors above 0,
    with z below 2 x 1.96, is missed less often than that: one found near 0 has an interval on both sides of 0, and its square reaches higher."""
    rng, held, ratios = np.random.default_rng(11), [], []
    for _ in range(1000):
        outcome, scores, covariates, families = _two_scores(rng, people, columns, strength)
        baseline, candidate = partial_r2s(outcome, scores, covariates, families)
        low, high = partial_r2_interval(baseline)
        assert 0.0 <= low <= baseline.estimate <= high <= 1.0
        held.append(low <= strength <= high)
        gain, smallest, largest = relative_gain(candidate, baseline)
        if np.isfinite(smallest):
            assert smallest <= gain <= largest
            ratios.append(smallest <= 0.0 <= largest)
    # Held where the correlation found, x errors, has z - 1.96 <= |x| <= z + 1.96.
    end, z = stats.norm.ppf(0.975), np.sqrt(strength * (people - columns)) / (1.0 - strength)
    inside = lambda reach: 1.0 - stats.norm.sf(reach - z) - stats.norm.cdf(-reach - z)  # noqa: E731
    expected = inside(z + end) - (inside(z - end) if z > end else 0.0)
    # A normal interval is a little too narrow for the 22 degrees of freedom that 21 covariates leave 43 people.
    assert np.mean(held) == pytest.approx(expected, abs=0.03 if people > 43 else 0.05)
    if strength == 0.1:
        assert len(ratios) > 900 and np.mean(ratios) == pytest.approx(0.95, abs=0.03)
    # A baseline that may predict nothing bounds no ratio.
    assert strength > 0.0 or len(ratios) < 50


def test_a_sum_over_traits_takes_an_r2_without_its_excess_and_a_diseases_on_the_scale_of_its_liability() -> None:
    rng = np.random.default_rng(13)
    found = [partial_r2s(outcome, scores[:1], covariates, families)[0] for outcome, scores, covariates, families in (_two_scores(rng, 500, 6, 0.0) for _ in range(1000))]
    # Without signal an r^2 is about 1/n on average, and what a sum takes is 0.
    taken = np.array([summand(one, None).estimate for one in found])
    assert np.mean([one.estimate for one in found]) > 0.0018 and abs(np.mean(taken)) < 3.0 * np.std(taken) / np.sqrt(1000)
    # A score explains 5 % of the liability to a disease that 2 % of the people have, and far less of who has it.
    outcome, scores, covariates, families = _two_scores(rng, 400_000, 2, 0.05)
    liability = outcome - covariates[:, 1]
    case = (liability > np.quantile(liability, 0.98)).astype(np.float64)
    (observed,) = partial_r2s(case, scores[:1], covariates, families)
    disease = summand(observed, float(case.mean()))
    assert observed.estimate < 0.008 and disease.estimate == pytest.approx(0.05, abs=4.0 * disease.standard_error)
    # The scale is one factor, for the estimate and its error alike; for half the people it is 1/4 over the squared normal density at 0, pi / 2.
    assert disease.z_score == pytest.approx(observed.z_score, rel=0.01)
    assert summand(observed, 0.5).estimate / summand(observed, None).estimate == pytest.approx(np.pi / 2.0, rel=1e-12)


@pytest.mark.parametrize("strength", [0.0, 0.1])
def test_the_interval_of_a_mean_over_folds_holds_the_truth_without_signal_too(strength: float) -> None:
    rng, held = np.random.default_rng(12), []
    for _ in range(500):
        folds = []
        for fold in range(5):
            outcome, scores, covariates, families = _two_scores(rng, 1000, 6, strength)
            folds.append(partial_r2s(outcome, scores[:1], covariates, families + 1000 * fold)[0])
        low, high = partial_r2_interval(weighted_sum(folds, [0.2] * 5))
        held.append(low <= strength <= high)
    assert np.mean(held) > 0.92


def test_meta_analysis_is_inverse_variance_and_dersimonian_laird_on_independent_estimates():
    estimates = np.array([0.010, 0.002, 0.006, -0.001])
    variances = np.array([4e-6, 1e-6, 9e-6, 2e-6])
    result = meta_analysis(estimates, np.diag(variances))
    weights = 1.0 / variances
    fixed = float(weights @ estimates / weights.sum())
    assert result.fixed.estimate == pytest.approx(fixed, rel=1e-12)
    assert result.fixed.standard_error == pytest.approx(weights.sum() ** -0.5, rel=1e-12)
    q = float(weights @ (estimates - fixed) ** 2)
    tau = max(0.0, (q - 3) / (weights.sum() - (weights**2).sum() / weights.sum()))
    assert result.heterogeneity_q == pytest.approx(q, rel=1e-10) and result.tau_squared == pytest.approx(tau, rel=1e-10)
    assert result.heterogeneity_p == pytest.approx(stats.chi2.sf(q, 3), rel=1e-10) and result.i_squared == pytest.approx((q - 3) / q, rel=1e-10)
    random_weights = 1.0 / (variances + tau)
    assert result.random.estimate == pytest.approx(float(random_weights @ estimates / random_weights.sum()), rel=1e-10)
    assert result.random.standard_error == pytest.approx(random_weights.sum() ** -0.5, rel=1e-10)
    assert result.positive == 3


def test_correlated_heterogeneity_is_the_moment_equation_under_the_traits_covariance():
    estimates = np.array([0.012, 0.001, 0.007])
    covariance = np.array([[4e-6, 1e-6, 0.5e-6], [1e-6, 2e-6, 0.8e-6], [0.5e-6, 0.8e-6, 3e-6]])
    result = meta_analysis(estimates, covariance)
    precision = np.linalg.inv(covariance)
    ones = np.ones(3)
    information = ones @ precision @ ones
    residual = precision - np.outer(precision @ ones, precision @ ones) / information
    q = estimates @ residual @ estimates
    tau = max(0.0, (q - 2) / np.trace(residual))
    assert tau > 0.0 and result.tau_squared == pytest.approx(tau, rel=1e-10) and result.heterogeneity_q == pytest.approx(q, rel=1e-10)
    widened = np.linalg.inv(covariance + tau * np.eye(3))
    assert result.random.estimate == pytest.approx(ones @ widened @ estimates / (ones @ widened @ ones), rel=1e-10)
    assert result.random.standard_error == pytest.approx((ones @ widened @ ones) ** -0.5, rel=1e-10)
    assert result.random.standard_error > result.fixed.standard_error


def test_cross_fitted_stacking_weights_never_learn_from_the_family_they_score():
    generator = np.random.default_rng(11)
    rows = 400
    families = np.repeat(np.arange(rows // 2), 2)
    covariates = np.column_stack([np.ones(rows), generator.normal(size=rows)])
    components = generator.normal(size=(2, rows))
    target = 0.3 * components[0] + 0.1 * components[1] + 0.2 * covariates[:, 1] + generator.normal(size=rows)
    stacked = cross_fitted_stack(target, covariates, components, families, 5, np.random.default_rng(3))
    # The same seed deals the same parts: each part's score is the components weighted by the fit on the other parts.
    order = np.random.default_rng(3).permutation(np.unique(families))
    part = {family: index % 5 for index, family in enumerate(order.tolist())}
    parts = np.array([part[family] for family in families.tolist()])
    for split in range(5):
        fitted = parts != split
        design = np.column_stack([covariates[fitted], components[:, fitted].T])
        weights = np.linalg.lstsq(design, target[fitted], rcond=None)[0][2:]
        np.testing.assert_allclose(stacked[parts == split], weights @ components[:, parts == split], rtol=1e-10)
    # A family's own outcome never moves its own score.
    changed = target.copy()
    changed[families == 7] += 50.0
    restacked = cross_fitted_stack(changed, covariates, components, families, 5, np.random.default_rng(3))
    np.testing.assert_allclose(restacked[families == 7], stacked[families == 7], rtol=1e-10)
    assert not np.allclose(restacked[parts != parts[14]], stacked[parts != parts[14]])
    # A row with no outcome is neither fitted nor scored.
    changed[0] = np.nan
    assert np.isnan(cross_fitted_stack(changed, covariates, components, families, 5, np.random.default_rng(3))[0])


# Degenerate predictions stay reportable, without invented significance.


def _no_quarantine(step: str) -> dict:
    """The score step's summary as the report step reads it: no trait quarantined, every fit certified."""
    assert step == "score"
    return {"quarantined": {}, "uncertified": {}}


def _reported(tmp_path, monkeypatch, labels, folds, linear, logits=None, families=None, ancestry=None) -> SimpleNamespace:
    """The run as the report step reads it: one disease with ``labels``, both arms' scores (``linear``: arm x person, or one
    for both), no trait quarantined, no baseline in its run directory."""
    n, fold_count = labels.shape[0], int(folds.max()) + 1
    both = np.broadcast_to(linear, (2, n))[:, :, None].copy()
    cohort = SimpleNamespace(
        trait_names=("disease",), trait_types=(TraitType.BINARY,), targets=labels[:, None], held_out=np.ones((n, 1), dtype=bool),
        trait_models=lambda trait: np.array([0]), covariates=np.ones((n, 1)), covariate_columns=np.ones((1, 1), dtype=bool),
        folds=folds, families=np.arange(n) if families is None else families, ancestry=ancestry or ["group"] * n, half=["imputed"] * n,
        evaluated_folds=lambda trait, fold_count: tuple(range(fold_count)),
    )
    scores = SimpleNamespace(held_out_linear_predictor=both, held_out_genetic=both, held_out_calibrated_logits=both.copy() if logits is None else logits, held_out_structural=both[0])
    monkeypatch.setattr(report, "read_cohort", lambda run: cohort)
    monkeypatch.setattr(report, "read_scores", lambda run: scores)
    config = SimpleNamespace(fold_count=fold_count, calibration_fraction=.1, panel=None, seed=7, left_out_people=None, test_fold=lambda: 0, baselines=lambda: tmp_path / "run" / "baselines")
    return SimpleNamespace(summary=_no_quarantine, config=config, budget=SimpleNamespace(host_bytes=1 << 28))


def test_the_auc_its_difference_and_its_variance_are_those_of_every_case_control_pair():
    rng = np.random.default_rng(41)
    labels = np.tile([0., 1., 0.], 20)
    baseline, candidate = np.round(rng.normal(size=(2, 60)) + labels, 1)  # tenths, so scores tie
    families = np.arange(60) // 2 * 100  # a case and a control in most

    def wins(score):
        difference = score[labels == 1, None] - score[None, labels == 0]
        return (difference > 0).astype(float) + .5 * (difference == 0)

    for score in (baseline, candidate):
        assert auc_components(labels, score).auc == pytest.approx(wins(score).mean())
    delta = wins(candidate) - wins(baseline)
    influence = np.empty(60)
    influence[labels == 1] = (delta.mean(axis=1) - delta.mean()) / 20
    influence[labels == 0] = (delta.mean(axis=0) - delta.mean()) / 40
    totals = influence.reshape(30, 2).sum(axis=1)
    result = auc(labels, candidate, families) - auc(labels, baseline, families)
    assert result.estimate == pytest.approx(delta.mean())
    assert result.standard_error**2 == pytest.approx(totals @ totals * 30 / 29)


@pytest.mark.parametrize("fold_count", [1, 2])
@pytest.mark.parametrize("separated", [False, True])
def test_report_keeps_degenerate_scores_and_labels_cross_fit_inference(tmp_path, monkeypatch, fold_count, separated):
    n = 200
    labels = np.tile([0., 1.], n // 2)
    score = labels if separated else np.zeros(n)
    run = _reported(tmp_path, monkeypatch, labels, np.arange(n) // 2 % fold_count, score, families=np.arange(n) // 2)
    summary = report.report_step(run, tmp_path)
    rows = read_table(tmp_path / "comparison.tsv")
    assert len(rows) == 10
    assert "shared-training covariance" in summary["inference"]
    for row in rows:
        if row["metric"] == "delta_pgs_partial_r2" and not separated:
            # A score that is one number has no partial r^2.
            assert row["estimate"] == row["z"] == "" and row["inference"] == ("undefined" if fold_count == 1 else "descriptive_cross_fit")
            continue
        if fold_count > 1:
            assert row["inference"] == "descriptive_cross_fit"
            assert row["z"] == row["p_value"] == ""
        else:
            assert float(row["estimate"]) == 0.
            assert float(row["z"]) == 0.
            assert float(row["p_value"]) == 1.


def test_a_fold_model_without_a_calibration_has_blank_probability_metrics_and_keeps_the_others(tmp_path, monkeypatch):
    n = 300
    labels = np.tile([0., 1.], n // 2)
    fold = np.repeat(np.arange(3), 100)
    linear = labels + np.random.default_rng(3).normal(size=n)
    both = np.stack([linear, linear + np.random.default_rng(4).normal(size=n)])
    logits = both[:, :, None].copy()
    logits[ARMS.index('with_sv'), fold == 0] = np.nan
    run = _reported(tmp_path, monkeypatch, labels, fold, both, logits)
    for uncertified, said in (({}, 'yes'), ({'disease': ['with_sv (a_code)']}, 'no')):
        run.summary = lambda step, uncertified=uncertified: {'quarantined': {}, 'uncertified': uncertified}
        report.report_step(run, tmp_path)
        assert {row['certified'] for row in read_table(tmp_path / 'comparison.tsv')} == {said}
    probabilities = {'log_loss', 'brier', 'calibration_intercept', 'calibration_slope', 'log_likelihood_gain', 'brier_reduction'}
    for name in ('accuracy.tsv', 'comparison.tsv'):
        output_tables.check_exportable(tmp_path / name)
        for row in read_table(tmp_path / name):
            # Every cell but the other two folds' reads fold 0; a comparison reads both arms.
            without = row['metric'] in probabilities and row.get('method') != 'snv_indel' and (row['cell'], row['level']) not in {('fold', '1'), ('fold', '2')}
            # The calibration line has no error.
            columns = ('value',) if row['metric'].startswith('calibration_') else ('value', 'estimate', 'standard_error')
            shown = [row[column] for column in columns if column in row]
            assert shown and all((text == '') == without and text != 'nan' for text in shown)


def test_a_cells_rows_show_no_small_count_by_their_difference_and_stay_exportable(tmp_path, monkeypatch):
    def group(fold_cases, fold_size):
        labels = np.concatenate([np.r_[np.ones(cases), np.zeros(fold_size - cases)] for cases in fold_cases])
        return labels, np.repeat(np.arange(len(fold_cases)), fold_size)
    big_labels = np.tile([0., 1.], 222)
    # "small": its fold 0 has one case, so AUC leaves it out; frozen probabilities reading it would show one more
    # case than AUC in the same cell. "thin": the folds AUC reads hold 20 cases, too few to show.
    small_labels, small_folds = group((1, 10, 12), 30)
    thin_labels, thin_folds = group((1, 9, 11), 22)
    labels = np.r_[big_labels, small_labels, thin_labels]
    fold = np.r_[np.arange(444) % 3, small_folds, thin_folds]
    ancestry = ['big'] * 444 + ['small'] * 90 + ['thin'] * 66
    linear = labels + np.random.default_rng(8).normal(size=labels.shape[0])
    report.report_step(_reported(tmp_path, monkeypatch, labels, fold, linear, ancestry=ancestry), tmp_path)
    for name in ('accuracy.tsv', 'comparison.tsv'):
        output_tables.check_exportable(tmp_path / name)
        rows = read_table(tmp_path / name)
        for level in ('small', 'thin'):
            cell = [row for row in rows if row['level'] == level]
            assert cell and len({(row['n'], row['cases']) for row in cell}) == 1
        assert {row['n'] for row in rows if row['level'] == 'small'} == {'60'}
        assert not any(row.get('value') or row.get('estimate') for row in rows if row['level'] == 'thin')
