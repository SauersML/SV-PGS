"""Held-out comparison tests (sv_pgs.held_out_comparison), with the size gate that checks their null calibration.

The null-calibration checks simulate frozen scores on a held-out set, the situation the primary SV-PGS claim meets.
"""
from __future__ import annotations

import csv
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import special, stats

from all_of_us import report
from all_of_us.config import ARMS
from sv_pgs import output_tables
from sv_pgs._typing import NDArray
from sv_pgs.config import TraitType
from sv_pgs.held_out_comparison import (
    PairedComparison,
    RecalibrationSeparationError,
    auc_components,
    cluster_bootstrap_counts,
    cross_fitted_stack,
    logistic_recalibration_coefficients,
    meta_analysis,
    paired_delta_auc,
    paired_delta_r2,
    weighted_partial_r2,
)
from sv_pgs.probability_calibration import FrozenCalibration, paired_frozen_gain, proper_scores


def size_gate(null_z: NDArray, alpha: float = 0.05) -> bool:
    """Gate G13: the one-sided test's rejections at `alpha` among the null replicates are not
    significantly more than an `alpha` share of them, by the exact one-sided binomial test at the
    same `alpha`."""
    null_z = np.asarray(null_z)
    rejections = int(np.sum(null_z > stats.norm.isf(alpha)))
    return float(stats.binom.sf(rejections - 1, null_z.shape[0], alpha)) > alpha


def test_paired_delta_r2_estimate_is_the_difference_of_squared_correlations():
    rng = np.random.default_rng(0)
    outcome = rng.standard_normal(500)
    baseline = outcome + rng.standard_normal(500) * 2.0
    candidate = outcome + rng.standard_normal(500) * 1.5
    comparison = paired_delta_r2(outcome, baseline, candidate, np.ones((outcome.size, 1)))
    expected = np.corrcoef(outcome, candidate)[0, 1] ** 2 - np.corrcoef(outcome, baseline)[0, 1] ** 2
    assert comparison.estimate == pytest.approx(expected, rel=1e-12)
    assert comparison.z_score > 0.0


def test_paired_delta_r2_holds_size_for_equally_accurate_frozen_scores():
    rng = np.random.default_rng(1)
    z_scores = []
    for _ in range(400):
        genetic = rng.standard_normal(2000) * 0.3
        outcome = genetic + rng.standard_normal(2000)
        baseline = genetic + rng.standard_normal(2000) * 0.3
        candidate = genetic + rng.standard_normal(2000) * 0.3
        z_scores.append(paired_delta_r2(outcome, baseline, candidate, np.ones((outcome.size, 1))).z_score)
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
        found.append(paired_delta_r2(outcome, baseline, 0.7 * baseline + 0.5 * genetic + 0.3 * series(), covariates, families))
    spread = np.std([result.estimate for result in found], ddof=1)
    assert np.sqrt(np.mean([result.standard_error**2 for result in found])) == pytest.approx(spread, rel=0.1)
    assert np.isnan(paired_delta_r2(outcome[:21], baseline[:21], genetic[:21], covariates[:21], families[:21]).standard_error)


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
        null_z.append(paired_frozen_gain(labels[~reserved], baseline, candidate).z_score)
    assert size_gate(np.asarray(null_z))
    liability, labels, reserved = _held_out_disease(rng, 10000)
    better = paired_frozen_gain(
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
    negated = paired_frozen_gain(labels[~reserved], baseline_logits, _frozen(labels, -baseline, reserved))
    assert negated.estimate < 0.0 and negated.z_score < -5.0
    calibration = FrozenCalibration.fit(-baseline, labels)
    assert calibration.slope == 0.0 and special.expit(calibration.intercept) == pytest.approx(labels.mean())
    flipped = np.where(reserved, baseline, -baseline)
    in_evaluation = paired_frozen_gain(labels[~reserved], baseline_logits, _frozen(labels, flipped, reserved))
    assert in_evaluation.estimate < 0.0 and in_evaluation.z_score < -5.0


@pytest.mark.parametrize("labels", [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
def test_a_calibration_without_a_finite_maximum_is_refused_as_one(labels):
    """No case, no control, and a score that separates the two."""
    with pytest.raises(RecalibrationSeparationError):
        FrozenCalibration.fit(np.array([0.1, 0.2, 0.3]), np.array(labels))


def _within_the_stopping_rule(score, labels, intercept, slope):
    """Half the Newton decrement at (intercept, slope) is within fp64 resolution of the log-likelihood."""
    design = np.column_stack([np.ones_like(score), score])
    linear = intercept + slope * score
    fitted = special.expit(linear)
    gradient = design.T @ (labels - fitted)
    information = design.T @ (design * (fitted * (1.0 - fitted))[:, None])
    log_likelihood = float(np.sum(labels * linear - np.logaddexp(0.0, linear)))
    return 0.5 * float(gradient @ np.linalg.solve(information, gradient)) <= np.finfo(np.float64).eps * abs(log_likelihood)


def test_logistic_recalibration_reaches_the_maximum_and_refuses_separation():
    rng = np.random.default_rng(10)
    score = rng.standard_normal(4000)
    labels = (rng.random(4000) < 1.0 / (1.0 + np.exp(-(0.3 + 1.2 * score)))).astype(float)
    intercept, slope = logistic_recalibration_coefficients(score, labels)
    assert _within_the_stopping_rule(score, labels, intercept, slope)
    with pytest.raises(ValueError, match="separates"):
        logistic_recalibration_coefficients(score, (score > 0.0).astype(float))
    with pytest.raises(ValueError, match="both cases and controls"):
        logistic_recalibration_coefficients(score, np.zeros_like(score))


def test_logistic_recalibration_returns_the_maximum_of_a_score_far_from_zero():
    # A raw score 10^6 from zero: fitted in its own coordinates the linear predictor cancelled, the
    # evaluated log-likelihood stopped rising while the Newton decrement stayed above its resolution,
    # and the line search accepted a zero step forever. Moving the fit to the centred score's
    # coordinates costs the intercept |a| eps of cancellation, far below the stopping rule's resolution.
    rng = np.random.default_rng([2000, 40, 300, 1, 1000000])
    centered = rng.standard_normal(2000)
    labels = (rng.random(2000) < special.expit(-4.0 + 3.0 * centered)).astype(float)
    intercept, slope = logistic_recalibration_coefficients(1e6 + centered, labels)
    assert _within_the_stopping_rule(centered, labels, intercept + slope * 1e6, slope)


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


def _residual_r2(target: NDArray, score: NDArray, covariates: NDArray) -> float:
    """The partial r^2 by residualizing both on the covariates with least squares, row by row."""
    residuals = [values - covariates @ np.linalg.lstsq(covariates, values, rcond=None)[0] for values in (target, score)]
    return float(np.corrcoef(*residuals)[0, 1] ** 2)


def _short_of_two_residual_dimensions(weights: NDArray, covariates: NDArray) -> NDArray:
    """Per resample, whether its drawn rows exceed the rank of their covariates by fewer than two."""
    return np.array([drawn.sum() - np.linalg.matrix_rank(covariates[drawn]) < 2 for drawn in np.atleast_2d(weights) > 0.0])


def test_a_weighted_partial_r2_is_the_least_squares_one_on_the_repeated_rows_wherever_two_residual_dimensions_remain():
    rng = np.random.default_rng(6)
    rows = 30
    # Nine columns on 30 rows (an age-like column and its square, principal-component-like columns, a 0/1 column of
    # two rows) and resamples from all rows drawn to only a few: some drop the 0/1 column's rows, some saturate.
    age = rng.uniform(20.0, 80.0, rows)
    rare = np.zeros(rows)
    rare[:2] = 1.0
    covariates = np.column_stack([np.ones(rows), age, age**2, rng.normal(0.0, 0.01, (rows, 5)), rare])
    target = 0.02 * age + rare + rng.normal(size=rows)
    scores = np.vstack([target * 0.4 + rng.normal(size=rows), rng.normal(size=rows)])
    weights = rng.integers(0, 4, size=(400, rows)) * (rng.random((400, rows)) < rng.uniform(0.2, 1.0, (400, 1)))
    values = weighted_partial_r2(weights, covariates, target, scores)
    short = _short_of_two_residual_dimensions(weights, covariates)
    assert short.any() and (~short).sum() > 200 and np.any(weights[~short, :2].sum(axis=1) == 0.0)
    assert np.all(np.isnan(values[short]))
    for weight, value in zip(weights[~short], values[~short]):
        copies = np.repeat(np.arange(rows), weight)
        np.testing.assert_allclose(value, [_residual_r2(target[copies], score[copies], covariates[copies]) for score in scores], rtol=0.0, atol=1e-10)


def test_a_resample_with_fewer_than_two_residual_dimensions_or_a_score_the_covariates_explain_has_no_partial_r2():
    rng = np.random.default_rng(8)
    rows = 40
    covariates = np.column_stack([np.ones(rows), rng.normal(size=(rows, 5))])
    target = rng.normal(size=rows)
    # The second score lies in the covariates' span: its residual variance is rounding.
    scores = np.vstack([rng.normal(size=rows), covariates @ rng.normal(size=6)])
    weights = np.zeros((4, rows))
    # Rows drawn: the covariates' rank (no residual), one more (a residual every score's is a multiple of), two more, all.
    for resample, drawn in enumerate((6, 7, 8, rows)):
        weights[resample, rng.choice(rows, drawn, replace=False)] = rng.integers(1, 4, drawn)
    values = weighted_partial_r2(weights, covariates, target, scores)
    assert np.all(np.isnan(values[:2])) and np.all(np.isfinite(values[2:, 0])) and np.all(np.isnan(values[:, 1]))


def test_a_small_cell_s_resampled_partial_r2_stays_in_the_unit_interval():
    # 43 people in 40 families with 21 covariates (intercept, age, age^2, age x female, female and 16 principal
    # components of one ancestry group), as the report's smallest shown ancestry group: a resample draws about 27 of
    # them, and 1.5-2% draw 22 or fewer, too few for the covariates.
    rng = np.random.default_rng(4)
    rows = 43
    age, female = rng.uniform(25.0, 80.0, rows), rng.integers(0, 2, rows).astype(np.float64)
    pcs = rng.normal(0.02, 0.003, (rows, 16)) * rng.uniform(0.2, 2.0, 16)
    covariates = np.column_stack([np.ones(rows), age, age**2, age * female, female, pcs])
    small, structural = rng.normal(size=rows), rng.normal(size=rows)
    target = 130.0 + 0.3 * age + 5.0 * female + 10.0 * (small + 0.5 * structural + 2.0 * rng.normal(size=rows))
    snv_indel = small + rng.normal(size=rows)
    scores = np.vstack([snv_indel, snv_indel + 0.5 * structural])
    families = np.r_[np.arange(6) // 2, 3 + np.arange(rows - 6)]
    weights = cluster_bootstrap_counts(np.zeros(families.max() + 1, dtype=np.int64), 2000, np.random.default_rng(104))[:, families]
    values = weighted_partial_r2(weights, covariates, target, scores)
    finite = np.isfinite(values)
    assert np.all((values[finite] >= 0.0) & (values[finite] <= 1.0 + rows * np.finfo(np.float64).eps))
    # A squared correlation's resampled standard deviation is at most 1/2.
    assert all(np.std(values[finite[:, index], index], ddof=1) <= 0.5 for index in range(scores.shape[0]))
    short = _short_of_two_residual_dimensions(weights, covariates)
    assert 0 < short.sum() < 100 and np.all(np.isnan(values[short])) and np.all(finite[~short])


def test_cluster_bootstrap_counts_draw_each_stratum_s_clusters_as_many_times_as_it_holds():
    strata = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2, 2])
    counts = cluster_bootstrap_counts(strata, 500, np.random.default_rng(5))
    assert counts.shape == (500, strata.shape[0]) and np.all(counts >= 0) and np.all(counts == np.round(counts))
    for stratum in range(3):
        np.testing.assert_array_equal(counts[:, strata == stratum].sum(axis=1), np.sum(strata == stratum))
    # Each cluster is drawn once per resample on average, and the same seed draws the same resamples.
    np.testing.assert_allclose(counts.mean(axis=0), 1.0, atol=0.15)
    np.testing.assert_array_equal(counts, cluster_bootstrap_counts(strata, 500, np.random.default_rng(5)))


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


def test_correlated_estimates_count_less_than_independent_ones_in_the_meta_analysis():
    estimates = np.array([0.004, 0.006])
    independent = meta_analysis(estimates, np.diag([1e-6, 1e-6]))
    correlated = meta_analysis(estimates, np.array([[1e-6, 0.8e-6], [0.8e-6, 1e-6]]))
    assert correlated.fixed.estimate == pytest.approx(independent.fixed.estimate)
    # Var of the mean of two estimates with correlation rho is (1 + rho) / 2 of one's.
    assert correlated.fixed.standard_error == pytest.approx(np.sqrt(1.8e-6 / 2.0), rel=1e-10)
    assert independent.fixed.standard_error == pytest.approx(np.sqrt(1e-6 / 2.0), rel=1e-10)
    # Two estimates that move together exactly are one.
    identical = meta_analysis(np.array([0.004, 0.004]), np.full((2, 2), 1e-6))
    assert identical.fixed.standard_error == pytest.approx(1e-3, rel=1e-9)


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


def test_a_meta_analysis_without_information_about_the_mean_is_undefined():
    # Two estimates that move exactly against each other say nothing about their mean, and a non-finite input nothing at all.
    opposed = meta_analysis(np.array([0.01, 0.02]), np.array([[1e-6, -1e-6], [-1e-6, 1e-6]]))
    missing = meta_analysis(np.array([0.01, np.nan]), np.diag([1e-6, 1e-6]))
    for result in (opposed, missing):
        assert np.isnan(result.fixed.estimate) and np.isnan(result.random.estimate) and np.isnan(result.heterogeneity_q)
    assert opposed.positive == 2 and missing.positive == 1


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


@pytest.mark.parametrize("metric", [paired_delta_auc, lambda *scores: paired_delta_r2(*scores, np.ones((6, 1))), paired_frozen_gain])
def test_identical_nonconstant_scores_have_no_evidence_of_improvement(metric):
    labels = np.array([0., 1., 0., 1., 0., 1.])
    score = np.array([0., 2., 1., 3., 4., 5.])
    result = metric(labels, score, score.copy())
    assert result == PairedComparison(0., 0., 0.)


def _no_quarantine(step: str) -> dict:
    """The score step's summary as the report step reads it: no trait quarantined, every fit certified."""
    assert step == "score"
    return {"quarantined": {}, "uncertified": {}}


def _report_run(tmp_path, fold_count: int) -> SimpleNamespace:
    """The run as the report step reads it: no trait quarantined, no baseline in its run directory."""
    config = SimpleNamespace(fold_count=fold_count, calibration_fraction=.1, panel=None, seed=7, baselines=lambda: tmp_path / "run" / "baselines")
    return SimpleNamespace(summary=_no_quarantine, config=config, budget=SimpleNamespace(host_bytes=1 << 28))


def test_constant_binary_score_fits_prevalence_and_compares_without_crashing():
    labels = np.array([0., 0., 0., 1.])
    score = np.full(4, 7.)
    intercept, slope = logistic_recalibration_coefficients(score, labels)
    assert slope == 0.
    assert special.expit(intercept) == pytest.approx(labels.mean())
    calibration = FrozenCalibration.fit(score, labels)
    assert calibration.slope == 0. and special.expit(calibration.intercept) == pytest.approx(labels.mean())
    assert paired_frozen_gain(labels, calibration.logits(score), calibration.logits(score)).z_score == 0.
    assert paired_delta_auc(labels, score, score).estimate == 0.


def test_zero_auc_variance_with_nonzero_difference_is_not_infinite_evidence():
    labels = np.array([0., 0., 1., 1.])
    result = paired_delta_auc(labels, -labels, labels)
    assert result.estimate == 1.
    assert result.standard_error == 0.
    assert np.isnan(result.z_score)


def test_auc_with_only_one_case_has_an_estimate_but_no_variance():
    result = paired_delta_auc(np.array([0., 0., 1.]), np.zeros(3), np.arange(3.))
    assert result.estimate == .5
    assert np.isnan(result.standard_error)
    assert np.isnan(result.z_score)


@pytest.mark.parametrize("labels,score", [
    ([0., 2.], [0., 1.]), ([0., np.nan], [0., 1.]),
    ([0., 1.], [0., np.inf]), ([0., 1.], [[0.], [1.]]),
    ([0., 1.], [0.]), ([], []),
])
@pytest.mark.parametrize("function", [auc_components, lambda y, s: logistic_recalibration_coefficients(s, y)])
def test_binary_metrics_reject_misaligned_or_invalid_data(function, labels, score):
    with pytest.raises(ValueError):
        function(np.asarray(labels), np.asarray(score))


def test_the_auc_its_difference_and_both_variances_are_those_of_every_case_control_pair():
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
    alone = paired_delta_auc(labels, baseline, candidate)
    assert alone.estimate == pytest.approx(delta.mean())
    assert alone.standard_error**2 == pytest.approx(delta.mean(axis=1).var(ddof=1) / 20 + delta.mean(axis=0).var(ddof=1) / 40)
    influence = np.empty(60)
    influence[labels == 1] = (delta.mean(axis=1) - delta.mean()) / 20
    influence[labels == 0] = (delta.mean(axis=0) - delta.mean()) / 40
    totals = influence.reshape(30, 2).sum(axis=1)
    result = paired_delta_auc(labels, baseline, candidate, families)
    assert result.estimate == pytest.approx(delta.mean())
    assert result.standard_error**2 == pytest.approx(totals @ totals * 30 / 29)


@pytest.mark.parametrize("fold_count", [1, 2])
@pytest.mark.parametrize("separated", [False, True])
def test_report_keeps_degenerate_scores_and_labels_cross_fit_inference(tmp_path, monkeypatch, fold_count, separated):
    n = 200
    labels = np.tile([0., 1.], n // 2)
    score = labels if separated else np.zeros(n)
    cohort = SimpleNamespace(
        trait_names=("disease",), trait_types=(TraitType.BINARY,),
        targets=labels[:, None], held_out=np.ones((n, 1), dtype=bool), trait_models=lambda trait: np.array([0]), covariates=np.ones((n, 1)), covariate_columns=np.ones((1, 1), dtype=bool),
        folds=np.arange(n) // 2 % fold_count, families=np.arange(n) // 2,
        ancestry=["group"] * n, half=["imputed"] * n, evaluated_folds=lambda trait, fold_count: tuple(range(fold_count)),
    )
    both = np.stack([score, score])[:, :, None]
    scores = SimpleNamespace(held_out_linear_predictor=both, held_out_genetic=both, held_out_calibrated_logits=both, held_out_structural=both[0])
    monkeypatch.setattr(report, "read_cohort", lambda run: cohort)
    monkeypatch.setattr(report, "read_scores", lambda run: scores)
    summary = report.report_step(_report_run(tmp_path, fold_count), tmp_path)
    with (tmp_path / "comparison.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(rows) == 8
    assert "shared-training covariance" in summary["comparison_inference"]
    for row in rows:
        if fold_count > 1:
            assert row["inference"] == "descriptive_cross_fit"
            assert row["z"] == row["p_value"] == ""
        else:
            assert float(row["estimate"]) == 0.
            assert float(row["z"]) == 0.
            assert float(row["p_value"]) == 1.


def test_frozen_probabilities_include_single_class_folds_without_refitting_calibration(tmp_path, monkeypatch):
    n = 300
    # Fold 0 has no cases: its frozen probabilities are still scored (log loss, Brier), while its AUC is not.
    labels = np.r_[np.zeros(100), np.tile([0., 1.], 100)]
    fold = np.repeat(np.arange(3), 100)
    linear = labels + np.random.default_rng(3).normal(size=n)
    cohort = SimpleNamespace(trait_names=('disease',), trait_types=(TraitType.BINARY,), targets=labels[:, None], held_out=np.ones((n, 1), dtype=bool), trait_models=lambda trait: np.array([0]),
        covariates=np.ones((n, 1)), covariate_columns=np.ones((1, 1), bool), folds=fold, families=np.arange(n),
        ancestry=['group'] * n, half=['imputed'] * n, evaluated_folds=lambda trait, fold_count: tuple(range(fold_count)))
    both = np.stack([linear, linear])[:, :, None]
    scores = SimpleNamespace(held_out_linear_predictor=both, held_out_genetic=both, held_out_calibrated_logits=both.copy(), held_out_structural=both[0])
    monkeypatch.setattr(report, 'read_cohort', lambda run: cohort)
    monkeypatch.setattr(report, 'read_scores', lambda run: scores)
    report.report_step(_report_run(tmp_path, 3), tmp_path)
    with (tmp_path / 'accuracy.tsv').open() as handle:
        rows = [row for row in csv.DictReader(handle, delimiter='\t') if row['cell'] == 'all' and row['arm'] == 'with_sv']
    metrics = {row['metric']: row for row in rows}
    assert metrics['log_loss']['n'] == str(n) and metrics['auc']['n'] == '200'
    frozen = linear.copy()
    assert np.isfinite(frozen).all()
    for metric in ('log_loss', 'brier'):
        assert float(metrics[metric]['value']) == pytest.approx(proper_scores(labels, frozen)[metric].mean(), rel=1e-5)
    assert float(metrics['auc']['value']) == pytest.approx(
        np.mean([auc_components(labels[fold == index], linear[fold == index]).auc for index in (1, 2)]), rel=1e-5
    )
    # the genetic score's partial r^2 on the trait's covariates, the LDpred2 baseline's measure (aou_ldpred2.py)
    assert float(metrics['pgs_partial_r2']['value']) == pytest.approx(
        np.mean([np.corrcoef(labels[fold == index], linear[fold == index])[0, 1] ** 2 for index in (1, 2)]), rel=1e-5
    )
    slopes = [logistic_recalibration_coefficients(frozen[fold == index], labels[fold == index])[1] for index in (1, 2)]
    assert float(metrics['calibration_slope']['value']) == pytest.approx(np.mean(slopes), rel=1e-5)


def test_a_fold_model_without_a_calibration_has_blank_probability_metrics_and_keeps_the_others(tmp_path, monkeypatch):
    n = 300
    labels = np.tile([0., 1.], n // 2)
    fold = np.repeat(np.arange(3), 100)
    linear = labels + np.random.default_rng(3).normal(size=n)
    cohort = SimpleNamespace(trait_names=('disease',), trait_types=(TraitType.BINARY,), targets=labels[:, None], held_out=np.ones((n, 1), dtype=bool), trait_models=lambda trait: np.array([0]),
        covariates=np.ones((n, 1)), covariate_columns=np.ones((1, 1), bool), folds=fold, families=np.arange(n),
        ancestry=['group'] * n, half=['imputed'] * n, evaluated_folds=lambda trait, fold_count: tuple(range(fold_count)))
    both = np.stack([linear, linear + np.random.default_rng(4).normal(size=n)])[:, :, None]
    logits = both.copy()
    logits[ARMS.index('with_sv'), fold == 0] = np.nan
    scores = SimpleNamespace(held_out_linear_predictor=both, held_out_genetic=both, held_out_calibrated_logits=logits, held_out_structural=both[0])
    monkeypatch.setattr(report, 'read_cohort', lambda run: cohort)
    monkeypatch.setattr(report, 'read_scores', lambda run: scores)
    run = _report_run(tmp_path, 3)
    for uncertified, said in (({}, 'yes'), ({'disease': ['with_sv (a_code)']}, 'no')):
        run.summary = lambda step, uncertified=uncertified: {'quarantined': {}, 'uncertified': uncertified}
        report.report_step(run, tmp_path)
        assert {row['certified'] for row in output_tables.read_table(tmp_path / 'comparison.tsv')} == {said}
    probabilities = {'log_loss', 'brier', 'calibration_intercept', 'calibration_slope', 'log_likelihood_gain', 'brier_reduction'}
    for name in ('accuracy.tsv', 'comparison.tsv'):
        output_tables.check_exportable(tmp_path / name)
        with (tmp_path / name).open() as handle:
            for row in csv.DictReader(handle, delimiter='\t'):
                # Every cell but the other two folds' reads fold 0; a comparison reads both arms.
                without = row['metric'] in probabilities and row.get('arm') != 'snv_indel' and (row['cell'], row['level']) not in {('fold', '1'), ('fold', '2')}
                shown = [row[column] for column in ('value', 'estimate', 'standard_error') if column in row]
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
    n = labels.shape[0]
    linear = labels + np.random.default_rng(8).normal(size=n)
    cohort = SimpleNamespace(trait_names=('disease',), trait_types=(TraitType.BINARY,), targets=labels[:, None], held_out=np.ones((n, 1), dtype=bool), trait_models=lambda trait: np.array([0]),
        covariates=np.ones((n, 1)), covariate_columns=np.ones((1, 1), bool), folds=fold, families=np.arange(n),
        ancestry=ancestry, half=['imputed'] * n, evaluated_folds=lambda trait, fold_count: tuple(range(fold_count)))
    both = np.stack([linear, linear])[:, :, None]
    scores = SimpleNamespace(held_out_linear_predictor=both, held_out_genetic=both, held_out_calibrated_logits=both.copy(), held_out_structural=both[0])
    monkeypatch.setattr(report, 'read_cohort', lambda run: cohort)
    monkeypatch.setattr(report, 'read_scores', lambda run: scores)
    report.report_step(_report_run(tmp_path, 3), tmp_path)
    for name in ('accuracy.tsv', 'comparison.tsv'):
        output_tables.check_exportable(tmp_path / name)
        with (tmp_path / name).open() as handle:
            rows = list(csv.DictReader(handle, delimiter='\t'))
        for level in ('small', 'thin'):
            cell = [row for row in rows if row['level'] == level]
            assert cell and len({(row['n'], row['cases']) for row in cell}) == 1
        assert {row['n'] for row in rows if row['level'] == 'small'} == {'60'}
        assert not any(row.get('value') or row.get('estimate') for row in rows if row['level'] == 'thin')
