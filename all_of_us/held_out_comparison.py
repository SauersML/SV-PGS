"""Held-out comparisons of a baseline and a candidate polygenic score, one-sided: a positive z favours the candidate.

Every test here is of equal accuracy: the candidate predicts no better than the baseline. For a quantitative trait it
is the paired difference in partial R^2; for a binary one the paired gain in log likelihood of probabilities from a
frozen calibration (``probability_calibration``), with the paired difference in AUC as a secondary check. A test of
whether the candidate adds any information rejects for equally accurate scores too, so it is not here.

Each fold has a predictor of its own, with its own scale. Folds are compared one by one and then combined: pooled
scores carry a part between folds that no per-sample variance sees (z had an SD of about 10 without any difference).
Clusters (family ids, coded 0..C-1) make the variances hold for relatives; a family stays in one fold.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import special, stats

from sv_pgs._typing import NDArray
from sv_pgs.column_space import column_space


@dataclass(frozen=True)
class PairedComparison:
    estimate: float
    standard_error: float
    z_score: float


def comparison_from_estimate(estimate: float, standard_error: float) -> PairedComparison:
    """``estimate`` over its standard error. A standard error of 0 is no infinite evidence: z is then 0 for no difference
    and NaN for any other, as for two AUCs with constant DeLong components."""
    if standard_error == 0.0:
        z_score = 0.0 if estimate == 0.0 else math.nan
    else:
        z_score = estimate / standard_error
    return PairedComparison(estimate, standard_error, z_score)


def _binary_inputs(labels: NDArray, score: NDArray) -> tuple[NDArray, NDArray]:
    labels = np.asarray(labels, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    if labels.ndim != 1 or score.shape != labels.shape or not labels.size:
        raise ValueError("labels and scores must be nonempty, aligned one-dimensional arrays")
    if not np.all(np.isfinite(score)) or not np.all((labels == 0.0) | (labels == 1.0)):
        raise ValueError("scores must be finite and labels must be binary (0 or 1)")
    return labels, score


def cluster_totals(values: NDArray, clusters: NDArray | None) -> NDArray:
    """Sum per-sample values within each cluster (family block, coded by a non-negative integer)."""
    if clusters is None:
        return np.asarray(values, dtype=np.float64)
    return np.bincount(clusters, weights=np.asarray(values, dtype=np.float64))


def _standardized(values: NDArray) -> NDArray:
    centered = np.asarray(values, dtype=np.float64) - float(np.mean(values))
    spread = float(np.std(centered))
    return centered / spread if spread > 0.0 else np.full_like(centered, np.nan)


def _correlation_influence(outcome: NDArray, score: NDArray) -> tuple[float, NDArray]:
    standardized_outcome = _standardized(outcome)
    standardized_score = _standardized(score)
    correlation = float(np.mean(standardized_outcome * standardized_score))
    influence = standardized_outcome * standardized_score - 0.5 * correlation * (
        standardized_outcome**2 + standardized_score**2
    )
    return correlation, influence


def _family_shares(influence: NDArray, clusters: NDArray | None, rank: int) -> NDArray:
    """What each family adds to the error of an estimate, from its per-sample ``influence`` (summing to that error): the family's sum
    times sqrt(C / (C - 1) (n - 1) / (n - rank)) for its C families and n samples. ``rank`` is the dimension of the span projected out of
    the outcome and the scores, 1 for their means alone; without it the error is too small by a factor of about sqrt(1 - rank / n), 0.7
    for 43 people and 21 covariates. NaN with one family or no direction left."""
    samples = influence.shape[0]
    totals = cluster_totals(influence, clusters)
    families = samples if clusters is None else np.unique(clusters).shape[0]
    if families < 2 or samples <= rank:
        return np.full_like(totals, math.nan)
    return totals * math.sqrt(families / (families - 1) * (samples - 1) / (samples - rank))


def clustered_standard_error(influence: NDArray, clusters: NDArray | None, rank: int) -> float:
    """The standard error of an estimate from its per-sample ``influence``, whose families are independent (``_family_shares``)."""
    return float(np.linalg.norm(_family_shares(influence, clusters, rank)))


@dataclass(frozen=True, slots=True)
class Measured:
    """An estimate and what each of the ``families`` it was read on (their codes, ascending) adds to its error. Families are independent,
    so the estimate's variance is the sum of its shares' squares, and two estimates' covariance the sum of their products over the
    families that both have (``covariance``). Whatever is linear in estimates has the same combination of their shares."""

    estimate: float
    families: NDArray
    shares: NDArray

    @property
    def standard_error(self) -> float:
        return float(np.linalg.norm(self.shares))


def weighted_sum(measured: Sequence[Measured], weights: Sequence[float] | NDArray) -> Measured:
    """The sum of ``measured``, each times its weight."""
    families, place = np.unique(np.concatenate([one.families for one in measured]), return_inverse=True)
    shares = np.concatenate([weight * one.shares for one, weight in zip(measured, weights, strict=True)])
    return Measured(float(np.dot(weights, [one.estimate for one in measured])), families, np.bincount(place, weights=shares, minlength=families.size))


def covariance(measured: Sequence[Measured]) -> NDArray:
    """The covariance of the estimates of ``measured``."""
    families = np.unique(np.concatenate([one.families for one in measured]))
    shares = np.zeros((len(measured), families.size))
    for row, one in zip(shares, measured):
        row[np.searchsorted(families, one.families)] = one.shares
    return shares @ shares.T


def partial_r2s(outcome: NDArray, scores: NDArray, covariates: NDArray, clusters: NDArray) -> list[Measured]:
    """Each score's [scores, rows] partial R^2 with ``outcome`` given ``covariates`` (whose span holds the intercept). NaN where the rows
    exceed the covariates' rank by fewer than two, or where the outcome or the score keeps no variance beyond rounding: R^2 is then 1 or
    noise."""
    basis = column_space(covariates)[0]
    samples, rank = basis.shape
    values = np.vstack([outcome, scores])
    residuals = values - (values @ basis) @ basis.T
    # A sum of n squares has a rounding error of order n eps (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., section 3.1).
    variance, own = np.sum(residuals**2, axis=1), np.sum(values**2, axis=1)
    residuals[(variance <= samples * np.finfo(np.float64).eps * own) | (samples - rank < 2)] = 0.0
    families, place = np.unique(clusters, return_inverse=True)
    found = []
    for score in residuals[1:]:
        correlation, influence = _correlation_influence(residuals[0], score)
        found.append(Measured(correlation**2, families, _family_shares(2.0 * correlation * influence / samples, place, rank)))
    return found


def partial_r2_interval(measured: Measured, level: float) -> tuple[float, float]:
    """The ends of a partial R^2's interval at ``level``: those of its correlation on Fisher's scale (1921), squared, so they stay within 0
    and 1, and the lower one is 0 where the correlation may be."""
    correlation = np.sqrt(measured.estimate)
    with np.errstate(divide="ignore", invalid="ignore"):
        half = stats.norm.ppf((1.0 + level) / 2.0) * measured.standard_error / (2.0 * correlation * (1.0 - correlation**2))
        low, high = np.tanh(np.arctanh(correlation) - half), np.tanh(np.arctanh(correlation) + half)
    return float(np.maximum(low, 0.0) ** 2), float(high**2)


def relative_gain(candidate: Measured, baseline: Measured, level: float) -> tuple[float, float, float]:
    """The candidate's estimate over the baseline's, less 1, and the ends of its interval at ``level``: the ratios that the two estimates'
    errors don't rule out (Fieller 1954). They have no ends, NaN here, where the baseline's own estimate may be 0."""
    squared = stats.norm.ppf((1.0 + level) / 2.0) ** 2
    (candidate_variance, shared), (_shared, baseline_variance) = covariance((candidate, baseline))
    first, second = candidate.estimate, baseline.estimate
    # (first - ratio second)^2 <= squared Var(first - ratio second), a quadratic in the ratio.
    leading, middle, last = second**2 - squared * baseline_variance, first * second - squared * shared, first**2 - squared * candidate_variance
    if not leading > 0.0:
        return (first / second - 1.0 if second > 0.0 else math.nan), math.nan, math.nan
    root = math.sqrt(max(middle**2 - leading * last, 0.0))
    return first / second - 1.0, (middle - root) / leading - 1.0, (middle + root) / leading - 1.0


def residualized(values: NDArray, covariates: NDArray) -> NDArray:
    """``values`` less their least-squares projection on ``covariates``."""
    return values - covariates @ np.linalg.lstsq(covariates, values, rcond=None)[0]


def r2_influence(outcome: NDArray, score: NDArray, covariates: NDArray) -> tuple[float, NDArray]:
    """The partial R^2 of ``score`` with ``outcome`` given ``covariates`` (whose span holds the intercept), and each
    sample's influence on it."""
    correlation, influence = _correlation_influence(residualized(outcome, covariates), residualized(score, covariates))
    return correlation**2, 2.0 * correlation * influence / outcome.shape[0]


def delta_r2_influence(outcome: NDArray, baseline: NDArray, candidate: NDArray, covariates: NDArray) -> tuple[float, NDArray]:
    """The candidate's partial R^2 less the baseline's, and each sample's influence on the difference."""
    baseline_r2, baseline_influence = r2_influence(outcome, baseline, covariates)
    candidate_r2, candidate_influence = r2_influence(outcome, candidate, covariates)
    return candidate_r2 - baseline_r2, candidate_influence - baseline_influence


def paired_delta_r2(
    outcome: NDArray, baseline: NDArray, candidate: NDArray, covariates: NDArray, clusters: NDArray | None = None
) -> PairedComparison:
    """Paired delta partial R^2 on one held-out set that never trained either score, with a family-block
    influence-function standard error."""
    delta, influence = delta_r2_influence(outcome, baseline, candidate, covariates)
    return comparison_from_estimate(delta, clustered_standard_error(influence, clusters, column_space(covariates)[1].size))


class RecalibrationSeparationError(ValueError):
    """A logistic recalibration has no finite maximum: its score separates the labels, or they hold one class."""


def logistic_recalibration_coefficients(score: NDArray, labels: NDArray) -> NDArray:
    """Maximum-likelihood (a, b) of logit P(y = 1) = a + b score; b is 0 for a constant score. The maximum is finite and
    unique unless the score separates the labels (Albert and Anderson 1984) or they hold one class, which is refused
    (``RecalibrationSeparationError``). Damped Newton on the standardized score, mapped back at the end; it stops where half
    the Newton decrement, the gain left, is below the log likelihood's rounding, or where no step raises it."""
    labels, score = _binary_inputs(labels, score)
    positive = labels == 1.0
    if not positive.any() or positive.all():
        raise RecalibrationSeparationError("a logistic recalibration needs both cases and controls")
    prevalence = float(np.mean(positive))
    if np.ptp(score) == 0.0:
        # Only the intercept is identifiable. The zero slope represents the
        # unique fitted probability, the observed prevalence.
        return np.array([math.log(prevalence / (1.0 - prevalence)), 0.0])
    positive_scores, negative_scores = score[positive], score[~positive]
    if positive_scores.min() >= negative_scores.max() or positive_scores.max() <= negative_scores.min():
        raise RecalibrationSeparationError("the score separates the labels, so its logistic recalibration has no finite maximum")
    location = float(np.mean(score))
    spread = float(np.std(score))
    design = np.column_stack([np.ones_like(score), (score - location) / spread])

    def log_likelihood(coefficients: NDArray) -> float:
        linear = design @ coefficients
        return float(np.sum(labels * linear - np.logaddexp(0.0, linear)))

    coefficients = np.array([math.log(prevalence / (1.0 - prevalence)), 0.0])
    current = log_likelihood(coefficients)
    ascending = True
    while ascending:
        fitted = special.expit(design @ coefficients)
        gradient = design.T @ (labels - fitted)
        step = np.linalg.solve(design.T @ (design * (fitted * (1.0 - fitted))[:, None]), gradient)
        if 0.5 * float(gradient @ step) <= np.finfo(np.float64).eps * abs(current):
            break
        length = 1.0
        while True:
            candidate = coefficients + length * step
            if np.array_equal(candidate, coefficients):
                ascending = False
                break
            candidate_value = log_likelihood(candidate)
            if candidate_value > current:
                coefficients, current = candidate, candidate_value
                break
            length *= 0.5
    return np.array([coefficients[0] - coefficients[1] * location / spread, coefficients[1] / spread])


@dataclass(frozen=True)
class AucComponents:
    """One score's AUC and its DeLong structural components (Sun and Xu 2014 midrank form): ``positive`` per case, the
    fraction of controls it outranks, and ``negative`` per control, the fraction of cases that outrank it."""

    auc: float
    positive: NDArray
    negative: NDArray


def auc_components(labels: NDArray, score: NDArray) -> AucComponents:
    """The AUC of ``score`` for the 0/1 ``labels`` and its DeLong components, ties counted half."""
    labels, score = _binary_inputs(labels, score)
    positive = labels == 1
    positive_count = int(positive.sum())
    negative_count = positive.shape[0] - positive_count
    if positive_count == 0 or negative_count == 0:
        raise ValueError("an AUC needs both cases and controls")
    score = np.asarray(score, dtype=np.float64)
    positive_scores = score[positive]
    negative_scores = score[~positive]
    combined_ranks = stats.rankdata(np.concatenate([positive_scores, negative_scores]))
    positive_ranks = stats.rankdata(positive_scores)
    negative_ranks = stats.rankdata(negative_scores)
    return AucComponents(
        auc=float((combined_ranks[:positive_count].sum() / positive_count - (positive_count + 1.0) / 2.0) / negative_count),
        positive=(combined_ranks[:positive_count] - positive_ranks) / negative_count,
        negative=1.0 - (combined_ranks[positive_count:] - negative_ranks) / positive_count,
    )


def delta_auc_influence(labels: NDArray, baseline: NDArray, candidate: NDArray) -> tuple[float, NDArray]:
    """DeLong's delta AUC (candidate less baseline) and its per-sample influence: each case's and each control's
    centred placement difference over their count."""
    baseline_components = auc_components(labels, baseline)
    candidate_components = auc_components(labels, candidate)
    positive_difference = candidate_components.positive - baseline_components.positive
    negative_difference = candidate_components.negative - baseline_components.negative
    positive = np.asarray(labels) == 1
    influence = np.empty(positive.shape[0], dtype=np.float64)
    influence[positive] = (positive_difference - positive_difference.mean()) / positive_difference.size
    influence[~positive] = (negative_difference - negative_difference.mean()) / negative_difference.size
    return candidate_components.auc - baseline_components.auc, influence


def paired_delta_auc(
    labels: NDArray, baseline: NDArray, candidate: NDArray, clusters: NDArray | None = None,
) -> PairedComparison:
    """DeLong's paired difference in AUC. With ``clusters`` the influences are summed within each family, so the variance
    holds the covariance between related cases and controls, which DeLong's for independent people omits."""
    positive = np.asarray(labels) == 1
    positive_count, negative_count = int(positive.sum()), int((~positive).sum())
    if min(positive_count, negative_count) < 2:
        return comparison_from_estimate(auc_components(labels, candidate).auc - auc_components(labels, baseline).auc, math.nan)
    estimate, influence = delta_auc_influence(labels, baseline, candidate)
    if clusters is None:
        # DeLong's variance: each class's placement differences' sample variance over its count.
        variance = sum(
            float(np.var(influence[members], ddof=1)) * members.sum() for members in (positive, ~positive)
        )
        return comparison_from_estimate(estimate, math.sqrt(variance))
    if np.shape(clusters) != positive.shape:
        raise ValueError("clusters must be aligned with labels")
    return comparison_from_estimate(estimate, clustered_standard_error(influence, clusters, 1))


def influence_correlation(per_trait_influence: Sequence[NDArray], clusters: NDArray | None) -> NDArray:
    """The correlation of per-trait statistics, from the covariance of their influences summed within each family. All
    traits are scored on the same people (an unobserved person's influence is 0), so this needs no bootstrap."""
    totals = np.stack([cluster_totals(influence, clusters) for influence in per_trait_influence])
    covariance = totals @ totals.T
    scale = np.sqrt(np.diag(covariance))
    return covariance / np.outer(scale, scale)


def panel_z(per_trait_z: NDArray, weights: NDArray, correlation: NDArray) -> float:
    """Pre-registered weighted Stouffer statistic across traits, correlation-aware: w'z / sqrt(w'Rw)."""
    if np.any(weights < 0.0):
        raise ValueError("panel weights must be non-negative")
    spread = float(weights @ correlation @ weights)
    return float(weights @ per_trait_z) / math.sqrt(spread)


@dataclass(frozen=True)
class MetaAnalysis:
    """A meta-analysis of per-trait estimates of one quantity: the fixed effect, the random effects, heterogeneity, and
    how many estimates are positive (``meta_analysis``)."""

    fixed: PairedComparison
    random: PairedComparison
    heterogeneity_q: float
    heterogeneity_p: float
    i_squared: float
    tau_squared: float
    positive: int


def meta_analysis(estimates: NDArray, covariance: NDArray) -> MetaAnalysis:
    """The common effect of per-trait ``estimates`` with sampling ``covariance`` S (traits x traits): the generalized
    least-squares mean (fixed effect), Cochran's Q with I^2 (Higgins and Thompson 2002), and the mean under S + tau^2 I
    (random effects), tau^2 by DerSimonian and Laird's moment equation (1986) with the traits' correlation in it. NaN where
    S is not finite or says nothing about the mean. ``positive`` only describes: correlated signs are no independent trials."""
    estimates = np.asarray(estimates, dtype=np.float64)
    covariance = np.atleast_2d(np.asarray(covariance, dtype=np.float64))
    count = estimates.shape[0]
    ones = np.ones(count)
    undefined = comparison_from_estimate(math.nan, math.nan)
    positive = int(np.sum(estimates > 0.0))
    if not (np.all(np.isfinite(covariance)) and np.all(np.isfinite(estimates))):
        return MetaAnalysis(undefined, undefined, math.nan, math.nan, math.nan, math.nan, positive)

    def generalized_mean(matrix: NDArray) -> tuple[PairedComparison, NDArray, float]:
        # The pseudo-inverse counts two traits whose estimates move together exactly once.
        precision = np.linalg.pinv(matrix, hermitian=True)
        inverse_ones = precision @ ones
        information = float(ones @ inverse_ones)
        if not (math.isfinite(information) and information > 0.0):
            return undefined, precision, information
        return comparison_from_estimate(float(inverse_ones @ estimates) / information, math.sqrt(1.0 / information)), precision, information

    fixed, precision, information = generalized_mean(covariance)
    if not math.isfinite(fixed.estimate):
        return MetaAnalysis(undefined, undefined, math.nan, math.nan, math.nan, math.nan, positive)
    inverse_ones = precision @ ones
    residual_precision = precision - np.outer(inverse_ones, inverse_ones) / information
    q = float(estimates @ residual_precision @ estimates)
    degrees = count - 1
    spread = float(np.trace(residual_precision))
    tau_squared = max(0.0, (q - degrees) / spread) if spread > 0.0 else 0.0
    return MetaAnalysis(
        fixed=fixed,
        random=generalized_mean(covariance + tau_squared * np.eye(count))[0],
        heterogeneity_q=q,
        heterogeneity_p=float(stats.chi2.sf(q, degrees)) if degrees > 0 else math.nan,
        i_squared=max(0.0, (q - degrees) / q) if q > 0.0 else 0.0,
        tau_squared=tau_squared,
        positive=positive,
    )


def cross_fitted_stack(target: NDArray, covariates: NDArray, components: NDArray, groups: NDArray, splits: int, generator: np.random.Generator) -> NDArray:
    """One score from several (``components``, [components, rows]), each row's by weights that neither it nor a relative
    trained: the families in ``groups`` are dealt into ``splits`` parts at random, and a part's rows take the components'
    coefficients of the least-squares fit of ``target`` on [covariates, components] over the other parts. The covariates'
    coefficients are left out, as a genetic score is read given them. Rows with a value that is not finite get NaN."""
    components = np.atleast_2d(np.asarray(components, dtype=np.float64))
    usable = np.isfinite(target) & np.all(np.isfinite(components), axis=0) & np.all(np.isfinite(covariates), axis=1)
    stacked = np.full(target.shape[0], np.nan)
    families = np.unique(np.asarray(groups)[usable])
    part_of = dict(zip(generator.permutation(families).tolist(), (np.arange(families.shape[0]) % splits).tolist()))
    parts = np.array([part_of.get(int(group), -1) for group in np.asarray(groups).tolist()])
    for part in range(min(splits, families.shape[0])):
        scored = usable & (parts == part)
        fitted = usable & (parts != part)
        if not scored.any() or not fitted.any():
            continue
        design = np.column_stack([covariates[fitted], components[:, fitted].T])
        coefficients = np.linalg.lstsq(design, target[fitted], rcond=None)[0][covariates.shape[1] :]
        stacked[scored] = coefficients @ components[:, scored]
    return stacked


def hommel_adjusted(p_values: NDArray) -> NDArray:
    """Hommel family-wise adjusted p-values (valid under positive dependence)."""
    p_values = np.asarray(p_values, dtype=np.float64)
    count = p_values.shape[0]
    order = np.argsort(p_values)
    sorted_p = p_values[order]
    adjusted = sorted_p.copy()
    for subset_size in range(count, 1, -1):
        simes_tail = float(np.min(subset_size * sorted_p[-subset_size:] / np.arange(1, subset_size + 1)))
        adjusted[-subset_size:] = np.maximum(adjusted[-subset_size:], simes_tail)
        head = count - subset_size
        adjusted[:head] = np.maximum(adjusted[:head], np.minimum(subset_size * sorted_p[:head], simes_tail))
    adjusted = np.maximum(adjusted, sorted_p)
    result = np.empty(count)
    result[order] = np.minimum(adjusted, 1.0)
    return result
