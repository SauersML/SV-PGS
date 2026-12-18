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
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
from scipy import special, stats

from sv_pgs._typing import NDArray
from sv_pgs.covariates import column_space

CONFIDENCE_LEVEL = 0.95
"""The two-sided level of every interval the tables give."""
HALF_WIDTH = float(stats.norm.ppf((1.0 + CONFIDENCE_LEVEL) / 2.0))
"""How many standard errors a normal interval reaches to each side."""


def with_interval(estimate: float, standard_error: float) -> tuple[float, float, float, float]:
    """An estimate, its standard error, and the two ends of its normal interval."""
    return estimate, standard_error, estimate - HALF_WIDTH * standard_error, estimate + HALF_WIDTH * standard_error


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


@dataclass(frozen=True, slots=True)
class Measured:
    """An estimate and what the ``families`` it was read on (their codes, ascending) add to its error: each its share, and, of an estimate
    that is a sum of squares, each two of them the product of their shares of the root, for every (weight, shares of the root) in
    ``squares``. An R^2 with a weak score has mostly the second kind: (r + e)^2 - r^2 = 2 r e + e^2. Families are independent, so errors
    of estimates on the same people follow from both (``covariance``), and whatever is linear in estimates has the same combination
    of what they hold (``weighted_sum``)."""

    estimate: float
    families: NDArray
    shares: NDArray
    squares: tuple[tuple[float, NDArray], ...] = ()

    @property
    def standard_error(self) -> float:
        return math.sqrt(covariance((self,))[0, 0])

    @property
    def z_score(self) -> float:
        return comparison_from_estimate(self.estimate, self.standard_error).z_score

    def __sub__(self, other: Measured) -> Measured:
        return weighted_sum((self, other), (1.0, -1.0))


def weighted_sum(parts: Sequence[Measured], weights: Sequence[float] | NDArray) -> Measured:
    """The sum of ``parts``, each times its weight."""
    families = np.unique(np.concatenate([one.families for one in parts]))
    shares, squares = np.zeros(families.size), []
    for one, weight in zip(parts, weights, strict=True):
        place = np.searchsorted(families, one.families)
        shares[place] += weight * one.shares
        for factor, root in one.squares:
            squares.append((weight * factor, np.zeros(families.size)))
            squares[-1][1][place] = root
    return Measured(float(np.dot(weights, [one.estimate for one in parts])), families, shares, tuple(squares))


def covariance(parts: Sequence[Measured]) -> NDArray:
    """The covariance of the estimates of ``parts``: the products of their families' shares, and twice the squared covariance of every two
    roots, that of the squares of two normal errors."""
    families = np.unique(np.concatenate([one.families for one in parts]))
    squares = [(row, one.families, weight, root) for row, one in enumerate(parts) for weight, root in one.squares]
    shares, roots, weights = np.zeros((len(parts), families.size)), np.zeros((len(squares), families.size)), np.zeros((len(parts), len(squares)))
    for row, one in zip(shares, parts):
        row[np.searchsorted(families, one.families)] = one.shares
    for column, (row, own, weight, root) in enumerate(squares):
        roots[column, np.searchsorted(families, own)] = root
        weights[row, column] = weight
    products = 2.0 * (roots @ roots.T) ** 2
    pairs = weights @ products @ weights.T
    # Equal scores differ by nothing, but their products only to rounding: at most n eps of a sum of n terms, as in ``partial_r2s``.
    pairs[np.abs(pairs) <= families.size * np.finfo(np.float64).eps * (np.abs(weights) @ products @ np.abs(weights.T))] = 0.0
    return shares @ shares.T + pairs


def measured(estimate: float, influence: NDArray, clusters: NDArray, rank: int = 1) -> Measured:
    """``estimate`` and what each family (``clusters``) adds to its error, from its per-sample ``influence`` (summing to that error): the
    family's sum times sqrt(C / (C - 1) (n - 1) / (n - rank)) for C families and n samples. ``rank`` is the dimension of the span projected
    out of the outcome and the scores, 1 for their means alone; without it the error is too small by a factor of about
    sqrt(1 - rank / n), 0.7 for 43 people and 21 covariates. NaN with one family or no direction left."""
    families, place = np.unique(clusters, return_inverse=True)
    count, samples = families.size, influence.shape[0]
    known = count > 1 and samples > rank
    factor = math.sqrt(count / (count - 1) * (samples - 1) / (samples - rank)) if known else math.nan
    return Measured(estimate, families, factor * np.bincount(place, weights=influence))


def mean_of(values: NDArray, clusters: NDArray) -> Measured:
    """The mean of per-sample ``values``."""
    mean = float(np.mean(values))
    return measured(mean, (values - mean) / values.size, clusters)


def _binary_inputs(labels: NDArray, score: NDArray) -> tuple[NDArray, NDArray]:
    labels = np.asarray(labels, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    if labels.ndim != 1 or score.shape != labels.shape or not labels.size:
        raise ValueError("labels and scores must be nonempty, aligned one-dimensional arrays")
    if not np.all(np.isfinite(score)) or not np.all((labels == 0.0) | (labels == 1.0)):
        raise ValueError("scores must be finite and labels must be binary (0 or 1)")
    return labels, score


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
    found = []
    for score in residuals[1:]:
        correlation, influence = _correlation_influence(residuals[0], score)
        root = measured(correlation, influence / samples, clusters, rank)
        found.append(Measured(correlation**2, root.families, 2.0 * correlation * root.shares, ((1.0, root.shares),)))
    return found


def partial_r2_interval(partial_r2: Measured) -> tuple[float, float]:
    """The ends of a partial R^2's interval: those of its correlation on Fisher's scale (1921), squared, so they stay within 0
    and 1, and the lower one is 0 where the correlation may be. The correlation's error is that of the shares over 2 r. A mean over
    several folds has the ends of a normal interval, cut at 0 and 1: a score without any signal has a square above 0 in every fold, so the
    root of their mean is no correlation that could be 0."""
    if len(partial_r2.squares) > 1:
        low, high = with_interval(partial_r2.estimate, partial_r2.standard_error)[2:]
        return max(low, 0.0), min(high, 1.0)
    correlation = np.sqrt(partial_r2.estimate)
    with np.errstate(divide="ignore", invalid="ignore"):
        half = HALF_WIDTH * np.linalg.norm(partial_r2.shares) / (2.0 * correlation * (1.0 - correlation**2))
        low, high = np.tanh(np.arctanh(correlation) - half), np.tanh(np.arctanh(correlation) + half)
    return float(np.maximum(low, 0.0) ** 2), float(high**2)


def relative_gain(candidate: Measured, baseline: Measured) -> tuple[float, float, float]:
    """The candidate's estimate over the baseline's, less 1, and the ends of its interval: the ratios that the two estimates' errors don't rule
    out (Fieller 1954). NaN where the baseline's own estimate may be 0: then they rule out none."""
    squared = HALF_WIDTH**2
    (candidate_variance, shared), (_shared, baseline_variance) = covariance((candidate, baseline))
    first, second = candidate.estimate, baseline.estimate
    # (first - ratio second)^2 <= squared Var(first - ratio second), a quadratic in the ratio.
    leading, middle, last = second**2 - squared * baseline_variance, first * second - squared * shared, first**2 - squared * candidate_variance
    if not (leading > 0.0 and second > 0.0):
        return math.nan, math.nan, math.nan
    root = math.sqrt(max(middle**2 - leading * last, 0.0))
    return first / second - 1.0, (middle - root) / leading - 1.0, (middle + root) / leading - 1.0


def liability_scale(cases: float | None) -> float:
    """What takes a disease's R^2 on zeros and ones to the scale of its liability (Lee et al. 2012, Genet Epidemiol 36:214), so that it isn't small
    only because the disease is rare: P (1 - P) / phi(t)^2 for its share P of ``cases`` and the normal density phi at the threshold t that a share P of
    the people is above. 1 for a measured trait, which has no cases."""
    return 1.0 if cases is None else cases * (1.0 - cases) / stats.norm.pdf(stats.norm.isf(cases)) ** 2


def summand(partial_r2: Measured, cases: float | None) -> Measured:
    """A trait's partial R^2 as a sum over traits takes it, on the ``liability_scale`` and less the variance of its correlation: a square is too large by
    that on average, and over many traits these excesses would add up."""
    excess = sum(weight * float(root @ root) for weight, root in partial_r2.squares)
    return weighted_sum((replace(partial_r2, estimate=partial_r2.estimate - excess),), (liability_scale(cases),))


def correlation_of(square: Measured) -> Measured:
    """The correlation, with its sign, whose square is ``square``, also a scaled one or one less its excess (``summand``): what a family adds to the
    square's error is 2 r times what it adds to the root's. NaN for a score that varies in nobody."""
    ((weight, root),) = square.squares
    size = float(root @ root)
    return Measured(float(square.shares @ root) / (2.0 * weight * size) if size > 0.0 else math.nan, square.families, root)


def residualized(values: NDArray, covariates: NDArray) -> NDArray:
    """``values`` less their least-squares projection on ``covariates``."""
    return values - covariates @ np.linalg.lstsq(covariates, values, rcond=None)[0]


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


def auc(labels: NDArray, score: NDArray, clusters: NDArray) -> Measured:
    """The AUC of ``score``. Each case's and each control's share of its error is its centred component over their number, as DeLong's
    variance has it, and summed within each family, so that related cases and controls count together."""
    components = auc_components(labels, score)
    positive = np.asarray(labels) == 1
    influence = np.empty(positive.shape[0])
    for members, values in ((positive, components.positive), (~positive, components.negative)):
        influence[members] = (values - values.mean()) / values.size
    return measured(components.auc, influence, clusters)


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
