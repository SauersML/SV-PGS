"""The measurement model: from each stored imputed column to its true genotype.

The fit sees a stored column D in place of the genotype G, and E[y | D] carries b E[G | D]. So a column enters the
fit as its calibrated form D*, with Cov(G, D*) = Var(D*): the effect of a unit of D* is then the effect b of an allele,
and the information the measurement lost is already in Var(D*) = r^2 Var(G), once
(``imputation_reliability``). A posterior-mean dosage is calibrated as it stands. A confident draw is
not: it keeps the genotype's variance, and the slope of G on it is about sqrt(r^2).

Calibration pairs, samples that carry both a stored column D and a truth T of the same genotype, whose error is
independent of D, give per record:

1. The recalibration scale kappa_j = Cov(G, D_j) / Var(D_j), so that D*_j = mu_j + kappa_j (D_j - mu_j) is calibrated.
   For a truth with E[T | G] = G, Cov(T, D) = Cov(G, D): the truth's own error attenuates its correlation with D, not
   its regression on D. A record's own estimate is noisy (a rare record's few carriers can fit exactly by chance), so
   records are pooled within a stratum (``pooled_calibration``).
2. The residual variance v_j = E[(G - D*_j)^2] = Var(G_j) - Var(D*_j) and the reliability
   r^2_j = Var(D*_j) / (Var(D*_j) + v_j), with Var(G_j) = V_j / s_j from the share s = Var(D) / Var(G) pooled over the
   stratum. Var(G_j) is at most m_j (2 - m_j), the largest variance of an ALT count of mean m_j: for a record unlike the
   stratum's others, such as one that hardly varies in this group, the pooled share can come out near 0 or below.

Where a stratum has no calibration pair that varies, or there are none at all, a column is taken as the calibrated mean
it claims to be: scale 1, the imputation's own reported r^2, and v = Var(D) (1 - r^2) / r^2. The model's certificate
counts those records and the log says so.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields
import json
from pathlib import Path

import numpy as np

from sv_pgs._typing import F64Array, I64Array, NDArray
from sv_pgs.progress import log
from sv_pgs.sample_ids import ResearchId


@dataclass(frozen=True)
class CalibrationMoments:
    """Per-record central moments over the calibration pairs observed in both D and T (1/n normalized).

    With w = D - Dbar and u = T - Tbar over a record's pairs: the variances and covariance, and the fourth-order
    products E[w^4], E[w^3 u] and E[w^2 u^2] that give each slope its heteroscedasticity-robust sampling variance. A
    record with no pairs has count 0 and zero moments. A pass over the store may split the records into chunks
    (``concatenate_calibration_moments``) but not the pairs.
    """

    pair_counts: I64Array
    dosage_variance: F64Array
    truth_variance: F64Array
    covariance: F64Array
    dosage_fourth: F64Array
    dosage_cubed_truth: F64Array
    dosage_squared_truth_squared: F64Array

    def subset(self, records: NDArray) -> CalibrationMoments:
        return CalibrationMoments(*(getattr(self, field.name)[records] for field in fields(self)))


def calibration_moments(dosage: NDArray, truth: NDArray) -> CalibrationMoments:
    """Moments of (D, T) per record, from arrays of shape [records, samples] with NaN for a missing value."""
    dosage_values = np.asarray(dosage, dtype=np.float64)
    truth_values = np.asarray(truth, dtype=np.float64)
    if dosage_values.ndim != 2 or dosage_values.shape != truth_values.shape:
        raise ValueError("calibration_moments needs dosage and truth of the same shape [records, samples].")
    observed = np.isfinite(dosage_values) & np.isfinite(truth_values)
    counts = observed.sum(axis=1)
    divisor = np.maximum(counts, 1)

    def centred(values: F64Array) -> F64Array:
        mean = np.where(observed, values, 0.0).sum(axis=1) / divisor
        return np.where(observed, values - mean[:, None], 0.0)

    w, u = centred(dosage_values), centred(truth_values)
    w_squared = w**2
    products = (w_squared, u**2, w * u, w_squared**2, w_squared * w * u, w_squared * u**2)
    return CalibrationMoments(counts.astype(np.int64), *(product.sum(axis=1) / divisor for product in products))


def concatenate_calibration_moments(parts: Sequence[CalibrationMoments]) -> CalibrationMoments:
    """The moments of consecutive record chunks, joined in record order."""
    return CalibrationMoments(*(np.concatenate([getattr(part, field.name) for part in parts]) for field in fields(CalibrationMoments)))


def pooled_ratio(numerator: F64Array, denominator: F64Array, design: F64Array) -> F64Array:
    """Per record of a stratum, the ratio of two sums over its pairs, linear in the record's design row x_j and fitted by
    least squares over all the stratum's pairs: sum_j N_j x_j = sum_j D_j x_j x_j' beta (the minimum-norm solution, so
    the fitted values are unique even for a rank-deficient design). A record whose own denominator is 0, such as a rare
    one without a carrier in the truth, still counts by its numerator."""
    positive = denominator > 0.0
    root = np.sqrt(denominator[positive])
    rows = root[:, None] * design[positive]
    # rows' target = X'N over every record. Solved from the rows, since X'DX would square the design's condition number.
    target = numerator[positive] / root + np.linalg.lstsq(rows.T, design[~positive].T @ numerator[~positive], rcond=None)[0]
    return design @ np.linalg.lstsq(rows, target, rcond=None)[0]


def pooled_calibration(moments: CalibrationMoments, design: F64Array) -> tuple[F64Array, float]:
    """One stratum's scale kappa_j per record, and the variance tau^2 of kappa_j between its records about the pooled
    fit kappa(x_j) (``pooled_ratio``).

    A record's own slope kappa_hat_j = S_DT,j / S_DD,j has the heteroscedasticity-robust
    sampling variance n_j / S_DD,j with n_j = sum_i w_i^2 e_i^2 / S_DD,j and the residual e = u - kappa(x_j) w taken at
    the pooled slope: a draw-type column's residual grows with |w|, which a homoscedastic variance misses. A sparse
    record's n_j is its one or two carriers' own squared departures, so a weight made of it trusts the carriers that
    agree with the pooled slope and doubts the others. The stratum's records share the mean n of their n_j instead, and a
    record's posterior mean under kappa_j ~ N(kappa(x_j), tau^2) is
    kappa(x_j) + tau^2 / (tau^2 + n / S_DD,j) (kappa_hat_j - kappa(x_j)).

    Everything is weighed by dosage energy S_DD, the metric in which a scale error costs: sum_j V_j (kappa_j -
    kappa_j^true)^2. A normal likelihood would let a sparse record whose one carrier sits at a tiny dosage (slope 127)
    inflate tau^2; its energy is tiny, so here it cannot. The residual at the pooled slope holds the record's own
    departure d_j = kappa_j - kappa(x_j) too, e = noise + d_j w, so
        E[S_DD,j (kappa_hat_j - kappa(x_j))^2 - n_j] = tau^2 (S_DD,j - sum_i w_i^4 / S_DD,j),
    which for a record with c equal carriers is tau^2 S_DD,j (1 - 1/c): tau^2 is the ratio of the two sides' sums,
    projected to 0 when negative. Cov(G, D) >= 0 for any mixture of posterior means and draws, so a negative posterior
    mean is projected to 0: that column carries no signal.
    """
    energy = moments.pair_counts * moments.dosage_variance
    informative = energy > 0.0
    own = moments.subset(informative)
    scales = pooled_ratio(moments.pair_counts * moments.covariance, energy, design)
    energy = energy[informative]
    prior = scales[informative]
    departure = own.covariance / own.dosage_variance - prior
    products = own.dosage_squared_truth_squared - 2.0 * prior * own.dosage_cubed_truth + prior**2 * own.dosage_fourth
    noise = float(np.mean(np.maximum(products, 0.0) / own.dosage_variance))
    spread = float(np.sum(energy - own.dosage_fourth / own.dosage_variance))
    between = max(float(np.sum(energy * departure**2 - noise)) / spread, 0.0) if spread > 0.0 else 0.0
    # A stratum whose pooled model leaves no residual keeps every informative slope, which is then exact.
    scales[informative] += departure * (between * energy / (between * energy + noise) if noise > 0.0 else 1.0)
    return np.maximum(scales, 0.0), between


@dataclass(frozen=True)
class CalibrationPairs:
    """The samples carrying both a stored column and a truth genotype, and their per-record moments (store record order).

    The truth must be an orthogonal call whose error is independent of the stored column given the genotype, with
    E[T | G] = G: a long-read or other independent genotyping, never the imputation itself. A truth that misclassifies
    attenuates kappa by its own slope Cov(T, G) / Var(G), which no second moment of such truths can identify, so the
    truth source is the user's stated input.
    """

    sample_ids: tuple[ResearchId, ...]
    moments: CalibrationMoments

    def __post_init__(self) -> None:
        if not all(isinstance(sample, ResearchId) for sample in self.sample_ids):
            raise TypeError("CalibrationPairs needs typed ResearchIds for its samples.")
        if len(set(self.sample_ids)) != len(self.sample_ids):
            raise ValueError("CalibrationPairs has a repeated research ID.")
        if np.any(self.moments.pair_counts > len(self.sample_ids)):
            raise ValueError("CalibrationPairs has a record with more pairs than calibration samples.")


@dataclass(frozen=True)
class MeasurementModel:
    """Per store record, the scale kappa its codes are still to be multiplied by, the residual variance
    v_j = E[(G - D*_j)^2] and log r^2 (-inf for a column that carries no signal, which the fit leaves out), and the
    account of what was calibrated."""

    scales: F64Array
    residual_variance: F64Array
    log_reliability: F64Array
    certificate: dict[str, object]

    def save(self, path: str | Path) -> None:
        """Write the model as one npz (no pickled objects), readable by ``MeasurementModel.load``."""
        np.savez(
            Path(path), scales=self.scales, residual_variance=self.residual_variance, log_reliability=self.log_reliability,
            certificate=np.array(json.dumps(self.certificate, sort_keys=True)),
        )

    @classmethod
    def load(cls, path: str | Path) -> MeasurementModel:
        with np.load(Path(path), allow_pickle=False) as archive:
            return cls(archive["scales"], archive["residual_variance"], archive["log_reliability"], json.loads(str(archive["certificate"])))


def _log_signal_share(signal: F64Array, residual: F64Array) -> F64Array:
    """log(signal / (signal + residual)), -inf where there is no signal."""
    share = np.full(signal.shape, -np.inf)
    present = signal > 0.0
    share[present] = np.log(signal[present]) - np.log(signal[present] + residual[present])
    return share


def fit_measurement_model(
    calibration: CalibrationPairs | None, cohort_dosage_mean: NDArray, cohort_dosage_variance: NDArray, strata: NDArray,
    reported_reliability: NDArray,
) -> MeasurementModel:
    """One ancestry group's measurement model for every stored record.

    ``cohort_dosage_mean`` and ``cohort_dosage_variance`` are each stored column's moments in the fitted cohort (ALT counts
    where there are calibration pairs, which alone use the mean), ``strata`` each record's pooling stratum (its variant
    class), and ``reported_reliability`` the imputation's own r^2 per record (INFO or DR2). Within
    a stratum kappa is pooled on the design [1, r^2_reported, log V], because the slope depends on both, for every record
    that varies in the cohort: one without a carrier among the pairs takes the pooled fit's value. The share
    Var(D) / Var(G) is pooled on the same design: it is r^2 for a posterior mean and 1 for a draw, so it is linear in r^2
    for any mixture of the two, which its inverse is not.
    """
    mean = np.asarray(cohort_dosage_mean, dtype=np.float64)
    variance = np.asarray(cohort_dosage_variance, dtype=np.float64)
    labels = np.asarray(strata)
    reported = np.asarray(reported_reliability, dtype=np.float64)
    if variance.ndim != 1 or np.any(variance < 0.0) or not mean.shape == labels.shape == reported.shape == variance.shape:
        raise ValueError("fit_measurement_model needs one cohort mean, nonnegative variance, stratum and reported_reliability per record.")
    undefined = ~((reported >= 0.0) & (reported <= 1.0))
    if np.any(undefined):
        raise ValueError(f"reported_reliability needs one r^2 in [0, 1] per record; {int(undefined.sum())} are outside it or undefined.")
    varying = variance > 0.0
    scales = np.ones_like(variance)
    residual = np.zeros_like(variance)
    with np.errstate(divide="ignore"):
        residual[varying] = variance[varying] * (1.0 - reported[varying]) / reported[varying]
    calibrated = np.zeros(variance.shape, dtype=bool)
    if calibration is not None:
        if calibration.moments.pair_counts.shape != variance.shape:
            raise ValueError("the calibration pairs and the cohort variances need the same records.")
        for stratum in np.unique(labels[varying & (calibration.moments.dosage_variance > 0.0)]):
            members = varying & (labels == stratum)
            r2, own = reported[members], calibration.moments.subset(members)
            design = np.column_stack([np.ones(r2.shape[0]), r2, np.log(variance[members])])
            scales[members], _between = pooled_calibration(own, design)
            share = pooled_ratio(own.pair_counts * own.dosage_variance, own.pair_counts * own.truth_variance, design)
            inverse = np.divide(1.0, share, out=np.full_like(share, np.inf), where=share > 0.0)
            # A truth that is not exact adds its error variance to Var(G), so v bounds the residual from above.
            genotype_variance = np.minimum(variance[members] * inverse, mean[members] * (2.0 - mean[members]))
            residual[members] = np.maximum(genotype_variance - scales[members] ** 2 * variance[members], 0.0)
            calibrated |= members
    counts = {
        "calibration_samples": 0 if calibration is None else len(calibration.sample_ids),
        "calibrated_records": int(calibrated.sum()),
        "uncalibrated_records": int((varying & ~calibrated).sum()),
        "records_without_cohort_variation": int((~varying).sum()),
    }
    certificate: dict[str, object] = {
        **counts,
        "recalibration": (
            f"applied to {counts['calibrated_records']} records: kappa pooled by stratum on [1, reported r^2, log V] from the calibration "
            f"pairs; not applied to {counts['uncalibrated_records']} records with no varying pair in their stratum"
        ),
        "reliability_source": (
            f"calibration pairs for {counts['calibrated_records']} records; the imputation's reported r^2 (biased for draw-type columns) for "
            f"{counts['uncalibrated_records']} records; -inf (no cohort variation) for {counts['records_without_cohort_variation']} records"
        ),
    }
    for key in ("recalibration", "reliability_source"):
        log(f"measurement model: {key}: {certificate[key]}")
    return MeasurementModel(scales, residual, _log_signal_share(scales**2 * variance, residual), certificate)


def pooled_measurement_model(
    models: Sequence[MeasurementModel], cohort_dosage_mean: NDArray, cohort_dosage_variance: NDArray, group_counts: NDArray
) -> MeasurementModel:
    """The one model the fit uses over store records, from one model per ancestry group.

    Each group's kappa is applied in the store, so the fit's columns are D* and the pooled ``scales`` are 1.
    ``cohort_dosage_mean`` and ``cohort_dosage_variance`` are [records, groups], the stored (uncalibrated) columns'
    moments in each group's fitted samples, and ``group_counts`` the fitted samples per group. Each recalibration keeps
    its group's mean, so with w_g = n_g / n, D*'s cohort variance is sum_g w_g (kappa_g^2 V_g + (mu_g - mu)^2), its
    residual variance sum_g w_g v_g, and r^2 the first's share of their sum. A group with no fitted samples contributes
    nothing.
    """
    counts = np.asarray(group_counts, dtype=np.float64)
    means = np.asarray(cohort_dosage_mean, dtype=np.float64)
    variances = np.asarray(cohort_dosage_variance, dtype=np.float64)
    scales = np.column_stack([model.scales for model in models])
    residuals = np.column_stack([model.residual_variance for model in models])
    if means.shape != scales.shape or variances.shape != scales.shape or counts.shape != (scales.shape[1],):
        raise ValueError("pooled_measurement_model needs [records, groups] moments and one count per model.")
    fitted = counts > 0.0
    if not np.any(fitted):
        raise ValueError("pooled_measurement_model needs at least one fitted sample.")
    weights = counts[fitted] / counts.sum()
    centre = means[:, fitted] @ weights
    signal = (scales**2 * variances + (means - centre[:, None]) ** 2)[:, fitted] @ weights
    residual = residuals[:, fitted] @ weights
    certificate: dict[str, object] = {
        "groups": [model.certificate for model in models],
        "group_counts": [int(count) for count in counts],
        "scales": "kappa applied per ancestry group in the store; the fit's columns are D*",
        "reliability_source": "each group's model, pooled over the fitted cohort's groups",
    }
    return MeasurementModel(np.ones(scales.shape[0]), residual, _log_signal_share(signal, residual), certificate)
