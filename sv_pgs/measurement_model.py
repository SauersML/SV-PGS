"""The measurement model: from each stored imputed column D to its true genotype G, one ancestry group at a time.

The fit takes D* = mu + kappa (D - mu) with kappa = Cov(G, D) / Var(D), so that Cov(G, D*) = Var(D*) and the effect of a unit of
D* is an allele's. A posterior mean is calibrated as it stands (kappa 1), a confident draw is not (kappa about sqrt(r^2)).

People with both D and a truth T, whose error is independent of D, give kappa = Cov(T, D) / Var(D) and the share
s = Var(D) / Var(G), and with them the residual variance and the reliability of every record:

    v = Var(D) / s - Var(D*),   r^2 = Var(D*) / (Var(D*) + v).

A rare record's few carriers can fit exactly by chance, so kappa and s are pooled over a stratum's records. A stratum without such
people is taken as the calibrated mean it claims to be: kappa 1, the reported r^2 and v = Var(D) (1 - r^2) / r^2."""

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
    """Per record, the central moments of w = D - mean and u = T - mean over the people observed in both (divided by their number; all
    0 without any). The fourth-order ones, E[w^4], E[w^3 u] and E[w^2 u^2], give a slope's sampling variance where the residual
    grows with |w|. A pass may split the records (``concatenate_calibration_moments``), not the people."""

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
    """One stratum's scale of each record, and tau^2, the variance of the scales about the pooled fit k_j (``pooled_ratio``).

    With S_j = sum_i w_i^2, a record's own slope has the sampling variance n / S_j and is drawn to the pooled fit as a normal mean,
        k_j + tau^2 / (tau^2 + n / S_j) (own slope - k_j),   sum_j [S_j (own slope - k_j)^2 - n] = tau^2 sum_j (S_j - sum_i w_i^4 / S_j),
    and is at least 0, as Cov(G, D) is. Records count by S_j, by which a wrong scale costs, so a slope from one tiny dosage hardly does."""
    energy = moments.pair_counts * moments.dosage_variance
    informative = energy > 0.0
    own = moments.subset(informative)
    scales = pooled_ratio(moments.pair_counts * moments.covariance, energy, design)
    energy = energy[informative]
    prior = scales[informative]
    departure = own.covariance / own.dosage_variance - prior
    products = own.dosage_squared_truth_squared - 2.0 * prior * own.dosage_cubed_truth + prior**2 * own.dosage_fourth
    # One for the stratum: a sparse record's own comes from its one or two carriers, and would trust those that agree with the fit.
    noise = float(np.mean(np.maximum(products, 0.0) / own.dosage_variance))
    spread = float(np.sum(energy - own.dosage_fourth / own.dosage_variance))
    between = max(float(np.sum(energy * departure**2 - noise)) / spread, 0.0) if spread > 0.0 else 0.0
    # A stratum whose pooled model leaves no residual keeps every informative slope, which is then exact.
    scales[informative] += departure * (between * energy / (between * energy + noise) if noise > 0.0 else 1.0)
    return np.maximum(scales, 0.0), between


@dataclass(frozen=True)
class CalibrationPairs:
    """The people with both a stored column and a truth genotype, and their moments per record in store order. The truth has to be an
    independent call with E[T | G] = G, such as a long read's, never the imputation itself. One that misclassifies shrinks kappa by
    its own slope Cov(T, G) / Var(G), which nothing here can show."""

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
    """One ancestry group's measurement model of every stored record, from the columns' means and variances in the fitted cohort, each
    record's stratum (its variant class) and its reported r^2. Every record that varies in the cohort takes part, also without a
    carrier among the calibration people. kappa and Var(D) / Var(G) are pooled on [1, reported r^2, log Var(D)]: the share is r^2 for
    a posterior mean and 1 for a draw, so linear in r^2 for any mixture of the two, which its inverse is not."""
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
            # A truth that is not exact adds its error variance to Var(G), so v bounds the residual from above. An ALT count varies by at
            # most mean (2 - mean): the pooled share of a record unlike its stratum's others can come out near 0.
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
    """The fit's one model over all ancestry groups, from each group's model and its columns' moments [records, groups]. The store holds
    D* already, so ``scales`` are 1. With w_g the groups' shares of the fitted people,
        Var(D*) = sum_g w_g (kappa_g^2 V_g + (mu_g - mu)^2),   v = sum_g w_g v_g."""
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
