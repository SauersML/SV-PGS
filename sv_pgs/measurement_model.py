"""The measurement model: how much of its true genotype's variance each stored column holds.

The fit sees a stored column D in place of the genotype G, and E[y | D] carries b E[G | D]. Every column is taken as the
calibrated mean it claims to be, D = E[G | O] for the evidence O: a posterior-mean dosage, or a call. Then
Cov(G, D) = Var(D): the effect of a unit of D is the effect b of an allele, and the information the measurement lost is
already in Var(D) = r^2 Var(G), once (``imputation_reliability``). What is left to say of a column is the r^2 its
imputation or call set reports for it, and with it the residual variance v = E[(G - D)^2] = Var(D) (1 - r^2) / r^2.

Nothing here tests that claim. A confident draw breaks it: it keeps the genotype's variance, the slope of G on it is about
sqrt(r^2), and an effect fitted on it is too small by that factor.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from sv_pgs._typing import F64Array, NDArray
from sv_pgs.progress import log


@dataclass(frozen=True)
class MeasurementModel:
    """Per store record, the residual variance v_j = E[(G - D_j)^2] and log r^2 (-inf for a column that carries no signal,
    which the fit leaves out), and the account of where they come from."""

    residual_variance: F64Array
    log_reliability: F64Array
    certificate: dict[str, object]

    def save(self, path: str | Path) -> None:
        """Write the model as one npz (no pickled objects), readable by ``MeasurementModel.load``."""
        np.savez(
            Path(path), residual_variance=self.residual_variance, log_reliability=self.log_reliability,
            certificate=np.array(json.dumps(self.certificate, sort_keys=True)),
        )

    @classmethod
    def load(cls, path: str | Path) -> MeasurementModel:
        with np.load(Path(path), allow_pickle=False) as archive:
            return cls(archive["residual_variance"], archive["log_reliability"], json.loads(str(archive["certificate"])))


def _log_signal_share(signal: F64Array, residual: F64Array) -> F64Array:
    """log(signal / (signal + residual)), -inf where there is no signal."""
    share = np.full(signal.shape, -np.inf)
    present = signal > 0.0
    share[present] = np.log(signal[present]) - np.log(signal[present] + residual[present])
    return share


def group_measurement_model(cohort_dosage_variance: NDArray, reported_reliability: NDArray) -> MeasurementModel:
    """One ancestry group's measurement model for every stored record, from each column's variance over the group's fitted
    samples and the r^2 reported for it (an imputation's INFO or DR2, or a call set's own)."""
    variance = np.asarray(cohort_dosage_variance, dtype=np.float64)
    reported = np.asarray(reported_reliability, dtype=np.float64)
    if variance.ndim != 1 or np.any(variance < 0.0) or reported.shape != variance.shape:
        raise ValueError("group_measurement_model needs one nonnegative cohort variance and one reported_reliability per record.")
    undefined = ~((reported >= 0.0) & (reported <= 1.0))
    if np.any(undefined):
        raise ValueError(f"reported_reliability needs one r^2 in [0, 1] per record; {int(undefined.sum())} are outside it or undefined.")
    varying = variance > 0.0
    residual = np.zeros_like(variance)
    with np.errstate(divide="ignore"):
        residual[varying] = variance[varying] * (1.0 - reported[varying]) / reported[varying]
    fixed = int((~varying).sum())
    certificate: dict[str, object] = {
        "records_without_cohort_variation": fixed,
        "reliability_source": f"the reported r^2 for {variance.shape[0] - fixed} records; -inf (no cohort variation) for {fixed} records",
    }
    log(f"measurement model: reliability_source: {certificate['reliability_source']}")
    return MeasurementModel(residual, _log_signal_share(variance, residual), certificate)


def pooled_measurement_model(
    models: Sequence[MeasurementModel], cohort_dosage_mean: NDArray, cohort_dosage_variance: NDArray, group_counts: NDArray
) -> MeasurementModel:
    """The one model the fit uses over store records, from one model per ancestry group.

    ``cohort_dosage_mean`` and ``cohort_dosage_variance`` are [records, groups], the stored columns' moments in each
    group's fitted samples, and ``group_counts`` the fitted samples per group. With w_g = n_g / n, a column's cohort
    variance is sum_g w_g (V_g + (mu_g - mu)^2), its residual variance sum_g w_g v_g, and r^2 the first's share of their
    sum. A group with no fitted samples contributes nothing.
    """
    counts = np.asarray(group_counts, dtype=np.float64)
    means = np.asarray(cohort_dosage_mean, dtype=np.float64)
    variances = np.asarray(cohort_dosage_variance, dtype=np.float64)
    residuals = np.column_stack([model.residual_variance for model in models])
    if means.shape != residuals.shape or variances.shape != residuals.shape or counts.shape != (residuals.shape[1],):
        raise ValueError("pooled_measurement_model needs [records, groups] moments and one count per model.")
    fitted = counts > 0.0
    if not np.any(fitted):
        raise ValueError("pooled_measurement_model needs at least one fitted sample.")
    weights = counts[fitted] / counts.sum()
    centre = means[:, fitted] @ weights
    signal = (variances + (means - centre[:, None]) ** 2)[:, fitted] @ weights
    residual = residuals[:, fitted] @ weights
    certificate: dict[str, object] = {
        "groups": [model.certificate for model in models],
        "group_counts": [int(count) for count in counts],
        "reliability_source": "each group's model, pooled over the fitted cohort's groups",
    }
    return MeasurementModel(residual, _log_signal_share(signal, residual), certificate)
