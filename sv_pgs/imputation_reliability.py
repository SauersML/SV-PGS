"""How a measured genotype column enters the prior: its unit and its reliability, once.

The effect b_j of one unit of the true genotype G_j, an ALT allele or a copy, has the prior variance tau_j^2. The fit sees the
stored column D_j standardized, and D_j is a calibrated mean of G_j (``measurement_model`` makes it one). So the standardized
column's coefficient is beta_j = sd(D_j) b_j, with

    Var(beta_j) = Var(D_j) tau_j^2 = r_j^2 Var(G_j) tau_j^2,   r_j^2 = Corr(G_j, D_j)^2 = Var(D_j) / Var(G_j).

Var(D_j) already carries the lost information: a further log r_j^2 in the prior would shrink a poorly measured column twice.
r_j^2 enters only through Var(G_j) = Var(D_j) / r_j^2, the argument of the prior's frequency function."""

from __future__ import annotations

import numpy as np

from sv_pgs._typing import F64Array, NDArray


def checked_log_reliability(values: NDArray, source: str) -> F64Array:
    """The records' log r^2, each at most 0: -inf where the stored column says nothing about the genotype, and the fit leaves the
    record out. Anything else is refused. The fit selects by finiteness, so a NaN would pass for such a record."""
    offsets = np.asarray(values, dtype=np.float64)
    invalid = ~(offsets <= 0.0)
    if invalid.any():
        first = int(np.flatnonzero(invalid)[0])
        raise ValueError(
            f"{source}: every record's log reliability must be <= 0, a log r^2 with r^2 in [0, 1]; "
            f"record {first} has {offsets[first]} ({int(invalid.sum())} of {offsets.size} records)"
        )
    return offsets


def standardized_terms(code_scales: NDArray, codes_per_unit: NDArray, log_reliability: NDArray) -> tuple[F64Array, F64Array]:
    """(offset, log Var(G)) of the prior's columns from their training code SDs, codes per raw unit and log r^2.

    The offset is log Var(D_j) less its largest over the columns: a constant shift of every column's log prior variance,
    which the class densities' common location carries, so every offset stays at or below 0."""
    scales = np.asarray(code_scales, dtype=np.float64) / codes_per_unit
    if not np.all(scales > 0.0):
        raise ValueError("every member needs a positive training spread")
    log_variance = 2.0 * np.log(scales)
    return log_variance - np.max(log_variance, initial=-np.inf), log_variance - log_reliability
