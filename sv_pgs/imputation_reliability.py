"""How a measured genotype column enters the prior: its unit and its reliability, once.

The prior is stated in raw units. The effect b_j of one unit of the true genotype G_j (one ALT allele, or one copy of a
copy-number record) has prior variance tau_j^2 = e^(t + a_j), a draw t of the class's mixing density and a_j the learned
log-variance terms (the frequency function h(log Var G_j), the annotation smooths). The fit sees the column standardized,
x_j = (D_j - mean) / sd(D_j), with D_j the stored value in raw units. Every stored column is a calibrated conditional
mean, D = E[G | O] for the evidence O: a GLIMPSE2 or Beagle DS, a hard call, or the measurement step's recalibrated D*
(``measurement_model``, which is where a column that is not calibrated takes its slope Cov(G, D) / Var(D)). So
E[y | D] carries b_j per unit of D_j, the coefficient on x_j is beta_j = sd(D_j) b_j, and

    Var(beta_j) = Var(D_j) tau_j^2 = r_j^2 Var(G_j) tau_j^2,   r_j^2 = Corr(G_j, D_j)^2 = Var(D_j) / Var(G_j).

The reduced variance Var(D_j) already carries the lost information: a prior offset of log r^2 beside log Var(D) would
shrink a poorly measured column twice (Var(beta) = r^4 Var(G) tau^2). The reliability enters through the true genotype's
variance Var(G_j) = Var(D_j) / r_j^2, the frequency function's argument, and nowhere else.

Measured on bench-real's Beagle-imputed SV overlay (chr16, 637 varying records, the panel's calls as truth [real
genotypes]): the target log(Corr^2 Var G) regressed on log Var(D) and log DR2 has coefficients 0.97 and -1.55: the offset
log Var(D) tracks it (RMS error 1.07 in log variance), the doubly counted log DR2 + log Var(D) does not (1.44).
Var(D) / DR2 estimates Var(G) with median log error -0.03 (RMS 1.21).
"""

from __future__ import annotations

import numpy as np

from sv_pgs._typing import F64Array, NDArray


def checked_log_reliability(values: NDArray, source: str) -> F64Array:
    """The records' log reliabilities log r^2, against the one contract every source of them meets.

    r^2 is in [0, 1], so the value is at most 0, and -inf is the record whose stored column carries no information about
    its genotype: its effect is exactly zero, and the fit leaves it out. Anything else is corrupt metadata and raises
    here. A nan would be dropped by candidate selection, which tests offsets for finiteness, so a record with unreadable
    metadata would pass for one that was measured and found empty.
    """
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
