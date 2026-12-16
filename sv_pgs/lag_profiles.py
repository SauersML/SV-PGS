"""Each LD block's lag profile: the excess r^2 of its pairs (r^2 less its null expectation 1/n) summed by how far apart
they are, which sets the block's LD extent (``extent_from_profile``) for the summary band (``gram_space.summary_band``).
Stage 0 sums it as it projects each block (``genotype_statistics._project_block``)."""
from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from sv_pgs.genotype_buffers import _HOST_PANEL

LAG_PROFILE_ROWS = _HOST_PANEL
"""The most rows of a block summed in one step of its lag profile (``lag_excess_rows``): Stage 0's projection panels
(``genotype_buffers._HOST_PANEL``)."""


def lag_excess_rows(stored: Any, diagonal: Any, first: int, last: int, sample_count: int, array_module: Any = np) -> Any:
    """Rows ``first`` to ``last`` of one block's stored float32 Gram (``stored``, on ``array_module``) as their part of
    the block's lag profile: the excess r^2 of their pairs, r^2 less its null expectation 1/n, summed by lag (one entry
    per lag, the block's width of them). ``diagonal`` is the Gram's diagonal in float64. In place, with no masks, in
    two arrays of the rows' shape: their excess r^2 in float64, and the diagonals' products and then, over the same
    bytes, the pairs' lags."""
    xp = array_module
    width = int(stored.shape[1])
    squared = xp.asarray(stored[first:last], dtype=xp.float64)
    squared *= squared
    products = xp.empty(squared.shape, dtype=xp.float64)
    xp.multiply(diagonal[first:last, None], diagonal[None, :], out=products)
    squared /= products
    squared -= 1.0 / sample_count
    lags = products.view(xp.int64)
    xp.subtract(xp.arange(width)[None, :], xp.arange(first, last)[:, None], out=lags)
    xp.abs(lags, out=lags)
    return xp.bincount(lags.ravel(), weights=squared.ravel(), minlength=width)[:width]


def lag_profile(parts: Any, width: int, array_module: Any = np) -> NDArray[np.float64]:
    """One block's lag excess from its row chunks' parts (``lag_excess_rows``), summed in row order, with lag 0, which
    is no pair (its terms are the diagonal's own r^2 = 1), at zero; on the host."""
    excess = array_module.zeros(width)
    for part in parts:
        excess += part
    excess = excess.get() if hasattr(excess, "get") else np.asarray(excess)
    if width:
        excess[0] = 0.0
    return excess


def lag_pairs(width: int, length: int) -> NDArray[np.float64]:
    """A block of ``width`` columns' ordered pairs by lag, ``length`` lags of them: 2 (w - d) at lag d, none at lag 0."""
    pairs = np.maximum(2.0 * (width - np.arange(length)), 0.0)
    pairs[:1] = 0.0
    return pairs


def extent_from_profile(
    excess: NDArray[np.float64], pairs: NDArray[np.float64], sample_count: int, variants: int, level: float, null_scale: float = 1.0,
) -> int:
    """The LD extent of one lag profile (summed over a region's ``variants`` variants): the smallest
    lag w whose tail excess, the summed excess r^2 over the pairs more than w apart, is not significantly positive:
    at most z times its null standard deviation, z the standard normal's upper 1 - ``level`` / L quantile over the L
    lags tested (family-wise ``level``, Bonferroni over the lags; the tail sums are nested, so this is conservative).
    Under no LD beyond w, r^2 of a far pair has mean 1/n and, by Wick's theorem, Cov(r_ij^2, r_kl^2) =
    2 rho_ik^2 rho_jl^2 / n^2 to leading order, so the sum over N(w) pairs has variance 2 N(w) l^2 / n^2 with l the
    region's mean LD score (1 + its summed excess over its variants): the near LD each variant carries makes neighbouring
    far pairs' r^2 move together (independent columns, l = 1, give 2 N / n^2). At least 1; the profile's length where
    no lag qualifies.

    ``null_scale`` kappa is the unlinked pairs' own mean r^2 n (1: chance alone). A cohort pooled over ancestry groups
    has kappa above 1 at every distance, the groups' genotype variances differing and co-varying across variants.
    Against 1/n, N pairs at kappa/n exceed any z sqrt(2N)/n once N is a few hundred, and the extent would reach every
    block's edge. So a far pair's null is kappa/n: its mean r^2 and its standard
    deviation (a scaled chi-square(1)) are kappa times chance's, and the excess is read against it."""
    kappa = float(null_scale)
    excess = np.asarray(excess, dtype=np.float64) - (kappa - 1.0) * np.asarray(pairs, dtype=np.float64) / sample_count
    tail_excess = np.cumsum(excess[::-1])[::-1]
    tail_pairs = np.cumsum(np.asarray(pairs, dtype=np.float64)[::-1])[::-1]
    score = 1.0 + max(float(excess.sum()), 0.0) / max(int(variants), 1)
    lags = max(int(np.count_nonzero(tail_pairs > 0.0)), 1)
    quantile = float(norm.isf(float(level) / lags))
    resolved = tail_excess <= quantile * np.sqrt(2.0 * tail_pairs) * score * kappa / sample_count
    return max(1, int(np.argmax(resolved))) if resolved.any() else int(np.asarray(excess).shape[0])


def certificate_level(draw_count: int) -> float:
    """The certificate's family-wise error probability: 1/K for a scorer of K posterior draws.

    The scorer resolves posterior probabilities only to 1/K: an event rarer than that is, on average, absent from
    its K draws. The engine sets every numerical tolerance to what the K draws cannot see, and this is the same
    rule applied to the certificate's chance of letting a bad block through.
    """
    return 1.0 / draw_count
