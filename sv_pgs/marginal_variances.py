"""Stage 0's Grams by LD block, how far their LD reaches, and what the dual solver keeps of a refresh."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from sv_pgs.lag_profiles import LAG_PROFILE_ROWS, lag_excess_rows, lag_pairs, lag_profile


@dataclass(frozen=True)
class BulkSolve:
    """One model's refresh at its resolved sites L and bulk S, K_S = I + Xt_S D_S Xt_S'.

    ``resolved_cross`` is C = Xt' K_S^-1 Xt_L on each block's LD window. ``bulk_trace`` and
    ``bulk_square_trace`` are tr(K_S^-1)/n and tr(K_S^-2)/n, from the bulk solve's probe columns.
    ``kernel_square_trace`` is tr(Q^2)/n for Q = K_S^-1 - Z_L core^-1 Z_L' (Z_L = K_S^-1 Xt_L), the
    sample-side operator that couples any two bulk variants once the resolved sites are eliminated. Its
    probe columns are the bulk probes corrected through core: Q z = K_S^-1 z - Z_L core^-1 Xt_L' K_S^-1 z.
    """

    site_precision: NDArray[np.float64]
    resolved: NDArray[np.int64]
    resolved_core: NDArray[np.float64]
    resolved_cross: "WindowCross"
    bulk_trace: float
    bulk_square_trace: float
    kernel_square_trace: float
    sample_count: int


@dataclass(frozen=True)
class WindowCross:
    """C = Xt' K_S^-1 Xt_L kept only where it is not a chance coupling: block b's rows against the resolved
    sites inside b's window (the blocks b-1, b, b+1 when cross-Grams are supplied, else b alone).

    ``positions[b]`` indexes ``BulkSolve.resolved``, and ``values[b]`` is (|b|, len(positions[b])).
    """

    positions: tuple[NDArray[np.int64], ...]
    values: tuple[NDArray[np.float64], ...]


@dataclass(frozen=True)
class BlockGrams:
    """Stage 0 Grams: R_b per block and R_{b,b+1} between genome-adjacent blocks, in the model's metric times
    ``scale``.

    The arrays may be Stage 0's stored float32 Grams themselves (``LdGramStore``, memory-mapped). Every model of a
    fit shares them, and a model's metric enters only through ``scale`` (1 / sigma^2 for a quantitative model):
    ``dataclasses.replace(grams, scale=...)`` copies no array. ``next_cross`` has one entry per adjacent pair. An empty
    tuple makes each window its own block alone.
    """

    blocks: tuple[NDArray[np.int64], ...]
    within: tuple[NDArray, ...]
    next_cross: tuple[NDArray, ...]
    scale: float = 1.0

    def __post_init__(self) -> None:
        if len(self.within) != len(self.blocks):
            raise ValueError("one within-block Gram per block")
        if self.next_cross and len(self.next_cross) != len(self.blocks) - 1:
            raise ValueError("next_cross needs one Gram per adjacent block pair, or none")

    def within_block(self, block: int) -> NDArray[np.float64]:
        """R_b in the model's metric, in float64 (a new array, one block at a time)."""
        return np.asarray(self.within[block], dtype=np.float64) * self.scale

    def cross_block(self, block: int) -> NDArray[np.float64]:
        """R_{b,b+1} in the model's metric, in float64."""
        return np.asarray(self.next_cross[block], dtype=np.float64) * self.scale


def _window_blocks(grams: BlockGrams, block: int) -> list[int]:
    if grams.next_cross:
        return [neighbour for neighbour in (block - 1, block, block + 1) if 0 <= neighbour < len(grams.blocks)]
    return [block]


def window_working_bytes(grams: BlockGrams) -> int:
    """The window algebra's peak float64 working set over the blocks, for the fit's working_bytes budget.

    Six |W| x |W| arrays are live at once in a window (the assembled Gram, its whitened form, the identity, a Cholesky
    factor, its inverse and the inverse's Gram) plus four |W| x |b| ones (the right-hand sides, their solve,
    the quadratic rows and the covariance rows), with |W| the window's and |b| the block's size. The factorizations'
    own workspaces are O(|W|) blocks. The shared Grams themselves stay where the caller keeps them (Stage 0's memory
    map).
    """
    itemsize = np.dtype(np.float64).itemsize
    peak = 0
    for block in range(len(grams.blocks)):
        window = sum(grams.blocks[member].shape[0] for member in _window_blocks(grams, block))
        own = grams.blocks[block].shape[0]
        peak = max(peak, (6 * window * window + 4 * window * own) * itemsize)
    return peak


def window_width(working_bytes: int, limit: int | None = None) -> int:
    """The widest block whose window (itself and its two neighbours at the same width) keeps the window algebra's
    working set (``window_working_bytes``) within ``working_bytes``, by bisection on the width (the
    set grows with it). At least one variant (the algebra's floor, where the budget is below it), and never wider
    than ``limit`` (the widest block there is to cut, where one is given)."""

    def fits(width: int) -> bool:
        blocks = tuple(np.arange(index * width, (index + 1) * width, dtype=np.int64) for index in range(3))
        layout = BlockGrams(
            blocks=blocks, within=tuple(np.zeros((0, 0)) for _ in range(3)), next_cross=tuple(np.zeros((0, 0)) for _ in range(2)),
        )
        return window_working_bytes(layout) <= working_bytes

    low, high = 1, 2
    while fits(high):
        if limit is not None and high >= limit:
            return int(limit)
        low, high = high, 2 * high
    while high - low > 1:
        middle = (low + high) // 2
        if fits(middle):
            low = middle
        else:
            high = middle
    return low if limit is None else min(low, int(limit))


def ld_lag_profiles(
    grams: BlockGrams, sample_count: int, working_bytes: int, array_module: Any = np,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Each block's LD by lag: (excess, pairs), both (blocks, widest block), with excess[b, d] the summed r^2 over the
    block's ordered pairs d apart less their null expectation 1/n each, and pairs[b, d] = 2 (|b| - d) their count
    (lag 0 zero in both). Summed from Stage 0's own within-block Grams, one block at a time on ``array_module``, in
    row chunks of at most ``LAG_PROFILE_ROWS`` whose float64 arrays (the rows, their excess r^2, the lags and the
    product's temporary) fit ``working_bytes``. Any region's profile is the sum of its blocks' rows, and
    ``extent_from_profile`` reads its extent."""
    xp = array_module
    itemsize = np.dtype(np.float64).itemsize
    widest = max(int(members.shape[0]) for members in grams.blocks)
    excess_rows = np.zeros((len(grams.blocks), widest))
    pair_rows = np.zeros((len(grams.blocks), widest))
    for block, members in enumerate(grams.blocks):
        width = int(members.shape[0])
        if width < 2:
            continue
        stored = np.asarray(grams.within[block])
        diagonal = xp.asarray(np.diagonal(stored), dtype=xp.float64)
        chunk = min(LAG_PROFILE_ROWS, max(1, int(working_bytes) // (4 * itemsize * width)))
        excess_rows[block, :width] = lag_profile(
            (lag_excess_rows(stored, diagonal, first, min(first + chunk, width), sample_count, xp) for first in range(0, width, chunk)), width, xp,
        )
        pair_rows[block] = lag_pairs(width, widest)
    return excess_rows, pair_rows


def extent_from_profile(
    excess: NDArray[np.float64], pairs: NDArray[np.float64], sample_count: int, variants: int, level: float, null_scale: float = 1.0,
) -> int:
    """The LD extent of one lag profile (``ld_lag_profiles``, summed over a region's ``variants`` variants): the smallest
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


def ld_extent(
    grams: BlockGrams, sample_count: int, working_bytes: int, level: float, array_module: Any = np, null_scale: float = 1.0,
    profiles: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
) -> int:
    """The lag (in variants, along the block order) beyond which the data show no LD: the whole genome's lag profile
    (``ld_lag_profiles``) read by ``extent_from_profile``. Beyond it the Grams hold nothing a window (a block and its two
    neighbours) could use, so blocks need be no wider. ``level`` is the test's family-wise error
    (``certificate_level``); ``null_scale`` the far pairs' measured mean r^2 n (``extent_from_profile``; 1 by default).
    ``profiles`` are the blocks' lag profiles where Stage 0 kept them (``LdGramStore.lag_profiles``), in place of
    summing them again from every stored Gram."""
    excess, pairs = ld_lag_profiles(grams, sample_count, working_bytes, array_module) if profiles is None else profiles
    variants = sum(int(members.shape[0]) for members in grams.blocks)
    return extent_from_profile(excess.sum(axis=0), pairs.sum(axis=0), sample_count, variants, level, null_scale)


def refined_grams(grams: BlockGrams, width: int) -> BlockGrams:
    """The same Grams over blocks of at most ``width`` variants: each block cut into near-equal consecutive parts,
    every part's Gram and each part's Gram with its successor slices of the stored ones (views of a memory map, no
    copy), across an original boundary from the stored cross-Gram (zero where there is none)."""
    width = max(1, int(width))
    blocks: list[NDArray[np.int64]] = []
    within: list[Any] = []
    next_cross: list[Any] = []
    last_rows: tuple[int, slice] | None = None
    for block, members in enumerate(grams.blocks):
        size = int(members.shape[0])
        parts = max(1, -(-size // width))
        cuts = np.linspace(0, size, parts + 1).round().astype(np.int64)
        for part in range(parts):
            span = slice(int(cuts[part]), int(cuts[part + 1]))
            if last_rows is not None:
                previous_block, previous_span = last_rows
                if previous_block == block:
                    next_cross.append(grams.within[block][previous_span, span])
                elif grams.next_cross:
                    next_cross.append(grams.next_cross[previous_block][previous_span, span])
                else:
                    next_cross.append(np.zeros((previous_span.stop - previous_span.start, span.stop - span.start), dtype=np.float32))
            blocks.append(members[span])
            within.append(grams.within[block][span, span])
            last_rows = (block, span)
    return BlockGrams(blocks=tuple(blocks), within=tuple(within), next_cross=tuple(next_cross), scale=grams.scale)


def certificate_level(draw_count: int) -> float:
    """The certificate's family-wise error probability: 1/K for a scorer of K posterior draws.

    The scorer resolves posterior probabilities only to 1/K: an event rarer than that is, on average, absent from
    its K draws. The engine sets every numerical tolerance to what the K draws cannot see, and this is the same
    rule applied to the certificate's chance of letting a bad block through.
    """
    return 1.0 / draw_count
