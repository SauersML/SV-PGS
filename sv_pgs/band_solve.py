"""T'R^-1 T for the mean-field posterior's precision R = diag(t) + Xp'Xp / sigma^2.

A fixed point's curvature reads R^-1 only through this small matrix (``mean_field_curvature``). A block Krylov space
of R started at the columns gives it with the square of their error, so few steps are enough, and a few directions of the
people (``ThinPreparation``) leave them only the LD those miss. A step is one product with R whatever the preparation leaves out,
so the answer is the full design's.

R is a linear response's precision and can be indefinite: t = 1/v - omega is negative where a variant's posterior is wider
than its likelihood, and two such variants in high LD leave R negative along their difference. The preparation has |t| in t's
place, which is positive definite.
"""

from __future__ import annotations

from typing import Callable, NamedTuple, Sequence

import numpy as np
from scipy.linalg import solve_triangular

from sv_pgs._typing import F64Array
from sv_pgs.host_kernels import cross, product as dense_product, promoted_product
from sv_pgs.scale_mixture_ep import CavityMoves

_EPSILON = float(np.finfo(np.float64).eps)


class ThinPreparation:
    """M^-1 for M = diag(d) + N K N', close to R = diag(t) + Xp'Xp / sigma^2 for a trait whose metric may weigh each person: N [records, r]
    are the records' loadings on a few directions Z of the people (``thin_factors``), made once for a cohort, and K stands for Z'Z / sigma^2
    in the trait's metric. A block's loadings are one or more arrays side by side (its directions' and its strong records'). ``middles``
    holds each K with the LD blocks it goes over: beyond one block it carries LD that no band
    reaches. d is R's own diagonal, |t| in t's place (the module's docstring), less what the directions hold of it: a record
    that goes with no other loses nothing, however few the directions.

    By Woodbury M^-1 = d^-1 - d^-1 N H N' d^-1 with H = K - K Q (I + Q'K Q)^-1 Q'K and N'd^-1 N = Q Q'. H is formed once, so a solve is
    one product with N and one back, over the records and not the people, and symmetric to rounding."""

    def __init__(self, loadings: Sequence[Sequence[np.ndarray]], middles: Sequence[tuple[Sequence[int], F64Array]], precision: F64Array, omega: F64Array) -> None:
        diagonal = np.abs(precision) + omega
        if not np.all(diagonal > 0.0):
            raise np.linalg.LinAlgError("the precision's diagonal is not positive: it has no preparation")
        edges = np.cumsum([0, *(parts[0].shape[0] for parts in loadings)])
        self.loadings, self.spans = loadings, [slice(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]
        self.inverse, self.weight, self.reduced = np.empty_like(diagonal), np.empty_like(diagonal), []
        for members, middle in middles:
            starts = np.cumsum([0, *(sum(part.shape[1] for part in loadings[block]) for block in members)])
            within = [slice(int(a), int(b)) for a, b in zip(starts[:-1], starts[1:])]
            across, roots = np.empty_like(middle), []
            for block, own in zip(members, within):
                span, part = self.spans[block], np.hstack(loadings[block], dtype=np.float64)
                held = np.einsum("ij,ij->i", dense_product(part, middle[own, own]), part)
                # Weighed otherwise than where they were made, the directions can say more of a record than there is of it.
                share = np.where(held > omega[span], omega[span] / np.where(held > 0.0, held, 1.0), 1.0)
                kept = np.maximum(diagonal[span] - share * held, np.finfo(np.float32).eps * diagonal[span])
                self.inverse[span], self.weight[span] = 1.0 / kept, np.sqrt(share) / kept
                scaled = part * np.sqrt(share / kept)[:, None]
                lengths, axes = np.linalg.eigh(cross(scaled, scaled))
                roots.append(axes * np.sqrt(np.maximum(lengths, 0.0)))
                across[:, own] = dense_product(middle[:, own], roots[-1])
            inner = np.vstack([cross(root, across[own]) for root, own in zip(roots, within)])
            inner[np.diag_indices_from(inner)] += 1.0
            left = solve_triangular(np.linalg.cholesky(inner), across.T, lower=True, check_finite=False)
            reduced = middle - cross(left, left)
            self.reduced.append((members, within, 0.5 * (reduced + reduced.T)))

    def solve(self, right: F64Array) -> F64Array:
        """M^-1 right (records x r)."""
        if not right.shape[1]:  # BLAS takes no operand without columns
            return np.zeros(right.shape)
        scaled, values = self.weight[:, None] * right, self.inverse[:, None] * right
        for members, within, reduced in self.reduced:
            sums = np.vstack([promoted_product(part, scaled[self.spans[block]], transposed=True) for block in members for part in self.loadings[block]])
            sums = dense_product(reduced, sums)
            for block, own in zip(members, within):
                span, stop = self.spans[block], own.start
                for part in self.loadings[block]:
                    start, stop = stop, stop + part.shape[1]
                    values[span] -= self.weight[span][:, None] * promoted_product(part, sums[start:stop])
        return values


class InverseForm(NamedTuple):
    """T'R^-1 T, the relative error it reached, T's rank, the products it took, and how many negative directions of R it met."""

    form: F64Array
    error: float
    rank: int
    products: int
    negative: int


def inverse_form(product: Callable[[F64Array], F64Array], solve: Callable[[F64Array], F64Array], right: F64Array, tolerance: float) -> InverseForm:
    """T'R^-1 T for ``right`` = T (groups x k) and a symmetric nonsingular R: ``product`` is P -> R P and ``solve`` a positive
    definite preconditioner M^-1. It stops where the error is estimated at ``tolerance`` relative to T'|R|^-1 T (|R| in M's metric: the
    form itself where R is positive definite) in every direction, or where a step changes less than float64 resolves: its
    rounding times the spread of M^-1 R's eigenvalues, which over five orders of magnitude can be all there is to have. The error it
    returns is that estimate, and that rounding where it is larger: mostly far below what was asked, since a step gains one or two digits.

    Block Lanczos: blocks Q_i with Q_i'M^-1 Q_j = I or 0, T = Q_1 C, on which M^-1 R is the block tridiagonal H, so the form
    is C'(H^-1)_11 C, and R has at least as many negative eigenvalues as H. It divides by no pivot, as conjugate gradients
    do, so a negative direction of R is no breakdown. A column that has converged leaves a small row in the next link and
    not a nearly dependent block, which would turn rounding into errors of order one. What is left is r'R^-1 r with r = Q
    (link) (H^-1)_last,1 C, at most the square of that over the least |eigenvalue| of M^-1 R. H's least stands for it: an
    estimate and not a bound, since a direction the columns hardly touch can hide a smaller one.

    The recurrence makes a block orthogonal to the two before it, and to the rest only in exact arithmetic: over six orders of
    magnitude rounding brought converged directions back, and blocks of four took 250 steps in a space of 200. So the blocks
    are kept, and each new one is made orthogonal to all. They alone: Q_i'M^-1 P is Q_i' times the solved P, so no M^-1 Q_i is held."""
    blocks: list[F64Array] = []

    def orthonormal(columns: F64Array) -> tuple[F64Array, F64Array, F64Array]:
        """Q, M^-1 Q and C with ``columns`` = Q C, on the directions the columns have to float64 and orthogonal to ``blocks``.
        Twice: scaling a direction near that limit to length one scales its rounding too, and the recurrence takes both for
        granted. Without it H had eigenvalues far below M^-1 R's least, and the solve never ended. Each pass solves the columns it begins with, and the second those
        it ends with: carried along from the first pass M^-1 Q keeps that rounding, and forms over five orders of magnitude missed their bound by up to 27
        times. The first pass needs no solve of what it leaves: C'M^-1 C less the shares' squares is near enough for a scale that the second makes exact."""
        scale = np.eye(columns.shape[1])
        for last in (False, True):
            solved = solve(columns)
            shares, square = [cross(held, solved) for held in blocks], cross(columns, solved)
            for held, share in zip(blocks, shares):
                columns = columns - dense_product(held, share)
                square = square - cross(share, share)
            if last:
                solved = solve(columns)
                square = cross(columns, solved)
            lengths, axes = np.linalg.eigh(0.5 * (square + square.T))
            seen = lengths > _EPSILON * lengths.shape[0] * max(float(np.max(lengths, initial=0.0)), 0.0)
            roots, axes = np.sqrt(lengths[seen]), axes[:, seen]
            columns, scale = dense_product(columns, axes / roots), roots[:, None] * (axes.T @ scale)
        return columns, dense_product(solved, axes / roots), scale

    before = np.zeros((right.shape[0], 0))
    block, direction, scale = orthonormal(right)
    rank = scale.shape[0]
    if not rank:
        return InverseForm(np.zeros((right.shape[1], right.shape[1])), 0.0, 0, 0, 0)
    ritz, form = np.zeros((0, 0)), np.zeros((rank, rank))
    link, products = np.zeros((rank, 0)), 0
    while True:
        blocks.append(block)
        image = product(direction)
        products += 1
        own = cross(direction, image)
        across = np.hstack([np.zeros((link.shape[0], ritz.shape[0] - link.shape[1])), link])
        ritz = np.block([[ritz, across.T], [across, 0.5 * (own + own.T)]])
        remainder = image - dense_product(block, own) - dense_product(before, link.T)
        before = block
        block, direction, link = orthonormal(remainder)
        values, vectors = np.linalg.eigh(ritz)
        sizes = np.abs(values)
        if np.min(sizes) > _EPSILON * sizes.shape[0] * np.max(sizes):
            first, last = vectors[:rank], vectors[-own.shape[0]:]
            earlier, form = form, (first / values) @ first.T
            left = link @ (last / values) @ first.T
            # The share of T'|R|^-1 T, whose factor is ``size``, that a part is in the direction where it is largest.
            size = np.linalg.cholesky((first / sizes) @ first.T)
            error, change = (np.linalg.solve(size, np.linalg.solve(size, part).T) for part in (left.T @ left, form - earlier))
            reached, rounding = float(np.linalg.norm(error, 2) / np.min(sizes)), float(_EPSILON * rank * np.max(sizes) / np.min(sizes))
            if reached <= tolerance or np.linalg.norm(change, 2) <= rounding:
                return InverseForm(scale.T @ form @ scale, max(reached, rounding), rank, products, int(np.count_nonzero(values < 0.0)))
        elif not link.shape[0] or ritz.shape[0] >= right.shape[0]:
            raise np.linalg.LinAlgError("the mean-field posterior's precision is singular: its linear response has no solution")


def mean_field_curvature(
    moves: CavityMoves, count: int, omega: F64Array, moments: tuple[F64Array, F64Array, F64Array],
    noise: tuple[float, F64Array, F64Array] | None, inverse_form: Callable[[F64Array], tuple[F64Array, float]],
) -> tuple[F64Array, float]:
    """The cavities' part of B at a mean-field fixed point, and its solve's relative error: B is the fixed-cavity curvature plus this k x k matrix.

    With Y and W the derivatives of every variant's mean and variance in the ``count`` coefficients at its fixed cavity (``moves``), (m, v, h) its
    ``moments`` (mean, variance, shift) and ``noise`` = (n', k3, k4), the residual's dimension and the third and fourth central moments, the means respond by
    R dm = Y / v - c dlog sigma^2, R = diag(1/v - omega) + Xp'Xp / sigma^2 and c = h - omega m - omega k3 / (2 v), so with
    U = Y / v the part is
        Y'U - U'R^-1 U - (2 / s) a a',   a = (W'omega - Y'(omega k3 / v)) / 2 - U'R^-1 c,
        s = n' - 2 c'R^-1 c - sum_j omega_j^2 (k4 - v^2 - k3^2 / v) / 2,
    the last term the noise's own response; a known noise (None) has none, and nothing else reads k3 and k4. ``inverse_form`` is
    T -> T'R^-1 T and its error. A variant with no variance does not respond.

    Of many coefficients few move the variants independently: a class density's 700 did so in about 150 directions. Y'U tells which, to
    float64, and U is held on those alone; over all variants it is the largest array of a fit."""
    mean, variance, shift = moments
    live = variance > 0.0
    inverse = np.where(live, 1.0 / np.where(live, variance, 1.0), 0.0)
    own, pull = np.zeros((count, count)), np.zeros(count)
    if noise is not None:
        residual_dimension, third, fourth = noise
        skewed, answering = omega * third * inverse, omega * live
    for rows, means, variances in moves(np.eye(count)):
        own += cross(means, inverse[rows, None] * means)
        if noise is not None:
            pull += answering[rows] @ variances - skewed[rows] @ means
    lengths, axes = np.linalg.eigh(0.5 * (own + own.T))
    axes = axes[:, lengths > _EPSILON * count * np.max(lengths, initial=0.0)]
    rank = axes.shape[1]
    columns = np.empty((mean.shape[0], rank + (noise is not None)))
    for rows, means, _variances in moves(axes):
        columns[rows, :rank] = inverse[rows, None] * means
    if noise is not None:
        columns[:, rank] = np.where(live, shift - omega * mean - 0.5 * skewed, 0.0)
    form, error = inverse_form(columns)
    part = own - axes @ form[:rank, :rank] @ axes.T
    if noise is None:
        return part, error
    slope = 0.5 * pull - axes @ form[rank, :rank]
    scalar = residual_dimension - 2.0 * float(form[rank, rank]) - 0.5 * float(np.sum(np.square(omega) * (fourth - np.square(variance) - np.square(third) * inverse)))
    return part - (2.0 / scalar) * np.outer(slope, slope), error
