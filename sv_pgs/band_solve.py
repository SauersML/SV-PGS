"""T'R^-1 T for the mean-field posterior's precision R = diag(t) + Xp'Xp / sigma^2, from the band of the Gram.

A fixed point's curvature reads R^-1 only through this small matrix (``mean_field_curvature``). A block Krylov space
of R started at the columns gives it with the square of their error, so few steps are enough, and the band's
Cholesky factor (``BandFactor``) is a preconditioner that leaves them only the LD beyond the band. A step is one product
with R whatever the band leaves out, so the answer is the full design's.

R is a linear response's precision and can be indefinite: t = 1/v - omega is negative where a variant's posterior is wider
than its likelihood, and two such variants in high LD leave R negative along their difference. The factor is then that of
|t| in t's place, which is positive definite and leaves the preconditioned R's spectrum in [-1, 1].
"""

from __future__ import annotations

from typing import Any, Callable

import numba
import numpy as np
from scipy.linalg import blas, lapack

from sv_pgs._typing import F64Array
from sv_pgs.host_kernels import _blas, cross, product as dense_product, promoted_product, solve_lower

_EPSILON = float(np.finfo(np.float64).eps)


class BandFactor:
    """diag(t) + Xp'Xp / sigma^2 on the band = L L', for t >= 0, in units of its diagonal D = t + omega: I + F (C - I) F, C the
    band's correlations and F = (omega / D)^1/2, block
    tridiagonal over the band's parts and stored in float32, as the band is. The solves promote it a cache-sized piece at a time: it is then
    one symmetric matrix to float64's rounding, which conjugate gradients need, where solves in float32 are not.

    Leaving out the LD beyond the band can cost positive definiteness. The off-diagonal part is then halved
    until the factor exists, which it does once the part's most negative eigenvalue is above -1.

    The factor is BLAS calls on whole parts, on the fit's cores whatever the threads BLAS has elsewhere."""

    def __init__(self, band: Any, diagonal: F64Array, omega: F64Array) -> None:
        if not np.all(diagonal > 0.0):
            raise np.linalg.LinAlgError("the precision's diagonal is not positive: it has no band factor")
        self.band = band
        self.scale = np.sqrt(1.0 / diagonal)
        share = np.sqrt(np.where(band.squares > 0.0, omega / np.where(band.squares > 0.0, band.squares, 1.0), 0.0)) * self.scale
        self.coupling = 1.0
        with _blas().limit(limits=numba.get_num_threads(), user_api="blas"):
            while not self._factored((share * np.sqrt(self.coupling)).astype(np.float32)):
                self.coupling *= 0.5

    @staticmethod
    def nbytes(band: Any) -> int:
        """The host bytes of ``band``'s factor."""
        widths = [band.span(block).stop - band.span(block).start for block in range(band.block_count)]
        return np.dtype(np.float32).itemsize * (sum(width * width for width in widths) + sum(a * b for a, b in zip(widths, widths[1:])))

    def _factored(self, share: np.ndarray) -> bool:
        band = self.band
        self._lower: list[np.ndarray] = []
        self._across: list[np.ndarray | None] = []
        for block in range(band.block_count):
            own = band.span(block)
            core = np.asfortranarray(band.within(block) * share[own][:, None] * share[own][None, :])
            np.fill_diagonal(core, 1.0)
            across = band.cross(block - 1)
            if across is not None:
                scaled = np.asfortranarray(across * share[band.span(block - 1)][:, None] * share[own][None, :])
                across = blas.strsm(1.0, self._lower[-1], scaled, lower=1, overwrite_b=1)
                core = blas.ssyrk(-1.0, across, beta=1.0, c=core, trans=1, lower=1, overwrite_c=1)
            lower, failed = lapack.spotrf(core, lower=1, overwrite_a=1)
            if failed:
                return False
            self._lower.append(lower)
            self._across.append(across)
        return True

    def solve(self, right: F64Array) -> F64Array:
        """R_band^-1 right (groups x r)."""
        if not right.shape[1]:  # BLAS takes no operand without columns
            return np.zeros(right.shape)
        values = self.scale[:, None] * right
        spans = [self.band.span(block) for block in range(self.band.block_count)]
        for block, own in enumerate(spans):
            if self._across[block] is not None:
                values[own] -= promoted_product(self._across[block].T, values[spans[block - 1]])
            solve_lower(self._lower[block], values[own])
        for block in reversed(range(len(spans))):
            own = spans[block]
            if block + 1 < len(spans) and self._across[block + 1] is not None:
                values[own] -= promoted_product(self._across[block + 1].T, values[spans[block + 1]], transposed=True)
            solve_lower(self._lower[block], values[own], transposed=True)
        return self.scale[:, None] * values


def inverse_form(
    product: Callable[[F64Array], F64Array], solve: Callable[[F64Array], F64Array], right: F64Array, tolerance: float, columns_too: bool = False,
) -> tuple[F64Array, int, int, F64Array | None]:
    """T'R^-1 T for ``right`` = T (groups x k) and a symmetric nonsingular R, T's rank, the products it took and, if asked,
    X = R^-1 T. ``product`` is P -> R P and ``solve`` a positive definite preconditioner M^-1.
    It stops where the error is estimated at ``tolerance`` relative to T'|R|^-1 T (|R| in M's metric: the form itself where R
    is positive definite) in every direction, or where a step changes less than float64 resolves: its rounding times the
    spread of M^-1 R's eigenvalues, which over five orders of magnitude can be all there is to have.

    Block Lanczos: blocks Q_i with Q_i'M^-1 Q_j = I or 0, T = Q_1 C, on which M^-1 R is the block tridiagonal H, so the form
    is C'(H^-1)_11 C and X is sum_i M^-1 Q_i (H^-1)_i1 C. The form's error is the square of X's in |R|'s norm, so X has the
    root of ``tolerance``. It divides by no pivot, as conjugate gradients do, so a negative direction of R is no breakdown. A
    column that has converged leaves a small row in the next link and not a nearly dependent block, which would turn rounding
    into errors of order one. What is left is r'R^-1 r with r = Q (link) (H^-1)_last,1 C, at most the square of that over the
    least |eigenvalue| of M^-1 R. H's least stands for it: an estimate and not a bound, since a direction the columns hardly
    touch can hide a smaller one.

    The recurrence makes a block orthogonal to the two before it, and to the rest only in exact arithmetic: over six orders of
    magnitude rounding brought converged directions back, and blocks of four took 250 steps in a space of 200. So the blocks
    are kept, and each new one is made orthogonal to all."""
    blocks: list[tuple[F64Array, F64Array]] = []

    def orthonormal(columns: F64Array) -> tuple[F64Array, F64Array, F64Array]:
        """Q, M^-1 Q and C with ``columns`` = Q C, on the directions the columns have to float64 and orthogonal to ``blocks``.
        Twice: scaling a direction near that limit to length one scales its rounding too, and the recurrence takes both for
        granted. Without it H had eigenvalues far below M^-1 R's least, and the solve never ended. M^-1 Q is solved in both passes:
        carried along from the first it keeps that rounding, and forms over five orders of magnitude missed their bound by up to 27
        times."""
        scale = np.eye(columns.shape[1])
        for _pass in range(2):
            for held, held_solved in blocks:
                columns = columns - dense_product(held, cross(held_solved, columns))
            solved = solve(columns)
            square = cross(columns, solved)
            lengths, axes = np.linalg.eigh(0.5 * (square + square.T))
            seen = lengths > _EPSILON * lengths.shape[0] * max(float(np.max(lengths, initial=0.0)), 0.0)
            roots, axes = np.sqrt(lengths[seen]), axes[:, seen]
            columns, solved, scale = dense_product(columns, axes / roots), dense_product(solved, axes / roots), roots[:, None] * (axes.T @ scale)
        return columns, solved, scale

    before = np.zeros((right.shape[0], 0))
    block, direction, scale = orthonormal(right)
    rank = scale.shape[0]
    if not rank:
        return np.zeros((right.shape[1], right.shape[1])), 0, 0, np.zeros(right.shape) if columns_too else None
    ritz, form = np.zeros((0, 0)), np.zeros((rank, rank))
    link, products = np.zeros((rank, 0)), 0
    while True:
        blocks.append((block, direction))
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
            if np.linalg.norm(error, 2) <= tolerance * np.min(sizes) or np.linalg.norm(change, 2) <= _EPSILON * rank * np.max(sizes) / np.min(sizes):
                columns = None
                if columns_too:
                    along = np.split((vectors / values) @ first.T @ scale, np.cumsum([held.shape[1] for held, _solved in blocks])[:-1])
                    columns = sum(solved @ part for (_held, solved), part in zip(blocks, along))
                return scale.T @ form @ scale, rank, products, columns
        elif not link.shape[0] or ritz.shape[0] >= right.shape[0]:
            raise np.linalg.LinAlgError("the mean-field posterior's precision is singular: its linear response has no solution")


def mean_field_curvature(
    mean_by_x: F64Array, variance_by_x: F64Array, omega: F64Array, moments: tuple[F64Array, F64Array, F64Array, F64Array, F64Array],
    residual_dimension: float | None, inverse_form: Callable[[F64Array], F64Array],
) -> F64Array:
    """The cavities' part of B at a mean-field fixed point: B is the fixed-cavity curvature plus this k x k matrix.

    With Y and W the derivatives of every variant's mean and variance in the coefficients at its fixed cavity, and (m, v, h,
    k3, k4) its ``moments`` (mean, variance, shift, third and fourth central moment), the means respond by
    R dm = Y / v - c dlog sigma^2, R = diag(1/v - omega) + Xp'Xp / sigma^2 and c = h - omega m - omega k3 / (2 v), so with
    U = Y / v the part is
        Y'U - U'R^-1 U - (2 / s) a a',   a = (W'omega - Y'(omega k3 / v)) / 2 - U'R^-1 c,
        s = n' - 2 c'R^-1 c - sum_j omega_j^2 (k4 - v^2 - k3^2 / v) / 2,
    the last term the noise's own response; a known noise (``residual_dimension`` None) has none. ``inverse_form`` is
    T -> T'R^-1 T. A variant with no variance does not respond."""
    mean, variance, shift, third, fourth = moments
    live = variance > 0.0
    inverse = np.where(live, 1.0 / np.where(live, variance, 1.0), 0.0)
    scaled = inverse[:, None] * mean_by_x
    own = cross(mean_by_x, scaled)
    if residual_dimension is None:
        return own - inverse_form(scaled)
    skewed = omega * third * inverse
    form = inverse_form(np.column_stack([scaled, np.where(live, shift - omega * mean - 0.5 * skewed, 0.0)]))
    slope = 0.5 * ((omega * live) @ variance_by_x - skewed @ mean_by_x) - form[-1, :-1]
    scalar = residual_dimension - 2.0 * float(form[-1, -1]) - 0.5 * float(np.sum(np.square(omega) * (fourth - np.square(variance) - np.square(third) * inverse)))
    return own - form[:-1, :-1] - (2.0 / scalar) * np.outer(slope, slope)
