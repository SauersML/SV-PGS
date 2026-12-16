"""T'R^-1 T for the mean-field posterior's precision R = diag(t) + Xp'Xp / sigma^2, from the band of the Gram.

A fixed point's curvature reads R^-1 only through this small matrix (``mean_field_curvature``). Conjugate
gradients on R started at zero give it with the square of the columns' error, so few steps are enough, and the band's
Cholesky factor (``BandFactor``) is a preconditioner that leaves them only the LD beyond the band. A step is one product
with R whatever the band leaves out, so the answer is the full design's.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.linalg import blas, lapack

from sv_pgs._typing import F64Array

_EPSILON = float(np.finfo(np.float64).eps)


class BandFactor:
    """R_band = L L' in units of R's diagonal D: I + F (C - I) F, C the band's correlations and F = (omega / D)^1/2, block
    tridiagonal over the band's parts and stored in float32, as the band is. The solves promote it a part at a time: it is then
    one symmetric matrix to float64's rounding, which conjugate gradients need, where solves in float32 are not.

    Leaving out the LD beyond the band can cost positive definiteness, which R has. The off-diagonal part is then halved
    until the factor exists, which it does once the part's most negative eigenvalue is above -1."""

    def __init__(self, band: Any, diagonal: F64Array, omega: F64Array) -> None:
        if not np.all(diagonal > 0.0):
            raise np.linalg.LinAlgError("the precision's diagonal is not positive: it has no band factor")
        self.band = band
        self.scale = np.sqrt(1.0 / diagonal)
        share = np.sqrt(np.where(band.squares > 0.0, omega / np.where(band.squares > 0.0, band.squares, 1.0), 0.0)) * self.scale
        self.coupling = 1.0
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
        values = self.scale[:, None] * right
        spans = [self.band.span(block) for block in range(self.band.block_count)]
        for block, own in enumerate(spans):
            if self._across[block] is not None:
                values[own] -= self._across[block].T.astype(np.float64) @ values[spans[block - 1]]
            values[own] = blas.dtrsm(1.0, self._lower[block].astype(np.float64), values[own], lower=1)
        for block in reversed(range(len(spans))):
            own = spans[block]
            if block + 1 < len(spans) and self._across[block + 1] is not None:
                values[own] -= self._across[block + 1].astype(np.float64) @ values[spans[block + 1]]
            values[own] = blas.dtrsm(1.0, self._lower[block].astype(np.float64), values[own], lower=1, trans_a=1)
        return self.scale[:, None] * values


def inverse_form(product: Callable[[F64Array], F64Array], solve: Callable[[F64Array], F64Array], right: F64Array, tolerance: float) -> tuple[F64Array, int]:
    """T'R^-1 T for ``right`` = T (groups x k), and the products it took: ``product`` is P -> R P and ``solve`` the
    preconditioner M^-1. It stops where the error is estimated at ``tolerance`` relative to the form in every direction, or where
    a step adds less than float64 resolves.

    The columns share one block Krylov space. Each residual block is held as Q C with Q'M^-1 Q = I (Dubrulle's block conjugate
    gradients), so a column that has converged leaves a small row in C and not a nearly dependent block, which would turn
    rounding into errors of order one. What is left is r'R^-1 r = C'(Q'R^-1 Q)C, at most C'C over the smallest eigenvalue of
    M^-1 R. The space's smallest Ritz value stands for that eigenvalue. It is never below it, so this is an estimate and not a
    bound: a direction the columns hardly touch can hide a smaller one. R offers no bound of its own, since 1/v - omega is
    negative where a variance passes 1/omega."""

    def orthonormal(columns: F64Array) -> tuple[F64Array, F64Array, F64Array]:
        """Q, M^-1 Q and C with ``columns`` = Q C, on the directions the columns have to float64."""
        solved = solve(columns)
        square = columns.T @ solved
        lengths, axes = np.linalg.eigh(0.5 * (square + square.T))
        seen = lengths > _EPSILON * lengths.shape[0] * max(float(lengths[-1]), 0.0)
        roots, axes = np.sqrt(lengths[seen]), axes[:, seen]
        return columns @ (axes / roots), solved @ (axes / roots), roots[:, None] * axes.T

    def largest(part: F64Array) -> float:
        """The largest share of the form ``part`` is in any direction."""
        whitened = np.linalg.solve(factor, np.linalg.solve(factor, part).T)
        return float(np.linalg.eigvalsh(0.5 * (whitened + whitened.T))[-1])

    block, direction, scale = orthonormal(right)
    rank = scale.shape[0]
    if not rank:
        return np.zeros((right.shape[1], right.shape[1])), 0
    # In units of ``scale``: the form, C, and M^-1 R on the preconditioned blocks, which is block tridiagonal.
    form, weight = np.zeros((rank, rank)), np.eye(rank)
    ritz, link, before = np.zeros((0, 0)), np.zeros((rank, 0)), np.zeros((0, 0))
    products = 0
    while True:
        image = product(direction)
        products += 1
        energy = direction.T @ image
        energy = 0.5 * (energy + energy.T)
        sizes, basis = np.linalg.eigh(energy)
        if not sizes[0] > 0.0:
            raise np.linalg.LinAlgError("the mean-field posterior's precision is not positive definite at this fixed point")
        inverse = (basis / sizes) @ basis.T
        gained = weight.T @ inverse @ weight
        form += gained
        across = np.vstack([np.zeros((ritz.shape[0] - before.shape[0], link.shape[0])), -before @ link.T])
        ritz = np.block([[ritz, across], [across.T, energy + link @ before @ link.T]])
        block, ahead, link = orthonormal(block - image @ inverse)
        weight = link @ weight
        factor = np.linalg.cholesky(form)
        if largest(weight.T @ weight) <= tolerance * float(np.linalg.eigvalsh(ritz)[0]) or largest(gained) <= _EPSILON * rank:
            return scale.T @ form @ scale, products
        direction, before = ahead + direction @ link.T, energy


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
    own = mean_by_x.T @ scaled
    if residual_dimension is None:
        return own - inverse_form(scaled)
    skewed = omega * third * inverse
    form = inverse_form(np.column_stack([scaled, np.where(live, shift - omega * mean - 0.5 * skewed, 0.0)]))
    slope = 0.5 * ((omega * live) @ variance_by_x - skewed @ mean_by_x) - form[-1, :-1]
    scalar = residual_dimension - 2.0 * float(form[-1, -1]) - 0.5 * float(np.sum(np.square(omega) * (fourth - np.square(variance) - np.square(third) * inverse)))
    return own - form[:-1, :-1] - (2.0 / scalar) * np.outer(slope, slope)
