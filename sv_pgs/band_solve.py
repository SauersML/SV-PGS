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
    tridiagonal over the band's parts and in float32, as the band is stored.

    Leaving out the LD beyond the band can cost positive definiteness, which R has. The off-diagonal part is then halved
    until the factor exists, which it does once the part's most negative eigenvalue is above -1."""

    def __init__(self, band: Any, diagonal: F64Array, omega: F64Array) -> None:
        self.band = band
        self.scale = np.sqrt(1.0 / diagonal)
        share = np.sqrt(np.where(band.squares > 0.0, omega / np.where(band.squares > 0.0, band.squares, 1.0), 0.0)) * self.scale
        self.coupling = 1.0
        while not self._factored((share * np.sqrt(self.coupling)).astype(np.float32)):
            self.coupling *= 0.5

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
        values = (self.scale[:, None] * right).astype(np.float32)
        spans = [self.band.span(block) for block in range(self.band.block_count)]
        for block, own in enumerate(spans):
            if self._across[block] is not None:
                values[own] -= self._across[block].T @ values[spans[block - 1]]
            values[own] = blas.strsm(1.0, self._lower[block], values[own], lower=1)
        for block in reversed(range(len(spans))):
            own = spans[block]
            if block + 1 < len(spans) and self._across[block + 1] is not None:
                values[own] -= self._across[block + 1] @ values[spans[block + 1]]
            values[own] = blas.strsm(1.0, self._lower[block], values[own], lower=1, trans_a=1)
        return self.scale[:, None] * values


def inverse_form(product: Callable[[F64Array], F64Array], solve: Callable[[F64Array], F64Array], diagonal: F64Array, right: F64Array, tolerance: float) -> tuple[F64Array, int]:
    """T'R^-1 T for ``right`` = T (groups x k), and the products it took: ``product`` is P -> R P, ``solve`` the
    preconditioner and ``diagonal`` R's. It stops where the error is estimated at ``tolerance`` relative to the form in every
    direction.

    T is first written on the directions it has to float64, orthonormal in the inverse diagonal's metric. The columns then
    share one block Krylov space, and the form grows with it. What is left is E'RE = r'R^-1 r for the residual r, at most
    r'M^-1 r over the smallest eigenvalue of M^-1 R. The space's smallest Ritz value stands for that eigenvalue. It is never
    below it, so this is an estimate and not a bound: a direction the columns hardly touch can hide a smaller one. R offers no
    bound of its own, since 1/v - omega is negative where a variance passes 1/omega."""
    weighted = right.T @ (right / diagonal[:, None])
    values, vectors = np.linalg.eigh(0.5 * (weighted + weighted.T))
    seen = values > _EPSILON * values.shape[0] * max(float(values[-1]), 0.0)
    if not np.any(seen):
        return np.zeros_like(weighted), 0
    roots = np.sqrt(values[seen])
    residual = right @ (vectors[:, seen] / roots)
    form = np.zeros((roots.shape[0], roots.shape[0]))
    direction = solve(residual)
    preconditioned = residual.T @ direction
    # M^-1 R on the preconditioned residuals z_k = d_k + d_(k-1) b_k, which are orthogonal in M: block tridiagonal.
    ritz = np.zeros((0, 0))
    carried, step, before = np.zeros_like(form), np.zeros_like(form), None
    products = 0
    while True:
        image = product(direction)
        products += 1
        energy = direction.T @ image
        sizes, basis = np.linalg.eigh(0.5 * (energy + energy.T))
        kept = sizes > _EPSILON * sizes.shape[0] * float(np.max(np.abs(sizes)))
        if np.any(sizes < -_EPSILON * sizes.shape[0] * float(np.max(np.abs(sizes)))):
            raise np.linalg.LinAlgError("the mean-field posterior's precision is not positive definite at this fixed point")
        whitener = basis[:, kept] / np.sqrt(sizes[kept])
        gained = whitener.T @ (direction.T @ residual)
        form += gained.T @ gained
        lengths, axes = np.linalg.eigh(0.5 * (preconditioned + preconditioned.T))
        present = lengths > _EPSILON * lengths.shape[0] * float(lengths[-1])
        unit = axes[:, present] / np.sqrt(lengths[present])
        across = np.zeros((ritz.shape[0], unit.shape[1]))
        if before is not None:
            across[-before.shape[1]:] = before.T @ carried @ step @ unit
        ritz = np.block([[ritz, across], [across.T, unit.T @ (energy + step.T @ carried @ step) @ unit]])
        smallest = float(np.linalg.eigvalsh(ritz)[0])
        carried, before = energy, unit
        residual = residual - image @ (whitener @ gained)
        following = solve(residual)
        left = residual.T @ following
        whitened = np.linalg.cholesky(form)
        excess = np.linalg.solve(whitened, np.linalg.solve(whitened, 0.5 * (left + left.T)).T)
        if float(np.linalg.eigvalsh(excess)[-1]) <= tolerance * smallest:
            break
        step = whitener @ (whitener.T @ (image.T @ following))
        direction = following - direction @ step
        preconditioned = left
    back = roots[:, None] * vectors[:, seen].T
    return back.T @ form @ back, products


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
