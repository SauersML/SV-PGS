"""Where one Gaussian's evidence bound is highest, computed at every variance and without a fit.

    y = C a + X' b + e,   b_j ~ N(0, v) per allele,   e ~ N(0, s),   a flat

``one_gaussian`` in ``arms`` maximizes this bound. A fit that ends far above the variance found here was led astray by its
search; one that ends beside it did what the bound asks. With g = v / s, P the projection off the covariates, l_i the
eigenvalues of P X'X P and c_j = |P x_j|^2, the log evidence at its best noise, and what the best factorized posterior loses, are

    L(g) = -1/2 (f log s(g) + sum_i log(1 + g l_i)) + constant,   s(g) = sum_i y_i^2 / (1 + g l_i) / f,   f degrees of freedom
    G(g) = 1/2 (sum_j log(1 + g c_j) - sum_i log(1 + g l_i))

The noise isn't in G, so the bound L - G has its maximum over the noise where L has it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LOG_RATIOS = np.linspace(np.log(1e-9), np.log(1e3), 1200)
"""log g, for records of a mean squared length of 1."""


@dataclass(frozen=True)
class BestBound:
    variance: float
    """v where the bound is highest."""
    rise: float
    """The bound there less the one without any effect, in nats."""


def best_bounds(genotypes: np.ndarray, covariates: np.ndarray, phenotypes: np.ndarray) -> list[BestBound]:
    """One for every column of ``phenotypes`` [people, traits], given ``genotypes`` [records, people]."""
    basis = np.linalg.qr(covariates.astype(np.float64))[0]
    projected = genotypes - (genotypes @ basis) @ basis.T
    lengths = np.einsum("ij,ij->i", projected, projected)
    values, vectors = np.linalg.eigh(projected.T @ projected)
    values, freedom = np.maximum(values, 0.0), len(basis) - basis.shape[1]
    ratios = np.exp(LOG_RATIOS) / lengths.mean()
    shrunk = np.log1p(np.outer(ratios, values))
    lost = 0.5 * (np.array([np.log1p(ratio * lengths).sum() for ratio in ratios]) - shrunk.sum(axis=1))
    found = []
    for squares in np.square(vectors.T @ (phenotypes - basis @ (basis.T @ phenotypes))).T:
        noise = np.exp(-shrunk) @ squares / freedom
        bound = -0.5 * (freedom * np.log(noise * freedom / squares.sum()) + shrunk.sum(axis=1)) - lost
        best = int(np.argmax(bound))
        found.append(BestBound(variance=float(ratios[best] * noise[best]), rise=float(bound[best])))
    return found
