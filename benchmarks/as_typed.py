"""The effects that variants have as they were typed: what no method can do better than, whatever its prior, from genotypes with errors.

A variant typed badly loses a part of its variance, and the variants linked with it take over some of the rest. The effects b that predict the true genetic value g best from all dosages D together say how much of each:
b = Var(D)^-1 Cov(D, g). ``simulate.imputed`` knows an allele with chance q, the r2 of its typing, and writes the frequency f otherwise. So with C the covariance of the true genotypes and beta the true effects

    Cov(D, g) = Q C beta,    Var(D) = Q C Q + diag(q (1 - q) E(allele - f)^2),    Q = diag(q),

and no typing error is ever fitted. C comes from people, though, and with many variants its chance correlations look like links. ``taper`` keeps them out by the distance on the map, and ``halves`` says how well a width does:
b from one half of the people, g of the other.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve

F64Array = NDArray[np.float64]


class Linked(NamedTuple):
    """What the people say of the true genotypes: their ``covariance`` [variants, variants] and the variance that the typing adds to each dosage, ``lost``."""

    covariance: F64Array
    lost: F64Array


def linked(genotypes: NDArray, quality: F64Array, frequency: F64Array, covariates: F64Array) -> Linked:
    """Of the ``genotypes`` [variants, people] beyond the ``covariates`` [people, any number] and a constant. ``quality`` is the r2 of each variant's typing."""
    copies = genotypes.astype(np.float64)
    basis, sizes, _ = np.linalg.svd(np.column_stack([np.ones(copies.shape[1]), covariates]), full_matrices=False)
    basis = basis[:, sizes > 1e-9 * sizes[0]]
    apart = copies.mean(axis=1) * (1 - 2 * frequency) + 2 * frequency**2  # the mean over people of the squared distance of both alleles from the frequency
    copies -= (copies @ basis) @ basis.T
    return Linked(copies @ copies.T / copies.shape[1], quality * (1 - quality) * apart)


def taper(centimorgans: F64Array, width: float) -> F64Array:
    """1 for variants at the same place, 0 from twice the ``width`` on (Gaspari and Cohn 1999, equation 4.10). The product with a covariance is a covariance again."""
    r = np.abs(centimorgans[:, None] - centimorgans[None, :]) / width
    near = 1 + r**2 * (-5 / 3 + r * (5 / 8 + r * (1 / 2 - r / 4)))
    far = 4 + r * (-5 + r * (5 / 3 + r * (5 / 8 + r * (-1 / 2 + r / 12)))) - 2 / (3 * np.maximum(r, 1))
    return np.where(r <= 1, near, np.where(r < 2, far, 0.0))


def best_effects(people: Linked, quality: F64Array, effects: F64Array) -> F64Array:
    """b [variants, traits] of the true ``effects`` [variants, traits], per copy of the allele in the dosage."""
    dosages = quality[:, None] * people.covariance * quality[None, :]
    each = np.diag_indices_from(dosages)
    dosages[each] += people.lost + 1e-6 * np.maximum(dosages[each], 1e-6)  # two variants that are always the same share their effect
    return cho_solve(cho_factor(dosages, lower=True, overwrite_a=True), quality[:, None] * (people.covariance @ effects))


def explained(people: Linked, quality: F64Array, effects: F64Array, best: F64Array) -> F64Array:
    """The share of each trait's genetic variance that the dosages with the effects ``best`` predict in ``people``."""
    carried, reads = people.covariance @ effects, quality[:, None] * best
    whole = np.sum(effects * carried, axis=0)
    wrong = whole - 2 * np.sum(reads * carried, axis=0) + np.sum(reads * (people.covariance @ reads), axis=0) + np.sum(best**2 * people.lost[:, None], axis=0)
    return 1 - wrong / whole


def shares(people: Linked, quality: F64Array, best: F64Array, chosen: NDArray) -> F64Array:
    """The share of the ``chosen`` variants in the variance of what the dosages predict: Cov(g_c, g) / Var(g), as ``effects_by_type`` takes it."""
    reads = quality[:, None] * best
    carried = quality[:, None] * (people.covariance @ reads) + people.lost[:, None] * best
    return np.sum(best[chosen] * carried[chosen], axis=0) / np.sum(best * carried, axis=0)
