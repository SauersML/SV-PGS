"""One LD block's genotypes as a few directions of its people and of its records, from one product with them and one back.

A = P W^1/2 X [n, p] holds a block's standardized genotypes, each person's row times the root of its weight, less the covariates' part.
For a random B [p, r] let Z be an orthonormal basis of A B. Then A ~ Z Z'A: ``people`` is Z, ``records`` is A'Z. Two blocks' A'A is their
own records' products with Z'Z of the two between them, however far apart they lie, so nothing else is needed of LD across blocks.

Z Z'A never exceeds A, so what it leaves out of A'A is positive semidefinite. ``rest`` is that part's diagonal: with it A'A keeps its
exact diagonal, and a record that goes with no other needs no direction for what it says. The directions needn't be the leading ones
to prepare a solve whose products are the true ones; ``values`` says what each is worth.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sv_pgs import host_kernels


@dataclass(frozen=True)
class ThinFactor:
    """``A ~ people @ records.T``, and A'A ~ ``records @ records.T + diag(rest)``. ``people`` [n, r] has orthonormal columns, float32;
    ``records`` [p, r] has orthogonal ones, of squared lengths ``values`` [r] from the largest down; ``rest`` [p] is at least 0."""

    people: Any
    records: Any
    values: Any
    rest: Any


def thin_factor(tile: Any, weights: Any, covariates: Any, directions: int, rng: np.random.Generator, array_module: Any = np) -> ThinFactor:
    """The factor of one block's ``tile`` with at most ``directions`` directions. ``weights`` [n] are the people's; ``covariates`` [n, k] have
    orthonormal columns once each row is multiplied by the root of its weight, and hold that root already."""
    xp = array_module
    product, cross = (host_kernels.product, host_kernels.cross) if xp is np else (xp.matmul, lambda left, right: left.T @ right)
    count, root = tile.variant_count, xp.sqrt(weights)[:, None]
    image = tile.matmat(xp.asarray(rng.standard_normal((count, min(directions, count)))))
    image *= root
    image -= product(covariates, cross(covariates, image))
    values, turn = xp.linalg.eigh(cross(image, image))
    kept = values > values[-1] * max(image.shape) * np.finfo(np.float64).eps
    people = product(image, turn[:, kept] / xp.sqrt(values[kept]))
    back = tile.rmatmat(root * xp.concatenate([people, covariates], axis=1))
    records, loading = back[:, : people.shape[1]], back[:, people.shape[1] :]
    values, turn = xp.linalg.eigh(cross(records, records))
    turn = turn[:, ::-1]
    diagonal = tile.weighted_column_squares(xp.asarray(weights)[:, None])[:, 0] - xp.sum(loading * loading, axis=1)
    rest = xp.maximum(diagonal - xp.sum(records * records, axis=1), 0.0)
    return ThinFactor(product(people, turn).astype(xp.float32), product(records, turn), values[::-1], rest)
