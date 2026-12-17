"""A cohort's genotypes as a few directions of its people: what prepares every trait's curvature solve (``band_solve``).

For the standardized columns X_b [n, p_b] of one block, less the covariates' part, and a random B [p_b, r] let Z_b be an orthonormal
basis of X_b B. Then X_b ~ Z_b N_b' with N_b = X_b'Z_b, and N_b as the next B turns Z_b towards the leading directions. Two blocks' X_a'X_b
is N_a (Z_a'Z_b) N_b', however far apart they lie, and a trait that weighs the people by W has N_a (Z_a'W Z_b) N_b': the genotypes are
read once for a cohort, and a trait enters through one small matrix over the directions.

What the directions miss a solve with the true products makes good, so they need be neither the leading ones nor many.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numba
import numpy as np
from scipy.linalg import blas

from sv_pgs import host_kernels
from sv_pgs._typing import F64Array
from sv_pgs.dual_solve import DualModels, _host, covariate_whitener


@dataclass(frozen=True)
class CohortDirections:
    """``people`` Z [n, R], float32, orthonormal within a block; ``loadings`` N_b [p_b, r_b], float32, by the source's blocks;
    ``groups`` the consecutive blocks between which there is LD to carry: a chromosome's."""

    people: np.ndarray
    loadings: tuple[np.ndarray, ...]
    groups: tuple[tuple[int, ...], ...]

    @property
    def nbytes(self) -> int:
        return self.people.nbytes + sum(part.nbytes for part in self.loadings)

    def middles(self, models: DualModels, model: int) -> list[tuple[tuple[int, ...], F64Array]]:
        """Each group with Z'W^1/2 (I - H) W^1/2 Z over its directions, in ``model``'s weights W and off its covariates (H)."""
        root = np.asarray(_host(models.root_weights[:, model]))
        covariates = root[:, None] * np.asarray(_host(models.covariates)) @ np.asarray(_host(models.covariate_factor[model]))
        found, first = [], 0
        for group in self.groups:
            last = first + sum(self.loadings[block].shape[1] for block in group)
            found.append((group, _weighted_square(self.people[:, first:last], root, covariates)))
            first = last
        return found


def _weighted_square(people: np.ndarray, root: F64Array, covariates: F64Array) -> F64Array:
    """Z'diag(root^2)Z less the part of the orthonormal ``covariates``, Z in float32: it prepares a solve and enters no result."""
    samples, width = people.shape
    square, loading = np.zeros((width, width), dtype=np.float32, order="F"), np.zeros((width, covariates.shape[1]))
    with host_kernels._blas().limit(limits=numba.get_num_threads(), user_api="blas"):
        for start in range(0, samples if width else 0, max(width, 1)):
            rows = slice(start, start + width)
            part = people[rows] * root[rows, None].astype(np.float32)
            square = blas.ssyrk(1.0, part.T, beta=1.0, c=square, lower=1, overwrite_c=1)
            loading += part.T @ covariates[rows]
        whole = np.tril(square).astype(np.float64)
        return whole + np.tril(whole, -1).T - loading @ loading.T


def direction_count(samples: int, variants: int) -> int:
    """R with R^3 = n p: the small matrix of R directions is then factored in about the arithmetic of one product with the
    genotypes, which it has to save to be worth making. Never more than there are people or records."""
    return min(int(np.cbrt(float(samples) * variants)), samples, variants)


def cohort_directions(source: Any, covariates: Any, group_starts: Sequence[int], seed: int) -> CohortDirections:
    """The directions of ``source``'s blocks (``dual_solve.DualTileSource``): two products with the genotypes and two back. A group
    of blocks begins where a block holds the first record of ``group_starts`` (a chromosome's), and shares ``direction_count``
    directions among its blocks by their records."""
    xp, samples = source.array_module, int(source.sample_count)
    basis = xp.asarray(covariates) @ covariate_whitener(xp, xp.asarray(covariates))
    starts = np.array([start for start, _stop in source.block_bounds])
    group = np.searchsorted(np.asarray(group_starts), starts, side="right")
    widths = np.array([stop - start for start, stop in source.block_bounds])
    counts = np.empty(widths.size, dtype=np.int64)
    for value in np.unique(group):
        own = group == value
        total = int(widths[own].sum())
        counts[own] = np.maximum(widths[own] * direction_count(samples, total) // total, 1)
    generator = np.random.default_rng(seed)
    people: list[np.ndarray] = []
    loadings: list[np.ndarray] = []
    for index, (_start, _stop, tile) in enumerate(source.blocks()):
        records = xp.asarray(generator.standard_normal((int(widths[index]), int(counts[index]))))
        for _round in range(2):
            image = tile.matmat(records)
            image -= _product(xp, basis, _cross(xp, basis, image))
            values, turn = xp.linalg.eigh(_cross(xp, image, image))
            kept = values > values[-1] * max(image.shape) * np.finfo(np.float64).eps
            directions = _product(xp, image, turn[:, kept] / xp.sqrt(values[kept]))
            records = tile.rmatmat(directions)
        people.append(np.asarray(_host(directions), dtype=np.float32))
        loadings.append(np.asarray(_host(records), dtype=np.float32))
    groups = tuple(tuple(np.flatnonzero(group == value).tolist()) for value in np.unique(group))
    return CohortDirections(np.hstack(people), tuple(loadings), groups)


def _product(xp: Any, left: Any, right: Any) -> Any:
    return host_kernels.product(left, right) if xp is np else left @ right


def _cross(xp: Any, left: Any, right: Any) -> Any:
    return host_kernels.cross(left, right) if xp is np else left.T @ right
