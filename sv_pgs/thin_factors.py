"""A cohort's genotypes as a few directions of its people: what prepares every trait's curvature solve (``band_solve``).

For the standardized columns X_b [n, p_b] of one block, less the covariates' part, and a random B [p_b, r] let Z_b be an orthonormal
basis of X_b B. Then X_b ~ Z_b N_b' with N_b = X_b'Z_b, and N_b as the next B turns Z_b towards the leading directions. Two blocks' X_a'X_b
is N_a (Z_a'Z_b) N_b', however far apart they lie. A trait that weighs the people by W has N_a (Z_a'W Z_b) N_b', for which its mean weight
times Z_a'Z_b stands: the genotypes are read once for a cohort, and nothing is made again for a trait or where its weights move.

What this misses a solve with the true products makes good, so the directions need be neither the leading ones nor many.

Z_b = Y (G + e I)^-1/2 for an image Y with G = Y'Y, up to a turn, and e about the rounding of G. A direction that G tells from the others has
length one, one that depends on them is short, and Z_b Z_b' is never more than the projection onto the columns. So N_b N_b' is never more
than X_b'X_b, and what a short direction lacks is left to the records' own parts. No direction has to be dropped, in any block.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from sv_pgs import host_kernels
from sv_pgs._typing import F64Array
from sv_pgs.dual_solve import covariate_whitener
from sv_pgs.memory_broker import to_host
from sv_pgs.phase_timer import timing

_EPSILON, _TINY = float(np.finfo(np.float64).eps), float(np.finfo(np.float64).tiny)


@dataclass(frozen=True)
class CohortDirections:
    """``loadings`` N_b [p_b, r_b], float32, by the source's blocks; ``middles``: the consecutive blocks between which there is LD to
    carry, a chromosome's, each time with Z'Z over their directions."""

    loadings: tuple[np.ndarray, ...]
    middles: tuple[tuple[tuple[int, ...], F64Array], ...]

    @property
    def count(self) -> int:
        return sum(part.shape[1] for part in self.loadings)

    @property
    def nbytes(self) -> int:
        return sum(part.nbytes for part in self.loadings) + sum(middle.nbytes for _blocks, middle in self.middles)


def direction_count(samples: int, variants: int) -> int:
    """R with R^3 = n p: the small matrix of R directions is then factored in about the arithmetic of one product with the
    genotypes, which it has to save to be worth making. Never more than there are people or records."""
    return min(int(np.cbrt(float(samples) * variants)), samples, variants)


def cohort_directions(source: Any, covariates: Any, group_starts: Sequence[int], seed: int) -> CohortDirections:
    """The directions of ``source``'s blocks (``dual_solve.DualTileSource``): two products with the genotypes and two back. A group
    of blocks begins where a block holds the first record of ``group_starts`` (a chromosome's), and shares ``direction_count``
    directions among its blocks by their records."""
    started, spent = time.perf_counter(), {"products_s": 0.0, "between_s": 0.0}

    def timed(part: str, work: Callable[..., Any], *given: Any) -> Any:
        began = time.perf_counter()
        result = work(*given)
        spent[part] += time.perf_counter() - began
        return result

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
    people: list[np.ndarray] = []  # Z_b of the blocks of the group at hand
    loadings: list[np.ndarray] = []
    middles: dict[int, F64Array] = {}
    for index, (_start, _stop, tile) in enumerate(source.blocks()):
        records = xp.asarray(generator.standard_normal((int(widths[index]), int(counts[index]))))
        for _round in range(2):
            image = timed("products_s", tile.matmat, records)
            image -= _product(xp, basis, _cross(xp, basis, image))
            gram = _cross(xp, image, image)
            gram += (float(xp.trace(gram)) * gram.shape[0] * _EPSILON + _TINY) * xp.eye(gram.shape[0])
            directions = _product(xp, image, xp.linalg.inv(xp.linalg.cholesky(gram)).T)
            records = timed("products_s", tile.rmatmat, directions)
        loadings.append(np.asarray(to_host(records), dtype=np.float32))
        value, own = int(group[index]), np.asarray(to_host(directions), dtype=np.float64)
        if value not in middles:
            people, middles[value] = [], np.zeros((0, 0))
        beside = timed("between_s", _beside, people, own)
        middles[value] = np.block([[middles[value], beside], [beside.T, np.eye(own.shape[1])]])
        people.append(own.astype(np.float32))
    found = CohortDirections(tuple(loadings), tuple((tuple(np.flatnonzero(group == value).tolist()), middle) for value, middle in middles.items()))
    timing("directions", time.perf_counter() - started, directions=found.count, blocks=len(loadings), groups=len(middles), **spent)
    return found


def _beside(people: Sequence[np.ndarray], own: F64Array) -> F64Array:
    """The products of a block's directions with those of the blocks before it."""
    return np.vstack([np.zeros((0, own.shape[1])), *(host_kernels.promoted_product(other, own, transposed=True) for other in people)])


def _product(xp: Any, left: Any, right: Any) -> Any:
    return host_kernels.product(left, right) if xp is np else left @ right


def _cross(xp: Any, left: Any, right: Any) -> Any:
    return host_kernels.cross(left, right) if xp is np else left.T @ right
