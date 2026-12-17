"""A cohort's genotypes as a few directions of its people: what prepares every trait's curvature solve on a card (``card_solves``).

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
from sv_pgs.code_products import random_rows
from sv_pgs.dual_solve import covariate_whitener
from sv_pgs.memory_broker import HOST, current_broker, to_host
from sv_pgs.phase_timer import part, timing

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


def direction_bytes(samples: int, chromosomes: Sequence[int], block_records: int) -> int:
    """The most that the directions of blocks of ``block_records`` take, where each chromosome has so many records: their loadings in single precision, a
    direction or more for each block, and the matrix between a chromosome's directions."""
    counts = [direction_count(samples, records) for records in chromosomes]
    loadings = sum(min(block_records, records) * count + records for records, count in zip(chromosomes, counts, strict=True))
    return np.dtype(np.float32).itemsize * loadings + np.dtype(np.float64).itemsize * sum(count**2 for count in counts)


@part("directions")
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
    generator, broker = np.random.default_rng(seed), current_broker()
    loadings: list[np.ndarray] = []
    middles: list[tuple[tuple[int, ...], F64Array]] = []
    for index, (_start, _stop, tile) in enumerate(source.blocks()):
        members = np.flatnonzero(group == group[index])
        if index == members[0]:
            if broker is not None:
                lease = broker.reserve(HOST, samples * int(counts[members].sum()) * np.dtype(np.float64).itemsize, "the people's part of a chromosome's directions")
            people = np.empty((samples, int(counts[members].sum())))  # Z_b of the group's blocks
        records = xp.asarray(random_rows(generator, tile, int(counts[index])))
        for _round in range(2):
            image = timed("products_s", tile.matmat, records)
            image -= _product(xp, basis, _cross(xp, basis, image))
            gram = _cross(xp, image, image)
            gram += (float(xp.trace(gram)) * gram.shape[0] * _EPSILON + _TINY) * xp.eye(gram.shape[0])
            directions = _product(xp, image, xp.linalg.inv(xp.linalg.cholesky(gram)).T)
            records = timed("products_s", tile.rmatmat, directions)
        loadings.append(np.asarray(to_host(records), dtype=np.float32))
        last = int(counts[members[0] : index + 1].sum())
        people[:, last - int(counts[index]) : last] = to_host(directions)
        if index == members[-1]:
            middles.append((tuple(members.tolist()), timed("between_s", _between, people, counts[members])))
            del people
            if broker is not None:
                lease.release()
    found = CohortDirections(tuple(loadings), tuple(middles))
    timing("directions", time.perf_counter() - started, directions=found.count, blocks=len(loadings), groups=len(middles), **spent)
    return found


def _between(people: F64Array, counts: Sequence[int]) -> F64Array:
    """Z'Z over the directions of a group's blocks, ``counts`` of each: a block's own are orthonormal, the short ones too by what they stand for."""
    square, stop = host_kernels.cross(people, people), 0
    middle = 0.5 * (square + square.T)
    for count in counts:
        start, stop = stop, stop + int(count)
        middle[start:stop, start:stop] = np.eye(stop - start)
    return middle


def _product(xp: Any, left: Any, right: Any) -> Any:
    return host_kernels.product(left, right) if xp is np else left @ right


def _cross(xp: Any, left: Any, right: Any) -> Any:
    return host_kernels.cross(left, right) if xp is np else left.T @ right
