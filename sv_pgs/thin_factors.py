"""A cohort's genotypes as a few directions of its people: what prepares every trait's curvature solve (``band_solve``).

For the standardized columns X_b [n, p_b] of one block, less the covariates' part, and a random B [p_b, r] let Z_b be an orthonormal
basis of X_b B. Then X_b ~ Z_b N_b' with N_b = X_b'Z_b, and N_b as the next B turns Z_b towards the leading directions. Two blocks' X_a'X_b
is N_a (Z_a'Z_b) N_b', however far apart they lie. A trait that weighs the people by W has N_a (Z_a'W Z_b) N_b', for which its mean weight
times Z_a'Z_b stands: the genotypes are read once for a cohort, and nothing is made again for a trait or where its weights move.

What this misses a solve with the true products makes good, so the directions need be neither the leading ones nor many. But where the
data say more of a record than its prior does, its LD outside the directions costs a solve product after product, however many
directions there are. What they leave of such a strong record becomes one more direction of its block (``with_strong_records``).

Z_b = Y (G + e I)^-1/2 for an image Y with G = Y'Y, up to a turn, and e about the rounding of G. A direction that G tells from the others has
length one, one that depends on them is short, and Z_b Z_b' is never more than the projection onto the columns. So N_b N_b' is never more
than X_b'X_b, and what a short direction lacks is left to the records' own parts. No direction has to be dropped, in any block.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Callable, Sequence

import numpy as np
from scipy.linalg import solve_triangular

from sv_pgs import host_kernels
from sv_pgs._typing import F64Array
from sv_pgs.code_products import random_rows
from sv_pgs.dual_solve import BlockWork, covariate_whitener
from sv_pgs.memory_broker import HOST, current_broker, to_host
from sv_pgs.phase_timer import part, timing

_EPSILON, _TINY = float(np.finfo(np.float64).eps), float(np.finfo(np.float64).tiny)
_SINGLE = float(np.finfo(np.float32).eps)
_TOGETHER = 8
"""The strong records whose products are made at once, always as many: the libraries choose their instructions by a call's shape."""


@dataclass(frozen=True)
class CohortDirections:
    """``loadings`` N_b [p_b, r_b], float32, by the source's blocks; ``middles``: the consecutive blocks between which there is LD to
    carry, a chromosome's, each time with Z'Z over their directions. ``remainders``: for each record that was strong in some solve
    X_b'x_j - N_b N_b[j]', what its block's directions leave of its products there, float32: made once, for every trait. ``covariates``: whose part is out of the products."""

    loadings: tuple[np.ndarray, ...]
    middles: tuple[tuple[tuple[int, ...], F64Array], ...]
    covariates: Any = field(compare=False)
    remainders: dict[int, np.ndarray] = field(default_factory=dict, compare=False)

    @cached_property
    def held(self) -> F64Array:
        """What the directions hold of each record's square."""
        return np.concatenate([np.einsum("ij,ij->i", part, part, dtype=np.float64) for part in self.loadings])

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
    found = CohortDirections(tuple(loadings), tuple(middles), covariates)
    timing("directions", time.perf_counter() - started, directions=found.count, blocks=len(loadings), groups=len(middles), **spent)
    return found


def with_strong_records(
    directions: CohortDirections, source: Any, scale: float, precision: F64Array, omega: F64Array,
) -> tuple[list[tuple[np.ndarray, ...]], list[tuple[tuple[int, ...], F64Array]], int]:
    """The loadings and middles that prepare R = diag(t) + Xp'Xp / sigma^2 (``band_solve.ThinPreparation``), and how many records are strong.

    ``scale`` is the trait's mean weight over its noise, ``omega`` the diagonal of Xp'Xp / sigma^2. A record is strong where
    what the directions leave of its omega is more than |t|. With C = X_b'X_b - N_b N_b' and S a block's strong records, the
    loadings C_S (C_SS)^-1/2 are those of their remainders x_j - Z_b N_b[j]', which are orthogonal to Z_b: N_b N_b' and theirs together are
    never more than X_b'X_b, and equal to it in the columns S. Their products with other blocks' directions are left out."""
    strong = np.flatnonzero(omega - scale * directions.held > np.abs(precision))
    missing = np.array([record for record in strong.tolist() if record not in directions.remainders], dtype=np.int64)
    bounds = source.block_bounds
    if missing.size:
        broker = current_broker()
        if broker is not None:
            size = sum((stop - start) * int(np.count_nonzero((missing >= start) & (missing < stop))) for start, stop in bounds)
            broker.reserve(HOST, size * np.dtype(np.float32).itemsize, "the strong records' products").release_with(directions)
        directions.remainders.update(source.together(_remainders, (directions, missing)))
    loadings: list[tuple[np.ndarray, ...]] = []
    for (start, stop), part in zip(bounds, directions.loadings):
        own = strong[(strong >= start) & (strong < stop)]
        if not own.size:
            loadings.append((part,))
            continue
        columns = np.column_stack([directions.remainders[record] for record in own.tolist()]).astype(np.float64)
        square = columns[own - start]
        # Rounding N_b and C to float32 moves C_SS by less than this.
        square[np.diag_indices_from(square)] += 2.0 * _SINGLE * float(np.trace(square) + np.sum(directions.held[own])) + _TINY
        roots = np.linalg.cholesky(0.5 * (square + square.T))
        loadings.append((part, solve_triangular(roots, columns.T, lower=True, check_finite=False).T.astype(np.float32)))
    middles = []
    for blocks, middle in directions.middles:
        starts = np.cumsum([0, *(sum(part.shape[1] for part in loadings[block]) for block in blocks)])
        general = np.concatenate([first + np.arange(directions.loadings[block].shape[1]) for first, block in zip(starts, blocks)])
        whole = np.eye(int(starts[-1]))
        whole[np.ix_(general, general)] = middle
        middles.append((blocks, scale * whole))
    return loadings, middles, strong.size


def _remainders(source: Any, wanted: list[tuple[CohortDirections, np.ndarray]]) -> BlockWork:
    """For each (directions, records): the records' ``CohortDirections.remainders``. One read, there and back in each block."""
    found: list[dict[int, np.ndarray]] = [{} for _request in wanted]
    places = {start: index for index, (start, _stop) in enumerate(source.block_bounds)}
    module = source.array_module
    held = [module.asarray(directions.covariates) for directions, _records in wanted]
    bases = {str(number): covariates @ covariate_whitener(module, covariates) for number, covariates in enumerate(held)}

    def block(start: int, stop: int, tile: Any, shared: dict, _rows: dict) -> None:
        for number, (directions, records) in enumerate(wanted):
            asked = records[(records >= start) & (records < stop)] - start
            # Which of them other fits have asked for before follows from the free memory: beside any others, a record's are the same to the bit.
            for first in range(0, asked.size, _TOGETHER):
                own = np.resize(asked[first : first + _TOGETHER], _TOGETHER)
                image, basis = tile.columns(own), shared[str(number)]
                image = image - _product(module, basis, _cross(module, basis, image))
                part = directions.loadings[places[start]].astype(np.float64)
                columns = np.asarray(to_host(tile.rmatmat(image)), dtype=np.float64) - part @ part[own].T
                found[number].update(zip((own + start).tolist(), columns.T.astype(np.float32)))

    return BlockWork(block=block, shared=bases, answers=lambda: found)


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
