"""Stage 0 without a Gram: everything a fit over the samples takes from the genotypes of its training set, from products with them.

A fit whose every product reads the samples needs no LD on disk. What it needs, the active records with their means and scales,
which of them are copies of another, their products with the covariates and targets, and the sizes of the Gram's columns for the
start of the empirical Bayes, takes about n (k + T + 2 PROBES) products a record.

- A block at a time, X_b' times an orthonormal basis of the covariates, the targets and one random column, and the copies (``_copies``). The
  packed codes come with their moments, exact integers. A record is active if it varies, and not only as the covariates do: one whose
  carriers are exactly the members of an ancestry group has no effect the data could tell from the group's.
- Without the copies, X times PROBES random columns, and X' times that sum less the covariates' part. With G = X'X and independent
  standard normal w, E (G w)_j^2 = ||G e_j||^2, so the mean square over the probes estimates each column's size, with every record it is
  in LD with, near or far.

The blocks are cut at a fixed width, never inside a group that stays together. Nothing here depends on where they are cut but the copies:
a record is a copy only of one in its own block.

The products are made where the fit makes its own (``StoreGenotypeBlockSource``), on the processors or on a card. The borders, the copies
and the random columns are the processors' in both, so both find the same records with the same means and scales. Their scores differ by
float64's rounding, and the columns' sizes, which are estimates, by float32's.
"""
from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Iterator
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sv_pgs import host_kernels
from sv_pgs.code_products import CodeBlockTile, random_rows
from sv_pgs.column_space import column_space
from sv_pgs.compiled import compiled
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.dosage_store import MAXIMUM_CODE, DosageStore
from sv_pgs.genotype_statistics import GenotypeSufficientStatistics
from sv_pgs.memory_broker import to_host
from sv_pgs.phase_timer import timing
from sv_pgs.progress import log
from sv_pgs.shared_codes import SharedCodes, stretch
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from sv_pgs.tie_map import tie_map_from_representatives
from sv_pgs.training_codes import TrainingCodes

BLOCK_RECORDS = 8192
"""The records of a block, here and in the fit's own passes. Wider blocks make a product cheaper: with 100,000 people, 40,000 records and 16
processors this pass took 10.5 s at 512, 5.3 s at 2,048 and 3.4 s at 8,192."""

PROBES = 32
"""The random columns for the sizes. A sum over all records of ||G e_j||^2 comes out with a relative standard error of at most
sqrt(2 / PROBES), and with r equal eigenvalues of G of sqrt(2 / (PROBES r)). Only the start of the empirical Bayes reads it."""

_EXACT, _ESTIMATE = float(np.finfo(np.float64).eps) / 2.0, float(np.finfo(np.float32).eps)
"""The relative errors a card's products are allowed: of the scores and copies, and of the sizes. The processors' are exact in both."""


@compiled(nogil=True)
def _product(codes, first, second, people):
    """The sum over the people of the products of two records' signed codes."""
    mine, other = stretch(codes, first, 0, people, np.empty(people, np.int8)), stretch(codes, second, 0, people, np.empty(people, np.int8))
    total = np.int64(0)
    for i in range(people):
        total += np.int64(np.int32(mine[i]) * np.int32(other[i]))
    return total


def _borders(groups: NDArray[np.int64], width: int) -> NDArray[np.int64]:
    """Block borders at most ``width`` records apart, none inside a group; a wider group is a block of its own."""
    allowed = np.flatnonzero(np.concatenate([[True], groups[1:] != groups[:-1], [True]]))
    borders = [0]
    while borders[-1] < groups.shape[0]:
        last = int(np.searchsorted(allowed, borders[-1] + width, side="right")) - 1
        borders.append(int(allowed[last] if allowed[last] > borders[-1] else allowed[last + 1]))
    return np.array(borders, dtype=np.int64)


def block_borders(store: DosageStore, candidates: NDArray[np.int64]) -> list[NDArray[np.int64]]:
    """For each chromosome with candidate records, where these are cut into blocks, as positions among all of them: the records and
    ``BLOCK_RECORDS`` decide it, never the machine. Neighbours of one ``group_first`` (a bubble, one position, a repeat locus) stay together."""
    groups = np.asarray(store.variant_table.group_first, dtype=np.int64)[candidates]
    ends = np.searchsorted(candidates, store.chromosome_starts).tolist()
    return [first + _borders(groups[first:last], BLOCK_RECORDS) for first, last in zip(ends[:-1], ends[1:]) if last > first]


def _copies(
    codes: SharedCodes, active: NDArray[np.int64], sums: NDArray[np.int64], variances: NDArray[np.int64], projection: NDArray[np.float64], tolerance: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
    """The representative of each of the records ``active`` of ``codes``, the first one it is a copy of, and its sign to it: +1, or -1
    for a negated copy.

    Two standardized records are equal or opposite exactly if N_jk^2 = N_jj N_kk for N = n S - u u', with their ``sums`` u and N's
    diagonal ``variances``, decided in Python's integers. Only records whose products with one random column, ``projection``, agree
    in size to within their rounding, ``tolerance``, can be, so only those are compared."""
    representative, sign = np.arange(active.shape[0], dtype=np.int64), np.ones(active.shape[0], dtype=np.float32)
    size = np.abs(projection)
    order = np.argsort(size, kind="stable")
    apart = np.diff(size[order]) > tolerance[order[1:]] + tolerance[order[:-1]]
    for run in np.split(order, np.flatnonzero(apart) + 1):
        firsts: list[int] = []
        for record in np.sort(run).tolist() if run.shape[0] > 1 else ():
            for first in firsts:
                product = codes.people * int(_product(codes.arrays, active[record], active[first], codes.people)) - int(sums[record]) * int(sums[first])
                if product * product == int(variances[record]) * int(variances[first]):
                    representative[record], sign[record] = first, 1.0 if product > 0 else -1.0
                    break
            else:
                firsts.append(record)
    return representative, sign


def _tiles(source: StoreGenotypeBlockSource, blocks: list[NDArray[np.int64]]) -> Iterator[CodeBlockTile | None]:
    """The tile of each of ``blocks``, None for one without a record. The read is run past its last tile: only then are its codes held for
    the next one."""
    tiles = (tile for _block, tile in source.iter_tiles())
    for rows in blocks:
        yield next(tiles) if rows.size else None
    next(tiles, None)


def _by_target(matrix: NDArray[np.float64], targets: NDArray[np.float64]) -> NDArray[np.float64]:
    """``matrix`` @ ``targets``, a target at a time. A library's product has other last digits when other columns stand beside it, and a target's statistics
    are the same whichever targets are made with it."""
    product = np.empty((matrix.shape[0], targets.shape[1]))
    for target in range(targets.shape[1]):
        product[:, target] = matrix @ np.ascontiguousarray(targets[:, target])
    return product


def compute_product_statistics(
    store: DosageStore, codes: TrainingCodes, covariates: NDArray[np.float64], targets: NDArray[np.float64], seed: int, budget: ComputeBudget,
    workspace_bytes: int,
) -> GenotypeSufficientStatistics:
    """Stage 0 for one training set whose fit reads the samples: the people and records of ``codes``, whose sites ``store`` has.
    ``covariates`` [n, k], intercept included, and ``targets`` [n, T] follow the people. The random columns are those of
    ``seed``. The products are made on the current device of ``budget``, in ``workspace_bytes`` there beside the codes."""
    started = time.perf_counter()
    covariates, targets = np.asarray(covariates, dtype=np.float64), np.asarray(targets, dtype=np.float64)
    if not covariates.shape[0] == targets.shape[0] == codes.people:
        raise ValueError("covariates and targets must have one row per training sample")
    count = codes.people
    covariate_target = _by_target(covariates.T, targets)
    basis, singular, directions = column_space(covariates)
    rank, basis_target = singular.shape[0], _by_target(basis.T, targets)
    rng = np.random.default_rng(seed)
    probe = rng.standard_normal(count)
    operand = np.column_stack([basis, targets, probe])
    # A product's rounding before its division by the scale: a sum of n terms, each at most MAXIMUM_CODE |v| for a column v, less half
    # of that times v's own sum, so at most (n + 6) 1.5 MAXIMUM_CODE sum |v| roundings of eps / 2; this is over twice as much.
    rounding = 2.0 * MAXIMUM_CODE * count * np.finfo(np.float64).eps * np.abs(operand).sum(axis=0)
    borders = block_borders(store, codes.candidates)
    spans = [span for cuts in borders for span in zip(cuts[:-1].tolist(), cuts[1:].tolist())]
    variances = count * codes.squares - codes.sums * codes.sums
    means, scales = codes.sums / count, np.sqrt(variances.astype(np.float64)) / count

    def source_of(blocks: list[NDArray[np.int64]]) -> StoreGenotypeBlockSource:
        records, rows = np.concatenate(blocks), [block for block in blocks if block.size]
        return StoreGenotypeBlockSource(codes, [codes.candidates[block] for block in rows], rows, means[records], scales[records], budget, workspace_bytes)

    varying = [first + np.flatnonzero(variances[first:last] > 0) for first, last in spans]
    active: list[NDArray[np.int64]] = []
    chosen: list[NDArray[np.int64]] = []
    found: defaultdict[str, list[NDArray]] = defaultdict(list)
    count_before = 0
    source = source_of(varying)
    left: Any = None
    for rows, tile in zip(varying, _tiles(source, varying), strict=True):
        products = np.zeros((0, operand.shape[1]))
        if tile is not None:
            left = tile.sample_operand(operand, _EXACT) if left is None else left
            products = to_host(tile.rmatmat(left))
        # Of a record's n the covariates leave this; where it is only rounding, the data say nothing about the record's effect.
        inside = products[:, :rank]
        seen = count - np.square(inside).sum(axis=1) > 2.0 * np.abs(inside) @ rounding[:rank] / scales[rows]
        rows, products = rows[seen], products[seen]
        representative, sign = _copies(codes, rows, codes.sums[rows], variances[rows], products[:, -1], rounding[-1] / scales[rows])
        own = np.flatnonzero(representative == np.arange(rows.shape[0]))
        active.append(rows)
        chosen.append(rows[own])
        loading, score = products[own, :rank], products[own, rank:-1]
        for name, values in dict(
            representatives=count_before + representative, signs=sign, score=score - _by_target(loading, basis_target),
            covariate_cross=loading @ (singular[:, None] * directions.T), diagonal=1.0 - np.square(loading).sum(axis=1) / count,
        ).items():
            found[name].append(values)
        count_before += rows.shape[0]
    first_pass = time.perf_counter() - started
    source, left = source_of(chosen), None
    total = source.array_module.zeros((count, PROBES))
    for tile in _tiles(source, chosen):
        if tile is not None:
            tile.accumulate_matmat(source.array_module.asarray(random_rows(rng, tile, PROBES)), total, _ESTIMATE)
    image = to_host(total)
    image -= host_kernels.product(basis, host_kernels.cross(basis, image))
    for tile in _tiles(source, chosen):
        sizes = np.zeros(0)
        if tile is not None:
            left = tile.sample_operand(image, _ESTIMATE) if left is None else left
            sizes = np.mean(np.square(to_host(tile.rmatmat(left))), axis=1)
        found["square_columns"].append(sizes)
    records = np.concatenate(active)
    whole = {name: np.ascontiguousarray(np.concatenate(found.pop(name))) for name in list(found)}  # never all of it twice
    boundaries = np.cumsum([0, *(rows.shape[0] for rows in chosen)])
    statistics = GenotypeSufficientStatistics(
        sample_count=count, active_rows=codes.candidates[records], means=means[records], scales=scales[records],
        tie_map=tie_map_from_representatives(whole.pop("representatives"), whole.pop("signs")), block_boundaries=boundaries,
        chromosome_starts=boundaries[np.cumsum([0, *(cuts.shape[0] - 1 for cuts in borders)])[:-1]],
        covariate_gram_pseudo_inverse=(directions / singular**2) @ directions.T, covariate_rank=rank, covariate_target=covariate_target,
        target_gram=np.array([_by_target(target[None], targets)[0] for target in np.ascontiguousarray(targets.T)]), **whole,
    )
    seconds = time.perf_counter() - started
    log(f"stage0: {records.shape[0]:,} active variants, {int(boundaries[-1]):,} reduced columns in {len(chosen):,} blocks in {seconds:.1f}s")
    timing("stage0", seconds, blocks=len(chosen), first_pass=first_pass)
    return statistics
