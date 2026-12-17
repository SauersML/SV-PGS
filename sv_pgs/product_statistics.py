"""Stage 0 without a Gram: everything a fit over the samples takes from the genotypes of its training set, from products with them.

A fit whose every product reads the samples needs no LD on disk. What it needs, the active records with their means and scales,
which of them are copies of another, their products with the covariates and targets, and the sizes of the Gram's columns for the
start of the empirical Bayes, takes two passes over the codes, about n (k + T + 2 PROBES) products a record. The Grams of
``genotype_statistics.compute_genotype_statistics`` take n times the block's width.

- First pass, a block at a time: exact integer moments; X_b' times the covariates, the targets and one random column; the copies
  (``_copies``); and X_b times PROBES random columns, added up over the blocks.
- Second pass: X' times that sum, less the covariates' part. With G = X'X and independent standard normal w, E (G w)_j^2 = ||G e_j||^2, so
  the mean square over the probes estimates each column's size, with every record it is in LD with, near or far.

The blocks are cut at a fixed width, never inside a group that stays together. Nothing here depends on where they are cut but the copies:
a record is a copy only of one in its own block, as in the pass with Grams.
"""
from __future__ import annotations

import contextvars
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba
import numpy as np
from numpy.typing import NDArray

from sv_pgs import host_kernels
from sv_pgs.code_products import CodeBlockTile
from sv_pgs.column_space import column_space
from sv_pgs.compiled import compiled
from sv_pgs.dosage_store import MAXIMUM_CODE, DosageStore
from sv_pgs.genotype_buffers import SIGNED_CODE_OFFSET
from sv_pgs.genotype_statistics import (
    ChromosomeSummary, DosageStoreTileSource, GenotypePassSummary, GenotypeSufficientStatistics, _assemble_statistics, _BlockSummary, _LdGramWriter,
)
from sv_pgs.ld_partition import cut_allowed_from_groups
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.phase_timer import timing
from sv_pgs.store_rows import StoreRowReader, begin, finish
from sv_pgs.training_codes import TrainingCodes

BLOCK_RECORDS = 8192
"""The records of a block, here and in the fit's own passes. Wider blocks make a product cheaper: with 100,000 people, 40,000 records and 16
processors this pass took 10.5 s at 512, 5.3 s at 2,048 and 3.4 s at 8,192. A block's codes are read whole, so they set the memory too."""

BLOCKS_READ = 3
"""The blocks whose codes Stage 0 holds at once: the one at work, the next one and the one being read."""

PROBES = 32
"""The random columns of the second pass. A sum over all records of ||G e_j||^2 comes out with a relative standard error of at most
sqrt(2 / PROBES), and with r equal eigenvalues of G of sqrt(2 / (PROBES r)). Only the start of the empirical Bayes reads it."""


@compiled(parallel=True, nogil=True)
def _moments(codes, sums, squares, largest):
    """Each record's sum and sum of squares over the samples, and its largest code as the store has it, modulo 256."""
    for row in numba.prange(codes.shape[0]):
        total, square, most = np.int64(0), np.int64(0), np.uint8(0)
        for value in codes[row]:
            total += np.int64(value)
            square += np.int64(np.int32(value) * np.int32(value))
            most = max(most, np.uint8(value + SIGNED_CODE_OFFSET))
        sums[row], squares[row], largest[row] = total, square, most


@compiled(nogil=True)
def _product(first, second):
    total = np.int64(0)
    for i in range(first.shape[0]):
        total += np.int64(np.int32(first[i]) * np.int32(second[i]))
    return total


def _borders(groups: NDArray[np.int64], width: int) -> NDArray[np.int64]:
    """Block borders at most ``width`` records apart, none inside a group; a wider group is a block of its own."""
    allowed = np.flatnonzero(cut_allowed_from_groups(groups))
    borders = [0]
    while borders[-1] < groups.shape[0]:
        last = int(np.searchsorted(allowed, borders[-1] + width, side="right")) - 1
        borders.append(int(allowed[last] if allowed[last] > borders[-1] else allowed[last + 1]))
    return np.array(borders, dtype=np.int64)


def block_borders(tiles: DosageStoreTileSource) -> dict[str, NDArray[np.int64]]:
    """Where each chromosome's candidate records are cut into blocks: the records and ``BLOCK_RECORDS`` decide it, never the machine."""
    return {name: _borders(np.asarray(tiles.unsplittable_groups(name), dtype=np.int64), BLOCK_RECORDS) for name in tiles.chromosomes()}


def _copies(
    codes: NDArray[np.int8], active: NDArray[np.int64], sums: NDArray[np.int64], variances: NDArray[np.int64], projection: NDArray[np.float64], tolerance: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
    """Each active record's representative, the first record it is a copy of, and its sign to it: +1, or -1 for a negated copy.

    Two standardized records are equal or opposite exactly if N_jk^2 = N_jj N_kk for N = n S - u u', with ``sums`` u and N's
    diagonal ``variances``, decided in Python's integers. Only records whose products with one random column, ``projection``, agree
    in size to within their rounding, ``tolerance``, can be, so only those are compared."""
    representative, sign = np.arange(active.shape[0], dtype=np.int64), np.ones(active.shape[0], dtype=np.float32)
    size = np.abs(projection)
    order = np.argsort(size, kind="stable")
    apart = np.diff(size[order]) > tolerance[order[1:]] + tolerance[order[:-1]]
    for run in np.split(order, np.flatnonzero(apart) + 1):
        firsts: list[int] = []
        for record in np.sort(run).tolist() if run.shape[0] > 1 else ():
            row = active[record]
            for first in firsts:
                other = active[first]
                product = codes.shape[1] * int(_product(codes[row], codes[other])) - int(sums[row]) * int(sums[other])
                if product * product == int(variances[row]) * int(variances[other]):
                    representative[record], sign[record] = first, 1.0 if product > 0 else -1.0
                    break
            else:
                firsts.append(record)
    return representative, sign


class _Rows:
    """The training samples' signed codes of consecutive candidate records, at most ``widest`` at once: read from the store once where
    ``keep`` gives codes to fill, then lying there, else every time. What the reads need is reserved before ``keep`` is asked, so that
    the kept codes, a cache, take only what is left."""

    def __init__(
        self, store: DosageStore, candidates: NDArray[np.int64], columns: NDArray[np.int64], widest: int, keep: Callable[[], TrainingCodes | None],
    ) -> None:
        self._candidates, self._count = candidates, columns.shape[0]
        self._reader = StoreRowReader(store, None if columns.shape[0] == store.n_samples else columns)
        broker = current_broker()
        if broker is not None:
            broker.reserve(HOST, BLOCKS_READ * widest * self._count, "Stage 0's blocks of codes").release_with(self)
        self._kept = keep()

    def read(self, first: int, last: int) -> NDArray[np.int8]:
        kept = self._kept if self._kept is not None and self._kept.off is None else None
        codes = np.empty((last - first, self._count), dtype=np.int8) if kept is None else kept.codes[first:last]
        if codes.shape[0] != last - first:  # the ledger took them back just now
            return self.read(first, last)
        if kept is None or not kept.filled[first:last].all():
            finish(self._reader.start(self._candidates[first:last], codes.view(np.uint8), SIGNED_CODE_OFFSET))
            if kept is not None:
                kept.filled[first:last] = True
        return codes

    def blocks(self, spans: list[tuple[int, int]]) -> Iterator[NDArray[np.int8]]:
        """Each span's codes, the next ones read meanwhile."""
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="stage0-read") as ahead:
            reads = [begin(ahead, contextvars.copy_context().run, self.read, *span) for span in spans[:1]]
            for following in [*spans[1:], None]:
                if following is not None:
                    reads.append(begin(ahead, contextvars.copy_context().run, self.read, *following))
                yield reads.pop(0).result()


def compute_product_statistics(
    store: DosageStore, candidates: NDArray[np.int64], sample_indices: NDArray[np.int64], covariates: NDArray[np.float64], targets: NDArray[np.float64],
    out_dir: Path, seed: int, keep: Callable[[], TrainingCodes | None] = lambda: None,
) -> GenotypeSufficientStatistics:
    """Stage 0 for one training set whose fit reads the samples: ``covariates`` [n, k], intercept included, and ``targets`` [n, T] follow
    ``sample_indices``, sorted store columns. The files in ``out_dir`` hold no Gram. The random columns are those of ``seed``. ``keep``
    gives codes made for these candidates and samples, which are filled on the way, or None."""
    started = time.perf_counter()
    columns = np.asarray(sample_indices, dtype=np.int64)
    if columns.ndim != 1 or np.any(np.diff(columns) <= 0):
        raise ValueError("sample_indices must be sorted, distinct store columns")
    covariates, targets = np.asarray(covariates, dtype=np.float64), np.asarray(targets, dtype=np.float64)
    if not covariates.shape[0] == targets.shape[0] == columns.shape[0]:
        raise ValueError("covariates and targets must have one row per training sample")
    count, width, target_count = columns.shape[0], covariates.shape[1], targets.shape[1]
    covariate_gram, covariate_target = covariates.T @ covariates, covariates.T @ targets
    _, singular, directions = column_space(covariates)
    inverse = (directions / singular**2) @ directions.T
    rng = np.random.default_rng(seed)
    probe = rng.standard_normal(count)
    operand = np.column_stack([covariates, targets, probe])
    # A product's rounding before its division by the scale: a sum of n terms, each at most MAXIMUM_CODE |probe|, less half of that
    # times the probe's own sum, so at most (n + 6) 1.5 MAXIMUM_CODE sum |probe| roundings of eps / 2; this is over twice as much.
    rounding = 2.0 * MAXIMUM_CODE * count * np.finfo(np.float64).eps * float(np.abs(probe).sum())
    tiles = DosageStoreTileSource(store, candidates)
    borders = block_borders(tiles)
    firsts = dict(zip(borders, np.cumsum([0, *(cuts[-1] for cuts in borders.values())]).tolist()))
    keys = [(name, start) for name, cuts in borders.items() for start in cuts[:-1].tolist()]
    spans = [(firsts[name] + start, firsts[name] + stop) for name, cuts in borders.items() for start, stop in zip(cuts[:-1].tolist(), cuts[1:].tolist())]
    rows = _Rows(store, np.asarray(candidates, dtype=np.int64), columns, max((last - first for first, last in spans), default=0), keep)
    writer = _LdGramWriter(out_dir, count, target_count, width)
    summaries: dict[tuple[str, int], tuple[int, _BlockSummary]] = {}
    held: list[tuple[NDArray[np.int64], dict[str, NDArray]]] = []
    image = np.zeros((count, PROBES))
    for (name, start), codes in zip(keys, rows.blocks(spans)):
        sums, squares, largest = (np.empty(codes.shape[0], dtype=kind) for kind in (np.int64, np.int64, np.uint8))
        host_kernels.launch(_moments, codes, sums, squares, largest)
        if largest.max() > MAXIMUM_CODE:
            raise ValueError(f"a dosage code above {MAXIMUM_CODE} (missing) reached Stage 0")
        variances = count * squares - sums * sums
        means, scales = sums / count, np.sqrt(variances.astype(np.float64)) / count
        active = np.flatnonzero(variances > 0)
        products = CodeBlockTile.from_rows(codes, active, means[active], scales[active]).rmatmat(operand)
        representative, sign = _copies(codes, active, sums, variances, products[:, -1], rounding / scales[active])
        own = np.flatnonzero(representative == np.arange(active.shape[0]))
        chosen, cross, score = active[own], products[own, :width], products[own, width:-1]
        if chosen.size:
            CodeBlockTile.from_rows(codes, chosen, means[chosen], scales[chosen]).accumulate_matmat(
                rng.standard_normal((chosen.size, PROBES)), image, 0.5 * np.finfo(np.float64).eps)
        loading = cross @ inverse
        held.append((chosen, {"score": score - loading @ covariate_target, "cross": cross, "diagonal": 1.0 - np.einsum("jk,jk->j", loading, cross) / count}))
        summaries[name, start] = start + codes.shape[0], _BlockSummary(
            active=variances > 0, means=means, scales=scales, representative=representative, sign=sign, reduced_count=int(chosen.size),
        )
    first_pass = time.perf_counter() - started
    image -= host_kernels.product(covariates, inverse @ host_kernels.cross(covariates, image))
    for (name, start), (chosen, arrays), codes in zip(keys, held, rows.blocks(spans)):
        summary, sizes = summaries[name, start][1], np.zeros(0)
        if chosen.size:
            sizes = np.mean(np.square(CodeBlockTile.from_rows(codes, chosen, summary.means[chosen], summary.scales[chosen]).rmatmat(image)), axis=1)
        writer.append(name, start, {**arrays, "square_columns": sizes}, {"square_sum": float(sizes.sum())})
    seconds = time.perf_counter() - started
    passes = GenotypePassSummary({name: ChromosomeSummary(name, cuts, np.zeros(0, dtype=np.int64), 0, seconds) for name, cuts in borders.items()}, seconds)
    statistics = _assemble_statistics(
        tiles, passes, summaries, writer, count, BLOCK_RECORDS, covariate_gram, inverse, int(np.linalg.matrix_rank(covariates)) if width else 0, covariate_target,
        targets.T @ targets,
    )
    timing("stage0", time.perf_counter() - started, blocks=statistics.ld.block_count, first_pass=first_pass)
    return statistics
