"""Scoring of every fitted model over the uint8 dosage store.

A model is a posterior over standardized genotype columns x_j = (s_j - mu_j) / sigma_j of the signed codes s = code - 127, with
the training samples' mean and population SD. Its genetic score is

    g_i = sum_j beta_j x_ij = sum_j w_j s_ij - sum_j w_j mu_j,   w_j = beta_j / sigma_j,

so a coefficient vector is one column of weights and one offset. One read of the codes, only of chunks with a row in use,
scores every column that fits in memory beside it; more columns are another read.

Codes, weights and sums are fp64. On the CPU each score adds its rows one at a time in store order whatever the blocks,
threads or other samples (``_add_products``), so a person's score is the same to the bit in any batch.

K draws beta^(k) of the effects from the law the fit represents the posterior by (``draw_laws``) are K more columns, and

    v_i = (1 / K) sum_k (g_i^(k) - g_i)^2

estimates the score's variance under that law without bias, as g_i is known exactly. Under a product law that is neither an
upper nor a lower bound on the posterior's variance where members are in LD."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from threadpoolctl import threadpool_limits

from sv_pgs import shared_codes
from sv_pgs._typing import F64Array, I64Array, NDArray, U8Array
from sv_pgs.code_arrays import DEFAULT_INNER_CHUNK_ROWS
from sv_pgs.compiled import compiled
from sv_pgs.compute_budget import ComputeBudget, _cupy_device_context, _try_import_cupy
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import StoreRowReader, finish
from sv_pgs.draw_laws import SampledDraws
from sv_pgs.memory_broker import HOST, begin, broker_for, device_pool, each
from sv_pgs.progress import log

SIGNED_CODE_OFFSET = float(shared_codes.SIGNED_CODE_OFFSET)
"""A float: a uint8 code less a whole number would stay a uint8 and wrap around."""
# float64 itemsize.
_FLOAT64_BYTES = 8
# One load and one store of a running sum per 4 products; no result depends on it.
_ROWS_AT_ONCE = 4
# 32 rows x 64 samples of fp64 are 16 KB, half the L1 data cache of an x86-64 core; no result depends on it.
_TILE_ROWS = 32
_TILE_SAMPLES = 64
"""The rows and samples whose fp64 codes ``_add_products`` holds at once."""
# Measured: 8 workers scored faster with more rows each from 64 to 1,024, and no faster at 2,048, 4,096 and 7,500; no result depends on it.
_WORKER_ROWS = 1024
"""A CPU block's rows per worker, who draws them as one tile: a tile of draws has a cost of its own, which holds up the
other workers."""


class CodeStore(Protocol):
    """What the scorer reads through a ``StoreRowReader``: a ``dosage_store.DosageStore``, or uint8 codes behind the same
    four names."""

    n_samples: int
    chromosome_starts: I64Array
    reader_threads: int

    def read_codes(self, start: int, stop: int, sample_indices: NDArray | None, out: U8Array) -> U8Array: ...


@dataclass(frozen=True)
class ScoringModel:
    """One fitted model in store rows and signed-code units: ``coefficients`` are the posterior-mean effects of the standardized
    columns at ``store_rows``, tied variants each with their own, ``posterior_draws`` K draws of them, ``alpha`` the
    covariates' coefficients, the intercept first, and ``predictive_intercept_shift`` calibrates a binary model's predictive, whose predictor has the variance
    ``genetic_variance`` beyond the covariates' own (``binary_likelihood.shared_genetic_variance``; 0 for a quantitative model). Given the effects the covariates'
    coefficients have the covariance S S', S = ``covariate_spread``: a covariate that hardly varies has a coefficient so uncertain that the rounding of S S' would
    be more than a person's whole variance. ``draw_spread``: the effects have moved since the draws' law was fitted (``related_traits``), and a draw's distance from the draws' own mean, times this,
    is its distance from the effects; None where they are those of the law. In a model carried over to other people's records (``other_records``), ``constant`` is what those it lacks are
    expected to add to everybody's score, the mean one's and each draw's, and ``missing_variance`` how much the score would vary with what isn't known of them, if the people were like those of the fit;
    ``strays``, for each person of that store, by how much more it does because they aren't (``other_records.further_off``)."""

    store_rows: I64Array
    signed_means: F64Array
    signed_scales: F64Array
    coefficients: F64Array
    posterior_draws: SampledDraws
    alpha: F64Array
    trait_type: TraitType
    predictive_intercept_shift: float
    genetic_variance: float
    covariate_draws: F64Array
    covariate_spread: F64Array
    draw_spread: float | None = None
    constant: F64Array | None = None
    missing_variance: float = 0.0
    strays: F64Array | None = None

    def __post_init__(self) -> None:
        rows = np.asarray(self.store_rows)
        if rows.ndim != 1 or rows.dtype != np.int64:
            raise ValueError("store_rows must be a 1-D int64 array.")
        if rows.size and (rows[0] < 0 or np.any(np.diff(rows) <= 0)):
            raise ValueError("store_rows must be sorted, distinct and non-negative.")
        for name in ("signed_means", "signed_scales", "coefficients"):
            values = np.asarray(getattr(self, name))
            if values.shape != rows.shape or values.dtype != np.float64:
                raise ValueError(f"{name} must be float64 with one entry per store row.")
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must be finite.")
        if np.any(self.signed_scales <= 0.0):
            raise ValueError("signed_scales must be positive; inactive rows carry no model column.")
        members, draw_count = self.posterior_draws.shape
        if members != rows.shape[0]:
            raise ValueError("posterior_draws must have one member per store row.")
        if not 0.0 <= self.genetic_variance < math.inf:
            raise ValueError("genetic_variance must be finite and non-negative.")
        alpha = np.asarray(self.alpha)
        if alpha.ndim != 1 or alpha.size < 1 or alpha.dtype != np.float64 or not np.all(np.isfinite(alpha)):
            raise ValueError("alpha must be a finite float64 vector with the intercept first.")
        if self.covariate_draws.shape != (alpha.size, draw_count) or not np.all(np.isfinite(self.covariate_draws)):
            raise ValueError("covariate_draws must be finite [covariates, draws] conditional means paired with posterior_draws.")
        if self.covariate_spread.ndim != 2 or self.covariate_spread.shape[0] != alpha.size or not np.all(np.isfinite(self.covariate_spread)):
            raise ValueError("covariate_spread must be finite [covariates, directions].")
        if self.draw_spread is not None and not 0.0 <= self.draw_spread < math.inf:
            raise ValueError("draw_spread must be finite and non-negative.")
        if self.constant is not None and (self.constant.shape != (1 + draw_count,) or not np.all(np.isfinite(self.constant))):
            raise ValueError("constant must be finite, one for the mean score and one for each draw's.")
        if not 0.0 <= self.missing_variance < math.inf:
            raise ValueError("missing_variance must be finite and non-negative.")
        if self.strays is not None and (self.strays.ndim != 1 or not np.all(np.isfinite(self.strays)) or np.any(self.strays < 0.0)):
            raise ValueError("strays must be finite and non-negative, one for each person of the store.")

    @property
    def draw_count(self) -> int:
        return int(self.posterior_draws.shape[1])

    def of_covariates(self, covariates: F64Array) -> F64Array:
        """What the ``covariates`` [people, covariates] and the intercept say about each person. It is added up for everybody in the same way, so that people with the same covariates get the same
        number: a matrix product may round it by where in the matrix somebody stands."""
        return self.alpha[0] + (covariates * self.alpha[1:]).sum(axis=1)


def _parts(start: int, stop: int, count: int) -> list[tuple[int, int]]:
    """start..stop in at most ``count`` even non-empty runs."""
    edges = [start + part * (stop - start) // count for part in range(count + 1)]
    return [(low, high) for low, high in zip(edges[:-1], edges[1:]) if high > low]


@dataclass(frozen=True)
class ScoringPlan:
    """The models to score and the union of their store rows. ``positions[m]`` are model m's rows' places in
    ``store_rows`` and ``mean_offsets[m]`` its mean score's offset, -sum_j mu_j beta_j / sigma_j and its ``constant``."""

    models: tuple[ScoringModel, ...]
    store_rows: I64Array
    positions: tuple[I64Array, ...]
    mean_offsets: F64Array

    def draw_count(self, model: int, variances: bool) -> int:
        return self.models[model].draw_count if variances else 0

    def column_count(self, models: Sequence[int], variances: bool) -> int:
        return sum(1 + self.draw_count(model, variances) for model in models)

    @classmethod
    def from_models(cls, models: Sequence[ScoringModel]) -> ScoringPlan:
        if not models:
            raise ValueError("a scoring plan needs at least one model.")
        store_rows = np.unique(np.concatenate([model.store_rows for model in models]))
        return cls(
            models=tuple(models),
            store_rows=store_rows,
            positions=tuple(np.searchsorted(store_rows, model.store_rows).astype(np.int64) for model in models),
            # Summed by NumPy: a BLAS dot product of this length is split over the threads and rounds with their number.
            mean_offsets=np.array([
                (0.0 if model.constant is None else model.constant[0]) - np.sum(model.signed_means * (model.coefficients / model.signed_scales)) for model in models
            ]),
        )

    def constants(self, batch: Sequence[int], variances: bool) -> F64Array:
        """What each draw's score of the batch begins with, by its columns; 0 for the mean scores, whose own is in ``mean_offsets``."""
        parts = []
        for index in batch:
            own = np.zeros(1 + self.draw_count(index, variances))
            constant = self.models[index].constant
            if constant is not None:
                own[1:] = constant[1 : own.size]
            parts.append(own)
        return np.concatenate(parts)

    def block_weights(self, batch: Sequence[int], variances: bool, start: int, stop: int, offsets: F64Array, pool: ThreadPoolExecutor, workers: int) -> F64Array:
        """The weights [the batch's columns, rows] of plan rows start..stop-1 (each model's mean column, then its draws),
        padded with rows of weight 0 to a multiple of ``_ROWS_AT_ONCE``. Each draw column's share of its offset, -mu' w,
        is added to ``offsets``. The workers draw the rows in even parts: a draw's number depends on its row alone."""
        weights = np.zeros((self.column_count(batch, variances), -(-(stop - start) // _ROWS_AT_ONCE) * _ROWS_AT_ONCE))

        def fill(part: tuple[int, int]) -> F64Array:
            shares = np.zeros_like(offsets)
            column = 0
            for index in batch:
                model, positions = self.models[index], self.positions[index]
                first, last = (int(value) for value in np.searchsorted(positions, part))
                local = positions[first:last] - start
                scales = model.signed_scales[first:last]
                weights[column, local] = model.coefficients[first:last] / scales
                draws = slice(column + 1, column + 1 + self.draw_count(index, variances))
                if draws.stop > draws.start and last > first:
                    draw_weights = model.posterior_draws.tile(first, last) / scales[:, None]
                    weights[draws, local[0] : local[-1] + 1][:, local - local[0]] = draw_weights.T
                    shares[draws] = model.signed_means[first:last] @ draw_weights
                column = draws.stop
            return shares

        for shares in each(pool, fill, _parts(start, stop, workers if variances else 1)):
            offsets -= shares
        return weights


@dataclass(frozen=True)
class GeneticScores:
    """Posterior-mean genetic scores [samples, models] and their K-draw variances v_i under each model's drawing law
    (NaN for a model without draws, or where variances were not asked for)."""

    means: F64Array
    variances: F64Array


def _shared_bytes(plan: ScoringPlan, samples: int, reader_threads: int) -> int:
    """Host bytes every batch shares: the scores with their variances, and an inner chunk for each reader thread."""
    return (2 * _FLOAT64_BYTES * len(plan.models) + reader_threads * DEFAULT_INNER_CHUNK_ROWS) * samples


def _batch_bytes(plan: ScoringPlan, batch: Sequence[int], samples: int, rows: int, variances: bool) -> int:
    """Host bytes of one batch's read in blocks of ``rows`` rows: its sums and as much again for the draws' deviations
    or a device's sums on their way back; and per block row the block in use and the one being read, the weights and the
    widest draw tile."""
    columns = plan.column_count(batch, variances)
    tile = max(
        (_FLOAT64_BYTES * plan.draw_count(model, variances) for model in batch if variances),
        default=0,
    )
    return 2 * _FLOAT64_BYTES * columns * samples + rows * (2 * samples + _FLOAT64_BYTES * columns + tile)


def _batches(plan: ScoringPlan, samples: int, host_bytes: int, most_rows: int, variances: bool) -> list[tuple[list[int], int]]:
    """Consecutive models grouped into the widest batches whose one-row read fits ``host_bytes``, each with the block
    rows that fit beside it, at most ``most_rows``; MemoryError where one model alone does not fit."""
    groups: list[list[int]] = [[]]
    for model in range(len(plan.models)):
        if groups[-1] and _batch_bytes(plan, [*groups[-1], model], samples, 1, variances) > host_bytes:
            groups.append([])
        groups[-1].append(model)
    batches = []
    for batch in groups:
        fixed = _batch_bytes(plan, batch, samples, 0, variances)
        per_row = _batch_bytes(plan, batch, samples, 1, variances) - fixed
        rows = (host_bytes - fixed) // per_row
        if rows < 1:
            raise MemoryError(
                f"scoring {plan.column_count(batch, variances)} weight columns x {samples} samples needs {(fixed + per_row) / 1e9:.3f} GB of "
                f"host memory beside the result; the budget holds {host_bytes / 1e9:.3f} GB"
            )
        batches.append((batch, min(rows, most_rows)))
    return batches


def _device_tile(columns: int, samples: int, device_bytes: int) -> tuple[int, int]:
    """Block rows r and sample tile width t that minimize the kernel launches (R / r)(S / t). Maximizing r t under
    r (S + 8 C) + 8 t (r + C) <= M, the codes, weights, fp64 codes and product, gives r = sqrt(C^2 + M C / (S + 8 C)) - C."""
    memory = device_bytes - _FLOAT64_BYTES * columns * samples
    per_block_row = samples + _FLOAT64_BYTES * columns
    if memory < per_block_row + _FLOAT64_BYTES * (1 + columns):
        raise MemoryError(
            f"a device of {device_bytes / 1e9:.2f} GB cannot hold the {columns} x {samples} score accumulator "
            "and one block row"
        )
    rows = max(1, int(math.sqrt(columns * columns + memory * columns / per_block_row) - columns))
    rows = min(rows, (memory - _FLOAT64_BYTES * (1 + columns)) // per_block_row)
    tile = (memory - rows * per_block_row) // (_FLOAT64_BYTES * (rows + columns))
    return rows, min(tile, samples)


def _device_bytes(columns: int, samples: int, rows: int, tile: int) -> int:
    """The device plan of ``_device_tile`` at (r, t): the accumulator, a block's codes and weights, a tile's fp64 codes
    and product."""
    return _FLOAT64_BYTES * columns * samples + rows * (samples + _FLOAT64_BYTES * columns) + _FLOAT64_BYTES * tile * (rows + columns)


def _blocks(
    store: CodeStore, rows: I64Array, block_rows: int, sample_indices: I64Array | None, samples: int
) -> Iterator[tuple[int, int, U8Array]]:
    """Yield (first, last, codes[last - first, samples]) for ``rows`` in order, at most ``block_rows`` at a time, the
    next block being read while the caller uses this one. A block is valid until the next is asked for."""
    spans = list(itertools.pairwise([*range(0, rows.size, block_rows), rows.size]))
    reader = StoreRowReader(store, sample_indices)
    buffers = np.empty((2, max((last - first for first, last in spans), default=0), samples), dtype=np.uint8)
    reads: list[Any] = []
    try:
        for block in range(len(spans) + 1):
            finish(reads)
            if block < len(spans):
                first, last = spans[block]
                reads = reader.start(rows[first:last], buffers[block % 2, : last - first])
            if block > 0:
                first, last = spans[block - 1]
                yield first, last, buffers[(block - 1) % 2, : last - first]
    finally:
        finish(reads)


@compiled(nogil=True, fastmath={"contract"})
def _add_products(codes: U8Array, weights: F64Array, sums: F64Array, start: int, stop: int) -> None:
    """sums[c, i] += sum_j weights[c, j] (codes[j, i] - 127) for the samples i in [start, stop), one row at a time in order through
    one loop of fixed length: tiles are always _TILE_SAMPLES wide and missing rows have weight 0, so a sum's roundings do not
    depend on the sample's place in a tile or on where the rows were cut into blocks."""
    signed = np.zeros((_TILE_ROWS, _TILE_SAMPLES))
    held = np.zeros(_TILE_SAMPLES)
    rows = codes.shape[0]
    for left in range(start, stop, _TILE_SAMPLES):
        tile = slice(left, min(left + _TILE_SAMPLES, stop))
        width = tile.stop - left
        for top in range(0, rows, _TILE_ROWS):
            count = min(_TILE_ROWS, rows - top)
            for row in range(count):
                stored, own = codes[top + row, tile], signed[row]
                for sample in range(width):
                    own[sample] = stored[sample] - SIGNED_CODE_OFFSET
            for column in range(weights.shape[0]):
                total, weight = sums[column, tile], weights[column, top : top + _TILE_ROWS]
                for sample in range(width):
                    held[sample] = total[sample]
                for row in range(0, count, _ROWS_AT_ONCE):
                    codes0, codes1, codes2, codes3 = signed[row], signed[row + 1], signed[row + 2], signed[row + 3]
                    weight0, weight1, weight2, weight3 = weight[row], weight[row + 1], weight[row + 2], weight[row + 3]
                    for sample in range(_TILE_SAMPLES):
                        held[sample] = (
                            ((held[sample] + weight0 * codes0[sample]) + weight1 * codes1[sample]) + weight2 * codes2[sample]
                        ) + weight3 * codes3[sample]
                for sample in range(width):
                    total[sample] = held[sample]


def _add_on_host(blocks: Iterator[tuple[F64Array, U8Array]], sums: F64Array, pool: ThreadPoolExecutor, workers: int) -> None:
    """Add each block's products, given as (weights, codes), to ``sums``."""
    samples = sums.shape[1]
    panels = [(low * _TILE_SAMPLES, min(high * _TILE_SAMPLES, samples)) for low, high in _parts(0, -(-samples // _TILE_SAMPLES), workers)]
    for weights, codes in blocks:
        for panel in [begin(pool, _add_products, codes, weights, sums, start, stop) for start, stop in panels]:
            panel.result()


def _add_on_devices(blocks: Iterator[tuple[F64Array, U8Array]], sums: F64Array, budget: ComputeBudget, tiles: Sequence[int]) -> None:
    """``_add_on_host`` on CUDA: blocks go to the visible devices in turn, each adding to its own fp64 sums a tile of
    ``tiles`` samples at a time."""
    cupy: Any = _try_import_cupy()
    if cupy is None:
        raise RuntimeError("the compute budget selected CUDA but CuPy is unavailable.")
    device_sums = []
    for device_id in budget.device_ids:
        with _cupy_device_context(cupy, device_id):
            device_sums.append(cupy.zeros(sums.shape, dtype=cupy.float64))
    turns = itertools.cycle(zip(budget.device_ids, device_sums, tiles, strict=True))
    for (weights, codes), (device_id, own, tile) in zip(blocks, turns):
        with _cupy_device_context(cupy, device_id):
            block_weights = cupy.asarray(np.ascontiguousarray(weights[:, : codes.shape[0]]))
            device_codes = cupy.asarray(codes)
            for start in range(0, own.shape[1], tile):
                signed = cupy.subtract(device_codes[:, start : start + tile], SIGNED_CODE_OFFSET, dtype=cupy.float64)
                own[:, start : start + tile] += block_weights @ signed
    for device_id, own in zip(budget.device_ids, device_sums, strict=True):
        with _cupy_device_context(cupy, device_id):
            np.add(sums, cupy.asnumpy(own), out=sums)


BatchReducer = Callable[[int, F64Array], None]
"""``reduce(model, deviations [K, samples])``: each draw's score less the mean score, called once per model as its batch
ends. The array is the reducer's to overwrite."""


def score_genetic(
    store: CodeStore,
    plan: ScoringPlan,
    budget: ComputeBudget,
    sample_indices: NDArray | None = None,
    variances: bool = True,
    reduce: BatchReducer | None = None,
) -> GeneticScores:
    """Posterior-mean genetic scores and, with ``variances``, their variances under each model's drawing law, for every
    planned model, from one read of the store per batch of models.

    ``sample_indices`` are ascending distinct store samples (all of them when None). ``reduce`` sees each model's draw
    deviations as its batch ends."""
    samples = store.n_samples if sample_indices is None else len(sample_indices)
    rows, cuda, workers = plan.store_rows, budget.device_kind == "cuda", max(1, int(budget.cpu_threads))
    broker = broker_for(budget)
    with broker.reserve(HOST, _shared_bytes(plan, samples, store.reader_threads), "the scores and the row reader"), ThreadPoolExecutor(max_workers=workers) as pool, threadpool_limits(1, user_api="blas"):
        means = np.empty((samples, len(plan.models)))
        spreads = np.full_like(means, np.nan)
        most_rows = max(1, rows.size) if cuda else workers * _WORKER_ROWS  # on CUDA the device plan decides
        for batch, block_rows in _batches(plan, samples, broker.remaining(HOST), most_rows, variances):
            columns = plan.column_count(batch, variances)
            tiles = []
            if cuda:
                for device_id in budget.device_ids:
                    device_rows, tile = _device_tile(columns, samples, broker.remaining(device_pool(device_id)))
                    block_rows = min(block_rows, device_rows)
                    tiles.append(tile)
            with ExitStack() as leases:
                leases.enter_context(broker.reserve(HOST, _batch_bytes(plan, batch, samples, block_rows, variances), "a scoring batch"))
                for device_id, tile in zip(budget.device_ids, tiles):
                    leases.enter_context(broker.reserve(device_pool(device_id), _device_bytes(columns, samples, block_rows, tile), "a scoring batch's device plan"))
                sums, offsets = np.zeros((columns, samples)), plan.constants(batch, variances)
                log(
                    f"  fast scoring: {len(batch)} of {len(plan.models)} models ({columns} weight columns) x {samples} samples over "
                    f"{rows.size} store rows in blocks of <= {block_rows} on {budget.describe()}"
                )
                read = leases.enter_context(closing(_blocks(store, rows, block_rows, sample_indices, samples)))
                blocks = ((plan.block_weights(batch, variances, first, last, offsets, pool, workers), codes) for first, last, codes in read)
                if cuda:
                    _add_on_devices(blocks, sums, budget, tiles)
                else:
                    _add_on_host(blocks, sums, pool, workers)
                column = 0
                for model in batch:
                    draws = slice(column + 1, column + 1 + plan.draw_count(model, variances))
                    means[:, model] = sums[column] + plan.mean_offsets[model]
                    if draws.stop > draws.start:
                        deviations = sums[draws]
                        spread = plan.models[model].draw_spread
                        if spread is None:
                            deviations += offsets[draws, None] - means[:, model]
                        else:
                            deviations += offsets[draws, None]
                            deviations -= deviations.mean(axis=0)
                            deviations *= spread
                        spreads[:, model] = np.einsum("ki,ki->i", deviations, deviations) / deviations.shape[0]
                        if reduce is not None:
                            reduce(model, deviations)
                        del deviations
                    column = draws.stop
                del sums
    return GeneticScores(means=means, variances=spreads)


def score_linear_predictor(
    genetic_scores: F64Array,
    covariates: F64Array,
    models: Sequence[ScoringModel],
) -> F64Array:
    """Linear predictors [samples, models]: intercept + covariates @ alpha + genetic score."""
    covariate_matrix = np.asarray(covariates, dtype=np.float64)
    if covariate_matrix.ndim != 2 or covariate_matrix.shape[0] != genetic_scores.shape[0]:
        raise ValueError("covariates must be [samples, covariates] aligned with the scores.")
    if genetic_scores.shape[1] != len(models):
        raise ValueError("genetic_scores must have one column per model.")
    linear_predictor = np.array(genetic_scores, dtype=np.float64)
    for model_index, model in enumerate(models):
        if model.alpha.shape[0] != covariate_matrix.shape[1] + 1:
            raise ValueError("each model's alpha must hold the intercept and one entry per covariate.")
        linear_predictor[:, model_index] += model.of_covariates(covariate_matrix)
    return linear_predictor
