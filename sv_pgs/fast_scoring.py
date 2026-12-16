"""Scoring of every fitted model over the uint8 dosage store.

Model. A fitted model is a posterior over standardized genotype columns x_j = (s_j - mu_j) / sigma_j of the signed
dosage codes s = code - 127, with mu_j and sigma_j the training samples' mean and population SD. Its genetic score is

    g_i = sum_j beta_j x_ij = sum_j w_j s_ij - sum_j w_j mu_j,   w_j = beta_j / sigma_j,

so a coefficient vector is one column of weights and one offset, and one read of the codes scores every column of every
model that fits in memory beside it. Only the store's inner chunks that hold a row some model uses are read.

Exactness. Codes are exact in fp64, and weights and sums are fp64. On the CPU each score adds its rows one at a time in
store order whatever the blocks, threads or other samples (``_add_products``), so a person's mean score is the same to
the bit in any batch. On CUDA it is the same to fp64 rounding.

Posterior draws. A model carries K draws beta^(k) of its effects from the law its fitting route represents the posterior
by: the EP routes' Gaussian approximation, or the mean-field route's fitted product approximation, conditional on the
fitted hyperparameters (``draw_laws``). A direction that mixes members in LD has a variance under the product that is
neither an upper nor a lower bound on the posterior's. Each draw is one more weight column, and as the mean score is
known exactly,

    v_i = (1 / K) sum_k (g_i^(k) - g_i)^2

is an unbiased estimate of the score's variance under that law, with relative standard error sqrt(2 / K) where the law
is Gaussian. Mean scores alone generate no draw.

Binary models. The posterior predictive is P(y_i = 1) = E[sigmoid(eta_i + c + sqrt(v_i) Z)], Z ~ N(0, 1), by the
trapezoid rule at a step and truncation fixed a priori (``_trapezoid_rule``). The shift c anchors the mean predictive on
the training prevalence.

Memory. Nothing of the size (store rows x columns) is formed: a block's weights and draws are made for that block and
dropped. Models are scored in the widest batches whose sums (columns x samples) fit, since each batch is another read of
the store. Every buffer is charged to the shared ledger (``memory_broker``) before it is allocated.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass
from typing import Any, Protocol

import numba
import numpy as np
from scipy import stats
from scipy.optimize import brentq
from scipy.special import expit
from threadpoolctl import threadpool_limits

from sv_pgs._typing import F64Array, I64Array, NDArray, U8Array
from sv_pgs.compute_budget import ComputeBudget, _cupy_device_context, _try_import_cupy
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import DEFAULT_INNER_CHUNK_ROWS
from sv_pgs.draw_laws import DenseDraws, DrawLaw
from sv_pgs.memory_broker import HOST, broker_for, device_pool
from sv_pgs.progress import log
from sv_pgs.store_rows import StoreRowReader, finish

SIGNED_CODE_OFFSET = 127.0
_FLOAT64_BYTES = 8
_EPSILON = float(np.finfo(np.float64).eps)
_INVERSE_ROOT_TWO_PI = 1.0 / math.sqrt(2.0 * math.pi)
_ROWS_AT_ONCE = 4
_TILE_ROWS = 32
_TILE_SAMPLES = 64
"""``_add_products``: the rows added to a sum between its load and its store, and the rows and samples of the fp64 codes
held at once (16 KB, half an L1 cache)."""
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
    """One fitted model in store rows and signed-code units (see the module docstring).

    ``coefficients`` are the posterior-mean effects of the standardized columns at
    ``store_rows``, tied variants each with their own, and ``posterior_draws`` the law of
    K draws of the same effects (the module docstring); a matrix [rows, K] given here is
    held as ``draw_laws.DenseDraws``. ``alpha`` are the covariate coefficients with the
    intercept first. ``predictive_intercept_shift`` calibrates the damped binary
    predictive (0.0 for quantitative models).
    """

    store_rows: I64Array
    signed_means: F64Array
    signed_scales: F64Array
    coefficients: F64Array
    posterior_draws: DrawLaw
    alpha: F64Array
    trait_type: TraitType
    predictive_intercept_shift: float
    covariate_draws: F64Array
    covariate_covariance: F64Array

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
        if isinstance(self.posterior_draws, np.ndarray):
            values = self.posterior_draws
            if values.ndim != 2 or values.dtype != np.float64:
                raise ValueError("posterior_draws must be float64 [store rows, draws].")
            object.__setattr__(self, "posterior_draws", DenseDraws(values))
        draws = self.posterior_draws
        if not hasattr(draws, "tile") or len(draws.shape) != 2 or draws.shape[0] != rows.shape[0]:
            raise ValueError("posterior_draws must be a draw law (or float64 matrix) of [store rows, draws].")
        if self.trait_type == TraitType.BINARY and draws.shape[1] == 0:
            raise ValueError("a binary model needs posterior draws for its predictive.")
        alpha = np.asarray(self.alpha)
        if alpha.ndim != 1 or alpha.size < 1 or alpha.dtype != np.float64 or not np.all(np.isfinite(alpha)):
            raise ValueError("alpha must be a finite float64 vector with the intercept first.")
        if self.covariate_draws.shape != (alpha.size, draws.shape[1]) or not np.all(np.isfinite(self.covariate_draws)):
            raise ValueError("covariate_draws must be finite [covariates, draws] conditional means paired with posterior_draws.")
        if self.covariate_covariance.shape != (alpha.size, alpha.size) or not np.all(np.isfinite(self.covariate_covariance)):
            raise ValueError("covariate_covariance must be finite [covariates, covariates].")

    @property
    def draw_count(self) -> int:
        return int(self.posterior_draws.shape[1])


def _parts(start: int, stop: int, count: int) -> list[tuple[int, int]]:
    """start..stop in at most ``count`` even non-empty runs."""
    edges = [start + part * (stop - start) // count for part in range(count + 1)]
    return [(low, high) for low, high in zip(edges[:-1], edges[1:]) if high > low]


@dataclass(frozen=True)
class ScoringPlan:
    """The models to score and the union of their store rows. ``positions[m]`` are model m's rows' places in
    ``store_rows`` and ``mean_offsets[m]`` its mean score's offset, -sum_j mu_j beta_j / sigma_j."""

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
            mean_offsets=np.array([-np.sum(model.signed_means * (model.coefficients / model.signed_scales)) for model in models]),
        )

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

        for shares in pool.map(fill, _parts(start, stop, workers if variances else 1)):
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
    widest draw tile with its working rows."""
    columns = plan.column_count(batch, variances)
    tile = max(
        (_FLOAT64_BYTES * plan.draw_count(model, variances) + plan.models[model].posterior_draws.tile_row_bytes() for model in batch if variances),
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
    """Block rows r and sample tile width t that minimize the kernel launches (R / r)(S / t).

    The device holds the accumulator (8 C S bytes) and per block its codes (r S), its weights
    (8 r C) and per tile the fp64 codes and product (8 t (r + C)). Maximizing r t under
    r (S + 8 C) + 8 t (r + C) <= M gives r = sqrt(C^2 + M C / (S + 8 C)) - C, then the widest t.
    """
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


@numba.njit(cache=True, nogil=True, fastmath={"contract"})
def _add_products(codes: U8Array, weights: F64Array, sums: F64Array, start: int, stop: int) -> None:
    """sums[c, i] += sum_j weights[c, j] (codes[j, i] - 127) for the samples i in [start, stop).

    Every sum takes its rows one at a time in order, through one loop of fixed length: a tile is always _TILE_SAMPLES
    wide, and the rows past the block's last have weight 0, which adds nothing. So a sum's roundings do not depend on
    the sample's place in the tile, on the panel, or on where the rows were cut into blocks.
    """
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
        for panel in [pool.submit(_add_products, codes, weights, sums, start, stop) for start, stop in panels]:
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
                sums, offsets = np.zeros((columns, samples)), np.zeros(columns)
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
                        deviations += offsets[draws, None] - means[:, model]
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
        linear_predictor[:, model_index] += model.alpha[0] + covariate_matrix @ model.alpha[1:]
    return linear_predictor


_TRUNCATION = float(stats.norm.isf(0.5 * _EPSILON))
"""|z| beyond which the standard normal holds eps of mass in its two tails."""
_WIDEST_STRIP = math.sqrt(2.0 * math.log(2.0 / _EPSILON))
"""The strip half-width a at which the step 2 pi a / ln(1 + 2 e^(a^2/2) / eps) is widest."""


def _trapezoid_rule(variance: F64Array) -> tuple[F64Array, I64Array]:
    """Step h and half-width K (nodes k h for |k| <= K) of the trapezoid rule for E[sigmoid(eta + sqrt(v) Z)].

    In z the integrand f(z) = sigmoid(eta + sqrt(v) z) phi(z) is analytic in |Im z| < pi / sqrt(v), since
    sigmoid's poles sit at Im w = +-pi. On |Im z| <= a with a <= pi / (2 sqrt(v)), Re e^-w >= 0 gives
    |sigmoid| <= 1, and the integral of |phi(x + i y)| over x is e^(y^2/2), so M = e^(a^2/2). The infinite
    trapezoid sum with step h then errs by at most 2 M / (e^(2 pi a / h) - 1) (Trefethen and Weideman 2014,
    Theorem 5.1), which is eps at h = 2 pi a / ln(1 + 2 e^(a^2/2) / eps). The strip is
    a = min(pi / (2 sqrt(v)), _WIDEST_STRIP). Every omitted node k > K has h phi(k h) below the integral
    of phi over the step before it, and sigmoid <= 1, so the nodes beyond K h >= _TRUNCATION omit at most
    eps. The result is within 2 eps plus the rounding of its sum of the exact predictive.
    """
    with np.errstate(divide="ignore"):
        strip = np.minimum(np.pi / (2.0 * np.sqrt(variance)), _WIDEST_STRIP)
    step = 2.0 * np.pi * strip / np.log1p(2.0 * np.exp(0.5 * strip * strip) / _EPSILON)
    return step, np.ceil(_TRUNCATION / step).astype(np.int64)


def normal_expectation(function: Callable[[F64Array], F64Array], mean: F64Array, variance: F64Array) -> F64Array:
    """E f(mean + sqrt(variance) Z) per entry [functions, entries], ``function`` mapping an array of entries to its
    values [functions, entries], by the a-priori trapezoid rule of ``_trapezoid_rule``.

    The rule's error is eps relative to |f|'s bound on its strip: 1 for sigmoid and its derivative, and
    |Re eta| + log 2 + pi / 2 for log(1 + e^eta). Entries are processed in order of their node count, so the work is
    the total node count and the memory is linear in the entries whatever their variances."""
    step, half_width = _trapezoid_rule(variance)
    order = np.argsort(half_width, kind="stable")
    half_width, step, center, spread = half_width[order], step[order], mean[order], np.sqrt(variance[order])
    total = step * _INVERSE_ROOT_TWO_PI * function(center)
    for node in range(1, int(half_width[-1]) + 1 if half_width.size else 0):
        active = slice(int(np.searchsorted(half_width, node)), None)
        offset = node * step[active]
        weight = step[active] * _INVERSE_ROOT_TWO_PI * np.exp(-0.5 * offset * offset)
        shift = spread[active] * offset
        total[:, active] += weight * (function(center[active] + shift) + function(center[active] - shift))
    result = np.empty_like(total)
    result[:, order] = total
    return result


def posterior_predictive_probability(
    linear_predictor: F64Array,
    predictor_variance: F64Array,
    intercept_shift: float,
) -> F64Array:
    """P(y = 1) = E[sigmoid(eta + c + sqrt(v) Z)] (``normal_expectation``)."""
    eta = np.asarray(linear_predictor, dtype=np.float64) + float(intercept_shift)
    variance = np.asarray(predictor_variance, dtype=np.float64)
    if eta.shape != variance.shape:
        raise ValueError("linear_predictor and predictor_variance must have the same shape.")
    if not np.all(np.isfinite(variance)) or np.any(variance < 0.0):
        raise ValueError("predictor_variance must be finite and non-negative.")
    probability = normal_expectation(lambda values: expit(values)[None], eta.ravel(), variance.ravel())[0]
    if not np.all(np.isfinite(probability)):
        raise ValueError("the posterior predictive is not finite: the linear predictor holds NaN.")
    return probability.reshape(eta.shape)


def predictive_intercept_shift(
    linear_predictor: F64Array,
    predictor_variance: F64Array,
    targets: F64Array,
) -> float:
    """The shift c with mean_i P(y_i = 1) = prevalence on the given training samples.

    The mean predictive rises strictly with c from 0 to 1, so the root is unique;
    any fixed subsample of the training set estimates c with an error that shrinks
    with its size.
    """
    outcome = np.asarray(targets, dtype=np.float64)
    if not np.all((outcome == 0.0) | (outcome == 1.0)):
        raise ValueError("targets must be 0/1.")
    prevalence = float(np.mean(outcome))
    if not 0.0 < prevalence < 1.0:
        raise ValueError("the training targets need both cases and controls.")

    def excess(shift: float) -> float:
        return float(np.mean(posterior_predictive_probability(linear_predictor, predictor_variance, shift))) - prevalence

    # sigmoid' <= 1/4, so a shift resolved to 4 eps min(p, 1 - p) leaves the mean predictive
    # within fp64 resolution of the prevalence; rtol is the smallest brentq accepts.
    eps = float(np.finfo(np.float64).eps)
    lower, upper = -1.0, 1.0
    while excess(lower) > 0.0:
        lower *= 2.0
    while excess(upper) < 0.0:
        upper *= 2.0
    return float(brentq(excess, lower, upper, xtol=4.0 * eps * min(prevalence, 1.0 - prevalence), rtol=4.0 * eps))
