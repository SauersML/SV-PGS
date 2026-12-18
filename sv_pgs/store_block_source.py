"""The records of one training set: what Stage 0 (``compute_product_statistics``) keeps of them, which are copies of one another, and their
blocks as a fit reads them, from the codes it holds (``training_codes``).

One read visits every LD block once, and the codes of the next ones come from the disk meanwhile. On the host a tile's products read them where they lie. A device takes signed
codes: it unpacks a block at a time from its own packed genotypes (``packed_genotypes``), which stay there from the first read on as
far as it has room."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from sv_pgs._typing import F64Array, I64Array
from sv_pgs.code_arrays import MAXIMUM_CODE
from sv_pgs.code_products import INT8_GEMM_ALIGNMENT, CodeBlockTile, random_rows
from sv_pgs.column_space import column_space
from sv_pgs.compiled import compiled
from sv_pgs.compute_budget import ComputeBudget, _try_import_cupy
from sv_pgs.dosage_store import DosageStore
from sv_pgs.host_kernels import cross, launch, product, row_sums
from sv_pgs.memory_broker import MemoryBroker, current_broker, device_pool, meter_device, to_host
from sv_pgs.packed_genotypes import PackedGenotypes
from sv_pgs.progress import GB, log, timing
from sv_pgs.shared_codes import HeldRecords, SharedCodes, stretch
from sv_pgs.training_codes import TrainingCodes


@compiled(parallel=True, nogil=True)
def _gather(weight, group, kept, values):
    """The leading rows of ``values`` = the groups' weighted sums of its rows. A group's own member never stands before the group's place, so no row is
    written over before it has moved."""
    for member in numba.prange(values.shape[0]):
        for column in range(values.shape[1]):
            values[member, column] *= weight[member]
    if kept.shape[0] == values.shape[0]:
        return
    for member in range(values.shape[0]):
        own = kept[group[member]]
        if own != member:
            for column in range(values.shape[1]):
                values[own, column] += values[member, column]
    for place in range(kept.shape[0]):
        for column in range(values.shape[1]):
            values[place, column] = values[kept[place], column]


@dataclass(frozen=True)
class TieGroups:
    """``group[j]`` is member j's reduced column and ``sign[j]`` its sign (+1 a copy, -1 a negated copy), over the
    active rows in their order; ``kept[g]`` is the member whose codes stand for column g."""

    kept: I64Array
    group: I64Array
    sign: F64Array

    @classmethod
    def of_representatives(cls, representative: I64Array, sign: NDArray) -> TieGroups:
        """The groups of members that each name the one that stands for them, itself where it is that one, and their sign to it.
        Linear, in NumPy: a genome has nearly one group for every member."""
        stands = representative == np.arange(representative.shape[0])
        if np.any(representative < 0) or not np.all(stands[representative]):
            raise ValueError("every member needs a representative that represents itself (its group's own member)")
        column = np.cumsum(stands, dtype=np.int64) - 1
        return cls(kept=np.flatnonzero(stands), group=column[representative], sign=np.asarray(sign, dtype=np.float64))

    @property
    def group_count(self) -> int:
        return int(self.kept.shape[0])

    @property
    def member_count(self) -> int:
        return int(self.group.shape[0])

    @property
    def tied(self) -> np.ndarray:
        """Whether each member shares its group with another."""
        return np.bincount(self.group, minlength=self.group_count)[self.group] > 1

    def sums(self, weight: F64Array, values: F64Array) -> F64Array:
        """sum_j weight_j values_j over each group's members, for values (p_members, ...)."""
        rest = values.shape[1:]
        return row_sums(self.group, weight, values.reshape(values.shape[0], int(np.prod(rest))), self.group_count).reshape((self.group_count, *rest))

    def gathered(self, weight: F64Array, values: F64Array) -> F64Array:
        """``sums`` for values (p_members, columns) that are written over, in their own room."""
        launch(_gather, weight, self.group, self.kept, values)
        return values[: self.group_count]


STATISTICS = "statistics.npz"


@dataclass(frozen=True, slots=True)
class GenotypeSufficientStatistics:
    """An active record varies in the training set, and not only as the covariates do. A column stands for a group of copies (``ties``): X_j are its
    representative's codes with mean 0 and population SD 1. C are the covariates, intercept included, Y the targets, and P takes off what
    the covariates explain."""

    sample_count: int
    active_rows: NDArray[np.int64]
    """The active records' store rows; ``means`` and ``scales`` are of their signed codes."""
    means: NDArray[np.float64]
    scales: NDArray[np.float64]
    ties: TieGroups
    block_boundaries: NDArray[np.int64]
    """The first column of each block, and the number of columns."""
    chromosome_starts: NDArray[np.int64]
    """The first column of each chromosome."""
    score: NDArray[np.float64]
    """X' P Y [columns, targets]."""
    diagonal: NDArray[np.float64]
    """The diagonal of X' P X / n."""
    square_columns: NDArray[np.float64]
    """An estimate of sum_i (X_i' P X_j)^2 over every column i."""
    covariate_rank: int
    target_square: NDArray[np.float64]
    """The diagonal of Y' P Y."""

    def blocks(self) -> list[slice]:
        """Each block's columns."""
        return [slice(first, last) for first, last in zip(self.block_boundaries[:-1].tolist(), self.block_boundaries[1:].tolist())]


def save_statistics(directory: Path, statistics: GenotypeSufficientStatistics) -> None:
    """Every field with its dtype and exact values, the ties as their three arrays, never a pickle."""
    ties = statistics.ties
    arrays = {each.name: np.asarray(getattr(statistics, each.name)) for each in fields(statistics) if each.name != "ties"}
    np.savez(directory / STATISTICS, **arrays, tie_kept=ties.kept, tie_group=ties.group, tie_sign=ties.sign)


def load_statistics(directory: Path) -> GenotypeSufficientStatistics:
    """The statistics ``save_statistics`` wrote in ``directory``."""
    with np.load(directory / STATISTICS, allow_pickle=False) as saved:
        arrays: dict[str, Any] = {name: saved[name] for name in saved.files}
    ties = TieGroups(arrays.pop("tie_kept"), arrays.pop("tie_group"), arrays.pop("tie_sign"))
    counts = {name: int(arrays.pop(name)) for name in ("sample_count", "covariate_rank")}
    return GenotypeSufficientStatistics(**arrays, **counts, ties=ties)


def _aligned(count: int) -> int:
    return -(-count // INT8_GEMM_ALIGNMENT) * INT8_GEMM_ALIGNMENT


def reduced_block_layout(
    statistics: GenotypeSufficientStatistics,
) -> tuple[list[NDArray[np.int64]], list[NDArray[np.int64]], list[NDArray[np.float64]], list[NDArray[np.float64]]]:
    """Per LD block of one Stage 0 pass: its store rows, its reduced columns, and their means and
    scales. Each reduced column is its tie group's representative, whose store row, mean and scale
    Stage 0 recorded."""
    block_rows, block_indices, means, scales = [], [], [], []
    for block in statistics.blocks():
        reduced = np.arange(block.start, block.stop, dtype=np.int64)
        representatives = statistics.ties.kept[reduced]
        block_rows.append(statistics.active_rows[representatives])
        block_indices.append(reduced)
        means.append(statistics.means[representatives])
        scales.append(statistics.scales[representatives])
    return block_rows, block_indices, means, scales


class StoreGenotypeBlockSource:
    """The LD blocks of a fit's ``codes`` as Stage 2 tiles. ``block_rows[b]`` holds block b's store rows, ascending, and
    ``block_variant_indices[b]`` its columns in the model's order; ``means`` and ``scales`` are per block row, concatenated."""

    def __init__(
        self,
        codes: TrainingCodes,
        block_rows: Sequence[NDArray[np.int64]],
        block_variant_indices: Sequence[NDArray[np.int64]],
        means: NDArray[np.float64],
        scales: NDArray[np.float64],
        budget: ComputeBudget,
        workspace_bytes: int,
    ) -> None:
        self._block_rows = [np.asarray(rows, dtype=np.int64) for rows in block_rows]
        self._block_variant_indices = [np.asarray(indices, dtype=np.int64) for indices in block_variant_indices]
        if len(self._block_rows) != len(self._block_variant_indices):
            raise ValueError("block_rows and block_variant_indices need one entry per block")
        for rows, indices in zip(self._block_rows, self._block_variant_indices):
            if rows.ndim != 1 or rows.shape[0] == 0 or rows.shape != indices.shape or np.any(np.diff(rows) <= 0):
                raise ValueError("every block needs ascending, distinct store rows, one per variant index")
        self._offsets = np.concatenate([[0], np.cumsum([rows.shape[0] for rows in self._block_rows])]).astype(np.int64)
        if np.shape(means) != (int(self._offsets[-1]),) or np.shape(scales) != (int(self._offsets[-1]),):
            raise ValueError("means and scales need one entry per block row")
        self._codes = codes
        self._positions = [codes.positions(rows) for rows in self._block_rows]
        self._workspace_bytes = int(workspace_bytes)
        self._samples = codes.people
        self._padded_samples = _aligned(self._samples)
        widest_block = _aligned(max((rows.shape[0] for rows in self._block_rows), default=0))
        self._cupy = _try_import_cupy() if budget.device_kind == "cuda" else None
        xp = self._cupy if self._cupy is not None else np
        host_scales = np.asarray(scales, dtype=np.float64)
        self._scale_spreads = [
            float(host_scales[start:stop].max() / host_scales[start:stop].min()) for start, stop in zip(self._offsets[:-1], self._offsets[1:])
        ]
        self.means = xp.asarray(means, dtype=xp.float64)
        self.scales = xp.asarray(host_scales)
        self.packed: PackedGenotypes | None = None
        if self._cupy is not None:
            self._signed = xp.empty((widest_block, self._padded_samples), dtype=xp.int8)
            device_id, broker = int(self._cupy.cuda.runtime.getDevice()), current_broker()
            self._pool = device_pool(device_id)
            if broker is None or self._pool not in broker.meters:
                # Outside a CUDA scope: this source's own ledger of its device, metered as a scope meters it (no allocator
                # is routed through it, so only the pieces' admission reads it).
                broker = MemoryBroker.from_budget(budget)
                meter_device(broker, self._cupy, device_id)
            self.packed = PackedGenotypes(self._cupy, broker, codes, np.concatenate([np.zeros(0, dtype=np.int64), *self._positions]), self._offsets)

    def fill(self) -> bool:
        """A read made now, so that the genotypes are on the device before the fit's first pass, on every device at once
        (``device_plan.ShardedDualSource.fill``); whether all of them stay there. The host's products read the fit's own codes: nothing
        is done for them."""
        if self.packed is None:
            return False
        for _block in self.iter_tiles() if self.packed.held < self.packed.nbytes else ():
            pass
        log(f"resident genotype codes: {self.packed.held / 1e9:.1f} of {self.packed.nbytes / 1e9:.1f} GB stay on {self._pool}")
        return self.packed.held == self.packed.nbytes

    @classmethod
    def from_statistics(
        cls, codes: TrainingCodes, statistics: GenotypeSufficientStatistics, budget: ComputeBudget, workspace_bytes: int,
    ) -> StoreGenotypeBlockSource:
        """The reduced model's LD blocks of one Stage 0 pass (``reduced_block_layout``)."""
        block_rows, block_indices, means, scales = reduced_block_layout(statistics)
        return cls(codes, block_rows, block_indices, np.concatenate(means), np.concatenate(scales), budget, workspace_bytes)

    @property
    def sample_count(self) -> int:
        return self._samples

    @property
    def array_module(self) -> Any:
        return self._cupy if self._cupy is not None else np

    def held_records(self) -> HeldRecords:
        """The blocks' rows, one after the other, on this source's card."""
        assert self.packed is not None
        places = np.concatenate([np.zeros(0, dtype=np.int64), *self._positions])
        return HeldRecords(self._codes, places, self._offsets, to_host(self.means), to_host(self.scales), (self.packed.device,), self.packed)

    @property
    def block_variant_indices(self) -> Sequence[NDArray[np.int64]]:
        return self._block_variant_indices

    def _check(self, block_index: int, tile: CodeBlockTile) -> None:
        """Codes that have just come to the device: each variant's add up to the sum that the host's do. An exchange of two samples within
        a variant leaves the sum as it is."""
        sums = tile.aligned_codes[: tile.variant_count, : self._samples].sum(axis=1, dtype=np.int64)
        wrong = self._cupy.flatnonzero(sums != self._cupy.asarray(self._codes.sums[self._positions[block_index]]))
        if wrong.size:
            raise RuntimeError(
                f"block {block_index}: on {self._pool} the codes of {wrong.size} of its {tile.variant_count} variants do not add up to "
                f"the host's sums, the first of store row {int(self._block_rows[block_index][int(wrong[0])])}. The copy to the device, its "
                "memory, or the codes it was given are at fault"
            )

    def _coming(self, looks_at: Callable[[int], NDArray[np.int64] | None]) -> Iterator[int]:
        """The blocks in their order. Before one is worked on, those after it are on their way until they have as many columns as the widest block has: so a narrow
        one between two wide ones doesn't leave the disk too little time."""
        asked, widest = 0, int(np.diff(self._offsets).max(initial=0))
        for block_index, stop in enumerate(self._offsets[1:].tolist()):
            while asked < len(self._positions) and (asked <= block_index or self._offsets[asked] < stop + widest):
                columns = looks_at(asked)
                self._codes.ahead(self._positions[asked] if columns is None else self._positions[asked][columns])
                asked += 1
            yield block_index

    def iter_tiles(self, looks_at: Callable[[int], NDArray[np.int64] | None] = lambda _block: None) -> Iterator[tuple[int, CodeBlockTile]]:
        """Yield (block_index, tile) in block order; a device's tile is valid until the next is requested. ``looks_at`` says which of a block's columns its reader looks at, None for all: the
        others aren't read ahead."""
        spans = [slice(start, stop) for start, stop in zip(self._offsets[:-1].tolist(), self._offsets[1:].tolist())]
        if self.packed is None:
            for block_index in self._coming(looks_at):
                rows, span = self._positions[block_index], spans[block_index]
                yield block_index, CodeBlockTile.from_rows(self._codes, rows, self.means[span], self.scales[span])
            return
        started, came = time.perf_counter(), False
        for block_index, (rows, span) in enumerate(zip(self._positions, spans)):
            unseen = self.packed.unpack(span.start, span.stop, self._signed[: rows.shape[0]])
            tile = CodeBlockTile.from_aligned(
                self._signed[: _aligned(rows.shape[0])], rows.shape[0], self._samples, self.means[span], self.scales[span],
                self._scale_spreads[block_index], self.array_module, self._workspace_bytes,
            )
            if unseen:
                self._check(block_index, tile)
            yield block_index, tile
            came |= unseen
        if came:
            # The reader's work on the tiles is in this wall time.
            name = "resident_fill" if self.packed.held == self.packed.nbytes else "uploaded_read"
            timing(name, time.perf_counter() - started, gb=self.packed.nbytes / GB, pool=self._pool)


BLOCK_RECORDS = 8192
"""The records of a block, here and in the fit's own passes. Wider blocks make a product cheaper: with 100,000 people, 40,000 records and 16
processors this pass took 10.5 s at 512, 5.3 s at 2,048 and 3.4 s at 8,192."""

PROBES = 32
"""The random columns for the sizes. A sum over all records of ||G e_j||^2 comes out with a relative standard error of at most
sqrt(2 / PROBES), and with r equal eigenvalues of G of sqrt(2 / (PROBES r)). Only the start of the empirical Bayes reads it."""

_EXACT, _ESTIMATE = float(np.finfo(np.float64).eps) / 2.0, float(np.finfo(np.float32).eps)
"""The relative errors a card's products are allowed: of the scores and copies, and of the sizes. The processors' are exact in both."""


@compiled(nogil=True)
def _product(codes, first, second, counted):
    """The sum over the people who are ``counted`` of the products of two records' signed codes."""
    people = counted.shape[0]
    mine, other = stretch(codes, first, 0, people, np.empty(people, np.int8)), stretch(codes, second, 0, people, np.empty(people, np.int8))
    total = np.int64(0)
    for i in range(people):
        total += np.int64(np.int32(mine[i]) * np.int32(other[i])) * np.int64(counted[i])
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
    counted: NDArray[np.bool_],
) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
    """The representative of each of the records ``active`` of ``codes``, the first one it is a copy of, and its sign to it: +1, or -1
    for a negated copy.

    Two standardized records are equal or opposite exactly if N_jk^2 = N_jj N_kk for N = n S - u u', with their ``sums`` u and N's
    diagonal ``variances``, decided in Python's integers. Only records whose products with one random column, ``projection``, agree
    in size to within their rounding, ``tolerance``, can be, so only those are compared."""
    count = int(np.count_nonzero(counted))
    representative, sign = np.arange(active.shape[0], dtype=np.int64), np.ones(active.shape[0], dtype=np.float32)
    size = np.abs(projection)
    order = np.argsort(size, kind="stable")
    apart = np.diff(size[order]) > tolerance[order[1:]] + tolerance[order[:-1]]
    for run in np.split(order, np.flatnonzero(apart) + 1):
        firsts: list[int] = []
        for record in np.sort(run).tolist() if run.shape[0] > 1 else ():
            for first in firsts:
                product = count * int(_product(codes.arrays, active[record], active[first], counted)) - int(sums[record]) * int(sums[first])
                if product * product == int(variances[record]) * int(variances[first]):
                    representative[record], sign[record] = first, 1.0 if product > 0 else -1.0
                    break
            else:
                firsts.append(record)
    return representative, sign


def _counted_sums(codes: TrainingCodes, counted: NDArray[np.bool_]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Each record's sum of the signed codes of the people who are ``counted``, and of their squares: whole numbers, which double precision adds exactly."""
    plain = CodeBlockTile.from_rows(codes, np.arange(codes.records), np.zeros(codes.records), np.ones(codes.records))
    ones = counted[:, None].astype(np.float64)
    return np.rint(plain.rmatmat(ones)[:, 0]).astype(np.int64), np.rint(plain.weighted_column_squares(ones)[:, 0]).astype(np.int64)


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
    workspace_bytes: int, counted: NDArray[np.bool_] | None = None,
) -> GenotypeSufficientStatistics:
    """Stage 0, what a fit takes from the genotypes of its training set before it starts: the active records with their means and scales,
    which of them are copies of another, their products with the covariates and targets, and the sizes of the Gram's columns for the
    start of the empirical Bayes. It takes about n (k + T + 2 PROBES) products a record, and no Gram.

    - A block at a time, X_b' times an orthonormal basis of the covariates, the targets and one random column, and the copies (``_copies``). The
      packed codes come with their moments, exact integers. A record is active if it varies, and not only as the covariates do: one whose
      carriers are exactly the members of an ancestry group has no effect the data could tell from the group's.
    - Without the copies, X times PROBES random columns, and X' times that sum less the covariates' part. With G = X'X and independent
      standard normal w, E (G w)_j^2 = ||G e_j||^2, so the mean square over the probes estimates each column's size, with every record it is
      in LD with, near or far.

    The blocks are cut at a fixed width, never inside a group that stays together. Nothing here depends on where they are cut but the copies:
    a record is a copy only of one in its own block. The products are made where the fit makes its own (``StoreGenotypeBlockSource``), on the
    processors or on a card. The borders, the copies and the random columns are the processors' in both, so both find the same records with
    the same means and scales. Their scores differ by float64's rounding, and the columns' sizes, which are estimates, by float32's.

    The training set is the people of ``codes`` who are ``counted`` (None: all) and its records, whose sites ``store`` has. ``covariates`` [n, k], intercept included, and ``targets`` [n, T] follow the people of ``codes``; nobody
    else's are read, so the statistics are those of the counted people alone. The random columns are those of ``seed``. Without targets
    no fit starts from the sizes of the Gram's columns: they are 0, and the second pass is left out.
    The products are made on the current device of ``budget``, in ``workspace_bytes`` there beside the codes."""
    started = time.perf_counter()
    covariates, targets = np.asarray(covariates, dtype=np.float64), np.asarray(targets, dtype=np.float64)
    counted = np.ones(codes.people, dtype=bool) if counted is None else np.asarray(counted, dtype=bool)
    if not covariates.shape[0] == targets.shape[0] == counted.shape[0] == codes.people:
        raise ValueError("covariates and targets must have one row per training sample")
    covariates, targets = covariates[counted], targets[counted]
    count, target_count = covariates.shape[0], targets.shape[1]
    basis, singular, _directions = column_space(covariates)
    rank, basis_target = singular.shape[0], _by_target(basis.T, targets)
    rng = np.random.default_rng(seed)
    probe = rng.standard_normal(count)
    # Whoever isn't counted has 0 in every column that multiplies the codes.
    operand = np.zeros((codes.people, rank + target_count + 1))
    operand[counted] = np.column_stack([basis, targets, probe])
    # A product's rounding before its division by the scale: a sum of n terms, each at most MAXIMUM_CODE |v| for a column v, less half
    # of that times v's own sum, so at most (n + 6) 1.5 MAXIMUM_CODE sum |v| roundings of eps / 2; this is over twice as much.
    rounding = 2.0 * MAXIMUM_CODE * count * np.finfo(np.float64).eps * np.abs(operand).sum(axis=0)
    borders = block_borders(store, codes.candidates)
    spans = [span for cuts in borders for span in zip(cuts[:-1].tolist(), cuts[1:].tolist())]
    sums, squares = (codes.sums, codes.squares) if count == codes.people else _counted_sums(codes, counted)
    variances = count * squares - sums * sums
    means, scales = sums / count, np.sqrt(variances.astype(np.float64)) / count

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
        representative, sign = _copies(codes, rows, sums[rows], variances[rows], products[:, -1], rounding[-1] / scales[rows], counted)
        own = np.flatnonzero(representative == np.arange(rows.shape[0]))
        active.append(rows)
        chosen.append(rows[own])
        loading, score = products[own, :rank], products[own, rank:-1]
        for name, values in dict(
            representatives=count_before + representative, signs=sign, score=score - _by_target(loading, basis_target),
            diagonal=1.0 - np.square(loading).sum(axis=1) / count,
        ).items():
            found[name].append(values)
        count_before += rows.shape[0]
    first_pass = time.perf_counter() - started
    found["square_columns"] = [np.zeros(rows.size) for rows in chosen]
    if target_count:
        source, left = source_of(chosen), None
        total = source.array_module.zeros((codes.people, PROBES))
        for tile in _tiles(source, chosen):
            if tile is not None:
                tile.accumulate_matmat(source.array_module.asarray(random_rows(rng, tile, PROBES)), total, _ESTIMATE)
        own_image = to_host(total)[counted]
        image = np.zeros((codes.people, PROBES))
        image[counted] = own_image - product(basis, cross(basis, own_image))
        for block, tile in enumerate(_tiles(source, chosen)):
            if tile is not None:
                left = tile.sample_operand(image, _ESTIMATE) if left is None else left
                found["square_columns"][block] = np.mean(np.square(to_host(tile.rmatmat(left))), axis=1)
    records = np.concatenate(active)
    whole = {name: np.ascontiguousarray(np.concatenate(found.pop(name))) for name in list(found)}  # never all of it twice
    boundaries = np.cumsum([0, *(rows.shape[0] for rows in chosen)])
    statistics = GenotypeSufficientStatistics(
        sample_count=count, active_rows=codes.candidates[records], means=means[records], scales=scales[records],
        ties=TieGroups.of_representatives(whole.pop("representatives"), whole.pop("signs")), block_boundaries=boundaries,
        chromosome_starts=boundaries[np.cumsum([0, *(cuts.shape[0] - 1 for cuts in borders)])[:-1]],
        covariate_rank=rank, target_square=np.array([np.square(target).sum() - np.square(own).sum() for target, own in zip(targets.T, basis_target.T)]), **whole,
    )
    seconds = time.perf_counter() - started
    log(f"stage0: {records.shape[0]:,} active variants, {int(boundaries[-1]):,} reduced columns in {len(chosen):,} blocks in {seconds:.1f}s")
    timing("stage0", seconds, blocks=len(chosen), first_pass=first_pass)
    return statistics
