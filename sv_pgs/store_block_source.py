"""The records of one training set: what Stage 0 (``product_statistics``) keeps of them, which are copies of one another, and their
blocks as a fit reads them, from the codes it holds (``training_codes``).

One read visits every LD block once, and the codes of the next ones come from the disk meanwhile. On the host a tile's products read them where they lie. A device takes signed
codes: it unpacks a block at a time from its own packed genotypes (``packed_genotypes``), which stay there from the first read on as
far as it has room."""

from __future__ import annotations

import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numba
import numpy as np
from numpy.typing import NDArray

from sv_pgs._typing import F64Array, I64Array
from sv_pgs.code_products import INT8_GEMM_ALIGNMENT, CodeBlockTile
from sv_pgs.compiled import compiled
from sv_pgs.compute_budget import ComputeBudget, _try_import_cupy
from sv_pgs.host_kernels import launch, row_sums
from sv_pgs.memory_broker import MemoryBroker, current_broker, device_pool, meter_device, to_host
from sv_pgs.packed_genotypes import PackedGenotypes
from sv_pgs.progress import GB, log, timing
from sv_pgs.shared_codes import HeldRecords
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
