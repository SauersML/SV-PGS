"""Stage 2's genotype blocks, from the fit's packed codes (``training_codes``).

One read visits every LD block once. On the host a tile's products read the packed codes where they lie. A device takes signed
codes: the host unpacks a block into one of two slots while the block before computes, and each slot is uploaded on its own
stream, so the unpacking of block b + 2, the upload of b + 1 and the products of b overlap. A device that has room keeps every
block's codes, packed (``resident_codes``), after the first read, and unpacks each into a slot for the later ones."""

from __future__ import annotations

import time
from typing import Any, Iterator, Sequence

import numpy as np
from numpy.typing import NDArray

from sv_pgs.code_products import INT8_GEMM_ALIGNMENT, CodeBlockTile
from sv_pgs.compute_budget import ComputeBudget, _try_import_cupy
from sv_pgs.genotype_statistics import GenotypeSufficientStatistics
from sv_pgs.memory_broker import HOST, MemoryBroker, current_broker, device_pool, meter_device
from sv_pgs.phase_timer import GB, timing
from sv_pgs.progress import log
from sv_pgs.resident_codes import ResidentCodes, resident_bytes
from sv_pgs.training_codes import TrainingCodes


def _aligned(count: int) -> int:
    return -(-count // INT8_GEMM_ALIGNMENT) * INT8_GEMM_ALIGNMENT


def reduced_block_layout(
    statistics: GenotypeSufficientStatistics,
) -> tuple[list[NDArray[np.int64]], list[NDArray[np.int64]], list[NDArray[np.float64]], list[NDArray[np.float64]]]:
    """Per LD block of one Stage 0 pass: its store rows, its reduced columns, and their means and
    scales. Each reduced column is its tie group's representative, whose store row, mean and scale
    Stage 0 recorded."""
    kept = np.asarray(statistics.tie_map.kept_indices, dtype=np.int64)
    boundaries = statistics.ld.block_boundaries
    block_rows, block_indices, means, scales = [], [], [], []
    for block_index in range(statistics.ld.block_count):
        reduced = np.arange(int(boundaries[block_index]), int(boundaries[block_index + 1]), dtype=np.int64)
        representatives = kept[reduced]
        block_rows.append(statistics.active_rows[representatives])
        block_indices.append(reduced)
        means.append(statistics.means[representatives])
        scales.append(statistics.scales[representatives])
    return block_rows, block_indices, means, scales


class StoreGenotypeBlockSource:
    """The LD blocks of a fit's ``codes`` as Stage 2 tiles. ``block_rows[b]`` holds block b's store rows, ascending, and
    ``block_variant_indices[b]`` its columns in the model's order; ``means`` and ``scales`` are per block row, concatenated, taken over
    the people of ``codes``: a device compares them with its codes' sums (``_uploaded``)."""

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
        self._means = xp.asarray(means, dtype=xp.float64)
        self._scales = xp.asarray(host_scales)
        if self._cupy is not None:
            # Two slots, so that the next block fills while the current one computes; the ledger's allocator meters them.
            self._signed = [xp.empty((widest_block, self._padded_samples), dtype=xp.int8) for _ in range(2)]
            self._copy_stream = self._cupy.cuda.Stream(non_blocking=True)
        # Every block's codes on the device after the first read, a cache of the ledger. Once evicted (``_drop_resident``) the next
        # read asks for it again, since the peak that evicted it can be one step's own.
        self._resident: list[Any] | None = None
        self._resident_complete = False
        self._evictions = 0
        self._refused = False
        self.resident_codes_bytes = sum(resident_bytes(self._padded_samples, codes.fractions[rows]) for rows in self._positions)
        self._broker = None
        if self._cupy is not None:
            device_id = int(self._cupy.cuda.runtime.getDevice())
            self._pool = device_pool(device_id)
            self._broker = current_broker()
            if self._broker is None or self._pool not in self._broker.meters:
                # Outside a CUDA scope: this source's own ledger of its device, metered as a scope meters it (no allocator
                # is routed through it, so only the cache's admission reads it).
                self._broker = MemoryBroker.from_budget(budget)
                meter_device(self._broker, self._cupy, device_id)

    def _admit_resident(self) -> bool:
        """Admit the resident set as a device cache from what the ledger has left (the class docstring)."""
        if self._cupy is None or self._broker is None:
            return False
        lease = self._broker.admit(self._pool, self.resident_codes_bytes, "the resident genotype codes", self._drop_resident)
        if lease is not None:
            log(f"resident genotype codes: {self.resident_codes_bytes / 1e9:.1f} GB admitted on {self._pool}{' again' if self._evictions else ''}")
            self._refused = False
        elif not self._refused:
            # Logged once per refusal spell: every read asks again.
            log(f"resident genotype codes: {self.resident_codes_bytes / 1e9:.1f} GB not admitted on {self._pool}, "
                f"{self._broker.remaining(self._pool) / 1e9:.1f} GB left: every read uploads them")
            self._refused = True
        return lease is not None

    def _forget(self) -> None:
        # A paused read and _keep can own this list too; clearing it releases every block except a tile's own.
        if self._resident is not None:
            self._resident.clear()
        self._resident = None
        self._resident_complete = False

    def release(self) -> None:
        """Give the resident codes back, and their place on the ledger, which would hold this source with them."""
        for lease in [] if self._broker is None else [lease for lease in self._broker.leases if lease.evict == self._drop_resident]:
            lease.release()
        self._forget()

    def _drop_resident(self) -> None:
        """The ledger evicts the resident set: its blocks are freed as their last tile releases them, and the next read
        asks for it again."""
        self._forget()
        self._evictions += 1
        log(f"resident genotype codes: evicted from {self._pool} (eviction {self._evictions}); the next read uploads the codes and asks again")

    def holds_codes(self) -> bool:
        """Whether this source's codes are held on its device, or would be at its next read (within what the ledger has
        left): its reads after the one that fills them then upload nothing.

        What is left is counted as the admission counts it, the pool's free blocks returned first (``remaining``)."""
        if self._resident is not None:
            return True
        return self._cupy is not None and self._broker is not None and self._broker.remaining(self._pool) >= self.resident_codes_bytes

    @property
    def resident_complete(self) -> bool:
        """Whether every block's codes are held on the device: every read from here on is a device pass."""
        return self._resident_complete and self._resident is not None

    def fill(self) -> bool:
        """The read that fills the resident codes, made now where the device would hold them (``holds_codes``) and does
        not yet hold them whole, so that the fit's first pass is a device pass and the fill can run on every device at
        once (``device_plan.ShardedDualSource.fill``); whether they are held whole after it. Nothing is done on the host,
        whose products read the packed codes, nor where the ledger would not admit a resident set."""
        if self._cupy is not None and not self.resident_complete and self.holds_codes():
            for _block in self.iter_tiles():
                pass
        return self.resident_complete

    def _keep(self, block_index: int, slot: int) -> None:
        """Pack block ``block_index``'s signed codes into the resident set (on the first read), or drop the set if the
        device cannot hold it after all."""
        resident = self._resident
        if resident is None:
            return
        try:
            packed = ResidentCodes(self._cupy, self._signed[slot][: self._block_rows[block_index].shape[0]])
        except self._cupy.cuda.memory.OutOfMemoryError:
            self.release()
            self._drop_resident()
            return
        if self._resident is resident:
            resident[block_index] = packed

    def _resident_tile(self, block_index: int, packed: ResidentCodes) -> CodeBlockTile:
        packed.unpack(self._signed[0][: self._block_rows[block_index].shape[0]])
        return self._tile(block_index, 0)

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

    @property
    def block_variant_indices(self) -> Sequence[NDArray[np.int64]]:
        return self._block_variant_indices

    def _tile(self, block_index: int, slot: int) -> CodeBlockTile:
        rows = int(self._block_rows[block_index].shape[0])
        offset = slice(int(self._offsets[block_index]), int(self._offsets[block_index + 1]))
        return CodeBlockTile.from_aligned(
            self._signed[slot][: _aligned(rows)], rows, self._samples, self._means[offset], self._scales[offset],
            self._scale_spreads[block_index], self.array_module, self._workspace_bytes,
        )

    def _uploaded(self, block_index: int, slot: int) -> CodeBlockTile:
        """The block's tile on the codes just uploaded, which join the resident set once each variant's add up to Stage 0's
        mean of them times the samples, an integer. An exchange of two samples within a variant leaves the sum as it is."""
        # The tile clears its slot's padding, so the resident copy is made after it.
        tile = self._tile(block_index, slot)
        sums = tile.aligned_codes[: tile.variant_count, : self._samples].sum(axis=1, dtype=np.int64)
        wrong = self._cupy.flatnonzero(sums != self._cupy.rint(tile.means * self._samples))
        if wrong.size:
            raise RuntimeError(
                f"block {block_index}: on {self._pool} the codes of {wrong.size} of its {tile.variant_count} variants do not add up to "
                f"Stage 0's sums, the first of store row {int(self._block_rows[block_index][int(wrong[0])])}. The copy to the device, its "
                "memory, or the codes it was given are at fault"
            )
        self._keep(block_index, slot)
        return tile

    def iter_tiles(self) -> Iterator[tuple[int, CodeBlockTile]]:
        """Yield (block_index, tile) in block order; a device's tile is valid until the next is requested."""
        if self._cupy is None:
            for block_index, rows in enumerate(self._positions):
                offset = slice(int(self._offsets[block_index]), int(self._offsets[block_index + 1]))
                yield block_index, CodeBlockTile.from_rows(self._codes, rows, self._means[offset], self._scales[offset])
            return
        if self._resident_complete and self._resident is not None:
            for block_index in range(len(self._block_rows)):
                resident = self._resident
                if resident is None:
                    # Evicted mid-read (``_drop_resident``): the blocks not yet reached are uploaded.
                    yield from self._iter_uploaded(block_index)
                    return
                tile = self._resident_tile(block_index, resident[block_index])
                del resident
                yield block_index, tile
                del tile
            return
        if self._resident is None and not self._resident_complete and self._admit_resident():
            self._resident = [None] * len(self._block_rows)
        started = time.perf_counter()
        yield from self._iter_uploaded(0)
        # The reader's work on the tiles is in this wall time.
        timing("resident_fill" if self._resident is not None else "uploaded_read", time.perf_counter() - started, gb=self.resident_codes_bytes / GB, pool=self._pool)
        # only a read that reached every block leaves a complete resident set
        self._resident_complete = self._resident is not None

    def _iter_uploaded(self, first_block: int) -> Iterator[tuple[int, CodeBlockTile]]:
        """The blocks from ``first_block`` on, unpacked and uploaded. The two host slots are a mandatory lease of the host ledger for
        the read's life."""
        cupy = self._cupy
        compute = cupy.cuda.get_current_stream()
        copied = [cupy.cuda.Event() for _ in range(2)]
        # What is queued already may be a tile's products, in either slot.
        computed = [compute.record() for _ in range(2)]
        count = len(self._block_rows)
        broker = current_broker()
        lease = None if broker is None else broker.reserve(HOST, sum(int(slot.nbytes) for slot in self._signed), "the block source's upload slots")
        try:
            staged = [np.empty(slot.shape, dtype=np.int8) for slot in self._signed]

            def unpack(position: int) -> None:
                if position < count:
                    self._codes.signed(self._positions[position], staged[position % 2][: self._positions[position].shape[0]])

            def upload(position: int) -> None:
                slot, other = position % 2, 1 - position % 2
                rows = _aligned(int(self._block_rows[position].shape[0]))
                # The device slot is free once the block that last used it has been computed, the host slot of the block
                # after this one once its own last upload has run.
                self._copy_stream.wait_event(computed[slot])
                self._signed[slot][:rows].set(staged[slot][:rows], stream=self._copy_stream)
                copied[slot].record(self._copy_stream)
                copied[other].synchronize()
                unpack(position + 1)

            if first_block < count:
                unpack(first_block)
                upload(first_block)
            for block_index in range(first_block, count):
                slot = block_index % 2
                if block_index + 1 < count:
                    upload(block_index + 1)
                compute.wait_event(copied[slot])
                tile = self._uploaded(block_index, slot)
                yield block_index, tile
                computed[slot].record(compute)
        finally:
            # an upload left behind would read a slot that is gone
            self._copy_stream.synchronize()
            if lease is not None:
                lease.release()
