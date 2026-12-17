"""Stage 2's genotype codes, kept from Stage 0's own read of the store, so that no step after Stage 0 reads it again.

Every record Stage 2 reads is one of Stage 0's candidates. ``CodeTee`` hands each tile Stage 0 reads to ``TrainingCodes``, which
keeps the training samples' codes on the host as int8, c - SIGNED_CODE_OFFSET, the bits that the device's gather and the host's
subtraction make of a streamed tile. Stage 2's reads take their tiles from them (``store_block_source``): a device's resident
codes fill in the time of their upload, and the host's products read them where they lie.

They are a cache of the host ledger (``memory_broker``): candidates x training samples bytes, admitted from what the host has left
and evicted when a mandatory lease needs the room, after which every read is the store's. A restarted fit makes none: its Stage 0
is its restart unit's, which reads no tile, and its devices fill from theirs (``StoreGenotypeBlockSource._iter_prepared``)."""

from __future__ import annotations

import contextlib
import weakref
from typing import Any

import numba
import numpy as np

from sv_pgs._typing import I64Array, U8Array
from sv_pgs.compiled import compiled
from sv_pgs.genotype_buffers import SIGNED_CODE_OFFSET
from sv_pgs.genotype_statistics import DosageCodeStore, DosageStoreTileSource
from sv_pgs.host_kernels import launch, workers_for
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.progress import log


@compiled(nogil=True)
def _signed_columns(tile, columns, offset, out):
    """out[i, k] = tile[i, columns[k]] - offset narrowed to int8 (two's complement, as the device's gather and the host's
    subtraction narrow it): a Stage 0 tile's training columns as signed codes, without the GIL, so each device's reader
    thread keeps its own tiles at once."""
    for row in range(out.shape[0]):
        for position in range(columns.shape[0]):
            out[row, position] = tile[row, columns[position]] - offset


@compiled(parallel=True, nogil=True)
def _take_rows(codes, positions, out):
    """The first of out[k] = codes[positions[k]], every worker copying."""
    for k in numba.prange(positions.shape[0]):
        out[k, : codes.shape[1]] = codes[positions[k]]


class TrainingCodes:
    """The training samples' signed codes of Stage 0's candidate records [candidates, training samples], int8 on the
    host, kept from Stage 0's own tiles (``CodeTee``), with which candidates a tile has filled: a cache of the host
    ledger (the module docstring), admitted only from what the host has left and evicted whenever a lease of the fit
    needs the room. Where the ledger cannot admit them the constructor raises ``MemoryError``; a tile they cannot take
    (or any failure of theirs) turns them off, and never reaches Stage 0. ``columns`` are the training samples' store
    columns, ascending: a block source over the same samples reads from them (``serves``)."""

    def __init__(self, candidates: I64Array, columns: I64Array) -> None:
        self.candidates = np.asarray(candidates, dtype=np.int64)
        self.columns = np.asarray(columns, dtype=np.int64)
        nbytes = self.candidates.shape[0] * self.columns.shape[0]
        # Why the codes are off (evicted, released, or a tile they could not take), or None while they are kept.
        self.off: str | None = None
        broker = current_broker()
        self._lease = None
        if broker is not None:
            held = weakref.ref(self)

            def evict() -> None:
                codes = held()
                if codes is not None:
                    codes._drop("the ledger evicted them for the fit's own memory; Stage 2 reads the store")

            self._lease = broker.admit(HOST, nbytes, "Stage 0's training codes", evict)
            if self._lease is None:
                raise MemoryError(f"Stage 0's training codes ({nbytes / 1e9:.2f} GB) do not fit what the host ledger has left: {broker.describe()}")
            self._lease.release_with(self)
        self.codes = np.empty((self.candidates.shape[0], self.columns.shape[0]), dtype=np.int8)
        self.filled = np.zeros(self.candidates.shape[0], dtype=bool)
        launch(_take_rows, self.codes[:0], self.candidates[:0], self.codes[:0])  # compiled here, not in the read ``gram_space.pass_costs`` times
        log(f"training codes: {nbytes / 1e9:.2f} GB kept from Stage 0's pass for Stage 2's reads")

    def _drop(self, reason: str) -> None:
        if self.off is None:
            self.off = reason
            log(f"training codes: off: {reason}")
        self.codes = np.empty((0, self.columns.shape[0]), dtype=np.int8)

    def capture(self, rows: I64Array, tile: U8Array) -> None:
        """Keep the training columns of a Stage 0 tile: the codes [rows, every store sample] of the candidates ``rows``,
        consecutive among the candidates (one chromosome's tile)."""
        if self.off is not None:
            return
        try:
            codes, first = self.codes, int(np.searchsorted(self.candidates, rows[0]))
            target = slice(first, first + rows.shape[0])
            if not np.array_equal(self.candidates[target], rows):
                raise ValueError("a Stage 0 tile's rows are not consecutive candidates")
            _signed_columns(tile, self.columns, SIGNED_CODE_OFFSET, codes[target])
            self.filled[target] = True
        except Exception as error:  # the codes never fail Stage 0
            self._drop(f"a Stage 0 tile could not be kept ({type(error).__name__}); Stage 2 reads the store")

    def serves(self, columns: I64Array) -> bool:
        """Whether these are the codes of the samples ``columns`` (store columns, in a block source's order)."""
        return bool(np.array_equal(self.columns, np.asarray(columns, dtype=np.int64)))

    def positions(self, rows: I64Array) -> I64Array | None:
        """The positions among the candidates of the store rows ``rows``, where every one is a candidate a
        tile filled; None where one is not (a Stage 0 that did not read it), or the codes are off."""
        rows = np.asarray(rows, dtype=np.int64)
        if self.off is not None or not self.candidates.shape[0]:
            return None
        positions = np.searchsorted(self.candidates, rows)
        if np.any(positions >= self.candidates.shape[0]) or not np.array_equal(self.candidates[np.minimum(positions, self.candidates.shape[0] - 1)], rows):
            return None
        return positions if bool(np.all(self.filled[positions])) else None

    def in_use(self) -> Any:
        """While inside, the codes are not evicted (``memory_broker.Lease.in_use``)."""
        return contextlib.nullcontext() if self._lease is None else self._lease.in_use()

    def copy_rows(self, positions: I64Array, out: np.ndarray) -> bool:
        """The first columns of out[k] = the signed codes of the candidate at ``positions[k]`` (from ``positions``), the
        codes held meanwhile; False, with ``out`` untouched, where they are off. ``out`` is C-contiguous, at least as wide."""
        with self.in_use():
            if self.off is not None:
                return False
            if out.shape[0] != positions.shape[0] or out.shape[1] < self.codes.shape[1]:
                raise ValueError(f"out must be [{positions.shape[0]}, at least {self.codes.shape[1]}]")  # the kernel checks no bounds
            with workers_for(out.size):
                launch(_take_rows, self.codes, positions, out)
        return True

    def unsigned(self, rows: I64Array) -> U8Array | None:
        """The store's own codes [rows, training samples] of the store rows ``rows``, as the store's ``read_codes``
        gives them on these columns: each kept code plus SIGNED_CODE_OFFSET in uint8, the narrowing undone; None where a
        row is not kept or the codes are off."""
        with self.in_use():
            positions = self.positions(rows)
            if positions is None:
                return None
            return self.codes[positions].view(np.uint8) + np.uint8(SIGNED_CODE_OFFSET)

    def release(self, reason: str = "released") -> None:
        """The codes dropped, for ``reason``, and their lease released."""
        self._drop(self.off or reason)
        if self._lease is not None:
            self._lease.release()


class CodeTee(DosageStoreTileSource):
    """Stage 0's tile source (``genotype_statistics.DosageStoreTileSource``) that hands every tile it reads to ``codes``,
    which never fail the read; the tiles themselves are unchanged."""

    def __init__(self, store: DosageCodeStore, candidate_rows: I64Array, codes: TrainingCodes) -> None:
        super().__init__(store, candidate_rows)
        self._codes = codes

    def read_rows(self, chromosome: str, start: int, stop: int, out: U8Array) -> None:
        super().read_rows(chromosome, start, stop, out)
        self._codes.capture(self.store_rows(chromosome)[start:stop], out[: stop - start])
