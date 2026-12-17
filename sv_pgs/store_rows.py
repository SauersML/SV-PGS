"""Scattered rows of a dosage store: Stage 0's candidates, an LD block's columns, a score's records.

A whole genome's fitted records are about 1 in 127 of the store's, so nearly every one lies alone among records no
one reads. A zstd store decodes an inner chunk whole, so the wanted rows of one chunk are one read, from the first to
the last, and a chunk is decoded once however many of its rows are wanted. The chunks are read on the store's reader
threads at once, which keeps the decoders and the disk's queue busy; one chunk-wide buffer a thread is all the memory
that adds, charged to the current ledger for the reader's lifetime.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import Any

import numpy as np

from sv_pgs._typing import I64Array, U8Array
from sv_pgs.dosage_store import DEFAULT_INNER_CHUNK_ROWS
from sv_pgs.memory_broker import HOST, current_broker


def row_chunks(chromosome_starts: I64Array, rows: I64Array) -> I64Array:
    """The inner chunk of each store row, numbered through the store: each chromosome's arrays start a chunk."""
    first_chunks = np.concatenate(([0], np.cumsum(-(-np.diff(chromosome_starts) // DEFAULT_INNER_CHUNK_ROWS))))
    chromosome = np.searchsorted(chromosome_starts, rows, side="right") - 1
    return first_chunks[chromosome] + (rows - chromosome_starts[chromosome]) // DEFAULT_INNER_CHUNK_ROWS


def finish(reads: list[Future[None]]) -> None:
    """Wait for every read, so that none writes afterwards, then raise what any of them raised."""
    wait(reads)
    for read in reads:
        read.result()


def begin(pool: ThreadPoolExecutor, work: Callable[..., Any], *arguments: Any) -> Future[Any]:
    """``pool.submit``, a MemoryError where the machine has no room for the stack of the thread it needs: that costs a trait its fit, as
    an array without room does, and not the call."""
    try:
        return pool.submit(work, *arguments)
    except RuntimeError as error:
        if "start new thread" not in str(error):  # Python gives this failure no class of its own
            raise
        raise MemoryError(f"no room for another thread: {error}") from error


class StoreRowReader:
    """Reads ascending rows of ``store`` over every sample, or over its ascending ``columns``."""

    def __init__(self, store: Any, columns: I64Array | None = None) -> None:
        self._store = store
        self._columns = columns
        self._width = int(store.n_samples if columns is None else columns.shape[0])
        threads = int(store.reader_threads)
        self._pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="store-rows")
        self._buffers = threading.local()
        broker = current_broker()
        if broker is not None:
            lease = broker.reserve(HOST, threads * DEFAULT_INNER_CHUNK_ROWS * self._width, "the store row reader's chunk buffers")
            lease.release_with(self)

    def start(self, rows: I64Array, out: U8Array, shift: int = 0) -> list[Future[None]]:
        """Begin filling ``out[k]`` with the codes of row ``rows[k]`` less ``shift``, modulo 256; ``finish`` the reads
        before using ``out``."""
        cuts = np.flatnonzero(np.diff(row_chunks(self._store.chromosome_starts, rows))) + 1
        bounds = np.unique([0, *cuts.tolist(), rows.shape[0]]).tolist()
        return [begin(self._pool, self._read, rows[first:last], out[first:last], shift) for first, last in zip(bounds[:-1], bounds[1:])]

    def read(self, rows: I64Array) -> U8Array:
        """The codes of ``rows`` in a new array."""
        codes = np.empty((rows.shape[0], self._width), dtype=np.uint8)
        finish(self.start(rows, codes))
        return codes

    def _read(self, rows: I64Array, out: U8Array, shift: int) -> None:
        low, high = int(rows[0]), int(rows[-1]) + 1
        if high - low == rows.shape[0] and out.flags.c_contiguous:
            self._store.read_codes(low, high, self._columns, out=out)
            if shift:
                np.subtract(out, np.uint8(shift), out=out)
            return
        if not hasattr(self._buffers, "codes"):
            self._buffers.codes = np.empty(DEFAULT_INNER_CHUNK_ROWS * self._width, dtype=np.uint8)
        span = self._buffers.codes[: (high - low) * self._width].reshape(high - low, self._width)
        self._store.read_codes(low, high, self._columns, out=span)
        np.subtract(span[rows - low], np.uint8(shift), out=out)
