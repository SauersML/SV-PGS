"""A fit's genotypes: the codes of its candidate records for its training people, read from the store once and kept packed.

Every step of a fit takes its genotypes from here, Stage 0 as well as each product of Stage 2, and none reads the store again
(``packed_codes``: no code is lost). They stay for the whole fit, so a fit whose packed codes the host can't hold doesn't
start (``packed_bytes``), and one that is taken up again reads and packs them again."""
from __future__ import annotations

import time

import numpy as np

from sv_pgs._typing import I64Array
from sv_pgs.dosage_store import DEFAULT_INNER_CHUNK_ROWS, DosageStore
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.packed_codes import PackedCodes
from sv_pgs.phase_timer import GB, timing
from sv_pgs.store_rows import StoreRowReader


def sampled(candidates: I64Array) -> I64Array:
    """The records that stand for all of them in ``packed_bytes``: as many short runs, evenly spread, as a run has records."""
    count, run = candidates.shape[0], DEFAULT_INNER_CHUNK_ROWS
    starts = np.linspace(0, max(0, count - run), run).astype(np.int64)
    return candidates[np.unique(np.minimum(starts[:, None] + np.arange(run), count - 1))]


def packed_bytes(store: DosageStore, records: I64Array, columns: I64Array) -> int:
    """What the codes of these records and people take once they are packed."""
    codes = PackedCodes(records.shape[0], columns.shape[0])
    codes.put(0, StoreRowReader(store, columns).read(records), np.arange(columns.shape[0]))
    return codes.nbytes


class TrainingCodes(PackedCodes):
    """The codes of the ascending store rows ``candidates`` for the people in the ascending store ``columns``. The host's ledger is
    charged what they take, as they grow and for as long as they live."""

    def __init__(self, store: DosageStore, candidates: I64Array, columns: I64Array) -> None:
        self.candidates, self.columns = np.asarray(candidates, dtype=np.int64), np.asarray(columns, dtype=np.int64)
        for name, chosen, most in (("candidates", self.candidates, store.n_variants), ("columns", self.columns, store.n_samples)):
            if chosen.ndim != 1 or not chosen.size or np.any(np.diff(chosen) <= 0) or np.any((chosen < 0) | (chosen >= most)):
                raise ValueError(f"{name} must be ascending, distinct and in the store")
        super().__init__(self.candidates.shape[0], self.columns.shape[0])
        started, count, broker = time.perf_counter(), self.candidates.shape[0], current_broker()
        piece = min(count, int(store.reader_threads) * DEFAULT_INNER_CHUNK_ROWS)
        reader, lease, reading = StoreRowReader(store), None, None
        if broker is not None:
            lease = broker.reserve(HOST, self.nbytes, "the packed genotypes")
            lease.release_with(self)
            reading = broker.reserve(HOST, piece * store.n_samples, "the genotypes being packed")
        for start in range(0, count, piece):
            tile = reader.read(self.candidates[start : start + piece])
            if lease is not None:
                lease.resize(self.nbytes + self.most(tile.shape[0]))
            self.put(start, tile, self.columns)
            if lease is not None:
                lease.resize(self.nbytes)
        if reading is not None:
            reading.release()
        timing("genotype_read", time.perf_counter() - started, gb=self.nbytes / GB)

    def positions(self, rows: I64Array) -> I64Array:
        """Where the store rows ``rows`` lie among the candidates."""
        found = np.searchsorted(self.candidates, rows)
        if np.any(self.candidates[np.minimum(found, self.candidates.shape[0] - 1)] != rows):
            raise ValueError("a record of a block is none of the fit's candidates")
        return found
