"""A fit's genotypes: the codes of its candidate records for its training people, read from the store once and held by what people share.

Every step of a fit takes its genotypes from here, Stage 0 as well as each product of Stage 2, and none reads the store again
(``shared_codes``: no code is lost). They stay for the whole fit in a nameless file in its folder, of which the system keeps in memory what there is
room for (``filed_arrays``). So a fit doesn't start where the folder has no room for them (``held_bytes``), and one that is taken up again reads the store again."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from sv_pgs._typing import I64Array
from sv_pgs.dosage_store import DEFAULT_INNER_CHUNK_ROWS, DosageStore
from sv_pgs.filed_arrays import Disk
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.phase_timer import GB, timing
from sv_pgs.shared_codes import GROUP, Held, SharedCodes
from sv_pgs.store_rows import StoreRowReader


def read_together(store: DosageStore, records: int) -> int:
    """How many of ``records`` are read at a time: whole groups, with a chunk of the store or more for each of its threads."""
    return min(records, -(-int(store.reader_threads) * DEFAULT_INNER_CHUNK_ROWS // GROUP) * GROUP)


def _fill(codes: SharedCodes, store: DosageStore, records: I64Array, columns: I64Array) -> None:
    piece, broker, reader = read_together(store, records.shape[0]), current_broker(), StoreRowReader(store)
    reading = None if broker is None else broker.reserve(HOST, piece * store.n_samples, "the genotypes being read")
    for start in range(0, records.shape[0], piece):
        codes.put(start, reader.read(records[start : start + piece]), columns)
    if reading is not None:
        reading.release()


def held_bytes(store: DosageStore, candidates: I64Array, columns: I64Array) -> Held:
    """What the codes of all ``candidates`` take once they are held, judged by some of their groups: evenly spread, as many as a chunk has
    records, or all where there are no more."""
    groups = -(-candidates.shape[0] // GROUP)
    chosen = np.unique(np.linspace(0, groups - 1, min(groups, DEFAULT_INNER_CHUNK_ROWS)).astype(np.int64))
    sample = np.concatenate([candidates[group * GROUP : (group + 1) * GROUP] for group in chosen])
    codes = SharedCodes(sample.shape[0], columns.shape[0])
    _fill(codes, store, sample, columns)
    return Held(*(part * candidates.shape[0] // sample.shape[0] for part in codes.held))


class TrainingCodes(SharedCodes):
    """The codes of the ascending store rows ``candidates`` for the people in the ascending store ``columns``, in ``folder`` (None: the system's for such files). The
    host's ledger is charged what they take of the memory, as they grow and for as long as they live."""

    def __init__(self, store: DosageStore, candidates: I64Array, columns: I64Array, folder: Path | None = None) -> None:
        self.candidates, self.columns = np.asarray(candidates, dtype=np.int64), np.asarray(columns, dtype=np.int64)
        for name, chosen, most in (("candidates", self.candidates, store.n_variants), ("columns", self.columns, store.n_samples)):
            if chosen.ndim != 1 or not chosen.size or np.any(np.diff(chosen) <= 0) or np.any((chosen < 0) | (chosen >= most)):
                raise ValueError(f"{name} must be ascending, distinct and in the store")
        started, broker, disk = time.perf_counter(), current_broker(), Disk(folder, int(store.reader_threads))
        if broker is None:
            super().__init__(self.candidates.shape[0], self.columns.shape[0], disk=disk)
        else:
            lease = broker.reserve(HOST, 0, "the fit's genotypes")
            super().__init__(self.candidates.shape[0], self.columns.shape[0], lease.resize, disk)
            lease.release_with(self)
        _fill(self, store, self.candidates, self.columns)
        timing("genotype_read", time.perf_counter() - started, gb=self.nbytes / GB)

    def positions(self, rows: I64Array) -> I64Array:
        """Where the store rows ``rows`` lie among the candidates."""
        found = np.searchsorted(self.candidates, rows)
        if np.any(self.candidates[np.minimum(found, self.candidates.shape[0] - 1)] != rows):
            raise ValueError("a record of a block is none of the fit's candidates")
        return found
