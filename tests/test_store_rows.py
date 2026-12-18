"""Scattered rows of a dosage store read at once are each row's own codes, and each chunk is read once."""
from __future__ import annotations

import gc

import threading
import weakref
from pathlib import Path

import numpy as np
import pytest

from sv_pgs.dosage_store import DosageStore, StoreRowReader, finish, row_chunks
from sv_pgs.memory_broker import HOST, MemoryBroker, memory_scope
from sv_pgs.training_codes import TrainingCodes
from tests.budgets import cpu_budget
from tests.stores import write_store

_COUNTS = {"chr21": 1500, "chr22": 900}
_SAMPLES = 70


@pytest.fixture
def store_and_codes(tmp_path: Path):
    generator = np.random.default_rng(29)
    codes = {name: generator.integers(0, 255, size=(count, _SAMPLES), dtype=np.uint8) for name, count in _COUNTS.items()}
    milli = {name: np.rint(values / 127.0 * 1000.0).astype(np.int64) for name, values in codes.items()}
    write_store(tmp_path / "store", [{name: values[:, half] for name, values in milli.items()} for half in (slice(35), slice(35, _SAMPLES))], "zstd")
    with DosageStore.open(tmp_path / "store") as store:
        yield store, np.concatenate(list(codes.values()))


@pytest.mark.parametrize("columns", [None, np.arange(3, 60, 4)])
@pytest.mark.parametrize("shift", [0, 127])
def test_scattered_rows_are_their_own_codes_and_a_chunk_is_read_once(store_and_codes, columns, shift) -> None:
    store, codes = store_and_codes
    generator = np.random.default_rng(31)
    # Singletons, several in one chunk, a run across chunks and one across the chromosomes' boundary.
    rows = np.unique(np.concatenate([generator.choice(2400, size=150, replace=False), np.arange(120, 140), np.arange(1490, 1510), [0, 2399]]))
    reads: list[tuple[int, int]] = []
    lock = threading.Lock()
    read_codes = store.read_codes

    def recorded(start, stop, sample_indices=None, out=None):
        with lock:
            reads.append((start, stop))
        return read_codes(start, stop, sample_indices, out)

    store.read_codes = recorded
    expected = codes[rows] if columns is None else codes[rows][:, columns]
    padded = np.full((rows.shape[0], expected.shape[1] + 2), 9, dtype=np.uint8)
    # Stage 0's tiles are contiguous, so a run is read straight into them; a block's slot is padded.
    out = np.empty(expected.shape, dtype=np.uint8) if shift == 0 else padded[:, :-2]
    finish(StoreRowReader(store, columns).start(rows, out, shift))
    np.testing.assert_array_equal(out, expected - np.uint8(shift))
    assert np.all(padded[:, -2:] == 9)
    chunks = [row_chunks(store.chromosome_starts, np.arange(start, stop)) for start, stop in reads]
    assert all(np.all(chunk == chunk[0]) for chunk in chunks)
    assert sorted(int(chunk[0]) for chunk in chunks) == np.unique(row_chunks(store.chromosome_starts, rows)).tolist()


def test_a_failed_read_is_raised_after_every_read_is_done(store_and_codes) -> None:
    store, codes = store_and_codes
    read_codes = store.read_codes

    def failing(start, stop, sample_indices=None, out=None):
        if start == 0:
            raise OSError("disk")
        return read_codes(start, stop, sample_indices, out)

    store.read_codes = failing
    rows = np.arange(0, 2400, 50)
    out = np.empty((rows.shape[0], _SAMPLES), dtype=np.uint8)
    with pytest.raises(OSError, match="disk"):
        finish(StoreRowReader(store).start(rows, out))
    np.testing.assert_array_equal(out[2:], codes[rows[2:]])


@pytest.mark.parametrize("charged", [StoreRowReader, lambda store: TrainingCodes(store, np.arange(3), np.arange(5))])
def test_a_charge_does_not_keep_the_cache_of_its_holder(store_and_codes, charged) -> None:
    """The ledger holds a cache by its holder's eviction method, as it does a block source's codes on a device, and the source has the
    fit's packed codes. When the ledger goes, so do all."""
    store, _codes = store_and_codes

    class Holder:
        def __init__(self, ledger: MemoryBroker) -> None:
            self.charged = charged(store)
            assert ledger.admit(HOST, 1, "a cache", self.drop) is not None

        def drop(self) -> None:
            pass

    budget = cpu_budget(1 << 30)
    with memory_scope(budget) as broker:
        holder = weakref.ref(Holder(broker))
    del broker
    gc.collect()
    assert holder() is None
