"""A fit's genotypes (``sv_pgs.training_codes``): the store's codes, read once, from which every step of the fit takes
its own, on the host and on a device."""
from __future__ import annotations

import gc
import threading
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import training_codes
from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.dosage_store import DosageStore
from sv_pgs.filed_arrays import on_memory
from sv_pgs.memory_broker import HOST, memory_scope
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from sv_pgs.training_codes import TrainingCodes, held_bytes
from tests.budgets import cpu_budget, cuda_budget
from tests.stores import TRAINING, all_codes, trait_request, trait_store, training_statistics, write_store
from tests.test_dosage_store import _two_half_dosage
from tests.test_store_block_source import BLOCK_ROWS, WORKSPACE_BYTES, _bits, _budget

cupy = _try_import_cupy()


@pytest.fixture
def store(tmp_path: Path):
    write_store(tmp_path / "store", _two_half_dosage(), "zstd")
    with DosageStore.open(tmp_path / "store") as opened:
        yield opened


def _source(codes: TrainingCodes, device_kind: str) -> StoreGenotypeBlockSource:
    """``test_store_block_source``'s blocks (gapped rows, one ending a chromosome) on ``codes``."""
    rows = np.concatenate(BLOCK_ROWS)
    values = codes.signed(codes.positions(rows)).astype(np.float64)
    indices = np.split(np.arange(rows.shape[0]), np.cumsum([block.shape[0] for block in BLOCK_ROWS])[:-1])
    return StoreGenotypeBlockSource(codes, BLOCK_ROWS, indices, values.mean(axis=1), values.std(axis=1), _budget(device_kind), WORKSPACE_BYTES)


@pytest.mark.parametrize("run", [3, 64])
def test_the_codes_are_the_store_s_and_each_is_read_once(store: DosageStore, monkeypatch: pytest.MonkeyPatch, run: int) -> None:
    """For gapped records and people, in one piece and in several."""
    monkeypatch.setattr(training_codes, "DEFAULT_INNER_CHUNK_ROWS", run)
    candidates, people = np.flatnonzero(np.arange(store.n_variants) % 7 != 3), np.arange(1, store.n_samples, 3)
    asked: list[np.ndarray] = []
    read = training_codes.StoreRowReader.read
    monkeypatch.setattr(training_codes.StoreRowReader, "read", lambda reader, rows: asked.append(rows) or read(reader, rows))
    codes = TrainingCodes(store, candidates, people)
    np.testing.assert_array_equal(np.concatenate(asked), candidates)
    expected = store.read_codes(0, store.n_variants)[candidates][:, people].astype(np.int64) - 127
    np.testing.assert_array_equal(codes.signed(np.arange(candidates.size)), expected)
    np.testing.assert_array_equal(codes.positions(candidates[[2, 5, 6]]), [2, 5, 6])
    for other in (3, store.n_variants + 1):
        with pytest.raises(ValueError, match="none of the fit's candidates"):
            codes.positions(np.array([0, other]))


@pytest.mark.parametrize("chosen", [[], [1, 1], [2, 0], [-1], [10**6]])
def test_ambiguous_or_invalid_people_and_records_are_refused(store: DosageStore, chosen: list[int]) -> None:
    for candidates, people, name in ((np.arange(3), chosen, "columns"), (chosen, np.arange(3), "candidates")):
        with pytest.raises(ValueError, match=f"{name} must be ascending"):
            TrainingCodes(store, np.asarray(candidates, dtype=np.int64), np.asarray(people, dtype=np.int64))


def test_the_ledger_holds_what_the_codes_take_of_the_memory_and_refuses_what_it_has_no_room_for(store: DosageStore, tmp_path: Path) -> None:
    with memory_scope(cpu_budget(1 << 30)) as broker:
        codes = TrainingCodes(store, np.arange(store.n_variants), np.arange(store.n_samples), tmp_path)
        gc.collect()
        held = codes.nbytes if on_memory(tmp_path) else codes.held.places
        assert broker.held(HOST) == held and codes.nbytes > codes.held.places
        room = broker.reserve(HOST, broker.remaining(HOST) - held // 2, "something else")
        with pytest.raises(MemoryError, match="needs"):
            TrainingCodes(store, np.arange(store.n_variants), np.arange(store.n_samples), tmp_path)
        room.release()
        del codes
        gc.collect()
        assert broker.held(HOST) == 0


def test_some_groups_of_records_say_how_large_the_codes_are(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """All of them where there are few, else evenly spread ones, less than half of the records here. Either way the codes come in several pieces."""
    store, *_trait = trait_store(tmp_path / "store", 7, counts=(6_000, 5_000))
    codes, asked = all_codes(store), []
    np.testing.assert_array_equal(codes.signed(np.arange(11_000)[::97]), store.read_codes(0, 11_000)[::97].astype(np.int64) - 127)
    assert held_bytes(store, codes.candidates, codes.columns) == pytest.approx(codes.held, rel=0.02)
    read = training_codes.StoreRowReader.read
    monkeypatch.setattr(training_codes, "DEFAULT_INNER_CHUNK_ROWS", 8)
    monkeypatch.setattr(training_codes.StoreRowReader, "read", lambda reader, rows: asked.append(rows.size) or read(reader, rows))
    assert held_bytes(store, codes.candidates, codes.columns) == pytest.approx(codes.held, rel=0.1)
    assert len(asked) > 1 and sum(asked) < 11_000 / 2
    store.close()


def test_a_fit_reads_the_store_before_stage_0_and_never_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Also one taken up again after Stage 0, which is the fit it would have been."""
    from sv_pgs import dosage_store, fit_model, stage2_wiring

    store, covariate, targets, _genetic = trait_store(tmp_path / "store", 7)
    monkeypatch.setattr(fit_model, "DRAW_COUNT", 16)
    training = np.arange(store.n_samples) < store.n_samples * 4 // 5
    read_codes, stage0, group_fit, engine = dosage_store.DosageStore.read_codes, stage2_wiring._stage0, stage2_wiring._fit_group, stage2_wiring.fit_from_samples
    phase, reads = ["before"], []

    def counted(self, *arguments, **keywords):
        reads.append(phase[0])
        return read_codes(self, *arguments, **keywords)

    def begun(*arguments, **keywords):
        phase[0] = "fit"
        return stage0(*arguments, **keywords)

    def fitted(*arguments, **keywords):
        phase[0] = "before"
        try:
            return group_fit(*arguments, **keywords)
        finally:
            phase[0] = "after"

    monkeypatch.setattr(dosage_store.DosageStore, "read_codes", counted)
    monkeypatch.setattr(stage2_wiring, "_stage0", begun)
    monkeypatch.setattr(stage2_wiring, "_fit_group", fitted)

    def fit(name: str):
        return fit_model.fit(trait_request(store, covariate, targets, training, tmp_path / f"{name} work", seed=5, restart_dir=tmp_path / name))

    whole = fit("whole")
    monkeypatch.setattr(stage2_wiring, "fit_from_samples", lambda *arguments, **keywords: (_ for _ in ()).throw(InterruptedError))
    with pytest.raises(InterruptedError):
        fit("stopped")
    monkeypatch.setattr(stage2_wiring, "fit_from_samples", engine)
    again = fit("stopped")
    assert reads.count("before") >= 3 and "fit" not in reads
    np.testing.assert_array_equal(again.scoring[0].coefficients, whole.scoring[0].coefficients)
    np.testing.assert_array_equal(again.scoring[0].alpha, whole.scoring[0].alpha)


def test_the_sharded_fill_runs_every_device_s_read_at_once_on_its_own_thread() -> None:
    """``ShardedDualSource.fill`` runs each shard's ``fill`` on a thread of its own, all at once (each waits at a
    barrier only the other can lift), says whether every shard holds its codes, and raises a shard's failure."""
    from sv_pgs.device_plan import ShardedDualSource, plan_blocks

    barrier = threading.Barrier(2, timeout=60)

    class Shard:
        def __init__(self, held: bool, failure: Exception | None = None) -> None:
            self.held, self.failure, self.thread = held, failure, None

        def fill(self) -> bool:
            self.thread = threading.current_thread().name
            barrier.wait()
            if self.failure is not None:
                raise self.failure
            return self.held

    def sharded(shards: list[Shard]) -> ShardedDualSource:
        return ShardedDualSource(shards, plan_blocks((0, 1), [3, 3], 10), [(0, 3), (3, 6)], 10, np)

    shards = [Shard(True), Shard(True)]
    assert sharded(shards).fill() and all(shard.thread.startswith("stage2-fill") for shard in shards) and shards[0].thread != shards[1].thread
    barrier.reset()
    assert not sharded([Shard(True), Shard(False)]).fill()
    barrier.reset()
    with pytest.raises(RuntimeError, match="device 1"):
        sharded([Shard(True), Shard(True, RuntimeError("device 1"))]).fill()


def test_without_a_device_fill_does_nothing(store: DosageStore) -> None:
    source = _source(all_codes(store), "cpu")
    assert not source.fill() and source.packed is None


@pytest.mark.cuda
def test_cuda_resident_codes_are_the_fit_s(store: DosageStore) -> None:
    """``fill`` leaves every block's codes on the device in the bytes its ledger was asked for, and a later read's tiles have them all, the
    fractions too, with the padding cleared."""
    codes = TrainingCodes(store, np.arange(store.n_variants), np.arange(0, store.n_samples, 2))
    source = _source(codes, "cuda")
    assert source.fill() and source.packed.held == source.packed.nbytes == sum(piece.room.nbytes for piece in source.packed._pieces)
    assert codes.fractions[np.concatenate(BLOCK_ROWS)].any()
    for rows, (_block, tile) in zip(BLOCK_ROWS, source.iter_tiles(), strict=True):
        found = cupy.asnumpy(tile.aligned_codes)
        np.testing.assert_array_equal(found[: rows.shape[0], : codes.people], codes.signed(rows))
        assert not found[rows.shape[0] :].any() and not found[:, codes.people :].any()


@pytest.mark.cuda(2)
def test_cuda_the_sharded_fill_holds_every_device_s_codes(tmp_path: Path) -> None:
    """On two devices every block's products are those of the one device."""
    from sv_pgs.stage2_wiring import stage2_source

    store, covariate, targets, _genetic = trait_store(tmp_path / "store", 7)
    training = np.arange(TRAINING, dtype=np.int64)
    codes = TrainingCodes(store, np.arange(store.n_variants), training)
    statistics = training_statistics(store, covariate, targets)
    one, two = (stage2_source(codes, statistics, budget, WORKSPACE_BYTES) for budget in (cuda_budget(1 << 33, host_bytes=1 << 31), cuda_budget(1 << 33, 1 << 33, host_bytes=1 << 31)))
    assert two.fill()
    right = np.random.default_rng(8).standard_normal((two.variant_count, 2))
    for (start, stop, single), (_start, _stop, peer) in zip(one.blocks(), two.blocks(), strict=True):
        operand = cupy.asarray(right[start:stop])
        assert np.array_equal(_bits(peer.matmat(operand)), _bits(single.matmat(operand)))
