"""A fit's genotypes (``shared_codes.TrainingCodes``): the store's codes, read once, from which every step of the fit takes
its own, on the host and on a device."""
from __future__ import annotations

import errno
import os
import threading
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from sv_pgs import shared_codes
from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.dosage_store import DosageStore
from sv_pgs.finished import Unit
from sv_pgs.memory_broker import TooLittleMemory
from sv_pgs.shared_codes import GROUP, Filed, Held, TrainingCodes
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from tests.budgets import cuda_budget
from tests.stores import TRAINING, genotypes_written, trait_request, trait_store, training_statistics, write_store
from tests.test_code_products import image_of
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
    """For gapped records and people, in one piece and in several. Each piece is on its way before the one ahead of it is packed."""
    monkeypatch.setattr(shared_codes, "DEFAULT_INNER_CHUNK_ROWS", run)
    candidates, people = np.flatnonzero(np.arange(store.n_variants) % 7 != 3), np.arange(1, store.n_samples, 3)
    asked: list[np.ndarray] = []
    packed: list[int] = []
    begin, put = shared_codes.StoreRowReader.start, TrainingCodes.put
    monkeypatch.setattr(shared_codes.StoreRowReader, "start", lambda reader, rows, out: asked.append(rows) or begin(reader, rows, out))
    monkeypatch.setattr(TrainingCodes, "put", lambda codes, start, tile, columns: packed.append(sum(map(len, asked)) - start - len(tile)) or put(codes, start, tile, columns))
    codes = TrainingCodes(store, candidates, people)
    np.testing.assert_array_equal(np.concatenate(asked), candidates)
    assert packed == [len(following) for following in asked[1:]]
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


@pytest.mark.parametrize("again_on_memory", [True, False])
@pytest.mark.parametrize("on_memory", [True, False])
def test_the_genotypes_come_back_from_the_unit_beside_the_fit(
    store: DosageStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_memory: bool, again_on_memory: bool,
) -> None:
    """Held in memory or in the unit's own files, and taken up again either way. The files are the same."""
    rows, people, unit = np.flatnonzero(np.arange(store.n_variants) % 5 != 2), np.arange(1, store.n_samples, 2), Unit(tmp_path / "genotypes", {"of": "these"})
    codes = TrainingCodes(store, rows, people, unit, on_memory)
    genotypes_written()
    other = Unit(tmp_path / "others", unit.facts)
    beside = TrainingCodes(store, rows, people, other, not on_memory)
    genotypes_written()
    for name, size in unit.record()["files"].items():
        assert (unit.place / name).read_bytes() == (other.place / name).read_bytes() and size == other.record()["files"][name]
    assert beside.held == codes.held
    monkeypatch.setattr(DosageStore, "read_codes", lambda *_arguments, **_keywords: pytest.fail("read the store again"))
    found = shared_codes.held_bytes(store, rows, people, unit)
    assert 0 < sum(found) - sum(codes.held) < 4096  # the heads of the files
    again = TrainingCodes(store, rows, people, unit, again_on_memory)
    assert isinstance(again._near, Filed) != again_on_memory
    assert again.held == codes.held
    for mine, theirs in zip((*again.arrays, again.sums, again.squares, again.fractions), (*codes.arrays, codes.sums, codes.squares, codes.fractions), strict=True):
        np.testing.assert_array_equal(mine, theirs)


def test_the_size_is_judged_once(store: DosageStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Also for a fit that was stopped before its genotypes were written. For other people it is judged anew."""
    rows, people, unit = np.arange(1, store.n_variants), np.arange(1, store.n_samples, 2), Unit(tmp_path / "genotypes", {"of": "these"})
    judged = shared_codes.held_bytes(store, rows, people, unit)
    assert judged == shared_codes.held_bytes(store, rows, people) and [path.name for path in tmp_path.iterdir()] == ["store"]  # who only asks writes nothing
    assert shared_codes.held_bytes(store, rows, people, unit, keep=True) == judged and unit.record() is None
    monkeypatch.setattr(DosageStore, "read_codes", lambda *_arguments, **_keywords: pytest.fail("read the store again"))
    assert shared_codes.held_bytes(store, rows, people, unit) == judged
    with pytest.raises(pytest.fail.Exception):
        shared_codes.held_bytes(store, rows, people, Unit(unit.place, {"of": "others"}))


def test_a_judged_size_is_hardly_ever_too_low_and_never_much_too_high(monkeypatch: pytest.MonkeyPatch) -> None:
    """Where groups of records differ as they do between regions of a genome. Where all are alike, or are looked at, it is the size itself."""
    rng, columns = np.random.default_rng(5), np.arange(10)
    monkeypatch.setattr(shared_codes, "SharedCodes", lambda _records, _people: SimpleNamespace())

    def judged(sizes: np.ndarray) -> float:
        """Over the truth. ``sizes``: the bytes of a record's codes in each group."""
        monkeypatch.setattr(shared_codes, "_fill", lambda codes, _store, records, _columns: setattr(codes, "held", Held(int(sizes[records // GROUP].sum()), 3 * records.size)))
        records = np.arange(sizes.size * GROUP)
        found = shared_codes.held_bytes(cast(DosageStore, None), records, columns)
        assert found.places == 3 * records.size + records.nbytes + columns.nbytes
        return found.codes / (GROUP * sizes.sum())

    assert judged(np.full(2_000, 5_000)) == 1.0 == judged(rng.integers(2_000, 9_000, 60))
    over = np.array([judged(rng.gamma(20.0, 250.0, 2_000).astype(np.int64)) for _genome in range(300)])
    # One in a hundred is expected; seven or more of 300 would come up in 3 of 100 such tests.
    assert np.count_nonzero(over < 1.0) < 7 and over.max() < 1.25 and 1.03 < over.mean() < 1.12


def test_a_fit_goes_on_without_a_copy(store: DosageStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Where the disk has no room for it, and where the fit ends before it is written. Nothing of it stays."""
    unit, stopped = Unit(tmp_path / "genotypes", {"of": "these"}), threading.Event()
    stopped.set()
    shared_codes._keep(unit, ExitStack(), None, {"codes": np.zeros(3, np.uint8)}, stopped)
    monkeypatch.setattr(shared_codes, "free_bytes", lambda _folder: 5)
    codes = TrainingCodes(store, np.arange(4), np.arange(store.n_samples), unit)
    genotypes_written()
    assert unit.record() is None and not list(tmp_path.glob("*genotypes*"))
    np.testing.assert_array_equal(codes.signed(np.arange(4)).astype(np.int64) + 127, store.read_codes(0, 4))


def test_genotypes_on_a_full_disk_are_refused_and_leave_nothing(store: DosageStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Those that lie nowhere else, unlike a copy. And without a unit they have no place at all."""

    def full(*_arguments: object) -> int:
        raise OSError(errno.ENOSPC, "no space left")

    rows, people = np.arange(store.n_variants), np.arange(store.n_samples)
    with pytest.raises(ValueError, match="need a unit to lie in"):
        TrainingCodes(store, rows, people, on_memory=False)
    monkeypatch.setattr(os, "pwrite", full)
    with pytest.raises(TooLittleMemory, match="is full"):
        TrainingCodes(store, rows, people, Unit(tmp_path / "genotypes", {"of": "these"}), on_memory=False)
    assert [path.name for path in tmp_path.iterdir()] == ["store"]


def test_a_fit_reads_the_store_before_stage_0_and_never_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """And one taken up again after Stage 0 doesn't read it at all. It is the fit it would have been, and leaves no genotypes behind."""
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

    def interrupted(*_arguments, **_keywords):
        genotypes_written()
        raise InterruptedError

    monkeypatch.setattr(stage2_wiring, "fit_from_samples", interrupted)
    with pytest.raises(InterruptedError):
        fit("stopped")
    monkeypatch.setattr(stage2_wiring, "fit_from_samples", engine)
    there = len(reads)
    again = fit("stopped")
    assert len(reads) == there and [path.name for path in (tmp_path / "stopped").iterdir()] == ["models"]  # the finished ones, for a later run
    assert reads.count("before") >= 3 and "fit" not in reads
    np.testing.assert_array_equal(again.scoring[0].coefficients, whole.scoring[0].coefficients)
    np.testing.assert_array_equal(again.scoring[0].alpha, whole.scoring[0].alpha)


@pytest.mark.cuda
def test_cuda_resident_codes_are_the_fit_s(store: DosageStore) -> None:
    """``fill`` leaves every block's codes on the device in the bytes its ledger was asked for, and a later read's tiles have them all, the
    fractions too, with the padding cleared."""
    codes = TrainingCodes(store, np.arange(store.n_variants), np.arange(0, store.n_samples, 2))
    source = _source(codes, "cuda")
    assert source.fill() and source.packed.held == source.packed.nbytes == sum(piece.room.nbytes for piece in source.packed._pieces)
    assert codes.fractions[np.concatenate(BLOCK_ROWS)].any()
    for rows, (_block, tile) in zip(BLOCK_ROWS, source.iter_tiles(), strict=True):
        found = cupy.asnumpy(tile._codes)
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
        assert np.array_equal(_bits(image_of(peer, operand, TRAINING, cupy)), _bits(image_of(single, operand, TRAINING, cupy)))
