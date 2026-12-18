"""A fit's genotypes (``shared_codes.TrainingCodes``): the store's codes, read once, from which every step of the fit takes
its own, on the host and on a device."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sv_pgs import shared_codes
from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.dosage_store import DosageStore
from sv_pgs.shared_codes import TrainingCodes
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from tests.budgets import cuda_budget
from tests.stores import TRAINING, trait_request, trait_store, training_statistics, write_store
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
    monkeypatch.setattr(shared_codes, "DEFAULT_INNER_CHUNK_ROWS", run)
    candidates, people = np.flatnonzero(np.arange(store.n_variants) % 7 != 3), np.arange(1, store.n_samples, 3)
    asked: list[np.ndarray] = []
    read = shared_codes.StoreRowReader.read
    monkeypatch.setattr(shared_codes.StoreRowReader, "read", lambda reader, rows, out: asked.append(rows) or read(reader, rows, out))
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
