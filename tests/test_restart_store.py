"""The restart store: a preempted fit resumes from what it made, and never from a unit its inputs or producer outgrew.

Units are whole or absent; a key holds exactly the inputs and the producing source; an engine edit keeps Stage 0, the
band and the codes, and a producer edit never reuses them. All fixtures are small synthetic CPU problems.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import full_data_fit, restart_store, stage2_wiring
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.config import TraitType
from sv_pgs.genotype_statistics import compute_genotype_statistics
from sv_pgs.restart_store import REQUEST, RestartStore, facts, load_statistics, save_statistics, unit_key

_BLOCK_CAP = 64
"""Stage 0's least block cap (``genotype_statistics``)."""


def _budget() -> ComputeBudget:
    return ComputeBudget(
        device_kind="cpu", device_ids=(), device_names=(), device_bytes=(), device_compute_capabilities=(), host_bytes=1 << 31, cpu_threads=2
    )


def _sealed(store: RestartStore, kind: str, inputs: str, group: str, payload: bytes = b"payload") -> Path:
    named = facts({"inputs": inputs})
    with store.build(kind, unit_key(named), group=group, named=named, values={"block_cap": 64}) as directory:
        (directory / "ld").mkdir()
        (directory / "ld" / "gram.f32").write_bytes(payload)
        (directory / "statistics.npz").write_bytes(b"x")
    found = store.unit(kind, unit_key(named))
    assert found is not None
    return found[0]


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


def test_a_sealed_unit_is_whole_or_absent(tmp_path: Path) -> None:
    store = RestartStore(tmp_path / "restart")
    path = _sealed(store, "stage0", "a", "model0")
    record = json.loads((path / restart_store.MANIFEST).read_text())
    assert record["files"] == {"ld/gram.f32": len(b"payload"), "statistics.npz": 1} and record["values"] == {"block_cap": 64}
    # Made again under its key, the whole unit stays: a unit is immutable.
    _sealed(store, "stage0", "a", "model0", b"another")
    assert (path / "ld" / "gram.f32").read_bytes() == b"payload" and json.loads((path / restart_store.MANIFEST).read_text())["id"] == record["id"]
    # A build that fails (a preemption is the same, less its cleanup) leaves no unit and no work.
    named = facts({"inputs": "b"})
    with pytest.raises(RuntimeError, match="preempted"):
        with store.build("stage0", unit_key(named), group="model0", named=named) as directory:
            (directory / "statistics.npz").write_bytes(b"half")
            raise RuntimeError("preempted")
    assert store.unit("stage0", unit_key(named)) is None
    assert [entry.name for entry in (tmp_path / "restart" / "stage0").iterdir()] == [path.name]
    # A file at another size, a missing manifest or a manifest of another key is no unit.
    (path / "ld" / "gram.f32").write_bytes(b"short")
    assert store.unit("stage0", path.name) is None and store.units("stage0") == []
    (path / "ld" / "gram.f32").write_bytes(b"payload")
    assert store.unit("stage0", path.name) is not None
    renamed = path.with_name("0" * 64)
    path.rename(renamed)
    assert store.unit("stage0", renamed.name) is None
    (renamed / restart_store.MANIFEST).unlink()
    assert store.units("stage0") == []


_FIRST_STAGE0_KEY = "eb11b2788e456ea59310a8d34a276e1d89b64e46f37a6d032d1521b87b3cecb2"
_FIRST_STAGE0_FACTS = {
    "block_cap": "a68b412c4282555f15546cf6e1fc42893b7e07f271557ceb021821098dd66c1b",
    "candidates": "9ec6aaa90159b8ed24433b8cc11d25386697efc12ed8232eb66bc7bca898cb47",
    "codec": "be41d3c31995863f94c8e1a123db6f511790294ad362435a42acbdcff7e5865a",
    "config": "63a0dc373f5c33a28f9767f357d721dd5ba80d75cebecac090ab9a7521ba5d81",
    "covariates": "73e723581ef893b0391942301243a500a1846379d006f440595e977554a34a8a",
    "devices": "913f582d619c222e043e83870af327f4904a3dc8ad13370c106ca5816f3393d4",
    "source": "8ccb949a9709eb40c54a6609cbeae89add76dbfa31a5431e247d0662ad542d29",
    "store": "824d80d71985f082a26997a8db88b5d1dd45b777d73585d03d236303e21bde97",
    "targets": "4bd34388b39d507c7d4b1a7bcfcfa154ea402f7fda7e00628b0b87425c2816ba",
    "training": "abc484c4009892b2bb30b5efbf5a59e67ce23e958bfa6d31b904fc3df27db486",
}
"""A Stage 0 unit's key and facts as the code whose keys held source digests (cef3f026) wrote them for the next test's inputs.
They go, with the test, when Stage 0's version is raised."""


def test_stage_0_of_a_run_from_before_versions_is_found(tmp_path: Path, monkeypatch) -> None:
    assert unit_key(_FIRST_STAGE0_FACTS) == _FIRST_STAGE0_KEY
    restart = RestartStore(tmp_path / "restart")
    with restart.build("stage0", _FIRST_STAGE0_KEY, group="model0", named=_FIRST_STAGE0_FACTS, values={"block_cap": _BLOCK_CAP}) as directory:
        (directory / "statistics.npz").write_bytes(b"x")
    monkeypatch.setattr(stage2_wiring, "_cap_limits", lambda *_args: (_BLOCK_CAP,))

    def made_again(*_args, **_kwargs):
        raise AssertionError("Stage 0 was made again")

    monkeypatch.setattr(stage2_wiring, "_block_cap", made_again)
    path, _record = stage2_wiring._stage0(
        None, np.arange(4), np.arange(3), np.ones((3, 1)), np.zeros((3, 1)), _budget(), tmp_path, restart, "model0", "store"
    )
    assert path.name == _FIRST_STAGE0_KEY


def test_superseded_released_and_unfinished_units_are_removed(tmp_path: Path) -> None:
    store = RestartStore(tmp_path / "restart")
    first = _sealed(store, "stage0", "a", "model0")
    second = _sealed(store, "stage0", "b", "model0")
    # A newer unit of a group's kind supersedes the group's older one; another group's stays.
    assert not first.exists() and second.exists()
    other = _sealed(store, "band", "c", "model3")
    checkpoints = store.mutable("checkpoints", "key", group=REQUEST, named={"source": "model"})
    assert store.mutable("checkpoints", "key", group=REQUEST, named={"source": "model"}) == checkpoints
    (checkpoints / "model0.npz").write_bytes(b"checkpoint")
    # A stop between a unit's making and its predecessor's release leaves both: asking for the unit again releases it.
    stale = store.mutable("checkpoints", "old", group=REQUEST, named={"source": "old engine"})
    assert store.mutable("checkpoints", "key", group=REQUEST, named={"source": "model"}, supersede=True) == checkpoints and not stale.exists()
    store.release("model0")
    assert not second.exists() and other.exists()
    # Work a stopped process left: an unfinished unit and an archive's temporary.
    (tmp_path / "restart" / "band" / ".unfinished").mkdir()
    (checkpoints / ".model1.npz.tmp").write_bytes(b"half")
    store.clean()
    assert not (tmp_path / "restart" / "band" / ".unfinished").exists() and not (checkpoints / ".model1.npz.tmp").exists()
    # The request's completed models outlive every group's release.
    store.release()
    assert not other.exists() and (checkpoints / "model0.npz").read_bytes() == b"checkpoint"
    assert [path.name for path, _record in store.units("checkpoints")] == ["key"]


def test_a_unit_made_again_says_which_named_input_changed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    messages: list[str] = []
    monkeypatch.setattr(restart_store, "log", messages.append)
    store = RestartStore(tmp_path / "restart")
    named = facts({"store": "contents", "targets": np.arange(4.0), "source": "producer"})
    store.explain("stage0", "model0", named)
    assert messages == ["restart store: stage0 of model0: no earlier unit; making it"]
    with store.build("stage0", unit_key(named), group="model0", named=named):
        pass
    changed = facts({"store": "contents", "targets": np.arange(4.0) + 1.0, "source": "edited producer"})
    store.explain("stage0", "model0", changed)
    assert messages[-1].startswith("restart store: stage0 of model0 made again: source, targets changed since unit")


# ---------------------------------------------------------------------------
# Stage 0's statistics
# ---------------------------------------------------------------------------


def test_stage0_is_found_by_its_inputs_and_serves_wherever_its_block_cap_fits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The block cap is a resource choice: a unit cut at a cap this machine's memory holds serves whatever the disk
    would choose now (a restored unit fills the disk the cap was read from), and a unit cut at a larger cap is made
    again at this machine's under its own key, which supersedes it."""
    from tests.test_full_data_fit import _store

    store, covariate, targets, _genetic = _store(tmp_path / "store", 7)
    rows = np.arange(400)
    covariates = np.column_stack([np.ones(rows.shape[0]), covariate[rows]])
    restart = RestartStore(tmp_path / "restart")
    limits = {"memory": 2 * _BLOCK_CAP, "disk": 2 * _BLOCK_CAP}
    monkeypatch.setattr(stage2_wiring, "_cap_limits", lambda *args: (limits["memory"], store.n_variants))
    monkeypatch.setattr(stage2_wiring, "_block_cap", lambda *args: min(limits["memory"], limits["disk"]))
    made = []
    compute = stage2_wiring.compute_genotype_statistics

    def counted(source, samples, covariates, targets, budget, block_cap, out_dir):
        made.append(block_cap)
        return compute(source, samples, covariates, targets, budget, block_cap, out_dir)

    monkeypatch.setattr(stage2_wiring, "compute_genotype_statistics", counted)

    def stage0():
        return stage2_wiring._stage0(
            store, np.arange(store.n_variants), rows, covariates, targets[rows, None],
            _budget(), tmp_path, restart, "model0", "store",
        )

    first, _record = stage0()
    limits["disk"] = _BLOCK_CAP
    assert stage0()[0] == first and made == [2 * _BLOCK_CAP]
    limits["memory"] = _BLOCK_CAP
    second, record = stage0()
    assert made == [2 * _BLOCK_CAP, _BLOCK_CAP] and record["values"]["block_cap"] == _BLOCK_CAP and second != first
    assert [path for path, _record in restart.units("stage0")] == [second] and load_statistics(second).boundaries.block_cap == _BLOCK_CAP
    store.close()


def test_stage0_statistics_round_trip_with_their_ld_store(tmp_path: Path) -> None:
    from tests.test_genotype_statistics import BLOCK_CAP, _cpu_budget, _statistics_dataset

    source, training, covariates, targets = _statistics_dataset(21)
    expected = compute_genotype_statistics(source, training, covariates, targets, _cpu_budget(), BLOCK_CAP, tmp_path / "ld")
    save_statistics(tmp_path, expected)
    with np.load(tmp_path / restart_store.STATISTICS, allow_pickle=False) as archive:
        assert all(not archive[name].dtype.hasobject for name in archive.files)
        saved = dict(archive)
    np.savez(tmp_path / restart_store.STATISTICS, allele_frequency=saved["means"], **saved)  # an array the statistics have no field for
    found = load_statistics(tmp_path)
    for field in dataclasses.fields(expected):
        if field.name not in {"tie_map", "boundaries", "ld"}:
            np.testing.assert_array_equal(getattr(expected, field.name), getattr(found, field.name))
            assert type(getattr(expected, field.name)) is type(getattr(found, field.name)) or isinstance(getattr(found, field.name), np.ndarray)
    for name in ("kept_indices", "original_to_reduced", "signs"):
        np.testing.assert_array_equal(getattr(expected.tie_map, name), getattr(found.tie_map, name))
    assert found.boundaries.chromosomes == expected.boundaries.chromosomes and found.boundaries.block_cap == expected.boundaries.block_cap
    for chromosome in expected.boundaries.chromosomes:
        np.testing.assert_array_equal(expected.boundaries.cut_costs[chromosome], found.boundaries.cut_costs[chromosome])
    for block in range(found.ld.block_count):
        np.testing.assert_array_equal(expected.ld.read_gram(block), found.ld.read_gram(block))
        if found.ld.has_adjacent(block):
            np.testing.assert_array_equal(expected.ld.read_adjacent(block), found.ld.read_adjacent(block))


# ---------------------------------------------------------------------------
# End to end: a preempted group, restarted on another disk from the mirrored store
# ---------------------------------------------------------------------------


def test_a_group_preempted_mid_eb_is_the_undisturbed_fit_on_a_fresh_disk_from_its_mirrored_restart_units(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """The band route's group of one model (``stage2_wiring.fit_models``) is preempted at its oracle's eighth call; its
    restart store is pushed to a mirror and restored into a fresh run directory, where the same request runs again in a
    fresh work directory: Stage 0, the far field and the band are read, not made, and the fit is the undisturbed one to
    the last bit. (Continued from its best state alone, a fit stopped at the eighth call ended at another optimum, its
    coefficients correlating 0.998 with these; stopped before the eighth, it still ended here.) A third run finds the
    completed model checkpointed, and a fit whose engine changed is made again with the change logged."""
    from sv_pgs.run_mirror import push, restore
    from tests.directory_remote import DirectoryRemote
    from tests.test_full_data_fit import _store

    store, covariate, targets, _genetic = _store(tmp_path / "store", 8)
    samples = store.n_samples
    training = (np.arange(samples) < samples * 4 // 5)[:, None]
    monkeypatch.setattr(stage2_wiring, "pass_costs", lambda band, source, xp: (np.inf, 0.0))
    identity = facts({"source": "engine", "problem": "synthetic"})

    def fit(run: Path, work: str, named: dict[str, str] = identity):
        (run / work).mkdir(parents=True)
        return stage2_wiring.fit_models(
            store=store, store_columns=np.arange(samples, dtype=np.int64), covariates=np.column_stack([np.ones(samples), covariate]),
            covariate_columns=np.ones((1, 2), dtype=bool), targets=np.where(training, targets[:, None], 0.0), training=training,
            trait_types=(TraitType.QUANTITATIVE,), log_variance_offset=None, budget=_budget(), work_dir=run / work, seed=5, draw_count=16,
            checkpoint_key=unit_key(named), restart=RestartStore(run / "restart" / "snv"), identity=named, store_key="store",
        )

    reference = fit(tmp_path / "reference", "work")
    original_call = full_data_fit._FullDataMeanField.__call__
    calls: list[int] = []

    def preempted(self, hyperparameters):
        points = original_call(self, hyperparameters)
        calls.append(len(calls))
        if len(calls) == 8:
            raise RuntimeError("preempted mid-EB")
        return points

    monkeypatch.setattr(full_data_fit._FullDataMeanField, "__call__", preempted)
    with pytest.raises(RuntimeError, match="preempted mid-EB"):
        fit(tmp_path / "first", "work")
    first = RestartStore(tmp_path / "first" / "restart" / "snv")
    assert [len(first.units(kind)) for kind in ("stage0", "farfield", "band")] == [1, 1, 1]
    remote = DirectoryRemote(tmp_path / "mirror")
    push(tmp_path / "first", remote)
    restore(tmp_path / "second", remote)
    capsys.readouterr()

    monkeypatch.setattr(full_data_fit._FullDataMeanField, "__call__", original_call)
    for builder in ("compute_genotype_statistics", "summary_band", "far_field_scale"):
        monkeypatch.setattr(stage2_wiring, builder, lambda *args, builder=builder, **kwargs: pytest.fail(f"made {builder} again"))
    resumed = fit(tmp_path / "second", "fresh-work")
    messages = capsys.readouterr().err
    for message in ("Stage 0 reused from its restart unit", "far field: reused its restart unit", "summary band reused from its restart unit"):
        assert message in messages
    np.testing.assert_array_equal(resumed.scoring[0].coefficients, reference.scoring[0].coefficients)
    np.testing.assert_array_equal(resumed.noise_variance, reference.noise_variance)
    assert resumed.certificate.refusals == reference.certificate.refusals
    # The group is checkpointed: its Stage 0, far field and band are released, its checkpoint kept.
    second = RestartStore(tmp_path / "second" / "restart" / "snv")
    assert [len(second.units(kind)) for kind in restart_store.KINDS] == [0, 0, 0, 0, 1]

    monkeypatch.setattr(stage2_wiring, "_fit_group", lambda *args: pytest.fail("fitted a checkpointed group again"))
    again = fit(tmp_path / "second", "third-work")
    np.testing.assert_array_equal(again.scoring[0].coefficients, resumed.scoring[0].coefficients)

    def covariates_alone(_store, _columns, covariates, model_targets, _measurement, _budget, _work_dir, _seed, draw_count, models, *_rest):
        return [
            stage2_wiring._null_genetic_model(stage2_wiring._covariate_least_squares(covariates, model_targets[:, model]), draw_count, "stand-in")
            for model in range(model_targets.shape[1])
        ]

    monkeypatch.setattr(stage2_wiring, "_fit_group", covariates_alone)
    capsys.readouterr()
    edited = facts({"source": "edited engine", "problem": "synthetic"})
    fit(tmp_path / "second", "edited-work", edited)
    assert "restart store: checkpoints of request made again: source changed since unit" in capsys.readouterr().err
    assert [path.name for path, _record in second.units("checkpoints")] == [unit_key(edited)]
    store.close()
