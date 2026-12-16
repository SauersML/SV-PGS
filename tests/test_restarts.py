"""A preempted fit goes on from what it made (``sv_pgs.units``), and is the fit it would have been. All fixtures are small synthetic
CPU problems."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import full_data_fit, stage2_wiring
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.config import TraitType
from sv_pgs.genotype_statistics import STATISTICS, compute_genotype_statistics, load_statistics, save_statistics
from sv_pgs.units import RECORD

_BLOCK_CAP = 64
"""Stage 0's least block cap (``genotype_statistics``)."""


def _budget() -> ComputeBudget:
    return ComputeBudget(
        device_kind="cpu", device_ids=(), device_names=(), device_bytes=(), device_compute_capabilities=(), host_bytes=1 << 31, cpu_threads=2
    )


def test_stage0_is_found_by_its_inputs_and_serves_wherever_its_block_cap_fits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The block cap is a resource choice: a unit cut at a cap this machine's memory holds serves whatever the disk
    would choose now (a restored unit fills the disk the cap was read from), and a unit cut at a larger cap is made
    again at this machine's."""
    from tests.test_full_data_fit import _store

    store, covariate, targets, _genetic = _store(tmp_path / "store", 7)
    rows = np.arange(400)
    covariates = np.column_stack([np.ones(rows.shape[0]), covariate[rows]])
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
            _budget(), tmp_path, tmp_path / "restart", "store",
        )

    first = stage0().build
    limits["disk"] = _BLOCK_CAP
    assert stage0().build == first and made == [2 * _BLOCK_CAP]
    limits["memory"] = _BLOCK_CAP
    second = stage0()
    assert made == [2 * _BLOCK_CAP, _BLOCK_CAP] and second.build != first and load_statistics(second.place).boundaries.block_cap == _BLOCK_CAP
    store.close()


def test_stage0_statistics_round_trip_with_their_ld_store(tmp_path: Path) -> None:
    from tests.test_genotype_statistics import BLOCK_CAP, _cpu_budget, _statistics_dataset

    source, training, covariates, targets = _statistics_dataset(21)
    expected = compute_genotype_statistics(source, training, covariates, targets, _cpu_budget(), BLOCK_CAP, tmp_path / "ld")
    save_statistics(tmp_path, expected)
    with np.load(tmp_path / STATISTICS, allow_pickle=False) as archive:
        assert all(not archive[name].dtype.hasobject for name in archive.files)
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
    """The band route's group of one model (``stage2_wiring.fit_models``) is preempted at its oracle's sixth call; its
    units are pushed to a mirror and restored into a fresh run directory, where the same request runs again in a
    fresh work directory: Stage 0, the far field and the band are read, not made, and the fit is the undisturbed one to
    the last bit. (Continued from its best state alone, this fit ended at another optimum, its fitted values 0.42 noise
    variances away in squared length.) A third run finds the finished model, and a fit whose engine
    changed is made again with the change logged."""
    from sv_pgs.run_mirror import push, restore
    from tests.directory_remote import DirectoryRemote
    from tests.test_full_data_fit import _store

    store, covariate, targets, _genetic = _store(tmp_path / "store", 8)
    samples = store.n_samples
    training = (np.arange(samples) < samples * 4 // 5)[:, None]
    monkeypatch.setattr(stage2_wiring, "pass_costs", lambda band, source, xp: (np.inf, 0.0))
    identity = {"source": "engine", "problem": "synthetic", "store": "store"}

    def fit(run: Path, work: str, named: dict[str, str] = identity):
        (run / work).mkdir(parents=True)
        return stage2_wiring.fit_models(
            store=store, store_columns=np.arange(samples, dtype=np.int64), covariates=np.column_stack([np.ones(samples), covariate]),
            covariate_columns=np.ones((1, 2), dtype=bool), targets=np.where(training, targets[:, None], 0.0), training=training,
            trait_types=(TraitType.QUANTITATIVE,), log_variance_offset=None, budget=_budget(), work_dir=run / work, seed=5, draw_count=16,
            restart=run / "restart" / "with_sv", identity=named,
        )

    def there(run: Path) -> list[str]:
        restart = run / "restart" / "with_sv"
        return sorted(record.parent.relative_to(restart).as_posix() for record in restart.rglob(RECORD))

    reference = fit(tmp_path / "reference", "work")
    original_call = full_data_fit._FullDataMeanField.__call__
    calls: list[int] = []

    def preempted(self, hyperparameters):
        points = original_call(self, hyperparameters)
        calls.append(len(calls))
        if len(calls) == 6:
            raise RuntimeError("preempted mid-EB")
        return points

    monkeypatch.setattr(full_data_fit._FullDataMeanField, "__call__", preempted)
    with pytest.raises(RuntimeError, match="preempted mid-EB"):
        fit(tmp_path / "first", "work")
    assert there(tmp_path / "first") == ["model0/band", "model0/farfield", "model0/stage0"]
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
    # Its model is kept, and the group's Stage 0, far field and band are gone.
    assert there(tmp_path / "second") == ["models/0"]

    monkeypatch.setattr(stage2_wiring, "_fit_group", lambda *args: pytest.fail("fitted a finished model again"))
    again = fit(tmp_path / "second", "third-work")
    np.testing.assert_array_equal(again.scoring[0].coefficients, resumed.scoring[0].coefficients)

    def covariates_alone(_store, _columns, covariates, model_targets, _measurement, _budget, _work_dir, _seed, draw_count, models, *_rest):
        return [
            stage2_wiring._null_genetic_model(stage2_wiring._covariate_least_squares(covariates, model_targets[:, model]), draw_count, "stand-in")
            for model in range(model_targets.shape[1])
        ]

    monkeypatch.setattr(stage2_wiring, "_fit_group", covariates_alone)
    capsys.readouterr()
    fit(tmp_path / "second", "edited-work", {**identity, "source": "edited engine"})
    assert "fitting model 0: changed: source" in capsys.readouterr().err and there(tmp_path / "second") == ["models/0"]
    store.close()
