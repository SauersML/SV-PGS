"""A preempted fit goes on from what it made (``sv_pgs.finished``), and is the fit it would have been. All fixtures are small synthetic
CPU problems."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import fit_model, full_data_fit, null_fit, stage2_wiring
from sv_pgs.config import TraitType
from sv_pgs.finished import RECORD
from sv_pgs.fit_journal import Journal
from sv_pgs.store_block_source import STATISTICS, load_statistics, save_statistics
from tests.stores import genotypes_written, trait_request, trait_store, training_statistics


def test_stage_0_s_statistics_come_back_as_they_were_saved_and_nothing_is_pickled(tmp_path: Path) -> None:
    store, covariate, target, genetic = trait_store(tmp_path / "store", 21, tied=True)
    expected = training_statistics(store, covariate, np.column_stack([target, genetic]))
    assert len(expected.blocks()) > 4 and expected.ties.kept.shape[0] < expected.active_rows.shape[0]
    save_statistics(tmp_path, expected)
    with np.load(tmp_path / STATISTICS, allow_pickle=False) as archive:
        assert all(not archive[name].dtype.hasobject for name in archive.files)
    found = load_statistics(tmp_path)
    for field in dataclasses.fields(expected):
        if field.name != "ties":
            np.testing.assert_array_equal(getattr(expected, field.name), getattr(found, field.name))
            assert type(getattr(expected, field.name)) is type(getattr(found, field.name))
    for name in ("kept", "group", "sign"):
        np.testing.assert_array_equal(getattr(expected.ties, name), getattr(found.ties, name))


# ---------------------------------------------------------------------------
# End to end: a preempted group, restarted on another disk from the mirrored store
# ---------------------------------------------------------------------------


def test_a_group_preempted_mid_eb_is_the_undisturbed_fit_on_a_fresh_disk_from_its_mirrored_restart_units(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """A request of one model is preempted at its oracle's eighth call; its units are pushed to a mirror and brought to a fresh run
    directory, where the same request runs again in a fresh work directory: Stage 0 is read, not made, and the fit is the
    undisturbed one to the last bit. A third run finds the finished model, and a fit whose engine changed is made again with
    the change logged.

    The request goes through ``fit_model.fit``, so whatever a fit keeps between runs is in play here."""
    from all_of_us.mirror import push
    from tests.directory_remote import DirectoryRemote, bring

    store, covariate, targets, _genetic = trait_store(tmp_path / "store", 8)
    targets = (targets > np.median(targets)).astype(np.float64)
    training = np.arange(store.n_samples) < store.n_samples * 4 // 5

    def fit(run: Path, work: str):
        return fit_model.fit(trait_request(store, covariate, targets, training, run / work, restart_dir=run / "restart" / "with_sv", seed=5, trait_types=(TraitType.BINARY,)))

    def there(run: Path) -> list[str]:
        restart = run / "restart" / "with_sv"
        return sorted(record.parent.relative_to(restart).as_posix() for record in restart.rglob(RECORD))

    reference = fit(tmp_path / "reference", "work")
    original_call = full_data_fit._FullDataMeanField.__call__
    calls: list[int] = []

    def preempted(self, hyperparameters):
        points = original_call(self, hyperparameters)
        calls.append(len(calls))
        if len(calls) == 8:
            genotypes_written()
            raise RuntimeError("preempted mid-EB")
        return points

    monkeypatch.setattr(full_data_fit._FullDataMeanField, "__call__", preempted)
    with monkeypatch.context() as patched, pytest.raises(RuntimeError, match="preempted mid-EB"):
        patched.setattr(Journal, "_is_time", lambda _journal: True)  # it is stopped after seconds, and a save comes every few minutes
        fit(tmp_path / "first", "work")
    # The group's four, and the trait's own Stage 0.
    assert {"covariates", "genotypes", "size_of_genotypes", "stage0", "stage0-0"} <= {unit.split("/")[1] for unit in there(tmp_path / "first")}
    assert any(unit.startswith("model0/underway/0/course") for unit in there(tmp_path / "first"))
    remote = DirectoryRemote(tmp_path / "mirror")
    push(tmp_path / "first", remote)
    bring(tmp_path / "second", remote)
    capsys.readouterr()

    monkeypatch.setattr(full_data_fit._FullDataMeanField, "__call__", original_call)
    monkeypatch.setattr(stage2_wiring, "compute_product_statistics", lambda *args, **kwargs: pytest.fail("made Stage 0 again"))
    resumed = fit(tmp_path / "second", "fresh-work")
    said = capsys.readouterr().err
    assert "Stage 0 reused from its restart unit" in said and "fit journal: 0 goes on after" in said and "begins again" not in said
    np.testing.assert_array_equal(resumed.scoring[0].coefficients, reference.scoring[0].coefficients)
    np.testing.assert_array_equal(resumed.noise_variance, reference.noise_variance)
    assert resumed.refusals == reference.refusals
    # Its model is kept, and the group's genotypes and Stage 0 are gone.
    assert there(tmp_path / "second") == ["models/0"]

    monkeypatch.setattr(stage2_wiring, "_fit_group", lambda *args: pytest.fail("fitted a finished model again"))
    again = fit(tmp_path / "second", "third-work")
    np.testing.assert_array_equal(again.scoring[0].coefficients, resumed.scoring[0].coefficients)

    def covariates_alone(trait_store, _columns, covariates, _chosen, model_targets, _measurement, _budget, _work_dir, _seed, draw_count, models, *_rest):
        return [
            null_fit.null_genetic_model(null_fit.covariate_least_squares(covariates, model_targets[:, model]), draw_count, "stand-in")
            for model in range(model_targets.shape[1])
        ]

    monkeypatch.setattr(stage2_wiring, "_fit_group", covariates_alone)
    capsys.readouterr()
    monkeypatch.setattr(fit_model, "code_digest", lambda: "edited engine")
    fit(tmp_path / "second", "edited-work")
    assert "fitting model 0: changed: source" in capsys.readouterr().err and there(tmp_path / "second") == ["models/0"]
    store.close()
