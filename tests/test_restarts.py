"""A preempted fit goes on from what it made (``sv_pgs.units``), and is the fit it would have been. All fixtures are small synthetic
CPU problems."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import fit_model, full_data_fit, stage2_wiring
from sv_pgs.genotype_statistics import STATISTICS, compute_genotype_statistics, load_statistics, save_statistics
from sv_pgs.units import RECORD
from tests.budgets import cpu_budget


def test_stage0_statistics_round_trip_with_their_ld_store(tmp_path: Path) -> None:
    from tests.test_genotype_statistics import BLOCK_CAP, _statistics_dataset

    source, training, covariates, targets = _statistics_dataset(21)
    expected = compute_genotype_statistics(source, training, covariates, targets, cpu_budget(), BLOCK_CAP, tmp_path / "ld")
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
    """A request of one model is preempted at its oracle's eighth call; its units are pushed to a mirror and brought to a fresh run
    directory, where the same request runs again in a fresh work directory: Stage 0 is read, not made, and the fit is the
    undisturbed one to the last bit. A third run finds the finished model, and a fit whose engine changed is made again with
    the change logged.

    The request goes through ``fit_model.fit``, so whatever a fit keeps between runs is in play here."""
    from all_of_us.mirror import push
    from tests.directory_remote import DirectoryRemote, bring
    from tests.stores import trait_request, trait_store

    store, covariate, targets, _genetic = trait_store(tmp_path / "store", 8)
    training = np.arange(store.n_samples) < store.n_samples * 4 // 5

    def fit(run: Path, work: str):
        return fit_model.fit(trait_request(store, covariate, targets, training, run / work, restart_dir=run / "restart" / "with_sv", seed=5))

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
            raise RuntimeError("preempted mid-EB")
        return points

    monkeypatch.setattr(full_data_fit._FullDataMeanField, "__call__", preempted)
    with pytest.raises(RuntimeError, match="preempted mid-EB"):
        fit(tmp_path / "first", "work")
    assert there(tmp_path / "first")[0] == "model0/stage0" and any(unit.startswith("model0/underway/0/course") for unit in there(tmp_path / "first"))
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
    # Its model is kept, and the group's Stage 0 is gone.
    assert there(tmp_path / "second") == ["models/0"]

    monkeypatch.setattr(stage2_wiring, "_fit_group", lambda *args: pytest.fail("fitted a finished model again"))
    again = fit(tmp_path / "second", "third-work")
    np.testing.assert_array_equal(again.scoring[0].coefficients, resumed.scoring[0].coefficients)

    def covariates_alone(trait_store, _columns, covariates, model_targets, _measurement, _budget, _work_dir, _seed, draw_count, models, *_rest):
        return [
            stage2_wiring._null_genetic_model(stage2_wiring._covariate_least_squares(covariates, model_targets[:, model]), draw_count, "stand-in")
            for model in range(model_targets.shape[1])
        ]

    monkeypatch.setattr(stage2_wiring, "_fit_group", covariates_alone)
    capsys.readouterr()
    monkeypatch.setattr(fit_model, "code_digest", lambda: "edited engine")
    fit(tmp_path / "second", "edited-work")
    assert "fitting model 0: changed: source" in capsys.readouterr().err and there(tmp_path / "second") == ["models/0"]
    store.close()
