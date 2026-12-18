"""The pre-registered panel test: per-trait one-sided tests on a frozen primary fold,
Hommel-adjusted, combined by w'z / sqrt(w'Rw) with frozen power weights."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats

from all_of_us import held_out_comparison as comparison, output_tables
from all_of_us import report
from all_of_us.config import PanelInputs
from all_of_us.output_tables import read_table
from all_of_us.probability_calibration import proper_scores
from sv_pgs.config import TraitType
from tests.step_summaries import FLOORS, step_summary


def test_hommel_matches_its_closed_form_and_never_falls_below_the_raw_p_value():
    # Two hypotheses: Hommel equals Hochberg, max(p) for the larger and min(2 p_min, max p) for the smaller.
    np.testing.assert_allclose(comparison.hommel_adjusted(np.array([0.01, 0.04])), [0.02, 0.04])
    np.testing.assert_allclose(comparison.hommel_adjusted(np.array([0.03, 0.04])), [0.04, 0.04])
    p = np.random.default_rng(1).uniform(size=12)
    adjusted = comparison.hommel_adjusted(p)
    assert np.all(adjusted >= p) and np.all(adjusted <= np.minimum(1.0, p.size * p) + 1e-15)


def test_the_panel_z_is_stouffers_for_independent_traits_and_refuses_negative_weights():
    z = np.array([1.0, 2.0, 3.0])
    assert comparison.panel_z(z, np.ones(3), np.eye(3)) == pytest.approx(6 / np.sqrt(3))
    # Perfectly correlated traits with equal z carry one trait's evidence.
    assert comparison.panel_z(np.full(3, 2.0), np.ones(3), np.ones((3, 3))) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="non-negative"):
        comparison.panel_z(z, np.array([1.0, -1.0, 1.0]), np.eye(3))


@pytest.mark.parametrize("metric", ["log_loss", "brier"])
def test_the_frozen_gains_error_over_few_equal_families_is_that_of_their_means(metric):
    rng = np.random.default_rng(12)
    labels = (np.arange(60) % 3 == 0).astype(float)
    baseline, candidate = rng.normal(size=60) + labels, rng.normal(size=60) + 1.5 * labels
    first, second = (comparison.mean_of(proper_scores(labels, logits)[metric], np.repeat(np.arange(3), 20)) for logits in (baseline, candidate))
    gain = first - second
    of_family = (proper_scores(labels, baseline)[metric] - proper_scores(labels, candidate)[metric]).reshape(3, 20).mean(axis=1)
    assert gain.estimate == pytest.approx(of_family.mean())
    assert gain.standard_error == pytest.approx(of_family.std(ddof=1) / np.sqrt(3))


def _panel_run(tmp_path, monkeypatch, weights, primary_fold=1, asthma_cases=None):
    rng = np.random.default_rng(7)
    n = 3000
    folds = np.arange(n) % 3
    families = np.arange(n) // 2
    liability = rng.normal(size=(n, 3))
    targets = np.column_stack([
        (liability[:, 0] + rng.normal(size=n) > 1.0).astype(float),
        (liability[:, 1] + rng.normal(size=n) > 0.5).astype(float),
        liability[:, 2] + rng.normal(size=n),
    ])
    if asthma_cases is not None:
        targets[:, 0] = 0.0
        for fold, count in enumerate(asthma_cases):
            targets[np.flatnonzero(folds == fold)[:count], 0] = 1.0
    # The with_sv arm sees more of each liability than the snv_indel arm.
    snv = liability * 0.5 + rng.normal(size=(n, 3))
    sv = liability * 0.9 + rng.normal(size=(n, 3))
    scores_by_arm = np.stack([snv, sv])
    cohort = SimpleNamespace(
        trait_names=("asthma", "gout", "height"), trait_types=(TraitType.BINARY, TraitType.BINARY, TraitType.QUANTITATIVE),
        targets=targets, held_out=np.ones((n, 3), dtype=bool), trait_models=lambda trait: np.array([trait]), covariates=np.ones((n, 1)), covariate_columns=np.ones((3, 1), bool), folds=folds, families=families,
        ancestry=["group"] * n, half=["imputed"] * n, evaluated_folds=lambda trait, fold_count: tuple(range(fold_count)),
    )
    scores = SimpleNamespace(
        held_out_linear_predictor=scores_by_arm, held_out_genetic=scores_by_arm, held_out_calibrated_logits=scores_by_arm - 1.0, held_out_structural=sv - snv,
    )
    monkeypatch.setattr(report, "read_cohort", lambda run: cohort)
    monkeypatch.setattr(report, "read_scores", lambda run: scores)
    panel = PanelInputs.from_mapping({"primary_fold": primary_fold, "weights": weights}, cohort.trait_names, 3)
    run = SimpleNamespace(
        summary=step_summary, budget=SimpleNamespace(host_bytes=1 << 28),
        config=SimpleNamespace(fold_count=3, fit_floors=lambda: FLOORS, calibration_fraction=0.1, panel=panel, seed=7, left_out_people=None, test_fold=lambda: panel.primary_fold, baselines=lambda: tmp_path / "run" / "baselines"),
    )
    summary = report.report_step(run, tmp_path)
    rows = read_table(tmp_path / "panel.tsv") if (tmp_path / "panel.tsv").exists() else []
    return summary, rows, cohort, scores


def test_the_report_writes_the_panel_on_the_primary_fold_and_it_is_exportable(tmp_path, monkeypatch):
    weights = {"asthma": 0.5, "gout": 0.3, "height": 0.2}
    summary, rows, cohort, scores = _panel_run(tmp_path, monkeypatch, weights)
    output_tables.check_exportable(tmp_path / "panel.tsv")
    assert "panel.tsv" in summary["files"] and json.loads((tmp_path / output_tables.EXPORTABLE_FILE).read_text())[-1] == "panel.tsv"
    by_trait = {row["trait"]: row for row in rows}
    assert [row["metric"] for row in rows[:3]] == ["log_likelihood_gain", "log_likelihood_gain", "delta_pgs_partial_r2"]
    # Each trait's z is its paired test on the primary fold alone.
    fold = cohort.folds == 1
    without, with_sv = (
        comparison.mean_of(proper_scores(cohort.targets[fold, 0], logits)["log_loss"], cohort.families[fold]) for logits in scores.held_out_calibrated_logits[:, fold, 0]
    )
    assert float(by_trait["asthma"]["z"]) == pytest.approx((without - with_sv).z_score, rel=1e-5)
    assert by_trait["asthma"]["n"] == "1000"
    z = np.array([float(by_trait[name]["z"]) for name in cohort.trait_names])
    assert np.all(z > 0) and summary["panel"]["panel_z"] > 3
    assert float(by_trait["panel"]["z"]) == pytest.approx(summary["panel"]["panel_z"], rel=1e-5)
    # Unrelated people across traits: R is near the identity, so the panel is near the weighted Stouffer.
    w = np.array([0.5, 0.3, 0.2])
    assert summary["panel"]["panel_z"] == pytest.approx(w @ z / np.sqrt(w @ w), rel=0.1)
    adjusted = comparison.hommel_adjusted(stats.norm.sf(z))
    np.testing.assert_allclose([float(by_trait[name]["p_hommel"]) for name in cohort.trait_names], adjusted, rtol=1e-3)


def test_the_panel_is_tested_only_in_a_run_that_has_all_of_it(tmp_path, monkeypatch):
    (tmp_path / "whole").mkdir()
    summary, rows, _cohort, _scores = _panel_run(tmp_path / "whole", monkeypatch, {"asthma": 0.5, "gout": 0.5})
    assert [row["trait"] for row in rows] == ["asthma", "gout", "panel"] and summary["panel"]["traits_in_panel"] == ["asthma", "gout"]
    (tmp_path / "part").mkdir()
    summary, rows, _cohort, _scores = _panel_run(tmp_path / "part", monkeypatch, {"asthma": 0.5, "hypertension": 0.5})
    assert rows == [] and "panel.tsv" not in summary["files"] and "lacks a disease or trait of the panel" in summary["panel"]


@pytest.mark.parametrize("asthma_cases,shown", [
    ((60, 25, 12), ("60", "suppressed", "suppressed")),
    ((60, 60, 60), ("60", "60", "60")),
])
def test_the_panel_shows_a_primary_fold_only_where_the_accuracy_table_shows_it(tmp_path, monkeypatch, asthma_cases, shown):
    # 97 cases in all and 60 in fold 0 are shown, so the 25 of the primary fold would give fold 2's 12.
    summary, rows, _cohort, _scores = _panel_run(tmp_path, monkeypatch, {"asthma": 0.5, "gout": 0.5, "height": 0.0}, asthma_cases=asthma_cases)
    accuracy = [row for row in read_table(tmp_path / "accuracy.tsv") if row["trait"] == "asthma"]
    assert {(row["level"], row["cases"]) for row in accuracy if row["cell"] == "fold"} == set(zip("012", shown))
    assert {row["cases"] for row in accuracy if row["cell"] == "all"} == {str(sum(asthma_cases))}
    asthma, gout = rows[:2]
    values = ("estimate", "standard_error", "z", "p_one_sided", "p_hommel")
    assert (asthma["n"], asthma["cases"]) == ("1000", shown[1])
    assert [bool(asthma[column]) for column in values] == [shown[1] != "suppressed"] * len(values)
    # The other traits' tests and the panel's own are written either way, over every trait tested.
    assert all(gout[column] for column in values) and rows[-1]["z"]
    assert summary["panel"]["traits_in_panel"] == ["asthma", "gout", "height"]
    output_tables.check_exportable(tmp_path / "panel.tsv")
