"""The held-out tables: accuracy, partial r^2, method pairs and baselines."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from all_of_us import held_out_comparison, output_tables
from all_of_us.config import ARMS, BASELINE_DIRECTORY
from all_of_us.effects import genetic_variance_lines
from all_of_us.held_out import (
    HeldOutCell,
    HeldOutTrait,
    STACKING_SPLITS,
    baseline_scores,
    evaluated_counts,
    method_pairs,
    partial_r2,
    partial_r2_tables,
    scored_folds,
    stacked_scores,
    write_baseline_scores,
)
from all_of_us.people import Cohort
from sv_pgs.config import TraitType


def _held_out_traits(generator: np.random.Generator, rows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Families (pairs among the first 400 rows, then singletons) in two folds by family, ancestry labels with 15 amr
    people in fold 0, and a quantitative trait whose with_sv score adds a part the snv_indel score misses."""
    families = np.unique(np.r_[np.arange(400) // 2, 200 + np.arange(rows - 400)], return_inverse=True)[1].astype(np.int64)
    folds = families % 2
    ancestry = np.where(np.arange(rows) % 3 == 0, "afr", "eur").astype(object)
    ancestry[np.flatnonzero(folds == 0)[:15]] = "amr"
    age, female = generator.uniform(30.0, 80.0, rows), generator.integers(0, 2, rows).astype(np.float64)
    pcs = generator.normal(size=(rows, 3))
    covariates = np.column_stack([np.ones(rows), age, age**2, age * female, female, pcs])
    small, structural = generator.normal(size=rows), generator.normal(size=rows)
    target = 0.01 * age + 0.5 * female + pcs[:, 0] + small + 0.5 * structural + 2.0 * generator.normal(size=rows)
    snv_indel = small + 0.5 * pcs[:, 0] + generator.normal(size=rows)
    scores = {"snv_indel": snv_indel, "with_sv": snv_indel + 0.5 * structural, "ldpred2_auto": small + 1.5 * generator.normal(size=rows)}
    return families, folds, ancestry.astype(str), {"target": target, "covariates": covariates, "scores": scores, "structural": 0.5 * structural}


def test_the_partial_r2_tables_resample_every_method_and_trait_on_the_same_families(tmp_path: Path) -> None:
    generator = np.random.default_rng(15)
    rows = 3000
    families, folds, ancestry, data = _held_out_traits(generator, rows)
    evaluated = folds == 0

    def trait(name: str, trait_folds: tuple[int, ...]) -> HeldOutTrait:
        held = np.isin(folds, trait_folds)
        targets = np.where(held, data["target"], np.nan)
        scores = {method: np.where(held, score, np.nan) for method, score in data["scores"].items()}
        scores |= stacked_scores(targets, data["covariates"], scores, np.where(held, data["structural"], np.nan), families, folds, trait_folds, 7)
        return HeldOutTrait(name, False, data["target"], data["covariates"], scores, trait_folds)

    # "ldl_again" is ldl on the same people: a meta-analysis that knows they were resampled together counts it once.
    traits = [trait("ldl", (0,)), trait("ldl_again", (0,)), trait("crossfit", (0, 1))]
    tables, incomplete = partial_r2_tables(traits, families, folds, list(ancestry), 7, 400, 1 << 26)
    partial, paired, meta = tables["partial_r2.tsv"], tables["paired_differences.tsv"], tables["meta_analysis.tsv"]
    assert incomplete == []
    partial_rows = {line[:4]: dict(zip(output_tables.PARTIAL_R2.columns, line, strict=True)) for line in partial}
    paired_rows = {line[:5]: dict(zip(output_tables.PAIRED_DIFFERENCES.columns, line, strict=True)) for line in paired}
    held = np.flatnonzero(evaluated)
    for method, score in data["scores"].items():
        row = partial_rows["ldl", method, "all", "all"]
        point = partial_r2(data["target"][held], score[held], data["covariates"][held])
        assert row["n"] == str(held.shape[0]) and float(row["partial_r2"]) == pytest.approx(point, rel=1e-5)
        # The bootstrap error of a squared correlation is about its delta-method 2 r (1 - r^2) / sqrt(n).
        assert float(row["standard_error"]) == pytest.approx(2.0 * np.sqrt(point) * (1.0 - point) / np.sqrt(held.shape[0]), rel=0.3)
        assert float(row["ci_low"]) < point < float(row["ci_high"]) and row["inference"] == "conditional_on_fitted_models"
    gain = paired_rows["ldl", "with_sv", "snv_indel", "all", "all"]
    assert float(gain["estimate"]) > 0.0 and float(gain["ci_low"]) > 0.0 and float(gain["p_value"]) < 0.01 and float(gain["p_bootstrap"]) < 0.01
    estimate = float(partial_rows["ldl", "with_sv", "all", "all"]["partial_r2"]) - float(partial_rows["ldl", "snv_indel", "all", "all"]["partial_r2"])
    assert float(gain["estimate"]) == pytest.approx(estimate, rel=1e-4, abs=1e-6)
    stacks = ("ldpred2_auto+with_sv", "ldpred2_auto+structural")
    assert {(candidate, baseline) for _trait, candidate, baseline, _cell, _level in paired_rows} == {
        ("with_sv", "snv_indel"), ("with_sv", "ldpred2_auto"), ("snv_indel", "ldpred2_auto"), *((stack, "ldpred2_auto") for stack in stacks),
    }
    # LDpred2-auto gains from SV-PGS stacked onto it on the same people, and from the structural part alone.
    for stack in stacks:
        stacked = paired_rows["ldl", stack, "ldpred2_auto", "all", "all"]
        assert float(stacked["estimate"]) > 0.0 and float(stacked["ci_low"]) > 0.0 and float(stacked["p_value"]) < 0.01
    # The 15 amr people of the test fold are hidden, and with them the next smallest ancestry group.
    assert partial_rows["ldl", "with_sv", "ancestry", "amr"]["n"] == "1-20 (suppressed)" and partial_rows["ldl", "with_sv", "ancestry", "amr"]["partial_r2"] == ""
    assert partial_rows["ldl", "with_sv", "ancestry", "afr"]["n"] == "suppressed" and partial_rows["ldl", "with_sv", "ancestry", "eur"]["partial_r2"]
    # Across folds: each fold's own partial r^2 weighted by its rows, and no z or p.
    cross = partial_rows["crossfit", "with_sv", "all", "all"]
    fold_values = [
        (np.sum(folds == fold), partial_r2(data["target"][folds == fold], data["scores"]["with_sv"][folds == fold], data["covariates"][folds == fold]))
        for fold in (0, 1)
    ]
    assert float(cross["partial_r2"]) == pytest.approx(sum(count * value for count, value in fold_values) / rows, rel=1e-5)
    assert cross["inference"] == "descriptive_cross_fit" and paired_rows["crossfit", "with_sv", "snv_indel", "all", "all"]["p_value"] == ""
    # The meta-analysis reads the two copies' covariance from the shared resamples: its error is one copy's, not 1/sqrt(2) of it.
    meta_rows = {line[:5]: dict(zip(output_tables.META_ANALYSIS.columns, line, strict=True)) for line in meta}
    fixed = meta_rows["with_sv", "snv_indel", "all", "all", "fixed"]
    assert fixed["traits"] == "ldl;ldl_again" and fixed["covariance"] == "joint_bootstrap" and fixed["positive_traits"] == 2
    assert float(fixed["estimate"]) == pytest.approx(float(gain["estimate"]), rel=1e-5)
    assert float(fixed["standard_error"]) == pytest.approx(float(gain["standard_error"]), rel=1e-4)
    assert ("with_sv", "snv_indel", "ancestry", "eur", "fixed") in meta_rows and ("with_sv", "snv_indel", "ancestry", "afr", "fixed") not in meta_rows
    # Its covariance is exported: the copies' covariance is each one's variance.
    covariance = {line[:6]: float(line[6]) for line in tables["trait_covariance.tsv"]}
    assert covariance["with_sv", "snv_indel", "all", "all", "ldl", "ldl_again"] == pytest.approx(float(gain["standard_error"]) ** 2, rel=1e-4)
    # One ancestry group shown: no test of a difference between groups.
    assert tables["heterogeneity.tsv"] == []
    # The same seed draws the same resamples.
    assert partial_r2_tables(traits[:1], families, folds, list(ancestry), 7, 400, 1 << 26)[0]["partial_r2.tsv"] == [
        line for line in partial if line[0] == "ldl"
    ]
    assert not output_tables.write_tables(tmp_path, tables)["not_exportable"]
    # Without the amr people, the afr and eur groups are both shown, and their SV gains are tested for a difference,
    # for the trait and for the traits combined.
    grouped = np.where(ancestry == "amr", "eur", ancestry)
    tables, _incomplete = partial_r2_tables(traits[:2], families, folds, list(grouped), 7, 400, 1 << 26)
    heterogeneity = {line[:4]: dict(zip(output_tables.HETEROGENEITY.columns, line, strict=True)) for line in tables["heterogeneity.tsv"]}
    row = heterogeneity["ldl", "with_sv", "snv_indel", "ancestry"]
    assert row["levels"] == "afr;eur" and row["degrees"] == 1 and 0.0 <= float(row["p_value"]) <= 1.0
    assert ("combined", "with_sv", "snv_indel", "ancestry") in heterogeneity
    # A baseline without a score on a held-out row the cells read is left out of that trait, never compared on fewer
    # people, and so is any stack on it; an arm without one is an error.
    partial_scores = dict(traits[0].scores)
    partial_scores["ldpred2_auto"] = np.where(np.arange(rows) == held[0], np.nan, partial_scores["ldpred2_auto"])
    lines = partial_r2_tables([dataclasses.replace(traits[0], scores=partial_scores)], families, folds, list(ancestry), 7, 20, 1 << 26)
    assert lines[1] == ["ldl: ldpred2_auto"] and {line[1] for line in lines[0]["partial_r2.tsv"]} == {*ARMS, *stacks}
    assert {(line[1], line[2]) for line in lines[0]["paired_differences.tsv"]} == {("with_sv", "snv_indel")}
    partial_scores["with_sv"] = partial_scores["ldpred2_auto"]
    with pytest.raises(ValueError, match="with_sv genetic score is missing"):
        partial_r2_tables([dataclasses.replace(traits[0], scores=partial_scores)], families, folds, list(ancestry), 7, 20, 1 << 26)


def test_a_group_with_too_few_cases_on_its_read_folds_shows_no_count_beside_the_accuracy_table(tmp_path: Path) -> None:
    # (group, fold): people and cases. The mid and sas people of fold 2 have one case, so no metric reads that fold for them.
    sizes = {("eur", 0): (400, 100), ("eur", 1): (300, 100), ("eur", 2): (300, 100), ("mid", 0): (60, 10), ("mid", 1): (60, 10), ("mid", 2): (8, 1),
             ("sas", 0): (100, 30), ("sas", 1): (100, 30), ("sas", 2): (15, 1)}
    ancestry = np.concatenate([[group] * people for (group, _fold), (people, _cases) in sizes.items()])
    folds = np.concatenate([[fold] * people for (_group, fold), (people, _cases) in sizes.items()]).astype(np.int64)
    targets = np.concatenate([np.arange(people) < cases for people, cases in sizes.values()]).astype(np.float64)
    # accuracy.tsv's counts of the mid group: 120 people, 20 of them cases, beside its 128 people.
    mid = HeldOutCell(tuple(np.flatnonzero((ancestry == "mid") & (folds == fold)) for fold in range(3)))
    assert evaluated_counts(scored_folds(mid, targets, True), targets, True) == (120, 20) and mid.count == 128
    generator = np.random.default_rng(23)
    covariates = np.column_stack([np.ones(targets.shape[0]), generator.normal(size=targets.shape[0])])
    scores = {arm: targets + generator.normal(size=targets.shape[0]) for arm in ARMS}
    trait = HeldOutTrait("t2d", True, targets, covariates, scores, (0, 1, 2))
    tables, _incomplete = partial_r2_tables([trait], np.arange(targets.shape[0]), folds, ancestry.tolist(), 7, 20, 1 << 26)
    assert not output_tables.write_tables(tmp_path, tables)["not_exportable"]
    for table in (output_tables.PARTIAL_R2, output_tables.PAIRED_DIFFERENCES):
        rows = {row["level"]: row for row in (dict(zip(table.columns, line)) for line in tables[table.name])}
        assert {level: (row["n"], row["cases"]) for level, row in rows.items()} == {
            "all": ("1343", "382"), "eur": ("1000", "300"), "mid": ("suppressed", "suppressed"), "sas": ("200", "60"),
        }


def _small_cell_tables(with_sv_noise: float, seed: int, resamples: int) -> tuple[dict[str, dict[str, object]], np.ndarray, np.ndarray]:
    """partial_r2_tables on one fold of 43 people in 40 families (three pairs) with 21 covariates, the report's smallest
    shown ancestry group, whose with_sv score is the target plus ``with_sv_noise`` noise: the all cell's partial r^2 rows
    and paired difference row by method (the pair's under "pair"), each score's resampled partial r^2 as the tables draw
    it (each family a cluster of the one fold, in one chunk), and which resamples have one."""
    generator = np.random.default_rng(4)
    rows = 43
    age, female = generator.uniform(25.0, 80.0, rows), generator.integers(0, 2, rows).astype(np.float64)
    pcs = generator.normal(0.02, 0.003, (rows, 16)) * generator.uniform(0.2, 2.0, 16)
    covariates = np.column_stack([np.ones(rows), age, age**2, age * female, female, pcs])
    target = 130.0 + 0.3 * age + 20.0 * generator.normal(size=rows)
    scores = {"snv_indel": target / 20.0 + 2.0 * generator.normal(size=rows), "with_sv": target / 20.0 + with_sv_noise * generator.normal(size=rows)}
    families = np.r_[np.arange(6) // 2, 3 + np.arange(rows - 6)].astype(np.int64)
    trait = HeldOutTrait("ldl", False, target, covariates, scores, (0,))
    tables, _incomplete = partial_r2_tables([trait], families, np.zeros(rows, dtype=np.int64), ["mena"] * rows, seed, resamples, 1 << 26)
    rows_of = {line[1]: dict(zip(output_tables.PARTIAL_R2.columns, line)) for line in tables["partial_r2.tsv"] if line[2] == "all"}
    rows_of["pair"] = next(dict(zip(output_tables.PAIRED_DIFFERENCES.columns, line)) for line in tables["paired_differences.tsv"] if line[3] == "all")
    weights = held_out_comparison.cluster_bootstrap_counts(np.zeros(families.max() + 1, dtype=np.int64), resamples, np.random.default_rng(seed))[:, families]
    values = held_out_comparison.weighted_partial_r2(weights, covariates, target, np.vstack([scores["snv_indel"], scores["with_sv"]]))
    defined = np.array([drawn.sum() - np.linalg.matrix_rank(covariates[drawn]) >= 2 for drawn in weights > 0.0])
    return rows_of, values, defined


def test_a_partial_r2_row_counts_the_resamples_its_interval_is_read_from() -> None:
    # About 1 in 60 resamples of 43 people draws too few of them for 21 covariates and has no partial r^2: each row
    # says how many it read, and its error and interval are theirs.
    rows_of, values, defined = _small_cell_tables(1.0, 11, 2000)
    used = int(defined.sum())
    assert 0 < 2000 - used < 100 and np.all(np.isfinite(values[defined])) and np.all(np.isnan(values[~defined]))
    for index, method in enumerate(("snv_indel", "with_sv")):
        row = rows_of[method]
        assert row["resamples"] == used
        assert float(row["standard_error"]) == pytest.approx(np.std(values[defined, index], ddof=1), rel=1e-5) and float(row["standard_error"]) <= 0.5
        assert float(row["ci_low"]) == pytest.approx(np.quantile(values[defined, index], 0.025), rel=1e-5)
        assert 0.0 <= float(row["ci_low"]) < float(row["ci_high"]) <= 1.0
    pair = rows_of["pair"]
    assert pair["resamples"] == used
    assert float(pair["standard_error"]) == pytest.approx(np.std(values[defined, 1] - values[defined, 0], ddof=1), rel=1e-5)


def test_the_bootstrap_p_of_a_difference_every_resample_finds_positive_is_two_over_its_resamples_plus_one() -> None:
    # with_sv is the target up to noise a millionth of its size and snv_indel mostly noise, so every resample with a
    # partial r^2 finds the gain positive, even one whose two residual dimensions put snv_indel's near 1: the two-sided
    # tail p is at its floor, the estimate itself counted on each side.
    rows_of, values, defined = _small_cell_tables(1e-6, 12, 2000)
    assert np.all(values[defined, 1] > values[defined, 0])
    pair = rows_of["pair"]
    assert pair["resamples"] == int(defined.sum()) < 2000
    assert float(pair["p_bootstrap"]) == pytest.approx(2.0 / (pair["resamples"] + 1), rel=1e-5) and float(pair["ci_low"]) > 0.0


def test_method_pairs_and_the_stacks_scored_from_weights_fitted_on_other_families() -> None:
    assert method_pairs(["snv_indel", "with_sv", "ldpred2_auto", "ldpred2_auto+with_sv", "prs_cs+structural"]) == [
        ("with_sv", "snv_indel"), ("with_sv", "ldpred2_auto"), ("snv_indel", "ldpred2_auto"), ("ldpred2_auto+with_sv", "ldpred2_auto"),
    ]
    generator = np.random.default_rng(21)
    rows = 600
    families, folds = np.arange(rows) // 2, (np.arange(rows) // 2) % 3
    covariates = np.column_stack([np.ones(rows), generator.normal(size=rows)])
    structural = generator.normal(size=rows)
    targets = np.where(folds == 1, generator.normal(size=rows) + structural, np.nan)
    scores = {"snv_indel": generator.normal(size=rows), "with_sv": structural + generator.normal(size=rows), "ldpred2_auto": generator.normal(size=rows)}
    stacks = stacked_scores(targets, covariates, scores, structural, families, folds, (1,), 7)
    assert sorted(stacks) == ["ldpred2_auto+structural", "ldpred2_auto+with_sv"]
    held = folds == 1
    for name, part in (("ldpred2_auto+with_sv", scores["with_sv"]), ("ldpred2_auto+structural", structural)):
        assert np.all(np.isnan(stacks[name][~held])) and np.all(np.isfinite(stacks[name][held]))
        # Exactly the fold's cross-fitted stack (the fold's own seed), on its held-out rows alone.
        expected = held_out_comparison.cross_fitted_stack(
            targets[held], covariates[held], np.vstack([scores["ldpred2_auto"][held], part[held]]), families[held],
            STACKING_SPLITS, np.random.default_rng([7, 1]),
        )
        np.testing.assert_allclose(stacks[name][held], expected, rtol=1e-12)


def _baseline_cohort(rows: int = 60) -> Cohort:
    """Two traits (the second observed on the first 40 rows) cross-fitted over two folds: each trait's fold models, then
    its all-rows model."""
    folds = np.arange(rows, dtype=np.int64) % 2
    targets = np.column_stack([np.arange(rows, dtype=np.float64), np.where(np.arange(rows) < 40, 1.0, np.nan)])
    model_traits, model_folds = np.repeat(np.arange(2), 3), np.tile(np.arange(3), 2)
    observed = np.isfinite(targets)[:, model_traits]
    return Cohort(
        research_ids=tuple(str(1000 + row) for row in range(rows)), store_columns=np.arange(rows, dtype=np.int64), covariates=np.ones((rows, 1)),
        covariate_names=("intercept",), covariate_columns=np.ones((2, 1), dtype=bool), targets=targets, folds=folds,
        families=np.arange(rows, dtype=np.int64), training=observed & (folds[:, None] != model_folds[None, :]),
        held_out=observed & (folds[:, None] == model_folds[None, :]), model_traits=model_traits, model_folds=model_folds,
        model_names=tuple(f"{trait}/{fold}" for trait in ("t0", "t1") for fold in ("fold0", "fold1", "all")), trait_names=("t0", "t1"),
        trait_types=(TraitType.QUANTITATIVE,) * 2, ancestry=("eur",) * rows, half=("A",) * rows, calibration=np.zeros_like(observed),
    )


def test_a_baseline_s_held_out_scores_are_read_only_on_the_report_s_people_and_split(tmp_path: Path) -> None:
    cohort = _baseline_cohort()
    run = SimpleNamespace(config=SimpleNamespace(baselines=lambda: tmp_path / BASELINE_DIRECTORY, fold_count=2))
    assert baseline_scores(run, cohort) == ({}, {})
    (tmp_path / BASELINE_DIRECTORY).mkdir()
    path = tmp_path / BASELINE_DIRECTORY / "ldpred2_auto.npz"
    scores = np.linspace(-1.0, 1.0, 60)
    write_baseline_scores(path, cohort, {"t0": scores, "t1": np.full(60, np.nan)})
    found, refused = baseline_scores(run, cohort)
    assert list(found) == ["ldpred2_auto"] and refused == {}
    np.testing.assert_array_equal(found["ldpred2_auto"][:, 0], scores)
    assert np.all(np.isnan(found["ldpred2_auto"][:, 1]))
    # Whole models: a method that fitted t1's fold 0 model alone scores that fold's held-out people alone.
    fold_zero = np.where((np.arange(60) < 40) & (cohort.folds == 0), 0.5, np.nan)
    write_baseline_scores(path, cohort, {"t1": fold_zero})
    found, refused = baseline_scores(run, cohort)
    np.testing.assert_array_equal(found["ldpred2_auto"][:, 1], fold_zero)
    # Scores that are not whole models' held-out rows are not written.
    with pytest.raises(ValueError, match="whole models"):
        write_baseline_scores(path, cohort, {"t1": np.where(np.arange(60) < 41, 0.5, np.nan)})
    # A cohort whose models trained on other rows or other people, or whose held-out people sit in other folds, leaves
    # the baseline out and says why.
    write_baseline_scores(path, cohort, {"t0": scores})
    training = cohort.training.copy()
    training[0, 1] = False
    found, refused = baseline_scores(run, dataclasses.replace(cohort, training=training))
    assert found == {} and "not this report's fold models trained on their rows" in refused["ldpred2_auto"]
    found, refused = baseline_scores(run, dataclasses.replace(cohort, research_ids=tuple(str(2000 + row) for row in range(60))))
    assert found == {} and "not this report's fold models trained on their rows" in refused["ldpred2_auto"]
    folds = cohort.folds.copy()
    folds[0] = 1
    found, refused = baseline_scores(run, dataclasses.replace(cohort, folds=folds))
    assert found == {} and "not on those models' held-out people in their folds" in refused["ldpred2_auto"]


def test_the_genetic_variance_shows_no_count_beside_a_fold_of_1_to_20_rows() -> None:
    shares = {"total_variance": 2.0, "structural_share": 0.25}
    # 80 people in four folds, which accuracy.tsv reads, and 20 in a fifth, which it leaves out where it has no case.
    small = np.r_[np.repeat(np.arange(4), 20), np.full(20, 4)]
    assert genetic_variance_lines("t2d", small, shares) == [("t2d", "suppressed", name, "") for name in shares]
    assert genetic_variance_lines("t2d", np.zeros(20, dtype=np.int64), shares)[0] == ("t2d", "1-20 (suppressed)", "total_variance", "")
    for folds in (np.repeat(np.arange(5), 21), np.repeat([0, 2], 30)):
        assert genetic_variance_lines("t2d", folds, shares) == [
            ("t2d", str(folds.shape[0]), "total_variance", "2"), ("t2d", str(folds.shape[0]), "structural_share", "0.25"),
        ]
