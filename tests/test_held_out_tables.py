"""The report's tables over several methods and traits: accuracy, comparisons, the traits combined, and the baselines."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from all_of_us import held_out_comparison, output_tables, report
from all_of_us.config import ARMS, BASELINE_DIRECTORY
from all_of_us.effects import genetic_variance_lines
from all_of_us.held_out import STACKING_SPLITS, Tested, across_traits, baseline_scores, method_pairs, stacked_scores, write_baseline_scores
from all_of_us.held_out_comparison import Measured, summand, weighted_sum
from all_of_us.people import Cohort
from sv_pgs.config import TraitType
from tests.oracles import partial_r2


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


def _report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, evaluated: dict[str, tuple[int, ...]], target: np.ndarray, covariates: np.ndarray, scores: dict[str, np.ndarray],
    structural: np.ndarray, families: np.ndarray, folds: np.ndarray, ancestry: np.ndarray, binary: bool = False,
) -> tuple[dict, dict[str, list[dict[str, str]]]]:
    """The report's summary and tables for traits that all have ``target`` and ``scores``, each held out in the folds ``evaluated`` names."""
    rows = target.shape[0]
    held = np.column_stack([np.isin(folds, read) for read in evaluated.values()])
    names = tuple(evaluated)

    def of_each(score: np.ndarray) -> np.ndarray:
        return np.where(held, score[:, None], np.nan)

    cohort = SimpleNamespace(
        trait_names=names, trait_types=(TraitType.BINARY if binary else TraitType.QUANTITATIVE,) * len(names), targets=np.repeat(target[:, None], len(names), axis=1),
        held_out=held, trait_models=lambda trait: np.array([trait]), covariates=covariates, covariate_columns=np.ones((len(names), covariates.shape[1]), dtype=bool),
        folds=folds, families=families, ancestry=list(ancestry), half=["imputed"] * rows, evaluated_folds=lambda trait, fold_count: evaluated[names[trait]],
    )
    arms = np.stack([of_each(scores[arm]) for arm in ARMS])
    made = SimpleNamespace(held_out_genetic=arms, held_out_linear_predictor=arms, held_out_calibrated_logits=arms, held_out_structural=of_each(structural))
    monkeypatch.setattr(report, "read_cohort", lambda run: cohort)
    monkeypatch.setattr(report, "read_scores", lambda run: made)
    monkeypatch.setattr(report, "baseline_scores", lambda run, cohort: ({name: of_each(score) for name, score in scores.items() if name not in ARMS}, {}))
    config = SimpleNamespace(fold_count=int(folds.max()) + 1, calibration_fraction=0.0, panel=None, seed=7)
    run = SimpleNamespace(summary=lambda step: {"quarantined": {}, "uncertified": {}}, config=config)
    summary = report.report_step(run, tmp_path)
    assert summary["not_exportable"] == {}
    return summary, {name: output_tables.read_table(tmp_path / name) for name in summary["files"]}


def _drawn(correlation: float, error: np.ndarray) -> Measured:
    """The square of a ``correlation`` read with the families' shares of its ``error``."""
    root = correlation + error.sum()
    return Measured(root**2, np.arange(error.shape[0]), 2.0 * root * error, ((1.0, error),))


@pytest.mark.parametrize("factor", [1.0, 1.04])
def test_the_traits_together_show_a_gain_that_the_predictable_ones_have(factor: float) -> None:
    """Eight measured traits and eight rare diseases gain 4 % of their r^2 or nothing, and eight more can't be predicted at all: those have the smallest
    errors, and a mean by the errors found would hear only them. On the scale of the liability a disease's r^2 is 36 times as large and its error too,
    so an unweighted sum has mostly the diseases' errors. The weighted one finds the gain nearly always, at its size, and seldom one that isn't there."""
    generator, families, error = np.random.default_rng(21), 400, 0.007
    strengths = error * np.array([5.0, 8.0, 12.0, 16.0, 20.0, 25.0, 30.0, 40.0, *[0.0] * 4, *[5.3, 3.4] * 4, *[0.0] * 4])
    scales = [1.0] * 12 + [36.0] * 12
    found, held, above = [], [], []
    for _ in range(300):
        tested = []
        for trait, (strength, scale) in enumerate(zip(strengths, scales, strict=True)):
            shared, own = error / np.sqrt(families) * generator.standard_normal((2, families))
            baseline, candidate = _drawn(strength, shared), _drawn(np.sqrt(factor) * strength, 0.95 * shared + np.sqrt(1.0 - 0.95**2) * own)
            taken = (weighted_sum((summand(one, None),), (scale,)) for one in (candidate, baseline))
            tested.append(Tested(("with_sv", "snv_indel"), ("all", "all"), str(trait), True, 1.0 / scale, *taken))
        rows = [dict(zip(output_tables.ACROSS_TRAITS.columns, row)) for row in across_traits(tested)["across_traits.tsv"]]
        assert sum(float(row["share_of_sum"]) for row in rows[1:]) == pytest.approx(1.0, abs=1e-4)
        low, high = float(rows[0]["relative_ci_low"]), float(rows[0]["relative_ci_high"])
        found.append(float(rows[0]["relative_gain"]))
        held.append(low <= factor - 1.0 <= high)
        above.append(low > 0.0)
    assert np.mean(found) == pytest.approx(factor - 1.0, abs=0.003) and np.mean(held) > 0.9
    assert np.mean(above) > 0.9 if factor > 1.0 else np.mean(above) < 0.06


def test_a_trait_whose_fit_did_not_converge_has_a_row_and_no_part_in_the_main_number() -> None:
    """Its SV arm lost half of its r^2 because it stopped early. The first row is the same as without the trait and says that it counts 2 of 3."""
    generator, families = np.random.default_rng(22), 400

    def table(*converged: bool) -> list[dict[str, str]]:
        tested = [Tested(("with_sv", "snv_indel"), ("all", "all"), name, done, 1.0, *arms) for (name, arms), done in zip(traits.items(), converged)]
        return [dict(zip(output_tables.ACROSS_TRAITS.columns, row)) for row in across_traits(tested)["across_traits.tsv"]]

    errors = 0.007 / np.sqrt(families) * generator.standard_normal((3, families))
    traits = {
        name: [summand(_drawn(strength, error), None) for strength in (np.sqrt(factor) * 0.2, 0.2)]
        for name, factor, error in zip(("first", "second", "stopped"), (1.04, 1.04, 0.5), errors, strict=True)
    }
    without, beside, everything = table(True, True), table(True, True, False), table(True, True, True)
    assert without[0]["counted"] == "2 of 2 traits" and beside[0]["counted"] == "2 of 3 traits"
    assert {**beside[0], "counted": ""} == {**without[0], "counted": ""} and beside[1:3] == without[1:]
    assert float(everything[0]["relative_gain"]) < 0.0 < float(beside[0]["relative_gain"])
    assert (beside[3]["trait"], beside[3]["counted"], beside[3]["share_of_sum"]) == ("stopped", "no", "") and float(beside[3]["relative_gain"]) < -0.4
    none = table(False, False)
    assert none[0]["counted"] == "0 of 2 traits" and none[0]["relative_gain"] == "" and [row["trait"] for row in none[1:]] == ["first", "second"]


def test_the_report_reads_every_method_and_trait_on_the_same_families(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    generator = np.random.default_rng(15)
    rows = 3000
    families, folds, ancestry, data = _held_out_traits(generator, rows)
    target, covariates, scores = data["target"], data["covariates"], data["scores"]

    def reported(traits: dict[str, tuple[int, ...]], scores: dict[str, np.ndarray], groups: np.ndarray) -> tuple[dict, dict]:
        return _report(tmp_path, monkeypatch, traits, target, covariates, scores, data["structural"], families, folds, groups)

    # "ldl_again" is ldl on the same people: a mean over traits that knows their families counts it once.
    summary, tables = reported({"ldl": (0,), "ldl_again": (0,), "crossfit": (0, 1)}, scores, ancestry)
    assert summary["baselines_incomplete"] == []
    accuracy = {tuple(row[key] for key in ("trait", "method", "cell", "level", "metric")): row for row in tables["accuracy.tsv"]}
    compared = {tuple(row[key] for key in ("trait", "candidate", "baseline", "cell", "level")): row for row in tables["comparison.tsv"]}

    def shown(*key: str) -> dict[str, str]:
        return accuracy[(*key, "pgs_partial_r2")]

    held = np.flatnonzero(folds == 0)
    for method, score in scores.items():
        row = shown("ldl", method, "all", "all")
        point = partial_r2(target[held], score[held], covariates[held])
        assert row["n"] == str(held.shape[0]) and float(row["value"]) == pytest.approx(point, rel=1e-5)
        # A squared correlation's error is about 2 r (1 - r^2) / sqrt(n).
        assert float(row["standard_error"]) == pytest.approx(2.0 * np.sqrt(point) * (1.0 - point) / np.sqrt(held.shape[0]), rel=0.15)
        assert float(row["ci_low"]) < point < float(row["ci_high"]) and row["inference"] == "conditional_on_fitted_models"
    gain = compared["ldl", "with_sv", "snv_indel", "all", "all"]
    assert float(gain["estimate"]) > 0.0 and float(gain["ci_low"]) > 0.0 and float(gain["p_value"]) < 0.01
    # Over the baseline's: the gain's own interval, wider for the baseline's error.
    relative = [float(gain[column]) for column in ("relative_ci_low", "relative_estimate", "relative_ci_high")]
    own = float(shown("ldl", "snv_indel", "all", "all")["value"])
    assert relative == sorted(relative) and relative[1] == pytest.approx(float(gain["estimate"]) / own, rel=1e-4)
    assert float(gain["estimate"]) == pytest.approx(float(shown("ldl", "with_sv", "all", "all")["value"]) - own, rel=1e-4, abs=1e-6)
    stacks = ("ldpred2_auto+with_sv", "ldpred2_auto+structural")
    assert {(candidate, baseline) for _trait, candidate, baseline, _cell, _level in compared} == {
        ("with_sv", "snv_indel"), ("with_sv", "ldpred2_auto"), ("snv_indel", "ldpred2_auto"), *((stack, "ldpred2_auto") for stack in stacks),
    }
    # A baseline has a genetic score and no whole model.
    assert {key[-1] for key in accuracy if key[1] == "ldpred2_auto"} == {"pgs_partial_r2"} and ("ldl", "with_sv", "all", "all", "r2") in accuracy
    # LDpred2-auto gains from SV-PGS stacked onto it on the same people, and from the structural part alone.
    for stack in stacks:
        stacked = compared["ldl", stack, "ldpred2_auto", "all", "all"]
        assert float(stacked["estimate"]) > 0.0 and float(stacked["ci_low"]) > 0.0 and float(stacked["p_value"]) < 0.01
    # The 15 amr people of the test fold are hidden, and with them the next smallest ancestry group.
    assert shown("ldl", "with_sv", "ancestry", "amr")["n"] == "1-20 (suppressed)" and shown("ldl", "with_sv", "ancestry", "amr")["value"] == ""
    assert shown("ldl", "with_sv", "ancestry", "afr")["n"] == "suppressed" and shown("ldl", "with_sv", "ancestry", "eur")["value"]
    # Across folds: each fold's own partial r^2 weighted by its rows, and no z or p.
    cross = shown("crossfit", "with_sv", "all", "all")
    fold_values = [(np.sum(folds == fold), partial_r2(target[folds == fold], scores["with_sv"][folds == fold], covariates[folds == fold])) for fold in (0, 1)]
    assert float(cross["value"]) == pytest.approx(sum(count * value for count, value in fold_values) / rows, rel=1e-5)
    assert cross["inference"] == "descriptive_cross_fit" and compared["crossfit", "with_sv", "snv_indel", "all", "all"]["p_value"] == ""
    # Together the two copies gain what one does, with one copy's error, not 1/sqrt(2) of it: the families they share are known. Each has half the weight.
    across = {tuple(row[key] for key in ("candidate", "baseline", "cell", "level", "trait")): row for row in tables["across_traits.tsv"]}
    together, one = (across["with_sv", "snv_indel", "all", "all", trait] for trait in ("all traits", "ldl"))
    assert together["led_by"].startswith("ldl (50%), ldl_again (50%) of 2 traits") and [together["share_of_sum"], one["share_of_sum"]] == ["1", "0.5"]
    assert all(together[column] == one[column] for column in together if column not in ("trait", "share_of_sum", "counted", "led_by"))
    # Both r^2 are less their excess, about (1 - r^2)^2 / n here, which leaves the gain nearly as it was.
    assert float(one["estimate"]) == pytest.approx(float(gain["estimate"]), rel=1e-2) and float(one["relative_gain"]) == pytest.approx(relative[1], rel=1e-2)
    assert own - float(one["baseline_r2"]) == pytest.approx((1.0 - own) ** 2 / held.shape[0], rel=0.2)
    assert float(one["standard_error"]) == pytest.approx(float(gain["standard_error"]), rel=1e-4)
    assert ("with_sv", "snv_indel", "ancestry", "eur", "ldl") in across and ("with_sv", "snv_indel", "ancestry", "afr", "ldl") not in across
    # Its covariance is exported: the copies' covariance is each one's variance.
    covariance = {tuple(row.values())[:6]: float(row["covariance"]) for row in tables["trait_covariance.tsv"]}
    assert covariance["with_sv", "snv_indel", "all", "all", "ldl", "ldl_again"] == pytest.approx(float(gain["standard_error"]) ** 2, rel=1e-4)
    # One ancestry group shown: no test of a difference between groups.
    assert tables["heterogeneity.tsv"] == []
    # Without the amr people, the afr and eur groups are both shown, and their SV gains are tested for a difference,
    # for the trait and for the traits combined.
    _summary, tables = reported({"ldl": (0,), "ldl_again": (0,)}, scores, np.where(ancestry == "amr", "eur", ancestry))
    heterogeneity = {tuple(row[key] for key in ("trait", "candidate", "baseline", "cell")): row for row in tables["heterogeneity.tsv"]}
    row = heterogeneity["ldl", "with_sv", "snv_indel", "ancestry"]
    assert row["levels"] == "afr;eur" and row["degrees"] == "1" and 0.0 <= float(row["p_value"]) <= 1.0
    assert ("all traits", "with_sv", "snv_indel", "ancestry") in heterogeneity
    # A baseline without a score for a held-out person is left out of that trait with its stacks, never compared on fewer people; an
    # arm without one is an error.
    short = {**scores, "ldpred2_auto": np.where(np.arange(rows) == held[0], np.nan, scores["ldpred2_auto"])}
    summary, tables = reported({"ldl": (0,)}, short, ancestry)
    assert summary["baselines_incomplete"] == ["ldl: ldpred2_auto"] and {row["method"] for row in tables["accuracy.tsv"]} == set(ARMS)
    assert {(row["candidate"], row["baseline"]) for row in tables["comparison.tsv"]} == {("with_sv", "snv_indel")}
    with pytest.raises(ValueError, match="genetic score is missing"):
        reported({"ldl": (0,)}, {**scores, "with_sv": short["ldpred2_auto"]}, ancestry)


def test_a_group_with_too_few_cases_on_its_read_folds_shows_no_value(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # (group, fold): people and cases. The mid and sas people of fold 2 have one case, so no metric reads that fold for them.
    sizes = {("eur", 0): (400, 100), ("eur", 1): (300, 100), ("eur", 2): (300, 100), ("mid", 0): (60, 10), ("mid", 1): (60, 10), ("mid", 2): (8, 1),
             ("sas", 0): (100, 30), ("sas", 1): (100, 30), ("sas", 2): (15, 1)}
    ancestry = np.concatenate([[group] * people for (group, _fold), (people, _cases) in sizes.items()])
    folds = np.concatenate([[fold] * people for (_group, fold), (people, _cases) in sizes.items()]).astype(np.int64)
    targets = np.concatenate([np.arange(people) < cases for people, cases in sizes.values()]).astype(np.float64)
    rows = targets.shape[0]
    generator = np.random.default_rng(23)
    covariates = np.column_stack([np.ones(rows), generator.normal(size=rows)])
    scores = {name: targets + generator.normal(size=rows) for name in (*ARMS, "ldpred2_auto")}
    _summary, tables = _report(tmp_path, monkeypatch, {"t2d": (0, 1, 2)}, targets, covariates, scores, scores["with_sv"], np.arange(rows), folds, ancestry, binary=True)
    for name, value in (("accuracy.tsv", "value"), ("comparison.tsv", "estimate")):
        cells = {(row["level"], row["n"], row["cases"], bool(row[value])) for row in tables[name] if row["cell"] in ("all", "ancestry")}
        assert cells == {("all", "1343", "382", True), ("eur", "1000", "300", True), ("mid", "120", "suppressed", False), ("sas", "200", "60", True)}
    # Every method has a disease's two metrics of a genetic score, on the same people.
    assert {(row["candidate"], row["metric"]) for row in tables["comparison.tsv"] if row["baseline"] == "ldpred2_auto"} == {
        (method, metric) for method in (*ARMS, "ldpred2_auto+with_sv", "ldpred2_auto+structural") for metric in ("delta_pgs_auc", "delta_pgs_partial_r2")
    }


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
