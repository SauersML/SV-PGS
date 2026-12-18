"""The effects step's tables: by class and length, by type and by locus."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from all_of_us import output_tables
from all_of_us.config import ARMS, WorkspaceConfig
from all_of_us.effects import (
    VariantEffects, class_rows, fewest_carriers, genetic_variance_decomposition, length_bins, locus_variance, read_locus_panel, record_paths, type_rows,
)
from all_of_us.output_tables import check_exportable
from all_of_us.small_counts import is_small
from all_of_us.pipeline import run_pipeline
from sv_pgs.dosage_store import chromosome_number
from sv_pgs.effects_by_type import ALL, ALL_SMALL, ALL_STRUCTURAL, variant_types
from tests.workspace import BUDGET, _Recorder, _bindings, _two_counts_and_three_copy_numbers, before_the_fit, fitting  # noqa: F401 (fixtures)


def test_the_genetic_variance_decomposition_is_beta_sigma_beta_under_ld() -> None:
    """On synthetic genotypes where each structural column tags a small one, the decomposition of the scores' variance
    is beta' Sigma beta split by part, and the per-record sum of squared effects (no LD) is not the variance."""
    rng = np.random.default_rng(11)
    small = rng.binomial(2, 0.3, (4000, 6)).astype(np.float64)
    structural = np.clip(small[:, :2] + rng.binomial(1, 0.1, (4000, 2)), 0.0, 2.0)
    genotypes = np.column_stack([structural, small])
    standardized = (genotypes - genotypes.mean(axis=0)) / genotypes.std(axis=0)
    covariance = np.cov(standardized, rowvar=False, bias=True)
    whole = np.array([0.4, -0.3, 0.5, 0.2, -0.1, 0.3, 0.2, -0.4])
    in_part = np.arange(whole.shape[0]) < 2
    part, rest = np.where(in_part, whole, 0.0), np.where(in_part, 0.0, whole)
    result = genetic_variance_decomposition(standardized @ whole, standardized @ part)
    assert result["total_variance"] == pytest.approx(whole @ covariance @ whole)
    assert result["structural_variance"] == pytest.approx(part @ covariance @ part)
    assert result["small_variance"] == pytest.approx(rest @ covariance @ rest)
    assert result["covariance_term"] == pytest.approx(2.0 * part @ covariance @ rest)
    assert result["structural_share"] == pytest.approx(part @ covariance @ whole / (whole @ covariance @ whole))
    assert result["total_variance"] == pytest.approx(result["structural_variance"] + result["small_variance"] + result["covariance_term"])
    # The structural columns' LD with the small ones moves the share away from their sum of squared effects.
    assert abs(result["covariance_term"]) > 0.1 * result["total_variance"]
    assert result["structural_share"] != pytest.approx(np.sum(part**2) / np.sum(whole**2), rel=0.05)
    assert np.isnan(genetic_variance_decomposition(np.ones(30), np.ones(30))["structural_share"])


def test_a_locus_panel_s_windows_are_in_the_effects_step_s_tables(fitting) -> None:
    synthetic, client = fitting
    raw = {**synthetic.raw, "cross_fit": False, "panel": None}
    with pytest.raises(ValueError, match="locus_panel must be a path"):
        WorkspaceConfig.from_mapping({**raw, "locus_panel": ""})
    panel = synthetic.raw["run_directory"] + "_panel.json"
    names = [*synthetic.raw["diseases"], *synthetic.raw["traits"]]
    chromosome = chromosome_number(synthetic.raw["chromosomes"][0])
    Path(panel).write_text(json.dumps({"loci": [{"name": "whole", "kind": "control", "chromosome": chromosome, "start": 0, "end": 10**9, "traits": names}]}))
    config = WorkspaceConfig.from_mapping({**raw, "locus_panel": panel})
    summaries = run_pipeline(config, _bindings(_Recorder(), client), BUDGET)
    run = config.run_directory
    locus = pd.read_csv(run / "effects" / "locus_variance.tsv", sep="\t", dtype=str, keep_default_na=False)
    whole = locus[locus["variant_type"] == "all"]
    assert set(zip(whole["trait"], whole["arm"])) == {(name, arm) for name in names for arm in ARMS} - {
        (name, arm) for name in summaries["score"]["quarantined"] for arm in ARMS
    }
    check_exportable(run / "effects" / "locus_variance.tsv")


def test_locus_variance_sums_a_window_s_records_by_class_and_leaves_out_those_with_few_carriers(tmp_path: Path) -> None:
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps({"loci": [
        {"name": "apoe", "kind": "sv_candidate", "chromosome": 19, "start": 100, "end": 200, "traits": ["ldl_cholesterol"]},
        {"name": "other", "kind": "snv_control", "chromosome": 1, "start": 0, "end": 10, "traits": ["asthma"]},
    ]}))
    loci = read_locus_panel(panel)
    chromosomes, positions = np.array([19, 19, 19, 19, 19, 1]), np.array([100, 150, 160, 200, 201, 5])
    classes = np.array(["snv", "snv", "deletion", "deletion", "snv", "snv"], dtype=object)
    second = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    carriers = np.array([500.0, 10.0, 300.0, 20.5, 500.0, 500.0])

    def rows() -> dict[str, dict]:
        lines = locus_variance("ldl_cholesterol", "with_sv", loci, chromosomes, positions, classes, second, carriers)
        return {line[7]: dict(zip(output_tables.LOCUS_VARIANCE.columns, line)) for line in lines}

    found = rows()
    assert list(found) == ["deletion", "snv", "all"] and {row["locus"] for row in found.values()} == {"apoe"}
    # The SNV with 10 expected carriers and the deletion with 20.5 are counted as left out, and in no value.
    assert (found["snv"]["variants"], found["snv"]["rare_left_out"], found["snv"]["genetic_variance"]) == (1, 1, "1")
    assert (found["deletion"]["variants"], found["deletion"]["rare_left_out"], found["deletion"]["genetic_variance"]) == (1, 1, "3")
    assert found["all"]["genetic_variance"] == "4" and float(found["all"]["genome_share"]) == pytest.approx(4.0 / 21.0, rel=1e-5)
    assert float(found["deletion"]["window_share"]) == pytest.approx(0.75, rel=1e-5)
    with (tmp_path / "locus_variance.tsv").open("w", newline="") as handle:
        csv.writer(handle, delimiter="\t").writerows([output_tables.LOCUS_VARIANCE.columns, *(tuple(row.values()) for row in found.values())])
    check_exportable(tmp_path / "locus_variance.tsv")
    # A class of rare records alone shows no value.
    carriers[2] = 5.0
    assert rows()["deletion"]["genetic_variance"] == rows()["deletion"]["window_share"] == "" and rows()["deletion"]["rare_left_out"] == 2
    panel.write_text(json.dumps({"loci": [{"name": "bad", "kind": "control", "chromosome": 1, "start": 10, "end": 5, "traits": []}]}))
    with pytest.raises(ValueError, match="start <= end"):
        read_locus_panel(panel)


def test_the_fewest_carriers_of_a_copy_number_are_the_samples_off_its_modal_copy_number() -> None:
    samples = 1000
    # ALT counts: 30 heterozygotes, and an allele everyone but 10 heterozygotes is homozygous for.
    common, near_fixed = np.repeat([1, 0], [30, 970]), np.repeat([1, 2], [10, 990])
    # Copy numbers with mode 2: a duplication 4 people carry, a homozygous deletion 50 carry, and one person at 254 copies.
    duplication, deletion, outlier = np.repeat([3, 2], [4, 996]), np.repeat([0, 2], [50, 950]), np.repeat([254, 2], [1, 999])
    units = np.array([127, 127, 84, 127, 1])
    codes, table = _two_counts_and_three_copy_numbers([common, near_fixed, duplication, deletion, outlier], units)
    fewest = samples * fewest_carriers(table, np.arange(5), samples)
    # Half the allele copies' carriers are the fewest for an ALT count; the duplication's 4 carriers stand 84 codes off
    # a mode of 168, the furthest its codes reach; the deletion's and the outlier's stand as far as theirs do.
    np.testing.assert_allclose(fewest, [15.0, 5.0, 4 * (84 / 168) ** 2, 50.0, 1.0], rtol=1e-12)
    carriers = np.array([30, 10, 4, 50, 1])
    assert np.all(fewest <= carriers * (1.0 + 1e-12))
    # Read as an allele frequency, the duplication's mean code is a common variant's.
    assert codes[2].mean() / 254 > 0.6
    # The records asked for, in their order.
    np.testing.assert_array_equal(fewest_carriers(table, np.array([3, 0]), samples), fewest[[3, 0]] / samples)


def _arms(names: list[str], lengths: np.ndarray, direct: np.ndarray | None = None) -> dict[str, list[tuple]]:
    """Both tables of both arms over records of the classes ``names`` and ``lengths``, every effect alike: the arm without structural
    records has only those that are neither 50 bp or longer nor ``direct``."""
    classes, structural = np.array(names, dtype=object), (lengths >= 50.0) if direct is None else (lengths >= 50.0) | direct
    paths, place = record_paths(structural, variant_types(classes, lengths), classes, length_bins(lengths))
    tables: dict[str, list[tuple]] = {"effects_by_class.tsv": [], "effects_by_type.tsv": []}
    for arm, here in (("no_sv", np.flatnonzero(~structural)), ("with_sv", np.arange(classes.size))):
        same = np.full(here.size, 0.01)
        effects = VariantEffects(here, same, same, np.full(here.size, 0.5), np.full(here.size, 0.5), np.ones(here.size), np.zeros(here.size))
        tables["effects_by_class.tsv"] += class_rows("ldl", arm, paths, place[here], effects)
        tables["effects_by_type.tsv"] += type_rows("ldl", arm, paths, place[here], _report(variant_types(classes, lengths)[here]))
    return tables


def _report(types: np.ndarray) -> list[tuple]:
    """What the package's report has of records of ``types`` whose effects are all alike: a type's share is that of its records."""
    kinds = set(types.tolist())
    groups = {ALL: kinds, **{kind: {kind} for kind in kinds}, ALL_STRUCTURAL: kinds - {"snv", "short_indel", "str_vntr_repeat"}}
    if {"snv", "short_indel"} <= kinds:
        groups[ALL_SMALL] = {"snv", "short_indel"}
    lines = []
    for group, members in groups.items():
        count = int(np.isin(types, list(members)).sum())
        said = {"genetic_variance": 0.5} if group == ALL else {"share": count / types.size, "share_per_variant": 1.0, "effective_variants": 3.0 * count}
        lines += [("ldl/all", "experimental", group, count, quantity, value, *["nan"] * 3, "0.5", "a note") for quantity, value in said.items() if count]
    return lines


def test_the_shown_numbers_of_both_arms_and_tables_never_give_1_to_20_records() -> None:
    """The shown counts are sums over the parts that no table splits further. Every sum of parts that follows from them, in both arms and both
    tables together, is 0 or 21 and more: tried for all sums of parts of 150 made-up sets of records."""
    generator = np.random.default_rng(5)
    kinds = [("snv", 1.0), ("deletion", 5.0), ("insertion", 9.0), ("str_vntr_repeat", 20.0), ("str_vntr_repeat", 90.0), ("deletion", 200.0), ("deletion", 900.0),
             ("insertion", 300.0), ("copy_number", 5000.0)]
    shown_any = 0
    for _ in range(150):
        chosen = [kinds[index] for index in np.flatnonzero(generator.random(len(kinds)) < 0.8)]
        parts = [(name, length, direct) for name, length in chosen for direct in ((False, True) if name == "deletion" and length == 5.0 else (False,))]
        counts = np.array([int(generator.choice([3, 12, 20, 21, 30, 400])) for _part in parts])
        if not parts:
            continue
        tables = _arms(np.repeat([name for name, _length, _direct in parts], counts).tolist(), np.repeat([length for _name, length, _direct in parts], counts),
                       np.repeat([direct for _name, _length, direct in parts], counts))
        types = variant_types(np.array([name for name, _length, _direct in parts], dtype=object), np.array([length for _name, length, _direct in parts]))
        bins = length_bins(np.array([length for _name, length, _direct in parts]))
        in_arm = {"with_sv": np.ones(len(parts), dtype=bool), "no_sv": np.array([length < 50.0 and not direct for _name, length, direct in parts])}
        structural = ~np.isin(types, ("snv", "short_indel", "str_vntr_repeat"))
        summed = {ALL: np.ones(len(parts), dtype=bool), ALL_SMALL: np.isin(types, ("snv", "short_indel")), ALL_STRUCTURAL: structural}
        known = [in_arm[arm] & (np.array([name for name, _length, _direct in parts]) == name) & (bins == level)
                 for _trait, arm, name, level, count, *_values in tables["effects_by_class.tsv"] if isinstance(count, int)]
        for _trait, arm, kind, count, *_values in tables["effects_by_type.tsv"]:
            if isinstance(count, int):
                known.append(in_arm[arm] & summed.get(kind, types == kind))
                assert count == counts[known[-1]].sum()
        if not known:
            continue
        shown_any += 1
        _left, singular, right = np.linalg.svd(np.array(known, dtype=np.float64), full_matrices=False)
        span = right[singular > 1e-9]
        sums = (np.arange(2 ** len(parts))[:, None] >> np.arange(len(parts))) & 1
        follows = np.abs(sums - sums @ span.T @ span).max(axis=1) < 1e-9
        assert follows.sum() > 1 and not any(is_small(int(total)) for total in sums[follows] @ counts)
    assert shown_any > 100


def test_a_hidden_type_shows_no_value_and_a_hidden_total_no_share(tmp_path: Path) -> None:
    # 300 SNVs, 40 short and 60 long deletions, 30 insertions and 10 duplications: the duplications are hidden, and the insertions with them.
    tables = _arms(["snv"] * 300 + ["deletion"] * 100 + ["insertion"] * 30 + ["duplication"] * 10, np.r_[np.ones(300), np.full(40, 5.0), np.full(60, 100.0), np.full(40, 700.0)])
    rows = [dict(zip(output_tables.EFFECTS_BY_TYPE.columns, line, strict=True)) for line in tables["effects_by_type.tsv"]]
    sizes = {(row["arm"], row["variant_type"]): row["variants"] for row in rows}
    assert sizes == {
        ("no_sv", "all"): 340, ("no_sv", "snv"): 300, ("no_sv", "short_indel"): 40, ("no_sv", "small"): 340,
        ("with_sv", "all"): 440, ("with_sv", "snv"): 300, ("with_sv", "short_indel"): 40, ("with_sv", "small"): 340, ("with_sv", "deletion"): 60,
        ("with_sv", "insertion"): "suppressed", ("with_sv", "duplication"): "1-20 (suppressed)", ("with_sv", "all_structural"): 100,
    }
    for row in rows:
        hidden = isinstance(row["variants"], str)
        assert (row["estimate"] == "") == hidden and (row["chance_it_matters"] == "") == hidden
        assert row["assumed_low"] == row["assumed_high"] == row["left_of_prior"] == "" and row["status"] == "experimental" and row["note"] == "a note"
    assert not output_tables.write_tables(tmp_path, tables)["not_exportable"]

    # 9 structural records: beside the other arm's total this one's would tell them, and so would a share.
    tables = _arms(["snv"] * 300 + ["deletion"] * 9, np.r_[np.ones(300), np.full(9, 100.0)])
    rows = [dict(zip(output_tables.EFFECTS_BY_TYPE.columns, line, strict=True)) for line in tables["effects_by_type.tsv"] if line[1] == "with_sv"]
    assert {(row["variant_type"], row["quantity"]): (row["variants"], row["estimate"]) for row in rows} == {
        ("all", "genetic_variance"): ("suppressed", ""), ("snv", "share"): (300, ""), ("snv", "share_per_variant"): (300, ""), ("snv", "effective_variants"): (300, "900"),
        **{(kind, quantity): ("1-20 (suppressed)", "") for kind in ("deletion", "all_structural") for quantity in ("share", "share_per_variant", "effective_variants")},
    }


def test_effects_by_class_are_the_posterior_s_and_a_few_signs_stay_hidden(tmp_path: Path) -> None:
    generator = np.random.default_rng(14)
    lengths = np.r_[np.ones(300), np.full(60, 5.0), np.full(50, 200.0), np.full(8, 2000.0)]
    classes = np.array(["snv"] * 300 + ["deletion"] * 118, dtype=object)
    mean = np.abs(generator.normal(0.0, 0.01, classes.size))
    mean[:10] *= -1.0
    effects = VariantEffects(np.arange(classes.size), mean, np.full(classes.size, 0.01), np.full(classes.size, 0.6), np.full(classes.size, 0.4), np.ones(classes.size), np.zeros(classes.size))
    lines = class_rows("ldl", "with_sv", *record_paths(lengths >= 50.0, variant_types(classes, lengths), classes, length_bins(lengths)), effects)
    rows = {line[2:4]: dict(zip(output_tables.EFFECTS_BY_CLASS.columns, line, strict=True)) for line in lines}
    # The 8 long deletions are hidden, and the other structural bin with them.
    assert {key: row["variants"] for key, row in rows.items()} == {
        ("snv", "<50"): 300, ("deletion", "<50"): 60, ("deletion", "50-499"): "suppressed", ("deletion", "500-4999"): "1-20 (suppressed)",
    }
    # 10 negative means hide the negative count, and the positive one with it.
    assert rows["snv", "<50"]["positive_mean"] == rows["snv", "<50"]["negative_mean"] == "suppressed" and rows["deletion", "<50"]["positive_mean"] == 60
    short = mean[300:360]
    for column, value in {
        "expected_positive": 36.0, "expected_negative": 24.0, "mean_absolute_effect": short.mean(), "median_absolute_effect": np.median(short),
        "root_mean_square_effect": np.sqrt(np.mean(short**2) + 0.01**2),
    }.items():
        assert float(rows["deletion", "<50"][column]) == pytest.approx(value, rel=1e-5)
    assert not output_tables.write_tables(tmp_path, {"effects_by_class.tsv": lines})["not_exportable"]
