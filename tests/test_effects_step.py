"""The effects step's tables: variance by class, length, frequency and locus."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from all_of_us import output_tables
from all_of_us.config import ARMS, WorkspaceConfig
from all_of_us.effects import (
    JACKKNIFE_BLOCKS,
    SHORT_RECORDS,
    UNKNOWN_LENGTH,
    VariantEffects,
    effect_summaries,
    fewest_carriers,
    frequency_alpha,
    frequency_dependence,
    genetic_variance_decomposition,
    jackknife_ratio,
    length_bins,
    locus_classes,
    locus_variance,
    prior_moments,
    read_locus_panel,
    variant_effects,
)
from all_of_us.fit import structural_lengths
from all_of_us.output_tables import check_exportable
from all_of_us.pipeline import run_pipeline
from sv_pgs import stage2_wiring
from sv_pgs.dosage_store import chromosome_number
from sv_pgs.draw_laws import ProductMixtureDraws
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
    whole = locus[locus["variant_class"] == "all"]
    assert set(zip(whole["trait"], whole["arm"])) == {(name, arm) for name in names for arm in ARMS} - {
        (name, arm) for name in summaries["score"]["quarantined"] for arm in ARMS
    }
    check_exportable(run / "effects" / "locus_variance.tsv")


def test_the_locus_table_counts_short_indels_apart_from_the_structural_classes() -> None:
    classes = np.array(["snv", "deletion", "deletion", "insertion", "duplication"], dtype=object)
    lengths = np.array([1.0, 3.0, 400.0, 20.0, 5000.0])
    split = locus_classes(classes, length_bins(lengths))
    assert split.tolist() == ["snv", "short_indel", "deletion", "short_indel", "duplication"]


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


def test_the_jackknife_ratio_deletes_each_contiguous_block_in_turn() -> None:
    generator = np.random.default_rng(12)
    values = generator.gamma(2.0, size=103)
    member, reference = generator.random(103) < 0.3, generator.random(103) < 0.5
    estimate, standard_error = jackknife_ratio(values, member, reference, 10)
    assert estimate == pytest.approx(values[member].mean() / values[reference].mean(), rel=1e-12)
    edges = np.linspace(0, 103, 11).astype(np.int64)
    deleted = []
    for block in range(10):
        kept = np.ones(103, dtype=bool)
        kept[edges[block] : edges[block + 1]] = False
        deleted.append(values[member & kept].mean() / values[reference & kept].mean())
    assert standard_error == pytest.approx(np.sqrt(9 / 10 * np.sum((np.array(deleted) - np.mean(deleted)) ** 2)), rel=1e-10)
    # More blocks than rows: a block a row.
    few = (values[:5], np.arange(5) < 3, np.ones(5, dtype=bool))
    assert jackknife_ratio(*few, 10) == jackknife_ratio(*few, 5)
    # A set within one block empties when it is deleted: no error is given.
    alone = np.zeros(103, dtype=bool)
    alone[:3] = True
    assert np.isnan(jackknife_ratio(values, alone, reference, 10)[1])


def _mixture_law(classes: np.ndarray, log_scale: np.ndarray, log_density: np.ndarray, grid: np.ndarray) -> ProductMixtureDraws:
    members = classes.shape[0]
    return ProductMixtureDraws(
        class_index=classes, log_scale=log_scale, log_density=log_density, log_variance_grid=grid, shift=np.zeros((1, members)),
        omega=np.zeros((1, members)), weights=np.ones(1), key=(1, 2), draw_count=4,
    )


def test_the_prior_moments_are_those_of_the_fitted_scale_mixture() -> None:
    generator = np.random.default_rng(13)
    grid = np.linspace(-12.0, -4.0, 6)
    log_density = np.log(generator.dirichlet(np.ones(6), size=2))
    classes = np.array([0, 0, 1, 1, 1])
    log_scale = generator.normal(0.0, 0.5, 5)
    unit = generator.uniform(0.5, 2.0, 5)
    moments = prior_moments(SimpleNamespace(posterior_draws=_mixture_law(classes, log_scale, log_density, grid)), unit)
    density = np.exp(log_density[classes])
    np.testing.assert_allclose(moments.variance, np.exp(log_scale) * (density * np.exp(grid)).sum(axis=1), rtol=1e-12)
    # beta ~ sum_k pi_k N(0, u e^t_k): E|beta| per unit, against draws of the mixture.
    member = 3
    nodes = generator.choice(6, size=400_000, p=density[member])
    draws = generator.normal(size=nodes.shape[0]) * np.sqrt(np.exp(log_scale[member] + grid[nodes]))
    assert moments.absolute_effect[member] == pytest.approx(np.abs(draws).mean() * unit[member], rel=0.01)
    assert moments.variance[member] == pytest.approx(np.mean(draws**2), rel=0.05)


@pytest.mark.parametrize("unknown", [30, 5])
def test_the_tables_count_a_record_of_unknown_length_as_structural(unknown: int) -> None:
    """It counts with the structural records, not the short ones; few of them are in no table's counts, nor in the
    difference of two."""
    lengths = np.r_[np.ones(300), np.linspace(60.0, 400.0, 60), np.full(unknown, np.nan)]
    lines = _summaries(["snv"] * 300 + ["insertion"] * (60 + unknown), lengths)
    counts = {(row[2], row[3]): row[4] for row in lines["effects_by_class.tsv"]}
    assert set(counts) == {("snv", SHORT_RECORDS), ("insertion", "50-499"), ("insertion", UNKNOWN_LENGTH)}
    if unknown == 30:
        assert counts["insertion", "50-499"] == 60 and counts["insertion", UNKNOWN_LENGTH] == 30
    else:
        assert 60 not in counts.values() and 5 not in counts.values()


def test_the_frequency_total_is_hidden_where_few_records_are_no_copy_number() -> None:
    lengths = np.r_[np.ones(300), np.linspace(60.0, 400.0, 10), np.full(30, 5000.0)]
    lines = _summaries(["snv"] * 300 + ["deletion"] * 10 + ["copy_number"] * 30, lengths)
    enrichment, alpha = ({row[2]: row[3] for row in lines[name]} for name in ("prior_enrichment.tsv", "frequency_alpha.tsv"))
    assert enrichment == {"snv": 300, "deletion": "1-20 (suppressed)", "copy_number": "suppressed", "all_structural": 40}
    assert alpha == {"snv": 300, "deletion": "1-20 (suppressed)", "all_structural": "1-20 (suppressed)"}


def test_a_record_of_unknown_length_is_structural_with_a_bin_of_its_own() -> None:
    lengths = np.array([1.0, 49.0, 50.0, 50_000.0, np.nan])
    assert structural_lengths(lengths).tolist() == [False, False, True, True, True]
    assert length_bins(lengths).tolist() == ["<50", "<50", "50-499", "50000-499999", "unknown"]
    assert length_bins(lengths[4:]).tolist() == ["unknown"]


def test_a_length_at_a_decade_s_first_base_is_in_that_decade_s_bin() -> None:
    lengths = np.array([0.0, 49.0, 50.0, 499.0, 500.0, 49_999.0, 50_000.0, 50_000_000.0])
    assert length_bins(lengths).tolist() == [
        SHORT_RECORDS, SHORT_RECORDS, "50-499", "50-499", "500-4999", "5000-49999", "50000-499999", "50000000-499999999",
    ]
    assert length_bins(lengths[:2]).tolist() == [SHORT_RECORDS] * 2


def test_effect_summaries_give_the_prior_by_class_and_length_and_hide_what_would_count_few_records(tmp_path: Path) -> None:
    generator = np.random.default_rng(14)
    # 300 SNVs; 60 short deletions, 50 of 50-499 bp and 8 of 500-4999 bp; 30 insertions; 10 duplications.
    names = ["snv"] * 300 + ["deletion"] * 118 + ["insertion"] * 30 + ["duplication"] * 10
    lengths = np.r_[np.ones(300), np.full(60, 5.0), generator.uniform(60.0, 400.0, 50), generator.uniform(600.0, 3000.0, 8),
                    generator.uniform(60.0, 300.0, 30), np.full(10, 2000.0)]
    classes = np.array(names, dtype=object)
    bins = length_bins(lengths)
    count = classes.shape[0]
    mean = np.abs(generator.normal(0.0, 0.01, count))
    mean[:10] *= -1.0
    unit = generator.uniform(0.5, 2.0, count)
    effects = VariantEffects(np.arange(count, dtype=np.int64), mean, np.full(count, 0.01), np.full(count, 0.6), np.full(count, 0.4), unit)
    # The prior grows with log length, and deletions start above SNVs.
    legend = ["snv", "deletion", "insertion", "duplication"]
    class_index = np.array([legend.index(name) for name in names])
    grid = np.linspace(-12.0, -4.0, 6)
    law = _mixture_law(class_index, 0.3 * np.log(lengths) + 0.5 * (class_index == 1), np.log(generator.dirichlet(np.ones(6), size=4)), grid)
    prior = prior_moments(SimpleNamespace(posterior_draws=law), unit)
    frequency = generator.uniform(0.01, 0.99, count)
    lines = effect_summaries("ldl", "with_sv", classes, bins, lengths, effects, prior, frequency)

    by_class = {(line[2], line[3]): line for line in lines["effects_by_class.tsv"]}
    # The 8 long deletions are hidden, and the next smallest of the deletions' bins with them; the duplications are
    # hidden, and with them the insertions, the next smallest part of every structural record.
    assert by_class["deletion", "500-4999"][4:6] == ("1-20 (suppressed)", "") and by_class["deletion", "50-499"][4:6] == ("suppressed", "")
    assert by_class["deletion", "<50"][4] == 60 and by_class["insertion", "50-499"][4] == "suppressed"
    assert by_class["duplication", "500-4999"][4] == "1-20 (suppressed)"
    # 10 negative means hide the negative count, and the positive one with it.
    assert by_class["snv", "<50"][4:7] == (300, "suppressed", "suppressed")

    second = (mean**2 + 0.01**2) / unit**2
    # A structural class's row is its structural records (the short deletions are in its <50 bin alone).
    snv, deletion = classes == "snv", (classes == "deletion") & (lengths >= 50.0)
    enrichment = {line[2]: line for line in lines["prior_enrichment.tsv"]}
    columns = output_tables.PRIOR_ENRICHMENT.columns
    row = dict(zip(columns, enrichment["deletion"]))
    assert row["variants"] == 58 and float(enrichment["snv"][columns.index("prior_enrichment")]) == 1.0
    assert float(row["prior_enrichment"]) == pytest.approx(prior.variance[deletion].mean() / prior.variance[snv].mean(), rel=1e-5)
    assert float(row["prior_share"]) == pytest.approx(prior.variance[deletion].sum() / prior.variance.sum(), rel=1e-5)
    assert float(row["posterior_enrichment"]) == pytest.approx(second[deletion].mean() / second[snv].mean(), rel=1e-5)
    assert float(row["posterior_enrichment_standard_error"]) > 0.0
    assert float(row["posterior_enrichment_ci_low"]) < float(row["posterior_enrichment"]) < float(row["posterior_enrichment_ci_high"])
    # The heritability enrichment: the class's share of the posterior genetic variance over its share of the records.
    assert float(row["posterior_share"]) == pytest.approx(second[deletion].sum() / second.sum(), rel=1e-5)
    assert float(row["variant_share"]) == pytest.approx(58 / count, rel=1e-5)
    assert float(row["heritability_enrichment"]) == pytest.approx(second[deletion].mean() / second.mean(), rel=1e-5)
    assert float(row["posterior_share_ci_low"]) < float(row["posterior_share"]) < float(row["posterior_share_ci_high"])
    assert float(row["heritability_enrichment_ci_low"]) < float(row["heritability_enrichment"]) < float(row["heritability_enrichment_ci_high"])
    assert enrichment["insertion"][3] == "suppressed" and enrichment["duplication"][3] == "1-20 (suppressed)"
    assert enrichment["insertion"][4:] == ("",) * (len(columns) - 4) and enrichment["all_structural"][3] == 98
    by_length = {(line[2], line[3]): dict(zip(output_tables.PRIOR_BY_LENGTH.columns, line)) for line in lines["prior_by_length.tsv"]}
    short = (classes == "deletion") & (lengths < 50.0)
    assert float(by_length["deletion", "<50"]["prior_variance"]) == pytest.approx(prior.variance[short].mean(), rel=1e-5)
    assert float(by_length["deletion", "<50"]["prior_expected_absolute_effect"]) == pytest.approx(prior.absolute_effect[short].mean(), rel=1e-5)
    # A bin's posterior enrichment carries the class table's jackknife interval, from the same blocks.
    deletions = by_length["deletion", "<50"]
    assert float(deletions["posterior_enrichment"]) == pytest.approx(second[short].mean() / second[snv].mean(), rel=1e-5)
    estimate, standard_error = jackknife_ratio(second, short, snv, JACKKNIFE_BLOCKS)
    assert float(deletions["posterior_enrichment_standard_error"]) == pytest.approx(standard_error, rel=1e-5) and standard_error > 0.0
    assert float(deletions["posterior_enrichment_ci_low"]) < estimate < float(deletions["posterior_enrichment_ci_high"])
    assert by_length["deletion", "50-499"]["variants"] == "suppressed" and by_length["deletion", "50-499"]["prior_variance"] == ""

    # Every table passes the export check, and the frequency tables' class rows are the enrichment table's.
    assert not output_tables.write_tables(tmp_path, lines)["not_exportable"]
    assert [line[2:4] for line in lines["frequency_alpha.tsv"]] == [line[2:4] for line in lines["prior_enrichment.tsv"]]


def test_a_model_with_no_genetic_column_has_no_line_in_any_table() -> None:
    fit = stage2_wiring._null_genetic_model(stage2_wiring._covariate_least_squares(np.ones((9, 1)), np.arange(9.0)), 64, "nothing varies")
    effects = variant_effects(fit.scoring, np.zeros(0), 1 << 20)
    prior, no_names, none = prior_moments(fit.scoring, effects.unit), np.zeros(0, dtype=object), np.zeros(0)
    tables = effect_summaries("ldl", "with_sv", no_names, length_bins(none), none, effects, prior, none)
    assert len(tables) == 5 and not any(tables.values())


def test_frequency_dependence_gives_alpha_from_shown_cells_only_and_passes_the_export_check(tmp_path: Path) -> None:
    generator = np.random.default_rng(31)
    # 3,000 SNVs at minor allele frequencies 1-50%; 600 deletions of 50-499 bp at 2-50% and 12 at 0.3%, a cell of 1 to
    # 20 records; 15 copy numbers, which the frequency tables leave out, hidden as a class with the 30 insertions. Store
    # order mixes the classes.
    frequency = np.r_[generator.uniform(0.01, 0.5, 3000), generator.uniform(0.02, 0.5, 600), np.full(12, 0.003), generator.uniform(0.05, 0.5, 30),
                      np.full(15, 0.2)]
    classes = np.array(["snv"] * 3000 + ["deletion"] * 612 + ["insertion"] * 30 + ["copy_number"] * 15, dtype=object)
    lengths = np.r_[np.ones(3000), generator.uniform(60.0, 400.0, 642), np.full(15, 5000.0)]
    order = generator.permutation(frequency.shape[0])
    frequency, classes, lengths = frequency[order], classes[order], lengths[order]
    frequency[::2] = 1.0 - frequency[::2]  # the counted allele is the major one at half the records
    heterozygosity = 2.0 * frequency * (1.0 - frequency)
    # per-allele effect variance (2p(1 - p))^alpha: alpha -0.4 for SNVs, -0.7 for deletions
    true_alpha = np.where(classes == "snv", -0.4, -0.7)
    second = heterozygosity**true_alpha * np.exp(generator.normal(0.0, 0.05, frequency.shape[0]))
    prior = heterozygosity**-0.5
    lines = frequency_dependence("ldl", "with_sv", classes, lengths, frequency, second, prior)

    by_bin = {(line[2], line[3]): dict(zip(output_tables.EFFECT_BY_FREQUENCY.columns, line)) for line in lines["effect_by_frequency.tsv"]}
    # The 12 rare deletions are hidden, and the deletions' next smallest bin with them, so the hidden cells hold 21 or more.
    assert by_bin["deletion", "0.002-0.005"]["variants"] == "1-20 (suppressed)" and by_bin["deletion", "0.002-0.005"]["heterozygosity"] == ""
    assert by_bin["deletion", "0.02-0.05"]["variants"] == "suppressed"
    assert not any(name == "copy_number" for name, _level in by_bin)
    assert all(row["heterozygosity"] == "" and not isinstance(row["variants"], int) for (name, _level), row in by_bin.items() if name == "insertion")
    snv = classes == "snv"
    top = snv & (np.minimum(frequency, 1.0 - frequency) > 0.2)
    assert by_bin["snv", "0.2-0.5"]["variants"] == int(top.sum())
    assert float(by_bin["snv", "0.2-0.5"]["posterior_second_moment_per_allele"]) == pytest.approx(second[top].mean(), rel=1e-5)
    assert float(by_bin["snv", "0.2-0.5"]["prior_variance_per_allele"]) == pytest.approx(prior[top].mean(), rel=1e-5)

    alpha = {line[2]: dict(zip(output_tables.FREQUENCY_ALPHA.columns, line)) for line in lines["frequency_alpha.tsv"]}
    # Bin means of a power law recover its exponent up to the spread within each bin.
    assert float(alpha["snv"]["posterior_alpha"]) == pytest.approx(-0.4, abs=0.05)
    assert float(alpha["deletion"]["posterior_alpha"]) == pytest.approx(-0.7, abs=0.05)
    assert float(alpha["snv"]["prior_alpha"]) == pytest.approx(-0.5, abs=0.05) and alpha["deletion"]["frequency_bins"] == 3
    difference = alpha["deletion"]
    assert float(difference["alpha_minus_snv_ci_high"]) < 0.0 and alpha["snv"]["alpha_minus_snv"] == ""
    assert float(difference["alpha_minus_snv"]) == pytest.approx(float(difference["posterior_alpha"]) - float(alpha["snv"]["posterior_alpha"]), abs=1e-5)
    assert float(difference["posterior_alpha_ci_low"]) < float(difference["posterior_alpha"]) < float(difference["posterior_alpha_ci_high"])
    # The deletions' alpha is the slope over their three shown bins' means, each weighted by its records.
    deletion = classes == "deletion"
    minor = np.minimum(frequency, 1.0 - frequency)
    shown = [deletion & (minor > low) & (minor <= high) for low, high in ((0.05, 0.1), (0.1, 0.2), (0.2, 0.5))]
    expected = frequency_alpha(
        np.array([heterozygosity[cell].sum() for cell in shown]), np.array([second[cell].sum() for cell in shown]), np.array([float(cell.sum()) for cell in shown])
    )
    assert float(difference["posterior_alpha"]) == pytest.approx(float(expected), rel=1e-5)
    # No alpha reads a hidden cell: the hidden deletions' effects change nothing.
    hidden = deletion & (np.minimum(frequency, 1.0 - frequency) <= 0.05)
    changed = frequency_dependence("ldl", "with_sv", classes, lengths, frequency, np.where(hidden, second * 100.0, second), prior)
    assert changed["frequency_alpha.tsv"] == lines["frequency_alpha.tsv"]
    # A hidden class shows no alpha; every structural record together leaves out the 15 copy numbers, which its count
    # would give back, so it is hidden too.
    assert alpha["insertion"]["variants"] == "suppressed" and alpha["insertion"]["posterior_alpha"] == "" and "copy_number" not in alpha
    assert alpha["all_structural"]["variants"] == "suppressed" and alpha["all_structural"]["posterior_alpha"] == ""

    assert not output_tables.write_tables(tmp_path, lines)["not_exportable"]


def _summaries(names: list[str], lengths: np.ndarray) -> dict[str, list[tuple]]:
    """effect_summaries over records of ``names`` and ``lengths``, every effect alike, under a prior that grows with length."""
    classes = np.array(names, dtype=object)
    legend = sorted(set(names))
    count = lengths.shape[0]
    unit = np.ones(count)
    effects = VariantEffects(np.arange(count, dtype=np.int64), np.full(count, 0.01), np.full(count, 0.01), np.full(count, 0.5), np.full(count, 0.5), unit)
    law = _mixture_law(np.array([legend.index(name) for name in names]), 0.3 * np.nan_to_num(np.log(lengths)), np.log(np.full((len(legend), 3), 1.0 / 3.0)), np.linspace(-10.0, -6.0, 3))
    prior = prior_moments(SimpleNamespace(posterior_draws=law), unit)
    frequency = np.linspace(0.01, 0.5, count)
    return effect_summaries("ldl", "with_sv", classes, length_bins(lengths), lengths, effects, prior, frequency)


def test_effect_summary_counts_are_one_tree_whose_shown_parts_never_isolate_one_to_twenty_records() -> None:
    # A class's structural part is its bins: of 108 structural deletions, the 8 long ones are hidden with the next
    # smallest bin, while the short records (SNVs, short deletions) are a partition of their own, all shown.
    lines = _summaries(["snv"] * 100 + ["deletion"] * 138, np.r_[np.ones(100), np.full(30, 10.0), np.full(100, 200.0), np.full(8, 2000.0)])
    shown = {(line[2], line[3]): line[4] for line in lines["effects_by_class.tsv"]}
    assert shown == {("snv", "<50"): 100, ("deletion", "<50"): 30, ("deletion", "50-499"): "suppressed", ("deletion", "500-4999"): "1-20 (suppressed)"}
    enrichment = {line[2]: dict(zip(output_tables.PRIOR_ENRICHMENT.columns, line)) for line in lines["prior_enrichment.tsv"]}
    assert enrichment["deletion"]["variants"] == enrichment["all_structural"]["variants"] == 108 and enrichment["deletion"]["prior_enrichment"] != ""
    assert enrichment["deletion"]["variant_share"] == f"{108 / 238:.6g}"

    # 8 short deletions beside 300 SNVs: the short partition hides both, so the SNVs' count and every value relative to
    # them is hidden, while the 100 structural deletions and their share of the genetic variance are shown.
    lines = _summaries(["snv"] * 300 + ["deletion"] * 108, np.r_[np.ones(300), np.full(8, 5.0), np.full(100, 200.0)])
    shown = {(line[2], line[3]): line[4] for line in lines["effects_by_class.tsv"]}
    assert shown == {("snv", "<50"): "suppressed", ("deletion", "<50"): "1-20 (suppressed)", ("deletion", "50-499"): 100}
    enrichment = {line[2]: dict(zip(output_tables.PRIOR_ENRICHMENT.columns, line)) for line in lines["prior_enrichment.tsv"]}
    assert enrichment["snv"]["variants"] == "suppressed" and enrichment["snv"]["prior_variance"] == ""
    deletion = enrichment["deletion"]
    assert deletion["variants"] == 100 and deletion["prior_enrichment"] == deletion["posterior_enrichment"] == ""
    assert float(deletion["posterior_share"]) > 0.0 and float(deletion["heritability_enrichment"]) > 0.0
    by_length = {(line[2], line[3]): dict(zip(output_tables.PRIOR_BY_LENGTH.columns, line)) for line in lines["prior_by_length.tsv"]}
    assert by_length["snv", "<50"]["variants"] == "suppressed" and by_length["snv", "<50"]["prior_variance"] == ""
    assert by_length["deletion", "50-499"]["prior_variance"] != "" and by_length["deletion", "50-499"]["prior_enrichment"] == ""

    # 10 SNVs: hidden alone (no other short record), so every short record is 1 to 20 and nothing relative to every
    # fitted record (shares of records and of variance, heritability enrichment) is shown.
    lines = _summaries(["snv"] * 10 + ["deletion"] * 100 + ["insertion"] * 40, np.r_[np.ones(10), np.full(100, 200.0), np.full(40, 300.0)])
    enrichment = {line[2]: dict(zip(output_tables.PRIOR_ENRICHMENT.columns, line)) for line in lines["prior_enrichment.tsv"]}
    assert enrichment["snv"]["variants"] == "1-20 (suppressed)" and enrichment["all_structural"]["variants"] == 140
    assert enrichment["all_structural"]["variant_share"] == enrichment["all_structural"]["heritability_enrichment"] == ""
    assert enrichment["deletion"]["variants"] == 100 and enrichment["deletion"]["variant_share"] == enrichment["deletion"]["heritability_enrichment"] == ""
    assert enrichment["deletion"]["prior_enrichment"] == enrichment["deletion"]["posterior_share"] == ""


@pytest.mark.parametrize("short,structural", [(300, 9), (9, 300), (100, 9), (9, 100)])
def test_no_table_gives_back_a_side_of_1_to_20_records(short: int, structural: int) -> None:
    """Every effect is alike, so a side's share of the posterior variance is its share of the records."""
    lines = _summaries(["snv"] * short + ["deletion"] * structural, np.r_[np.ones(short), np.linspace(60.0, 400.0, structural)])
    many, total = max(short, structural), short + structural
    cells = [(table, column, str(cell)) for table, rows in lines.items() for row in rows for column, cell in enumerate(row)]
    assert any(cell == str(many) for _table, _column, cell in cells)
    assert [entry for entry in cells if entry[2] in {"9", str(total), f"{9 / total:.6g}", f"{many / total:.6g}"}] == []
    relative = ("prior_share", "posterior_share", "posterior_share_ci_low", "posterior_share_ci_high", "variant_share", "heritability_enrichment")
    for line in lines["prior_enrichment.tsv"]:
        row = dict(zip(output_tables.PRIOR_ENRICHMENT.columns, line, strict=True))
        assert {row[column] for column in relative} == {""}
