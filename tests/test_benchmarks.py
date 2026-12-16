"""The benchmarks' simulator, metrics and other methods' inputs against direct computations."""
import json
import os

import numpy as np
import pytest
from scipy import stats

from benchmarks import compare_commits, contest, methods, rivals, simulate


def _cohort(redundant: bool):
    rng = np.random.default_rng(24)
    codes = rng.integers(0, 255, size=(23, 80), dtype=np.uint8)
    covariates = rng.normal(size=(80, 3))
    if redundant:
        covariates = np.column_stack([covariates, covariates[:, 0], np.ones(80), np.zeros(80)])
    return codes, covariates, rng.normal(size=80)


@pytest.mark.parametrize("redundant", [False, True])
def test_the_marginal_regressions_are_least_squares_with_the_covariates_rank(redundant):
    codes, covariates, outcome = _cohort(redundant)
    means, effects, errors, unit = methods.Marginal(lambda rows: codes[rows], covariates, outcome)(np.arange(23))
    design = np.column_stack([np.ones(80), covariates[:, :3]])
    for index, dosage in enumerate(codes / 127.0):
        fit = stats.linregress(dosage - design @ np.linalg.lstsq(design, dosage, rcond=None)[0], outcome - design @ np.linalg.lstsq(design, outcome, rcond=None)[0])
        assert effects[index] == pytest.approx(fit.slope, abs=2e-6)
        assert errors[index] == pytest.approx(fit.stderr * np.sqrt(78 / 75), abs=2e-6)  # 80 people less 4 covariates and the record
    np.testing.assert_allclose(means, (codes / 127.0).mean(axis=1), rtol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(unit, axis=1), 1.0, rtol=1e-5)


def test_too_many_covariates_are_refused():
    with pytest.raises(ValueError, match="residual degrees of freedom"):
        methods.covariate_basis(np.eye(4))


def test_ldpred2_reads_the_dense_correlations_inside_its_window(monkeypatch):
    codes, covariates, outcome = _cohort(True)
    centimorgans = np.linspace(0.0, 10.0, 23)
    unit = methods.Marginal(lambda rows: codes[rows], covariates, outcome)(np.arange(23))[3]
    dense = unit @ unit.T
    np.fill_diagonal(dense, 1.0)
    inside = np.abs(centimorgans[:, None] - centimorgans) <= methods.WINDOW_CM

    def check(method, folder, cores, threads):
        np.testing.assert_allclose(np.fromfile(folder / "ld_values.bin", dtype="<f4"), dense[inside], atol=1e-6)
        np.testing.assert_allclose(np.fromfile(folder / "ld_scores.bin"), np.where(inside, dense**2, 0).sum(axis=1), rtol=1e-5)
        lengths = np.fromfile(folder / "ld_hi.bin", dtype="<i4") - np.fromfile(folder / "ld_lo.bin", dtype="<i4")
        np.testing.assert_array_equal(lengths, inside.sum(axis=1))
        np.arange(23.0).tofile(folder / "beta.bin")

    monkeypatch.setattr(methods, "CHUNK", 4)
    monkeypatch.setattr(methods, "run_r", check)
    np.testing.assert_array_equal(methods.ldpred2(lambda rows: codes[rows], centimorgans, covariates, outcome, 1)[1], np.arange(23.0))


@pytest.mark.parametrize("records", [60, 150])
@pytest.mark.parametrize("standardized", [False, True])
def test_ridge_is_the_dense_mixed_model_at_its_heritability(capsys, standardized, records):
    rng = np.random.default_rng(3)
    codes = 127 * rng.binomial(2, 0.4, size=(records, 90)).astype(np.uint8)
    covariates = rng.normal(size=(90, 2))
    outcome = 0.02 * codes[:40].sum(axis=0) / 127 * rng.normal() + covariates[:, 0] + codes[0] / 127 + rng.normal(size=90)
    means, effects = methods.ridge(codes, covariates, outcome, standardized)
    heritability = float(capsys.readouterr().out.split()[-1])
    basis = methods.covariate_basis(covariates)
    dosages = codes.T / 127.0
    projected = dosages - basis @ (basis.T @ dosages)
    scale = np.sqrt((projected**2).mean(axis=0 if standardized else None))
    scaled = projected / scale
    penalty = records * (1 - heritability) / heritability
    direct = np.linalg.solve(scaled.T @ scaled + penalty * np.eye(records), scaled.T @ outcome) / scale
    np.testing.assert_allclose(effects, direct, atol=2e-3 * np.abs(direct).max())
    np.testing.assert_allclose(means, dosages.mean(axis=0), rtol=1e-6)


@pytest.mark.parametrize("method", ["ridge", "gblup"])
def test_a_record_that_is_the_same_for_all_training_people_has_no_effect(tmp_path, method):
    rng = np.random.default_rng(5)
    codes, training = 127 * rng.binomial(2, 0.4, size=(40, 90)).astype(np.uint8), np.arange(90) < 70
    codes[7, :70] = 127
    outcome = codes[3] / 127 + rng.normal(size=90)
    scores = []
    for name, kept in (("with", np.arange(40)), ("without", np.delete(np.arange(40), 7))):
        (tmp_path / name).mkdir()
        np.save(tmp_path / name / "codes.npy", codes[kept])
        np.savez(tmp_path / name / "records.npz", position=kept)
        np.savez(tmp_path / name / "people.npz", training=training, covariates=np.zeros((90, 0)))
        np.savez(tmp_path / name / "traits.npz", trait=outcome)
        scores.append(methods.fit_and_score(method, "trait", tmp_path / name, 1)["genetic_mean"])
    assert np.ptp(scores[0]) > 0
    np.testing.assert_allclose(*scores)


def test_prscs_learns_its_global_scale_from_large_samples_only():
    assert rivals.global_scale(10_000) == ("--phi=1e-4",) and rivals.global_scale(100_000) == ()


def test_the_auc_counts_ties_as_half():
    covariates, genetic, score = np.zeros((4, 1)), np.array([0.0, 2.0, 1.0, 3.0]), np.array([0.0, 1.0, 1.0, 2.0])
    result = compare_commits.accuracy("binary", np.array([0.0, 1.0, 0.0, 1.0]), genetic, covariates, score, None)
    assert result["auc"] == 0.875


def test_the_logistic_calibration_finds_the_planted_intercept_and_slope():
    rng = np.random.default_rng(5)
    predictor = rng.normal(size=200_000)
    outcome = (rng.random(predictor.size) < 1 / (1 + np.exp(-(0.5 + 2 * predictor)))).astype(float)
    assert compare_commits.logistic(outcome, predictor) == pytest.approx((0.5, 2.0), abs=0.05)


def test_an_imputed_dosage_is_calibrated_and_has_its_stated_reliability():
    rng = np.random.default_rng(6)
    frequency, r2 = np.array([0.05, 0.3, 0.5]), np.array([0.6, 0.9, 1.0])
    alleles = (rng.random((3, 400_000)) < frequency[:, None]).astype(np.uint8)
    dosages = simulate.imputed(alleles, frequency, r2, rng) / simulate.CODES_PER_ALLELE
    for dosage, genotype, reliability in zip(dosages, alleles[:, 0::2] + alleles[:, 1::2], r2):
        fit = stats.linregress(dosage, genotype)
        assert (fit.slope, fit.intercept, fit.rvalue**2) == pytest.approx((1.0, 0.0, reliability), abs=0.02)


def test_a_step_past_its_time_limit_is_reported_as_unfinished(tmp_path):
    with pytest.raises(compare_commits.Unfinished, match="did not finish in 1 s.*\n.*begun"):
        compare_commits.measured(["sh", "-c", "echo begun; exec sleep 20"], tmp_path / "log", tmp_path, {"PATH": "/bin:/usr/bin"}, 1.0)
    with pytest.raises(RuntimeError, match="ended with status 3"):
        compare_commits.measured(["sh", "-c", "exit 3"], tmp_path / "log", tmp_path, {"PATH": "/bin:/usr/bin"}, 10.0)


def test_the_simulated_traits_have_their_heritability_and_prevalence(tmp_path):
    pytest.importorskip("msprime")
    summary = simulate.simulate(simulate.SIZES["tiny"], 1, tmp_path / "cohort")
    records, traits = np.load(tmp_path / "cohort/records.npz"), np.load(tmp_path / "cohort/traits.npz")
    assert summary["classes"]["snv"] > 400 and np.all(np.diff(records["position"][records["chromosome"] == 1]) > 0)
    assert traits["binary"].mean() == pytest.approx(simulate.PREVALENCE, abs=0.01)
    assert traits["genetic"].var() == pytest.approx(summary["heritability"], rel=1e-6)


def test_a_constant_score_explains_nothing():
    rng = np.random.default_rng(3)
    covariates, genetic = rng.normal(size=(50, 2)), rng.normal(size=50)
    for score in (np.zeros(50), np.full(50, 0.3)):
        found = compare_commits.accuracy("quantitative", genetic + rng.normal(size=50), genetic, covariates, score, None)
        assert found["r2"] == found["genetic_r2"] == 0.0


def test_a_score_that_points_the_wrong_way_has_a_negative_r2():
    rng = np.random.default_rng(5)
    covariates, genetic = rng.normal(size=(300, 2)), rng.normal(size=300)
    outcome = genetic + rng.normal(size=300)
    right, wrong = (compare_commits.accuracy("quantitative", outcome, genetic, covariates, sign * genetic, None) for sign in (1, -1))
    assert right["genetic_r2"] == pytest.approx(1) and right["r2"] > 0.3
    assert (wrong["genetic_r2"], wrong["r2"]) == (-right["genetic_r2"], -right["r2"])


def test_an_outcome_without_a_known_genetic_value_has_only_its_own_r2(tmp_path):
    outcome = np.random.default_rng(6).normal(size=40)
    np.savez(tmp_path / "traits.npz", expression_s0=outcome)
    np.savez(tmp_path / "people.npz", covariates=np.ones((40, 1)), training=np.arange(40) < 20)
    found = compare_commits.evaluate(tmp_path, "expression_s0", {"genetic_mean": outcome[20:]})
    assert found["r2"] == pytest.approx(1) and "genetic_r2" not in found


def test_gmrm_groups_take_the_flags_as_numbers():
    codes = np.random.default_rng(4).choice(np.array([0, 127, 254], dtype=np.uint8), size=(6, 200))
    records = {
        "class_names": np.array(["snv", "str_vntr_repeat", "sv_deletion"]), "kind": np.array([0, 0, 0, 1, 2, 0]), "in_exon": np.array([1.0, 0, 0, 0, 0, 0]),
        "in_gene": np.array([1.0, 1, 0, 0, 1, 0]), "chromosome": np.ones(6, dtype=int), "position": np.arange(6) * 10,
    }
    groups = rivals.groups_of(lambda rows: codes[rows], records, np.arange(6))
    assert len(set(groups[:5])) == 5  # exon, gene, neither, repeat and structural variant are kept apart


def test_the_pooled_interval_is_the_t_interval_for_one_scenario():
    values = np.array([0.1, 0.3, 0.2, 0.4, 0.5])
    low, high = stats.t.interval(0.95, 4, values.mean(), stats.sem(values))
    assert contest.interval([values]) == f"{values.mean():+.4f} ({low:+.4f} to {high:+.4f})"
    assert contest.interval([]) == "-"


def test_the_pooled_interval_of_two_scenarios_is_welchs():
    first, second = np.array([0.1, 0.3, 0.2, 0.4, 0.5]), np.array([2.0, 1.0, 4.0])
    mean = (first.mean() + second.mean()) / 2
    low, high = np.array(stats.ttest_ind(first, -second, equal_var=False).confidence_interval()) / 2
    assert contest.interval([first, second]) == f"{mean:+.4f} ({low:+.4f} to {high:+.4f})"


def _results(folder, values, commit="a", **more):
    """Writes result files: (cohort, trait, method) to the measure's value, or to None for a fit that failed."""
    for (cohort, trait, method), value in values.items():
        path = folder / cohort / trait / f"{method}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"commit": commit, **more, **({"failed": "no"} if value is None else {"genetic_r2": value})}))


def test_the_table_pools_one_heritability_at_a_time_and_counts_the_pairs(tmp_path):
    values = {("c", f"sparse_h{level}_s{seed}", method): 0.1 * seed + 0.2 * (method == "ridge") for level in ("0.007", "0.05") for seed in range(3) for method in ("svpgs", "ridge")}
    _results(tmp_path, {**values, ("c", "sparse_h0.05_s2", "ridge"): None})
    lines = contest.table([tmp_path / "c"], tmp_path, ["svpgs", "ridge"], ["*"]).splitlines()
    assert "| 0.007 | ridge, all | svpgs, all | 1 of 1 | 3 of 3 | +0.2000 (+0.2000 to +0.2000) |" in lines
    assert "| 0.05 | ridge, all | svpgs, all | 1 of 1 | 2 of 3 | Only on the fits that ridge finished. +0.2000 (+0.2000 to +0.2000) |" in lines
    assert not any("ridge" in line and "+" in line for line in contest.table([tmp_path / "c"], tmp_path, ["svpgs", "ridge"], ["*_s7"]).splitlines())


def test_the_table_pairs_each_cohort_with_itself(tmp_path):
    values = {("a", "expression_s0", "svpgs"): 0.1, ("a", "expression_s0", "ridge"): 0.2, ("b", "expression_s0", "svpgs"): 0.5, ("b", "expression_s0", "ridge"): 0.8,
              ("a", "expression_s1", "svpgs"): 0.3, ("b", "expression_s1", "ridge"): 0.9}
    _results(tmp_path, values)
    line, = (line for line in contest.table([tmp_path / "a", tmp_path / "b"], tmp_path, ["svpgs", "ridge"], ["*"]).splitlines() if line.startswith("| - | ridge, all | svpgs"))
    assert "| 1 of 1 | 2 of 4 | " in line and line.endswith(" +0.2000 (too few seeds) |")


def test_the_table_shows_what_structural_variants_add_to_a_method(tmp_path):
    _results(tmp_path, {(f"c{ending}", f"sparse_h0.05_s{seed}", "svpgs"): 0.1 * seed + gain for seed in range(3) for ending, gain in (("", 0.05), (".small", 0.0))})
    assert "| 0.05 | svpgs, all | svpgs, without SVs and repeats | 1 of 1 | 3 of 3 | +0.0500 (+0.0500 to +0.0500) |" in contest.table([tmp_path / "c"], tmp_path, ["svpgs"], ["*"])


def test_the_table_counts_scores_that_are_the_same_for_everyone(tmp_path):
    _results(tmp_path, {("c", "sparse_h0.05_s0", "svpgs"): 0.1, ("c", "sparse_h0.05_s1", "svpgs"): 0.0})
    assert "| sparse_h0.05 | all | svpgs | 2 (1 without a score) |" in contest.table([tmp_path / "c"], tmp_path, ["svpgs"], ["*"])


@pytest.mark.parametrize("left", ["failed", "missing"])
def test_the_table_makes_no_claim_over_all_when_svpgs_left_a_scenario_unfinished(tmp_path, left):
    values = {("c", f"{scenario}_h0.05_s{seed}", method): 0.1 * seed + 0.2 * (method == "ridge") for scenario in ("dense", "sparse") for seed in range(3) for method in ("svpgs", "ridge")}
    _results(tmp_path, {key: None if key[1].startswith("sparse") and key[2] == "svpgs" else value for key, value in values.items() if left == "failed" or not (key[1] == "sparse_h0.05_s1" and key[2] == "svpgs")})
    line, = (line for line in contest.table([tmp_path / "c"], tmp_path, ["svpgs", "ridge"], ["*"]).splitlines() if line.startswith("| 0.05 | ridge, all | svpgs"))
    assert "| 1 of 2 | 3 of 6 | svpgs unfinished in 1 of 2 scenarios, counted as lost: no claim over all. +0.2000" in line


def test_the_table_says_when_another_method_left_fits_unfinished(tmp_path):
    values = {("c", f"sparse_h0.05_s{seed}", method): 0.1 * seed + 0.2 * (method == "ridge") for seed in range(3) for method in ("svpgs", "ridge")}
    _results(tmp_path, {**values, ("c", "sparse_h0.05_s1", "ridge"): None})
    assert "| 2 of 3 | Only on the fits that ridge finished. +0.2000" in contest.table([tmp_path / "c"], tmp_path, ["svpgs", "ridge"], ["*"])


def test_the_traits_of_the_final_comparison_are_not_fitted_by_accident(tmp_path):
    np.savez(tmp_path / "traits.npz", **{"sparse_h0.05_s1": np.zeros(3), "sparse_h0.05_s12": np.zeros(3)})
    with pytest.raises(SystemExit, match="1 of these traits belong to the final comparison"):
        contest.fit([tmp_path], ["ridge"], ["*_s1*"], 1, 60.0, "HEAD", tmp_path / "out")


def test_the_table_refuses_two_time_limits(tmp_path):
    _results(tmp_path, {("c", "sparse_h0.05_s0", "svpgs"): 0.1}, limit=60.0)
    _results(tmp_path, {("c", "sparse_h0.05_s1", "svpgs"): 0.1}, limit=7200.0)
    with pytest.raises(SystemExit, match="2 time limits"):
        contest.table([tmp_path / "c"], tmp_path, ["svpgs", "ridge"], ["*"])


def test_the_table_refuses_two_commits_of_svpgs(tmp_path):
    _results(tmp_path, {("c", "sparse_h0.05_s0", "svpgs"): 0.1})
    _results(tmp_path, {("c", "sparse_h0.05_s1", "svpgs"): 0.1}, commit="b")
    with pytest.raises(SystemExit, match="2 commits"):
        contest.table([tmp_path / "c"], tmp_path, ["svpgs", "ridge"], ["*"])


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="the contest shares out cores as Linux does")
def test_svpgs_gets_a_score_in_the_contest(tmp_path):
    pytest.importorskip("msprime")
    cohort, name = tmp_path / "cohort", "sparse_h0.5_s0"
    simulate.simulate(simulate.SIZES["tiny"], 1, cohort)
    with np.load(cohort / "traits.npz") as traits:
        np.savez(cohort / "renamed.npz", **{name: traits["quantitative"], f"genetic_{name}": traits["genetic"]})
    (cohort / "renamed.npz").replace(cohort / "traits.npz")
    contest.fit([cohort], ["svpgs", "ridge"], ["sparse*"], 1, 900.0, "HEAD", tmp_path / "out")
    for method in ("svpgs", "ridge"):
        found = json.loads((tmp_path / "out/cohort" / name / f"{method}.json").read_text())
        assert found["genetic_r2"] > 0.05, found
    assert "| 1 of 1 | 1 of 1 |" in contest.table([cohort], tmp_path / "out", ["svpgs", "ridge"], ["*"])
