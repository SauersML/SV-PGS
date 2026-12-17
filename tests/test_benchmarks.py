"""The benchmarks' simulator, metrics and other methods' inputs against direct computations."""
import csv
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats

from benchmarks import compare_commits, contest, methods, profile_log, rivals, run_commit, simulate, speed


def test_the_auc_counts_ties_as_half():
    covariates, genetic, score = np.zeros((4, 1)), np.array([0.0, 2.0, 1.0, 3.0]), np.array([0.0, 1.0, 1.0, 2.0])
    result = compare_commits.accuracy("binary", np.array([0.0, 1.0, 0.0, 1.0]), genetic, covariates, score, None)
    assert result["auc"] == 0.875


def test_the_auc_gives_no_credit_for_the_covariates():
    rng = np.random.default_rng(7)
    ancestry, genetic = rng.normal(size=20_000), rng.normal(size=20_000)
    outcome = (ancestry + genetic + rng.normal(size=20_000) > 1).astype(float)
    alone, both, own = (compare_commits.accuracy("binary", outcome, genetic, ancestry[:, None], score, None)["auc"] for score in (ancestry, ancestry + genetic, genetic))
    assert alone == 0.5 and both == pytest.approx(own)


def test_the_logistic_calibration_is_of_the_outcome_on_the_predictor_and_nan_where_there_is_none():
    rng = np.random.default_rng(5)
    predictor = rng.normal(size=200_000)
    outcome = (rng.random(predictor.size) < 1 / (1 + np.exp(-(0.5 + 2 * predictor)))).astype(float)
    assert compare_commits.recalibration(outcome, predictor) == pytest.approx((0.5, 2.0), abs=0.05)
    for without_solution in (np.array([-1.0, -1.0, 1.0, 1.0]), np.array([0.0, np.inf, 1.0, 2.0])):
        assert np.isnan(compare_commits.recalibration(np.array([0.0, 0.0, 1.0, 1.0]), without_solution)).all()


def test_an_imputed_dosage_is_calibrated_and_has_its_stated_reliability():
    rng = np.random.default_rng(6)
    frequency, r2 = np.array([0.05, 0.3, 0.5]), np.array([0.6, 0.9, 1.0])
    alleles = (rng.random((3, 400_000)) < frequency[:, None]).astype(np.uint8)
    dosages = simulate.imputed(alleles, frequency, r2, rng) / simulate.CODES_PER_ALLELE
    for dosage, genotype, reliability in zip(dosages, alleles[:, 0::2] + alleles[:, 1::2], r2):
        fit = stats.linregress(dosage, genotype)
        assert (fit.slope, fit.intercept, fit.rvalue**2) == pytest.approx((1.0, 0.0, reliability), abs=0.02)


def test_the_table_shows_every_repeat_and_what_only_one_commit_has():
    def steps(seconds, **phases):
        return {"fit": {"seconds": seconds, "peak_gb": 0.5, "phases": phases, "refits": 1}, "score": {"seconds": 1.0, "peak_gb": 0.25, "phases": {}}}

    result = {
        "trait": "quantitative", "runs": {"new band": [steps(20.0, eb=3.0), steps(10.0, eb=2.0)], "old band": [steps(40.0, eb=0.0, stage0=5.0)]},
        "accuracy": {"new band": {"r2": 0.25}, "old band": {"r2": 0.125, "log_density": -1.5}},
        "differences": {"new band less old band": {"score_rms_change_sd": 0.5, "gains": {"r2": 0.125}, "standard_errors": {"r2": 0.01}}},
    }
    text = compare_commits.table(result)
    lines = [line.split() for line in text.splitlines()]
    assert "(every repeat: 20 10 | 40)" in text and "(1) new band less old band" in text
    for line in (["eb", "2", "0"], ["stage0", "-", "5"], ["log_density", "-", "-1.5"], ["r2", "0.25", "0.125"], ["r2", "0.125"], ["its", "standard", "error", "0.01"],
                 ["fit", "seconds,", "ratio", "0.25"], ["score_rms_change_sd", "0.5"]):
        assert line in lines
    assert compare_commits.table({**result, "runs": {}}) == "quantitative: no fit finished"


def test_a_constant_score_explains_nothing_and_one_that_points_the_wrong_way_is_negative():
    rng = np.random.default_rng(8)
    genetic, covariates = rng.normal(size=500), rng.normal(size=(500, 2))
    outcome = genetic + rng.normal(size=500)
    results = {name: compare_commits.accuracy("quantitative", outcome, genetic, covariates, score, None)
               for name, score in {"right": genetic, "wrong": -genetic, "constant": np.full(500, 0.3)}.items()}
    assert results["constant"] == {"r2": 0.0, "genetic_r2": 0.0}
    assert results["right"]["genetic_r2"] == pytest.approx(1.0) and results["right"]["r2"] > 0.3
    assert {name: -value for name, value in results["wrong"].items()} == pytest.approx(results["right"])


@pytest.mark.parametrize("values", [np.zeros((3, 1)), np.zeros((4, 2)), np.array([[0.0], [1.0], [np.nan], [2.0]]), np.zeros((0, 1))])
def test_scores_that_miss_a_person_are_refused(tmp_path, values):
    np.savez(tmp_path / "good.npz", genetic_mean=np.arange(4.0)[:, None], names=np.array(["trait"]))
    np.testing.assert_array_equal(compare_commits.read_scores(tmp_path / "good.npz", 4)["genetic_mean"], np.arange(4.0))
    np.savez(tmp_path / "unconverged.npz", genetic_mean=np.arange(4.0)[:, None], genetic_variance=np.full((4, 1), np.nan))
    assert list(compare_commits.read_scores(tmp_path / "unconverged.npz", 4)) == ["genetic_mean"]
    np.savez(tmp_path / "bad.npz", genetic_mean=np.arange(4.0)[:, None], genetic_variance=values)
    with pytest.raises(ValueError, match="genetic_variance has shape"):
        compare_commits.read_scores(tmp_path / "bad.npz", 4)


class _Stub:
    """A commit whose fits score everyone with the genetic value, or end as ``ending`` says."""

    def __init__(self, name, ending=None):
        self.name = self.sha = name
        self.ending = ending

    def run(self, step, cohort, work, trait, route=None, limit=None):
        if self.ending == "unfinished":
            raise compare_commits.Unfinished("did not finish in 10 s")
        if self.ending == "failed":
            raise RuntimeError("ended with status 1")
        genetic = np.load(cohort / "traits.npz")["genetic"][~np.load(cohort / "people.npz")["training"]]
        scores = {"not finite": np.where(genetic == genetic[3], np.nan, genetic), "a person short": genetic[1:], "nobody": genetic[:0]}.get(self.ending, genetic)
        if step == "score" and self.ending != "no scores":
            np.savez(work / "scores.npz", genetic_mean=scores[:, None])
        return {"seconds": 1.0, "peak_gb": 1.0, "phases": {}, "routes": [] if self.ending == "no route" else ["samples" if self.ending == "another route" else route], "refits": 0}


@pytest.mark.parametrize("ending", ["unfinished", "failed", "no scores", "nobody", "not finite", "a person short", "no route", "another route"])
def test_a_side_that_ends_badly_is_a_fault_and_the_other_is_kept(tmp_path, capsys, ending):
    rng = np.random.default_rng(9)
    cohort, genetic = tmp_path / "cohort", rng.normal(size=60)
    cohort.mkdir()
    np.savez(cohort / "people.npz", training=np.arange(60) < 30, covariates=rng.normal(size=(60, 2)))
    np.savez(cohort / "traits.npz", quantitative=genetic + rng.normal(size=60), genetic=genetic)

    def compared(*commits):
        out = tmp_path / f"{commits[1].name}.jsonl"
        result = compare_commits.compare(list(commits), cohort, "quantitative", ("band", "samples"), 2, tmp_path, 10.0, out)
        return result, [json.loads(line) for line in out.read_text().splitlines()]

    result, rows = compared(_Stub("new"), _Stub("same"))
    assert result["faults"] == [] and len(rows) == 8 + 4
    assert list(result["differences"]) == ["new band less same band", "new band less new samples", "same band less same samples", "new samples less same samples"]
    assert all(each["score_rms_change_sd"] == 0.0 and each["gains"] == {"r2": 0.0, "genetic_r2": 0.0} for each in result["differences"].values())
    assert "FAULT" not in capsys.readouterr().out
    result, rows = compared(_Stub("new"), _Stub("bad", ending))
    bad = [f"cohort quantitative bad {route} repeat {repeat}" for repeat in (1, 2) for route in (("band",) if ending in ("no route", "another route") else ("band", "samples"))]
    assert sorted(result["faults"]) == sorted(row["fault"] for row in rows if "fault" in row) == sorted(bad)
    assert list(result["runs"]) == ["new band", "new samples", *(["bad samples"] if ending in ("no route", "another route") else [])]
    assert capsys.readouterr().out.count("FAULT") == len(bad)


def test_a_step_past_its_time_limit_is_reported_as_unfinished(tmp_path):
    with pytest.raises(compare_commits.Unfinished, match="did not finish in 1 s.*\n.*begun"):
        compare_commits.measured(["sh", "-c", "echo begun; exec sleep 20"], tmp_path / "log", tmp_path, {"PATH": "/bin:/usr/bin"}, 1.0)
    with pytest.raises(RuntimeError, match="ended with status 3"):
        compare_commits.measured(["sh", "-c", "exit 3"], tmp_path / "log", tmp_path, {"PATH": "/bin:/usr/bin"}, 10.0)


def test_a_commit_finds_a_cohort_named_from_where_the_caller_stands(tmp_path, monkeypatch):
    commit = compare_commits.Commit.__new__(compare_commits.Commit)
    commit.python, commit.environment, commit.tree, commit.runner = sys.executable, {}, tmp_path / "tree", tmp_path / "runner.py"
    for folder in ("tree", "cohort", "work"):
        (tmp_path / folder).mkdir()
    commit.runner.write_text("import os, sys\nos.listdir(sys.argv[2])\nopen(os.path.join(sys.argv[3], 'made'), 'w').close()\n")
    monkeypatch.chdir(tmp_path)
    commit.run("store", Path("cohort"), Path("work"))
    assert (tmp_path / "work" / "made").exists()


def test_a_still_stretch_recombines_a_fiftieth_as_much_and_the_rest_as_before():
    pytest.importorskip("msprime")
    plain, still = (simulate.recombination_map(1_000_000, np.random.default_rng(3), length) for length in (0, 200_000))
    inside, left, right = (400_000, 600_000), (0, 400_000), (600_000, 1_000_000)
    morgans = lambda rates, stretch: np.diff(rates.get_cumulative_mass(np.array(stretch, dtype=float)))[0]
    assert morgans(still, inside) == pytest.approx(morgans(plain, inside) / 50) and morgans(plain, inside) > 0
    assert all(morgans(still, stretch) == pytest.approx(morgans(plain, stretch)) for stretch in (left, right))


def test_the_simulated_traits_have_their_heritability_and_prevalence(tmp_path):
    msprime = pytest.importorskip("msprime")
    summary = simulate.simulate(simulate.SIZES["tiny"], 1, tmp_path / "cohort")
    records, traits = np.load(tmp_path / "cohort/records.npz"), np.load(tmp_path / "cohort/traits.npz")
    counts = {"YRI": 40, "CEU": 40, "CHB": 40}
    trees = msprime.sim_ancestry(counts, demography=simulate.demography(), sequence_length=2e6, recombination_rate=1.2e-8, random_seed=1)
    trees = msprime.sim_mutations(trees, rate=1.25e-8, random_seed=1)
    samples = {tree_population.metadata["name"]: trees.samples(tree_population.id) for tree_population in trees.populations()}
    pairs = {pair: [samples[name] for name in pair] for pair in (("YRI", "CEU"), ("YRI", "CHB"), ("CEU", "CHB"))}
    apart = {pair: float(1 - trees.diversity(each).mean() / trees.divergence(each)) for pair, each in pairs.items()}  # Hudson's Fst
    assert 0.08 < apart["YRI", "CEU"] < 0.25 and 0.08 < apart["YRI", "CHB"] < 0.27 and 0.04 < apart["CEU", "CHB"] < 0.18, apart  # as in people
    assert summary["classes"]["snv"] > 400 and np.all(np.diff(records["position"][records["chromosome"] == 1]) > 0)
    assert traits["binary"].mean() == pytest.approx(simulate.PREVALENCE, abs=0.01)
    assert traits["genetic"].var() == pytest.approx(summary["heritability"], rel=1e-6)


def test_other_traits_have_their_own_causes_and_the_asked_share_of_cases(tmp_path):
    pytest.importorskip("msprime")
    summary = simulate.simulate(simulate.SIZES["tiny"], 1, tmp_path / "cohort")
    assert simulate.other_traits(tmp_path / "cohort", tmp_path / "ill", 2, 0.1, 1) == simulate.other_traits(tmp_path / "cohort", tmp_path / "well", 2, None, 1) == ["trait0", "trait1"]
    ill, well = (np.load(tmp_path / name / "traits.npz") for name in ("ill", "well"))
    for name in ("trait0", "trait1"):
        genetic = well[f"genetic_{name}"]
        assert ill[name].mean() == pytest.approx(0.1, abs=0.002) and genetic.var() == pytest.approx(summary["heritability"], rel=1e-6)
        assert well[name][ill[name] == 1].min() > well[name][ill[name] == 0].max() and np.array_equal(genetic, ill[f"genetic_{name}"])
    assert abs(np.corrcoef(well["genetic_trait0"], well["genetic_trait1"])[0, 1]) < 0.9
    assert np.array_equal(np.load(tmp_path / "ill/codes.npy"), np.load(tmp_path / "cohort/codes.npy"))
    np.savez(tmp_path / "scores.npz", genetic_mean=np.column_stack([well[f"genetic_{name}"][~np.load(tmp_path / "well/people.npz")["training"]] for name in ("trait0", "trait1")]))
    found = speed.held_out(tmp_path / "well", ["trait0", "trait1"], tmp_path / "scores.npz")
    assert float(found["r2_genetic"]) == 1.0 and 0.2 < float(found["r2"]) < 0.8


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


@pytest.mark.parametrize("standardized", [False, True])
def test_ridge_by_record_and_by_person_are_the_same(capsys, standardized):
    rng = np.random.default_rng(4)
    codes = 127 * rng.binomial(2, 0.4, size=(60, 90)).astype(np.uint8)
    codes[50:] = codes[:10]  # records that say the same leave directions without variance
    covariates = rng.normal(size=(90, 2))
    outcome = codes[:20].sum(axis=0) / 127 + covariates[:, 0] + 2 * rng.normal(size=90)
    fits = [fit(codes, covariates, outcome, standardized) for fit in (methods.ridge_by_record, methods.ridge_by_person)]
    heritabilities = [float(line.split()[-1]) for line in capsys.readouterr().out.splitlines()]
    assert 0.05 < heritabilities[0] < 0.95 and abs(heritabilities[0] - heritabilities[1]) < 2e-4
    np.testing.assert_allclose(fits[0][0], fits[1][0], rtol=1e-6)
    np.testing.assert_allclose(fits[0][1], fits[1][1], atol=1e-3 * np.abs(fits[1][1]).max())


def test_the_genetic_covariance_by_record_and_by_person_is_the_same(monkeypatch):
    monkeypatch.setattr(methods, "CHUNK", 16)
    rng = np.random.default_rng(6)
    dosages, root, within = rng.normal(size=(70, 25)), rng.uniform(0.1, 0.5, size=70), rng.normal(size=(70, 3))
    record, person = methods.ByRecord(dosages), methods.ByPerson(dosages @ dosages.T)
    np.testing.assert_allclose(record.times(within[:, 0]), person.times(within[:, 0]))
    (one, volume), (other, same) = record.inverse(0.7, root), person.inverse(0.7, root)
    np.testing.assert_allclose(volume, same)
    np.testing.assert_allclose(one(within), other(within))
    np.testing.assert_allclose(one(within[:, 0]), other(within[:, 0]))


def test_a_quantitative_prediction_fits_the_covariates_beside_the_score(tmp_path):
    rng = np.random.default_rng(8)
    covariates = rng.normal(size=(200, 3))
    codes = 127 * rng.binomial(2, 1 / (1 + np.exp(-covariates[:, 0])), size=(30, 200)).astype(np.uint8)  # the first covariate moves every record
    outcome = codes[:5].sum(axis=0) / 127 + covariates @ [1.0, -2.0, 0.5] + 3 + rng.normal(size=200)
    np.save(tmp_path / "codes.npy", np.tile(codes, 2))  # the people held out are the training people again
    np.savez(tmp_path / "records.npz", position=np.arange(30))
    np.savez(tmp_path / "people.npz", training=np.arange(400) < 200, covariates=np.tile(covariates, (2, 1)))
    np.savez(tmp_path / "traits.npz", trait=np.tile(outcome, 2))
    scores = methods.fit_and_score("ridge", "trait", tmp_path, 1)
    left = outcome - scores["predictive_mean"]
    np.testing.assert_allclose(np.column_stack([np.ones(200), covariates]).T @ left, 0, atol=1e-8)
    assert left.var() < 0.8 * compare_commits.beyond(covariates, outcome).var()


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
    """Writes four test people and result files: (cohort, trait, method) to the score's ``genetic_r2``, or to None for a fit that failed."""
    genetic, other = np.array([1.0, -1.0, 1.0, -1.0]), np.array([1.0, 1.0, -1.0, -1.0])
    for (cohort, trait, method), value in values.items():
        path = folder / cohort / trait / f"{method}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"commit": commit, "converged": True, **more, **({"failed": "no"} if value is None else {})}))
        if value is not None:
            np.savez(path.with_suffix(".npz"), genetic_mean=np.sqrt(value) * genetic + np.sqrt(1 - value) * other if value else np.zeros(4))
    for cohort in {folder / cohort for cohort, _, _ in values}:
        np.savez(cohort / "traits.npz", genetic=genetic, **{path.name: genetic + other / 2 for path in cohort.iterdir() if path.is_dir()})
        np.savez(cohort / "people.npz", training=np.zeros(4, dtype=bool), covariates=np.zeros((4, 1)))
        np.save(cohort / "codes.npy", np.zeros((6, 4), dtype=np.uint8))


def _verdicts(tables):
    return {(row["scenario"], row["measure"]): row for row in csv.DictReader(tables["verdicts.tsv"].splitlines(), delimiter="\t")}


def test_the_table_pools_one_heritability_at_a_time_and_counts_the_pairs(tmp_path):
    values = {("c", f"sparse_h{level}_s{seed}", method): 0.1 * seed + 0.2 * (method == "ridge") for level in ("0.007", "0.05") for seed in range(3) for method in ("svpgs", "ridge")}
    _results(tmp_path, {**values, ("c", "sparse_h0.05_s2", "ridge"): None})
    lines = contest.table([tmp_path / "c"], tmp_path, ["svpgs", "ridge"], ["*"]).splitlines()
    assert "| 0.007 | ridge, all | svpgs, all | 1 of 1 | 3 of 3 | +0.2000 (+0.2000 to +0.2000) |" in lines
    assert "| 0.05 | ridge, all | svpgs, all | 1 of 1 | 2 of 3 | Only on the fits that ridge finished. +0.2000 (+0.2000 to +0.2000) |" in lines
    assert not any("ridge" in line and "+" in line for line in contest.table([tmp_path / "c"], tmp_path, ["svpgs", "ridge"], ["*_s7"]).splitlines())


def test_the_table_takes_every_measure_from_the_scores(tmp_path):
    _results(tmp_path, {("c", "sparse_h0.05_s0", "svpgs"): 0.25}, genetic_r2=0.9, seconds=7.0)
    assert "| sparse_h0.05 | all | svpgs | 1 | 0.2500 |" in (text := contest.table([tmp_path / "c"], tmp_path, ["svpgs"], ["*"])) and "7.0000" in text


def test_the_table_counts_the_fits_of_svpgs_that_did_not_converge(tmp_path):
    for seed, converged in enumerate((True, False, None, False)):
        _results(tmp_path, {("c", f"sparse_h0.05_s{seed}", method): 0.1 for method in ("svpgs", "ridge")}, converged=converged)
    text = contest.table([tmp_path / "c"], tmp_path, ["svpgs", "ridge"], ["*"])
    assert "| svpgs | 4 (2 did not converge) (1 without a record of convergence) |" in text and "| ridge | 4 |" in text


def test_the_table_shows_the_median_and_every_seeds_difference(tmp_path):
    ours, others = (0.1, 0.2, 0.6), (0.2, 0.1, 0.1)
    _results(tmp_path, {("c", f"sparse_h0.05_s{seed}", method): values[k] for method, values in (("svpgs", ours), ("ridge", others)) for k, seed in enumerate((2, 9, 10))})
    lines = contest.table([tmp_path / "c"], tmp_path, ["svpgs", "ridge"], ["*"]).splitlines()
    first, second = ([cell.strip() for cell in line.split("|")] for line in lines if line.startswith("| sparse_h0.05 | all |"))
    assert first[5] == "0.3000" and first[-4] == "0.2000" and first[-2] == "-"
    assert second[-4] == "0.1000" and second[-2] == "2: +0.1000, 9: -0.1000, 10: -0.5000"


def test_the_table_pairs_each_cohort_with_itself(tmp_path):
    values = {("a", "expression_s0", "svpgs"): 0.1, ("a", "expression_s0", "ridge"): 0.2, ("b", "expression_s0", "svpgs"): 0.5, ("b", "expression_s0", "ridge"): 0.8,
              ("a", "expression_s1", "svpgs"): 0.3, ("b", "expression_s1", "ridge"): 0.9}
    _results(tmp_path, values)
    line, = (line for line in contest.table([tmp_path / "a", tmp_path / "b"], tmp_path, ["svpgs", "ridge"], ["*"]).splitlines() if line.startswith("| - | ridge, all | svpgs"))
    assert "| 1 of 1 | 2 of 4 | " in line and line.endswith(" +0.2000 (too few seeds) |")


def test_the_table_shows_what_structural_variants_add_to_a_method(tmp_path):
    _results(tmp_path, {(f"c{ending}", f"sparse_h0.05_s{seed}", "svpgs"): 0.1 * seed + gain for seed in range(3) for ending, gain in (("", 0.05), (".small", 0.0))})
    assert "| 0.05 | svpgs, all | svpgs, without SVs and repeats | 1 of 1 | 3 of 3 | +0.0500 (+0.0500 to +0.0500) |" in contest.table([tmp_path / "c"], tmp_path, ["svpgs"], ["*"])


def test_a_cohort_is_written_with_and_without_its_repeats_and_structural_variants(tmp_path):
    codes, classes, rows = np.arange(24, dtype=np.uint8).reshape(6, 4), np.array([0, 3, 1, 2, 0, 3]), np.array([1, 2, 3, 4, 5])
    contest.write_cohort(tmp_path / "c", lambda part: codes[part], rows, {"position": np.arange(6), "class_names": np.array(["snv"])}, classes, np.zeros((4, 1)), ["age"], 3, {"t": np.zeros(4)})
    for ending, kept in (("", [1, 2, 3, 4, 5]), (".small", [2, 4]), (".no_svs", [2, 3, 4])):
        np.testing.assert_array_equal(np.load(tmp_path / f"c{ending}" / "codes.npy"), codes[kept])
        np.testing.assert_array_equal(np.load(tmp_path / f"c{ending}" / "records.npz")["position"], kept)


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
    np.savez(tmp_path / "traits.npz", **{"sparse_h0.05_s1": np.zeros(3), "sparse_h0.05_s12": np.zeros(3), "another_h0.05_s12": np.zeros(3)})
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
def test_svpgs_gets_a_score_in_the_contest(tmp_path, capsys):
    pytest.importorskip("msprime")
    cohort, name = tmp_path / "cohort", "sparse_h0.5_s0"
    simulate.simulate(simulate.SIZES["tiny"], 1, cohort)
    with np.load(cohort / "traits.npz") as traits:
        np.savez(cohort / "renamed.npz", **{name: traits["quantitative"], f"genetic_{name}": traits["genetic"]})
    (cohort / "renamed.npz").replace(cohort / "traits.npz")
    contest.fit([cohort], ["svpgs", "ridge"], ["sparse*"], 1, 900.0, "HEAD", tmp_path / "out")
    assert capsys.readouterr().out.endswith("2 of 2 fits have a score\n")
    for method in ("svpgs", "ridge"):
        result = tmp_path / "out/cohort" / name / f"{method}.json"
        assert "seconds" in (stored := json.loads(result.read_text())) and "genetic_r2" not in stored and (method != "svpgs" or stored["converged"] in (True, False))
        assert contest.measures(cohort, result)["genetic_r2"] > 0.05
        assert (method == "svpgs") == ("open_gain" in stored) == ("best_other" in stored) == (float(stored.get("seconds_whole", 0)) > 0)
    assert "| 1 of 1 | 1 of 1 |" in contest.table([cohort], tmp_path / "out", ["svpgs", "ridge"], ["*"])


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="the contest shares out cores as Linux does")
def test_a_stopped_fit_still_says_where_its_time_went(tmp_path, monkeypatch):
    def stopped(commit, trait, cohort, root, limit):
        (root / "work.0").mkdir()
        (root / "work.0/model").mkdir()
        np.savez(root / "work.0/model/arrays.npz", noise_variance=np.array([2.0]))
        (root / "work.0" / "fit.log").write_text("".join(f"[2026-01-01 00:0{minute}:00 | {minute}m0s | peak 1 MB | 1 MB] {said}\n" for minute, said in enumerate(("fit: begins", "timing: stage0 40.0 s"))))
        raise RuntimeError(f"fit did not finish in {limit:.0f} s")

    monkeypatch.setattr(methods, "svpgs", stopped)
    _results(tmp_path, {("c", "sparse_h0.05_s0", "ridge"): 0.25})
    contest.fit_one(tmp_path / "c", "svpgs", "sparse_h0.05_s0", 60.0, SimpleNamespace(sha="a", python_version="3.12.0"), tmp_path)
    header, ridge, ours = (line.split("\t") for line in contest.rows([tmp_path / "c"], tmp_path, ["svpgs", "ridge"], ["*"]).splitlines())
    ridge, ours = dict(zip(header, ridge, strict=True)), dict(zip(header, ours, strict=True))
    assert (ours["note"], ours["seconds"], ours["seconds_whole"], ours["seconds_data"], ours["open_gain"]) == ("stopped at the time limit", "", "60.0", "40.0", "")
    assert {ridge[name] for name in profile_log.ROW} == {""}
    assert (tmp_path / "c/sparse_h0.05_s0/svpgs.log").read_text().endswith("timing: stage0 40.0 s\n")
    with np.load(tmp_path / "c/sparse_h0.05_s0/svpgs.model.npz") as kept:
        assert kept["noise_variance"].tolist() == [2.0]


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="the contest shares out cores as Linux does")
def test_an_unread_fit_keeps_its_scores_and_calculates_no_accuracy(tmp_path, monkeypatch, capsys):
    def measures(cohort, target):
        raise AssertionError("an accuracy was calculated")

    monkeypatch.setattr(methods, "run_method", lambda *_: ({"seconds": 2.0, "peak_gb": 1.0}, {"score": np.arange(3.0)}))
    monkeypatch.setattr(contest, "measures", measures)
    contest.fit_one(tmp_path / "c", "elastic", "trait000", 60.0, None, tmp_path, unread=True)
    assert capsys.readouterr().out == "c trait000 elastic: seconds 2.0000, peak_gb 1.0000\n"
    with np.load(tmp_path / "c/trait000/elastic.npz") as stored:
        np.testing.assert_array_equal(stored["score"], np.arange(3.0))


def test_a_block_cap_that_changes_nothing_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="a cap of 512 changes nothing"):
        run_commit.whole(tmp_path, tmp_path, "10", "512", "all", "quantitative")


@pytest.mark.parametrize(("rarest", "told"), [(0.02, False), (0.002, True)])
def test_megaprs_keeps_the_records_that_it_is_given(monkeypatch: pytest.MonkeyPatch, rarest: float, told: bool) -> None:
    """LDAK's own frequency filter goes only where a caller hands over records that are rarer than its default."""
    rng, people, count, commands = np.random.default_rng(3), 2_000, 6, []
    dosages = rng.binomial(2, np.array([rarest, 0.1, 0.2, 0.3, 0.4, 0.5])[:, None], (count, people)).astype(np.uint8)
    dosages[0] = 0
    dosages[0, : round(2 * rarest * people)] = 1

    def run(folder: Path, *command: object) -> None:
        commands.append(command)
        (folder / "fit.effects").write_text("Predictor A1 A2 Centre Effect\n" + "".join(f"v{row} A C 0 1\n" for row in range(count)))

    monkeypatch.setattr(rivals, "run", run)
    monkeypatch.setattr(rivals, "finish", lambda *processes: None)
    records = {"position": 1_000 * np.arange(1, count + 1), "chromosome": np.ones(count, dtype=int), "centimorgans": 0.01 * np.arange(count)}
    means, effects = rivals.mega(lambda rows: dosages[rows] * np.uint8(127), records, rng.normal(size=(people, 1)), rng.normal(size=people), 1, annotated=False)
    assert ("--min-maf" in commands[0]) is told and commands[0][1] == "--calc-cors"
    np.testing.assert_allclose(means, dosages.mean(axis=1))
    assert np.all(effects > 0)


def test_a_method_multiplies_on_the_cores_that_its_row_names(tmp_path, monkeypatch):
    def measured(command, log, folder, environment, limit):
        np.savez(command[-2], genetic_mean=np.array([float(environment[name]) for name in methods.THREADS]))
        return {"seconds": 1.0, "peak_gb": 1.0}, ""

    for name in methods.THREADS:
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(compare_commits, "measured", measured)
    assert methods.run_method("ridge", "trait", tmp_path, tmp_path, 6, None)[1]["genetic_mean"].tolist() == [6.0, 6.0, 6.0]
    # A program of which many processes run side by side has one thread in each.
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "6")
    shown = tmp_path / "shown"
    rivals.finish(rivals.run(tmp_path, sys.executable, "-c", f"import os, pathlib; pathlib.Path({str(shown)!r}).write_text(' '.join(os.environ[name] for name in {methods.THREADS!r}))"))
    assert shown.read_text() == "1 1 1"


def test_a_result_file_is_put_in_place_whole(tmp_path):
    def broken_off(path):
        path.write_text("{")
        raise RuntimeError

    contest.put(tmp_path / "method.json", lambda path: path.write_text("{}"))
    with pytest.raises(RuntimeError):
        contest.put(tmp_path / "method.json", broken_off)
    assert [(path.name, path.read_text()) for path in tmp_path.iterdir()] == [("method.json", "{}")]


def test_every_fit_has_a_row_and_a_failed_one_says_why(tmp_path):
    _results(tmp_path, {("c", "sparse_h0.05_s0", "svpgs"): 0.25, ("c", "sparse_h0.05_s0", "gmrm"): None, ("c.no_svs", "sparse_h0.05_s0", "ldpred2"): 0.09}, seconds=7.0)
    header, *lines = (line.split("\t") for line in contest.rows([tmp_path / "c", tmp_path / "c.no_svs"], tmp_path, list(contest.TOOLS), ["*"]).splitlines())
    failed, ours, without = (dict(zip(header, line, strict=True)) for line in lines)
    assert (failed["method"], failed["r2"], failed["note"]) == ("gmrm", "", "failed: no")
    assert (ours["scenario"], ours["heritability"], ours["seed"], ours["records"], ours["r2"], ours["converged"], ours["seconds"], ours["note"]) == ("sparse", "0.05", "0", "6", "0.25", "yes", "7", "")
    assert (without["variants"], without["tool"], without["r2"]) == ("without SVs", "bigsnpr 1.12.21", "0.09")
    _results(tmp_path, {("gene", "expression_s3", "svpgs"): 0.25})
    assert contest.rows([tmp_path / "gene"], tmp_path, ["svpgs"], ["*"]).splitlines()[1].startswith("gene\t\t3\t")


def test_the_pooled_table_is_that_of_the_contests_table(tmp_path):
    values = {("c", f"{scenario}_h0.05_s{seed}", method): 0.1 * seed + 0.01 * seed**2 * (method == "ridge") for scenario in contest.CONTEST for seed in range(5) for method in ("svpgs", "ridge")}
    _results(tmp_path, {**values, ("c", "sparse_h0.05_s3", "ridge"): None})
    (tmp_path / "fits.tsv").write_text(contest.rows([tmp_path / "c"], tmp_path, ["svpgs", "ridge"], ["*"]) + "\n")
    tables = contest.tables(tmp_path)
    _, line = tables["pooled.tsv"].splitlines()
    assert line.split("\t")[:6] == ["ridge", "svpgs", "r2", "10", "49", "50"] and line.endswith("ridge has no score in 1 fits")
    sparse = _verdicts(tables)["sparse", "r2"]  # ridge has a score on 3 of 5: seed 0's is the same for everyone
    assert (sparse["best_other"], sparse["svpgs_is"], sparse["verdict"], sparse["without_a_score"], sparse["did_not_run_properly"]) == ("", "level", "open", "ridge:2 svpgs:1", "ridge")
    mean, low, high = line.split("\t")[6:9]
    assert f"{mean} ({low} to {high})" in contest.table([tmp_path / "c"], tmp_path, ["svpgs", "ridge"], ["*"])


def test_a_row_sets_the_variance_a_fit_expects_beside_the_true_one(tmp_path):
    _results(tmp_path, {("c", "sparse_h0.05_s0", "svpgs"): 0.25, ("c", "sparse_h0.05_s0", "ridge"): 0.25})
    scores = dict(np.load(tmp_path / "c/sparse_h0.05_s0/svpgs.npz"))
    np.savez(tmp_path / "c/sparse_h0.05_s0/svpgs.npz", **{**scores, "genetic_mean": 0.5 * scores["genetic_mean"], "genetic_variance": np.array([0.1, 0.2, 0.3, 0.4])})
    header, ridge, ours = (line.split("\t") for line in contest.rows([tmp_path / "c"], tmp_path, ["svpgs", "ridge"], ["*"]).splitlines())
    ours, ridge = dict(zip(header, ours)), dict(zip(header, ridge))
    assert float(ours["learned_variance"]) == pytest.approx(0.25 * scores["genetic_mean"].var() + 0.25) and float(ours["true_variance"]) == 1.0
    assert ridge["learned_variance"] == ridge["true_variance"] == ""


def test_a_scenario_is_won_against_every_method_that_ran_properly_and_lost_to_one(tmp_path):
    ours = {("c", f"{scenario}_h0.05_s{seed}", "svpgs"): 0.5 + 0.01 * seed for scenario in ("sparse", "classes", "wrong", "annotated") for seed in range(5)}
    gaps = {"sparse": {"ridge": -0.1, "ldpred2": -0.2}, "classes": {"ridge": -0.1, "ldpred2": 0.1}, "wrong": {"ridge": -0.1, "ldpred2": 0.3}, "annotated": {"ridge": -0.1}}
    others = {("c", f"{scenario}_h0.05_s{seed}", name): 0.5 + 0.01 * seed + gap + 0.001 * seed for scenario, methods_ in gaps.items() for name, gap in methods_.items() for seed in range(5)}
    failed = {("c", f"wrong_h0.05_s{seed}", "ldpred2"): None for seed in (0, 1)}  # ahead where it ran, but it ran on 3 of 5
    _results(tmp_path, {**ours, **others, **failed, ("c", "annotated_h0.05_s4", "svpgs"): None})
    (tmp_path / "fits.tsv").write_text(contest.rows([tmp_path / "c"], tmp_path, ["svpgs", "ridge", "ldpred2"], ["*"]) + "\n")
    assert {scenario: (row["best_other"], row["svpgs_is"], row["did_not_run_properly"]) for (scenario, _), row in _verdicts(contest.tables(tmp_path)).items()} == {
        "sparse": ("ridge", "ahead", ""), "classes": ("ldpred2", "behind", ""), "wrong": ("ridge", "ahead", "ldpred2"), "annotated": ("ridge", "behind", "")}


def test_the_case_shares_are_judged_together_with_one_value_for_each_seed(tmp_path):
    values = {}
    for share, gap in (("0.5", 0.03), ("1", -0.01), ("2", -0.01), ("5", -0.01)):  # ridge ahead with the fewest cases and level over all
        for seed in range(300, 304):
            values |= {("c", f"sparse_binary_{share}_h0.05_s{seed}", "svpgs"): 0.4 + 0.001 * seed % 0.01, ("c", f"sparse_binary_{share}_h0.05_s{seed}", "ridge"): 0.4 + 0.001 * seed % 0.01 + gap + 0.001 * (seed % 2)}
    values["c", "sparse_binary_5_h0.05_s300", "svpgs"] = 0.0
    _results(tmp_path, values)
    (tmp_path / "fits.tsv").write_text(contest.rows([tmp_path / "c"], tmp_path, ["svpgs", "ridge"], ["*"]) + "\n")
    made = contest.tables(tmp_path)
    verdicts = _verdicts(made)
    assert (verdicts["sparse_binary_0.5", "r2"]["verdict"], verdicts["sparse_binary_1", "r2"]["verdict"], verdicts["sparse_binary_5", "r2"]["nothing_but_ridge_found"]) == ("failed", "passed", "1")
    together = verdicts["sparse_binary, all case shares", "r2"]
    assert (together["traits"], together["best_other"], together["verdict"], together["without_a_score"]) == ("16", "ridge", "open", "svpgs:1") and "pooled.tsv" not in made
    differences = [np.mean([values["c", f"sparse_binary_{share}_h0.05_s{seed}", "ridge"] - values["c", f"sparse_binary_{share}_h0.05_s{seed}", "svpgs"] for share in ("0.5", "1", "2", "5")]) for seed in range(300, 304)]
    assert float(together["difference"]) == pytest.approx(np.mean(differences), abs=1e-4)


def test_a_yes_no_trait_is_lost_by_a_score_of_the_wrong_size(tmp_path):
    def lines(slope, saved):
        for seed in range(300, 304):
            for method, own_slope, own_saving in (("svpgs", slope, saved), ("ridge", 1.1, 0.0050)):
                yield f"sparse_binary_1\t0.05\t{seed}\tall\t{method}\t{0.4 + 0.001 * seed % 0.01}\t{own_saving + 0.0001 * (seed % 2)}\t{0.5 if seed > 300 else size}\t{own_slope + 0.01 * (seed % 2)}"

    for slope, saved, size, expected in ((0.95, 0.0050, 0.02, ("passed", "ahead", "level", "")), (0.5, 0.0050, 0.009, ("failed", "behind", "level", "ridge:1 svpgs:1")), (0.95, 0.0040, 0.5, ("failed", "ahead", "behind", ""))):
        header = "scenario\theritability\tseed\tvariants\tmethod\tr2\tlog_loss_saved\tscore_size\texpected_slope"
        (tmp_path / "fits.tsv").write_text("\n".join([header, *lines(slope, saved)]) + "\n")
        verdicts = _verdicts(contest.tables(tmp_path))
        assert (verdicts["sparse_binary_1", "r2"]["verdict"], verdicts["sparse_binary_1", "slope"]["svpgs_is"], verdicts["sparse_binary_1", "log loss"]["svpgs_is"], verdicts["sparse_binary_1", "r2"]["without_a_score"]) == expected


def test_the_logistic_ridge_is_at_the_top_of_its_penalized_likelihood(capsys):
    rng = np.random.default_rng(3)
    codes = 127 * rng.binomial(2, 0.3, size=(80, 400)).astype(np.uint8)
    covariates = rng.standard_normal((400, 2))
    dosages = codes / 127.0
    centred = dosages - dosages.mean(axis=1, keepdims=True)
    genetic = rng.normal(0, 0.25, 80) @ centred
    outcome = (rng.random(400) < 1 / (1 + np.exp(2 - 0.5 * covariates[:, 0] - genetic))).astype(float)
    means, effects, intercept = methods.logistic_ridge(codes, covariates, outcome)
    left = outcome - 1 / (1 + np.exp(-(intercept[0] + covariates @ intercept[1:] + effects @ centred)))
    variance = float(capsys.readouterr().out.split()[2]) / np.mean(np.sum(centred**2, axis=0))  # of one effect
    np.testing.assert_allclose(means, dosages.mean(axis=1))
    np.testing.assert_allclose(np.column_stack([np.ones(400), covariates]).T @ left, 0, atol=1e-3)
    np.testing.assert_allclose(effects, variance * (centred @ left), atol=2e-4)
    assert np.corrcoef(effects @ centred, genetic)[0, 1] > 0.7


def test_a_chance_of_exactly_one_has_a_finite_log_loss(tmp_path):
    rng = np.random.default_rng(9)
    score, outcome = rng.normal(size=300), (rng.random(300) < 0.3).astype(float)
    (tmp_path / "trait").mkdir()
    np.savez(tmp_path / "traits.npz", trait=outcome, genetic_trait=score, genetic_risk_trait=np.full(300, 0.3))
    np.savez(tmp_path / "people.npz", training=np.arange(300) < 100, covariates=rng.normal(size=(300, 2)))
    chances = np.full(200, 0.3)
    chances[:2] = 1.0, 0.0
    np.savez(tmp_path / "trait" / "bayesr.npz", genetic_mean=score[100:], predictive_mean=chances)
    found = contest.measures(tmp_path, tmp_path / "trait" / "bayesr.json")
    assert np.isfinite(found["expected_log_loss"]) and found["log_loss_saved"] < 0 and np.isfinite(found["log_density"])


def test_the_interval_of_a_score_holds_the_true_value_as_often_as_its_variance_allows(tmp_path):
    rng = np.random.default_rng(12)
    score, covariates = rng.normal(size=20000), rng.normal(size=(20000, 2))
    genetic = score + 0.5 * rng.normal(size=20000)
    (tmp_path / "trait").mkdir()
    np.savez(tmp_path / "traits.npz", trait=genetic + covariates[:, 0] + rng.normal(size=20000), genetic_trait=genetic)
    np.savez(tmp_path / "people.npz", training=np.arange(20000) < 100, covariates=covariates)
    for deviation, share in ((0.5, 0.9), (0.25, 0.589)):  # half the deviation: 0.82 instead of 1.64 of them
        np.savez(tmp_path / "trait" / "svpgs.npz", genetic_mean=score[100:], genetic_variance=np.full(19900, deviation**2))
        found = contest.measures(tmp_path, tmp_path / "trait" / "svpgs.json")
        assert found["in_interval"] == pytest.approx(share, abs=0.015) and found["true_slope"] == pytest.approx(1.0, abs=0.02)


def test_a_yes_no_score_is_measured_against_the_true_risk():
    rng = np.random.default_rng(5)
    covariates, genetic = rng.standard_normal((20000, 1)), 0.7 * rng.standard_normal(20000)
    risk = 1 / (1 + np.exp(4 - 0.3 * covariates[:, 0] - genetic))
    alone = np.full(20000, np.log(risk.mean() / (1 - risk.mean())))
    found = contest.against_the_risk(risk, covariates, {"genetic_mean": genetic / 2, "genetic_variance": np.full(20000, 0.35**2), "predictive_mean": 1 / (1 + np.exp(3 - genetic / 2))}, alone)
    assert found["score_size"] == pytest.approx(0.5) and found["in_interval"] == pytest.approx(0.9, abs=0.01)
    assert found["expected_slope"] == pytest.approx(2.0, rel=1e-3)
    drawn = [compare_commits.auc_components((rng.random(20000) < risk).astype(float), compare_commits.score_beyond(covariates, genetic)).auc for _ in range(20)]
    assert found["expected_auc"] == pytest.approx(np.mean(drawn), abs=4 * np.std(drawn) / np.sqrt(20))
    nothing = contest.against_the_risk(risk, covariates, {"genetic_mean": np.zeros(20000), "predictive_mean": np.full(20000, risk.mean())}, alone)
    mean = risk.mean()
    assert nothing["expected_auc"] == 0.5 and "expected_slope" not in nothing and nothing["score_size"] == 0 and nothing["log_loss_saved"] == pytest.approx(0, abs=1e-12)
    assert nothing["expected_log_loss"] == pytest.approx(-(mean * np.log(mean) + (1 - mean) * np.log(1 - mean)))


def test_a_fits_time_is_split_over_its_finished_rounds():
    phases = ("stage0 40.0 s", "curvature_form 30.0 s factor=12.0 columns=3", "eb_iteration 50.0 s round=1 solve=15.0 other=35.0", "eb_iteration 10.4 s round=2 solve=8.0 other=2.4",
              "curvature_form 99.0 s factor=98.0 columns=3")  # the third round never ended
    log = "\n".join(f"[2026-01-01 00:0{minute}:00 | {minute}m0s | peak {2048 + minute} MB | 900 MB] timing: {phase}" for minute, phase in enumerate(phases))
    assert speed.timed(log) == {
        "searches": "0", "rounds": "2", "seconds_stage0": "40", "seconds_rounds": "60", "seconds_curvature": "30", "seconds_factor": "12", "seconds_means": "23", "seconds_rest": "7",
        "seconds_after": "60", "seconds_whole": "280", "round_seconds": "50,10", "peak_gb": "2.0",
    }
    empty = speed.timed("nothing was logged")
    assert empty["seconds_stage0"] == empty["seconds_after"] == empty["seconds_whole"] == empty["peak_gb"] == ""


def test_the_slope_of_a_yes_no_trait_is_the_genetic_scores_and_not_the_covariates(tmp_path):
    rng = np.random.default_rng(6)
    covariates, genetic = rng.standard_normal((40000, 1)), 0.5 * rng.standard_normal(40000)
    outcome = (rng.random(40000) < 1 / (1 + np.exp(1 - covariates[:, 0] - genetic))).astype(float)
    np.savez(tmp_path / "people.npz", training=np.zeros(40000, dtype=bool), covariates=covariates)
    np.savez(tmp_path / "traits.npz", trait=outcome, genetic_trait=genetic)
    (tmp_path / "out/trait").mkdir(parents=True)
    for score, slope in ((genetic / 4, 4.0), (np.zeros(40000), None)):
        np.savez(tmp_path / "out/trait/ridge.npz", genetic_mean=score, predictive_mean=1 / (1 + np.exp(1 - covariates[:, 0] - score)))
        (tmp_path / "out/trait/ridge.json").write_text(json.dumps({"seconds": 1.0, "calibration_slope": 0.88}))  # as older files have it
        found = contest.finished(tmp_path, tmp_path / "out/trait/ridge.json")
        assert "calibration_slope" not in found if slope is None else found["calibration_slope"] == pytest.approx(slope, rel=0.1)


def test_the_versions_in_the_rows_are_those_the_installers_pin():
    installed = "".join((compare_commits.REPOSITORY / "benchmarks" / name).read_text() for name in ("r_environment.sh", "rivals_environment.sh"))
    assert set(contest.TOOLS) == {*methods.METHODS, *methods.rivals()}
    assert all(tool.split()[-1] in installed for tool in contest.TOOLS.values() if tool not in ("SV-PGS", "this repository"))
