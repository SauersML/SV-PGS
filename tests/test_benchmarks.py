"""The benchmarks' simulator and metrics against direct computations."""
import json

import numpy as np
import pytest
from scipy import stats

from benchmarks import compare_commits, simulate


def test_the_auc_counts_ties_as_half():
    covariates, genetic, score = np.zeros((4, 1)), np.array([0.0, 2.0, 1.0, 3.0]), np.array([0.0, 1.0, 1.0, 2.0])
    result = compare_commits.accuracy("binary", np.array([0.0, 1.0, 0.0, 1.0]), genetic, covariates, score, None)
    assert result["auc"] == 0.875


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
    bad = [f"cohort quantitative bad {route} repeat {repeat}" for repeat in (1, 2) for route in (("band",) if ending == "another route" else ("band", "samples"))]
    assert sorted(result["faults"]) == sorted(row["fault"] for row in rows if "fault" in row) == sorted(bad)
    assert list(result["runs"]) == ["new band", "new samples", *(["bad samples"] if ending == "another route" else [])]
    assert capsys.readouterr().out.count("FAULT") == len(bad)


def test_a_step_past_its_time_limit_is_reported_as_unfinished(tmp_path):
    with pytest.raises(compare_commits.Unfinished, match="did not finish in 1 s.*\n.*begun"):
        compare_commits.measured(["sh", "-c", "echo begun; exec sleep 20"], tmp_path / "log", tmp_path, {"PATH": "/bin:/usr/bin"}, 1.0)
    with pytest.raises(RuntimeError, match="ended with status 3"):
        compare_commits.measured(["sh", "-c", "exit 3"], tmp_path / "log", tmp_path, {"PATH": "/bin:/usr/bin"}, 10.0)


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
