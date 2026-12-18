"""The benchmarks' simulator, metrics and other methods' inputs against direct computations."""
import json
import os
import signal
import subprocess
import sys

import numpy as np
import pytest
from scipy import stats

from benchmarks import compare_commits, contest, judge, methods, side_by_side, simulate


def test_a_program_that_dies_without_a_word_leaves_its_status_as_the_last_line(tmp_path):
    with pytest.raises(RuntimeError) as died:
        compare_commits.measured([sys.executable, "-c", "import os; os.abort()"], tmp_path / "log", tmp_path, dict(os.environ))
    assert str(died.value).splitlines()[-1] == f"ended with status {-signal.SIGABRT}"


def test_the_auc_counts_ties_as_half():
    covariates, genetic, score = np.zeros((4, 1)), np.array([0.0, 2.0, 1.0, 3.0]), np.array([0.0, 1.0, 1.0, 2.0])
    result = compare_commits.accuracy("binary", np.array([0.0, 1.0, 0.0, 1.0]), genetic, covariates, score, None)
    assert result["auc"] == 0.875


def test_a_score_is_judged_beyond_the_covariates_and_is_negative_where_it_points_the_wrong_way():
    rng = np.random.default_rng(4)
    covariates, known = rng.normal(size=(200_000, 2)), rng.normal(size=200_000)
    truth = 3 + covariates @ [1.0, -2.0] + known + 2 * rng.normal(size=known.size)  # the score's part is a fifth of what the covariates leave
    left, score = judge.beyond(covariates, truth), judge.score_beyond(covariates, 7 + covariates @ [5.0, 5.0] + known)
    assert judge.accuracy(left, score) == pytest.approx((0.2, 1.0), abs=0.01)
    assert judge.accuracy(left, -2 * score) == pytest.approx((-0.2, -0.5), abs=0.01)
    for nothing in (np.full(known.size, 0.1), covariates @ [1.0, 1.0]):
        r2, slope = judge.accuracy(left, judge.score_beyond(covariates, nothing))
        assert r2 == 0.0 and np.isnan(slope)
    with pytest.raises(ValueError, match="for 1 of 200000 people"):
        judge.score_beyond(covariates, np.where(np.arange(known.size) == 5, np.nan, known))


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity") or len(os.sched_getaffinity(0)) < 2, reason="needs two processors")
def test_programs_side_by_side_share_no_processor_and_each_adds_a_whole_line(tmp_path):
    workers, out = side_by_side.Workers(2, 1), tmp_path / "lines.jsonl"
    program = "import os, time; begun = time.monotonic(); time.sleep(0.2); print(os.sched_getaffinity(0), begun, time.monotonic(), os.environ['NUMBA_NUM_THREADS'], sep='|')"

    def one(number):
        with workers.place() as place:
            mine, begun, ended, threads = subprocess.run([sys.executable, "-c", program], capture_output=True, check=True, **place).stdout.strip().split("|")
        side_by_side.add(out, {"number": number, "on": mine, "begun": float(begun), "ended": float(ended), "threads": threads})

    workers.each(one, range(6))
    with out.open("a") as handle:
        handle.write('{"number": 6, "on"')  # another run is still at it
    lines = side_by_side.read(out)
    assert sorted(line["number"] for line in lines) == list(range(6)) and {line["threads"] for line in lines} == {"1"}
    assert len({line["on"] for line in lines}) == 2
    for first in lines:
        for second in lines:
            if first["number"] < second["number"] and first["on"] == second["on"]:
                assert first["ended"] <= second["begun"] or second["ended"] <= first["begun"]
    with pytest.raises(SystemExit, match="processors each need"):
        side_by_side.Workers(len(os.sched_getaffinity(0)) + 1, 1)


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
    assert all(each["score_rms_change_sd"] == 0.0 and each["gains"] == {"trait_r2": 0.0, "genetic_r2": 0.0} for each in result["differences"].values())
    assert "FAULT" not in capsys.readouterr().out
    result, rows = compared(_Stub("new"), _Stub("bad", ending))
    bad = [f"cohort quantitative bad {route} repeat {repeat}" for repeat in (1, 2) for route in (("band",) if ending in ("no route", "another route") else ("band", "samples"))]
    assert sorted(result["faults"]) == sorted(row["fault"] for row in rows if "fault" in row) == sorted(bad)
    assert list(result["runs"]) == ["new band", "new samples", *(["bad samples"] if ending in ("no route", "another route") else [])]
    assert capsys.readouterr().out.count("FAULT") == len(bad)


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
    assert left.var() < 0.8 * judge.beyond(covariates, outcome).var()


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


def test_every_fit_has_a_row_and_a_failed_one_says_why(tmp_path):
    _results(tmp_path, {("c", "sparse_h0.05_s0", "svpgs"): 0.25, ("c", "sparse_h0.05_s0", "gmrm"): None, ("c.no_svs", "sparse_h0.05_s0", "ldpred2"): 0.09}, seconds=7.0)
    header, *lines = (line.split("\t") for line in contest.rows([tmp_path / "c", tmp_path / "c.no_svs"], tmp_path, list(contest.TOOLS), ["*"]).splitlines())
    failed, ours, without = (dict(zip(header, line, strict=True)) for line in lines)
    assert (failed["method"], failed["r2"], failed["note"]) == ("gmrm", "", "failed: no")
    assert (ours["scenario"], ours["heritability"], ours["seed"], ours["records"], ours["r2"], ours["converged"], ours["seconds"], ours["note"]) == ("sparse", "0.05", "0", "6", "0.25", "yes", "7", "")
    assert (without["variants"], without["tool"], without["r2"]) == ("without SVs", "bigsnpr 1.12.21", "0.09")
    _results(tmp_path, {("gene", "expression_s3", "svpgs"): 0.25})
    assert contest.rows([tmp_path / "gene"], tmp_path, ["svpgs"], ["*"]).splitlines()[1].startswith("gene\t\t3\t")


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
    np.testing.assert_allclose(np.column_stack([np.ones(400), covariates]).T @ left, 0, atol=0.05)
    np.testing.assert_allclose(effects, variance * (centred @ left), atol=2e-3)  # what a step that gains 1e-5 may leave
    assert np.corrcoef(effects @ centred, genetic)[0, 1] > 0.7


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
    drawn = [compare_commits.auc_components((rng.random(20000) < risk).astype(float), judge.score_beyond(covariates, genetic)).auc for _ in range(20)]
    assert found["expected_auc"] == pytest.approx(np.mean(drawn), abs=4 * np.std(drawn) / np.sqrt(20))
    nothing = contest.against_the_risk(risk, covariates, {"genetic_mean": np.zeros(20000), "predictive_mean": np.full(20000, risk.mean())}, alone)
    mean = risk.mean()
    assert nothing["expected_auc"] == 0.5 and "expected_slope" not in nothing and nothing["score_size"] == 0 and nothing["log_loss_saved"] == pytest.approx(0, abs=1e-12)
    assert nothing["expected_log_loss"] == pytest.approx(-(mean * np.log(mean) + (1 - mean) * np.log(1 - mean)))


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
