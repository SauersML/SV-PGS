"""The benchmarks' simulator, metrics and other methods' inputs against direct computations."""
import numpy as np
import pytest
from scipy import stats

from benchmarks import compare_commits, methods, simulate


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


def test_ridge_is_the_dense_mixed_model_at_its_heritability(capsys):
    rng = np.random.default_rng(3)
    codes = 127 * rng.binomial(2, 0.4, size=(150, 90)).astype(np.uint8)
    covariates = rng.normal(size=(90, 2))
    outcome = 0.02 * codes[:40].sum(axis=0) / 127 * rng.normal() + covariates[:, 0] + codes[0] / 127 + rng.normal(size=90)
    means, effects = methods.ridge(codes, covariates, outcome)
    heritability = float(capsys.readouterr().out.split()[-1])
    basis = methods.covariate_basis(covariates)
    dosages = codes.T / 127.0
    projected = dosages - basis @ (basis.T @ dosages)
    scale = np.sqrt((projected**2).mean(axis=0))
    standardized = projected / scale
    penalty = 150 * (1 - heritability) / heritability
    direct = np.linalg.solve(standardized.T @ standardized + penalty * np.eye(150), standardized.T @ outcome) / scale
    np.testing.assert_allclose(effects, direct, atol=2e-3 * np.abs(direct).max())
    np.testing.assert_allclose(means, dosages.mean(axis=0), rtol=1e-6)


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
