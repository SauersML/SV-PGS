"""The bench-sim SV-PGS submission (full-data route) and the truth measurement arm, on a small synthetic cohort."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.bench_sim import harness, measurement_truth

SUBMISSION = Path(__file__).resolve().parents[1] / "benchmarks" / "bench_sim" / "submissions" / "svpgs_full.py"


def _cohort(rng: np.random.Generator, n_var: int, n_samples: int):
    frequency = rng.uniform(0.05, 0.5, n_var)
    genotype = (rng.uniform(size=(n_var, n_samples)) < frequency[:, None]).astype(np.uint8) + (rng.uniform(size=(n_var, n_samples)) < frequency[:, None]).astype(np.uint8)
    observed = genotype * np.uint8(127)
    cls = rng.choice(4, size=n_var, p=(0.7, 0.1, 0.1, 0.1)).astype(np.int64)
    len_change = np.where(cls == 0, 0, rng.choice([-50, 0, 50], size=n_var))
    variants = {
        "pos": np.sort(rng.choice(10**6, size=n_var, replace=False)).astype(np.int64),
        "cm": np.linspace(0.0, 1.0, n_var),
        "cls": cls,
        "len_change": len_change,
        "ref_len": np.ones(n_var, dtype=np.int64),
        "alt_len": np.ones(n_var, dtype=np.int64),
        "imputation_info": np.where(cls >= 2, 0.8, np.nan),
        "in_gene": (rng.random(n_var) < 0.3).astype(np.float64),
        "in_exon": (rng.random(n_var) < 0.1).astype(np.float64),
        "in_repeat": (rng.random(n_var) < 0.2).astype(np.float64),
        "repeat_locus": np.where(cls == 2, np.arange(n_var) // 8, -1),
        "log_tss_distance": rng.normal(9.0, 2.0, n_var),
        "log_sv_length": np.where(cls == 3, rng.normal(5.0, 1.0, n_var), 0.0),
        "class_names": np.array(["SNV", "INDEL", "TR", "SV"]),
    }
    return observed, variants


def test_the_submission_certifies_its_synthetic_fit(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    rng = np.random.default_rng(3)
    n_var, n_train, n_test = 60, 240, 80
    observed, variants = _cohort(rng, n_var, n_train + n_test)
    effects = np.zeros(n_var)
    effects[rng.choice(n_var, 6, replace=False)] = rng.normal(0.0, 0.4, 6)
    genetic = effects @ (observed / 127.0)
    covariates = rng.normal(size=(n_train + n_test, 3))
    phenotype = genetic + covariates @ np.array([0.3, -0.2, 0.1]) + rng.normal(0.0, 1.0, n_train + n_test)
    columns = np.arange(n_train + n_test)
    records = np.arange(n_var)
    train = harness.TrainData(
        variants=variants, covariates=covariates[:n_train], covariate_names=("a", "b", "c"), phenotype=phenotype[:n_train],
        trait_type="quantitative", prevalence=None, cores=1,
        _observed=observed, _columns=columns[:n_train], _records=records,
    )
    test = harness.ScoreData(
        variants=variants, covariates=covariates[n_train:], covariate_names=("a", "b", "c"),
        _observed=observed, _columns=columns[n_train:], _records=records,
    )
    module = harness.load_method(SUBMISSION)
    model = module.fit(train)
    assert model.acceptance["accepted"]
    prediction = model.score(test)
    assert set(prediction) == {"total", "structural"}
    assert prediction["total"].shape == (n_test,) and np.all(np.isfinite(prediction["total"]))
    assert np.all(np.isfinite(prediction["structural"]))
    assert model.scoring.store_rows.size > 0
    # the store came and went under TMPDIR
    assert not any(path.name.startswith("svpgs_full_") for path in tmp_path.iterdir())
    # the structural part is the score of the TR and SV records alone: on an SNV-only submission it is zero
    if not np.any(np.asarray(variants["cls"])[model.order[model.scoring.store_rows]] >= 2):
        assert np.all(prediction["structural"] == 0.0)


def test_scenarios_fitted_together_match_their_separate_fits(tmp_path: Path, monkeypatch) -> None:
    from dataclasses import replace

    monkeypatch.setenv("TMPDIR", str(tmp_path))
    rng = np.random.default_rng(5)
    n_var, n_train, n_test = 60, 240, 80
    observed, variants = _cohort(rng, n_var, n_train + n_test)
    covariates = rng.normal(size=(n_train + n_test, 3))
    phenotypes = []
    for _scenario in range(3):
        effects = np.zeros(n_var)
        effects[rng.choice(n_var, 6, replace=False)] = rng.normal(0.0, 0.4, 6)
        phenotypes.append(effects @ (observed / 127.0) + covariates @ np.array([0.3, -0.2, 0.1]) + rng.normal(0.0, 1.0, n_train + n_test))
    phenotypes = np.column_stack(phenotypes)
    columns, records = np.arange(n_train + n_test), np.arange(n_var)

    def train_view(phenotype):
        return harness.TrainData(
            variants=variants, covariates=covariates[:n_train], covariate_names=("a", "b", "c"), phenotype=phenotype[:n_train],
            trait_type="quantitative", prevalence=None, cores=1,
            _observed=observed, _columns=columns[:n_train], _records=records,
        )

    test = harness.ScoreData(
        variants=variants, covariates=covariates[n_train:], covariate_names=("a", "b", "c"),
        _observed=observed, _columns=columns[n_train:], _records=records,
    )
    module = harness.load_method(SUBMISSION)
    together = module.fit_phenotypes(train_view(phenotypes[:, 0]), phenotypes[:n_train])
    assert len(together) == 3 and all(model.acceptance["accepted"] for model in together)
    for index, model in enumerate(together):
        alone = module.fit(train_view(phenotypes[:, index])).score(test)["total"]
        joint = model.score(test)["total"]
        assert np.corrcoef(alone, joint)[0, 1] > 0.99
        assert np.allclose(joint, alone, rtol=0.05, atol=0.05 * np.std(alone))

    # One model's fatal note leaves its peers certified: an uncertified model is scored with its codes, a failed one refused.
    original_fit = module.fit_model.fit_models

    def noted_models(**kwargs):
        fitted = original_fit(**kwargs)
        certificate = replace(fitted.certificate, refusals=("model 1: lattice check unresolved (regression fixture)",
                                                            "model 2: the fit failed: regression fixture"))
        return replace(fitted, certificate=certificate)

    monkeypatch.setattr(module.fit_model, "fit_models", noted_models)
    outcomes = module.fit_phenotypes(train_view(phenotypes[:, 0]), phenotypes[:n_train])
    verdict = outcomes[1].acceptance
    assert not verdict["accepted"] and "quadrature_unresolved" in {issue["code"] for issue in verdict["issues"]}
    assert np.all(np.isfinite(outcomes[1].score(test)["total"]))
    assert isinstance(outcomes[2], ValueError) and "fit_failed" in str(outcomes[2])
    assert outcomes[0].acceptance["accepted"]


def test_the_truth_arm_is_the_true_genotypes_in_code_units(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    truth = rng.integers(0, 3, size=(50, 12)).astype(np.uint8)
    np.save(tmp_path / "truth_G.npy", truth)
    measurement_truth.write_truth_arm(tmp_path)
    observed = np.load(tmp_path / "observed_truth.npy")
    assert observed.dtype == np.uint8 and np.array_equal(observed, truth * np.uint8(127))
    imputation = np.load(tmp_path / "imputation_truth.npz")
    assert np.all(imputation["info"] == 1.0) and np.all(imputation["realized_r2"] == 1.0)
    assert harness.ARMS["truth"] == ("observed_truth.npy", "imputation_truth.npz", "true genotypes")


def test_store_statistics_preserve_maximum_codes_and_totals_above_uint32(tmp_path):
    codes, variants = _cohort(np.random.default_rng(31), 4, 70_000)
    codes[0] = 254
    codes[1] = 0
    codes[2] = 127
    train = SimpleNamespace(n_samples=codes.shape[1], n_variants=codes.shape[0], variants=variants,
                            codes=lambda rows: codes[rows])
    module = harness.load_method(SUBMISSION)
    order = module.build_store(train, tmp_path / "store")
    with module.DosageStore.open(tmp_path / "store") as store:
        exact = codes[order].astype(np.uint64)
        np.testing.assert_array_equal(store.variant_table.sum_code, exact.sum(axis=1))
        np.testing.assert_array_equal(store.variant_table.sum_code2, (exact * exact).sum(axis=1))
        assert store.variant_table.sum_code2.max() > np.iinfo(np.uint32).max
