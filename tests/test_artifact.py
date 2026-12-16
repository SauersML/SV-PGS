"""The fitted-model artifact: an exact round trip, strict loading, atomic writes, and scoring from the store."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sv_pgs.artifact import (
    CERTIFICATE_STATUS,
    MODEL_FORMAT,
    FittedModel,
    NonFinitePredictions,
    Provenance,
    cohort_digest,
    code_digest,
    load_model,
    model_part,
    model_subset,
    named_digest,
    offset_digest,
    predict,
    predict_models,
    save_model,
    sites_digest,
    store_digest,
    write_predictions,
)
from sv_pgs.binary_likelihood import posterior_predictive_probability
from sv_pgs.cli import main
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.config import TraitType, VariantClass
from sv_pgs.data import InputError
from sv_pgs.dosage_store import MANIFEST_FILE, VARIANT_CLASSES, DosageStore, open_column, sites_md5
from sv_pgs.fast_scoring import ScoringModel
from sv_pgs.fit_model import certificate_parts
from sv_pgs.full_data_fit import FitCertificate
from sv_pgs.model_acceptance import ENDING_TERMS
from sv_pgs.scale_mixture_ep import MixtureHyperparameters
from tests.test_dosage_store import _write_store
from tests.test_fit_model import _certificate

_SAMPLES = 40
_VARIANTS = 30
_DRAWS = 5
_COVARIATES = 2


def _budget() -> ComputeBudget:
    return ComputeBudget(
        device_kind="cpu", device_ids=(), device_names=(), device_bytes=(), device_compute_capabilities=(), host_bytes=1 << 28, cpu_threads=1
    )


def _scoring(generator: np.random.Generator, trait_type: TraitType, rows: np.ndarray) -> ScoringModel:
    alpha = generator.normal(size=_COVARIATES + 1)
    return ScoringModel(
        store_rows=rows,
        signed_means=generator.normal(size=rows.shape[0]),
        signed_scales=generator.uniform(10.0, 60.0, size=rows.shape[0]),
        coefficients=generator.normal(size=rows.shape[0]),
        posterior_draws=generator.normal(size=(rows.shape[0], _DRAWS)),
        alpha=alpha,
        covariate_draws=np.repeat(alpha[:, None], _DRAWS, axis=1),
        covariate_covariance=np.zeros((alpha.size, alpha.size)),
        trait_type=trait_type,
        predictive_intercept_shift=float(generator.normal()) if trait_type == TraitType.BINARY else 0.0,
    )


def _model(generator: np.random.Generator, store_root: Path) -> FittedModel:
    rows_quantitative = np.sort(generator.choice(_VARIANTS, size=20, replace=False)).astype(np.int64)
    rows_binary = np.sort(generator.choice(_VARIANTS, size=12, replace=False)).astype(np.int64)
    binary = _scoring(generator, TraitType.BINARY, rows_binary)
    return FittedModel(
        model_names=("ldl/fold0", "t2d/fold0"),
        covariate_names=("age", "t2d:sex=female"),
        covariate_columns=np.array([[True, False], [True, True]]),
        scoring=(
            replace(_scoring(generator, TraitType.QUANTITATIVE, rows_quantitative), alpha=np.array([0.3, -1.2, 0.0]),
                    covariate_draws=np.repeat(np.array([0.3, -1.2, 0.0])[:, None], _DRAWS, axis=1)),
            binary,
        ),
        noise_variance=np.array([0.7, 1.0]),
        hyperparameters=tuple(
            MixtureHyperparameters(coefficients=generator.normal(size=9), log_smoothing=generator.normal(size=3)) for _model in range(2)
        ),
        certificate={
            "remaining_gain": np.array([0.01, 0.02]),
            "negative_sites": np.array([0, 3]),
            "outer_iterations": np.array([4, 6]),
            "outer_criterion_met": np.array([True, True]),
            "unresolved": np.zeros(2), "budget_unresolved": np.zeros(2), "restored_best": np.zeros(2), "far_field_scale": np.zeros(2),
            "penalty_weights": np.array([3, 3]), "never_tried": np.array([2, 0]), "refused_releases": np.array([1, 0]), "fell": np.zeros(2),
        },
        fit_counts={"refreshes": 3, "passes": 41},
        refusals=("model 1: no damped EP pass keeps the full-data precision positive definite",),
        provenance=Provenance(
            code_digest=code_digest(),
            store_digest=store_digest(store_root),
            sites_digest=sites_digest(store_root),
            cohort_digest=cohort_digest(["b", "a"]),
            offset_digest=offset_digest(np.log(generator.uniform(size=_VARIANTS))),
            problem_digest=named_digest({"cohort": np.array(["a", "b"]), "seed": "5"}),
            prior_digest=named_digest({"nodes": np.linspace(-9.0, 1.0, 11)}),
        ),
    )


@pytest.fixture
def store_root(tmp_path: Path) -> Path:
    generator = np.random.default_rng(5)
    root = tmp_path / "store"
    _write_store(root, [{"chr22": generator.integers(0, 2001, size=(_VARIANTS, _SAMPLES))}])
    return root


def test_a_saved_model_loads_back_exactly(tmp_path: Path, store_root: Path) -> None:
    model = _model(np.random.default_rng(1), store_root)
    save_model(tmp_path / "model", model)
    loaded = load_model(tmp_path / "model")
    assert loaded.model_names == model.model_names
    assert loaded.covariate_names == model.covariate_names
    np.testing.assert_array_equal(loaded.covariate_columns, model.covariate_columns)
    assert loaded.trait_types == model.trait_types
    assert loaded.provenance == model.provenance
    assert loaded.fit_counts == model.fit_counts
    assert loaded.refusals == model.refusals
    np.testing.assert_array_equal(loaded.noise_variance, model.noise_variance)
    for original, restored in zip(model.scoring, loaded.scoring, strict=True):
        for field_name in ("store_rows", "signed_means", "signed_scales", "coefficients", "posterior_draws", "alpha", "covariate_draws", "covariate_covariance"):
            np.testing.assert_array_equal(np.asarray(getattr(restored, field_name)), np.asarray(getattr(original, field_name)))
        assert restored.predictive_intercept_shift == original.predictive_intercept_shift
    for original, restored in zip(model.hyperparameters, loaded.hyperparameters, strict=True):
        np.testing.assert_array_equal(restored.coefficients, original.coefficients)
        np.testing.assert_array_equal(restored.log_smoothing, original.log_smoothing)
    assert sorted(loaded.certificate) == sorted(model.certificate)
    for name, values in model.certificate.items():
        np.testing.assert_array_equal(loaded.certificate[name], values)


def test_a_product_mixture_law_is_saved_as_its_parameters_and_draws_the_same_numbers(tmp_path: Path, store_root: Path) -> None:
    """The mean-field route's draws are a law (``draw_laws.ProductMixtureDraws``): the artifact holds its O(components x
    rows) parameters, never the rows x K draws, and the loaded law draws exactly what the saved one draws."""
    from sv_pgs.draw_laws import ProductMixtureDraws

    model = _model(np.random.default_rng(3), store_root)
    first = model.scoring[0]
    rows, draws = first.store_rows.shape[0], first.draw_count
    generator = np.random.default_rng(5)
    law = ProductMixtureDraws(
        class_index=np.zeros(rows, dtype=np.int64), log_scale=generator.normal(-3.0, 0.5, rows), omega=generator.uniform(50.0, 100.0, (2, rows)),
        log_density=np.log(np.full((1, 7), 1.0 / 7.0)), log_variance_grid=np.linspace(-6.0, 2.0, 7),
        shift=generator.normal(size=(2, rows)), weights=np.array([0.7, 0.3]), key=(11, 12), draw_count=draws,
    )
    model = replace(model, scoring=(replace(first, posterior_draws=law), *model.scoring[1:]))
    save_model(tmp_path / "model", model)
    with np.load(tmp_path / "model" / "arrays.npz") as archive:
        assert not any(archive[name].size >= rows * draws for name in archive.files if name.startswith("scoring/0/draw_law/"))
    loaded = load_model(tmp_path / "model").scoring[0].posterior_draws
    assert isinstance(loaded, ProductMixtureDraws)
    np.testing.assert_array_equal(loaded.tile(0, rows), law.tile(0, rows))


def test_a_model_saved_with_its_first_mode_s_noise_is_corrected_from_its_own_file(
    tmp_path: Path, store_root: Path, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture,
) -> None:
    """Two modes of noise 0.50 and 0.54 at weights 0.6 and 0.4: the mixture's is 0.516, where the first mode's was saved."""
    from sv_pgs.draw_laws import ProductMixtureDraws
    from tools.correct_noise import correct

    generator = np.random.default_rng(13)
    model = _model(generator, store_root)
    first = model.scoring[0]
    rows, noises = first.store_rows.shape[0], np.array([0.50, 0.54])
    law = ProductMixtureDraws(
        class_index=np.zeros(rows, dtype=np.int64), log_scale=generator.normal(-3.0, 0.5, rows), omega=generator.uniform(50.0, 100.0, rows) / noises[:, None],
        log_density=np.log(np.full((1, 7), 1.0 / 7.0)), log_variance_grid=np.linspace(-6.0, 2.0, 7),
        shift=generator.normal(size=(2, rows)), weights=np.array([0.6, 0.4]), key=(11, 12), draw_count=first.draw_count,
    )
    for name, noise in (("right", 0.516), ("old", 0.50)):
        scoring = replace(first, posterior_draws=law, covariate_covariance=noise * np.diag([0.3, 0.2, 0.1]))
        save_model(tmp_path / name, replace(model, noise_variance=np.array([noise, 1.0]), scoring=(scoring, model.scoring[1])))
    metadata = json.loads((tmp_path / "old/model.json").read_text())
    del metadata["noise_variance_of"]
    (tmp_path / "old/model.json").write_text(json.dumps(metadata))
    before = {path.name: path.read_bytes() for path in (tmp_path / "old").iterdir()}
    load_model(tmp_path / "old")
    assert "tools/correct_noise.py" in caplog.text
    caplog.clear()

    correct(tmp_path / "old", tmp_path / "corrected")
    said = capsys.readouterr().out
    assert "ldl/fold0: f = 1.032, noise variance 0.5 -> 0.516" in said and "t2d/fold0: nothing to correct, a binary trait" in said
    assert {path.name: path.read_bytes() for path in (tmp_path / "old").iterdir()} == before
    right, corrected = load_model(tmp_path / "right"), load_model(tmp_path / "corrected")
    assert not caplog.text
    np.testing.assert_allclose(corrected.noise_variance, right.noise_variance, rtol=1e-14)
    np.testing.assert_allclose(corrected.scoring[0].covariate_covariance, right.scoring[0].covariate_covariance, rtol=1e-14)
    people, covariates = np.arange(_SAMPLES), generator.normal(size=(_SAMPLES, _COVARIATES))
    expected, found = (predict(each, DosageStore.open(store_root), people, covariates, _budget()) for each in (right, corrected))
    np.testing.assert_allclose(found.predictive_variance, expected.predictive_variance, rtol=1e-13)
    np.testing.assert_array_equal(found.predictive_mean, expected.predictive_mean)
    for name in ("right", "corrected"):
        with pytest.raises(SystemExit, match="already holds its mixture's noise"):
            correct(tmp_path / name, tmp_path / "again")
    assert not (tmp_path / "again").exists()


def test_a_model_needs_a_well_formed_certificate_with_its_fit_status(tmp_path: Path, store_root: Path) -> None:
    """I12: the leading dimension alone let an empty mapping, a mapping without the fit's status, and an object array
    all pass. The status term is the one ``full_data_fit.FitCertificate`` records for every route."""
    model = _model(np.random.default_rng(9), store_root)
    assert CERTIFICATE_STATUS in {field.name for field in dataclasses.fields(FitCertificate)}
    with pytest.raises(ValueError, match=CERTIFICATE_STATUS):
        replace(model, certificate={})
    with pytest.raises(ValueError, match=CERTIFICATE_STATUS):
        replace(model, certificate={name: values for name, values in model.certificate.items() if name != CERTIFICATE_STATUS})
    with pytest.raises(ValueError, match="numeric or boolean"):
        replace(model, certificate=model.certificate | {"remaining_gain": np.array(["a", "b"])})
    # A padded per-model term keeps its NaN pads: only the kind is checked.
    padded = replace(model, certificate=model.certificate | {"stationarity_steps": np.array([[0.5, np.nan], [0.25, 0.125]])})
    save_model(tmp_path / "model", padded)
    assert np.isnan(load_model(tmp_path / "model").certificate["stationarity_steps"][0, 1])


def test_an_artifact_is_never_written_from_a_certificate_term_the_fit_did_not_record() -> None:
    """I12: ``certified`` defaulted to None and reached ``int(None)``; a term a route leaves unrecorded is now named."""
    certificate = _certificate(2, np.random.default_rng(11))
    assert certificate_parts(certificate, 2).terms[CERTIFICATE_STATUS].shape == (2,)
    with pytest.raises(ValueError, match=CERTIFICATE_STATUS):
        certificate_parts(replace(certificate, **{CERTIFICATE_STATUS: None}), 2)


def test_a_model_saved_before_its_fit_recorded_how_it_ended_is_loaded_and_says_so(
    tmp_path: Path, store_root: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    model, directory = _model(np.random.default_rng(1), store_root), tmp_path / "model"
    save_model(directory, model)
    with np.load(directory / "arrays.npz") as archive:
        arrays = {name: archive[name] for name in archive.files if name.removeprefix("certificate/") not in ENDING_TERMS}
    np.savez(directory / "arrays.npz", **arrays)
    metadata = json.loads((directory / "model.json").read_text())
    metadata |= {
        "arrays": sorted(arrays), "certificate_terms": [name for name in metadata["certificate_terms"] if name not in ENDING_TERMS],
        "arrays_sha256": hashlib.sha256((directory / "arrays.npz").read_bytes()).hexdigest(),
    }
    (directory / "model.json").write_text(json.dumps(metadata))
    loaded = load_model(directory)
    np.testing.assert_array_equal(loaded.scoring[0].coefficients, model.scoring[0].coefficients)
    assert all(np.isnan(loaded.certificate[name]).all() for name in ENDING_TERMS)
    loaded.warn_endings()
    assert caplog.messages == [
        f"{name} converged at the place it reached; its fit did not record which penalty weights it never tried" for name in model.model_names
    ]


def test_a_model_is_never_overwritten(tmp_path: Path, store_root: Path) -> None:
    model = _model(np.random.default_rng(2), store_root)
    save_model(tmp_path / "model", model)
    with pytest.raises(FileExistsError):
        save_model(tmp_path / "model", model)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["model", "store"]


def test_loading_refuses_a_model_that_is_not_exactly_what_was_written(tmp_path: Path, store_root: Path) -> None:
    save_model(tmp_path / "model", _model(np.random.default_rng(3), store_root))
    metadata_path = tmp_path / "model" / "model.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["format"] = "svpgs-model v0"
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="is not a"):
        load_model(tmp_path / "model")
    metadata["format"] = MODEL_FORMAT
    metadata["arrays"] = metadata["arrays"][1:]
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(InputError, match="must hold"):
        load_model(tmp_path / "model")
    # Damaged arrays, and a model whose checksum is gone.
    arrays = tmp_path / "model" / "arrays.npz"
    whole = arrays.read_bytes()
    arrays.write_bytes(whole[:-1] + bytes([whole[-1] ^ 1]))
    with pytest.raises(InputError, match="damaged"):
        load_model(tmp_path / "model")
    del metadata["arrays_sha256"]
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(InputError, match="arrays_sha256"):
        load_model(tmp_path / "model")
    metadata_path.write_text(json.dumps(metadata)[:-1])
    with pytest.raises(InputError, match="model.json is damaged"):
        load_model(tmp_path / "model")
    # So is one that parses but does not hold a model: any key gone, or a value no fit writes.
    save_model(tmp_path / "whole", _model(np.random.default_rng(3), store_root))
    whole_path = tmp_path / "whole" / "model.json"
    whole = json.loads(whole_path.read_text())
    for name in sorted(set(whole) - {"acceptance"}):
        whole_path.write_text(json.dumps({key: value for key, value in whole.items() if key != name}))
        with pytest.raises(InputError, match="whole"):
            load_model(tmp_path / "whole")
    for name, value in (("trait_types", ["quantitative", "ordinal"]), ("trait_types", ["quantitative"]), ("draw_laws", ["dense", "gamma"]),
                        ("model_names", ["one", "one"]), ("model_names", ["one"]), ("provenance", {}), ("arrays", 3)):
        whole_path.write_text(json.dumps(whole | {name: value}))
        with pytest.raises(InputError, match="model.json is damaged"):
            load_model(tmp_path / "whole")
    whole_path.write_text(json.dumps(whole))
    assert load_model(tmp_path / "whole").model_names == tuple(whole["model_names"])
    whole_path.write_text(json.dumps([whole]))
    with pytest.raises(InputError, match="model.json is damaged"):
        load_model(tmp_path / "whole")
    # The command says so in one line, and so it does when the model given is a file.
    for path in (tmp_path / "model", metadata_path):
        assert main(["score", str(path), str(store_root), str(tmp_path / "people.npz"), str(tmp_path / "scores.npz")]) == 1
    save_model(tmp_path / "changed", _model(np.random.default_rng(3), store_root))
    with np.load(tmp_path / "changed" / "arrays.npz") as archive:
        arrays = dict(archive)
    arrays["scoring/0/coefficients"][0] += 0.001
    np.savez(tmp_path / "changed" / "arrays.npz", **arrays)
    with pytest.raises(ValueError, match="checksum"):
        load_model(tmp_path / "changed")


def test_a_model_has_no_effect_of_a_covariate_it_did_not_adjust_for(store_root: Path) -> None:
    model = _model(np.random.default_rng(10), store_root)
    leaking = replace(model.scoring[0], alpha=np.array([0.3, -1.2, 0.4]))
    with pytest.raises(ValueError, match="did not adjust for"):
        replace(model, scoring=(leaking, model.scoring[1]))
    with pytest.raises(ValueError, match="covariate_columns"):
        replace(model, covariate_columns=np.ones((2, 3), dtype=bool))


def test_the_cohort_digest_ignores_order_and_refuses_repeats() -> None:
    assert cohort_digest(["a", "b", "c"]) == cohort_digest(["c", "a", "b"])
    with pytest.raises(ValueError, match="repeats"):
        cohort_digest(["a", "a"])


def test_prediction_equals_the_standardized_scores_read_from_the_store(tmp_path: Path, store_root: Path) -> None:
    generator = np.random.default_rng(4)
    model = _model(generator, store_root)
    store = DosageStore.open(store_root)
    signed = store.read_codes(0, store.n_variants).astype(np.float64) - 127.0
    samples = np.sort(generator.choice(_SAMPLES, size=15, replace=False)).astype(np.int64)
    covariates = generator.normal(size=(samples.shape[0], _COVARIATES))
    prediction = predict(model, store, samples, covariates, _budget())
    for index, scoring in enumerate(model.scoring):
        standardized = (signed[scoring.store_rows][:, samples] - scoring.signed_means[:, None]) / scoring.signed_scales[:, None]
        genetic = standardized.T @ scoring.coefficients
        draw_scores = standardized.T @ np.asarray(scoring.posterior_draws)
        variance = np.mean(np.square(draw_scores - genetic[:, None]), axis=1)
        linear = genetic + scoring.alpha[0] + covariates @ scoring.alpha[1:]
        rounding = np.finfo(np.float64).eps * (np.abs(standardized.T) @ np.abs(scoring.coefficients) + np.abs(linear)) * store.n_variants
        np.testing.assert_allclose(prediction.genetic.means[:, index], genetic, rtol=0.0, atol=float(np.max(rounding)))
        np.testing.assert_allclose(prediction.linear_predictor[:, index], linear, rtol=0.0, atol=float(np.max(rounding)))
        np.testing.assert_allclose(prediction.genetic.variances[:, index], variance, rtol=np.sqrt(np.finfo(np.float64).eps))
        if scoring.trait_type == TraitType.BINARY:
            probability = posterior_predictive_probability(
                prediction.linear_predictor[:, index], prediction.genetic.variances[:, index], scoring.predictive_intercept_shift
            )
            np.testing.assert_array_equal(prediction.predictive_mean[:, index], probability)
            np.testing.assert_array_equal(prediction.predictive_variance[:, index], probability * (1.0 - probability))
        else:
            np.testing.assert_array_equal(prediction.predictive_mean[:, index], prediction.linear_predictor[:, index])
            np.testing.assert_array_equal(
                prediction.predictive_variance[:, index], prediction.genetic.variances[:, index] + model.noise_variance[index]
            )


def test_a_model_part_scores_exactly_the_share_of_the_genetic_score_its_records_carry(store_root: Path) -> None:
    generator = np.random.default_rng(8)
    model = _model(generator, store_root)
    kept = generator.random(_VARIANTS) < 0.5
    part, rest = (model_part(model, "t2d/fold0", records, f"t2d/fold0/{name}") for name, records in (("kept", kept), ("rest", ~kept)))
    whole = model.scoring[1]
    assert part.model_names == ("t2d/fold0/kept",) and part.provenance == model.provenance
    assert part.trait_types == (TraitType.BINARY,) and np.array_equal(part.covariate_columns, model.covariate_columns[[1]])
    assert np.array_equal(part.scoring[0].store_rows, whole.store_rows[kept[whole.store_rows]])
    np.testing.assert_array_equal(np.asarray(part.scoring[0].posterior_draws), np.asarray(whole.posterior_draws)[kept[whole.store_rows]])
    assert {term: values.tolist() for term, values in part.certificate.items()} == {term: [values[1]] for term, values in model.certificate.items()}
    covariates = generator.normal(size=(_SAMPLES, _COVARIATES))
    prediction = predict_models((model, part, rest), DosageStore.open(store_root), np.arange(_SAMPLES), covariates, _budget())
    means = prediction.genetic
    np.testing.assert_allclose(means[:, 2] + means[:, 3], means[:, 1], rtol=0.0, atol=1e-12 * float(np.max(np.abs(means[:, 1]))))


def test_a_model_subset_is_laid_out_as_a_fit_of_those_models_alone(store_root: Path) -> None:
    generator = np.random.default_rng(10)
    base = _model(generator, store_root)
    parts = certificate_parts(dataclasses.replace(_certificate(3, generator), refusals=(
        "model 0: a", "model 2: b", "model 1: c", "model 2: d",
    )), 3)
    model = replace(
        base, model_names=("a/fold0", "b/fold0", "b/all"), covariate_columns=np.array([[True, False], [True, True], [True, True]]),
        scoring=(*base.scoring, base.scoring[1]), noise_variance=np.array([0.7, 1.0, 1.3]), hyperparameters=(*base.hyperparameters, base.hyperparameters[0]),
        certificate=parts.terms, fit_counts=parts.counts, refusals=parts.refusals,
    )
    subset = model_subset(model, ["b/all", "a/fold0"])
    assert subset.model_names == ("b/all", "a/fold0") and subset.scoring == (model.scoring[2], model.scoring[0])
    np.testing.assert_array_equal(subset.covariate_columns, model.covariate_columns[[2, 0]])
    np.testing.assert_array_equal(subset.noise_variance, [1.3, 0.7])
    assert subset.hyperparameters == (model.hyperparameters[2], model.hyperparameters[0])
    # The refusals of the subset's models, renumbered to it; the fit's counts and provenance unchanged.
    assert subset.refusals == ("model 1: a", "model 0: b", "model 0: d")
    assert subset.fit_counts == model.fit_counts and subset.provenance == model.provenance
    # A padded sequence is cut to the subset's longest, as a fit of these models alone pads it (model k's has k + 1 entries).
    assert model.certificate["stationarity_steps"].shape == (3, 3) and subset.certificate["stationarity_steps"].shape == (2, 3)
    alone = model_subset(model, ["a/fold0"])
    assert alone.certificate["stationarity_steps"].shape == (1, 1) and alone.certificate["stationarity_steps_count"].tolist() == [1]
    np.testing.assert_array_equal(alone.certificate["remaining_gain"], model.certificate["remaining_gain"][[0]])
    save_model(store_root.parent / "subset", subset)
    assert load_model(store_root.parent / "subset").model_names == subset.model_names


@pytest.mark.parametrize("samples, covariates, message", [
    (np.arange(4), np.zeros((4, _COVARIATES + 1)), "covariates must be"),
    (np.arange(4), np.array([[0.0, 0.0], [0.0, np.nan], [0.0, 0.0], [0.0, 0.0]]), "not finite"),
    (np.arange(4) + 0.5, np.zeros((4, _COVARIATES)), "integer store columns"),
    (np.arange(_SAMPLES) % 2 == 0, np.zeros((_SAMPLES, _COVARIATES)), "integer store columns"),
    (np.array([0, 3, 3, 1]), np.zeros((4, _COVARIATES)), "more than once"),
    (np.array([0, _SAMPLES]), np.zeros((2, _COVARIATES)), "columns of the store"),
    (np.array([-1, 0]), np.zeros((2, _COVARIATES)), "columns of the store"),
])
def test_prediction_refuses_people_it_would_misread(store_root: Path, samples, covariates, message) -> None:
    with pytest.raises(InputError, match=message):
        predict(_model(np.random.default_rng(6), store_root), DosageStore.open(store_root), samples, covariates, _budget())


def test_a_person_s_prediction_is_the_same_in_any_order_and_company(store_root: Path) -> None:
    generator = np.random.default_rng(12)
    model, store = _model(generator, store_root), DosageStore.open(store_root)
    covariates = generator.normal(size=(_SAMPLES, _COVARIATES))
    everyone = predict(model, store, np.arange(_SAMPLES), covariates, _budget())
    for samples in (generator.permutation(_SAMPLES), np.array([17, 4, 30]), np.array([39])):
        some = predict(model, store, samples, covariates[samples], _budget())
        assert np.array_equal(some.genetic.means, everyone.genetic.means[samples])
        np.testing.assert_allclose(some.predictive_mean, everyone.predictive_mean[samples], rtol=1e-12)
        np.testing.assert_allclose(some.predictive_variance, everyone.predictive_variance[samples], rtol=1e-12)


def _rewrite(root: Path, **columns: list[int]) -> None:
    """Give the store's first records these values, and its manifest the checksum of the sites they make."""
    directory = root / "variants" / "chr22"
    for name, values in columns.items():
        column, _attributes = open_column(directory / name, writable=True)
        column[: len(values)] = values
        column.flush()
    manifest = json.loads((root / MANIFEST_FILE).read_text())
    manifest["sites_md5"]["chr22"] = sites_md5(*(open_column(directory / name)[0] for name in ("pos", "ref_len", "alt_len")))
    (root / MANIFEST_FILE).write_text(json.dumps(manifest))


_COPY_NUMBER = VARIANT_CLASSES.index(VariantClass.COPY_NUMBER)


@pytest.mark.parametrize("trained, scored", [
    pytest.param({"ref_len": [3]}, {"alt_len": [3]}, id="swapped alleles"),
    pytest.param({"variant_class": [_COPY_NUMBER]}, {"variant_class": [_COPY_NUMBER], "codes_per_unit": [63]}, id="dosage units"),
    pytest.param({}, {"pos": [200, 100]}, id="order"),
    pytest.param({}, None, id="missing variant"),
    pytest.param({}, {}, id="other people"),
])
def test_prediction_refuses_a_store_whose_records_are_not_the_model_s(tmp_path: Path, store_root: Path, trained: dict, scored: dict | None) -> None:
    _rewrite(store_root, **trained)
    model = _model(np.random.default_rng(7), store_root)
    records = _VARIANTS - 1 if scored is None else _VARIANTS
    _write_store(tmp_path / "other", [{"chr22": np.random.default_rng(8).integers(0, 2001, size=(records, _SAMPLES))}])
    _rewrite(tmp_path / "other", **(scored or {}))
    # The same records in another store, which names no alleles: whether they are swapped cannot be known.
    message = "does not record its alleles" if scored == {} else "variant layout"
    with DosageStore.open(tmp_path / "other") as store, pytest.raises(InputError, match=message):
        predict(model, store, np.arange(4), np.zeros((4, _COVARIATES)), _budget())


def test_people_s_covariates_are_taken_by_name_and_other_ones_refused(tmp_path: Path, store_root: Path, capsys) -> None:
    generator = np.random.default_rng(13)
    model = _model(generator, store_root)
    save_model(tmp_path / "model", model)
    samples, covariates, names = np.array([9, 2, 5]), generator.normal(size=(3, _COVARIATES)), np.array(model.covariate_names)

    def scored(name: str, **people) -> int:
        np.savez(tmp_path / f"{name}.npz", **people)
        return main(["score", str(tmp_path / "model"), str(store_root), str(tmp_path / f"{name}.npz"), str(tmp_path / f"{name}.scores.npz")])

    assert scored("given", sample_indices=samples, covariates=covariates, covariate_names=names) == 0
    assert scored("reversed", sample_indices=samples, covariates=covariates[:, ::-1], covariate_names=names[::-1]) == 0
    with np.load(tmp_path / "given.scores.npz") as given, np.load(tmp_path / "reversed.scores.npz") as reordered:
        assert all(np.array_equal(given[name], reordered[name]) for name in given.files)
    capsys.readouterr()
    assert scored("renamed", sample_indices=samples, covariates=covariates, covariate_names=np.array(["age", "other"])) == 1
    assert scored("unnamed", sample_indices=samples, covariates=covariates) == 1
    assert scored("given", sample_indices=samples, covariates=covariates, covariate_names=names) == 1
    renamed, unnamed, repeated = [line for line in capsys.readouterr().err.splitlines() if line.startswith("sv-pgs score: ")]
    assert "the model's are" in renamed and "add covariate_names=np.array(['age', 't2d:sex=female']) to it" in unnamed and "never overwritten" in repeated
    assert sorted(path.name for path in tmp_path.iterdir() if path.name.startswith(".")) == []


def test_a_model_without_covariates_needs_no_covariate_names(tmp_path: Path, store_root: Path) -> None:
    model = _model(np.random.default_rng(14), store_root)
    save_model(tmp_path / "model", replace(
        model, covariate_names=(), covariate_columns=np.zeros((2, 0), dtype=bool),
        scoring=tuple(
            replace(item, alpha=item.alpha[:1], covariate_draws=item.covariate_draws[:1], covariate_covariance=item.covariate_covariance[:1, :1])
            for item in model.scoring
        ),
    ))
    for name, named in (("unnamed", {}), ("named", {"covariate_names": np.array([], dtype=str)})):
        np.savez(tmp_path / f"{name}.npz", sample_indices=np.array([4, 1]), covariates=np.zeros((2, 0)), **named)
        assert main(["score", str(tmp_path / "model"), str(store_root), str(tmp_path / f"{name}.npz"), str(tmp_path / f"{name}.scores.npz")]) == 0


def test_the_score_command_writes_the_predictions_of_the_people_file(tmp_path: Path, store_root: Path, caplog) -> None:
    generator = np.random.default_rng(9)
    model = _model(generator, store_root)
    model = replace(model, certificate={**model.certificate, "outer_criterion_met": np.array([True, False])}, refusals=("model 1: stopped at a limit",))
    save_model(tmp_path / "model", model)
    samples = np.arange(0, _SAMPLES, 3, dtype=np.int64)
    covariates = generator.normal(size=(samples.shape[0], _COVARIATES))
    np.savez(tmp_path / "people.npz", sample_indices=samples, covariates=covariates, covariate_names=np.array(model.covariate_names))
    assert main(["score", str(tmp_path / "model"), str(store_root), str(tmp_path / "people.npz"), str(tmp_path / "scores.npz")]) == 0
    expected = predict(model, DosageStore.open(store_root), samples, covariates, _budget())
    with np.load(tmp_path / "scores.npz") as scores:
        assert tuple(scores["model_names"]) == model.model_names and np.array_equal(scores["sample_indices"], samples)
        np.testing.assert_array_equal(scores["converged"], [True, False])
        assert scores["penalty_weights"].tolist() == [3, 3] and scores["never_tried"].tolist() == [2, 0]
        np.testing.assert_allclose(scores["genetic_mean"], expected.genetic.means, rtol=0.0, atol=np.finfo(np.float64).eps * _VARIANTS)
        np.testing.assert_allclose(scores["predictive_mean"], expected.predictive_mean, rtol=0.0, atol=np.finfo(np.float64).eps * _VARIANTS)
        for name in ("genetic_variance", "predictive_variance"):
            assert np.all(scores[name][:, 0] > 0.0) and np.all(np.isnan(scores[name][:, 1])), name
    (warning,) = [record.getMessage() for record in caplog.records if "DID NOT CONVERGE" in record.getMessage()]
    assert warning.startswith(model.model_names[1]) and warning.endswith("; stopped at a limit")
    # "Converged" never stands alone where the fit left something untried.
    assert f"{model.model_names[0]} converged at the place it reached; 2 of 3 penalty weights were never tried; 1 of 3 penalty weights were released and put back" in caplog.messages
    with pytest.raises(FileExistsError):
        write_predictions(tmp_path / "model", store_root, tmp_path / "people.npz", tmp_path / "scores.npz", _budget())


def test_an_overflowing_score_is_refused_by_its_own_error(tmp_path: Path, store_root: Path, capsys) -> None:
    model = _model(np.random.default_rng(6), store_root)
    model = replace(model, scoring=tuple(replace(scoring, alpha=scoring.alpha * 1e200) for scoring in model.scoring))
    with DosageStore.open(store_root) as store, np.errstate(over="ignore", invalid="ignore"), pytest.raises(NonFinitePredictions):
        predict_models([model], store, np.arange(2), np.full((2, len(model.covariate_names)), 1e200), _budget())
    # Without covariates the predictor is the intercept, near 1e200; only its square, in the variance, overflows.
    save_model(tmp_path / "model", model)
    for size, message in ((1e200, "a prediction is not finite"), (0.0, "a variance is not finite")):
        people = tmp_path / f"{size}.npz"
        np.savez(people, sample_indices=np.arange(2), covariates=np.full((2, _COVARIATES), size), covariate_names=np.array(model.covariate_names))
        with np.errstate(over="ignore", invalid="ignore"):
            assert main(["score", str(tmp_path / "model"), str(store_root), str(people), str(tmp_path / "scores.npz")]) == 1
        assert f"sv-pgs score: {message}" in capsys.readouterr().err and not (tmp_path / "scores.npz").exists()


def test_prediction_preserves_genetic_covariate_cancellation(store_root: Path) -> None:
    model = _model(np.random.default_rng(54), store_root)
    with DosageStore.open(store_root) as store:
        samples = np.arange(store.n_samples)
        code = store.read_codes(0, 1)[0].astype(np.float64)
        mean, scale = (code - 127.).mean(), code.std()
        standardized = (code - 127. - mean) / scale
        beta_draws = np.array([[-10., -5., 5., 10.]])
        scoring = ScoringModel(
            store_rows=np.array([0], dtype=np.int64), signed_means=np.array([mean]), signed_scales=np.array([scale]),
            coefficients=np.zeros(1), posterior_draws=beta_draws, alpha=np.zeros(3), trait_type=TraitType.QUANTITATIVE,
            predictive_intercept_shift=0., covariate_draws=np.vstack([np.zeros(4), -beta_draws, np.zeros(4)]),
            covariate_covariance=np.diag([0.2, 0.3, 0.]),
        )
        model = replace(model, model_names=(model.model_names[0],), scoring=(scoring,), covariate_columns=model.covariate_columns[:1],
                        noise_variance=model.noise_variance[:1], hyperparameters=model.hyperparameters[:1],
                        certificate={name: np.asarray(values)[:1] for name, values in model.certificate.items()})
        result = predict(model, store, samples, np.column_stack([standardized, np.zeros(samples.size)]), _budget())
        np.testing.assert_allclose(result.predictive_variance[:, 0], model.noise_variance[0] + 0.2 + 0.3 * standardized ** 2, atol=1e-12)
        assert result.genetic.variances.max() > 10.
