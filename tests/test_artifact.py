"""The fitted-model artifact: an exact round trip, strict loading, atomic writes, and scoring from the store."""

from __future__ import annotations

import dataclasses
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import artifact
from sv_pgs.artifact import (
    MODEL_FORMAT,
    FittedModel,
    NonFinitePredictions,
    Provenance,
    cohort_digest,
    code_digest,
    load_model,
    model_part,
    model_subset,
    offset_digest,
    predict,
    predict_models,
    save_model,
    sites_digest,
    store_digest,
    write_predictions,
)
from sv_pgs.binary_likelihood import posterior_predictive_probability
from sv_pgs.cli import FAILED_FITS, main
from sv_pgs.config import TraitType, VariantClass
from sv_pgs.data import InputError
from sv_pgs.dosage_store import MANIFEST_FILE, VARIANT_CLASSES, DosageStore, open_column, sites_md5, write_column
from sv_pgs.draw_laws import range_of
from sv_pgs.effect_law import SavedLaw
from sv_pgs.fast_scoring import ScoringModel
from sv_pgs.finished import named_digest
from sv_pgs.fit_model import certificate_parts
from sv_pgs.model_acceptance import ENDING_TERMS, FINITE_TERMS, what_was_left
from sv_pgs.scale_mixture import MixtureHyperparameters
from tests.budgets import cpu_budget
from tests.oracles import normal_law
from tests.stores import write_store
from tests.test_fit_model import _certificate

_SAMPLES = 40
_VARIANTS = 30
_DRAWS = 5
_COVARIATES = 2


def _scoring(generator: np.random.Generator, trait_type: TraitType, rows: np.ndarray) -> ScoringModel:
    alpha = generator.normal(size=_COVARIATES + 1)
    return ScoringModel(
        store_rows=rows,
        signed_means=generator.normal(size=rows.shape[0]),
        signed_scales=generator.uniform(10.0, 60.0, size=rows.shape[0]),
        coefficients=generator.normal(size=rows.shape[0]),
        posterior_draws=normal_law(generator.normal(size=rows.shape[0]), np.ones(rows.shape[0]), _DRAWS),
        alpha=alpha,
        covariate_draws=np.repeat(alpha[:, None], _DRAWS, axis=1),
        covariate_spread=np.zeros((alpha.size, alpha.size)),
        trait_type=trait_type,
        predictive_intercept_shift=float(generator.normal()) if trait_type == TraitType.BINARY else 0.0,
        genetic_variance=float(generator.uniform(0.1, 2.0)) if trait_type == TraitType.BINARY else 0.0,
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
            **{name: np.zeros(2) for name in ("unresolved", "budget_unresolved", "restored_best", *FINITE_TERMS)},
            "remaining_gain": np.array([0.01, 0.02]),
            "noise_gain": np.array([0.0, 0.003]),
            "outer_iterations": np.array([4, 6]),
            "outer_criterion_met": np.array([True, True]),
            "open_stages": np.array([1, 0]), "penalty_weights": np.array([3, 3]), "never_tried": np.zeros(2, dtype=np.int64), "untried_weights": np.array(["", ""]), "prior_settled": np.array([True, True]), "sampled": np.zeros(2, dtype=bool), "chains_error": np.full(2, np.nan), "refused_releases": np.array([1, 0]), "fell": np.zeros(2),
            "effective_effects": np.array([5.0, 0.4]), "draw_tolerance": np.full(2, 1.0 / _DRAWS),
        },
        fit_counts={"refreshes": 3, "passes": 41},
        refusals=("model 1: the test refuses it",),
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
    write_store(root, [{"chr22": generator.integers(0, 2001, size=(_VARIANTS, _SAMPLES))}])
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
        for field_name in ("store_rows", "signed_means", "signed_scales", "coefficients", "alpha", "covariate_draws", "covariate_spread"):
            np.testing.assert_array_equal(getattr(restored, field_name), getattr(original, field_name))
        assert restored.predictive_intercept_shift == original.predictive_intercept_shift and restored.genetic_variance == original.genetic_variance
    for original, restored in zip(model.hyperparameters, loaded.hyperparameters, strict=True):
        np.testing.assert_array_equal(restored.coefficients, original.coefficients)
        np.testing.assert_array_equal(restored.log_smoothing, original.log_smoothing)
    assert sorted(loaded.certificate) == sorted(model.certificate)
    for name, values in model.certificate.items():
        np.testing.assert_array_equal(loaded.certificate[name], values)


def test_a_model_s_draws_are_saved_in_single_precision_and_come_back_to_the_bit(tmp_path: Path, store_root: Path) -> None:
    model = _model(np.random.default_rng(3), store_root)
    draws = model.scoring[0].posterior_draws
    save_model(tmp_path / "model", model)
    with np.load(tmp_path / "model" / "arrays.npz") as archive:
        assert archive["scoring/0/draw_law/effects"].dtype == np.float32
    loaded = load_model(tmp_path / "model").scoring[0].posterior_draws
    for name, values in draws.arrays().items():
        np.testing.assert_array_equal(loaded.arrays()[name], values)
    np.testing.assert_array_equal(loaded.random_weights(0, 3), draws.random_weights(0, 3))


def test_a_loaded_model_is_a_map_of_its_file(tmp_path: Path, store_root: Path) -> None:
    """Every array lies in the file where a map can use it as it is, NumPy reads the same file, and what is written to an array does not reach it."""
    from sv_pgs.data import map_archive

    save_model(tmp_path / "model", _model(np.random.default_rng(3), store_root))
    path = tmp_path / "model" / "arrays.npz"
    before = path.read_bytes()
    with np.load(path) as archive:
        read = dict(archive)
    mapped = map_archive(path, list(read))
    for name, values in read.items():
        base = mapped[name]
        while isinstance(base, np.ndarray) and not isinstance(base, np.memmap):
            base = base.base
        assert isinstance(base, np.memmap) and mapped[name].ctypes.data % np.lib.format.ARRAY_ALIGN == 0, name
        assert mapped[name].dtype == values.dtype
        np.testing.assert_array_equal(mapped[name], values)
    mapped["noise_variance"][0] += 1.0
    assert path.read_bytes() == before


def test_a_model_needs_a_well_formed_certificate_with_its_fit_status(tmp_path: Path, store_root: Path) -> None:
    """I12: the leading dimension alone let an empty mapping, a mapping without the fit's status, and an object array
    all pass."""
    model = _model(np.random.default_rng(9), store_root)
    for missing in ("outer_criterion_met", *ENDING_TERMS):
        with pytest.raises(KeyError, match=missing):
            save_model(tmp_path / "model", replace(model, certificate={name: values for name, values in model.certificate.items() if name != missing}))
    with pytest.raises(KeyError, match="outer_criterion_met"):
        save_model(tmp_path / "model", replace(model, certificate={}))
    assert not (tmp_path / "model").exists()
    with pytest.raises(ValueError, match="numeric or boolean"):
        replace(model, certificate=model.certificate | {"remaining_gain": np.array(["a", "b"])})
    with pytest.raises(ValueError, match="names as text"):
        replace(model, certificate=model.certificate | {"untried_weights": np.zeros(2)})
    # A padded per-model term keeps its NaN pads: only the kind is checked.
    padded = replace(model, certificate=model.certificate | {"stationarity_steps": np.array([[0.5, np.nan], [0.25, 0.125]])})
    save_model(tmp_path / "model", padded)
    assert np.isnan(load_model(tmp_path / "model").certificate["stationarity_steps"][0, 1])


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
    metadata["format"] = "svpgs-model v3"
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(InputError, match="fit it again with this version"):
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
    for name, value in (("trait_types", ["quantitative", "ordinal"]), ("trait_types", ["quantitative"]),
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


def test_the_code_digest_changes_with_a_kernel_of_a_card(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package = tmp_path / "sv_pgs"
    shutil.copytree(Path(artifact.__file__).parent, package, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(artifact, "__file__", str(package / "artifact.py"))
    found = {code_digest()}
    for name in ("draw.cu", "moves.h"):
        with open(package / "cuda" / name, "a", encoding="utf-8") as kernel:
            kernel.write("// another kernel\n")
        found.add(code_digest())
    assert len(found) == 3


def test_prediction_equals_the_standardized_scores_read_from_the_store(tmp_path: Path, store_root: Path) -> None:
    generator = np.random.default_rng(4)
    model = _model(generator, store_root)
    store = DosageStore.open(store_root)
    signed = store.read_codes(0, store.n_variants).astype(np.float64) - 127.0
    samples = np.sort(generator.choice(_SAMPLES, size=15, replace=False)).astype(np.int64)
    covariates = generator.normal(size=(samples.shape[0], _COVARIATES))
    prediction = predict(model, store, samples, covariates, cpu_budget())
    for index, scoring in enumerate(model.scoring):
        standardized = (signed[scoring.store_rows][:, samples] - scoring.signed_means[:, None]) / scoring.signed_scales[:, None]
        genetic = standardized.T @ scoring.coefficients
        draw_scores = standardized.T @ scoring.posterior_draws.tile(0, scoring.store_rows.shape[0])
        variance = np.mean(np.square(draw_scores - genetic[:, None]), axis=1)
        linear = genetic + scoring.alpha[0] + covariates @ scoring.alpha[1:]
        rounding = np.finfo(np.float64).eps * (np.abs(standardized.T) @ np.abs(scoring.coefficients) + np.abs(linear)) * store.n_variants
        np.testing.assert_allclose(prediction.genetic.means[:, index], genetic, rtol=0.0, atol=float(np.max(rounding)))
        np.testing.assert_allclose(prediction.linear_predictor[:, index], linear, rtol=0.0, atol=float(np.max(rounding)))
        np.testing.assert_allclose(prediction.genetic.variances[:, index], variance, rtol=np.sqrt(np.finfo(np.float64).eps))
        np.testing.assert_allclose(prediction.genetic_range[..., index], range_of(draw_scores), rtol=0.0, atol=1e-9 * np.abs(draw_scores).max())
        if scoring.trait_type == TraitType.BINARY:
            probability = posterior_predictive_probability(
                prediction.linear_predictor[:, index], np.full(samples.shape[0], scoring.genetic_variance), scoring.predictive_intercept_shift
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
    of_part = kept[whole.store_rows]
    np.testing.assert_array_equal(part.scoring[0].posterior_draws.tile(0, of_part.sum()), whole.posterior_draws.tile(0, of_part.size)[of_part])
    np.testing.assert_equal({term: values.tolist() for term, values in part.certificate.items()}, {term: [values[1]] for term, values in model.certificate.items()})
    covariates = generator.normal(size=(_SAMPLES, _COVARIATES))
    prediction = predict_models((model, part, rest), DosageStore.open(store_root), np.arange(_SAMPLES), covariates, cpu_budget())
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
        predict(_model(np.random.default_rng(6), store_root), DosageStore.open(store_root), samples, covariates, cpu_budget())


def test_a_person_s_prediction_is_the_same_in_any_order_and_company(store_root: Path) -> None:
    generator = np.random.default_rng(12)
    model, store = _model(generator, store_root), DosageStore.open(store_root)
    covariates = generator.normal(size=(_SAMPLES, _COVARIATES))
    everyone = predict(model, store, np.arange(_SAMPLES), covariates, cpu_budget())
    for samples in (generator.permutation(_SAMPLES), np.array([17, 4, 30]), np.array([39])):
        some = predict(model, store, samples, covariates[samples], cpu_budget())
        assert np.array_equal(some.genetic.means, everyone.genetic.means[samples])
        np.testing.assert_allclose(some.predictive_mean, everyone.predictive_mean[samples], rtol=1e-12)
        np.testing.assert_allclose(some.predictive_variance, everyone.predictive_variance[samples], rtol=1e-12)


def _rewrite(root: Path, **columns: list[int]) -> None:
    """Give the store's first records these values, and its manifest the checksum of the sites they make."""
    directory = root / "variants" / "chr22"
    for name, values in columns.items():
        stored, attributes = open_column(directory / name)
        column = np.array(stored)
        column[: len(values)] = values
        write_column(directory / name, column, attributes)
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
    write_store(tmp_path / "other", [{"chr22": np.random.default_rng(8).integers(0, 2001, size=(records, _SAMPLES))}])
    _rewrite(tmp_path / "other", **(scored or {}))
    # The same records in another store, which names no alleles: whether they are swapped cannot be known.
    message = "does not record its alleles" if scored == {} else "variant layout"
    with DosageStore.open(tmp_path / "other") as store, pytest.raises(InputError, match=message):
        predict(model, store, np.arange(4), np.zeros((4, _COVARIATES)), cpu_budget())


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
            replace(item, alpha=item.alpha[:1], covariate_draws=item.covariate_draws[:1], covariate_spread=item.covariate_spread[:1])
            for item in model.scoring
        ),
    ))
    for name, named in (("unnamed", {}), ("named", {"covariate_names": np.array([], dtype=str)})):
        np.savez(tmp_path / f"{name}.npz", sample_indices=np.array([4, 1]), covariates=np.zeros((2, 0)), **named)
        assert main(["score", str(tmp_path / "model"), str(store_root), str(tmp_path / f"{name}.npz"), str(tmp_path / f"{name}.scores.npz")]) == 0


@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("untried", [False, True])
def test_the_score_command_writes_the_predictions_of_the_people_file(tmp_path: Path, store_root: Path, caplog, untried: bool, sampled: bool) -> None:
    """The first model's search settled and the second's stopped at a limit. With two weights ``untried`` the first has not converged either, and keeps its scores
    and their variances: what it says of itself changes, not what it predicts. The second has variances only where its posterior was ``sampled``."""
    generator = np.random.default_rng(9)
    model = _model(generator, store_root)
    ended = {"outer_criterion_met": np.array([not untried, False]), "prior_settled": np.array([True, False]), "sampled": np.array([False, sampled])}
    if untried:
        ended |= {"never_tried": np.array([2, 0]), "untried_weights": np.array(["length, pooled roughness", ""])}
    model = replace(model, certificate={**model.certificate, **ended}, refusals=("model 1: stopped at a limit",))
    save_model(tmp_path / "model", model)
    samples = np.arange(0, _SAMPLES, 3, dtype=np.int64)
    covariates = generator.normal(size=(samples.shape[0], _COVARIATES))
    np.savez(tmp_path / "people.npz", sample_indices=samples, covariates=covariates, covariate_names=np.array(model.covariate_names))
    assert main(["score", str(tmp_path / "model"), str(store_root), str(tmp_path / "people.npz"), str(tmp_path / "scores.npz")]) == 0
    expected = predict(model, DosageStore.open(store_root), samples, covariates, cpu_budget())
    with np.load(tmp_path / "scores.npz") as scores:
        assert tuple(scores["model_names"]) == model.model_names and np.array_equal(scores["sample_indices"], samples)
        np.testing.assert_array_equal(scores["converged"], [not untried, False])
        assert scores["penalty_weights"].tolist() == [3, 3] and scores["never_tried"].tolist() == [2 * untried, 0]
        np.testing.assert_allclose(scores["genetic_mean"], expected.genetic.means, rtol=0.0, atol=np.finfo(np.float64).eps * _VARIANTS)
        np.testing.assert_allclose(scores["predictive_mean"], expected.predictive_mean, rtol=0.0, atol=np.finfo(np.float64).eps * _VARIANTS)
        assert np.all(scores["genetic_low"][:, 0] < scores["genetic_high"][:, 0])
        for end in ("genetic_low", "genetic_high"):
            np.testing.assert_array_equal(np.isnan(scores[end]), np.isnan(scores["genetic_variance"]), end)
        for name in ("genetic_variance", "predictive_variance"):
            assert np.all(scores[name][:, 0] > 0.0), name
            assert np.all(scores[name][:, 1] > 0.0) if sampled else np.all(np.isnan(scores[name][:, 1])), name
    *first, warning = [record.getMessage() for record in caplog.records if "DID NOT CONVERGE" in record.getMessage()]
    assert warning.startswith(model.model_names[1]) and warning.endswith("; stopped at a limit")
    # Only the first has variances that no chains sampled.
    (narrow,) = [message for message in caplog.messages if "usually too small" in message]
    assert f"too small for {model.model_names[0]}. In" in narrow
    assert f"its prior still promised a gain of 0.02 nats, and {0.5 / _DRAWS:.2g} is where a fit has converged" in warning
    if untried:
        (said,) = first
        assert said.startswith(f"{model.model_names[0]} DID NOT CONVERGE") and "nobody knows what the weights it never tried would gain" in said
        assert "2 of 3 penalty weights were never tried: length, pooled roughness; 1 of 3 penalty weights were released and put back" in said
    else:
        # "Converged" never stands alone where a stage of the fit gave up.
        assert not first and (
            f"{model.model_names[0]} converged at the place it reached; stages of its fit that ended without meeting their criterion: 1; "
            "1 of 3 penalty weights were released and put back"
        ) in caplog.messages
    with pytest.raises(FileExistsError):
        write_predictions(tmp_path / "model", store_root, tmp_path / "people.npz", tmp_path / "scores.npz", cpu_budget())


def test_an_unconverged_fit_says_what_was_left_or_that_nobody_knows() -> None:
    nan, inf = np.nan, np.inf
    terms = {
        "remaining_gain": np.array([3.0, inf, nan]), "draw_tolerance": np.full(3, 1.0 / 64.0),
        "outer_history": np.array([[inf, 3.0], [12.5, inf], [nan, nan]]), "outer_history_count": np.array([2, 2, 0]),
    }
    known, before, never = (what_was_left(terms, index) for index in range(3))
    assert "a gain of 3 nats" in known and "not known" in before and before.endswith("promised 12.5 nats") and never.endswith("not known at the state it returned")


def test_the_models_whose_fit_failed_are_named_and_cost_the_others_no_score(tmp_path: Path, store_root: Path, caplog, capsys) -> None:
    model = _model(np.random.default_rng(9), store_root)
    failed, scored = model.model_names
    samples, covariates = np.arange(5), np.zeros((5, _COVARIATES))
    np.savez(tmp_path / "people.npz", sample_indices=samples, covariates=covariates, covariate_names=np.array(model.covariate_names))
    broken = {}
    for name, met, refusals, status in (
        ("one", [False, True], ("model 0: the fit failed: no start",), FAILED_FITS), ("both", [False, False], ("model 0: the fit failed: no start", "model 1: the fit failed: no start"), 1),
    ):
        broken[name] = replace(model, certificate={**model.certificate, "outer_criterion_met": np.array(met)}, refusals=refusals)
        save_model(tmp_path / name, broken[name])
        assert main(["score", str(tmp_path / name), str(store_root), str(tmp_path / "people.npz"), str(tmp_path / f"{name}.scores.npz")]) == status
    lines = capsys.readouterr().err.splitlines()
    (refused,) = [line for line in lines if line.startswith("sv-pgs score: no model has a fit")]
    assert f"{failed} FAILED: " in caplog.text and all(f"{name} FAILED: no start" in refused for name in model.model_names) and not (tmp_path / "both.scores.npz").exists()
    assert f"sv-pgs score: {failed} FAILED, its model has no effects: no start" in lines
    with np.load(tmp_path / "one.scores.npz") as scores:
        assert (scores["model_names"].tolist(), scores["failed"].tolist(), scores["failed_reasons"].tolist()) == ([scored], [failed], ["no start"])
        written = scores["genetic_mean"]
    # From Python the same, also beside a fit of which nothing is left.
    with DosageStore.open(store_root) as store:
        expected = predict(model, store, samples, covariates, cpu_budget())
        one = predict(broken["one"], store, samples, covariates, cpu_budget())
        beside = predict_models((broken["both"], broken["one"]), store, samples, covariates, cpu_budget())
        with pytest.raises(InputError, match="no model has a fit"):
            predict(broken["both"], store, samples, covariates, cpu_budget())
    assert (one.model_names, one.failed, expected.failed) == ((scored,), {failed: "no start"}, {}) and beside.model_names == (scored,)
    for means in (written, one.genetic.means, beside.genetic):
        np.testing.assert_allclose(means, expected.genetic.means[:, [1]], rtol=0.0, atol=np.finfo(np.float64).eps * _VARIANTS)
    np.testing.assert_allclose(one.predictive_variance, expected.predictive_variance[:, [1]], rtol=1e-12)


def test_a_converged_fit_that_found_nothing_has_no_variance_of_its_genetic_scores(store_root: Path, caplog) -> None:
    """A value near 0 would claim that the scores are known exactly. The trait's own variance holds what the fit did not explain."""
    generator = np.random.default_rng(12)
    model = _model(generator, store_root)
    samples, covariates = np.arange(9), generator.normal(size=(9, _COVARIATES))
    with DosageStore.open(store_root) as store:
        whole = predict(model, store, samples, covariates, cpu_budget())
        for index in range(2):
            effects = model.certificate["effective_effects"].copy()
            for effects[index], nothing in ((0.5 / _DRAWS, False), (np.nextafter(0.5 / _DRAWS, 0.0), True)):
                weak = replace(model, certificate={**model.certificate, "effective_effects": effects.copy()})
                scores = predict(weak, store, samples, covariates, cpu_budget())
                expected = whole.genetic.variances.copy()
                expected[:, index] = np.nan if nothing else expected[:, index]
                np.testing.assert_array_equal(scores.genetic.variances, expected)
                np.testing.assert_array_equal(scores.genetic.means, whole.genetic.means)
                np.testing.assert_array_equal(scores.predictive_mean, whole.predictive_mean)
                np.testing.assert_array_equal(scores.predictive_variance, whole.predictive_variance)
                caplog.clear()
                weak.warn_endings()
                said = [message.split()[0] for message in caplog.messages if "it found no genetic variance it can measure" in message]
                assert said == [model.model_names[index]] * nothing


def test_the_effects_command_writes_a_table_of_the_model_s_types(tmp_path: Path, store_root: Path) -> None:
    model = _model(np.random.default_rng(9), store_root)
    model = replace(model, certificate={**model.certificate, "outer_criterion_met": np.zeros(2, dtype=bool), "prior_settled": np.array([True, False])}, refusals=())
    law = SavedLaw(
        starts=np.array(["few", "many"]), columns=np.array(["frequency", "SV", "SV length"]), means=np.zeros(3), spreads=np.ones(3), level=np.zeros(1), numbers=np.zeros((2, 10)),
        matters=np.array([[0.9, 0.5, 0.5], [0.7, 0.5, 0.5]]), factors=np.array([[[0.1, -0.2, 0.3]] * 3, [[0.2, -0.1, 0.4]] * 3]), prior=np.array([[0.0, -3.0, 3.0]] * 3), by_round=np.zeros((2, 5, 10)),
    )
    model = replace(model, hyperparameters=(law, model.hyperparameters[1]))
    save_model(tmp_path / "model", model)
    for name, given in (("people", {}), ("cases", {"prevalence": np.array([np.nan, 0.1])})):
        np.savez(tmp_path / f"{name}.npz", sample_indices=np.arange(_SAMPLES), **given)
        assert main(["effects", str(tmp_path / "model"), str(store_root), str(tmp_path / f"{name}.npz"), str(tmp_path / f"{name}.tsv")]) == 0
    header, *lines = [line.split("\t") for line in (tmp_path / "people.tsv").read_text(encoding="utf-8").splitlines()]
    rows = [dict(zip(header, line, strict=True)) for line in lines]
    assert {row["status"] for row in rows} == {"experimental, no interval"} and {row["type"] for row in rows} == {"all", "snv"}
    shares = {row["model"]: row for row in rows if row["quantity"] == "share"}
    assert [shares[name]["variants"] for name in model.model_names] == ["20", "12"]
    settled, other = (shares[name] for name in model.model_names)
    assert (float(settled["estimate"]), settled["note"], other["note"]) == (1.0, "", "the fit did not settle") and not {"low", "high"} & set(header)
    assert all("published slope of -0.5" in row["note"] for row in rows if row["quantity"] == "slope_with_frequency")
    # What the trait taught its law stands beside the quantity that this shapes. The second model's law isn't learned from samples.
    said = {(row["model"], row["quantity"]): (row["left_of_prior"], row["chance_it_matters"]) for row in rows}
    assert {key for key, values in said.items() if values != ("nan", "nan")} == {(model.model_names[0], "slope_with_frequency")}
    assert said[model.model_names[0], "slope_with_frequency"] == ("0.1", "0.8")
    # Without the share of cases in the population, no effect of a yes/no trait has a size on the liability scale.
    sized = [{line.split("\t")[0] for line in (tmp_path / f"{name}.tsv").read_text(encoding="utf-8").splitlines() if "\tabove_" in line} for name in ("people", "cases")]
    assert sized == [{model.model_names[0]}, set(model.model_names)]
    assert main(["effects", str(tmp_path / "model"), str(store_root), str(tmp_path / "people.npz"), str(tmp_path / "people.tsv")]) == 1
    # A fit that found nothing would report the shares of its prior.
    save_model(tmp_path / "empty", replace(model, certificate={**model.certificate, "effective_effects": np.array([0.0, 1.0])}))
    assert main(["effects", str(tmp_path / "empty"), str(store_root), str(tmp_path / "people.npz"), str(tmp_path / "empty.tsv")]) == 0
    empty = [line.split("\t") for line in (tmp_path / "empty.tsv").read_text(encoding="utf-8").splitlines() if line.startswith(model.model_names[0] + "\t")]
    assert [line[2:] for line in empty] == [["all", "20", "genetic_variance", "nan", "nan", "nan", "the fit found no genetic variance it can measure"]]
    # A trait whose fit failed costs the others nothing, and the file of the people to score will do.
    save_model(tmp_path / "part", replace(model, refusals=("model 0: the fit failed: no start",)))
    np.savez(tmp_path / "scored.npz", sample_indices=np.arange(_SAMPLES), covariates=np.zeros((_SAMPLES, _COVARIATES)), covariate_names=np.array(model.covariate_names),
             prevalence=np.array([np.nan, 0.1]))
    assert main(["effects", str(tmp_path / "part"), str(store_root), str(tmp_path / "scored.npz"), str(tmp_path / "part.tsv")]) == 0
    assert (tmp_path / "part.tsv").read_text(encoding="utf-8").splitlines()[1:] == [
        line for line in (tmp_path / "cases.tsv").read_text(encoding="utf-8").splitlines() if line.startswith(model.model_names[1] + "\t")
    ]


def test_a_trait_with_nothing_to_learn_says_why(store_root: Path, caplog) -> None:
    model = _model(np.random.default_rng(15), store_root)
    nothing = {"penalty_weights": np.array([0, 3]), "effective_effects": np.array([0.0, 5.0])}
    replace(model, certificate={**model.certificate, **nothing}, refusals=("model 0: all 9 people it learns from have the same value, 5",)).warn_endings()
    (said,) = [message for message in caplog.messages if message.startswith(model.model_names[0])]
    assert said.endswith("has no genetic score, only what its covariates say: all 9 people it learns from have the same value, 5")


def test_an_overflowing_score_is_refused_by_its_own_error(tmp_path: Path, store_root: Path, capsys) -> None:
    model = _model(np.random.default_rng(6), store_root)
    model = replace(model, scoring=tuple(replace(scoring, alpha=scoring.alpha * 1e200) for scoring in model.scoring))
    with DosageStore.open(store_root) as store, np.errstate(over="ignore", invalid="ignore"), pytest.raises(NonFinitePredictions):
        predict_models([model], store, np.arange(2), np.full((2, len(model.covariate_names)), 1e200), cpu_budget())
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
        law = normal_law(np.zeros(1), np.full(1, 15.), 4)
        beta_draws = law.tile(0, 1)
        scoring = ScoringModel(
            store_rows=np.array([0], dtype=np.int64), signed_means=np.array([mean]), signed_scales=np.array([scale]),
            coefficients=np.zeros(1), posterior_draws=law, alpha=np.zeros(3), trait_type=TraitType.QUANTITATIVE,
            predictive_intercept_shift=0., genetic_variance=0., covariate_draws=np.vstack([np.zeros(4), -beta_draws, np.zeros(4)]),
            covariate_spread=np.sqrt(np.diag([0.2, 0.3, 0.])),
        )
        model = replace(model, model_names=(model.model_names[0],), scoring=(scoring,), covariate_columns=model.covariate_columns[:1],
                        noise_variance=model.noise_variance[:1], hyperparameters=model.hyperparameters[:1],
                        certificate={name: np.asarray(values)[:1] for name, values in model.certificate.items()})
        result = predict(model, store, samples, np.column_stack([standardized, np.zeros(samples.size)]), cpu_budget())
        np.testing.assert_allclose(result.predictive_variance[:, 0], model.noise_variance[0] + 0.2 + 0.3 * standardized ** 2, atol=1e-12)
        assert result.genetic.variances.max() > 10.
