"""The public fit: cohort checks, what reaches the engine driver, the artifact it returns, and store -> fit -> score.

In place of ``stage2_wiring.fit_models`` a stub fits a simple model from the store: these tests are about what is around it."""

from __future__ import annotations

import dataclasses
import errno
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sv_pgs import fit_model
from sv_pgs.artifact import cohort_digest, load_model, offset_digest, predict, sites_digest, write_predictions
from sv_pgs.config import InputError, TraitType
from sv_pgs.dosage_store import CODES_PER_DOSAGE, DosageStore
from sv_pgs.effect_law import SavedLaw
from sv_pgs.fast_scoring import ScoringModel
from sv_pgs.finished import IDENTITY_FILE, Unit, tree_digest
from sv_pgs.fit_model import write_model
from sv_pgs.full_data_fit import FitCertificate
from sv_pgs.model_acceptance import FIT_FAILED
from tests.budgets import cpu_budget
from tests.oracles import normal_law
from tests.stores import write_store

_SAMPLES = 60
_VARIANTS = 25
_COHORT = 48
_DRAWS = 4


def _request(store_root: Path, arguments: dict[str, Any], work_dir: Path, seed: int) -> fit_model.FitRequest:
    work_dir.mkdir(parents=True, exist_ok=True)
    return fit_model.FitRequest(store=DosageStore.open(store_root), **arguments, budget=cpu_budget(), work_dir=work_dir, seed=seed)


def _certificate(model_count: int, generator: np.random.Generator) -> FitCertificate:
    """A certificate with every field filled by its annotated kind, so a new driver field needs no test change."""
    values: dict[str, Any] = {}
    for field in dataclasses.fields(FitCertificate):
        kind = str(field.type)
        if kind == "tuple[str, ...]":
            values[field.name] = ("model 1: the test refuses it",)
        elif kind.startswith("tuple["):
            values[field.name] = tuple(generator.normal(size=model + 1) for model in range(model_count))
        elif kind == "int":
            values[field.name] = int(generator.integers(1, 50))
        elif kind.startswith("I64Array"):
            values[field.name] = generator.integers(0, 9, size=model_count)
        elif kind.startswith("BoolArray"):
            values[field.name] = generator.uniform(size=model_count) < 0.5
        else:
            values[field.name] = generator.uniform(size=model_count)
    values.update(outer_criterion_met=np.arange(model_count) != 1, unresolved=np.zeros(model_count, dtype=np.int64),
                  budget_unresolved=np.zeros(model_count, dtype=np.int64), restored_best=np.zeros(model_count, dtype=bool),
                  untried_weights=np.array(["length"] * model_count))
    return FitCertificate(**values)


@dataclasses.dataclass(frozen=True)
class _StubFit:
    scoring: list[ScoringModel]
    noise_variance: np.ndarray
    hyperparameters: tuple[SavedLaw, ...]
    certificate: FitCertificate
    prior_digests: tuple[str, ...]
    people: tuple[None, ...]
    groups: tuple[tuple[np.ndarray, np.ndarray], ...] = ()


class _StubDriver:
    """Marginal regression of each model's covariate-adjusted training targets on the standardized store codes."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.results: list[_StubFit] = []
        self.store_contents: list[tuple[np.ndarray, Any]] = []

    def __call__(self, **arguments: Any) -> _StubFit:
        self.calls.append(arguments)
        assert arguments["work_dir"].is_dir()
        store: DosageStore = arguments["store"]
        # What the store held during the call: a caller may close and remove it once the fit returns.
        self.store_contents.append((store.read_codes(0, store.n_variants).copy(), store.variant_table))
        signed = store.read_codes(0, store.n_variants).astype(np.float64) - CODES_PER_DOSAGE
        generator = np.random.default_rng(arguments["seed"])
        scoring, noise = [], []
        for model, trait_type in enumerate(arguments["trait_types"]):
            rows = arguments["training"][:, model]
            codes = signed[:, arguments["store_columns"][rows]]
            means, scales = codes.mean(axis=1), codes.std(axis=1)
            standardized = (codes - means[:, None]) / scales[:, None]
            adjusted = arguments["covariate_columns"][model]
            design = arguments["covariates"][rows][:, adjusted]
            fitted, *_ = np.linalg.lstsq(design, arguments["targets"][rows, model], rcond=None)
            residual = arguments["targets"][rows, model] - design @ fitted
            alpha = np.zeros(adjusted.shape[0])
            alpha[adjusted] = fitted
            coefficients = standardized @ residual / (rows.sum() * store.n_variants)
            scoring.append(
                ScoringModel(
                    store_rows=np.arange(store.n_variants, dtype=np.int64),
                    signed_means=means,
                    signed_scales=scales,
                    coefficients=coefficients,
                    posterior_draws=normal_law(coefficients, np.full(store.n_variants, np.abs(coefficients).mean()), _DRAWS),
                    alpha=alpha,
                    covariate_draws=np.repeat(alpha[:, None], _DRAWS, axis=1),
                    covariate_spread=np.zeros((alpha.size, alpha.size)),
                    trait_type=trait_type,
                    predictive_intercept_shift=float(generator.normal()) if trait_type == TraitType.BINARY else 0.0,
                    genetic_variance=1.0 if trait_type == TraitType.BINARY else 0.0,
                )
            )
            noise.append(float(residual @ residual) / rows.sum())
        result = _StubFit(
            scoring=scoring,
            noise_variance=np.array(noise),
            hyperparameters=tuple(dataclasses.replace(SavedLaw.none(), level=generator.normal(size=1)) for _ in scoring),
            certificate=_certificate(len(scoring), generator),
            prior_digests=tuple(f"prior-schema-of-model-{index}" for index in range(len(scoring))),
            people=(None,) * len(scoring),
        )
        self.results.append(result)
        return result


@dataclasses.dataclass(frozen=True)
class _Cohort:
    research_ids: list[str]
    store_columns: np.ndarray
    covariates: np.ndarray
    covariate_names: tuple[str, ...]
    covariate_columns: np.ndarray
    targets: np.ndarray
    training: np.ndarray
    model_names: tuple[str, ...]
    trait_types: tuple[TraitType, ...]

    def arguments(self) -> dict[str, Any]:
        return {field.name: getattr(self, field.name) for field in dataclasses.fields(self)} | {"log_variance_offset": None}


def _cohort(generator: np.random.Generator) -> _Cohort:
    store_columns = generator.permutation(_SAMPLES)[:_COHORT].astype(np.int64)
    quantitative = generator.normal(size=_COHORT)
    binary = (generator.uniform(size=_COHORT) < 0.3).astype(np.float64)
    fold = np.arange(_COHORT) % 2
    training = np.column_stack([fold == 0, fold == 1, fold == 0])
    targets = np.column_stack([quantitative, quantitative, binary])
    targets[~training] = np.nan
    return _Cohort(
        research_ids=[f"person{column}" for column in store_columns],
        store_columns=store_columns,
        covariates=generator.normal(size=(_COHORT, 2)),
        covariate_names=("age", "t2d:sex=female"),
        covariate_columns=np.array([[True, False], [True, False], [True, True]]),
        targets=targets,
        training=training,
        model_names=("ldl/fold0", "ldl/fold1", "t2d/fold0"),
        trait_types=(TraitType.QUANTITATIVE, TraitType.QUANTITATIVE, TraitType.BINARY),
    )


@pytest.fixture
def store_root(tmp_path: Path) -> Path:
    root = tmp_path / "store"
    write_store(root, [{"chr22": np.random.default_rng(3).integers(0, 2001, size=(_VARIANTS, _SAMPLES))}])
    return root


@pytest.fixture
def driver(monkeypatch: pytest.MonkeyPatch) -> _StubDriver:
    stub = _StubDriver()
    monkeypatch.setattr(fit_model, "fit_models", stub)
    return stub


@pytest.mark.parametrize("alleles", [True, False])
def test_the_artifact_carries_the_whole_certificate_and_the_provenance(tmp_path: Path, store_root: Path, driver: _StubDriver, alleles: bool) -> None:
    """Also from a store that doesn't record its alleles: a fit doesn't need them."""
    if not alleles:
        (store_root / IDENTITY_FILE).unlink()
    cohort = _cohort(np.random.default_rng(2))
    model = fit_model.fit(_request(store_root, cohort.arguments(), tmp_path, 5))
    fitted = driver.results[0].certificate
    assert model.model_names == cohort.model_names and model.trait_types == cohort.trait_types
    np.testing.assert_array_equal(model.covariate_columns, cohort.covariate_columns)
    assert all(scoring.alpha[2] == 0.0 for scoring in model.scoring[:2]) and model.scoring[2].alpha[2] != 0.0
    for field in dataclasses.fields(FitCertificate):
        value = getattr(fitted, field.name)
        if str(field.type) == "tuple[str, ...]":
            assert model.refusals == value
        elif str(field.type).startswith("tuple["):
            counts = model.certificate[f"{field.name}_count"]
            np.testing.assert_array_equal(counts, [entry.shape[0] for entry in value])
            for index, entry in enumerate(value):
                np.testing.assert_array_equal(model.certificate[field.name][index, : counts[index]], entry)
                assert np.all(np.isnan(model.certificate[field.name][index, counts[index] :]))
        elif str(field.type) == "int":
            assert model.fit_counts[field.name] == value
        else:
            np.testing.assert_array_equal(model.certificate[field.name], value)
    assert model.provenance.store_digest == tree_digest(store_root)
    assert model.provenance.sites_digest == sites_digest(store_root)
    assert model.provenance.cohort_digest == cohort_digest(cohort.research_ids)
    assert model.provenance.offset_digest == offset_digest(None)


def test_a_fit_names_the_model_that_did_not_converge(tmp_path: Path, store_root: Path, driver: _StubDriver, caplog) -> None:
    cohort = _cohort(np.random.default_rng(7))
    model = fit_model.fit(_request(store_root, cohort.arguments(), tmp_path, 7))
    np.testing.assert_array_equal(model.certificate["outer_criterion_met"], driver.results[0].certificate.outer_criterion_met)
    warned = [record.getMessage().split(" DID NOT CONVERGE")[0] for record in caplog.records if "DID NOT CONVERGE" in record.getMessage()]
    assert warned == [cohort.model_names[1]]


def test_the_provenance_identifies_the_whole_fitting_problem(tmp_path: Path, store_root: Path, driver: _StubDriver) -> None:
    """I11: the cohort digest sorts, so it is blind to which store column each person was read from and to every
    model's own training set. The problem digest is not, and the prior digest identifies the schema the saved
    hyperparameters are written on."""
    cohort = _cohort(np.random.default_rng(8))
    base = fit_model.fit(_request(store_root, cohort.arguments(), tmp_path / "a", 5)).provenance
    order = np.argsort(cohort.research_ids)

    def reordered(**change: Any) -> Any:
        rows = {name: getattr(cohort, name) for name in ("research_ids", "store_columns", "covariates", "targets", "training")}
        moved = {name: [values[index] for index in order] if name == "research_ids" else values[order] for name, values in rows.items()}
        return dataclasses.replace(cohort, **(moved | change))

    # The same people, the same store columns, the same models: one cohort, a different fitting problem.
    permuted = fit_model.fit(_request(store_root, reordered().arguments(), tmp_path / "b", 5)).provenance
    assert permuted.cohort_digest == base.cohort_digest and permuted.problem_digest != base.problem_digest
    # The same people in the same order, re-bound to other store columns.
    rebound = reordered(store_columns=cohort.store_columns[order][::-1])
    other = fit_model.fit(_request(store_root, rebound.arguments(), tmp_path / "c", 5)).provenance
    assert other.cohort_digest == base.cohort_digest and other.problem_digest != permuted.problem_digest
    # One model's training set moved, with every other input the same.
    moved = cohort.training.copy()
    moved[np.flatnonzero(moved[:, 1])[0], 1] = False
    held = fit_model.fit(_request(store_root, cohort.arguments() | {"training": moved}, tmp_path / "d", 5)).provenance
    assert held.problem_digest != base.problem_digest
    # People outside training who had no target are now held out, so their genotypes no longer count. Which target they have says nothing.
    known, other_known = (
        fit_model.request_problem(_request(store_root, cohort.arguments() | {"targets": np.where(cohort.training, cohort.targets, value)}, tmp_path / "g", 5)) for value in (0.0, 7.0)
    )
    assert known == other_known != base.problem_digest
    # The prior schema is the driver's, and the same problem twice gives the same provenance.
    assert base.prior_digest == fit_model.fit(_request(store_root, cohort.arguments(), tmp_path / "e", 5)).provenance.prior_digest
    assert base.problem_digest == fit_model.fit(_request(store_root, cohort.arguments(), tmp_path / "f", 5)).provenance.problem_digest


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda cohort: {"store_columns": np.concatenate([cohort.store_columns[:1], cohort.store_columns[:-1]])}, "distinct store samples"),
        (lambda cohort: {"store_columns": np.where(np.arange(_COHORT) == 0, _SAMPLES, cohort.store_columns)}, "distinct store samples"),
        (lambda cohort: {"research_ids": cohort.research_ids[:-1]}, "one distinct id"),
        (lambda cohort: {"research_ids": [cohort.research_ids[1], *cohort.research_ids[1:]]}, "one distinct id"),
        (lambda cohort: {"covariates": np.column_stack([np.ones(_COHORT), cohort.covariates])}, "covariates"),
        (lambda cohort: {"covariates": np.where(np.arange(_COHORT)[:, None] < 2, np.nan, cohort.covariates)}, "finite; there is no value of '.*' for 2 people"),
        (lambda cohort: {"covariate_columns": cohort.covariate_columns[:2]}, "covariate_columns"),
        (lambda cohort: {"covariate_columns": cohort.covariate_columns.astype(np.int64)}, "covariate_columns"),
        (lambda cohort: {"targets": np.where(cohort.training, cohort.targets, np.nan)[:, :2]}, "targets and training"),
        (lambda cohort: {"targets": np.where(np.arange(_COHORT)[:, None] == 0, np.nan, cohort.targets)}, "finite; there is no value of '.*' for 1 person"),
        (lambda cohort: {"targets": np.where(cohort.training & (np.arange(3) == 2), 0.5, cohort.targets)}, "other than 0 and 1"),
        (lambda cohort: {"trait_types": cohort.trait_types[:2]}, "one entry per model"),
        (lambda cohort: {"log_variance_offset": np.zeros(_VARIANTS - 1)}, "log reliability"),
        (lambda cohort: {"log_variance_offset": np.full(_VARIANTS, 0.1)}, "log reliability"),
        (lambda cohort: {"log_variance_offset": np.full(_VARIANTS, np.nan)}, "log reliability"),
        # Validated before conversion: a coercion that would silently change what the input means is refused.
        (lambda cohort: {"training": cohort.training.astype(np.int64)}, "not a training flag"),
        (lambda cohort: {"training": cohort.training.astype(np.float64)}, "not a training flag"),
        (lambda cohort: {"store_columns": cohort.store_columns.astype(np.float64) + 0.5}, "1-D integer array"),
        (lambda cohort: {"store_columns": cohort.store_columns[0]}, "1-D integer array"),
        (lambda cohort: {"store_columns": cohort.store_columns.astype(str)}, "1-D integer array"),
        (lambda cohort: {"covariates": cohort.covariates.astype(str)}, "covariates"),
        (lambda cohort: {"covariates": cohort.covariates[:, 0]}, "covariates"),
        (lambda cohort: {"targets": cohort.targets.astype(str)}, "targets and training"),
        (lambda cohort: {"log_variance_offset": np.zeros(_VARIANTS).astype(str)}, "log reliability"),
        # Refused before Stage 0 reads the store, not after the fit.
        (lambda cohort: {"model_names": (cohort.model_names[0], *cohort.model_names[1:-1], cohort.model_names[0])}, "distinct model names"),
        (lambda cohort: {"training": np.column_stack([np.zeros(_COHORT, bool), cohort.training[:, 1:]])}, "no training rows"),
    ],
)
def test_fit_refuses_a_cohort_that_does_not_line_up(tmp_path: Path, store_root: Path, driver: _StubDriver, change: Any, message: str) -> None:
    cohort = _cohort(np.random.default_rng(4))
    with pytest.raises(ValueError, match=message):
        _request(store_root, cohort.arguments() | change(cohort), tmp_path, 5)
    assert driver.calls == []


def test_the_seed_is_fixed_by_the_store_and_the_cohort(tmp_path: Path, store_root: Path) -> None:
    ids = [f"person{index}" for index in range(5)]
    with DosageStore.open(store_root) as store:
        assert fit_model.cohort_seed(store, ids) == fit_model.cohort_seed(store, ids[::-1])
        assert fit_model.cohort_seed(store, ids) != fit_model.cohort_seed(store, ids[1:])


def _save_cohort(path: Path, cohort: _Cohort) -> None:
    np.savez(
        path,
        research_ids=np.array(cohort.research_ids),
        store_columns=cohort.store_columns,
        covariates=cohort.covariates,
        covariate_names=np.array(cohort.covariate_names),
        covariate_columns=cohort.covariate_columns,
        targets=cohort.targets,
        training=cohort.training,
        model_names=np.array(cohort.model_names),
        trait_types=np.array([trait_type.value for trait_type in cohort.trait_types]),
    )


def test_a_trait_without_a_fit_is_named_failed(
    tmp_path: Path, store_root: Path, driver: _StubDriver, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing(**arguments):
        fitted = driver(**arguments)
        return dataclasses.replace(fitted, certificate=dataclasses.replace(fitted.certificate, refusals=(f"model 1: {FIT_FAILED}no start",)))

    monkeypatch.setattr(fit_model, "fit_models", failing)
    cohort = _cohort(np.random.default_rng(5))
    _save_cohort(tmp_path / "cohort.npz", cohort)
    failed = {cohort.model_names[1]: "no start"}
    assert write_model(store_root, tmp_path / "cohort.npz", tmp_path / "model", cpu_budget()) == failed == load_model(tmp_path / "model").failed


def test_a_store_goes_through_fit_and_score_to_the_held_out_predictions(tmp_path: Path, store_root: Path, driver: _StubDriver) -> None:
    cohort = _cohort(np.random.default_rng(5))
    _save_cohort(tmp_path / "cohort.npz", cohort)
    assert write_model(store_root, tmp_path / "cohort.npz", tmp_path / "model", cpu_budget()) == {}
    assert sorted(path.name for path in tmp_path.iterdir()) == ["cohort.npz", "model", "store"]
    with DosageStore.open(store_root) as store:
        assert driver.calls[0]["seed"] == fit_model.cohort_seed(store, cohort.research_ids)
    held_out = ~cohort.training[:, 0]
    np.savez(tmp_path / "people.npz", sample_indices=cohort.store_columns[held_out], covariates=cohort.covariates[held_out],
             covariate_names=np.array(cohort.covariate_names))
    assert write_predictions(tmp_path / "model", store_root, tmp_path / "people.npz", tmp_path / "scores.npz", cpu_budget()) == {}
    model = load_model(tmp_path / "model")
    signed = DosageStore.open(store_root).read_codes(0, _VARIANTS).astype(np.float64) - CODES_PER_DOSAGE
    with np.load(tmp_path / "scores.npz") as scores:
        assert tuple(scores["model_names"]) == cohort.model_names
        for index, scoring in enumerate(model.scoring):
            standardized = (signed[:, cohort.store_columns[held_out]] - scoring.signed_means[:, None]) / scoring.signed_scales[:, None]
            linear = standardized.T @ scoring.coefficients + scoring.alpha[0] + cohort.covariates[held_out] @ scoring.alpha[1:]
            rounding = np.finfo(np.float64).eps * (np.abs(standardized.T) @ np.abs(scoring.coefficients) + np.abs(linear)) * _VARIANTS
            np.testing.assert_allclose(scores["linear_predictor"][:, index], linear, rtol=0.0, atol=float(np.max(rounding)))
    expected = predict(model, DosageStore.open(store_root), cohort.store_columns[held_out], cohort.covariates[held_out], cpu_budget())
    with np.load(tmp_path / "scores.npz") as scores:
        # The command's blocks follow the machine's threads and this call's its budget's, so a binary mean, which reads
        # the draws' variance, agrees to its sums' rounding: eps per variant of the size the sum reaches.
        rounding = np.finfo(np.float64).eps * _VARIANTS * np.maximum(np.abs(expected.predictive_mean), 1.0)
        np.testing.assert_allclose(scores["predictive_mean"], expected.predictive_mean, rtol=0.0, atol=float(np.max(rounding)))
    with pytest.raises(FileExistsError):
        write_model(store_root, tmp_path / "cohort.npz", tmp_path / "model", cpu_budget())
    assert len(driver.calls) == 1


def test_a_failed_fit_command_leaves_its_restart_units_for_the_next_one(
    tmp_path: Path, store_root: Path, driver: _StubDriver, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    _save_cohort(tmp_path / "cohort.npz", _cohort(np.random.default_rng(5)))
    asked = store_root, tmp_path / "cohort.npz", tmp_path / "model", cpu_budget()
    completed = _StubDriver.__call__

    def stopped(self: _StubDriver, **arguments: Any) -> _StubFit:
        with Unit(arguments["work_dir"] / "restart" / "models" / "0", arguments["identity"]).make():
            pass
        raise RuntimeError("stopped")

    def resumed(self: _StubDriver, **arguments: Any) -> _StubFit:
        assert arguments["restart"] == arguments["work_dir"] / "restart" and Unit(arguments["restart"] / "models" / "0", arguments["identity"]).record() is not None
        return completed(self, **arguments)

    monkeypatch.setattr(_StubDriver, "__call__", stopped)
    with pytest.raises(RuntimeError, match="stopped"):
        write_model(*asked)
    assert not (tmp_path / "model").exists()
    told = capsys.readouterr().err
    assert f"the same command goes on from {tmp_path / '.model.work'}" in told
    names = _cohort(np.random.default_rng(5)).model_names
    assert all(f"trait {index + 1} of {len(names)} is {name}, with " in told for index, name in enumerate(names)) and " of them cases" in told
    monkeypatch.setattr(_StubDriver, "__call__", resumed)
    assert write_model(*asked) == {}
    assert sorted(path.name for path in tmp_path.iterdir()) == ["cohort.npz", "model", "store"]


def test_a_work_folder_that_cannot_be_removed_does_not_cost_the_finished_model(
    tmp_path: Path, store_root: Path, driver: _StubDriver, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    cohort = _cohort(np.random.default_rng(5))
    _save_cohort(tmp_path / "cohort.npz", cohort)

    def busy(path: str, **keywords: Any) -> None:
        raise OSError(errno.ENOTEMPTY, "Directory not empty", str(path))

    monkeypatch.setattr(os, "rmdir", busy)
    fit_model.write_model(store_root, tmp_path / "cohort.npz", tmp_path / "model", cpu_budget())
    assert load_model(tmp_path / "model").model_names == cohort.model_names
    assert "could not remove" in capsys.readouterr().err


@pytest.mark.parametrize("change, message", [
    ({"weights": np.ones(_COHORT)}, "not expected ['weights']"), ({"trait_types": np.array(["ordinal"])}, "'binary' or 'quantitative'"),
])
def test_the_fit_refuses_a_cohort_file_it_would_misread(
    tmp_path: Path, store_root: Path, driver: _StubDriver, change: dict[str, Any], message: str
) -> None:
    cohort = _cohort(np.random.default_rng(6))
    _save_cohort(tmp_path / "cohort.npz", cohort)
    with np.load(tmp_path / "cohort.npz") as arrays:
        np.savez(tmp_path / "changed.npz", **{**arrays, **change})
    with pytest.raises(InputError, match=re.escape(message)):
        write_model(store_root, tmp_path / "changed.npz", tmp_path / "model", cpu_budget())
    assert driver.calls == [] and sorted(path.name for path in tmp_path.iterdir()) == ["changed.npz", "cohort.npz", "store"]
