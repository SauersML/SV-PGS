"""The real engine behind fit_model.fit and the bench-real adapter, on synthetic data.

Machinery checks only: the fit is certified at the draw count's tolerance, the artifact round-trips, and scoring the
store reproduces the fitted model's in-sample predictor. Accuracy is measured in ``benchmarks``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import os
import re
import threading
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_info, threadpool_limits

from sv_pgs import fit_model, full_data_fit, law_learning, memory_broker, null_fit, prior_search, stage2_wiring, tilted_laws
from sv_pgs.artifact import load_model, predict, save_model
from sv_pgs.cli import FAILED_FITS, main
from sv_pgs.code_arrays import write_column
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.config import TraitType, VariantClass
from sv_pgs.dosage_store import (
    CODES_PER_DOSAGE,
    VARIANT_CLASSES,
    VARIANT_CLASS_LEGEND,
    DosageStore,
    VariantTable,
    variant_column_directory,
    write_dosage_store,
)
from sv_pgs.fast_scoring import SIGNED_CODE_OFFSET
from sv_pgs.finished import discard
from sv_pgs.fit_memory import (
    FitSize,
    curvature_bytes,
    design_bytes,
    modes_bytes,
    once_bytes,
    search_bytes,
    set_bytes,
    unasked_bytes,
)
from sv_pgs.full_data_fit import card_bytes, fit_bytes, order_bytes
from sv_pgs.memory_broker import DEVICE_PIECE_BYTES, HOST_PIECE_BYTES, TooLittleMemory
from sv_pgs.model_acceptance import acceptance, ending_notes, failures
from sv_pgs.product_statistics import compute_product_statistics
from sv_pgs.stage2_wiring import Memory, fit_places, host_beside_card, host_memory
from sv_pgs.training_codes import TrainingCodes
from tests.engine_support import patch_engine
from tests.budgets import cpu_budget, cuda_budget
from tests.stores import trait_request, trait_store, write_store


def _fit(store: DosageStore, covariate: np.ndarray | None, targets: np.ndarray, training: np.ndarray, work_dir: Path, seed: int, **changes):
    """``fit_models`` on every sample's row: a quantitative trait per column of ``targets``, adjusted for a constant and
    ``covariate`` (None: the constant alone)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    constant = np.ones((store.n_samples, 1))
    covariates = constant if covariate is None else np.column_stack([constant, covariate])
    models = training.shape[1]
    arguments = dict(
        store_columns=np.arange(store.n_samples, dtype=np.int64), covariates=covariates, covariate_columns=np.ones((models, covariates.shape[1]), dtype=bool),
        trait_types=(TraitType.QUANTITATIVE,) * models, log_variance_offset=None, budget=cpu_budget(), draw_count=16,
    )
    return stage2_wiring.fit_models(store=store, targets=targets, training=training, work_dir=work_dir, seed=seed, **{**arguments, **changes})


def _one_trait(root: Path):
    """``trait_store``'s one trait, its last fifth held out: (store, covariate, targets [n, 1], training [n, 1])."""
    store, covariate, targets, _genetic = trait_store(root, 7)
    return store, covariate, targets[:, None], (np.arange(store.n_samples) < store.n_samples * 4 // 5)[:, None]


def _above_median(values: np.ndarray) -> np.ndarray:
    """A yes/no trait of each column: who lies above its median."""
    return (values > np.median(values, axis=0)).astype(np.float64)


def _one_disease(root: Path):
    """``_one_trait`` as a yes/no trait."""
    store, covariate, targets, training = _one_trait(root)
    return store, covariate, _above_median(targets), training


@pytest.fixture
def one_fixed_point(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every yes/no fit ends at its starts' fixed point: the wiring around the fit is under test, not the empirical Bayes loop."""
    def ended(prior, starts, oracle, working_bytes, tolerance, courses):
        assert all(point is not None for point in oracle(list(starts)))
        return full_data_fit._ended_fits(oracle, tolerance)

    monkeypatch.setattr(full_data_fit, "_timed_hyperparameters", ended)


def test_fit_runs_the_engine_and_the_saved_model_scores_the_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, covariate, targets, _genetic = trait_store(tmp_path / "store", 7)
    targets, samples = _above_median(targets), store.n_samples
    training = np.arange(samples) < samples * 4 // 5
    original_gaussian = stage2_wiring.DualGaussian
    fitted_sample_counts = []

    def training_only_gaussian(**arguments):
        fitted_sample_counts.append(arguments["source"].sample_count)
        assert arguments["training"].shape == (int(training.sum()), 1)
        assert np.all(arguments["training"] == 1)
        return original_gaussian(**arguments)

    monkeypatch.setattr(stage2_wiring, "DualGaussian", training_only_gaussian)
    # The outer loop's log and each joint trial's start state (``prior_search._path_gain``), in order.

    events: list = []
    path_gain, engine_log = prior_search._path_gain, prior_search.log
    patch_engine(monkeypatch, "_path_gain", lambda prior, start, end, move: (events.append(start), path_gain(prior, start, end, move))[1])
    patch_engine(monkeypatch, "log", lambda message: (events.append(message), engine_log(message))[1])
    model = fit_model.fit(trait_request(store, covariate, targets, training, tmp_path, trait_types=(TraitType.BINARY,)))
    assert model.certificate["remaining_gain"][0] <= 0.5 / fit_model.DRAW_COUNT
    # A plan that does not certify from a state whose x is not polished takes its joint trial only where the model
    # predicts more than the state's error; otherwise x polishes first (``fit_hyperparameters``' plan). Here the
    # second plan predicted 0.007 nats against the state's error 0.011: its trial was refused, and the inner step that followed
    # was that trial's own move in x. Both choices count: from the learned single variance a fit can certify by polishing alone.
    planned: dict[str, tuple[float, float]] = {}
    start = None
    trials = polished_first = 0
    for event in events:
        if not isinstance(event, str):
            start = event
            continue
        if (found := re.search(r"model (\d+) plan \d+: predicted gain (\S+), remaining (\S+) ", event)) is not None:
            planned[found.group(1)] = (float(found.group(2)), float(found.group(3)))
        elif (found := re.search(r"model \d+ polishes before its trial: predicted (\S+) \+ remainder \S+ within the state's error (\S+)$", event)) is not None:
            polished_first += 1
            assert float(found.group(1)) <= float(found.group(2)), event
        elif (found := re.search(r"model (\d+) joint trial at fraction 1 of", event)) is not None and start is not None:
            predicted, remaining = planned[found.group(1)]
            trials += 1
            assert start.polished or start.at_resolution or remaining <= 0.5 / fit_model.DRAW_COUNT or predicted > start.error * (1.0 - 1e-3), event
            start = None
    assert trials + polished_first
    assert model.certificate["budget_unresolved"][0] == 0
    save_model(tmp_path / "model", model)
    loaded = load_model(tmp_path / "model")
    prediction = predict(loaded, store, np.arange(samples), covariate[:, None], cpu_budget())
    assert np.all(np.isfinite(prediction.predictive_mean)) and np.all(prediction.predictive_variance > 0.0)
    assert fitted_sample_counts == [int(training.sum())]
    assert prediction.predictive_mean.shape == (samples, 1)


def test_the_fit_log_records_the_learned_length_curve(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # The learned length smooth's shift of the log prior variance reaches the fit log, per class and decade of length:
    # here the store's one class, its records given lengths over five decades.

    store, covariate, targets, _genetic = trait_store(tmp_path / "store", 7)
    store.variant_table.annotations["sv_length"] = np.exp(np.random.default_rng(9).uniform(0.0, np.log(1e5), store.n_variants))
    _fit(store, covariate, _above_median(targets)[:, None], np.ones((store.n_samples, 1), dtype=bool), tmp_path / "work", 1, draw_count=4, trait_types=(TraitType.BINARY,))
    assert "sv_length's shift of the log prior variance by decade, per class (mean zero within a class): snv [1e0: " in capsys.readouterr().err


@pytest.mark.parametrize("ends", ["fitted", "raised"])
def test_a_fit_gives_blas_one_thread_and_the_caller_s_setting_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_fixed_point, ends: str) -> None:
    class _Stopped(Exception):
        pass

    def blas_threads() -> list[int]:
        return [library["num_threads"] for library in threadpool_info() if library["user_api"] == "blas"]

    design, inside = stage2_wiring.annotation_design, []

    def watched(*arguments, **keywords):
        inside.append(blas_threads())
        if ends == "raised":
            raise _Stopped
        return design(*arguments, **keywords)

    monkeypatch.setattr(stage2_wiring, "annotation_design", watched)
    store, covariate, targets, _genetic = trait_store(tmp_path / "store", 7)
    with threadpool_limits(3, user_api="blas"):
        assert set(blas_threads()) == {3}
        with contextlib.nullcontext() if ends == "fitted" else pytest.raises(_Stopped):
            _fit(store, covariate, _above_median(targets)[:, None], np.ones((store.n_samples, 1), dtype=bool), tmp_path / "work", 1, draw_count=4, trait_types=(TraitType.BINARY,))
        assert inside and all(set(threads) == {1} for threads in inside)
        assert set(blas_threads()) == {3}


def test_a_small_problem_with_three_effects_certifies(tmp_path: Path) -> None:
    generator = np.random.default_rng(9)
    dosage = generator.binomial(2, generator.uniform(0.05, 0.5, 50), size=(160, 50))
    causal = [2, 11, 25]
    covariate = generator.standard_normal(160)
    standardized = (dosage - dosage.mean(axis=0)) / dosage.std(axis=0)
    target = standardized[:, causal] @ [0.9, -0.7, 0.6] + 0.4 * covariate + generator.standard_normal(160)
    write_store(tmp_path / "store", [{"chr22": 1000 * dosage.T}])
    classes = np.zeros(50, dtype=np.uint8)
    classes[causal[1:]] = VARIANT_CLASSES.index(VariantClass.DELETION)
    write_column(variant_column_directory(tmp_path / "store", "chr22", "variant_class"), classes, {"legend": VARIANT_CLASS_LEGEND})
    fitted = _fit(
        DosageStore.open(tmp_path / "store"), covariate, target[:, None], np.ones((160, 1), dtype=bool), tmp_path / "work", 0, draw_count=64,
        annotated_prior=False,
    )
    assert fitted.certificate.outer_criterion_met[0], fitted.certificate.refusals


def test_both_reliability_sources_meet_one_contract(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A store's quality column and a caller's offsets are validated by the same function."""
    generator = np.random.default_rng(6)
    samples, records = 12, 5
    milli = (generator.binomial(2, 0.3, size=(records, samples)) * 1000).astype(np.int64)
    write_store(tmp_path / "store", [{"chr22": milli}])
    store = DosageStore.open(tmp_path / "store")

    # No quality column: perfect measurement, said out loud rather than assumed in silence.
    np.testing.assert_array_equal(stage2_wiring.store_log_reliability(store), np.zeros(records))
    assert "measured exactly" in capsys.readouterr().err

    store.variant_table.annotations["quality"] = np.array([1.0, 0.5, 0.0, 0.25, 0.75])
    np.testing.assert_allclose(stage2_wiring.store_log_reliability(store), [0.0, np.log(0.5), -np.inf, np.log(0.25), np.log(0.75)])

    for corrupt in ([1.0, 1.4, 0.5, 0.25, 0.75], [1.0, -0.3, 0.5, 0.25, 0.75], [1.0, np.nan, 0.5, 0.25, 0.75]):
        store.variant_table.annotations["quality"] = np.array(corrupt)
        with pytest.raises(ValueError, match="the store's quality column: every record's log reliability"):
            stage2_wiring.store_log_reliability(store)
        with pytest.raises(ValueError, match="the caller's log_variance_offset: every record's log reliability"):
            stage2_wiring.store_log_reliability(store, np.array(corrupt) - 0.9)

    with pytest.raises(ValueError, match="the caller's log_variance_offset: every record's log reliability"):
        _fit(
            store, None, np.zeros((samples, 1)), np.ones((samples, 1), dtype=bool), tmp_path / "fit", 1,
            log_variance_offset=np.array([0.0, 0.0, 0.3, 0.0, 0.0]),
        )


def test_the_covariates_covariance_covers_every_direction_of_their_coefficients() -> None:
    """Two covariates equal but for 1e-9 of their size: the data still give both a coefficient, whose variance is then large and not zero."""
    rng = np.random.default_rng(12)
    first = rng.standard_normal(400)
    covariates = np.column_stack([np.ones(400), first, first + 1e-9 * rng.standard_normal(400)])
    fit = null_fit.covariate_least_squares(covariates, rng.standard_normal(400))
    inverse = np.linalg.inv(np.linalg.qr(covariates, mode="r"))
    assert fit.degrees == 397
    # Either side's relative error is the condition number, about 1e9, times eps and the dimensions.
    np.testing.assert_allclose((fit.spread @ fit.spread.T)[1:, 1:], (inverse @ inverse.T)[1:, 1:], rtol=1e-4)


def _with_a_covariate(root: Path, trait_type: TraitType, unit: float = 1.0):
    """A trait that a covariate x moves as much as its noise does: its genotypes in codes, its values, x, and a function that fits it with other values in place of x (fit, covariates)."""
    generator = np.random.default_rng(31)
    people, binary = 88, trait_type == TraitType.BINARY
    milli = (generator.binomial(2, 0.3, size=(60, people)) * 1000).astype(np.int64)
    write_store(root / "store", [{"chr22": milli}])
    covariate, values = generator.standard_normal(people), generator.normal(size=people)
    values += milli[3] / 1000 + covariate
    targets = (values > np.median(values)).astype(float) if binary else unit * values

    def fit_with(name: str, given: np.ndarray):
        fitted = _fit(DosageStore.open(root / "store"), given, targets[:, None], np.ones((people, 1), dtype=bool), root / name, 1, trait_types=(trait_type,))
        assert fitted.scoring[0].store_rows.size
        return fitted, np.column_stack([np.ones(people), given])

    return milli * CODES_PER_DOSAGE / 1000, targets, covariate, fit_with


def test_a_yes_no_trait_s_covariate_that_hardly_varies_is_worth_what_it_is_in_another_unit(tmp_path: Path, one_fixed_point: None) -> None:
    """7 + 1e-9 x made C'C and its inverse lose every digit of the target's own square, so the start's variance came out below zero and the fit ended."""
    _codes, _targets, covariate, fit_with = _with_a_covariate(tmp_path, TraitType.BINARY)
    found = []
    for name, given in (("plain", covariate), ("narrow", 7.0 + 1e-9 * covariate)):
        fitted, design = fit_with(name, given)
        (scoring,) = fitted.scoring
        found.append((scoring.coefficients, design @ scoring.alpha, np.sum(np.square(design @ scoring.covariate_spread), axis=1), fitted.noise_variance))
    for plain, narrow in zip(*found, strict=True):
        np.testing.assert_allclose(narrow, plain, rtol=0, atol=1e-4 * np.max(np.abs(plain)))


@pytest.mark.parametrize("unit", [1e-3, 1.0, 1e3])
def test_a_measured_trait_s_covariate_that_hardly_varies_is_worth_what_it_is_in_another_unit(tmp_path: Path, unit: float) -> None:
    """The two covariates span the same (``test_column_space``), but one rounding that decides a step otherwise shifts all later random numbers: the fits are two draws of one posterior. What
    they predict lies apart by the error that their chains state, and a fit that has lost the covariate lies further away."""
    codes, targets, covariate, fit_with = _with_a_covariate(tmp_path, TraitType.QUANTITATIVE, unit)
    plain_design = np.column_stack([np.ones(covariate.size), covariate])
    of_covariates = plain_design @ np.linalg.lstsq(plain_design, targets, rcond=None)[0]
    found = []
    for name, given in (("plain", covariate), ("narrow", 7.0 + 1e-9 * covariate), ("lost", np.ones(covariate.size))):
        fitted, design = fit_with(name, given)
        (scoring,), (noise,), (error,) = fitted.scoring, fitted.noise_variance, fitted.certificate.chains_error
        own = codes[scoring.store_rows]
        predicted = scoring.coefficients @ ((own - own.mean(axis=1, keepdims=True)) / scoring.signed_scales[:, None]) + design @ scoring.alpha
        # What is left of the score beside the covariates is the prediction less theirs, and the chains' error is a share of its square.
        found.append((predicted, error * np.sum(np.square(predicted - of_covariates)), noise))
    (plain, error, noise), (narrow, other_error, other_noise), (lost, _error, more_noise) = found
    assert np.sum(np.square(narrow - plain)) < 9.0 * (error + other_error) < np.sum(np.square(lost - plain))
    # The 32 chains know the noise to about a fifth each. Without the covariate it is twice as large.
    assert other_noise == pytest.approx(noise, rel=0.2) and more_noise > 1.2 * noise


def _made(path: Path) -> Path:
    path.mkdir(parents=True)
    return path


def test_a_record_that_varies_only_as_a_covariate_does_has_no_effect(tmp_path: Path, one_fixed_point: None) -> None:
    """The start lattice reached to the largest effect any record allows, which was infinite for one the covariates explain."""
    generator = np.random.default_rng(9)
    group = np.arange(150) % 5 == 0
    milli = (generator.binomial(2, 0.3, size=(40, 150)) * 1000).astype(np.int64)
    milli[7] = 1000 * group
    write_store(tmp_path / "store", [{"chr22": milli}])
    targets = 0.5 * milli[3] / 1000 + group + generator.normal(size=150)
    (scoring,) = _fit(DosageStore.open(tmp_path / "store"), group.astype(float), targets[:, None], np.ones((150, 1), dtype=bool), tmp_path / "work", 1).scoring
    np.testing.assert_array_equal(scoring.store_rows, np.delete(np.arange(40), 7))
    assert np.isfinite(scoring.coefficients).all() and abs(scoring.alpha[1] - 1) < 1


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("monomorphic_store", "no store record carries signal"),
        ("monomorphic_on_training", "no candidate record varies on these training rows"),
        ("covariates_explain_the_target", "explain every training target to working precision"),
        ("one_value", "all 40 people it learns from have the same value, 3.5"),
    ],
)
def test_a_training_set_with_no_genetic_column_fits_the_covariates_alone(tmp_path: Path, case: str, reason: str) -> None:
    """I07: no candidate record, every candidate monomorphic on the training rows, and a phenotype the covariates
    explain to working precision are covariate-only outcomes of the model, not crashes. They raised ValueError from
    .max() on an empty bincount and from arange in the start lattice at a zero residual variance."""
    generator = np.random.default_rng(6)
    samples, records = 40, 12
    training = np.ones(samples, dtype=bool)
    targets, covariate = generator.normal(size=samples), None
    if case == "monomorphic_store":
        milli = np.zeros((records, samples), dtype=np.int64)
    elif case == "monomorphic_on_training":
        training = np.arange(samples) < samples // 2
        milli = (generator.binomial(2, 0.3, size=(records, samples)) * 1000).astype(np.int64)
        milli[:, training] = 0
    else:
        milli = (generator.binomial(2, 0.3, size=(records, samples)) * 1000).astype(np.int64)
        targets = np.full(samples, 3.5)
        if case == "covariates_explain_the_target":
            covariate = generator.normal(size=samples)
            targets += 2.0 * covariate
    write_store(tmp_path / "store", [{"chr22": milli}])
    store = DosageStore.open(tmp_path / "store")
    fitted = _fit(store, covariate, targets[:, None], training[:, None], tmp_path / "work", 1)
    (scoring,) = fitted.scoring
    expected = [float(np.mean(targets[training]))] if covariate is None else [3.5, 2.0]
    assert scoring.store_rows.shape == (0,) and scoring.coefficients.shape == (0,)
    np.testing.assert_allclose(scoring.alpha, expected, rtol=0.0, atol=1e-12)
    (refusal,) = fitted.certificate.refusals
    assert refusal.startswith("model 0: ") and reason in refusal
    assert fitted.certificate.outer_criterion_met.tolist() == [True]
    rows = int(training.sum())
    if case == "covariates_explain_the_target":
        # The residual is zero to the covariates' own rank tolerance, so the reported variance is below it, not a floor.
        resolution = max(rows, 1) * np.finfo(np.float64).eps * float(np.linalg.norm(targets[training]))
        expected_noise = 0.0
        assert 0.0 <= fitted.noise_variance[0] <= resolution * resolution / (rows - 1)
    else:
        expected_noise = float(np.sum((targets[training] - expected) ** 2) / (rows - 1))
        np.testing.assert_allclose(fitted.noise_variance, [expected_noise], rtol=1e-12, atol=1e-12)
    # The covariate-only model saves, loads and scores like any other: every person gets the covariate prediction.
    covariates = np.zeros((samples, 0)) if covariate is None else covariate[:, None]
    model = fit_model.fit(
        fit_model.FitRequest(
            store=store, store_columns=np.arange(samples, dtype=np.int64), covariates=covariates,
            covariate_names=("covariate",)[: covariates.shape[1]], covariate_columns=np.ones((1, covariates.shape[1]), dtype=bool), targets=targets[:, None],
            training=training[:, None], model_names=("trait/fold0",), trait_types=(TraitType.QUANTITATIVE,),
            research_ids=tuple(f"person{index}" for index in range(samples)), log_variance_offset=None,
            budget=cpu_budget(), work_dir=_made(tmp_path / "fit"), seed=2,
        )
    )
    save_model(tmp_path / "model", model)
    prediction = predict(load_model(tmp_path / "model"), store, np.arange(samples), covariates, cpu_budget())
    design = np.column_stack([np.ones(samples), covariates])
    np.testing.assert_allclose(prediction.predictive_mean[:, 0], design @ expected, rtol=0.0, atol=1e-12)
    # Its predictive variance is the noise's plus that of the covariates' own coefficients, sigma^2 / n for the constant alone.
    own = np.einsum("ij,ji->i", design, np.linalg.solve(design[training].T @ design[training], design.T))
    np.testing.assert_allclose(prediction.predictive_variance[:, 0], model.noise_variance[0] * (1.0 + own), rtol=1e-12, atol=0.0)
    assert expected_noise == 0.0 or abs(model.noise_variance[0] - expected_noise) <= 1e-12


def test_the_candidate_prefilter_keeps_every_record_stage0_keeps(tmp_path: Path) -> None:
    generator = np.random.default_rng(4)
    samples, records = 90, 200
    frequency = np.concatenate([np.zeros(10), generator.uniform(0.0, 0.03, size=100), generator.uniform(0.03, 0.5, size=90)])
    milli = (generator.binomial(2, frequency[:, None], size=(records, samples)) * 1000).astype(np.int64)
    write_store(tmp_path / "store", [{"chr22": milli}])
    store = DosageStore.open(tmp_path / "store")
    columns = np.arange(samples, dtype=np.int64)
    everything = np.arange(records, dtype=np.int64)
    candidates = stage2_wiring.stage0_candidates(store, columns, np.zeros(records))
    polymorphic = int(np.sum(np.ptp(milli, axis=1) > 0))
    assert candidates.shape[0] == polymorphic  # only the monomorphic records go
    codes = TrainingCodes(store, everything, columns)
    statistics = compute_product_statistics(store, codes, np.ones((samples, 1)), generator.normal(size=(samples, 1)), 1, cpu_budget(), 1 << 28)
    np.testing.assert_array_equal(np.asarray(statistics.active_rows), candidates)
    assert candidates.shape[0] < records


def test_models_of_one_trait_type_form_one_group_unless_one_trains_on_what_another_holds_out() -> None:
    generator = np.random.default_rng(3)
    rows = 30
    first = generator.uniform(size=rows) < 0.7
    second = first.copy()
    second[np.flatnonzero(first)[0]] = False
    # Models: two traits on the first rows, one on other rows, one on the first rows, two binary models, the second on other rows, and
    # another trait on the first rows again.
    training = np.column_stack([first, first, second, first, first, second, first])
    quantitative, binary = TraitType.QUANTITATIVE, TraitType.BINARY
    trait_types = (quantitative, quantitative, quantitative, quantitative, binary, binary, quantitative)
    # A row that a model doesn't train on has no target and only doesn't count for it, or has one and is held out.
    for elsewhere, expected in ((np.nan, [[0, 1, 2, 3, 6], [4, 5]]), (1.0, [[0, 1, 3, 6], [2], [4], [5]])):
        groups = stage2_wiring.model_groups(np.where(training, 0.0, elsewhere), training, trait_types)
        assert [group.tolist() for group in groups] == expected


def test_the_yes_no_traits_of_one_cohort_share_stage_0_and_are_each_the_model_they_are_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_fixed_point,
) -> None:
    """Five diseases of the same people. One has no case and one no certified start: both are failed, by name, and cost no other.
    Fitted one at a time, the job stops in the last one's fit, and the next goes on there, on the same Stage 0: the people's and that of the
    traits with these people and covariates. Side by side, each is the model it is alone."""
    store, covariate, trait, genetic = trait_store(tmp_path / "store", 7)
    noise = np.random.default_rng(3).standard_normal((store.n_samples, 2))
    liabilities = np.column_stack([trait, trait, genetic + noise[:, 0], trait, genetic + noise[:, 1]])
    labels = (liabilities > np.quantile(liabilities, [0.5, 0.5, 0.8, 0.7, 0.9], axis=0).diagonal()).astype(np.float64)
    labels[:, 1] = 0.0
    engine, stage0 = stage2_wiring.fit_empirical_bayes, stage2_wiring.compute_product_statistics
    beside = stage2_wiring.side_by_side
    fitted: list[int] = []  # a disease once more for a fit on a moved lattice
    passes: list[int] = []
    seated: list[int] = []
    stopping, most = [True], [1]

    def seats_of(source, jobs, seats, run, *more):
        seated.append(min(seats, most[0]))
        beside(source, jobs, seated[-1], run, *more)

    def watched(**arguments):
        response = np.asarray(arguments["gaussian"].targets)[:, 0]
        (disease,) = [column for column in range(5) if np.array_equal(response > 0.0, labels[:, column] == 1.0)]
        fitted.append(disease)
        if disease == 3:
            raise (FloatingPointError if most[0] == 1 else MemoryError)("a starting point has no certified fixed point (stub)")
        if disease == 4 and stopping[0]:
            raise KeyboardInterrupt
        return engine(**arguments)

    def counted(*arguments, **keywords):
        passes.append(1)
        return stage0(*arguments, **keywords)

    def fit(columns: list[int], name: str, **changes):
        training = np.ones((store.n_samples, len(columns)), dtype=bool)
        return _fit(store, covariate, labels[:, columns], training, tmp_path / name, 5, trait_types=(TraitType.BINARY,) * len(columns), identity={"store": "store"}, **changes)

    monkeypatch.setattr(stage2_wiring, "fit_empirical_bayes", watched)
    monkeypatch.setattr(stage2_wiring, "compute_product_statistics", counted)
    monkeypatch.setattr(stage2_wiring, "side_by_side", seats_of)
    with pytest.raises(KeyboardInterrupt):
        fit([0, 1, 2, 3, 4], "together")
    assert list(dict.fromkeys(fitted)) == [0, 2, 3, 4] and len(passes) == 2
    fitted.clear()
    stopping[0] = False
    in_turn = fit([0, 1, 2, 3, 4], "together")
    assert set(fitted) == {4} and len(passes) == 2
    fitted.clear()
    most[0] = 4
    side_by_side = fit([0, 1, 2, 3, 4], "side by side", budget=cpu_budget(1 << 32))
    assert set(fitted) == {0, 2, 3, 4} and len(passes) == 4 and seated == [1, 1, 4]
    alone = {disease: fit([disease], f"alone{disease}").scoring[0] for disease in (0, 2, 4)}
    for together in (in_turn, side_by_side):
        assert [bool(reason) for reason in failures(together.certificate.refusals, 5)] == [False, True, False, True, False]
        assert [scoring.store_rows.shape[0] > 0 for scoring in together.scoring] == [True, False, True, False, True]
        for disease, expected in alone.items():
            for name in ("coefficients", "alpha", "covariate_draws", "covariate_spread", "predictive_intercept_shift", "genetic_variance"):
                own = getattr(together.scoring[disease], name)
                np.testing.assert_allclose(own, getattr(expected, name), rtol=1e-6, atol=1e-9, err_msg=f"{disease}: {name}")


def test_a_model_fitted_first_is_kept_and_the_others_follow_on_the_same_stage_0(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_fixed_point) -> None:
    """Two traits of the same people are one group, and a third of fewer people is another. The second is fitted first and alone."""
    store, covariate, trait, genetic = trait_store(tmp_path / "store", 7)
    targets = np.column_stack([trait, genetic + np.random.default_rng(3).standard_normal(store.n_samples), trait])
    training = np.ones(targets.shape, dtype=bool)
    training[::4, 2] = False
    keep, stage0, kept, passes = stage2_wiring._keep, stage2_wiring.compute_product_statistics, [], []
    monkeypatch.setattr(stage2_wiring, "_keep", lambda unit, fit: (kept.append(unit.place.name), keep(unit, fit))[1])
    monkeypatch.setattr(stage2_wiring, "compute_product_statistics", lambda *arguments, **keywords: (passes.append(1), stage0(*arguments, **keywords))[1])

    def fit(name: str, **changes):
        return _fit(store, covariate, targets, training, tmp_path / name, 5, **{"identity": {"store": "store"}, **changes})

    for _again in range(2):  # the second has nothing left to do
        assert fit("parts", first=[1]) is None and kept == ["1"] and len(passes) == 2  # the group's records, and its traits' own people
    parts = fit("parts")
    assert sorted(kept) == ["0", "1", "2"] and len(passes) == 4
    assert [path.name for path in (tmp_path / "parts/restart").iterdir()] == ["models"]
    for own, expected in zip(parts.scoring, fit("together").scoring):
        for name in ("coefficients", "alpha", "covariate_draws"):
            np.testing.assert_allclose(getattr(own, name), getattr(expected, name), rtol=1e-6, atol=1e-9, err_msg=name)
    with pytest.raises(ValueError, match="without an identity no model is kept"):
        fit("nothing", identity=None, first=[1])


@pytest.mark.parametrize("trait_type", (TraitType.QUANTITATIVE, TraitType.BINARY))
def test_traits_with_their_own_people_and_covariates_are_fitted_together_and_each_as_it_is_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_fixed_point, trait_type: TraitType,
) -> None:
    """Three traits that leave out different people (measured ones: only the second leaves out any), two of them with a covariate that nobody else has and each with its own copy of the
    common one, 0 where the trait has no target. They read the genotypes together, and each one is to the bit what it is alone, also in another order: a measured one from its law on. Nobody
    who counts for the second carries one of the records, which so has no part in it."""
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7)
    generator = np.random.default_rng(4)
    shifted = trait + generator.standard_normal((3, store.n_samples)) * np.std(trait) / 4
    labels = shifted.T if trait_type == TraitType.QUANTITATIVE else np.column_stack([own > np.quantile(own, part) for own, part in zip(shifted, (0.5, 0.7, 0.6))]).astype(np.float64)
    training = generator.random(labels.shape) < ([1.0, 0.7, 1.0] if trait_type == TraitType.QUANTITATIVE else [0.9, 0.7, 0.8])
    codes = store.read_codes(0, store.n_variants)
    carried = codes != np.array([[np.bincount(record).argmax()] for record in codes])
    carriers = carried.sum(axis=1)
    rare = int(np.argmin(np.where(carriers < 10, store.n_samples, carriers)))
    training[:, 1] &= ~carried[rare]
    labels[~training] = np.nan
    constant, own_covariates = np.ones(store.n_samples), generator.standard_normal((store.n_samples, 2))
    covariates = np.column_stack([constant, *(np.where(training[:, [model]], np.column_stack([covariate, extra]), 0.0) for model, extra in (
        (0, own_covariates[:, 0]), (1, own_covariates[:, 1]), (2, covariate**2)))])
    chosen = np.array([[1, 1, 1, 0, 0, 0, 0], [1, 0, 0, 1, 1, 0, 0], [1, 0, 0, 0, 0, 1, 0]], dtype=bool)
    groups: list[list[int]] = []
    group_fit = stage2_wiring._fit_group
    monkeypatch.setattr(stage2_wiring, "_fit_group", lambda *arguments, **keywords: groups.append(arguments[10].tolist()) or group_fit(*arguments, **keywords))

    def fit(name: str, models: list[int]):
        fitted = _fit(
            store, None, labels[:, models], training[:, models], tmp_path / name, 5, trait_types=(trait_type,) * len(models), covariates=covariates,
            covariate_columns=chosen[models], budget=cpu_budget(1 << 32) if trait_type == TraitType.QUANTITATIVE else cpu_budget(),
        )
        laws.append(dict(zip(models, zip(fitted.hyperparameters, fitted.noise_variance, strict=True), strict=True)))
        return fitted.scoring

    laws: list[dict] = []
    beside: list[int] = []  # how many traits each of the learner's reads was for
    learners_read = law_learning.one_read
    monkeypatch.setattr(law_learning, "one_read", lambda source, wanted: beside.append(len(wanted)) or learners_read(source, wanted))
    together, turned = fit("together", [0, 1, 2]), fit("turned", [2, 1, 0])[::-1]
    assert groups == [[0, 1, 2]] * 2
    assert trait_type == TraitType.BINARY or max(beside) == 3, "the measured traits didn't learn in the same reads"
    alone = [fit(f"alone{model}", [model])[0] for model in range(3)]
    assert [rare in scoring.store_rows for scoring in (*together, *alone)] == [True, False, True] * 2
    assert all(np.all(np.isfinite(values)) for scoring in alone for values in (scoring.coefficients, scoring.posterior_draws.tile(0, scoring.coefficients.size)))
    if trait_type == TraitType.QUANTITATIVE:  # before the scores: where a law differs, the chains can't be the same
        for shared in laws[:2]:
            for model, own in enumerate(laws[2:]):
                (law, noise), (expected_law, expected_noise) = shared[model], own[model]
                for field in dataclasses.fields(expected_law):
                    np.testing.assert_array_equal(getattr(law, field.name), getattr(expected_law, field.name), err_msg=f"{model}: its law's {field.name}")
                assert noise == expected_noise, model
    for found in (together, turned):
        for model, expected in enumerate(alone):
            for name in ("store_rows", "signed_means", "signed_scales", "coefficients", "alpha", "covariate_draws", "covariate_spread", "predictive_intercept_shift"):
                np.testing.assert_array_equal(getattr(found[model], name), getattr(expected, name), err_msg=f"{model}: {name}")
            drawn, own = found[model].posterior_draws.arrays(), expected.posterior_draws.arrays()
            assert drawn.keys() == own.keys()
            for name, values in own.items():
                np.testing.assert_array_equal(drawn[name], values, err_msg=f"{model}: its draws' {name}")
            np.testing.assert_array_equal(expected.alpha != 0.0, chosen[model])


def test_yes_no_traits_with_their_own_people_and_covariates_tell_each_other_what_they_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_fixed_point) -> None:
    """Through ``fit_model.fit``: the fits give everybody's genetic score, also where a trait doesn't count somebody and its covariates are 0, and each trait keeps its records and columns."""
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7)
    generator = np.random.default_rng(4)
    shifted = trait + generator.standard_normal((2, store.n_samples)) * np.std(trait) / 4
    labels = np.column_stack([own > np.quantile(own, part) for own, part in zip(shifted, (0.5, 0.7))]).astype(np.float64)
    training = generator.random(labels.shape) < [0.9, 0.7]
    codes = store.read_codes(0, store.n_variants)
    carried = codes != np.array([[np.bincount(record).argmax()] for record in codes])
    carriers = carried.sum(axis=1)
    rare = int(np.argmin(np.where(carriers < 10, store.n_samples, carriers)))
    training[:, 1] &= ~carried[rare]
    labels[~training] = np.nan
    covariates = np.column_stack([np.where(training[:, [model]], np.column_stack([covariate, generator.standard_normal(store.n_samples)]), 0.0) for model in range(2)])
    chosen, seen, with_relatives = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=bool), [], fit_model.with_relatives
    monkeypatch.setattr(fit_model, "with_relatives", lambda *arguments: seen.append(arguments) or with_relatives(*arguments))
    found = fit_model.fit(fit_model.FitRequest(
        store=store, store_columns=np.arange(store.n_samples, dtype=np.int64), covariates=covariates, covariate_names=("a", "b", "c", "d"), covariate_columns=chosen, targets=labels,
        training=training, model_names=("first", "second"), trait_types=(TraitType.BINARY,) * 2, research_ids=tuple(f"person{index}" for index in range(store.n_samples)),
        log_variance_offset=None, budget=cpu_budget(), work_dir=_made(tmp_path / "fit"), seed=5,
    ))
    fitted, design = seen[0][:2]
    (group, rows), = fitted.groups
    assert group.tolist() == [0, 1] and [rare in scoring.store_rows for scoring in found.scoring] == [True, False]
    for model, (before, after, people) in enumerate(zip(fitted.scoring, found.scoring, fitted.people)):
        signed, counts = codes[before.store_rows][:, rows] - SIGNED_CODE_OFFSET, training[rows, model]
        columns = (signed - before.signed_means[:, None]) / before.signed_scales[:, None]
        np.testing.assert_allclose(people.genetic, columns.T @ before.coefficients, rtol=0.0, atol=1e-6, err_msg=str(model))
        np.testing.assert_allclose(people.predictor[counts], people.genetic[counts] + design[rows][counts] @ before.alpha, rtol=0.0, atol=1e-6, err_msg=str(model))
        assert not people.weights[~counts].any() and after.draw_spread is not None
        np.testing.assert_array_equal(after.store_rows, before.store_rows)
        np.testing.assert_array_equal(after.alpha != 0.0, np.append(True, chosen[model]))


def test_traits_that_hold_far_more_than_their_leases_are_fitted_with_fewer_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], one_fixed_point: None,
) -> None:
    """By the count four have room side by side in 4 GB. Each holds 1.5 GB in arrays that no lease names, so two have: the others stop and go on later."""
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7)
    targets = trait[:, None] + np.random.default_rng(8).normal(0.0, 0.3 * np.std(trait), (store.n_samples, 4))
    training = np.repeat((np.arange(store.n_samples) < store.n_samples * 4 // 5)[:, None], 4, axis=1)
    lock, fitting, beside, unnamed = threading.Lock(), [], [], {"bytes": 0}
    monkeypatch.setattr(memory_broker, "process_bytes", lambda: len(fitting) * unnamed["bytes"])
    monkeypatch.setattr(memory_broker, "usable_host_bytes", lambda: 1 << 40)

    def holding(*arguments, real=stage2_wiring.fit_from_samples, **keywords):
        with lock:
            fitting.append(1)
        try:
            fit = real(*arguments, **keywords)
            beside.append(len(fitting))
            return fit
        finally:
            with lock:
                fitting.pop()

    monkeypatch.setattr(stage2_wiring, "fit_from_samples", holding)
    roomy = _fit(store, covariate, targets, training, tmp_path / "roomy", 3, budget=cpu_budget(4 << 30))
    assert "4 side by side" in "".join(capfd.readouterr()) and not fitting
    beside.clear()
    unnamed["bytes"] = 3 << 29
    fit = _fit(store, covariate, targets, training, tmp_path / "unnamed", 3, budget=cpu_budget(4 << 30))
    said = "".join(capfd.readouterr())
    assert "4 side by side" in said and "no room for one more beside the others" in said and "ran out of memory" not in said
    assert len(beside) >= 4 and max(beside) <= 2
    for own, other in zip(fit.scoring, roomy.scoring, strict=True):
        assert np.any(other.coefficients)
        np.testing.assert_array_equal(own.store_rows, other.store_rows)
        np.testing.assert_allclose(own.coefficients, other.coefficients, rtol=0.0, atol=1e-6 * np.max(np.abs(other.coefficients)))


def test_a_trait_s_prior_is_in_the_scale_of_the_group_also_where_all_its_records_vary_among_its_people(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The prior variance of an effect in the group's scale is the one in the trait's own times the squared ratio of the two scales."""
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7)
    codes, generator, seen = store.read_codes(0, store.n_variants).astype(np.float64), np.random.default_rng(6), []
    varying = np.ptp(codes, axis=1) > 0
    counted = generator.random(store.n_samples) < 0.6
    for record in np.flatnonzero(varying & (np.ptp(codes[:, counted], axis=1) == 0)):
        counted[np.flatnonzero(codes[record] != codes[record, np.flatnonzero(counted)[0]])[0]] = True

    def watched(**arguments):
        seen.append((arguments["prior"], arguments["own"][1]))
        raise MemoryError("seen (stub)")

    monkeypatch.setattr(stage2_wiring, "fit_empirical_bayes", watched)
    _fit(store, covariate, np.where(counted, _above_median(trait), np.nan)[:, None], counted[:, None], tmp_path / "work", 5, trait_types=(TraitType.BINARY,))
    (prior, own), = seen
    assert prior.log_variance_offset.shape == own.offsets.shape == (np.count_nonzero(varying),)
    np.testing.assert_array_equal(own.places, np.arange(np.count_nonzero(varying)))
    wide, narrow = (np.std(values[varying], axis=1) for values in (codes, codes[:, counted]))
    assert np.max(np.abs(np.log(wide / narrow))) > 0.05
    np.testing.assert_allclose(prior.log_variance_offset - own.offsets, 2.0 * np.log(wide / narrow), atol=1e-9)


def test_the_hosts_genotypes_take_nothing_of_a_cards_memory() -> None:
    size = FitSize(people=1_000, covariates=2, genotypes=3 << 30, table=1 << 20, annotations=9, chromosomes=(1 << 18,), threads=2)
    host = once_bytes(size) + (1 << 30)
    assert stage2_wiring._share(cpu_budget(host), size) == 1 << 29
    assert stage2_wiring._share(cuda_budget(1 << 30, host_bytes=host), size) == 1 << 29


def test_a_fit_says_before_it_begins_what_runs_on_the_cards_and_what_memory_it_takes() -> None:
    """The same count as the refusal of a card that is too small, which comes before anything is read."""
    size = FitSize(people=100_000, covariates=12, genotypes=25 * 10**9, table=1 << 20, annotations=9, chromosomes=(1_000_000,), threads=2)
    one = dataclasses.replace(cuda_budget(80 * 10**9, host_bytes=10**12), cpu_threads=16)
    four = dataclasses.replace(cuda_budget(80 * 10**9, 80 * 10**9, 40 * 10**9, 80 * 10**9, host_bytes=10**12), cpu_threads=16)
    told, shared, alone = (stage2_wiring.forecast(size, 3, 1, budget) for budget in (one, four, cpu_budget(10**12)))
    assert told[0] == "100,000 people, 1,000,000 records, 3 yes/no traits; genotypes 25.0 GB in the run's folder"
    assert told[1].startswith("on the graphics card: ") and "On 16 processors: " in told[1] and shared[1].startswith("on 4 graphics cards, ") and alone[1].startswith("all of it runs on ")
    needed = float(re.search(r"and (\d+\.\d) GB of the graphics card's memory$", told[2])[1])
    assert "80.0 GB on the card" in told[3] and "at least 40.0 GB on each card" in shared[3] and "card" not in alone[2] + alone[3]
    stage2_wiring.require_memory(size, 1, one)
    with pytest.raises(TooLittleMemory, match=rf"need {needed} GB of the graphics card's memory, and 1\.0 GB are free"):
        stage2_wiring.require_memory(size, 1, dataclasses.replace(one, device_bytes=(10**9,)))


def test_a_folder_without_room_for_the_genotypes_is_refused_before_a_fit_begins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    size, folder = FitSize(people=1_000, covariates=2, genotypes=3 * 10**9, table=1 << 20, annotations=9, chromosomes=(1 << 18,), threads=2), tmp_path / "not" / "there yet"
    monkeypatch.setattr(stage2_wiring, "free_bytes", lambda _folder: 3 * 10**9)
    stage2_wiring.require_room(size, folder)
    monkeypatch.setattr(stage2_wiring, "free_bytes", lambda _folder: 10**9)
    with pytest.raises(TooLittleMemory, match=r"the genotypes take 3\.0 GB on the disk of .*there yet, and 1\.0 GB are free there"):
        stage2_wiring.require_room(size, folder)


def test_a_trait_without_room_or_people_costs_only_itself(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_fixed_point) -> None:
    """Three traits on three training sets. The first has no room (a stub), and the second has no more people than covariates: both are
    failed, each with its reason, and the third is fitted."""
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7)
    few = np.arange(store.n_samples) < 2
    training = np.column_stack([~few, few, np.arange(store.n_samples) >= 10])
    engine = stage2_wiring.fit_from_samples

    def watched(gaussian, *arguments, **keywords):
        if np.asarray(gaussian.targets).shape[0] == store.n_samples - 2:
            raise MemoryError("no room (stub)")
        return engine(gaussian, *arguments, **keywords)

    monkeypatch.setattr(stage2_wiring, "fit_from_samples", watched)
    fitted = _fit(store, covariate, np.column_stack([trait] * 3), training, tmp_path / "work", 5)
    room, people, none = failures(fitted.certificate.refusals, 3)
    assert "no room (stub)" in room and "no residual degrees of freedom" in people and not none
    assert [scoring.store_rows.size > 0 for scoring in fitted.scoring] == [False, False, True]


def test_the_commands_fit_and_score_a_trait_beside_one_that_cannot_be_fitted(tmp_path: Path, one_fixed_point, capsys: pytest.CaptureFixture[str]) -> None:
    """Two traits, the first with no more training people than covariates. The second has its scores, the first no column, and
    both commands name it with the reason and say by their exit status that it is missing."""
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7)
    people, names = np.arange(store.n_samples), np.array(["covariate"])
    np.savez(
        tmp_path / "cohort.npz", research_ids=np.array([f"person{person}" for person in people]), store_columns=people, covariates=covariate[:, None],
        covariate_names=names, covariate_columns=np.ones((2, 1), dtype=bool), targets=np.column_stack([trait, trait]),
        training=np.column_stack([people < 2, people >= 10]), model_names=np.array(["few", "many"]), trait_types=np.array(["quantitative"] * 2),
    )
    np.savez(tmp_path / "people.npz", sample_indices=people[:10], covariates=covariate[:10, None], covariate_names=names)
    model, held_out, scores = str(tmp_path / "model"), str(tmp_path / "people.npz"), tmp_path / "scores.npz"
    assert main(["fit", str(store.root), str(tmp_path / "cohort.npz"), model]) == FAILED_FITS
    assert main(["score", model, str(store.root), held_out, str(scores)]) == FAILED_FITS
    fitted, scored = (line for line in capsys.readouterr().err.splitlines() if line.startswith(("sv-pgs fit: ", "sv-pgs score: ")))
    with np.load(scores) as written:
        assert (written["model_names"].tolist(), written["failed"].tolist()) == (["many"], ["few"])
        (reason,) = written["failed_reasons"].tolist()
        assert written["genetic_mean"].shape == (10, 1) and np.all(np.isfinite(written["genetic_mean"])) and np.ptp(written["genetic_mean"]) > 0.0
    assert "no residual degrees of freedom" in reason
    assert fitted == f"sv-pgs fit: few FAILED, its model has no effects: {reason}" and scored == f"sv-pgs score: few FAILED, its model has no effects: {reason}"


@pytest.mark.parametrize("trait_type", [TraitType.QUANTITATIVE, TraitType.BINARY])
def test_a_machine_that_is_too_small_ends_the_request_before_anything_is_made(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trait_type: TraitType) -> None:
    """With one sentence: what is needed, what is free and what would do. On a machine of the size it names, the same request is fitted, and what an
    earlier run finished is still there."""
    store, covariate, targets, training = _one_trait(tmp_path / "store")
    if trait_type is TraitType.BINARY:
        targets = (targets > np.median(targets)).astype(np.float64)
    keep = {"restart": tmp_path / "restart", "identity": {"store": "made up"}, "trait_types": (trait_type,)}
    with monkeypatch.context() as patched:
        patched.setattr(stage2_wiring, "_fit_group", lambda *arguments, **keywords: pytest.fail("a fit was begun"))
        with pytest.raises(TooLittleMemory) as refusal:
            _fit(store, covariate, targets, training, tmp_path / "work", 5, budget=cpu_budget(100_000_000), **keep)
    said = re.fullmatch(
        rf"{training.sum():,} people and [\d,]+ records need (\d+\.\d) GB of memory for a trait, and 0\.1 GB are free\. What would fit: a machine with (\d+) GB free",
        str(refusal.value))
    assert said and float(said[1]) <= int(said[2])
    roomy = cpu_budget(int(said[2]) * 10**9)
    fitted = _fit(store, covariate, targets, training, tmp_path / "work", 5, budget=roomy, **keep)
    assert not any(failures(fitted.certificate.refusals, 1)) and fitted.scoring[0].store_rows.size
    again = _fit(store, covariate, targets, training, tmp_path / "work", 5, budget=cpu_budget(100_000_000), **keep)  # nothing is left to fit
    np.testing.assert_array_equal(again.scoring[0].coefficients, fitted.scoring[0].coefficients)


def test_too_little_memory_in_one_fit_ends_the_request_and_keeps_the_finished_ones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_fixed_point) -> None:
    """The model that had no room isn't kept as a failed one, so the same request fits it on a larger machine and reads the first one back."""
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7)
    training = np.column_stack([np.arange(store.n_samples) >= 5, np.arange(store.n_samples) >= 10])
    keep = {"restart": tmp_path / "restart", "identity": {"store": "made up"}}
    engine, begun = stage2_wiring.fit_from_samples, []

    def watched(room: bool):
        def fit(gaussian, *arguments, **keywords):
            people = np.asarray(gaussian.targets).shape[0]
            begun.append(people)
            if people == store.n_samples - 10 and not room:
                raise TooLittleMemory("the chains need 90.0 GB")
            return engine(gaussian, *arguments, **keywords)
        return fit

    monkeypatch.setattr(stage2_wiring, "fit_from_samples", watched(room=False))
    with pytest.raises(TooLittleMemory, match="90.0 GB"):
        _fit(store, covariate, np.column_stack([trait] * 2), training, tmp_path / "work", 5, **keep)
    assert begun == [store.n_samples - 5, store.n_samples - 10]
    monkeypatch.setattr(stage2_wiring, "fit_from_samples", watched(room=True))
    fitted = _fit(store, covariate, np.column_stack([trait] * 2), training, tmp_path / "work", 5, **keep)
    assert set(begun[2:]) == {store.n_samples - 10} and all(scoring.store_rows.size for scoring in fitted.scoring)


def test_an_error_without_text_fails_its_trait_all_the_same(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """As Python's own MemoryError has none. The model once had an empty reason, by which it was taken for a fitted one."""

    def no_room(*_arguments, **_keywords):
        raise MemoryError

    store, covariate, targets, training = _one_trait(tmp_path / "store")
    monkeypatch.setattr(stage2_wiring, "compute_product_statistics", no_room)
    fitted = _fit(store, covariate, targets, training, tmp_path / "work", 5)
    assert failures(fitted.certificate.refusals, 1) == ["MemoryError"] and not fitted.scoring[0].store_rows.size


def _three_traits(root: Path):
    """``trait_store``, its covariate, and three traits on its genetic value each on
    two training sets (all samples but the last fifth, all but the first): (store, covariate, model targets [n, 6],
    training [n, 6], the two held-out masks), the models in trait-major order: (trait 0, rows 0), (trait 0, rows 1), ..."""
    store, covariate, targets, genetic = trait_store(root, 7)
    samples = store.n_samples
    generator = np.random.default_rng(12)
    traits = np.column_stack([
        targets, 0.4 * covariate + 0.8 * genetic + 0.6 * generator.standard_normal(samples),
        -0.2 * covariate - genetic + 0.9 * generator.standard_normal(samples),
    ])
    held_out = [np.arange(samples) >= samples * 4 // 5, np.arange(samples) < samples // 5]
    training = np.column_stack([~held_out[rows] for _trait in range(3) for rows in range(2)])
    return store, covariate, np.repeat(traits, 2, axis=1), training, held_out


def _founder_segments(root: Path):
    """600 samples' hard calls at 400 records: haplotypes copied from six founders in segments of 10 to 30 records, one
    allele in 20 flipped. With them two covariates and three traits on the genetic value of 40 records:
    (store, covariates, targets [n, 3])."""
    samples, variants, founders = 600, 400, 6
    generator = np.random.default_rng(4)
    frequency = generator.uniform(0.05, 0.5, size=variants)
    founder_alleles = generator.random((founders, variants)) < frequency
    ends = np.cumsum(generator.integers(10, 31, size=variants // 10 + 1))
    cuts = [0, *ends[ends < variants].tolist(), variants]
    founder = generator.integers(0, founders, size=2 * samples)
    causal, effects = np.sort(generator.choice(variants, size=40, replace=False)), generator.standard_normal(40)
    dosage = np.empty((samples, variants), dtype=np.uint8)
    for first, last in zip(cuts, cuts[1:]):
        switch = generator.random(2 * samples) < 0.5
        founder = np.where(switch, generator.integers(0, founders, size=2 * samples), founder)
        alleles = founder_alleles[:, first:last][founder]
        flips = generator.integers(0, alleles.size, size=generator.binomial(alleles.size, 0.05))
        alleles.flat[flips] = ~alleles.flat[flips]
        dosage[:, first:last] = alleles[0::2].astype(np.uint8) + alleles[1::2]
    genetic = (dosage[:, causal] - dosage[:, causal].mean(axis=0)) @ effects
    genetic *= np.sqrt(0.5) / np.std(genetic)
    covariates = generator.standard_normal((samples, 2))
    first_trait = genetic + 0.2 * covariates[:, 0] + np.sqrt(0.5) * generator.standard_normal(samples)
    generator = np.random.default_rng(samples)
    targets = np.column_stack([
        first_trait, 0.8 * genetic + 0.3 * covariates[:, 1] + 0.6 * generator.standard_normal(samples), -0.5 * genetic + 0.9 * generator.standard_normal(samples),
    ])
    codes = (CODES_PER_DOSAGE * dosage).T.copy()
    wide, ids = codes.astype(np.uint64), [f"v{row}".encode() for row in range(variants)]
    positions = np.arange(1, variants + 1, dtype=np.int64) * 100
    table = VariantTable(
        chromosome=np.ones(variants, dtype=np.int8), position=positions, genetic_position_cm=positions / 1e6, ref_length=np.ones(variants, dtype=np.int32),
        alt_length=np.ones(variants, dtype=np.int32), variant_class=np.zeros(variants, dtype=np.uint8), codes_per_unit=np.full(variants, CODES_PER_DOSAGE, dtype=np.uint8),
        value_origin=np.zeros(variants, dtype=np.int64), group_first=np.arange(variants, dtype=np.int64), sum_code=wide.sum(axis=1), sum_code2=(wide * wide).sum(axis=1),
        annotations={}, annotation_legends={}, id_bytes=np.frombuffer(b"".join(ids), dtype=np.uint8), id_offsets=np.cumsum([0, *map(len, ids)]).astype(np.int64),
    )
    write_dosage_store(root, samples, table, [codes], codec="raw")
    return DosageStore.open(root), covariates, targets


def test_the_outer_loop_ends_on_three_traits_that_once_made_it_circle(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    """The search went round between two plans here on some machines, about 200 of them in half an hour, and ended on others.
    Fits that end by themselves needed up to 9 plans a model; one that goes round ends after EB_STALL_TRIALS turns of two."""
    store, covariates, targets = _founder_segments(tmp_path / "store")
    training = np.repeat(np.arange(store.n_samples)[:, None] < 480, 3, axis=1)
    budget = dataclasses.replace(cpu_budget(), cpu_threads=detect_compute_budget().cpu_threads)
    fitted = _fit(store, covariates, _above_median(targets), training, tmp_path / "work", 4, budget=budget, trait_types=(TraitType.BINARY,) * 3)
    # The searches run in processes of their own, so only what they print is here.
    plans = [int(plan) for plan in re.findall(r"eb outer: model \d+ plan (\d+):", "".join(capfd.readouterr()))]
    assert plans and max(plans) <= 9 + 2 * prior_search.EB_STALL_TRIALS
    assert all(np.isfinite(scoring.coefficients).all() for scoring in fitted.scoring)


def test_a_fit_is_the_same_where_no_folder_can_be_removed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, one_fixed_point) -> None:
    """Also a stopped fit's group folder, whose name the group takes again, may stay behind."""
    store, covariate, targets, training, _held_out = _three_traits(tmp_path / "store")
    expected = _fit(store, covariate, targets[:, :1], training[:, :1], tmp_path / "removed", 3)
    stopped = tmp_path / "kept" / "model0" / "stage0"
    stopped.mkdir(parents=True)
    (stopped / "half.bin").write_bytes(b"half")

    def busy(path, **keywords):
        raise OSError(errno.ENOTEMPTY, os.strerror(errno.ENOTEMPTY))

    monkeypatch.setattr(os, "rmdir", busy)
    capsys.readouterr()
    kept = _fit(store, covariate, targets[:, :1], training[:, :1], tmp_path / "kept", 3)
    assert capsys.readouterr().err.count("could not remove") >= 3
    np.testing.assert_array_equal(kept.scoring[0].coefficients, expected.scoring[0].coefficients)
    np.testing.assert_array_equal(kept.noise_variance, expected.noise_variance)


def test_a_group_fits_each_model_as_it_would_be_fitted_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Three traits on two training sets: beside the others of its training set each model has the fit it has alone, up to the
    last digits of the products they share."""
    store, covariate, model_targets, training, _held_out = _three_traits(tmp_path / "store")
    model_targets = _above_median(model_targets)
    together = _fit(store, covariate, model_targets, training, tmp_path / "together", 5, trait_types=(TraitType.BINARY,) * 6)
    lines: list[str] = []
    engine_log = prior_search.log
    patch_engine(monkeypatch, "log", lambda message: (lines.append(message), engine_log(message))[1])
    for model in (1, 4):  # another trait on each training set
        lines.clear()
        alone = _fit(store, covariate, model_targets[:, [model]], training[:, [model]], tmp_path / f"alone{model}", 5, trait_types=(TraitType.BINARY,))
        joint, single = together.scoring[model], alone.scoring[0]
        np.testing.assert_array_equal(joint.store_rows, single.store_rows)
        assert joint.posterior_draws.key == single.posterior_draws.key
        np.testing.assert_allclose(joint.coefficients, single.coefficients, rtol=0.0, atol=1e-5 * np.std(single.coefficients), err_msg=f"model {model}")
        np.testing.assert_allclose(together.noise_variance[model], alone.noise_variance[0], rtol=1e-6)
        assert together.certificate.outer_criterion_met[model] == alone.certificate.outer_criterion_met[0]
        # An inner step from a certified state never stands outside every basin (``fit_hyperparameters``: it is refused
        # and shortened). Once a polish from a state of error 1.36 took 101 and then 217 units there and came
        # back to a certified state of error 15.1 five fixed points later.
        last = np.inf
        for line in lines:
            found, error = re.search(r"model 0 (plan \d+|inner step accepted|joint trial)", line), re.search(r"state error ([^\s,()]+)", line)
            if found is None or error is None:
                continue
            kind, value = found.group(1), float(error.group(1))
            if kind == "inner step accepted":
                assert not (np.isfinite(last) and value == np.inf), line
            if kind != "joint trial" or line.endswith(": accepted"):
                last = value


@pytest.mark.parametrize("failing", ["start", "search", "refit"])
def test_a_failure_in_a_group_ends_no_other_models_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_fixed_point, failing: str) -> None:
    """The second of two traits on the same people has no certified start, or its search for the prior or its refit on a finer lattice
    raises (stubs). The first has the fit it has alone. The second says why it has none, or keeps the best state it had, uncertified."""
    store, covariate, model_targets, training, _held_out = _three_traits(tmp_path / "store")
    targets, rows = _above_median(model_targets)[:, [0, 2]], training[:, [0, 2]]
    engine, learn = stage2_wiring.fit_empirical_bayes, full_data_fit._timed_hyperparameters
    second = stage2_wiring.BernoulliSites.start(targets[:, 1], rows[:, 1]).response[rows[:, 1]]

    def stub(stage: str, gaussian) -> None:
        if stage == failing and np.array_equal(np.asarray(gaussian.targets)[:, 0], second):
            raise np.linalg.LinAlgError("the test's stub")

    def fitting(**arguments):
        stub("refit" if "starts" in arguments else "start", arguments["gaussian"])
        return engine(**arguments)

    def learning(prior, starts, oracle, *arguments):
        found = learn(prior, starts, oracle, *arguments)
        stub("search", oracle.gaussian)
        return found

    monkeypatch.setattr(stage2_wiring, "fit_empirical_bayes", fitting)
    monkeypatch.setattr(full_data_fit, "_timed_hyperparameters", learning)
    monkeypatch.setattr(stage2_wiring, "lattice_check", lambda prior, *arguments: tilted_laws.LatticeCheck(float(failing == "refit" and prior.grid_size < 80), 0.0, 0.0, 0.5))
    together = _fit(store, covariate, targets, rows, tmp_path / "together", 5, trait_types=(TraitType.BINARY,) * 2)
    alone = _fit(store, covariate, targets[:, [0]], rows[:, [0]], tmp_path / "alone", 5, trait_types=(TraitType.BINARY,))
    np.testing.assert_allclose(together.scoring[0].coefficients, alone.scoring[0].coefficients, rtol=1e-6, atol=1e-9)
    reasons = [[reason for reason in together.certificate.refusals if reason.startswith(f"model {model}: ")] for model in range(2)]
    assert not any("the test's stub" in reason for reason in reasons[0]) and any("the test's stub" in reason for reason in reasons[1])
    first, failed = failures(together.certificate.refusals, 2)
    assert not first and bool(failed) == (failing == "start") == (together.scoring[1].store_rows.size == 0)
    assert not together.certificate.outer_criterion_met[1]


def test_a_fit_that_misses_its_criterion_is_returned_as_it_ended(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_fixed_point) -> None:
    """A fit that ends with the outer criterion unmet and the remaining gain unmeasured is not made again: its own state comes
    back, bit for bit the one a fit that met it returns, and the gate reads the unmet criterion."""
    store, covariate, model_targets, training, _held_out = _three_traits(tmp_path / "store")
    model_targets, kind = _above_median(model_targets), (TraitType.BINARY,)
    met = _fit(store, covariate, model_targets[:, [4]], training[:, [4]], tmp_path / "met", 5, trait_types=kind)
    engine = stage2_wiring.fit_empirical_bayes
    calls: list[bool] = []

    def missing(**arguments):
        calls.append("starts" in arguments)
        fit = engine(**arguments)

        def search(models):
            searched = fit.search(models)
            gain = np.full(np.shape(searched.certificate.remaining_gain), np.inf)
            return dataclasses.replace(searched, certificate=dataclasses.replace(
                searched.certificate, outer_criterion_met=np.zeros(gain.shape, dtype=bool), remaining_gain=gain, prediction_move=gain,
            ))

        return dataclasses.replace(fit, certified=np.zeros_like(fit.certified), search=search)

    monkeypatch.setattr(stage2_wiring, "fit_empirical_bayes", missing)
    missed = _fit(store, covariate, model_targets[:, [4]], training[:, [4]], tmp_path / "missed", 5, trait_types=kind)
    assert calls.count(False) == 1
    np.testing.assert_array_equal(missed.scoring[0].coefficients, met.scoring[0].coefficients)
    parts = fit_model.certificate_parts(missed.certificate, 1)
    decision = acceptance(parts.terms, parts.refusals)
    assert not decision["accepted"] and "outer_criterion_met" in [issue["code"] for issue in decision["issues"]]


@pytest.mark.parametrize("trait_type", [TraitType.QUANTITATIVE, TraitType.BINARY])
def test_a_fold_s_fit_reads_nothing_of_the_people_it_holds_out(tmp_path: Path, trait_type: TraitType) -> None:
    """A fold fitted after another fold of its request is bit for bit the same where the people it holds out, whom the
    other fold trained on, have other genotypes, outcomes and covariates."""
    store, covariate, targets, _genetic = trait_store(tmp_path / "store", 7)
    held_out = np.arange(store.n_samples) >= store.n_samples * 4 // 5
    training = np.column_stack([np.roll(~held_out, store.n_samples // 5), ~held_out])
    codes = store.read_codes(0, store.n_variants).copy()
    codes[:, held_out] = codes[::-1, held_out]
    milli = np.rint(codes / 127.0 * 1000.0).astype(np.int64)
    write_store(tmp_path / "changed", [{"chr21": milli[:180], "chr22": milli[180:]}])
    changed = DosageStore.open(tmp_path / "changed")
    np.testing.assert_array_equal(changed.read_codes(0, store.n_variants), codes)
    if trait_type is TraitType.BINARY:
        targets = (targets > np.median(targets)).astype(np.float64)
    fits = []
    for name, source, people, outcomes in (
        ("fit", store, covariate, targets), ("fit_changed", changed, np.where(held_out, -covariate, covariate), np.where(held_out, 1.0 - targets, targets)),
    ):
        fits.append(_fit(source, people, np.column_stack([outcomes, outcomes]), training, tmp_path / name, 5, trait_types=(trait_type,) * 2))
    (other, fold), (other_changed, fold_changed) = (fit.scoring for fit in fits)
    assert not np.array_equal(other.coefficients, other_changed.coefficients)
    for name in ("store_rows", "signed_means", "signed_scales", "coefficients", "alpha", "covariate_draws", "covariate_spread"):
        np.testing.assert_array_equal(getattr(fold, name), getattr(fold_changed, name), err_msg=name)
    assert fits[0].noise_variance[1] == fits[1].noise_variance[1]


def test_a_group_resumes_only_when_every_one_of_its_models_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    generator = np.random.default_rng(9)
    samples, records = 40, 12
    milli = (generator.binomial(2, 0.3, size=(records, samples)) * 1000).astype(np.int64)

    write_store(tmp_path / "store", [{"chr22": milli}])
    store = DosageStore.open(tmp_path / "store")

    fitted_groups: list[list[int]] = []

    def covariates_alone(trait_store, _columns, covariates, _chosen, targets, _measurement, _budget, work_dir, _seed, draw_count, models, *_rest):
        # A stand-in for the engine: each model's covariates-only fit, kept like any other.
        assert work_dir.is_dir()
        fitted_groups.append(models.tolist())
        return [
            null_fit.null_genetic_model(null_fit.covariate_least_squares(covariates, targets[:, model]), draw_count, "stand-in")
            for model in range(targets.shape[1])
        ]

    monkeypatch.setattr(stage2_wiring, "_fit_group", covariates_alone)
    training = np.column_stack([np.ones(samples, dtype=bool)] * 2 + [np.arange(samples) < samples // 2])
    targets = generator.normal(size=(samples, 3))

    def fit():
        return _fit(store, None, targets, training, tmp_path / "work", 4, draw_count=4, identity={"store": "store"})

    first = fit()
    assert fitted_groups == [[0, 1], [2]]
    models = tmp_path / "work" / "restart" / "models"
    assert sorted(path.name for path in models.iterdir()) == ["0", "1", "2"]
    resumed = fit()
    assert fitted_groups == [[0, 1], [2]]
    np.testing.assert_array_equal(resumed.noise_variance, first.noise_variance)
    # A stop between the pair's two models: the pair is fitted again, the other group resumes.
    discard(models / "1")
    again = fit()
    assert fitted_groups == [[0, 1], [2], [0, 1]]
    np.testing.assert_array_equal(again.noise_variance, first.noise_variance)
    assert again.certificate.refusals == ("model 0: stand-in", "model 1: stand-in", "model 2: stand-in")


@pytest.mark.parametrize("first_certified, refit", [(False, "uncertified"), (True, "uncertified"), (False, "quadratic"), (False, "certified")])
def test_an_uncertified_lattice_refit_keeps_the_coarser_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first_certified: bool, refit: str, one_fixed_point) -> None:
    """An uncertified fit and refit cost one lattice move and keep the coarser scoring model with an open check.
    A failed quadratic does the same; certified refits still advance until their lattice check
    passes. The modes are searched once, at the fit that is kept."""
    store, covariate, targets, training = _one_disease(tmp_path / "store")

    engine = stage2_wiring.fit_empirical_bayes
    fits, nodes, searched = [], [], []

    def fitting(**arguments):
        nodes.append(arguments["prior"].grid_size)
        assert len(nodes) <= (3 if refit == "certified" else 2), "an uncertified refit moved the lattice again"
        if len(nodes) > 1 and refit == "quadratic":
            raise np.linalg.LinAlgError("the lattice refit failed")
        fit = engine(**arguments)
        certified = np.full_like(fit.certified, first_certified if len(nodes) == 1 else refit == "certified")

        def search(models):
            found = fit.search(models)
            searched.append(dataclasses.replace(found, certificate=dataclasses.replace(found.certificate, outer_criterion_met=certified)))
            return searched[-1]

        fits.append(dataclasses.replace(fit, certified=certified, search=search))
        return fits[-1]

    def check(*arguments):
        # Two successful refits are allowed; an uncertified one must never reach the next check.
        refine = refit != "certified" or len(nodes) < 3
        return tilted_laws.LatticeCheck(float(refine), 0.0, 0.0, 0.5)

    monkeypatch.setattr(stage2_wiring, "fit_empirical_bayes", fitting)
    monkeypatch.setattr(stage2_wiring, "lattice_check", check)
    fitted = _fit(store, covariate, targets, training, tmp_path / "work", 5, trait_types=(TraitType.BINARY,))
    assert len(nodes) == (3 if refit == "certified" else 2)
    # Refinement bisects midpoint cells without shrinking their integration interval.
    assert nodes[1] == 2 * nodes[0]
    kept = fits[-1] if refit == "certified" else fits[0]
    np.testing.assert_array_equal(fitted.hyperparameters[0].coefficients, kept.hyperparameters[0].coefficients)
    (modes,) = searched
    np.testing.assert_array_equal(modes.hyperparameters[0].coefficients, kept.hyperparameters[0].coefficients)
    np.testing.assert_array_equal(fitted.noise_variance, modes.noise_variance)
    assert np.all(np.isfinite(fitted.scoring[0].coefficients)) and fitted.scoring[0].store_rows.size > 0
    refusals = fitted.certificate.refusals
    if refit == "certified":
        assert nodes[2] == 2 * nodes[1]
        assert not any("lattice check unresolved" in reason for reason in refusals)
    else:
        assert not fitted.certificate.outer_criterion_met[0]
        assert any("lattice check unresolved" in reason for reason in refusals)
        if refit == "quadratic":
            assert any("the lattice refit failed" in reason for reason in refusals)
        elif not first_certified:
            assert any("uncertified as well, and the lattice is not moved again" in reason for reason in refusals)


def test_a_refit_without_room_fails_the_trait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_fixed_point) -> None:
    """The fit on the finer lattice has no room (a stub). The coarser fit doesn't stand in for it, or the memory that is free would choose the result."""
    store, covariate, targets, training = _one_disease(tmp_path / "store")
    engine, nodes = stage2_wiring.fit_empirical_bayes, []

    def fitting(**arguments):
        nodes.append(arguments["prior"].grid_size)
        if len(nodes) > 1:
            raise MemoryError("no room (stub)")
        return engine(**arguments)

    monkeypatch.setattr(stage2_wiring, "fit_empirical_bayes", fitting)
    monkeypatch.setattr(stage2_wiring, "lattice_check", lambda *_arguments: tilted_laws.LatticeCheck(1.0, 0.0, 0.0, 0.5))
    fitted = _fit(store, covariate, targets, training, tmp_path / "work", 5, trait_types=(TraitType.BINARY,))
    assert nodes[1] == 2 * nodes[0]
    (reason,) = failures(fitted.certificate.refusals, 1)
    assert "no room (stub)" in reason and not fitted.scoring[0].store_rows.size


@pytest.mark.parametrize(("gives_up", "tries"), [(None, False), (0, False), (1, False), (None, True)])
def test_a_fit_says_which_of_its_stages_gave_up_and_what_it_never_tried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gives_up: int | None, tries: bool) -> None:
    """The prior without annotations, then with them, then that one on a finer lattice. Whichever stage gives up, the next
    ones settle; the certificate counts the stage and its reasons name it. The model is converged only where the last
    stage ``tries`` every weight: one it left untried could gain anything."""
    store, covariate, targets, training = _one_disease(tmp_path / "store")
    stages: list[tuple[bool, int]] = []
    tried: list[int] = []

    def stage(prior, starts, oracle, working_bytes, tolerance, courses):
        assert all(point is not None for point in oracle(list(starts)))
        densities = not prior.annotation_groups
        met = len(stages) != gives_up
        # Only the densities' searches try a weight, and only they end below a place they had.
        fell = 2.5 if densities else 0.0
        if densities:
            courses[0].tried.add(prior.smoothing_blocks[0].name)
        tried.append(len(courses[0].tried))
        if tries:
            courses[0].tried.update(block.name for block in prior.smoothing_blocks)
        stages.append((bool(prior.annotation_groups), prior.grid_size))
        return [
            dataclasses.replace(fit, certified=met, remaining_gain=0.0, prediction_move=0.0, fell=fell, refusal="" if met else f"model {model}: it stood still")
            for model, fit in enumerate(full_data_fit._ended_fits(oracle, tolerance))
        ]

    monkeypatch.setattr(full_data_fit, "_timed_hyperparameters", stage)
    monkeypatch.setattr(stage2_wiring, "lattice_check", lambda *arguments: tilted_laws.LatticeCheck(float(len(stages) < 3), 0.0, 0.0, 0.5))
    fitted = _fit(store, covariate, targets, training, tmp_path / "work", 5, trait_types=(TraitType.BINARY,))
    assert stages == [(False, stages[0][1]), (True, stages[0][1]), (True, 2 * stages[0][1])]
    certificate = fitted.certificate
    assert certificate.prior_settled[0] and certificate.outer_criterion_met[0] == tries and certificate.open_stages[0] == (gives_up is not None)
    if tries:
        assert certificate.never_tried[0] == 0 and certificate.untried_weights[0] == ""
        return
    # The stage with annotations keeps what the densities' search tried, once; on another lattice every weight is a new one.
    assert tried == [1, 1, 0] and certificate.never_tried[0] == certificate.penalty_weights[0] > 0 and certificate.fell[0] == 2.5
    # The verdict on the saved model names them.
    assert "pooled roughness" in certificate.untried_weights[0].split(", ") and len(certificate.untried_weights[0].split(", ")) == certificate.never_tried[0]
    parts = fit_model.certificate_parts(certificate, 1)
    assert any(note.endswith(f"never tried: {certificate.untried_weights[0]}") for note in ending_notes(parts.terms, 0))
    named = [reason for reason in fitted.certificate.refusals if "ended uncertified" in reason]
    if gives_up is None:
        assert not named
    else:
        (reason,) = named
        assert reason.endswith(f"the stage {('without', 'with')[gives_up]} annotations on {stages[0][1]} nodes ended uncertified: it stood still")


def test_the_fits_and_their_orders_stay_within_their_share_of_every_memory() -> None:
    """What the models side by side hold, their further orders and the room they work in come to no more than the share, wherever it has twice what
    one model holds, for one model as for many; and half of a model's part is always left to its work, and never less than a piece of its sums. With a card there are two shares to stay within, and
    a card that has more than enough changes nothing."""
    orders, alone = 64, 0
    for members, samples, covariates in ((300, 900, 2), (100_000, 100_000, 20), (5_000_000, 100_000, 20)):
        held = max(HOST_PIECE_BYTES, *(fit_bytes(members, samples, covariates, components) for components in (0, 2 + orders)))
        further = max(HOST_PIECE_BYTES, order_bytes(members, samples, covariates))
        on_card = max(DEVICE_PIECE_BYTES, card_bytes(members, samples, covariates))
        for fits in (1, 3, 100):
            for share in (held // 2, held, 2 * held, 2 * held + further, 2 * held + 7 * further, 9 * held + 30 * further, 1000 * held):
                host = host_memory(share, members, samples, covariates, orders)
                seats, room, beside, _turns = fit_places([host], fits, orders)
                assert fit_places([host, Memory(1 << 60, DEVICE_PIECE_BYTES, on_card, on_card)], fits, orders)[:3] == (seats, room, beside)
                for card in (2 * on_card, 5 * on_card, 40 * on_card):
                    few, work, orders_beside, _turns = fit_places([host, Memory(card, DEVICE_PIECE_BYTES, on_card, on_card)], fits, orders)
                    assert 1 <= few <= seats and few * (on_card * orders_beside + work) <= card
                    assert share < 2 * held or few * (held + (orders_beside - 1) * further + work) <= share
                assert 1 <= seats <= fits and 1 <= beside <= orders and room >= HOST_PIECE_BYTES
                if share >= 2 * held:
                    assert seats * (held + (beside - 1) * further + room) <= share
                    assert room >= share // (2 * seats)
                    alone += fits == 1 and beside > 1
    assert alone


@pytest.mark.parametrize("sets", [1, 100])
@pytest.mark.parametrize("records", [1_000, 1_000_000, 5_000_000])
def test_fits_on_a_card_leave_the_curvatures_their_room_on_the_host(records: int, sets: int) -> None:
    """Whatever the fits side by side hold and work with, each perhaps of other people, the host has room for as many curvatures as share their products."""
    size, orders = FitSize(people=100_000, covariates=12, genotypes=0, table=0, annotations=30, chromosomes=(records,), threads=8, sets=sets), 64
    several = shared = 0
    for models in (2, 19, 100):
        for free in (10**11, 10**12, 10**13):
            host = host_beside_card(size, orders, free)
            seats, room, beside, turns = fit_places([host], models, orders)
            assert 1 <= turns <= seats and (turns == 1 or 4 * turns * host.turn <= host.share)
            if seats > 1:
                several, shared = several + 1, shared + (turns > 1)
                fits = seats * (max(HOST_PIECE_BYTES, host.model) + (beside - 1) * max(HOST_PIECE_BYTES, host.order) + room)
                assert unasked_bytes(size) + fits + turns * curvature_bytes(size, on_card=True) <= free
                held = max(search_bytes(size, on_card=True), modes_bytes(size, orders, on_card=True))
                assert unasked_bytes(size) + design_bytes(size) + min(seats, sets) * set_bytes(size) + seats * (held + room) + turns * curvature_bytes(size, on_card=True) <= free
    assert several and shared


def test_the_card_with_less_room_says_how_many_curvatures_share_their_products() -> None:
    host = Memory(100 << 30, HOST_PIECE_BYTES, 1 << 30, 1 << 30, 1 << 30)
    for card, turns in ((9, 1), (17, 2), (70, 8), (1_000, 25)):
        memories = [host, Memory(card << 30, DEVICE_PIECE_BYTES, 1 << 28, 1 << 28, 2 << 30)]
        assert fit_places(memories, 40, 1)[3] == turns
        assert fit_places(memories, 3, 1)[3] == min(3, turns)
