"""The real engine behind fit_model.fit and the bench-real adapter, on synthetic data.

Machinery checks only: the fit is certified at the draw count's tolerance, the artifact round-trips, and scoring the
store reproduces the fitted model's in-sample predictor. Accuracy comes from bench-real and bench-sim.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs import fit_model, stage2_wiring
from sv_pgs.artifact import load_model, predict, save_model
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.config import TraitType, VariantClass
from sv_pgs.fast_scoring import ScoringPlan, score_genetic
from tests.test_full_data_fit import _store


def _budget() -> ComputeBudget:
    return ComputeBudget(
        device_kind="cpu", device_ids=(), device_names=(), device_bytes=(), device_compute_capabilities=(), host_bytes=1 << 31, cpu_threads=2
    )


@pytest.fixture
def one_fixed_point(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every fit ends at its starts' fixed point: the wiring around the fit is under test, not the empirical Bayes loop."""
    from sv_pgs import full_data_fit

    def ended(priors, starts, oracle, working_bytes, tolerance, courses):
        assert all(point is not None for point in oracle(list(starts)))
        return full_data_fit._ended_fits(oracle, tolerance)

    monkeypatch.setattr(full_data_fit, "_timed_hyperparameters", ended)


@pytest.mark.parametrize("route", ["samples", "gram"])
def test_fit_runs_the_engine_and_the_saved_model_scores_the_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str) -> None:
    # Timing selects an accelerator only. Both routes retain the full-data likelihood.
    from sv_pgs import stage2_wiring

    monkeypatch.setattr(stage2_wiring, "pass_costs", (lambda band, source, xp: (0.0, np.inf)) if route == "samples" else (lambda band, source, xp: (np.inf, 0.0)))
    store, covariate, targets, _genetic = _store(tmp_path / "store", 7)
    samples = store.n_samples
    training = np.arange(samples) < samples * 4 // 5
    original_gaussian = stage2_wiring.DualGaussian
    fitted_sample_counts = []

    def training_only_gaussian(**arguments):
        fitted_sample_counts.append(arguments["source"].sample_count)
        assert arguments["training"].shape == (int(training.sum()), 1)
        assert np.all(arguments["training"] == 1)
        return original_gaussian(**arguments)

    monkeypatch.setattr(stage2_wiring, "DualGaussian", training_only_gaussian)
    # The outer loop's log and each joint trial's start state (``scale_mixture_ep._path_gain``), in order.
    from sv_pgs import scale_mixture_ep

    events: list = []
    path_gain, engine_log = scale_mixture_ep._path_gain, scale_mixture_ep.log
    monkeypatch.setattr(scale_mixture_ep, "_path_gain", lambda prior, start, end, move: (events.append(start), path_gain(prior, start, end, move))[1])
    monkeypatch.setattr(scale_mixture_ep, "log", lambda message: (events.append(message), engine_log(message))[1])
    model = fit_model.fit(
        fit_model.FitRequest(
            store=store,
            store_columns=np.arange(samples, dtype=np.int64),
            covariates=covariate[:, None],
            covariate_names=("covariate",),
            covariate_columns=np.ones((1, 1), dtype=bool),
            targets=np.where(training, targets, np.nan)[:, None],
            training=training[:, None],
            model_names=("trait/fold0",),
            trait_types=(TraitType.QUANTITATIVE,),
            research_ids=tuple(f"person{index}" for index in range(samples)),
            log_variance_offset=None,
            budget=_budget(),
            work_dir=tmp_path,
            seed=3,
        )
    )
    assert model.certificate["remaining_gain"][0] <= 0.5 / fit_model.DRAW_COUNT
    # A plan that does not certify from a state whose x is not polished takes its joint trial only where the model
    # predicts more than the state's error; otherwise x polishes first (``fit_hyperparameters``' plan). Here the
    # second plan predicted 0.007 nats against the state's error 0.011 on the samples route (0.024 against 0.025 on the
    # Gram route): its trial was refused, and the inner step that followed was that trial's own move in x.
    planned: dict[str, tuple[float, float]] = {}
    start = None
    trials = 0
    for event in events:
        if not isinstance(event, str):
            start = event
            continue
        if (found := re.search(r"model (\d+) plan \d+: predicted gain (\S+), remaining (\S+) ", event)) is not None:
            planned[found.group(1)] = (float(found.group(2)), float(found.group(3)))
        elif (found := re.search(r"model (\d+) joint trial at fraction 1 of", event)) is not None and start is not None:
            predicted, remaining = planned[found.group(1)]
            trials += 1
            assert start.polished or start.at_resolution or remaining <= 0.5 / fit_model.DRAW_COUNT or predicted > start.error * (1.0 - 1e-3), event
            start = None
    assert trials
    assert model.certificate["budget_unresolved"][0] == 0
    save_model(tmp_path / "model", model)
    loaded = load_model(tmp_path / "model")
    prediction = predict(loaded, store, np.arange(samples), covariate[:, None], _budget())
    assert np.all(np.isfinite(prediction.predictive_mean)) and np.all(prediction.predictive_variance > 0.0)
    assert fitted_sample_counts == [int(training.sum())]
    assert prediction.predictive_mean.shape == (samples, 1)


def test_the_fit_log_records_the_learned_length_curve(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # The learned length smooth's shift of the log prior variance reaches the fit log, per class and decade of length:
    # here the store's one class, its records given lengths over five decades.
    from sv_pgs import stage2_wiring

    store, covariate, targets, _genetic = _store(tmp_path / "store", 7)
    store.variant_table.annotations["sv_length"] = np.exp(np.random.default_rng(9).uniform(0.0, np.log(1e5), store.n_variants))
    stage2_wiring.fit_models(
        store=store, store_columns=np.arange(store.n_samples, dtype=np.int64), covariates=np.column_stack([np.ones(store.n_samples), covariate]),
        covariate_columns=np.ones((1, 2), dtype=bool), targets=targets[:, None], training=np.ones((store.n_samples, 1), dtype=bool),
        trait_types=(TraitType.QUANTITATIVE,), log_variance_offset=None, budget=_budget(), work_dir=tmp_path / "work", seed=1, draw_count=4,
    )
    assert "sv_length's shift of the log prior variance by decade, per class (mean zero within a class): snv [1e0: " in capsys.readouterr().err


@pytest.mark.parametrize("ends", ["fitted", "raised"])
def test_a_fit_gives_blas_one_thread_and_the_caller_s_setting_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_fixed_point, ends: str) -> None:
    from threadpoolctl import threadpool_info, threadpool_limits

    from sv_pgs import stage2_wiring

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
    store, covariate, targets, _genetic = _store(tmp_path / "store", 7)
    with threadpool_limits(3, user_api="blas"):
        assert set(blas_threads()) == {3}
        with contextlib.nullcontext() if ends == "fitted" else pytest.raises(_Stopped):
            stage2_wiring.fit_models(
                store=store, store_columns=np.arange(store.n_samples, dtype=np.int64), covariates=np.column_stack([np.ones(store.n_samples), covariate]),
                covariate_columns=np.ones((1, 2), dtype=bool), targets=targets[:, None], training=np.ones((store.n_samples, 1), dtype=bool),
                trait_types=(TraitType.QUANTITATIVE,), log_variance_offset=None, budget=_budget(), work_dir=tmp_path / "work", seed=1, draw_count=4,
            )
        assert inside and all(set(threads) == {1} for threads in inside)
        assert set(blas_threads()) == {3}


@pytest.mark.xfail(strict=True, reason="the empirical Bayes plans twice from one state and returns this small problem uncertified")
def test_a_small_problem_with_three_effects_certifies(tmp_path: Path) -> None:
    from sv_pgs.dosage_store import VARIANT_CLASS_LEGEND, VARIANT_CLASSES, DosageStore, variant_column_directory, write_column
    from sv_pgs.stage2_wiring import fit_models
    from tests.test_dosage_store import _write_store

    generator = np.random.default_rng(9)
    dosage = generator.binomial(2, generator.uniform(0.05, 0.5, 50), size=(160, 50))
    causal = [2, 11, 25]
    covariate = generator.standard_normal(160)
    standardized = (dosage - dosage.mean(axis=0)) / dosage.std(axis=0)
    target = standardized[:, causal] @ [0.9, -0.7, 0.6] + 0.4 * covariate + generator.standard_normal(160)
    _write_store(tmp_path / "store", [{"chr22": 1000 * dosage.T}])
    classes = np.zeros(50, dtype=np.uint8)
    classes[causal[1:]] = VARIANT_CLASSES.index(VariantClass.DELETION)
    write_column(variant_column_directory(tmp_path / "store", "chr22", "variant_class"), classes, {"legend": VARIANT_CLASS_LEGEND})
    (tmp_path / "work").mkdir()
    fitted = fit_models(
        store=DosageStore.open(tmp_path / "store"), store_columns=np.arange(160), covariates=np.column_stack([np.ones(160), covariate]),
        covariate_columns=np.ones((1, 2), dtype=bool), targets=target[:, None], training=np.ones((160, 1), dtype=bool),
        trait_types=(TraitType.QUANTITATIVE,), log_variance_offset=None, budget=_budget(), work_dir=tmp_path / "work", seed=0, draw_count=64,
        annotated_prior=False,
    )
    assert fitted.certificate.outer_criterion_met[0], fitted.certificate.refusals


def test_both_reliability_sources_meet_one_contract(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A store's quality column and a caller's offsets are validated by the same function."""
    from sv_pgs.dosage_store import DosageStore
    from sv_pgs.stage2_wiring import fit_models, store_log_reliability
    from tests.test_dosage_store import _write_store

    generator = np.random.default_rng(6)
    samples, records = 12, 5
    milli = (generator.binomial(2, 0.3, size=(records, samples)) * 1000).astype(np.int64)
    _write_store(tmp_path / "store", [{"chr22": milli}])
    store = DosageStore.open(tmp_path / "store")

    # No quality column: perfect measurement, said out loud rather than assumed in silence.
    np.testing.assert_array_equal(store_log_reliability(store), np.zeros(records))
    assert "measured exactly" in capsys.readouterr().err

    store.variant_table.annotations["quality"] = np.array([1.0, 0.5, 0.0, 0.25, 0.75])
    np.testing.assert_allclose(store_log_reliability(store), [0.0, np.log(0.5), -np.inf, np.log(0.25), np.log(0.75)])

    for corrupt in ([1.0, 1.4, 0.5, 0.25, 0.75], [1.0, -0.3, 0.5, 0.25, 0.75], [1.0, np.nan, 0.5, 0.25, 0.75]):
        store.variant_table.annotations["quality"] = np.array(corrupt)
        with pytest.raises(ValueError, match="the store's quality column: every record's log reliability"):
            store_log_reliability(store)
        with pytest.raises(ValueError, match="the caller's log_variance_offset: every record's log reliability"):
            store_log_reliability(store, np.array(corrupt) - 0.9)

    with pytest.raises(ValueError, match="the caller's log_variance_offset: every record's log reliability"):
        fit_models(
            store=store,
            store_columns=np.arange(samples, dtype=np.int64),
            covariates=np.ones((samples, 1)),
            covariate_columns=np.ones((1, 1), dtype=bool),
            targets=np.zeros((samples, 1)),
            training=np.ones((samples, 1), dtype=bool),
            trait_types=(TraitType.QUANTITATIVE,),
            log_variance_offset=np.array([0.0, 0.0, 0.3, 0.0, 0.0]),
            budget=_budget(),
            work_dir=tmp_path / "fit",
            seed=1,
            draw_count=8,
        )


def test_the_covariates_covariance_covers_every_direction_of_their_coefficients() -> None:
    """Two covariates equal but for 1e-9 of their size: the data still give both a coefficient, whose variance is then large and not zero."""
    rng = np.random.default_rng(12)
    first = rng.standard_normal(400)
    covariates = np.column_stack([np.ones(400), first, first + 1e-9 * rng.standard_normal(400)])
    fit = stage2_wiring._covariate_least_squares(covariates, rng.standard_normal(400))
    inverse = np.linalg.inv(np.linalg.qr(covariates, mode="r"))
    assert fit.degrees == 397
    # Either side's relative error is the condition number, about 1e9, times eps and the dimensions.
    np.testing.assert_allclose(fit.gram_pseudo_inverse[1:, 1:], (inverse @ inverse.T)[1:, 1:], rtol=1e-4)


def _made(path: Path) -> Path:
    path.mkdir(parents=True)
    return path


def _fit_one_model(root: Path, milli: np.ndarray, training: np.ndarray, targets: np.ndarray, work_dir: Path):
    from sv_pgs.dosage_store import DosageStore
    from sv_pgs.stage2_wiring import fit_models
    from tests.test_dosage_store import _write_store

    _write_store(root, [{"chr22": milli}])
    store = DosageStore.open(root)
    work_dir.mkdir(parents=True)
    return store, fit_models(
        store=store,
        store_columns=np.arange(store.n_samples, dtype=np.int64),
        covariates=np.ones((store.n_samples, 1)),
        covariate_columns=np.ones((1, 1), dtype=bool),
        targets=targets[:, None],
        training=training[:, None],
        trait_types=(TraitType.QUANTITATIVE,),
        log_variance_offset=None,
        budget=_budget(),
        work_dir=work_dir,
        seed=1,
        draw_count=4,
    )


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("monomorphic_store", "no store record carries signal"),
        ("monomorphic_on_training", "monomorphic on these training rows"),
        ("covariates_explain_the_target", "explain every training target to working precision"),
    ],
)
def test_a_training_set_with_no_genetic_column_fits_the_covariates_alone(tmp_path: Path, case: str, reason: str) -> None:
    """I07: no candidate record, every candidate monomorphic on the training rows, and a phenotype the covariates
    explain to working precision are covariate-only outcomes of the model, not crashes. They raised ValueError from
    .max() on an empty bincount and from arange in the start lattice at a zero residual variance."""
    generator = np.random.default_rng(6)
    samples, records = 40, 12
    training = np.ones(samples, dtype=bool)
    targets = generator.normal(size=samples)
    if case == "monomorphic_store":
        milli = np.zeros((records, samples), dtype=np.int64)
    elif case == "monomorphic_on_training":
        training = np.arange(samples) < samples // 2
        milli = (generator.binomial(2, 0.3, size=(records, samples)) * 1000).astype(np.int64)
        milli[:, training] = 0
    else:
        milli = (generator.binomial(2, 0.3, size=(records, samples)) * 1000).astype(np.int64)
        targets = np.full(samples, 3.5)
    store, fitted = _fit_one_model(tmp_path / "store", milli, training, targets, tmp_path / "work")
    (scoring,) = fitted.scoring
    expected = float(np.mean(targets[training]))
    assert scoring.store_rows.shape == (0,) and scoring.coefficients.shape == (0,)
    np.testing.assert_allclose(scoring.alpha, [expected], rtol=0.0, atol=1e-12)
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
    model = fit_model.fit(
        fit_model.FitRequest(
            store=store, store_columns=np.arange(samples, dtype=np.int64), covariates=np.zeros((samples, 0)),
            covariate_names=(), covariate_columns=np.zeros((1, 0), dtype=bool), targets=targets[:, None],
            training=training[:, None], model_names=("trait/fold0",), trait_types=(TraitType.QUANTITATIVE,),
            research_ids=tuple(f"person{index}" for index in range(samples)), log_variance_offset=None,
            budget=_budget(), work_dir=_made(tmp_path / "fit"), seed=2,
        )
    )
    save_model(tmp_path / "model", model)
    prediction = predict(load_model(tmp_path / "model"), store, np.arange(samples), np.zeros((samples, 0)), _budget())
    np.testing.assert_allclose(prediction.predictive_mean[:, 0], expected, rtol=0.0, atol=1e-12)
    # Its predictive variance is the noise's plus the intercept's own posterior variance, sigma^2 / n.
    np.testing.assert_allclose(prediction.predictive_variance[:, 0], model.noise_variance[0] * (1.0 + 1.0 / rows), rtol=1e-12, atol=0.0)
    assert expected_noise == 0.0 or abs(model.noise_variance[0] - expected_noise) <= 1e-12


def test_the_candidate_prefilter_keeps_every_record_stage0_keeps(tmp_path: Path) -> None:
    from sv_pgs.dosage_store import DosageStore
    from sv_pgs.genotype_statistics import DosageStoreTileSource, compute_genotype_statistics
    from sv_pgs.stage2_wiring import stage0_candidates
    from tests.test_dosage_store import _write_store

    generator = np.random.default_rng(4)
    samples, records = 90, 200
    frequency = np.concatenate([np.zeros(10), generator.uniform(0.0, 0.03, size=100), generator.uniform(0.03, 0.5, size=90)])
    milli = (generator.binomial(2, frequency[:, None], size=(records, samples)) * 1000).astype(np.int64)
    _write_store(tmp_path / "store", [{"chr22": milli}])
    store = DosageStore.open(tmp_path / "store")
    columns = np.arange(samples, dtype=np.int64)
    everything = np.arange(records, dtype=np.int64)
    candidates = stage0_candidates(store, columns, np.zeros(records))
    polymorphic = int(np.sum(np.ptp(milli, axis=1) > 0))
    assert candidates.shape[0] == polymorphic  # only the monomorphic records go
    statistics = compute_genotype_statistics(
        DosageStoreTileSource(store, everything), columns, np.ones((samples, 1)), generator.normal(size=(samples, 1)), _budget(), 256, tmp_path / "ld"
    )
    np.testing.assert_array_equal(np.asarray(statistics.active_rows), candidates)
    assert candidates.shape[0] < records


def test_models_with_the_same_rows_covariates_and_likelihood_form_one_group() -> None:
    from sv_pgs.stage2_wiring import model_groups

    generator = np.random.default_rng(3)
    rows = 30
    store_columns = generator.permutation(rows + 10)[:rows].astype(np.int64)
    first = generator.uniform(size=rows) < 0.7
    second = first.copy()
    second[np.flatnonzero(first)[0]] = False
    covariates = np.array([True, False, True])
    # Models: two traits on the first rows, one on other rows, one on the first rows with other covariates, two binary
    # models on the first rows (a binary model is a group of its own), and a third trait on the first rows again.
    training = np.column_stack([first, first, second, first, first, first, first])
    covariate_columns = np.array([covariates, covariates, covariates, ~covariates, covariates, covariates, covariates])
    quantitative, binary = TraitType.QUANTITATIVE, TraitType.BINARY
    groups = model_groups(store_columns, covariate_columns, training, (quantitative, quantitative, quantitative, quantitative, binary, binary, quantitative))
    assert [group.tolist() for group in groups] == [[0, 1, 6], [2], [3], [4], [5]]


def _fitted_group(store, covariate: np.ndarray, targets: np.ndarray, training: np.ndarray, work_dir: Path, seed: int, budget: ComputeBudget | None = None, trait_types: tuple[TraitType, ...] | None = None, **arguments):
    from sv_pgs.stage2_wiring import fit_models

    work_dir.mkdir(parents=True, exist_ok=True)
    covariates = np.column_stack([np.ones(store.n_samples), covariate])
    return fit_models(
        store=store, store_columns=np.arange(store.n_samples, dtype=np.int64), covariates=covariates,
        covariate_columns=np.ones((training.shape[1], covariates.shape[1]), dtype=bool), targets=np.where(training, targets, 0.0), training=training,
        trait_types=trait_types or (TraitType.QUANTITATIVE,) * training.shape[1], log_variance_offset=None, budget=budget or _budget(), work_dir=work_dir,
        seed=seed, draw_count=16, **arguments,
    )


def _three_traits(root: Path):
    """The synthetic store (``test_full_data_fit._store``), its covariate, and three traits on its genetic value each on
    two training sets (all samples but the last fifth, all but the first): (store, covariate, model targets [n, 6],
    training [n, 6], the two held-out masks), the models in trait-major order: (trait 0, rows 0), (trait 0, rows 1), ..."""
    store, covariate, targets, genetic = _store(root, 7)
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
    from sv_pgs.dosage_store import CODES_PER_DOSAGE, DosageStore, VariantTable, write_dosage_store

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


def test_the_outer_loop_ends_on_three_traits_that_once_made_it_circle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The search went round between two plans here on some machines, about 200 of them in half an hour, and ended on others.
    Fits that end by themselves needed up to 9 plans a model; one that goes round ends after EB_STALL_TRIALS turns of two."""
    from sv_pgs import scale_mixture_ep, stage2_wiring
    from sv_pgs.compute_budget import detect_compute_budget

    plans = []
    engine_log = scale_mixture_ep.log

    def counted(message: str) -> None:
        engine_log(message)
        if found := re.match(r"eb outer: model \d+ plan (\d+):", message):
            plans.append(int(found.group(1)))
            assert plans[-1] <= 9 + 2 * scale_mixture_ep.EB_STALL_TRIALS, "the outer loop does not end"

    monkeypatch.setattr(scale_mixture_ep, "log", counted)
    monkeypatch.setattr(stage2_wiring, "pass_costs", lambda band, source, xp: (0.0, np.inf))
    store, covariates, targets = _founder_segments(tmp_path / "store")
    training = np.repeat(np.arange(store.n_samples)[:, None] < 480, 3, axis=1)
    budget = dataclasses.replace(_budget(), cpu_threads=detect_compute_budget().cpu_threads)
    fitted = _fitted_group(store, covariates, targets, training, tmp_path / "work", 4, budget)
    assert plans and all(np.isfinite(scoring.coefficients).all() for scoring in fitted.scoring)


def test_a_fit_is_the_same_where_no_folder_can_be_removed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, one_fixed_point) -> None:
    """Also a stopped fit's group folder, whose name the group takes again, may stay behind."""
    from sv_pgs import stage2_wiring

    monkeypatch.setattr(stage2_wiring, "pass_costs", lambda band, source, xp: (0.0, np.inf))
    store, covariate, targets, training, _held_out = _three_traits(tmp_path / "store")
    expected = _fitted_group(store, covariate, targets[:, :1], training[:, :1], tmp_path / "removed", 3)
    stopped = tmp_path / "kept" / "model0" / "band"
    stopped.mkdir(parents=True)
    (stopped / "half.bin").write_bytes(b"half")

    def busy(path, **keywords):
        raise OSError(errno.ENOTEMPTY, os.strerror(errno.ENOTEMPTY))

    monkeypatch.setattr(os, "rmdir", busy)
    capsys.readouterr()
    kept = _fitted_group(store, covariate, targets[:, :1], training[:, :1], tmp_path / "kept", 3)
    assert capsys.readouterr().err.count("could not remove") >= 3
    np.testing.assert_array_equal(kept.scoring[0].coefficients, expected.scoring[0].coefficients)
    np.testing.assert_array_equal(kept.noise_variance, expected.noise_variance)


@pytest.mark.parametrize("route", ["samples", "gram"])
def test_a_models_fit_does_not_depend_on_the_others_in_its_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str) -> None:
    """A strong trait, a weak one and a yes/no trait on the same people: each one's lattice is that of its fit alone, and its scores
    and noise are too, up to what the search makes of the last digits: a product's depend on how many columns it is formed for.
    Timing chooses the route, for a group and for a model alone, so it is pinned."""
    from sv_pgs import full_data_fit, scale_mixture_ep, stage2_wiring

    store, covariate, _targets, genetic = _store(tmp_path / "store", 7)
    generator = np.random.default_rng(12)
    genetic = (genetic - genetic.mean()) / genetic.std()
    traits = np.column_stack([
        0.4 * covariate + 2.0 * genetic + 0.3 * generator.standard_normal(store.n_samples),
        -0.2 * covariate + 0.2 * genetic + generator.standard_normal(store.n_samples),
        genetic + generator.standard_normal(store.n_samples) > 0.3,
    ])
    kinds = (TraitType.QUANTITATIVE, TraitType.QUANTITATIVE, TraitType.BINARY)
    held_out = np.arange(store.n_samples) >= store.n_samples * 4 // 5
    training = np.repeat(~held_out[:, None], 3, axis=1)
    monkeypatch.setattr(stage2_wiring, "pass_costs", lambda band, source, xp: (0.0, np.inf) if route == "samples" else (np.inf, 0.0))
    lines: list[str] = []
    engine_log = scale_mixture_ep.log
    monkeypatch.setattr(scale_mixture_ep, "log", lambda message: (lines.append(message), engine_log(message))[1])
    search = full_data_fit._timed_hyperparameters
    monkeypatch.setattr(full_data_fit, "_timed_hyperparameters", lambda *arguments: (lines.append("a search begins"), search(*arguments))[1])
    together = _fitted_group(store, covariate, traits, training, tmp_path / "together", 5, trait_types=kinds)
    # An inner step from a certified state never stands outside every basin (``fit_hyperparameters``: it is refused
    # and shortened). Each search counts its own models from 0: the yes/no trait's follows the other two's.
    errors: dict[str, float] = {}
    for line in lines:
        if line == "a search begins":
            errors.clear()
        found = re.search(r"model (\d+) (plan \d+|inner step accepted|joint trial)", line)
        error = re.search(r"state error ([^\s,()]+)", line)
        if found is None or error is None:
            continue
        model, kind, value = found.group(1), found.group(2), float(error.group(1))
        if kind == "inner step accepted":
            assert not (np.isfinite(errors.get(model, np.inf)) and value == np.inf), line
        if kind != "joint trial" or line.endswith(": accepted"):
            errors[model] = value
    strong, weak = (together.scoring[model].posterior_draws.log_variance_grid for model in range(2))
    assert strong.shape != weak.shape or np.max(np.abs(strong - weak)) > 0.1, "two traits on one lattice show nothing here"
    for model, kind in enumerate(kinds):
        alone = _fitted_group(store, covariate, traits[:, [model]], training[:, [model]], tmp_path / f"alone{model}", 5, trait_types=(kind,))
        joint, single = together.scoring[model], alone.scoring[0]
        np.testing.assert_array_equal(joint.store_rows, single.store_rows)
        assert joint.posterior_draws.key == single.posterior_draws.key
        np.testing.assert_array_equal(joint.posterior_draws.log_variance_grid, single.posterior_draws.log_variance_grid)
        scores = [score_genetic(store, ScoringPlan.from_models([scoring]), _budget()).means[held_out, 0] for scoring in (joint, single)]
        difference = float(np.max(np.abs(scores[0] - scores[1])) / np.std(scores[1]))
        print(f"model {model}: largest difference of a score {difference:.3g} standard deviations")
        assert difference < 1e-5, f"model {model}"
        np.testing.assert_allclose(together.noise_variance[model], alone.noise_variance[0], rtol=1e-5)
        assert together.certificate.outer_criterion_met[model] == alone.certificate.outer_criterion_met[0]


@pytest.mark.parametrize("refused", ["joint", "every"])
def test_a_band_route_start_with_no_fixed_point_costs_no_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refused: str, one_fixed_point) -> None:
    """A group whose band-route joint fit has no certified start is fitted model by model on the same Stage 0, and a
    model whose band-route fit alone has none either is fitted on the sample route; each one's refusals say why. A stub
    refuses the band route's starts: the joint ones, or every one."""
    from sv_pgs import stage2_wiring

    store, covariate, model_targets, training, _held_out = _three_traits(tmp_path / "store")
    monkeypatch.setattr(stage2_wiring, "pass_costs", lambda band, source, xp: (np.inf, 0.0))
    engine = stage2_wiring.fit_empirical_bayes
    calls: list[tuple[int, bool]] = []

    def refusing(**arguments):
        on_band = arguments["band"] is not None
        if "starts" in arguments:
            # Continued from a fit that had its start: on the samples after the band, or after a lattice check. A band fit's
            # curvature keeps the band's factor there.
            assert (arguments["solver_band"] is not None) == (refused == "joint")
            return engine(**arguments)
        assert arguments["solver_band"] is arguments["band"]
        calls.append((arguments["gaussian"].model_count, on_band))
        if on_band and (refused == "every" or arguments["gaussian"].model_count > 1):
            raise FloatingPointError("a starting point has no certified fixed point (stub)")
        return engine(**arguments)

    monkeypatch.setattr(stage2_wiring, "fit_empirical_bayes", refusing)
    events: list[tuple[str, stage2_wiring.GramBand]] = []

    class RecordedBand(stage2_wiring.GramBand):
        def __init__(self, *arguments, **keywords):
            super().__init__(*arguments, **keywords)
            events.append(("built", self))

        def release(self):
            events.append(("released", self))
            super().release()

    monkeypatch.setattr(stage2_wiring, "GramBand", RecordedBand)
    # Two traits on the first training set: one group.
    fitted = _fitted_group(store, covariate, model_targets[:, [0, 2]], training[:, [0, 2]], tmp_path / "work", 5)
    # The joint start, then each model's own; where that is refused too, the model's sample-route fit. (A model the gate
    # would quarantine is fitted on the sample route after these.)
    expected = [(2, True), (1, True), (1, True)] if refused == "joint" else [(2, True), (1, True), (1, False), (1, True), (1, False)]
    assert calls[: len(expected)] == expected
    # The group's band is released before any model's own is built: two caches of the working share are never live.
    group_band = events[0][1]
    assert events[1][0] == "released" and events[1][1] is group_band
    assert not any(what == "built" and band is group_band for what, band in events[1:])
    for model in range(2):
        reasons = [reason for reason in fitted.certificate.refusals if reason.startswith(f"model {model}: ")]
        assert any("joint fit of models 0, 1 failed, so each was fitted on its own" in reason for reason in reasons)
        assert any("fitted on the sample route" in reason for reason in reasons) == (refused == "every")
        assert fitted.scoring[model].store_rows.shape[0] > 0


@pytest.mark.parametrize("route", ["samples", "gram"])
def test_a_model_with_no_fit_on_any_route_costs_the_group_no_other(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, one_fixed_point) -> None:
    """A stub refuses the joint fit's start and every start of the second model alone: the first model of the group is
    fitted, and only the second is its covariates alone, quarantined with both failures among its refusals."""
    from sv_pgs import stage2_wiring

    store, covariate, model_targets, training, _held_out = _three_traits(tmp_path / "store")
    monkeypatch.setattr(stage2_wiring, "pass_costs", lambda band, source, xp: (np.inf, 0.0) if route == "gram" else (0.0, np.inf))
    engine = stage2_wiring.fit_empirical_bayes
    joint: list[np.ndarray] = []

    def refusing(**arguments):
        targets = np.asarray(arguments["gaussian"].targets)
        if targets.shape[1] > 1:
            joint.append(targets.copy())
        if targets.shape[1] > 1 or np.array_equal(targets[:, 0], joint[0][:, 1]):
            raise FloatingPointError("a starting point has no certified fixed point (stub)")
        return engine(**arguments)

    monkeypatch.setattr(stage2_wiring, "fit_empirical_bayes", refusing)
    fitted = _fitted_group(store, covariate, model_targets[:, [0, 2]], training[:, [0, 2]], tmp_path / "work", 5)
    assert [scoring.store_rows.shape[0] > 0 for scoring in fitted.scoring] == [True, False]
    assert not fitted.certificate.outer_criterion_met[1]
    reasons = [reason for reason in fitted.certificate.refusals if reason.startswith("model 1: ")]
    assert any("joint fit of models 0, 1 failed" in reason for reason in reasons)
    assert any("alone on the sample route it had no certified start" in reason for reason in reasons)


def test_a_quarantined_band_fit_whose_sample_refit_has_no_start_stands_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_fixed_point) -> None:
    """A band-route fit the gate would quarantine whose sample-route refit has no certified start either stands, its
    fatal terms quarantining that model alone and its refusals saying why, and the group's other models keep their fits:
    the failure neither kills the group nor repeats on a restart. A stub has the gate quarantine every band-route fit and
    refuses the first sample-route refit's start."""
    from sv_pgs import stage2_wiring

    store, covariate, model_targets, training, _held_out = _three_traits(tmp_path / "store")
    monkeypatch.setattr(stage2_wiring, "pass_costs", lambda band, source, xp: (np.inf, 0.0))
    monkeypatch.setattr(stage2_wiring, "_route_faults", lambda fit: ["budget_unresolved"])
    engine = stage2_wiring.fit_empirical_bayes
    refits: list[int] = []

    def refusing(**arguments):
        if arguments["band"] is None and "starts" not in arguments:
            refits.append(arguments["gaussian"].model_count)
            if len(refits) == 1:
                raise FloatingPointError("a starting point has no certified fixed point (stub)")
        return engine(**arguments)

    monkeypatch.setattr(stage2_wiring, "fit_empirical_bayes", refusing)
    fitted = _fitted_group(store, covariate, model_targets[:, [0, 2]], training[:, [0, 2]], tmp_path / "work", 5)
    assert refits == [1, 1]
    stands = [reason for reason in fitted.certificate.refusals if reason.startswith("model 0: ")]
    assert any("its sample-route refit had no certified start, so it stands" in reason for reason in stands)
    refitted = [reason for reason in fitted.certificate.refusals if reason.startswith("model 1: ")]
    assert any(reason.endswith("so it was fitted again alone on the sample route") for reason in refitted)
    assert all(scoring.store_rows.shape[0] > 0 for scoring in fitted.scoring)


@pytest.mark.parametrize("search_open", [False, True])
def test_only_a_fault_of_the_band_route_fits_a_model_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_fixed_point, search_open: bool) -> None:
    """A band-route fit with a state left unresolved is fitted again alone on the sample route from the prior, which
    the gate accepts, its refusals saying why. One whose search for the prior stays open goes on on the samples like any
    other, is kept from there, and is not accepted."""
    from sv_pgs import stage2_wiring
    from sv_pgs.fit_model import certificate_parts
    from sv_pgs.model_acceptance import acceptance

    store, covariate, model_targets, training, _held_out = _three_traits(tmp_path / "store")
    monkeypatch.setattr(stage2_wiring, "pass_costs", lambda band, source, xp: (np.inf, 0.0))
    engine = stage2_wiring.fit_empirical_bayes

    alone: list[bool] = []
    routes: list[tuple[bool, bool]] = []

    def by_route(**arguments):
        routes.append((arguments["band"] is not None, "starts" in arguments))
        fit = engine(**arguments)
        if "starts" not in arguments and arguments["band"] is None:
            alone.append(True)
        met = bool(alone)

        def search(models):
            searched = fit.search(models)
            value = np.full(np.shape(searched.certificate.remaining_gain), 0.0 if met else np.inf)
            settled = np.full(value.shape, met or not search_open)
            search = value if search_open else np.zeros_like(value)
            terms = {"remaining_gain": search, "prediction_move": search} | ({} if search_open else {"budget_unresolved": np.full(value.shape, int(not met))})
            return dataclasses.replace(searched, certificate=dataclasses.replace(searched.certificate, outer_criterion_met=settled, **terms))

        return dataclasses.replace(fit, certified=np.full_like(fit.certified, met or not search_open), search=search)

    monkeypatch.setattr(stage2_wiring, "fit_empirical_bayes", by_route)
    fitted = _fitted_group(store, covariate, model_targets[:, [4]], training[:, [4]], tmp_path / "work", 5)
    parts = certificate_parts(fitted.certificate, 1)
    decision = acceptance(parts.terms, parts.refusals)
    reasons = [reason for reason in fitted.certificate.refusals if "quarantined" in reason]
    if search_open:
        assert not alone and not reasons and routes[:2] == [(True, False), (False, True)]
        assert {issue["code"] for issue in decision["issues"] if issue["severity"] == "fatal"} == stage2_wiring.SEARCH_TERMS
        return
    (reason,) = reasons
    assert reason.startswith("model 0: the band route's fit would be quarantined (budget_unresolved") and reason.endswith("fitted again alone on the sample route")
    assert decision["accepted"], decision["issues"]


@pytest.mark.parametrize(("route", "trait_type"), [("samples", TraitType.QUANTITATIVE), ("gram", TraitType.QUANTITATIVE), ("samples", TraitType.BINARY)])
def test_a_fold_s_fit_reads_nothing_of_the_people_it_holds_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, trait_type: TraitType,
) -> None:
    """A fold fitted after another fold of its request is bit for bit the same where the people it holds out, whom the
    other fold trained on, have other genotypes, outcomes and covariates."""
    from sv_pgs import stage2_wiring
    from sv_pgs.dosage_store import DosageStore
    from tests.test_dosage_store import _write_store

    monkeypatch.setattr(stage2_wiring, "pass_costs", lambda band, source, xp: (0.0, np.inf) if route == "samples" else (np.inf, 0.0))
    store, covariate, targets, _genetic = _store(tmp_path / "store", 7)
    held_out = np.arange(store.n_samples) >= store.n_samples * 4 // 5
    training = np.column_stack([np.roll(~held_out, store.n_samples // 5), ~held_out])
    codes = store.read_codes(0, store.n_variants).copy()
    codes[:, held_out] = codes[::-1, held_out]
    milli = np.rint(codes / 127.0 * 1000.0).astype(np.int64)
    _write_store(tmp_path / "changed", [{"chr21": milli[:180], "chr22": milli[180:]}])
    changed = DosageStore.open(tmp_path / "changed")
    np.testing.assert_array_equal(changed.read_codes(0, store.n_variants), codes)
    if trait_type is TraitType.BINARY:
        targets = (targets > np.median(targets)).astype(np.float64)
    fits = []
    for name, source, people, outcomes in (
        ("fit", store, covariate, targets), ("fit_changed", changed, np.where(held_out, -covariate, covariate), np.where(held_out, 1.0 - targets, targets)),
    ):
        (tmp_path / name).mkdir()
        fits.append(stage2_wiring.fit_models(
            store=source, store_columns=np.arange(store.n_samples, dtype=np.int64), covariates=np.column_stack([np.ones(store.n_samples), people]),
            covariate_columns=np.ones((2, 2), dtype=bool), targets=np.column_stack([outcomes, outcomes]), training=training,
            trait_types=(trait_type,) * 2, log_variance_offset=None, budget=_budget(), work_dir=tmp_path / name, seed=5, draw_count=16,
        ))
    (other, fold), (other_changed, fold_changed) = (fit.scoring for fit in fits)
    assert not np.array_equal(other.coefficients, other_changed.coefficients)
    for name in ("store_rows", "signed_means", "signed_scales", "coefficients", "alpha", "covariate_draws", "covariate_covariance"):
        np.testing.assert_array_equal(getattr(fold, name), getattr(fold_changed, name), err_msg=name)
    assert fits[0].noise_variance[1] == fits[1].noise_variance[1]


def test_a_group_resumes_only_when_every_one_of_its_models_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sv_pgs import stage2_wiring

    generator = np.random.default_rng(9)
    samples, records = 40, 12
    milli = (generator.binomial(2, 0.3, size=(records, samples)) * 1000).astype(np.int64)
    from sv_pgs.dosage_store import DosageStore
    from tests.test_dosage_store import _write_store

    _write_store(tmp_path / "store", [{"chr22": milli}])
    store = DosageStore.open(tmp_path / "store")
    from sv_pgs.units import discard

    fitted_groups: list[list[int]] = []

    def covariates_alone(_store, _columns, covariates, targets, _measurement, _budget, work_dir, _seed, draw_count, models, *_rest):
        # A stand-in for the engine: each model's covariates-only fit, kept like any other.
        assert work_dir.is_dir()
        fitted_groups.append(models.tolist())
        return [
            stage2_wiring._null_genetic_model(stage2_wiring._covariate_least_squares(covariates, targets[:, model]), draw_count, "stand-in")
            for model in range(targets.shape[1])
        ]

    monkeypatch.setattr(stage2_wiring, "_fit_group", covariates_alone)
    training = np.column_stack([np.ones(samples, dtype=bool)] * 2 + [np.arange(samples) < samples // 2])
    targets = generator.normal(size=(samples, 3))

    def fit():
        return stage2_wiring.fit_models(
            store=store, store_columns=np.arange(samples, dtype=np.int64), covariates=np.ones((samples, 1)),
            covariate_columns=np.ones((3, 1), dtype=bool), targets=targets, training=training, trait_types=(TraitType.QUANTITATIVE,) * 3,
            log_variance_offset=None, budget=_budget(), work_dir=tmp_path / "work", seed=4, draw_count=4, identity={"store": "store"},
        )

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


@pytest.mark.parametrize("first_certified, refit", [(False, "lower"), (True, "lower"), (False, "higher"), (True, "higher"), (False, "quadratic"), (True, "memory"), (False, "certified")])
def test_of_a_fit_and_its_uncertified_lattice_refit_the_higher_bound_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first_certified: bool, refit: str, one_fixed_point) -> None:
    """An uncertified refit costs one lattice move and leaves the check open; the model keeps the fit with the higher bound.
    After a failed quadratic, or with no room for a refit, only the coarser fit is there; certified refits still advance until their lattice check
    passes. The modes are searched once, at the fit that is kept."""
    from sv_pgs import scale_mixture_ep, stage2_wiring

    store, covariate, targets, _genetic = _store(tmp_path / "store", 7)
    training = (np.arange(store.n_samples) < store.n_samples * 4 // 5)[:, None]
    monkeypatch.setattr(stage2_wiring, "pass_costs", lambda band, source, xp: (0.0, np.inf))

    engine = stage2_wiring.fit_empirical_bayes
    fits, nodes, searched = [], [], []

    failures = {"quadratic": np.linalg.LinAlgError, "memory": MemoryError}

    def fitting(**arguments):
        nodes.append(arguments["priors"][0].grid_size)
        assert len(nodes) <= (3 if refit == "certified" else 2), "an uncertified refit moved the lattice again"
        if len(nodes) > 1 and refit in failures:
            raise failures[refit]("the lattice refit failed")
        fit = engine(**arguments)
        certified = np.full_like(fit.certified, first_certified if len(nodes) == 1 else refit == "certified")

        def search(models):
            found = fit.search(models)
            searched.append(dataclasses.replace(found, certificate=dataclasses.replace(found.certificate, outer_criterion_met=certified)))
            return searched[-1]

        bound = fit.bound if len(nodes) == 1 else fits[0].bound + (1.0 if refit == "higher" else -1.0)
        fits.append(dataclasses.replace(fit, bound=bound, certified=certified, search=search))
        return fits[-1]

    def check(*arguments):
        # Two successful refits are allowed; an uncertified one must never reach the next check.
        refine = refit != "certified" or len(nodes) < 3
        return scale_mixture_ep.LatticeCheck(float(refine), 0.0, 0.0, 0.5)

    monkeypatch.setattr(stage2_wiring, "fit_empirical_bayes", fitting)
    monkeypatch.setattr(stage2_wiring, "lattice_check", check)
    fitted = _fitted_group(store, covariate, targets[:, None], training, tmp_path / "work", 5)
    assert len(nodes) == (3 if refit == "certified" else 2)
    # Refinement bisects midpoint cells without shrinking their integration interval.
    assert nodes[1] == 2 * nodes[0]
    kept = fits[-1] if refit in ("certified", "higher") else fits[0]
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
        if refit in failures:
            assert any("the lattice refit failed" in reason for reason in refusals)
        elif not first_certified:
            assert any("uncertified as well, and the lattice is not moved again" in reason for reason in refusals)


@pytest.mark.parametrize("gives_up", [None, 0, 1])
def test_a_fit_says_which_of_its_stages_gave_up_and_what_it_never_tried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gives_up: int | None) -> None:
    """The prior without annotations, then with them, then that one on a finer lattice. Whichever stage gives up, the next
    ones certify, none is run again and the model is converged; its certificate counts the stage and its reasons name it."""
    from sv_pgs import full_data_fit, scale_mixture_ep, stage2_wiring

    store, covariate, targets, _genetic = _store(tmp_path / "store", 7)
    training = (np.arange(store.n_samples) < store.n_samples * 4 // 5)[:, None]
    stages: list[tuple[bool, int]] = []
    tried: list[int] = []

    def stage(priors, starts, oracle, working_bytes, tolerance, courses):
        (prior,) = priors
        assert all(point is not None for point in oracle(list(starts)))
        met = len(stages) != gives_up
        # Only the first stage tries a weight, and only it ends below a place it had.
        fell = 0.0 if stages else 2.5
        if not stages:
            courses[0].tried.add(prior.smoothing_blocks[0].name)
        tried.append(len(courses[0].tried))
        stages.append((bool(prior.annotation_groups), prior.grid_size))
        return [
            dataclasses.replace(fit, certified=met, remaining_gain=0.0, prediction_move=0.0, fell=fell, refusal="" if met else f"model {model}: it stood still")
            for model, fit in enumerate(full_data_fit._ended_fits(oracle, tolerance))
        ]

    monkeypatch.setattr(stage2_wiring, "pass_costs", lambda band, source, xp: (0.0, np.inf))
    monkeypatch.setattr(full_data_fit, "_timed_hyperparameters", stage)
    monkeypatch.setattr(stage2_wiring, "lattice_check", lambda *arguments: scale_mixture_ep.LatticeCheck(float(len(stages) < 3), 0.0, 0.0, 0.5))
    fitted = _fitted_group(store, covariate, targets[:, None], training, tmp_path / "work", 5)
    assert stages == [(False, stages[0][1]), (True, stages[0][1]), (True, 2 * stages[0][1])]
    certificate = fitted.certificate
    assert certificate.outer_criterion_met[0] and certificate.open_stages[0] == (gives_up is not None)
    # The stage with annotations keeps what the first one tried; on another lattice every weight is a new one.
    assert tried == [1, 1, 0] and certificate.never_tried[0] == certificate.penalty_weights[0] > 0 and certificate.fell[0] == 2.5
    named = [reason for reason in fitted.certificate.refusals if "ended uncertified" in reason]
    if gives_up is None:
        assert not named
    else:
        (reason,) = named
        assert reason.endswith(f"the stage {('without', 'with')[gives_up]} annotations on {stages[0][1]} nodes ended uncertified: it stood still")


@pytest.mark.parametrize("failing", ["search", "refit"])
def test_a_failure_in_a_group_ends_no_other_models_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str) -> None:
    """Where the group's search for its priors raises, or its refit on moved lattices, each model gets the fit it has alone."""
    from sv_pgs import full_data_fit, scale_mixture_ep, stage2_wiring

    store, covariate, model_targets, training, _held_out = _three_traits(tmp_path / "store")
    targets, rows = model_targets[:, [0, 2]], training[:, [0, 2]]
    monkeypatch.setattr(stage2_wiring, "pass_costs", lambda band, source, xp: (0.0, np.inf))
    monkeypatch.setattr(stage2_wiring, "lattice_check", lambda prior, *arguments: scale_mixture_ep.LatticeCheck(float(failing == "refit" and prior.grid_size < 80), 0.0, 0.0, 0.5))
    learn, groups = full_data_fit._timed_hyperparameters, []

    def raising(priors, starts, oracle, *arguments):
        if len(priors) > 1:
            groups.append([prior.grid_size for prior in priors])
            if failing == "search" or min(groups[-1]) >= 80:
                assert all(point is not None for point in oracle(list(starts)))
                raise np.linalg.LinAlgError("the test's quadratic failed")
        return learn(priors, starts, oracle, *arguments)

    monkeypatch.setattr(full_data_fit, "_timed_hyperparameters", raising)
    together = _fitted_group(store, covariate, targets, rows, tmp_path / "together", 5)
    assert groups
    for model in range(2):
        assert any("failed, so each was fitted on its own" in reason for reason in together.certificate.refusals)
        alone = _fitted_group(store, covariate, targets[:, [model]], rows[:, [model]], tmp_path / f"alone{model}", 5)
        found, expected = together.scoring[model].coefficients, alone.scoring[0].coefficients
        np.testing.assert_allclose(found, expected, rtol=0.0, atol=1e-5 * np.std(expected))  # up to the last digits, as above
        assert together.certificate.outer_criterion_met[model] == alone.certificate.outer_criterion_met[0]


def test_a_seeded_quadratic_failure_fits_from_the_prior(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_fixed_point) -> None:
    """A seeded fit whose quadratic fails keeps the seed's reason and fits from the prior on the same lattice."""
    from sv_pgs import scale_mixture_ep, stage2_wiring

    store, covariate, targets, _genetic = _store(tmp_path / "store", 7)
    training = (np.arange(store.n_samples) < store.n_samples * 4 // 5)[:, None]
    monkeypatch.setattr(stage2_wiring, "pass_costs", lambda band, source, xp: (0.0, np.inf))
    monkeypatch.setattr(stage2_wiring.warm_seeds, "seed_lattice", lambda seed, nodes: nodes)
    monkeypatch.setattr(stage2_wiring.warm_seeds, "warm_start", lambda seed, prior, *arguments: SimpleNamespace(
        hyperparameters=scale_mixture_ep.initial_hyperparameters(prior), noise=1.0, mean=np.zeros(prior.variant_count),
        components=np.zeros((1, prior.variant_count)), component_noises=np.ones(1), settled=False, note="the test's seed",
    ))

    engine = stage2_wiring.fit_empirical_bayes
    calls = []

    def fitting(**arguments):
        calls.append(arguments)
        assert len(calls) <= 2
        if len(calls) == 1:
            assert "starts" in arguments
            raise np.linalg.LinAlgError("the seeded quadratic failed")
        assert "starts" not in arguments
        return engine(**arguments)

    monkeypatch.setattr(stage2_wiring, "fit_empirical_bayes", fitting)
    monkeypatch.setattr(stage2_wiring, "lattice_check", lambda *arguments: scale_mixture_ep.LatticeCheck(0.0, 0.0, 0.0, 0.5))
    fitted = _fitted_group(store, covariate, targets[:, None], training, tmp_path / "work", 5, seeds=[object()])
    assert len(calls) == 2
    assert np.all(np.isfinite(fitted.scoring[0].coefficients)) and fitted.scoring[0].store_rows.size > 0
    assert any("fitted from the prior: the seeded quadratic failed" in reason for reason in fitted.certificate.refusals)
