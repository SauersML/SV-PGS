"""The real engine behind fit_model.fit and the bench-real adapter, on synthetic data.

Machinery checks only: the fit is certified at the draw count's tolerance, the artifact round-trips, and scoring the
store reproduces the fitted model's in-sample predictor. Accuracy is measured in ``benchmarks``.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import fit_model, full_data_fit, law_learning, null_fit, prior_search, stage2_wiring, tilted_laws
from sv_pgs.artifact import load_model, predict, save_model, write_predictions
from sv_pgs.code_arrays import write_column
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.config import TraitType, VariantClass
from sv_pgs.dosage_store import CODES_PER_DOSAGE, VARIANT_CLASSES, VARIANT_CLASS_LEGEND, DosageStore, variant_column_directory
from sv_pgs.fast_scoring import SIGNED_CODE_OFFSET
from sv_pgs.finished import discard
from sv_pgs.fit_memory import FitSize, Learning
from sv_pgs.fit_model import write_model
from sv_pgs.memory_broker import TooLittleMemory
from sv_pgs.model_acceptance import acceptance, failures
from sv_pgs.shared_codes import TrainingCodes
from tests.engine_support import patch_engine
from tests.budgets import cpu_budget, cuda_budget
from tests.stores import statistics_of, trait_request, trait_store, write_store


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
    statistics = statistics_of(store, codes, np.ones((samples, 1)), generator.normal(size=(samples, 1)), 1, cpu_budget(), 1 << 28)
    np.testing.assert_array_equal(np.asarray(statistics.active_rows), candidates)
    assert candidates.shape[0] < records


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
        passes.extend(1 for _own in arguments[2])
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
    alone = {disease: fit([disease], f"alone{disease}").scoring[0] for disease in (0, 4)}
    for together in (in_turn, side_by_side):
        assert [bool(reason) for reason in failures(together.certificate.refusals, 5)] == [False, True, False, True, False]
        assert [scoring.store_rows.shape[0] > 0 for scoring in together.scoring] == [True, False, True, False, True]
        for disease, expected in alone.items():
            for name in ("coefficients", "alpha", "covariate_draws", "covariate_spread", "predictive_intercept_shift", "genetic_variance"):
                own = getattr(together.scoring[disease], name)
                np.testing.assert_allclose(own, getattr(expected, name), rtol=1e-6, atol=1e-9, err_msg=f"{disease}: {name}")


@pytest.mark.parametrize("trait_type", (TraitType.QUANTITATIVE, TraitType.BINARY))
def test_traits_with_their_own_people_and_covariates_are_fitted_together_and_each_as_it_is_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_fixed_point, trait_type: TraitType,
) -> None:
    """Three traits that leave out different people (measured ones: only the second leaves out any), two of them with a covariate that nobody else has and each with its own copy of the
    common one, 0 where the trait has no target. They read the genotypes together, and the last two are to the bit what they are alone: a measured one from its law on. Nobody who counts
    for the second carries one of the records, which so has no part in it. (In another order and company: tests/test_made_up_people.py.)"""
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
    together = fit("together", [0, 1, 2])
    assert groups == [[0, 1, 2]]
    assert trait_type == TraitType.BINARY or max(beside) == 3, "the measured traits didn't learn in the same reads"
    alone = {model: fit(f"alone{model}", [model])[0] for model in (1, 2)}
    assert [rare in scoring.store_rows for scoring in (*together, *alone.values())] == [True, False, True, False, True]
    assert all(np.all(np.isfinite(values)) for scoring in alone.values() for values in (scoring.coefficients, scoring.posterior_draws.tile(0, scoring.coefficients.size)))
    if trait_type == TraitType.QUANTITATIVE:  # before the scores: where a law differs, the chains can't be the same
        for model, own in zip(alone, laws[1:], strict=True):
            (law, noise), (expected_law, expected_noise) = laws[0][model], own[model]
            for field in dataclasses.fields(expected_law):
                np.testing.assert_array_equal(getattr(law, field.name), getattr(expected_law, field.name), err_msg=f"{model}: its law's {field.name}")
            assert noise == expected_noise, model
    for model, expected in alone.items():
        for name in ("store_rows", "signed_means", "signed_scales", "coefficients", "alpha", "covariate_draws", "covariate_spread", "predictive_intercept_shift"):
            np.testing.assert_array_equal(getattr(together[model], name), getattr(expected, name), err_msg=f"{model}: {name}")
        drawn, own = together[model].posterior_draws.arrays(), expected.posterior_draws.arrays()
        assert drawn.keys() == own.keys()
        for name, values in own.items():
            np.testing.assert_array_equal(drawn[name], values, err_msg=f"{model}: its draws' {name}")
    for model, scoring in enumerate(together):
        np.testing.assert_array_equal(scoring.alpha != 0.0, chosen[model])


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


@pytest.mark.parametrize("cards", [1, 4])
def test_measured_traits_are_on_the_cards_from_the_sizes_on_at_which_these_were_as_fast(cards: int) -> None:
    pays = stage2_wiring.CARD_PAYS
    size = FitSize(people=pays.people, covariates=12, genotypes=pays.people * pays.records // 4, table=1 << 20, annotations=9, chromosomes=(pays.records,), threads=2)
    learning = Learning(starts=2, chains=4, columns=12, sampling=32, traits=pays.traits, own=pays.traits)
    budget = dataclasses.replace(cuda_budget(*[30 * 10**9] * cards, host_bytes=10**13), cpu_threads=pays.processors)
    on, why = stage2_wiring.measured_on(budget, size, learning, pays.traits, pays.people)
    said = stage2_wiring.forecast(size, pays.traits, 1, on, learning, why)
    assert on == budget and "at least as fast" in why
    assert f"{pays.traits} measured traits" in said[0] and "raphics card" in said[1] and said[1].endswith(why) and re.search(r"room for (all|up to) \d+ at once\.", said[3])
    # Where others have the memory of the smallest card it stays the card, and the fit says what it lacks before it begins.
    stage2_wiring.require_memory(size, 1, on, learning)
    taken = dataclasses.replace(budget, device_bytes=(*budget.device_bytes[1:], 10**8))
    assert stage2_wiring.measured_on(taken, size, learning, pays.traits, pays.people) == (taken, why)
    needed, whose = re.search(r"and (\d+\.\d) GB of (the|each) graphics card's memory$", said[2]).groups()
    with pytest.raises(TooLittleMemory, match=rf"need {needed} GB of {whose} graphics card's memory, and 0\.1 GB are free"):
        stage2_wiring.require_memory(size, 1, taken, learning)
    # One that is too full to be used at all counts too, and ends the fit, but not one that belongs on the processors.
    full = dataclasses.replace(stage2_wiring._processors_of(budget), device_sizes=budget.device_sizes, full="card 0 has 268 MB of its memory free")
    with pytest.raises(TooLittleMemory, match="belongs on the graphics cards: card 0 has 268 MB of its memory free"):
        stage2_wiring.measured_on(full, size, learning, pays.traits, pays.people)
    assert not stage2_wiring.measured_on(full, size, learning, pays.traits - 1, pays.people)[0].device_ids
    # With less of anything, more processors or too small a card it is the processors.
    small, busier = dataclasses.replace(budget, device_sizes=(*budget.device_sizes[1:], 10**9)), dataclasses.replace(budget, cpu_threads=pays.processors + 1)
    fewer = size._replace(chromosomes=(pays.records - 1,))
    for because, *case in (
        ("measured to be as fast only from", budget, size, learning, pays.traits - 1, pays.people), ("measured to be as fast only from", budget, size, learning, pays.traits, pays.people - 1),
        ("measured to be as fast only from", budget, fewer, learning, pays.traits, pays.people), ("measured to be as fast only from", busier, size, learning, pays.traits, pays.people),
        ("and it has 1.0 GB", small, size, learning, pays.traits, pays.people),
    ):
        on, why = stage2_wiring.measured_on(*case)
        assert not on.device_ids and because in why and stage2_wiring.forecast(size, pays.traits, 1, on, learning, why)[1].startswith(f"all of it runs on {on.cpu_threads} processors. None of it")
    # Without a card there is nothing to say.
    assert stage2_wiring.measured_on(on, size, learning, pays.traits, pays.people) == (on, "")


def test_a_fit_that_goes_on_stays_where_it_began_and_a_yes_no_trait_doesn_t_follow_the_rule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Three measured traits, where a card pays from three on, also once two of them are done."""
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7)
    kinds, targets = (TraitType.QUANTITATIVE,) * 3 + (TraitType.BINARY,), np.column_stack([trait, trait, trait, _above_median(trait)])
    training, reliability = np.ones(targets.shape, dtype=bool), np.zeros(store.n_variants)
    budget = cuda_budget(1 << 34, host_bytes=1 << 36)

    def cards(asked: list[bool], traits: int) -> dict[TraitType, int]:
        monkeypatch.setattr(stage2_wiring, "CARD_PAYS", stage2_wiring.Amount(traits=traits, people=store.n_samples, records=store.n_variants, processors=1))
        needed = stage2_wiring.request_needs(
            store, np.arange(store.n_samples), np.ones((4, 2), dtype=bool), training, stage2_wiring.held_out(targets, training), stage2_wiring.model_groups(targets, training, kinds),
            np.array(asked), kinds, reliability, 1, budget, tmp_path / "restart",
        )
        assert all(own.size.tables == (not own.budget.device_ids) for own in needed.values())
        return {kind: len(own.budget.device_ids) for kind, own in needed.items()}

    assert cards([True] * 4, 3) == cards([False, False, True, True], 3) == {TraitType.QUANTITATIVE: 1, TraitType.BINARY: 1}
    assert cards([True] * 4, 4) == {TraitType.QUANTITATIVE: 0, TraitType.BINARY: 1}


def test_a_batch_has_only_traits_that_share_their_reads_and_no_more_than_have_room() -> None:
    assert stage2_wiring._batches(range(6), 2, "abaabc".__getitem__) == [[0, 2], [3], [1, 4], [5]]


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


def test_a_trait_is_fitted_and_scored_beside_one_that_cannot_be_fitted(tmp_path: Path, one_fixed_point) -> None:
    """Two traits, the first with no more training people than covariates. The second has its scores, the first no column, and is named with
    the reason."""
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7)
    people, names = np.arange(store.n_samples), np.array(["covariate"])
    np.savez(
        tmp_path / "cohort.npz", research_ids=np.array([f"person{person}" for person in people]), store_columns=people, covariates=covariate[:, None],
        covariate_names=names, covariate_columns=np.ones((2, 1), dtype=bool), targets=np.column_stack([trait, trait]),
        training=np.column_stack([people < 2, people >= 10]), model_names=np.array(["few", "many"]), trait_types=np.array(["quantitative"] * 2),
    )
    np.savez(tmp_path / "people.npz", sample_indices=people[:10], covariates=covariate[:10, None], covariate_names=names)
    model, scores = tmp_path / "model", tmp_path / "scores.npz"
    fitted = write_model(store.root, tmp_path / "cohort.npz", model, detect_compute_budget())
    scored = write_predictions(model, store.root, tmp_path / "people.npz", scores, detect_compute_budget())
    with np.load(scores) as written:
        assert (written["model_names"].tolist(), written["failed"].tolist()) == (["many"], ["few"])
        (reason,) = written["failed_reasons"].tolist()
        assert written["genetic_mean"].shape == (10, 1) and np.all(np.isfinite(written["genetic_mean"])) and np.ptp(written["genetic_mean"]) > 0.0
    assert "no residual degrees of freedom" in reason
    assert fitted == scored == {"few": reason}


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


def test_a_measured_trait_whose_fit_fails_is_named_and_leaves_the_other_the_bits_it_has_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, covariate, model_targets, training, _held_out = _three_traits(tmp_path / "store")
    targets, rows = model_targets[:, [0, 2]], training[:, [0, 2]]
    alone = _fit(store, covariate, targets[:, [0]], rows[:, [0]], tmp_path / "alone", 5)
    second, sampled = targets[rows[:, 1], 1], stage2_wiring.fit_from_samples

    def failing(gaussian, *arguments, **named):
        if np.array_equal(np.asarray(gaussian.targets)[:, 0], second):
            raise np.linalg.LinAlgError("the test's stub")
        return sampled(gaussian, *arguments, **named)

    monkeypatch.setattr(stage2_wiring, "fit_from_samples", failing)
    together = _fit(store, covariate, targets, rows, tmp_path / "together", 5)
    first, failed = failures(together.certificate.refusals, 2)
    assert not first and "the test's stub" in failed and together.scoring[1].store_rows.size == 0
    for name in ("store_rows", "coefficients", "alpha", "covariate_draws"):
        np.testing.assert_array_equal(getattr(together.scoring[0], name), getattr(alone.scoring[0], name), err_msg=name)
    assert together.noise_variance[0] == alone.noise_variance[0]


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
