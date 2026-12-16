"""Stage 2 end to end: a dosage store, Stage 0, empirical Bayes from the prior, and scoring held-out samples.

A correctness test of the wiring on synthetic data, not an accuracy claim (accuracy comes from
benchmarks/): the fit must be certified, its in-sample predictor must equal what the scorer computes from the store,
and its held-out scores must carry the simulated signal.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import DosageStore
from sv_pgs.dual_solve import DualGaussian, StreamedDualSource
from sv_pgs.fast_scoring import ScoringPlan, score_genetic
from sv_pgs.full_data_fit import _ridge_mean, block_grams, covariate_residual_variance, fit_full_data, moment_starts, scoring_models, stage0_lattice
from sv_pgs.genotype_statistics import DosageStoreTileSource, compute_genotype_statistics
from sv_pgs.memory_broker import HOST, current_broker, memory_scope
from sv_pgs.scale_mixture_ep import scale_mixture_prior
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from tests.stage0_support import mosaic_codes
from tests.test_dosage_store import _write_store

_SAMPLES = 500
_TRAINING = 400
_BLOCK_CAP = 64
_DRAWS = 16
_WORKSPACE_BYTES = 1 << 26


def _budget() -> ComputeBudget:
    return ComputeBudget(
        device_kind="cpu", device_ids=(), device_names=(), device_bytes=(), device_compute_capabilities=(), host_bytes=1 << 31, cpu_threads=2
    )


def _store(root: Path, seed: int, tied: bool = False, counts: tuple[int, int] = (180, 140)):
    """Two chromosomes of mosaic dosages in one store half, and a trait with 15 causal variants (h2 = 0.5). With
    ``tied``, every tenth record repeats its predecessor and every tenth one after it is its predecessor's negation
    (dosage 2 - d): exact training ties of both signs, as a hard-genotype store has by the tens of thousands."""
    generator = np.random.default_rng(seed)
    codes = {name: mosaic_codes(generator, _SAMPLES, count) for name, count in zip(("chr21", "chr22"), counts)}
    if tied:
        for values in codes.values():
            values[1::10] = values[0::10][: values[1::10].shape[0]]
            values[6::10] = 254 - values[5::10][: values[6::10].shape[0]]
    milli = {name: np.rint(values.astype(np.float64) / 127.0 * 1000.0).astype(np.int64) for name, values in codes.items()}
    _write_store(root, [milli])
    store = DosageStore.open(root)
    dosage = np.concatenate([store.read_codes(0, store.n_variants).astype(np.float64)]).T / 127.0
    causal = generator.choice(dosage.shape[1], size=15, replace=False)
    effects = np.zeros(dosage.shape[1])
    effects[causal] = generator.standard_normal(15)
    genetic = (dosage - dosage.mean(axis=0)) @ effects
    genetic *= np.sqrt(0.5) / np.std(genetic)
    covariate = generator.standard_normal(_SAMPLES)
    targets = 0.3 * covariate + genetic + np.sqrt(0.5) * generator.standard_normal(_SAMPLES)
    return store, covariate, targets, genetic


def test_stage2_by_mean_field_is_certified_and_scores_the_held_out_samples(tmp_path: Path) -> None:
    # The same store and prior through the streamed mean-field oracle (``_FullDataMeanField``).
    store, covariate, targets, genetic = _store(tmp_path / "store", 7)
    training = np.arange(_TRAINING)
    held_out = np.arange(_TRAINING, _SAMPLES)
    training_covariates = np.column_stack([np.ones(_TRAINING), covariate[training]])
    statistics = compute_genotype_statistics(
        DosageStoreTileSource(store, np.arange(store.n_variants)),
        training,
        training_covariates,
        targets[training, None],
        _budget(),
        _BLOCK_CAP,
        tmp_path / "ld",
    )
    member_count = statistics.active_rows.shape[0]
    store_covariates = np.column_stack([np.ones(_SAMPLES), covariate])
    mask = np.zeros((_SAMPLES, 1))
    mask[training, 0] = 1.0
    offsets = np.zeros(member_count)
    classes = (np.arange(member_count) % 5 == 0).astype(np.int64)
    # The single-variant likelihoods that set the lattice take the covariate-only residual variance as the noise.
    start_noise = float(covariate_residual_variance(targets[:, None], mask, store_covariates)[0])
    nodes, floor, top = stage0_lattice(statistics, 0, start_noise, offsets, 0.5 / _DRAWS)
    prior = scale_mixture_prior(
        class_index=classes, log_variance_offset=offsets, annotation_design=np.zeros((member_count, 0)), annotation_groups=(),
        nodes=nodes, floor=floor, top=top,
    )
    source = StreamedDualSource(StoreGenotypeBlockSource.from_statistics(store, statistics, _budget(), _WORKSPACE_BYTES))
    gaussian = DualGaussian(
        source=source, training=mask, targets=targets[:, None], offsets=np.zeros((_SAMPLES, 1)), covariates=store_covariates,
        grams=block_grams(statistics, start_noise), probe_count=_DRAWS, seed=11,
    )
    fit = fit_full_data(gaussian=gaussian, statistics=statistics, prior=prior, draw_count=_DRAWS, working_bytes=1 << 22, seed=13)
    # Continued from its own fit (``stage2_wiring``'s lattice-check refit, here on the same lattice): certified again,
    # with no more outer iterations than the fit from the prior took.
    continued = fit_full_data(
        gaussian=gaussian, statistics=statistics, prior=prior, draw_count=_DRAWS, working_bytes=1 << 22, seed=13,
        starts=list(fit.hyperparameters), start_noise=np.asarray(fit.noise_variance, dtype=np.float64), start_mean=fit.member_mean,
    )
    if not continued.certificate.restored_best[0]:
        assert continued.certificate.remaining_gain[0] <= 0.5 / _DRAWS
    assert continued.certificate.outer_iterations[0] <= fit.certificate.outer_iterations[0]
    certificate = fit.certificate
    # The certificate is bound to the returned state: a restored best-ELBO state withholds the outer loop's terms.
    if certificate.restored_best[0]:
        assert np.isnan(certificate.remaining_gain[0]) and not certificate.outer_criterion_met[0]
    else:
        assert certificate.remaining_gain[0] <= 0.5 / _DRAWS
    assert certificate.budget_unresolved[0] == 0 and certificate.mixture_components[0] == len(fit.member_components) >= 1
    assert certificate.mean_move[0] <= certificate.draw_tolerance[0]
    assert certificate.noise_gain[0] <= 0.5 / _DRAWS
    from sv_pgs.full_data_fit import state_digest

    parts = [fit.member_mean[:, 0], fit.hyperparameters[0].coefficients, np.atleast_1d(fit.hyperparameters[0].log_smoothing),
             np.array([float(fit.noise_variance[0])])]
    parts += [part[:, 0] for shift, omega in fit.member_components for part in (shift, omega)]
    parts += [fit.component_weights[:, 0], fit.covariate_coefficients[:, 0]]
    np.testing.assert_array_equal(certificate.state_digest[0], state_digest(parts))
    assert not np.array_equal(certificate.state_digest[0], state_digest([fit.member_mean[:, 0] * 2.0, *parts[1:]]))
    scoring = scoring_models(fit, prior, statistics, [TraitType.QUANTITATIVE], _DRAWS, seed=12)
    # The draws are a law, drawn by tiles when scored; nothing members x draws is held by the scoring model.
    from sv_pgs.draw_laws import ProductMixtureDraws

    assert isinstance(scoring[0].posterior_draws, ProductMixtureDraws)
    scores = score_genetic(store, ScoringPlan.from_models(scoring), _budget())
    # The scorer's in-sample genetic score is q's own X m, read back from the store (the dual solver's mean at q's
    # sites is m only to its solve's bound, so it is not the reference here).
    signed = store.read_codes(0, store.n_variants).astype(np.float64) - 127.0
    standardized = (signed[statistics.active_rows] - statistics.means[:, None]) / statistics.scales[:, None]
    expected = standardized.T[training] @ fit.member_mean[:, 0]
    np.testing.assert_allclose(scores.means[training, 0], expected, rtol=1e-8, atol=1e-8)
    assert np.corrcoef(scores.means[held_out, 0], genetic[held_out])[0, 1] > 0.5
    assert np.all(scores.variances[held_out, 0] > 0.0)

def _mean_field_fit(tmp_path: Path, engine=fit_full_data):
    """``test_stage2_by_mean_field_is_certified_and_scores_the_held_out_samples``'s problem: a function fitting it by the
    mean-field route with ``engine`` and its keywords, each fit on a dual solver of its own."""
    store, covariate, targets, _genetic = _store(tmp_path / "store", 7)
    training = np.arange(_TRAINING)
    statistics = compute_genotype_statistics(
        DosageStoreTileSource(store, np.arange(store.n_variants)), training, np.column_stack([np.ones(_TRAINING), covariate[training]]),
        targets[training, None], _budget(), _BLOCK_CAP, tmp_path / "ld",
    )
    member_count = statistics.active_rows.shape[0]
    store_covariates = np.column_stack([np.ones(_SAMPLES), covariate])
    mask = np.zeros((_SAMPLES, 1))
    mask[training, 0] = 1.0
    offsets = np.zeros(member_count)
    start_noise = float(covariate_residual_variance(targets[:, None], mask, store_covariates)[0])
    nodes, floor, top = stage0_lattice(statistics, 0, start_noise, offsets, 0.5 / _DRAWS)
    prior = scale_mixture_prior(
        class_index=(np.arange(member_count) % 5 == 0).astype(np.int64), log_variance_offset=offsets, annotation_design=np.zeros((member_count, 0)),
        annotation_groups=(), nodes=nodes, floor=floor, top=top,
    )
    source = StreamedDualSource(StoreGenotypeBlockSource.from_statistics(store, statistics, _budget(), _WORKSPACE_BYTES))

    def fit(**continuation):
        gaussian = DualGaussian(
            source=source, training=mask, targets=targets[:, None], offsets=np.zeros((_SAMPLES, 1)), covariates=store_covariates,
            grams=block_grams(statistics, start_noise), probe_count=_DRAWS, seed=11,
        )
        return engine(
            gaussian=gaussian, statistics=statistics, prior=prior, draw_count=_DRAWS, working_bytes=1 << 22, seed=13, **continuation,
        )

    return fit


def test_a_fit_returns_the_noise_of_its_mixture(tmp_path: Path) -> None:
    """The residual variance beside the mixture's mean and draws is the mixture's, sum_c w_c sigma_c^2, not its first
    mode's: a prediction's variance is that plus the draws'."""
    fit = _mean_field_fit(tmp_path)()
    noises = np.array([noise[0] for noise in fit.component_noises])
    assert noises.size > 1 and np.ptp(noises) > 0.0
    np.testing.assert_allclose(fit.noise_variance[0], fit.component_weights[:, 0] @ noises, rtol=1e-12)
    assert fit.noise_variance[0] != noises[0]


def test_a_fit_continued_from_its_own_fixed_point_and_mixture_is_the_same_fit_in_a_few_sweeps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The empirical Bayes side of a warm start (a seed's or any earlier fit's state, ``stage2_wiring``): continued from
    a converged fit's hyperparameters, noise, main fixed point (``component_means[0]``) and mode mixture
    (``mixture_start``), the fit reaches the same fixed point and mixture, to the draws' resolution, in a handful of
    sweeps, where the cold fit took dozens: its empirical Bayes in at most 10. Its mode mixture solves the earlier
    components from their own means and noise; the earlier ridge component moves off its plateau into the main mode
    (``_mode_mixture``), where it is merged, and the main fixed point comes back, so the settled search stands: neither
    the ridge start nor an order runs again."""
    from sv_pgs import full_data_fit
    from sv_pgs.full_data_fit import MixtureStart, _FullDataMeanField

    fit = _mean_field_fit(tmp_path)
    sweep = _FullDataMeanField._sweep
    # Sweeps of the empirical Bayes' oracle (the one with an allowance) and of the mode mixture's, and the mixture's
    # searches from the ridge start or from zero.
    sweeps = {"eb": 0, "mixture": 0}
    searches = [0]

    def counted(self, model, hyperparameters):
        sweeps["eb" if self.pass_allowance is not None else "mixture"] += 1
        return sweep(self, model, hyperparameters)

    class Orders(full_data_fit._OrderSearch):
        def __init__(self, main, models, orders, seed):
            searches[0] += len(orders)
            super().__init__(main, models, orders, seed)

        def _sweeps(self, requests):
            sweeps["mixture"] += len(requests)
            return super()._sweeps(requests)

    ridge_mean = full_data_fit._ridge_mean

    def ridge(*arguments, **keywords):
        searches[0] += 1
        return ridge_mean(*arguments, **keywords)

    monkeypatch.setattr(_FullDataMeanField, "_sweep", counted)
    monkeypatch.setattr(full_data_fit, "_OrderSearch", Orders)
    monkeypatch.setattr(full_data_fit, "_ridge_mean", ridge)
    cold = fit()
    cold_sweeps, cold_searches = dict(sweeps), searches[0]
    sweeps.update(eb=0, mixture=0)
    searches[0] = 0
    warm = fit(
        starts=cold.hyperparameters, start_noise=cold.component_noises[0], start_mean=cold.component_means[0],
        mixture_start=MixtureStart(
            means=cold.component_means, noises=cold.component_noises, counts=cold.certificate.mixture_components, settled=cold.mixture_settled,
        ),
    )
    components = int(cold.certificate.mixture_components[0])
    print(
        f"warm start: cold fit {cold_sweeps} sweeps ({cold_searches} searches); continued from its own fixed point and its {components} "
        f"components' mixture {sweeps} sweeps ({searches[0]} searches), {int(warm.certificate.mixture_components[0])} modes"
    )
    assert sweeps["eb"] <= 10 < sum(cold_sweeps.values())
    # The cold fit searches its whole budget, the ridge start and K orders; the continuation's main fixed point comes
    # back, so that search stands and its mixture costs only its components' solves.
    assert cold_searches == _DRAWS + 1 and searches[0] == 0
    assert sweeps["mixture"] < cold_sweeps["mixture"] and sum(sweeps.values()) < sum(cold_sweeps.values())
    assert warm.certificate.outer_criterion_met[0] == cold.certificate.outer_criterion_met[0]
    for hyperparameters, earlier in zip(warm.hyperparameters, cold.hyperparameters):
        np.testing.assert_allclose(hyperparameters.coefficients, earlier.coefficients, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(warm.component_noises[0], cold.component_noises[0], rtol=1e-3)
    # The ridge component was merged, so the mixture's noise moves with its weights, within the draws' resolution.
    np.testing.assert_allclose(warm.noise_variance, cold.noise_variance, rtol=1.0 / _DRAWS)
    assert np.corrcoef(warm.member_mean[:, 0], cold.member_mean[:, 0])[0, 1] > 0.999


def test_an_empirical_bayes_past_its_allowance_ends_at_its_best_state_uncertified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``EB_PASSES``: a model whose empirical Bayes has spent its sweeps is refused every later trial, which costs no
    sweep, and the outer loop ends by its own rules: the fit returns the best-ELBO state it solved, its certificate's
    outer criterion unmet with the allowance among its refusals, and the stages' sweeps past the allowance are only
    the re-solve at the held point."""
    from sv_pgs import full_data_fit
    from sv_pgs.full_data_fit import _FullDataMeanField

    fit = _mean_field_fit(tmp_path)

    # The empirical Bayes' oracles (an unbounded sibling is the mode mixture's), the calls each takes once spent, and
    # the passes of those that solved, and the highest ELBO so far.
    oracles: list[_FullDataMeanField] = []
    highest = [-np.inf]
    refused_calls = [0]
    solved_after: list[int] = []
    call = _FullDataMeanField.__call__

    def counted(self, hyperparameters):
        if self.pass_allowance is not None and not any(self is oracle for oracle in oracles):
            oracles.append(self)
        spent_before, passes = bool(self.allowance_spent[0]), int(self.model_passes[0])
        points = call(self, hyperparameters)
        highest[0] = self.best[0][0].elbo
        if spent_before:
            refused_calls[0] += 1
            assert refused_calls[0] < 1_000, "the outer loop does not end against refused trials"
            if points[0] is None:
                # A refused trial costs no sweep.
                assert int(self.model_passes[0]) == passes
            else:
                solved_after.append(int(self.model_passes[0]) - passes)
        return points

    monkeypatch.setattr(_FullDataMeanField, "__call__", counted)
    unbounded = fit()
    spent = sum(int(oracle.model_passes[0]) for oracle in oracles)
    assert not any(oracle.allowance_spent[0] for oracle in oracles)
    # An allowance the cold fit's first solve and one more trial spend.
    oracles.clear()
    allowance = spent // 3
    monkeypatch.setattr(full_data_fit, "EB_PASSES", allowance)
    ended = fit()
    (oracle,) = oracles
    assert oracle.allowance_spent[0] and refused_calls[0] > 0
    certificate = ended.certificate
    assert certificate.budget_unresolved[0] >= 1 and not certificate.outer_criterion_met[0]
    assert any(f"spent its allowance of {allowance} sweeps" in refusal for refusal in certificate.refusals)
    # Past its allowance the stage solved only once more, at its held point (the outer loop's last call).
    assert len(solved_after) <= 1
    assert int(oracle.model_passes[0]) < spent
    # The returned state is the best ELBO the stage solved, and still the trait's: certified or not, it scores.
    assert float(oracle.elbo[0]) >= highest[0] - 0.5 / _DRAWS
    assert np.corrcoef(ended.member_mean[:, 0], unbounded.member_mean[:, 0])[0, 1] > 0.5


def test_a_trial_whose_solve_ended_unresolved_does_not_count_against_the_state_returned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The oracle refuses such a trial and goes back to the state it held. A fit that returns that state is the fit without
    the trial, and as certified."""
    from sv_pgs import full_data_fit

    fit = _mean_field_fit(tmp_path)
    plain = fit()
    assert plain.certificate.outer_criterion_met[0]
    search = full_data_fit.fit_hyperparameters
    refused = []

    def with_a_refused_trial(prior, starts, oracle, working_bytes, tolerance, courses):
        fits = search(prior, starts, oracle, working_bytes, tolerance, courses)
        engine = oracle._oracle  # the loop holds it inside its timer

        def unresolved(model, hyperparameters):
            engine.unresolved[model] += 1
            raise FloatingPointError("the test's solve ends unresolved")

        with monkeypatch.context() as patch:
            patch.setattr(engine, "_sweep", unresolved)
            trial = replace(fits[0].hyperparameters, coefficients=0.5 * fits[0].hyperparameters.coefficients)
            refused.append((engine([trial]), int(engine.unresolved[0])))
        return fits

    monkeypatch.setattr(full_data_fit, "fit_hyperparameters", with_a_refused_trial)
    spoiled = fit()
    # Its carried solve and its cold solve.
    ((points, count),) = refused
    assert points == [None] and count == 2
    assert spoiled.certificate.budget_unresolved[0] == 0 and spoiled.certificate.outer_criterion_met[0]
    np.testing.assert_array_equal(spoiled.certificate.state_digest, plain.certificate.state_digest)


def test_an_empirical_bayes_ended_by_its_allowance_returns_its_best_state_where_the_outer_loop_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refused trials can leave the outer loop no certified step, and it raises (``scale_mixture_ep.NoCertifiedProgress``:
    B + S indefinite at a state outside every basin, as on ``test_stage2_wiring``'s band-route fixture after 3,524
    sweeps): the fit still returns, at the model's best-ELBO state, uncertified, with the allowance and the loop's error
    among its refusals, where without the allowance the error would have cost the fit."""
    import dataclasses

    from sv_pgs import full_data_fit
    from sv_pgs.scale_mixture_ep import NoCertifiedProgress

    fit = _mean_field_fit(tmp_path)
    monkeypatch.setattr(full_data_fit, "EB_PASSES", 1)
    refused: list[list] = []

    def walking(prior, starts, oracle, working_bytes, tolerance, courses):
        # The start's solve, one trial further (refused: the allowance is spent), then the loop's error.
        assert all(point is not None for point in oracle(list(starts)))
        refused.append(list(oracle([dataclasses.replace(start, coefficients=np.asarray(start.coefficients) + 0.1) for start in starts])))
        raise NoCertifiedProgress("the Newton-B step makes no certified progress at the fixed point (the test's)")

    monkeypatch.setattr(full_data_fit, "fit_hyperparameters", walking)
    ended = fit()
    assert refused == [[None]]
    certificate = ended.certificate
    assert not certificate.outer_criterion_met[0] and certificate.budget_unresolved[0] >= 1
    assert any("spent its allowance of 1 sweeps" in refusal for refusal in certificate.refusals)
    assert any(
        "the outer loop raised after an empirical Bayes allowance ended it: the Newton-B step makes no certified progress at the fixed point "
        "(the test's)" in refusal for refusal in certificate.refusals
    )
    assert np.all(np.isfinite(ended.member_mean)) and np.isfinite(ended.noise_variance[0])


def test_a_fit_from_the_prior_whose_outer_loop_makes_no_certified_progress_returns_its_best_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With its allowance unspent, an outer loop can still end with no certified step (``NoCertifiedProgress``: B + S
    indefinite after a walk outside every basin). A fit from the prior then returns its best-ELBO state, uncertified,
    with the loop's error among its refusals, so the arm is scored and flagged; a continuation raises, for its caller
    to fit from the prior or keep the fit it continued (``stage2_wiring``)."""
    from sv_pgs import full_data_fit
    from sv_pgs.scale_mixture_ep import NoCertifiedProgress

    fit = _mean_field_fit(tmp_path)

    def walking(prior, starts, oracle, working_bytes, tolerance, courses):
        # The start's solve, then the loop's error.
        assert all(point is not None for point in oracle(list(starts)))
        raise NoCertifiedProgress("the Newton-B step makes no certified progress at the fixed point (the test's)")

    monkeypatch.setattr(full_data_fit, "fit_hyperparameters", walking)
    ended = fit()
    certificate = ended.certificate
    assert not certificate.outer_criterion_met[0]
    assert any(
        "the outer loop made no certified progress, and every model returns its best-ELBO state, uncertified: the Newton-B step makes no "
        "certified progress at the fixed point (the test's)" in refusal for refusal in certificate.refusals
    )
    assert not any("allowance" in refusal for refusal in certificate.refusals)
    assert np.all(np.isfinite(ended.member_mean)) and np.isfinite(ended.noise_variance[0]) and np.any(ended.member_mean[:, 0] != 0.0)
    with pytest.raises(FloatingPointError, match=r"\(the test's\)"):
        fit(starts=ended.hyperparameters, start_noise=np.asarray(ended.noise_variance, dtype=np.float64), start_mean=ended.member_mean)


def test_ridge_component_is_the_gaussian_members_posterior_mean(tmp_path: Path) -> None:
    # ``_ridge_mean`` against the dense posterior mean D Xp' (Xp D Xp' + sigma^2 I)^-1 yp, D = diag(v e^o), on the
    # covariate-projected training rows, with variants of large prior variance: the mean needs no factor of the dual solver's.
    store, covariate, targets, _genetic = _store(tmp_path / "store", 5)
    training = np.arange(_TRAINING)
    training_covariates = np.column_stack([np.ones(_TRAINING), covariate[training]])
    statistics = compute_genotype_statistics(
        DosageStoreTileSource(store, np.arange(store.n_variants)), training, training_covariates, targets[training, None],
        _budget(), _BLOCK_CAP, tmp_path / "ld",
    )
    member_count = statistics.active_rows.shape[0]
    store_covariates = np.column_stack([np.ones(_SAMPLES), covariate])
    mask = np.zeros((_SAMPLES, 1))
    mask[training, 0] = 1.0
    offsets = np.random.default_rng(3).normal(scale=0.5, size=member_count)
    offsets[::20] += 6.0
    start_noise = float(covariate_residual_variance(targets[:, None], mask, store_covariates)[0])
    nodes, floor, top = stage0_lattice(statistics, 0, start_noise, offsets, 0.5 / _DRAWS)
    prior = scale_mixture_prior(
        class_index=np.zeros(member_count, dtype=np.int64), log_variance_offset=offsets, annotation_design=np.zeros((member_count, 0)),
        annotation_groups=(), nodes=nodes, floor=floor, top=top,
    )
    source = StreamedDualSource(StoreGenotypeBlockSource.from_statistics(store, statistics, _budget(), _WORKSPACE_BYTES))
    gaussian = DualGaussian(
        source=source, training=mask, targets=targets[:, None], offsets=np.zeros((_SAMPLES, 1)), covariates=store_covariates,
        grams=block_grams(statistics, start_noise), probe_count=_DRAWS, seed=11,
    )
    moments = moment_starts(statistics, prior)
    mean = _ridge_mean(gaussian, statistics, prior, moments, _DRAWS)[:, 0]
    assert gaussian.resolved_count == 0 and gaussian._duals is None
    signed = store.read_codes(0, store.n_variants).astype(np.float64) - 127.0
    standardized = ((signed[statistics.active_rows] - statistics.means[:, None]) / statistics.scales[:, None]).T[training]
    projection = np.eye(_TRAINING) - training_covariates @ np.linalg.pinv(training_covariates)
    design, target = projection @ standardized, projection @ targets[training]
    prior_variance = float(moments[0].mean_variance) * np.exp(offsets)
    expected = prior_variance * (design.T @ np.linalg.solve((design * prior_variance) @ design.T + float(moments[0].noise) * np.eye(_TRAINING), target))
    # The solver's certificate is in the posterior precision's norm, to the draws' resolution.
    precision = design.T @ design / float(moments[0].noise) + np.diag(1.0 / prior_variance)
    difference = mean - expected
    assert float(difference @ precision @ difference) <= 1.0 / _DRAWS


def test_block_grams_share_stage0s_float32_arrays_across_models(tmp_path: Path) -> None:
    from dataclasses import replace

    from sv_pgs.full_data_fit import block_grams
    from sv_pgs.marginal_variances import window_working_bytes

    store, covariate, targets, _genetic = _store(tmp_path / "store", 8)
    training = np.arange(_TRAINING)
    statistics = compute_genotype_statistics(
        DosageStoreTileSource(store, np.arange(store.n_variants)),
        training,
        np.column_stack([np.ones(_TRAINING), covariate[training]]),
        targets[training, None],
        _budget(),
        _BLOCK_CAP,
        tmp_path / "ld",
    )
    shared = block_grams(statistics)
    model = replace(shared, scale=1.0 / 0.7)
    # The same arrays, not copies, and Stage 0's float32 storage.
    assert all(first is second for first, second in zip(shared.within, model.within))
    assert all(first is second for first, second in zip(shared.next_cross, model.next_cross))
    assert all(np.asarray(values).dtype == np.float32 for values in shared.within)
    ld = statistics.ld
    for block_index in range(ld.block_count):
        # The model's metric enters as its scale, 1 / sigma^2, multiplying the promoted float32 values.
        expected = np.asarray(ld.block(block_index).projected_gram, dtype=np.float64) * (1.0 / 0.7)
        assert np.array_equal(model.within_block(block_index), expected)
    assert window_working_bytes(model) > 0


def test_the_residual_variance_ignores_redundant_covariates_and_people_held_out() -> None:
    outcome = np.array([1.0, 3.0, 2.0, 6.0, np.nan])[:, None]
    covariates = np.ones((5, 2))
    covariates[-1] = np.nan
    actual = covariate_residual_variance(outcome, np.array([1.0, 1.0, 1.0, 1.0, 0.0])[:, None], covariates)
    np.testing.assert_allclose(actual, np.var(outcome[:4], ddof=1))


def test_stage2_by_mean_field_carries_tie_members(tmp_path: Path) -> None:
    # A store with exact training ties of both signs: each member keeps its own coordinate, and the fit and its
    # scores are the untied route's in every respect the test above checks.
    store, covariate, targets, genetic = _store(tmp_path / "store", 7, tied=True)
    training = np.arange(_TRAINING)
    held_out = np.arange(_TRAINING, _SAMPLES)
    statistics = compute_genotype_statistics(
        DosageStoreTileSource(store, np.arange(store.n_variants)), training, np.column_stack([np.ones(_TRAINING), covariate[training]]),
        targets[training, None], _budget(), _BLOCK_CAP, tmp_path / "ld",
    )
    member_count = statistics.active_rows.shape[0]
    group_count = int(np.asarray(statistics.tie_map.kept_indices).shape[0])
    assert group_count < member_count
    store_covariates = np.column_stack([np.ones(_SAMPLES), covariate])
    mask = np.zeros((_SAMPLES, 1))
    mask[training, 0] = 1.0
    offsets = np.zeros(member_count)
    classes = (np.arange(member_count) % 5 == 0).astype(np.int64)
    start_noise = float(covariate_residual_variance(targets[:, None], mask, store_covariates)[0])
    nodes, floor, top = stage0_lattice(statistics, 0, start_noise, offsets, 0.5 / _DRAWS)
    prior = scale_mixture_prior(
        class_index=classes, log_variance_offset=offsets, annotation_design=np.zeros((member_count, 0)), annotation_groups=(),
        nodes=nodes, floor=floor, top=top,
    )
    source = StreamedDualSource(StoreGenotypeBlockSource.from_statistics(store, statistics, _budget(), _WORKSPACE_BYTES))
    gaussian = DualGaussian(
        source=source, training=mask, targets=targets[:, None], offsets=np.zeros((_SAMPLES, 1)), covariates=store_covariates,
        grams=block_grams(statistics, start_noise), probe_count=_DRAWS, seed=11,
    )
    fit = fit_full_data(gaussian=gaussian, statistics=statistics, prior=prior, draw_count=_DRAWS, working_bytes=1 << 22, seed=13)
    certificate = fit.certificate
    # q's sites here are a linear response's (members with v omega up to 2.8, R's least eigenvalue -12.7): every
    # refresh is solved, none refused: all a refusal may name is an earlier stage's search that ended open.
    assert all("its empirical Bayes ended" in reason for reason in certificate.refusals)
    assert certificate.noise_gain[0] <= 0.5 / _DRAWS
    assert fit.member_mean.shape == (member_count, 1)
    scoring = scoring_models(fit, prior, statistics, [TraitType.QUANTITATIVE], _DRAWS, seed=12)
    scores = score_genetic(store, ScoringPlan.from_models(scoring), _budget())
    signed = store.read_codes(0, store.n_variants).astype(np.float64) - 127.0
    standardized = (signed[statistics.active_rows] - statistics.means[:, None]) / statistics.scales[:, None]
    expected = standardized.T[training] @ fit.member_mean[:, 0]
    np.testing.assert_allclose(scores.means[training, 0], expected, rtol=1e-8, atol=1e-8)
    assert np.corrcoef(scores.means[held_out, 0], genetic[held_out])[0, 1] > 0.5
    assert certificate.remaining_gain[0] <= 0.5 / _DRAWS


def _two_trait_oracle(tmp_path: Path, twin: float | None = None):
    """Two traits on the same training rows (a group's models, ``stage2_wiring.model_groups``), Stage 0 over both: a
    function building the mean-field oracle of any of them in order, the moment starts of each, Stage 0's statistics and
    the prior. With ``twin``, one more covariate: the first moved by ``twin`` times noise."""
    from sv_pgs.full_data_fit import _FullDataMeanField
    from sv_pgs.scale_mixture_ep import initial_hyperparameters

    store, covariate, targets, genetic = _store(tmp_path / "store", 7)
    generator = np.random.default_rng(3)
    traits = np.column_stack([targets, 0.6 * genetic - 0.2 * covariate + 0.8 * generator.standard_normal(_SAMPLES)])
    training = np.arange(_TRAINING)
    twins = [] if twin is None else [covariate + twin * generator.standard_normal(_SAMPLES)]
    store_covariates = np.column_stack([np.ones(_SAMPLES), covariate, *twins])
    statistics = compute_genotype_statistics(
        DosageStoreTileSource(store, np.arange(store.n_variants)), training, store_covariates[training],
        traits[training], _budget(), _BLOCK_CAP, tmp_path / "ld",
    )
    member_count = statistics.active_rows.shape[0]
    mask = np.zeros((_SAMPLES, 2))
    mask[training] = 1.0
    offsets = np.zeros(member_count)
    noise = covariate_residual_variance(traits, mask, store_covariates)
    nodes, floor, top = stage0_lattice(statistics, 0, float(noise[0]), offsets, 0.5 / _DRAWS)
    prior = scale_mixture_prior(
        class_index=np.zeros(member_count, dtype=np.int64), log_variance_offset=offsets, annotation_design=np.zeros((member_count, 0)),
        annotation_groups=(), nodes=nodes, floor=floor, top=top,
    )
    source = StreamedDualSource(StoreGenotypeBlockSource.from_statistics(store, statistics, _budget(), _WORKSPACE_BYTES))
    starts = [initial_hyperparameters(prior, moment.mean_variance) for moment in moment_starts(statistics, prior)]

    def oracle(columns: list[int]) -> _FullDataMeanField:
        gaussian = DualGaussian(
            source=source, training=mask[:, columns], targets=traits[:, columns], offsets=np.zeros((_SAMPLES, len(columns))),
            covariates=store_covariates, grams=block_grams(statistics), probe_count=_DRAWS, seed=11,
        )
        return _FullDataMeanField(gaussian, statistics, prior, _DRAWS, 1 << 22, 13, noise[columns])

    return oracle, starts, statistics, prior


def test_a_refused_trial_of_one_model_leaves_the_other_its_fixed_point(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two traits in one oracle, the first's solves refused: it goes back to the state it held, with no fixed point at the
    trial, and the second reaches the one it reaches alone."""
    oracle_of, starts, _statistics, _prior = _two_trait_oracle(tmp_path)
    joint, alone = oracle_of([0, 1]), oracle_of([1])
    assert None not in (*joint(starts), *alone(starts[1:]))
    held, sweep = joint.mean[:, 0].copy(), joint._sweep

    def first_refused(model, hyperparameters):
        if model == 0:
            raise FloatingPointError("the test's solve is refused")
        return sweep(model, hyperparameters)

    monkeypatch.setattr(joint, "_sweep", first_refused)
    trials = [replace(start, coefficients=0.5 * start.coefficients) for start in starts]
    refused, reached = joint(trials)
    (expected,) = alone(trials[1:])
    assert refused is None and sum("the test's solve is refused" in reason for reason in joint.refusals) == 2
    np.testing.assert_array_equal(joint.mean[:, 0], held)
    assert reached is not None and expected is not None
    np.testing.assert_allclose(reached.mean, expected.mean, rtol=1e-9, atol=1e-12)


def test_the_cavity_response_matches_finite_differences_of_the_fixed_point(tmp_path: Path) -> None:
    """The response (dh, domega) the fixed point hands the outer loop, against central differences of the fixed point
    solved again at moved hyperparameters by dense sweeps, its noise at the ELBO's stationary value between them."""
    from sv_pgs.mean_field import sweep
    from sv_pgs.scale_mixture_ep import MixtureHyperparameters, class_log_density, log_scale, tilted_moments

    oracle_of, starts, statistics, prior = _two_trait_oracle(tmp_path)
    oracle, start = oracle_of([0]), starts[0]
    oracle.draw_count = 2**40
    (point,) = oracle([start])
    assert point is not None, oracle.refusals
    training = np.asarray(oracle.gaussian.training)[:, 0] > 0.0
    covariates = np.asarray(oracle.gaussian.covariates)[training]
    project = lambda values: values - covariates @ np.linalg.lstsq(covariates, values, rcond=None)[0]
    codes = DosageStore.open(tmp_path / "store").read_codes(0, 320).astype(np.float64)[statistics.active_rows][:, training].T - 127.0
    design = np.asfortranarray(project((codes - statistics.means) / statistics.scales))
    target = project(np.asarray(oracle.gaussian.targets)[training, 0])
    count, squares = prior.variant_count, np.sum(design**2, axis=0)
    direction = 0.05 * np.random.default_rng(3).standard_normal(prior.coefficient_size)

    def moved(step: float) -> MixtureHyperparameters:
        return MixtureHyperparameters(coefficients=start.coefficients + step * direction, log_smoothing=start.log_smoothing)

    def tilted(step: float) -> np.ndarray:
        moments = tilted_moments(prior, moved(step), point.cavity, 1 << 24)
        return np.concatenate([moments.mean, moments.variance])

    def cavity(step: float) -> np.ndarray:
        coefficients = moved(step).coefficients
        log_node_variance = log_scale(prior, coefficients)[:, None] + prior.log_variance_grid[None, :]
        state, noise = [oracle.mean[:, 0].copy()] + [np.zeros(count) for _name in range(4)], float(oracle.noise[0])
        mean, variance, shift, third, fourth = state
        residual = target - design @ mean
        for _pass in range(5000):
            before = mean.copy()
            _divergence, weighted_variance, residual_square, _sizes = sweep(
                design, squares, np.arange(count), prior.class_index, np.ascontiguousarray(class_log_density(prior, coefficients)), np.exp(log_node_variance),
                log_node_variance, noise, mean, residual, variance, shift, third, fourth, np.arange(count),
            )
            previous, noise = noise, (residual_square + weighted_variance) / (target.shape[0] - covariates.shape[1])
            if np.max(np.abs(mean - before)) <= 1e-14 and abs(noise - previous) <= 1e-14:
                return np.concatenate([shift, squares / noise])
        raise AssertionError("the moved fixed point did not settle")

    def difference(function, step: float = 1e-2) -> np.ndarray:
        coarse, fine = ((function(size) - function(-size)) / (2.0 * size) for size in (step, 0.5 * step))
        return fine + (fine - coarse) / 3.0

    np.testing.assert_allclose(np.concatenate([point.cavity.shift, point.cavity.precision]), cavity(0.0), rtol=1e-4, atol=1e-3)
    by_step, numeric = difference(tilted), difference(cavity)
    shift_step, precision_step = point.posterior.cavity_response(by_step[:count, None], by_step[count:, None], 1e-8)
    np.testing.assert_allclose(shift_step[:, 0], numeric[:count], atol=2e-3 * float(np.max(np.abs(numeric[:count]))))
    np.testing.assert_allclose(precision_step[:, 0], numeric[count:], rtol=2e-3)


def test_a_joint_call_keeps_a_model_at_its_held_fixed_point(tmp_path: Path) -> None:
    """A model still at the fixed point the oracle returned for it, asked at the same hyperparameters, keeps that point
    while the call solves the others (a joint fit's outer loop asks every model at each call, one whose fit has ended
    included; fitted alone it is not solved again); a call where every model is so solves them all."""
    from sv_pgs.scale_mixture_ep import MixtureHyperparameters

    oracle_of, starts, _statistics, _prior = _two_trait_oracle(tmp_path)
    oracle = oracle_of([0, 1])
    first = oracle(list(starts))
    assert all(point is not None for point in first)
    held_mean = oracle.mean[:, 0].copy()
    moved = MixtureHyperparameters(coefficients=starts[1].coefficients * 0.9, log_smoothing=starts[1].log_smoothing.copy())
    passes = oracle.passes
    second = oracle([starts[0], moved])
    assert second[0] is first[0] and second[1] is not first[1] and second[1] is not None
    np.testing.assert_array_equal(oracle.mean[:, 0], held_mean)
    # Only model 1's solves read the store: its carried and cold solves.
    alone = oracle_of([1])
    alone(list(starts[1:]))
    alone_passes = alone.passes
    alone([moved])
    assert oracle.passes - passes == alone.passes - alone_passes
    # Every model at its held point: the call solves them all.
    third = oracle([starts[0], moved])
    assert third[0] is not first[0] and third[1] is not second[1]


@pytest.mark.parametrize("columns", [[0], [0, 1]])
@pytest.mark.parametrize("by_response", [False, True])
def test_a_trial_whose_dual_solve_does_not_fit_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by_response: bool, columns: list[int]) -> None:
    """A trial whose dual solve has no room (a MemoryError from the device's broker, as aou-m3f-y1's 25,018-column
    block) is refused where its response first asks for the factor, like one with no factor, whether the sites that must be
    eliminated have no room or the solve that makes the factor (``by_response``) has none: the outer loop counts it as
    a trial without a fixed point, and every model goes on and ends as certified as in a fit where the factor fits. The
    model fitted beside it, in the same factor, has no trial refused. The oracle's first points, with nothing to fall back
    to, raise."""
    from sv_pgs.scale_mixture_ep import fit_hyperparameters

    oracle_of, starts, _statistics, prior = _two_trait_oracle(tmp_path)
    message = "a device allocation needs 5.007 GB of device0 memory that the budget does not hold | leases"

    def fitted(refused: int):
        """The fits where the ``refused``-th factor (0: none) has no room, nor any later one with that model at that place."""
        oracle = oracle_of(columns)
        iterate, posterior_solve, factored, full = oracle._iterate, oracle.gaussian.posterior_solve, [], []

        def full_at(model):
            return any(at == model and np.array_equal(factored[-1][:, model], place) for at, place in full)

        def iterated(precision, noise, only=None):
            factored.append(precision.copy())
            if len(factored) == refused:
                model = [model for model in range(len(columns)) if refused == 1 or not np.array_equal(precision[:, model], factored[0][:, model])][-1]
                full.append((model, precision[:, model].copy()))
            if not by_response and any(full_at(model) for model in (range(len(columns)) if only is None else [only])):
                raise MemoryError(message)
            return iterate(precision, noise, only)

        def solved(right, model, *rest):
            if by_response and full_at(model):
                raise MemoryError(message)
            return posterior_solve(right, model, *rest)

        monkeypatch.setattr(oracle, "_iterate", iterated)
        monkeypatch.setattr(oracle.gaussian, "posterior_solve", solved)
        return fit_hyperparameters(prior, [starts[column] for column in columns], oracle, 1 << 22, 0.5 / _DRAWS), oracle.refusals

    whole, none = fitted(0)
    fits, refusals = fitted(2)
    assert not none and {refusal.split(":")[0] for refusal in refusals} == {"the dual solver has no room at q's sites"}
    assert sum(fit.unresolved for fit in whole) == 0
    # The last model's place is the one without room.
    assert [fit.unresolved for fit in fits] == [0] * (len(columns) - 1) + [len(refusals)]
    assert [fit.certified for fit in fits] == [fit.certified for fit in whole]
    with pytest.raises(MemoryError):
        fitted(1)


def test_a_sweep_s_columns_are_projected_in_the_two_arrays_its_pieces_count(tmp_path: Path) -> None:
    """A piece of a host sweep is as wide as two dense (n x width) arrays allow (``_pieces``): the decoded columns and their
    projection, which is the dense one. A third array of that size beside them is memory nobody counted. The projection's own
    cache-sized block, whatever the people, is large beside this test's few: it is measured by itself."""
    import tracemalloc

    oracle_of, *_rest = _two_trait_oracle(tmp_path)
    oracle = oracle_of([0])
    pieces = oracle._member_pieces()
    tile, _members, local = next(pieces)
    root = oracle.root[:, :1]
    columns = np.asfortranarray(root * tile.columns(local))

    def peak(work) -> int:
        work()  # loads the kernels
        tracemalloc.start()
        try:
            work()
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    projected = oracle._projected(tile, local, 0)
    block = peak(lambda: oracle.models.complement(columns, np.zeros(local.shape[0], dtype=np.int64))) - projected.nbytes
    assert 2.0 * projected.nbytes <= peak(lambda: oracle._projected(tile, local, 0)) < 2.5 * projected.nbytes + block
    basis = np.linalg.qr(root * oracle.gaussian.covariates)[0]
    np.testing.assert_allclose(projected, columns - basis @ (basis.T @ columns), rtol=0.0, atol=1e-12 * np.max(np.abs(columns)))


@pytest.mark.parametrize("route", ["samples", "band"])
def test_a_state_without_a_factor_is_not_the_best_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str) -> None:
    """A trial of a higher ELBO is the best state only while its response can be solved: where the dual solver has no
    factor there, or the band's curvature no solution, the best state is the one before it, which ``restore_best`` returns."""
    from sv_pgs.scale_mixture_ep import MixtureHyperparameters, NoResponse

    oracle_of, starts, statistics, _prior = _two_trait_oracle(tmp_path)
    oracle = oracle_of([0])
    if route == "band":
        from sv_pgs.gram_space import GramBand

        oracle.solver_band = GramBand(statistics, 1 << 22)
    answer, solver = ("curvature", "_inverse_form") if route == "band" else ("cavity_response", "_iterate")
    moves = np.random.default_rng(1).standard_normal((oracle.mean.shape[0], 1))
    (point,) = oracle(starts[:1])
    getattr(point.posterior, answer)(moves, moves, 1e-3)
    first = oracle.best[0]
    first[0].elbo = -np.inf
    (point,) = oracle([MixtureHyperparameters(coefficients=starts[0].coefficients * 0.9, log_smoothing=starts[0].log_smoothing.copy())])
    assert oracle.best[0][0] is oracle._at[0] is not first[0]

    def singular(*_arguments, **_named):
        raise np.linalg.LinAlgError("singular (the test's)")

    monkeypatch.setattr(oracle, solver, singular)
    with pytest.raises(NoResponse):
        getattr(point.posterior, answer)(moves, moves, 1e-3)
    assert oracle.best[0] is first and first[1] is starts[0]


def test_a_restored_model_waits_while_another_model_solves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A trial of the first model lost its evidence test; after its accepted point is restored it waits while the
    second model moves. Only the second model takes carried and cold solves, just as if it had been fitted alone.
    A raw snapshot with the same values is not the returned point: identity is required as well as hyperparameters,
    so the reuse cannot silently choose another basin or certify an arbitrary restored candidate."""
    from sv_pgs.scale_mixture_ep import MixtureHyperparameters

    oracle_of, starts, _statistics, _prior = _two_trait_oracle(tmp_path)
    oracle = oracle_of([0, 1])
    first = oracle(list(starts))
    assert all(point is not None for point in first)
    moved = [MixtureHyperparameters(coefficients=start.coefficients * 0.9, log_smoothing=start.log_smoothing.copy()) for start in starts]
    assert all(point is not None for point in oracle([moved[0], starts[1]]))
    first[0].restore()
    steps = oracle._solve_steps
    solved: list[int] = []

    def counted(model, hyperparameters, pass_budget):
        solved.append(model)
        return steps(model, hyperparameters, pass_budget)

    monkeypatch.setattr(oracle, "_solve_steps", counted)
    second = oracle([starts[0], moved[1]])
    assert second[0] is first[0] and second[1] is not None
    assert solved == [1, 1]
    np.testing.assert_array_equal(oracle.mean[:, 0], first[0].mean)
    raw = oracle._state(0)
    oracle._restore_state(raw, 0)
    solved.clear()
    assert all(point is not None for point in oracle([starts[0], moved[1]]))
    assert solved == [0, 0]
    # The reuse key includes the smoothing weights as well as the coefficients, even though the mean-field
    # sweeps themselves read the coefficients: a different outer request must take the ordinary solve path.
    reweighted = MixtureHyperparameters(
        coefficients=starts[0].coefficients.copy(),
        log_smoothing=np.where(np.isfinite(starts[0].log_smoothing), starts[0].log_smoothing + 1.0, 0.0),
    )
    solved.clear()
    assert all(point is not None for point in oracle([reweighted, moved[1]]))
    # Its carried solve, and its cold solve where the cold start's measured need is within the budget
    # (``_FullDataMeanField._solved``); model 1 is not solved.
    assert solved[0] == 0 and set(solved) == {0}


def test_a_cold_solve_known_to_need_more_than_its_budget_is_not_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cold solve gets the carried solve's count of passes, so where the cold start is known to need more it could
    only be abandoned at that count (``_FullDataMeanField._solved``): it is not run, and the call returns what an oracle
    running every cold solve returns, bit for bit, where that cold solve does not win. The need is the first call's
    passes (that solve starts at the cold start), measured again by every cold solve that runs (one more than it used
    where it was abandoned), and the model's 1st, 2nd, 4th, ... budgeted cold solves run whatever their need."""
    from sv_pgs.full_data_fit import _PassBudget
    from sv_pgs.scale_mixture_ep import MixtureHyperparameters

    oracle_of, starts, _statistics, _prior = _two_trait_oracle(tmp_path)
    skipping, running = oracle_of([0]), oracle_of([0])
    # Per oracle, each solve's (budget, passes, outcome, ELBO).
    solves: dict[int, list[tuple[int | None, int, str, float]]] = {id(skipping): [], id(running): []}
    for oracle in (skipping, running):
        def counted(model, hyperparameters, pass_budget, oracle=oracle, steps=oracle._solve_steps):
            before = oracle.passes
            try:
                yield from steps(model, hyperparameters, pass_budget)
            except _PassBudget:
                solves[id(oracle)].append((pass_budget, oracle.passes - before, "abandoned", float(oracle.elbo[model])))
                raise
            solves[id(oracle)].append((pass_budget, oracle.passes - before, "solved", float(oracle.elbo[model])))

        monkeypatch.setattr(oracle, "_solve_steps", counted)
        assert oracle([starts[0]])[0] is not None
    assert skipping._cold_need[0] == solves[id(skipping)][0][1] > 0
    unreachable = np.iinfo(np.int64).max

    def call(factor: float) -> tuple[list, list]:
        """Both oracles at the coefficients times ``factor``, ``skipping`` told its cold start needs more than any budget
        and ``running`` that it needs none; each one's solves in the call."""
        hyperparameters = MixtureHyperparameters(coefficients=starts[0].coefficients * factor, log_smoothing=starts[0].log_smoothing.copy())
        skipping._cold_need[0], running._cold_need[0] = unreachable, 0
        counts = {key: len(values) for key, values in solves.items()}
        assert skipping([hyperparameters])[0] is not None and running([hyperparameters])[0] is not None
        return solves[id(skipping)][counts[id(skipping)]:], solves[id(running)][counts[id(running)]:]

    # The 1st and 2nd budgeted calls run the cold solve whatever its need, and measure it again.
    for factor in (0.9, 0.8):
        skipped, ran = call(factor)
        assert skipped == ran and len(skipped) == 2
        (budget, carried, _outcome, _elbo), (cold_budget, used, outcome, _cold_elbo) = skipped
        assert budget is None and cold_budget == carried
        assert skipping._cold_need[0] == (used + 1 if outcome == "abandoned" else used)
        np.testing.assert_array_equal(skipping.mean, running.mean)
    # The 3rd does not: only the carried solve runs, the need stands, and the fixed point is the running oracle's,
    # whose cold solve did not win.
    skipped, ran = call(0.7)
    assert len(skipped) == 1 and skipped[0] == ran[0] and len(ran) == 2
    assert ran[1][2] == "abandoned" or ran[1][3] <= ran[0][3]
    assert skipping._cold_need[0] == unreachable
    np.testing.assert_array_equal(skipping.mean, running.mean)
    np.testing.assert_array_equal(skipping.variance, running.variance)
    np.testing.assert_array_equal(skipping.residual[0], running.residual[0])
    assert skipping.elbo[0] == running.elbo[0] and skipping.noise[0] == running.noise[0]


def test_the_mode_mixture_searches_its_whole_budget_of_orders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The two-trait mixture tries order seeds 1..K once each in sequence, even after an order moves nothing, and
    each model's weights remain a probability vector over its own modes. Its orders' sweeps are its only reads of the
    store: comparing quantitative modes reads none."""
    from sv_pgs import full_data_fit
    from sv_pgs.full_data_fit import _FullDataMeanField, _mode_mixture

    oracle_of, starts, statistics, prior = _two_trait_oracle(tmp_path)
    searched: list[tuple[list[int], list[int]]] = []

    class Orders(full_data_fit._OrderSearch):
        def __init__(self, main, models, orders, seed):
            searched.append((list(models), list(orders)))
            super().__init__(main, models, orders, seed)

    main = oracle_of([0, 1])
    assert all(point is not None for point in main(list(starts)))
    monkeypatch.setattr(full_data_fit, "_OrderSearch", Orders)
    monkeypatch.setattr(_FullDataMeanField, "_solved", lambda *arguments: pytest.fail("an order was solved on its own"))
    monkeypatch.setattr(_FullDataMeanField, "_image", lambda self, *arguments: pytest.fail("the mixture read the store to compare modes"))
    mixture = _mode_mixture(main, main.gaussian, statistics, prior, _DRAWS, 1 << 22, 13, tuple(starts))
    assert searched == [([0, 1], list(range(1, _DRAWS + 1)))]
    for model in range(2):
        count = int(mixture.counts[model])
        np.testing.assert_allclose(mixture.weights[:count, model].sum(), 1.0, rtol=1e-12)
        assert np.all(mixture.weights[count:, model] == 0.0)
        assert np.all(np.isfinite(mixture.mean[:, model]))


def test_orders_side_by_side_end_where_each_ends_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every order of two traits' searches ends at the fixed point that it reaches with its own reads of the genotypes, after as many
    sweeps, also where the memory holds one order at a time; the reads are the slowest order's, not the sum. A Gram that is off by
    a thousandth shows."""
    from sv_pgs import full_data_fit
    from sv_pgs.full_data_fit import _FullDataMeanField, _OrderSearch

    oracle_of, starts, statistics, prior = _two_trait_oracle(tmp_path)
    main = oracle_of([0, 1])
    assert all(point is not None for point in main(list(starts)))
    orders = [1, 2, 3]
    search = _OrderSearch(main, [0, 1], orders, 13)
    assert search.solved(starts) == list(range(6)) and search.passes == int(search.model_passes.max())
    alone = [_FullDataMeanField(main.gaussian, statistics, prior, _DRAWS, 1 << 22, 13, main.noise.copy(), order_seed=order) for order in orders]
    for place, oracle in enumerate(alone):
        assert oracle._solved(list(starts), [0, 1]) == [0, 1]
        for model in (0, 1):
            found, expected = search.component(2 * place + model), full_data_fit._component(oracle, model)
            for name in ("mean", "residual", "shift", "omega", "elbo", "noise"):
                values = np.asarray(getattr(expected, name))
                np.testing.assert_allclose(getattr(found, name), values, rtol=0.0, atol=1e-5 * np.max(np.abs(values)), err_msg=name)
            assert int(search.model_passes[2 * place + model]) == int(oracle.model_passes[model])
    # An order's own path: other orders pass through other states.
    first = [_OrderSearch(main, [0, 1], [order], 13) for order in orders[:2]]
    for one in first:
        one._sweeps(dict(enumerate(starts)))
    assert np.max(np.abs(first[0].mean - first[1].mean)) > 1e-3 * np.max(np.abs(first[0].mean))
    whole = full_data_fit._mode_mixture(main, main.gaussian, statistics, prior, 3, 1 << 22, 13, tuple(starts))
    # As many bytes for an order as the ledger has at all: one order at a time.
    batches: list[int] = []
    solved = _OrderSearch.solved
    monkeypatch.setattr(_OrderSearch, "solved", lambda self, hyperparameters: batches.append(self.model_count // 2) or solved(self, hyperparameters))
    monkeypatch.setattr(_OrderSearch, "order_bytes", staticmethod(lambda main, models: current_broker().reclaimable(HOST) // 2 + 1))
    with memory_scope(_budget()):
        single = full_data_fit._mode_mixture(main, main.gaussian, statistics, prior, 3, 1 << 22, 13, tuple(starts))
    assert batches == [1, 1, 1]
    # The same states to rounding: a product with more columns adds its terms in another order.
    np.testing.assert_allclose(single.mean, whole.mean, rtol=0.0, atol=1e-10 * np.max(np.abs(whole.mean)))
    np.testing.assert_allclose(single.weights, whole.weights, rtol=0.0, atol=1e-10)
    # The same comparison finds a wrong Gram: its fixed point is the same, the way there is not.
    main.grams = replace(main.grams, within=tuple(0.999 * np.asarray(gram) for gram in main.grams.within))
    wrong = _OrderSearch(main, [0, 1], [1], 13)
    wrong._sweeps(dict(enumerate(starts)))
    assert np.max(np.abs(wrong.mean - first[0].mean)) > 1e-5 * np.max(np.abs(first[0].mean))


@pytest.mark.parametrize(("orders", "settled"), [
    ([(2.0, 0.0)], [True, True]),
    ([(4.0, 0.0)], [False, True]),
    ([(0.0, 0.0), (8.0, 0.0), None], [False, True]),
    ([(0.0, 0.0), None, (8.0, 0.0)], [False, True]),
    ([(8.0, 0.0), (8.0, 0.0), None], [True, True]),
    ([(8.0, 0.0), None, (8.0, 0.0)], [True, True]),
    ([None, None, None], [False, False]),
])
@pytest.mark.parametrize("charged", [False, True])
def test_the_mode_mixture_settles_from_each_model_s_last_admitted_order(orders, settled, charged):
    """A repeat does not hide a later mode, and a refused last order keeps each model's last admitted move. No
    admitted order leaves the search unresolved; an unresolved solve still prevents a settled continuation."""
    from sv_pgs.full_data_fit import _mode_mixture

    calls = []

    class Oracle:
        model_count = 2
        _siblings = {}
        _orders_share_reads = False

        def __init__(self, *arguments, order_seed=None, **keywords):
            self.order_seed = order_seed
            self.mean = np.zeros((1, self.model_count))
            self.residual = list(-self.mean.T)
            self.shift = self.mean.copy()
            self.member_squares = np.ones_like(self.mean)
            self.noise = np.ones(self.model_count)
            self.elbo = np.zeros(self.model_count)
            self.mean_move = np.zeros(self.model_count)
            self.noise_gain = np.zeros(self.model_count)
            self.unresolved = np.zeros(self.model_count, dtype=np.int64)
            self.sites = [None] * self.model_count
            self.site_precision, self.site_shift = self.member_squares, self.shift
            self._panel_grams = {}

        def _solved(self, hyperparameters, solving):
            calls.append((self.order_seed, list(solving)))
            means = orders[self.order_seed - 1]
            if means is None:
                self.unresolved[solving] = int(charged)
                return {}
            self.mean[0] = means
            self.shift = self.mean.copy()
            self.residual = list(-self.mean.T)
            return dict.fromkeys(solving)

        def _move_square(self, move, residual_move, model):
            np.testing.assert_array_equal(residual_move, -move)
            return float(move @ move)

    mixture = _mode_mixture(Oracle(), None, None, None, len(orders), 1 << 22, 13, (None, None))
    assert calls == [(order, [0, 1]) for order in range(1, len(orders) + 1)]
    expected = np.asarray(settled)
    np.testing.assert_array_equal(mixture.settled, expected & (not charged or None not in orders))
    np.testing.assert_array_equal(mixture.unresolved, (~expected).astype(np.int64) + charged * orders.count(None))
    assert len(mixture.refusals) == int((~expected).sum())
    assert all("without settling" in refusal and "unresolved" in refusal for refusal in mixture.refusals)
    np.testing.assert_allclose(mixture.weights.sum(axis=0), 1.0, rtol=1e-12)


@pytest.mark.parametrize(("components", "searches"), [
    ([(0.0, 0.0, 0.0), (2.0, 2.0, 0.0)], False),
    ([(0.0, 0.0, 0.0), (2.0, 4.0, -1.0)], False),
    ([(0.0, 0.0, 0.0), (2.0, 4.0, 1.0)], False),
    ([(0.0, 0.0, 0.0), (2.0, 0.0, 1.0)], False),
    ([(0.0, 0.0, 0.0), (2.0, 2.0, 1.0), (4.0, 2.0, 2.0)], False),
    ([(0.0, 0.0, 0.0), (2.0, 8.0, 1.0), (4.0, 8.0, 1.0)], False),
    ([(2.0, 2.0, 0.0), (0.5, 0.0, 0.0)], False),
    ([(2.0, 2.0, 0.0)], True),
    ([(1.0, 0.0, 0.0)], True),
    ([(0.0, 0.0, 0.0), (2.0, None, -1.0)], True),
])
def test_a_continuation_keeps_its_search_where_its_main_fixed_point_comes_back(components, searches):
    """A settled search stands, with neither the ridge start nor an order, wherever the other components' solves end:
    where they started, at a new mode of any weight, in the main or another held mode, or two at one new mode, each
    distinct mode held once at its highest evidence. It searches all K orders where the main fixed point does not come
    back (the earlier one is another mode, or reaches this fit's from more than the resolution away; another component
    that comes back to it will do) or a solve is refused. The other model has only its main component and keeps its
    search throughout."""
    from sv_pgs.full_data_fit import MixtureStart, _mode_mixture

    calls = []
    states = {entry: (mean, elbo) for entry, mean, elbo in components}
    draws = 2

    class Oracle:
        model_count = 2
        _siblings = {}
        _orders_share_reads = False

        def __init__(self, *arguments, order_seed=None, start_mean=None, **keywords):
            self.order_seed = order_seed
            self.mean = np.zeros((1, self.model_count)) if start_mean is None else start_mean.copy()
            self.residual = self._cold_residual = list(-self.mean.T)
            self.shift = self.mean.copy()
            self.member_squares = np.ones_like(self.mean)
            self.noise = np.ones(self.model_count)
            self.elbo = np.zeros(self.model_count)
            self.mean_move = np.zeros(self.model_count)
            self.noise_gain = np.zeros(self.model_count)
            self.unresolved = np.zeros(self.model_count, dtype=np.int64)
            self.sites = [None] * self.model_count
            self.site_precision, self.site_shift = self.member_squares, self.shift
            self._panel_grams = {}

        def _solved(self, hyperparameters, solving):
            calls.append((self.order_seed, list(solving)))
            if self.order_seed is None:
                mean, elbo = states[float(self.mean[0, 0])]
                if mean is None:
                    self.unresolved[solving] += 1
                    return {}
                self.mean[0, 0], self.elbo[0] = mean, elbo
            self.shift = self.mean.copy()
            self.residual = list(-self.mean.T)
            return dict.fromkeys(solving)

        def _fitted_square(self, move, model):
            return float(move @ move)

        def _move_square(self, move, residual_move, model):
            np.testing.assert_array_equal(residual_move, -move)
            return float(move @ move)

    start = MixtureStart(
        means=tuple(np.array([[entry, 0.0]]) for entry, _mean, _elbo in components),
        noises=tuple(np.ones(2) for _component in components), counts=np.array([len(components), 1]), settled=np.ones(2, dtype=bool),
    )
    mixture = _mode_mixture(Oracle(), None, None, None, draws, 1 << 22, 13, (None, None), start=start)
    solves = len(components) - int(components[0][0] == 0.0)
    assert calls == [(None, [0])] * solves + ([(order, [0]) for order in range(1, draws + 1)] if searches else [])
    # Only distinct re-solved modes, each at its highest evidence once; orders repeat the main mode.
    expected = {0.0: 0.0}
    for _entry, mean, elbo in components:
        if mean is not None:
            expected[mean] = max(expected.get(mean, -np.inf), elbo)
    means = np.array(list(expected))
    weights = np.exp(np.array(list(expected.values())) - max(expected.values()))
    weights /= weights.sum()
    assert mixture.counts.tolist() == [len(expected), 1]
    np.testing.assert_array_equal([mean[0, 0] for mean in mixture.component_means], means)
    np.testing.assert_allclose(mixture.weights[:, 0], weights, rtol=1e-12)
    np.testing.assert_allclose(mixture.mean[0, 0], means @ weights, rtol=1e-12)
    np.testing.assert_allclose(mixture.weights.sum(axis=0), 1.0, rtol=1e-12)
    refused = any(mean is None for _entry, mean, _elbo in components)
    np.testing.assert_array_equal(mixture.settled, [not refused, True])
    np.testing.assert_array_equal(mixture.unresolved, [int(refused), 0])
    assert not mixture.refusals


def test_a_group_s_mode_mixture_is_each_model_s_own(tmp_path: Path) -> None:
    """The mode mixture of a group's oracle gives each model the mixture it gets alone: its own components, weights,
    repeat and settling tests after all K orders."""
    from sv_pgs.full_data_fit import _mode_mixture

    oracle_of, starts, statistics, prior = _two_trait_oracle(tmp_path)

    def mixture(columns: list[int]):
        oracle = oracle_of(columns)
        assert all(point is not None for point in oracle([starts[column] for column in columns]))
        return _mode_mixture(oracle, oracle.gaussian, statistics, prior, _DRAWS, 1 << 22, 13, tuple(starts[column] for column in columns))

    together = mixture([0, 1])
    for column in range(2):
        alone = mixture([column])
        count = int(alone.counts[0])
        assert together.counts[column] == count
        np.testing.assert_allclose(together.weights[:count, column], alone.weights[:, 0], rtol=1e-10, atol=1e-12)
        assert np.all(together.weights[count:, column] == 0.0)
        np.testing.assert_allclose(together.mean[:, column], alone.mean[:, 0], rtol=1e-10, atol=1e-12)
        assert together.unresolved[column] == alone.unresolved[0]


def test_the_mode_mixture_reads_no_dual_solver_factor_of_its_orders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The mode mixture's ridge start and orders are solved and never factored by the dual solver
    (``_FullDataMeanField._solved``), since nothing of the mixture reads a factor: factoring the dual solver at an order's
    sites, as an oracle's call does, leaves every part of the mixture as it is, bit for bit."""
    from sv_pgs.full_data_fit import _FullDataMeanField, _mode_mixture

    oracle_of, starts, statistics, prior = _two_trait_oracle(tmp_path)
    iterate, solved = _FullDataMeanField._iterate, _FullDataMeanField._solved
    factored: list[object] = []
    mains: list[object] = []

    def counted(self, *arguments):
        factored.append(self)
        return iterate(self, *arguments)

    def mixture():
        main = oracle_of([0, 1])
        mains.append(main)
        assert all(point is not None for point in main(list(starts)))
        factored.clear()
        return main, _mode_mixture(main, main.gaussian, statistics, prior, _DRAWS, 1 << 22, 13, tuple(starts))

    monkeypatch.setattr(_FullDataMeanField, "_iterate", counted)
    _main, plain = mixture()
    assert not factored

    def factoring(self, hyperparameters, solving):
        # An order every model joins, factored as an oracle's call factors it.
        entry = solved(self, hyperparameters, solving)
        if entry is not None and self is not mains[-1] and len(solving) == self.model_count:
            iterate(self, self.site_precision, self.noise)
        return entry

    monkeypatch.setattr(_FullDataMeanField, "_solved", factoring)
    _main, again = mixture()
    for name in ("mean", "weights", "counts", "mean_move", "noise_gain", "unresolved"):
        np.testing.assert_array_equal(getattr(again, name), getattr(plain, name))
    for (shift, omega), (plain_shift, plain_omega) in zip(again.components, plain.components, strict=True):
        np.testing.assert_array_equal(shift, plain_shift)
        np.testing.assert_array_equal(omega, plain_omega)


def test_a_continuation_s_mode_mixture_starts_from_the_earlier_fit_s_components(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A continuation's mode mixture (``MixtureStart``) solves the earlier fit's components again from their means and
    noise (the earlier main fixed point only where this fit's main one is not it): a model whose earlier search settled
    and whose main fixed point comes back keeps that settled search, with neither the ridge start nor an order solved
    for it, on the modes its components reach, two that reach one mode merged (so no more modes than the earlier
    search held); here its mixture is the earlier one to the draws' resolution. A model whose earlier search did not
    settle solves none of them and searches as without a start, alone."""
    from sv_pgs.full_data_fit import MixtureStart, _FullDataMeanField, _mode_mixture, _OrderSearch

    oracle_of, starts, statistics, prior = _two_trait_oracle(tmp_path)
    moments = moment_starts(statistics, prior)
    solved, searched_orders = _FullDataMeanField._solved, _OrderSearch.solved
    # Per solve: the models solved and whether it started from zero (an order) rather than from given means.
    solves: list[tuple[list[int], bool]] = []

    def counted(self, hyperparameters, solving):
        solves.append((list(solving), self is not mains[-1] and not np.any(self.mean)))
        return solved(self, hyperparameters, solving)

    def counted_orders(self, hyperparameters):
        solves.extend((self.models_of[self.order_of == order].tolist(), True) for order in np.unique(self.order_of))
        return searched_orders(self, hyperparameters)

    mains: list[_FullDataMeanField] = []

    def mixture(start: MixtureStart | None):
        main = oracle_of([0, 1])
        mains.append(main)
        assert all(point is not None for point in main(list(starts)))
        solves.clear()
        return main, _mode_mixture(main, main.gaussian, statistics, prior, _DRAWS, 1 << 22, 13, tuple(starts), moments, start)

    monkeypatch.setattr(_FullDataMeanField, "_solved", counted)
    monkeypatch.setattr(_OrderSearch, "solved", counted_orders)
    _main, plain = mixture(None)
    assert np.all(plain.settled) and len(plain.component_means) == int(plain.counts.max())
    # The ridge start, then all K orders for both models, from zero.
    assert solves == [([0, 1], False)] + [([0, 1], True)] * _DRAWS
    earlier = MixtureStart(means=plain.component_means, noises=plain.component_noises, counts=plain.counts, settled=plain.settled)
    main, continued = mixture(earlier)
    assert np.all(continued.settled) and np.all(continued.counts <= plain.counts)
    np.testing.assert_allclose(continued.weights.sum(axis=0), 1.0, rtol=1e-12)
    # Only the earlier components were solved, each from its own means, but the main fixed point, which this main one is.
    restarted = len(plain.component_means) - 1
    assert len(solves) == restarted and not any(from_zero for _models, from_zero in solves)
    for model in range(2):
        moved = main._fitted_square(continued.mean[:, model] - plain.mean[:, model], model) / float(main.noise[model])
        assert moved <= 1.0 / _DRAWS
    # Model 1's earlier search unsettled: it alone searches again, from the ridge start and the orders.
    _main, searched = mixture(MixtureStart(means=plain.component_means, noises=plain.component_noises, counts=plain.counts, settled=np.array([True, False])))
    # Model 0's earlier components (but its main fixed point), then model 1's search alone.
    own = int(plain.counts[0]) - 1
    assert searched.settled[0] and len(solves) == own + 1 + _DRAWS
    assert all(models == [0] for models, _from_zero in solves[:own]) and all(models == [1] for models, _from_zero in solves[own:])
    assert solves[own:] == [([1], False)] + [([1], True)] * _DRAWS
    np.testing.assert_allclose(searched.mean[:, 0], continued.mean[:, 0], rtol=1e-10, atol=1e-12)


def test_relative_solve_retries_from_its_latest_duals_for_the_unfinished_columns():
    """A tighter relative certificate continues only the unfinished columns, from this solve's answer."""
    from types import SimpleNamespace
    from sv_pgs.full_data_fit import _relative_solve

    right = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    seen = []
    gaussian = SimpleNamespace(array_module=np)

    def posterior_solve(values, model, bound, start):
        seen.append(None if start is None else start.copy())
        if len(seen) == 1:
            gaussian.last_posterior_duals = np.array([[11.0, 22.0]])
            return values.copy(), np.array([0.01, 0.5])
        np.testing.assert_array_equal(values, right[:, 2:])
        gaussian.last_posterior_duals = np.array([[23.0]])
        return values.copy(), np.array([0.001])

    gaussian.posterior_solve = posterior_solve
    solved = _relative_solve(gaussian, 0, np.full(2, 100.0))(right, 0.1)
    assert len(seen) == 2 and seen[0] is None
    np.testing.assert_array_equal(seen[1], [[22.0]])
    np.testing.assert_array_equal(solved, right)


def test_a_column_stopped_at_its_floor_is_charged_the_error_it_reached():
    """A posterior-solve column whose certificate stopped above its request (float64's floor, ``posterior_solve``) is
    accepted, and the posterior reports the relative error it reached; B's response is charged that, not the request,
    which can claim a solve 50 times more accurate than it is."""
    from types import SimpleNamespace
    from sv_pgs.full_data_fit import _norm_bounds, _relative_solve
    from sv_pgs.scale_mixture_ep import _EPSILON, GaussianPosterior, _charged_resolution

    right = np.eye(2)
    gaussian = SimpleNamespace(array_module=np, last_posterior_duals=np.zeros((1, 2)))
    calls = []

    def posterior_solve(values, model, bound, start):
        # Column 0 meets its request; column 1 stops at a certificate 50 times its bound.
        calls.append(bound.copy())
        return values.copy(), np.array([0.5 * bound[0], 50.0 * bound[1]])

    gaussian.posterior_solve = posterior_solve
    reached: list[float] = []
    solved = _relative_solve(gaussian, 0, np.ones(2), reached)(right, 1e-4)
    np.testing.assert_array_equal(solved, right)
    assert len(calls) == 1 and len(reached) == 1
    lower, _upper = _norm_bounds(np.ones(2), np.array([0.5e-4, 50e-4]))
    assert reached[0] == pytest.approx(50e-4 / lower[1], rel=1e-12) and reached[0] > 1e-4
    response = lambda mean_by_z, variance_by_z, tolerance: (mean_by_z, variance_by_z)
    charged = GaussianPosterior(cavity_response=response, reached=lambda: max(reached))
    assert _charged_resolution(charged, 1e-4) == reached[0]
    assert _charged_resolution(GaussianPosterior(cavity_response=response), 1e-4) == 1e-4
    assert _charged_resolution(GaussianPosterior(cavity_response=response, reached=lambda: 1e-6), 1e-4) == 1e-4
    assert _charged_resolution(GaussianPosterior(cavity_response=response, exact=True, reached=lambda: 1.0), 1e-4) == _EPSILON


def test_relative_solve_certifies_an_indefinite_response_in_few_rounds():
    """The mean-field route's R is a linear response's, indefinite where a member's variance passes 1 / omega, so
    r'x = x'Rx is negative for some columns. In the certificate's norm M = |R|, every |x'Ry| <= ||x||_M ||y||_M, so
    the lower bound on ||x||_M from |r'x_hat| holds whatever its sign: each column meets ||x_hat - x||_M <= e ||x||_M
    within a few solves, against a solver that returns its whole certified error (the signed product gave a negative
    bound, and the request halved for each column down to float64's floor)."""
    from types import SimpleNamespace
    from sv_pgs.full_data_fit import _relative_solve

    generator = np.random.default_rng(5)
    basis = np.linalg.qr(generator.standard_normal((6, 6)))[0]
    eigenvalues = np.array([-3.0, -1.5, 0.5, 1.0, 2.0, 4.0])
    response = (basis * eigenvalues) @ basis.T
    metric = (basis * np.abs(eigenvalues)) @ basis.T
    right = generator.standard_normal((6, 8))
    exact = np.linalg.solve(response, right)
    assert np.any(np.einsum("pc,pc->c", right, exact) < 0.0) and np.any(np.einsum("pc,pc->c", right, exact) > 0.0)
    rounds = []

    def posterior_solve(values, model, bound, start):
        # The exact answer moved by an error of M-norm exactly the bound asked for, in a random direction.
        direction = generator.standard_normal(values.shape)
        direction /= np.sqrt(np.einsum("pc,pq,qc->c", direction, metric, direction))
        rounds.append(values.shape[1])
        gaussian.last_posterior_duals = np.zeros((1, values.shape[1]))
        return np.linalg.solve(response, values) + direction * bound, np.asarray(bound, dtype=np.float64).copy()

    gaussian = SimpleNamespace(array_module=np, posterior_solve=posterior_solve)
    relative_tolerance = 0.1
    solved = _relative_solve(gaussian, 0, np.ones(6))(right, relative_tolerance)
    error = solved - exact
    error_norm = np.sqrt(np.einsum("pc,pq,qc->c", error, metric, error))
    norm = np.sqrt(np.einsum("pc,pq,qc->c", exact, metric, exact))
    assert np.all(error_norm <= relative_tolerance * norm * (1.0 + 1e-12)), (error_norm, norm)
    assert len(rounds) <= 4, rounds


def test_a_quadratic_failure_returns_a_scored_uncertified_fit_from_the_prior(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A linear algebra failure after the first fixed point keeps the best state and records the failure.
    A continuation leaves its caller the earlier fit, as for no certified progress."""
    from sv_pgs import full_data_fit

    fit = _mean_field_fit(tmp_path)

    def failing(prior, starts, oracle, working_bytes, tolerance, courses):
        assert all(point is not None for point in oracle(list(starts)))
        raise np.linalg.LinAlgError("the test's quadratic failed")

    monkeypatch.setattr(full_data_fit, "fit_hyperparameters", failing)
    ended = fit()
    assert not ended.certificate.outer_criterion_met[0]
    assert any("the test's quadratic failed" in reason for reason in ended.certificate.refusals)
    assert not any("allowance" in reason for reason in ended.certificate.refusals)
    assert np.all(np.isfinite(ended.member_mean)) and np.any(ended.member_mean[:, 0] != 0.0)
    assert np.isfinite(ended.noise_variance[0])
    with pytest.raises(FloatingPointError, match="the test's quadratic failed"):
        fit(starts=ended.hyperparameters, start_noise=np.asarray(ended.noise_variance), start_mean=ended.member_mean)
