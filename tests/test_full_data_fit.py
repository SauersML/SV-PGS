"""Stage 2 end to end: a dosage store, Stage 0, empirical Bayes from the prior, and scoring held-out samples.

A correctness test of the wiring on synthetic data, not an accuracy claim (accuracy comes from
benchmarks/): the fit must be certified, its in-sample predictor must equal what the scorer computes from the store,
and its held-out scores must carry the simulated signal.
"""
from __future__ import annotations

import dataclasses
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs.config import TraitType
from sv_pgs.dual_solve import DualGaussian, StreamedDualSource
from sv_pgs.fast_scoring import ScoringPlan, score_genetic
from sv_pgs.full_data_fit import _ridge_mean, covariate_residual_variance, moment_starts, scoring_models, stage0_lattice
from sv_pgs.scale_mixture import scale_mixture_prior
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from sv_pgs.warm_seeds import component_mean
from tests.engine_support import patch_engine
from tests.budgets import cpu_budget
from tests.oracles import DenseDualSource, DenseMoves
from tests.stores import DRAWS, SAMPLES, TRAINING, WORKSPACE_BYTES, all_codes, training_statistics, trait_problem, trait_store


def test_stage2_by_mean_field_is_certified_and_scores_the_held_out_samples(tmp_path: Path) -> None:
    # The same store and prior through the streamed mean-field oracle (``_FullDataMeanField``).
    problem = trait_problem(tmp_path, 7)
    gaussian = problem.gaussian()
    fit = problem.fit(gaussian)
    # Continued from its own fit (``stage2_wiring``'s lattice-check refit, here on the same lattice): certified again,
    # with no more outer iterations than the fit from the prior took.
    continued = problem.fit(
        gaussian, starts=list(fit.hyperparameters), start_noise=np.asarray(fit.noise_variance, dtype=np.float64), start_mean=fit.member_mean,
    )
    if not continued.certificate.restored_best[0]:
        assert continued.certificate.remaining_gain[0] <= 0.5 / DRAWS
    assert continued.certificate.outer_iterations[0] <= fit.certificate.outer_iterations[0]
    certificate = fit.certificate
    # The certificate is bound to the returned state: a restored best-ELBO state withholds the outer loop's terms.
    if certificate.restored_best[0]:
        assert np.isnan(certificate.remaining_gain[0]) and not certificate.outer_criterion_met[0]
    else:
        assert certificate.remaining_gain[0] <= 0.5 / DRAWS
    assert certificate.budget_unresolved[0] == 0 and certificate.mixture_components[0] == fit.member_components[0][0].shape[0] >= 1
    assert certificate.mean_move[0] <= certificate.draw_tolerance[0]
    assert certificate.noise_gain[0] <= 0.5 / DRAWS
    from sv_pgs.full_data_fit import state_digest

    parts = [fit.member_mean[:, 0], fit.hyperparameters[0].coefficients, np.atleast_1d(fit.hyperparameters[0].log_smoothing),
             np.array([float(fit.noise_variance[0])])]
    parts += [*fit.member_components[0], fit.component_weights[0].ravel(), fit.member_places[0], fit.covariate_coefficients[:, 0]]
    np.testing.assert_array_equal(certificate.state_digest[0], state_digest(parts))
    assert not np.array_equal(certificate.state_digest[0], state_digest([fit.member_mean[:, 0] * 2.0, *parts[1:]]))
    scoring = scoring_models(fit, problem.prior, problem.statistics, [TraitType.QUANTITATIVE], DRAWS, seed=12)
    # The draws are a law, drawn by tiles when scored; nothing members x draws is held by the scoring model.
    from sv_pgs.draw_laws import ProductMixtureDraws

    assert isinstance(scoring[0].posterior_draws, ProductMixtureDraws)
    # The solutions' laws are held once: what is scored is what the search kept.
    for scored, kept in zip((scoring[0].posterior_draws.shift, scoring[0].posterior_draws.omega), fit.member_components[0], strict=True):
        assert np.shares_memory(scored, kept) and kept.dtype == np.float32
    scores = score_genetic(problem.store, ScoringPlan.from_models(scoring), cpu_budget())
    # The scorer's in-sample genetic score is q's own X m, read back from the store (the Gaussian mean at q's
    # sites is m only to its solve's bound, so it is not the reference here).
    np.testing.assert_allclose(scores.means[:TRAINING, 0], problem.standardized()[:TRAINING] @ fit.member_mean[:, 0], rtol=1e-8, atol=1e-8)
    assert np.corrcoef(scores.means[TRAINING:, 0], problem.genetic[TRAINING:])[0, 1] > 0.5
    assert np.all(scores.variances[TRAINING:, 0] > 0.0)


def test_a_fit_returns_the_noise_of_its_mixture(tmp_path: Path) -> None:
    """The residual variance beside the mixture's mean and draws is the whole mixture's, E ||y - X beta||^2 over the residual dimension with everything
    projected off the covariates: a prediction's variance is that plus the draws'."""
    problem = trait_problem(tmp_path, 7)
    fit = problem.fit()
    law = scoring_models(fit, problem.prior, problem.statistics, [TraitType.QUANTITATIVE], DRAWS, seed=12)[0].posterior_draws
    basis = np.linalg.qr(problem.covariates[:TRAINING])[0]
    project = lambda values: values - basis @ (basis.T @ values)
    columns, targets = project(problem.standardized()[:TRAINING]), project(problem.targets[:TRAINING])
    mean = fit.member_mean[:, 0]
    # The law's variance of each member about the whole mean, less what its place's solutions differ by, and their differences together.
    variance = law.marginal_summary(0, mean.size, mean)[0]
    components = np.stack([component_mean(law, 1 << 22, component) for component in range(law.weights.shape[0])])
    between = 0.0
    for place, weights in enumerate(law.weights.T):
        own = law.place == place
        moves = components[:, own] - mean[own]
        between += weights @ np.sum((moves @ columns[:, own].T) ** 2, axis=1) - weights @ moves**2 @ np.sum(columns[:, own] ** 2, axis=0)
    expected = np.sum((targets - columns @ mean) ** 2) + variance @ np.sum(columns**2, axis=0) + between
    assert components.shape[0] > 1
    np.testing.assert_allclose(fit.noise_variance[0], expected / (TRAINING - basis.shape[1]), rtol=1e-9)


def test_a_fit_continued_from_its_own_fixed_point_is_the_same_fit_in_a_few_sweeps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A lattice check's refit goes on from the fit it checked (``EmpiricalBayesFit.continuation``): where nothing has moved it comes
    back to the same fixed point in at most 10 sweeps, where the first fit took dozens."""
    from sv_pgs.full_data_fit import _FullDataMeanField, fit_empirical_bayes

    fit, round_of, sweeps = trait_problem(tmp_path, 7).fit, _FullDataMeanField._sweeps, []
    monkeypatch.setattr(_FullDataMeanField, "_sweeps", lambda self, requests: sweeps.extend(requests) or round_of(self, requests))
    first = fit(engine=fit_empirical_bayes)
    first_sweeps = len(sweeps)
    sweeps.clear()
    again = fit(engine=fit_empirical_bayes, **first.continuation())
    print(f"first fit {first_sweeps} sweeps; continued from its own fixed point {len(sweeps)}")
    assert len(sweeps) <= 10 < first_sweeps
    assert again.certified[0] == first.certified[0]
    np.testing.assert_allclose(again.hyperparameters[0].coefficients, first.hyperparameters[0].coefficients, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(again.noise, first.noise, rtol=1e-3)
    assert np.corrcoef(again.mean[:, 0], first.mean[:, 0])[0, 1] > 0.999


def test_an_empirical_bayes_past_its_allowance_ends_at_its_best_state_uncertified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``EB_PASSES``: a model whose empirical Bayes has spent its sweeps is refused every later trial, which costs no
    sweep, and the outer loop ends by its own rules: the fit returns the best-ELBO state it solved, its certificate's
    outer criterion unmet with the allowance among its refusals, and the stages' sweeps past the allowance are only
    the re-solve at the held point."""
    from sv_pgs import full_data_fit
    from sv_pgs.full_data_fit import _FullDataMeanField

    fit = trait_problem(tmp_path, 7).fit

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
    # An allowance that the stage of one variance leaves room in, and the next one's first solve and one more trial spend.
    one_variance, densities = (int(oracle.model_passes[0]) for oracle in oracles)
    oracles.clear()
    allowance = one_variance + densities // 3
    monkeypatch.setattr(full_data_fit, "EB_PASSES", allowance)
    ended = fit()
    # The stage of one variance came first, within the allowance.
    first, oracle = oracles
    assert not first.allowance_spent[0]
    assert oracle.allowance_spent[0] and refused_calls[0] > 0
    certificate = ended.certificate
    assert certificate.budget_unresolved[0] >= 1 and not certificate.outer_criterion_met[0]
    assert any(f"spent its allowance of {allowance} sweeps" in refusal for refusal in certificate.refusals)
    # Past its allowance the stage solved only once more, at its held point (the outer loop's last call).
    assert len(solved_after) <= 1
    assert int(first.model_passes[0]) + int(oracle.model_passes[0]) < spent
    # The returned state is the best ELBO the stage solved, and still the trait's: certified or not, it scores.
    assert float(oracle.elbo[0]) >= highest[0] - 0.5 / DRAWS
    assert np.corrcoef(ended.member_mean[:, 0], unbounded.member_mean[:, 0])[0, 1] > 0.5


def test_a_trial_whose_solve_ended_unresolved_does_not_count_against_the_state_returned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The oracle refuses such a trial and goes back to the state it held. A fit that returns that state is the fit without
    the trial, and as certified. (One penalty weight has no value here at any place tried, so neither claims to have tried them all.)"""
    from sv_pgs import full_data_fit

    fit = trait_problem(tmp_path, 7).fit
    plain = fit()
    assert plain.certificate.prior_settled[0]
    search = full_data_fit.fit_hyperparameters
    refused = []

    def with_a_refused_trial(prior, starts, oracle, working_bytes, tolerance, courses):
        fits = search(prior, starts, oracle, working_bytes, tolerance, courses)
        engine = oracle._oracle  # the loop holds it inside its timer

        def unresolved(model, *_sweep):
            engine.unresolved[model] += 1
            raise FloatingPointError("the test's solve ends unresolved")

        with monkeypatch.context() as patch:
            patch.setattr(engine, "_elbo", unresolved)
            trial = replace(fits[0].hyperparameters, coefficients=0.5 * fits[0].hyperparameters.coefficients)
            refused.append((engine([trial]), int(engine.unresolved[0])))
        return fits

    monkeypatch.setattr(full_data_fit, "fit_hyperparameters", with_a_refused_trial)
    spoiled = fit()
    # Its carried solve and its cold solve.
    ((points, count),) = refused
    assert points == [None] and count == 2
    assert spoiled.certificate.budget_unresolved[0] == 0 and spoiled.certificate.prior_settled[0]
    assert spoiled.certificate.outer_criterion_met[0] == plain.certificate.outer_criterion_met[0]
    np.testing.assert_array_equal(spoiled.certificate.state_digest, plain.certificate.state_digest)


def test_an_empirical_bayes_ended_by_its_allowance_returns_its_best_state_where_the_outer_loop_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refused trials can leave the outer loop no certified step, and it raises (``prior_curvature.NoCertifiedProgress``:
    B + S indefinite at a state outside every basin, as on ``test_stage2_wiring``'s band-route fixture after 3,524
    sweeps): the fit still returns, at the model's best-ELBO state, uncertified, with the allowance and the loop's error
    among its refusals, where without the allowance the error would have cost the fit."""
    import dataclasses

    from sv_pgs import full_data_fit
    from sv_pgs.prior_curvature import NoCertifiedProgress

    fit = trait_problem(tmp_path, 7).fit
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
    from sv_pgs.prior_curvature import NoCertifiedProgress

    fit = trait_problem(tmp_path, 7).fit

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
    # covariate-projected training rows, with variants of large prior variance.
    def offsets(count):
        values = np.random.default_rng(3).normal(scale=0.5, size=count)
        values[::20] += 6.0
        return values

    problem = trait_problem(tmp_path, 5, offsets=offsets, classes=lambda count: np.zeros(count, dtype=np.int64))
    statistics, prior, gaussian = problem.statistics, problem.prior, problem.gaussian()
    moments = moment_starts(statistics, prior)
    mean = _ridge_mean(gaussian, statistics, prior, moments, DRAWS)[:, 0]
    covariates = problem.covariates[:TRAINING]
    projection = np.eye(TRAINING) - covariates @ np.linalg.pinv(covariates)
    design, target = projection @ problem.standardized()[:TRAINING], projection @ problem.targets[:TRAINING]
    prior_variance = float(moments[0].mean_variance) * np.exp(prior.log_variance_offset)
    expected = prior_variance * (design.T @ np.linalg.solve((design * prior_variance) @ design.T + float(moments[0].noise) * np.eye(TRAINING), target))
    # The solver's certificate is in the posterior precision's norm, to the draws' resolution.
    precision = design.T @ design / float(moments[0].noise) + np.diag(1.0 / prior_variance)
    difference = mean - expected
    assert float(difference @ precision @ difference) <= 1.0 / DRAWS


def test_the_residual_variance_ignores_redundant_covariates_and_people_held_out() -> None:
    outcome = np.array([1.0, 3.0, 2.0, 6.0, np.nan])[:, None]
    covariates = np.ones((5, 2))
    covariates[-1] = np.nan
    actual = covariate_residual_variance(outcome, np.array([1.0, 1.0, 1.0, 1.0, 0.0])[:, None], covariates)
    np.testing.assert_allclose(actual, np.var(outcome[:4], ddof=1))


def test_stage2_by_mean_field_carries_tie_members(tmp_path: Path) -> None:
    # A store with exact training ties of both signs: each member keeps its own coordinate, and the fit and its
    # scores are the untied route's in every respect the test above checks.
    problem = trait_problem(tmp_path, 7, tied=True)
    member_count = problem.prior.variant_count
    assert int(np.asarray(problem.statistics.ties.kept).shape[0]) < member_count
    fit = problem.fit()
    certificate = fit.certificate
    # q's sites here are a linear response's (members with v omega up to 2.8, R's least eigenvalue -12.7): every
    # refresh is solved, none refused: all a refusal may name is an earlier stage's search that ended open.
    assert all("its empirical Bayes ended" in reason for reason in certificate.refusals)
    assert certificate.noise_gain[0] <= 0.5 / DRAWS
    assert fit.member_mean.shape == (member_count, 1)
    scoring = scoring_models(fit, problem.prior, problem.statistics, [TraitType.QUANTITATIVE], DRAWS, seed=12)
    scores = score_genetic(problem.store, ScoringPlan.from_models(scoring), cpu_budget())
    np.testing.assert_allclose(scores.means[:TRAINING, 0], problem.standardized()[:TRAINING] @ fit.member_mean[:, 0], rtol=1e-8, atol=1e-8)
    assert np.corrcoef(scores.means[TRAINING:, 0], problem.genetic[TRAINING:])[0, 1] > 0.5
    assert certificate.remaining_gain[0] <= 0.5 / DRAWS
    # Each draw's covariate coefficients are the least squares of what its effects leave, ties and their signs included.
    effects = np.column_stack([fit.member_mean[:, 0], scoring[0].posterior_draws.tile(0, member_count)])
    left = problem.targets[:TRAINING, None] - problem.standardized()[:TRAINING] @ effects
    expected = np.linalg.lstsq(problem.covariates[:TRAINING], left, rcond=None)[0]
    np.testing.assert_allclose(np.column_stack([scoring[0].alpha, scoring[0].covariate_draws]), expected, rtol=1e-8, atol=1e-10)


def _two_trait_oracle(tmp_path: Path, twin: float | None = None, missing: int = 0):
    """Two traits on the same training rows (a group's models, ``stage2_wiring.model_groups``), Stage 0 over both: a
    function building the mean-field oracle of any of them in order, the moment starts of each, Stage 0's statistics and
    the prior. With ``twin``, one more covariate: the first moved by ``twin`` times noise. The second trait lacks the first ``missing`` people."""
    from sv_pgs.full_data_fit import _FullDataMeanField
    from sv_pgs.scale_mixture import initial_hyperparameters

    store, covariate, targets, genetic = trait_store(tmp_path / "store", 7)
    generator = np.random.default_rng(3)
    traits = np.column_stack([targets, 0.6 * genetic - 0.2 * covariate + 0.8 * generator.standard_normal(SAMPLES)])
    twins = [] if twin is None else [covariate + twin * generator.standard_normal(SAMPLES)]
    store_covariates = np.column_stack([np.ones(SAMPLES), covariate, *twins])
    statistics = training_statistics(store, store_covariates[:, 1:], traits)
    member_count = statistics.active_rows.shape[0]
    mask = np.zeros((SAMPLES, 2))
    mask[:TRAINING] = 1.0
    mask[:missing, 1] = 0.0
    offsets = np.zeros(member_count)
    noise = covariate_residual_variance(traits, mask, store_covariates)
    nodes, floor, top = stage0_lattice(statistics, 0, float(noise[0]), offsets, 0.5 / DRAWS)
    prior = scale_mixture_prior(
        class_index=np.zeros(member_count, dtype=np.int64), log_variance_offset=offsets, annotation_design=np.zeros((member_count, 0)),
        annotation_groups=(), nodes=nodes, floor=floor, top=top,
    )
    source = StreamedDualSource(StoreGenotypeBlockSource.from_statistics(all_codes(store), statistics, cpu_budget(), WORKSPACE_BYTES))
    starts = [initial_hyperparameters(prior, moment.mean_variance) for moment in moment_starts(statistics, prior)]

    def oracle(columns: list[int]) -> _FullDataMeanField:
        gaussian = DualGaussian(
            source=source, training=mask[:, columns], targets=traits[:, columns], covariates=store_covariates,
        )
        return _FullDataMeanField(gaussian, statistics, prior, DRAWS, 1 << 22, 13, noise[columns])

    return oracle, starts, statistics, prior


def law_at(prior, hyperparameters, omega, shift) -> tuple[float, np.ndarray, np.ndarray]:
    """sum_j log Z_j and every effect's mean and variance in the cavities (``omega``, ``shift``), summed over the nodes one by one."""
    from sv_pgs.scale_mixture import class_log_density, log_scale

    variances = np.exp(log_scale(prior, hyperparameters.coefficients)[:, None] + prior.log_variance_grid)
    conditional = 1.0 / (1.0 / variances + omega[:, None])
    logs = class_log_density(prior, hyperparameters.coefficients)[prior.class_index] + 0.5 * np.log(conditional / variances) + 0.5 * shift[:, None] ** 2 * conditional
    normalizer = np.logaddexp.reduce(logs, axis=1)
    share = np.exp(logs - normalizer[:, None])
    mean = shift * np.sum(share * conditional, axis=1)
    return float(np.sum(normalizer)), mean, np.sum(share * (conditional + (shift[:, None] * conditional) ** 2), axis=1) - mean**2


def _expected(prior, old, new, omega, shift, precision) -> float:
    """What ``FixedPoint.rise`` says of a quantitative trait, from dense arrays: ``precision`` is Xp'Xp / sigma^2."""
    (before, mean, _), (after, target, variance) = (law_at(prior, hyperparameters, omega, shift) for hyperparameters in (old, new))
    move = target - mean
    together = float(move @ (precision - np.diag(np.diag(precision))) @ move)
    alone = float(np.sum(move**2 / variance))
    return after - before - 0.5 * together * (alone / (alone + together) if together > 0.0 else 1.0)


def test_the_expected_rise_is_the_dense_one_and_has_the_evidence_s_slope(tmp_path: Path) -> None:
    """``FixedPoint.rise`` for moves of the prior of many lengths, against the dense formula, and against the solved evidence: they have the
    same slope, so a tenth of a short step leaves about a hundredth of what parts them. Over a long one the evidence falls where that is expected."""
    oracle_of, starts, _statistics, prior = _two_trait_oracle(tmp_path)
    oracle, generator = oracle_of([0]), np.random.default_rng(11)
    oracle.draw_count = 1 << 30  # solved to the last digits, so that the differences are of the evidence
    (point,) = oracle(starts[:1])
    evidence = float(oracle.elbo[0])
    members = np.eye(prior.variant_count)
    image = oracle._image(members, 0)
    precision, falls = image.T @ image / float(oracle.noise[0]), 0
    for _ in range(6):
        way = generator.standard_normal(prior.coefficient_size)
        parted = []
        for length in (0.03, 0.3, 30.0):
            moved = replace(starts[0], coefficients=starts[0].coefficients + length * way / np.linalg.norm(way))
            expected, passes = point.rise(moved), oracle.passes
            assert point.rise(moved) == expected and oracle.passes == passes  # the same place costs no second product
            np.testing.assert_allclose(expected, _expected(prior, starts[0], moved, point.cavity.precision, point.cavity.shift, precision), rtol=1e-6, atol=1e-6)
            point.restore()
            assert None not in oracle([moved])
            parted.append(abs(float(oracle.elbo[0]) - evidence - expected))
            if length == 30.0 and expected < -0.1:
                falls += 1
                assert float(oracle.elbo[0]) < evidence
            point.restore()
        assert parted[0] <= 0.03 * parted[1] + 1e-6
    assert falls > 0


@pytest.mark.parametrize("fetched", (False, True))
def test_a_solve_ends_only_where_a_look_beyond_finds_nothing_more(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fetched: bool) -> None:
    """Also where another trait's end has ``fetched`` what the sweeps they share left."""
    from sv_pgs.full_data_fit import _FullDataMeanField
    from sv_pgs.piece_sweeps import PieceSweeps

    onward = _FullDataMeanField._onward
    if fetched:
        monkeypatch.setattr(_FullDataMeanField, "_onward", lambda self, *asked: (self._fetch_moments(), onward(self, *asked))[1])

    oracle_of, starts, _statistics, _prior = _two_trait_oracle(tmp_path)
    looked, found = PieceSweeps.onward, []
    monkeypatch.setattr(PieceSweeps, "onward", lambda sweeps, *asked: (found.append(looked(sweeps, *asked)), found[-1])[1])
    oracle = oracle_of([0, 1])
    assert None not in oracle(starts)
    assert sum(rise <= 0.5 / DRAWS for rise in found) == 2, "each trait's solve ends with one look that finds nothing"


def test_one_variance_is_learned_at_the_top_of_its_evidence(tmp_path: Path) -> None:
    """``fit_place``, two traits in one oracle, against the ELBO at places all over the lattice, each solved by an oracle of its own: no place
    has more evidence than the one returned, wherever the search starts, and the oracle is left at the fixed points returned."""
    from sv_pgs.prior_search import fit_place
    from sv_pgs.scale_mixture import log_normal_hyperparameters

    oracle_of, _starts, statistics, prior = _two_trait_oracle(tmp_path)
    lattice, tolerance = prior.log_variance_grid, 0.5 / DRAWS
    spacing = float(lattice[1] - lattice[0])
    scan = oracle_of([0, 1])
    evidence = []
    for place in np.arange(lattice[0], lattice[-1] + 0.25 * spacing, 0.5 * spacing):
        assert None not in scan([log_normal_hyperparameters(prior, float(place), spacing)] * 2)
        evidence.append(scan.elbo.copy())
    moments = np.array([moment.mean_variance for moment in moment_starts(statistics, prior)])
    for start in (moments, np.full(2, np.exp(lattice[0])), np.full(2, np.exp(lattice[-1]))):
        oracle = oracle_of([0, 1])
        found = fit_place(prior, start, oracle, 1 << 22, tolerance)
        reached, means = oracle.elbo.copy(), oracle.mean.copy()
        assert np.all(reached >= np.max(evidence, axis=0) - 2.0 * tolerance)
        assert np.all(reached > evidence[0] + 1.0), "the traits have signal"
        again = oracle_of([0, 1])
        assert None not in again(found)
        np.testing.assert_allclose(again.elbo, reached, atol=2.0 * tolerance)
        assert all(np.corrcoef(again.mean[:, model], means[:, model])[0, 1] > 0.99 for model in range(2))


def test_the_first_stage_climbs_by_the_slope_of_its_own_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``fit_place`` searches by a value and a slope at each place. Over one lattice spacing the values differ by the slopes' integral, to a
    hundredth of it (Simpson's rule), for both traits, below the best place, near it and above it: a slope of anything but that value climbs another function."""
    from sv_pgs import prior_curvature, prior_search

    oracle_of, _starts, statistics, prior = _two_trait_oracle(tmp_path)
    tolerance, searches = 0.5 / DRAWS, []

    def three_places(place, lowest, highest, step, _tolerance):
        # Both traits' searches run side by side.
        asked = []
        searches.append(asked)
        for at in (place - 0.5 * step, place, place + 0.5 * step):
            assert lowest <= at <= highest
            asked.append((at, *(yield at)))

    patch_engine(monkeypatch, "_uphill", three_places)
    moments = np.array([moment.mean_variance for moment in moment_starts(statistics, prior)])
    for factor in np.exp([-4.0, 0.0, 4.0]):
        prior_search.fit_place(prior, factor * moments, oracle_of([0, 1]), 1 << 22, tolerance)
    rises = []
    for (low, before, left), (_place, _value, middle), (high, after, right) in searches:
        rises.append(after - before)
        assert rises[-1] == pytest.approx((high - low) / 6.0 * (left + 4.0 * middle + right), rel=0.01, abs=2.0 * tolerance)
    assert len(rises) == 6 and min(rises[:2]) > 20.0 * tolerance and max(rises[-2:]) < -20.0 * tolerance


def test_each_model_keeps_the_start_whose_search_ended_with_more_evidence(tmp_path: Path) -> None:
    """Two oracles, each with one trait at its good prior and the other at hardly any variance: the first takes the other's trait where that one
    stands higher, state, noise and hyperparameters, and keeps its own beside it."""
    from sv_pgs.full_data_fit import _ended_fits, _FullDataMeanField
    from sv_pgs.scale_mixture import log_normal_hyperparameters

    oracle_of, starts, _statistics, prior = _two_trait_oracle(tmp_path)
    lattice, tolerance = prior.log_variance_grid, 0.5 / DRAWS
    poor = log_normal_hyperparameters(prior, float(lattice[0]), float(lattice[1] - lattice[0]))
    first, second = oracle_of([0, 1]), oracle_of([0, 1])
    assert all(point is not None for point in first([starts[0], poor])) and all(point is not None for point in second([poor, starts[1]]))
    own, other = (_ended_fits(oracle, tolerance) for oracle in (first, second))
    assert isinstance(first, _FullDataMeanField) and first.elbo[0] > second.elbo[0] + 1.0 and second.elbo[1] > first.elbo[1] + 1.0
    means = np.column_stack([first.mean[:, 0], second.mean[:, 1]])
    kept, taken = first.take_better(second, own, other, tolerance)
    assert taken.tolist() == [False, True] and kept[0] is own[0] and kept[1] is other[1]
    np.testing.assert_array_equal(first.mean, means)
    np.testing.assert_array_equal(first.residual[1], second.residual[1])
    assert first.elbo[1] == second.elbo[1] and first.noise[1] == second.noise[1]
    # What it took is where it stays, and it answers there as the other one does.
    ended = first.restore_best(kept, tolerance)
    np.testing.assert_array_equal(ended[1].hyperparameters.coefficients, starts[1].coefficients)
    np.testing.assert_array_equal(first.mean, means)
    assert not first.restored.any()


def test_a_certificate_without_effects_leaves_the_other_start_open(tmp_path: Path) -> None:
    """Both searches met their criterion, the first at hardly any variance. The evidence is flat there, so its criterion says nothing about
    priors with effects: the other start's end is taken where it stands higher. One that has effects is kept."""
    from sv_pgs.full_data_fit import _ended_fits, _FullDataMeanField
    from sv_pgs.scale_mixture import log_normal_hyperparameters

    oracle_of, starts, _statistics, prior = _two_trait_oracle(tmp_path)
    lattice, tolerance = prior.log_variance_grid, 0.5 / DRAWS
    nothing = log_normal_hyperparameters(prior, float(lattice[0]), float(lattice[1] - lattice[0]))
    first, second = oracle_of([0, 1]), oracle_of([0, 1])
    assert all(point is not None for point in first([starts[0], nothing])) and all(point is not None for point in second([nothing, starts[1]]))
    assert isinstance(first, _FullDataMeanField)
    own, other = ([replace(fit, certified=True) for fit in _ended_fits(oracle, tolerance)] for oracle in (first, second))
    assert [first.leaves_open(model, fit, tolerance) for model, fit in enumerate(own)] == [False, True]
    kept, taken = first.take_better(second, own, other, tolerance)
    assert taken.tolist() == [False, True] and kept[0] is own[0] and kept[1] is other[1]


@pytest.mark.parametrize(("ended", "taken"), [(np.inf, False), (20.0, False), (0.0, True)], ids=["ended without it", "ended stiffer", "ended as free"])
def test_a_freer_prior_s_higher_elbo_takes_no_model_from_where_its_search_ended(tmp_path: Path, ended: float, taken: bool) -> None:
    """The search tried a rougher density at weights of 1, where the ELBO is five nats higher. That says it is the better place only
    if the search ended at weights as free: at stiffer ones its roughness costs more than it brings."""
    from sv_pgs.full_data_fit import _ended_fits
    from sv_pgs.scale_mixture import MixtureHyperparameters

    oracle_of, (start, _other), _statistics, _prior = _two_trait_oracle(tmp_path)
    oracle = oracle_of([0])
    settled = MixtureHyperparameters(coefficients=start.coefficients, log_smoothing=np.full_like(start.log_smoothing, ended))
    rougher = start.coefficients + 0.01 * np.random.default_rng(2).standard_normal(start.coefficients.size)
    assert None not in oracle([MixtureHyperparameters(coefficients=rougher, log_smoothing=np.zeros_like(start.log_smoothing))])
    tried = oracle.best[0]
    assert None not in oracle([settled])
    oracle.best[0], tried[0].elbo = tried, float(oracle.elbo[0]) + 5.0
    (fit,) = _ended_fits(oracle, 0.5 / DRAWS)
    (kept,) = oracle.restore_best([replace(fit, hyperparameters=settled, certified=True)], 0.5 / DRAWS)
    assert oracle.restored.tolist() == [taken] and kept.certified is not taken and kept.hyperparameters is (tried[1] if taken else settled)


def test_two_searches_are_compared_by_what_each_returns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A trait's first search finds the maximum but ends far below it, at its start. A second one, from the densities' own start, ends in
    between. The fit is the first one's best place: that is what the first search returns, and the second has less."""
    from sv_pgs import full_data_fit

    search, visited, ends = full_data_fit.fit_hyperparameters, [], []

    def back_at_its_start(prior, starts, oracle, working_bytes, tolerance, courses):
        (found,) = search(prior, starts, oracle, working_bytes, tolerance, courses)
        engine = oracle._oracle  # the loop holds it inside its timer
        (point,) = engine(starts)
        point.restore()
        visited.append(engine.best[0])
        ends.append(float(engine.elbo[0]))
        return [replace(found, hyperparameters=starts[0], evidence=float(engine.elbo[0]), certified=False)]

    monkeypatch.setattr(full_data_fit, "fit_hyperparameters", back_at_its_start)
    passed = trait_problem(tmp_path, 7).fit()
    assert len(ends) == 2 and visited[0][0].elbo > ends[1] + 1.0 > ends[0] + 2.0
    np.testing.assert_array_equal(passed.hyperparameters[0].coefficients, visited[0][1].coefficients)
    certificate = passed.certificate
    assert certificate.restored_best.tolist() == [True] and not certificate.outer_criterion_met[0] and np.isnan(certificate.remaining_gain[0])
    assert any("nats below a state it had visited, and it is back there" in refusal for refusal in certificate.refusals)


def test_a_failed_second_start_leaves_the_first_one_s_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The densities' search from their own start raises before any fixed point: the fit is the one from one variance, and its note of that stage names the failure."""
    from sv_pgs import full_data_fit

    search, calls = full_data_fit._timed_hyperparameters, []

    def failing(*arguments):
        calls.append(arguments)
        if len(calls) == 2:
            raise FloatingPointError("no fixed point at the start")
        # The first search misses its criterion, or there would be no second one.
        return [replace(fit, certified=fit.certified and len(calls) > 1) for fit in search(*arguments)]

    ended = {}
    restore_best = full_data_fit._FullDataMeanField.restore_best

    def recording(self, fits, tolerance):
        ended.update(elbo=self.elbo.copy())
        return restore_best(self, fits, tolerance)

    monkeypatch.setattr(full_data_fit, "_timed_hyperparameters", failing)
    monkeypatch.setattr(full_data_fit._FullDataMeanField, "restore_best", recording)
    fit = trait_problem(tmp_path, 7).fit()
    assert len(calls) >= 2 and np.all(np.isfinite(ended["elbo"]))
    named = [refusal for refusal in fit.certificate.refusals if "no fixed point at the start" in refusal]
    assert len(named) == fit.member_mean.shape[1] and all("ended uncertified" in refusal for refusal in named)
    assert np.all(np.isfinite(fit.member_mean)) and fit.member_mean.any()


@pytest.mark.parametrize("number", ["slope", "structural"])
def test_a_number_of_the_start_is_learned_at_the_top_of_its_evidence(tmp_path: Path, number: str) -> None:
    """``learned_shift`` of two traits, against shifts of up to three times its prior's spread, each with the best one variance there from an oracle
    of its own: no shift has more evidence with its own prior than the one returned, though the place was not searched again for it."""
    from sv_pgs.full_data_fit import _FullDataMeanField, learned_shift
    from sv_pgs.prior_search import FREQUENCY_SLOPE, RARE_VARIANCE, STRUCTURAL_SPREAD, fit_place
    from sv_pgs.stage2_wiring import _target_view

    oracle_of, _starts, statistics, prior = _two_trait_oracle(tmp_path)
    log_variance = 2.0 * np.log(statistics.scales)
    assert np.ptp(log_variance) > 1.0, "every record varies alike, which shows nothing here"
    column, centre, spread = (
        (np.logaddexp(log_variance, np.log(RARE_VARIANCE)), *FREQUENCY_SLOPE) if number == "slope" else ((np.arange(log_variance.shape[0]) % 5 == 0).astype(np.float64), 0.0, STRUCTURAL_SPREAD)
    )
    offsets = log_variance + centre * column
    for trait in range(2):
        view, start = _target_view(statistics, trait), oracle_of([trait])

        def evidence(shift: float) -> float:
            """The trait's at the best place for ``shift``, with the shift's own prior."""
            measure = offsets + shift * column
            shifted = replace(prior, log_variance_offset=measure - measure.max())
            moment, = moment_starts(view, shifted)
            oracle = _FullDataMeanField(start.gaussian, view, shifted, DRAWS, 1 << 22, 13, np.array([moment.noise]))
            fit_place(shifted, [moment.mean_variance], oracle, 1 << 22, 0.5 / DRAWS)
            return float(oracle.elbo[0]) - 0.5 * (shift / spread) ** 2

        found = learned_shift(
            gaussian=start.gaussian, statistics=view, offsets=offsets, column=column, spread=spread, start_noise=float(start.noise[0]),
            highest=np.inf, draw_count=DRAWS, working_bytes=1 << 22, seed=13, sites=None,
        )
        lost = max(evidence(shift) for shift in spread * np.linspace(-3.0, 3.0, 13)) - evidence(found)
        print(number, found, "lost", lost)
        assert lost <= 4.0 * 0.5 / DRAWS


def test_a_fit_that_ends_below_its_start_goes_back_there(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An outer loop that ends at no effect (one log-normal at the lattice's lower end) from a start with more evidence: the
    fit returns the start, uncertified, and says how much was lost."""
    from sv_pgs import full_data_fit
    from sv_pgs.scale_mixture import log_normal_hyperparameters

    fit = trait_problem(tmp_path, 7).fit
    given = []

    def falling(prior, starts, oracle, working_bytes, tolerance, courses):
        given.append(list(starts))
        assert None not in oracle(list(starts))
        lattice = prior.log_variance_grid
        nothing = [log_normal_hyperparameters(prior, float(lattice[0]), float(lattice[1] - lattice[0])) for _start in starts]
        assert None not in oracle(nothing)
        ended = full_data_fit._ended_fits(oracle._oracle, tolerance, "the test's loop ends at no effect")
        return [replace(one, hyperparameters=lost) for one, lost in zip(ended, nothing)]

    monkeypatch.setattr(full_data_fit, "fit_hyperparameters", falling)
    ended = fit()
    certificate = ended.certificate
    assert not certificate.outer_criterion_met[0] and certificate.restored_best[0]
    assert any("nats below its start, and it is back there" in refusal for refusal in certificate.refusals)
    np.testing.assert_array_equal(ended.hyperparameters[0].coefficients, given[-1][0].coefficients)
    assert np.all(ended.hyperparameters[0].log_smoothing == np.inf)
    assert np.std(ended.member_mean[:, 0]) > 0.0


def test_a_refused_trial_of_one_model_leaves_the_other_its_fixed_point(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two traits in one oracle, the first's solves refused: it goes back to the state it held, with no fixed point at the
    trial, and the second reaches the one it reaches alone."""
    oracle_of, starts, _statistics, _prior = _two_trait_oracle(tmp_path)
    joint, alone = oracle_of([0, 1]), oracle_of([1])
    assert None not in (*joint(starts), *alone(starts[1:]))
    held, value_after = joint.mean[:, 0].copy(), joint._elbo

    def first_refused(model, *sweep):
        if model == 0:
            raise FloatingPointError("the test's solve is refused")
        return value_after(model, *sweep)

    monkeypatch.setattr(joint, "_elbo", first_refused)
    trials = [replace(start, coefficients=0.5 * start.coefficients) for start in starts]
    refused, reached = joint(trials)
    (expected,) = alone(trials[1:])
    assert refused is None and sum("the test's solve is refused" in reason for reason in joint.refusals) == 2
    np.testing.assert_array_equal(joint.mean[:, 0], held)
    assert reached is not None and expected is not None
    np.testing.assert_allclose(reached.mean, expected.mean, rtol=1e-9, atol=1e-12)


def test_a_prior_past_double_precision_is_refused_without_a_sweep(tmp_path: Path) -> None:
    oracle_of, starts, _statistics, prior = _two_trait_oracle(tmp_path)
    oracle = oracle_of([0])
    assert None not in oracle(starts[:1])
    held, passes = oracle.mean.copy(), oracle.model_passes.copy()
    oracle.prior = replace(prior, log_variance_offset=prior.log_variance_offset + 1e3)
    assert oracle([replace(starts[0], coefficients=0.5 * starts[0].coefficients)]) == [None]
    assert any("no prior in double precision" in refusal for refusal in oracle.refusals)
    np.testing.assert_array_equal(oracle.model_passes, passes)
    np.testing.assert_array_equal(oracle.mean, held)


def test_a_joint_call_keeps_a_model_at_its_held_fixed_point(tmp_path: Path) -> None:
    """A model still at the fixed point the oracle returned for it, asked at the same hyperparameters, keeps that point
    while the call solves the others (a joint fit's outer loop asks every model at each call, one whose fit has ended
    included; fitted alone it is not solved again); a call where every model is so solves them all."""
    from sv_pgs.scale_mixture import MixtureHyperparameters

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


def test_a_restored_model_waits_while_another_model_solves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A trial of the first model lost its evidence test; after its accepted point is restored it waits while the
    second model moves. Only the second model takes carried and cold solves, just as if it had been fitted alone.
    A raw snapshot with the same values is not the returned point: identity is required as well as hyperparameters,
    so the reuse cannot silently choose another basin or certify an arbitrary restored candidate."""
    from sv_pgs.scale_mixture import MixtureHyperparameters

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


def test_a_solve_that_does_not_end_is_refused_and_takes_no_other_model_with_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A solve gets what is left of its model's allowance, the first one ``SOLVE_PASSES`` sweeps. The model that is still moving then has no
    fixed point there; the other one has its own."""
    from sv_pgs import full_data_fit

    oracle_of, starts, _statistics, _prior = _two_trait_oracle(tmp_path)
    oracle, elbo = oracle_of([0, 1]), full_data_fit._FullDataMeanField._elbo
    rising = [0.0]

    def endless(self, model, *sweep):
        value, rounding = elbo(self, model, *sweep)
        rising[0] += float(model == 0)
        return value + 1e6 * rising[0] * (model == 0), rounding

    monkeypatch.setattr(full_data_fit._FullDataMeanField, "_elbo", endless)
    monkeypatch.setattr(full_data_fit, "SOLVE_PASSES", 200)
    points = oracle(list(starts))
    assert points[0] is None and points[1] is not None
    assert oracle.model_passes[0] == 200 and oracle.model_passes[1] < 200
    assert oracle.refusals == ["FloatingPointError: model 0: no fixed point in 200 sweeps, all that this solve had"]
    oracle.pass_allowance = np.array([250, 250])
    assert oracle(list(starts))[0] is None and oracle.model_passes[0] == 250


def test_a_cold_solve_known_to_need_more_than_its_budget_is_not_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """A cold solve gets the carried solve's count of passes, so where the cold start is known to need more it could
    only be abandoned at that count (``_FullDataMeanField._solved``): it is not run, and the call returns what an oracle
    running every cold solve returns, bit for bit, where that cold solve does not win. The need is the first call's
    passes (that solve starts at the cold start), measured again by every cold solve that runs (one more than it used
    where it was abandoned), and the model's 1st, 2nd, 4th, ... budgeted cold solves run whatever their need."""
    from sv_pgs.full_data_fit import _PassBudget
    from sv_pgs.scale_mixture import MixtureHyperparameters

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
    # Every solve has its line, also one stopped at its budget.
    written = re.findall(r"timing: mean_field_solve .* outcome=(\w+)", "".join(capsys.readouterr()))
    outcomes = [outcome for values in solves.values() for _budget, _passes, outcome, _elbo in values]
    assert sorted(written) == sorted({"abandoned": "stopped"}.get(outcome, outcome) for outcome in outcomes)
    np.testing.assert_array_equal(skipping.mean, running.mean)
    np.testing.assert_array_equal(skipping.variance, running.variance)
    np.testing.assert_array_equal(skipping.residual[0], running.residual[0])
    assert skipping.elbo[0] == running.elbo[0] and skipping.noise[0] == running.noise[0]


def test_the_mode_mixture_searches_its_whole_budget_of_orders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The two-trait mixture tries each order once in sequence, even after an order moves nothing, and each model's weights are a probability vector over
    its own modes at every place. Its orders' sweeps and one read for the weights are its only reads of the store."""
    from sv_pgs.full_data_fit import MODE_ORDERS, _FullDataMeanField, _mode_mixture

    oracle_of, starts, statistics, prior = _two_trait_oracle(tmp_path)
    initialize, solved = _FullDataMeanField.__init__, _FullDataMeanField._solved
    orders: list[int] = []
    solving: list[list[int]] = []

    def recording(self, *arguments, **keywords):
        if keywords.get("order_seed") is not None:
            orders.append(int(keywords["order_seed"]))
        initialize(self, *arguments, **keywords)

    def counted(self, hyperparameters, models):
        solving.append(list(models))
        return solved(self, hyperparameters, models)

    main = oracle_of([0, 1])
    assert all(point is not None for point in main(list(starts)))
    monkeypatch.setattr(_FullDataMeanField, "__init__", recording)
    monkeypatch.setattr(_FullDataMeanField, "_solved", counted)
    monkeypatch.setattr(_FullDataMeanField, "_image", lambda self, *arguments: pytest.fail("the mixture read the store to compare modes"))
    mixture = _mode_mixture(main, main.gaussian, statistics, prior, DRAWS, 1 << 22, 13, tuple(starts))
    assert orders == list(range(1, MODE_ORDERS + 1)) and solving == [[0, 1]] * MODE_ORDERS
    for model in range(2):
        count, weights = int(mixture.counts[model]), mixture.weights[model]
        np.testing.assert_allclose(weights.sum(axis=0), 1.0, rtol=1e-12)
        assert np.all(weights >= 0.0) and weights.shape[0] == count and mixture.places[model].max() == weights.shape[1] - 1
        assert np.all(np.isfinite(mixture.mean[:, model]))


def _arrays(values) -> list[np.ndarray]:
    return [part for own in values for part in _arrays(own)] if isinstance(values, (list, tuple)) else [np.asarray(values)]


def assert_the_same_mixture(found, expected) -> None:
    """Every number of it, to the bit; its ``averages`` hold the same ones."""
    for field in dataclasses.fields(expected):
        if field.name == "averages":
            continue
        own, other = getattr(found, field.name), getattr(expected, field.name)
        if field.name == "binaries":
            own, other = ([dataclasses.astuple(part) for part in parts if part is not None] for parts in (own, other))
        for left, right in zip(_arrays(own), _arrays(other), strict=True):
            np.testing.assert_array_equal(left, right, err_msg=field.name)


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The reads of the store, each by how many kinds of work it carried."""
    made, read = [], StreamedDualSource.read
    monkeypatch.setattr(StreamedDualSource, "read", lambda self, works: (made.append(len(works)), read(self, works))[1])
    return made


def test_the_orders_beside_each_other_give_the_mixture_they_give_one_after_another(tmp_path: Path, reads: list[int]) -> None:
    """To the bit, whichever order ends first, and in fewer reads of the genotypes."""
    from sv_pgs.full_data_fit import _mode_mixture

    oracle_of, starts, statistics, prior = _two_trait_oracle(tmp_path)
    main = oracle_of([0, 1])
    assert all(point is not None for point in main(list(starts)))
    found, needed = {}, {}
    for beside in (1, 2, DRAWS):
        reads.clear()
        found[beside] = _mode_mixture(main, main.gaussian, statistics, prior, DRAWS, 1 << 22, 13, tuple(starts), beside=beside)
        needed[beside] = len(reads)
    for beside in (2, DRAWS):
        assert_the_same_mixture(found[beside], found[1])
    assert needed[DRAWS] < needed[2] < needed[1] and needed[DRAWS] < 0.5 * needed[1]


class _Unread:
    """A likelihood whose genotypes nobody reads."""

    source = DenseDualSource(np.zeros((1, 1)), [(0, 1)])

    def on(self, _source) -> _Unread:
        return self


def _searched(monkeypatch: pytest.MonkeyPatch, oracle, **search) -> tuple:
    """``_mode_mixture`` of ``oracle`` with ``search`` at the fitted level alone, and each model's components as they were handed to be weighed."""
    from sv_pgs import full_data_fit

    monkeypatch.setattr(full_data_fit, "LEVELS", (0.0,))
    weighed = []

    def average(main, model, _fitted, priors, _resolution):
        held, = (one.held for one in priors)
        weighed.append([(float(component.image[0]), component.elbo) for component in held.components])
        weights = np.full((len(held.components), 1), 1.0 / len(held.components))
        return full_data_fit._Average(priors, main.mean[:, model], held.laws, weights, np.zeros(1, dtype=np.int64), 1.0, None, 1.0, None), None

    monkeypatch.setattr(full_data_fit, "_average", average)
    return full_data_fit._mode_mixture(oracle, _Unread(), None, None, search.pop("draws"), 1 << 22, 13, (SimpleNamespace(coefficients=None),) * 2, **search), weighed


class _TwoModels:
    """An oracle of two models with one member each, whose solves end where a subclass says (``ends``: its means and evidences, or None)."""

    model_count = 2

    def __init__(self, *arguments, order_seed=None, start_mean=None, **keywords):
        self.order_seed = order_seed
        self.mean = np.zeros((1, 2)) if start_mean is None else start_mean.copy()
        self.residual = self._cold_residual = list(-self.mean.T)
        self.member_squares, self.noise = np.ones((1, 2)), np.ones(2)
        self.elbo, self.mean_move, self.noise_gain, self.effective = np.zeros(2), np.zeros(2), np.zeros(2), np.ones(2)
        self.unresolved = np.zeros(2, dtype=np.int64)
        self.sites = [None, None]
        self._panel_grams = {}
        self.shift = self.mean.copy()

    def _solved(self, hyperparameters, solving):
        self.calls.append((self.order_seed, list(solving)))
        ended = self.ends()
        if ended is None:
            self.unresolved[solving] = 1
            return {}
        self.mean[0], self.elbo[:] = ended
        self.shift, self.residual = self.mean.copy(), list(-self.mean.T)
        return dict.fromkeys(solving)

    def _sync(self):
        pass

    def _predictor(self, residual, model):
        return -residual

    def _in_metric(self, image, models):
        return image


def test_the_mode_mixture_holds_each_mode_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two solves of one mode, each 1/(2K) nats short of it, are up to ||Xp d||^2 / sigma^2 = 4/K apart: they are one component, the one of the higher
    evidence, but for the main fixed point, which stays. A refused order is counted."""
    ends = [((2.0, 0.0), (1.0, 5.0)), None, ((2.1, 9.0), (3.0, 0.0)), ((9.0, 0.1), (0.0, 7.0))]

    class Oracle(_TwoModels):
        calls = []

        def ends(self):
            return ends[self.order_seed - 1]

    mixture, weighed = _searched(monkeypatch, Oracle(), draws=16, orders=4)
    assert Oracle.calls == [(order, [0, 1]) for order in range(1, 5)]
    assert weighed == [[(0.0, 0.0), (2.1, 3.0), (9.0, 0.0)], [(0.0, 0.0), (9.0, 0.0)]]
    assert mixture.counts.tolist() == [3, 2] and mixture.unresolved.tolist() == [1, 1]
    # Each model's laws are its own solutions', in their order, and the better of two that repeat each other is the one there.
    for (shift, omega), modes in zip(mixture.components, ([0.0, 2.1, 9.0], [0.0, 9.0]), strict=True):
        assert shift.tolist() == [[mode] for mode in np.float32(modes)] and omega.tolist() == [[1.0]] * len(modes)


def test_a_search_solves_every_start_before_its_orders(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each start is solved from its own mean, whatever became of the one before it, and held once per distinct mode at its highest
    evidence; then the orders run. Model 1 has one start, so the others are model 0's alone."""
    from sv_pgs.full_data_fit import MixtureStart

    # Where each start of model 0 ends, and its evidence there: two at one new mode, one refused, one back at the main fixed point.
    ends = {2.0: (4.0, -1.0), 4.0: (4.0, 1.0), 6.0: None, 8.0: (0.0, 0.0), 0.0: (0.0, 0.0)}

    class Oracle(_TwoModels):
        calls = []

        def ends(self):
            ended = ends[float(self.mean[0, 0])]
            return None if ended is None else ((ended[0], 0.0), (ended[1], 0.0))

    starts = [mean for mean in ends if mean]
    start = MixtureStart(
        means=tuple(np.array([[mean, 0.0]]) for mean in starts), noises=tuple(np.ones(2) for _mean in starts), levels=(0.0,) * len(starts), counts=np.array([len(starts), 1]),
    )
    mixture, weighed = _searched(monkeypatch, Oracle(), draws=2, start=start, orders=1)
    assert Oracle.calls == [(None, [0, 1]), (None, [0]), (None, [0]), (None, [0]), (1, [0, 1])]
    assert weighed == [[(0.0, 0.0), (4.0, 1.0)], [(0.0, 0.0)]]
    np.testing.assert_array_equal(mixture.unresolved, [1, 0])


def test_the_orders_take_the_levels_in_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Order 1 is solved at the fitted prior, the next ones at each other level, and so on; two that end alike are one solution only at the same level. A saved
    start is solved at its own level, whose evidence it is counted for as well."""
    from sv_pgs import full_data_fit
    from sv_pgs.full_data_fit import LEVELS, MixtureStart

    @dataclasses.dataclass
    class Prior:
        log_variance_offset: np.ndarray

    class Oracle(_TwoModels):
        calls = []

        def __init__(self, *arguments, **keywords):
            super().__init__(*arguments, **keywords)
            self.level = float(arguments[2].log_variance_offset[0]) - 3.0 if arguments else 0.0

        def ends(self):
            at.append((self.order_seed, self.level))
            return (3.0, 0.0), (1.0 + (self.order_seed or 0), 0.0)

    at, seen = [], []

    def over_levels(main, model, coefficients, held):
        seen.append({level: ([component.elbo for component in own.components], own.ended) for level, own in held.items()})
        return [full_data_fit._Prior(coefficients, 0.0, 1.0, held[0.0])]

    monkeypatch.setattr(full_data_fit, "_over_levels", over_levels)
    monkeypatch.setattr(full_data_fit, "_average", lambda main, model, _fitted, priors, _resolution: (full_data_fit._Average(
        priors, main.mean[:, model], priors[0].held.laws, np.ones((1, 1)), np.zeros(1, dtype=np.int64), 1.0, None, 1.0, None,
    ), None))
    start = MixtureStart(means=(np.ones((1, 2)),), noises=(np.ones(2),), levels=(LEVELS[2] + 1e-9,), counts=np.array([1, 1]))
    full_data_fit._mode_mixture(Oracle(), _Unread(), None, Prior(np.full(1, 3.0)), 16, 1 << 22, 13, (SimpleNamespace(coefficients=None),) * 2, start=start, orders=7)
    assert [order for order, _level in at] == [None, *range(1, 8)]
    np.testing.assert_allclose([level for _order, level in at], [LEVELS[2], *LEVELS, *LEVELS[:2]], atol=1e-12)
    # Model 0's orders all end at 3, away from the main fixed point, which model 1's repeat at the fitted level.
    first, second = seen
    assert first == {0.0: ([0.0, 7.0], [1, 1]), LEVELS[2]: ([4.0], [0, 0]), LEVELS[1]: ([8.0], [0, 0]), LEVELS[3]: ([5.0], [0]), LEVELS[4]: ([6.0], [0])}
    assert second[0.0] == ([0.0], [0, 0]) and second.keys() == first.keys()


def test_a_level_s_share_is_its_starts_mean_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mean of exp(ELBO + T) over the starts, whichever solutions they ended in; one that no start ended in has no say, a saddle counts by its ELBO, and a level
    with next to nothing is left out."""
    from sv_pgs import full_data_fit
    from sv_pgs.full_data_fit import _Component, _Held, _over_levels
    from sv_pgs.linked_effects import LinkedEffects

    def held(ended: list[int], *solutions: tuple[float, float]) -> _Held:
        """Solutions of these ELBOs, the variance of each one's member T here."""
        parts = [
            _Component(np.full(1, term, dtype=np.float32), np.ones(1, dtype=np.float32), np.zeros(1), elbo, 0.0, 0.0, 1.0, 1.0) for elbo, term in solutions
        ]
        own = _Held(parts[0], len(parts))
        for index, part in enumerate(parts[1:], 1):
            own.put(index, part)
        own.ended = ended
        return own

    asked = []

    def law_moments(_coefficients, _omega, shift, _wanted, prior):
        asked.append(prior)
        return np.asarray(shift, dtype=np.float64)[None]

    monkeypatch.setattr(full_data_fit, "cohort_links", lambda *_arguments: None)
    monkeypatch.setattr(
        full_data_fit, "linked_effects", lambda _links, shares, _weights, _tolerance: LinkedEffects(np.nan, 1) if shares[0] == 9.0 else LinkedEffects(float(shares[0])),
    )
    monkeypatch.setattr(full_data_fit, "_at_level", lambda _prior, level: level)
    main = SimpleNamespace(
        gaussian=_Unread(), draw_count=64, pieces=None, ties=SimpleNamespace(group=None), group_squares=np.ones((1, 1)), sample_count=10,
        covariate_rank=np.array([1]), weights=np.ones((10, 1)), prior=None, _law_moments=law_moments,
    )
    levels = {
        0.0: held([1, 1, 2], (50.0, 1.0), (2.0, 1.0), (1.0, 0.5)),
        -0.7: held([0], (3.0, 0.25)),
        0.7: held([0, 1], (2.0, 9.0), (2.5, 0.5)),
        1.4: held([0], (-20.0, 1.0)),
    }
    priors = _over_levels(main, 0, "fitted", levels)
    masses = np.array([(2.0 * np.exp(3.0) + np.exp(1.5)) / 3.0, np.exp(3.25), (np.exp(2.0) + np.exp(3.0)) / 2.0])
    assert [one.log_factor for one in priors] == [0.0, -0.7, 0.7] and all(one.held is levels[one.log_factor] and one.coefficients == "fitted" for one in priors)
    np.testing.assert_allclose([one.share for one in priors], masses / masses.sum(), rtol=1e-12)
    assert asked == [0.0, 0.0, -0.7, 0.7, 0.7, 1.4]


def test_every_component_is_a_fixed_point_at_its_level(tmp_path: Path) -> None:
    """Ten orders of two measured traits: each solution's laws are those of the fitted prior with its level on the log variances, the average's mean is the levels' by
    their shares, and a level has a share like the evidence says whichever trait stands beside it."""
    from sv_pgs.full_data_fit import LEVELS, _at_level, _mode_mixture

    oracle_of, starts, statistics, prior = _two_trait_oracle(tmp_path, missing=9)
    main = oracle_of([0, 1])
    assert all(point is not None for point in main(list(starts)))
    mixture = _mode_mixture(main, main.gaussian, statistics, prior, DRAWS, 1 << 22, 13, tuple(starts), orders=10)
    for model in range(2):
        several, average = mixture.priors[model], mixture.averages[model]
        assert set(factor for _coefficients, factor in several.laws) <= set(LEVELS) and len(several.laws) > 1
        np.testing.assert_allclose(several.shares.sum(), 1.0, rtol=1e-12)
        expected = np.zeros(prior.variant_count)
        for number, one in enumerate(average.priors):
            rows, at_level = np.flatnonzero(several.owner == number), _at_level(prior, one.log_factor)
            shift, omega = (np.asarray(part, dtype=np.float64)[rows] for part in mixture.components[model])
            means = np.stack([main._law_moments(starts[model].coefficients, own, moved, ("mean",), at_level)[0] for own, moved in zip(omega, shift)])
            expected += one.share * np.einsum("cj,cj->j", mixture.weights[model][rows][:, mixture.places[model][number]], means)
            for mean, moved, own in zip(means, shift, omega):
                # h_j = x_j'(y - X m) / sigma^2 + omega_j m_j at a fixed point.
                noise = float(np.median(main.member_squares[:, model] / own))
                left = main.projected_targets[model] - main._image(mean[:, None], model)[:, 0]
                again = main._image(np.eye(prior.variant_count), model).T @ left / noise + own * mean
                assert np.max(np.abs(again - moved) / np.sqrt(own)) < 0.2
        np.testing.assert_allclose(mixture.mean[:, model], expected, rtol=1e-4, atol=1e-6)


def test_a_group_s_mode_mixture_is_each_model_s_own(tmp_path: Path) -> None:
    """The mode mixture of a group's oracle gives each model the mixture it gets alone: its own components, places and
    weights after all orders."""
    from sv_pgs.full_data_fit import _mode_mixture

    oracle_of, starts, statistics, prior = _two_trait_oracle(tmp_path)

    def mixture(columns: list[int]):
        oracle = oracle_of(columns)
        assert all(point is not None for point in oracle([starts[column] for column in columns]))
        return _mode_mixture(oracle, oracle.gaussian, statistics, prior, DRAWS, 1 << 22, 13, tuple(starts[column] for column in columns))

    together = mixture([0, 1])
    for column in range(2):
        alone = mixture([column])
        count = int(alone.counts[0])
        assert together.counts[column] == count
        np.testing.assert_allclose(together.weights[column], alone.weights[0], rtol=1e-9, atol=1e-11)
        np.testing.assert_array_equal(together.places[column], alone.places[0])
        np.testing.assert_allclose(together.mean[:, column], alone.mean[:, 0], rtol=1e-10, atol=1e-12)
        assert together.unresolved[column] == alone.unresolved[0]


def test_a_quadratic_failure_returns_a_scored_uncertified_fit_from_the_prior(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A linear algebra failure after the first fixed point keeps the best state and records the failure.
    A continuation leaves its caller the earlier fit, as for no certified progress."""
    from sv_pgs import full_data_fit

    fit = trait_problem(tmp_path, 7).fit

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


@pytest.mark.parametrize("place", [1, 2])
def test_a_trial_whose_curvature_has_no_room_ends_the_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, place: int) -> None:
    """At the search's first place as at a later one, which a fit could go on without: its result would then hang on the memory that was free."""
    from sv_pgs.memory_broker import TooLittleMemory
    from sv_pgs.prior_search import fit_hyperparameters

    oracle_of, starts, _statistics, prior = _two_trait_oracle(tmp_path)
    oracle, places = oracle_of([0, 1]), []
    form = oracle._inverse_form

    def formed(right, split, omega, noise, model, metric, tolerance):
        if model == 1 and not any(np.array_equal(split.group_precision, seen) for seen in places):
            places.append(split.group_precision.copy())
        if len(places) == place:
            raise MemoryError("the curvature solve's blocks needs 90.000 GB")
        return form(right, split, omega, noise, model, metric, tolerance)

    monkeypatch.setattr(oracle, "_inverse_form", formed)
    with pytest.raises(TooLittleMemory, match="90.000 GB.*What would fit"):
        fit_hyperparameters(prior, starts[:2], oracle, 1 << 26, 0.5 / DRAWS)
    assert len(places) == place and not oracle.refusals


def test_a_state_without_a_curvature_is_not_the_best_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A trial of a higher ELBO is the best state only while its curvature can be solved: where it has no solution, the best state is
    the one before it, where ``restore_best`` goes back to."""
    from sv_pgs.prior_curvature import NoResponse
    from sv_pgs.scale_mixture import MixtureHyperparameters

    oracle_of, starts, _statistics, _prior = _two_trait_oracle(tmp_path)
    oracle = oracle_of([0])
    change = np.random.default_rng(1).standard_normal((oracle.mean.shape[0], 1))
    moves = DenseMoves(change, change)
    (point,) = oracle(starts[:1])
    point.curvature(moves, 1, 1e-3)
    first = oracle.best[0]
    first[0].elbo = -np.inf
    (point,) = oracle([MixtureHyperparameters(coefficients=starts[0].coefficients * 0.9, log_smoothing=starts[0].log_smoothing.copy())])
    assert oracle.best[0][0] is oracle._at[0] is not first[0]

    def singular(*_arguments, **_named):
        raise np.linalg.LinAlgError("singular (the test's)")

    monkeypatch.setattr(oracle, "_inverse_form", singular)
    with pytest.raises(NoResponse):
        point.curvature(moves, 1, 1e-3)
    assert oracle.best[0] is first and first[1] is starts[0]


def test_the_reads_a_solve_spares_are_the_dense_design_s(tmp_path: Path) -> None:
    """Against the standardized training codes X and least squares: ||Xp d||^2 from the residuals a solve starts and ends with,
    and the covariates' coefficients of y - X m, each over the trait's own people."""
    from sv_pgs.dosage_store import DosageStore

    missing = 40
    oracle_of, starts, statistics, _prior = _two_trait_oracle(tmp_path, missing=missing)
    oracle = oracle_of([0, 1])
    store = DosageStore.open(tmp_path / "store")
    signed = store.read_codes(0, store.n_variants)[statistics.active_rows, :TRAINING].astype(np.float64) - 127.0
    codes = ((signed - statistics.means[:, None]) / statistics.scales[:, None]).T
    covariates, targets = (np.asarray(values)[:TRAINING] for values in (oracle.gaussian.covariates, oracle.gaussian.targets))
    assert list(oracle._solved(starts, [0, 1])) == [0, 1], oracle.refusals
    for model, first in enumerate((0, missing)):
        own, design = covariates[first:], codes[first:]
        dense = float(np.sum(((design - own @ np.linalg.lstsq(own, design, rcond=None)[0]) @ oracle.mean[:, model]) ** 2))
        assert dense > 1.0
        image = oracle._in_metric(oracle._predictor(oracle.residual[model], model)[:, None], [model])
        np.testing.assert_allclose(np.sum(np.square(image)), dense, rtol=1e-6)
        alpha = np.linalg.lstsq(own, targets[first:, model] - design @ oracle.mean[:, model], rcond=None)[0]
        np.testing.assert_allclose(oracle.covariate_coefficients(model), alpha, rtol=1e-8, atol=1e-10)
