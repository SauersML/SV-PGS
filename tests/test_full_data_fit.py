"""Stage 2 end to end: a dosage store, Stage 0, empirical Bayes from the prior, and scoring held-out samples.

A correctness test of the wiring on synthetic data, not an accuracy claim (accuracy comes from
benchmarks/): the fit must be certified, its in-sample predictor must equal what the scorer computes from the store,
and its held-out scores must carry the simulated signal.
"""
from __future__ import annotations

import dataclasses
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sv_pgs.config import TraitType
from sv_pgs.dual_solve import DualGaussian, StreamedDualSource
from sv_pgs.fast_scoring import ScoringPlan, score_genetic
from sv_pgs.full_data_fit import covariate_residual_variance, moment_starts, scoring_models, stage0_lattice
from sv_pgs.scale_mixture import scale_mixture_prior
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from tests.budgets import cpu_budget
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
    assert certificate.budget_unresolved[0] == 0
    assert certificate.mean_move[0] <= certificate.draw_tolerance[0]
    assert certificate.noise_gain[0] <= 0.5 / DRAWS
    from sv_pgs.full_data_fit import state_digest

    parts = [fit.member_mean[:, 0], fit.hyperparameters[0].coefficients, np.atleast_1d(fit.hyperparameters[0].log_smoothing),
             np.array([float(fit.noise_variance[0])])]
    parts += [fit.covariate_coefficients[:, 0], fit.posteriors[0].variance, fit.posteriors[0].draws]
    np.testing.assert_array_equal(certificate.state_digest[0], state_digest(parts))
    assert not np.array_equal(certificate.state_digest[0], state_digest([fit.member_mean[:, 0] * 2.0, *parts[1:]]))
    scoring = scoring_models(fit, problem.statistics, [TraitType.QUANTITATIVE], seed=12)
    # The draws are held once: what is scored are the states that the chains left.
    draws = fit.posteriors[0].draws
    assert draws.shape == (problem.prior.variant_count, DRAWS) and draws.dtype == np.float32 and np.shares_memory(scoring[0].posterior_draws.effects, draws)
    scores = score_genetic(problem.store, ScoringPlan.from_models(scoring), cpu_budget())
    # The scorer's in-sample genetic score is q's own X m, read back from the store (the Gaussian mean at q's
    # sites is m only to its solve's bound, so it is not the reference here).
    np.testing.assert_allclose(scores.means[:TRAINING, 0], problem.standardized()[:TRAINING] @ fit.member_mean[:, 0], rtol=1e-8, atol=1e-8)
    assert np.corrcoef(scores.means[TRAINING:, 0], problem.genetic[TRAINING:])[0, 1] > 0.5
    assert np.all(scores.variances[TRAINING:, 0] > 0.0)


def test_a_measured_traits_noise_and_mean_are_those_of_its_draws(tmp_path: Path) -> None:
    """Given the effects, the noise variance is ||y - X beta||^2 over a chi-square with the residual dimension's degrees, everything projected off the covariates; and the
    draws scatter about the mean that is scored."""
    problem = trait_problem(tmp_path, 7)
    fit = problem.fit()
    assert fit.certificate.sampled[0] and 0.0 < fit.certificate.chains_error[0] < 0.1
    posterior, basis = fit.posteriors[0], np.linalg.qr(problem.covariates[:TRAINING])[0]
    project = lambda values: values - basis @ (basis.T @ values)
    columns, targets = project(problem.standardized()[:TRAINING]), project(problem.targets[:TRAINING, None])
    scores = columns @ posterior.draws
    noises = np.sum(np.square(targets - scores), axis=0) / (TRAINING - basis.shape[1] - 2)
    assert abs(fit.noise_variance[0] - noises.mean()) < 4.0 * noises.mean() * np.sqrt(2.0 / TRAINING)
    centre, spread = columns @ fit.member_mean[:, 0], scores.std(axis=1, ddof=1)
    away = (scores.mean(axis=1) - centre) / (spread / np.sqrt(DRAWS))
    assert np.sqrt(np.mean(np.square(away))) < 2.5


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

    # The empirical Bayes' oracle, the first with an allowance (one variance for every effect has the next), the calls it takes once spent,
    # the passes of those that solved, and the highest ELBO so far.
    oracles: list[_FullDataMeanField] = []
    highest = [-np.inf]
    refused_calls = [0]
    solved_after: list[int] = []
    call = _FullDataMeanField.__call__

    def counted(self, hyperparameters):
        if self.pass_allowance is not None and not oracles:
            oracles.append(self)
        if not oracles or self is not oracles[0]:
            return call(self, hyperparameters)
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
    (oracle,) = oracles
    assert not oracle.allowance_spent[0]
    spent = int(oracle.model_passes[0])
    oracles.clear()
    allowance = spent // 2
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
    assert float(oracle.elbo[0]) >= highest[0] - 0.5 / DRAWS
    assert np.corrcoef(ended.member_mean[:, 0], unbounded.member_mean[:, 0])[0, 1] > 0.5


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
    scoring = scoring_models(fit, problem.statistics, [TraitType.QUANTITATIVE], seed=12)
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
    starts = [initial_hyperparameters(prior, moment.mean_variance) for moment in moment_starts(statistics, prior.log_variance_offset)]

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


def _expected(prior, old, new, omega, shift, precision) -> tuple[float, float]:
    """What ``FixedPoint.rise`` says of a quantitative trait, from dense arrays, and how far the evidence rises at least: its value with every
    effect at its moved law, none giving way. ``precision`` is Xp'Xp / sigma^2."""
    (before, mean, _), (after, target, variance) = (law_at(prior, hyperparameters, omega, shift) for hyperparameters in (old, new))
    move = target - mean
    together = float(move @ (precision - np.diag(np.diag(precision))) @ move)
    alone = float(np.sum(move**2 / variance))
    gives = alone / (alone + together) if together > 0.0 else 1.0
    return after - before - 0.5 * together * gives, after - before - 0.5 * together


def test_the_expected_rise_is_the_dense_one_and_has_the_evidence_s_slope(tmp_path: Path) -> None:
    """``FixedPoint.rise`` for moves of the prior of many lengths, against the dense formula, and against the solved evidence: they have the
    same slope, so a tenth of a short step leaves about a hundredth of what parts them. However long the move, the evidence solved there is at
    least what the moved laws give; it can rise where a fall is expected."""
    oracle_of, starts, _statistics, prior = _two_trait_oracle(tmp_path)
    oracle, generator = oracle_of([0]), np.random.default_rng(11)
    oracle.draw_count = 1 << 30  # solved to the last digits, so that the differences are of the evidence
    (point,) = oracle(starts[:1])
    evidence = float(oracle.elbo[0])
    members = np.eye(prior.variant_count)
    image = oracle._image(members, 0)
    precision = image.T @ image / float(oracle.noise[0])
    for _ in range(6):
        way = generator.standard_normal(prior.coefficient_size)
        parted = []
        for length in (0.03, 0.3, 30.0):
            moved = replace(starts[0], coefficients=starts[0].coefficients + length * way / np.linalg.norm(way))
            passes, expected = oracle.passes, point.rise(moved)
            assert oracle.passes == passes + 1  # one product, no solve
            dense, least = _expected(prior, starts[0], moved, point.cavity.precision, point.cavity.shift, precision)
            np.testing.assert_allclose(expected, dense, rtol=1e-6, atol=1e-6)
            point.restore()
            assert None not in oracle([moved])
            rose = float(oracle.elbo[0]) - evidence
            assert rose >= least - 1e-6, (length, rose, expected, least)
            parted.append(abs(rose - expected))
            point.restore()
        assert parted[0] <= 0.03 * parted[1] + 1e-6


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
    moments = np.array([moment.mean_variance for moment in moment_starts(statistics, prior.log_variance_offset)])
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
        np.testing.assert_allclose(together.averages[column].weights, alone.averages[0].weights, rtol=1e-6, atol=1e-9)
        np.testing.assert_array_equal(together.averages[column].place, alone.averages[0].place)
        np.testing.assert_allclose(together.mean[:, column], alone.mean[:, 0], rtol=1e-6, atol=1e-9)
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
