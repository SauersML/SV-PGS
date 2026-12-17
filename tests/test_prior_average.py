"""What a fit is averaged over (``prior_average``) and the average of a yes/no trait over its fitted prior and one variance
(``full_data_fit._average_priors``). Synthetic data only: machinery checks, never accuracy."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit

from sv_pgs import full_data_fit
from sv_pgs.binary_likelihood import BernoulliSites
from sv_pgs.dual_solve import DualGaussian, StreamedDualSource
from sv_pgs.full_data_fit import (
    AveragedPriors, _Average, _average, _average_priors, _Component, _FullDataMeanField, _law_priors, _mixed, _mode_mixture, _Peak, _Prior, fit_empirical_bayes, moment_starts,
    stage0_lattice,
)
from sv_pgs.model_acceptance import SIZE_OPEN
from sv_pgs.prior_average import LOGISTIC_VARIANCE, VALUE_SPACINGS, _prior_masses, expected_heritability, heritability_prior, variance_walk
from sv_pgs.scale_mixture_ep import (
    class_log_density,
    fit_place,
    initial_hyperparameters,
    log_normal_hyperparameters,
    log_scale,
    scale_mixture_prior,
)
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from tests.budgets import cpu_budget
from tests.stores import DRAWS, SAMPLES, TRAINING, WORKSPACE_BYTES, all_codes, training_statistics, trait_store


def test_a_prior_expects_the_heritability_its_draws_have_not_that_of_its_mean_variance() -> None:
    """The mean of W / (W + s) over draws of W = sum_j beta_j^2 from the prior. For one variance and many effects that is V / (V + s) at the
    mean V of W; for a density with a heavy tail it is far below."""
    generator = np.random.default_rng(5)
    nodes = np.linspace(-16.0, 12.0, 57)
    for count, centre, width in ((4_000, -8.0, 0.5), (60, -6.0, 3.0), (60, -3.0, 3.0)):
        offsets = generator.uniform(-1.0, 1.0, count)
        prior = scale_mixture_prior(
            class_index=np.arange(count) % 2, log_variance_offset=offsets, annotation_design=np.zeros((count, 0)), annotation_groups=(), nodes=nodes,
            floor=nodes[0], top=nodes[-1],
        )
        coefficients = log_normal_hyperparameters(prior, centre, width).coefficients
        density = np.exp(class_log_density(prior, coefficients)[0])
        for noise in (0.3, 2.0):
            draws = np.array([
                np.sum(np.exp(offsets + generator.choice(nodes, size=count, p=density / density.sum())) * np.square(generator.standard_normal(count)))
                for _draw in range(4_000)
            ])
            ratio = draws / (draws + noise)
            found = 1.0 / (1.0 + np.exp(-expected_heritability(prior, coefficients)(-np.log(noise))))
            mean = float(np.sum(np.exp(offsets)) * (density @ np.exp(nodes)))
            assert abs(found - ratio.mean()) < 4.0 * ratio.std() / np.sqrt(draws.size) + 0.002
            if width < 1.0:
                assert found == pytest.approx(mean / (mean + noise), abs=0.01)
            else:
                # Its odds, since both are close to 1 where the variance is far above the noise.
                assert found / (1.0 - found) < 0.5 * mean / noise


@pytest.mark.parametrize("count, square", [(20, 0.9), (20, 1.4), (200, 0.9), (200, 1.5), (5_000, 3.0), (200_000, 0.999), (200_000, 1.004), (2_000_000, 1.003)])
def test_the_average_over_the_variance_is_the_exact_one_of_normal_means(count: int, square: float) -> None:
    """``count`` observations y_j ~ N(0, V + 1) with a mean square of ``square``: the evidence of h = V / (V + 1) is
    (1 - h)^(count / 2) exp(count square h / 2), and the average of h over the prior, and the evidence of that prior, are known to any
    accuracy. A fit at the best single h says 0 where ``square`` is at most 1. With many observations a tiny h is settled, and all of the
    posterior lies on little of the prior."""

    def evidence(h):
        return 0.5 * count * (np.log1p(-h) + square * h)

    best = max(1.0 - 1.0 / square, 1e-6)
    fitted = best / (1.0 - best)

    def answer(at: float) -> tuple[float, float]:
        variance = fitted * np.exp(at)
        return float(evidence(variance / (variance + 1.0))), float(np.log(variance))

    tolerance, step = 0.5 / 64, 1.3
    first = step
    while heritability_prior(answer(first)[1]) <= tolerance:
        first += step
    walk = variance_walk(answer(0.0), -40.0, first, step, tolerance)
    asked = [next(walk)]
    while True:
        try:
            asked.append(walk.send(answer(asked[-1])))
        except StopIteration as ended:
            masses = ended.value
            break
    assert set(asked) | {0.0} == set(masses)
    total = float(np.logaddexp.reduce(list(masses.values())))
    log_odds = np.linspace(-30.0, 15.0, 20_001)
    fine = 1.0 / (1.0 + np.exp(-log_odds))
    weights = np.exp(evidence(fine) - evidence(fine).max()) * np.gradient([heritability_prior(value) for value in log_odds])
    exact = float(weights @ fine / weights.sum())
    spread = float(np.sqrt(weights @ np.square(fine - exact) / weights.sum()))
    assert sum(np.exp(mass - total) / (1.0 + np.exp(-answer(at)[1])) for at, mass in masses.items()) == pytest.approx(exact, abs=0.5 * spread)
    # What two priors are weighed by. A solved variance's evidence counts for all of the prior it stands for, a step wide in the log odds, so where the
    # evidence is narrower than a step the sum is above the integral by their ratio, a normal density's of the same spread. That's common to the
    # priors compared, but for how much narrower one's evidence is than the other's.
    narrow = float(np.sqrt(weights @ np.square(log_odds - weights @ log_odds / weights.sum()) / weights.sum()))
    excess = max(0.0, float(np.log(step / (np.sqrt(2.0 * np.pi) * narrow))))
    assert -0.5 <= total - float(np.log(weights.sum()) + evidence(fine).max()) <= excess + 0.5
    assert len(asked) <= 20


class _Stub:
    """An oracle with three modes, the effect of one of three variants each, whose evidence falls by half a nat from one to the next and with the
    square of the log factor. Away from the fitted variance the third becomes the second."""

    model_count, draw_count, working_bytes, gaussian = 1, 64, 1 << 20, None
    asked: list[float] = []
    sweeps = 1

    def __init__(self, *_arguments, start_mean=np.eye(3)[:, :1], sites=None):
        self.prior, self.start = _Stub.given, start_mean
        self.sites, self.weights = [SimpleNamespace(weights=np.ones(3))], np.ones((3, 1))
        self.noise, self.log_shift, self.mean_move, self.noise_gain, self.effective = np.ones(1), np.zeros(1), np.zeros(1), np.zeros(1), np.ones(1)
        self._panel_grams, self.model_passes = {}, np.zeros(1, dtype=np.int64)
        self.member_squares, self.shift = np.ones((3, 1)), np.zeros((3, 1))
        self._cold_state(0)

    @staticmethod
    def evidence(mode: int, at: float) -> float:
        return -0.25 * at * at - 0.5 * mode

    _less_penalty = full_data_fit._FullDataMeanField._less_penalty

    def _predictor(self, residual, _model):
        return -residual

    def _cold_state(self, _model):
        self.mean, self.residual = self.start.copy(), [-self.start[:, 0]]

    def _solved(self, _hyperparameters, solving):
        at, mode = float(self.log_shift[0]), int(np.argmax(self.start[:, 0]))
        self.asked.append(at)
        self.model_passes += self.sweeps
        mode = 1 if mode == 2 and at != 0.0 else mode
        self.mean = np.eye(3)[:, [mode]] * np.exp(0.1 * at)
        self.residual, self.elbo = [-self.mean[:, 0]], np.array([self.evidence(mode, at)])
        return solving

    def _move_square(self, move, _residual_move, _model):
        return float(move @ move)

def _solution(mean: np.ndarray, elbo: float) -> _Component:
    return _Component(mean=mean, shift=np.zeros(3), omega=np.ones(3), predictor=mean, elbo=elbo, mean_move=0.0, noise_gain=0.0, noise=1.0, effective=1.0)


def _one_place(_main, _model, _fitted, priors, _resolution):
    """``_average`` where the genome is one place: under its prior each solution weighs its evidence."""
    solutions, shares = [point for one in priors for point in one.solutions], np.array([one.share for one in priors])
    owner = np.repeat(np.arange(len(priors)), [len(one.solutions) for one in priors])
    weights = np.exp([point.elbo for point in solutions]) * (owner == np.arange(len(priors))[:, None])
    weights = (weights / weights.sum(axis=1, keepdims=True)).T
    means = weights.T @ np.array([point.mean for point in solutions])
    several = AveragedPriors(tuple((one.coefficients, one.log_factor) for one in priors), shares, owner)
    return _Average(solutions, shares @ means, weights, np.tile(np.arange(len(priors))[:, None], (1, 3)), 1.0, None, 1.0, several), means.T


def _plain(solutions: list[_Component]):
    """The mixture of one model's ``solutions`` at its fitted prior."""
    return _mixed([_one_place(None, 0, None, [_Prior(np.zeros(1), 0.0, 1.0, solutions)], 0.0)[0]], np.zeros(1, dtype=np.int64))


def test_the_average_over_the_variance_takes_every_mode_at_every_variance(monkeypatch) -> None:
    """Every component kept weighs as the prior on the heritability and its own evidence say, no mode is counted twice at a variance, and what is left
    out holds no more than the tolerance."""
    nodes = np.arange(-12.0, 3.0, 0.5)
    prior = scale_mixture_prior(
        class_index=np.zeros(3, dtype=np.int64), log_variance_offset=np.zeros(3), annotation_design=np.zeros((3, 0)), annotation_groups=(), nodes=nodes,
        floor=nodes[0], top=nodes[-1],
    )
    hyperparameters = log_normal_hyperparameters(prior, -2.0, 0.5)
    _Stub.given, _Stub.asked = prior, []

    # The modes in another order than their evidence's.
    modes = [1, 0, 2]
    held = [_solution(np.eye(3)[:, mode], _Stub.evidence(mode, 0.0)) for mode in modes]
    monkeypatch.setattr(full_data_fit, "_average", _one_place)
    averaged = _average_priors(_Stub(), None, 13, _plain(held), [0], [_Peak("fitted", [hyperparameters], [held], [None])])

    places = np.array(sorted({0.0, *_Stub.asked}))
    log_odds = np.array([expected_heritability(prior, hyperparameters.coefficients)(at - np.log(LOGISTIC_VARIANCE)) for at in places])
    masses = dict(zip(places.tolist(), _prior_masses(log_odds, VALUE_SPACINGS * 0.5)))
    expected = {(at, mode): masses[at] * np.exp(_Stub.evidence(mode, at)) for at in masses for mode in ((0, 1) if at else (0, 1, 2))}
    found = {}
    average, = averaged.averages
    for weights, number, point in zip(average.weights, average.priors.owner, average.solutions):
        at, mode, weight = average.priors.laws[number][1], int(np.argmax(point.mean)), average.priors.shares[number] * weights[number]
        assert (at, mode) not in found and point.mean[mode] == pytest.approx(np.exp(0.1 * at))
        found[at, mode] = float(weight)
    assert len({at for at, _mode in found}) >= 3
    kept, whole = sum(expected[key] for key in found), sum(expected.values())
    for key, weight in found.items():
        assert weight == pytest.approx(expected[key] / kept, rel=1e-9)
    # Variances below the tolerance aren't solved for the other modes, and the least components go while they hold it together.
    assert 1.0 - kept / whole <= len(places) * 0.5 / 64


def test_an_average_whose_solves_stand_still_ends_and_says_what_it_leaves_out(monkeypatch) -> None:
    """Solves that take all the sweeps of a fit's empirical Bayes between them: the average is over those there were, and names each variance it didn't
    try. With sweeps to spare it tries more of them and has nothing to say."""
    nodes = np.arange(-12.0, 3.0, 0.5)
    prior = scale_mixture_prior(
        class_index=np.zeros(3, dtype=np.int64), log_variance_offset=np.zeros(3), annotation_design=np.zeros((3, 0)), annotation_groups=(), nodes=nodes,
        floor=nodes[0], top=nodes[-1],
    )
    hyperparameters = log_normal_hyperparameters(prior, -2.0, 0.5)
    _Stub.given = prior
    held = [_solution(np.eye(3)[:, 0], _Stub.evidence(0, 0.0))]
    monkeypatch.setattr(full_data_fit, "_average", _one_place)
    tried = []
    for sweeps in (1, full_data_fit.EB_PASSES // 2):
        monkeypatch.setattr(_Stub, "asked", [])
        monkeypatch.setattr(_Stub, "sweeps", sweeps)
        averaged = _average_priors(_Stub(), None, 13, _plain(held), [0], [_Peak("fitted", [hyperparameters], [held], [None])])
        tried.append(len(_Stub.asked))
        left_out = [note for note in averaged.refusals if "are not in the average over them" in note]
        assert bool(left_out) == (sweeps > 1) and averaged.unresolved[0] == len(left_out)
        assert averaged.counts[0] >= 1 and averaged.priors[0].shares.sum() == pytest.approx(1.0) and np.isfinite(averaged.mean).all()
    assert tried[1] == 2 < tried[0]


def test_scores_that_cancel_say_that_the_data_leave_them_open(monkeypatch) -> None:
    """Two priors of nearly the same evidence: with opposite scores they lie further from their average than that is from nothing, with scores of
    one sign they don't."""
    _Stub.given, given = None, SimpleNamespace(coefficients=np.zeros(1))
    monkeypatch.setattr(full_data_fit, "_average", _one_place)
    for other, noted in ((-0.9, True), (0.5, False)):
        held = [_solution(size * np.ones(3), 0.0) for size in (1.0, other)]
        parts = [_Prior(given.coefficients, at, mass, [point]) for at, mass, point in zip((0.0, 0.5), (0.0, -0.1), held)]
        monkeypatch.setattr(full_data_fit, "_over_variances", lambda *_arguments, parts=parts: (parts, []))
        averaged = _average_priors(_Stub(), None, 13, _plain(held[:1]), [0], [_Peak("fitted", [given], [held[:1]], [None])])
        assert averaged.counts[0] == 2
        assert any(note.startswith(f"model 0: {SIZE_OPEN}") for note in averaged.refusals) == noted


def _yes_no_traits(tmp_path: Path):
    """Two yes/no traits on the same training rows, one with a strong score and one of few cases drawn alike for everyone: a function building the
    oracle of either or both, Stage 0's statistics, and the prior."""
    store, covariate, _targets, genetic = trait_store(tmp_path / "store", 7)
    generator = np.random.default_rng(11)
    risks = np.column_stack([expit(-0.5 + 2.0 * genetic / np.std(genetic)), np.full(SAMPLES, 0.12)])
    labels = (generator.random((SAMPLES, 2)) < risks).astype(np.float64)
    mask = np.arange(SAMPLES) < TRAINING
    sites = [BernoulliSites.start(labels[:, trait], mask) for trait in range(2)]
    statistics = training_statistics(store, covariate, np.column_stack([one.response for one in sites]), tmp_path / "ld")
    members = statistics.active_rows.shape[0]
    nodes, floor, top = stage0_lattice(statistics, 0, 1.0 / sites[0].weights[0], np.zeros(members), 0.5 / DRAWS)
    prior = scale_mixture_prior(
        class_index=np.zeros(members, dtype=np.int64), log_variance_offset=np.zeros(members), annotation_design=np.zeros((members, 0)),
        annotation_groups=(), nodes=nodes, floor=floor, top=top,
    )
    covariates = np.column_stack([np.ones(SAMPLES), covariate])
    source = StreamedDualSource(StoreGenotypeBlockSource.from_statistics(all_codes(store), statistics, cpu_budget(), WORKSPACE_BYTES))

    def oracle(columns: list[int], given=prior) -> _FullDataMeanField:
        chosen = [sites[column] for column in columns]
        gaussian = DualGaussian(
            source=source, training=np.tile(mask[:, None].astype(float), (1, len(columns))), targets=np.column_stack([one.response for one in chosen]),
            covariates=covariates, sample_weights=np.column_stack([one.weights for one in chosen]),
        )
        return _FullDataMeanField(gaussian, statistics, given, DRAWS, 1 << 22, 13, np.ones(len(columns)), sites=chosen)

    return oracle, statistics, prior


def _means(average: _Average) -> np.ndarray:
    """Each prior's average effects, priors x members."""
    means = np.array([point.mean for point in average.solutions])
    return np.stack([np.einsum("cj,cj->j", average.weights[:, place], means) for place in average.place])


def test_a_yes_no_trait_s_average_is_its_own_in_a_group_and_never_empty(tmp_path: Path) -> None:
    """A trait with a strong score and one with few cases, whose fitted prior is at no effect, averaged together and each alone: the same mean, weights
    and priors. The weak one scores people where its fitted prior alone has nothing, each component is the fixed point of the prior it is said to have,
    and a scoring model's law gives every component its own."""
    oracle_of, statistics, prior = _yes_no_traits(tmp_path)
    lattice = prior.log_variance_grid
    variances = [moment.mean_variance for moment in moment_starts(statistics, prior)]
    fitted = [initial_hyperparameters(prior, variances[0]), log_normal_hyperparameters(prior, float(lattice[0]), float(lattice[1] - lattice[0]))]

    def average(columns: list[int]):
        main, chosen = oracle_of(columns), [fitted[column] for column in columns]
        assert all(point is not None for point in main(list(chosen)))
        modes = _mode_mixture(main, main.gaussian, statistics, prior, DRAWS, 1 << 22, 13, tuple(chosen), orders=1)

        place = oracle_of(columns)
        places = fit_place(prior, [variances[column] for column in columns], place, 1 << 22, 0.5 / DRAWS)
        peaks = [
            _Peak("fitted", chosen, [one.solutions for one in modes.averages], main.sites),
            _Peak("one variance", places, [[_Component.of(place, model)] for model in range(len(columns))], place.sites),
        ]
        return modes, _average_priors(main, statistics, 13, modes, range(len(columns)), peaks)

    _modes, together = average([0, 1])
    for column in range(2):
        modes, alone = average([column])
        count, several = alone.weights[0].shape[0], (alone.priors[0], together.priors[column])
        np.testing.assert_allclose(together.weights[column].sum(axis=0), 1.0, rtol=1e-12)
        assert together.counts[column] == count and not together.weights[column][count:].any()
        np.testing.assert_allclose(together.weights[column][:count], alone.weights[0], rtol=1e-6, atol=1e-9)
        np.testing.assert_array_equal(together.places[column], alone.places[0])
        np.testing.assert_allclose(together.mean[:, column], alone.mean[:, 0], rtol=1e-6, atol=1e-9)
        assert (several[0] is None) == (several[1] is None)
        if several[0] is not None:
            np.testing.assert_allclose(several[0].shares, several[1].shares, rtol=1e-6, atol=1e-9)
            np.testing.assert_array_equal(several[0].owner, several[1].owner[:count])
            for (mine, own), (theirs, other) in zip(several[0].laws, several[1].laws, strict=True):
                np.testing.assert_allclose(mine, theirs, rtol=1e-6, atol=1e-9)
                assert own == pytest.approx(other)
    # What the last one, the weak trait, had before and has now.
    assert np.std(alone.mean[:, 0]) > 100.0 * np.std(modes.mean[:, 0])
    average, priors = alone.averages[0], alone.priors[0]
    assert len({id(coefficients) for coefficients, _factor in priors.laws}) == 2, "both priors have a part"
    np.testing.assert_allclose(priors.shares @ _means(average), alone.mean[:, 0], rtol=1e-10, atol=1e-14)
    # Its priors' scores agree better than that: the note is for those that don't.
    main = oracle_of([1])
    scores = main._image(_means(average).T, 0)
    centre = scores @ priors.shares
    assert priors.shares @ np.sum(np.square(scores - centre[:, None]), axis=0) < centre @ centre
    # What ``_average`` says the scores are, which it has without a read of the genotypes.
    given = [_Prior(*one, share, [point for point, owner in zip(average.solutions, priors.owner) if owner == number]) for number, (one, share) in enumerate(zip(priors.laws, priors.shares))]
    again, images = _average(main, 0, fitted[1].coefficients, given, 4.0 / DRAWS)
    np.testing.assert_allclose(images, main._image(_means(again).T, 0), rtol=1e-6, atol=1e-9)
    assert not any(SIZE_OPEN in note for note in alone.refusals)

    law = _law_priors(prior, fitted[1].coefficients, priors)
    for index, point in enumerate(average.solutions):
        coefficients, factor = priors.laws[priors.owner[index]]
        np.testing.assert_allclose(law["log_scale"][law["prior"][index]], log_scale(prior, coefficients) + factor)
        np.testing.assert_allclose(law["log_density"][law["prior"][index]], class_log_density(prior, coefficients))
        shifted = replace(prior, log_variance_offset=prior.log_variance_offset + factor)
        oracle = oracle_of([1], shifted)
        assert oracle([replace(fitted[1], coefficients=coefficients)])[0] is not None
        moved = oracle._move_square(oracle.mean[:, 0] - point.mean, oracle._predictor(oracle.residual[0], 0) - point.predictor, 0)
        assert moved <= 4.0 / DRAWS


def test_a_whole_yes_no_fit_averages_both_peaks_and_names_one_without_a_fixed_point(tmp_path: Path, monkeypatch) -> None:
    """The average of a trait with few cases has components of one variance for every effect beside those of its densities. Where one variance has no
    fixed point the average is over the densities alone and says so, for every trait."""
    oracle_of, statistics, prior = _yes_no_traits(tmp_path)
    main = oracle_of([0, 1])
    fit = fit_empirical_bayes(gaussian=main.gaussian, statistics=statistics, prior=prior, draw_count=DRAWS, working_bytes=1 << 22, seed=13, sites=main.sites, mode_orders=1)
    whole = fit.search([0, 1])

    def without(*_arguments):
        raise FloatingPointError("a starting point has no certified fixed point")

    monkeypatch.setattr(full_data_fit, "fit_place", without)
    alone = fit.search([0, 1])
    for model in range(2):
        several = [one.component_priors[model] for one in (whole, alone)]
        shapes = [set() if one is None else {coefficients.tobytes() for coefficients, _factor in one.laws} for one in several]
        assert len(shapes[1]) <= 1 and (model == 0 or len(shapes[0]) == 2)
        note = f"model {model}: the average over its priors is without one variance for every effect"
        assert not any(line.startswith(note) for line in whole.certificate.refusals)
        assert any(line.startswith(note) for line in alone.certificate.refusals)
