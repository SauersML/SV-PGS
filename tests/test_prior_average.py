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
from sv_pgs.dual_solve import DualGaussian, PassCount, StreamedDualSource
from sv_pgs.full_data_fit import (
    _average_priors, _Component, _component, _FullDataMeanField, _law_priors, _mixed, _mode_mixture, _Peak, fit_empirical_bayes, moment_starts, stage0_lattice,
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
from tests.stores import DRAWS, SAMPLES, TRAINING, WORKSPACE_BYTES, training_statistics, trait_store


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

    model_count, draw_count, working_bytes, gaussian, _siblings = 1, 64, 1 << 20, None, {}
    asked: list[float] = []

    def __init__(self, *_arguments, start_mean=np.eye(3)[:, :1], sites=None):
        self.prior, self.start = _Stub.given, start_mean
        self.sites, self.weights = [SimpleNamespace(weights=np.ones(3))], np.ones((3, 1))
        self.noise, self.log_shift, self.mean_move, self.noise_gain, self.effective = np.ones(1), np.zeros(1), np.zeros(1), np.zeros(1), np.ones(1)
        self._panel_grams = {}
        self.member_squares, self.shift = np.ones((3, 1)), np.zeros((3, 1))
        self._cold_state(0)

    @staticmethod
    def evidence(mode: int, at: float) -> float:
        return -0.25 * at * at - 0.5 * mode

    _less_penalty = full_data_fit._FullDataMeanField._less_penalty

    def binary_component(self, _model):
        return None

    def joint_gain(self, _model):
        return np.zeros(4)

    def _cold_state(self, _model):
        self.mean, self.residual = self.start.copy(), [-self.start[:, 0]]

    def _solved(self, _hyperparameters, solving):
        at, mode = float(self.log_shift[0]), int(np.argmax(self.start[:, 0]))
        self.asked.append(at)
        mode = 1 if mode == 2 and at != 0.0 else mode
        self.mean = np.eye(3)[:, [mode]] * np.exp(0.1 * at)
        self.residual, self.elbo = [-self.mean[:, 0]], np.array([self.evidence(mode, at)])
        return solving

    def _move_square(self, move, _residual_move, _model):
        return float(move @ move)

    def _image(self, columns, _model):
        return columns


def test_the_average_over_the_variance_takes_every_mode_at_every_variance() -> None:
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
    own = np.exp([_Stub.evidence(mode, 0.0) for mode in modes])
    held = [
        _Component(np.eye(3)[:, mode], -np.eye(3)[:, mode], (np.zeros(3), np.ones(3)), np.array([_Stub.evidence(mode, 0.0)]), None, 0.0, 0.0, 1.0, 1.0, np.zeros(4))
        for mode in modes
    ]
    plain = _mixed([held], [own / own.sum()], [[None] * 3], np.ones(1), np.zeros(1, dtype=np.int64), (), np.ones(1, dtype=bool))
    averaged = _average_priors(_Stub(), None, 13, plain, [0], [_Peak("fitted", [hyperparameters], plain.points, [None])])

    places = np.array(sorted({0.0, *_Stub.asked}))
    log_odds = np.array([expected_heritability(prior, hyperparameters.coefficients)(at - np.log(LOGISTIC_VARIANCE)) for at in places])
    masses = dict(zip(places.tolist(), _prior_masses(log_odds, VALUE_SPACINGS * 0.5)))
    expected = {(at, mode): masses[at] * np.exp(_Stub.evidence(mode, at)) for at in masses for mode in ((0, 1) if at else (0, 1, 2))}
    found = {}
    for weight, given, point in zip(averaged.weights[:, 0], averaged.priors, averaged.points[0]):
        at, mode = 0.0 if given[0] is None else given[0][1], int(np.argmax(point.mean))
        assert (at, mode) not in found and point.mean[mode] == pytest.approx(np.exp(0.1 * at))
        found[at, mode] = float(weight)
    assert len({at for at, _mode in found}) >= 3
    kept, whole = sum(expected[key] for key in found), sum(expected.values())
    for key, weight in found.items():
        assert weight == pytest.approx(expected[key] / kept, rel=1e-9)
    # Variances below the tolerance aren't solved for the other modes, and the least components go while they hold it together.
    assert 1.0 - kept / whole <= len(places) * 0.5 / 64
    np.testing.assert_allclose(averaged.mean[:, 0], sum(weight * point.mean for weight, point in zip(averaged.weights[:, 0], averaged.points[0])), rtol=1e-12)


def test_scores_that_cancel_say_that_the_data_leave_them_open(monkeypatch) -> None:
    """Two components of nearly the same evidence: with opposite scores they lie further from their average than that is from nothing, with scores of
    one sign they don't."""
    _Stub.given = None

    def component(size: float) -> _Component:
        return _Component(size * np.ones(3), -size * np.ones(3), (np.zeros(3), np.ones(3)), np.zeros(1), None, 0.0, 0.0, 1.0, 1.0, np.zeros(4))

    for other, noted in ((-0.9, True), (0.5, False)):
        parts = [component(1.0), component(other)]
        monkeypatch.setattr(full_data_fit, "_over_variances", lambda *_arguments, parts=parts: ([(0.0, 0.0, parts[0]), (-0.1, 0.5, parts[1])], []))
        plain = _mixed([parts[:1]], [np.ones(1)], [[None]], np.ones(1), np.zeros(1, dtype=np.int64), (), np.ones(1, dtype=bool))
        averaged = _average_priors(_Stub(), None, 13, plain, [0], [_Peak("fitted", [SimpleNamespace(coefficients=np.zeros(1))], plain.points, [None])])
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
    source = StreamedDualSource(StoreGenotypeBlockSource.from_statistics(store, statistics, cpu_budget(), WORKSPACE_BYTES))

    def oracle(columns: list[int], given=prior) -> _FullDataMeanField:
        chosen = [sites[column] for column in columns]
        gaussian = DualGaussian(
            source=source, training=np.tile(mask[:, None].astype(float), (1, len(columns))), targets=np.column_stack([one.response for one in chosen]),
            covariates=covariates, sample_weights=np.column_stack([one.weights for one in chosen]),
        )
        return _FullDataMeanField(gaussian, statistics, given, DRAWS, 1 << 22, 13, np.ones(len(columns)), sites=chosen)

    return oracle, statistics, prior


def test_the_joint_gain_is_the_dense_determinant(tmp_path: Path) -> None:
    """Against the scaled posterior precision from the training rows' projected columns, weighted by the sites: at the fixed points, with little working
    memory, and where every effect counts as wholly determined by the data."""
    oracle_of, statistics, prior = _yes_no_traits(tmp_path)
    oracle = oracle_of([0, 1])
    starts = [initial_hyperparameters(prior, moment.mean_variance) for moment in moment_starts(statistics, prior)]
    assert all(point is not None for point in oracle(starts))
    for model in range(2):
        columns = oracle._image(np.eye(prior.variant_count), model)
        squares = np.sum(np.square(columns), axis=0)

        def dense() -> float:
            share = np.sqrt(np.minimum(oracle.variance[:, model] * squares, 1.0) / squares)
            joint = share[:, None] * (columns.T @ columns) * share
            np.fill_diagonal(joint, 1.0)
            return -0.5 * float(np.linalg.slogdet(joint)[1])

        before = oracle.gaussian.count.passes
        found, between = oracle.joint_gain(model), oracle.gaussian.count.passes
        error = float(np.std(found, ddof=1)) / 2.0
        assert abs(found.mean() - dense()) <= 4.0 * error + 1.0 / oracle.draw_count and error <= 0.2 * dense() + 1.0 / oracle.draw_count
        whole, oracle.working_bytes = oracle.working_bytes, 1
        np.testing.assert_allclose(oracle.joint_gain(model), found, rtol=1e-9)
        assert oracle.gaussian.count.passes - between > between - before
        oracle.working_bytes = whole
        oracle.variance[:, model] = 2.0 / squares
        assert found.mean() < oracle.joint_gain(model).mean() == pytest.approx(dense(), rel=0.2)


def _dense_gain(columns: np.ndarray, determined: np.ndarray, width: int) -> np.ndarray:
    """``joint_gain`` on dense columns of length one, read in blocks of ``width``."""

    def map_reduce(work, shared, _rows, shape):
        image, shared = np.zeros(shape), dict(shared)
        for start in range(0, columns.shape[1], width):
            block = columns[:, start:start + width]
            tile = SimpleNamespace(
                sample_operand=lambda values, _error: values, rmatmat=lambda values, block=block: block.T @ values,
                accumulate_matmat=lambda values, total, _error, block=block: np.add(total, block @ values, out=total),
            )
            work(start, start + block.shape[1], tile, shared, {}, image)
        return image

    samples, count = columns.shape
    kept = SimpleNamespace(
        gaussian=SimpleNamespace(array_module=np, source=SimpleNamespace(map_reduce=map_reduce), count=PassCount()), sign=np.ones(count), seed=3,
        ties=SimpleNamespace(group=np.arange(count), group_count=count), member_squares=np.ones((count, 1)), variance=determined[:, None], noise=np.ones(1),
        prior=SimpleNamespace(variant_count=count), draw_count=DRAWS, working_bytes=1 << 30, sample_count=samples, _image=lambda values, _model: columns @ values,
        models=SimpleNamespace(sample_to_design=lambda values, _columns: values, design_to_sample=lambda values, _columns: values),
    )
    return _FullDataMeanField.joint_gain(kept, 0)


def test_the_joint_gain_counts_near_copies_once_and_the_pairs_of_different_blocks() -> None:
    """Two columns with a correlation of .9999, each as wide as the data leave it or wider, gain -1/2 log(1 - r^2). Columns drawn alike for everybody
    are linked by chance alone, which over many pairs is no small part."""
    generator = np.random.default_rng(2)
    basis = np.linalg.qr(generator.standard_normal((50, 3)))[0]
    near = np.column_stack([basis[:, 0], 0.9999 * basis[:, 0] + np.sqrt(1.0 - 0.9999**2) * basis[:, 1], basis[:, 2]])
    np.testing.assert_allclose(_dense_gain(near, np.array([1.0, 3.0, 0.5]), 1), -0.5 * np.log(1.0 - 0.9999**2), atol=1.0 / DRAWS)
    columns = generator.standard_normal((400, 700))
    columns /= np.linalg.norm(columns, axis=0)
    determined = generator.uniform(0.1, 0.6, 700)
    joint = np.sqrt(determined)[:, None] * (columns.T @ columns) * np.sqrt(determined)
    np.fill_diagonal(joint, 1.0)
    dense = -0.5 * float(np.linalg.slogdet(joint)[1])
    inside = -0.5 * sum(float(np.linalg.slogdet(joint[start:start + 100, start:start + 100])[1]) for start in range(0, 700, 100))
    assert _dense_gain(columns, determined, 100).mean() == pytest.approx(dense, rel=0.05)
    assert inside < 0.5 * dense


def main_scores(oracle: _FullDataMeanField, mixture) -> np.ndarray:
    """The components' scores on the training rows, each weighted by the root of its site, people x components."""
    return oracle._image(np.column_stack([point.mean for point in mixture.points[0]]), 0)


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
            _Peak("fitted", chosen, modes.points, main.sites),
            _Peak("one variance", places, [[_component(place, model)] for model in range(len(columns))], place.sites),
        ]
        return modes, _average_priors(main, statistics, 13, modes, range(len(columns)), peaks)

    _modes, together = average([0, 1])
    np.testing.assert_allclose(together.weights.sum(axis=0), 1.0, rtol=1e-12)
    for column in range(2):
        modes, alone = average([column])
        count = alone.weights.shape[0]
        assert together.counts[column] == count and not together.weights[count:, column].any()
        np.testing.assert_allclose(together.weights[:count, column], alone.weights[:, 0], rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(together.mean[:, column], alone.mean[:, 0], rtol=1e-6, atol=1e-9)
        for mine, theirs in zip(alone.priors, together.priors):
            assert (mine[0] is None) == (theirs[column] is None)
            if mine[0] is not None:
                np.testing.assert_allclose(mine[0][0], theirs[column][0], rtol=1e-6, atol=1e-9)
                assert mine[0][1] == pytest.approx(theirs[column][1])
    # What the last one, the weak trait, had before and has now.
    assert np.std(alone.mean[:, 0]) > 100.0 * np.std(modes.mean[:, 0])
    assert len({id(given[0][0]) for given in alone.priors if given[0] is not None}) == 2, "both priors have a part"
    # Its components' scores agree better than that: the note is for those that don't.
    scores = main_scores(oracle_of([1]), alone)
    centre = scores @ alone.weights[:, 0]
    assert alone.weights[:, 0] @ np.sum(np.square(scores - centre[:, None]), axis=0) < centre @ centre
    assert not any(SIZE_OPEN in note for note in alone.refusals)

    law = _law_priors(prior, fitted[1].coefficients, [given[0] for given in alone.priors])
    for index, given in enumerate(row[0] for row in alone.priors):
        coefficients, factor = (fitted[1].coefficients, 0.0) if given is None else given
        np.testing.assert_allclose(law["log_scale"][law["prior"][index]], log_scale(prior, coefficients) + factor)
        np.testing.assert_allclose(law["log_density"][law["prior"][index]], class_log_density(prior, coefficients))
        shifted = replace(prior, log_variance_offset=prior.log_variance_offset + factor)
        oracle = oracle_of([1], shifted)
        assert oracle([replace(fitted[1], coefficients=coefficients)])[0] is not None
        moved = oracle._fitted_square(oracle.mean[:, 0] - alone.points[0][index].mean, 0)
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
        shapes = [{row[model][0].tobytes() for row in one.component_priors if row[model] is not None} for one in (whole, alone)]
        assert len(shapes[1]) <= 1 < len(shapes[0]) + (model == 0)
        note = f"model {model}: the average over its priors is without one variance for every effect"
        assert not any(line.startswith(note) for line in whole.certificate.refusals)
        assert any(line.startswith(note) for line in alone.certificate.refusals)
