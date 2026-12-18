"""What a fit is averaged over (``prior_average``) and the average of a trait over its fitted prior and one variance
(``full_data_fit._average_priors``). Synthetic data only: machinery checks, never accuracy."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit, ndtr

from sv_pgs import full_data_fit
from sv_pgs.binary_likelihood import BernoulliSites
from sv_pgs.effect_law import nodes_of, second_moment
from sv_pgs.full_data_fit import (
    AveragedPriors, _Average, _average, _average_priors, _Component, _drawn_posterior, _FullDataMeanField, _Held, _mixed, _mode_mixture, _Peak, _Prior, fit_empirical_bayes,
    stage0_lattice,
)
from sv_pgs.model_acceptance import SIZE_OPEN
from sv_pgs.prior_average import HERITABILITY_MEDIAN_ODDS, expected_heritability, heritability_prior, law_heritability, size_prior, variance_walk
from sv_pgs.prior_search import fit_place
from sv_pgs.scale_mixture import (
    AnnotationGroup, OwnPlaces, class_log_density, initial_hyperparameters, kind_log_density, log_normal_hyperparameters, over_more_records, prior_over, prior_records,
    prior_second_moment, scale_mixture_prior,
)
from sv_pgs.side_by_side import StreamedDualSource
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from sv_pgs.trait_data import DualGaussian, moment_starts
from tests.budgets import cpu_budget
from tests.stores import DRAWS, SAMPLES, TRAINING, WORKSPACE_BYTES, all_codes, training_statistics, trait_store


def test_a_trait_among_others_expects_the_heritability_it_expects_alone() -> None:
    """To the last bit, and whatever its records' places and scales in the group: its result can't depend on which traits it is fitted beside."""
    generator, nodes = np.random.default_rng(8), np.linspace(-16.0, 12.0, 57)
    kinds, places = generator.integers(0, 3, 2_000), np.sort(generator.choice(2_000, 1_201, replace=False))
    offsets, design = generator.uniform(-1.0, 1.0, places.shape[0]), generator.normal(size=(places.shape[0], 7))
    alone = prior_records(kinds[places], design)
    given = {"annotation_groups": (AnnotationGroup(columns=np.arange(7), penalty=np.zeros((7, 7))),), "nodes": nodes, "floor": nodes[0], "top": nodes[-1]}
    own = prior_over(alone, log_variance_offset=offsets, **given)
    group = prior_over(over_more_records(alone, places, kinds), log_variance_offset=generator.normal(size=2_000), **given)
    coefficients = log_normal_hyperparameters(own, -7.0, 2.0).coefficients.copy()
    coefficients[-7:] = generator.normal(scale=0.3, size=7)
    expected, found = expected_heritability(own, coefficients), expected_heritability(group, coefficients, OwnPlaces(places, offsets))
    assert [found(at) for at in (-1.0, 0.0, 2.5)] == [expected(at) for at in (-1.0, 0.0, 2.5)]
    # Without a record of its own, or with one whose variance is no number, it costs this trait its fit and no other (``stage2_wiring._NO_FIT``).
    for nothing in (OwnPlaces(places[:0], offsets[:0]), OwnPlaces(places, np.where(np.arange(places.size) == 3, np.nan, offsets))):
        with pytest.raises(FloatingPointError, match="no heritability is expected"):
            size_prior(expected_heritability(group, coefficients, nothing))


def test_a_learned_law_expects_the_heritability_that_its_effects_have() -> None:
    """Against effects drawn from it, with a chance to act and a scale for each record. A record that isn't the trait's own has no part in it."""
    generator, records = np.random.default_rng(11), 400
    columns, numbers = generator.normal(size=(records, 1)), np.array([-2.5, -4.0, 0.2, -10.0, 1.5, 0.8])
    law, own = nodes_of(numbers, columns, generator.normal(scale=0.5, size=records)), generator.random(records) < 0.8
    weight = np.where(law.acts, law.acting[:, None], 1.0 - law.acting[:, None]) * np.exp(law.log_weight)
    node = (generator.random((4_000, records, 1)) > np.cumsum(weight, axis=1)[:, :-1]).sum(axis=2)
    squares = np.exp(law.log_variance[node] + law.log_scale) * np.square(generator.standard_normal(node.shape))
    np.testing.assert_allclose(squares[:, own].mean(), second_moment(law)[own].mean(), rtol=0.03)
    whole, expected = squares[:, own].sum(axis=1), law_heritability(law, own)
    for log_factor in (-3.0, 0.0, 2.0):
        drawn = whole * np.exp(log_factor)
        share = 1.0 / (1.0 + np.exp(-expected(log_factor)))
        assert share == pytest.approx(np.mean(drawn / (1.0 + drawn)), abs=5.0 * np.std(drawn / (1.0 + drawn)) / np.sqrt(drawn.size) + 0.002), log_factor


def test_a_law_that_spreads_its_records_far_apart_expects_what_they_do_one_by_one() -> None:
    """Each by its own chance and scale, with hundreds of steps between the least and the most of both."""
    generator, records = np.random.default_rng(13), 250
    law = nodes_of(np.array([0.5, -6.0, -4.7, -12.0, 9.0, 0.0, 0.0, 30.0]), generator.normal(size=(records, 2)), generator.normal(scale=0.5, size=records))
    assert np.ptp(law.log_scale) > 100.0
    density, step = np.where(law.acts, law.acting[:, None], 1.0 - law.acting[:, None]) * np.exp(law.log_weight), 0.05
    for beyond in (0.0, 6.0, 14.0):  # the size, from where the largest effects lie below the noise to where they lie above it
        log_factor, left = beyond - law.log_scale.max(), 0.0
        for point in np.arange(-36.0, 3.6, step):  # the mean of 1 / (W + 1), as an integral of e^-u E e^(-u W)
            grown = 2.0 * np.exp(point + law.log_variance + law.log_scale[:, None] + log_factor)
            left += step * np.exp(point - np.exp(point) + np.log((density / np.sqrt(1.0 + grown)).sum(axis=1)).sum())
        assert law_heritability(law, np.ones(records, dtype=bool))(log_factor) == pytest.approx(np.log1p(-left) - np.log(left), abs=0.02), beyond


def test_a_learned_law_s_size_has_the_density_of_the_heritability_it_expects() -> None:
    """The odds h / (1 - h) are log-normal, with their median at ``HERITABILITY_MEDIAN_ODDS`` and 2 for the standard deviation of their log: between two sizes lies what that gives the
    heritabilities at both."""
    generator, records = np.random.default_rng(9), 400
    law = nodes_of(np.array([-2.5, -4.0, 0.2, -10.0, 1.5, 0.8]), generator.normal(size=(records, 1)), generator.normal(scale=0.5, size=records))
    expected = law_heritability(law, generator.random(records) < 0.8)
    density, places = size_prior(expected), np.linspace(-30.0, 30.0, 6_001)
    share = np.exp([density(place) for place in places])
    share /= share.sum()
    for first, last in ((-9.0, -6.0), (-6.0, -4.0), (-4.0, -2.0), (-2.0, 3.0)):
        below, above = (ndtr(0.5 * (expected(place) - np.log(HERITABILITY_MEDIAN_ODDS))) for place in (first, last))
        assert share[(places > first) & (places <= last)].sum() == pytest.approx(above - below, abs=0.01), (first, last)


def _equal_effects(directions: int) -> np.ndarray:
    """A law under which each of so many effects has the same variance, 1 in all at a size of 0."""
    return law_heritability(nodes_of(np.array([60.0, 0.0, -40.0, -90.0]), np.zeros((directions, 0)), np.full(directions, -np.log(directions))), np.ones(directions, dtype=bool))


def test_what_published_scores_explain_counts_as_heritability() -> None:
    """The log odds of (P + W) / (P + W + s) are what is normal, whatever the scores' part P and the noise s; without a score it is the density of the own effects' share, to the last bit."""
    generator, records = np.random.default_rng(10), 400
    law = law_heritability(nodes_of(np.array([-2.5, -4.0, 0.2, -10.0]), np.zeros((records, 0)), generator.normal(scale=0.5, size=records)), np.ones(records, dtype=bool))
    alone, middle = size_prior(law), np.log(HERITABILITY_MEDIAN_ODDS)
    for place in (-6.0, 0.0, 3.0):
        odds, slope = law.with_slope(place)
        assert alone(place) == size_prior(law, 0.0)(place) == slope - 0.5 * (0.5 * (odds - middle)) * (0.5 * (odds - middle))
    assert alone(1.25, 0.7) == alone(1.25 - np.log(0.7))
    # So many equal effects explain what they are expected to, to a fiftieth.
    expected, sizes = _equal_effects(6_000), np.linspace(-9.0, 5.0, 1_401)
    for known, noise in ((0.3, 0.5), (2.0, 0.1), (0.01, 1.0)):
        density, whole = size_prior(expected, known), np.log((known + np.exp(sizes)) / noise)
        wanted = -0.125 * np.square(whole - middle) + sizes - np.log(known + np.exp(sizes))
        found = np.array([density(size, noise) for size in sizes])
        np.testing.assert_allclose(found - found[700], wanted - wanted[700], atol=0.03)


def test_the_ranges_beside_a_good_score_hold_when_the_prior_is_of_the_whole_trait() -> None:
    """1,000 people, 12,000 directions of the genome, half of the trait's variance genetic and .55 of that in a published score. In the genotypes' own directions what the score leaves is
    normal, with the eigenvalues of Marchenko and Pastur, so the posterior of the own effects' variance is exact on a grid. A prior of a small heritability for what the score leaves gives too
    much of it to the noise."""
    people, directions, traits, known, own, noise = 1_000, 12_000, 600, 0.275, 0.225, 0.5
    ratio, left = people / directions, own + noise
    places = (1.0 - np.sqrt(ratio)) ** 2 + 4.0 * np.sqrt(ratio) * (np.arange(20_000) + 0.5) / 20_000
    mass = np.cumsum(np.sqrt(np.maximum((1.0 + np.sqrt(ratio)) ** 2 - places, 0.0) * (places - places[0] + 1e-12)) / places)
    eigen = places[np.searchsorted(mass / mass[-1], (np.arange(250) + 0.5) / 250)]  # each for four people
    squares = (own * eigen + noise) * np.random.default_rng(20261218).chisquare(people // eigen.size, size=(traits, eigen.size))
    shares, expected = (np.arange(80) + 0.5) / 80, _equal_effects(directions)
    variances = left * (np.outer(eigen, shares) + 1.0 - shares)
    likelihood = -0.5 * (people // eigen.size * np.log(variances).sum(axis=0) + squares @ (1.0 / variances))

    def fitted(score: float) -> tuple[float, float]:
        """The noise on average, and how many people's own part lies in their 90 % range."""
        density = size_prior(expected, score)
        logs = likelihood + np.array([density(np.log(left * share), left * (1.0 - share)) for share in shares]) - np.log(shares * (1.0 - shares))
        weights = np.exp(logs - logs.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        low, high = np.zeros(traits), np.full(traits, 5.0)
        for _halving in range(40):
            middle = 0.5 * (low + high)
            held = np.sum(weights * (2.0 * ndtr(middle[:, None] / np.sqrt(left * shares)) - 1.0), axis=1)
            low, high = np.where(held < 0.9, middle, low), np.where(held < 0.9, high, middle)
        return float(np.mean(weights @ (left * (1.0 - shares)))), float(np.mean(2.0 * ndtr(low / np.sqrt(own)) - 1.0))

    (whole_noise, whole_held), (part_noise, part_held) = fitted(known), fitted(0.0)
    assert abs(whole_noise - noise) < 0.03 and whole_held > 0.85, (whole_noise, whole_held)
    assert part_noise > whole_noise + 0.02 and part_held < whole_held - 0.03, (part_noise, part_held)


def test_a_law_without_a_record_of_the_trait_s_own_or_with_a_number_missing_expects_no_heritability() -> None:
    """It costs that trait its fit and no other (``stage2_wiring._NO_FIT``)."""
    law = nodes_of(np.array([-2.5, -4.0, 0.2, -10.0]), np.zeros((5, 0)), np.zeros(5))
    own, third = np.ones(5, dtype=bool), np.arange(5) == 3
    for broken, whose in ((law, ~own), (replace(law, acting=np.where(third, np.nan, law.acting)), own), (replace(law, log_scale=np.where(third, np.nan, law.log_scale)), own)):
        with pytest.raises(FloatingPointError, match="no heritability is expected"):
            law_heritability(broken, whose)


def test_a_law_s_heritability_and_its_size_s_density_only_move_with_its_variances() -> None:
    """Variances e^300 times as large are the same law at another size. Learning can end at one so far out that nothing is left to the noise in doubles, and its trait lost its fit."""
    generator, records = np.random.default_rng(12), 300
    columns, offsets = generator.normal(size=(records, 1)), generator.normal(scale=0.5, size=records)
    for sure in (-2.5, 60.0):  # the log odds of acting
        near, far = (law_heritability(nodes_of(np.array([sure, -4.0, 0.2, -10.0, 1.5, 0.8]), columns, offsets + moved), np.ones(records, dtype=bool)) for moved in (0.0, 300.0))
        for place in (-6.0, 0.0, 5.0):
            assert far(place - 300.0) == pytest.approx(near(place), abs=1e-8), (sure, place)
        assert np.isfinite(far(0.0)) and far(0.0) > near(5.0)
        densities = [np.array([density(place - moved) for place in (-6.5, -1.0, 0.3, 4.0)]) for density, moved in ((size_prior(near), 0.0), (size_prior(far), 300.0))]
        np.testing.assert_allclose(np.diff(densities[1]), np.diff(densities[0]), atol=1e-6)


def test_a_size_has_a_density_also_where_the_heritability_it_expects_hardly_moves() -> None:
    """Under a law of effects far above the noise beside others far below it, the heritability is the chance that any acts, over many sizes. Two of them were the same to the last digit, the log of their
    difference was no density, and a chain that stood there cost its trait the fit."""
    records = 300
    expected = law_heritability(nodes_of(np.array([-7.0, 90.0, 0.0, -90.0]), np.zeros((records, 0)), np.zeros(records)), np.ones(records, dtype=bool))
    assert expected(-1.0) == pytest.approx(expected(1.0), abs=1e-14)
    assert -60.0 < expected.with_slope(0.0)[1] < np.log(np.finfo(np.float64).eps)
    density = size_prior(expected)
    assert np.isfinite([density(place) for place in np.linspace(-130.0, 130.0, 521)]).all()
    for place in (-95.0, -88.0, -84.0, 82.0, 86.0):  # where it moves
        odds, slope = expected.with_slope(place)
        assert odds == expected(place)
        assert np.exp(slope) == pytest.approx((expected(place + 1e-3) - expected(place - 1e-3)) / 2e-3, rel=1e-5), place


def test_a_size_s_prior_works_out_only_the_places_that_it_is_asked_for() -> None:
    """A table out to where the prior ends has a place for every factor of e between the law's two variances, and nothing bounds how far learning moves these apart. The slope of the odds is far below the
    smallest double there, and its log is a number all the same."""
    records, places = 200, []
    expected = law_heritability(nodes_of(np.array([-7.0, 3_000.0, 0.0, -3_000.0]), np.zeros((records, 0)), np.zeros(records)), np.ones(records, dtype=bool))
    with_slope = expected.with_slope
    expected.with_slope = lambda place: places.append(place) or with_slope(place)
    density = size_prior(expected)
    assert np.isfinite([density(place) for place in (0.3, 0.6, 0.9, -1.5, 2.5)]).all()
    assert sorted(places) == [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    assert np.isnan(density(np.nan))


def test_the_size_s_density_is_that_of_the_heritability_it_expects() -> None:
    """A stretch of sizes has the share of ``heritability_prior`` between the heritabilities at its ends."""
    generator, nodes = np.random.default_rng(9), np.linspace(-20.0, 0.0, 41)
    own = prior_over(prior_records(generator.integers(0, 2, 3_000), np.zeros((3_000, 0))), log_variance_offset=np.zeros(3_000), annotation_groups=(), nodes=nodes, floor=nodes[0], top=nodes[-1])
    coefficients = log_normal_hyperparameters(own, -11.0, 2.0).coefficients
    expected = expected_heritability(own, coefficients)
    density = size_prior(expected)
    places = np.linspace(-30.0, 30.0, 6_001)
    share = np.exp([density(place) for place in places])
    share /= share.sum()
    for first, last in ((-6.0, -2.0), (-2.0, 0.0), (0.0, 1.5), (1.5, 6.0)):
        wanted = heritability_prior(expected(last)) - heritability_prior(expected(first))
        assert share[(places > first) & (places <= last)].sum() == pytest.approx(wanted, abs=0.01), (first, last)


def test_a_trait_has_its_own_density_at_each_kind_of_the_group_also_where_it_has_no_record_of_one() -> None:
    """The traits of a group share a sweep on a card, and so one numbering of the records' classes."""
    generator, nodes = np.random.default_rng(9), np.linspace(-16.0, 12.0, 57)
    kinds = generator.integers(0, 4, 500)
    for lacking in range(4):
        places = np.flatnonzero((kinds != lacking) & (generator.random(kinds.shape[0]) < 0.7))
        alone = prior_records(np.unique(kinds[places], return_inverse=True)[1], np.zeros((places.shape[0], 0)))
        prior = prior_over(
            over_more_records(alone, places, kinds), log_variance_offset=np.zeros(kinds.shape[0]), annotation_groups=(), nodes=nodes, floor=nodes[0], top=nodes[-1],
        )
        assert prior.class_count == 3
        coefficients = generator.normal(size=prior.coefficient_size)
        expected = class_log_density(prior, coefficients)[alone.class_index]
        assert np.unique(expected[:, 0]).shape[0] == 3
        np.testing.assert_array_equal(kind_log_density(prior, coefficients)[kinds[places]], expected)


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
        self.noise, self.mean_move, self.noise_gain, self.effective = np.ones(1), np.zeros(1), np.zeros(1), np.ones(1)
        self._panel_grams, self.model_passes = {}, np.zeros(1, dtype=np.int64)
        self.member_squares = np.ones((3, 1))
        self._cold_state(0)

    @staticmethod
    def evidence(mode: int, at: float) -> float:
        return -0.25 * at * at - 0.5 * mode

    _less_penalty = full_data_fit._FullDataMeanField._less_penalty

    def _predictor(self, residual, _model):
        return -residual

    def _in_metric(self, image, _models):
        return image

    def _law_moments(self, _coefficients, _omega, shift, _wanted):
        """Its solutions' shifts are their means."""
        return shift[None]

    def _cold_state(self, _model):
        self.mean = self.shift = self.start.copy()
        self.residual = [-self.start[:, 0]]

    def _solved(self, _hyperparameters, solving):
        at, mode = float(self.prior.log_variance_offset[0] - _Stub.given.log_variance_offset[0]), int(np.argmax(self.start[:, 0]))
        self.asked.append(at)
        self.model_passes += self.sweeps
        mode = 1 if mode == 2 and at != 0.0 else mode
        self.mean = self.shift = np.eye(3)[:, [mode]] * np.exp(0.1 * at)
        self.residual, self.elbo = [-self.mean[:, 0]], np.array([self.evidence(mode, at)])
        return solving


def _solutions(*found: tuple[np.ndarray, float]) -> _Held:
    """Solutions by their means and evidences."""
    own = [_Component(shift=mean, omega=np.ones(3), image=mean, elbo=elbo, mean_move=0.0, noise_gain=0.0, noise=1.0, effective=1.0) for mean, elbo in found]
    held = _Held(own[0], len(own))
    for index, component in enumerate(own):
        held.put(index, component)
    return held


def _one_place(_main, _model, _fitted, priors, _resolution):
    """``_average`` where the genome is one place: under its prior each solution weighs its evidence."""
    solutions, shares = [point for one in priors for point in one.held.components], np.array([one.share for one in priors])
    owner = np.repeat(np.arange(len(priors)), [len(one.held.components) for one in priors])
    weights = np.exp([point.elbo for point in solutions]) * (owner == np.arange(len(priors))[:, None])
    weights = (weights / weights.sum(axis=1, keepdims=True)).T
    means = weights.T @ np.array([point.image for point in solutions])
    several = AveragedPriors(tuple((one.coefficients, one.log_factor) for one in priors), shares, owner)
    return _Average(priors, shares @ means, (np.zeros(0), np.zeros(0)), weights, np.tile(np.arange(len(priors))[:, None], (1, 3)), None, 1.0, several), means.T


def _plain(held: _Held):
    """The mixture of one model's solutions at its fitted prior."""
    return _mixed([_one_place(None, 0, None, [_Prior(np.zeros(1), 0.0, 1.0, held)], 0.0)[0]], np.zeros(1, dtype=np.int64))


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
    held = _solutions((np.eye(3)[:, 0], _Stub.evidence(0, 0.0)))
    monkeypatch.setattr(full_data_fit, "_average", _one_place)
    tried = []
    for sweeps in (1, full_data_fit.EB_PASSES // 2):
        monkeypatch.setattr(_Stub, "asked", [])
        monkeypatch.setattr(_Stub, "sweeps", sweeps)
        averaged = _average_priors(_Stub(), None, 13, _plain(held), [0], [_Peak("fitted", [hyperparameters], [held], [None])])
        tried.append(len(_Stub.asked))
        left_out = [note for note in averaged.refusals if "are not in the average over them" in note]
        assert bool(left_out) == (sweeps > 1) and averaged.unresolved[0] == len(left_out)
        assert averaged.counts[0] >= 1 and averaged.averages[0].several.shares.sum() == pytest.approx(1.0) and np.isfinite(averaged.mean).all()
    assert tried[1] == 2 < tried[0]


def _yes_no_traits(tmp_path: Path):
    """Two yes/no traits on the same training rows, one with a strong score and one of few cases drawn alike for everyone: a function building the
    oracle of either or both, Stage 0's statistics, and the prior."""
    store, covariate, _targets, genetic = trait_store(tmp_path / "store", 7)
    generator = np.random.default_rng(11)
    risks = np.column_stack([expit(-0.5 + 2.0 * genetic / np.std(genetic)), np.full(SAMPLES, 0.12)])
    labels = (generator.random((SAMPLES, 2)) < risks).astype(np.float64)
    mask = np.arange(SAMPLES) < TRAINING
    sites = [BernoulliSites.start(labels[:, trait], mask) for trait in range(2)]
    statistics = training_statistics(store, covariate, np.column_stack([one.response for one in sites]))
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


def _means(oracle: _FullDataMeanField, average: _Average, prior) -> np.ndarray:
    """Each prior's average effects, priors x members, from the laws of its solutions."""
    means = []
    for (coefficients, factor), place in zip(average.several.laws, average.place):
        shifted = replace(prior, log_variance_offset=prior.log_variance_offset + factor)
        laws = np.stack([oracle._law_moments(coefficients, omega, shift, ("mean",), shifted)[0] for shift, omega in zip(*average.laws)])
        means.append(np.einsum("cj,cj->j", average.weights[:, place], laws))
    return np.stack(means)


def test_a_yes_no_trait_s_average_is_its_own_in_a_group_and_never_empty(tmp_path: Path) -> None:
    """A trait with a strong score and one with few cases, whose fitted prior is at no effect, averaged together and each alone: the same mean, weights
    and priors. The weak one scores people where its fitted prior alone has nothing, each component is the fixed point of the prior it is said to have,
    and a scoring model's law gives every component its own."""
    oracle_of, statistics, prior = _yes_no_traits(tmp_path)
    lattice = prior.log_variance_grid
    variances = [moment.mean_variance for moment in moment_starts(statistics, prior.log_variance_offset)]
    fitted = [initial_hyperparameters(prior, variances[0]), log_normal_hyperparameters(prior, float(lattice[0]), float(lattice[1] - lattice[0]))]

    def average(columns: list[int]):
        main, chosen = oracle_of(columns), [fitted[column] for column in columns]
        assert all(point is not None for point in main(list(chosen)))
        modes = _mode_mixture(main, main.gaussian, statistics, prior, DRAWS, 1 << 22, 13, tuple(chosen), orders=1)

        place = oracle_of(columns)
        places = fit_place(prior, [variances[column] for column in columns], place, 1 << 22, 0.5 / DRAWS)
        peaks = [
            _Peak("fitted", chosen, [one.priors[0].held for one in modes.averages], main.sites),
            _Peak("one variance", places, [_Held(_Component.of(place, main, model), 1) for model in range(len(columns))], place.sites),
        ]
        return modes, _average_priors(main, statistics, 13, modes, range(len(columns)), peaks)

    _modes, together = average([0, 1])
    for column in range(2):
        modes, alone = average([column])
        mine, theirs = alone.averages[0], together.averages[column]
        count, several = mine.weights.shape[0], (mine.several, theirs.several)
        np.testing.assert_allclose(theirs.weights.sum(axis=0), 1.0, rtol=1e-12)
        assert together.counts[column] == count
        np.testing.assert_allclose(theirs.weights, mine.weights, rtol=1e-6, atol=1e-9)
        np.testing.assert_array_equal(theirs.place, mine.place)
        np.testing.assert_allclose(together.mean[:, column], alone.mean[:, 0], rtol=1e-6, atol=1e-9)
        assert (several[0] is None) == (several[1] is None)
        if several[0] is not None:
            np.testing.assert_allclose(several[0].shares, several[1].shares, rtol=1e-6, atol=1e-9)
            np.testing.assert_array_equal(several[0].owner, several[1].owner)
            for (mine, own), (theirs, other) in zip(several[0].laws, several[1].laws, strict=True):
                np.testing.assert_allclose(mine, theirs, rtol=1e-6, atol=1e-9)
                assert own == pytest.approx(other)
    # What the last one, the weak trait, had before and has now.
    assert np.std(alone.mean[:, 0]) > 100.0 * np.std(modes.mean[:, 0])
    average, priors, main = alone.averages[0], alone.averages[0].several, oracle_of([1])
    assert len({id(coefficients) for coefficients, _factor in priors.laws}) == 2, "both priors have a part"
    means = _means(main, average, prior)
    np.testing.assert_allclose(priors.shares @ means, alone.mean[:, 0], rtol=1e-5, atol=1e-9)
    # Its priors' scores agree better than that: the note is for those that don't.
    scores = main._image(means.T, 0)
    centre = scores @ priors.shares
    assert priors.shares @ np.sum(np.square(scores - centre[:, None]), axis=0) < centre @ centre
    # What ``_average`` says the scores are, which it has without a read of the genotypes.
    assert main([fitted[1]])[0] is not None
    again, images = _average(main, 0, fitted[1].coefficients, average.priors, 4.0 / DRAWS)
    np.testing.assert_allclose(images, main._image(_means(main, again, prior).T, 0), rtol=1e-4, atol=1e-6)
    assert not any(SIZE_OPEN in note for note in alone.refusals)

    # Its draws are of the average itself, and a trait's own records among a group's draw the numbers they draw alone.
    count, own = prior.variant_count, np.arange(1, prior.variant_count, 2)
    posterior = _drawn_posterior(prior, fitted[1], average, average.mean, 1.0, 4_000, 13, None, 1 << 26, None)
    mixing = np.random.default_rng(14).choice([-1.0, 1.0], (count, 20))  # sums over the effects: one effect alone can be far off, where a few draws hold most of its variance
    np.testing.assert_array_equal(posterior.mean, average.mean)
    scores = posterior.draws.T.astype(np.float64) @ mixing
    assert np.all(np.abs(scores.mean(axis=0) - posterior.mean @ mixing) <= 6.0 * scores.std(axis=0) / np.sqrt(4_000))
    np.testing.assert_allclose(posterior.positive, np.mean(posterior.draws > 0.0, axis=1), atol=6.0 * 0.5 / np.sqrt(4_000))
    expected = [np.exp(factor) * prior_second_moment(prior, replace(fitted[1], coefficients=coefficients)) for coefficients, factor in priors.laws]
    np.testing.assert_allclose(posterior.prior_variance, priors.shares @ expected, rtol=1e-12)
    part = _drawn_posterior(prior, fitted[1], average, average.mean, 1.0, 8, 13, OwnPlaces(own, prior.log_variance_offset[own]), 1 << 22, None)
    few = _drawn_posterior(prior, fitted[1], average, average.mean, 1.0, 8, 13, None, 1 << 22, None)
    np.testing.assert_allclose(part.variance[own], few.variance[own], rtol=1e-12)
    assert part.draws.shape == (count, 8) and not part.draws[::2].any() and np.all(part.draws[own] != 0.0)

    for index, point in enumerate(average.components):
        coefficients, factor = priors.laws[priors.owner[index]]
        shifted = replace(prior, log_variance_offset=prior.log_variance_offset + factor)
        oracle = oracle_of([1], shifted)
        assert oracle([replace(fitted[1], coefficients=coefficients)])[0] is not None
        # Another solution of this prior may be the one that this solve ends in.
        near = [_Component.of(oracle, main, 0).apart(other) for other, owner in zip(average.components, priors.owner) if owner == priors.owner[index]]
        assert min(near) <= 4.0 / DRAWS and np.isfinite(point.elbo)


def test_a_whole_yes_no_fit_averages_both_peaks_and_names_one_without_a_fixed_point(tmp_path: Path, monkeypatch) -> None:
    """The average of a trait with few cases has components of one variance for every effect beside those of its densities. Where one variance has no
    fixed point the average is over the densities alone and says so, for every trait."""
    oracle_of, statistics, prior = _yes_no_traits(tmp_path)
    main = oracle_of([0, 1])
    fit = fit_empirical_bayes(gaussian=main.gaussian, statistics=statistics, prior=prior, draw_count=DRAWS, working_bytes=1 << 22, seed=13, sites=main.sites, mode_orders=1)
    averages, drawn = [], full_data_fit._drawn_posterior
    monkeypatch.setattr(full_data_fit, "_drawn_posterior", lambda *given: (averages.append(given[2]), drawn(*given))[1])
    whole = fit.search([0, 1])

    def without(*_arguments):
        raise FloatingPointError("a starting point has no certified fixed point")

    monkeypatch.setattr(full_data_fit, "fit_place", without)
    alone = fit.search([0, 1])
    for model in range(2):
        several = [one.several for one in averages[model::2]]
        shapes = [set() if one is None else {coefficients.tobytes() for coefficients, _factor in one.laws} for one in several]
        assert len(shapes[1]) <= 1 and (model == 0 or len(shapes[0]) == 2)
        note = f"model {model}: the average over its priors is without one variance for every effect"
        assert not any(line.startswith(note) for line in whole.certificate.refusals)
        assert any(line.startswith(note) for line in alone.certificate.refusals)
