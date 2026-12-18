"""What a fit is averaged over (``prior_average``) and the average of a trait over its fitted prior and one variance
(``trait_fit._average_priors``). Synthetic data only: machinery checks, never accuracy."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import ndtr

from sv_pgs.effect_law import nodes_of, second_moment
from sv_pgs.prior_average import HERITABILITY_MEDIAN_ODDS, law_heritability, size_prior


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
