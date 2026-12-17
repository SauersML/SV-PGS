"""``draw_laws``: counter-based draws of a model's effects, read a tile of rows at a time.

The mixture law's own moments are checked on its draws [own-sim: math only]; the generator against Philox4x32-10's
published known-answer vectors."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy import stats
from scipy.special import ndtr

from sv_pgs.draw_laws import COMPONENT_STREAM, MEMBER_STREAM, ProductMixtureDraws, SampledDraws, _uniforms, law_from_arrays, tile_rows
from sv_pgs.tilted_laws import _components
from sv_pgs.warm_seeds import component_shares


def _philox4x32(counter, key):
    """Philox4x32-10 of four counter words in Python integers (Salmon, Moraes, Dror and Shaw 2011)."""
    (c0, c1, c2, c3), (k0, k1) = counter, key
    for _round in range(10):
        first, second = 0xD2511F53 * c0, 0xCD9E8D57 * c2
        c0, c1, c2, c3 = (second >> 32) ^ c1 ^ k0, second & 0xFFFFFFFF, (first >> 32) ^ c3 ^ k1, first & 0xFFFFFFFF
        k0, k1 = (k0 + 0x9E3779B9) & 0xFFFFFFFF, (k1 + 0xBB67AE85) & 0xFFFFFFFF
    return c0, c1, c2, c3


def test_philox_matches_the_random123_known_answers():
    # Random123 kat_vectors, philox4x32 with 10 rounds: (counter, key) -> output.
    cases = [
        ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
        ((0xFFFFFFFF,) * 4, (0xFFFFFFFF, 0xFFFFFFFF), (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
        ((0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344), (0xA4093822, 0x299F31D0), (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1)),
    ]
    for counter, key, expected in cases:
        assert _philox4x32(counter, key) == expected


def test_the_uniforms_are_philoxs_words_at_their_counters():
    generator = np.random.default_rng(921)
    ids = np.r_[np.array([0, 1, 2**32 - 1, 2**32, 2**64 - 1], dtype=np.uint64), generator.integers(0, 2**64 - 1, size=100, dtype=np.uint64)]
    draws = np.array([0, 1, 63, 2**32 - 1], dtype=np.uint64)
    for key in ((0, 0), (17, 29), (0xFFFFFFFF, 0xFFFFFFFF)):
        for stream in (MEMBER_STREAM, COMPONENT_STREAM):
            closed, opened = _uniforms(ids, draws, stream, key)
            for row, member in enumerate(ids.tolist()):
                for column, draw in enumerate(draws.tolist()):
                    a, b, c, d = _philox4x32((member & 0xFFFFFFFF, member >> 32, draw, stream), key)
                    # genrand_res53: 27 bits of one word and 26 of the next.
                    assert closed[row, column] == ((a >> 5) * 2**26 + (b >> 6)) / 2**53
                    assert opened[row, column] == min(((c >> 5) * 2**26 + (d >> 6) + 0.5) / 2**53, np.nextafter(1.0, 0.0))
    assert np.all((opened > 0.0) & (opened < 1.0))
    assert _uniforms(ids[:0], draws, 0, (0, 0))[0].shape == (0, draws.size) and _uniforms(ids, draws[:0], 0, (0, 0))[0].shape == (ids.size, 0)


def _law(generator: np.random.Generator, rows: int = 300, draws: int = 4000, weights=((0.6, 0.2), (0.4, 0.8))) -> ProductMixtureDraws:
    grid = np.linspace(-7.0, 1.0, 9)
    density = generator.normal(size=(2, grid.shape[0]))
    density -= np.log(np.sum(np.exp(density), axis=1, keepdims=True))
    return ProductMixtureDraws(
        class_index=generator.integers(0, 2, rows), log_scale=generator.normal(-1.0, 0.3, rows),
        omega=generator.uniform(20.0, 200.0, rows)[None, :] / generator.uniform(0.5, 1.5, len(weights))[:, None],
        log_density=density, log_variance_grid=grid, shift=generator.normal(0.0, 3.0, size=(len(weights), rows)),
        weights=np.asarray(weights), place=np.arange(rows) * 2 // rows, key=(17, 29), draw_count=draws,
    )


def test_a_tile_draws_the_same_numbers_however_the_rows_are_split_and_a_subset_draws_its_rows_own():
    law = _law(np.random.default_rng(1), rows=97, draws=13)
    whole = law.tile(0, 97)
    pieces = np.concatenate([law.tile(start, min(start + 10, 97)) for start in range(0, 97, 10)])
    np.testing.assert_array_equal(whole, pieces)
    chosen = np.array([3, 40, 41, 96])
    np.testing.assert_array_equal(law.subset(chosen).tile(0, 4), whole[chosen])
    np.testing.assert_array_equal(law_from_arrays(law.arrays()).tile(0, 97), whole)
    assert tile_rows(law, 1) == 1 and tile_rows(law, 5 * (law.tile_row_bytes() + 8 * 13)) == 5


def test_the_mixture_draws_have_each_components_moments_and_components_follow_the_weights():
    """Each draw is a mixture sample: at each place its component ~ Categorical(w), the places on their own, then every member from that component's
    q_cj. Per component, each member's draws have q_cj's mean and variance within Monte Carlo error."""
    law = _law(np.random.default_rng(2))
    whole = law.tile(0, law.shape[0])
    chosen = law.components_of_draws(np.arange(2))
    for components, share in zip(chosen, law.weights[0]):
        assert stats.binomtest(int(np.sum(components == 0)), law.draw_count, share).pvalue > 1e-3
    assert stats.binomtest(int(np.sum((chosen == 0).all(axis=0))), law.draw_count, 0.6 * 0.2).pvalue > 1e-3
    classes = np.asarray(law.class_index)
    for component in range(2):
        # The members of the first place in the draws that take this component there, and those of the second in theirs.
        own = [np.flatnonzero(components == component) for components in chosen]
        count = min(columns.size for columns in own)
        values = np.concatenate([whole[law.place == place][:, columns[:count]] for place, columns in enumerate(own)])
        omega = law.omega[component]
        mean, variance, fourth = (np.empty(law.shape[0]) for _ in range(3))
        for class_position in range(2):
            members = np.flatnonzero(classes == class_position)
            terms = _components(law.log_density[class_position], law.log_scale[members], law.log_variance_grid, omega[members], law.shift[component, members])
            weight, conditional = terms.responsibility, terms.conditional_variance
            node_means = law.shift[component, members][:, None] * conditional
            mean[members] = np.sum(weight * node_means, axis=1)
            offset = node_means - mean[members][:, None]
            variance[members] = np.sum(weight * (conditional + offset**2), axis=1)
            fourth[members] = np.sum(weight * (offset**4 + 6.0 * offset**2 * conditional + 3.0 * conditional**2), axis=1)
        # Five standard errors of the sample mean and of the sample variance (whose variance is (mu_4 - v^2) / N).
        assert np.all(np.abs(values.mean(axis=1) - mean) <= 5.0 * np.sqrt(variance / count))
        assert np.all(np.abs(values.var(axis=1) - variance) <= 5.0 * np.sqrt((fourth - variance**2) / count) + variance / count)


def test_the_component_counter_stream_is_its_own():
    # The component uniforms use counter (0, 0, k, COMPONENT_STREAM): never a member's (row, draw, MEMBER_STREAM).
    assert COMPONENT_STREAM != 0
    law = _law(np.random.default_rng(3), rows=5, draws=64, weights=((1.0, 1.0),))
    assert np.all(law.components_of_draws(np.arange(2)) == 0)


def test_mixture_effect_summaries_include_rare_components_without_draw_noise():
    # One node, two tilted normal components with known mean/variance.
    law = ProductMixtureDraws(class_index=np.array([0]), log_scale=np.array([0.]), log_density=np.array([[0.]]),
                             log_variance_grid=np.array([0.]), shift=np.array([[0.], [2.]]), omega=np.array([[1.], [1.]]),
                             weights=np.array([[.999], [.001]]), place=np.array([0]), key=(1, 2), draw_count=1)
    center = np.array([.001])
    variance, positive, negative = law.marginal_summary(0, 1, center)
    np.testing.assert_allclose(variance, [.5 + .999 * .001**2 + .001 * .999**2])
    np.testing.assert_allclose(positive, [.999 * .5 + .001 * ndtr(np.sqrt(2))])
    np.testing.assert_allclose(negative, 1. - positive)


def test_a_law_over_several_priors_takes_one_for_all_members_of_a_draw():
    """Each draw is, to the bit, that of the law under its prior alone, with the prior's own places and weights; how often follows the shares."""
    law = _law(np.random.default_rng(4), rows=60, draws=400)
    scales = np.stack([law.log_scale, law.log_scale - 1.3])
    densities = np.stack([law.log_density, law.log_density[:, ::-1]])
    # The first prior has the law's two components at two places, the second one of its own everywhere.
    shift, omega = np.vstack([law.shift, law.shift[:1] + 1.0]), np.vstack([law.omega, law.omega[:1]])
    weights = np.zeros((3, 3))
    weights[:2, :2], weights[2, 2] = law.weights, 1.0
    both = replace(
        law, shift=shift, omega=omega, weights=weights, log_scale=scales, log_density=densities, place=np.stack([law.place, np.full(60, 2)]),
        prior=np.array([0, 0, 1]), shares=np.array([0.6, 0.4]),
    )
    first = replace(law, shift=shift, omega=omega, weights=weights)
    second = replace(first, log_scale=scales[1], log_density=densities[1], place=np.full(60, 2))
    chosen = both.priors_of_draws()
    assert stats.binomtest(int(np.sum(chosen == 0)), 400, 0.6).pvalue > 1e-3
    tile = both.tile(0, 60)
    np.testing.assert_array_equal(tile, np.where(chosen == 0, first.tile(0, 60), second.tile(0, 60)))
    np.testing.assert_array_equal(first.tile(0, 60), law.tile(0, 60))
    np.testing.assert_array_equal(law_from_arrays(both.arrays()).tile(0, 60), tile)
    np.testing.assert_array_equal(both.subset(np.array([5, 17])).tile(0, 2), tile[[5, 17]])
    center = np.linspace(-0.2, 0.2, 60)
    for mixed, one, other in zip(both.marginal_summary(0, 60, center), first.marginal_summary(0, 60, center), second.marginal_summary(0, 60, center)):
        np.testing.assert_allclose(mixed, 0.6 * one + 0.4 * other, rtol=1e-12)
    np.testing.assert_allclose(both.over_priors(lambda scale, density: scale + density.sum()), 0.6 * (scales[0] + densities[0].sum()) + 0.4 * (scales[1] + densities[1].sum()), rtol=1e-12)
    np.testing.assert_array_equal(law.over_priors(lambda scale, _density: scale), law.log_scale)
    np.testing.assert_allclose(component_shares(both), np.append(0.6 * component_shares(law), 0.4), rtol=1e-12)
    for wrong in ({"prior": np.array([0, 0, 2])}, {"prior": np.array([0])}, {"prior": np.array([0, 1, 1])}, {"log_scale": law.log_scale}, {"shares": np.array([0.6, 0.6])}, {"shares": None}):
        with pytest.raises(ValueError):
            replace(both, **wrong)


def test_sampled_draws_keep_their_numbers_and_their_weights():
    effects = np.random.default_rng(3).standard_normal((7, 5)).astype(np.float32)
    mean = effects.mean(axis=1, dtype=np.float64)
    law = SampledDraws(
        effects=effects, mean=mean, variance=effects.var(axis=1, dtype=np.float64), positive=np.mean(effects > 0.0, axis=1), class_index=np.arange(7) % 2, log_scale=np.arange(7.0),
        log_density=np.log([[0.5, 0.5], [0.1, 0.9]]), log_variance_grid=np.array([-2.0, 0.0]), key=(3, 4),
    )
    np.testing.assert_allclose(law.marginal_summary(2, 5, np.full(3, 0.4))[0], np.mean(np.square(effects[2:5].astype(np.float64) - 0.4), axis=1), rtol=1e-6)
    part = law.subset(np.array([1, 4, 6]))
    np.testing.assert_array_equal(part.over_priors(lambda scales, density: scales + density[part.class_index, 1]), np.array([1.0, 4.0, 6.0]) + np.log([0.9, 0.5, 0.5]))
    np.testing.assert_array_equal(part.tile(0, 3), effects[[1, 4, 6]].astype(np.float64))
    np.testing.assert_array_equal(part.random_weights(0, 3), law.random_weights(0, 7)[[1, 4, 6]])
    again = law_from_arrays(part.arrays())
    np.testing.assert_array_equal(again.tile(1, 3), part.tile(1, 3))
    np.testing.assert_array_equal(again.means(0, 3), mean[[1, 4, 6]])
    np.testing.assert_array_equal(again.random_weights(0, 3), part.random_weights(0, 3))
    assert law.shape == (7, 5) and tile_rows(law, 5 * 8 * 5) == 5
