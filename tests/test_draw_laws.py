"""``draw_laws``: a model's draws, read a tile of rows at a time, and their weights, whose generator is checked against Philox4x32-10's published
known-answer vectors."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sv_pgs.draw_laws import _WEIGHT_STREAM, SampledDraws, _uniforms, tile_rows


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
        found = _uniforms(ids, draws, key)
        for row, member in enumerate(ids.tolist()):
            for column, draw in enumerate(draws.tolist()):
                a, b, _c, _d = _philox4x32((member & 0xFFFFFFFF, member >> 32, draw, _WEIGHT_STREAM), key)
                # genrand_res53: 27 bits of one word and 26 of the next.
                assert found[row, column] == ((a >> 5) * 2**26 + (b >> 6)) / 2**53
    assert _uniforms(ids[:0], draws, (0, 0)).shape == (0, draws.size) and _uniforms(ids, draws[:0], (0, 0)).shape == (ids.size, 0)


def test_a_model_s_draws_keep_their_numbers_and_their_weights():
    effects = np.random.default_rng(3).standard_normal((7, 5)).astype(np.float32)
    draws = SampledDraws(
        effects=effects, mean=effects.mean(axis=1, dtype=np.float64), variance=effects.var(axis=1, dtype=np.float64), positive=np.mean(effects > 0.0, axis=1),
        prior_variance=np.arange(7.0), key=(3, 4),
    )
    chosen = np.array([1, 4, 6])
    part = draws.subset(chosen)
    np.testing.assert_array_equal(part.tile(0, 3), effects[chosen].astype(np.float64))
    np.testing.assert_array_equal(part.prior_variance, [1.0, 4.0, 6.0])
    np.testing.assert_array_equal(part.random_weights(0, 3), draws.random_weights(0, 7)[chosen])
    again = SampledDraws.from_arrays(part.arrays())
    for name in ("effects", "mean", "variance", "positive", "prior_variance"):
        np.testing.assert_array_equal(getattr(again, name), getattr(draws, name)[chosen])
    np.testing.assert_array_equal(again.random_weights(0, 3), part.random_weights(0, 3))
    assert draws.shape == (7, 5) and tile_rows(draws, 5 * 8 * 5) == 5 and tile_rows(draws, 1) == 1
    for wrong in ({"mean": np.zeros(6)}, {"effects": np.full((7, 5), np.nan)}):
        with pytest.raises(ValueError):
            replace(draws, **wrong)
