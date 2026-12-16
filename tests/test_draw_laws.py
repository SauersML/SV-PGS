"""``draw_laws``: a model's posterior draws, read a tile of rows at a time, and the sweeps' generator against
Philox4x32-10's published known-answer vectors."""
from __future__ import annotations


import numpy as np
import pytest

from sv_pgs.draw_laws import DenseDraws, SweepDraws, law_from_arrays, sweep_uniforms, tile_rows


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


def test_a_sweeps_uniforms_are_philoxs_words_at_the_member_and_the_sweep():
    generator = np.random.default_rng(921)
    ids = np.r_[np.array([0, 1, 2**32 - 1, 2**32, 2**64 - 1], dtype=np.uint64), generator.integers(0, 2**64 - 1, size=100, dtype=np.uint64)]
    for key in ((0, 0), (17, 29), (0xFFFFFFFF, 0xFFFFFFFF)):
        for sweep in (0, 1, 63, 2**32 - 1):
            node, normal = sweep_uniforms(ids, sweep, key)
            for row, member in enumerate(ids.tolist()):
                a, b, c, d = _philox4x32((member & 0xFFFFFFFF, member >> 32, sweep, 0), key)
                # genrand_res53: 27 bits of one word and 26 of the next.
                assert node[row] == ((a >> 5) * 2**26 + (b >> 6)) / 2**53
                assert normal[row] == min(((c >> 5) * 2**26 + (d >> 6) + 0.5) / 2**53, np.nextafter(1.0, 0.0))
            assert np.all((normal > 0.0) & (normal < 1.0))
    assert sweep_uniforms(ids[:0], 0, (0, 0))[0].shape == (0,)


def _law(rows: int = 97, draws: int = 13) -> SweepDraws:
    generator = np.random.default_rng(1)
    return SweepDraws(
        class_index=generator.integers(0, 2, rows), log_scale=generator.normal(-1.0, 0.3, rows), log_density=np.log(np.full((2, 9), 1.0 / 9.0)),
        log_variance_grid=np.linspace(-7.0, 1.0, 9), shift=generator.normal(0.0, 3.0, rows), omega=generator.uniform(20.0, 200.0, rows),
        values=generator.normal(size=(rows, draws)).astype(np.float32),
    )


def test_the_sweeps_draws_are_the_same_numbers_by_tile_by_subset_and_from_their_arrays():
    law = _law()
    whole = law.tile(0, 97)
    np.testing.assert_array_equal(whole, np.concatenate([law.tile(start, min(start + 10, 97)) for start in range(0, 97, 10)]))
    np.testing.assert_array_equal(np.asarray(law), whole)
    chosen = np.array([3, 40, 41, 96])
    part = law.subset(chosen)
    np.testing.assert_array_equal(part.tile(0, 4), whole[chosen])
    np.testing.assert_array_equal(part.shift, law.shift[chosen])
    np.testing.assert_array_equal(np.asarray(law_from_arrays(law.kind, law.arrays())), whole)
    assert tile_rows(law, 1) == 1 and tile_rows(DenseDraws(whole), 8 * 13 * 5) == 5


def test_the_sweeps_draws_are_checked_when_they_are_made():
    arrays = _law().arrays()
    for name, wrong in (
        ("values", arrays["values"].astype(np.float64)), ("values", arrays["values"][:-1]), ("values", np.full_like(arrays["values"], np.nan)),
        ("shift", arrays["shift"][:-1]), ("omega", -arrays["omega"]), ("class_index", arrays["class_index"] + 1), ("log_variance_grid", np.zeros(8)),
    ):
        with pytest.raises(ValueError):
            SweepDraws(**{**arrays, name: wrong})
