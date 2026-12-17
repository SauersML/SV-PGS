import numpy as np
import pytest

from benchmarks.sv_links import linked, shares


def test_svs_are_counted_by_their_frequency_and_their_best_neighbour():
    rng = np.random.default_rng(3)
    small = (rng.random((40, 2_000)) < np.repeat([0.02, 0.3], 20)[:, None]).astype(np.uint8)
    unlinked, still = (rng.random((3, 2_000)) < 0.003).astype(np.uint8), np.zeros((1, 2_000), dtype=np.uint8)
    unlinked[:, 0] = 1
    copies = np.repeat(small[20:22], 1, axis=0)
    counts = linked(np.vstack([small, copies, unlinked, still]), np.arange(46) >= 40, 0)
    assert counts.sum(axis=(1, 2)).tolist() == [5, 5]  # the record that doesn't vary is left out
    assert counts[0, 0].tolist() == [3, 0, 0, 0] and counts[0, 1].sum() == 0
    assert counts[0, 2].sum() == 2 and counts[0, 2, 1:3].sum() == 0  # linked in full unless their twin is one of the small variants asked


def test_the_same_links_at_other_frequencies_differ_only_before_the_frequencies_are_made_alike():
    in_band = np.array([[0.8, 0.2, 0, 0], [0.5, 0.3, 0.1, 0.1], [0.1, 0.2, 0.3, 0.4]])
    simulated, real = (in_band * np.array(numbers)[:, None] for numbers in ([100, 100, 200], [300, 50, 50]))
    found = shares(np.array([[simulated, simulated], [real, real]]))
    assert found[0, 0, 0] == pytest.approx([0.375, 0.225, 0.175, 0.225]) and found[1, 0, 0, 0] == pytest.approx(0.675)
    np.testing.assert_allclose(found[:, :, 4], np.broadcast_to(found[0, 0, 0], (2, 2, 4)))
    np.testing.assert_allclose(found[:, :, 1:4], np.broadcast_to(in_band, (2, 2, 3, 4)))
