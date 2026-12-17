"""The strongest correlation across a cut, on a matrix with known ones."""
import numpy as np

from benchmarks.ld_pieces import cut_costs, priced, strongest


def test_strongest_correlation_across_each_cut():
    squares = np.eye(12, dtype=np.float32)
    # Two blocks that meet at 6 with one pair of r = .6 across, and a pair of r = .98 inside the second block.
    for start, stop, value in ((0, 6, 0.8), (6, 12, 0.7)):
        block = squares[start:stop, start:stop]
        block[block == 0] = value
    for one, other, r in ((5, 7, 0.6), (8, 9, 0.98)):
        squares[one, other] = squares[other, one] = r * r
    background = 0.01
    found = strongest(squares - np.float32(background), background, np.array([0, 6, 12]))
    assert found == {"median": 0.6, "upper_tenth": 0.6, "largest": 0.6, "over 0.5": 1.0, "over 0.9": 0.0, "over 0.97": 0.0}
    assert strongest(squares - np.float32(background), background, np.array([0, 6, 9, 12]))["largest"] == 0.98
    cuts, _price = priced(cut_costs(squares - np.float32(background)), 12 * 6.0)
    np.testing.assert_array_equal(cuts, [0, 6, 12])
