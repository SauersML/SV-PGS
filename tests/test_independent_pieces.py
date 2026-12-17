"""The number of independent pieces, on records made of a known number of them."""
import numpy as np

from benchmarks.independent_pieces import CASES, gram, measured


def test_blocks_of_copies_are_counted():
    random, people, blocks, copies, windows = np.random.default_rng(2), 400, 30, 12, 24
    grams = []
    for _window in range(windows):
        records = random.binomial(2, 0.3, size=(blocks, people)).astype(np.int8)
        grams.append(gram(np.repeat(records, copies, axis=0), 0.05).astype(np.float64))
    found = measured(grams, 0, 10.0 * windows)
    pieces = 10 * windows * blocks
    np.testing.assert_allclose(found["pieces"][0], pieces, rtol=0.05)
    assert found["pieces"][1] < 0.05 * pieces
    # Every piece's share of the data is the same, w = g N / pieces.
    for size, strength in CASES:
        each = strength * size / pieces
        np.testing.assert_allclose(found[f"curvature, {size} people, g {strength:g}"][0], pieces / 2 * (each / (1 + each)) ** 2, rtol=0.1)
