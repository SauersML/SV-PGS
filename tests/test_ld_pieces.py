"""The strongest correlation across a cut, on a matrix with known ones; and the package's directions as a preparation."""
import numpy as np

from benchmarks.ld_pieces import System, cut_costs, directed, partners, priced, products_needed, strongest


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
    assert found == {"each": [0.6], "over 0.5": 1.0, "over 0.9": 0.0, "over 0.97": 0.0}
    assert strongest(squares - np.float32(background), background, np.array([0, 6, 9, 12]))["each"] == [0.6, 0.98]
    # Records 5 and 7 are partners across 6, 8 and 9 across 9; the other pairs across 9 have r^2 = .7.
    assert partners(squares - np.float32(background), background, np.array([0, 6, 12])) == {"over 0.5": round(2 / 12, 4), "over 0.7": 0.0, "over 0.9": 0.0}
    assert partners(squares - np.float32(background), background, np.array([0, 6, 9, 12]))["over 0.9"] == round(2 / 12, 4)
    cuts, _price = priced(cut_costs(squares - np.float32(background)), 12 * 6.0)
    np.testing.assert_array_equal(cuts, [0, 6, 12])


def test_directions_prepare_a_solve_with_few_products():
    random, people, records = np.random.default_rng(4), 600, 240
    # Twelve directions of the people carry nearly all the records.
    genotypes = random.standard_normal((people, 12)) @ random.standard_normal((12, records)) + 0.05 * random.standard_normal((people, records))
    genotypes = ((genotypes - genotypes.mean(axis=0)) / genotypes.std(axis=0)).astype(np.float32)
    gram = genotypes.T.astype(np.float64) @ genotypes
    prior = 10.0 ** random.uniform(-4, -1, records)
    system, rights = System(gram, prior, 0.5), random.standard_normal((records, 3))
    row = directed(genotypes, np.full((people, 1), people**-0.5, dtype=np.float32), np.array([0, 100, 240]), 40, {"one": (system, None, None, None)}, rights, 1)
    plain = products_needed(system, rights, lambda values: values / system.diagonal[:, None])
    assert row["directions"] <= 40 and row["blocks"] == 2 and 0.0 <= row["left"] < 0.01
    assert row["one"][1] < plain[1] / 2
