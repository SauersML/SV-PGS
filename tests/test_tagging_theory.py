"""The arithmetic of benchmarks/tagging_theory.py, without the tree simulator."""
import numpy as np

from benchmarks.tagging_theory import explained, left_out, predict


def test_left_out_weights_are_the_ridge_weights_on_all_other_records():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((7, 60))
    gram, penalty, rows = x @ x.T / 60, 0.05, np.array([2, 5])
    weights = left_out(gram, rows, penalty)
    for column, row in enumerate(rows):
        others = np.delete(np.arange(7), row)
        direct = np.linalg.solve(gram[np.ix_(others, others)] + penalty * np.eye(6), gram[others, row])
        np.testing.assert_allclose(weights[others, column], direct, rtol=1e-9)
        assert weights[row, column] == 0.0


def test_a_copy_is_predicted_whole_and_an_unlinked_variant_not_at_all():
    rng = np.random.default_rng(1)
    haplotypes = (rng.random((6, 9_000)) < 0.3).astype(np.float32)
    haplotypes[3] = haplotypes[0]
    taught, choosing, home = (haplotypes[:, part] for part in (slice(0, 6_000), slice(6_000, 7_500), slice(7_500, None)))
    own = np.array([0, 1, 5])
    result = predict(taught, taught[own], own, {"choosing": (choosing, choosing[own]), "home": (home, home[own])}, (np.arange(6.0), own + 0.0))
    assert result["best"][0] == 3
    np.testing.assert_allclose(result["single"][3, 0], 1.0, rtol=1e-6)
    np.testing.assert_allclose(result["single"][4, 1], np.corrcoef(taught[4], taught[1])[0, 1] ** 2, atol=1e-6)
    assert result["single"][0, 0] == 0.0
    assert result["r2_home"][0] > 0.99 and result["slope_home"][0] > 0.99
    assert abs(result["r2_home"][1]) < 0.02
    assert result["two_home"][0] > 0.99 and result["strong_home"][0] > 0.98 and np.abs(result["two_home"][1:]).max() < 0.02
    np.testing.assert_allclose(explained(home[own], home[own]), 1.0)
