"""Scratch check: BlockPoints is the engine's mean field and EP on one block."""
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from benchmarks.block_fit import BlockPoints
from sv_pgs.mean_field import MeanFieldFixedPoints
from sv_pgs.small_n import _DenseFixedPoints
from tests.test_exact_posterior import _problem, _DRAWS, _BYTES


def test_same():
    statistics, prior, hyper, _w = _problem(linked=True)
    design, target = np.asarray(statistics.projected), np.asarray(statistics.projected_target)
    gram, score, square = design.T @ design, design.T @ target, float(target @ target)
    with ThreadPoolExecutor(1) as pool:
        mine = BlockPoints(prior, [gram], [score], 1.0, "bound", pool, square, 318.0, True, 1e-10)
        (a,) = mine([hyper])
        theirs = MeanFieldFixedPoints(statistics, prior, 1.0, _DRAWS, _BYTES)
        (b,) = theirs([hyper])
        print(mine.noise, theirs.noise, mine.evidence, theirs.profile["elbo"])
        np.testing.assert_allclose(a.mean, b.mean, atol=1e-4)
        np.testing.assert_allclose(mine.evidence, theirs.profile["elbo"], atol=1e-4)
        np.testing.assert_allclose(a.evidence_offset, b.evidence_offset, atol=1e-2)
        directions = np.random.default_rng(1).normal(size=(4, 3))
        for x, y in zip(a.posterior.cavity_response(directions, directions[::-1]), b.posterior.cavity_response(directions, directions[::-1])):
            np.testing.assert_allclose(x, y, rtol=2e-2, atol=2e-2 * np.abs(y).max())
        other = _DenseFixedPoints(statistics, prior, hyper, 1.0, _DRAWS, _BYTES)
        (d,) = other([hyper])
        ep = BlockPoints(prior, [gram], [score], other.noise, "ep", pool, square, 318.0, False, 1e-12)
        (c,) = ep([hyper])
        np.testing.assert_allclose(c.mean, d.mean, atol=1e-4)
        np.testing.assert_allclose(c.cavity.precision, d.cavity.precision, rtol=1e-2)
