"""The card's batch of small matrices gives LAPACK's factor, determinant, solution and inverse."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.small_matrices import SmallMatrices

cupy = _try_import_cupy()
pytestmark = pytest.mark.skipif(cupy is None, reason="needs a CUDA device")


def _matrices(count: int, size: int) -> np.ndarray:
    """I + V V' with eigenvalues over five orders of magnitude."""
    parts = np.random.default_rng(size).standard_normal((count, size, size)) * np.logspace(0, 2.5, size) / np.sqrt(size)
    return np.eye(size) + parts @ parts.swapaxes(1, 2)


@pytest.mark.parametrize("size", (40, 64, 200, 700))
def test_a_batch_gives_lapack_s_factor_determinant_solution_and_inverse(size: int) -> None:
    given = _matrices(5, size)
    side = np.random.default_rng(1).standard_normal((5, size))
    batch = SmallMatrices(cupy, 5, size)
    padded = np.broadcast_to(np.eye(batch.width), batch.matrices.shape).copy()
    padded[:, :size, :size] = np.tril(given)
    batch.matrices[...] = cupy.asarray(padded)
    batch.sides[:, :size] = cupy.asarray(side)
    batch.factor()
    batch.solve()
    inverse = cupy.full_like(batch.matrices, np.nan)
    batch.invert(inverse)
    assert not batch.failed.any()
    found = (np.tril(batch.matrices.get())[:, :size, :size], batch.log_determinant.get(), batch.sides.get()[:, :size], np.tril(inverse.get())[:, :size, :size])
    exact = np.linalg.inv(given)
    wanted = (np.linalg.cholesky(given), np.linalg.slogdet(given)[1], np.linalg.solve(given, side[..., None])[..., 0], np.tril(exact))
    allowed = 10 * size * np.finfo(float).eps * np.linalg.cond(given).max()
    for one, other in zip(found, wanted):
        assert np.abs(one - other).max() <= allowed * np.abs(other).max()


def test_a_matrix_that_is_not_positive_definite_is_flagged_and_leaves_the_others_alone() -> None:
    given = _matrices(3, 192)
    given[1, 100, 100] = -1.0
    results = []
    for chosen in ([0, 1, 2], [0, 2, 0]):
        batch = SmallMatrices(cupy, 3, 192)
        batch.matrices[...] = cupy.asarray(given[chosen])
        batch.sides[...] = 1.0
        batch.factor()
        batch.solve()
        results.append((batch.failed.get(), batch.sides.get(), batch.log_determinant.get()))
    (failed, sides, determinants), (_none, alone, alone_determinants) = results
    assert failed.tolist() == [0, 101, 0]
    np.testing.assert_array_equal(sides[[0, 2]], alone[:2])
    np.testing.assert_array_equal(determinants[[0, 2]], alone_determinants[:2])
