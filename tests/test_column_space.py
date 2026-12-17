"""The one rank rule against matrices whose rank is known, and against numpy's own matrix_rank."""
import numpy as np
import pytest

from sv_pgs.column_space import column_space


@pytest.mark.parametrize("lost", [0, 1, 2])
@pytest.mark.parametrize("scale", [1e-150, 1.0, 1e150])
def test_the_column_space_is_the_dense_one_when_columns_repeat(lost, scale) -> None:
    rng = np.random.default_rng(3)
    free = rng.standard_normal((50, 4 - lost))
    columns = scale * np.column_stack([free, free[:, :lost] @ rng.standard_normal((lost, lost))])
    left, singular, right = column_space(columns)
    assert left.shape == (50, 4 - lost) and right.shape == (4, 4 - lost) and np.linalg.matrix_rank(columns) == 4 - lost
    basis = np.linalg.qr(free)[0]
    np.testing.assert_allclose(left @ left.T, basis @ basis.T, atol=1e-12)
    np.testing.assert_allclose((left * singular) @ right.T, columns, atol=1e-13 * np.abs(columns).max())
    # The triangular factor has the same rank, singular values and right space, at the matrix's own number of rows.
    _left, from_triangle, right_too = column_space(np.linalg.qr(columns, mode="r"), rows=50)
    np.testing.assert_allclose(from_triangle, singular, rtol=1e-12)
    np.testing.assert_allclose(right_too @ right_too.T, right @ right.T, atol=1e-12)


def test_no_columns_and_zero_columns_span_nothing() -> None:
    for columns in (np.zeros((5, 0)), np.zeros((5, 2)), np.linalg.qr(np.zeros((5, 0)), mode="r")):
        left, singular, right = column_space(columns)
        assert left.shape == (columns.shape[0], 0) and singular.shape == (0,) and right.shape == (columns.shape[1], 0)


def test_the_rule_counts_the_matrixs_rows_not_the_triangles() -> None:
    # Between the two thresholds, 2 eps and 1000 eps: a direction the matrix's own size calls rounding.
    triangle = np.diag([1.0, 100 * np.finfo(np.float64).eps])
    assert column_space(triangle)[1].size == 2 and column_space(triangle, rows=1000)[1].size == 1
