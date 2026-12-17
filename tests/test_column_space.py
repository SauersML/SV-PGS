"""The one rank rule against matrices whose rank is known, and against numpy's own matrix_rank."""
import numpy as np
import pytest

from sv_pgs.column_space import column_space, covariance_root, covariate_basis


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


def test_the_covariates_basis_does_not_depend_on_their_units_and_means() -> None:
    rng = np.random.default_rng(4)
    first, second = rng.standard_normal((2, 200))
    plain = covariate_basis(np.column_stack([np.ones(200), first, second]))
    # A mean of 7 and a spread of 1e-9, a unit of 1e12, one that is constant but for the rounding of its values, and one that the others make up.
    odd = np.column_stack([np.ones(200), 7.0 + 1e-9 * first, 1e12 * second, np.full(200, 0.1) * 3.0, first - 2.0 * second])
    basis = covariate_basis(odd)
    for columns, coefficients, covariates in ((*plain, np.column_stack([np.ones(200), first, second])), (*basis, odd)):
        assert columns.shape == (200, 3) and np.all(columns[:, 0] == 1.0)
        np.testing.assert_allclose(columns.T @ columns, 200.0 * np.eye(3), rtol=0, atol=1e-11)
        # Here the covariates' own digits count: 7 and its rounding, times a coefficient of 1e9.
        np.testing.assert_allclose(covariates @ coefficients, columns, rtol=0, atol=1e-5)
    # 7 + 1e-9 x holds x to about seven digits.
    np.testing.assert_allclose(basis.columns @ basis.columns.T, plain.columns @ plain.columns.T, rtol=0, atol=1e-5)
    assert np.all(basis.coefficients[3] == 0.0)


def test_an_intercept_alone_and_constant_covariates_have_the_intercept_for_a_basis() -> None:
    for others in (np.zeros((9, 0)), np.zeros((9, 2)), np.full((9, 1), 7.1)):
        columns, coefficients = covariate_basis(np.column_stack([np.ones(9), others]))
        np.testing.assert_array_equal(columns, np.ones((9, 1)))
        np.testing.assert_array_equal(coefficients, np.eye(1 + others.shape[1], 1))


def test_a_covariance_is_its_root_times_the_root() -> None:
    half = np.random.default_rng(5).standard_normal((4, 2))
    root = covariance_root(half @ half.T)
    np.testing.assert_allclose(root @ root.T, half @ half.T, atol=1e-13)


def test_no_columns_and_zero_columns_span_nothing() -> None:
    for columns in (np.zeros((5, 0)), np.zeros((5, 2)), np.linalg.qr(np.zeros((5, 0)), mode="r")):
        left, singular, right = column_space(columns)
        assert left.shape == (columns.shape[0], 0) and singular.shape == (0,) and right.shape == (columns.shape[1], 0)


def test_the_rule_counts_the_matrixs_rows_not_the_triangles() -> None:
    # Between the two thresholds, 2 eps and 1000 eps: a direction the matrix's own size calls rounding.
    triangle = np.diag([1.0, 100 * np.finfo(np.float64).eps])
    assert column_space(triangle)[1].size == 2 and column_space(triangle, rows=1000)[1].size == 1
