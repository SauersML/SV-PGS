"""The covariates of models that are fitted side by side (``covariates.shared_covariates``)."""
from __future__ import annotations

import numpy as np

from sv_pgs.covariates import Adjusted, CovariateBasis, covariate_basis, shared_covariates


def _three_traits() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per trait a constant, the age and a column of its own, all 0 where the trait has no target. The third has the second's people."""
    generator = np.random.default_rng(1)
    training = generator.random((60, 3)) < 0.8
    training[:, 2] = training[:, 1]
    age, dates = 50.0 + 1e-3 * generator.standard_normal(60), generator.standard_normal((60, 3))
    covariates = np.column_stack([np.where(training[:, [trait]], np.column_stack([np.ones(60), age, dates[:, trait]]), 0.0) for trait in range(3)])
    return covariates, np.kron(np.eye(3, dtype=bool), np.ones(3, dtype=bool)), training


def test_each_model_has_a_basis_of_its_own_covariates_over_its_own_people() -> None:
    covariates, chosen, training = _three_traits()
    found = shared_covariates(covariates, chosen, training)
    assert all(own.values is found[0][0].values for own, _coefficients in found)
    for (own, coefficients), row, counts in zip(found, chosen, training.T):
        np.testing.assert_allclose(own.own[counts], covariates[counts][:, row] @ coefficients, atol=1e-7)
        np.testing.assert_allclose(own.own[counts].T @ own.own[counts], np.count_nonzero(counts) * np.eye(3), atol=1e-9)
        assert not own.own[~counts].any()


def test_a_model_s_covariates_have_the_same_bits_alone_and_models_that_agree_have_the_same_columns() -> None:
    covariates, chosen, training = _three_traits()
    found = shared_covariates(covariates, chosen, training)
    for model, (own, coefficients) in enumerate(found):
        (alone, its_coefficients), = shared_covariates(covariates, chosen[[model]], training[:, [model]])
        np.testing.assert_array_equal(own.own, alone.own)
        np.testing.assert_array_equal(coefficients, its_coefficients)
    twice = shared_covariates(covariates, chosen[[0, 0]], training[:, [0, 0]])
    assert twice[0][0].values.shape == (60, 3) and np.array_equal(twice[0][0].columns, twice[1][0].columns)


def test_a_basis_that_is_kept_is_asked_for_once_for_all_models_that_agree() -> None:
    covariates, chosen, training = _three_traits()
    asked: list[np.ndarray] = []

    def turned(own: np.ndarray) -> CovariateBasis:
        asked.append(own)
        columns, coefficients = covariate_basis(own)
        return CovariateBasis(-columns, -coefficients)

    chosen[2], covariates[:, 6:] = chosen[1], 0.0
    found, turned_round = shared_covariates(covariates, chosen, training), shared_covariates(covariates, chosen, training, turned)
    assert len(asked) == 2 and np.array_equal(asked[1], covariates[training[:, 1]][:, 3:6])
    for (own, coefficients), (other, its_coefficients) in zip(found, turned_round, strict=True):
        np.testing.assert_array_equal(own.own, -other.own)
        np.testing.assert_array_equal(coefficients, -its_coefficients)


def test_the_directions_are_those_of_everybody_whoever_counts_for_the_model() -> None:
    generator = np.random.default_rng(3)
    covariates, training = np.column_stack([np.ones(60), 50.0 + generator.standard_normal((60, 3))]), generator.random((60, 2)) < 0.5
    chosen = np.array([[True, True, True, False], [True, True, True, False]])
    (first, _coefficients), (second, _its_coefficients) = shared_covariates(covariates, chosen, training)
    assert first.everybody is second.everybody and not np.array_equal(first.columns, second.columns)
    assert first.directions.shape == (60, 2)
    np.testing.assert_allclose(first.directions.T @ first.directions, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(first.directions.sum(axis=0), 0.0, atol=1e-12)
    centred = covariates[:, 1:3] - covariates[:, 1:3].mean(axis=0)
    np.testing.assert_allclose(first.directions @ (first.directions.T @ centred), centred, atol=1e-12)
    # Among a model's own people they are theirs alone, and a covariate that doesn't vary there has none.
    own = training[:, 0] & (covariates[:, 1] > 50.0)
    among, there = first.directions_among(own.astype(np.float64)), covariates[own][:, 1:3] - covariates[own][:, 1:3].mean(axis=0)
    assert not among[~own].any()
    np.testing.assert_allclose(among.T @ among, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(among[own] @ (among[own].T @ there), there, atol=1e-12)
    apart = Adjusted.alone(np.column_stack([np.ones(60), own, covariates[:, 1]]))
    assert apart.directions.shape == (60, 2) and apart.directions_among(own.astype(np.float64)).shape == (60, 1)
    # With weights they are orthogonal to the intercept and to each other as these count, and every covariate's differences from its weighted mean lie along them.
    weights = np.where(own, generator.uniform(0.01, 0.2, 60), 0.0)
    among, root = first.directions_among(weights), np.sqrt(weights)
    there = root[:, None] * (covariates[:, 1:3] - weights @ covariates[:, 1:3] / weights.sum())
    assert not among[~own].any()
    np.testing.assert_allclose(among.T @ among, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(root @ among, 0.0, atol=1e-12)
    np.testing.assert_allclose(among @ (among.T @ there), there, atol=1e-12)
