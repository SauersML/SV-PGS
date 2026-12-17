"""The covariates of models that are fitted side by side (``sv_pgs.shared_covariates``)."""
from __future__ import annotations

import numpy as np

from sv_pgs.shared_covariates import Adjusted, shared_covariates


def test_each_model_reads_its_own_covariates_and_a_column_that_several_have_is_there_once() -> None:
    generator = np.random.default_rng(1)
    training = generator.random((60, 3)) < 0.8
    age, dates = generator.standard_normal(60), generator.standard_normal((60, 3))
    # Per trait a constant, the age and a column of its own, all 0 where the trait has no target.
    covariates = np.column_stack([np.where(training[:, [trait]], np.column_stack([np.ones(60), age, dates[:, trait]]), 0.0) for trait in range(3)])
    chosen = np.kron(np.eye(3, dtype=bool), np.ones(3, dtype=bool))
    found = shared_covariates(covariates, chosen, training)
    assert found[0].values.shape == (60, 5) and all(own.values is found[0].values for own in found)
    for model, own in enumerate(found):
        counts = training[:, model]
        np.testing.assert_array_equal(own.own[counts], covariates[counts][:, chosen[model]])
        np.testing.assert_array_equal(own.common, [0, 1])
        np.testing.assert_array_equal(own.own[training.any(axis=1), 1], age[training.any(axis=1)])


def test_a_model_alone_has_its_covariates_as_they_are() -> None:
    covariates = np.random.default_rng(2).standard_normal((20, 4))
    chosen = np.array([[True, False, True, True]])
    found, = shared_covariates(covariates, chosen, np.ones((20, 1), dtype=bool))
    np.testing.assert_array_equal(found.own, covariates[:, [0, 2, 3]])
    np.testing.assert_array_equal(found.common, np.arange(3))
    alone = Adjusted.alone(covariates)
    np.testing.assert_array_equal(alone.own, covariates)
    np.testing.assert_array_equal(alone.common, np.arange(4))
