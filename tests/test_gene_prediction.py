"""The calculated scores of the gene study are the posterior means they claim to be."""
from __future__ import annotations

import numpy as np
import pytest

from benchmarks.prior_study import gene_prediction


def test_with_normal_effects_the_scores_are_the_best_linear_ones():
    # Every effect is there: the posterior mean is C (C + E)^-1 y, C = own I + shared for two variants of one gene.
    rng = np.random.default_rng(0)
    column, precision = np.repeat(np.arange(3), 4), np.array([3.0, 0.0, 40.0, 7.0, 1.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0])
    estimate, shared, own = np.where(precision > 0, rng.standard_normal(12), 0.0), 0.7, 0.3
    covariance = shared * (column[:, None] == column) + own * np.eye(12)
    seen = precision > 0
    expected = covariance[:, seen] @ np.linalg.solve(covariance[np.ix_(seen, seen)] + np.diag(1 / precision[seen]), estimate[seen])
    found = gene_prediction.together(column, precision, estimate, 3, shared, own, causal=1.0)
    np.testing.assert_allclose(found, expected, atol=2e-3)
    assert found[1] != 0.0 and np.all(found[8:] == pytest.approx(0.0, abs=1e-12))
    np.testing.assert_allclose(gene_prediction.alone(precision, estimate, [(1.0, own + shared)]), precision * estimate / (precision + 1.0))
