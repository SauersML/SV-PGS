"""Made-up relations between diseases that follow what papers report, and the published ways to use them."""

import numpy as np
import pytest

from benchmarks.prior_study import known_ways


def test_added_data_with_their_own_variance_give_the_posterior_mean_from_all_traits() -> None:
    """Independent records of one gram ``size`` and normal effects: with what the sums really are, one fit of each is exact."""
    rng = np.random.default_rng(2)
    loads = rng.normal(size=(6, 2))
    correlation = known_ways.positive(loads @ loads.T + np.diag(rng.uniform(0.5, 2.0, 6)))
    curvature, slope, size, variance = np.array([0.001, 0.002, 0.01, 0.05, 0.1, 0.16]), np.array([3.4, 3.2, 2.7, 2.1, 1.9, 1.75]), 5_000.0, 2e-3
    shared = known_ways.positive(np.eye(6) + 0.3 * (1.0 - np.eye(6)))
    errors = shared * np.sqrt(np.outer(curvature, curvature))
    weights, precision = known_ways.added_associations(correlation, errors, slope, size * variance)
    noise, spread, passed = known_ways.of_the_sum(correlation, errors, slope, weights, precision)
    ours = (passed * variance * spread * precision / (noise + variance * spread * size * precision**2))[:, None] * weights
    reach = size * curvature * slope
    among = variance * correlation * np.outer(reach, reach) + size * errors
    assert ours == pytest.approx(np.linalg.solve(among, (variance * correlation * reach).T).T, rel=1e-6)


def test_ld_score_regression_finds_the_correlation_beside_shared_errors() -> None:
    rng = np.random.default_rng(3)
    reach, truth, shared, parts = np.array([0.5, 0.4]), 0.6, 0.3, []
    for _part in range(10):
        score = rng.gamma(2.0, 2.0, 20_000)
        cover = truth * np.outer(reach, reach)
        np.fill_diagonal(cover, reach**2)
        z = np.sqrt(score)[:, None] * (rng.standard_normal((20_000, 2)) @ np.linalg.cholesky(cover).T) + rng.standard_normal((20_000, 2)) @ np.linalg.cholesky(np.array([[1.0, shared], [shared, 1.0]])).T
        weight = 1.0 / (1.0 + score) ** 2
        parts.append({
            "errors": np.eye(2), "slope": reach, "ld_powers": np.array([np.sum(weight * score**power) for power in range(3)]),
            "ld_products": np.stack([z.T @ (z * (weight * score**power)[:, None]) for power in range(2)]),
        })
    assert known_ways.genetic_correlations(parts, 2.0)[0, 1] == pytest.approx(truth, abs=0.1)
