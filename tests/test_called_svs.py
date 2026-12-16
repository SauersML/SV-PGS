"""benchmarks/called_svs.py: its fit against a dense one, and what the two kinds of rows state."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import multivariate_normal

from benchmarks.called_svs import METHODS, SCENARIOS, HERITABILITIES, Size, call, fit, naive_rows, replicate
from benchmarks.summarize import FITS


def test_the_fit_is_the_posterior_at_the_largest_marginal_likelihood() -> None:
    rng = np.random.default_rng(1)
    kind, scale = np.repeat([0, 1], [8, 4]), rng.uniform(0.5, 2.0, 12)
    design = rng.standard_normal((250, 12))
    trait = design @ (rng.standard_normal(12) * np.sqrt(np.array([0.05, 0.4])[kind] * scale)) + rng.standard_normal(250)
    found = fit(design.T @ design, design.T @ trait, float(trait @ trait), 250, scale, kind)

    def loss(logs: np.ndarray) -> float:
        covariance = (design * np.exp(logs[kind]) * scale) @ design.T + np.exp(logs[2]) * np.eye(250)
        return -multivariate_normal.logpdf(trait, cov=covariance)

    logs = minimize(loss, np.log([0.1, 0.1, 1.0]), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 2000}).x
    prior, noise = np.exp(logs[kind]) * scale, np.exp(logs[2])
    posterior = np.linalg.inv(design.T @ design / noise + np.diag(1.0 / prior))
    assert found.converged
    assert found.variance == pytest.approx(prior, rel=1e-3)
    assert found.mean == pytest.approx(posterior @ design.T @ trait / noise, abs=1e-4)
    assert found.deviation == pytest.approx(np.sqrt(np.diag(posterior)), rel=1e-3)


def test_a_naive_row_fills_with_the_mean_of_the_called_and_states_that_it_is_exact() -> None:
    called = np.array([True, True, True, True, False, False])
    calls = call(np.random.default_rng(0), np.zeros((6, 2), dtype=np.uint8), called)
    calls.no_call[:] = ~called
    calls.values[:] = [[0, 0, 2, 2, 0, 0], [0, 1, 1, 2, 0, 0]]
    codes, stated = naive_rows(calls, np.array([[0], [0], [127], [127], [0], [127]], dtype=np.uint8))
    assert codes[:, 0].tolist() == [0, 0, 254, 254, 0, 254]
    assert codes[:, 1].tolist() == [0, 127, 127, 254, 127, 127]
    assert stated.tolist() == [1.0, 1.0]


def test_the_package_s_rows_state_their_true_r2_and_every_fit_has_its_row() -> None:
    rows = replicate(0, Size(people=5_000, tested=1_000, blocks=12))
    assert len(rows) == len(METHODS) * len(SCENARIOS) * len(HERITABILITIES)
    assert len({(row["scenario"], row["heritability"], row["method"]) for row in rows}) == len(rows)
    first = {row["method"]: row for row in rows[: len(METHODS)]}
    for which in ("paired", "alone"):
        assert first["package"][f"stated_r2_{which}"] == pytest.approx(first["package"][f"true_r2_{which}"], abs=0.08)
        assert first["naive"][f"stated_r2_{which}"] == pytest.approx(1.0) and first["naive"][f"true_r2_{which}"] < 0.7
    assert set(FITS) - set(rows[0]) == {"cores", "peak_gb", "tool", "note"}
