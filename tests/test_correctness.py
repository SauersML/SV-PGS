"""The measuring behind ``benchmarks/results/correctness``: known posteriors get the coverage they have."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from benchmarks import correctness


def test_an_exact_posterior_holds_ninety_percent_whatever_its_number_of_draws() -> None:
    normal = np.random.default_rng(1).standard_normal((40_000, 66))
    mean, true, draws = normal[:, 0], normal[:, 0] + normal[:, 1], normal[:, :1] + normal[:, 2:]
    held = correctness.inside(true, draws).mean()
    share, ratio = correctness.stated(true, mean, np.ones(true.size))
    assert abs(held - 0.9) < 0.006 and abs(share - 0.9) < 0.006 and abs(ratio - 1.0) < 0.02
    assert abs(correctness.stated(true, mean, np.full(true.size, 0.5))[1] - 2.0) < 0.04


@pytest.mark.parametrize("maximized", ["evidence", "bound"])
def test_the_closed_form_finds_the_variance_of_the_highest_evidence(monkeypatch: pytest.MonkeyPatch, maximized: str) -> None:
    """The learned variance and noise against the trait's own density: with the covariates out it is normal with covariance
    noise + factor Z'Z. The bound takes from it half the log of the product of the precision's diagonal over its determinant."""
    monkeypatch.setattr(correctness, "TRAINED", 60)
    monkeypatch.setattr(correctness, "SCORED", 20)
    monkeypatch.setattr(correctness, "RECORDS", 30)
    draw = correctness.drawn(correctness.Setting("strong", 1.0, 0.5), 3)
    found = correctness.closed_form(draw, maximized, "independent")
    genotypes, scale = correctness.standardized(draw)
    weighted = np.exp(0.5 * (draw.log_scale + draw.nodes[-1]))[:, None] * scale[:, None] * genotypes[:, :60]
    basis = np.linalg.qr(np.column_stack([draw.covariates[:60], np.eye(60)]))[0][:, draw.covariates.shape[1] : 60]

    def height(factor: float, noise: float) -> float:
        design = weighted @ basis
        value = multivariate_normal(cov=noise * np.eye(basis.shape[1]) + factor * design.T @ design).logpdf(basis.T @ draw.trait[:60])
        precision = design @ design.T / noise + np.eye(30) / factor
        return value - (0.5 * (np.log(np.diag(precision)).sum() - np.linalg.slogdet(precision)[1]) if maximized == "bound" else 0.0)

    factor, noise = found["learned_variance"], found["noise"] * draw.noise
    best = height(factor, noise)
    assert all(height(factor * a, noise * b) < best for a, b in ((1.05, 1.0), (0.95, 1.0), (1.0, 1.05), (1.0, 0.95), (1.05, 0.95), (0.95, 1.05)))


def test_the_package_with_the_true_prior_is_the_independent_posterior_at_the_true_variance() -> None:
    """The same draw fitted and in closed form: a score, a variance or an effect read in the wrong unit, or draws taken for
    deviations, would show here. What the fit replaces is put back: later fits in this process score as before."""
    from benchmarks.prior_study import arms, traits
    from sv_pgs import stage2_wiring

    replaced = arms.engine_scores, traits.FIT_ANNOTATIONS, stage2_wiring.pass_costs
    draw = correctness.drawn(correctness.SETTINGS["strong_ld_1_causal_h0.2"], 1000)
    fitted, known = correctness.by_the_package(draw, "oracle"), correctness.closed_form(draw, None, "independent")
    assert (arms.engine_scores, traits.FIT_ANNOTATIONS, stage2_wiring.pass_costs) == replaced
    assert abs(fitted["r2"] - known["r2"]) < 0.01 and abs(fitted["slope"] - known["slope"]) < 0.05
    assert abs(fitted["error_ratio"] / known["error_ratio"] - 1.0) < 0.1 and abs(fitted["people_variance"] - known["people_variance"]) < 0.05
    assert abs(fitted["common"] - known["common"]) < 0.05
