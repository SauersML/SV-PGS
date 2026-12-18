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


def _small(monkeypatch: pytest.MonkeyPatch):
    """A draw of 60 people and 30 records, and its trait's log density under a factor on the prior's variances and a noise: with the covariates out the trait is normal with covariance
    noise + factor Z'Z."""
    for name, size in (("TRAINED", 60), ("SCORED", 20), ("RECORDS", 30)):
        monkeypatch.setattr(correctness, name, size)
    draw = correctness.drawn(correctness.Setting("strong", 1.0, 0.5), 3)
    genotypes, scale = correctness.standardized(draw)
    weighted = np.exp(0.5 * (draw.log_scale + draw.nodes[-1]))[:, None] * scale[:, None] * genotypes[:, :60]
    basis = np.linalg.qr(np.column_stack([draw.covariates[:60], np.eye(60)]))[0][:, draw.covariates.shape[1] : 60]
    design = weighted @ basis

    def height(factor: float, noise: float) -> float:
        return float(multivariate_normal(cov=noise * np.eye(basis.shape[1]) + factor * design.T @ design).logpdf(basis.T @ draw.trait[:60]))

    return draw, design, height


def test_the_closed_form_s_average_is_the_sum_over_the_density_and_the_prior(monkeypatch: pytest.MonkeyPatch) -> None:
    draw, design, height = _small(monkeypatch)
    found = correctness.closed_form(draw, "average", "exact")
    factors, noises = np.arange(-9.0, 5.0, 0.2), np.log(draw.noise) + np.arange(-1.5, 1.5, 0.05)
    odds = factors[:, None] - noises + np.log(np.sum(np.square(design)) / design.shape[1])
    logs = np.array([[height(np.exp(factor), np.exp(noise)) for noise in noises] for factor in factors]) - 0.125 * np.square(odds - np.log(0.1))
    weight = np.exp(logs - logs.max())
    weight /= weight.sum()
    middle = float(weight.sum(axis=1) @ factors)
    spread = float(np.sqrt(weight.sum(axis=1) @ np.square(factors - middle)))
    # Its own are the means of 1,000 draws.
    assert abs(np.log(found["learned_variance"]) - middle) < 0.12 * spread
    assert abs(found["noise"] * draw.noise / float(weight.sum(axis=0) @ np.exp(noises)) - 1.0) < 0.03


@pytest.mark.parametrize("maximized", ["evidence", "bound"])
def test_the_closed_form_finds_the_variance_of_the_highest_evidence(monkeypatch: pytest.MonkeyPatch, maximized: str) -> None:
    """The learned variance and noise against the trait's own density. The bound takes from it half the log of the product of the precision's diagonal over its determinant."""
    draw, design, density = _small(monkeypatch)
    found = correctness.closed_form(draw, maximized, "independent")

    def height(factor: float, noise: float) -> float:
        precision = design @ design.T / noise + np.eye(30) / factor
        return density(factor, noise) - (0.5 * (np.log(np.diag(precision)).sum() - np.linalg.slogdet(precision)[1]) if maximized == "bound" else 0.0)

    factor, noise = found["learned_variance"], found["noise"] * draw.noise
    best = height(factor, noise)
    assert all(height(factor * a, noise * b) < best for a, b in ((1.05, 1.0), (0.95, 1.0), (1.0, 1.05), (1.0, 0.95), (1.05, 0.95), (0.95, 1.05)))


def test_the_package_with_the_true_law_is_the_exact_posterior_over_its_size_and_the_noise() -> None:
    """The same draw fitted and in closed form: a score, a variance or an effect read in the wrong unit, or draws taken for
    deviations, would show here. The chains are given the law but neither its overall size nor the noise, and with the true ones the slope can be .09 away.
    What the fit replaces is put back: later fits in this process score as before."""
    from benchmarks.prior_study import arms, traits

    replaced = arms.engine_scores, traits.FIT_ANNOTATIONS
    draw = correctness.drawn(correctness.SETTINGS["strong_ld_1_causal_h0.2"], 1000)
    fitted, known = correctness.by_the_package(draw, "oracle"), correctness.closed_form(draw, "average", "exact")
    assert (arms.engine_scores, traits.FIT_ANNOTATIONS) == replaced
    assert abs(fitted["r2"] - known["r2"]) < 0.01 and abs(fitted["slope"] - known["slope"]) < 0.05
    assert abs(fitted["error_ratio"] / known["error_ratio"] - 1.0) < 0.1 and abs(fitted["people_variance"] - known["people_variance"]) < 0.05
    assert abs(fitted["common"] - known["common"]) < 0.05


def test_a_law_that_expects_far_too_much_variance_is_not_called_converged() -> None:
    """In this draw both starts have given the same scores under a law that expects ten thousand million times the true variance, and the fit was called converged at r2 .52, where the true law has .76."""
    row = correctness.by_the_package(correctness.drawn(correctness.SETTINGS["strong_ld_1_causal_h0.2"], 1016), "full")
    print(row)
    assert row["learned_variance"] < 10.0 or not row["converged"]
