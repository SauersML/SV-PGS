"""The fixed points against the exact posterior of docs/model.md: four variants on a nine-node lattice have 9^4 node
assignments, each a Gaussian, so the evidence, the means and the covariance are finite sums. Simulated people only."""


import numpy as np
from scipy.special import expit, log_expit, logsumexp

from benchmarks.gibbs import log_evidence
from sv_pgs.binary_likelihood import BernoulliSites, bernoulli_ascent
from tests.test_binary_likelihood import _dense_step, _weak_prior


def test_the_gibbs_evidence_keeps_a_large_effect_that_a_wide_density_expects_rarely():
    """Two unlinked records, one with z = 28 where the density has a mass of about e^-10: log Z is the sum of the two records' own."""
    nodes = np.linspace(-14.0, 4.0, 19)
    density = np.exp(-0.5 * ((nodes + 10.0) / 1.5) ** 2)
    log_weights, precision, shift = np.log(density / density.sum()), 4_000.0, np.array([28.0, 1.0]) * np.sqrt(4_000.0)
    relative = 1.0 + np.exp(nodes) * precision
    exact = sum(logsumexp(log_weights - 0.5 * np.log(relative) + 0.5 * h**2 * np.exp(nodes) / relative) for h in shift)
    value, error = log_evidence(precision * np.eye(2), shift, 1.0, log_weights[None, :], np.zeros(2, dtype=np.int64), np.tile(np.exp(nodes), (2, 1)), sweeps=1_000, seed=7)
    assert abs(value - exact) < 0.2 + 4.0 * error


def test_the_binary_objective_is_the_exact_evidence_and_the_exact_mean_risk_is_the_prevalence():
    rng = np.random.default_rng(3)
    genotype = rng.binomial(2, 0.3, 400).astype(float)
    genotype = (genotype - genotype.mean()) / genotype.std()
    labels = (rng.random(400) < expit(-1.5 + 0.5 * genotype)).astype(float)
    variance = 0.25
    _sites, _state, ascent = bernoulli_ascent(_dense_step(genotype[:, None], variance, []), BernoulliSites.start(labels), 1e-9)
    slopes, intercepts = np.linspace(-1.5, 2.5, 401), np.linspace(-4.0, 1.0, 501)
    predictor = intercepts[:, None, None] + slopes[None, :, None] * genotype
    log_joint = (np.where(labels > 0.5, log_expit(predictor), log_expit(-predictor)) + _weak_prior(labels, predictor)).sum(2) - 0.5 * slopes**2 / variance - 0.5 * np.log(2.0 * np.pi * variance)
    exact = logsumexp(log_joint) + np.log((slopes[1] - slopes[0]) * (intercepts[1] - intercepts[0]))
    assert exact - 0.01 < ascent.bound < exact
    # But for the weak prior's pull the intercept is flat, so the exact posterior's mean risk over the training rows is their prevalence:
    # the condition the predictive's intercept shift imposes on the fitted posterior.
    posterior = np.exp(log_joint - logsumexp(log_joint))
    np.testing.assert_allclose(np.einsum("as,as->", posterior, expit(predictor).mean(2)), labels.mean(), rtol=1e-3)
