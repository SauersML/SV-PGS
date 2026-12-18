"""The fixed points against the exact posterior of docs/model.md: four variants on a nine-node lattice have 9^4 node
assignments, each a Gaussian, so the evidence, the means and the covariance are finite sums. Simulated people only."""


import numpy as np
from scipy.special import expit, log_expit, logsumexp

from benchmarks.gibbs import highest_evidence, log_evidence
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


def test_the_densities_with_the_highest_evidence_are_those_of_exact_em_where_records_are_unlinked():
    """Without links every record's evidence is a mixture over the nodes, so EM needs no sampling there."""
    rng, records, people = np.random.default_rng(11), 3_000, 1_000.0
    class_index, nodes = np.arange(records) % 2, np.log([1e-9, 1e-3, 1e-2, 1e-1])
    effects = np.where(rng.random(records) < np.where(class_index == 1, 0.3, 0.05), rng.normal(0.0, 0.1, records), 0.0)
    score = people * effects + rng.normal(0.0, np.sqrt(people), records)
    variances, start = np.tile(np.exp(nodes), (records, 1)), np.tile([0.7, 0.1, 0.1, 0.1], (2, 1))
    marginal = people + people**2 * variances
    likelihood = np.exp(-0.5 * score[:, None] ** 2 / marginal) / np.sqrt(marginal)
    expected = start.copy()
    for _round in range(4_000):
        each = expected[class_index] * likelihood
        each /= each.sum(axis=1, keepdims=True)
        expected = np.array([each[class_index == index].mean(axis=0) for index in range(2)])
    found = np.exp(highest_evidence(np.diag(np.full(records, people)), score, 1.0, np.log(start), class_index, variances, 1_500, 2, 5))
    np.testing.assert_allclose(found.sum(axis=1), 1.0)

    def evidence(density):
        return np.log(np.sum(density[class_index] * likelihood, axis=1)).sum()

    assert evidence(expected) - evidence(found) < 0.2 < evidence(expected) - evidence(start)
