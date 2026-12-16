"""The fixed points against the exact posterior of docs/model.md: four variants on a nine-node lattice have 9^4 node
assignments, each a Gaussian, so the evidence, the means and the covariance are finite sums. Simulated people only."""

import dataclasses
import itertools

import numpy as np
import pytest
from scipy.special import expit, log_expit, logsumexp

from benchmarks.gibbs import log_evidence, sample
from sv_pgs.binary_likelihood import BernoulliSites, GaussianPriorStep, bernoulli_ascent
from sv_pgs.mean_field import MeanFieldFixedPoints
from sv_pgs.scale_mixture_ep import class_log_density, initial_hyperparameters, scale_mixture_prior
from sv_pgs.small_n import _DenseFixedPoints, dense_statistics

_NODES = np.linspace(np.log(1e-5), np.log(0.2), 9)
_DRAWS = 100_000  # the fixed points stop within 1 / (2 K) nats
_BYTES = 1 << 28


def _exact(statistics, log_weights, noise):
    """(log evidence, mean, covariance) at one noise variance, by enumeration over the lattice's node assignments."""
    design, target = np.asarray(statistics.projected), np.asarray(statistics.projected_target)
    count = design.shape[1]
    nodes = np.array(list(itertools.product(range(_NODES.size), repeat=count)))
    variances = np.exp(_NODES)[nodes]
    precision = np.einsum("ci,ij->cij", 1.0 / variances, np.eye(count)) + design.T @ design / noise
    covariance = np.linalg.inv(precision)
    means = covariance @ (design.T @ target / noise)
    terms = log_weights[nodes].sum(1) - 0.5 * np.log(variances).sum(1) - 0.5 * np.linalg.slogdet(precision)[1] + 0.5 * means @ (design.T @ target) / noise
    weights = np.exp(terms - logsumexp(terms))
    mean = weights @ means
    spread = np.einsum("c,cij->ij", weights, covariance + np.einsum("ci,cj->cij", means - mean, means - mean))
    degrees = statistics.sample_count - statistics.covariate_rank
    return logsumexp(terms) - 0.5 * degrees * np.log(2.0 * np.pi * noise) - 0.5 * float(target @ target) / noise, mean, spread


def _problem(linked: bool):
    """Four variants on 320 people: orthogonal to each other and the covariates, or in LD (r about 0.8)."""
    rng = np.random.default_rng(11)
    signs = np.array(list(itertools.product((0, 1), repeat=5)) * 10)
    dosage = 2 * signs[:, :4]
    covariates = np.column_stack([np.ones(320), 2.0 * signs[:, 4] - 1.0])
    if linked:
        dosage = 2 * np.where(rng.random((320, 4)) < 0.1, 1 - signs[:, :1], signs[:, :1])
    target = 0.15 * dosage[:, 1] + 0.5 * covariates[:, 1] + rng.standard_normal(320)
    statistics = dense_statistics((127 * dosage).astype(np.int64), covariates, target)
    prior = scale_mixture_prior(
        class_index=np.zeros(4, dtype=np.int64), log_variance_offset=np.zeros(4), annotation_design=np.zeros((4, 0)), annotation_groups=(),
        nodes=_NODES, floor=_NODES[0], top=_NODES[-1],
    )
    hyperparameters = initial_hyperparameters(prior, 0.01)
    return statistics, prior, hyperparameters, class_log_density(prior, hyperparameters.coefficients)[0]


def _solved(inference, statistics, prior, hyperparameters):
    oracle = (
        MeanFieldFixedPoints(statistics, prior, 1.0, _DRAWS, _BYTES) if inference == "mean_field"
        else _DenseFixedPoints(statistics, prior, hyperparameters, 1.0, _DRAWS, _BYTES)
    )
    (point,) = oracle([hyperparameters])
    assert point is not None, oracle.refusals
    return oracle


@pytest.mark.parametrize("inference", ["mean_field", "ep"])
def test_unlinked_variants_have_the_exact_posterior_and_the_noise_that_maximizes_the_exact_evidence(inference):
    statistics, prior, hyperparameters, log_weights = _problem(linked=False)
    oracle = _solved(inference, statistics, prior, hyperparameters)
    evidence, mean, covariance = _exact(statistics, log_weights, oracle.noise)
    np.testing.assert_allclose(oracle.mean, mean, atol=1e-2 * np.sqrt(np.diag(covariance)).min())
    if inference == "mean_field":
        np.testing.assert_allclose(oracle.variance, np.diag(covariance), rtol=1e-2)
        np.testing.assert_allclose(oracle.profile["elbo"], evidence, atol=1e-3)
    step = 0.05
    below, above = (_exact(statistics, log_weights, oracle.noise * np.exp(move))[0] for move in (-step, step))
    curvature = (2.0 * evidence - below - above) / step**2
    assert curvature > 0.0
    # The maximum in log noise of the parabola through the three values, against its own standard deviation.
    assert abs(0.5 * (above - below) / step / curvature) < 0.05 / np.sqrt(curvature)


def test_linked_variants_bound_the_evidence_and_ep_keeps_the_exact_mean():
    statistics, prior, hyperparameters, log_weights = _problem(linked=True)
    field = _solved("mean_field", statistics, prior, hyperparameters)
    assert field.profile["elbo"] < _exact(statistics, log_weights, field.noise)[0]
    ep = _solved("ep", statistics, prior, hyperparameters)
    _evidence, mean, covariance = _exact(statistics, log_weights, ep.noise)
    move = ep.mean - mean
    assert float(move @ np.linalg.solve(covariance, move)) < 0.1**2


def test_the_gibbs_reference_is_the_exact_posterior():
    statistics, _prior, _hyperparameters, log_weights = _problem(linked=True)
    evidence, mean, covariance = _exact(statistics, log_weights, 1.0)
    design, target = np.asarray(statistics.projected), np.asarray(statistics.projected_target)
    problem = design.T @ design, design.T @ target, 1.0, log_weights[None, :], np.zeros(4, dtype=np.int64), np.tile(np.exp(_NODES), (4, 1))
    chains = sample(*problem, sweeps=50_000, seed=5)
    deviation = np.sqrt(np.diag(covariance))
    np.testing.assert_allclose(chains.mean.mean(axis=0), mean, atol=0.02 * deviation.min())
    np.testing.assert_allclose(chains.variance, deviation**2, rtol=0.03)
    null = -0.5 * (statistics.sample_count - statistics.covariate_rank) * np.log(2.0 * np.pi) - 0.5 * float(target @ target)
    value, error = log_evidence(*problem, sweeps=2_000, seed=6)
    assert abs(value - (evidence - null)) < 0.02 + 4.0 * error


def test_the_gibbs_evidence_keeps_a_large_effect_that_a_wide_density_expects_rarely():
    """Two unlinked records, one with z = 28 where the density has a mass of about e^-10: log Z is the sum of the two records' own."""
    nodes = np.linspace(-14.0, 4.0, 19)
    density = np.exp(-0.5 * ((nodes + 10.0) / 1.5) ** 2)
    log_weights, precision, shift = np.log(density / density.sum()), 4_000.0, np.array([28.0, 1.0]) * np.sqrt(4_000.0)
    relative = 1.0 + np.exp(nodes) * precision
    exact = sum(logsumexp(log_weights - 0.5 * np.log(relative) + 0.5 * h**2 * np.exp(nodes) / relative) for h in shift)
    value, error = log_evidence(precision * np.eye(2), shift, 1.0, log_weights[None, :], np.zeros(2, dtype=np.int64), np.tile(np.exp(nodes), (2, 1)), sweeps=1_000, seed=7)
    assert abs(value - exact) < 0.2 + 4.0 * error


def test_the_binary_bound_is_below_the_exact_evidence_and_the_exact_mean_risk_is_the_prevalence():
    rng = np.random.default_rng(3)
    genotype = rng.binomial(2, 0.3, 400).astype(float)
    genotype = (genotype - genotype.mean()) / genotype.std()
    labels = (rng.random(400) < expit(-1.5 + 0.5 * genotype)).astype(float)
    covariates = np.ones((400, 1))
    ascent = bernoulli_ascent(GaussianPriorStep(genotype[:, None], covariates, np.ones(1)), BernoulliSites.start(labels), 1e-9)
    variance = float(ascent.state.detail["scale"])
    slopes, intercepts = np.linspace(-1.5, 2.5, 401), np.linspace(-4.0, 1.0, 501)
    predictor = intercepts[:, None, None] + slopes[None, :, None] * genotype
    log_joint = np.where(labels > 0.5, log_expit(predictor), log_expit(-predictor)).sum(2) - 0.5 * slopes**2 / variance - 0.5 * np.log(2.0 * np.pi * variance)
    exact = logsumexp(log_joint) + np.log((slopes[1] - slopes[0]) * (intercepts[1] - intercepts[0]))
    assert exact - 1.0 < ascent.bound < exact
    # The intercept is flat, so the exact posterior's mean risk over the training rows is their prevalence: the
    # condition the predictive's intercept shift imposes on the bound's posterior.
    posterior = np.exp(log_joint - logsumexp(log_joint))
    np.testing.assert_allclose(np.einsum("as,as->", posterior, expit(predictor).mean(2)), labels.mean(), rtol=1e-6)


def test_the_weights_of_the_lattice_sum_to_one():
    _statistics, prior, hyperparameters, log_weights = _problem(linked=False)
    np.testing.assert_allclose(logsumexp(log_weights), 0.0, atol=1e-12)
    moved = dataclasses.replace(hyperparameters, coefficients=hyperparameters.coefficients + 0.3)
    np.testing.assert_allclose(logsumexp(class_log_density(prior, moved.coefficients)[0]), 0.0, atol=1e-12)
