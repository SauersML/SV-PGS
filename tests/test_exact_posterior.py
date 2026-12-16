"""The fixed points against the exact posterior of docs/model.md: four variants on a nine-node lattice have 9^4 node
assignments, each a Gaussian, so the evidence, the means and the covariance are finite sums. Simulated people only."""

import dataclasses
import itertools

import numpy as np
import pytest
from scipy.special import expit, log_expit, logsumexp

from benchmarks.gibbs import log_evidence, sample
from sv_pgs import full_data_fit
from sv_pgs.binary_likelihood import BernoulliSites, bernoulli_ascent
from sv_pgs.dosage_store import DosageStore
from sv_pgs.dual_solve import DualGaussian, StreamedDualSource
from sv_pgs.full_data_fit import _FullDataMeanField, block_grams
from sv_pgs.genotype_statistics import DosageStoreTileSource, compute_genotype_statistics
from sv_pgs.memory_broker import HOST, MemoryBroker
from sv_pgs.scale_mixture_ep import class_log_density, initial_hyperparameters, scale_mixture_prior
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from tests.test_binary_likelihood import _dense_step
from tests.test_dosage_store import _write_store
from tests.test_full_data_fit import _budget

_NODES = np.linspace(np.log(1e-5), np.log(0.2), 9)
_DRAWS = 100_000  # the fixed points stop within 1 / (2 K) nats
_BYTES = 1 << 28


def _exact(problem, noise):
    """(log evidence, mean, covariance) at one noise variance, by enumeration over the lattice's node assignments."""
    design, target, degrees = problem.design, problem.target, problem.degrees
    count = design.shape[1]
    nodes = np.array(list(itertools.product(range(_NODES.size), repeat=count)))
    variances = problem.node_variance[np.arange(count), nodes]
    precision = np.einsum("ci,ij->cij", 1.0 / variances, np.eye(count)) + design.T @ design / noise
    covariance = np.linalg.inv(precision)
    means = covariance @ (design.T @ target / noise)
    terms = problem.log_weights[np.arange(count), nodes].sum(1) - 0.5 * np.log(variances).sum(1) - 0.5 * np.linalg.slogdet(precision)[1] + 0.5 * means @ (design.T @ target) / noise
    weights = np.exp(terms - logsumexp(terms))
    mean = weights @ means
    spread = np.einsum("c,cij->ij", weights, covariance + np.einsum("ci,cj->cij", means - mean, means - mean))
    return logsumexp(terms) - 0.5 * degrees * np.log(2.0 * np.pi * noise) - 0.5 * float(target @ target) / noise, mean, spread


@dataclasses.dataclass(frozen=True)
class _Problem:
    """The store, its Stage 0 statistics and the prior, with the design and target projected off the covariates. Every variant
    has a row of ``log_weights`` and of ``node_variance`` over the lattice."""

    store: DosageStore
    statistics: object
    covariates: np.ndarray
    phenotype: np.ndarray
    prior: object
    hyperparameters: object
    log_weights: np.ndarray
    node_variance: np.ndarray
    design: np.ndarray
    target: np.ndarray
    degrees: int


def _problem(root, linked: bool):
    """Four variants on 320 people: orthogonal to each other and the covariates, or in LD (r about 0.8)."""
    rng = np.random.default_rng(11)
    signs = np.array(list(itertools.product((0, 1), repeat=5)) * 10)
    dosage = 2 * signs[:, :4]
    covariates = np.column_stack([np.ones(320), 2.0 * signs[:, 4] - 1.0])
    if linked:
        dosage = 2 * np.where(rng.random((320, 4)) < 0.1, 1 - signs[:, :1], signs[:, :1])
    phenotype = 0.15 * dosage[:, 1] + 0.5 * covariates[:, 1] + rng.standard_normal(320)
    _write_store(root / "store", [{"chr22": 1000 * dosage.T}])
    store = DosageStore.open(root / "store")
    statistics = compute_genotype_statistics(
        DosageStoreTileSource(store, np.arange(4)), np.arange(320), covariates, phenotype[:, None], _budget(), 64, root / "ld",
    )
    np.testing.assert_array_equal(statistics.active_rows, np.arange(4))
    prior = scale_mixture_prior(
        class_index=np.zeros(4, dtype=np.int64), log_variance_offset=np.zeros(4), annotation_design=np.zeros((4, 0)), annotation_groups=(),
        nodes=_NODES, floor=_NODES[0], top=_NODES[-1],
    )
    hyperparameters = initial_hyperparameters(prior, 0.01)
    residual = np.eye(320) - covariates @ np.linalg.pinv(covariates)
    return _Problem(
        store, statistics, covariates, phenotype, prior, hyperparameters, np.tile(class_log_density(prior, hyperparameters.coefficients)[0], (4, 1)), np.tile(np.exp(_NODES), (4, 1)),
        residual @ ((dosage - dosage.mean(axis=0)) / dosage.std(axis=0)), residual @ phenotype, 320 - 2,
    )


def _solved(problem):
    """The full-data fixed point at the problem's hyperparameters: (oracle, posterior means, noise)."""
    statistics = problem.statistics
    gaussian = DualGaussian(
        source=StreamedDualSource(StoreGenotypeBlockSource.from_statistics(problem.store, statistics, _budget(), 1 << 26)), training=np.ones((320, 1)),
        targets=problem.phenotype[:, None], offsets=np.zeros((320, 1)), covariates=problem.covariates, grams=block_grams(statistics, 1.0),
        probe_count=16, seed=11,
    )
    oracle = _FullDataMeanField(gaussian, statistics, problem.prior, _DRAWS, _BYTES, 13, np.ones(1))
    (point,) = oracle([problem.hyperparameters])
    assert point is not None, oracle.refusals
    return oracle, np.asarray(point.mean), float(oracle.noise[0])


def test_unlinked_variants_have_the_exact_posterior_and_the_noise_that_maximizes_the_exact_evidence(tmp_path):
    problem = _problem(tmp_path, linked=False)
    oracle, solved, noise = _solved(problem)
    evidence, mean, covariance = _exact(problem, noise)
    np.testing.assert_allclose(solved, mean, atol=1e-2 * np.sqrt(np.diag(covariance)).min())
    np.testing.assert_allclose(oracle.variance[:, 0], np.diag(covariance), rtol=1e-2)
    np.testing.assert_allclose(oracle.elbo[0], evidence, atol=1e-3)
    step = 0.05
    below, above = (_exact(problem, noise * np.exp(move))[0] for move in (-step, step))
    curvature = (2.0 * evidence - below - above) / step**2
    assert curvature > 0.0
    # The maximum in log noise of the parabola through the three values, against its own standard deviation.
    assert abs(0.5 * (above - below) / step / curvature) < 0.05 / np.sqrt(curvature)


def test_linked_variants_bound_the_evidence(tmp_path):
    problem = _problem(tmp_path, linked=True)
    field, _mean, noise = _solved(problem)
    assert field.elbo[0] < _exact(problem, noise)[0]


@pytest.mark.parametrize("width", [3, 512])
def test_the_gibbs_sweeps_reach_the_exact_posterior_of_linked_variants(tmp_path, monkeypatch, width):
    """Where the product q misses it: the mean and the covariance, at the fixed point's prior and noise, and q itself stays.
    With pieces of 3 the four variants' LD also reaches across the pieces."""
    monkeypatch.setattr(full_data_fit, "GIBBS_WIDTH", width)
    problem = _problem(tmp_path, linked=True)
    oracle, solved, noise = _solved(problem)
    _evidence, mean, covariance = _exact(problem, noise)
    deviation = np.sqrt(np.diag(covariance))
    residual = oracle.residual[0].copy()
    swept, draws = oracle.gibbs(0, problem.hyperparameters, draw_count=10_000, key=(3, 5))
    np.testing.assert_allclose(swept, mean, atol=0.05 * deviation.min())
    np.testing.assert_allclose(np.cov(draws), covariance, atol=0.1 * deviation.max() ** 2)
    assert np.linalg.norm((solved - mean) / deviation) > 2.0 * np.linalg.norm((swept - mean) / deviation)
    np.testing.assert_array_equal(oracle.mean[:, 0], solved)
    np.testing.assert_array_equal(oracle.residual[0], residual)


def test_the_gibbs_sweeps_form_a_gram_again_where_the_ledger_cannot_hold_them_all(tmp_path, monkeypatch):
    monkeypatch.setattr(full_data_fit, "GIBBS_WIDTH", 3)
    problem = _problem(tmp_path, linked=True)
    oracle, _mean, _noise = _solved(problem)
    draw_count, reads = 64, full_data_fit.GIBBS_SETTLING + full_data_fit.averaged_reads(64)
    needed = 4 * 8 * full_data_fit.GIBBS_CHAINS + 4 * 4 * draw_count
    results = []
    # Pieces of 3 and 1 variants: room for both Grams, then for the larger one alone.
    for spare, formed in ((4 * (9 + 1), 2), (4 * 9, 2 * reads)):
        oracle._broker = broker = MemoryBroker({HOST: needed + spare})
        purposes, reserve = [], broker.reserve
        broker.reserve = lambda pool, nbytes, purpose: purposes.append(purpose) or reserve(pool, nbytes, purpose)
        results.append(oracle.gibbs(0, problem.hyperparameters, draw_count=draw_count, key=(3, 5)))
        assert purposes.count("a Gibbs piece's Gram") == formed
        assert broker.held(HOST) == 0
    for roomy, tight in zip(*results):
        np.testing.assert_array_equal(roomy, tight)


def test_the_gibbs_reference_is_the_exact_posterior(tmp_path):
    """With two classes and a variance scale of its own for every variant: were they alike, a swap's prior terms would cancel."""
    kind, centres, offsets = np.array([0, 1, 0, 1]), np.array([-6.0, -3.0]), np.array([0.0, 1.5, -1.0, 1.0])
    density = -0.5 * ((_NODES - centres[:, None]) / 2.0) ** 2
    density -= logsumexp(density, axis=1, keepdims=True)
    problem = dataclasses.replace(_problem(tmp_path, linked=True), log_weights=density[kind], node_variance=np.exp(_NODES + offsets[:, None]))
    evidence, mean, covariance = _exact(problem, 1.0)
    design, target = problem.design, problem.target
    records = design.T @ design, design.T @ target, 1.0, density, kind, problem.node_variance
    chains = sample(*records, sweeps=50_000, seed=5)
    deviation = np.sqrt(np.diag(covariance))
    np.testing.assert_allclose(chains.mean.mean(axis=0), mean, atol=0.02 * deviation.min())
    np.testing.assert_allclose(chains.variance, deviation**2, rtol=0.03)
    null = -0.5 * problem.degrees * np.log(2.0 * np.pi) - 0.5 * float(target @ target)
    value, error = log_evidence(*records, sweeps=2_000, seed=6)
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


def test_the_binary_objective_is_the_exact_evidence_and_the_exact_mean_risk_is_the_prevalence():
    rng = np.random.default_rng(3)
    genotype = rng.binomial(2, 0.3, 400).astype(float)
    genotype = (genotype - genotype.mean()) / genotype.std()
    labels = (rng.random(400) < expit(-1.5 + 0.5 * genotype)).astype(float)
    variance = 0.25
    _sites, _state, ascent = bernoulli_ascent(_dense_step(genotype[:, None], variance, []), BernoulliSites.start(labels), 1e-9)
    slopes, intercepts = np.linspace(-1.5, 2.5, 401), np.linspace(-4.0, 1.0, 501)
    predictor = intercepts[:, None, None] + slopes[None, :, None] * genotype
    log_joint = np.where(labels > 0.5, log_expit(predictor), log_expit(-predictor)).sum(2) - 0.5 * slopes**2 / variance - 0.5 * np.log(2.0 * np.pi * variance)
    exact = logsumexp(log_joint) + np.log((slopes[1] - slopes[0]) * (intercepts[1] - intercepts[0]))
    assert exact - 0.01 < ascent.bound < exact
    # The intercept is flat, so the exact posterior's mean risk over the training rows is their prevalence: the
    # condition the predictive's intercept shift imposes on the fitted posterior.
    posterior = np.exp(log_joint - logsumexp(log_joint))
    np.testing.assert_allclose(np.einsum("as,as->", posterior, expit(predictor).mean(2)), labels.mean(), rtol=1e-6)


def test_the_weights_of_the_lattice_sum_to_one(tmp_path):
    problem = _problem(tmp_path, linked=False)
    np.testing.assert_allclose(logsumexp(problem.log_weights, axis=1), 0.0, atol=1e-12)
    moved = problem.hyperparameters.coefficients + 0.3
    np.testing.assert_allclose(logsumexp(class_log_density(problem.prior, moved)[0]), 0.0, atol=1e-12)
