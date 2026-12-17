"""The streamed full-data route's binary trait (``full_data_fit`` with ``binary_likelihood``'s sites): the
weighted dual solve against dense algebra, the streamed fixed point's predictor moments and joint fixed point, and the public fit end to end (calibrated probabilities, the deployment prevalence's offset, held-out ranking).
Synthetic data only: machinery checks, never accuracy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from sv_pgs import fit_model
from sv_pgs.artifact import predict
from sv_pgs.binary_likelihood import BernoulliSites
from sv_pgs.config import TraitType
from sv_pgs.dual_solve import DualGaussian, StreamedDualSource
from sv_pgs.full_data_fit import _FullDataMeanField, moment_starts, stage0_lattice
from sv_pgs.held_out_comparison import auc_components
from sv_pgs.scale_mixture_ep import initial_hyperparameters, scale_mixture_prior
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from tests.budgets import cpu_budget
from tests.stores import DRAWS, SAMPLES, TRAINING, WORKSPACE_BYTES, training_statistics, trait_request, trait_store


def _labels(genetic: np.ndarray, covariate: np.ndarray, seed: int) -> np.ndarray:
    generator = np.random.default_rng(seed)
    eta = -0.8 + 2.0 * genetic / np.std(genetic) + 0.3 * covariate
    return (generator.random(genetic.shape[0]) < expit(eta)).astype(float)


def _problem(tmp_path: Path, seed: int, apart: float | None = None):
    """With ``apart``, the covariate is the rarest variant's standardized column and that much of the random one."""
    store, covariate, _targets, genetic = trait_store(tmp_path / "store", seed)
    labels = _labels(genetic, covariate, seed)
    if apart is not None:
        codes = store.read_codes(0, store.n_variants).astype(np.float64)
        spread = codes[:, :TRAINING].std(axis=1)
        rarest = codes[np.argmin(np.where(spread > 0.0, spread, np.inf))]
        covariate = (rarest - rarest.mean()) / rarest.std() + apart * covariate
    mask = np.arange(SAMPLES) < TRAINING
    sites = BernoulliSites.start(labels, mask)
    statistics = training_statistics(store, covariate, sites.response, tmp_path / "ld")
    member_count = statistics.active_rows.shape[0]
    start_noise = 1.0 / sites.weights[0]
    nodes, floor, top = stage0_lattice(statistics, 0, start_noise, np.zeros(member_count), 0.5 / DRAWS)
    prior = scale_mixture_prior(
        class_index=np.zeros(member_count, dtype=np.int64), log_variance_offset=np.zeros(member_count),
        annotation_design=np.zeros((member_count, 0)), annotation_groups=(), nodes=nodes, floor=floor, top=top,
    )
    store_covariates = np.column_stack([np.ones(SAMPLES), covariate])
    source = StreamedDualSource(StoreGenotypeBlockSource.from_statistics(store, statistics, cpu_budget(), WORKSPACE_BYTES))
    gaussian = DualGaussian(
        source=source, training=mask[:, None].astype(float), targets=sites.response[:, None], covariates=store_covariates,
        sample_weights=sites.weights[:, None],
    )
    signed = store.read_codes(0, store.n_variants).astype(np.float64) - 127.0
    standardized = ((signed[statistics.active_rows] - statistics.means[:, None]) / statistics.scales[:, None]).T
    return store, covariate, labels, sites, statistics, prior, gaussian, standardized, store_covariates


def test_the_weighted_dual_solve_matches_dense_algebra(tmp_path: Path) -> None:
    _store_, _covariate, _labels_, sites, _statistics, _prior, gaussian, standardized, covariates = _problem(tmp_path, 3)
    generator = np.random.default_rng(4)
    moved = BernoulliSites.at(sites.labels, sites.training, generator.normal(scale=2.0, size=SAMPLES), generator.random(SAMPLES))
    weights = moved.weights
    rows = moved.training
    # The column squares in the new metric, by dense algebra: ||(I - H_W) W^1/2 x_j||^2.
    root = np.sqrt(weights[rows])
    whitened_covariates = root[:, None] * covariates[rows]
    complement = np.eye(rows.sum()) - whitened_covariates @ np.linalg.pinv(whitened_covariates)
    design = complement @ (root[:, None] * standardized[rows])
    gaussian.reweight(
        sample_weights=weights[:, None], targets=moved.response[:, None], unit_squares=np.sum(design * design, axis=0)[:, None], key=(moved.key,),
    )
    member_count = standardized.shape[1]
    precision = generator.random(member_count) + 0.5
    right = generator.normal(size=(member_count, 1))
    gaussian.set_sites(site_precision=precision[:, None], noise_variance=np.ones(1))
    solved, certificate, _duals = gaussian.posterior_solve(right, 0, 1e-9)
    assert float(certificate[0]) <= 1e-9
    # The joint Gaussian over (alpha, beta), alpha flat: precision [C'WC, C'WX; X'WC, X'WX + diag tau].
    features = np.hstack([covariates[rows], standardized[rows]])
    joint = features.T @ (weights[rows][:, None] * features)
    joint[covariates.shape[1]:, covariates.shape[1]:] += np.diag(precision)
    expected = np.linalg.solve(joint, np.concatenate([np.zeros((covariates.shape[1], 1)), right]))[covariates.shape[1]:]
    assert np.allclose(np.asarray(solved), expected, rtol=1e-6, atol=1e-7)


def test_the_streamed_binary_fixed_point_is_joint_and_its_moments_are_the_dense_ones(tmp_path: Path) -> None:
    _store_, _covariate, _labels_, sites, statistics, prior, gaussian, standardized, covariates = _problem(tmp_path, 5)
    moments = moment_starts(statistics, prior)
    start = initial_hyperparameters(prior, moments[0].mean_variance)
    oracle = _FullDataMeanField(gaussian, statistics, prior, DRAWS, 1 << 22, 13, np.ones(1), sites=[sites])
    (point,) = oracle([start])
    assert point is not None
    assert oracle.noise[0] == 1.0 and oracle.reweights >= 1
    final = oracle.sites[0]
    _updated, _correction, gain = final.updated(*oracle._predictor_moments(0))
    # The certificate counts at least the next update's gain, and more where the objective bends less than its sites.
    assert gain - 1e-12 <= oracle.noise_gain[0] <= 0.5 / DRAWS
    rows = final.training
    weights = final.weights[rows]
    x = standardized[rows]
    c = covariates[rows]
    gram = c.T @ (weights[:, None] * c)
    effects = oracle.mean[:, 0]
    alpha = np.linalg.solve(gram, c.T @ (weights * (final.response[rows] - x @ effects)))
    oblique = x - c @ np.linalg.solve(gram, c.T @ (weights[:, None] * x))
    mean, variance = oracle._predictor_moments(0)
    assert np.allclose(mean[rows], c @ alpha + x @ effects, atol=1e-8)
    expected = (oblique**2) @ oracle.variance[:, 0] + np.einsum("ij,jk,ik->i", c, np.linalg.inv(gram), c)
    assert np.allclose(variance[rows], expected, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(oracle.covariate_coefficients(0), alpha, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("seed", [5, 7])
def test_a_solve_ends_the_same_whatever_its_carried_sums_are_off_by(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    """Single precision's sums on a card (``wide_sweeps``) are off by a part that stays, and every update of the sites starts from an exact value. The
    sweep after it neither loses nor gains by that part: a nat too much and a nat too little take the same sweeps to the same end."""
    sweeps, ends = _FullDataMeanField._sweeps, []
    for off in (0.0, 1.0, -1.0):
        folder = tmp_path / str(off)
        folder.mkdir()
        _store, _covariate, _labels_, sites, statistics, prior, gaussian, _standardized, _covariates = _problem(folder, seed)
        oracle = _FullDataMeanField(gaussian, statistics, prior, DRAWS, 1 << 22, 13, np.ones(1), sites=[sites])

        def carried(self, requests, off=off):
            self._exact = sweeps(self, requests)
            return {model: (divergence + off, *others) for model, (divergence, *others) in self._exact.items()}

        if off:
            monkeypatch.setattr(_FullDataMeanField, "_sweeps", carried)
        (point,) = oracle([initial_hyperparameters(prior, moment_starts(statistics, prior)[0].mean_variance)])
        assert point is not None and oracle.reweights > 1 and oracle.mean_move[0] <= 1.0 / DRAWS
        ends.append((float(oracle.elbo[0]), int(oracle.model_passes[0])))
    (plain, passes), (low, low_passes), (high, high_passes) = ends
    assert low_passes == high_passes <= passes + 4  # what they are off by is found once
    assert low == pytest.approx(high, rel=1e-10) and abs(low - plain) <= 0.5 / DRAWS


@pytest.mark.parametrize("apart", [1e-2, 1e-5])
def test_predictor_variances_keep_their_digits_beside_a_covariate_that_is_nearly_a_variant(tmp_path: Path, apart: float) -> None:
    """They are a difference of sums which hold the covariates' share of every column. A covariate that explains all of a
    variant but ``apart`` leaves them within the rounding of those sums, and that far below what a site update's gain is
    read to."""
    *_rest, sites, statistics, prior, gaussian, standardized, covariates = _problem(tmp_path, 5, apart)
    oracle = _FullDataMeanField(gaussian, statistics, prior, DRAWS, 1 << 22, 13, np.ones(1), sites=[sites])
    rows = sites.training
    weights, x = sites.weights[rows], standardized[rows]
    root = np.sqrt(weights)[:, None]
    basis = np.linalg.qr(root * covariates[rows])[0]
    left = root * x
    for _pass in range(2):
        left -= basis @ (basis.T @ left)
    lengths = weights @ np.square(x)
    remaining = np.sum(np.square(left), axis=0) / lengths
    assert np.min(remaining) < 10.0 * apart**2
    variances = np.random.default_rng(6).exponential(0.01, x.shape[1])
    variances[np.argmin(remaining)] = 1.0
    oracle.variance[:, 0] = variances
    error, leverage = oracle._predictor_moments(0)[1][rows], np.sum(np.square(basis), axis=1) / weights
    error = np.abs(error - np.square(left / root) @ variances - leverage)
    size = np.square(x) @ variances + leverage * (1.0 + variances @ lengths)
    assert np.all(error <= sum(x.shape) * np.finfo(np.float64).eps * size)
    assert 0.5 * weights @ error <= 1e-3 * (0.5 / DRAWS) ** 2


def test_a_binary_models_column_squares_are_read_once_per_sites_held(tmp_path: Path) -> None:
    """``_group_columns`` holds a binary model's column squares for as long as anything holds its sites: moving the
    metric back to sites still held reads nothing and returns the squares a read at those sites gives, bit for bit;
    sites nobody holds drop their entry and its cache lease at the next read; an evicted lease drops its entry, which
    the next move reads again; and the held squares do not keep the oracle alive or its leases on the ledger."""
    import gc
    import weakref
    from sv_pgs.dual_solve import DualModels, column_squares
    from sv_pgs.memory_broker import HOST, memory_scope

    _store_, _covariate, _labels_, sites, statistics, prior, gaussian, _standardized, _covariates = _problem(tmp_path, 9)
    generator = np.random.default_rng(10)
    purpose = "a binary model's column squares at sites held"

    def moved() -> BernoulliSites:
        return BernoulliSites.at(sites.labels, sites.training, generator.normal(scale=2.0, size=SAMPLES), generator.random(SAMPLES))

    def reads() -> int:
        return sum(label == "column-squares" for label, _columns, _error in gaussian.count.records)

    def held(broker) -> list:
        return [lease for lease in broker.leases if lease.purpose == purpose]

    with memory_scope(cpu_budget()) as broker:
        oracle = _FullDataMeanField(gaussian, statistics, prior, DRAWS, 1 << 22, 13, np.ones(1), sites=[sites])
        entries = len(held(broker))
        first, second = moved(), moved()
        before = reads()
        columns = oracle._group_columns(0, first)
        assert reads() == before + 1
        single = DualModels(first.weights[:, None], np.zeros((gaussian.source.variant_count, 1)), gaussian.covariates, np)
        np.testing.assert_array_equal(columns[0], column_squares(gaussian.source, single, gaussian.count)[:, 0])
        before = reads()
        oracle._group_columns(0, second)
        assert oracle._group_columns(0, first) is columns
        assert reads() == before + 1 and len(held(broker)) == entries + 2
        released = oracle._square_cache[second.key][2]
        del second
        oracle._group_columns(0, moved())
        assert not released.live and len(held(broker)) == entries + 2
        broker.evict_idle(HOST)
        assert first.key not in oracle._square_cache and not held(broker)
        before = reads()
        for again, held_before in zip(oracle._group_columns(0, first), columns, strict=True):
            np.testing.assert_array_equal(again, held_before)
        assert reads() == before + 1 and len(held(broker)) == 1
        reference = weakref.ref(oracle)
        del oracle
        gc.collect()
        assert reference() is None
        assert not held(broker)


def test_the_public_binary_fit_calibrates_and_ranks(tmp_path: Path) -> None:
    store, covariate, _targets, genetic = trait_store(tmp_path / "store", 7)
    labels = _labels(genetic, covariate, 7)
    samples = store.n_samples
    training = np.arange(samples) < TRAINING

    model = fit_model.fit(trait_request(store, covariate, labels, training, tmp_path / "work", trait_types=(TraitType.BINARY,)))
    assert model.scoring[0].trait_type == TraitType.BINARY
    assert model.certificate["noise_gain"][0] <= 0.5 / fit_model.DRAW_COUNT
    prediction = predict(model, store, np.arange(samples), covariate[:, None], cpu_budget())
    chance = prediction.predictive_mean[:, 0]
    assert np.all((chance > 0.0) & (chance < 1.0))
    # Calibration in the large on the training rows, to the Monte Carlo spread of the draws' variance.
    assert float(chance[training].mean()) == pytest.approx(float(labels[training].mean()), abs=0.02)
    held_out = ~training
    assert auc_components(labels[held_out], chance[held_out]).auc > 0.5 + 0.5 * (auc_components(labels[held_out], genetic[held_out]).auc - 0.5)
