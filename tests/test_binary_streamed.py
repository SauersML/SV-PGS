"""The streamed full-data route's binary trait (``full_data_fit`` with ``binary_likelihood``'s sites): the
weighted dual solve against dense algebra, the streamed fixed point's predictor moments and joint fixed point, and the public fit end to end (calibrated probabilities, the deployment prevalence's offset, held-out ranking).
Synthetic data only: machinery checks, never accuracy."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy import optimize, stats
from scipy.special import expit

from all_of_us.held_out_comparison import auc_components
from sv_pgs import fit_model
from sv_pgs.artifact import predict
from sv_pgs.binary_likelihood import BernoulliSites, posterior_predictive_probability
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import DosageStore
from sv_pgs.dual_solve import DualGaussian, StreamedDualSource
from sv_pgs.full_data_fit import _FullDataMeanField, fit_empirical_bayes, moment_starts, scoring_models, stage0_lattice
from sv_pgs.scale_mixture import initial_hyperparameters, log_normal_hyperparameters, scale_mixture_prior
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from tests.budgets import cpu_budget
from tests.stores import DRAWS, SAMPLES, TRAINING, WORKSPACE_BYTES, all_codes, training_statistics, trait_request, trait_store, write_store


def _labels(genetic: np.ndarray, covariate: np.ndarray, seed: int) -> np.ndarray:
    generator = np.random.default_rng(seed)
    eta = -0.8 + 2.0 * genetic / np.std(genetic) + 0.3 * covariate
    return (generator.random(genetic.shape[0]) < expit(eta)).astype(float)


def _problem(tmp_path: Path, seed: int, apart: float | None = None, tied: bool = False):
    """With ``apart``, the covariate is the rarest variant's standardized column and that much of the random one."""
    store, covariate, _targets, genetic = trait_store(tmp_path / "store", seed, tied)
    labels = _labels(genetic, covariate, seed)
    if apart is not None:
        codes = store.read_codes(0, store.n_variants).astype(np.float64)
        spread = codes[:, :TRAINING].std(axis=1)
        rarest = codes[np.argmin(np.where(spread > 0.0, spread, np.inf))]
        covariate = (rarest - rarest.mean()) / rarest.std() + apart * covariate
    mask = np.arange(SAMPLES) < TRAINING
    sites = BernoulliSites.start(labels, mask)
    statistics = training_statistics(store, covariate, sites.response)
    member_count = statistics.active_rows.shape[0]
    start_noise = 1.0 / sites.weights[0]
    nodes, floor, top = stage0_lattice(statistics, 0, start_noise, np.zeros(member_count), 0.5 / DRAWS)
    prior = scale_mixture_prior(
        class_index=np.zeros(member_count, dtype=np.int64), log_variance_offset=np.zeros(member_count),
        annotation_design=np.zeros((member_count, 0)), annotation_groups=(), nodes=nodes, floor=floor, top=top,
    )
    store_covariates = np.column_stack([np.ones(SAMPLES), covariate])
    source = StreamedDualSource(StoreGenotypeBlockSource.from_statistics(all_codes(store), statistics, cpu_budget(), WORKSPACE_BYTES))
    gaussian = DualGaussian(
        source=source, training=mask[:, None].astype(float), targets=sites.response[:, None], covariates=store_covariates,
        sample_weights=sites.weights[:, None],
    )
    signed = store.read_codes(0, store.n_variants).astype(np.float64) - 127.0
    standardized = ((signed[statistics.active_rows] - statistics.means[:, None]) / statistics.scales[:, None]).T
    return store, covariate, labels, sites, statistics, prior, gaussian, standardized, store_covariates


def test_the_streamed_binary_fixed_point_is_joint_and_its_moments_are_the_dense_ones(tmp_path: Path) -> None:
    _store_, _covariate, _labels_, sites, statistics, prior, gaussian, standardized, covariates = _problem(tmp_path, 5)
    moments = moment_starts(statistics, prior.log_variance_offset)
    start = initial_hyperparameters(prior, moments[0].mean_variance)
    oracle = _FullDataMeanField(gaussian, statistics, prior, DRAWS, 1 << 22, 13, np.ones(1), sites=[sites])
    (point,) = oracle([start])
    assert point is not None
    assert oracle.noise[0] == 1.0 and oracle.reweights >= 1
    final = oracle.sites[0]
    _updated, _correction, gain = final.updated(*oracle._predictor_moments(0, oracle.mean[:, 0], oracle.variance[:, 0])[:2])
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
    mean, variance, _fitted = oracle._predictor_moments(0, oracle.mean[:, 0], oracle.variance[:, 0])
    assert np.allclose(mean[rows], c @ alpha + x @ effects, atol=1e-8)
    expected = (oblique**2) @ oracle.variance[:, 0] + np.einsum("ij,jk,ik->i", c, np.linalg.inv(gram), c)
    assert np.allclose(variance[rows], expected, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(oracle.covariate_coefficients(0), alpha, rtol=1e-8, atol=1e-10)


def test_a_solve_from_sites_that_are_wrong_about_everybody_ends_where_one_from_the_start_does(tmp_path: Path) -> None:
    """Sites built where every case is predicted a control and every control a case, 40 on the log odds: hardly any weight, and a first step that
    under a wide prior promises far more than any likelihood can have. The solve is put back to the start's sites after a sweep or two."""
    _store_, _covariate, labels, sites, statistics, prior, gaussian, *_rest = _problem(tmp_path, 5)
    lattice = prior.log_variance_grid
    wide = log_normal_hyperparameters(prior, float(np.log(moment_starts(statistics, prior.log_variance_offset)[0].mean_variance) + 4.0), float(lattice[1] - lattice[0]))
    wrong = BernoulliSites.at(labels, sites.training, -40.0 * (2.0 * labels - 1.0), np.zeros(SAMPLES))
    ends = []
    for given in (sites, wrong):
        oracle = _FullDataMeanField(gaussian, statistics, prior, DRAWS, 1 << 22, 13, np.ones(1), sites=[given])
        assert oracle([wide])[0] is not None
        ends.append((float(oracle.elbo[0]), int(oracle.model_passes[0]), float(oracle._bernoulli_ceiling[0])))
    (first, passes, ceiling), (second, more, _ceiling) = ends
    assert max(first, second) < ceiling and abs(first - second) <= 2.0 * (0.5 / DRAWS)
    assert more <= 2 * passes + 10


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
        (point,) = oracle([initial_hyperparameters(prior, moment_starts(statistics, prior.log_variance_offset)[0].mean_variance)])
        assert point is not None and oracle.reweights > 1 and oracle.mean_move[0] <= 1.0 / DRAWS
        ends.append((float(oracle.elbo[0]), int(oracle.model_passes[0])))
    (plain, passes), (low, low_passes), (high, high_passes) = ends
    assert low_passes == high_passes <= passes + 4  # what they are off by is found once
    assert low == pytest.approx(high, rel=1e-10) and abs(low - plain) <= 0.5 / DRAWS


def test_a_binary_trait_s_expected_rise_is_the_dense_one_and_has_the_evidence_s_slope(tmp_path: Path) -> None:
    """``FixedPoint.rise`` at the working weights against dense arithmetic, and against the solved evidence, whose sites move as well: both have the
    same slope, so a tenth of a short step leaves about a hundredth of what parts them."""
    from tests.test_full_data_fit import _expected

    _store_, _covariate, _labels, sites, statistics, prior, gaussian, standardized, covariates = _problem(tmp_path, 5)
    start = initial_hyperparameters(prior, moment_starts(statistics, prior.log_variance_offset)[0].mean_variance)
    oracle, generator = _FullDataMeanField(gaussian, statistics, prior, DRAWS, 1 << 22, 13, np.ones(1), sites=[sites]), np.random.default_rng(12)
    oracle.draw_count = 1 << 30  # solved to the last digits, so that the differences are of the evidence
    (point,) = oracle([start])
    evidence, rows = float(oracle.elbo[0]), oracle.sites[0].training
    weights, x, c = oracle.sites[0].weights[rows], standardized[rows], covariates[rows]
    oblique = x - c @ np.linalg.solve(c.T @ (weights[:, None] * c), c.T @ (weights[:, None] * x))
    precision = oblique.T @ (weights[:, None] * oblique)
    for _ in range(6):
        way = generator.standard_normal(prior.coefficient_size)
        parted = []
        for length in (0.03, 0.3, 30.0):
            moved = replace(start, coefficients=start.coefficients + length * way / np.linalg.norm(way))
            expected = point.rise(moved)
            dense, _least = _expected(prior, start, moved, point.cavity.precision, point.cavity.shift, precision)
            np.testing.assert_allclose(expected, dense, rtol=1e-5, atol=1e-5)
            assert None not in oracle([moved])
            parted.append(abs(float(oracle.elbo[0]) - evidence - expected))
            point.restore()
        assert parted[0] <= 0.03 * parted[1] + 1e-6, parted


def test_two_solutions_of_a_binary_trait_are_compared_without_a_read(tmp_path: Path) -> None:
    """Each carries its residual at weights of its own. How far apart they are in the first one's weights, ||Xp d||^2, is the dense
    algebra's, and no pass over the genotypes is made for it."""
    *_rest, sites, statistics, prior, gaussian, standardized, covariates = _problem(tmp_path, 5)
    size = moment_starts(statistics, prior.log_variance_offset)[0].mean_variance

    def solved(mean_variance: float) -> _FullDataMeanField:
        oracle = _FullDataMeanField(gaussian, statistics, prior, DRAWS, 1 << 22, 13, np.ones(1), sites=[sites])
        assert oracle([initial_hyperparameters(prior, mean_variance)])[0] is not None
        return oracle

    main, other = solved(size), solved(0.1 * size)
    rows, move = sites.training, main.mean[:, 0] - other.mean[:, 0]
    weights = main.sites[0].weights[rows]
    assert np.max(np.abs(other.sites[0].weights[rows] / weights - 1.0)) > 0.01
    root = np.sqrt(weights)[:, None]
    basis = np.linalg.qr(root * covariates[rows])[0]
    image = root[:, 0] * (standardized[rows] @ move)
    dense = float(np.sum(np.square(image - basis @ (basis.T @ image))))
    before = gaussian.count.passes
    images = [main._in_metric(oracle._predictor(oracle.residual[0], 0)[:, None], [0]) for oracle in (main, other)]
    assert gaussian.count.passes == before
    np.testing.assert_allclose(np.sum(np.square(images[0] - images[1])), dense, rtol=1e-8)


@pytest.mark.parametrize("size", [2.0, 30.0])
def test_new_sites_give_the_residual_of_the_means_without_a_read(tmp_path: Path, size: float) -> None:
    """Also from sites whose predictors are so far on the wrong side that the residual at them holds no digits of X m."""
    *_rest, sites, statistics, prior, gaussian, standardized, covariates = _problem(tmp_path, 5)
    oracle = _FullDataMeanField(gaussian, statistics, prior, DRAWS, 1 << 22, 13, np.ones(1), sites=[sites])
    generator, rows = np.random.default_rng(7), sites.training
    oracle.mean[:, 0] = generator.normal(scale=0.1, size=oracle.mean.shape[0])
    far = BernoulliSites.at(sites.labels, rows, generator.normal(scale=size, size=SAMPLES), generator.random(SAMPLES))
    oracle._move_sites(0, far)
    oracle.residual[0] = oracle._sample_residuals([0])[0]
    mean, _variance, fitted = oracle._predictor_moments(0, oracle.mean[:, 0], oracle.variance[:, 0])
    plain, own = standardized[rows] @ oracle.mean[:, 0], covariates[rows]
    alpha = np.linalg.solve(own.T @ (far.weights[rows, None] * own), own.T @ (far.pull[rows] - far.weights[rows] * plain))
    np.testing.assert_allclose(mean[rows], plain + own @ alpha, rtol=0.0, atol=1e-9 * np.max(np.abs(mean)))
    before = [label for label, _columns in gaussian.count.records].count("residual")
    oracle._reweight(0, sites, fitted)
    assert [label for label, _columns in gaussian.count.records].count("residual") == before
    residual = oracle._sample_residuals([0])[0]
    np.testing.assert_allclose(oracle.residual[0], residual, rtol=0.0, atol=1e-13 * np.linalg.norm(residual))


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
    error, leverage = oracle._predictor_moments(0, oracle.mean[:, 0], oracle.variance[:, 0])[1][rows], np.sum(np.square(basis), axis=1) / weights
    error = np.abs(error - np.square(left / root) @ variances - leverage)
    size = np.square(x) @ variances + leverage * (1.0 + variances @ lengths)
    assert np.all(error <= sum(x.shape) * np.finfo(np.float64).eps * size)
    assert 0.5 * weights @ error <= 1e-3 * (0.5 / DRAWS) ** 2


def test_a_further_oracle_has_the_metric_of_the_fit_s_own_until_its_sites_move(tmp_path: Path) -> None:
    """It reads nothing to begin with, nor where it goes back to where it began, and what it makes of other sites is its own."""
    _store_, _covariate, _labels_, sites, statistics, prior, gaussian, _standardized, _covariates = _problem(tmp_path, 9)
    generator = np.random.default_rng(10)
    names = "weights", "root", "targets", "group_squares", "member_squares", "projected_targets", "_cold_residual"
    settings = gaussian, statistics, prior, DRAWS, 1 << 22, 13, np.ones(1)
    main, alone = (_FullDataMeanField(*settings, sites=[sites]) for _oracle in range(2))
    held = {name: np.array(getattr(main, name)) for name in names}
    before = len(gaussian.count.records)
    order = _FullDataMeanField(*settings, order_seed=1, sites=[sites], metric_of=main)
    assert len(gaussian.count.records) == before
    assert order.member_squares is main.member_squares and order.visits != main.visits and order.visits == _FullDataMeanField(*settings, order_seed=1, sites=[sites]).visits
    moved = BernoulliSites.at(sites.labels, sites.training, generator.normal(scale=2.0, size=SAMPLES), generator.random(SAMPLES))
    for oracle in (order, alone):
        oracle._move_sites(0, moved)
    for name in names:
        np.testing.assert_array_equal(getattr(order, name), getattr(alone, name))
        np.testing.assert_array_equal(getattr(main, name), held[name])
    before = len(gaussian.count.records)
    order._move_sites(0, sites)
    assert len(gaussian.count.records) == before
    np.testing.assert_array_equal(order.member_squares, main.member_squares)
    with pytest.raises(ValueError, match="other sites"):
        _FullDataMeanField(*settings, order_seed=1, sites=[moved], metric_of=main)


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
        return sum(label == "column-squares" for label, _columns in gaussian.count.records)

    def held(broker) -> list:
        return [lease for lease in broker.leases if lease.purpose == purpose]

    with memory_scope(cpu_budget()) as broker:
        oracle = _FullDataMeanField(gaussian, statistics, prior, DRAWS, 1 << 22, 13, np.ones(1), sites=[sites])
        entries = len(held(broker))
        first, second = moved(), moved()
        before = reads()
        columns = oracle._group_columns(0, first)
        assert reads() == before + 1
        assert columns[1] is None, "the host holds no record's regressions on the covariates"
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


def test_each_draws_covariates_are_those_of_its_effects_in_the_fit_s_metric(tmp_path: Path) -> None:
    """The covariates' mean given a draw's effects b, (C'WC)^-1 C'W (z - X b) in the metric W of the main fixed point, against dense algebra,
    copies of a variant and negated ones among the records and draws of several modes; and at the average's means, its ``alpha``."""
    _store_, _covariate, _labels_, sites, statistics, prior, gaussian, standardized, covariates = _problem(tmp_path, 8, tied=True)
    assert statistics.ties.kept.shape[0] < statistics.active_rows.shape[0]

    def fitted(component, effects: np.ndarray) -> np.ndarray:
        weighted = component.weights[:, None] * covariates
        return component.anchor - np.linalg.solve(weighted.T @ covariates, weighted.T @ (standardized @ effects))

    fit = fit_empirical_bayes(gaussian=gaussian, statistics=statistics, prior=prior, draw_count=DRAWS, working_bytes=1 << 25, seed=13, sites=[sites]).search([0])
    reads = len(gaussian.count.records)
    assert not fit.certificate.sampled[0]
    model, = scoring_models(fit, prior, statistics, [TraitType.BINARY], DRAWS, seed=12)
    assert [label for label, _columns in gaussian.count.records[reads:]] == ["draws"]
    law = model.posterior_draws
    effects = law.tile(0, statistics.active_rows.shape[0])
    assert np.unique(law.components_of_draws(np.arange(law.weights.shape[1]))).shape[0] > 1
    average, = fit.binary_components
    for draw in range(DRAWS):
        np.testing.assert_allclose(model.covariate_draws[:, draw], fitted(average, effects[:, draw]), rtol=1e-9)
    np.testing.assert_allclose(model.alpha, fitted(average, fit.member_mean[:, 0]), rtol=1e-9)
    # Every risk has the covariates' own variance and the genetic part's mean, and over the training people the risks are their share of cases.
    rows = sites.training
    own = np.square(covariates[rows] @ model.covariate_spread).sum(axis=1)
    np.testing.assert_allclose(average.covariate_variance, own, rtol=1e-9)
    assert model.genetic_variance == pytest.approx(float(np.mean(average.predictor_variance - own)), rel=1e-9)
    risks = posterior_predictive_probability(average.predictor_mean, own + model.genetic_variance, model.predictive_intercept_shift)
    assert risks.mean() == pytest.approx(average.labels.mean(), rel=1e-9)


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
    # Calibration in the large on the training rows: no draw enters a risk.
    assert float(chance[training].mean()) == pytest.approx(float(labels[training].mean()), abs=1e-4)
    held_out = ~training
    assert auc_components(labels[held_out], chance[held_out]).auc > 0.5 + 0.5 * (auc_components(labels[held_out], genetic[held_out]).auc - 0.5)


def _rare_disease(people: int, variants: int, share: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(allele counts [people, variants], covariates, genetic value, outcome) of a disease that a share ``share`` of people have: variants in
    linkage disequilibrium in runs of 20, frequencies from 0.002 to 0.5, and a genetic variance of pi^2 / 3 on the log odds."""
    generator = np.random.default_rng(seed)
    cut = stats.norm.isf(np.exp(generator.uniform(np.log(0.002), np.log(0.5), variants)))
    counts = np.zeros((people, variants), dtype=np.int8)
    for _copy in range(2):
        value = generator.normal(size=people)
        for column in range(variants):
            fresh = generator.normal(size=people)
            value = fresh if column % 20 == 0 else 0.9 * value + np.sqrt(1.0 - 0.81) * fresh
            counts[:, column] += value > cut[column]
    causal = generator.choice(variants, max(20, variants // 100), replace=False)
    spread = counts.std(axis=0)
    spread[spread == 0.0] = 1.0
    genetic = ((counts[:, causal] - counts[:, causal].mean(axis=0)) / spread[causal]) @ generator.normal(size=causal.size)
    genetic *= np.sqrt(np.pi**2 / 3.0) / genetic.std()
    covariates = generator.normal(size=(people, 3))
    odds = genetic + 0.3 * covariates[:, 0]
    level = optimize.brentq(lambda c: expit(c + odds).mean() - share, -40.0, 20.0)
    return counts, covariates, genetic, (generator.random(people) < expit(level + odds)).astype(float)


def test_a_disease_with_one_case_in_a_hundred_ends_with_a_fit(tmp_path: Path) -> None:
    """Eight cases among 1,000 people and 1,000 variants. From the likelihood's own curvature at the prevalence, the start until December
    2026, a solve put someone at log odds of 1e10, and the trait had no fit."""
    counts, covariates, _genetic, outcome = _rare_disease(1500, 1000, 0.01, 2)
    training = np.arange(1500) < 1000
    assert outcome[training].sum() == 8
    write_store(tmp_path / "store", [{"chr22": 1000 * counts.T.astype(np.int64)}])
    store = DosageStore.open(tmp_path / "store")
    model = fit_model.fit(trait_request(
        store, covariates[:, 0], outcome, training, tmp_path / "work", trait_types=(TraitType.BINARY,), covariates=covariates,
        covariate_names=("a", "b", "c"), covariate_columns=np.ones((1, 3), dtype=bool),
    ))
    assert not model.failed
    prediction = predict(model, store, np.arange(1500), covariates, cpu_budget())
    chance = prediction.predictive_mean[:, 0]
    assert np.all((chance > 0.0) & (chance < 1.0)) and np.ptp(prediction.genetic.means[:, 0]) > 0.0
    assert float(chance[training].mean()) == pytest.approx(float(outcome[training].mean()), abs=0.005)


def test_a_binary_trait_s_orders_beside_each_other_give_the_mixture_they_give_one_after_another(tmp_path: Path) -> None:
    """To the bit: each order moves its own sites, and none sees another's."""
    from sv_pgs.full_data_fit import _mode_mixture
    from tests.test_full_data_fit import assert_the_same_mixture

    *_rest, sites, statistics, prior, gaussian, standardized, covariates = _problem(tmp_path, 5)
    start = initial_hyperparameters(prior, moment_starts(statistics, prior.log_variance_offset)[0].mean_variance)
    main = _FullDataMeanField(gaussian, statistics, prior, DRAWS, 1 << 22, 13, np.ones(1), sites=[sites])
    assert main([start])[0] is not None
    apart, beside = (_mode_mixture(main, gaussian, statistics, prior, DRAWS, 1 << 22, 13, (start,), beside=number) for number in (1, DRAWS))
    assert_the_same_mixture(beside, apart)


def test_a_binary_trait_s_solutions_move_its_fitted_values_as_their_laws_means_do(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each solution has sites of its own. How far its fitted values lie from the first solution's, which its residual says, is the sum over all places
    of what its law's means move there, in the first one's metric."""
    from sv_pgs import place_weights
    from sv_pgs.full_data_fit import _mode_mixture

    *_rest, sites, statistics, prior, gaussian, _standardized, _covariates = _problem(tmp_path, 5)
    start = initial_hyperparameters(prior, moment_starts(statistics, prior.log_variance_offset)[0].mean_variance)
    main = _FullDataMeanField(gaussian, statistics, prior, DRAWS, 1 << 22, 13, np.ones(1), sites=[sites])
    assert main([start])[0] is not None
    asked, moves, add = [], [], place_weights._Reading._add

    def adding(self, new) -> None:
        asked.append(self.asked)
        moves.append(new.moves.copy())
        add(self, new)

    monkeypatch.setattr(place_weights._Reading, "_add", adding)
    mixture = _mode_mixture(main, gaussian, statistics, prior, DRAWS, 1 << 22, 13, (start,), beside=DRAWS)
    assert mixture.counts[0] > 1 and all(one is asked[0] for one in asked)
    apart = np.sum(np.square(sum(moves) - asked[0].moves), axis=0) / asked[0].noise
    assert np.all(apart <= 1e-6 * asked[0].resolution) and np.all(np.sum(np.square(asked[0].moves[:, 1:]), axis=0) > asked[0].resolution)
