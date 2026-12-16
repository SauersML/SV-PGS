"""Stage 2 in Gram space (``gram_space``): the band's sweep is the sample-space sweep where the band holds all the LD,
its solves are the dense ones within their certificates, Stage 0's blocks read back as stored, and the fit on the
band agrees with the fit on the samples where the band is the whole Gram."""

from __future__ import annotations

import gc
import weakref
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs.dual_solve import DualGaussian, StreamedDualSource
from sv_pgs.full_data_fit import covariate_residual_variance, fit_full_data, stage0_lattice
from sv_pgs.genotype_statistics import DosageStoreTileSource, compute_genotype_statistics
from sv_pgs.gram_space import GramBand, pass_costs
from tests.dense_sweep import sweep as sample_sweep
from sv_pgs.memory_broker import HOST, memory_scope
from sv_pgs.scale_mixture_ep import scale_mixture_prior
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from tests.test_full_data_fit import _BLOCK_CAP, _DRAWS, _SAMPLES, _TRAINING, _WORKSPACE_BYTES, _budget, _store, _two_trait_oracle

_EPSILON = float(np.finfo(np.float64).eps)


def _banded_design(generator: np.random.Generator, widths: list[int], segment: int) -> np.ndarray:
    """Columns of block b supported on sample segments b and b + 1, each +-1 with equal counts there and 0 elsewhere:
    centred, so blocks two apart share no sample and are exactly orthogonal, while neighbours share a segment."""
    samples = segment * (len(widths) + 1)
    columns = []
    for block, width in enumerate(widths):
        support = np.arange(block * segment, (block + 2) * segment)
        for _ in range(width):
            values = np.zeros(samples)
            signs = np.repeat([-1.0, 1.0], support.shape[0] // 2)
            values[support] = generator.permutation(signs)
            columns.append(values)
    return np.column_stack(columns)


def _band(design: np.ndarray, outcome: np.ndarray, widths: list[int], working_bytes: int) -> GramBand:
    """The band of a design in blocks of ``widths`` for one outcome and no covariates, its Grams read from memory in place of
    Stage 0's files."""
    gram, samples = design.T @ design, design.shape[0]
    spans = [slice(end - width, end) for width, end in zip(widths, np.cumsum(widths))]

    def read(rows: slice, columns: slice, out: np.ndarray) -> np.ndarray:
        out[:] = gram[rows, columns]
        return out

    ld = SimpleNamespace(
        block_count=len(widths), block_width=lambda block: widths[block], has_adjacent=lambda block: block > 0,
        ld_diagonal=lambda: np.diagonal(gram) / samples,
        block=lambda block: SimpleNamespace(projected_score=design[:, spans[block]].T @ outcome[:, None], covariate_cross=np.zeros((widths[block], 0))),
        read_gram=lambda block, out: read(spans[block], spans[block], out),
        read_adjacent=lambda block, out: read(spans[block - 1], spans[block], out),
    )
    return GramBand(SimpleNamespace(
        ld=ld, sample_count=samples, covariate_rank=0, target_gram=np.array([[outcome @ outcome]]), covariate_target=np.zeros((0, 1)),
        covariate_gram_pseudo_inverse=np.zeros((0, 0)),
    ), working_bytes)


def _prior_arrays(generator: np.random.Generator, members: int):
    grid = np.linspace(-6.0, 1.0, 9)
    weights = generator.dirichlet(np.ones(grid.shape[0]))
    log_density = np.log(weights)[None, :]
    scales = generator.normal(-1.0, 0.3, size=members)
    return grid, log_density, scales


def test_band_sweep_is_the_sample_sweep_where_the_band_holds_all_the_ld() -> None:
    generator = np.random.default_rng(3)
    widths = [5, 7, 4, 6]
    design = _banded_design(generator, widths, 12)
    # A tie: the last group's column appears twice more, once negated, as members of its block.
    groups = np.concatenate([np.arange(design.shape[1]), [design.shape[1] - 1, design.shape[1] - 1]])
    signs = np.concatenate([np.ones(design.shape[1]), [1.0, -1.0]])
    starts = np.concatenate([[0], np.cumsum(widths)])
    outcome = design @ (generator.normal(size=design.shape[1]) * 0.4) + generator.normal(size=design.shape[0])
    band = _band(design, outcome, widths, 1 << 20)
    grid, log_density, scales = _prior_arrays(generator, groups.shape[0])
    block_of_group = np.searchsorted(starts, groups, side="right") - 1
    member_blocks = tuple(generator.permutation(np.flatnonzero(block_of_group == b)) for b in range(len(widths)))
    order = np.concatenate(member_blocks)
    class_index = np.zeros(groups.shape[0], dtype=np.int64)
    noise = 0.8
    band_state = [np.zeros(groups.shape[0]) for _ in range(5)]
    sample_state = [np.zeros(groups.shape[0]) for _ in range(5)]
    residual = outcome.copy()
    member_design = np.asfortranarray(design[:, groups] * signs[None, :])
    log_node_variance = scales[:, None] + grid[None, :]
    for _sweep_index in range(4):
        result = band.sweep(
            np, member_blocks=member_blocks, group=groups, sign=signs, class_index=class_index, log_density=log_density, scales=scales, grid=grid,
            noise=noise, mean=band_state[0], variance=band_state[1], shift=band_state[2], third=band_state[3], fourth=band_state[4],
        )
        divergence, weighted, residual_square, _sizes = sample_sweep(
            member_design, np.sum(member_design * member_design, axis=0), np.arange(groups.shape[0]), class_index, log_density,
            np.exp(log_node_variance), log_node_variance, noise, sample_state[0], residual, sample_state[1], sample_state[2], sample_state[3],
            sample_state[4], order,
        )
        # Update for update: each member's projection is x_j'r to the rounding of a band's sums (<= |band| terms).
        scale = np.max(np.abs(band_state[0])) + np.max(np.abs(sample_state[0]))
        np.testing.assert_allclose(band_state[0], sample_state[0], rtol=0, atol=64 * band.band_width * _EPSILON * max(scale, 1.0))
        np.testing.assert_allclose(result.residual_square, residual_square, rtol=0, atol=64 * band.band_width * _EPSILON * result.residual_size)
        np.testing.assert_allclose(result.divergence, divergence, rtol=64 * band.band_width * _EPSILON)
        np.testing.assert_allclose(result.weighted_variance, weighted, rtol=64 * band.band_width * _EPSILON)


def test_store_block_reads_are_the_mapped_blocks(tmp_path: Path) -> None:
    store, covariate, targets, _genetic = _store(tmp_path / "store", 7)
    training = np.arange(_TRAINING)
    statistics = compute_genotype_statistics(
        DosageStoreTileSource(store, np.arange(store.n_variants)), training, np.column_stack([np.ones(_TRAINING), covariate[training]]),
        targets[training, None], _budget(), _BLOCK_CAP, tmp_path / "ld",
    )
    ld = statistics.ld
    assert ld.block_count > 2
    for block in range(ld.block_count):
        np.testing.assert_array_equal(ld.read_gram(block), ld.block(block).projected_gram)
        if ld.has_adjacent(block):
            np.testing.assert_array_equal(ld.read_adjacent(block), ld.adjacent_block(block))
        else:
            assert ld.adjacent_block(block) is None
    # A read longer than one call moves is taken in pieces, each at most the call's limit.
    from sv_pgs import genotype_statistics

    widest = max(range(ld.block_count), key=ld.block_width)
    whole = ld.read_gram(widest)
    original = genotype_statistics._largest_read
    try:
        genotype_statistics._largest_read = lambda: 4096 + 4
        np.testing.assert_array_equal(ld.read_gram(widest), whole)
    finally:
        genotype_statistics._largest_read = original
    band = GramBand(statistics, 1 << 20)
    np.testing.assert_array_equal(band.squares, np.concatenate([np.diagonal(ld.block(b).projected_gram).astype(np.float64) for b in range(ld.block_count)]))


def test_a_band_that_a_failed_fit_never_released_goes_with_its_ledger(tmp_path: Path) -> None:
    """Each Gram block is charged while it lives, and the band's cache of them is the ledger's to evict."""
    store, covariate, targets, _genetic = _store(tmp_path / "store", 7)
    training = np.arange(_TRAINING)
    statistics = compute_genotype_statistics(
        DosageStoreTileSource(store, np.arange(store.n_variants)), training, np.column_stack([np.ones(_TRAINING), covariate[training]]),
        targets[training, None], _budget(), _BLOCK_CAP, tmp_path / "ld",
    )
    with memory_scope(_budget()) as broker:
        band = GramBand(statistics, 1 << 20)
        band.within(0)
        assert any(lease.cache for lease in broker.leases)
        gone = weakref.ref(band)
        del band
    del broker
    gc.collect()
    assert gone() is None


def test_a_ledger_with_room_for_the_band_reads_it_once(tmp_path: Path) -> None:
    store, covariate, targets, _genetic = _store(tmp_path / "store", 7)
    training = np.arange(_TRAINING)
    statistics = compute_genotype_statistics(
        DosageStoreTileSource(store, np.arange(store.n_variants)), training, np.column_stack([np.ones(_TRAINING), covariate[training]]),
        targets[training, None], _budget(), _BLOCK_CAP, tmp_path / "ld",
    )
    band = GramBand(statistics, 1 << 20)
    values = np.ones((band.group_count, 1))
    expected = band.product(values)
    stored = band.read_bytes
    assert band.block_count > 2
    with memory_scope(replace(_budget(), host_bytes=stored)) as broker:
        band = GramBand(statistics, 1 << 20)
        for _pass in range(2):
            np.testing.assert_array_equal(band.product(values), expected)
            assert band.read_bytes == stored
        assert broker.held(HOST) == broker.reclaimable(HOST) == stored
        band.release()
        assert broker.held(HOST) == 0


def _fits(tmp_path: Path, block_cap: int, seed: int = 7):
    store, covariate, targets, genetic = _store(tmp_path / "store", seed)
    training = np.arange(_TRAINING)
    training_covariates = np.column_stack([np.ones(_TRAINING), covariate[training]])
    statistics = compute_genotype_statistics(
        DosageStoreTileSource(store, np.arange(store.n_variants)), training, training_covariates, targets[training, None], _budget(),
        block_cap, tmp_path / "ld",
    )
    member_count = statistics.active_rows.shape[0]
    store_covariates = np.column_stack([np.ones(_SAMPLES), covariate])
    mask = np.zeros((_SAMPLES, 1))
    mask[training, 0] = 1.0
    offsets = np.zeros(member_count)
    classes = (np.arange(member_count) % 5 == 0).astype(np.int64)
    start_noise = float(covariate_residual_variance(targets[:, None], mask, store_covariates)[0])
    nodes, floor, top = stage0_lattice(statistics, 0, start_noise, offsets, 0.5 / _DRAWS)
    prior = scale_mixture_prior(
        class_index=classes, log_variance_offset=offsets, annotation_design=np.zeros((member_count, 0)), annotation_groups=(),
        nodes=nodes, floor=floor, top=top,
    )
    source = StreamedDualSource(StoreGenotypeBlockSource.from_statistics(store, statistics, _budget(), _WORKSPACE_BYTES))
    sample_space = DualGaussian(
        source=source, training=mask, targets=targets[:, None], covariates=store_covariates,
    )
    band = GramBand(statistics, 1 << 22)
    exact_space = DualGaussian(
        source=source, training=mask, targets=targets[:, None], covariates=store_covariates,
    )
    sample_seconds, gram_seconds = pass_costs(band, source, np)
    assert sample_seconds > 0.0 and gram_seconds > 0.0
    fits = [
        fit_full_data(gaussian=gaussian, statistics=statistics, prior=prior, draw_count=_DRAWS, working_bytes=1 << 22, seed=13, band=route_band)
        for gaussian, route_band in ((sample_space, None), (exact_space, band))
    ]
    return fits, statistics, store, genetic


def test_the_reads_a_solve_spares_are_the_dense_design_s(tmp_path: Path) -> None:
    """Against the standardized training codes X and least squares, on both routes: ||Xp d||^2 from the residuals a solve
    starts and ends with (the samples' r, the band route's fields Xp'r), and the covariates' coefficients of y - X m from
    Stage 0's X'C."""
    from sv_pgs.dosage_store import DosageStore
    from sv_pgs.full_data_fit import _GramMeanField

    oracle_of, starts, statistics, prior = _two_trait_oracle(tmp_path)
    samples = oracle_of([0, 1])
    band = _GramMeanField(oracle_of([0, 1]).gaussian, statistics, prior, _DRAWS, 1 << 22, 13, samples.noise.copy(), band=GramBand(statistics, 1 << 22))
    store = DosageStore.open(tmp_path / "store")
    signed = store.read_codes(0, store.n_variants)[statistics.active_rows, :_TRAINING].astype(np.float64) - 127.0
    codes = ((signed - statistics.means[:, None]) / statistics.scales[:, None]).T
    covariates, targets = (np.asarray(values)[:_TRAINING] for values in (samples.gaussian.covariates, samples.gaussian.targets))
    design = codes - covariates @ np.linalg.lstsq(covariates, codes, rcond=None)[0]
    for oracle in (samples, band):
        began = [values.copy() for values in oracle.residual]
        assert list(oracle._solved(starts, [0, 1])) == [0, 1], oracle.refusals
        for model in range(2):
            dense = float(np.sum((design @ oracle.mean[:, model]) ** 2))
            assert dense > 1.0
            np.testing.assert_allclose(oracle._move_square(oracle.mean[:, model], oracle.residual[model] - began[model], model), dense, rtol=1e-6)
            alpha = np.linalg.lstsq(covariates, targets[:, model] - codes @ oracle.mean[:, model], rcond=None)[0]
            np.testing.assert_allclose(oracle.covariate_coefficients(model), alpha, rtol=1e-8, atol=1e-10)


def _held_out_predictions(fits, statistics, store) -> list[np.ndarray]:
    signed = store.read_codes(0, store.n_variants).astype(np.float64) - 127.0
    standardized = (signed[statistics.active_rows] - statistics.means[:, None]) / statistics.scales[:, None]
    return [standardized.T[_TRAINING:_SAMPLES] @ fit.member_mean[:, 0] for fit in fits]


def _exact_is_the_sample_fit(sample_fit, exact_fit, statistics, store) -> None:
    """The exact route's fit is the sample-space fit's model: its fixed points solved to the
    fit's resolution, and its predictions those of the sample-space fit. The two reach their fixed points by different
    paths (the band's sweeps against the far field held for a round, against the samples' Gauss-Seidel), so where the
    mean field has several modes they may settle in different ones, and their outer loops end at different gains."""
    assert exact_fit.certificate.budget_unresolved[0] == 0
    assert exact_fit.certificate.mean_move[0] <= exact_fit.certificate.draw_tolerance[0]
    sample, exact = _held_out_predictions([sample_fit, exact_fit], statistics, store)
    print("exact route: remaining gains", sample_fit.certificate.remaining_gain[0], exact_fit.certificate.remaining_gain[0], "prediction correlation", np.corrcoef(sample, exact)[0, 1])
    assert np.corrcoef(sample, exact)[0, 1] > 0.99


@pytest.mark.slow  # two mean-field fits of the synthetic store: about a minute on one cluster node
def test_band_fit_is_the_sample_fit_with_one_block_per_chromosome(tmp_path: Path) -> None:
    # One block per chromosome, and the chromosomes' cross-Gram is chance LD only: the band is G but for the chance
    # coupling of the two chromosomes and float32's rounding of the stored Gram, which the refinement corrects.
    (sample_fit, exact_fit), statistics, store, _genetic = _fits(tmp_path, 256)
    assert statistics.ld.block_count == 2
    _exact_is_the_sample_fit(sample_fit, exact_fit, statistics, store)
    assert sample_fit.certificate.budget_unresolved[0] == 0


@pytest.mark.slow  # two mean-field fits of the synthetic store: about a minute on one cluster node
def test_band_fit_on_many_blocks_predicts_as_the_sample_fit(tmp_path: Path) -> None:
    (sample_fit, exact_fit), statistics, store, genetic = _fits(tmp_path, _BLOCK_CAP)
    assert statistics.ld.block_count > 2
    _exact_is_the_sample_fit(sample_fit, exact_fit, statistics, store)
    held_out = np.arange(_TRAINING, _SAMPLES)
    predictions = _held_out_predictions([sample_fit, exact_fit], statistics, store)
    accuracy = [np.corrcoef(values, genetic[held_out])[0, 1] for values in predictions]
    assert accuracy[1] > 0.5
    assert np.corrcoef(predictions[0], predictions[1])[0, 1] > 0.9


@pytest.mark.slow  # two engine fits of a synthetic chromosome: about 40 s on one cluster node
def test_the_band_route_predicts_as_the_sample_route_on_one_chromosome(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # One chromosome in one Stage 0 block: the band route re-cuts it by its measured LD extent and sweeps the band, its
    # far field corrected from the samples, and the sample route sweeps the samples; both are the one full-data
    # likelihood (timing picks the route; ``stage2_wiring``), so the two fits predict alike [own-sim]. On this store a
    # far-field refinement round lowers the exact ELBO (by 0.00536 nats at the start's third round), which once left
    # the band route's start with no fixed point and its model to the sample route's refit; the round is now redone
    # under its proximal minorizer (``full_data_fit._GramMeanField._solve_model``), and the band route's own fit stands.
    from sv_pgs import fit_model, stage2_wiring
    from sv_pgs.config import TraitType
    from sv_pgs.dosage_store import DosageStore
    from sv_pgs.model_acceptance import acceptance
    from tests.stage0_support import mosaic_codes
    from tests.test_dosage_store import _write_store

    generator = np.random.default_rng(7)
    codes = mosaic_codes(generator, _SAMPLES, 240)
    _write_store(tmp_path / "store", [{"chr22": np.rint(codes.astype(np.float64) / 127.0 * 1000.0).astype(np.int64)}])
    store = DosageStore.open(tmp_path / "store")
    dosage = store.read_codes(0, store.n_variants).astype(np.float64).T / 127.0
    causal = generator.choice(dosage.shape[1], size=15, replace=False)
    effects = np.zeros(dosage.shape[1])
    effects[causal] = generator.standard_normal(15)
    genetic = (dosage - dosage.mean(axis=0)) @ effects
    genetic *= np.sqrt(0.5) / np.std(genetic)
    covariate = generator.standard_normal(_SAMPLES)
    targets = 0.3 * covariate + genetic + np.sqrt(0.5) * generator.standard_normal(_SAMPLES)
    training = np.arange(_SAMPLES) < _TRAINING
    sweep = GramBand.sweep
    proximal_weights: list[float] = []

    def recorded(self, xp, **arguments):
        proximal_weights.append(float(arguments.get("proximal", 0.0)))
        return sweep(self, xp, **arguments)

    monkeypatch.setattr(GramBand, "sweep", recorded)
    models = {}
    for route, costs in (("samples", (0.0, np.inf)), ("band", (np.inf, 0.0))):
        monkeypatch.setattr(stage2_wiring, "pass_costs", lambda band, source, xp, costs=costs: costs)
        (tmp_path / route).mkdir()
        models[route] = fit_model.fit(fit_model.FitRequest(
            store=store, store_columns=np.arange(_SAMPLES, dtype=np.int64), covariates=covariate[:, None], covariate_names=("covariate",),
            covariate_columns=np.ones((1, 1), dtype=bool), targets=np.where(training, targets, np.nan)[:, None], training=training[:, None],
            model_names=("trait",), trait_types=(TraitType.QUANTITATIVE,), research_ids=tuple(f"person{index}" for index in range(_SAMPLES)),
            log_variance_offset=None, budget=_budget(), work_dir=tmp_path / route, seed=3,
        ))
    assert models["samples"].certificate["remaining_gain"][0] <= 0.5 / fit_model.DRAW_COUNT
    assert all(acceptance(models[route].certificate, models[route].refusals)["accepted"] for route in models)
    assert not any("band route" in reason for reason in models["band"].refusals) and max(proximal_weights) > 0.0
    coefficients = [np.asarray(models[route].scoring[0].coefficients) for route in ("samples", "band")]
    standardized = (dosage - dosage.mean(axis=0)) / dosage.std(axis=0)
    rows = np.asarray(models["samples"].scoring[0].store_rows)
    held_out = ~training
    predictions = [standardized[held_out][:, rows] @ values for values in coefficients]
    assert np.corrcoef(predictions[0], predictions[1])[0, 1] > 0.95
    assert np.corrcoef(predictions[1], genetic[held_out])[0, 1] > 0.5


def test_the_summary_band_is_stage0s_gram_on_the_pairs_its_parts_reach(tmp_path: Path) -> None:
    """``summary_band``: Stage 0's blocks re-cut by their measured LD extents into parts no wider than it, each
    part's Gram and each part's Gram with the next written once (as the band reads them). The band's product is the dense Gram's restricted to
    pairs within one part or two neighbouring ones, and every pair closer than its block's extent is among them."""
    from sv_pgs.gram_space import BandStore, summary_band

    store, covariate, targets, _genetic = _store(tmp_path / "store", 7)
    training = np.arange(_TRAINING)
    statistics = compute_genotype_statistics(
        DosageStoreTileSource(store, np.arange(store.n_variants)), training, np.column_stack([np.ones(_TRAINING), covariate[training]]),
        targets[training, None], _budget(), _BLOCK_CAP, tmp_path / "ld",
    )
    ld = statistics.ld
    band_store = summary_band(ld, statistics.sample_count, tmp_path / "band", 1.0 / 64)
    assert isinstance(band_store, BandStore) and int(band_store.widths.sum()) == int(ld.block_boundaries[-1])
    # The dense Gram Stage 0 holds: within blocks and between adjacent ones.
    count = int(ld.block_boundaries[-1])
    dense = np.zeros((count, count))
    for block in range(ld.block_count):
        span = slice(int(ld.block_boundaries[block]), int(ld.block_boundaries[block + 1]))
        dense[span, span] = ld.read_gram(block)
        if ld.has_adjacent(block):
            before = slice(int(ld.block_boundaries[block - 1]), int(ld.block_boundaries[block]))
            dense[before, span] = ld.read_adjacent(block)
            dense[span, before] = ld.read_adjacent(block).T
    starts = np.concatenate([[0], np.cumsum(band_store.widths)])
    part = np.searchsorted(starts, np.arange(count), side="right") - 1
    reach = np.abs(part[:, None] - part[None, :]) <= 1
    linked = np.ones(count, dtype=bool)
    for block in range(band_store.block_count):
        if block and not band_store.has_adjacent(block):
            # No Gram across a chromosome's end: those neighbouring parts do not reach each other.
            left, right = slice(int(starts[block - 1]), int(starts[block])), slice(int(starts[block]), int(starts[block + 1]))
            reach[left, right] = reach[right, left] = False
    band = GramBand(statistics, 1 << 20, store=band_store)
    values = np.random.default_rng(3).standard_normal((count, 2))
    expected = np.where(reach, dense, 0.0) @ values
    np.testing.assert_allclose(band.product(values), expected, rtol=1e-10, atol=1e-10 * float(np.max(np.abs(expected))))
    # Every pair within its block's extent is reached.
    for entry in band_store.extents:
        block = entry["block"]
        first = int(ld.block_boundaries[block])
        members = np.arange(first, first + entry["width"])
        lag = np.abs(members[:, None] - members[None, :])
        assert np.all(reach[np.ix_(members, members)][lag < entry["extent"]])
    assert band_store.stored_bytes > 0 and linked.all()


def test_the_proximal_update_maximizes_its_coordinate_minorizer() -> None:
    """A member's update under the proximal term (``gram_space._proximal_shift``) is q_j's law at the shift s whose mean
    m solves m = M(h - kappa (m - t)): the maximum over the shift of the coordinate's minorizer
    J(s) = (h - s) M(s) + log Z(s) - (kappa / 2) (M(s) - t)^2, which is the coordinate's ELBO less the term, and which
    at kappa = 0 is the plain update's (s = h)."""
    from sv_pgs.gram_space import _proximal_shift
    from sv_pgs.mean_field import law_moments, node_terms

    generator = np.random.default_rng(9)
    nodes = 30
    grid = np.linspace(-14.0, 3.0, nodes)
    log_density = np.log(generator.dirichlet(np.ones(nodes), size=1))
    weights = np.empty(nodes)

    def terms(omega: float) -> tuple[np.ndarray, np.ndarray]:
        base, conditional = np.empty((2, 1, nodes))
        node_terms(np.array([0.4]), grid, np.array([omega]), np.zeros(1, dtype=np.int64), log_density, base, conditional)
        return base[0], conditional[0]

    def minorizer(shift: float, h: float, omega: float, kappa: float, target: float) -> float:
        log_normalizer, mean, *_moments = law_moments(shift, *terms(omega), weights)
        return (h - shift) * mean + log_normalizer - 0.5 * kappa * (mean - target) ** 2

    for h, omega, kappa, target in ((3.0, 40.0, 120.0, -0.02), (-25.0, 400.0, 900.0, 0.05), (0.4, 9.0, 2.0, 0.3)):
        shift = _proximal_shift(h, kappa, target, *terms(omega), weights)
        mean = law_moments(shift, *terms(omega), weights)[1]
        np.testing.assert_allclose(shift, h - kappa * (mean - target), rtol=1e-12, atol=1e-12 * abs(h))
        best = minorizer(shift, h, omega, kappa, target)
        for delta in (1e-3, 1e-2, 1e-1):
            assert best >= max(minorizer(shift + delta * abs(h), h, omega, kappa, target), minorizer(shift - delta * abs(h), h, omega, kappa, target))
        assert _proximal_shift(h, 0.0, target, *terms(omega), weights) == h
    # From a field that is not finite the step ends, and not at a finite shift: the sweep's caller refuses it.
    for h in (np.nan, np.inf):
        assert not np.isfinite(_proximal_shift(h, 2.0, 0.3, *terms(9.0), weights))
