"""``gram_space``: Stage 0's blocks read back as stored, the summary band is the Gram on the pairs its parts reach, its blocks are the
ledger's to evict, and a fit whose solves take the band predicts as one whose solves take none."""

from __future__ import annotations

import gc
import weakref
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from sv_pgs.gram_space import GramBand, pass_costs
from sv_pgs.memory_broker import HOST, memory_scope
from tests.budgets import cpu_budget, pin_route
from tests.stores import SAMPLES, TRAINING, made_up_trait, training_statistics, trait_problem, trait_request, trait_store, write_store
from tests.test_full_data_fit import _two_trait_oracle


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


def _band(design: np.ndarray, widths: list[int], working_bytes: int) -> GramBand:
    """The band of a design in blocks of ``widths``, its Grams read from memory in place of Stage 0's files."""
    gram, samples = design.T @ design, design.shape[0]
    spans = [slice(end - width, end) for width, end in zip(widths, np.cumsum(widths))]

    def read(rows: slice, columns: slice, out: np.ndarray) -> np.ndarray:
        out[:] = gram[rows, columns]
        return out

    ld = SimpleNamespace(
        block_count=len(widths), block_width=lambda block: widths[block], has_adjacent=lambda block: block > 0,
        ld_diagonal=lambda: np.diagonal(gram) / samples,
        read_gram=lambda block, out: read(spans[block], spans[block], out),
        read_adjacent=lambda block, out: read(spans[block - 1], spans[block], out),
    )
    return GramBand(SimpleNamespace(ld=ld, sample_count=samples), working_bytes)


def band_product(band: GramBand, values: Any, xp: Any = np) -> Any:
    """The band times ``values`` [groups, r], one read of it, with the block products that ``pass_costs`` times."""
    out = xp.zeros_like(values)
    for block in range(band.block_count):
        own = band.span(block)
        out[own] += band._times(band.within(block, xp), values[own], xp)
        cross = band.cross(block, xp)
        if cross is not None:
            following = band.span(block + 1)
            out[own] += band._times(cross, values[following], xp)
            out[following] += band._times(cross, values[own], xp, transposed=True)
    return out


def test_store_block_reads_are_the_mapped_blocks(tmp_path: Path) -> None:
    store, covariate, targets, _genetic = trait_store(tmp_path / "store", 7)
    statistics = training_statistics(store, covariate, targets, tmp_path / "ld")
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
    store, covariate, targets, _genetic = trait_store(tmp_path / "store", 7)
    statistics = training_statistics(store, covariate, targets, tmp_path / "ld")
    with memory_scope(cpu_budget()) as broker:
        band = GramBand(statistics, 1 << 20)
        band.within(0)
        assert any(lease.cache for lease in broker.leases)
        gone = weakref.ref(band)
        del band
    del broker
    gc.collect()
    assert gone() is None


def test_a_ledger_with_room_for_the_band_reads_it_once(tmp_path: Path) -> None:
    store, covariate, targets, _genetic = trait_store(tmp_path / "store", 7)
    statistics = training_statistics(store, covariate, targets, tmp_path / "ld")
    band = GramBand(statistics, 1 << 20)
    values = np.ones((band.group_count, 1))
    expected = band_product(band, values)
    stored = band.read_bytes
    assert band.block_count > 2
    with memory_scope(replace(cpu_budget(), host_bytes=stored)) as broker:
        band = GramBand(statistics, 1 << 20)
        for _pass in range(2):
            np.testing.assert_array_equal(band_product(band, values), expected)
            assert band.read_bytes == stored
        assert broker.held(HOST) == broker.reclaimable(HOST) == stored
        band.release()
        assert broker.held(HOST) == 0


def test_a_pass_is_timed_over_the_genotypes_and_over_the_band(tmp_path: Path) -> None:
    problem = trait_problem(tmp_path, 7)
    assert min(pass_costs(GramBand(problem.statistics, 1 << 22), problem.source, np)) > 0.0


def test_the_reads_a_solve_spares_are_the_dense_design_s(tmp_path: Path) -> None:
    """Against the standardized training codes X and least squares: ||Xp d||^2 from the residuals a solve starts and ends with,
    and the covariates' coefficients of y - X m from Stage 0's X'C."""
    from sv_pgs.dosage_store import DosageStore

    oracle_of, starts, statistics, _prior = _two_trait_oracle(tmp_path)
    oracle = oracle_of([0, 1])
    store = DosageStore.open(tmp_path / "store")
    signed = store.read_codes(0, store.n_variants)[statistics.active_rows, :TRAINING].astype(np.float64) - 127.0
    codes = ((signed - statistics.means[:, None]) / statistics.scales[:, None]).T
    covariates, targets = (np.asarray(values)[:TRAINING] for values in (oracle.gaussian.covariates, oracle.gaussian.targets))
    design = codes - covariates @ np.linalg.lstsq(covariates, codes, rcond=None)[0]
    began = [values.copy() for values in oracle.residual]
    assert list(oracle._solved(starts, [0, 1])) == [0, 1], oracle.refusals
    for model in range(2):
        dense = float(np.sum((design @ oracle.mean[:, model]) ** 2))
        assert dense > 1.0
        np.testing.assert_allclose(oracle._move_square(oracle.mean[:, model], oracle.residual[model] - began[model], model), dense, rtol=1e-6)
        alpha = np.linalg.lstsq(covariates, targets[:, model] - codes @ oracle.mean[:, model], rcond=None)[0]
        np.testing.assert_allclose(oracle.covariate_coefficients(model), alpha, rtol=1e-8, atol=1e-10)


@pytest.mark.slow  # two engine fits of a synthetic chromosome: about 40 s on one cluster node
def test_a_fit_whose_solves_take_the_band_predicts_as_one_whose_solves_take_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # One chromosome in one Stage 0 block, which the summary band cuts again by its measured LD.
    from sv_pgs import fit_model
    from sv_pgs.dosage_store import DosageStore
    from sv_pgs.model_acceptance import acceptance
    from tests.stage0_support import mosaic_codes

    generator = np.random.default_rng(7)
    codes = mosaic_codes(generator, SAMPLES, 240)
    write_store(tmp_path / "store", [{"chr22": np.rint(codes.astype(np.float64) / 127.0 * 1000.0).astype(np.int64)}])
    store = DosageStore.open(tmp_path / "store")
    dosage = store.read_codes(0, store.n_variants).astype(np.float64).T / 127.0
    covariate, targets, genetic = made_up_trait(generator, dosage)
    training = np.arange(SAMPLES) < TRAINING
    models = {}
    for route in ("samples", "gram"):
        pin_route(monkeypatch, route)
        models[route] = fit_model.fit(trait_request(store, covariate, targets, training, tmp_path / route))
    assert models["samples"].certificate["remaining_gain"][0] <= 0.5 / fit_model.DRAW_COUNT
    assert all(acceptance(models[route].certificate, models[route].refusals)["accepted"] for route in models)
    coefficients = [np.asarray(models[route].scoring[0].coefficients) for route in ("samples", "gram")]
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

    store, covariate, targets, _genetic = trait_store(tmp_path / "store", 7)
    statistics = training_statistics(store, covariate, targets, tmp_path / "ld")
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
    np.testing.assert_allclose(band_product(band, values), expected, rtol=1e-10, atol=1e-10 * float(np.max(np.abs(expected))))
    # Every pair within its block's extent is reached.
    for entry in band_store.extents:
        block = entry["block"]
        first = int(ld.block_boundaries[block])
        members = np.arange(first, first + entry["width"])
        lag = np.abs(members[:, None] - members[None, :])
        assert np.all(reach[np.ix_(members, members)][lag < entry["extent"]])
    assert band_store.stored_bytes > 0 and linked.all()
