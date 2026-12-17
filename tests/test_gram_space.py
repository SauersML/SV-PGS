"""The summary band (``gram_space``): Stage 0's blocks read back as stored, the band is their Gram on the pairs its parts reach, and its
reads are the ledger's to keep or evict."""

from __future__ import annotations

import gc
import weakref
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sv_pgs.gram_space import GramBand
from sv_pgs.memory_broker import HOST, memory_scope
from tests.budgets import cpu_budget
from tests.stores import TRAINING, training_statistics, trait_store
from tests.test_full_data_fit import _two_trait_oracle


def _band(design: np.ndarray, widths: list[int]) -> GramBand:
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
    return GramBand(ld, samples)


def _dense(band: GramBand) -> np.ndarray:
    """The band as one matrix, by one read of each of its Grams."""
    out = np.zeros((int(band.starts[-1]),) * 2)
    for block in range(band.block_count):
        own = band.span(block)
        out[own, own] = band.within(block)
        cross = band.cross(block)
        if cross is not None:
            out[own, band.span(block + 1)], out[band.span(block + 1), own] = cross, cross.T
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
    band = GramBand(statistics.ld, statistics.sample_count)
    np.testing.assert_array_equal(band.squares, np.concatenate([np.diagonal(ld.block(b).projected_gram).astype(np.float64) for b in range(ld.block_count)]))


def test_a_band_that_a_failed_fit_never_released_goes_with_its_ledger(tmp_path: Path) -> None:
    """Each Gram block is charged while it lives, and the band's cache of them is the ledger's to evict."""
    store, covariate, targets, _genetic = trait_store(tmp_path / "store", 7)
    statistics = training_statistics(store, covariate, targets, tmp_path / "ld")
    with memory_scope(cpu_budget()) as broker:
        band = GramBand(statistics.ld, statistics.sample_count)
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
    band = GramBand(statistics.ld, statistics.sample_count)
    expected = _dense(band)
    stored = band.read_bytes
    assert band.block_count > 2
    with memory_scope(replace(cpu_budget(), host_bytes=stored)) as broker:
        band = GramBand(statistics.ld, statistics.sample_count)
        for _pass in range(2):
            np.testing.assert_array_equal(_dense(band), expected)
            assert band.read_bytes == stored
        assert broker.held(HOST) == broker.reclaimable(HOST) == stored
        band.release()
        assert broker.held(HOST) == 0


def test_the_reads_a_solve_spares_are_the_dense_design_s(tmp_path: Path) -> None:
    """Against the standardized training codes X and least squares: ||Xp d||^2 from the residuals a solve
    starts and ends with, and the covariates' coefficients of y - X m from Stage 0's X'C."""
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


def test_the_summary_band_is_stage0s_gram_on_the_pairs_its_parts_reach(tmp_path: Path) -> None:
    """``summary_band``: Stage 0's blocks re-cut by their measured LD extents into parts no wider than it, each
    part's Gram and each part's Gram with the next written once (as the band reads them). It is the dense Gram restricted to
    pairs within one part or two neighbouring ones, and every pair closer than its block's extent is among them."""
    from sv_pgs.gram_space import BandStore, summary_band
    from sv_pgs.lag_profiles import extent_from_profile, lag_pairs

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
    for block in range(band_store.block_count):
        if block and not band_store.has_adjacent(block):
            # No Gram across a chromosome's end: those neighbouring parts do not reach each other.
            left, right = slice(int(starts[block - 1]), int(starts[block])), slice(int(starts[block]), int(starts[block + 1]))
            reach[left, right] = reach[right, left] = False
    band = GramBand(ld, statistics.sample_count, band_store)
    np.testing.assert_array_equal(_dense(band), np.where(reach, dense, 0.0))
    # Every pair within its block's extent is reached.
    for block in range(ld.block_count):
        width = ld.block_width(block)
        extent = extent_from_profile(ld.lag_excess(block), lag_pairs(width, width), statistics.sample_count, width, 1.0 / 64, 1.0)
        first = int(ld.block_boundaries[block])
        members = np.arange(first, first + width)
        lag = np.abs(members[:, None] - members[None, :])
        assert np.all(reach[np.ix_(members, members)][lag < extent])
