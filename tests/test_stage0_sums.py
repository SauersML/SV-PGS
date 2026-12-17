"""Stage 0's sums for the fit (``genotype_statistics._project_block``): each block's lag profile and its squared Grams'
sums, taken while Stage 0 holds the block, are what their readers would take from the stored Grams, to the bit; the
EB start's moments from them are the dense design's; and the summary band laid out from the lag profiles and
written when needed is, written whole, the band copied out of every block, byte for byte."""

from __future__ import annotations

import filecmp
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs import full_data_fit
from sv_pgs.genotype_statistics import compute_genotype_statistics
from sv_pgs.gram_space import _BAND_FILES, _BAND_INDEX, BandStore, summary_band
from sv_pgs.lag_profiles import LAG_PROFILE_ROWS
from tests.budgets import cpu_budget
from tests.stage0_support import InMemoryTileSource, copied_band_store, mosaic_codes, stored_lag_profile

_SAMPLES = 160
_BLOCK_CAP = 1024
_LEVEL = 1.0 / 64


def _inputs():
    """Two chromosomes of mosaic LD, a second target so the scores are a matrix, a few records that repeat their neighbour
    (ties) and a covariate that repeats the intercept."""
    rng = np.random.default_rng(31)
    counts = {"chr1": 1500, "chr2": 700}
    codes = {name: mosaic_codes(rng, _SAMPLES, count) for name, count in counts.items()}
    codes["chr1"][20:60:10] = codes["chr1"][19:59:10]
    source = InMemoryTileSource(codes=codes, groups={name: np.arange(count, dtype=np.int64) for name, count in counts.items()})
    covariates = np.column_stack([np.ones(_SAMPLES), rng.normal(size=(_SAMPLES, 2)), np.ones(_SAMPLES)])
    return source, covariates, rng.normal(size=(_SAMPLES, 2))


def _statistics(directory: Path):
    """Stage 0 of ``_inputs`` on the threaded host buffer, some block wider than a projection panel's rows."""
    source, covariates, targets = _inputs()
    return compute_genotype_statistics(source, np.arange(_SAMPLES), covariates, targets, cpu_budget(cpu_threads=3), _BLOCK_CAP, directory)


def test_stage0_keeps_the_sums_its_readers_take_from_the_stored_grams(tmp_path: Path) -> None:
    statistics = _statistics(tmp_path / "ld")
    ld = statistics.ld
    widths = np.diff(ld.block_boundaries)
    assert widths.max() > LAG_PROFILE_ROWS and ld.block_count >= 3
    assert len(statistics.tie_map.kept_indices) < len(statistics.active_rows)
    # The lag profiles, as the stored Grams give them.
    excess, pairs = ld.lag_profiles()
    for block, width in enumerate(widths):
        for kept, expected in zip((excess, pairs), stored_lag_profile(ld.read_gram(block), statistics.sample_count)):
            assert np.array_equal(kept[block, :width], expected) and not kept[block, width:].any()
    # The squared Grams' sums, as the EB start squares them.
    for block in range(ld.block_count):
        square = ld.read_gram(block).astype(np.float64)
        square *= square
        assert np.array_equal(ld.square_columns(block), square.sum(axis=0)) and ld.square_sum(block) == float(square.sum())
        if ld.has_adjacent(block):
            coupling = ld.read_adjacent(block).astype(np.float64)
            coupling *= coupling
            assert np.array_equal(ld.adjacent_square_rows(block), coupling.sum(axis=1))
            assert np.array_equal(ld.adjacent_square_columns(block), coupling.sum(axis=0))
            assert ld.adjacent_square_sum(block) == float(coupling.sum())


def test_the_eb_start_s_moments_are_those_of_the_dense_design(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """y and X after the covariates, with LD kept within a block and with its neighbours on the chromosome, and tied records
    as one column whose prior variance is its members' sum."""
    source, covariates, targets = _inputs()
    statistics = _statistics(tmp_path / "ld")
    ties, block = statistics.tie_map, np.asarray(statistics.block_of_reduced)
    dosage = np.concatenate(list(source.codes.values()))[statistics.active_rows].astype(np.float64).T
    standardized = ((dosage - dosage.mean(axis=0)) / dosage.std(axis=0))[:, ties.kept_indices]
    basis = np.linalg.qr(covariates[:, :3])[0]
    design, target = (values - basis @ (basis.T @ values) for values in (standardized, targets))
    chromosome = np.asarray(statistics.active_rows)[ties.kept_indices] < source.codes["chr1"].shape[0]
    near = (np.abs(block[:, None] - block) <= 1) & (chromosome[:, None] == chromosome)
    assert not near.all()
    gram = np.where(near, design.T @ design, 0.0)
    offset = np.random.default_rng(32).normal(scale=0.5, size=dosage.shape[1])
    weights = np.bincount(ties.original_to_reduced, np.exp(offset))
    monkeypatch.setattr(full_data_fit, "moment_start", lambda **moments: moments)
    found = full_data_fit.moment_starts(statistics, [SimpleNamespace(log_variance_offset=offset)] * 2)
    assert len(found) == 2
    for moments, outcome in zip(found, target.T):
        assert moments == pytest.approx(dict(
            target_square=outcome @ outcome, residual_dimension=_SAMPLES - 3, score_square=np.sum(np.square(design.T @ outcome)),
            gram_trace=np.trace(gram), weighted_diagonal=weights @ np.diag(gram), weighted_square=weights @ np.sum(np.square(gram), axis=0),
            gram_square=np.sum(np.square(gram)),
        ), rel=1e-5)


@pytest.mark.parametrize("null_scale", [1.0, 1.3])
def test_the_summary_band_is_written_when_needed_and_whole_is_the_copied_band(tmp_path: Path, null_scale: float) -> None:
    statistics = _statistics(tmp_path / "ld")
    ld = statistics.ld
    band = summary_band(ld, statistics.sample_count, tmp_path / "band", _LEVEL, null_scale)
    copied = copied_band_store(ld, statistics.sample_count, tmp_path / "copied", _LEVEL, null_scale)
    assert band.extents == copied.extents and np.array_equal(band.widths, copied.widths)
    assert any(entry["parts"] > 1 for entry in band.extents) and band.block_count > 2
    # Only what pass_costs reads is written: part 0's Gram and part 1's Gram with it.
    assert 0 < band.written_bytes < band.stored_bytes
    last = band.block_count - 1
    unopened = BandStore(tmp_path / "band")
    with pytest.raises(RuntimeError, match="has not written"):
        unopened.read_gram(last)
    np.testing.assert_array_equal(band.read_gram(0), copied.read_gram(0))
    np.testing.assert_array_equal(band.read_adjacent(1), copied.read_adjacent(1))
    # A read of a part not yet written writes its Stage 0 block's parts first.
    np.testing.assert_array_equal(band.read_gram(last), copied.read_gram(last))
    band.complete()
    assert band.written_bytes == band.stored_bytes
    for file_name in _BAND_FILES.values():
        assert filecmp.cmp(tmp_path / "band" / file_name, tmp_path / "copied" / file_name, shallow=False)
    index = json.loads((tmp_path / "band" / _BAND_INDEX).read_text())
    copied_index = json.loads((tmp_path / "copied" / _BAND_INDEX).read_text())
    assert all(index[key] == copied_index[key] for key in copied_index) and index["unwritten"] == []
    # Opened again from its directory alone, the written band reads as it was written.
    reopened = BandStore(tmp_path / "band")
    for part in range(reopened.block_count):
        np.testing.assert_array_equal(reopened.read_gram(part), copied.read_gram(part))
        if copied.has_adjacent(part):
            np.testing.assert_array_equal(reopened.read_adjacent(part), copied.read_adjacent(part))


def test_the_cuda_buffer_hands_a_host_array_back_from_to_host() -> None:
    # Stage 0's lag profile is summed on the host (lag_profiles.lag_profile), and _project_block sends every array it
    # returns through the buffer's to_host. CuPy's ascontiguousarray refuses a NumPy array, and so
    # does the fake cupy here.
    from sv_pgs.genotype_buffers import CudaGenotypeBuffer

    def refuse(array):
        raise TypeError("Argument 'a' has incorrect type (expected cupy._core.core._ndarray_base, got numpy.ndarray)")

    buffer = object.__new__(CudaGenotypeBuffer)
    buffer._cupy = SimpleNamespace(ascontiguousarray=refuse)
    host = np.arange(12.0).reshape(3, 4)[:, ::2]
    returned = buffer.to_host(host)
    assert isinstance(returned, np.ndarray) and returned.flags.c_contiguous
    np.testing.assert_array_equal(returned, host)
