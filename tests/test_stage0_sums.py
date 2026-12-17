"""Stage 0's sums for the fit (``genotype_statistics._project_block``): each block's lag profile and its squared Grams'
sums, taken while Stage 0 holds the block, are what their readers would take from the stored Grams, to the bit; the
EB start from them is the start that read every Gram again."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sv_pgs.full_data_fit import moment_starts
from sv_pgs.genotype_statistics import compute_genotype_statistics
from sv_pgs.lag_profiles import LAG_PROFILE_ROWS
from sv_pgs.scale_mixture_ep import device_scope
from tests.budgets import cpu_budget
from tests.stage0_support import InMemoryTileSource, moment_starts_read_all, mosaic_codes, stored_lag_profile

_SAMPLES = 160
_BLOCK_CAP = 1024


def _statistics(directory: Path):
    """Two chromosomes of mosaic LD, the first wider than a projection panel's rows in some block, on the threaded host
    buffer, with a second target so the scores are a matrix and a few records that repeat their neighbour (ties)."""
    rng = np.random.default_rng(31)
    counts = {"chr1": 1500, "chr2": 700}
    codes = {name: mosaic_codes(rng, _SAMPLES, count) for name, count in counts.items()}
    codes["chr1"][20:60:10] = codes["chr1"][19:59:10]
    source = InMemoryTileSource(codes=codes, groups={name: np.arange(count, dtype=np.int64) for name, count in counts.items()})
    covariates = np.column_stack([np.ones(_SAMPLES), rng.normal(size=(_SAMPLES, 2))])
    budget = cpu_budget(cpu_threads=3)
    statistics = compute_genotype_statistics(source, np.arange(_SAMPLES), covariates, rng.normal(size=(_SAMPLES, 2)),
                                             budget, _BLOCK_CAP, directory)
    return statistics, rng


def test_stage0_keeps_the_sums_its_readers_take_from_the_stored_grams(tmp_path: Path) -> None:
    statistics, rng = _statistics(tmp_path / "ld")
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
    # The EB start from those sums is the read-everything start as a device ran it, to the bit. Its one sum not Stage
    # 0's, sum_j u_j G_jj, is a dot product with the Gram's diagonal, which a device's copy brought back contiguous, as
    # the stored diagonal is; on the host it was a strided view, which BLAS sums in another order (a few units in the
    # last place apart), so the read-everything start runs here on a host module whose diagonal comes back as a
    # device's does.
    prior = SimpleNamespace(log_variance_offset=rng.normal(scale=0.5, size=np.asarray(statistics.active_rows).shape[0]))
    device_like = SimpleNamespace(asarray=np.asarray, float64=np.float64, diag=lambda values: np.ascontiguousarray(np.diag(values)))
    with device_scope(device_like):
        read_all = moment_starts_read_all(statistics, prior)
    assert moment_starts(statistics, prior) == read_all
