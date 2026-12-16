"""The leave-block-out windows cut to the fit's budget, the LD's extent they are cut at, and the far field beyond them."""

from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.marginal_variances import BlockGrams, refined_grams, window_width, window_working_bytes


def _banded(seed: int, sizes=(15, 25, 9)) -> tuple[np.ndarray, BlockGrams]:
    generator = np.random.default_rng(seed)
    count = int(sum(sizes))
    design = generator.standard_normal((120, count))
    design[:, 1:] += 0.7 * design[:, :-1]
    starts = np.concatenate([[0], np.cumsum(sizes)])
    blocks = tuple(np.arange(starts[index], starts[index + 1]) for index in range(len(sizes)))
    gram = design.T @ design
    within = tuple(gram[np.ix_(block, block)].astype(np.float32) for block in blocks)
    cross = tuple(gram[np.ix_(blocks[index], blocks[index + 1])].astype(np.float32) for index in range(len(sizes) - 1))
    return gram, BlockGrams(blocks=blocks, within=within, next_cross=cross, scale=0.5)


def test_refined_grams_are_slices_of_the_stored_grams() -> None:
    gram, grams = _banded(1)
    refined = refined_grams(grams, 4)
    assert np.array_equal(np.concatenate(refined.blocks), np.concatenate(grams.blocks))
    assert max(block.shape[0] for block in refined.blocks) <= 4
    assert len(refined.next_cross) == len(refined.blocks) - 1
    for index, block in enumerate(refined.blocks):
        np.testing.assert_allclose(refined.within_block(index), 0.5 * gram[np.ix_(block, block)], rtol=1e-6)
        if index + 1 < len(refined.blocks):
            np.testing.assert_allclose(refined.cross_block(index), 0.5 * gram[np.ix_(block, refined.blocks[index + 1])], rtol=1e-6)
    # Views of the stored arrays, not copies.
    assert np.shares_memory(refined.within[0], grams.within[0])


def test_window_width_keeps_every_window_within_the_budget() -> None:
    _gram, grams = _banded(2, sizes=(400, 300))
    for budget in (10_000, 1 << 20, 1 << 24):
        width = window_width(budget)
        refined = refined_grams(grams, width)
        assert window_working_bytes(refined) <= budget or width == 1
        # The next width up would not fit a window of three blocks at that width.
        assert window_working_bytes(refined_grams(BlockGrams(
            blocks=(np.arange(3 * (width + 1)),), within=(np.zeros((3 * (width + 1),) * 2),), next_cross=(),
        ), width + 1)) > budget


def test_ld_extent_is_the_lag_where_the_excess_ld_is_unresolved() -> None:
    """A design whose LD reaches exactly three variants (a moving sum of four independent columns) has extent at most
    a few lags beyond three and at least three; independent columns have extent 1 (nothing to reach)."""
    from sv_pgs.marginal_variances import ld_extent

    generator = np.random.default_rng(7)
    samples, count = 4000, 300
    noise = generator.standard_normal((samples, count + 3))
    moving = sum(noise[:, shift:shift + count] for shift in range(4))
    for design, low, high in ((moving, 3, 8), (generator.standard_normal((samples, count)), 1, 2)):
        gram = design.T @ design
        blocks = (np.arange(count // 2), np.arange(count // 2, count))
        grams = BlockGrams(
            blocks=blocks, within=tuple(gram[np.ix_(block, block)].astype(np.float32) for block in blocks),
            next_cross=(gram[np.ix_(blocks[0], blocks[1])].astype(np.float32),),
        )
        extent = ld_extent(grams, samples, 1 << 24, 1.0 / 64)
        assert low <= extent <= high, extent


def test_factored_far_field_trace_matches_the_spectral_one() -> None:
    """omega_F from Cholesky factors (``_far_field_factored``) equals ``far_field_trace`` from B's eigenvalues, and
    the factor returned is of I + omega_F B."""
    from sv_pgs.marginal_variances import BulkSolve, WindowCross, _far_field_factored
    from tests.oracles import far_field_trace

    generator = np.random.default_rng(9)
    design = generator.standard_normal((50, 30))
    whitened = design.T @ design * 0.01
    solve = BulkSolve(
        site_precision=np.ones(30), resolved=np.zeros(0, np.int64), resolved_core=np.zeros((0, 0)),
        resolved_cross=WindowCross(positions=(), values=()), bulk_trace=0.7, bulk_square_trace=0.5, kernel_square_trace=0.5, sample_count=400,
    )
    omega, lower = _far_field_factored(whitened, solve, np)
    expected = far_field_trace(0.7, 0.5, 400, np.linalg.eigvalsh(whitened))
    assert omega == pytest.approx(expected, rel=1e-12)
    np.testing.assert_allclose(lower @ lower.T, np.eye(30) + omega * whitened, rtol=1e-12, atol=1e-12)


def test_window_width_at_a_huge_budget_stops_at_the_widest_block() -> None:
    assert window_width(1 << 62, 41_984) == 41_984
    assert window_width(1 << 62, 1) == 1


def test_factored_far_field_trace_from_a_warm_start_reaches_the_same_root() -> None:
    """Newton from above the root (a neighbouring window's omega) lands on the same omega_F as from omega_S."""
    from sv_pgs.marginal_variances import BulkSolve, WindowCross, _far_field_factored
    from tests.oracles import far_field_trace

    generator = np.random.default_rng(11)
    design = generator.standard_normal((50, 30))
    whitened = design.T @ design * 0.01
    solve = BulkSolve(
        site_precision=np.ones(30), resolved=np.zeros(0, np.int64), resolved_core=np.zeros((0, 0)),
        resolved_cross=WindowCross(positions=(), values=()), bulk_trace=0.7, bulk_square_trace=0.5, kernel_square_trace=0.5, sample_count=400,
    )
    expected = far_field_trace(0.7, 0.5, 400, np.linalg.eigvalsh(whitened))
    for start in (0.7, 2.0 * expected, 0.9 * expected):
        omega, _lower = _far_field_factored(whitened, solve, np, start)
        assert omega == pytest.approx(expected, rel=1e-12)


def test_ld_lag_profiles_give_each_region_its_own_extent() -> None:
    """Per-block lag profiles: a region whose LD reaches three variants has an extent of at least three, an
    independent region's is one, and their rows sum to the whole design's profile (``ld_extent``)."""
    from sv_pgs.marginal_variances import extent_from_profile, ld_extent, ld_lag_profiles

    generator = np.random.default_rng(17)
    samples, count = 4000, 150
    noise = generator.standard_normal((samples, count + 3))
    linked = sum(noise[:, shift:shift + count] for shift in range(4))
    independent = generator.standard_normal((samples, count))
    design = np.column_stack([linked, independent])
    gram = design.T @ design
    blocks = (np.arange(count), np.arange(count, 2 * count))
    grams = BlockGrams(
        blocks=blocks, within=tuple(gram[np.ix_(block, block)].astype(np.float32) for block in blocks),
        next_cross=(gram[np.ix_(blocks[0], blocks[1])].astype(np.float32),),
    )
    excess, pairs = ld_lag_profiles(grams, samples, 1 << 24)
    assert excess.shape == pairs.shape == (2, count)
    assert 3 <= extent_from_profile(excess[0], pairs[0], samples, count, 1.0 / 64) <= 8
    assert extent_from_profile(excess[1], pairs[1], samples, count, 1.0 / 64) <= 2
    assert ld_extent(grams, samples, 1 << 24, 1.0 / 64) == extent_from_profile(excess.sum(axis=0), pairs.sum(axis=0), samples, 2 * count, 1.0 / 64)


def test_a_regions_extent_read_against_its_far_pairs_measured_null_is_its_true_short_one() -> None:
    """A pooled cohort of two groups whose genotype variances differ alike at every variant (1.5 and 0.5 of the pooled
    one: variance heterogeneity, no correlation) puts every unlinked pair's r^2 at kappa / n, kappa = E[v_x v_y] =
    (1.5^2 + 0.5^2) / 2 = 1.25, at every lag. Against chance's 1/n that excess over thousands of far pairs reads as LD
    and the extent runs far out; read against the far pairs' measured kappa / n (``null_scale``) the region's extent is
    its true one, its LD reaching three variants."""
    from sv_pgs.marginal_variances import extent_from_profile, ld_lag_profiles

    generator = np.random.default_rng(23)
    samples, count = 8000, 300
    scale = np.where(np.arange(samples) < samples // 2, np.sqrt(1.5), np.sqrt(0.5))
    noise = generator.standard_normal((samples, count + 3)) * scale[:, None]
    design = sum(noise[:, shift:shift + count] for shift in range(4))
    design -= design.mean(axis=0)
    gram = design.T @ design
    grams = BlockGrams(blocks=(np.arange(count),), within=(gram.astype(np.float32),), next_cross=())
    excess, pairs = ld_lag_profiles(grams, samples, 1 << 24)
    far = np.arange(excess.shape[1]) > 20
    kappa = 1.0 + float(excess[0, far].sum() / pairs[0, far].sum()) * samples
    assert 1.15 < kappa < 1.35
    assert extent_from_profile(excess[0], pairs[0], samples, count, 1.0 / 64) > 20
    assert 3 <= extent_from_profile(excess[0], pairs[0], samples, count, 1.0 / 64, null_scale=kappa) <= 8
