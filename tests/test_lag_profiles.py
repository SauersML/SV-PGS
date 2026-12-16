"""How far a block's LD reaches, read from its lag profile."""
from __future__ import annotations

import numpy as np

from sv_pgs.lag_profiles import extent_from_profile
from tests.stage0_support import stored_lag_profile


def test_the_extent_is_the_lag_where_the_excess_ld_is_unresolved() -> None:
    """A design whose LD reaches exactly three variants (a moving sum of four independent columns) has extent at most
    a few lags beyond three and at least three; independent columns have extent 1 (nothing to reach)."""
    generator = np.random.default_rng(7)
    samples, count = 4000, 300
    noise = generator.standard_normal((samples, count + 3))
    moving = sum(noise[:, shift:shift + count] for shift in range(4))
    for design, low, high in ((moving, 3, 8), (generator.standard_normal((samples, count)), 1, 2)):
        extent = extent_from_profile(*stored_lag_profile(design.T @ design, samples), samples, count, 1.0 / 64)
        assert low <= extent <= high, extent


def test_a_regions_extent_read_against_its_far_pairs_measured_null_is_its_true_short_one() -> None:
    """A pooled cohort of two groups whose genotype variances differ alike at every variant (1.5 and 0.5 of the pooled
    one: variance heterogeneity, no correlation) puts every unlinked pair's r^2 at kappa / n, kappa = E[v_x v_y] =
    (1.5^2 + 0.5^2) / 2 = 1.25, at every lag. Against chance's 1/n that excess over thousands of far pairs reads as LD
    and the extent runs far out; read against the far pairs' measured kappa / n (``null_scale``) the region's extent is
    its true one, its LD reaching three variants."""
    generator = np.random.default_rng(23)
    samples, count = 8000, 300
    scale = np.where(np.arange(samples) < samples // 2, np.sqrt(1.5), np.sqrt(0.5))
    noise = generator.standard_normal((samples, count + 3)) * scale[:, None]
    design = sum(noise[:, shift:shift + count] for shift in range(4))
    design -= design.mean(axis=0)
    excess, pairs = stored_lag_profile(design.T @ design, samples)
    far = np.arange(count) > 20
    kappa = 1.0 + float(excess[far].sum() / pairs[far].sum()) * samples
    assert 1.15 < kappa < 1.35
    assert extent_from_profile(excess, pairs, samples, count, 1.0 / 64) > 20
    assert 3 <= extent_from_profile(excess, pairs, samples, count, 1.0 / 64, null_scale=kappa) <= 8
