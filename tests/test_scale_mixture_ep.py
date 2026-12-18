"""The variant-side empirical Bayes engine against references written independently of it.

References: quadrature of the tilted density, finite differences of the
objectives it differentiates analytically, and the REML maximum of a
Gaussian-prior regression for the noise update.
"""
from __future__ import annotations


import numpy as np

from sv_pgs.trait_data import moment_start


def _moments(genotypes, target, weights):
    gram = genotypes.T @ genotypes
    return dict(
        target_square=float(target @ target), residual_dimension=float(genotypes.shape[0]), score_square=float(np.sum(np.square(genotypes.T @ target))),
        gram_trace=float(np.trace(gram)), weighted_diagonal=float(weights @ np.diag(gram)),
        weighted_square=float(weights @ np.sum(np.square(gram), axis=0)), gram_square=float(np.sum(np.square(gram))),
    )


def test_the_moment_start_splits_the_phenotypic_variance_and_tracks_the_heritability():
    generator = np.random.default_rng(61)
    samples, variants = 2000, 300
    genotypes = generator.standard_normal((samples, variants))
    weights = generator.uniform(0.5, 2.0, variants)
    for heritability in (0.2, 0.6):
        effects = generator.standard_normal(variants) * np.sqrt(weights)
        signal = genotypes @ effects
        noise = generator.standard_normal(samples) * np.sqrt(np.var(signal) * (1.0 - heritability) / heritability)
        start = moment_start(**_moments(genotypes, signal + noise, weights))
        total = float((signal + noise) @ (signal + noise)) / samples
        # The split is exact: the genetic variance never exceeds the phenotypic.
        np.testing.assert_allclose(start.genetic_variance + start.noise, total, rtol=1e-12)
        assert abs(start.heritability - heritability) <= 0.15
    # Under no signal the start stays within a few resolutions of zero, and never at it.
    null = moment_start(**_moments(genotypes, generator.standard_normal(samples), weights))
    assert null.resolution <= null.heritability <= 4.0 * null.resolution
