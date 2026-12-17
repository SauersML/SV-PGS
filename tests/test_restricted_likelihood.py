"""Ridge's evidence from Lanczos runs against the dense spectrum."""

from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.dual_solve import DualGaussian
from sv_pgs.restricted_likelihood import ridge_evidence
from tests.oracles import DenseDualSource

DRAWS = 64
PEOPLE, RECORDS, BLOCK = 120, 200, 40


def _problem(seed: int, heritability: float, weighted: bool):
    """A solver of one model, its relative variances, and the dense K's eigenvalues with the outcome's squares along them."""
    rng = np.random.default_rng(seed)
    genotypes = rng.standard_normal((PEOPLE, RECORDS))
    genotypes[:, 1::2] = genotypes[:, ::2] + 0.1 * genotypes[:, 1::2]
    covariates = np.column_stack([np.ones(PEOPLE), rng.standard_normal((PEOPLE, 2))])
    covariates = np.column_stack([covariates, covariates[:, 1]])
    relative = np.exp(rng.normal(0.0, 1.0, RECORDS))
    genetic = genotypes @ (rng.standard_normal(RECORDS) * np.sqrt(relative))
    target = np.sqrt(heritability) * genetic / genetic.std() + np.sqrt(1.0 - heritability) * rng.standard_normal(PEOPLE)
    training = (np.arange(PEOPLE) % 6 > 0).astype(np.float64)
    weights = training * (rng.uniform(0.05, 0.25, PEOPLE) if weighted else 1.0)
    gaussian = DualGaussian(
        source=DenseDualSource(genotypes, [(start, start + BLOCK) for start in range(0, RECORDS, BLOCK)]),
        training=training[:, None], targets=target[:, None], covariates=covariates, sample_weights=weights[:, None],
    )
    root = np.sqrt(weights)[:, None]
    left, sizes, _right = np.linalg.svd(root * covariates, full_matrices=True)
    seen = np.flatnonzero(training)
    basis = np.linalg.svd((np.eye(PEOPLE) - left[:, :3] @ left[:, :3].T)[np.ix_(seen, seen)])[0][:, : seen.size - 3]
    assert sizes[3] < 1e-12 * sizes[0]
    design = basis.T @ (root * genotypes)[seen]
    eigenvalues, vectors = np.linalg.eigh((design * relative) @ design.T)
    return gaussian, relative, np.maximum(eigenvalues, 0.0), (vectors.T @ basis.T @ (root[:, 0] * target)[seen]) ** 2


def _average_share(eigenvalues: np.ndarray, squares: np.ndarray, own_noise: float, known_noise: bool) -> tuple[float, float]:
    """(the share's average given the data, the log of the likelihood's average over the shares over its value without any effect), by the midpoint rule."""
    shares = (np.arange(200_000) + 0.5) / 200_000
    ratios = shares / (1.0 - shares) * own_noise / eigenvalues.mean()
    gains = np.zeros(shares.size)
    square = np.zeros(shares.size)
    for value, part in zip(eigenvalues, squares):
        gains -= 0.5 * np.log1p(ratios * value)
        square += part / (1.0 + ratios * value)
    gains -= 0.5 * (square - squares.sum() if known_noise else squares.size * np.log(square / squares.sum()))
    chance = np.exp(gains - gains.max())
    return float(chance @ shares / chance.sum()), float(gains.max() + np.log(chance.mean()))


@pytest.mark.parametrize("known_noise", [False, True])
@pytest.mark.parametrize("heritability", [0.0, 0.3, 0.9])
def test_ridge_has_the_average_share_of_the_dense_likelihood(heritability: float, known_noise: bool) -> None:
    gaussian, relative, eigenvalues, squares = _problem(5, heritability, known_noise)
    found = ridge_evidence(gaussian, relative, DRAWS, 3, known_noise=known_noise)
    weights = np.asarray(gaussian.sample_weights)[:, 0]
    own_noise = float(weights[weights > 0.0].mean()) * np.pi**2 / 3.0 if known_noise else 1.0
    share, gain = _average_share(eigenvalues, squares, own_noise, known_noise)
    odds = found.variance / found.noise * eigenvalues.mean() / own_noise
    # The probes' determinant is off by a share of about 1 / sqrt(K) of the likelihood's own spread, and so is the average.
    assert abs(odds / (1.0 + odds) - share) <= 4.0 / np.sqrt(DRAWS) * np.sqrt(1.0 / 12.0)
    assert abs(found.gain - gain) <= 4.0 / np.sqrt(DRAWS)
    ratio = found.variance / found.noise
    np.testing.assert_allclose(found.noise, 1.0 if known_noise else np.sum(squares / (1.0 + ratio * eigenvalues)) / squares.size, rtol=1.0 / DRAWS)
    assert 0.0 < odds / (1.0 + odds) < 1.0


def test_an_outcome_that_the_covariates_explain_has_no_ridge() -> None:
    gaussian, relative, _eigenvalues, _squares = _problem(5, 0.3, False)
    gaussian.targets = np.zeros_like(np.asarray(gaussian.targets))
    with pytest.raises(FloatingPointError, match="nothing of the outcome"):
        ridge_evidence(gaussian, relative, DRAWS, 3)
