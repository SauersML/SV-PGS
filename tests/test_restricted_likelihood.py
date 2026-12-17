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


def _evidence(eigenvalues, squares, ratio, known_noise):
    square = np.sum(squares / (1.0 + ratio * eigenvalues))
    return -0.5 * (np.sum(np.log1p(ratio * eigenvalues)) + (square if known_noise else squares.size * np.log(square)))


@pytest.mark.parametrize("known_noise", [False, True])
@pytest.mark.parametrize("heritability", [0.0, 0.3, 0.9])
def test_the_evidence_of_ridge_is_the_dense_one(heritability: float, known_noise: bool) -> None:
    gaussian, relative, eigenvalues, squares = _problem(5, heritability, known_noise)
    found = ridge_evidence(gaussian, relative, DRAWS, 3, known_noise=known_noise)
    ratio = found.variance / found.noise
    spent = 1.0 / (1.0 + ratio * eigenvalues)
    np.testing.assert_allclose(found.noise, 1.0 if known_noise else np.sum(squares * spent) / squares.size, rtol=1.0 / DRAWS)
    np.testing.assert_allclose(found.residual_square, np.sum(squares * spent**2), rtol=1.0 / DRAWS)
    # A probe's quadratic form in A has the variance 2 |A|^2; four standard errors of the probes' average.
    assert abs(found.free - np.sum(spent)) <= 4.0 * np.sqrt(2.0 * np.sum((spent - spent.mean()) ** 2) / DRAWS) + squares.size / DRAWS
    ratios = np.exp(np.linspace(np.log(ratio) - 12.0, np.log(ratio) + 12.0, 2001))
    best = max(_evidence(eigenvalues, squares, one, known_noise) for one in ratios)
    # The probes move the variance by a share of its own standard error, which costs little of the evidence.
    assert _evidence(eigenvalues, squares, ratio, known_noise) >= best - 8.0 / DRAWS
    nothing = _evidence(eigenvalues, squares, 0.0, known_noise)
    spread = 4.0 * np.sqrt(0.5 * np.sum((np.log1p(ratio * eigenvalues) - np.log1p(ratio * eigenvalues).mean()) ** 2) / DRAWS)
    assert abs(found.gain - (_evidence(eigenvalues, squares, ratio, known_noise) - nothing)) <= spread + 4.0 / DRAWS
