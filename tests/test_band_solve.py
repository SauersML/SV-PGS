"""T'R^-1 T from the band's factor and products with R (``band_solve``) against dense algebra."""

import numpy as np
import pytest

from sv_pgs.band_solve import BandFactor, inverse_form
from sv_pgs.gram_space import GramBand


@pytest.mark.parametrize("wider", [0, 6], ids=["definite", "indefinite"])
@pytest.mark.parametrize(("samples", "share"), [(2_000, 0.05), (300, 0.5), (120, 0.8)])
def test_the_form_is_the_dense_one_however_much_ld_the_band_leaves_out(samples: int, share: float, wider: int) -> None:
    """Three levels of signal: with few people and a strong prior the band alone is far from R, or not even definite. ``wider``
    pairs of neighbours have posteriors wider than their likelihoods, which leaves R a negative direction for each pair."""
    generator = np.random.default_rng(5)
    width, blocks = 40, 10
    count = width * blocks
    design = generator.standard_normal((samples, count))
    for column in range(1, count):
        design[:, column] = 0.95 * design[:, column - 1] + np.sqrt(1.0 - 0.95**2) * design[:, column]
    gram, noise = design.T @ design, 1.0 - share
    spans = [slice(block * width, (block + 1) * width) for block in range(blocks)]
    band = GramBand.from_arrays(
        within=[gram[span, span].astype(np.float32) for span in spans],
        cross=[gram[left, right].astype(np.float32) for left, right in zip(spans[:-1], spans[1:])],
        scores=np.zeros(count), target_square=1.0, sample_count=samples, residual_dimension=float(samples), working_bytes=1 << 20,
    )
    precision = count / share * np.exp(generator.normal(size=count))
    omega = np.diagonal(gram) / noise
    pairs = (np.arange(wider) * 7 * width // 4)[:, None] + np.arange(2)
    precision[pairs] = -0.5 * omega[pairs]
    diagonal = np.abs(precision) + omega
    # Columns that depend on one another, over nine orders of magnitude.
    right = np.sqrt(diagonal)[:, None] * (generator.standard_normal((count, 8)) * np.logspace(0, -9, 8)) @ generator.standard_normal((8, 12))
    total = np.diag(precision) + gram / noise
    assert (np.linalg.eigvalsh(total)[0] < 0.0) == (wider > 0)
    dense = right.T @ np.linalg.solve(total, right)
    factor = BandFactor(band, diagonal, omega)
    for tolerance in (1e-2, 1e-6):
        form, _rank, _products = inverse_form(lambda values: total @ values, factor.solve, right, tolerance)
        assert np.linalg.norm(form - dense) <= tolerance * np.linalg.norm(dense)


@pytest.mark.parametrize(
    "spectrum", [np.linspace(0.1, 3.0, 200), np.logspace(-3, 0, 200), np.append(np.linspace(-1.0, -0.2, 20), np.linspace(0.1, 1.0, 180))],
    ids=["even", "wide", "indefinite"],
)
@pytest.mark.parametrize("converged", [False, True], ids=["generic", "one-at-once"])
@pytest.mark.parametrize("tolerance", [1e-3, 1e-6, 1e-9])
def test_the_solve_ends_within_its_tolerance_in_every_direction(spectrum: np.ndarray, converged: bool, tolerance: float) -> None:
    """With a factor stored in float32 and far from R. A column along an eigenvector converges at the first step: kept in the
    residual block it made every later step amplify rounding, and the solve never ended."""
    generator = np.random.default_rng(2)
    count = spectrum.size
    basis = np.linalg.qr(generator.standard_normal((count, count)))[0]
    noise = generator.standard_normal((count, count))
    lower = np.linalg.cholesky(np.eye(count) + 0.3 * noise @ noise.T / count)
    total = lower @ (basis * spectrum) @ basis.T @ lower.T
    right = generator.standard_normal((count, 4))
    if converged:
        right[:, 0] = basis[:, count // 2]
    right = lower @ right
    dense = right.T @ np.linalg.solve(total, right)
    stored = lower.astype(np.float32).astype(np.float64)
    form, _rank, products = inverse_form(lambda values: total @ values, lambda values: np.linalg.solve(stored.T, np.linalg.solve(stored, values)), right, tolerance)
    # T'|R|^-1 T, |R| in the preconditioner's metric; T'R^-1 T itself where R is positive definite.
    size = np.linalg.solve(lower, right).T @ (basis / np.abs(spectrum)) @ basis.T @ np.linalg.solve(lower, right)
    whitened = np.linalg.inv(np.linalg.cholesky(size))
    assert np.max(np.abs(np.linalg.eigvalsh(whitened @ (form - dense) @ whitened.T))) <= tolerance
    assert products < count


def test_a_singular_precision_has_no_form() -> None:
    with pytest.raises(np.linalg.LinAlgError):
        inverse_form(lambda values: np.diag([1.0, 0.0, 2.0]) @ values, lambda values: values, np.eye(3)[:, :2], 1e-6)


def test_a_diagonal_that_is_not_positive_has_no_factor() -> None:
    band = GramBand.from_arrays(within=[np.eye(3, dtype=np.float32)], cross=[], scores=np.zeros(3), target_square=1.0, sample_count=9, residual_dimension=9.0, working_bytes=1 << 20)
    for bad in (np.nan, -1.0):
        with pytest.raises(np.linalg.LinAlgError):
            BandFactor(band, np.array([1.0, bad, 1.0]), np.full(3, 0.5))
