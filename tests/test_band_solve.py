"""The curvature from T'R^-1 T (``band_solve``) against dense algebra, against differences of the evidence's gradient with
the fixed point re-solved, and against the linear response of the dual solver's route, for both kinds of trait."""

from pathlib import Path

import numpy as np
import pytest

from sv_pgs.band_solve import BandFactor, inverse_form
from sv_pgs.full_data_fit import _FullDataMeanField, moment_starts
from sv_pgs.gram_space import GramBand
from sv_pgs.scale_mixture_ep import MixtureHyperparameters, _data_objective, curvature_correction, initial_hyperparameters
from tests.test_binary_streamed import _problem
from tests.test_full_data_fit import _DRAWS, _two_trait_oracle


@pytest.mark.parametrize(("samples", "share"), [(2_000, 0.05), (300, 0.5), (120, 0.8)])
def test_the_form_is_the_dense_one_however_much_ld_the_band_leaves_out(samples: int, share: float) -> None:
    """Three levels of signal: with few people and a strong prior the band alone is far from R, or not even definite."""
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
    diagonal = precision + omega
    # Columns that depend on one another, over nine orders of magnitude.
    right = np.sqrt(diagonal)[:, None] * (generator.standard_normal((count, 8)) * np.logspace(0, -9, 8)) @ generator.standard_normal((8, 12))
    total = np.diag(precision) + gram / noise
    dense = right.T @ np.linalg.solve(total, right)
    factor = BandFactor(band, diagonal, omega)
    for tolerance in (1e-2, 1e-6):
        form, _products = inverse_form(lambda values: total @ values, factor.solve, right, tolerance)
        assert np.linalg.norm(form - dense) <= tolerance * np.linalg.norm(dense)


@pytest.mark.parametrize("spectrum", [np.linspace(0.1, 3.0, 200), np.logspace(-3, 0, 200)], ids=["even", "wide"])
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
    form, products = inverse_form(lambda values: total @ values, lambda values: np.linalg.solve(stored.T, np.linalg.solve(stored, values)), right, tolerance)
    whitened = np.linalg.inv(np.linalg.cholesky(dense))
    assert np.max(np.abs(np.linalg.eigvalsh(whitened @ (form - dense) @ whitened.T))) <= tolerance
    assert products < count


def test_a_diagonal_that_is_not_positive_has_no_factor() -> None:
    band = GramBand.from_arrays(within=[np.eye(3, dtype=np.float32)], cross=[], scores=np.zeros(3), target_square=1.0, sample_count=9, residual_dimension=9.0, working_bytes=1 << 20)
    for bad in (np.nan, -1.0):
        with pytest.raises(np.linalg.LinAlgError):
            BandFactor(band, np.array([1.0, bad, 1.0]), np.full(3, 0.5))


def _curvature(oracle: _FullDataMeanField, hyperparameters, prior) -> np.ndarray:
    (point,) = oracle([hyperparameters])
    coefficients = hyperparameters.coefficients
    correction = curvature_correction(prior, coefficients, point.cavity, point.posterior, 1 << 22, 1e-9 * coefficients.shape[0])
    mapping = prior.coefficient_map
    return correction.on(mapping) - mapping.T @ _data_objective(prior, coefficients, point.cavity, 1 << 22).hessian @ mapping


def test_a_view_that_releases_directions_reads_the_same_curvature(tmp_path: Path) -> None:
    """The form is asked on the free coefficients first and once more, on all of them, when an edge is released."""
    oracle, starts, statistics, prior = _two_trait_oracle(tmp_path)
    banded = oracle([0])
    banded.solver_band = GramBand(statistics, 1 << 22)
    (point,) = banded([starts[0]])
    correction = curvature_correction(prior, starts[0].coefficients, point.cavity, point.posterior, 1 << 22, 1e-9)
    form, asked = correction._form, []
    correction._form = lambda directions: asked.append(directions.shape[1]) or form(directions)
    few, more, whole = (correction.on(prior.coefficient_map[:, :count]) for count in (2, 4, None))
    np.testing.assert_allclose(few, whole[:2, :2], atol=1e-6 * np.linalg.norm(whole))
    np.testing.assert_allclose(more, whole[:4, :4], atol=1e-6 * np.linalg.norm(whole))
    assert asked == [2, prior.coefficient_map.shape[1]]


def test_the_curvature_is_the_derivative_of_the_evidence_s_gradient(tmp_path: Path) -> None:
    """At a fixed point the evidence's gradient is the fixed-cavity one, so B is minus its derivative with the fixed point, its
    noise included, solved again at each moved prior. Both routes are held to the same differences (two steps,
    Richardson's extrapolation), with the solves run to the ELBO's rounding."""
    oracle, starts, statistics, prior = _two_trait_oracle(tmp_path)
    start = starts[0]
    dual, banded = oracle([0]), oracle([0])
    banded.solver_band = GramBand(statistics, 1 << 22)
    for route in (dual, banded):
        route.draw_count = 2**60
    directions = np.linalg.qr(np.random.default_rng(3).standard_normal((prior.coefficient_size, 3)))[0]
    curvatures = {name: directions.T @ _curvature(route, start, prior) @ directions for name, route in (("dual", dual), ("band", banded))}
    (held,) = dual([start])

    def gradient(coefficients: np.ndarray) -> np.ndarray:
        held.restore()
        (point,) = dual([MixtureHyperparameters(coefficients=coefficients, log_smoothing=start.log_smoothing)])
        assert point is not None, dual.refusals
        return directions.T @ (prior.coefficient_map.T @ _data_objective(prior, coefficients, point.cavity, 1 << 22).gradient)

    def difference(step: float) -> np.ndarray:
        return np.column_stack([
            (gradient(start.coefficients - step * direction) - gradient(start.coefficients + step * direction)) / (2.0 * step) for direction in directions.T
        ])

    coarse, fine = difference(2e-2), difference(1e-2)
    numeric = fine + (fine - coarse) / 3.0
    size = np.linalg.norm(numeric)
    errors = {name: float(np.linalg.norm(value - numeric) / size) for name, value in curvatures.items()}
    print("B against differences:", errors, "| steps differ by", float(np.linalg.norm(fine - coarse) / size),
          "| asymmetry", float(np.linalg.norm(numeric - numeric.T) / size), "| routes differ by", float(np.linalg.norm(curvatures["dual"] - curvatures["band"]) / size))
    assert max(errors.values()) <= 2e-3, errors


def test_a_quantitative_model_s_curvature_is_the_dual_route_s(tmp_path: Path) -> None:
    """On every coefficient, at a fixed point solved to rounding: the two formulas are equal only where it is exact."""
    oracle, starts, statistics, prior = _two_trait_oracle(tmp_path)
    dual, banded = oracle([0]), oracle([0])
    banded.solver_band = GramBand(statistics, 1 << 22)
    dual.draw_count = banded.draw_count = 2**60
    expected = _curvature(dual, starts[0], prior)
    np.testing.assert_allclose(_curvature(banded, starts[0], prior), expected, atol=1e-6 * np.linalg.norm(expected))


def test_a_binary_model_s_curvature_is_the_dual_route_s(tmp_path: Path) -> None:
    curvatures = []
    for name in ("dual", "banded"):
        (tmp_path / name).mkdir()
        _store, _covariate, _labels, sites, statistics, prior, gaussian, _standardized, _covariates = _problem(tmp_path / name, 5)
        oracle = _FullDataMeanField(gaussian, statistics, prior, _DRAWS, 1 << 22, 13, np.ones(1), sites=[sites])
        if name == "banded":
            oracle.solver_band = GramBand(statistics, 1 << 22)
        curvatures.append(_curvature(oracle, initial_hyperparameters(prior, moment_starts(statistics, prior)[0].mean_variance), prior))
    np.testing.assert_allclose(curvatures[1], curvatures[0], atol=1e-6 * np.linalg.norm(curvatures[0]))
