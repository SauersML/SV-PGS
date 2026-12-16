"""The curvature from T'R^-1 T (``band_solve``) against dense algebra, against differences of the evidence's gradient with
the fixed point re-solved, and against the linear response of the dual solver's route, for both kinds of trait."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs import full_data_fit
from sv_pgs.band_solve import BandFactor, inverse_form
from sv_pgs.full_data_fit import _FullDataMeanField, moment_starts
from sv_pgs.gram_space import GramBand
from sv_pgs.scale_mixture_ep import MixtureHyperparameters, NoResponse, _data_objective, curvature_correction, initial_hyperparameters
from tests.test_binary_streamed import _problem
from tests.test_full_data_fit import _DRAWS, _mean_field_fit, _two_trait_oracle


BANDS = [(2_000, 0.05), (300, 0.5), (120, 0.8)]
"""People and the prior's share: three levels of signal. With few people and a strong prior the band alone is far from R, or not even definite."""


def banded_problem(samples: int, share: float, wider: int) -> tuple[GramBand, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(band, D, omega, T, R) with LD past the band. ``wider`` pairs of neighbours have posteriors wider than their likelihoods, which
    leaves R a negative direction for each pair."""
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
    return band, diagonal, omega, right, np.diag(precision) + gram / noise


@pytest.mark.parametrize("wider", [0, 6], ids=["definite", "indefinite"])
@pytest.mark.parametrize(("samples", "share"), BANDS)
def test_the_form_is_the_dense_one_however_much_ld_the_band_leaves_out(samples: int, share: float, wider: int) -> None:
    band, diagonal, omega, right, total = banded_problem(samples, share, wider)
    assert (np.linalg.eigvalsh(total)[0] < 0.0) == (wider > 0)
    dense = right.T @ np.linalg.solve(total, right)
    factor = BandFactor(band, diagonal, omega)
    for tolerance in (1e-2, 1e-6):
        form, _rank, _products = inverse_form(lambda values: total @ values, factor.solve, right, tolerance)
        assert np.linalg.norm(form - dense) <= tolerance * np.linalg.norm(dense)


@pytest.mark.parametrize(
    "spectrum", [
        np.linspace(0.1, 3.0, 200), np.logspace(-3, 0, 200), np.append(np.linspace(-1.0, -0.2, 20), np.linspace(0.1, 1.0, 180)),
        np.logspace(-5, 0, 200), np.logspace(-6, 0, 200), np.append(-np.logspace(-6, 0, 20), np.logspace(-6, 0, 180)),
    ],
    ids=["even", "wide", "indefinite", "five-decades", "six-decades", "six-decades-indefinite"],
)
@pytest.mark.parametrize("converged", [False, True], ids=["generic", "one-at-once"])
@pytest.mark.parametrize("tolerance", [1e-3, 1e-6, 1e-9])
@pytest.mark.parametrize("seed", [2, 3, 4])
def test_the_solve_ends_within_its_tolerance_in_every_direction(spectrum: np.ndarray, converged: bool, tolerance: float, seed: int) -> None:
    """With a factor stored in float32 and far from R. A column along an eigenvector converges at the first step: kept in the
    residual block it made every later step amplify rounding, and the solve never ended. Nor did it over five orders of magnitude and
    more, where rounding hides the tolerance."""
    generator = np.random.default_rng(seed)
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
    resolved = np.finfo(np.float64).eps * count * np.max(np.abs(spectrum)) / np.min(np.abs(spectrum))
    assert np.max(np.abs(np.linalg.eigvalsh(whitened @ (form - dense) @ whitened.T))) <= max(tolerance, resolved)
    assert products < count


def test_a_singular_precision_has_no_form() -> None:
    with pytest.raises(np.linalg.LinAlgError):
        inverse_form(lambda values: np.diag([1.0, 0.0, 2.0]) @ values, lambda values: values, np.eye(3)[:, :2], 1e-6)


def test_the_factor_solves_a_block_without_columns() -> None:
    """The second pass over a new block has none left where the columns add no direction to the blocks before."""
    eye = np.eye(3, dtype=np.float32)
    band = GramBand.from_arrays(
        within=[eye, eye], cross=[np.full((3, 3), 0.2, dtype=np.float32)], scores=np.zeros(6), target_square=1.0, sample_count=9, residual_dimension=9.0,
        working_bytes=1 << 20,
    )
    assert BandFactor(band, np.full(6, 2.0), np.full(6, 0.5)).solve(np.zeros((6, 0))).shape == (6, 0)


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
    correction._form = lambda directions, error: asked.append((directions.shape[1], error)) or form(directions, error)
    few, more, whole = (correction.on(prior.coefficient_map[:, :count]) for count in (2, 4, None))
    np.testing.assert_allclose(few, whole[:2, :2], atol=1e-6 * np.linalg.norm(whole))
    np.testing.assert_allclose(more, whole[:4, :4], atol=1e-6 * np.linalg.norm(whole))
    every, request = prior.coefficient_map.shape[1], correction.resolution
    assert asked == [(2, request), (every, request)]
    # Asked for less error it is solved once more, on what it had; asked for no less, not at all.
    finer = correction.tightened(0.01 * request)
    assert asked[2:] == [(every, 0.01 * request)] and finer.resolution == 0.01 * request and correction.tightened(request) is correction
    np.testing.assert_allclose(finer.on(prior.coefficient_map), whole, atol=1e-6 * np.linalg.norm(whole))


def test_a_factor_the_device_does_not_hold_goes_to_the_host_for_good(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    oracle, starts, statistics, prior = _two_trait_oracle(tmp_path)
    banded = oracle([0])
    banded.solver_band = GramBand(statistics, 1 << 22)
    (point,) = banded([starts[0]])

    def curvature() -> np.ndarray:
        """At the one point: the oracle, called again, starts from its last state and ends a little elsewhere."""
        return curvature_correction(prior, starts[0].coefficients, point.cavity, point.posterior, 1 << 22, 1e-9).on(prior.coefficient_map)

    expected, form, form_on, on_host = curvature(), banded._inverse_form, banded._inverse_form_on, []
    device = SimpleNamespace(asarray=np.asarray, full=np.full, int64=np.int64)

    def full(side, *given):
        on_host.append(side is np)
        if side is not np:
            raise MemoryError("no room")
        return form_on(side, *given)

    def on_device(*given):
        with monkeypatch.context() as patch:
            patch.setattr(banded.gaussian, "array_module", device)
            return form(*given)

    monkeypatch.setattr(banded, "_inverse_form_on", full)
    monkeypatch.setattr(banded, "_inverse_form", on_device)
    capsys.readouterr()
    for _curve in range(2):
        np.testing.assert_allclose(curvature(), expected, rtol=0.0, atol=1e-9 * np.linalg.norm(expected))
    assert on_host == [False, True, True]
    assert capsys.readouterr().err.count("the device does not hold them: no room") == 1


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


@pytest.mark.parametrize("released", [False, True])
def test_a_quantitative_model_s_curvature_is_the_dual_route_s(tmp_path: Path, released: bool) -> None:
    """On every coefficient, at a fixed point solved to rounding: the two formulas are equal only where it is exact. ``released``:
    at a density no infinite weight allows, as after a weight's release."""
    oracle, starts, statistics, prior = _two_trait_oracle(tmp_path)
    if released:
        move = np.random.default_rng(4).standard_normal(prior.coefficient_size)
        starts[0] = replace(starts[0], coefficients=starts[0].coefficients + move / np.linalg.norm(move), log_smoothing=np.zeros_like(starts[0].log_smoothing))
    dual, banded = oracle([0]), oracle([0])
    banded.solver_band = GramBand(statistics, 1 << 22)
    dual.draw_count = banded.draw_count = 2**60
    expected = _curvature(dual, starts[0], prior)
    np.testing.assert_allclose(_curvature(banded, starts[0], prior), expected, atol=1e-6 * np.linalg.norm(expected))


def test_a_factor_the_host_cannot_hold_leaves_the_curvature_to_the_dual_solver(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    oracle, starts, statistics, prior = _two_trait_oracle(tmp_path)
    band, dual, refused = GramBand(statistics, 1 << 22), oracle([0]), oracle([0])
    refused._broker = SimpleNamespace(reclaimable=lambda _pool: BandFactor.nbytes(band) - 1)
    refused.factor_band(band)
    assert refused.solver_band is None and "the dual solver answers the curvature" in capsys.readouterr().err
    refused._broker = dual._broker
    np.testing.assert_array_equal(_curvature(refused, starts[0], prior), _curvature(dual, starts[0], prior))


def test_a_trial_whose_curvature_has_no_room_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The solve keeps its blocks, more with every step, so a hard trial can outgrow the host. That ends the trial and not the fit;
    the first points, with nothing to fall back to, raise."""
    oracle, starts, statistics, prior = _two_trait_oracle(tmp_path)
    banded = oracle([0])
    banded.solver_band = GramBand(statistics, 1 << 22)

    def full(*_arguments):
        raise MemoryError("the band solve's blocks needs 90.000 GB")

    monkeypatch.setattr(banded, "_inverse_form", full)
    with pytest.raises(MemoryError):
        _curvature(banded, starts[0], prior)
    with pytest.raises(NoResponse, match="no room"):
        _curvature(banded, starts[0], prior)
    assert len(banded.refusals) == 1


def test_the_factor_s_memory_is_free_when_the_modes_are_searched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The mode search, an annotated second stage and a refit on a moved lattice run beside an oracle whose outer loop is over."""
    events, search = [], full_data_fit._mode_mixture
    monkeypatch.setattr(_FullDataMeanField, "factor_band", lambda self, band: SimpleNamespace(release=lambda: events.append("released")))
    monkeypatch.setattr(full_data_fit, "_mode_mixture", lambda *arguments, **options: events.append("search") or search(*arguments, **options))
    _mean_field_fit(tmp_path)(solver_band=object(), mode_orders=1)
    assert events == ["released", "search"]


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
