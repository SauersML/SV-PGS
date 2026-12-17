"""The curvature from T'R^-1 T (``band_solve``) against dense algebra, for both kinds of trait, and against differences of the
evidence's gradient with the fixed point re-solved."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sv_pgs.band_solve import ThinPreparation, inverse_form, inverse_form_in_portions, mean_field_curvature
from sv_pgs.dosage_store import DosageStore
from sv_pgs.full_data_fit import _FullDataMeanField, fitted_directions, moment_starts
from sv_pgs.memory_broker import TooLittleMemory
from sv_pgs.scale_mixture_ep import (
    CavityCurvature, FixedPoint, MixtureHyperparameters, ScaleMixturePrior, _data_objective, curvature_correction, initial_hyperparameters,
)
from tests.stores import DRAWS, TRAINING
from tests.test_binary_streamed import _problem
from tests.test_full_data_fit import _two_trait_oracle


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
    form, reached, _rank, products, _negative = inverse_form(lambda values: total @ values, lambda values: np.linalg.solve(stored.T, np.linalg.solve(stored, values)), right, tolerance)
    # T'|R|^-1 T, |R| in the preconditioner's metric; T'R^-1 T itself where R is positive definite.
    size = np.linalg.solve(lower, right).T @ (basis / np.abs(spectrum)) @ basis.T @ np.linalg.solve(lower, right)
    whitened = np.linalg.inv(np.linalg.cholesky(size))
    resolved = np.finfo(np.float64).eps * count * np.max(np.abs(spectrum)) / np.min(np.abs(spectrum))
    error = np.max(np.abs(np.linalg.eigvalsh(whitened @ (form - dense) @ whitened.T)))
    assert error <= max(tolerance, resolved) and error <= max(reached, resolved) and reached <= max(tolerance, resolved)
    assert products < count


def _weighed_design(generator: np.random.Generator, samples: int, width: int, blocks: int) -> tuple[np.ndarray, np.ndarray, list[slice]]:
    """Columns in LD that runs past the blocks, the people's weights of a trait, and the blocks."""
    count = width * blocks
    design = generator.standard_normal((samples, count))
    for column in range(1, count):
        design[:, column] = 0.95 * design[:, column - 1] + np.sqrt(1.0 - 0.95**2) * design[:, column]
    return design, generator.gamma(2.0, 0.5, samples), [slice(block * width, (block + 1) * width) for block in range(blocks)]


@pytest.mark.parametrize("wider", [0, 6], ids=["definite", "indefinite"])
@pytest.mark.parametrize("over", ["block", "all"])
@pytest.mark.parametrize("directions", [0, 1, 12, 40])
def test_the_thin_preparation_is_its_own_matrix_s_inverse_and_the_form_the_dense_one(directions: int, over: str, wider: int) -> None:
    """The directions are of the people without weights, R of a trait whose weights differ, and some records' posteriors are wider than their
    likelihoods. M is built here from its definition."""
    generator = np.random.default_rng(6)
    design, weights, spans = _weighed_design(generator, 300, 40, 8)
    count, noise = design.shape[1], 0.7
    people = [np.linalg.qr(design[:, span] @ generator.standard_normal((40, directions)))[0] for span in spans]
    loadings = [(design[:, span].T @ basis).astype(np.float32) for span, basis in zip(spans, people)]
    groups = [[block] for block in range(8)] if over == "block" else [list(range(8))]
    middles = []
    for members in groups:
        beside = np.hstack([people[block] for block in members])
        middles.append((members, beside.T @ beside * weights.mean() / noise))
    gram = design.T @ (weights[:, None] * design) / noise
    omega, precision = np.diagonal(gram).copy(), 100.0 * np.exp(generator.normal(size=count))
    pairs = (np.arange(wider) * 53)[:, None] + np.arange(2)
    precision[pairs] = -0.5 * omega[pairs]
    preparation = ThinPreparation([(part,) for part in loadings], middles, precision, omega)
    held = np.zeros((count, count))
    for members, middle in middles:
        rows = np.concatenate([np.arange(spans[block].start, spans[block].stop) for block in members])
        joined = np.zeros((rows.size, middle.shape[0]))
        for index, block in enumerate(members):
            joined[index * 40 : (index + 1) * 40, index * directions : (index + 1) * directions] = loadings[block]
        held[np.ix_(rows, rows)] = joined @ middle @ joined.T
    share = np.sqrt(np.minimum(1.0, omega / np.maximum(np.diagonal(held), 1e-300)))
    held *= share[:, None] * share[None, :]
    diagonal = np.abs(precision) + omega
    matrix = held + np.diag(np.maximum(diagonal - np.diagonal(held), np.finfo(np.float32).eps * diagonal))
    np.testing.assert_allclose(np.diagonal(matrix), diagonal, rtol=1e-6)
    inverse = preparation.solve(np.eye(count))
    size = np.sqrt(np.diagonal(np.linalg.inv(matrix)))
    np.testing.assert_allclose(inverse / size[:, None] / size, np.linalg.inv(matrix) / size[:, None] / size, atol=1e-9)
    np.testing.assert_allclose(inverse, inverse.T, atol=1e-13 * np.max(np.abs(inverse)))
    total = np.diag(precision) + gram
    assert (np.linalg.eigvalsh(total)[0] < 0.0) == (wider > 0)
    right = np.sqrt(diagonal)[:, None] * generator.standard_normal((count, 5))
    dense = right.T @ np.linalg.solve(total, right)
    form, _error, _rank, products, negative = inverse_form(lambda values: total @ values, preparation.solve, right, 1e-8)
    assert (negative > 0) == (wider > 0) and negative <= np.count_nonzero(np.linalg.eigvalsh(total) < 0.0)
    assert np.linalg.norm(form - dense) <= 1e-7 * np.linalg.norm(dense)
    if directions == 40 and over == "all" and not wider:  # as many as a block has records, and weights that vary by .7 of their mean
        bare = inverse_form(lambda values: total @ values, lambda values: values / diagonal[:, None], right, 1e-8).products
        assert products < bare, (products, bare)


def test_a_singular_precision_has_no_form() -> None:
    with pytest.raises(np.linalg.LinAlgError):
        inverse_form(lambda values: np.diag([1.0, 0.0, 2.0]) @ values, lambda values: values, np.eye(3)[:, :2], 1e-6)


def _curvature(prior: ScaleMixturePrior, place: MixtureHyperparameters, point: FixedPoint, curvature: CavityCurvature) -> np.ndarray:
    """B at the fixed point ``point`` of ``place``. The oracle asked again answers from a state solved further, so what is compared
    is taken at one point."""
    correction = curvature_correction(prior, place.coefficients, point.cavity, curvature, 1 << 22, 1e-9 * place.coefficients.shape[0])
    mapping = prior.coefficient_map
    return correction.on(mapping) - mapping.T @ _data_objective(prior, place.coefficients, point.cavity, 1 << 22).hessian @ mapping


def _dense_curvature(oracle: _FullDataMeanField, columns: np.ndarray) -> CavityCurvature:
    """The curvature at the oracle's state from R's own inverse; ``columns``: the members' in the model's metric."""
    omega, tau, live = oracle._sites(0)
    precision = np.diag(tau[live]) + columns[:, live].T @ columns[:, live] / float(oracle.noise[0])
    moments = tuple(getattr(oracle, name)[:, 0].copy() for name in ("mean", "variance", "shift", "third", "fourth"))
    residual_dimension = None if oracle.sites[0] is not None else float(oracle.residual_dimension[0])
    return lambda moves, count, _error: mean_field_curvature(
        moves, count, omega, moments, residual_dimension, lambda right: (right[live].T @ np.linalg.solve(precision, right[live]), 0.0)
    )


def _members_columns(tmp_path: Path, oracle: _FullDataMeanField, statistics) -> np.ndarray:
    """Each member's standardized column on the training rows, off the covariates."""
    store = DosageStore.open(tmp_path / "store")
    codes = store.read_codes(0, store.n_variants).astype(np.float64)[statistics.active_rows][:, :TRAINING].T - 127.0
    columns, covariates = (codes - statistics.means) / statistics.scales, np.asarray(oracle.gaussian.covariates)[:TRAINING]
    return columns - covariates @ np.linalg.lstsq(covariates, columns, rcond=None)[0]


@pytest.mark.parametrize("residual_dimension", [None, 300.0])
def test_the_form_holds_the_independent_directions_alone(residual_dimension: float | None) -> None:
    """Twelve coefficients that move forty variants in three ways, given in tiles: the solve gets three columns, and the noise's where it responds, and
    the part is the one of all twelve columns."""
    generator = np.random.default_rng(8)
    variants, mixed = 40, generator.standard_normal((3, 12))
    means, variances = generator.standard_normal((variants, 3)) @ mixed, generator.standard_normal((variants, 12))
    mean, shift, third = generator.standard_normal((3, variants))
    variance, omega = generator.uniform(0.5, 1.0, variants), generator.uniform(0.1, 0.9, variants)
    third, fourth = 0.1 * third, 3.0 * variance**2
    design = generator.standard_normal((60, variants)) / 10.0
    inverse = np.linalg.inv(np.diag(1.0 / variance - omega) + design.T @ design)
    widths = []

    def moves(combinations):
        for start in range(0, variants, 7):
            rows = slice(start, min(start + 7, variants))
            yield rows, means[rows] @ combinations, variances[rows] @ combinations

    def form(columns):
        widths.append(columns.shape[1])
        return columns.T @ inverse @ columns, 1e-9

    part, error = mean_field_curvature(moves, 12, omega, (mean, variance, shift, third, fourth), residual_dimension, form)
    scaled = means / variance[:, None]
    expected = means.T @ scaled - scaled.T @ inverse @ scaled
    if residual_dimension is not None:
        noise = shift - omega * mean - 0.5 * omega * third / variance
        slope = 0.5 * (omega @ variances - (omega * third / variance) @ means) - noise @ inverse @ scaled
        rest = np.sum(omega**2 * (fourth - variance**2 - third**2 / variance))
        expected -= 2.0 * np.outer(slope, slope) / (residual_dimension - 2.0 * noise @ inverse @ noise - 0.5 * rest)
    assert widths == [3 + (residual_dimension is not None)] and error == 1e-9
    np.testing.assert_allclose(part, expected, rtol=0.0, atol=1e-10 * np.max(np.abs(expected)))


def test_a_view_that_releases_directions_reads_the_same_curvature(tmp_path: Path) -> None:
    """The form is asked on the free coefficients first and once more, on all of them, when an edge is released."""
    oracle, starts, _statistics, prior = _two_trait_oracle(tmp_path)
    (point,) = oracle([0])([starts[0]])
    correction = curvature_correction(prior, starts[0].coefficients, point.cavity, point.curvature, 1 << 22, 1e-7 * starts[0].coefficients.shape[0])
    form, asked = correction._form, []
    correction._form = lambda directions, error: asked.append((directions.shape[1], error)) or form(directions, error)
    few, more, whole = (correction.on(prior.coefficient_map[:, :count]) for count in (2, 4, None))
    np.testing.assert_allclose(few, whole[:2, :2], atol=1e-6 * np.linalg.norm(whole))
    np.testing.assert_allclose(more, whole[:4, :4], atol=1e-6 * np.linalg.norm(whole))
    every, request, reached = prior.coefficient_map.shape[1], correction._relative_tolerance, correction.resolution
    assert asked == [(2, request), (every, request)]
    # Asked for less error than it reached it is solved once more, on what it had; asked for no less, not at all.
    assert 0.0 < reached <= request and correction.tightened(reached) is correction
    finer = correction.tightened(0.1 * reached)
    assert asked[2:] == [(every, 0.1 * reached)] and finer.resolution <= 0.1 * reached
    np.testing.assert_allclose(finer.on(prior.coefficient_map), whole, atol=1e-6 * np.linalg.norm(whole))


def test_the_curvature_is_the_derivative_of_the_evidence_s_gradient(tmp_path: Path) -> None:
    """At a fixed point the evidence's gradient is the fixed-cavity one, so B is minus its derivative with the fixed point, its
    noise included, solved again at each moved prior (two steps, Richardson's extrapolation), with the solves run to the ELBO's
    rounding."""
    oracle_of, starts, _statistics, prior = _two_trait_oracle(tmp_path)
    start, oracle = starts[0], oracle_of([0])
    oracle.draw_count = 2**60
    directions = np.linalg.qr(np.random.default_rng(3).standard_normal((prior.coefficient_size, 3)))[0]
    (held,) = oracle([start])
    curvature = directions.T @ _curvature(prior, start, held, held.curvature) @ directions

    def gradient(coefficients: np.ndarray) -> np.ndarray:
        held.restore()
        (point,) = oracle([MixtureHyperparameters(coefficients=coefficients, log_smoothing=start.log_smoothing)])
        assert point is not None, oracle.refusals
        return directions.T @ (prior.coefficient_map.T @ _data_objective(prior, coefficients, point.cavity, 1 << 22).gradient)

    def difference(step: float) -> np.ndarray:
        return np.column_stack([
            (gradient(start.coefficients - step * direction) - gradient(start.coefficients + step * direction)) / (2.0 * step) for direction in directions.T
        ])

    coarse, fine = difference(2e-2), difference(1e-2)
    numeric = fine + (fine - coarse) / 3.0
    size = np.linalg.norm(numeric)
    error = float(np.linalg.norm(curvature - numeric) / size)
    print("B against differences:", error, "| steps differ by", float(np.linalg.norm(fine - coarse) / size), "| asymmetry", float(np.linalg.norm(numeric - numeric.T) / size))
    assert error <= 2e-3


@pytest.mark.parametrize("released", [False, True])
def test_a_quantitative_model_s_curvature_is_the_dense_one(tmp_path: Path, released: bool) -> None:
    """On every coefficient. ``released``: at a density no infinite weight allows, as after a weight's release."""
    oracle_of, starts, statistics, prior = _two_trait_oracle(tmp_path)
    if released:
        move = np.random.default_rng(4).standard_normal(prior.coefficient_size)
        starts[0] = replace(starts[0], coefficients=starts[0].coefficients + move / np.linalg.norm(move), log_smoothing=np.zeros_like(starts[0].log_smoothing))
    oracle = oracle_of([0])
    (point,) = oracle([starts[0]])
    found = _curvature(prior, starts[0], point, point.curvature)
    expected = _curvature(prior, starts[0], point, _dense_curvature(oracle, _members_columns(tmp_path, oracle, statistics)))
    np.testing.assert_allclose(found, expected, atol=1e-6 * np.linalg.norm(expected))


@pytest.mark.parametrize("negative", [0, 3])
@pytest.mark.parametrize("width", [1, 4, 9, 40])
def test_the_form_in_portions_is_the_dense_one(width: int, negative: int) -> None:
    """Columns over six orders of magnitude, two of them the same: within the error it returns, in every direction, and within what was asked."""
    generator = np.random.default_rng(width)
    axes = np.linalg.qr(generator.standard_normal((300, 300)))[0]
    values = np.geomspace(1.0, 1e3, 300)
    values[:negative] *= -1.0
    total = (axes * values) @ axes.T
    diagonal = np.abs(np.diag(total)) + 1.0
    right = generator.standard_normal((300, 24)) * np.geomspace(1.0, 1e-3, 24)
    right = np.column_stack([right, right[:, 3]])
    found = inverse_form_in_portions(lambda given: total @ given, lambda given: given / diagonal[:, None], right, 1e-6, width)
    exact, size = right.T @ np.linalg.solve(total, right), right.T @ (axes / np.abs(values)) @ axes.T @ right
    lengths, vectors = np.linalg.eigh(size)
    whitened = vectors[:, lengths > 1e-13 * lengths[-1]] / np.sqrt(lengths[lengths > 1e-13 * lengths[-1]])
    assert np.linalg.norm(whitened.T @ (found.form - exact) @ whitened, 2) <= 2e-6
    assert found.error <= 1e-5


def test_a_curvature_without_room_ends_the_fit_and_refuses_no_trial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The solve keeps its blocks, more with every step, so a hard trial can outgrow the host. A trial refused for that would let the free memory choose
    between two results."""
    oracle, starts, _statistics, prior = _two_trait_oracle(tmp_path)
    thin = oracle([0])

    def full(*_arguments):
        raise MemoryError("the band solve's blocks needs 90.000 GB")

    monkeypatch.setattr(thin, "_inverse_form", full)
    for _trial in range(2):
        (point,) = thin([starts[0]])
        with pytest.raises(TooLittleMemory, match="90.000 GB.*What would fit"):
            _curvature(prior, starts[0], point, point.curvature)
    assert not thin.refusals


def test_a_binary_model_s_curvature_is_the_dense_one(tmp_path: Path) -> None:
    """In the metric its sites moved to."""
    _store, _covariate, _labels, sites, statistics, prior, gaussian, standardized, covariates = _problem(tmp_path, 5)
    oracle = _FullDataMeanField(gaussian, statistics, prior, DRAWS, 1 << 22, 13, np.ones(1), sites=[sites])
    oracle.directions = fitted_directions(gaussian.source, gaussian.covariates, statistics, 1)
    start = initial_hyperparameters(prior, moment_starts(statistics, prior)[0].mean_variance)
    (point,) = oracle([start])
    found = _curvature(prior, start, point, point.curvature)
    root = np.sqrt(oracle.sites[0].weights)[:, None]
    assert oracle.sites[0] is not sites
    columns = root * standardized
    columns -= root * covariates @ np.linalg.lstsq(root * covariates, columns, rcond=None)[0]
    expected = _curvature(prior, start, point, _dense_curvature(oracle, columns))
    np.testing.assert_allclose(found, expected, atol=1e-6 * np.linalg.norm(expected))
