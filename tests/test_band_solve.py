"""The curvature from T'R^-1 T (``band_solve``) against dense algebra, for both kinds of trait, and against differences of the
evidence's gradient with the fixed point re-solved."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sv_pgs.band_solve import InverseForm, inverse_form, mean_field_curvature, strong_records
from sv_pgs.dosage_store import DosageStore
from sv_pgs.full_data_fit import _FullDataMeanField, moment_starts
from sv_pgs.memory_broker import TooLittleMemory
from sv_pgs.prior_curvature import CavityCurvature, curvature_correction
from sv_pgs.prior_search import FixedPoint
from sv_pgs.scale_mixture import MixtureHyperparameters, ScaleMixturePrior, initial_hyperparameters
from sv_pgs.tilted_laws import _data_objective
from tests.oracles import DenseMoves
from tests.stores import DRAWS, TRAINING
from tests.test_binary_streamed import _problem
from tests.test_full_data_fit import _two_trait_oracle


def _products(design: np.ndarray, right: np.ndarray, digits: float) -> tuple:
    """Those that ``inverse_form`` asks of a dense A. With ``digits`` both factors are whole parts of that share of their column's largest value and the
    product is in single precision, as on a card (``card_genotypes``)."""
    def cut(columns: np.ndarray) -> np.ndarray:
        unit = digits * np.max(np.abs(columns), axis=0, initial=np.finfo(np.float64).tiny)
        return np.rint(columns / unit) * unit if digits else columns

    def there(steps: np.ndarray) -> np.ndarray:
        image = design @ cut(steps)
        return image.astype(np.float32).astype(np.float64) if digits else image

    return (
        lambda weights, turn, strong, sizes: np.hstack([there(weights[:, None] * right @ turn), there(np.eye(right.shape[0])[:, strong] * sizes)]),
        lambda weights, people: there(weights[:, None] * (design.T @ cut(people))),
        lambda people: design.T @ cut(people),
    )


def _form(design: np.ndarray, right: np.ndarray, precision: np.ndarray, tolerance: float, digits: float = 0.0, answers: int = 0) -> InverseForm:
    """``inverse_form`` on a dense A."""
    return inverse_form(*_products(design, right, digits), right, precision, np.sum(np.square(design), axis=0), tolerance, rounded=digits, answers=answers)


def _dense_form(design: np.ndarray, right: np.ndarray, precision: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """T'R^-1 T, its size, with |C| in C's place, and R's negative eigenvalues: the strong records eliminated last."""
    total = np.diag(precision) + design.T @ design
    omega = np.diagonal(total) - precision
    strong = strong_records(precision, omega)
    weak, sizes = np.setdiff1d(np.arange(precision.size), strong), 1.0 / np.sqrt(np.abs(precision[strong]) + omega[strong])
    answered = np.linalg.solve(total[np.ix_(weak, weak)], np.column_stack([right[weak], total[np.ix_(weak, strong)]]))
    left = sizes[:, None] * (right[strong] - total[np.ix_(strong, weak)] @ answered[:, : right.shape[1]])
    middle = sizes[:, None] * (total[np.ix_(strong, strong)] - total[np.ix_(strong, weak)] @ answered[:, right.shape[1] :]) * sizes
    values, axes = np.linalg.eigh(0.5 * (middle + middle.T))
    plain, turned = right[weak].T @ answered[:, : right.shape[1]], axes.T @ left
    return right.T @ np.linalg.solve(total, right), plain + (turned.T / np.abs(values)) @ turned, int(np.count_nonzero(np.linalg.eigvalsh(total) < 0.0))


@pytest.mark.parametrize(("samples", "count"), [(120, 300), (300, 100), (40, 400)])
@pytest.mark.parametrize("kind", ["weak", "strong", "wider", "every record strong", "decades"])
@pytest.mark.parametrize("tolerance", [1e-3, 1e-6, 1e-9])
def test_the_solve_ends_within_its_tolerance_in_every_direction(samples: int, count: int, kind: str, tolerance: float) -> None:
    """Records in LD, among them two that are the same but for a hair. The columns' sizes lie six orders of magnitude apart, and each has to be right by its own."""
    generator = np.random.default_rng(samples + count)
    design = generator.standard_normal((samples, count))
    for column in range(1, count):
        design[:, column] = 0.95 * design[:, column - 1] + np.sqrt(1.0 - 0.95**2) * design[:, column]
    design[:, 51] = design[:, 50] + 1e-3 * design[:, 51]
    omega = np.sum(np.square(design), axis=0)
    precision = omega * np.exp(generator.uniform(np.log(3.0), np.log(300.0), count))
    if kind == "strong":
        precision[::25] = 0.01 * omega[::25]
        precision[51] = 0.01 * omega[51]
    if kind == "wider":
        precision[np.append(np.arange(0, count, 40), 51)] = -0.4 * omega[np.append(np.arange(0, count, 40), 51)]
    if kind == "every record strong":
        precision = 0.3 * omega
    if kind == "decades":
        precision = omega * np.logspace(-6, 6, count)[generator.permutation(count)]
    right = np.sqrt(omega + np.abs(precision))[:, None] * generator.standard_normal((count, 4)) * np.logspace(0, -6, 4)
    dense, size, negative = _dense_form(design, right, precision)
    found = _form(design, right, precision, tolerance)
    whitened = np.linalg.inv(np.linalg.cholesky(size))
    error = np.linalg.norm(whitened @ (found.form - dense) @ whitened.T, 2)
    resolved = 1e-14 * np.linalg.cond(np.diag(np.sqrt(1.0 / np.diagonal(size))) @ size @ np.diag(np.sqrt(1.0 / np.diagonal(size)))) * (samples + count) * 10.0
    print(kind, samples, count, tolerance, "error", error, "said", found.error, "resolved", resolved, "products", found.products, "negative", found.negative, negative)
    assert error <= max(tolerance, resolved) and found.error <= max(tolerance, resolved)
    assert error <= max(found.error, resolved) or kind == "wider"  # there the estimate is one of first order
    assert found.negative == negative and (negative > 0) == (kind == "wider") and found.rank == 4
    assert found.products <= 1 + np.ceil(min(samples, count) / 4)


@pytest.mark.parametrize("kind", ["weak", "strong", "wider", "decades"])
@pytest.mark.parametrize("tolerance", [1e-3, 1e-5, 1e-9])
def test_products_in_a_card_s_digits_leave_an_error_that_the_solve_knows(kind: str, tolerance: float) -> None:
    generator = np.random.default_rng(6)
    design = generator.standard_normal((900, 2_000))
    for column in range(1, design.shape[1]):
        design[:, column] = 0.9 * design[:, column - 1] + np.sqrt(1.0 - 0.9**2) * design[:, column]
    omega = np.sum(np.square(design), axis=0)
    precision = omega * np.exp(generator.uniform(np.log(1.5), np.log(300.0), omega.size))
    if kind in ("strong", "wider"):
        precision[::100] = (0.01 if kind == "strong" else -1.1) * omega[::100]  # below -omega, so R itself is negative there
    if kind == "decades":
        precision = omega * np.logspace(-3, 6, omega.size)[generator.permutation(omega.size)]
    right = np.sqrt(omega + np.abs(precision))[:, None] * generator.standard_normal((omega.size, 12)) * np.logspace(0, -4, 12)

    found = _form(design, right, precision, tolerance, 2.0**-21)
    dense, size, negative = _dense_form(design, right, precision)
    whitened = np.linalg.inv(np.linalg.cholesky(size))
    error = np.linalg.norm(whitened @ (found.form - dense) @ whitened.T, 2)
    print(kind, tolerance, "error", error, "said", found.error, "products", found.products, "negative", found.negative)
    assert error <= found.error <= max(tolerance, 1e-4) and found.negative == negative and (negative > 0) == (kind == "wider")


@pytest.mark.parametrize("digits", [0.0, 2.0**-21])
@pytest.mark.parametrize("kind", ["weak", "strong", "decades", "wider"])
@pytest.mark.parametrize("tolerance", [1e-2, 1e-4])
def test_the_last_columns_are_answered_record_by_record(kind: str, tolerance: float, digits: float) -> None:
    """Each within the tolerance by its own size, x'R x, although they lie five orders of magnitude apart, and the form stays what it is without them."""
    generator = np.random.default_rng(17)
    design = generator.standard_normal((300, 700))
    for column in range(1, design.shape[1]):
        design[:, column] = 0.9 * design[:, column - 1] + np.sqrt(1.0 - 0.9**2) * design[:, column]
    omega = np.sum(np.square(design), axis=0)
    precision = omega * np.exp(generator.uniform(np.log(1.5), np.log(300.0), omega.size))
    if kind in ("strong", "wider"):
        precision[::100] = (0.01 if kind == "strong" else -0.2) * omega[::100]
    if kind == "decades":
        precision = omega * np.logspace(-3, 6, omega.size)[generator.permutation(omega.size)]
    precision[33] = np.inf
    right = np.sqrt(omega + np.abs(np.where(np.isfinite(precision), precision, 0.0)))[:, None] * generator.standard_normal((omega.size, 5)) * np.array([1.0, 1e-3, 1.0, 1.0, 1e-5])
    found, live = _form(design, right, precision, tolerance, digits, answers=2), np.isfinite(precision)
    total = np.diag(precision[live]) + design[:, live].T @ design[:, live]
    exact = np.linalg.solve(total, right[live, 3:])
    values, axes = np.linalg.eigh(total)
    sizes, off = (np.linalg.norm(np.sqrt(np.abs(values))[:, None] * (axes.T @ columns), axis=0) for columns in (exact, found.answers[live] - exact))
    print(kind, tolerance, digits, "off", off / sizes, "said", found.answers_error, "products", found.products)
    allowed = max(tolerance, 3e-3 if digits else 0.0)
    assert found.answers.shape == (omega.size, 2) and not found.answers[33].any()
    assert np.max(off / sizes) <= found.answers_error <= allowed
    np.testing.assert_allclose(right[:, :3].T @ found.answers, found.form[:3, 3:], atol=2.0 * allowed * np.sqrt(np.outer(np.abs(np.diagonal(found.form))[:3], np.abs(np.diagonal(found.form))[3:])).max())
    alone = _form(design, right, precision, tolerance, digits)
    assert alone.answers.shape == (omega.size, 0) and alone.products < found.products


def test_columns_that_say_the_same_are_answered_all_the_same() -> None:
    generator = np.random.default_rng(4)
    design, right, precision = generator.standard_normal((60, 90)), generator.standard_normal((90, 4)), np.full(90, 200.0)
    right[:, 2], right[:, 3] = right[:, 0] + right[:, 1], 0.0
    expected = np.linalg.solve(np.diag(precision) + design.T @ design, right)
    np.testing.assert_allclose(_form(design, right, precision, 1e-10, answers=4).answers, expected, atol=1e-7 * np.abs(expected).max())
    assert not _form(design, 0.0 * right, precision, 1e-10, answers=2).answers.any()


def test_a_record_that_cannot_respond_has_no_part_in_the_form() -> None:
    generator = np.random.default_rng(3)
    design, right, precision = generator.standard_normal((60, 90)), generator.standard_normal((90, 3)), np.full(90, 200.0)
    precision[7], others = np.inf, np.delete(np.arange(90), 7)
    expected = _dense_form(design[:, others], right[others], precision[others])[0]
    np.testing.assert_allclose(_form(design, right, precision, 1e-10).form, expected, rtol=1e-8)


def test_columns_that_say_the_same_have_the_dense_form() -> None:
    """The third column is the sum of the others, and the fourth is empty."""
    generator = np.random.default_rng(4)
    design, right, precision = generator.standard_normal((60, 90)), generator.standard_normal((90, 4)), np.full(90, 200.0)
    precision[5], right[:, 2], right[:, 3] = 1.0, right[:, 0] + right[:, 1], 0.0
    found = _form(design, right, precision, 1e-10)
    expected = right.T @ np.linalg.solve(np.diag(precision) + design.T @ design, right)
    assert found.rank == 2
    np.testing.assert_allclose(found.form, expected, atol=1e-8 * np.linalg.norm(expected))


def test_a_singular_precision_has_no_form() -> None:
    generator = np.random.default_rng(5)
    design, right, precision = generator.standard_normal((60, 90)), generator.standard_normal((90, 3)), np.full(90, 200.0)
    design[:, 11], precision[10:12] = design[:, 10], 0.0  # two copies of a record without a prior
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        _form(design, right, precision, 1e-6)
    design[:, 10:12] = 0.0
    with pytest.raises(np.linalg.LinAlgError, match="neither a prior nor data"):
        _form(design, right, precision, 1e-6)


@pytest.mark.parametrize(("digits", "kind"), [(0.0, "copies"), (2.0**-21, "copies"), (2.0**-21, "undone")])
def test_a_solve_without_an_answer_ends_long_before_the_people_do(digits: float, kind: str) -> None:
    """It keeps a block for each of its products, so one that went on would fill the memory. Two copies of a record have no prior, or one's negative precision
    undoes what the data say of it."""
    generator, products = np.random.default_rng(7), []
    design, right, precision = generator.standard_normal((2_000, 500)), generator.standard_normal((500, 3)), np.full(500, 4_000.0)
    if kind == "copies":
        design[:, 11], precision[10:12] = design[:, 10], 0.0
    else:
        others = np.delete(design, 10, axis=1)
        precision[10] = -design[:, 10] @ np.linalg.solve(np.eye(2_000) + others @ others.T / 4_000.0, design[:, 10])
    onto, product, transposed = _products(design, right, digits)
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        inverse_form(onto, lambda *asked: products.append(1) or product(*asked), transposed, right, precision, np.sum(np.square(design), axis=0), 1e-6, rounded=digits)
    assert len(products) < 30


@pytest.mark.parametrize("wrong", [np.nan, np.inf])
def test_columns_that_are_not_finite_have_no_form(wrong: float) -> None:
    generator = np.random.default_rng(9)
    design, right = generator.standard_normal((60, 90)), generator.standard_normal((90, 3))
    right[4, 1] = wrong
    with pytest.raises(np.linalg.LinAlgError, match="not finite"):
        _form(design, right, np.full(90, 200.0), 1e-6)


def _curvature(prior: ScaleMixturePrior, place: MixtureHyperparameters, point: FixedPoint, curvature: CavityCurvature) -> np.ndarray:
    """B at the fixed point ``point`` of ``place``. The oracle asked again answers from a state solved further, so what is compared
    is taken at one point."""
    correction = curvature_correction(prior, place.coefficients, point.cavity, curvature, 1 << 22, 1e-9 * place.coefficients.shape[0])
    mapping = prior.coefficient_map
    return correction.on(mapping) - mapping.T @ _data_objective(prior, place.coefficients, point.cavity, 1 << 22).hessian @ mapping


def _dense_curvature(oracle: _FullDataMeanField, place: MixtureHyperparameters, columns: np.ndarray) -> CavityCurvature:
    """The curvature at the oracle's state of ``place`` from R's own inverse; ``columns``: the members' in the model's metric."""
    omega, tau, live = oracle._sites(0)
    precision = np.diag(tau[live]) + columns[:, live].T @ columns[:, live] / float(oracle.noise[0])
    moments = tuple(getattr(oracle, name)[:, 0].copy() for name in ("mean", "variance", "shift"))
    noise = None if oracle.sites[0] is not None else (float(oracle.residual_dimension[0]), *oracle._higher_moments(place.coefficients, omega, moments[2]))
    return lambda moves, count, _error: mean_field_curvature(
        moves, count, omega, moments, noise, lambda right: (right[live].T @ np.linalg.solve(precision, right[live]), 0.0)
    )


def _members_columns(tmp_path: Path, oracle: _FullDataMeanField, statistics) -> np.ndarray:
    """Each member's standardized column on the training rows, off the covariates."""
    store = DosageStore.open(tmp_path / "store")
    codes = store.read_codes(0, store.n_variants).astype(np.float64)[statistics.active_rows][:, :TRAINING].T - 127.0
    columns, covariates = (codes - statistics.means) / statistics.scales, np.asarray(oracle.gaussian.covariates)[:TRAINING]
    return columns - covariates @ np.linalg.lstsq(covariates, columns, rcond=None)[0]


@pytest.mark.parametrize("residual_dimension", [None, 300.0])
def test_the_form_holds_the_independent_directions_alone(residual_dimension: float | None) -> None:
    """Twelve coefficients that move forty variants in three ways: the solve gets three columns, and the noise's where it responds, and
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

    def form(columns):
        widths.append(columns.shape[1])
        return columns.T @ inverse @ columns, 1e-9

    response = None if residual_dimension is None else (residual_dimension, third, fourth)
    part, error = mean_field_curvature(DenseMoves(means, variances), 12, omega, (mean, variance, shift), response, form)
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
    expected = _curvature(prior, starts[0], point, _dense_curvature(oracle, starts[0], _members_columns(tmp_path, oracle, statistics)))
    np.testing.assert_allclose(found, expected, atol=1e-6 * np.linalg.norm(expected))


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
    start = initial_hyperparameters(prior, moment_starts(statistics, prior.log_variance_offset)[0].mean_variance)
    (point,) = oracle([start])
    found = _curvature(prior, start, point, point.curvature)
    root = np.sqrt(oracle.sites[0].weights)[:, None]
    assert oracle.sites[0] is not sites
    columns = root * standardized
    columns -= root * covariates @ np.linalg.lstsq(root * covariates, columns, rcond=None)[0]
    expected = _curvature(prior, start, point, _dense_curvature(oracle, start, columns))
    np.testing.assert_allclose(found, expected, atol=1e-6 * np.linalg.norm(expected))
