"""Code only the tests call: the direct formulas the package's fast routes are checked against, and harnesses that
run one package stage at fixed parameters.

Test infrastructure, kept out of the package: a route that agrees with one of these has its algebra right.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from all_of_us.phenotype_measurement import LevelPosterior, OccasionModelFit, Occasions, _averaged, _Model, _State
from sv_pgs.code_products import DIGIT_BITS
from sv_pgs.draw_laws import ProductMixtureDraws, SampledDraws
from sv_pgs.dual_solve import DualModels, DualTile, DualTileSource, PassCount, _checked_bounds
from sv_pgs.line_integrals import _line_log_integrals, _lines
from sv_pgs.prior_curvature import CavityCoupling, CavityCurvature, CavityMoves, CurvatureCorrection, curvature_correction
from sv_pgs.prior_search import FixedPoint
from sv_pgs.scale_mixture import AnnotationGroup, MixtureHyperparameters, ScaleMixturePrior, _log_sum_exp, class_log_density, log_scale, scale_mixture_prior
from sv_pgs.tilted_laws import Cavity, TiltedMoments, _data_objective, _row_chunks, tilted_moments
from sv_pgs.store_converter import IMPUTATION_ERROR_RATE


def without_background(dosage_milli: NDArray, kept_paths: Sequence[int], carrying_paths: Sequence[int]) -> NDArray:
    """Imputed dosages in thousandths [records, samples] with each record's background set to 0: a haplotype that the imputation leaves
    at its error rate eps on each of ``kept_paths`` paths carries q = m w / (1 + K w), w = eps / (1 - eps), of a record on m of them,
    and a sample q or 2 q, rounded half up to a thousandth."""
    odds, corrected = IMPUTATION_ERROR_RATE / (1.0 - IMPUTATION_ERROR_RATE), np.array(dosage_milli)
    for row, kept, carrying in zip(corrected, kept_paths, carrying_paths, strict=True):
        background = float(carrying * odds / (1.0 + kept * odds))
        row[np.isin(row, [int(1000.0 * background + 0.5), int(2000.0 * background + 0.5)])] = 0
    return corrected


def reassociation_bound(block_images: Sequence[Any], array_module: Any) -> Any:
    """Elementwise bound on how far two summation orders of ``block_images`` can differ in fp64.

    Each order is within ``gamma_(B-1) M`` of the exact sum, ``M = sum_b |image_b|``. The bound is
    evaluated in fp64 as ``2 gamma_(B+1) M~``: the computed M~ is at least ``(1 - gamma_(B-1)) M``
    and the bound's own arithmetic rounds by a relative ``4u`` or less, while
    ``gamma_(B+1) / gamma_(B-1) >= 1 + 2 / (B - 1)`` covers both for any ``B`` below ``u^-1/2``.
    """
    count = len(block_images)
    if count <= 1:
        return array_module.zeros_like(block_images[0]) if count else 0.0
    unit = np.finfo(np.float64).eps / 2.0
    if count * count * unit >= 1.0:
        raise ValueError(f"{count} blocks are too many for the fp64 reassociation bound")
    gamma = (count + 1) * unit / (1.0 - (count + 1) * unit)
    magnitude = array_module.zeros_like(block_images[0])
    for image in block_images:
        magnitude += array_module.abs(image)
    return 2.0 * gamma * magnitude


def fit_at_exponent(occasions: Occasions, exponent: float) -> OccasionModelFit:
    """The per-occasion model's fit at one Box-Cox exponent (``fit_occasion_model`` without the exponent search)."""
    model = _Model(occasions, exponent)
    return _averaged(model, *model.fit(model.start()))


def level_posterior_at(
    occasions: Occasions, exponent: float, fixed_effects: NDArray[np.float64], level_variance: float, prior: ScaleMixturePrior,
    hyperparameters: MixtureHyperparameters,
) -> LevelPosterior:
    """Every person's exact level posterior at given model parameters, learning nothing: the levels of people
    outside the fit, and the exactness checks. ``prior`` supplies the lattice of ``hyperparameters``."""
    state = _State(np.asarray(fixed_effects, dtype=np.float64), 0.0, prior, hyperparameters)
    state = replace(state, log_ratio=float(np.log(level_variance / state.level_variance)))
    return _Model(occasions, exponent).expectation(state, False, None)


INDEPENDENT_EFFECTS = CurvatureCorrection()
"""No correction: independent effects (normal means), whose cavities do not move with the prior, so C = 0."""


def quadrature_majorant_ratio(
    prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters, cavity: Cavity, working_bytes: int
) -> float:
    """sum_j M_j / Z_j with M_j = max(Z_j, sum_k pi_k |L_j(t_k + i pi/2)|), for ``spacing_bound``.

    At t + i pi/2 the variance is i v, so log|L| = -log(1 + q^2)/4 + h^2 v q / (2 (1 + q^2)), at every node with its
    own v (``_kernel_terms``).
    """
    log_density = class_log_density(prior, hyperparameters.coefficients)
    scales = log_scale(prior, hyperparameters.coefficients)
    total = 0.0
    for class_position, class_rows in enumerate(prior.class_rows):
        for rows in _row_chunks(class_rows, prior.grid_size, working_bytes):
            with np.errstate(over="ignore"):
                variance = np.exp(scales[rows][:, None] + prior.log_variance_grid[None, :])
            ratio = variance * cavity.precision[rows][:, None]
            shift_square = np.square(cavity.shift[rows])[:, None]
            log_real = log_density[class_position] - 0.5 * np.log1p(ratio) + 0.5 * shift_square * variance / (1.0 + ratio)
            log_strip = log_density[class_position] - 0.25 * np.log1p(ratio * ratio) + 0.5 * shift_square * variance * ratio / (1.0 + ratio * ratio)
            total += float(np.sum(np.exp(np.maximum(_log_sum_exp(log_strip, axis=1) - _log_sum_exp(log_real, axis=1), 0.0))))
    return total


def draws_of(law: ProductMixtureDraws) -> SampledDraws:
    """The draws of ``law``, which has one prior, as a model holds them, with the law's own moments."""
    members = law.shape[0]
    def about(center: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return law.marginals(0, members, center)

    mean = 0.5 * (about(np.zeros(members))[0] - about(np.ones(members))[0] + 1.0)
    variance, positive = about(mean)
    prior = np.exp(law.log_scale) * (np.exp(law.log_density) @ np.exp(law.log_variance_grid))[law.class_index]
    return SampledDraws(effects=law.tile(0, members).astype(np.float32), mean=mean, variance=variance, positive=positive, prior_variance=prior, key=law.key)


def normal_law(mean: NDArray[np.float64], deviation: NDArray[np.float64], draw_count: int) -> SampledDraws:
    """A model's draws where each member's effect is normal with this ``mean`` and standard ``deviation``: of a law of one
    component, whose lattice is the one node at which the prior alone has that variance."""
    members = mean.shape[0]
    return draws_of(ProductMixtureDraws(
        class_index=np.zeros(members, dtype=np.int64), log_scale=2.0 * np.log(deviation), log_density=np.zeros((1, 1)), log_variance_grid=np.zeros(1),
        shift=(mean / np.square(deviation))[None, :], omega=np.zeros((1, members)), weights=np.ones((1, 1)), place=np.zeros(members, dtype=np.int64), key=(1, 2), draw_count=draw_count,
    ))


class DenseMoves:
    """``CavityMoves`` whose Y and W are given."""

    def __init__(self, means: NDArray[np.float64], variances: NDArray[np.float64]) -> None:
        self.means, self.variances = means, variances

    def sums(self, weight: NDArray[np.float64], by_mean: NDArray[np.float64], by_variance: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return self.means.T @ (weight[:, None] * self.means), by_mean @ self.means + by_variance @ self.variances

    def columns(self, combinations: NDArray[np.float64], weight: NDArray[np.float64], beside: int) -> NDArray[np.float64]:
        return np.pad(weight[:, None] * (self.means @ combinations), ((0, 0), (0, beside)))


def independent_curvature(_moves: CavityMoves, count: int, _relative_tolerance: float) -> tuple[NDArray[np.float64], float]:
    """Independent effects (orthogonal design, normal means): the cavities do not move with the prior, so B is the fixed-cavity
    curvature."""
    return np.zeros((count, count)), 0.0


def normal_means_point(prior: ScaleMixturePrior, cavity: Cavity, hyperparameters: MixtureHyperparameters, working_bytes: int) -> FixedPoint:
    """The exact fixed point of independent effects: each one's cavity is its own likelihood whatever the prior, so q is the
    tilted law itself."""
    moments = tilted_moments(prior, hyperparameters, cavity, working_bytes)
    return FixedPoint(
        cavity=cavity, curvature=independent_curvature, mean=moments.mean,
        precision_norm=lambda direction: float(np.sum(np.square(direction) / moments.variance)),
        effective_effects=float(np.sum(cavity.precision * moments.variance)),
    )


def annotated_problem(seed: int, effect: float = 1.0) -> tuple[ScaleMixturePrior, Cavity]:
    """One class, ten nodes and one annotation column whose effect on the log variances is ``effect``."""
    generator = np.random.default_rng(seed)
    variant_count = 80
    nodes = np.linspace(np.log(1e-5), np.log(1.0), 10)
    position = generator.uniform(-1.0, 1.0, variant_count)
    offset = np.log(generator.uniform(0.2, 1.0, variant_count))
    prior = scale_mixture_prior(
        class_index=np.zeros(variant_count, np.int64), log_variance_offset=offset, annotation_design=position[:, None],
        annotation_groups=(AnnotationGroup(columns=np.array([0]), penalty=np.eye(1)),), nodes=nodes, floor=nodes[0] - 1.0, top=nodes[-1],
    )
    precision = generator.uniform(50.0, 400.0, variant_count)
    effects = np.where(generator.random(variant_count) < 0.4, generator.normal(0.0, 0.25, variant_count), 0.0) * np.exp(0.5 * effect * position)
    shift = precision * (effects + generator.standard_normal(variant_count) / np.sqrt(precision))
    return prior, Cavity(precision=precision, shift=shift)


def dense_mean_field(
    prior: ScaleMixturePrior, coefficients: NDArray[np.float64], likelihood_precision: NDArray[np.float64], linear_term: NDArray[np.float64],
    mean: NDArray[np.float64], working_bytes: int,
) -> tuple[Cavity, TiltedMoments]:
    """(cavity, moments) of the product q that maximizes the evidence bound of exp(-b' Lambda b / 2 + l' b), to machine precision: each effect's
    cavity has Lambda's diagonal and the shift l - O E b, O = Lambda off its diagonal. Coordinate ascent finds the maximum's
    neighbourhood from ``mean``, Newton's method on the means its place."""
    hyperparameters = MixtureHyperparameters(coefficients, np.zeros(len(prior.smoothing_blocks)))
    precision = np.diag(likelihood_precision)
    apart = likelihood_precision - np.diag(precision)
    variances = np.exp(log_scale(prior, coefficients)[:, None] + prior.log_variance_grid)
    shrunk = variances / (1.0 + precision[:, None] * variances)
    plain = class_log_density(prior, coefficients)[prior.class_index] - 0.5 * np.log1p(precision[:, None] * variances)
    mean = np.array(mean, copy=True)
    for _sweep in range(20000):
        before = mean.copy()
        for variant in range(mean.shape[0]):
            shift = linear_term[variant] - apart[variant] @ mean
            log_weight = plain[variant] + 0.5 * shift**2 * shrunk[variant]
            weight = np.exp(log_weight - np.max(log_weight))
            mean[variant] = shift * (weight @ shrunk[variant]) / np.sum(weight)
        if np.max(np.abs(mean - before)) < 1e-6 * np.max(np.abs(mean)):
            break
    for _step in range(20):
        cavity = Cavity(precision=precision, shift=linear_term - apart @ mean)
        moments = tilted_moments(prior, hyperparameters, cavity, working_bytes)
        move = np.linalg.solve(np.eye(mean.shape[0]) + moments.variance[:, None] * apart, moments.mean - mean)
        if np.max(np.abs(move)) < 1e-14 * np.max(np.abs(mean)):
            return cavity, moments
        mean = mean + move
    raise AssertionError("the dense mean field did not converge")


def dense_mean_field_curvature(likelihood_precision: NDArray[np.float64], moments: TiltedMoments) -> CavityCurvature:
    """What the cavities' response adds: a direction that changes the means by m at fixed cavities changes them by
    (I + diag(v) O)^-1 m in all, and so the shifts by -O of that, of which the gradient takes m'."""
    apart = likelihood_precision - np.diag(np.diag(likelihood_precision))
    whole = np.eye(apart.shape[0]) + moments.variance[:, None] * apart

    def curvature(moves: CavityMoves, count: int, _tolerance: float) -> tuple[NDArray[np.float64], float]:
        mean = moves.columns(np.eye(count), np.ones(apart.shape[0]), 0)
        return mean.T @ apart @ np.linalg.solve(whole, mean), 0.0

    return curvature


def dense_mean_field_coupling(likelihood_precision: NDArray[np.float64], moments: TiltedMoments) -> CavityCoupling:
    """How the moves of the means from ``moments`` act together: D'OD over D'diag(Lambda) D, O = Lambda off its diagonal."""
    def ratio(moves: NDArray[np.float64]) -> float:
        alone = float(np.diag(likelihood_precision) @ np.square(moves))
        return float(moves @ likelihood_precision @ moves) / alone - 1.0 if alone > 0.0 else 0.0

    return lambda means: ratio(moments.mean if means is None else means - moments.mean)


def _total_curvature(
    prior: ScaleMixturePrior, coefficients: NDArray[np.float64], cavity: Cavity, curvature: CavityCurvature, working_bytes: int
) -> NDArray[np.float64]:
    """B in x, on every direction."""
    mapping = prior.coefficient_map
    correction = curvature_correction(prior, coefficients, cavity, curvature, working_bytes, 0.0).on(mapping)
    return correction - mapping.T @ _data_objective(prior, coefficients, cavity, working_bytes).hessian @ mapping


def _line(
    prior: ScaleMixturePrior, log_smoothing: NDArray[np.float64], origin: NDArray[np.float64], direction: NDArray[np.float64], cavity: Cavity, working_bytes: int,
) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """``_lines`` for one direction: the penalized objective F(x + t b) - P(x + t b) as a function of the steps t."""
    evaluate = _lines(prior, log_smoothing, origin, direction[:, None], cavity, working_bytes)
    return lambda steps: evaluate({0: np.asarray(steps, dtype=np.float64)})[0]


def _line_log_integral(
    prior: ScaleMixturePrior, log_smoothing: NDArray[np.float64], origin: NDArray[np.float64], direction: NDArray[np.float64], value: float, cavity: Cavity, working_bytes: int, share: float
) -> float:
    """``_line_log_integrals`` for one direction."""
    return float(_line_log_integrals(prior, log_smoothing, origin, direction[:, None], value, cavity, working_bytes, share)[0][0])


def rounded_operand(values: Any, relative_error: float, array_module: Any) -> Any:
    """The operand the int8 digit split multiplies: the fewest digits meeting the normwise bound.

    m digits keep each entry within 2^-(7m - 2) of its column's maximum and leave zeros zero, so a
    column's rounding is at most sqrt(nnz) 2^-(7m - 2) max|v|. m is the least count meeting
    relative_error * ||v|| for every column; once 2^-(7m - 2) reaches float64's resolution the
    operand is exact.
    """
    if relative_error <= 0.0:
        return values
    magnitude = array_module.max(array_module.abs(values), axis=0)
    norm = array_module.linalg.norm(values, axis=0)
    support = array_module.sum(values != 0.0, axis=0)
    needed = array_module.sqrt(support) * magnitude / array_module.maximum(relative_error * norm, np.finfo(np.float64).tiny)
    exponent = float(array_module.max(array_module.log2(array_module.maximum(needed, 1.0))))
    digits = int(np.ceil((exponent + 2.0) / DIGIT_BITS))
    if DIGIT_BITS * digits - 2 >= np.finfo(np.float64).nmant:
        return values
    scale = array_module.exp2((DIGIT_BITS * digits - 2) - array_module.ceil(array_module.log2(array_module.where(magnitude > 0, magnitude, 1.0))))
    return array_module.rint(values * scale[None, :]) / scale[None, :]


class DenseDualTile:
    """A block held as dense standardized columns; its products round the operand as the int8 split does."""

    def __init__(self, values: Any, array_module: Any) -> None:
        self.values = values
        self.array_module = array_module
        self.means = array_module.zeros(values.shape[1])

    def sample_operand(self, left: Any, relative_error: float) -> Any:
        return rounded_operand(left, relative_error, self.array_module)

    def rmatmat(self, left: Any) -> Any:
        return self.values.T @ left

    def matmat(self, right: Any) -> Any:
        return self.values @ right

    def accumulate_matmat(self, right: Any, image: Any, relative_error: float) -> None:
        image += self.values @ rounded_operand(right, relative_error, self.array_module)

    def weighted_column_squares(self, weights: Any) -> Any:
        return (self.values * self.values).T @ weights

    def weighted_row_squares(self, weights: Any) -> Any:
        return (self.values * self.values) @ weights

    def columns(self, local: Any) -> Any:
        return self.values[:, local]

    def part(self, start: int, stop: int) -> "DenseDualTile":
        return DenseDualTile(self.values[:, start:stop], self.array_module)


class DenseDualSource(DualTileSource):
    """Dense standardized genotypes (n x p) cut into contiguous blocks."""

    def __init__(self, genotypes: Any, block_bounds: list[tuple[int, int]], array_module: Any = np) -> None:
        self.array_module = array_module
        self.genotypes = array_module.asarray(genotypes, dtype=array_module.float64)
        self.sample_count, self.variant_count = (int(extent) for extent in self.genotypes.shape)
        self.block_bounds = _checked_bounds(block_bounds, self.variant_count)

    def blocks(self) -> Iterator[tuple[int, int, DualTile]]:
        for start, stop in self.block_bounds:
            yield start, stop, DenseDualTile(self.genotypes[:, start:stop], self.array_module)


def mean_from_dual(source: DualTileSource, models: DualModels, prior_mean: Any, duals: Any, count: PassCount) -> Any:
    """mu = m + D Xt' z per model, one read."""
    array_module = source.array_module
    left = models.sample_to_design(duals, array_module.arange(models.model_count))
    mean = prior_mean.copy()
    for start, stop, tile in source.blocks():
        mean[start:stop] += models.variances[start:stop] * tile.rmatmat(left)
    count.note(int(duals.shape[1]), "mean")
    return mean
