"""Code only the tests call: the direct formulas the package's fast routes are checked against, and harnesses that
run one package stage at fixed parameters.

Test infrastructure, kept out of the package: a route that agrees with one of these has its algebra right.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtr

from all_of_us.phenotype_measurement import LevelPosterior, OccasionModelFit, Occasions, _averaged, _Model, box_cox, level_posterior, person_tolerance
from all_of_us.store_converter import IMPUTATION_ERROR_RATE
from sv_pgs.code_products import DIGIT_BITS
from sv_pgs.draw_laws import SampledDraws
from sv_pgs.dual_solve import DualTile, DualTileSource, _checked_bounds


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
    model = _Model(occasions)
    model.held = (model.exponent_place,)
    return _averaged(model, model.fit(model.start(exponent)))


def level_posterior_at(
    occasions: Occasions, exponent: float, fixed_effects: NDArray[np.float64], level_variance: float, noise_shares: NDArray[np.float64],
    noise_variances: NDArray[np.float64],
) -> LevelPosterior:
    """Every person's exact level posterior at given model parameters, learning nothing: the levels of people
    outside the fit, and the exactness checks."""
    residuals = box_cox(occasions.values, exponent)[0] - occasions.design @ fixed_effects
    first = np.searchsorted(occasions.person_index, np.arange(occasions.person_count + 1))
    return level_posterior(residuals, first, level_variance, np.log(noise_shares), noise_variances, person_tolerance(occasions.person_count), None)


"""No correction: independent effects (normal means), whose cavities do not move with the prior, so C = 0."""


def normal_law(mean: NDArray[np.float64], deviation: NDArray[np.float64], draw_count: int) -> SampledDraws:
    """A model's draws where each member's effect is normal with this ``mean`` and standard ``deviation``, on its own, and the prior expects the square of the deviation."""
    effects = mean[:, None] + deviation[:, None] * np.random.default_rng(12).standard_normal((mean.shape[0], draw_count))
    variance = np.square(deviation)
    return SampledDraws(effects=effects.astype(np.float32), mean=mean, variance=variance, positive=ndtr(mean / deviation), prior_variance=variance, key=(1, 2))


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


def partial_r2(outcome: NDArray, score: NDArray, covariates: NDArray) -> float:
    """The squared correlation of the two residuals of least squares on ``covariates``."""
    residuals = [values - covariates @ np.linalg.lstsq(covariates, values, rcond=None)[0] for values in (outcome, score)]
    return float(np.corrcoef(*residuals)[0, 1] ** 2)
