"""Two published ways to learn from related traits, on the data of ``shared_effects``.

- wMT-SBLUP, Maier and others 2018 (https://doi.org/10.1038/s41467-017-02769-6): finished scores are added up with index weights that follow from every trait's heritability,
  the variance of its score and the genetic correlations.
- MTAG, Turley and others 2018 (https://doi.org/10.1038/s41588-017-0009-4): every record's associations with all traits are added up with weights from the genetic and the error
  covariance, and the sum is fitted like one trait.

Both take the correlations from cross-trait LD score regression, Bulik-Sullivan and others 2015 (https://doi.org/10.1038/ng.3406). These are the formulas, not
the authors' programs. They get more than they would have in practice: the heritability and how much of it every record tags are given, a finished score is the exact
posterior mean, and its variance is measured.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from benchmarks.prior_study.related_diseases import HERITABILITY, Study
from benchmarks.prior_study.shared_places import ACTIVE, Region


def tagged(region: Region) -> np.ndarray:
    """What the LD score is in the regression: the expected square of a record's z score per unit of curvature x slope^2, for the true law of the effects."""
    return np.square(region.gram.astype(np.float64)) @ (HERITABILITY * ACTIVE * region.share * region.variance) / np.diag(region.gram)


def regression_sums(region: Region, study: Study, slope: np.ndarray) -> dict[str, np.ndarray]:
    """One part's sums for the regression of products of z scores [traits, traits] on the LD score, weighted as usual."""
    score = tagged(region)
    curvature = np.diag(study.errors)
    weight = 1.0 / (np.maximum(score, np.median(score)) * np.square(1.0 + np.median(curvature * slope**2) * score))
    size = np.sqrt(np.diag(region.gram).astype(np.float64))[:, None] * np.sqrt(curvature)
    products = np.zeros((2, len(slope), len(slope)))
    for copy in study.score:
        z = copy / size
        for power in range(2):
            products[power] += z.T @ (z * (weight * score**power)[:, None])
    count = len(study.score)
    return {"ld_powers": count * np.array([np.sum(weight * score**power) for power in range(3)]), "ld_products": products, "ld_mean": np.mean(score)}


def _regressed(powers: np.ndarray, products: np.ndarray, reach: np.ndarray) -> np.ndarray:
    slope = (powers[0] * products[1] - powers[1] * products[0]) / (powers[0] * powers[2] - powers[1] ** 2)
    return slope / np.outer(reach, reach)


def genetic_correlations(parts: Sequence[dict[str, np.ndarray]], least: float) -> np.ndarray:
    """The genetic correlations [traits, traits] by LD score regression over all parts; those below ``least`` standard errors, by the jackknife over the parts, are 0."""
    reach = np.sqrt(np.mean([np.diag(values["errors"]) for values in parts], axis=0)) * parts[0]["slope"]
    powers, products = (np.stack([values[key] for values in parts]) for key in ("ld_powers", "ld_products"))
    value = _regressed(powers.sum(axis=0), products.sum(axis=0), reach)
    left_out = np.stack([_regressed(powers.sum(axis=0) - one, products.sum(axis=0) - other, reach) for one, other in zip(powers, products)])
    error = np.sqrt((len(parts) - 1) * np.var(left_out, axis=0))
    result = np.where(np.abs(value) > least * error, np.clip(value, -1.0, 1.0), 0.0)
    np.fill_diagonal(result, 1.0)
    return positive(result)


def positive(correlation: np.ndarray, floor: float = 1e-3) -> np.ndarray:
    """The matrix without negative eigenvalues, with ones on its diagonal."""
    values, vectors = np.linalg.eigh(correlation)
    result = (vectors * np.maximum(values, floor)) @ vectors.T
    size = np.sqrt(np.diag(result))
    return result / np.outer(size, size)


def index_weights(correlation: np.ndarray, own: np.ndarray, whole: float) -> np.ndarray:
    """wMT-SBLUP's weights [traits, traits] of the finished scores of variance ``own``; ``whole`` is the genetic variance of a trait."""
    among = correlation * np.outer(own, own) / whole
    np.fill_diagonal(among, own)
    return np.linalg.solve(among, correlation * own[:, None]).T


def added_associations(correlation: np.ndarray, errors: np.ndarray, slope: np.ndarray, tag: float) -> tuple[np.ndarray, np.ndarray]:
    """MTAG: the weights [traits, traits] of the traits' scores for a new trait beside each, whose effects are those of the trait, and its curvature.

    In z scores of a record the traits' effects have the covariance ``genetic`` on average and the errors that of ``errors``. What another trait says about trait t is taken for its regression
    on t; what is not explained by it counts as noise."""
    curvature = np.diag(errors)
    reach, noise = np.sqrt(curvature) * slope, errors / np.sqrt(np.outer(curvature, curvature))
    genetic = correlation * np.outer(reach, reach) * tag
    weights, precision = np.empty(correlation.shape), np.empty(len(slope))
    for trait in range(len(slope)):
        along = genetic[trait] / genetic[trait, trait]
        pull = np.linalg.solve(genetic - np.outer(genetic[trait], along) + noise, along)
        # pull'z is known x reach x (effects of the trait), plus noise of variance ``known``: scaled so that it is gram x effects x precision with
        # errors of covariance gram x precision, for effects on the liability.
        known = float(pull @ along)
        precision[trait] = known * reach[trait] ** 2
        weights[trait] = pull / np.sqrt(curvature) * reach[trait]
    return weights, precision


def of_the_sum(correlation: np.ndarray, errors: np.ndarray, slope: np.ndarray, weights: np.ndarray, precision: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What the new traits of ``added_associations`` are. MTAG counts the relatives' own effects in a sum as noise, but they lie in the LD like effects, and a fit takes them for some. So: a sum's
    chance error alone, the variance of its effects, averages of all traits' effects, where the traits' own have 1, and the regression of the trait's own effects on them. A sum
    fitted with the first two and multiplied by the last is the posterior mean from all traits' data, for normal effects in one and the same LD."""
    average = weights * np.diag(errors) * slope / precision[:, None]
    along = np.einsum("de,de->d", average, correlation)
    spread = np.einsum("de,ef,df->d", average, correlation, average)
    return np.einsum("de,ef,df->d", weights, errors, weights), spread, along / spread
