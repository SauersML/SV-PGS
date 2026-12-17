"""The evidence of independent normal effects' variances, exact for a measured trait and by Laplace's method for a yes/no one, and how far to trust it.

``one_number.py`` and ``several_numbers.py`` learn numbers of the prior from it. The model gives every record a normal effect. Where few records act
its derivatives vary more between data sets than it states, and a number learned from it looks more certain than it is. ``power_of`` corrects that
from one solve, without a model of how many records act.

With no number in use let s_j be the log evidence's derivative by record j's log variance. For a column z that has nothing to do with the effects,
given to the records at random, the derivative by its number is sum_j z_j s_j, whose variance is sum_j z_j^2 s_j^2, whatever the effects'
distribution and the LD. If the model were true, s_j^2 would be (1 - v_j / u_j)^2 / 2 on average, with u_j the prior and v_j the posterior variance
of the effect given all data. The evidence is taken to the power

    sum_j z_j^2 (1 - v_j / u_j)^2 / 2  over  sum_j z_j^2 s_j^2,

both sums over all columns too, and at most 1. Products of two records are in neither sum, so the power is 1 on average under a true model for a
column that is smooth along the genome as well.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit

ENOUGH, MOST_STEPS = 1e-6, 100


class Measured:
    """The evidence of the effects' variances for a measured trait, the noise integrated out."""

    def __init__(self, training: np.ndarray, trait: np.ndarray, freedom: int) -> None:
        self.gram, self.seen, self.square, self.freedom = training @ training.T, training @ trait, float(trait @ trait), freedom

    def at(self, root: np.ndarray, slopes: bool = False) -> tuple:
        """(log evidence, posterior mean effects), and with ``slopes`` the evidence's derivative by each log variance and I - A^-1."""
        system = root[:, None] * self.gram * root
        system[np.diag_indices_from(system)] += 1.0
        factor = cho_factor(system, lower=True, overwrite_a=True)
        standard = cho_solve(factor, root * self.seen)
        left = self.square - float(root * self.seen @ standard)
        evidence = -np.log(np.diag(factor[0])).sum() - 0.5 * self.freedom * np.log(left)
        if not slopes:
            return evidence, root * standard
        shrunk = -cho_solve(factor, np.eye(root.size))
        shrunk[np.diag_indices_from(shrunk)] += 1.0
        return evidence, root * standard, 0.5 * (self.freedom * np.square(standard) / left - np.diag(shrunk)), shrunk


class YesNo:
    """The same for a yes/no trait, by Laplace's method, the covariates with a flat prior. ``root`` is in units of the noise on the log odds."""

    def __init__(self, training: np.ndarray, covariates: np.ndarray, trait: np.ndarray) -> None:
        self.training, self.covariates, self.trait = training, covariates.T, trait
        share = trait.mean()
        self.noise, self.start = 1.0 / np.sqrt(share * (1.0 - share)), np.zeros(covariates.shape[1] + training.shape[0])
        self.start[0] = np.log(share / (1.0 - share))

    def at(self, root: np.ndarray, slopes: bool = False) -> tuple:
        root = root * self.noise
        design, fixed = np.vstack([self.covariates, root[:, None] * self.training]), self.covariates.shape[0]
        precision = np.concatenate([np.zeros(fixed), np.ones(root.size)])

        def height(place: np.ndarray) -> float:
            value = place @ design
            return float(self.trait @ value - np.logaddexp(0.0, value).sum() - 0.5 * precision @ np.square(place))

        at = self.start.copy()
        now = height(at)
        for _step in range(MOST_STEPS):
            chance = expit(at @ design)
            gradient = design @ (self.trait - chance) - precision * at
            weighted = design * np.sqrt(chance * (1.0 - chance))
            curvature = weighted @ weighted.T
            curvature[np.diag_indices_from(curvature)] += precision
            factor = cho_factor(curvature, lower=True, overwrite_a=True)
            step = cho_solve(factor, gradient)
            if gradient @ step < ENOUGH + 1e-10 * abs(now):
                break
            length = 1.0
            while (new := height(at + length * step)) < now:
                length *= 0.5
                if length < 1e-10:
                    raise FloatingPointError("no step raises the height")
            at, now = at + length * step, new
        else:
            raise FloatingPointError(f"no maximum within {MOST_STEPS} steps")
        evidence, effects = now - np.log(np.diag(factor[0])).sum(), at[fixed:] * root
        if not slopes:
            return evidence, effects
        # Nearby places start here; the curvature's own change with the place is left out of the derivative, which only guides the search.
        self.start = at
        shrunk = -cho_solve(factor, np.eye(at.size))[fixed:, fixed:]
        shrunk[np.diag_indices_from(shrunk)] += 1.0
        return evidence, effects, 0.5 * (np.square(at[fixed:]) - np.diag(shrunk)), shrunk


def power_of(model: Measured | YesNo, root: np.ndarray, columns: np.ndarray) -> float:
    """The power of the evidence at which the number of a useless column, one of ``columns`` [records, numbers], varies as much as is stated."""
    _evidence, _effects, by_record, shrunk = model.at(root, slopes=True)
    stated = 0.5 * np.square(np.diag(shrunk))
    weight = np.square(columns - stated @ columns / stated.sum()).sum(axis=1)
    return min(1.0, float(stated @ weight) / float(np.square(by_record) @ weight))
