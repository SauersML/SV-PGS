"""The prior of a trait's heritability, by which the size of all its effects together is judged.

The evidence is often highest at no variance at all where cases are few, and nearly flat from there on, so no single value predicts well. A
trait's heritability h has a prior of its own here (``HERITABILITY_MEDIAN_ODDS``), and a prior on effects is judged by the heritability it expects
(``Heritability``): ``size_prior`` is what that says of a factor on all its variances."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence

import numpy as np
from scipy.special import logsumexp, ndtri

from sv_pgs._typing import BoolArray, F64Array
from sv_pgs.effect_law import Nodes

_EPSILON = float(np.finfo(np.float64).eps)
HERITABILITY_STEP = 0.25
"""The spacing in log variance of the sums behind a prior's expected heritability (``Heritability``). The trapezoid rule's error in
the integral is of the order exp(-pi^2 / step), and sharing a record between two scales moves its variance by at most step^2 / 8, under 1%."""
# Chosen by hand: the median of the prior on h / (1 - h), chosen among four priors by a rule set beforehand on simulated yes/no traits with few cases: learn it
# from the traits of a cohort.
HERITABILITY_MEDIAN_ODDS = 0.1
"""The median of h / (1 - h) under the prior on a trait's heritability h. That is log-normal with a standard deviation of 2 in its log, so nine in ten
heritabilities lie between .004 and .73. An even prior on h has nine tenths of its mass above .1 and lost more in simulated yes/no traits with few cases."""


def law_heritability(law: Nodes, own: BoolArray) -> Heritability:
    """The ``Heritability`` under a law learned from samples, of the trait whose ``own`` records these are among the law's."""
    acting = np.clip(law.acting[own], _EPSILON, 1.0 - _EPSILON)  # what is less likely counts for nothing in a sum of doubles
    if not (acting.size and np.all(np.isfinite(acting))):
        raise FloatingPointError(f"no heritability is expected of {np.count_nonzero(own)} records whose chances to act aren't all numbers.")
    odds = np.log(acting) - np.log1p(-acting)
    left, part = _between(odds)
    chances = 1.0 / (1.0 + np.exp(-(odds.min() + HERITABILITY_STEP * np.arange(int(left.max()) + 2))))[:, None]
    density = np.where(law.acts, chances, 1.0 - chances) * np.exp(law.log_weight)
    return _heritability(density, law.log_variance, law.log_scale[own], [(left, 1.0 - part), (left + 1, part)])


def _between(values: F64Array) -> tuple[np.ndarray, F64Array]:
    """Each value's place among those one step apart from the lowest on: the one below it, and its way to the next."""
    place = (values - values.min()) / HERITABILITY_STEP
    left = place.astype(np.int64)
    return left, place - left


def _log_mean(logs: F64Array, density: F64Array) -> F64Array:
    """The log of the mean of e^``logs`` [values, nodes], none above 0, under each class's ``density`` [classes, nodes]: [values, classes]. Of a mean near 1 its distance from 1 is summed, of one near
    0 itself, so that neither is lost beside the 1."""
    less, most = np.expm1(logs) @ density.T, logs.max(axis=1, keepdims=True)
    return np.where(less > -0.5, np.log1p(np.maximum(less, -0.5)), most + np.log(np.exp(logs - most) @ density.T))


def _heritability(density: F64Array, grid: F64Array, scales: F64Array, shares: Sequence[tuple[np.ndarray, F64Array | float]]) -> Heritability:
    """The ``Heritability`` of records with these log ``scales``. ``density`` [classes, nodes] over the ``grid`` of log variances; ``shares``: classes that each record is in, and how much of it."""
    if not (scales.size and np.all(np.isfinite(scales))):
        raise FloatingPointError(f"no heritability is expected of {scales.size} records, {np.count_nonzero(~np.isfinite(scales))} of them without a finite prior variance.")
    # The records of each class by their log scale, each shared by the two nearest of values one step apart.
    left, part = _between(scales)
    values = int(left.max()) + 2
    held = sum(
        np.bincount(classes * values + left + right, weights=share * own, minlength=density.shape[0] * values)
        for classes, share in shares for right, own in ((0, 1.0 - part), (1, part))
    ).reshape(density.shape[0], values)
    return Heritability(density, scales.min() + HERITABILITY_STEP * np.arange(values)[:, None] + grid, held.T)


class Heritability:
    """The log odds of the heritability h that a prior expects, by the log factor on its variances less the log of the noise variance s. ``held`` [scales, classes]: how many records have
    these ``log_variances`` [scales, nodes], under each class's ``density`` [classes, nodes].

    h is the mean of W / (W + s), W = sum_j beta_j^2: the variance of the predictor of standardized columns. The mean of W alone says little under a sparse prior. It is mostly the
    density's tail, which few effects are drawn from, and can be hundreds of times what nearly every draw has: a prior on E W / (E W + s) would then favour small variances. With W in
    units of s, the mean of 1 / (W + 1) is int_0^inf e^-u E e^(-u W) du, and E e^(-u W) = prod_j E (1 + 2 u v_j)^(-1/2) over each effect's prior variance v_j. The integral is a sum
    over x = log u, ``HERITABILITY_STEP`` apart, out to where the weight e^(x - e^x) is below the last digits."""

    def __init__(self, density: F64Array, log_variances: F64Array, held: F64Array) -> None:
        self._density, self._log_variances, self._held = density, log_variances, held
        self._points = np.arange(np.log(_EPSILON), np.log(-np.log(_EPSILON)), HERITABILITY_STEP)
        self._weights = HERITABILITY_STEP * np.exp(self._points - np.exp(self._points))

    def __call__(self, log_factor: float) -> float:
        """The log odds of h."""
        return self._shares(np.array([np.sum(self._held * _log_mean(-0.5 * np.logaddexp(0.0, grown), self._density)) for grown in self._grown(log_factor)]))[0]

    def with_slope(self, log_factor: float) -> tuple[float, float]:
        """These log odds and the log of their slope: that of h, the mean of W s / (W + s)^2, over h (1 - h). It is above 0 everywhere, but a difference of two log odds is lost in their last digits
        where h hardly moves, as while the effects that act are far above the noise and all others far below it."""
        logs, falls = np.empty(self._points.size), np.empty(self._points.size)
        for at, grown in enumerate(self._grown(log_factor)):
            each = -0.5 * np.logaddexp(0.0, grown)
            means = _log_mean(each, self._density)
            logs[at] = np.sum(self._held * means)
            # How fast that falls with log u: the mean of u v (1 + 2 u v)^(-3/2) over the mean of (1 + 2 u v)^(-1/2), summed over the records.
            falls[at] = np.sum(self._held * np.exp(_log_mean(grown - np.log(2.0) + 2.0 * each + each, self._density) - means))
        odds, share, left = self._shares(logs)
        return odds, float(logsumexp(np.log(self._weights) + logs + np.log(falls)) - share - left)

    def _grown(self, log_factor: float) -> Iterator[F64Array]:
        """The log of 2 u v at every point u of the integral."""
        for point in self._points:
            yield self._log_variances + (point + log_factor + np.log(2.0))

    def _shares(self, logs: F64Array) -> tuple[float, float, float]:
        """The log odds of h, the log of h and that of 1 - h, given the log of E e^(-u W) at every point."""
        # What is left to the noise can be less than the smallest double.
        most = logs.max()
        share, left = np.log(-(self._weights @ np.expm1(logs))), np.log(self._weights @ np.exp(logs - most))
        return float(share - left - most), float(share), float(left + most)


def size_prior(expected: Heritability) -> Callable[[float], float]:
    """The log density that the prior of the heritability gives the log factor on a prior's variances, less the log of the noise variance, but for a constant.
    From a table over factors of e, out to where the last digits of its share are lost: the heritability's log odds are smooth in the factor."""
    middle = float(np.log(HERITABILITY_MEDIAN_ODDS))
    places, reach = [0.0], float(ndtri(_EPSILON))
    found = [expected.with_slope(places[0])]
    while 0.5 * (found[0][0] - middle) > reach:
        places.insert(0, places[0] - 1.0)
        found.insert(0, expected.with_slope(places[0]))
    while 0.5 * (found[-1][0] - middle) < -reach:
        places.append(places[-1] + 1.0)
        found.append(expected.with_slope(places[-1]))
    odds, slopes = np.transpose(found)
    beyond = odds - places

    def log_density(place: float) -> float:
        # Past the ends, where next to nothing is, the odds go on as the factor does.
        spread = 0.5 * (place + np.interp(place, places, beyond) - middle)
        return float(np.interp(place, places, slopes) - 0.5 * spread * spread)

    return log_density
