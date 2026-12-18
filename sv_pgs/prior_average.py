"""The prior of a trait's heritability, by which the size of all its effects together is judged.

The evidence is often highest at no variance at all where cases are few, and nearly flat from there on, so no single value predicts well. A
trait's heritability h has a prior of its own here (``HERITABILITY_MEDIAN_ODDS``), and a prior on effects is judged by the heritability it expects
(``Heritability``): ``size_prior`` is what that says of a factor on all its variances."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cache

import numpy as np
from scipy.special import logsumexp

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
    chances = 1.0 / (1.0 + np.exp(-(odds.min() + HERITABILITY_STEP * np.arange(int(left.max()) + 2))))
    parts = np.array([law.acts, ~law.acts]) * np.exp(law.log_weight)
    return _heritability(parts, np.column_stack([chances, 1.0 - chances]), law.log_variance, law.log_scale[own], [(left, 1.0 - part), (left + 1, part)])


def _between(values: F64Array) -> tuple[np.ndarray, F64Array]:
    """Each value's place among those one step apart from the lowest on: the one below it, and its way to the next."""
    place = (values - values.min()) / HERITABILITY_STEP
    left = place.astype(np.int64)
    return left, place - left


def _heritability(parts: F64Array, mixed: F64Array, grid: F64Array, scales: F64Array, shares: Sequence[tuple[np.ndarray, F64Array | float]]) -> Heritability:
    """The ``Heritability`` of records with these log ``scales``. A class's density over the ``grid`` of log variances is its mixture ``mixed`` [classes, parts] of the ``parts`` [parts, nodes];
    ``shares``: classes that each record is in, and how much of it."""
    if not (scales.size and np.all(np.isfinite(scales))):
        raise FloatingPointError(f"no heritability is expected of {scales.size} records, {np.count_nonzero(~np.isfinite(scales))} of them without a finite prior variance.")
    # The records of each class by their log scale, each shared by the two nearest of values one step apart.
    left, part = _between(scales)
    values = int(left.max()) + 2
    held = sum(
        np.bincount(classes * values + left + right, weights=share * own, minlength=mixed.shape[0] * values)
        for classes, share in shares for right, own in ((0, 1.0 - part), (1, part))
    ).reshape(mixed.shape[0], values)
    return Heritability(parts, mixed, scales.min() + grid, held)


class Heritability:
    """The log odds of the heritability h that a prior expects, by the log factor on its variances less the log of the noise variance s. ``held`` [classes, scales]: how many records each
    class has at every scale, ``HERITABILITY_STEP`` apart from the lowest on, where the nodes have ``log_variances``; ``parts`` and ``mixed`` as in ``_heritability``.

    h is the mean of W / (W + s), W = sum_j beta_j^2: the variance of the predictor of standardized columns. The mean of W alone says little under a sparse prior. It is mostly the
    density's tail, which few effects are drawn from, and can be hundreds of times what nearly every draw has: a prior on E W / (E W + s) would then favour small variances. With W in
    units of s, the mean of 1 / (W + 1) is int_0^inf e^-u E e^(-u W) du, and E e^(-u W) = prod_j E (1 + 2 u v_j)^(-1/2) over each effect's prior variance v_j. The integral is a sum
    over x = log u, ``HERITABILITY_STEP`` apart, out to where the weight e^(x - e^x) is below the last digits."""

    def __init__(self, parts: F64Array, mixed: F64Array, log_variances: F64Array, held: F64Array) -> None:
        # A record is in at most four of these, however many classes and scales there are.
        classes, scales = np.nonzero(held)
        self._scales, self._rows = np.unique(scales, return_inverse=True)
        self._parts, self._mixed, self._held, self._log_variances = parts, mixed[classes], held[classes, scales], log_variances
        self._points = np.arange(np.log(_EPSILON), np.log(-np.log(_EPSILON)), HERITABILITY_STEP)
        self._weights = HERITABILITY_STEP * np.exp(self._points - np.exp(self._points))
        self._known: dict[float, tuple[float, float]] = {}

    def __call__(self, log_factor: float) -> float:
        """The log odds of h."""
        return self._shares(self._sums(log_factor)[0])[0]

    def with_slope(self, log_factor: float) -> tuple[float, float]:
        """These log odds and the log of their slope: that of h, the mean of W s / (W + s)^2, over h (1 - h). It is above 0 everywhere, but a difference of two log odds is lost in their last digits
        where h hardly moves, as while the effects that act are far above the noise and all others far below it."""
        logs, falls = self._sums(log_factor)
        odds, share, left = self._shares(logs)
        return odds, float(logsumexp(np.log(self._weights) + logs + falls) - share - left)

    def _sums(self, log_factor: float) -> F64Array:
        """The log of E e^(-u W) and the log of how fast that falls with log u [2, points], at every point u of the integral."""
        return np.transpose([self._at(log_factor / HERITABILITY_STEP + point) for point in range(self._points.size)])

    def _at(self, step: float) -> tuple[float, float]:
        """Both where u times the factor lies so many steps above the integral's first point. Factors a whole number of steps apart ask for the same ones, so each is kept."""
        if step not in self._known:
            grown = HERITABILITY_STEP * (step + self._scales[:, None]) + self._log_variances + (self._points[0] + np.log(2.0))  # the log of 2 u v
            each = -0.5 * np.logaddexp(0.0, grown)
            means = self._log_means(each)
            # The mean of u v (1 + 2 u v)^(-3/2) over the mean of (1 + 2 u v)^(-1/2), summed over the records.
            falls = logsumexp(self._log_means(grown - np.log(2.0) + 2.0 * each + each) - means, b=self._held)
            self._known[step] = float(np.sum(self._held * means)), float(falls)
        return self._known[step]

    def _log_means(self, logs: F64Array) -> F64Array:
        """The log of the mean of e^``logs`` [scales, nodes], none above 0, for the records of each class and scale. Of a mean near 1 its distance from 1 is summed, of one near 0 itself, so that
        neither is lost beside the 1."""
        most = logs.max(axis=1)
        less, near = (np.einsum("ij,ij->i", self._mixed, (each @ self._parts.T)[self._rows]) for each in (np.expm1(logs), np.exp(logs - most[:, None])))
        return np.where(less > -0.5, np.log1p(np.maximum(less, -0.5)), most[self._rows] + np.log(near))

    def _shares(self, logs: F64Array) -> tuple[float, float, float]:
        """The log odds of h, the log of h and that of 1 - h, given the log of E e^(-u W) at every point."""
        # What is left to the noise can be less than the smallest double.
        most = logs.max()
        share, left = np.log(-(self._weights @ np.expm1(logs))), np.log(self._weights @ np.exp(logs - most))
        return float(share - left - most), float(share), float(left + most)


def size_prior(expected: Heritability) -> Callable[[float], float]:
    """The log density that the prior of the heritability gives the log factor on a prior's variances, less the log of the noise variance, but for a constant.
    From a table over factors of e: the heritability's log odds are smooth in the factor. Only the places on both sides of one that is asked for are worked out. Under a law of effects far above
    the noise beside others far below it the odds hardly move over as many factors as these lie apart, and a table out to where the prior ends would have them all."""
    middle, at = float(np.log(HERITABILITY_MEDIAN_ODDS)), cache(expected.with_slope)

    def log_density(place: float) -> float:
        if not np.isfinite(place):
            return float("nan")  # which the draw then says
        below = float(np.floor(place))
        (odds, slope), (next_odds, next_slope), part = at(below), at(below + 1.0), place - below
        spread = 0.5 * (odds + part * (next_odds - odds) - middle)
        return float(slope + part * (next_slope - slope) - 0.5 * spread * spread)

    return log_density
