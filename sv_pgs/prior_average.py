"""What a fit is averaged over when the data can't tell its prior: the overall variance, and how a variance is judged.

The evidence is often highest at no variance at all where cases are few, and nearly flat from there on, so no single value predicts well. A
trait's heritability h has a prior of its own here (``heritability_prior``), a prior on effects is judged by the heritability it expects
(``expected_heritability``), and ``variance_walk`` chooses the factors on a prior's variances at which to solve it again and weighs them."""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from functools import cache

import numpy as np
from scipy.special import expit, logsumexp, ndtr

from sv_pgs._typing import BoolArray, F64Array
from sv_pgs.effect_law import Excess, Nodes, OwnColumns
from sv_pgs.scale_mixture import OwnPlaces, ScaleMixturePrior, _density_and_scale, class_log_density

_EPSILON = float(np.finfo(np.float64).eps)
VALUE_SPACINGS = 2
"""The overall variances a fit is averaged over lie this many lattice spacings apart."""
HERITABILITY_STEP = 0.25
"""The spacing in log variance of the sums behind a prior's expected heritability (``expected_heritability``). The trapezoid rule's error in
the integral is of the order exp(-pi^2 / step), and sharing a record between two scales moves its variance by at most step^2 / 8, under 1%."""
# Chosen by hand: the median of the prior on h / (1 - h), chosen among four priors by a rule set beforehand on simulated yes/no traits with few cases: learn it
# from the traits of a cohort.
HERITABILITY_MEDIAN_ODDS = 0.1
"""The median of h / (1 - h) under the prior on a trait's heritability h (``heritability_prior``). An even prior on h has nine tenths of its mass
above .1 and lost more in simulated yes/no traits with few cases."""


def heritability_prior(log_odds: float) -> float:
    """The prior on a trait's heritability h, as its share below a value of log h / (1 - h): h / (1 - h) is log-normal (``HERITABILITY_MEDIAN_ODDS``)
    with a standard deviation of 2 in its log, so nine in ten heritabilities lie between .004 and .73."""
    return float(ndtr(0.5 * (log_odds - np.log(HERITABILITY_MEDIAN_ODDS))))


def expected_heritability(prior: ScaleMixturePrior, coefficients: F64Array, own: OwnPlaces | None = None) -> Heritability:
    """The log odds of the heritability a prior expects, as a function of the log factor on its variances less the log of the noise variance s. Where
    ``prior`` is over the records of a group of traits, the trait's ``own`` are those that count, in its own scale.

    That is the mean of W / (W + s), W = sum_j beta_j^2: the variance of the predictor of standardized columns. The mean of W alone says
    little under a sparse prior. It is mostly the density's tail, which few effects are drawn from, and can be hundreds of times what nearly
    every draw has: a prior on E W / (E W + s) would then favour small variances. With W in units of s, the mean of 1 / (W + 1) is
    int_0^inf e^-u E e^(-u W) du, and E e^(-u W) = prod_j E (1 + 2 u v_j)^(-1/2) over each effect's prior variance v_j. The integral is a sum
    over x = log u, ``HERITABILITY_STEP`` apart, out to where the weight e^(x - e^x) is below the last digits."""
    density, classes = np.exp(class_log_density(prior, coefficients)), np.asarray(prior.class_index)
    # Record by record, so that one has the same last digits whichever others the group has.
    scales = np.einsum("ij,j->i", prior.scale_design, _density_and_scale(prior, coefficients)[1])
    if own is None:
        scales = prior.log_variance_offset + scales
    else:
        scales, classes = own.offsets + scales[own.places], classes[own.places]
    return _heritability(density, np.eye(density.shape[0]), prior.log_variance_grid, scales, [(classes, 1.0)])


def law_heritability(law: Nodes, own: BoolArray) -> Heritability:
    """``expected_heritability`` under a law learned from samples, of the trait whose ``own`` records these are among the law's."""
    acting = np.clip(law.acting[own], _EPSILON, 1.0 - _EPSILON)  # what is less likely counts for nothing in a sum of doubles
    if not (acting.size and np.all(np.isfinite(acting))):
        raise FloatingPointError(f"no heritability is expected of {np.count_nonzero(own)} records whose chances to act aren't all numbers.")
    odds = np.log(acting) - np.log1p(-acting)
    left, part = _between(odds)
    chances = 1.0 / (1.0 + np.exp(-(odds.min() + HERITABILITY_STEP * np.arange(int(left.max()) + 2))))
    parts = np.array([law.acts, ~law.acts]) * np.exp(law.log_weight)
    return _heritability(parts, np.column_stack([chances, 1.0 - chances]), law.log_variance, law.log_scale[own], [(left, 1.0 - part), (left + 1, part)])


def law_excess(law: Nodes, own: BoolArray, columns: OwnColumns | F64Array, noise: float) -> Excess:
    """The prior of the heritability that a law expects (``size_prior``), as the law is learned with it. ``own``: the trait's records among the law's, ``columns`` its columns for all of these. ``noise``:
    the variance that nothing explains, in the unit of the law's."""
    acting = np.clip(law.acting[own], _EPSILON, 1.0 - _EPSILON)
    (left, part), (row, down) = _between(np.log(acting) - np.log1p(-acting)), _between(law.log_scale[own])
    odds, tables, by_number = law_heritability(law, own).with_slopes(-float(np.log(noise)), law)
    by_record = np.zeros((2, 2, own.size))
    by_record[:, :, own] = sum(share * along * tables[:, :, left + right, row + above] for right, share in ((0, 1.0 - part), (1, part)) for above, along in ((0, 1.0 - down), (1, down)))
    slope, lean = np.concatenate([by_number, *(each @ columns for each in by_record)], axis=1)
    return Excess(0.5 * (odds - float(np.log(HERITABILITY_MEDIAN_ODDS))), 0.5 * slope, lean)


def _between(values: F64Array) -> tuple[np.ndarray, F64Array]:
    """Each value's place among those one step apart from the lowest on: the one below it, and its way to the next."""
    place = (values - values.min()) / HERITABILITY_STEP
    left = place.astype(np.int64)
    return left, place - left


def _heritability(parts: F64Array, mixed: F64Array, grid: F64Array, scales: F64Array, shares: Sequence[tuple[np.ndarray, F64Array | float]]) -> Heritability:
    """``expected_heritability`` of records with these log ``scales``. A class's density over the ``grid`` of log variances is its mixture ``mixed`` [classes, parts] of the ``parts`` [parts, nodes];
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
    """The heritability h that a prior expects (``expected_heritability``), by the log factor on its variances less the log of the noise variance. ``held`` [classes, scales]: how many records each
    class has at every scale, ``HERITABILITY_STEP`` apart from the lowest on, where the nodes have ``log_variances``; ``parts`` and ``mixed`` as in ``_heritability``."""

    def __init__(self, parts: F64Array, mixed: F64Array, log_variances: F64Array, held: F64Array) -> None:
        # A record is in at most four of these, however many classes and scales there are.
        classes, scales = self._cells = np.nonzero(held)
        self._size = held.shape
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
            grown = self._grown(step)
            each = -0.5 * np.logaddexp(0.0, grown)
            means = self._log_means(each)
            # The mean of u v (1 + 2 u v)^(-3/2) over the mean of (1 + 2 u v)^(-1/2), summed over the records.
            falls = logsumexp(self._log_means(grown - np.log(2.0) + 2.0 * each + each) - means, b=self._held)
            self._known[step] = float(np.sum(self._held * means)), float(falls)
        return self._known[step]

    def _grown(self, step: float) -> F64Array:
        """The log of 2 u v [scales, nodes]."""
        return HERITABILITY_STEP * (step + self._scales[:, None]) + self._log_variances + (self._points[0] + np.log(2.0))

    def with_slopes(self, log_factor: float, law: Nodes) -> tuple[float, F64Array, F64Array]:
        """The log odds of h under the ``law`` that this is of. And the slopes of these, and of the log of their own slope in the common size of all effects: in one record's log odds of acting and in its log
        scale [2, 2, classes, scales], where there are records, and in the law's own numbers [2, numbers]. None is a difference of two sums, so none is lost where h hardly moves (``with_slope``)."""
        (logs, falls), chance = self._sums(log_factor), self._mixed[:, 0]
        odds, share, left = self._shares(logs)
        # h is 1 less the weighted sum of e^logs, so all of its slopes go through these; and logs fall with the size by ``whole``.
        pulls, whole = -self._weights * (np.exp(logs - share) + np.exp(logs - left)), -np.exp(falls)
        size, prior = pulls @ whole, self._mixed @ self._parts
        often, bent = np.zeros((2, *prior.shape)), np.zeros((2, *prior.shape))
        for point, (pull, every) in enumerate(zip(pulls, whole, strict=True)):
            grown = self._grown(log_factor / HERITABILITY_STEP + point)
            each = -0.5 * np.logaddexp(0.0, grown)
            part = prior * np.exp(each - each.max(axis=1, keepdims=True))[self._rows]
            part *= pull / part.sum(axis=1, keepdims=True)
            fall = (-0.5 * expit(grown))[self._rows]
            away = every + fall - (part * fall).sum(axis=1, keepdims=True) / pull
            often += np.stack([part, part * away / size])
            bent += np.stack([part * fall, part * fall * (away + 1.0 + 2.0 * fall) / size])
        by_cell = np.stack([often @ law.acts - chance * often.sum(axis=2), bent.sum(axis=2)])
        by_number = (self._held @ often) @ law.rates.T + (self._held @ bent) @ law.stretches.T
        by_number[:, 0] = by_cell[0] @ self._held
        # The slope of h's log odds is that of h over h (1 - h), which moves as well.
        for slopes in (by_cell.swapaxes(0, 1), by_number):
            slopes[1] += np.tanh(0.5 * odds) * slopes[0]
        classes, scales = self._cells
        tables = np.zeros((2, 2, *self._size))
        tables[:, :, classes, scales] = by_cell
        return odds, tables, by_number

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
    """The log density that ``heritability_prior`` gives the log factor on a prior's variances, less the log of the noise variance, but for a constant.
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


def _prior_masses(log_odds: F64Array, step: float) -> F64Array:
    """The prior each of the variances solved at stands for, lowest first, from the log odds of the heritability there: what lies between the
    middles to its neighbours, none further below it than half a ``step``; the lowest takes all below it and the highest all above."""
    # A higher variance leaves less noise, so its odds are higher; two solves' own errors can turn that around between neighbours.
    log_odds = np.maximum.accumulate(log_odds)
    edges = np.maximum(0.5 * (log_odds[1:] + log_odds[:-1]), log_odds[1:] - 0.5 * step)
    return np.diff(np.concatenate([[0.0], [heritability_prior(edge) for edge in edges], [1.0]]))


def variance_walk(
    fitted: tuple[float, float], nothing: float, first: float, step: float, tolerance: float
) -> Generator[float, tuple[float, float] | None, dict[float, float]]:
    """The log factors on a fit's prior variances at which to solve it again: yields each and is sent the evidence there and the log odds
    of the heritability, or None where it has no fixed point, which ends that direction. ``fitted`` is the fit's own. Returns each
    one's log mass, its evidence times the prior it stands for, the fit's own (0) among them: their sum is the evidence of the prior averaged
    over its variance, to be compared with another prior's.

    It goes up from ``first`` by ``step`` until all the prior above the last one, at that one's evidence, would hold at most ``tolerance``
    of the posterior. Above a fit near no effect ``first`` lies several steps, so it comes back down until the prior below the last one would
    hold at most ``tolerance`` even at the highest evidence. Where that leads to the fit itself, it asks for ``nothing``, where no effect is
    left, and goes on below the fit, at least once since the evidence can be lower between them, until the prior below the last one would
    hold as much at either's evidence, to ``tolerance``. Little of the prior can be all of the posterior, so no step is judged by the
    prior alone."""
    solved = {0.0: fitted}

    def shares() -> tuple[F64Array, float, float]:
        evidences, log_odds = np.array([solved[at] for at in sorted(solved)]).T
        highest = float(evidences.max())
        weights = _prior_masses(log_odds, step) * np.exp(evidences - highest)
        return weights / weights.sum(), highest, float(weights.sum())

    def share(prior: float, evidence: float) -> float:
        _weights, highest, total = shares()
        return prior * float(np.exp(evidence - highest)) / total

    def at_most_below(log_odds: float) -> float:
        _weights, highest, _total = shares()
        return share(heritability_prior(log_odds), highest)

    at = first
    while (answer := (yield at)) is not None:
        solved[at] = answer
        if share(1.0 - heritability_prior(answer[1]), answer[0]) <= tolerance:
            break
        at += step
    last, at = solved.get(first), first - step
    while at > 0.5 * step and (last is None or at_most_below(last[1]) > tolerance) and (answer := (yield at)) is not None:
        solved[at] = last = answer
        at -= step
    if at_most_below(fitted[1]) > tolerance and (answer := (yield nothing)) is not None:
        none, lowest, at = answer[0], fitted, -step
        solved[nothing] = none, -np.inf
        while at > nothing and (lowest is fitted or abs(share(heritability_prior(lowest[1]), lowest[0]) - share(heritability_prior(lowest[1]), none)) > tolerance):
            if (answer := (yield at)) is None:
                break
            solved[at] = lowest = answer
            at -= step
    weights, highest, total = shares()
    with np.errstate(divide="ignore"):
        return dict(zip(sorted(solved), (highest + np.log(total) + np.log(weights)).tolist()))
