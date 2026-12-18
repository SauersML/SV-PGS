"""What a fit is averaged over when the data can't tell its prior: the overall variance, and how a variance is judged.

The evidence is often highest at no variance at all where cases are few, and nearly flat from there on, so no single value predicts well. A
trait's heritability h has a prior of its own here (``heritability_prior``), a prior on effects is judged by the heritability it expects
(``expected_heritability``), and ``variance_walk`` chooses the factors on a prior's variances at which to solve it again and weighs them."""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterator, Sequence

import numpy as np
from scipy.special import expit, logsumexp, ndtr, ndtri

from sv_pgs._typing import BoolArray, F64Array
from sv_pgs.effect_law import Nodes, OwnColumns, second_moment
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
    return _heritability(density, prior.log_variance_grid, scales, [(classes, 1.0)])


def law_heritability(law: Nodes, own: BoolArray) -> Heritability:
    """``expected_heritability`` under a law learned from samples, of the trait whose ``own`` records these are among the law's."""
    acting = np.clip(law.acting[own], _EPSILON, 1.0 - _EPSILON)  # what is less likely counts for nothing in a sum of doubles
    if not (acting.size and np.all(np.isfinite(acting))):
        raise FloatingPointError(f"no heritability is expected of {np.count_nonzero(own)} records whose chances to act aren't all numbers.")
    odds = np.log(acting) - np.log1p(-acting)
    left, part = _between(odds)
    chances = 1.0 / (1.0 + np.exp(-(odds.min() + HERITABILITY_STEP * np.arange(int(left.max()) + 2))))[:, None]
    density = np.where(law.acts, chances, 1.0 - chances) * np.exp(law.log_weight)
    return _heritability(density, law.log_variance, law.log_scale[own], [(left, 1.0 - part), (left + 1, part)])


def law_excess(law: Nodes, own: BoolArray, columns: OwnColumns | F64Array, noise: float) -> tuple[float, F64Array] | None:
    """How far the heritability that a law expects is above the middle of its prior (``heritability_prior``), in standard deviations of that, and the slope of this in the law's numbers. None where it
    isn't above. Minus half its square is the log density of a law's own prior: the upper half of the heritability's, and even below the middle, for a trait may well have no effects at all.
    ``columns``: the law's, with the records of ``own``. ``noise``: the variance that nothing explains, in the unit of the law's."""
    with np.errstate(over="ignore"):
        # h / (1 - h) is never above the mean of W / s, so mostly nothing more has to be known.
        if second_moment(law)[own].sum() <= HERITABILITY_MEDIAN_ODDS * noise:
            return None
    odds, table, by_number = law_heritability(law, own).with_slopes(-float(np.log(noise)), law.stretches[1:])
    excess = 0.5 * (odds - float(np.log(HERITABILITY_MEDIAN_ODDS)))
    if excess <= 0.0:
        return None
    acting = np.clip(law.acting[own], _EPSILON, 1.0 - _EPSILON)
    (row, down), (place, along) = _between(law.log_scale[own]), _between(np.log(acting) - np.log1p(-acting))
    of_odds, of_scale = np.zeros(own.size), np.zeros(own.size)
    by_place, by_row = np.diff(table, axis=1) / HERITABILITY_STEP, np.diff(table, axis=0) / HERITABILITY_STEP
    of_odds[own] = (1.0 - down) * by_place[row, place] + down * by_place[row + 1, place]
    of_scale[own] = (1.0 - along) * by_row[row, place] + along * by_row[row, place + 1]
    return excess, 0.5 * np.concatenate([[of_odds.sum()], by_number, of_odds @ columns, of_scale @ columns])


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
    """``expected_heritability`` of records with these log ``scales``. ``density`` [classes, nodes] over the ``grid`` of log variances; ``shares``: classes that each record is in, and how much of it."""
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
    """The heritability h that a prior expects (``expected_heritability``), by the log factor on its variances less the log of the noise variance. ``held`` [scales, classes]: how many records have
    these ``log_variances`` [scales, nodes], under each class's ``density`` [classes, nodes]."""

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

    def with_slopes(self, log_factor: float, stretches: F64Array) -> tuple[float, F64Array, F64Array]:
        """These log odds and their slopes: by how many records each of ``held`` has [scales, classes], and in numbers that move the nodes' log variances by ``stretches`` [numbers, nodes]."""
        logs = np.array([np.sum(self._held * _log_mean(-0.5 * np.logaddexp(0.0, grown), self._density)) for grown in self._grown(log_factor)])
        odds, share, left = self._shares(logs)
        # h is 1 less the weighted sum of e^logs, so all of its slopes go through these.
        pulls = -self._weights * (np.exp(logs - share) + np.exp(logs - left))
        table, by_number = np.zeros(self._held.shape), np.zeros(len(stretches))
        for pull, grown in zip(pulls, self._grown(log_factor), strict=True):
            each = -0.5 * np.logaddexp(0.0, grown)
            table += pull * _log_mean(each, self._density)
            high = np.exp(each - each.max(axis=1, keepdims=True))
            shares, falls = self._held / (high @ self._density.T), -0.5 * high * expit(grown)
            by_number += [pull * float(np.sum(shares * ((falls * own) @ self._density.T))) for own in stretches]
        return odds, table, by_number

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
    """The log density that ``heritability_prior`` gives the log factor on a prior's variances, less the log of the noise variance, but for a constant.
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
