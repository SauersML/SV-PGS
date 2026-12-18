"""What the people say about one record's effect on a yes/no trait, in four numbers a record, for the chains of its effects (``piece_chains``).

All chains of a trait write its likelihood about the same log odds eta0 of each person (``Reference``). There a person has a chance p to be a case, the weight w = p (1 - p) and the
response eta0 + (y - p) / w, and in this metric a chain is one of a measured trait with a noise of 1. But a record that few people have, or few cases, is far from the parabola that
this gives it: six cases among 20 carriers at 5 % cases are 13 nats in it, and 6.5 in truth. Given all others, an effect b has the log likelihood

    b s - K(b + B),   s = sum of x (y - p),   K(u) = min over a of the sum of log(1 + p (e^(a + u x) - 1)) - p (a + u x),

with B = (s - h) / omega what the others have moved since eta0 along the record's own genotype, h the shift of the parabola and omega = K''(0) its square. This is exact for records
that aren't linked, for perfect copies, and wherever K is a parabola. Here

    K(u) = omega / (c^2 q (1 - q)) (log(1 + q (e^(c u) - 1)) - q c u),

whose third and fourth derivative at 0 are K's own (``_shaped``), and whose slope far out is never less than s: where all carriers are cases the likelihood gets flat and doesn't rise for ever. That is K itself for a rare allele, q the chance of its carriers, for a rare disease, q the allele's share, and for a
parabola, c = 0. Where the dosages of a rare allele differ so much that no q has both derivatives, the third counts and q is 0.

The curve changes its shape within 1 / |c|, one log odd per allele for called genotypes. Where hardly a case is expected among a record's carriers that is far less than its standard error 1 / omega^1/2, and
where many more cases than expected are found the likelihood is narrower at its peak than at eta0. The unit of all distances is the smallest of the three (``in_units``). Across a node of the law that is narrow in that unit the likelihood is the parabola at u = B, and all goes in closed form: the many small
effects are there. The wide nodes are summed over points (``_points``)."""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any, NamedTuple

import numba
import numpy as np
from scipy.special import expit

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.binary_likelihood import LOGISTIC_VARIANCE, training_prevalence
from sv_pgs.compiled import compiled, launch
from sv_pgs.dual_solve import covariate_whitener
from sv_pgs.exponentials import WIDEST, exponential, growth, logarithm
from sv_pgs.piece_sweeps import _exponentials, _largest

# A node of .2 standard errors: over 48 laws and 10 records with few cases the likelihood as a parabola across it was off by at most .005 nats.
NARROW = 0.2**2
"""The variance of a node, in squared units, up to which the likelihood is a parabola across it."""

# Even points one deviation apart sum a normal density to 1e-8; .3 of the size leaves room for the likelihood beside it, and .15 around zero lies below the
# narrowest wide node.
_CLOSE, _INNER = 0.3, 0.5
"""How far a point is from the next: ``_CLOSE`` of its size, or of ``_INNER`` around zero, and one unit at most. A sum over a normal density at even points one of its deviations apart is right to 1e-8, and a
likelihood has no peak narrower than a unit."""

# A normal law has 6e-7 of its mass beyond five deviations; ten standard errors past the best effect a likelihood is e^-50 of its peak, or flat.
DEVIATIONS, BEYOND = 5.0, 10.0
"""The points go out to so many deviations of the widest node, and further where the likelihood pulls an effect out (``_end``). ``BEYOND`` so many units past the best effect of any record no likelihood has a peak, and they are further apart again."""

# Steps of a fourth-order rule between two points: their error is far below what the sums over the points are off by.
_PARTS = 8
"""The steps of Runge and Kutta's fourth order from one point to the next."""

# The curve differs from the one at the bound by less than 1e-4 of itself within 30 standard errors, and a smaller c would lose digits of single precision.
_FLATTEST, _RAREST = 1e-3, 1e-6
"""The least c, per standard error, and the least q. Below them K is what it is at them to single precision."""


class Reference(NamedTuple):
    """The log odds that a trait's likelihood is written about, by person: the ``predictor``, the ``chance`` there, the ``weights``, the likelihood's slope ``pull``, and F with F F' = (C'WC)^+.
    People who don't count have weights of 0."""

    predictor: F64Array
    chance: F64Array
    weights: F64Array
    pull: F64Array
    factor: F64Array

    def residuals(self, covariates: F64Array, predictors: F64Array) -> F64Array:
        """W^1/2 (z - eta - C g) of chains with these ``predictors`` eta [chains, people], g the covariates' best coefficients beside them. Those of an eta of 0 are what is left without any effect."""
        slopes, root = self.weights * (self.predictor - predictors) + self.pull, np.sqrt(self.weights)
        slopes -= self.weights * (slopes @ covariates @ self.factor @ self.factor.T @ covariates.T)
        return np.divide(slopes, root, out=np.zeros_like(slopes), where=root > 0.0)

    def predictors(self, residuals: F64Array) -> F64Array:
        """The way back: the log odds of chains that have these ``residuals``, the covariates' best part in them."""
        left = self.pull - np.sqrt(self.weights) * residuals
        return self.predictor + np.divide(left, self.weights, out=np.zeros_like(left), where=self.weights > 0.0)

    def coefficients(self, covariates: F64Array, score: F64Array) -> F64Array:
        """The covariates' best coefficients in this metric beside a ``score`` of everybody."""
        return self.factor @ (self.factor.T @ (covariates.T @ (self.weights * (self.predictor - score) + self.pull)))


def _weak_prior(labels: F64Array) -> tuple[float, float]:
    """Where the weak prior of ``binary_likelihood`` has the log odds of these people, and its weight for each."""
    prevalence = training_prevalence(labels)
    return float(np.log(prevalence) - np.log1p(-prevalence)), 1.0 / (labels.size * LOGISTIC_VARIANCE)


def about(labels: F64Array, covariates: F64Array, score: F64Array, training: BoolArray) -> Reference:
    """The ``score`` with the best coefficients of the ``covariates`` beside it, the intercept among them, under the likelihood of ``binary_likelihood``: its weak prior keeps them finite where the covariates
    separate the cases."""
    own, columns = labels[training], covariates[training]
    (level, weak), signs = _weak_prior(own), 2.0 * own - 1.0

    def height(predictor: F64Array) -> float:
        return -float(np.logaddexp(0.0, -signs * predictor).sum() + 0.5 * weak * np.square(predictor - level).sum())

    predictor = score[training] - score[training].mean() + level
    while True:
        away = expit(-signs * predictor)  # the chance of the label that a person doesn't have
        weights, pull = away * (1.0 - away) + weak, signs * away - weak * (predictor - level)
        factor = np.asarray(covariate_whitener(np, np.sqrt(weights)[:, None] * columns), dtype=np.float64)
        along = factor.T @ (columns.T @ pull)
        if along @ along <= np.finfo(np.float64).eps * own.size:  # twice what a whole step gains, in nats
            break
        step, here = columns @ (factor @ along), height(predictor)
        while height(predictor + step) < here * (1.0 + np.finfo(np.float64).eps * own.size):
            step *= 0.5
        predictor = predictor + step
    found = np.zeros((len(Reference._fields) - 1, labels.size))
    found[:, training] = predictor, np.where(own > 0.0, 1.0 - away, away), weights, pull
    return Reference(*found, factor)


_PEOPLE = 1 << 10
"""The people are added up in runs of so many and then the runs in their order, so the sums are the same on any number of processors."""

_LEFT = 1e-5
"""The covariates' coefficients are the best where a step that takes them there has less than this to win, in nats. The step is made, and its gain counted."""


@compiled(parallel=True, nogil=True, error_model="numpy")
def _height(signs, covariates, without, odds, grown, coefficients, level, weak, slope, curve):
    """The log likelihood, with its weak prior, where the ``odds`` have moved by ``grown`` times their distance from those ``without`` any effect and by ``covariates`` @ ``coefficients``. ``slope`` and
    ``curve`` take its slope over the coefficients and minus its second derivative. People of no sign don't count."""
    count, runs = coefficients.size, (signs.size + _PEOPLE - 1) // _PEOPLE
    heights, slopes, curves = np.zeros(runs), np.zeros((runs, count)), np.zeros((runs, count, count))
    for run in numba.prange(runs):
        height, own_slope, own_curve = 0.0, slopes[run], curves[run]
        for person in range(run * _PEOPLE, min((run + 1) * _PEOPLE, signs.size)):
            if signs[person] == 0.0:
                continue
            row, at = covariates[person], odds[person] + grown * (odds[person] - without[person])
            for own in range(count):
                at += row[own] * coefficients[own]
            along, beyond = signs[person] * at, at - level
            fall = np.exp(-abs(along))
            away = fall / (1.0 + fall) if along > 0.0 else 1.0 / (1.0 + fall)  # the chance of the label that the person doesn't have
            height -= np.log1p(fall) + max(-along, 0.0) + 0.5 * weak * beyond * beyond
            pull, weight = signs[person] * away - weak * beyond, away * (1.0 - away) + weak
            for own in range(count):
                own_slope[own] += pull * row[own]
                part = weight * row[own]
                for other in range(own + 1):
                    own_curve[own, other] += part * row[other]
        heights[run] = height
    slope[:] = 0.0
    curve[:] = 0.0
    for run in range(runs):
        slope += slopes[run]
        curve += curves[run]
    for own in range(count):
        for other in range(own):
            curve[other, own] = curve[own, other]
    return heights.sum()


class Grown:
    """The log likelihood of a yes/no trait's people as a chain's effects are all multiplied by e^x, less that at x = 0, for any x that it is asked for. Their log odds move along a line, but the covariates'
    coefficients, the constant among them, are the best at every x. A chain's odds lie about those of the reference with a spread V. With a constant that stays, a chance would grow by e^(V/2) on average, and
    with few cases the size would pay for that."""

    def __init__(self, signs: F64Array, covariates: F64Array, factor: F64Array, without: F64Array, odds: F64Array, level: float, weak: float) -> None:
        self._people, self._weak, self._factor = (signs, covariates, without, odds), (level, weak), factor
        self._moved = np.zeros(factor.shape[1])
        self._here = self._best(0.0)

    def __call__(self, log_factor: float) -> float:
        return self._best(float(np.expm1(log_factor))) - self._here

    @property
    def beside(self) -> F64Array:
        """How far the best coefficients at the x last asked for lie from those that the reference gives the chain there."""
        return self._factor @ self._moved

    def _best(self, grown: float) -> float:
        """The height with the best coefficients, which are looked for from the last ones."""
        slope, curve = np.empty(self._moved.size), np.empty((self._moved.size, self._moved.size))

        def height(moved: F64Array) -> float:
            return launch(_height, *self._people, grown, moved, *self._weak, slope, curve)

        here = height(self._moved)
        while True:
            step = np.linalg.solve(curve, slope)
            gain = 0.5 * float(slope @ step)
            if not gain > _LEFT:  # also where nothing is finite, which the draw then says
                self._moved = self._moved + step
                return here + gain
            while (there := height(self._moved + step)) < here:
                step *= 0.5
            self._moved, here = self._moved + step, there


def as_they_grow(labels: F64Array, covariates: F64Array, reference: Reference, without: F64Array, odds: F64Array) -> Iterator[Grown]:
    """``Grown`` of each of the chains with these ``odds`` [chains, people]. ``without``: the log odds of a chain that has no effects. Both have the covariates' best part in the ``reference``'s metric."""
    counted, factor = reference.weights > 0.0, reference.factor[:, np.any(reference.factor != 0.0, axis=0)]
    signs, (level, weak) = np.where(counted, 2.0 * np.where(counted, labels, 0.0) - 1.0, 0.0), _weak_prior(labels[counted])
    whitened = np.ascontiguousarray(covariates @ factor)
    return (Grown(signs, whitened, factor, without, own, level, weak) for own in odds)


class Terms(NamedTuple):
    """Of each record or member: ``square`` omega per standard deviation, and in standard errors ``pull`` s, ``bend`` c and ``share`` q."""

    square: F64Array
    pull: F64Array
    bend: F64Array
    share: F64Array

    def of(self, record: I64Array, sign: F64Array) -> Terms:
        """Those of members, each a ``record`` or its negation."""
        return Terms(self.square[record], self.pull[record] * sign, self.bend[record] * sign, self.share[record])


def _shaped(powers: F64Array, square: F64Array, pull: F64Array, scales: F64Array) -> tuple[F64Array, F64Array]:
    """``bend`` and ``share`` from ``powers`` [5, records, 3], the sums over the people of a record's code to the power 0 to 4, counted from any origin, times w, w (1 - 2 p) and
    w (1 - 6 p (1 - p)). The constant is fitted anew at every effect. With the share r of the ``square`` that all covariates leave, K(u) is K0(r u) / r, K0 that of the constant alone: its curvature is
    the ``square``, and far out its slope is K0's, since the score isn't shared with them. Where people's chances differ much, the curve with both derivatives can still end in a slope below the score, which
    the exact one never does. Then the score takes the place of the fourth derivative."""
    none, first, second, third, fourth = powers
    middle = (first[:, 0] / none[:, 0])[:, None]
    squares = second - 2.0 * middle * first + middle**2 * none
    cubes = third - 3.0 * middle * second + 3.0 * middle**2 * first - middle**3 * none
    fourths = fourth - 4.0 * middle * third + 6.0 * middle**2 * second - 4.0 * middle**3 * first + middle**4 * none
    there = (square > 0.0) & (squares[:, 0] > 0.0)
    whole, unit = np.where(there, squares[:, 0], 1.0), scales * np.sqrt(np.where(there, square, 1.0))
    # From here on per standard error: r / unit is unit / whole.
    lean, peak = cubes[:, 1] / whole * unit / whole, (fourths[:, 2] - 3.0 * np.square(squares[:, 1]) / none[:, 0]) / whole * np.square(unit / whole)
    size = np.abs(lean)
    steep = np.sqrt(np.maximum(np.maximum(3.0 * lean**2 - 2.0 * peak, lean**2), _FLATTEST**2))
    share = 0.5 * (1.0 - size / steep)
    # The slope's ends are 1 / (steep share) towards the bend and 1 / (steep (1 - share)) away from it.
    most, towards = 1.0 / np.maximum(np.abs(pull), np.finfo(np.float64).tiny), (pull < 0.0) == (lean < 0.0)
    short = steep * np.where(towards, share, 1.0 - share) > most
    steep = np.where(short, np.where(towards, size + 2.0 * most, np.maximum(2.0 * most - size, most)), steep)
    share = np.where(short, np.where(towards, most / steep, 1.0 - most / steep), share)
    return np.where(there, np.where(lean < 0.0, -steep, steep), _FLATTEST), np.where(there, np.clip(share, _RAREST, 0.5), 0.5)


class Asked(NamedTuple):
    """What the codes are multiplied by for the terms about a reference: ``linear`` [people, columns], with the sums ``whole``, and ``curved``, its first three columns; and the reference's ``factor``."""

    linear: F64Array
    whole: F64Array
    curved: F64Array
    factor: F64Array

    @classmethod
    def about(cls, reference: Reference, covariates: F64Array) -> Asked:
        weights, spread = reference.weights, reference.chance * (1.0 - reference.chance)
        # The fourth derivative of log(1 + e^x) is p (1 - p) (1 - 6 p (1 - p)).
        curved = np.column_stack([weights, weights * (1.0 - 2.0 * reference.chance), weights * (1.0 - 6.0 * spread)])
        linear = np.column_stack([curved, reference.pull, weights[:, None] * covariates])
        return cls(linear, linear.sum(axis=0), curved, reference.factor)


def terms_of(codes: Any, asked: Asked) -> Terms:
    """The terms of the records of ``codes`` (``SharedRows``). A record that doesn't vary beside the covariates among a trait's people has none at all: what rounding leaves of its products must not be
    divided by a standard error."""
    linear, whole, curved, factor = asked
    first, shift = codes.back_powers(linear, 1), codes.shift
    # The third and fourth power of the codes, for the third and fourth derivative.
    powers = np.stack([np.broadcast_to(whole[:3], (first.shape[0], 3)), first[:, :3], *(codes.back_powers(curved, power) for power in (2, 3, 4))])
    products = (first[:, 3:] + shift[:, None] * whole[3:]) / codes.scales[:, None]
    plain = (powers[2, :, 0] + shift * (2.0 * powers[1, :, 0] + shift * whole[0])) / np.square(codes.scales)
    square = plain - np.square(products[:, 1:] @ factor).sum(axis=1)
    square[square <= codes.samples * np.finfo(np.float64).eps * plain] = 0.0
    pull = np.divide(products[:, 0], np.sqrt(square), out=np.zeros(square.size), where=square > 0.0)
    return Terms(square, pull, *_shaped(powers, square, pull, codes.scales))


CURVE = ("pull", "bend", "share", "square")
"""A member's terms in its unit (``in_units``), and the square omega of the unit, at most 1."""


@compiled(nogil=True, error_model="numpy")
def _lost(far, bend, share, square):
    """K at ``far`` units from the reference."""
    along = bend * far
    over = max(along - np.float64(WIDEST), 0.0)
    return square * (np.log1p(share * np.expm1(along - over)) + over - share * along) / (bend * bend * share * (1.0 - share))


@compiled(nogil=True, error_model="numpy")
def _leaning(far, bend, share, square):
    """K's slope and curvature there."""
    growth = np.expm1(min(bend * far, np.float64(WIDEST)))
    whole = 1.0 + share * growth
    return square * growth / (bend * whole), square * (1.0 + growth) / (whole * whole)


@compiled(nogil=True, error_model="numpy")
def _peak(pull, bend, share, square):
    """Where K's slope is the ``pull``. With cases or controls alone among the carriers that is nowhere: then where the likelihood gets flat, at one expected control or case."""
    left, even, whole = square - share * bend * pull, (1.0 - share) / share, square / (bend * bend * share * (1.0 - share))
    growth = 1.0 + bend * pull / left if left > 0.0 else np.inf
    return np.log(min(max(growth, min(1.0, even / whole)), max(1.0, even * whole))) / bend


@compiled(nogil=True, error_model="numpy")
def _gain(shift, peak, pull, bend, share, square):
    """What the likelihood wins from no effect to its ``peak``."""
    return pull * (peak - shift) - _lost(peak, bend, share, square) + _lost(shift, bend, share, square)


@compiled(nogil=True, error_model="numpy")
def _end(gain, variance):
    """How far out a node of this ``variance`` has effects that count: where its density has lost what the likelihood can ``gain``, and what ``DEVIATIONS`` cost."""
    return np.sqrt((DEVIATIONS * DEVIATIONS + 2.0 * max(gain, 0.0)) * variance)


@compiled(nogil=True, error_model="numpy")
def in_units(terms, curve):
    """The ``CURVE`` [4, members] of members with these ``terms`` [``Terms`` but the square, members], in standard errors. In a unit neither c nor the likelihood's curvature at its peak is above 1."""
    for j in range(terms.shape[1]):
        pull, bend, share = np.float64(terms[0, j]), np.float64(terms[1, j]), np.float64(terms[2, j])
        within = max(1.0, abs(bend), np.sqrt(_leaning(_peak(pull, bend, share, 1.0), bend, share, 1.0)[1]))
        curve[0, j], curve[1, j], curve[2, j], curve[3, j] = pull / within, bend / within, share, 1.0 / (within * within)


@compiled(nogil=True, error_model="numpy")
def _scale(bend, share, square):
    """What ``_lost`` is times, in single precision."""
    bend, share = np.float64(bend), np.float64(share)
    return np.float32(np.float64(square) / (bend * bend * share * (1.0 - share)))


@compiled(nogil=True, error_model="numpy", fastmath={"contract"})
def _lost_over(along, share):
    """``_lost`` over its ``_scale`` in single precision, where c times the way from the reference is ``along``."""
    within = WIDEST if along > WIDEST else along
    return (logarithm(share * growth(within)) + (along - within)) - share * along


@compiled(nogil=True, error_model="numpy", fastmath={"contract"})
def _heights(far, shift, pull, bend, share, square, heights):
    """The log likelihood of an effect at each of the points ``far``, but for what is the same at all: ``_lost`` in single precision."""
    scale = _scale(bend, share, square)
    for p in range(far.shape[0]):
        heights[p] = far[p] * pull - scale * _lost_over(bend * (far[p] + shift), share)


_TRADED = 16
"""The log likelihoods of a trade, six for each of its two effects, filled up to whole lanes."""


@compiled(nogil=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _traded(curve_j, curve_i, shift_j, shift_i, link_j, link_i, far_j, far_i, new_j, new_i, along, share, times):
    """What two linked effects' log likelihood gains where they go from ``far_j`` and ``far_i`` to ``new_j`` and ``new_i``, each in its own unit: one first and then the other, the mean of the two orders. The ``shift`` of
    each is without the other, which adds its effect times the ``link`` of the one it shifts. ``along``, ``share`` and ``times`` [``_TRADED``] are filled here."""
    along[:], share[:], times[:] = np.float32(0.0), np.float32(0.5), np.float32(0.0)
    of = 0
    for curve, shift, link, far, new, beside, besides in ((curve_j, shift_j, link_j, far_j, new_j, far_i, new_i), (curve_i, shift_i, link_i, far_i, new_i, far_j, new_j)):
        held, now, half = shift + link * beside, shift + link * besides, np.float32(0.5) * _scale(curve[1], curve[2], curve[3])
        for at, sign in ((shift + far, 1.0), (shift + new, -1.0), (now, 1.0), (now + new, -1.0), (held, -1.0), (held + far, 1.0)):
            along[of], share[of], times[of] = curve[1] * at, curve[2], np.float32(sign) * half
            of += 1
    found = np.float32(0.0)
    for p in range(_TRADED):
        found += times[p] * _lost_over(along[p], share[p])
    return (new_j - far_j) * curve_j[0] + (new_i - far_i) * curve_i[0] + np.float64(found)


@compiled(nogil=True, error_model="numpy")
def _apart(far, reach):
    """The way from a point to the next."""
    beyond = _CLOSE * max(far - reach, 0.0)
    return 1.0 / np.sqrt(1.0 / (_CLOSE * _CLOSE * (_INNER * _INNER + far * far)) + 1.0 / (1.0 + beyond * beyond))


@compiled(nogil=True, error_model="numpy")
def _points(reach, end):
    """The points from 0 to ``end`` at least, and how far they are apart: even steps along a smooth scale, on which a sum over them is as good as an integral. ``reach``: beyond it no likelihood has a peak."""
    far, count = np.empty(2), 1
    far[0] = 0.0
    while far[count - 1] < end:
        at = far[count - 1]
        for _part in range(_PARTS):
            first = _apart(at, reach)
            second = _apart(at + 0.5 * first / _PARTS, reach)
            third = _apart(at + 0.5 * second / _PARTS, reach)
            fourth = _apart(at + third / _PARTS, reach)
            # The weights of the classical Runge-Kutta rule.
            at += (first + 2.0 * second + 2.0 * third + fourth) / (6.0 * _PARTS)
        if count == far.shape[0]:
            longer = np.empty(2 * count)
            longer[:count] = far
            far = longer
        far[count] = at
        count += 1
    apart = np.empty(count)
    for p in range(count):
        apart[p] = _apart(far[p], reach)
    return far[:count], apart


@compiled(nogil=True, error_model="numpy")
def _wide_masses(far, apart, half, log_weight, variance, rates, stretches, mass, slopes):
    """The log ``mass`` of a record's wide nodes at each of its points, -``half`` to ``half``, and the ``slopes`` of these logarithms in the numbers that the law is made of [numbers, points]."""
    wide = np.flatnonzero(variance > NARROW)
    level, chances, powers = np.empty(wide.shape[0]), np.empty(wide.shape[0]), np.empty(wide.shape[0])
    for m in range(wide.shape[0]):
        level[m] = log_weight[wide[m]] - 0.5 * np.log(2.0 * np.pi * variance[wide[m]])
    for p in range(half + 1):
        for m in range(wide.shape[0]):
            chances[m] = level[m] - 0.5 * far[p] * far[p] / variance[wide[m]]
        top = _largest(chances)
        for m in range(wide.shape[0]):
            chances[m] -= top
        _exponentials(chances, powers)
        total = chances.sum()
        mass[half - p] = mass[half + p] = np.float32(top + np.log(total * apart[p]))
        for number in range(rates.shape[0]):
            found = 0.0
            for m in range(wide.shape[0]):
                found += chances[m] * (rates[number, wide[m]] + 0.5 * stretches[number, wide[m]] * (far[p] * far[p] / variance[wide[m]] - 1.0))
            slopes[number, half - p] = slopes[number, half + p] = np.float32(found / total)


@compiled(nogil=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _law_at(far, node, law, chances):
    """The log density of a record's ``law`` (``visits.Likelihoods``) at an effect under one ``node``, or, below 0, under all wide ones together. None of them: -inf. ``chances`` [nodes] is filled here."""
    half = 0.5 * far * far
    if node >= 0:
        return law[2, node] - half / law[1, node]
    for m in range(chances.shape[0]):
        chances[m] = np.float32(law[2, m] - half / law[1, m] if law[1, m] > NARROW else -np.inf)
    top, total = _largest(chances), np.float32(0.0)
    if top == -np.inf:
        return -np.inf
    for m in range(chances.shape[0]):
        total += exponential(chances[m] - top)
    return np.float64(top) + np.log(np.float64(total))
