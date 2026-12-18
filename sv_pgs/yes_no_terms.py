"""What the people say about one record's effect on a yes/no trait, in a few numbers a record, for the chains of its effects (``piece_chains``).

All chains of a trait write its likelihood about the same log odds eta0 of each person (``Reference``). There a person has a chance p to be a case, the weight w = p (1 - p) and the
response eta0 + (y - p) / w, and in this metric a chain is one of a measured trait with a noise of 1. But a record that few people have, or few cases, is far from the parabola that
this gives it: six cases among 20 carriers at 5 % cases are 13 nats in it, and 6.5 in truth. Given all others, an effect b has the log likelihood

    b s - K(b + B),   s = sum of x (y - p),   K(u) = min over a of the sum of log(1 + p (e^(a + u x) - 1)) - p (a + u x),

a the covariates' part, with B = (s - h) / omega what the others have moved since eta0 along the record's own genotype, h the shift of the parabola and omega = K''(0) its square. This is exact for records
that aren't linked, for perfect copies, and wherever K is a parabola. Here

    K(u) = sum over up to three groups of n (log(1 + q (e^(c u) - 1)) - q c u),

the likelihood of groups of n people each with one chance q, who all have the genotype c. For the carriers of a rare allele that is K itself: the groups are those of a Gauss rule of their
chances, which has the numbers of people and the first five powers of the chances, so K has the slopes that it ends in and does not rise where all carriers are cases. For a common allele the covariates, the constant
among them, follow the effect. Then the third and the fourth derivative at 0 tell most, and c and a common shift of the chances q give K's own (``_curve_of``).

The curve changes its shape within 1 / |c|, one log odd per allele for called genotypes. Where hardly a case is expected among a record's carriers that is far less than its standard error 1 / omega^1/2, and
where many more cases than expected are found the likelihood is narrower at its peak than at eta0. The unit of all distances is the smallest of the three (``in_units``). Across a node of the law that is narrow in that unit the likelihood is the parabola at u = B, whose
effects are there. The wide nodes are summed over points (``_points``)."""
from __future__ import annotations

from typing import Any, NamedTuple

import numba
import numpy as np
from scipy.special import expit

from sv_pgs._typing import BoolArray, F32Array, F64Array, I64Array
from sv_pgs.binary_likelihood import LOGISTIC_VARIANCE, training_prevalence
from sv_pgs.compiled import compiled, launch
from sv_pgs.dosage_store import CODES_PER_DOSAGE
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
"""The least c, per standard error, and the least q and 1 - q. Below them K is what it is at them to single precision."""

_ROUNDED, _FOUND = 1e-6, 1e-12
"""What a sum in single precision, and the solution of an equation in double, can be off by, as a part of it."""

_ALIKE = 0.001
"""Up to this variance of 1 - 2 p, by the carriers' parts of the curvature, one chance stands for all of them."""

_PEOPLE, _TOGETHER = 1024, 64
"""The people whose genotypes beside the covariates are held at once, in a core's first cache, and the records whose codes are."""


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


def about(labels: F64Array, covariates: F64Array, score: F64Array, training: BoolArray) -> Reference:
    """The ``score`` with the best coefficients of the ``covariates`` beside it, the intercept among them, under the likelihood of ``binary_likelihood``: its weak prior keeps them finite where the covariates
    separate the cases."""
    own, columns = labels[training], covariates[training]
    prevalence, weak = training_prevalence(own), 1.0 / (own.size * LOGISTIC_VARIANCE)
    level, signs = np.log(prevalence) - np.log1p(-prevalence), 2.0 * own - 1.0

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


GROUPS = 3
"""The most groups of people with one chance each."""

CURVE = ("pull", "bend", *(f"share {group}" for group in range(GROUPS)), *(f"size {group}" for group in range(GROUPS)), "square")
"""A likelihood's numbers in a unit of its record: s, c, each group's q and n, 0 people in a group that there isn't, and the square omega of the unit."""

SQUARE = CURVE.index("square")


class Terms(NamedTuple):
    """Of each record or member: ``square`` omega per standard deviation, and in ``own`` [``CURVE`` but the square, records] the others in standard errors."""

    square: F64Array
    own: F64Array

    def of(self, record: I64Array, sign: F64Array) -> Terms:
        """Those of members, each a ``record`` or its negation."""
        own = self.own[:, record]
        own[:2] *= sign
        return Terms(self.square[record], own)


@compiled(nogil=True, error_model="numpy")
def _groups(powers, chance, size):
    """The nodes and the weights of the Gauss rule for people's chances, of whom ``powers`` has the weighed number and the sums of the powers of their chances up to the fifth."""
    chance[:], size[:] = 0.0, 0.0
    people, mean = powers[0], powers[1] / powers[0]
    chance[0], size[0] = mean, people
    second, third, fourth, fifth = powers[2] / people / mean**2, powers[3] / people / mean**3, powers[4] / people / mean**4, powers[5] / people / mean**5
    # The chances' powers about the mean, in units of it.
    two, three, four = second - 1.0, third - 3.0 * second + 2.0, fourth - 4.0 * third + 6.0 * second - 3.0
    five = fifth - 5.0 * fourth + 10.0 * third - 10.0 * second + 4.0
    if two <= _ROUNDED * second:
        return
    steps, lean = np.zeros((GROUPS, GROUPS)), three / two
    steps[0, 1] = steps[1, 0] = np.sqrt(two)
    steps[1, 1] = lean
    left = four - lean * three - two * two
    if left > _ROUNDED * fourth:
        steps[1, 2] = steps[2, 1] = np.sqrt(left / two)
        steps[2, 2] = (five - 2.0 * lean * four + (lean * lean - 2.0 * two) * three + 2.0 * lean * two * two) / left
    places, axes = np.linalg.eigh(steps)
    for group in range(GROUPS):
        chance[group], size[group] = min(max(mean * (1.0 + places[group]), 0.0), 1.0), people * axes[0, group] ** 2


@compiled(nogil=True, error_model="numpy")
def _curve_of(pull, lean, peak, usual, powers, own):
    """``own`` (``Terms``) of a record with this ``pull``. ``lean`` and ``peak``: the third and the fourth derivative of its K at 0. ``powers``: the sums of y^2 p^k, k from 0 to 5, y the genotype beside the covariates.
    ``usual``: the mean genotype of its carriers. All in standard errors.

    With shares v of the curvature a group's level is t = 1 - 2 q, and the derivatives are c M and c^2 (3 (M^2 + V) - 1) / 2 for the levels' mean M and variance V. So c^2 (1 - 3 V) is 3 ``lean``^2 - 2 ``peak``,
    which says nothing of c where V is a third. There c is the carriers' genotype, which it is anyway for a rare allele; with one group it is what the derivatives say."""
    chance, size, shares, levels = np.empty(GROUPS), np.empty(GROUPS), np.zeros(GROUPS), np.zeros(GROUPS)
    _groups(powers, chance, size)
    whole = 0.0
    for group in range(GROUPS):
        shares[group], levels[group] = size[group] * chance[group] * (1.0 - chance[group]), 1.0 - 2.0 * chance[group]
        whole += shares[group]
    middle = spread = 0.0
    for group in range(GROUPS):
        shares[group] /= whole
        middle += shares[group] * levels[group]
    for group in range(GROUPS):
        spread += shares[group] * (levels[group] - middle) ** 2
    if spread < _ALIKE:
        shares[:], levels[:], spread = 0.0, middle, 0.0
        shares[0] = 1.0
    lowest, highest = 0.0, 0.0
    for group in range(GROUPS):
        if shares[group] > 0.0:
            lowest, highest = min(lowest, levels[group] - middle), max(highest, levels[group] - middle)
    known = 1.0 - 3.0 * spread
    bend = np.sqrt(max((known * (3.0 * lean * lean - 2.0 * peak) + spread * usual * usual) / (known * known + spread), lean * lean, _FLATTEST * _FLATTEST))
    # No level is beyond 1. If the third derivative asks for one, c is larger.
    towards = lean if usual > 0.0 else -lean
    if towards > bend * (1.0 - highest) > 0.0:
        bend = towards / (1.0 - highest)
    elif -towards > bend * (1.0 + lowest) > 0.0:
        bend = -towards / (1.0 + lowest)
    middle = min(max(towards / bend, -1.0 - lowest), 1.0 - highest) - middle
    end = 0.0
    for group in range(GROUPS):
        chance[group] = min(max(0.5 * (1.0 - levels[group] - middle), _RAREST), 1.0 - _RAREST)
        # The people of a group for a c of 1, and the slope that all of them have far out on the side of the pull.
        size[group] = shares[group] / (chance[group] * (1.0 - chance[group]))
        end += size[group] * (1.0 - chance[group] if (pull > 0.0) == (usual > 0.0) else chance[group])
    if abs(pull) * bend > end:
        bend = end / abs(pull)
    own[0], own[1] = pull, bend if usual > 0.0 else -bend
    for group in range(GROUPS):
        own[2 + group], own[2 + GROUPS + group] = chance[group], size[group] / (bend * bend)


class Asked(NamedTuple):
    """What the codes are multiplied by for the terms about a reference: ``linear`` [people, columns], the weights, the slopes and the weighed covariates, with the sums ``whole``; the reference's ``factor``; and in single precision,
    0 for people who don't count, ``people`` [4, people], each one's chance p, w, w (1 - 2 p) and w (1 - 6 w), and ``design`` [covariates, people], the covariates, orthonormal in the weights."""

    linear: F64Array
    whole: F64Array
    factor: F64Array
    people: F32Array
    design: F32Array

    @classmethod
    def about(cls, reference: Reference, covariates: F64Array) -> Asked:
        weights, chance = reference.weights, reference.chance
        spread = chance * (1.0 - chance)
        linear, design = np.column_stack([weights, reference.pull, weights[:, None] * covariates]), np.ascontiguousarray((covariates @ reference.factor).T, dtype=np.float32)
        people = np.stack([chance, spread, spread * (1.0 - 2.0 * chance), spread * (1.0 - 6.0 * spread)]).astype(np.float32)
        return cls(linear, linear.sum(axis=0), reference.factor, people, design * (weights > 0.0))


@compiled(parallel=True, nogil=True, error_model="numpy", fastmath={"contract", "reassoc", "nsz"})
def _curves(codes, means, scales, square, pull, slopes, told, design, own):
    """``own`` (``Terms``) of each record of the signed ``codes`` [records, people], whose genotypes have the ``slopes`` [records, covariates] on the ``design``.

    With y the genotype beside the covariates, d a person's of the design, the third derivative of K is the sum of w (1 - 2 p) y^3, and the fourth that of w (1 - 6 w) y^4 less 3 times the square of the sums of
    w (1 - 2 p) y^2 d: so much the covariates' part follows."""
    people, wide = codes.shape[1], design.shape[0]
    for record in numba.prange(codes.shape[0]):
        if square[record] <= 0.0:
            continue
        rest, leaning, sums, along = np.empty(_PEOPLE, np.float32), np.empty(_PEOPLE, np.float32), np.zeros(10), np.zeros(wide)
        # The carriers are those of the rarer allele.
        without = np.float32(-CODES_PER_DOSAGE if means[record] <= 0.0 else CODES_PER_DOSAGE)
        scale, start = np.float32(1.0 / scales[record]), np.float32(np.float64(without) - means[record])
        for first in range(0, people, _PEOPLE):
            here = slice(first, min(first + _PEOPLE, people))
            code, chance, weight, lean, peak = codes[record, here], told[0, here], told[1, here], told[2, here], told[3, here]
            s0 = s1 = s2 = s3 = s4 = s5 = third = fourth = squares = cubes = np.float32(0.0)
            for i in range(code.shape[0]):
                risen = np.float32(code[i]) - without
                rest[i] = (risen + start) * scale
                weighed = weight[i] * (risen * risen)
                squares += weighed
                cubes += weighed * risen
            for column in range(wide):
                slope, values = np.float32(slopes[record, column]), design[column, here]
                for i in range(code.shape[0]):
                    rest[i] -= slope * values[i]
            for i in range(code.shape[0]):
                y, p = rest[i], chance[i]
                none = y * y if p > 0.0 else np.float32(0.0)
                leaning[i] = none * lean[i]
                third += y * leaning[i]
                fourth += none * none * peak[i]
                s0 += none
                none *= p
                s1 += none
                none *= p
                s2 += none
                none *= p
                s3 += none
                none *= p
                s4 += none
                s5 += none * p
            for number, value in enumerate((s0, s1, s2, s3, s4, s5, third, fourth, squares, cubes)):
                sums[number] += value
            for column in range(wide):
                found, values = np.float32(0.0), design[column, here]
                for i in range(code.shape[0]):
                    found += leaning[i] * values[i]
                along[column] += found
        whole, follows = square[record], 0.0
        for column in range(wide):
            follows += along[column] * along[column]
        root = np.sqrt(whole)
        _curve_of(pull[record], sums[6] / (whole * root), (sums[7] - 3.0 * follows) / (whole * whole), sums[9] / sums[8] / (scales[record] * root), sums[:6], own[:, record])


def terms_of(codes: Any, asked: Asked) -> Terms:
    """The terms of the records of ``codes`` (``SharedRows``). A record that doesn't vary beside the covariates among a trait's people has none at all: what rounding leaves of its products must not be
    divided by a standard error."""
    linear, whole, factor, people, design = asked
    first, shift = codes.back_powers(linear, 1), codes.shift
    products = (first[:, 1:] + shift[:, None] * whole[1:]) / codes.scales[:, None]
    plain = (codes.back_powers(linear[:, :1], 2)[:, 0] + shift * (2.0 * first[:, 0] + shift * whole[0])) / np.square(codes.scales)
    slopes = products[:, 1:] @ factor
    square = plain - np.square(slopes).sum(axis=1)
    square[square <= codes.samples * np.finfo(np.float64).eps * plain] = 0.0
    pull = np.divide(products[:, 0], np.sqrt(square), out=np.zeros(square.size), where=square > 0.0)
    own = np.zeros((len(CURVE) - 1, square.size))
    own[1], own[2], own[2 + GROUPS] = _FLATTEST, 0.5, 4.0 / _FLATTEST**2  # a parabola
    for start in range(0, square.size, _TOGETHER):
        here = slice(start, start + _TOGETHER)
        launch(_curves, codes.packed.signed(codes.place[here]), codes.means[here], codes.scales[here], square[here], pull[here], slopes[here], people, design, own[:, here])
    return Terms(square, own)


@compiled(nogil=True, error_model="numpy")
def _lost(far, curve):
    """K at ``far`` from the reference."""
    along, found = curve[1] * far, 0.0
    over = max(along - np.float64(WIDEST), 0.0)
    growth = np.expm1(along - over)
    for group in range(GROUPS):
        share, size = curve[2 + group], curve[2 + GROUPS + group]
        if size > 0.0:
            found += size * (np.log1p(share * growth) + over - share * along)
    return found


@compiled(nogil=True, error_model="numpy")
def _leaning(far, curve):
    """K's slope and curvature there."""
    bend, slope, curvature = curve[1], 0.0, 0.0
    growth = np.expm1(min(bend * far, np.float64(WIDEST)))
    for group in range(GROUPS):
        share, size = curve[2 + group], curve[2 + GROUPS + group]
        if size > 0.0:
            inside, whole = size * share * (1.0 - share), 1.0 + share * growth
            slope += inside * growth / whole
            curvature += inside * (1.0 + growth) / (whole * whole)
    return bend * slope, bend * bend * curvature


@compiled(nogil=True, error_model="numpy")
def _peak(curve):
    """Where K's slope is the pull: there as many cases are expected as there are. With cases or controls alone among the carriers that is nowhere: then where the likelihood gets flat, at one expected control or case."""
    bend, people, cases, low, high = curve[1], 0.0, 0.0, np.inf, -np.inf
    for group in range(GROUPS):
        people += curve[2 + GROUPS + group]
        cases += curve[2 + GROUPS + group] * curve[2 + group]
    wanted = min(max(cases + curve[0] / bend, min(1.0, cases)), people - min(1.0, people - cases))
    # With the wanted share of cases in a group its odds would have grown so much.
    for group in range(GROUPS):
        if curve[2 + GROUPS + group] > 0.0:
            along = np.log(wanted / (people - wanted)) - np.log(curve[2 + group] / (1.0 - curve[2 + group]))
            low, high = min(low, along), max(high, along)
    along = 0.5 * (low + high)
    while high - low > _FOUND * (1.0 + abs(along)):
        found = steep = 0.0
        for group in range(GROUPS):
            share, size = curve[2 + group], curve[2 + GROUPS + group]
            if size > 0.0:
                now = share / (share + (1.0 - share) * np.exp(-along))
                found, steep = found + size * now, steep + size * now * (1.0 - now)
        low, high = (along, high) if found < wanted else (low, along)
        step = along + (wanted - found) / steep
        if abs(step - along) <= _FOUND * (1.0 + abs(along)):
            break
        along = step if low < step < high else 0.5 * (low + high)
    return along / bend


@compiled(nogil=True, error_model="numpy")
def _gain(shift, peak, curve):
    """What the likelihood wins from no effect to its ``peak``."""
    return curve[0] * (peak - shift) - _lost(peak, curve) + _lost(shift, curve)


@compiled(nogil=True, error_model="numpy")
def _end(gain, variance):
    """How far out a node of this ``variance`` has effects that count: where its density has lost what the likelihood can ``gain``, and what ``DEVIATIONS`` cost."""
    return np.sqrt((DEVIATIONS * DEVIATIONS + 2.0 * max(gain, 0.0)) * variance)


@compiled(nogil=True, error_model="numpy")
def in_units(terms, curve):
    """The ``curve`` [``CURVE``] of a member with these ``terms`` [``Terms.own``], in standard errors. In a unit neither c nor the likelihood's curvature at its peak is above 1."""
    for number in range(SQUARE):
        curve[number] = terms[number]
    within = max(1.0, abs(curve[1]), np.sqrt(_leaning(_peak(curve), curve)[1]))
    curve[0], curve[1], curve[SQUARE] = curve[0] / within, curve[1] / within, 1.0 / (within * within)


@compiled(nogil=True, error_model="numpy", fastmath={"contract"})
def _part_lost(size, share, risen, over, along):
    """A group's part of ``_lost`` in single precision, where c times the way from the reference is ``along``: its odds have ``risen`` by so much and then e to the power ``over`` times."""
    return size * ((logarithm(share * risen) + over) - share * along)


@compiled(nogil=True, error_model="numpy", fastmath={"contract"})
def _heights(far, shift, curve, heights):
    """The log likelihood of an effect at each of the points ``far``, but for what is the same at all: ``_lost`` in single precision. All ``GROUPS`` stand in the one loop, for its start costs more than a logarithm."""
    pull, bend = np.float32(curve[0]), np.float32(curve[1])
    first, second, third = np.float32(curve[2]), np.float32(curve[3]), np.float32(curve[4])
    of_first, of_second, of_third = np.float32(curve[2 + GROUPS]), np.float32(curve[3 + GROUPS]), np.float32(curve[4 + GROUPS])
    for p in range(far.shape[0]):
        along = bend * (far[p] + shift)
        within = WIDEST if along > WIDEST else along
        risen, over = growth(within), along - within
        heights[p] = far[p] * pull - (_part_lost(of_first, first, risen, over, along) + _part_lost(of_second, second, risen, over, along) + _part_lost(of_third, third, risen, over, along))


_TRADED = 16
"""The log likelihoods of a trade, six for each of its two effects, filled up to whole lanes."""


@compiled(nogil=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _traded(curve_j, curve_i, shift_j, shift_i, link_j, link_i, far_j, far_i, new_j, new_i, along, share, times):
    """What two linked effects' log likelihood gains where they go from ``far_j`` and ``far_i`` to ``new_j`` and ``new_i``, each in its own unit: one first and then the other, the mean of the two orders. The ``shift`` of
    each is without the other, which adds its effect times the ``link`` of the one it shifts. ``along`` [``_TRADED``], ``share`` and ``times`` [``GROUPS``, ``_TRADED``] are filled here."""
    along[:], share[:], times[:] = np.float32(0.0), np.float32(0.0), np.float32(0.0)
    of = 0
    for curve, shift, link, far, new, beside, besides in ((curve_j, shift_j, link_j, far_j, new_j, far_i, new_i), (curve_i, shift_i, link_i, far_i, new_i, far_j, new_j)):
        held, now = shift + link * beside, shift + link * besides
        for at, sign in ((shift + far, 0.5), (shift + new, -0.5), (now, 0.5), (now + new, -0.5), (held, -0.5), (held + far, 0.5)):
            along[of] = curve[1] * at
            for group in range(GROUPS):
                share[group, of], times[group, of] = curve[2 + group], sign * curve[2 + GROUPS + group]
            of += 1
    found = np.float32(0.0)
    for p in range(_TRADED):
        within = WIDEST if along[p] > WIDEST else along[p]
        risen, over = growth(within), along[p] - within
        found += _part_lost(times[0, p], share[0, p], risen, over, along[p]) + _part_lost(times[1, p], share[1, p], risen, over, along[p]) + _part_lost(times[2, p], share[2, p], risen, over, along[p])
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
