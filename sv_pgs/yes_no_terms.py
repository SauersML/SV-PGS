"""What the people say about one record's effect on a yes/no trait, in a few numbers a record, for the chains of its effects (``piece_chains``).

All chains of a trait write its likelihood about the same log odds eta0 of each person (``Reference``). There a person has a chance p to be a case, the weight w = p (1 - p) and the
response eta0 + (y - p) / w, and in this metric a chain is one of a measured trait with a noise of 1. But a record that few people have, or few cases, is far from the parabola that
this gives it: six cases among 20 carriers at 5 % cases are 13 nats in it, and 6.5 in truth. Given all others, an effect b has the log likelihood

    b s - K(b + B),   s = sum of x (y - p),   K(u) = min over a of the sum of log(1 + p (e^(a + u x) - 1)) - p (a + u x),

a the covariates' part, with B = (s - h) / omega what the others have moved since eta0 along the record's own genotype, h the shift of the parabola and omega = K''(0) its square. This is exact for records
that aren't linked, for perfect copies, and wherever K is a parabola. Here

    K(u) = sum over up to three groups of n (log(1 + q (e^(c u) - 1)) - q c u),

the likelihood of groups of n people each with one chance q, who all have the genotype c. For an allele that few people have, the groups are fitted to K summed over these carriers, wherever the likelihood counts
(``carriers``): a carrier or two with a high chance tell far more there than any mean over all of them. For a common allele the covariates, the constant among them, follow the effect, and everybody would have to be
asked. There the third and the fourth derivative at 0 tell most: the groups begin as a Gauss rule of the chances, which has the numbers of people and the first five powers of the chances, and c and a common shift of
the chances give K's own derivatives (``_curve_of``).

The curve changes its shape within 1 / |c|, one log odd per allele for called genotypes. Where hardly a case is expected among a record's carriers that is far less than its standard error 1 / omega^1/2, and
where many more cases than expected are found the likelihood is narrower at its peak than at eta0. The unit of all distances is the smallest of the three (``in_units``). Across a node of the law that is narrow in that unit the likelihood is the parabola at u = B, whose
effects are there. The wide nodes are summed over points (``_points``)."""
from __future__ import annotations

from typing import Any, NamedTuple

import numba
import numpy as np
from scipy.special import expit

from sv_pgs._typing import BoolArray, F32Array, F64Array, I64Array
from sv_pgs.binary_likelihood import LOGISTIC_VARIANCE, logistic_expectations, normal_expectation, training_prevalence
from sv_pgs.carriers import GROUPS, KEPT, RAREST, ROOM, People, cells_of, curve_of, spread_people, steepest
from sv_pgs.compiled import compiled, launch
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.dual_solve import covariate_whitener
from sv_pgs.shared_crosses import steps_of
from sv_pgs.lanes import smaller
from sv_pgs.exponentials import WIDEST, growth, logarithm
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
_FLATTEST = 1e-3
"""The least c, per standard error. Below it K is what it is there to single precision."""

_ROUNDED, _FOUND = 1e-6, 1e-12
"""What a sum in single precision, and the solution of an equation in double, can be off by, as a part of it."""

# Against exact values at 100,000 people the carriers are right to .04 nats up to here, at .1 % cases too, where the derivatives miss up to .5. Beyond, a record can lie so close to the covariates that the carriers miss by
# several nats, and the derivatives by .2 at 1 % cases.
_FEW = 10_000
"""A record of an allele that up to so many people have is told by its carriers one by one (``carriers``)."""

_DRAWN = 16
"""In so many even steps the chances of a common allele's groups are drawn together, down to one: a step moves a curve by a sixteenth of what the spread does."""

_SUMS = 2 * GROUPS + 6
"""What is summed over the people for a common allele: y^2 times each power of p that a Gauss rule takes, the third and the fourth derivative, and w x^2, w x^3, x p and x (1 - p), x counted from no allele."""

_PEOPLE, _TOGETHER = 1024, 64
"""The people whose genotypes beside the covariates are held at once, in a core's first cache, and the records whose codes are."""


POWERS = 5
"""The powers of a chance p that a record's curve is made of: its fourth derivative takes four, and a rule of three chances that stand for all of its carriers' takes 5."""


class Reference(NamedTuple):
    """The log odds that a trait's likelihood is written about, by person: the ``predictor``, and as means over log odds that spread normally about it the ``powers`` [``POWERS``, people] of the
    chance p from the first on, the ``weights`` p (1 - p) and the likelihood's slope ``pull``; F with F F' = (C'WC)^+; and the normal's ``variance``. People who don't count have zeros."""

    predictor: F64Array
    powers: F64Array
    weights: F64Array
    pull: F64Array
    factor: F64Array
    variance: F64Array

    @property
    def chance(self) -> F64Array:
        return self.powers[0]

    def in_steps(self, covariates: F64Array) -> Reference:
        """The same likelihood with each person's weight at the nearest step (``steps_of``), as the tables of chains have it. Its slope stays, so it is at the same place, and its parabola is another by half
        a step a person at most, or by less than one for those below one. Tables, reads and residuals that go by one set of weights belong to one density."""
        shares, step = steps_of(self.weights)
        weights = shares * step
        if np.array_equal(weights, self.weights):
            return self  # to the bit what a stopped fit had
        return self._replace(weights=weights, factor=np.asarray(covariate_whitener(np, np.sqrt(weights)[:, None] * covariates), dtype=np.float64))

    def residuals(self, covariates: F64Array, predictors: F64Array) -> F64Array:
        """W^1/2 (z - eta - C g) of chains with these ``predictors`` eta [chains, people], g the covariates' best coefficients beside them. Those of an eta of 0 are what is left without any effect."""
        slopes, root = self.weights * (self.predictor - predictors) + self.pull, np.sqrt(self.weights)
        slopes -= self.weights * (slopes @ covariates @ self.factor @ self.factor.T @ covariates.T)
        return np.divide(slopes, root, out=np.zeros_like(slopes), where=root > 0.0)

    def predictors(self, residuals: F64Array) -> F64Array:
        """The way back: the log odds of chains that have these ``residuals``, the covariates' best part in them."""
        left = self.pull - np.sqrt(self.weights) * residuals
        return self.predictor + np.divide(left, self.weights, out=np.zeros_like(left), where=self.weights > 0.0)


def _powers(odds: F64Array) -> F64Array:
    chance = expit(odds)
    return np.stack([chance**power for power in range(1, POWERS + 1)])


def about(labels: F64Array, covariates: F64Array, score: F64Array, training: BoolArray, variance: float = 0.0) -> Reference:
    """The ``score`` with the best coefficients of the ``covariates`` beside it, the intercept among them, under the likelihood of ``binary_likelihood``: its weak prior keeps them finite where the covariates
    separate the cases.

    ``variance``: how far chains still move a person's log odds from the score, one number for everybody. The likelihood is the mean over so wide a normal: at the score itself the chances would be too far from
    a half, the weights too large and all effects too small. Each person's own variance would be wrong for the carriers of a rare allele with a strong effect: how far that moves them is in its own curve."""
    own, columns = labels[training], covariates[training]
    prevalence, weak = training_prevalence(own), 1.0 / (own.size * LOGISTIC_VARIANCE)
    level, signs = np.log(prevalence) - np.log1p(-prevalence), 2.0 * own - 1.0

    moved = np.full(own.size, variance)

    def at(predictor: F64Array) -> tuple[F64Array, F64Array, float]:
        """The chance of the label that a person doesn't have, its slope, and the log likelihood."""
        away, spread, lost = logistic_expectations(-signs * predictor, moved)
        return away, spread, -float(lost.sum() + 0.5 * weak * np.square(predictor - level).sum())

    predictor = score[training] - score[training].mean() + level
    away, spread, here = at(predictor)
    while True:
        weights, pull = spread + weak, signs * away - weak * (predictor - level)
        factor = np.asarray(covariate_whitener(np, np.sqrt(weights)[:, None] * columns), dtype=np.float64)
        along = factor.T @ (columns.T @ pull)
        if along @ along <= np.finfo(np.float64).eps * own.size:  # twice what a whole step gains, in nats
            break
        step = columns @ (factor @ along)
        while (there := at(predictor + step))[2] < here * (1.0 + np.finfo(np.float64).eps * own.size):
            step *= 0.5
        predictor, (away, spread, here) = predictor + step, there
    powers, found = np.zeros((POWERS, labels.size)), np.zeros((3, labels.size))
    powers[:, training], found[:, training] = normal_expectation(_powers, predictor, moved), (predictor, weights, pull)
    return Reference(found[0], powers, *found[1:], factor, np.array(variance, dtype=np.float64))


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
    # The means of the chances' second to fifth powers, in units of their mean.
    second, third, fourth, fifth = powers[2] / people / mean**2, powers[3] / people / mean**3, powers[4] / people / mean**4, powers[5] / people / mean**5
    # About the mean, by the binomial coefficients.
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
def _curve_of(pull, lean, peak, usual, falls, rises, powers, own):
    """``own`` (``Terms``) of a record with this ``pull``. ``lean`` and ``peak``: the third and the fourth derivative of its K at 0. ``powers``: the sums of y^2 p^k, k from 0 to 5, y the genotype beside the covariates.
    ``usual``: the mean genotype of its carriers. ``falls`` and ``rises``: K's steepest slopes where the carriers' chances fall and where they rise (``carriers``). All in standard errors.

    With shares v of the curvature a group's level is t = 1 - 2 q, and the derivatives are c M and c^2 (3 (M^2 + V) - 1) / 2 for the levels' mean M and variance V. So c^2 (1 - 3 V) is 3 ``lean``^2 - 2 ``peak``,
    which says nothing of c where V is a third. There c is the carriers' genotype, which it is anyway for a rare allele; with one group it is what the derivatives say.

    The groups end with the slopes v / (c q) and v / (c (1 - q)), which add up to no more than ``rises`` and ``falls``, however far other effects move the record. Where they would, the people's chances differ more than
    the groups of K do: with rare cases and a constant that follows, K is that of as many alleles as the cases have, each with the allele's frequency for a chance, whatever the people's own chances. So the levels are
    drawn together, the third derivative kept, until the ends hold. With one level left they do from a c of M c + 2 / ``rises`` and 2 / ``falls`` - M c on."""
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
        levels[group] -= middle
        spread += shares[group] * levels[group] ** 2
    towards, bend = lean if usual > 0.0 else -lean, 0.0
    for step in range(_DRAWN, -1, -1):
        wide = step / _DRAWN
        varied = spread * wide * wide
        known = 1.0 - 3.0 * varied
        bend = np.sqrt(max((known * (3.0 * lean * lean - 2.0 * peak) + varied * usual * usual) / (known * known + varied), lean * lean, _FLATTEST * _FLATTEST))
        if step == 0:
            bend = max(bend, towards + 2.0 / rises, 2.0 / falls - towards)
        above = below = 0.0
        for group in range(GROUPS):
            chance[group] = 0.5 * (1.0 - wide * levels[group] - towards / bend)
            if shares[group] > 0.0:
                inside = 0.0 < chance[group] < 1.0
                above, below = above + (shares[group] / (bend * chance[group]) if inside else np.inf), below + (shares[group] / (bend * (1.0 - chance[group])) if inside else np.inf)
        if above <= rises and below <= falls:
            break
    end = 0.0
    for group in range(GROUPS):
        chance[group] = min(max(chance[group], RAREST), 1.0 - RAREST)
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
    0 for people who don't count, the reference's ``powers`` and ``design`` [covariates, people], the covariates, orthonormal in the weights. For the carriers one by one their chances and how these spread (``carriers``),
    ``beside``, the design by person, and the sums ``threes`` [covariates, covariates, covariates] of w (1 - 2 p) times three of a person's covariates."""

    linear: F64Array
    whole: F64Array
    factor: F64Array
    powers: F32Array
    design: F32Array
    carriers: People
    beside: F32Array
    threes: F64Array

    @classmethod
    def about(cls, reference: Reference, covariates: F64Array) -> Asked:
        weights, (first, second, third, *_higher) = reference.weights, reference.powers
        linear, beside = np.column_stack([weights, reference.pull, weights[:, None] * covariates]), (covariates @ reference.factor) * (weights > 0.0)[:, None]
        slant = first - 3.0 * second + 2.0 * third  # the mean of w (1 - 2 p)
        threes = np.stack([(beside * (slant * column)[:, None]).T @ beside for column in beside.T])
        design = np.ascontiguousarray(beside.T, dtype=np.float32)
        return cls(linear, linear.sum(axis=0), reference.factor, reference.powers.astype(np.float32), design, spread_people(reference.predictor, weights > 0.0, float(reference.variance)), beside.astype(np.float32), threes)


@compiled(nogil=True, error_model="numpy")
def _by_carriers(code, without, unit, mean, pull, slopes, spread, beside, ones, threes, cases, controls, own):
    """``own`` of a record from its carriers. ``unit``: the codes in a standard error. ``slopes``: those of the codes less their ``mean`` on the design. ``cases`` and ``controls``: ``carriers.steepest``'s, in codes."""
    wide = slopes.shape[0]
    along, square, cube = np.empty(wide), 0.0, 0.0
    for column in range(wide):
        along[column] = (slopes[column] + (mean - without) * ones[column]) / unit
        square += along[column] ** 2
    for first in range(wide):
        for second in range(wide):
            for third in range(wide):
                cube += threes[first, second, third] * along[first] * along[second] * along[third]
    room, seat, cells = np.zeros((ROOM, len(KEPT))), np.empty(ROOM, np.int64), np.empty((len(KEPT), ROOM), np.float32)
    count = cells_of(code, without, 1.0 / unit, spread, beside, along, room, seat, cells)
    curve_of(pull, cells[:, :count].copy(), square, cube, cases / unit, controls / unit, own)


@compiled(parallel=True, nogil=True, error_model="numpy", fastmath={"contract", "reassoc", "nsz"})
def _curves(codes, means, scales, square, pull, slopes, powers, design, spread, beside, ones, threes, cases, controls, own):
    """``own`` (``Terms``) of each record of the signed ``codes`` [records, people], whose genotypes have the ``slopes`` [records, covariates] on the ``design``.

    With y the genotype beside the covariates, d a person's of the design, the third derivative of K is the sum of w (1 - 2 p) y^3, and the fourth that of w (1 - 6 w) y^4 less 3 times the square of the sums of
    w (1 - 2 p) y^2 d: so much the covariates' part follows. Where ``_FEW`` people have the allele, these are asked themselves; ``ones`` are the constant's products with the
    ``design``, for they count from no allele and not from the mean."""
    people, wide = codes.shape[1], design.shape[0]
    for record in numba.prange(codes.shape[0]):
        if square[record] <= 0.0:
            continue
        rest, leaning, sums, along = np.empty(_PEOPLE, np.float32), np.empty(_PEOPLE, np.float32), np.zeros(_SUMS), np.zeros(wide)
        # The carriers are those of the rarer allele.
        without = np.float32(-CODES_PER_DOSAGE if means[record] <= 0.0 else CODES_PER_DOSAGE)
        scale, start = np.float32(1.0 / scales[record]), np.float32(np.float64(without) - means[record])
        carriers = 0
        for i in range(people):
            carriers += codes[record, i] != np.int8(without)
        if carriers <= _FEW:
            _by_carriers(codes[record], np.int64(without), scales[record] * np.sqrt(square[record]), means[record], pull[record], slopes[record] * scales[record], spread, beside, ones, threes, cases, controls, own[:, record])
            continue
        for first in range(0, people, _PEOPLE):
            here = slice(first, min(first + _PEOPLE, people))
            code, p1, p2, p3, p4, p5 = codes[record, here], powers[0, here], powers[1, here], powers[2, here], powers[3, here], powers[4, here]
            s0 = s1 = s2 = s3 = s4 = s5 = third = fourth = squares = cubes = falls = rises = np.float32(0.0)
            for i in range(code.shape[0]):
                risen = np.float32(code[i]) - without
                rest[i] = (risen + start) * scale
                weighed = (p1[i] - p2[i]) * (risen * risen)
                squares += weighed
                cubes += weighed * risen
                expected = abs(risen) * p1[i]
                falls += expected
                rises += abs(risen) - expected if p1[i] > 0.0 else np.float32(0.0)
            for column in range(wide):
                slope, values = np.float32(slopes[record, column]), design[column, here]
                for i in range(code.shape[0]):
                    rest[i] -= slope * values[i]
            for i in range(code.shape[0]):
                y = rest[i]
                none = y * y if p1[i] > 0.0 else np.float32(0.0)
                # w (1 - 2 p) and w (1 - 6 w) for w = p - p^2.
                leaning[i] = none * (p1[i] - np.float32(3.0) * p2[i] + np.float32(2.0) * p3[i])
                third += y * leaning[i]
                fourth += none * none * (p1[i] - np.float32(7.0) * p2[i] + np.float32(12.0) * p3[i] - np.float32(6.0) * p4[i])
                s0 += none
                s1 += none * p1[i]
                s2 += none * p2[i]
                s3 += none * p3[i]
                s4 += none * p4[i]
                s5 += none * p5[i]
            for number, value in enumerate((s0, s1, s2, s3, s4, s5, third, fourth, squares, cubes, falls, rises)):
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
        unit = scales[record] * root
        below, above = steepest(sums[10] / unit, sums[11] / unit, cases / unit, controls / unit)
        _curve_of(pull[record], sums[6] / (whole * root), (sums[7] - 3.0 * follows) / (whole * whole), sums[9] / sums[8] / unit, below, above, sums[:6], own[:, record])


def terms_of(codes: Any, asked: Asked) -> Terms:
    """The terms of the records of ``codes`` (``SharedRows``). A record that doesn't vary beside the covariates among a trait's people has none at all: what rounding leaves of its products must not be
    divided by a standard error."""
    linear, whole, factor, powers, design, spread, beside, threes = asked
    first, shift = codes.back_powers(linear, 1), codes.shift
    products = (first[:, 1:] + shift[:, None] * whole[1:]) / codes.scales[:, None]
    plain = (codes.back_powers(linear[:, :1], 2)[:, 0] + shift * (2.0 * first[:, 0] + shift * whole[0])) / np.square(codes.scales)
    slopes = products[:, 1:] @ factor
    square = plain - np.square(slopes).sum(axis=1)
    square[square <= codes.samples * np.finfo(np.float64).eps * plain] = 0.0
    pull = np.divide(products[:, 0], np.sqrt(square), out=np.zeros(square.size), where=square > 0.0)
    own = np.zeros((len(CURVE) - 1, square.size))
    own[1], own[2], own[2 + GROUPS] = _FLATTEST, 0.5, 4.0 / _FLATTEST**2  # a parabola
    expected, most = powers[0].sum(dtype=np.float64), 2.0 * CODES_PER_DOSAGE
    cases, controls = most * expected, most * (np.count_nonzero(powers[0]) - expected)
    for start in range(0, square.size, _TOGETHER):
        here = slice(start, start + _TOGETHER)
        launch(_curves, codes.packed.signed(codes.place[here]), codes.means[here], codes.scales[here], square[here], pull[here], slopes[here], powers, design, spread, beside, whole[2:] @ factor, threes, cases, controls, own[:, here])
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
def _lost_by(along, share, size):
    """``_lost`` in single precision, for one effect or eight, where c times the way from the reference is ``along`` and the groups have these chances, ``share``, and people, ``size``. All ``GROUPS`` have the same e^(c u)."""
    within = smaller(along, WIDEST)
    risen, over = growth(within), along - within
    first = size[0] * ((logarithm(share[0] * risen) + over) - share[0] * along)
    second = size[1] * ((logarithm(share[1] * risen) + over) - share[1] * along)
    return first + second + size[2] * ((logarithm(share[2] * risen) + over) - share[2] * along)


@compiled(nogil=True, error_model="numpy", fastmath={"contract"})
def _leaning_by(along, bend, share, size):
    """``_leaning`` in single precision, for one effect or eight, where c, the ``bend``, times the way from the reference is ``along``."""
    one, risen = np.float32(1.0), growth(smaller(along, WIDEST))
    slope = curvature = np.float32(0.0) * along
    for group in range(GROUPS):
        inside, whole = size[group] * share[group] * (one - share[group]), one + share[group] * risen
        slope, curvature = slope + inside * risen / whole, curvature + inside * (one + risen) / (whole * whole)
    return bend * slope, bend * bend * curvature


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
