"""A yes/no trait for ``learn_law``: every record's own likelihood exact, at each person's own chance to be a case.

A record's products with a yes/no trait are far from normal where it is rare: six cases among 20 carriers at 5 % cases are 13 nats in a normal likelihood and 6.5 in the logistic one. And people differ in
their chance p, so in the variance p(1 - p) of their answer: a rare record of an ancestry with more cases has larger products than a common noise allows, and looks as if it acted. Both make a law with
many effects of rare records.

Given the others, the log likelihood of an effect b of record j on the log odds is b s - K(b), with s = sum of x (y - p) and K(b) the least sum of log(1 + p (e^(a + b x) - 1)) - p (a + b x) over the people
that any constant a gives.
K needs no more than how often each dosage occurs and the chances of the people who have it, so one read of the genotypes gives it for good, and a sweep still sees only products of records. What the
other records do to the people who carry this one is a shift B of b along the record's own genotype, B = sum of G[j, k] b[k] / G[j, j]: the likelihood is then b s - K(b + B) + K(B). This is exact for
unlinked records, for perfect copies, and wherever K is a parabola, which it is for common records and for a measured trait.

The chances are those of the covariates alone, or of given effects with them: a strong effect takes cases for its few carriers, which leaves everybody else with a lower chance and so with less to say. The
likelihood is then written about those effects, b and B less theirs. They are the chains' means, and at any time a person's log odds lie elsewhere: in a common trait whose effects are many and small by more
than one, where the mean chance and the mean p(1 - p) are not those at the mean. So all sums over people are averages over a normal ``spread`` about the mean, of one variance for the whole trait. With each
person's own a strong rare effect would count twice, in its carriers' and as its own. A part of the law that is narrow beside the record's standard error is taken in closed form, from the likelihood's slope and curvature
at zero; it is where many small effects are. For the wider parts the effects are drawn from a grid of ``points``.

Distances of an effect are in the record's own unit (``units``): its standard error, or one log odd per allele where that is less. A likelihood changes its shape within one or the other, and where hardly
a case is expected among a record's carriers a standard error can be 20 log odds."""
from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from scipy.special import expit

from benchmarks.averages.learn_law import Law, Mixture, Products
from benchmarks.law_test import Trait, pieces
from benchmarks.simulate import CODES_PER_ALLELE
from sv_pgs.compiled import compiled
from sv_pgs.effect_law import SHARES, SPREAD

NARROW = 0.2**2
"""The variance, in squared units, up to which a part of the law is taken in closed form."""
CLOSE, INNER, WIDE = 0.3, 0.5, 1.0
"""How far the points are apart: ``CLOSE`` of their size, or of ``INNER`` around zero, and at most ``WIDE`` units. Written about its own effect a likelihood is no narrower than a unit, and an even sum over
a normal density at points one of its deviations apart is right to 1e-8."""
BEYOND, LAST = 10.0, 5.0
"""The units past the strongest record up to where the points stay that close, and the deviations of the law's widest part up to where they go: the likelihood of a rare record is flat to one side."""
ENOUGH = 25.0
"""A visit goes outwards from zero until all that is left on a side is e^-``ENOUGH`` of what it has at zero."""
PAST = 3.0
"""The log odds per allele that an effect still counts beyond the place from which its likelihood is flat: a carrier's weight p(1 - p) falls to a twentieth on the way."""
EVEN, GROW, TOP = 8.0, 1.0 / 80.0, 1000.0
"""The knots of K's table are the same distance apart up to ``EVEN`` units from zero, then each ``GROW`` of its own distance, up to ``TOP`` at least."""
GAP, INSIDE = EVEN * GROW, round(1.0 / GROW)
PLACES = np.concatenate([GAP * np.arange(INSIDE), EVEN * np.exp(GROW * np.arange(np.ceil(np.log(TOP / EVEN) / GROW) + 1.0))])
"""The knots from zero to one side."""
HALF, END, BEFORE = PLACES.size - 1, float(PLACES[-1]), float(PLACES[-2])
NORMAL = np.arange(-9.0, 10.0) / 2.0
MASS = np.exp(-0.5 * NORMAL**2) / np.exp(-0.5 * NORMAL**2).sum()
"""Places of a normal density half a deviation apart, and its share at each: averages over it are right to 1e-5."""


def units(information: np.ndarray) -> np.ndarray:
    """How many units an effect of one log odd per code is, for K's curvature ``information`` at zero."""
    return np.maximum(np.sqrt(np.maximum(information, 0.0)), CODES_PER_ALLELE)


def points(near: float, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """The points from zero up to ``reach``, which stand for both sides, and how far each is from the next: steps of one along a smooth scale, on which sums over even steps are as good as integrals. Beyond ``near`` they are further apart
    again, as there no likelihood has a peak."""
    def apart(far: float) -> float:
        return 1.0 / np.sqrt(1.0 / (CLOSE**2 * (INNER**2 + far * far)) + 1.0 / (WIDE**2 + (CLOSE * max(far - near, 0.0)) ** 2))

    far = [0.0]
    while far[-1] < reach:
        here = far[-1]
        for _part in range(8):
            first = apart(here)
            second = apart(here + first / 16.0)
            third = apart(here + second / 16.0)
            here += (first + 2.0 * second + 2.0 * third + apart(here + third / 8.0)) / 48.0
        far.append(here)
    return np.array(far), np.array([apart(value) for value in far])


def chances(values: np.ndarray, covariates: np.ndarray, score: np.ndarray | float = 0.0, spread: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """The powers 0 to 5 of each person's chance p to be a case [people, 6], from the covariates beside a given ``score`` of log odds, by maximum likelihood; and the covariates with a constant, orthonormal in
    the weights p(1 - p). All are averages over log odds that lie about the score with the variance ``spread``."""
    design = np.column_stack([np.ones(len(covariates)), covariates])
    share, score, places = values.mean(), score - np.mean(score), np.sqrt(spread) * NORMAL
    slopes = np.zeros(design.shape[1])
    slopes[0] = np.log(share / (1.0 - share))

    def loss(slopes: np.ndarray) -> float:
        reach = score + design @ slopes
        return float((np.logaddexp(0.0, reach[:, None] + places) @ MASS).sum() - values @ reach)

    for _step in range(100):
        chance = 1.0 / (1.0 + np.exp(-(score + design @ slopes)[:, None] - places))
        root = np.linalg.cholesky((design * ((chance * (1.0 - chance)) @ MASS)[:, None]).T @ design)
        half = np.linalg.solve(root, design.T @ (values - chance @ MASS))
        if half @ half < 1e-16 * len(values):
            return np.column_stack([np.ones(len(values)), *(chance**power @ MASS for power in range(1, 6))]), np.linalg.solve(root, design.T).T
        step, now = np.linalg.solve(root.T, half), loss(slopes)
        while loss(slopes + step) > now + 1e-10 * now:
            step *= 0.5
        slopes += step
    raise ValueError("the covariates separate cases from controls")


@compiled(nogil=True, error_model="numpy")
def counted(codes, told):
    """For each record and dosage code the sums of the columns of ``told`` [people, columns] over the people who have the code. Only people with a code above 0 are gone through: what they leave of
    everybody's sum belongs to code 0."""
    found, whole = np.zeros((codes.shape[0], 256, told.shape[1])), np.zeros(told.shape[1])
    for i in range(told.shape[0]):
        for column in range(told.shape[1]):
            whole[column] += told[i, column]
    for j in range(codes.shape[0]):
        found[j, 0] = whole
        for i in range(codes.shape[1]):
            code = codes[j, i]
            if code != 0:
                for column in range(told.shape[1]):
                    found[j, code, column] += told[i, column]
        for other in range(1, 256):
            for column in range(told.shape[1]):
                found[j, 0, column] -= found[j, other, column]
    return found


@compiled(nogil=True, error_model="numpy")
def together(codes, odds):
    """Each person's log odds from the records' effects ``odds`` per code."""
    found = np.zeros(codes.shape[1])
    for j in range(codes.shape[0]):
        for i in range(codes.shape[1]):
            found[i] += odds[j] * codes[j, i]
    return found


_LEAST = np.finfo(np.float64).tiny


@compiled(nogil=True, error_model="numpy")
def standing(sums):
    """Up to three chances, and how many people have each, that stand for a group of people: ``sums`` holds how many these are and the sums of the first five powers of their chances, and these are the
    same. As the nodes of a Gauss rule they lie among the people's own chances, so K stays one that people can have. Its expansion about their mean doesn't, where given effects make a few of a rare
    record's carriers likely cases: with one in seven at .9 and the others at .7 % it puts K at -72 where it is 19."""
    people, mean = sums[0], max(sums[1] / sums[0], 0.0)
    chance, count = np.array([mean, 0.0, 0.0]), np.array([people, 0.0, 0.0])
    if mean**5 < _LEAST:  # nobody here can be a case, and of the powers nothing is left to divide by
        return chance, count
    second, third, fourth, fifth = sums[2] / people / mean**2, sums[3] / people / mean**3, sums[4] / people / mean**4, sums[5] / people / mean**5
    # The chances' powers about the mean, in units of it. What is left of a sum below 1e-9 of it is rounding.
    two, three, four = second - 1.0, third - 3.0 * second + 2.0, fourth - 4.0 * third + 6.0 * second - 3.0
    five = fifth - 5.0 * fourth + 10.0 * third - 10.0 * second + 4.0
    if two <= 1e-9 * second:
        return chance, count
    steps, lean = np.zeros((3, 3)), three / two
    steps[0, 1] = steps[1, 0] = np.sqrt(two)
    steps[1, 1] = lean
    left = four - lean * three - two * two
    if left > 1e-9 * fourth:
        steps[1, 2] = steps[2, 1] = np.sqrt(left / two)
        steps[2, 2] = (five - 2.0 * lean * four + (lean * lean - 2.0 * two) * three + 2.0 * lean * two * two) / left
    places, axes = np.linalg.eigh(steps)
    for part in range(3):
        chance[part], count[part] = min(max(mean * (1.0 + places[part]), 0.0), 1.0), people * axes[0, part] ** 2
    return chance, count


@compiled(nogil=True, error_model="numpy")
def bends(counts, information):
    """K over half the square of the distance in ``units``, at every knot, from every code's ``counts`` as ``standing`` takes them. ``information`` is K's curvature at zero beyond the covariates. With r its share of the curvature beyond the constant alone, K is
    K0(r b) / r, where K0 knows only the constant: that has the curvature, and far out the slope of K0, which the score can't pass. With r K0(b) the likelihood would rise without end where all carriers are cases."""
    found = np.zeros((counts.shape[0], 2 * HALF + 1), np.float32)
    for j in range(counts.shape[0]):
        codes = np.flatnonzero(counts[j, :, 0])
        weight = counts[j, codes, 1] - counts[j, codes, 2]
        middle = (weight * codes).sum() / weight.sum()
        whole = (weight * (codes - middle) ** 2).sum()
        if information[j] <= 0.0 or whole <= 0.0:
            continue
        scale, ratio = max(np.sqrt(information[j]), CODES_PER_ALLELE), information[j] / whole
        found[j, HALF] = information[j] / scale**2
        size, chance_of, people_of, code_of = 0, np.empty(3 * codes.size), np.empty(3 * codes.size), np.empty(3 * codes.size)
        for code in codes:
            some, many = standing(counts[j, code])
            for part in range(3):
                if some[part] > 0.0 and many[part] > 0.0:  # whoever can't be a case adds nothing
                    chance_of[size], people_of[size], code_of[size] = some[part], many[part], code
                    size += 1
        for way in (1, -1):
            constant, lean = 0.0, middle
            for knot in range(1, HALF + 1):
                far = way * PLACES[knot]
                slope, total = ratio * far / scale, 0.0
                constant -= way * (PLACES[knot] - PLACES[knot - 1]) * ratio / scale * lean
                for _step in range(100):
                    total = excess = steep = along = 0.0
                    for at in range(size):
                        people, mean, reach = people_of[at], chance_of[at], constant + slope * code_of[at]
                        other = max(1.0 - mean, 1e-16)  # nearer to 1 a chance can't be told from it
                        if reach > 50.0:
                            other *= np.exp(-reach)
                            own, chance = reach + np.log(mean + other), mean / (mean + other)
                        else:
                            case = mean * np.exp(reach)
                            own, chance = np.log1p(mean * np.expm1(reach)) if reach > -1.0 else np.log(other + case), case / (other + case)
                        total += people * (own - mean * reach)
                        excess += people * (chance - mean)
                        steep += people * chance * (1.0 - chance)
                        along += people * chance * (1.0 - chance) * code_of[at]
                    # Where nobody's answer is open any more, the constant can lie anywhere between two limits.
                    if excess * excess < 1e-6 * steep or abs(excess) < 1e-9:
                        lean = along / steep if steep > 0.0 else lean
                        break
                    # The curvature changes by no more than its own size for every one of log odds, so a step of this length always goes down.
                    constant -= np.sign(excess) * np.log1p(abs(excess) / steep)
                found[j, HALF + way * knot] = total / ratio / (0.5 * far * far)
    return found


@compiled(nogil=True, error_model="numpy")
def lost(bend, far):
    """K at the distance ``far``; beyond the last knot it goes on straight. What isn't a number has no place in the table."""
    if np.isnan(far):
        return far
    way, size = 1 if far > 0.0 else -1, min(abs(far), END)
    at = size / GAP if size < EVEN else INSIDE + np.log(size / EVEN) / GROW
    knot = min(int(at), HALF - 1)
    found = 0.5 * size * size * (bend[HALF + way * knot] + (at - knot) * (bend[HALF + way * (knot + 1)] - bend[HALF + way * knot]))
    if abs(far) > END:
        found += (abs(far) - END) * 0.5 * (END**2 * bend[HALF + way * HALF] - BEFORE**2 * bend[HALF + way * (HALF - 1)]) / (END - BEFORE)
    return found


@compiled(nogil=True, error_model="numpy")
def leaning(bend, far):
    """K's slope and curvature at ``far``. The three places are one knot apart, so they lie alike between their knots, and what the table's straight pieces leave out of K nearly cancels."""
    size, way = abs(far), 1 if far > 0.0 else -1
    up, down = (GAP, GAP) if size < EVEN else (size * np.expm1(GROW), -size * np.expm1(-GROW))
    here = lost(bend, far)
    above, below = (lost(bend, far + way * up) - here) / up, (here - lost(bend, far - way * down)) / down
    return way * (above * down + below * up) / (up + down), max(2.0 * (above - below) / (up + down), 0.0)


@compiled(nogil=True, error_model="numpy")
def summits(bend, pull):
    """How far from zero each record's best effect on its own is: the nearest knot where its log likelihood is less than half below the highest. On a side where it is flat that is where it becomes so."""
    found = np.zeros(pull.size)
    for j in range(pull.size):
        height = np.empty(HALF + 1)
        for knot in range(HALF + 1):
            height[knot] = PLACES[knot] * abs(pull[j]) - 0.5 * PLACES[knot] ** 2 * bend[j, HALF + knot if pull[j] > 0.0 else HALF - knot]
        knot, least = 0, height.max() - 0.5
        while height[knot] <= least:
            knot += 1
        found[j] = PLACES[knot]
    return found


@compiled(nogil=True, error_model="numpy")
def flat_from(bend, pull):
    """How many units from zero each record's likelihood becomes flat, on whichever side it does so first: from there to the last knot its log changes by less than a half. The last knot where it never does."""
    found = np.full(pull.size, END)
    for j in range(pull.size):
        for way in (1, -1):
            knot, end = HALF, way * END * pull[j] - 0.5 * END**2 * bend[j, HALF + way * HALF]
            while knot > 0 and abs(way * PLACES[knot - 1] * pull[j] - 0.5 * PLACES[knot - 1] ** 2 * bend[j, HALF + way * (knot - 1)] - end) < 0.5:
                knot -= 1
            found[j] = min(found[j], PLACES[knot])
    return found


@compiled(nogil=True, error_model="numpy")
def both(bend_j, bend_k, pull_j, pull_k, shift_j, shift_k, onto_j, onto_k, far_j, far_k):
    """The log likelihood of two effects together: one first and then the other, averaged over the two orders. ``onto_j``: how far a unit of k's effect shifts j."""
    first = far_j * pull_j - lost(bend_j, far_j + shift_j) + lost(bend_j, shift_j) + far_k * pull_k - lost(bend_k, far_k + shift_k + onto_k * far_j) + lost(bend_k, shift_k + onto_k * far_j)
    second = far_k * pull_k - lost(bend_k, far_k + shift_k) + lost(bend_k, shift_k) + far_j * pull_j - lost(bend_j, far_j + shift_j + onto_j * far_k) + lost(bend_j, shift_j + onto_j * far_k)
    return 0.5 * (first + second)


@compiled(nogil=True, error_model="numpy")
def risen(bend, scores, scale, diagonal, reference, before, after, image_before, image_after):
    """How far the log likelihood of all effects together rises from ``before`` to ``after``, with the ``reference``'s and their own products with all records. Along the straight way from one to the other the
    place on each record's K moves evenly, its own effect and what the others do to its carriers together, so the slopes that ``sampled`` goes by add up to a difference of K. For one record alone this is its
    likelihood in ``sampled``. For all it is exact where K is a parabola, for unlinked records and for perfect copies, and the way back falls by as much as this one rises."""
    found = 0.0
    for j in range(scale.shape[0]):
        step = (after[j] - before[j]) * scale[j]
        if step == 0.0 or diagonal[j] <= 0.0:
            continue
        first, last = (image_before[j] - reference[j]) * scale[j] / diagonal[j], (image_after[j] - reference[j]) * scale[j] / diagonal[j]
        middle = 0.5 * (first + last)
        # Between two knots the table's straight pieces have slopes of their own; there the slope at the middle is the one that ``sampled`` goes by.
        if abs(last - first) > GAP * max(1.0, abs(middle) / EVEN):
            slope = (lost(bend[j], last) - lost(bend[j], first)) / (last - first)
        else:
            slope = leaning(bend[j], middle)[0]
        found += step * (scores[j] / scale[j] - slope)
    return found


def parts_of(chance: np.ndarray, middle: np.ndarray, width: float, small: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``learn_law.Law`` as each part's variance and weight for every record, and how far its log variance goes with the log width. The first part is for records that don't act."""
    along = np.concatenate([[0.0], width * SPREAD])
    return np.exp(np.column_stack([small, middle[:, None] + along[1:]])), np.column_stack([1.0 - chance, chance[:, None] * SHARES]), along


def laid(omega: np.ndarray, scale: np.ndarray, near: float, variance: np.ndarray, weight: np.ndarray, along: np.ndarray) -> tuple:
    """A law of such parts as ``sampled`` takes it, for records with the information ``omega`` and ``scale`` units to an effect of 1, whose likelihoods have no peak beyond ``near``."""
    size = variance * np.square(scale)[:, None]
    if not np.isfinite(size).all():
        raise ValueError(f"the law gives {np.count_nonzero(~np.isfinite(size).all(axis=1))} of {len(size)} records an effect of no finite variance")
    far, apart = points(near, max(near, LAST * float(np.sqrt(size.max()))))
    return far, omega, scale, 1.0 - weight[:, 0], along, *on_points(far, apart, size, weight, along), size, np.log(np.maximum(weight, 1e-300)) - 0.5 * np.log(size)


@compiled(nogil=True, error_model="numpy")
def on_points(far, apart, variance, weight, along):
    """The wide parts of the law of each record's effect as weights of the points ``far``, the same on both sides; the slopes of these weights in the law's four numbers; and the log of all the weight from
    each point on."""
    count, size, grid = variance.shape[0], variance.shape[1], far.shape[0]
    mass, parts, rest = np.zeros((count, grid)), np.zeros((count, 4, grid)), np.empty((count, grid))
    for j in range(count):
        for m in range(size):
            spread = variance[j, m]
            if spread <= NARROW:
                continue
            scale = weight[j, m] / np.sqrt(2.0 * np.pi * spread)
            for k in range(grid):
                square = far[k] * far[k] / spread
                here = scale * np.exp(-0.5 * square) * apart[k]
                if here == 0.0:
                    break
                slope = 0.5 * here * (square - 1.0)
                mass[j, k] += here
                if m == 0:
                    parts[j, 3, k] += slope
                else:
                    parts[j, 0, k] += here
                    parts[j, 1, k] += slope
                    parts[j, 2, k] += slope * along[m]
        beyond = 0.0
        for k in range(grid - 1, -1, -1):
            beyond += mass[j, k]
            rest[j, k] = np.log(beyond)
    return mass, parts, rest


@compiled(nogil=True, error_model="numpy")
def sampled(gram, products, scores, noise, pairs, bend, most, far, omega, scale, chance, along, mass, parts, rest, variance, log_weight, effect, sweeps, burn, seed, way=1):
    """``learn_law.sampled`` with each record's own likelihood from ``bend`` and its law from ``laid``; ``scores`` are the products over the noise at the effects that ``bend`` is about. An
    effect further out than ``most`` units counts as being there, for its own likelihood, for the other records and for its mean: beyond, a record's own likelihood can't tell, and the law alone would send it anywhere.
    A trade between two effects there counts the law's density at the limit and not all its weight beyond, which cancels between copies under one law.
    At the first record where something isn't a number it stops, before that spreads to the others, and gives this record's mean and the rise as none.

    Last it gives how far the log likelihood rose by all moves together, each by the likelihood that it was drawn from. With ``way`` -1 everything goes in the opposite order: whoever takes either way half of the
    time can take all moves as one proposal, for the way back has the same steps, and only a likelihood that is right for all of them at once (``People``) is left to decide."""
    np.random.seed(seed)
    count, size, grid = omega.shape[0], variance.shape[1], far.shape[0]
    field, height, ends, mean, slopes, kept = np.empty(count, np.float32), np.empty((2, grid)), np.empty(2, np.int64), np.zeros(count), np.zeros((2, 4, count)), sweeps - burn
    narrow, tight, rise, weights, risen_by = np.empty(size), np.empty(size), np.empty(size), np.exp(log_weight + 0.5 * np.log(variance)), 0.0
    for turn in range(sweeps):
        if turn % 100 == 0:
            exact = products.copy()
            for j in range(count):
                for i in range(count):
                    exact[i] -= gram[j, i] * (effect[j] / noise)
            for i in range(count):
                field[i] = exact[i]
        half = 2 * max(turn - burn, 0) // kept
        for part in range(2):
            if (part == 0) == (way > 0):
                for at_record in range(count):
                    j = at_record if way > 0 else count - 1 - at_record
                    pull = scores[j] / scale[j]
                    shift = ((scores[j] - field[j]) / omega[j] - effect[j]) * scale[j]
                    (steep, bent), level, lift = leaning(bend[j], shift), lost(bend[j], shift), 0.0
                    steep = pull - steep
                    for m in range(size):
                        if variance[j, m] <= NARROW:
                            tight[m] = 1.0 / (1.0 + variance[j, m] * bent)
                            rise[m] = 0.5 * variance[j, m] * tight[m] * steep * steep
                            lift = max(lift, rise[m])
                    total = mass[j, 0] * np.exp(-lift)
                    for m in range(size):
                        narrow[m] = weights[j, m] * np.sqrt(tight[m]) * np.exp(rise[m] - lift) if variance[j, m] <= NARROW else 0.0
                        total += narrow[m]
                    # A log likelihood is concave: once it falls it goes on falling, and what the law has further out can't make up for it.
                    least, top = np.log(total) + lift - ENOUGH, lift
                    for side in range(2):
                        last, k = 0.0, 1
                        while k < grid and mass[j, k] > 0.0:
                            place = min(far[k], most[j]) if side == 0 else -min(far[k], most[j])
                            here = place * pull - lost(bend[j], place + shift) + level
                            if here <= last and here + rest[j, k] < least:
                                break
                            height[side, k] = last = here
                            top = max(top, here)
                            k += 1
                        ends[side] = k
                    lower, zero = np.exp(lift - top), np.exp(-top)
                    total *= lower
                    for side in range(2):
                        for k in range(1, ends[side]):
                            height[side, k] = np.exp(height[side, k] - top)
                            total += height[side, k] * mass[j, k]
                    if turn >= burn:
                        centre, first, second, third, fourth = 0.0, zero * parts[j, 0, 0], zero * parts[j, 1, 0], zero * parts[j, 2, 0], zero * parts[j, 3, 0]
                        for side in range(2):
                            for k in range(1, ends[side]):
                                own = height[side, k]
                                centre += own * mass[j, k] * (min(far[k], most[j]) if side == 0 else -min(far[k], most[j]))
                                first += own * parts[j, 0, k]
                                second += own * parts[j, 1, k]
                                third += own * parts[j, 2, k]
                                fourth += own * parts[j, 3, k]
                        for m in range(size):
                            if narrow[m] > 0.0:
                                own = narrow[m] * lower
                                centre += own * variance[j, m] * tight[m] * steep
                                slope = 0.5 * own * (tight[m] + variance[j, m] * (tight[m] * steep) ** 2 - 1.0)
                                if m == 0:
                                    fourth += slope
                                else:
                                    first += own
                                    second += slope
                                    third += slope * along[m]
                        mean[j] += centre / (total * scale[j])
                        slopes[half, 0, j] += first / total - chance[j]
                        slopes[half, 1, j] += second / total
                        slopes[half, 2, j] += third / total
                        slopes[half, 3, j] += fourth / total
                    reach, m = np.random.random() * total, 0
                    while m < size and reach >= narrow[m] * lower:
                        reach -= narrow[m] * lower
                        m += 1
                    if m < size:
                        new = (variance[j, m] * tight[m] * steep + np.sqrt(variance[j, m] * tight[m]) * np.random.standard_normal()) / scale[j]
                    else:
                        new, reach = 0.0, reach - zero * mass[j, 0]
                        for side in range(2):
                            k = 1
                            while reach >= 0.0 and k < ends[side]:
                                new = (min(far[k], most[j]) if side == 0 else -min(far[k], most[j])) / scale[j]
                                reach -= height[side, k] * mass[j, k]
                                k += 1
                    if not np.isfinite(total + new):
                        mean[j] = np.nan
                        return slopes, field, mean, np.nan
                    risen_by += (new - effect[j]) * scale[j] * pull - lost(bend[j], new * scale[j] + shift) + lost(bend[j], effect[j] * scale[j] + shift)
                    step, row = np.float32((new - effect[j]) / noise), gram[j]
                    effect[j] = new
                    for i in range(count):
                        field[i] -= row[i] * step
            else:
                for _proposal in range(count // 4 if pairs.shape[0] else 0):
                    at = np.random.randint(pairs.shape[0])
                    j, k = pairs[at, 0], pairs[at, 1]
                    link, sign = gram[j, k] / noise, 1.0 if gram[j, k] > 0 else -1.0
                    new_j, new_k = sign * effect[k] * np.sqrt(omega[k] / omega[j]), sign * effect[j] * np.sqrt(omega[j] / omega[k])
                    far_j, far_k, else_j, else_k = effect[j] * scale[j], effect[k] * scale[k], new_j * scale[j], new_k * scale[k]
                    pull_j, pull_k, onto_j, onto_k = scores[j] / scale[j], scores[k] / scale[k], link / omega[j] * scale[j] / scale[k], link / omega[k] * scale[k] / scale[j]
                    shift_j, shift_k = (scores[j] - field[j]) / omega[j] * scale[j] - far_j - onto_j * far_k, (scores[k] - field[k]) / omega[k] * scale[k] - far_k - onto_k * far_j
                    told = both(bend[j], bend[k], pull_j, pull_k, shift_j, shift_k, onto_j, onto_k, else_j, else_k) - both(bend[j], bend[k], pull_j, pull_k, shift_j, shift_k, onto_j, onto_k, far_j, far_k)
                    change = told
                    for r, value, sign_of in ((j, else_j, 1.0), (k, else_k, 1.0), (j, far_j, -1.0), (k, far_k, -1.0)):
                        top, total = -1e300, 0.0
                        for m in range(size):
                            top = max(top, log_weight[r, m] - 0.5 * value * value / variance[r, m])
                        for m in range(size):
                            total += np.exp(log_weight[r, m] - 0.5 * value * value / variance[r, m] - top)
                        change += sign_of * (top + np.log(total))
                    if np.isnan(change):
                        mean[j] = np.nan
                        return slopes, field, mean, np.nan
                    if np.log(np.random.random()) < change:
                        risen_by += told
                        step_j, step_k = np.float32((new_j - effect[j]) / noise), np.float32((new_k - effect[k]) / noise)
                        effect[j], effect[k] = new_j, new_k
                        for i in range(count):
                            field[i] -= gram[j, i] * step_j + gram[k, i] * step_k
    return 2.0 * slopes / kept, field, mean / kept, risen_by


class People:
    """The likelihood of a yes/no trait at every person's own log odds, whatever the effects: ``YesNo`` has each record's own curve about given effects, which is right to a nat or two near these and wrong by
    thousands where many effects together give people log odds of 5 and more. A look at other effects costs one pass over the genotypes of the records that have moved.

    The covariates have their best effects at any log odds, as in K."""

    def __init__(self, folder: Path, trait: Trait) -> None:
        self.codes, self.training = np.load(folder / "codes.npy", mmap_mode="r"), np.flatnonzero(trait.training)
        self.values, covariates = trait.values[self.training], np.load(folder / "people.npz")["covariates"][self.training]
        self.design = np.linalg.qr(np.column_stack([np.ones(len(covariates)), covariates]))[0]

    def given(self, odds: np.ndarray, first: int = 0) -> np.ndarray:
        """Each person's log odds from the effects ``odds`` per code of the records from ``first`` on."""
        found = np.zeros(self.codes.shape[1])
        for rows in pieces(len(odds), 4096):
            found += together(np.asarray(self.codes[first + rows.start : first + rows.stop]), odds[rows])
        return found[self.training]

    def fitted(self, score: np.ndarray, slopes: np.ndarray) -> tuple[float, np.ndarray]:
        """The log likelihood at these log odds and the covariates' effects there, looked for from ``slopes`` on; -inf where none are found."""
        def at(slopes: np.ndarray) -> tuple[float, np.ndarray]:
            reach = score + self.design @ slopes
            return float(self.values @ reach - np.logaddexp(0.0, reach).sum()), reach

        here, reach = at(slopes)
        for _step in range(100):
            chance = expit(reach)
            pull = self.design.T @ (self.values - chance)
            try:
                step = np.linalg.solve((self.design * (chance * (1.0 - chance))[:, None]).T @ self.design, pull)
            except np.linalg.LinAlgError:
                return -np.inf, slopes
            if not np.isfinite(step).all():
                return -np.inf, slopes
            if pull @ step < 1e-8:
                return here, slopes
            there, its_reach = at(slopes + step)
            while there < here:
                step *= 0.5
                if pull @ step < 1e-10:
                    return here, slopes
                there, its_reach = at(slopes + step)
            slopes, here, reach = slopes + step, there, its_reach
        return -np.inf, slopes


class Judge:
    """What the ``people`` say of one chain's moves. The chain's own likelihood decides where a move goes; whether it is made is up to theirs, so that what the chain draws from is right whatever its own is.
    ``missed``: how much further than the chain's own the people's rose, for every move so far. Beyond a few nats either way hardly a move is made, and a chain that stands still looks settled.

    A sweep's way back is taken to be as likely as the chain's own rise says. Two small things stand against that. The narrow parts of the law draw by a parabola and are counted by K, which are nearly the same
    over the short way that they reach. And a wide part draws only the grid's points, while a change of the law leaves an effect between two of them."""

    def __init__(self, people: People) -> None:
        self.people, self.score, self.missed, self.seconds = people, np.zeros(len(people.training)), list[float](), 0.0
        self.height, self.slopes = people.fitted(self.score, np.zeros(people.design.shape[1]))

    def stand(self, odds: np.ndarray) -> None:
        """The chain is at the effects ``odds`` per code, however it got there."""
        self.score = self.people.given(odds)
        self.height, self.slopes = self.people.fitted(self.score, self.slopes)

    def allows(self, step: np.ndarray, first: int, believed: float, rng: np.random.Generator) -> bool:
        """Makes a move by ``step`` in the effects per code of the records from ``first`` on, or not. ``believed``: how far the chain's own likelihood rose by it."""
        began = time.perf_counter()
        score = self.score + self.people.given(step, first)
        height, slopes = self.people.fitted(score, self.slopes)
        self.seconds += time.perf_counter() - began
        self.missed.append(height - self.height - believed)
        if not np.log(rng.random()) < self.missed[-1]:
            return False
        self.score, self.height, self.slopes = score, height, slopes
        return True


@dataclass(frozen=True)
class YesNo(Products):
    """The effects are counted as a measured trait's, on 0 and 1: the log odds' times the mean weight p(1 - p), which is the noise. Records keep the products with each other that all traits share, so each
    effect is also counted in the size of ``weight``, the square root of the record's own mean weight over that of all people."""

    own: np.ndarray
    """The products with the trait less the chances; ``scores`` has what the effects that the chances are at explain of them beside it."""
    weight: np.ndarray
    open: float
    """The people's mean p(1 - p) at these chances."""
    bend: np.ndarray
    strongest: np.ndarray
    """How many units from zero a record's own best effect may be."""
    most: np.ndarray
    """How many units from zero a record's effect counts at most."""
    again: Callable[[np.ndarray, float], YesNo]
    """``read`` about other effects."""

    @classmethod
    def read(cls, folder: Path, trait: Trait, gram: np.ndarray, take: int, pool: ThreadPoolExecutor, odds: np.ndarray | None = None, spread: float = 0.0) -> YesNo:
        """With one read of the genotypes, and one before it for the chances at the effects ``odds``, on the log odds per code, and the ``spread`` about them."""
        training, codes = np.flatnonzero(trait.training), np.load(folder / "codes.npy", mmap_mode="r")
        values = trait.values[training]
        covariates, rows = np.load(folder / "people.npz")["covariates"][training], list(pieces(len(gram), 256))
        powers, design = chances(values, covariates)
        noise = float((powers[:, 1] - powers[:, 2]).mean())
        if odds is not None:
            powers, design = chances(values, covariates, sum(pool.map(lambda here: together(np.asarray(codes[here]), odds[here]), pieces(len(gram), 4096)))[training], spread)
        weights = powers[:, 1] - powers[:, 2]
        # People outside the fit have zeros, so that the codes are read where they lie.
        told = np.zeros((codes.shape[1], 7 + design.shape[1]))
        told[training] = np.column_stack([powers, values - powers[:, 1], design * weights[:, None]])

        def one(rows: slice) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            sums, code = counted(np.asarray(codes[rows]), told), np.arange(256.0)
            apart = code - np.rint(sums[:, :, 0] @ code / training.size)[:, None]
            along = (apart[:, None] @ sums[:, :, 6:])[:, 0]
            information = (np.square(apart) * (sums[:, :, 1] - sums[:, :, 2])).sum(axis=1) - np.square(along[:, 1:]).sum(axis=1)
            information[np.diag(gram)[rows] <= 0.0] = 0.0
            return along[:, 0], information, bends(np.ascontiguousarray(sums[:, :, :6]), information)

        scores, information, bend = (np.concatenate(found) for found in zip(*pool.map(one, rows)))
        there = information > 0.0
        weight = np.ones(len(gram))
        weight[there] = np.sqrt(information[there] / (noise * np.diag(gram)[there].astype(np.float64)))
        own = np.where(there, scores, 0.0) / weight
        explained = 0.0 if odds is None else gram @ (odds * noise * weight).astype(np.float32)
        scale, given = units(information), np.zeros(len(gram)) if odds is None else np.abs(odds)
        pull = np.where(there, scores, 0.0) / scale
        strongest, most = summits(bend, pull) + given * scale, flat_from(bend, pull) + (given + PAST / CODES_PER_ALLELE) * scale
        return cls(**vars(Products.of(gram, own + explained, noise * training.size, training.size, take)), own=own, weight=weight, open=float(weights.mean()), bend=bend, strongest=strongest, most=most, again=partial(cls.read, folder, trait, gram, take, pool))

    def asked(self) -> People:
        """The people whose answers these are."""
        folder, trait = self.again.args[:2]
        return People(folder, trait)

    def noise(self, explained: np.ndarray) -> float:
        return self.square / self.people

    def per_deviation(self) -> np.ndarray:
        return super().per_deviation() + 2.0 * np.log(self.weight)

    def prior(self, at: int, *law) -> tuple:
        return self.mixed(at, *parts_of(*law))

    def mixed(self, at: int, variance: np.ndarray, weight: np.ndarray, along: np.ndarray) -> tuple:
        rows = self.stretches[at]
        return laid(*self.measures(rows), self.strongest[rows].max() + BEYOND, variance, weight, along)

    def measures(self, rows: np.ndarray | slice) -> tuple[np.ndarray, np.ndarray]:
        """What some records' products say about an effect of 1, and how many ``units`` it is."""
        noise = self.noise(np.zeros(1))
        omega, per_odd = np.maximum(np.diag(self.gram)[rows].astype(np.float64), 1e-9) / noise, noise * self.weight[rows]
        return omega, units(omega * per_odd**2) / per_odd

    def farthest(self) -> np.ndarray:
        return self.most / self.measures(slice(None))[1]

    def rise(self, noise: float, before: np.ndarray, after: np.ndarray, image_before: np.ndarray, image_after: np.ndarray) -> float:
        diagonal = np.diag(self.gram).astype(np.float64)
        return float(risen(self.bend, self.own / noise, self.measures(slice(None))[1], diagonal, self.scores - self.own, before, after, image_before.astype(np.float64), image_after.astype(np.float64)))

    def beyond(self, effect: np.ndarray) -> np.ndarray:
        """Which of ``step``'s effects are at ``most`` [records]. They stand for all of the law's mass from there outwards on their side, not for its density there: whoever learns a law from the effects
        themselves has to count them so, or it comes out too narrow."""
        return np.abs(effect) * self.measures(slice(None))[1] >= (1.0 - 1e-9) * self.most

    def priors(self, law: Law | Mixture) -> Callable[[int], tuple]:
        if isinstance(law, tuple):
            return super().priors(law)
        to_code, rows, along = np.exp(self.per_deviation())[:, None], self.stretches, np.zeros(law.weight.shape[1])
        return lambda at: self.mixed(at, law.variance[rows[at]] * to_code[rows[at]], law.weight[rows[at]], along)

    def step(self, at: int, gram: np.ndarray, products: np.ndarray, noise: float, prior: tuple, effect: np.ndarray, sweeps: int, burn: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.proposed(at, gram, products, noise, prior, effect, sweeps, burn, seed, 1)[:3]

    def proposed(self, at: int, gram: np.ndarray, products: np.ndarray, noise: float, prior: tuple, effect: np.ndarray, sweeps: int, burn: int, seed: int, way: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """``step``, forwards or backwards, and how far its likelihood rose on the way."""
        rows = self.stretches[at]
        return sampled(gram, products, self.own[rows] / noise, noise, self.pairs[at], self.bend[rows], self.most[rows], *prior, effect, sweeps, burn, seed, way)

    def per_code(self, effect: np.ndarray) -> np.ndarray:
        return effect / self.weight

    def of_code(self, effect: np.ndarray) -> np.ndarray:
        return effect * self.weight

    def scattered(self, means: np.ndarray, squares: np.ndarray) -> tuple[float, float]:
        """The variance of a person's log odds over the draws of several chains, about the mean of them all, and what of it lies between the chains. ``means`` [chains, records] are per code, ``squares`` each
        chain's mean sum of ``apart``. Chains that have settled at the same place have next to nothing between them."""
        own = (means * self.weight).astype(np.float32)
        shared, unit = own @ (own @ self.gram).T, self.noise(means) * self.open * self.people
        return float((squares.mean() - shared.mean()) / unit), float((shared.trace() / len(own) - shared.mean()) / unit)

    def about(self, means: np.ndarray, effect: np.ndarray, square: float) -> tuple[YesNo, np.ndarray]:
        own, noise = means * self.weight, self.noise(means)
        beyond = square - float(own @ (self.gram @ own.astype(np.float32)))
        found = self.again(means / noise, max(beyond, 0.0) / (noise * self.open * self.people))
        return found, effect / self.weight * found.weight
