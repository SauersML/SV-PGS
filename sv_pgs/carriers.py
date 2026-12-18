"""A rare record's likelihood on a yes/no trait (``yes_no_terms``), summed over its own carriers and told in three groups of people.

With p a person's chance at the reference, x the genotype, d the covariates, orthonormal in the weights, and h the record's products with them, an effect of u loses

    K(u) = min over t of the sum over the carriers of f(p, u x - t g) + r(t),   f(p, v) = log(1 + p (e^v - 1)) - p v,   g = d h.

The covariates follow an effect along h, for that is where the carriers push them; at t = u each genotype has its covariates' part taken off. Everybody without the allele pays r(t) = s (e^(a t) - 1 - a t) / a^2, which
has the second and the third derivative of their own sum, and is that sum where they are rare cases with one covariate, the constant. In all, K is right up to the third derivative, and for few carriers far beyond.

Carriers of about one genotype and about one chance are taken together (``cells_of``). Three groups with one chance each and one genotype c are then fitted to K where the likelihood counts (``curve_of``): these are the numbers
that the chains' visits take.

Where a person's log odds are still spread, K is the mean over them. The spread is the same for everybody, so the cells are spread and not the people: each goes in parts to some points of the log odds.

At the best t the covariates' slopes are zero, the constant's too, so K's own is the sum of (x - z) (p' - p) over everybody for any z, p' their chances at u. However far other effects move a record, it is at most what
it would be if all became cases, or controls, who have more than z: counted from no allele the carriers bound it, and from two the cases (``steepest``)."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.special import expit

from sv_pgs._typing import BoolArray, F32Array, F64Array, U8Array
from sv_pgs.compiled import compiled
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.exponentials import WIDEST, growth, logarithm
from sv_pgs.lanes import smaller

GROUPS = 3
"""The most groups of people with one chance each."""

RAREST = 1e-6
"""The least q and 1 - q. Below it K is what it is there to single precision."""

_NUMBERS = 2 * GROUPS + 1
"""What a fit finds: the logs of the groups' numbers of people, their log odds, and the log of c."""

_FAST = {"contract", "reassoc", "nsz"}
"""A sum over cells or knots may take them in any order, so that it takes as many at once as a register has lanes."""

# Even within a cell log odds have a variance of width^2 / 12, and log(1 + e^x) bends by 1/4 at most: a carrier is told right to 7e-4 nats.
_WIDTH, _SPAN = 0.25, 128
"""The cells of the log odds, from -16 to 16: how wide, and how many."""

_PARTS = 16
"""The cells of the genotypes from 0 to 2, an eighth of an allele wide: imputed ones lie between whole numbers."""

KEPT = ("people", "genotype", "along the covariates", "chance")
"""Of each cell the number of its people, and then their means."""

ROOM = _PARTS * _SPAN
"""The most cells that there are."""

# Even points 1.25 deviations apart have a normal density's mass to 1e-5. A rare chance's mean lies at one variance above the middle, so for a deviation of 2 the points must reach far beyond that: to 5.
_POINTS = 1.25 * np.arange(-4, 5)
"""Where a person's spread log odds are asked, in standard deviations."""

_LEFT = 1e-4
"""The nats that the covariates' best place may still win where it counts as found: far below what a fit is off by."""

# The posterior has e^-10 of its peak there.
_NATS = 10.0
"""A curve is fitted where the likelihood is at most this far below its best."""

_FLAT = 0.01
"""So few carriers are left to become cases, or controls, where K counts as straight from there on."""

_KNOTS = 24
"""The effects at which K is asked for a fit, evenly between the two ends."""

_STEPS = 60
"""The most steps of a fit. Each lessens the squared error, so one that isn't through has its best curve so far."""

_WIDER, _HALVINGS = 1.5, 6
"""How much longer each step is on the way to an end, and how often the last one is halved: 1.5 / 2^6 is 2 %, and 2 % further out a parabola of 10 nats has .4 more."""

_DAMPED, _EASED, _STUCK = 1e-3, 4.0, 1e6
"""The damping that a fit begins with, a thousandth of the squares, what it is multiplied or divided by, and where it gives up: a step of a millionth moves nothing."""

# The squares' parabola says nothing so far away. A group that hardly counts can ask for thousands, and must not keep the others from their steps.
_FARTHEST = 2.0
"""No size or chance changes by more than e to this power at once, each cut by itself."""

_WON, _NEAR = 1e-3, 0.003
"""A fit is over when a whole and nearly undamped step wins less than so much of the squared error, or when the curve is off by so many nats: a thirtieth of what a visit would notice."""

# A Gauss rule of three nodes for a normal density has a sixth, two thirds and a sixth. The chances have their long tail above, so the highest group is the smallest and far up.
_FROM = ((0.17, 0.35), (0.5, 0.5), (0.95, 0.15))
"""Where the three groups begin: the part of the carriers with a lower chance, and the part of them that the group stands for."""

_STEEP = 1.0
"""The nats that it costs a fit to end e times as steep as the people's likelihood can: a tenth too steep counts like a tenth of a nat at one effect."""

_APART = 0.3
"""How far apart in log odds they begin at least: two groups at one place would go one way for ever."""


@compiled(nogil=True)
def steepest(falls, rises, cases, controls):
    """The steepest slopes of K below and above no effect. ``falls`` and ``rises``: the sums of x p and x (1 - p) over the carriers. ``cases`` and ``controls``: two alleles times everybody's sums of p and 1 - p."""
    return min(falls, controls - rises), min(rises, cases - falls)


class People(NamedTuple):
    """Each one's ``chances`` [people] at the middle of their log odds, 0 for who doesn't count, and the cells of these, the ``layers`` [people]. Everybody's log odds are spread alike, over some points: by what the odds are
    multiplied there, ``risen`` [points], and which ``part`` of a person each is."""

    chances: F32Array
    layers: U8Array
    risen: F64Array
    part: F64Array


def spread_people(odds: F64Array, counts: BoolArray, variance: float) -> People:
    """People with these log ``odds``, of whom some have ``counts``, that spread normally with this ``variance``."""
    points = _POINTS if variance > 0.0 else np.zeros(1)
    part = np.exp(-0.5 * np.square(points))
    chances = np.where(counts, np.clip(expit(odds), RAREST, 1.0 - RAREST), 0.0).astype(np.float32)
    return People(chances, np.clip(np.floor(odds / _WIDTH) + _SPAN // 2, 0, _SPAN - 1).astype(np.uint8), np.exp(np.sqrt(variance) * points), part / part.sum())


@compiled(nogil=True)
def _gathered(count, room, seat, cells):
    """The first ``count`` cells in use, from their sums in the ``room``, which has zeros afterwards."""
    for cell in range(count):
        at = seat[cell]
        cells[0, cell] = room[at, 0]
        for number in range(1, len(KEPT)):
            cells[number, cell] = room[at, number] / room[at, 0]
        room[at] = 0.0


@compiled(nogil=True)
def cells_of(code, without, scale, people, beside, slopes, room, seat, cells):
    """The carriers in a row ``code`` of codes, those that aren't the code ``without`` the allele, by genotype and log odds: ``cells`` [``KEPT``, ``ROOM``], and how many there are.
    A code is worth ``scale``. g is a person's row of ``beside`` [people, covariates] times the ``slopes``. ``room`` [``ROOM``, ``KEPT``] has zeros, before and after, and ``seat`` [``ROOM``] is filled here.
    Where log odds are spread, the people of a cell go to all points together, each point from their mean chance."""
    count = 0
    for i in range(code.shape[0]):
        risen = np.int64(code[i]) - without
        if risen == 0 or people.chances[i] == 0.0:
            continue
        along = 0.0
        for column in range(slopes.shape[0]):
            along += np.float64(beside[i, column]) * slopes[column]
        at = min((abs(risen) - 1) * _PARTS // np.int64(2 * CODES_PER_DOSAGE), _PARTS - 1) * _SPAN + np.int64(people.layers[i])
        if room[at, 0] == 0.0:
            seat[count] = at
            count += 1
        room[at, 0] += 1.0
        room[at, 1] += risen * scale
        room[at, 2] += along
        room[at, 3] += people.chances[i]
    _gathered(count, room, seat, cells)
    if people.part.shape[0] == 1:
        return count
    middle, rows, count = cells[:, :count].copy(), seat[:count] // _SPAN, 0
    for cell in range(rows.shape[0]):
        for point in range(people.part.shape[0]):
            chance = np.float64(middle[3, cell]) * people.risen[point]
            chance = min(max(chance / (1.0 - np.float64(middle[3, cell]) + chance), RAREST), 1.0 - RAREST)
            at = rows[cell] * _SPAN + min(max(np.int64(np.floor((np.log(chance) - np.log1p(-chance)) / _WIDTH)) + _SPAN // 2, 0), _SPAN - 1)
            if room[at, 0] == 0.0:
                seat[count] = at
                count += 1
            share = people.part[point] * middle[0, cell]
            room[at, 0] += share
            for number in range(1, len(KEPT) - 1):
                room[at, number] += share * middle[number, cell]
            room[at, len(KEPT) - 1] += share * chance
    _gathered(count, room, seat, cells)
    return count


@compiled(nogil=True, error_model="numpy", fastmath=_FAST)
def _summed(u, t, cells):
    """The carriers' sum of f, its slopes in u and t, and its second derivatives in u, in both, and in t."""
    far, back, one = np.float32(u), np.float32(t), np.float32(1.0)
    value = first = second = curved = mixed = stiff = np.float32(0.0)
    for cell in range(cells.shape[1]):
        people, x, g, chance = cells[0, cell], cells[1, cell], cells[2, cell], cells[3, cell]
        v = far * x - back * g
        within = smaller(v, WIDEST)
        risen = growth(within)
        part = chance * risen
        now = chance * (one + risen) / (one + part)
        moved, steep = people * (now - chance), people * now * (one - now)
        value += people * ((logarithm(part) + (v - within)) - chance * v)
        first += moved * x
        second -= moved * g
        curved += steep * x * x
        mixed -= steep * x * g
        stiff += steep * g * g
    return np.float64(value), np.float64(first), np.float64(second), np.float64(curved), np.float64(mixed), np.float64(stiff)


@compiled(nogil=True, error_model="numpy")
def _lost(u, t, cells, square, turn, quick):
    """K at ``u``, its slope and its curvature there, the best t and how fast it goes along. ``t``: where to begin. ``square`` and ``turn``: s and a of the others. ``quick``: how much the logarithm of a curvature can
    change with t at most.

    A step of Newton's is shortened by log(1 + x) / x, x its length times ``quick``: such steps always go down for sums of logistic likelihoods and exponentials (Bach 2010), and close to the best they are whole."""
    while True:
        value, slope, second, curved, mixed, stiff = _summed(u, t, cells)
        turned = turn * t
        rise = np.expm1(turned)
        if square > 0.0:
            value += square * ((rise - turned) / (turn * turn) if abs(turned) > np.finfo(np.float32).eps else 0.5 * t * t)
            second, stiff = second + square * (rise / turn if turned != 0.0 else t), stiff + square * (1.0 + rise)
        if stiff <= 0.0:
            return value, slope, curved, t, 0.0
        step = second / stiff
        if 0.5 * step * second <= _LEFT:
            return value - 0.5 * step * second, slope - step * mixed, curved - mixed * mixed / stiff, t - step, -mixed / stiff
        length = quick * abs(step)
        t -= step * np.log1p(length) / length


@compiled(nogil=True, error_model="numpy")
def _end(way, pull, cells, square, turn, quick, usual, most):
    """How far an effect goes this ``way`` until the likelihood is ``_NATS`` below its best, or K is straight: its slope is at ``most`` this. The steps grow by ``_WIDER``, and ``_HALVINGS`` then tell the place."""
    u = t = follows = best = low = 0.0
    step = 0.5 / usual
    while True:
        u += way * step
        value, slope, _curved, t, follows = _lost(u, t + way * step * follows, cells, square, turn, quick)
        height = pull * u - value
        best = max(best, height)
        if height < best - _NATS:
            break
        if most - way * slope < _FLAT * usual:
            return abs(u)
        low = abs(u)
        step *= _WIDER
    high = abs(u)
    for _half in range(_HALVINGS):
        middle = way * 0.5 * (low + high)
        value, slope, _curved, t, follows = _lost(middle, t + (middle - u) * follows, cells, square, turn, quick)
        u, height = middle, pull * middle - value
        best = max(best, height)
        if height < best - _NATS:
            high = abs(middle)
        else:
            low = abs(middle)
    return high


@compiled(nogil=True, error_model="numpy", fastmath=_FAST)
def _told(theta, places, values, falls, rises, rates, left):
    """How far three groups are from the ``values`` at the ``places``, ``left``, and how that changes with ``theta`` (``_NUMBERS``), ``rates`` [numbers, places]. Two more entries say how much steeper they end than ``falls`` on the
    side below zero and ``rises`` above. The sum of the squares."""
    one, bend = np.float32(1.0), np.float32(np.exp(theta[2 * GROUPS]))
    for k in range(places.shape[0]):
        left[k], rates[2 * GROUPS, k] = -values[k], np.float32(0.0)
    for group in range(GROUPS):
        size, chance = np.float32(np.exp(theta[group])), np.float32(1.0 / (1.0 + np.exp(-theta[GROUPS + group])))
        inside = chance * (one - chance)
        for k in range(places.shape[0]):
            v = bend * places[k]
            within = smaller(v, WIDEST)
            risen = growth(within)
            part = chance * risen
            value, moved = size * ((logarithm(part) + (v - within)) - chance * v), size * inside * risen / (one + part)
            left[k] += value
            rates[group, k], rates[GROUPS + group, k] = value, moved - size * inside * v
            rates[2 * GROUPS, k] += moved * v
    for side, most in enumerate((falls, rises)):
        k, steep = places.shape[0] + side, 0.0
        for group in range(GROUPS):
            chance = 1.0 / (1.0 + np.exp(-theta[GROUPS + group]))
            rates[group, k] = np.float64(bend) * np.exp(theta[group]) * (chance if side == 0 else 1.0 - chance)
            rates[GROUPS + group, k] = rates[group, k] * (1.0 - chance if side == 0 else -chance)
            steep += np.float64(rates[group, k])
        left[k], over = _STEEP * max(np.log(steep / most), 0.0), _STEEP / steep if steep > most else 0.0
        for number in range(2 * GROUPS):
            rates[number, k] *= over
        rates[2 * GROUPS, k] = over * steep
    total = np.float32(0.0)
    for k in range(left.shape[0]):
        total += left[k] * left[k]
    return np.float64(total)


@compiled(nogil=True, error_model="numpy")
def _fitted(places, values, falls, rises, theta):
    """``theta`` with the least squares of ``_told``, by Levenberg's damped steps: one that doesn't lessen them is taken again with more damping, and one that does is followed by one with less."""
    count, damped = places.shape[0] + 2, _DAMPED
    rates, left, tried_rates, tried_left = np.empty((_NUMBERS, count), np.float32), np.empty(count, np.float32), np.empty((_NUMBERS, count), np.float32), np.empty(count, np.float32)
    squares, lean = np.empty((_NUMBERS, _NUMBERS)), np.empty(_NUMBERS)
    total = _told(theta, places, values, falls, rises, rates, left)
    for _step in range(_STEPS):
        for a in range(_NUMBERS):
            lean[a] = 0.0
            for k in range(count):
                lean[a] += np.float64(rates[a, k]) * left[k]
            for b in range(a + 1):
                found = 0.0
                for k in range(count):
                    found += np.float64(rates[a, k]) * rates[b, k]
                squares[a, b] = squares[b, a] = found
        for a in range(_NUMBERS):
            squares[a, a] += damped * squares[a, a] + np.finfo(np.float32).tiny
        step = np.linalg.solve(squares, lean)
        tried, widest, whole = theta - np.minimum(np.maximum(step, -_FARTHEST), _FARTHEST), np.log(1.0 / RAREST - 1.0), np.abs(step).max() <= _FARTHEST
        for group in range(GROUPS, 2 * GROUPS):
            tried[group] = min(max(tried[group], -widest), widest)
        now = _told(tried, places, values, falls, rises, tried_rates, tried_left)
        if now < total:
            gained, total, damped = total - now, now, damped / _EASED
            theta[:] = tried
            rates[:], left[:] = tried_rates, tried_left
            if (whole and gained < _WON * total and damped < _DAMPED) or total < _NEAR * _NEAR * count:
                break
        else:
            damped *= _EASED
            if damped > _STUCK:
                break
    return np.sqrt(total / count)


@compiled(nogil=True, error_model="numpy")
def _leant(theta, moved):
    """The curvature of the groups of ``theta`` for a c of 1, their log odds ``moved`` together, and their third derivative over it: the mean of 1 - 2 q."""
    weight = leant = 0.0
    for group in range(GROUPS):
        chance = min(max(1.0 / (1.0 + np.exp(-(theta[GROUPS + group] + moved))), RAREST), 1.0 - RAREST)
        inside = np.exp(theta[group]) * chance * (1.0 - chance)
        weight, leant = weight + inside, leant + inside * (1.0 - 2.0 * chance)
    return weight, leant / weight


@compiled(nogil=True, error_model="numpy")
def _begun(cells, usual, curved, level):
    """The ``_NUMBERS`` that a fit begins with: groups by the carriers' own chances (``_FROM``), their log odds then moved together until K's second derivative ``curved`` and its third, ``level`` times c times the
    second, are theirs. For a record that many people have, the covariates follow the effect. That leaves K a sum of logarithms of far higher chances: where all carriers are rare cases and the constant follows,
    it is one of as many people as there are cases, each with the allele's frequency for a chance."""
    order = np.argsort(cells[3])
    people, theta, widest = np.float64(cells[0].sum()), np.empty(_NUMBERS), np.log(1.0 / RAREST - 1.0)
    for group, (reached, part) in enumerate(_FROM):
        before = 0.0
        for cell in order:
            before += cells[0, cell]
            if before >= reached * people:
                chance = np.float64(cells[3, cell])
                theta[group], theta[GROUPS + group] = np.log(part), np.log(chance) - np.log1p(-chance)
                break
        if group > 0:
            theta[GROUPS + group] = max(theta[GROUPS + group], theta[GROUPS + group - 1] + _APART)
    weight, own = _leant(theta, 0.0)
    if 2.0 * own > level > own:
        usual *= level / own  # people with two alleles lean more than the mean carrier, but not by more than twice
    else:
        # The nearest such move: with a few likely cases among rare ones the third derivative rises and falls on the way, and a far one is another curve.
        below, reach, crossed = own < level, 0.0, 0.0
        while crossed == 0.0 and reach < widest + widest:
            reach += _APART
            for way in (-reach, reach):
                if crossed == 0.0 and (_leant(theta, way)[1] < level) != below:
                    crossed = way
        width = np.copysign(_APART, crossed) if crossed != 0.0 else 0.0
        while abs(width) > _APART * _APART:
            width *= 0.5
            if (_leant(theta, crossed - width)[1] < level) != below:
                crossed -= width
        for group in range(GROUPS):
            theta[GROUPS + group] = min(max(theta[GROUPS + group] + crossed, -widest), widest)
        weight, own = _leant(theta, 0.0)
    for group in range(GROUPS):
        theta[group] += np.log(curved / (weight * usual * usual))
    theta[2 * GROUPS] = np.log(usual)
    return theta


@compiled(nogil=True, error_model="numpy")
def curve_of(pull, cells, square, cube, cases, controls, own):
    """``own`` (``yes_no_terms.Terms``) of a record with these ``cells`` of carriers and this ``pull``, all in standard errors, and how far the curve is from K, the root of the mean square. ``square`` and ``cube`` are the
    sums of w g^2 and w (1 - 2 p) g^3 over everybody. What the cells don't have of them is the others' and the scatter of g within a cell, by up to the third derivative the same thing. ``cases`` and ``controls``: ``steepest``'s."""
    weight = usual = quick = rises = falls = curved = lean = 0.0
    for cell in range(cells.shape[1]):
        people, x, g, chance = np.float64(cells[0, cell]), np.abs(np.float64(cells[1, cell])), np.abs(np.float64(cells[2, cell])), np.float64(cells[3, cell])
        inside = people * chance * (1.0 - chance) * x * x
        weight, usual, quick = weight + inside, usual + inside * x, max(quick, g)
        rises, falls = rises + people * x * (1.0 - chance), falls + people * x * chance
        along, share = np.float64(cells[2, cell]), people * chance * (1.0 - chance)
        square, cube = square - share * along * along, cube - share * (1.0 - 2.0 * chance) * along**3
        beside = np.float64(cells[1, cell]) - along
        curved, lean = curved + share * beside * beside, lean + share * (1.0 - 2.0 * chance) * beside**3
    usual, sign = usual / weight, 1.0 if cells[1, 0] > 0.0 else -1.0
    square = max(square, 0.0)
    curved, lean = curved + square, lean - cube
    turn = -cube / square if square > 0.0 else 0.0
    quick = max(quick, abs(turn))
    falls, rises = below, above = steepest(falls, rises, cases, controls)
    if sign < 0.0:
        rises, falls = falls, rises
    ends = _end(-1.0, pull, cells, square, turn, quick, usual, falls), _end(1.0, pull, cells, square, turn, quick, usual, rises)
    places, values = np.empty(_KNOTS, np.float32), np.empty(_KNOTS, np.float32)
    # From no effect outwards, on each side, so that the covariates' place is near the last one's.
    first = 0
    while -ends[0] + (ends[0] + ends[1]) * first / (_KNOTS - 1) < 0.0:
        first += 1
    for way in (1, -1):
        t = follows = before = 0.0
        at = first if way > 0 else first - 1
        while 0 <= at < _KNOTS:
            u = -ends[0] + (ends[0] + ends[1]) * at / (_KNOTS - 1)
            value, _slope, _curved, t, follows = _lost(u, t + (u - before) * follows, cells, square, turn, quick)
            places[at], values[at], before = sign * u, value, u
            at += way
    theta = _begun(cells, usual, curved, sign * lean / (curved * usual))
    off, bend, most = _fitted(places, values, below, above, theta), np.exp(theta[2 * GROUPS]), 0.0
    own[0], own[1] = pull, sign * bend
    for group in range(GROUPS):
        chance, size = 1.0 / (1.0 + np.exp(-theta[GROUPS + group])), np.exp(theta[group])
        own[2 + group], own[2 + GROUPS + group] = chance, size
        most += size * bend * (1.0 - chance if (pull > 0.0) == (sign > 0.0) else chance)
    # Where all carriers are cases the likelihood is flat far out. Rounding must not let it rise for ever.
    if abs(pull) > most:
        for group in range(GROUPS):
            own[2 + GROUPS + group] *= abs(pull) / most
    return off
