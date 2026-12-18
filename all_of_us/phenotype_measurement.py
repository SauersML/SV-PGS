"""The measurement model of a quantitative trait's occasions.

Occasion j of person i is a positive reading y_ij in the trait's canonical unit, and

    z_ij = h(y_ij) = d_ij' gamma + T_i + e_ij,   T_i ~ N(0, tau^2),   e_ij ~ sum_k pi_k N(0, s_k).

- h is the Box-Cox transform m + m ((y / m)^lambda - 1) / lambda (m + m log(y / m) at lambda = 0), m the readings'
  geometric mean. It touches the reading at m, h(m) = m and h'(m) = 1, so at every lambda the level and the noise are
  in the trait's unit, and its log Jacobian (lambda - 1) log(y / m) sums to 0 over the readings.
- T_i is the person's long-run level. The target is E[T_i | occasions], with reliability
  1 - Var(T_i | occasions) / tau^2 (the Tweedie identities).
- tau^2 = exp(u + sum_k pi_k log s_k): u is the log of the level's variance over the noise's geometric mean variance. Only people with
  several readings tell the level from the noise, and where few or none have them, u stays open. Its prior is the standard logistic, under
  which every share e^u / (1 + e^u) of the two is as likely as another, and the targets are averaged over its posterior (``_averaged``), for
  every trait alike: with many repeated readings that is the fit at its maximum, with none the prior speaks.
- The noise is a mixture of a few normals. There is one, and one more as long as the readings ask for it: a size and its share are two
  parameters, so they have to raise the log-likelihood by more than the log of the number of readings (Schwarz 1978). A gross error (a
  typo, a unit confusion) gets a size of its own and hardly moves its person's level; it is not cut at a hand-set range. A size can take
  any value. On a lattice of sizes a noise of one size could only sit on a node: the likelihood depended on where the nodes lay, and a
  fit that had ended on one node never left it, whatever the readings said.

A noise variance is s_k = r + e^(a_k), and r is the readings' rounding. Recorded values are rounded to a resolution delta (the smallest
gap between distinct recorded values), on the transformed scale to a width w = (y / m)^(lambda - 1) |c| delta, c the
reading's derivative in its recorded value (1 for a reading that is one; an eGFR is computed from recorded creatinine).
A rounded reading's likelihood is a probability, so together their densities are at most prod 1 / w. So r is the mean of w^2 over 2 pi:
at its peak a normal of that variance has density 1 over w's root mean
square, which is at least w's geometric mean. A smaller one takes equal rounded readings for exact repeats, and
gains without limit from them: from the smallest w a wrong lambda could win. (The geometric mean would hold the bound
too, but where many readings sit at the lowest recordable value they are the equal ones, and the widest. The mean's
price is that one reading of a great width, such as a mistyped one at a negative lambda, raises everyone's floor.)

Everything is climbed together, gamma, lambda, u, the sizes and their shares, on the exact likelihood (``_Model.climb``):
- p(T_i | z_i) by a trapezoid rule whose nodes lie close together near a reading, as the narrowest noise that matters
  there needs, and ever wider apart away from it (``level_posterior``). So a person costs a number of nodes that grows with their
  occasions and the log of how much narrower that noise is than the level's own spread, not with that ratio itself. Each person's step is
  certified by a contour bound and the ends by a tail bound.
- Every person's score, the derivative of their log-likelihood in the parameters, is an expectation under that posterior (Fisher's
  identity), so one pass gives the likelihood, its exact gradient and the sum of the scores' products, which estimates its curvature
  (Berndt, Hall, Hall and Hausman 1974). A point whose integrals don't exist is refused, never approximated.

Tolerances hold numerical error below statistical error. A climb ends where the step ahead promises less than FIT_TOLERANCE
nats, and the persons' log-likelihoods together are off by at most its square.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import NamedTuple

import numba
import numpy as np
import scipy.linalg
import scipy.special
from scipy.stats import chi2
from threadpoolctl import threadpool_limits

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.compiled import compiled, launch

LOGGER = logging.getLogger(__name__)

# What a climb may leave of the log-likelihood, in nats: its parameters are then within sqrt(2 / 64), a sixth, of one of their posterior
# standard deviations of the maximum.
FIT_TOLERANCE = 1.0 / 64.0
# What one person's level nodes may take, in bytes. It bounds which points are tried, so it is part of the model: neither the memory that is
# free nor the number of threads decides it. Noise that fits its readings needs a few hundred nodes a person (``level_posterior``), a
# thousandth of that; a point that asks for more is a trial step gone far astray.
# 64 MiB for one person's level nodes, about a thousand times what a density that fits its readings needs, chosen by hand: refuse a density by what its nodes
# would add to the likelihood instead.
NODE_BYTES = 1 << 26
# The share's average ends on a side where the next weight is below this part of all. Left out, a tail of weight w moves an average
# by at most sqrt(w) of its posterior standard deviation (Cauchy and Schwarz), here an eighth of one.
SHARE_TOLERANCE = FIT_TOLERANCE
_EPSILON = float(np.finfo(np.float64).eps)
_HALF_PRECISION = _EPSILON**0.5
_LOG_TWO_PI = float(np.log(2.0 * np.pi))
# float64 itemsize.
_FLOAT64_BYTES = 8


def box_cox(values: F64Array, exponent: float) -> tuple[F64Array, F64Array, F64Array]:
    """(h(y), log h'(y), dh(y) / dlambda) for positive readings y (module docstring)."""
    log_ratios = np.log(values)
    centre = np.mean(log_ratios)
    log_ratios -= centre
    powers = exponent * log_ratios
    growth = scipy.special.exprel(powers)  # (e^x - 1) / x
    # Its derivative (e^x - (e^x - 1) / x) / x, which is 1/2 + x/3 near 0.
    bend = np.divide(np.exp(powers) - growth, powers, out=np.full_like(powers, 0.5), where=np.abs(powers) > _HALF_PRECISION)
    scale = np.exp(centre)
    return scale * (1.0 + log_ratios * growth), (exponent - 1.0) * log_ratios, scale * np.square(log_ratios) * bend


READING_ROUNDINGS = 8
"""The rounded float64 operations a recorded value carries before it reaches the model, bounded: a unit conversion and
a same-day mean's sum and division (all_of_us), each at most half an ulp of the value, with margin. Two values closer
than this many ulps of the larger are one value written two ways ((0.1 + 0.2) / 2 against 0.15, 66 x 2.54 against
167.64), never a recording resolution: that gap would put the noise's floor at a variance near 1e-30."""


def _resolvable_gaps(distinct: F64Array) -> BoolArray:
    """For sorted distinct values, which consecutive gaps exceed READING_ROUNDINGS ulps of the larger value."""
    return np.diff(distinct) > READING_ROUNDINGS * np.finfo(np.float64).eps * np.abs(distinct[1:])


@dataclass(frozen=True)
class Occasions:
    """Every occasion's person (0..m-1, each present, in order), positive reading and fixed-effect design row, the value the
    reading was computed from as recorded, and the reading's derivative in it: the value itself and 1 for a reading
    that is the recorded value; recorded creatinine and the CKD-EPI 2021 equation's derivative for an eGFR; the treated
    value and the correction's derivative for an untreated equivalent."""

    person_index: I64Array
    values: F64Array
    design: F64Array
    recorded: F64Array
    slopes: F64Array

    def __post_init__(self) -> None:
        if not np.all(self.values > 0.0):
            raise ValueError("readings must be positive: the Box-Cox transform is defined on y > 0")
        if self.person_index[0] != 0 or not np.all(np.isin(np.diff(self.person_index), (0, 1))):
            raise ValueError("the occasions must be sorted by person, and every person index below the largest must have one")
        if self.design.shape[0] != self.values.shape[0]:
            raise ValueError("the design needs one row per occasion")
        if np.linalg.matrix_rank(self.design) < self.design.shape[1]:
            raise ValueError("the fixed-effect design must have full column rank")
        if self.recorded.shape != self.values.shape or self.slopes.shape != self.values.shape:
            raise ValueError("every reading needs its recorded value and its derivative in it")
        if not np.all(np.isfinite(self.slopes) & (self.slopes != 0.0)):
            raise ValueError("a reading's derivative in its recorded value must be finite and nonzero")
        if not np.any(_resolvable_gaps(np.unique(self.recorded))):
            raise ValueError("the recorded values need two distinct values to show their recording resolution")

    @property
    def person_count(self) -> int:
        return int(self.person_index[-1]) + 1

    @property
    def resolution(self) -> float:
        """The recording resolution: the smallest gap between distinct recorded values, two values within
        float64's rounding of each other counting as one (``_resolvable_gaps``). A reading's own is its slope times it."""
        distinct = np.unique(self.recorded)
        return float(np.min(np.diff(distinct)[_resolvable_gaps(distinct)]))


@dataclass(frozen=True)
class OccasionModelFit:
    """The fitted model and every person's exact level posterior."""

    exponent: float
    fixed_effects: F64Array
    level_variance: float
    noise_variances: F64Array
    noise_shares: F64Array
    level_mean: F64Array
    level_posterior_variance: F64Array
    # The readings' errors' posterior mean square, gross ones included.
    noise_second_moment: float
    # Schwarz's: the log-likelihood with u's prior, less half the log of the number of readings for each parameter.
    log_evidence: float
    # Each person's share of the variance of their level that their readings settle, 1 - Var(T_i | u, z_i) / tau^2, averaged like the rest.
    reliability: F64Array
    # The level's share of a reading's variance, tau^2 / (tau^2 + noise): its posterior mean and standard deviation.
    repeatability: float
    repeatability_deviation: float


# ------------------------------------------------------------------ the exact level posterior


def person_tolerance(person_count: int) -> float:
    """Each person's relative error in L_i: 1 - e^(-tol / n), so the n log-likelihoods together move by at most
    FIT_TOLERANCE squared, far less than the gains that a climb compares."""
    return float(-np.expm1(-(FIT_TOLERANCE**2) / person_count))


class PastMemoryBudget(MemoryError):
    """A person's level nodes that NODE_BYTES does not hold."""


@compiled(error_model="numpy", inline="always")
def _log_noise(square, lift, heights, rates):
    """log sum_k pi_k e^(lift / (2 s_k)) N(e; 0, s_k) at e^2 = ``square``, with heights log pi_k - log(2 pi s_k) / 2 and rates 1 / (2 s_k)."""
    largest, total = -np.inf, 0.0
    for size in range(rates.shape[0]):
        largest = max(largest, heights[size] + (lift - square) * rates[size])
    for size in range(rates.shape[0]):
        total += np.exp(heights[size] + (lift - square) * rates[size] - largest)
    return largest + np.log(total)


@compiled(error_model="numpy", inline="always")
def _log_ceiling(own, low, high, heights, rates):
    """A bound on log prod_j f(r_j - T) over low <= T <= high: each factor, which falls with the distance, at the reading's from the interval."""
    total = 0.0
    for reading in own:
        distance = max(max(low - reading, reading - high), 0.0)
        total += _log_noise(distance * distance, 0.0, heights, rates)
    return total


@compiled(error_model="numpy")
def _prior_tail(distance, level_variance, tail):
    """log of bounds on the integrals of |T|^m N(T; 0, tau^2) over T > distance, m = 0, 1, 2. For a = distance / tau
    >= 0 they are Phi(-a), tau phi(a) and tau^2 (a phi(a) + Phi(-a)), with Phi(-a) <= 2 phi(a) / (a + sqrt(a^2 + 2))
    (Komatsu 1955); below 0 the whole moments 1, tau sqrt(2 / pi) and tau^2 bound them."""
    log_scale = 0.5 * np.log(level_variance)
    if distance < 0.0:
        tail[0], tail[1], tail[2] = 0.0, log_scale + 0.5 * np.log(2.0 / np.pi), 2.0 * log_scale
        return
    standardized = distance * np.exp(-log_scale)
    log_density = -0.5 * (_LOG_TWO_PI + standardized * standardized)
    survival = 2.0 / (standardized + np.sqrt(standardized * standardized + 2.0))
    tail[0], tail[1], tail[2] = log_density + np.log(survival), log_density + log_scale, log_density + np.log(standardized + survival) + 2.0 * log_scale


@compiled(error_model="numpy")
def _tail_holds(own, edge, side, reach, step, widest, level_variance, bounds, heights, rates, tail):
    """Whether sum w |T|^m F(T) over the nodes beyond ``edge`` (above it at side 1, below at -1) is within ``bounds``
    (logs), m = 0, 1, 2. A node's weight w is at most ``widest``, and e^h times its neighbour's, h the ``step`` in u: the log of
    du/dT changes by at most 1 a unit of u.

    The way out is cut into stretches, ``reach`` long and each twice the last, up to past the last reading and then without end. On
    each the occasions' product is at most its ``_log_ceiling``. The prior's terms from a stretch's start on are, on each interval where
    |T|^m N(T; 0, tau^2) is monotone, at most e^h times its integral plus ``widest`` times its largest value: two such pieces for m = 0
    and four for m > 0 (modes at +-sqrt(m) tau), the largest value past the start at max(start, sqrt(m) tau).
    """
    last = np.max(side * own)
    # 3, 4: moments m = 0, 1, 2; |T|^m N(T; 0, tau^2) has four monotone pieces for m > 0 (two for m = 0).
    start, totals = side * edge, np.full(3, -np.inf)
    while True:
        end = start + reach if start < last else np.inf
        ceiling = step + _log_ceiling(own, start if side > 0 else -end, end if side > 0 else -start, heights, rates)
        _prior_tail(start, level_variance, tail)
        for power in range(3):
            peak = max(start, np.sqrt(power * level_variance))
            log_peak = -0.5 * (_LOG_TWO_PI + np.log(level_variance) + peak * peak / level_variance) + (power * np.log(peak) if power else 0.0)
            totals[power] = np.logaddexp(totals[power], ceiling + np.logaddexp(tail[power], np.log((4.0 if power else 2.0) * widest) + log_peak))
            if not totals[power] <= bounds[power]:
                return False
        if end == np.inf:
            return True
        start, reach = end, 2.0 * reach


_PATH = 0.5


@compiled(error_model="numpy", inline="always")
def _node_density(own, level, smooth, near):
    """du/dT of u(T) = T / b + sum_j asinh((T - r_j) / d), b ``smooth`` and d ``near``."""
    density = 1.0 / smooth
    for reading in own:
        density += 1.0 / np.sqrt((level - reading) * (level - reading) + near * near)
    return density


@compiled(error_model="numpy")
def _node_place(own, level, origin, smooth, near):
    """u(T) - u(``origin``)."""
    place = (level - origin) / smooth
    for reading in own:
        place += np.arcsinh((level - reading) / near) - np.arcsinh((origin - reading) / near)
    return place


@compiled(error_model="numpy")
def _place_nodes(own, centre, smooth, near, step, middle, levels, spacings):
    """The levels at which u is a whole number of steps from its value at the centre, node ``middle``, and h dT/du at each.

    asinh(x) = log(x + (x^2 + 1)^(1/2)), so a difference in u takes one logarithm, of the product of the readings' ratios."""
    levels[middle], spacings[middle] = centre, step / _node_density(own, centre, smooth, near)
    slopes, reached, slopes_moved = np.empty(own.shape[0]), np.empty(own.shape[0]), np.empty(own.shape[0])
    for side, count in ((-1, middle), (1, levels.shape[0] - 1 - middle)):
        for occasion in range(own.shape[0]):
            offset = side * (centre - own[occasion]) / near
            slope = abs(offset) + np.sqrt(offset * offset + 1.0)
            slopes[occasion] = slope if offset > 0.0 else 1.0 / slope
        for node in range(1, count + 1):
            last = middle + side * (node - 1)
            # A step from the last node, by its spacing and how that changed; u rises, so Newton's steps have one root to find.
            move = spacings[last] * (np.sqrt(spacings[last] / spacings[last - side]) if node > 1 else 1.0)
            while True:
                density, bend, ratio = 1.0 / smooth, 0.0, 1.0
                for occasion in range(own.shape[0]):
                    offset = (side * (levels[last] - own[occasion]) + move) / near
                    root = np.sqrt(offset * offset + 1.0)
                    reached[occasion] = offset + root if offset > 0.0 else 1.0 / (root - offset)
                    ratio *= reached[occasion] / slopes[occasion]
                    rise = 1.0 / (near * root)
                    density += rise
                    bend -= offset * rise / (near * root * root)
                    slopes_moved[occasion] = rise
                miss = step - move / smooth - np.log(ratio)
                move += miss / density
                if not miss * miss > _EPSILON:
                    break
            # The last move is within double precision of the place; the density and the ratios follow it to first order.
            levels[last + side], spacings[last + side] = levels[last] + side * move, step / (density + bend * miss / density)
            for occasion in range(own.shape[0]):
                slopes[occasion] = reached[occasion] * (1.0 + slopes_moved[occasion] * miss / density)


@compiled(error_model="numpy")
def _certified_step(own, levels, spacings, smooth, near, step, level_variance, log_prior, log_shares, heights, rates, growth, turns):
    """The largest step in u certified by the path ``_PATH`` dT/du above the levels, and the nodes that it needs.

    The rule's error is at most 2 int |z^m F(z)| / (e^(2 pi Im u(z) / h) - 1) |dz| over a path z above the levels (Trefethen and
    Weideman 2014, Section 5), summed here by the nodes' own rule. At a height b a normal of variance s is e^(b^2 / (2 s)) times what it is
    on the line, in modulus. The bound's log is
    convex in 1 / h: its tangent at ``step`` tells the step where it meets the share, which is at least ``step`` exactly where ``step``
    is certified. The path's height is at most ``_PATH`` (e^2 + d^2)^(1/2) at a residual e, so far from a reading its narrow components, which
    grow without limit above |e|, stay out of the bound, and u's branch points at the height d are above it."""
    rate, needed, least = 2.0 * np.pi / step, 0.0, np.inf
    for node in range(levels.shape[0]):
        level = levels[node]
        density = _node_density(own, level, smooth, near)
        height = _PATH / density
        total, turn, across = log_prior + 0.5 * (height * height - level * level) / level_variance, height / smooth, height / near
        for reading in own:
            along = (reading - level) / near
            total += _log_noise((reading - level) * (reading - level), height * height, heights, rates)
            sine = 2.0 * across / (np.sqrt((1.0 + across) * (1.0 + across) + along * along) + np.sqrt((1.0 - across) * (1.0 - across) + along * along))
            # 6, 3: moments m = 0, 1, 2; arcsin x >= x + x^3 / 6 for x >= 0, the first two terms of a series without a negative one.
            turn += sine + sine * sine * sine / 6.0  # at most its arc
        growth[node], turns[node] = total, turn
        needed += spacings[node] * density
        least = min(least, turn)
    constant = np.log(2.0) + 0.5 * np.log(1.0 + _PATH * _PATH) - np.log(-np.expm1(-rate * least))
    worst, decay = -np.inf, 1.0
    terms = growth - rate * turns + np.log(spacings)
    for power in range(3):
        if power:
            terms += np.log(np.abs(levels) + _PATH * smooth)
        largest = np.max(terms)
        total = turned = 0.0
        for node in range(levels.shape[0]):
            term = np.exp(terms[node] - largest)
            total += term
            turned += term * turns[node]
        excess = constant + largest + np.log(total) - log_shares[power]
        if excess > worst:
            worst, decay = excess, turned / total
    # Where the tangent meets the share only at steps past any use, the steps stop at a unit of u.
    certified = 2.0 * np.pi / max(rate + worst / decay, 2.0 * np.pi)
    return certified, needed / certified


# The names of the three ways in which a person's sums end.
_DONE, _PAST_NODES, _NOT_FINITE = range(3)


@compiled(error_model="numpy")
def _person_posterior(
    own, person, level_variance, tolerance, searching, most, narrowest, smooth, heights, rates, grid, summary, shares, errors, squares,
):
    """One person's E-step (``level_posterior``); returns what came of it."""
    step, centre, below, above = grid[0, person], grid[1, person], grid[2, person], grid[3, person]
    near, side = grid[4, person], grid[5, person]
    log_prior = -0.5 * (_LOG_TWO_PI + np.log(level_variance))
    # 3, 0.25: moments m = 0, 1, 2; the relative tolerance split: half to the trapezoid rule, a quarter to each truncated tail.
    log_totals, tail, again = np.empty(3), np.empty(3), False
    if searching or not abs(centre) < smooth:
        # From the likeliest of the prior's mean and the readings: a way from elsewhere could take any number of nodes.
        highest = -np.inf
        for candidate in range(-1, own.shape[0]):
            level = own[candidate] if candidate >= 0 else 0.0
            total = -0.5 * level * level / level_variance
            for reading in own:
                total += _log_noise((reading - level) * (reading - level), 0.0, heights, rates)
            if total > highest:
                highest, centre = total, level
    while True:
        while True:
            before = np.ceil(-_node_place(own, centre - below, centre, smooth, near) / step)
            after = np.ceil(_node_place(own, centre + above, centre, smooth, near) / step)
            if not before + after + 3.0 <= most:  # nor where one of them isn't a number
                return _PAST_NODES
            middle = int(max(before, 1.0))
            count = middle + 1 + int(max(after, 1.0))
            levels, spacings, logs = np.empty(count), np.empty(count), np.empty(count)
            _place_nodes(own, centre, smooth, near, step, middle, levels, spacings)
            for node in range(count):
                level = levels[node]
                logs[node] = log_prior - 0.5 * level * level / level_variance
                for reading in own:
                    logs[node] += _log_noise((reading - level) * (reading - level), 0.0, heights, rates)
            largest = np.max(logs)
            if not np.isfinite(largest):
                return _NOT_FINITE
            weights = np.exp(logs - largest) * spacings
            sums = np.zeros(3)
            for node in range(count):
                term = weights[node]
                for power in range(3):
                    sums[power] += term
                    term *= abs(levels[node])
            log_totals[:] = largest + np.log(sums)
            # The relative error's shares: half to the trapezoid rule, a quarter to each tail.
            bounds = np.log(0.25 * tolerance) + log_totals
            lower = _tail_holds(own, levels[0], -1, centre - levels[0], step, step * smooth, level_variance, bounds, heights, rates, tail)
            upper = _tail_holds(own, levels[-1], 1, levels[-1] - centre, step, step * smooth, level_variance, bounds, heights, rates, tail)
            if lower and upper:
                break
            below, above = (below if lower else 2.0 * (centre - levels[0])), (above if upper else 2.0 * (levels[-1] - centre))
        # An integral is at least its lattice sum over 1 + tolerance.
        log_shares = np.log(0.5 * tolerance / (1.0 + tolerance)) + log_totals
        growth, turns = np.empty(count), np.empty(count)
        certified, needed = _certified_step(own, levels, spacings, smooth, near, step, level_variance, log_prior, log_shares, heights, rates, growth, turns)
        held, reach = step <= certified, near
        if held and again:
            break
        # The nodes close up within ``near`` of a reading. Twice or half of it is tried on these nodes, and taken where it needs at least one
        # fewer: far beyond ``smooth`` ever larger ones need ever so slightly fewer. A step that isn't certified may come from a model whose noise
        # was wider, so there it goes as far as that helps, and in further passes only closer, which ends.
        whole, way = searching or not held, -1.0 if again else side
        for _turn in range(2 if whole and not again else 1):
            while near * 2.0**way >= narrowest:
                trial, fewer = _certified_step(
                    own, levels, spacings, smooth, near * 2.0**way, step, level_variance, log_prior, log_shares, heights, rates, growth, turns
                )
                if not np.ceil(fewer) < np.ceil(needed):
                    break
                near, certified, needed = near * 2.0**way, trial, fewer
                if not whole:
                    break
            if near != reach:
                break
            way = -way
        side = way if near != reach else -side
        if held and (near == reach or not searching):
            break
        # The tangent may meet the share a little past the certified step: shrinking by the tolerance more leaves room below it.
        step, again = certified / (1.0 + tolerance), True
    # The next grid's reaches are these, halved while their tail bounds hold.
    below, above = centre - levels[0], levels[-1] - centre
    while 0.5 * below >= spacings[middle] and _tail_holds(own, centre - 0.5 * below, -1, 0.5 * below, step, step * smooth, level_variance, bounds, heights, rates, tail):
        below *= 0.5
    while 0.5 * above >= spacings[middle] and _tail_holds(own, centre + 0.5 * above, 1, 0.5 * above, step, step * smooth, level_variance, bounds, heights, rates, tail):
        above *= 0.5
    weights /= sums[0]
    mean = second = 0.0
    for node in range(count):
        level, weight = levels[node], weights[node]
        mean += weight * level
        second += weight * level * level
        for occasion in range(own.shape[0]):
            error = own[occasion] - level
            total = _log_noise(error * error, 0.0, heights, rates)
            for size in range(rates.shape[0]):
                part = weight * np.exp(heights[size] - error * error * rates[size] - total)
                shares[size, occasion] += part
                errors[size, occasion] += part * error
                squares[size, occasion] += part * error * error
    summary[0, person], summary[1, person], summary[2, person] = log_totals[0], mean, second
    # The next step starts halfway in log between this one and the largest certified here, so it grows while the certificate allows
    # and falls back by one more pass when it does not.
    grid[0, person], grid[1, person] = min(np.sqrt(step * certified), certified / (1.0 + tolerance)), mean
    grid[2, person], grid[3, person], grid[4, person], grid[5, person] = below, above, near, side
    return _DONE


@compiled(parallel=True, error_model="numpy")
def _posterior_kernel(
    residuals, first, level_variance, tolerance, searching, most, narrowest, smooth, heights, rates, grid, summary, shares, errors, squares, outcome,
):
    for person in numba.prange(first.shape[0] - 1):
        own = slice(first[person], first[person + 1])
        outcome[person] = _person_posterior(
            residuals[own], person, level_variance, tolerance, searching, most, narrowest, smooth, heights, rates, grid, summary,
            shares[:, own], errors[:, own], squares[:, own],
        )


class LevelGrid(NamedTuple):
    """Each person's rule in T, the start of their next E-step: the step in u, the centre, the reach below and above it, how
    near a reading the nodes close up, and whether to try twice (1) or half (-1) of that."""

    step: F64Array
    centre: F64Array
    lower_reach: F64Array
    upper_reach: F64Array
    near: F64Array
    side: F64Array


@dataclass(frozen=True)
class LevelPosterior:
    """The exact E-step: every person's log-likelihood and level moments; for each noise size (rows) and occasion the probability that its
    error e is of that size, and e's and e^2's expectations where it is; and each person's grid for the next E-step."""

    log_likelihood: F64Array
    level_mean: F64Array
    level_second_moment: F64Array
    shares: F64Array
    errors: F64Array
    squares: F64Array
    grid: LevelGrid


def level_posterior(
    residuals: F64Array, first: I64Array, level_variance: float, log_masses: F64Array, variances: F64Array, relative_tolerance: float,
    start: LevelGrid | None,
) -> LevelPosterior:
    """The exact E-step for the persons whose residuals are ``residuals[first[i]:first[i + 1]]``.

    L_i and the absolute moment integrals I_m of |T| F and T^2 F each have relative error at most
    ``relative_tolerance``: half from the trapezoid rule (``_certified_step``), a quarter from each truncated tail
    (``_tail_holds``).

    The rule has equal steps in u(T) = T / b + sum_j asinh((T - r_j) / d) over the readings r_j. Within d of a reading its nodes are d
    apart in these units, beyond it as far apart as the reading is away, and never farther than b, the height at which a path above the
    levels makes the prior's own factor grow by as much as the rule may leave. That is how far off the real line the integrand can be
    followed: at a distance e from a reading its broad components bend slowly and its narrow ones are gone, up to a height near e.

    ``start`` sets only the cost: each side's reach doubles until its tail bound holds, a step above its certified one shrinks to it, and
    d moves by a factor of 2 where that needs fewer nodes, by as many as help where the step had to shrink. Without one a person begins
    at the likeliest of 0 and their readings, with the smallest d, which then doubles while that needs fewer. A person who needs more
    nodes than NODE_BYTES holds ends with PastMemoryBudget.
    """
    # 4, 3, 7: a quarter of the relative tolerance to each truncated tail (budget ln(4 / tolerance)); a person's three summary entries and three sums an
    # occasion; the seven numbers that a node holds.
    persons, budget, occasion_counts = first.shape[0] - 1, float(np.log(4.0 / relative_tolerance)), np.diff(first)
    widest = float(np.sqrt(2.0 * budget * level_variance))
    if not (level_variance > 0.0 and np.isfinite(widest) and np.all(np.isfinite(residuals))):
        raise FloatingPointError("the level variance or a residual is not finite")
    # The height at which the most occasions, all at the smallest variance, use the budget up; ``widest`` is the prior's own.
    narrowest = widest / float(np.sqrt(1.0 + float(occasion_counts.max()) * level_variance / float(variances.min())))
    if start is None:
        curvature = 1.0 / level_variance + occasion_counts * float(np.exp(log_masses) @ (1.0 / variances))
        deviation, one = 1.0 / np.sqrt(curvature), np.ones(persons)
        grid = np.stack([np.pi / budget * one, 0.0 * one, deviation, deviation, narrowest * one, one])
    else:
        grid = np.stack(start)
        grid[4] = np.maximum(grid[4], narrowest)
    summary, outcome = np.empty((3, persons)), np.empty(persons, dtype=np.int64)
    shares, errors, squares = (np.zeros((variances.shape[0], residuals.shape[0])) for _sum in range(3))
    launch(
        _posterior_kernel, residuals, first, float(level_variance), relative_tolerance, start is None, NODE_BYTES / (7.0 * _FLOAT64_BYTES),  # a node's seven numbers
        narrowest, widest, log_masses - 0.5 * (_LOG_TWO_PI + np.log(variances)), 0.5 / variances, grid, summary, shares, errors, squares, outcome,
    )
    if np.any(outcome == _PAST_NODES):
        raise PastMemoryBudget("a person needs more level nodes than allowed")
    if np.any(outcome == _NOT_FINITE):
        raise FloatingPointError("a person's level integral is not finite")
    return LevelPosterior(*summary, shares, errors, squares, LevelGrid(*grid))


# ------------------------------------------------------------------ the climb


@dataclass(frozen=True)
class _Point:
    """The model at one vector of parameters: gamma in the design's orthonormal basis, lambda, u, the first noise size's a, and the log odds
    against the first one and the a of every further size (``_Model.at``)."""

    parameters: F64Array
    value: float  # the log-likelihood with u's prior
    gradient: F64Array
    information: F64Array  # the persons' scores' products, and u's prior's score squared with its curvature
    level_variance: float
    rounding: float
    variances: F64Array
    log_masses: F64Array
    posterior: LevelPosterior
    short: float = 0.0  # what the next step promises where a climb ended because no step gained; 0 at a maximum


class _Model:
    """The likelihood of some people's occasions, and its climb."""

    def __init__(self, occasions: Occasions) -> None:
        self.occasions = occasions
        self.first = np.searchsorted(occasions.person_index, np.arange(occasions.person_count + 1))
        self.log_ratios = np.log(occasions.values) - np.mean(np.log(occasions.values))
        self.resolutions = occasions.slopes * occasions.resolution
        # Columns of mean square 1, each orthogonal to the others, so that gamma's entries are in the readings' unit. Age beside its square
        # makes the design's own normal equations lose about twice the digits its columns do, differently on every processor.
        root = float(np.sqrt(occasions.values.size))
        basis, triangle = np.linalg.qr(occasions.design)
        self.basis, self.triangle = basis * root, triangle / root
        self.exponent_place, self.ratio_place = basis.shape[1], basis.shape[1] + 1
        # The parameters that stay where they begin.
        self.held: tuple[int, ...] = ()

    def _rounding(self, log_slopes: F64Array) -> F64Array:
        """w^2 / (2 pi) for every reading (module docstring)."""
        return np.square(np.exp(log_slopes) * self.resolutions) / (2.0 * np.pi)

    def _summed(self, readings: F64Array) -> F64Array:
        return np.add.reduceat(readings, self.first[:-1], axis=0)

    def start(self, exponent: float) -> F64Array:
        """Least squares, moved to the residuals' median, and half of their variance each to the level and to noise of one size, by their median
        square, which gross errors barely move."""
        transformed, log_slopes, _bend = box_cox(self.occasions.values, exponent)
        fixed = self.basis.T @ transformed / transformed.size
        residuals = transformed - self.basis @ fixed
        middle = float(np.median(residuals))
        spread = max(float(np.median(np.square(residuals - middle))) / float(chi2.median(1)), float(np.mean(self._rounding(log_slopes))))
        return np.concatenate([fixed + middle * np.mean(self.basis, axis=0), [exponent, 0.0, np.log(0.5 * spread)]])

    def fixed_effects(self, parameters: F64Array) -> F64Array:
        """gamma for the design's own columns."""
        return scipy.linalg.solve_triangular(self.triangle, parameters[: self.exponent_place])

    def carried(self, other: _Model, parameters: F64Array) -> F64Array:
        """Another set of people's fit as this one's start. A noise size below the rounding there begins at the rounding here."""
        moved = parameters.copy()
        moved[: self.exponent_place] = self.triangle @ other.fixed_effects(parameters)
        rounding = np.mean(self._rounding((moved[self.exponent_place] - 1.0) * self.log_ratios))
        sizes = slice(self.ratio_place + 1, None, 2)
        moved[sizes] = np.maximum(moved[sizes], np.log(rounding))
        return moved

    def _ceiling(self, residuals: F64Array, level_variance: float, log_masses: F64Array, variances: F64Array) -> float:
        """What the log-likelihood can't exceed, without an integral.

        A person's likelihood is int N(T; 0, tau^2) prod_j f(r_j - T) dT, and f is highest at 0. So it is at most f(0) for every reading but one
        times int N(T) f(r - T) dT = sum_k pi_k N(r; 0, tau^2 + s_k) for that one, here the farthest from 0; and at most f(0) for every reading but two
        times the highest value of f(a - T) f(b - T), at most sum_kl pi_k pi_l e^(-(a - b)^2 / (2 (s_k + s_l))) / (2 pi (s_k s_l)^(1/2)), here the lowest and the highest."""
        lowest, highest = (extreme.reduceat(residuals, self.first[:-1]) for extreme in (np.minimum, np.maximum))
        heights, spread = log_masses - 0.5 * (_LOG_TWO_PI + np.log(variances)), level_variance + variances
        top, others = float(scipy.special.logsumexp(heights)), np.diff(self.first) - 1
        one = log_masses - 0.5 * (_LOG_TWO_PI + np.log(spread) + np.square(np.maximum(-lowest, highest))[:, None] / spread)
        two = heights[:, None] + heights - 0.5 * np.square(highest - lowest)[:, None, None] / (variances[:, None] + variances)
        return float(np.minimum(scipy.special.logsumexp(one, axis=1) + others * top, scipy.special.logsumexp(two, axis=(1, 2)) + (others - 1) * top).sum())

    def at(self, parameters: F64Array, grid: LevelGrid | None, least: float = -np.inf) -> _Point | None:
        """The likelihood, its gradient and its scores' products at ``parameters``; None where a number in it overflows, a person's
        integrals don't exist or the value can't reach ``least``. ``grid`` is that of a point near by.

        A trial step far astray, such as one to noise as narrow as the rounding for everybody, puts a person's level where none of their readings
        is. Its integrals take up to a million nodes a person, and ``_ceiling`` knows beforehand that they are in vain.

        With T | z the level's posterior and e = z - d' gamma - T: the score of z is -E[e / s], of a noise variance
        E[1(size k) (e^2 / s_k - 1)] / (2 s_k), of log tau^2 (E[T^2] / tau^2 - 1) / 2. lambda moves z, log h' and the rounding in every s_k, and
        log tau^2 = u + sum_k pi_k log s_k moves with each s_k and share."""
        exponent, log_ratio = float(parameters[self.exponent_place]), float(parameters[self.ratio_place])
        logits, sizes = np.append(0.0, parameters[self.ratio_place + 1 :]).reshape(-1, 2).T
        try:
            with np.errstate(over="raise"):
                transformed, log_slopes, bend = box_cox(self.occasions.values, exponent)
                rounding, wider = self._rounding(log_slopes), np.exp(sizes)
                variances = np.mean(rounding) + wider
                log_masses = logits - scipy.special.logsumexp(logits)
                masses, log_variances = np.exp(log_masses), np.log(variances)
                level_variance = float(np.exp(log_ratio + masses @ log_variances))
                residuals = transformed - self.basis @ parameters[: self.exponent_place]
                if self._ceiling(residuals, level_variance, log_masses, variances) + _log_share_prior(log_ratio) < least:
                    return None
                posterior = level_posterior(residuals, self.first, level_variance, log_masses, variances, person_tolerance(self.first.size - 1), grid)
        except (FloatingPointError, PastMemoryBudget):
            return None
        pull = (1.0 / variances) @ posterior.errors
        by_level = 0.5 * (posterior.level_second_moment / level_variance - 1.0)
        by_variance = 0.5 * (posterior.squares / variances[:, None] - posterior.shares) / variances[:, None]
        by_variance = self._summed(by_variance.T) + np.outer(by_level, masses / variances)
        by_logit = self._summed(posterior.shares.T) - np.outer(np.diff(self.first), masses)
        by_logit += np.outer(by_level, masses * (log_variances - masses @ log_variances))
        by_exponent = self._summed(self.log_ratios - pull * bend) + by_variance.sum(axis=1) * float(np.mean(2.0 * self.log_ratios * rounding))
        by_noise = np.stack([by_logit, by_variance * wider], axis=2).reshape(by_level.size, -1)[:, 1:]
        scores = np.column_stack([self._summed(self.basis * pull[:, None]), by_exponent, by_level, by_noise])
        share = float(scipy.special.expit(log_ratio))
        gradient, information = scores.sum(axis=0), scores.T @ scores
        gradient[self.ratio_place] += 1.0 - 2.0 * share
        information[self.ratio_place, self.ratio_place] += _prior_information(share)
        if not np.all(np.isfinite(information)):
            return None
        value = float(posterior.log_likelihood.sum()) + _log_share_prior(log_ratio)
        return _Point(parameters, value, gradient, information, level_variance, float(np.mean(rounding)), variances, log_masses, posterior)

    def climb(self, point: _Point, held: tuple[int, ...]) -> _Point:
        """The maximum above ``point``, with the parameters ``held`` where they are.

        A step is Newton's with the scores' products for the curvature, and from the second one on with what the gradients of the last two
        points say about it along the step between them (Broyden, Fletcher, Goldfarb and Shanno), in units of each parameter's own curvature.
        Where such a step gains less than a quarter of what it promises, or promises nothing, the curvature is taken anew from this point's scores.
        A step of theirs that gains too little is damped sixteen times as much and tried again (the factors set only the cost). The gradient is
        exact, so a step short enough gains what it promises. The climb ends where the undamped step promises less than FIT_TOLERANCE, or where no
        step has gained and a damped one promises less than the likelihood's own error (``short``)."""
        free = np.setdiff1d(np.arange(point.parameters.size), held)
        curvature, damping, ahead = point.information, 0.0, 0.0
        while True:
            anew, own = curvature is point.information, curvature[np.ix_(free, free)]
            scale = 1.0 / np.sqrt(np.maximum(np.diag(own), np.finfo(np.float64).tiny))
            values, vectors = np.linalg.eigh(scale[:, None] * own * scale)
            values, along = np.maximum(values, 0.0), vectors.T @ (scale * point.gradient[free])
            sizes = values + damping
            inverse = np.divide(1.0, sizes, out=np.zeros_like(sizes), where=sizes > sizes.size * _EPSILON)
            promised = float(np.square(along) @ (inverse - 0.5 * values * np.square(inverse)))
            ahead = promised if damping == 0.0 else ahead
            reached = None
            if promised < (FIT_TOLERANCE if damping == 0.0 else FIT_TOLERANCE**2):
                if anew:
                    return point if damping == 0.0 else replace(point, short=ahead)
            else:
                step = np.zeros(point.parameters.size)
                step[free] = scale * (vectors @ (along * inverse))
                reached = self.at(point.parameters + step, point.posterior.grid, point.value + 0.25 * promised)
            # 0.25, 16: the part of the promised gain that a step must reach and the damping's factor: every step taken rises and the undamped one
            # certifies the end, so they change the time alone.
            if reached is None or not reached.value - point.value > 0.25 * promised:
                damping = max(16.0 * damping, 1.0 / 16.0) if anew else 0.0
                curvature = point.information
                continue
            curvature = curvature if damping == 0.0 else reached.information
            bent, turned = np.zeros(step.size), curvature @ step
            bent[free] = (point.gradient - reached.gradient)[free]
            if bent @ step > 0.0:
                if step @ turned > 0.0:
                    curvature = curvature - np.outer(turned, turned) / (step @ turned)
                curvature = curvature + np.outer(bent, bent) / (bent @ step)
            point, damping = reached, 0.0

    def evidence(self, point: _Point) -> float:
        return point.value - 0.5 * point.parameters.size * float(np.log(self.occasions.values.size))

    def grown(self, point: _Point) -> F64Array:
        """``point``'s parameters with one more noise size, where its readings' errors gain most by one.

        The errors are taken at their posterior mean squares, counted by half powers of 2, and the size and its share are tried at powers of 2. It is
        only where the climb begins."""
        halves, counts = np.unique(np.round(2.0 * np.log2(np.maximum(point.posterior.squares.sum(axis=0), point.rounding))), return_counts=True)
        squares, readings = np.exp2(0.5 * halves), self.occasions.values.size

        def log_densities(variances: F64Array) -> F64Array:
            return -0.5 * (_LOG_TWO_PI + np.log(variances) + squares[:, None] / variances)

        present = scipy.special.logsumexp(point.log_masses + log_densities(point.variances), axis=1)
        variances = point.rounding * np.exp2(np.arange(1.0, max(np.ceil(np.log2(squares[-1] / point.rounding)), 0.0) + 2.0))
        shares = np.exp2(-np.arange(1.0, np.ceil(np.log2(readings)) + 1.0))
        excess = log_densities(variances).T - present
        gains = np.logaddexp(np.log1p(-shares)[:, None, None], np.log(shares)[:, None, None] + excess) @ counts
        which, size = np.unravel_index(int(np.argmax(gains)), gains.shape)
        share, variance = float(shares[which]), float(variances[size])
        moved = np.append(point.parameters, [np.log(share) - np.log1p(-share) - point.log_masses[0], np.log(variance - point.rounding)])
        # The level's variance stays.
        centre = (1.0 - share) * float(np.exp(point.log_masses) @ np.log(point.variances)) + share * float(np.log(variance))
        moved[self.ratio_place] = np.log(point.level_variance) - centre
        return moved

    def fit(self, parameters: F64Array) -> _Point:
        """The maximum above ``parameters``, with as many noise sizes as raise ``evidence``.

        The first one more is added before the climb. Afterwards the exponent may have bent the scale around gross errors, and with it every
        ordinary reading, where a size for them would have left it as it is."""
        begun = self.at(parameters, None)
        if begun is None:
            raise ValueError("the per-occasion model can't be evaluated where its fit begins")
        best = self.climb(begun, self.held)
        while True:
            larger = self.at(self.grown(begun), begun.posterior.grid)
            larger = None if larger is None else self.climb(larger, self.held)
            if larger is None or not self.evidence(larger) > self.evidence(best):
                return best
            begun = best = larger


def _log_share_prior(log_ratio: float) -> float:
    """The log density of u where the level's share e^u / (1 + e^u) is uniform: the standard logistic's."""
    return float(log_ratio - 2.0 * np.logaddexp(0.0, log_ratio))


def _prior_information(share: float) -> float:
    """The curvature of u's prior and its score squared, 2 s (1 - s) + (1 - 2 s)^2 at the share s: between a half and 1. The curvature
    alone vanishes where the level's variance does, and a step from there would have no scale."""
    return 1.0 - 2.0 * share * (1.0 - share)


def _averaged(model: _Model, point: _Point) -> OccasionModelFit:
    """The levels' posterior averaged over the share, which the readings may leave open.

    p(u | z) is the likelihood at each u, the other parameters at their maximum there (``climb`` with u held), times u's prior.
    Where nobody has a second reading the likelihood is flat, and p(u | z) is the prior. Its trapezoid takes steps of its own standard
    deviation at the fit, from its curvature there and at most the prior's, which for a normal or a logistic density leaves an error
    below 1e-8, and goes out until a side's last weight is below SHARE_TOLERANCE of the sum."""
    place, share = model.ratio_place, float(scipy.special.expit(point.parameters[model.ratio_place]))
    others = np.setdiff1d(np.arange(point.parameters.size), (*model.held, place))

    def followed(known: _Point) -> F64Array:
        """How the other parameters move with u where they stay at their maximum."""
        return -scipy.linalg.pinvh(known.information[np.ix_(others, others)]) @ known.information[others, place]

    left = point.information[place, place] - _prior_information(share) + float(point.information[others, place] @ followed(point))
    # 3: the standard logistic's variance, pi^2 / 3.
    step = 1.0 / float(np.sqrt(max(left, 0.0) + 3.0 / np.pi**2))
    points = {0: point}
    for side in (1, -1):
        number = side
        while True:
            near = points[number - side]
            moved = near.parameters.copy()
            moved[place] = point.parameters[place] + number * step
            moved[others] += side * step * followed(near)
            begun = model.at(moved, near.posterior.grid)
            if begun is None:  # past what can be evaluated: the likelihood is 0 there
                break
            points[number] = model.climb(begun, (*model.held, place))
            values = np.array([known.value for known in points.values()])
            if np.exp(values[-1] - values.max()) < SHARE_TOLERANCE * np.exp(values - values.max()).sum():
                break
            number += side
    short = max(known.short for known in points.values())
    if short:
        LOGGER.warning("a measured trait's fit may end short of its maximum: its next step promised %.3g nats, and none gained", short)
    weights = scipy.special.softmax([known.value for known in points.values()])
    mean, square, reliability = np.zeros((3, model.occasions.person_count))
    noise, variance, share_of_level = 0.0, 0.0, []
    for weight, known in zip(weights, points.values(), strict=True):
        posterior, errors = known.posterior, float(known.posterior.squares.sum()) / model.occasions.values.size
        mean += weight * posterior.level_mean
        square += weight * posterior.level_second_moment
        reliability += weight * (1.0 - (posterior.level_second_moment - np.square(posterior.level_mean)) / known.level_variance)
        noise, variance = noise + weight * errors, variance + weight * known.level_variance
        share_of_level.append(known.level_variance / (known.level_variance + errors))
    repeatability = float(weights @ share_of_level)
    return OccasionModelFit(
        exponent=float(point.parameters[model.exponent_place]), fixed_effects=model.fixed_effects(point.parameters), level_variance=float(variance),
        noise_variances=point.variances, noise_shares=np.exp(point.log_masses), level_mean=mean, level_posterior_variance=square - np.square(mean),
        noise_second_moment=float(noise), log_evidence=model.evidence(point), reliability=reliability, repeatability=repeatability,
        repeatability_deviation=float(np.sqrt(max(float(weights @ np.square(share_of_level)) - repeatability**2, 0.0))),
    )


def _some(occasions: Occasions, count: int) -> Occasions:
    """About ``count`` of the people, evenly spaced, with those whose rows span the design and those of the two nearest recorded
    values: so they are as good a set of readings as all, of the same recording resolution, whatever is rare among the people."""
    order = np.argsort(occasions.recorded, kind="stable")
    gaps = np.diff(occasions.recorded[order])
    nearest = int(np.argmin(np.where(_resolvable_gaps(occasions.recorded[order]), gaps, np.inf)))
    spanning = scipy.linalg.qr(occasions.design.T, mode="r", pivoting=True)[1][: occasions.design.shape[1]]
    chosen = np.zeros(occasions.person_count, dtype=bool)
    chosen[:: occasions.person_count // count] = True
    chosen[occasions.person_index[np.concatenate([spanning, order[[nearest, nearest + 1]]])]] = True
    kept = chosen[occasions.person_index]
    columns = (occasions.values, occasions.design, occasions.recorded, occasions.slopes)
    return Occasions(np.cumsum(chosen)[occasions.person_index[kept]] - 1, *(column[kept] for column in columns))


# One thread for BLAS, as in ``stage2_wiring.fit_models``: with sixteen the fit of 30,000 people took over twice as long, and
# their number showed in its last digits.
@threadpool_limits.wrap(limits=1, user_api="blas")
def fit_occasion_model(occasions: Occasions) -> OccasionModelFit:
    """The fit with the most evidence (``_Model.fit``), averaged over the share.

    Some people (``_some``) are fitted first, about sqrt(n) and then n^(3/4) of the n. They cost next to nothing, and each fit starts
    where the last one ended. That sets only the cost."""
    last: tuple[_Model, F64Array] | None = None
    # n^(1/2), n^(3/4) and all of the n people one after the other, each n^(1/4) times the one before; the smaller fits set only the cost.
    for share in (0.5, 0.75, 1.0):
        model = _Model(occasions if share == 1.0 else _some(occasions, int(occasions.person_count**share)))
        point = model.fit(model.start(1.0) if last is None else model.carried(*last))
        last = model, point.parameters
    return _averaged(model, point)
