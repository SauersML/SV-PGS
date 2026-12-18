"""The measurement model of a quantitative trait's occasions.

Occasion j of person i is a positive reading y_ij in the trait's canonical unit, and

    z_ij = h(y_ij) = d_ij' gamma + T_i + e_ij,   T_i ~ N(0, t),   e_ij ~ sum_k p_k N(0, s_k).

- h is the Box-Cox transform m + m ((y / m)^lambda - 1) / lambda (m + m log(y / m) at lambda = 0), m the readings'
  geometric mean. It touches the reading at m, h(m) = m and h'(m) = 1, so at every lambda the level and the noise are
  in the trait's unit, and its log Jacobian (lambda - 1) log(y / m) sums to 0 over the readings.
- T_i is the person's long-run level. The target is E[T_i | occasions], with reliability 1 - Var(T_i | occasions) / t.
- The noise is a mixture of a few normals. There is one, and one more as long as the readings ask for it: a size and its share are two
  parameters, so they have to raise the log-likelihood by more than the log of the number of readings (Schwarz 1978). A gross error (a
  typo, a unit confusion) gets a size of its own and hardly moves its person's level; it is not cut at a hand-set range. Which sizes are gross
  errors' follows from the sizes and their shares (``_ordinary``). What is said of the noise is said of the ordinary readings'.
- u is the log of the level's variance over the noise's geometric mean variance, log t - sum_k p_k log n_k (n_k below). Only people with
  several readings tell the level from the noise, and where few or none have them, u stays open. Its prior is the standard logistic, under
  which every share e^u / (1 + e^u) of the two is as likely as another, and the targets are averaged over its posterior (``_averaged``), for
  every trait alike: with many repeated readings that is the fit at its maximum, with none the prior speaks.

A noise variance is s_k = n_k + LEAST_NOISE t with n_k = r e^(a_k), a_k at least 0, and r is the readings' rounding. Recorded values are rounded to a resolution delta (the smallest
gap between distinct recorded values), on the transformed scale to a width w = (y / m)^(lambda - 1) |c| delta, c the
reading's derivative in its recorded value (1 for a reading that is one; an eGFR is computed from recorded creatinine).
A rounded reading's likelihood is a probability, so together their densities are at most prod 1 / w. So r is the mean of w^2 over 2 pi:
at its peak a normal of that variance has density 1 over w's root mean
square, which is at least w's geometric mean. A smaller one takes equal rounded readings for exact repeats, and
gains without limit from them: from the smallest w a wrong lambda could win. (The geometric mean would hold the bound
too, but where many readings sit at the lowest recordable value they are the equal ones, and the widest. The mean's
price is that one reading of a great width, such as a mistyped one at a negative lambda, raises everyone's floor.)

What the fit costs is known before it begins (``level_posterior``):
- Given which size each of a person's J errors has, the level is normal, of variance at least v = 1 / (1 / t + J / s), s the smallest size.
  With K sizes there are K^J ways, so the level's density is a sum of that many normal ones, none narrower than v. A trapezoid sum with
  steps of c sqrt(v) errs in each of them by at most 2 exp(-2 pi^2 / c^2) of it (Poisson's summation formula), so by no more in all,
  whatever the readings are.
- The levels go out to where a normal one has float64's rounding as its probability. With s at least LEAST_NOISE t there are at most
  2 REACH sqrt(1 + J / LEAST_NOISE) / c steps for a person, and for a common trait about seventy.

Everything is climbed together, gamma, lambda, u, the sizes and their shares, on this likelihood and its gradient (Fisher's identity: the expected
derivative of a person's log density under their level's posterior), by L-BFGS (``_Model.climb``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import NamedTuple

import numba
import numpy as np
import scipy.linalg
import scipy.optimize
import scipy.special
from scipy.stats import chi2
from threadpoolctl import threadpool_limits

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.compiled import compiled, launch

LOGGER = logging.getLogger(__name__)

FIT_TOLERANCE = 1.0 / 64.0
"""What a climb may leave of the log-likelihood, in nats: its parameters are then within sqrt(2 / 64), a sixth, of one of their posterior
standard deviations of the maximum."""
SHARE_TOLERANCE = FIT_TOLERANCE
"""The share's average ends on a side where the next weight is below this part of all. Left out, a tail of weight w moves an average
by at most sqrt(w) of its posterior standard deviation (Cauchy and Schwarz), here an eighth of one."""
LEAST_NOISE = 1e-3
"""A noise's variance is at least this share of the level's, 1e-3. With less, one reading settles over .999 of its person's level
already. What the target can lose by it, a thousandth of its variance, is no more than the standard error of an r2 among a million people."""
_EPSILON = float(np.finfo(np.float64).eps)
_HALF_PRECISION = _EPSILON**0.5
_LOG_TWO_PI = float(np.log(2.0 * np.pi))
REACH = -float(scipy.special.ndtri(_EPSILON))
"""How many of its deviations a level may lie from the mean: a normal one is farther out with float64's rounding as its probability."""
_LARGEST = 0.25 * float(np.log(np.finfo(np.float64).max))  # a quarter
"""The bound of every logarithm that is climbed over: a product of four such terms is still a float64."""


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
    """The fitted model and every person's level posterior."""

    exponent: float
    fixed_effects: F64Array
    level_variance: float
    noise_variances: F64Array
    noise_shares: F64Array
    level_mean: F64Array
    level_posterior_variance: F64Array
    # Every reading's probability of a gross error (``_ordinary``).
    gross_error: F64Array
    # The ordinary readings' errors' posterior mean square.
    noise_second_moment: float
    # Schwarz's: the log-likelihood with u's prior, less half the log of the number of readings for each parameter.
    log_evidence: float
    # Each person's share of the variance of their level that their readings settle, 1 - Var(T_i | u, z_i) / t, averaged like the rest.
    reliability: F64Array
    # The level's share of an ordinary reading's variance, t / (t + noise): its posterior mean and standard deviation.
    repeatability: float
    repeatability_deviation: float


class LevelPosterior(NamedTuple):
    """Every person's log-likelihood and their level's first two moments, and for every reading under that posterior: each size's probability
    [sizes, readings], the expected derivative of its log density in itself with its sign turned, E[e / s_e], and its error's square where it
    is of each size [sizes, readings]."""

    log_likelihood: F64Array
    level_mean: F64Array
    level_second_moment: F64Array
    shares: F64Array
    pull: F64Array
    squares: F64Array


def _level_step(person_count: int) -> float:
    """c of the module docstring: all persons' log-likelihoods together are off by at most FIT_TOLERANCE's square, below what a climb sees."""
    return float(np.pi * np.sqrt(2.0 / np.log(2.0 * person_count / FIT_TOLERANCE**2)))


@compiled(parallel=True, error_model="numpy")
def _posterior_kernel(
    residuals, first, level_variance, step, reach, rounding, log_heights, rates, log_likelihood, level_mean, level_square, shares, pull, squares,
):
    sizes, certain = rates.shape[0], -np.log(rounding)
    for person in numba.prange(first.shape[0] - 1):
        begin, end = first[person], first[person + 1]
        spacing = step / np.sqrt(1.0 / level_variance + 2.0 * rates.max() * (end - begin))
        side = int(np.ceil(reach * np.sqrt(level_variance) / spacing))
        weights, terms = np.empty(2 * side + 1), np.empty(sizes)
        for node in range(weights.size):
            weights[node] = -0.5 * (spacing * (node - side)) ** 2 / level_variance
        for reading in range(begin, end):
            for node in range(weights.size):
                square = (residuals[reading] - spacing * (node - side)) ** 2
                top, density = -np.inf, 0.0
                for size in range(sizes):
                    terms[size] = log_heights[size] - rates[size] * square
                    top = max(top, terms[size])
                for size in range(sizes):
                    if terms[size] > top - certain:  # less adds nothing to 1
                        density += np.exp(terms[size] - top)
                weights[node] += top + np.log(density)
        peak = weights.max()
        total = mean = second = 0.0
        for node in range(weights.size):
            weight, level = np.exp(weights[node] - peak), spacing * (node - side)
            weights[node] = weight
            total += weight
            mean += weight * level
            second += weight * level * level
        weights /= total
        log_likelihood[person] = peak + np.log(total * spacing) - 0.5 * np.log(2.0 * np.pi * level_variance)
        level_mean[person], level_square[person] = mean / total, second / total
        for reading in range(begin, end):
            shares[:, reading], squares[:, reading] = 0.0, 0.0
            drawn = 0.0
            for node in range(weights.size):
                if weights[node] < rounding * rounding:
                    continue
                error = residuals[reading] - spacing * (node - side)
                square, top, density = error * error, -np.inf, 0.0
                for size in range(sizes):
                    terms[size] = log_heights[size] - rates[size] * square
                    top = max(top, terms[size])
                for size in range(sizes):
                    terms[size] = np.exp(terms[size] - top)
                    density += terms[size]
                for size in range(sizes):
                    part = weights[node] * terms[size] / density
                    shares[size, reading] += part
                    squares[size, reading] += part * square
                    drawn += part * error * 2.0 * rates[size]
            pull[reading] = drawn


def level_posterior(residuals: F64Array, first: I64Array, level_variance: float, log_shares: F64Array, variances: F64Array) -> LevelPosterior:
    """Every person's level given their residuals ``residuals[first[i]:first[i + 1]]``, summed over equally spaced levels (module docstring).
    ``log_shares`` and ``variances`` are the noise sizes'."""
    persons, readings = first.size - 1, residuals.size
    of_people = np.empty(persons), np.empty(persons), np.empty(persons)
    posterior = LevelPosterior(*of_people, np.empty((variances.size, readings)), np.empty(readings), np.empty((variances.size, readings)))
    # A level whose weight is below the rounding of the rounding adds nothing to a reading's sums, however far away the reading is.
    launch(
        _posterior_kernel, residuals, first, level_variance, _level_step(persons), REACH, _EPSILON, log_shares - 0.5 * (_LOG_TWO_PI + np.log(variances)),
        0.5 / variances, *posterior,
    )
    return posterior


class _Point(NamedTuple):
    """The likelihood at some parameters, with u's prior, its gradient there, and what they stand for."""

    parameters: F64Array
    value: float
    gradient: F64Array
    level_variance: float
    log_shares: F64Array
    log_sizes: F64Array
    variances: F64Array
    rounding: float
    posterior: LevelPosterior


class _Model:
    """The likelihood of some people's occasions, and its climb. The parameters are gamma for the columns of ``basis``, lambda, u, the first size's a,
    and every further size's log(p_k / p_1) and a_k."""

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

    def start(self, exponent: float) -> F64Array:
        """Least squares, moved to the residuals' median, and half of their variance each to the level and to noise of one size, by their median
        square, which gross errors barely move."""
        transformed, log_slopes, _bend = box_cox(self.occasions.values, exponent)
        fixed = self.basis.T @ transformed / transformed.size
        residuals = transformed - self.basis @ fixed
        middle = float(np.median(residuals))
        spread = float(np.median(np.square(residuals - middle))) / float(chi2.median(1)) / float(np.mean(self._rounding(log_slopes)))
        return np.concatenate([fixed + middle * np.mean(self.basis, axis=0), [exponent, 0.0, np.log(max(0.5 * spread, 1.0))]])

    def fixed_effects(self, parameters: F64Array) -> F64Array:
        """gamma for the design's own columns."""
        return scipy.linalg.solve_triangular(self.triangle, parameters[: self.exponent_place])

    def at(self, parameters: F64Array) -> _Point:
        """The likelihood at ``parameters``. With n_k and t on the logarithm's scale, log t = u + sum_k p_k log n_k."""
        fixed, (exponent, log_ratio), noise = np.split(parameters, [self.exponent_place, self.ratio_place + 1])
        transformed, log_slopes, bend = box_cox(self.occasions.values, exponent)
        roundings = self._rounding(log_slopes)
        rounding = float(roundings.mean())
        log_shares = scipy.special.log_softmax(np.append(0.0, noise[1::2]))
        shares, log_sizes = np.exp(log_shares), np.log(rounding) + noise[::2]
        centre = float(shares @ log_sizes)
        level_variance = float(np.exp(log_ratio + centre))
        variances = np.exp(log_sizes) + LEAST_NOISE * level_variance
        posterior = level_posterior(transformed - self.basis @ fixed, self.first, level_variance, log_shares, variances)
        readings = posterior.shares.sum(axis=1)
        # The derivatives in every s_k, in log t and in every log n_k.
        by_variance = 0.5 * (posterior.squares.sum(axis=1) / variances - readings) / variances
        by_level = 0.5 * (posterior.level_second_moment.sum() / level_variance - self.occasions.person_count) + LEAST_NOISE * level_variance * by_variance.sum()
        by_size = by_variance * np.exp(log_sizes) + by_level * shares
        gradient = np.empty(parameters.size)
        gradient[: self.exponent_place] = self.basis.T @ posterior.pull
        gradient[self.exponent_place] = by_size.sum() * 2.0 * np.mean(roundings * self.log_ratios) / rounding - posterior.pull @ bend
        gradient[self.ratio_place] = by_level - np.tanh(0.5 * log_ratio)
        gradient[self.ratio_place + 1 :: 2] = by_size
        gradient[self.ratio_place + 2 :: 2] = (readings - self.log_ratios.size * shares + by_level * shares * (log_sizes - centre))[1:]
        value = float(posterior.log_likelihood.sum()) + _log_share_prior(log_ratio)
        return _Point(parameters, value, gradient, level_variance, log_shares, log_sizes, variances, rounding, posterior)

    def climb(self, parameters: F64Array, held: tuple[int, ...] = ()) -> _Point:
        """The maximum above ``parameters``, those of ``held`` where they are. L-BFGS learns the curvature as it goes, so it begins again
        where it ended, until that gains nothing. The covariates' effects are in units of the noise there, its sizes' geometric mean."""
        reached = self.at(parameters)
        reach = np.append(np.full(self.exponent_place, np.inf), np.full(parameters.size - self.exponent_place, _LARGEST))
        reach[self.exponent_place] /= np.abs(self.log_ratios).max()
        least = -reach
        least[self.ratio_place + 1 :: 2] = 0.0
        fixed = np.isin(np.arange(parameters.size), (*self.held, *held))

        def loss(scaled: F64Array, units: F64Array) -> tuple[float, F64Array]:
            point = self.at(scaled * units)
            return -point.value, -point.gradient * units

        while True:
            units = np.ones(parameters.size)
            units[: self.exponent_place] = np.exp(0.5 * float(np.exp(reached.log_shares) @ reached.log_sizes))
            before, begun = reached.value, reached.parameters / units
            ended = scipy.optimize.minimize(
                loss, begun, args=(units,), jac=True, method="L-BFGS-B",
                bounds=np.column_stack([np.where(fixed, begun, least / units), np.where(fixed, begun, reach / units)]),
                options={"ftol": FIT_TOLERANCE**2 / max(abs(before), 1.0), "gtol": 0.0},
            )
            reached = self.at(ended.x * units)
            if reached.value - before < FIT_TOLERANCE:
                break
        if ended.status == 1:  # scipy's for a climb that its limit of passes cut off
            LOGGER.warning("a measured trait's fit may end short of its maximum: %s", ended.message)
        elif not ended.success:
            LOGGER.info("a measured trait's fit ended where no further step raised its likelihood (%s)", ended.message)
        return reached

    def evidence(self, point: _Point) -> float:
        return point.value - 0.5 * point.parameters.size * float(np.log(self.log_ratios.size))

    def grown(self, point: _Point) -> F64Array:
        """``point``'s parameters with one more noise size, where its readings' errors gain most by one.

        The errors are taken at their posterior mean squares, counted by half powers of 2, and the size and its share are tried at powers of 2. It is
        only where the climb begins."""
        halves, counts = np.unique(np.round(2.0 * np.log2(np.maximum(point.posterior.squares.sum(axis=0), point.rounding))), return_counts=True)
        squares, readings = np.exp2(0.5 * halves), self.occasions.values.size

        def log_densities(variances: F64Array) -> F64Array:
            return -0.5 * (_LOG_TWO_PI + np.log(variances) + squares[:, None] / variances)

        present = scipy.special.logsumexp(point.log_shares + log_densities(point.variances), axis=1)
        variances = point.rounding * np.exp2(np.arange(1.0, max(np.ceil(np.log2(squares[-1] / point.rounding)), 0.0) + 2.0))
        shares = np.exp2(-np.arange(1.0, np.ceil(np.log2(readings)) + 1.0))
        excess = log_densities(variances).T - present
        gains = np.logaddexp(np.log1p(-shares)[:, None, None], np.log(shares)[:, None, None] + excess) @ counts
        which, size = np.unravel_index(int(np.argmax(gains)), gains.shape)
        share, variance = float(shares[which]), float(variances[size])
        moved = np.append(point.parameters, [np.log(share) - np.log1p(-share) - point.log_shares[0], np.log(variance / point.rounding)])
        # The level's variance stays.
        centre = (1.0 - share) * float(np.exp(point.log_shares) @ point.log_sizes) + share * float(np.log(variance))
        moved[self.ratio_place] = np.log(point.level_variance) - centre
        return moved

    def fit(self, parameters: F64Array) -> _Point:
        """The maximum above ``parameters``, with as many noise sizes as raise ``evidence``.

        The first one more is added before the climb. Afterwards the exponent may have bent the scale around gross errors, and with it every
        ordinary reading, where a size for them would have left it as it is."""
        begun = self.at(parameters)
        best = self.climb(parameters)
        while self.evidence(larger := self.climb(self.grown(begun))) > self.evidence(best):
            begun = best = larger
        return best


def _log_share_prior(log_ratio: float) -> float:
    """The log density of u where the level's share e^u / (1 + e^u) is uniform: the standard logistic's."""
    return float(log_ratio - 2.0 * np.logaddexp(0.0, log_ratio))


def _ordinary(log_shares: F64Array, variances: F64Array) -> BoolArray:
    """Which noise sizes are the ordinary readings'. The others are gross errors'.

    On the logarithm's scale an error's square has a density with a hump for each size. Sizes near each other share one hump, which is how tails
    heavier than a normal's look. A size behind a valley belongs to readings of another kind. The ordinary sizes lie before the first
    valley that most readings lie before; without one all are."""
    logs = np.log(variances)
    # One size's hump is 3.6 wide at half its height, so the density hardly bends within a step of an eighth, 0.125.
    places = np.arange(logs.min(), logs.max() + 0.125, 0.125)
    ratios = np.exp(places[:, None] - logs)
    terms = log_shares + 0.5 * (places[:, None] - logs) - 0.5 * ratios
    rising = np.sum(np.exp(terms - terms.max(axis=1, keepdims=True)) * (1.0 - ratios), axis=1) > 0.0
    for valley in places[1:][rising[1:] & ~rising[:-1]]:
        if np.exp(log_shares[logs < valley]).sum() > 0.5:
            return logs < valley
    return np.ones(variances.size, dtype=bool)


def _averaged(model: _Model, point: _Point) -> OccasionModelFit:
    """The levels' posterior averaged over the share, which the readings may leave open.

    p(u | z) is the likelihood at each u, the other parameters at their maximum there (``climb`` with u held), times u's prior.
    Where nobody has a second reading the likelihood is flat, and p(u | z) is the prior. Its trapezoid's step is one at which the density has
    fallen by at most a nat, sqrt(2) standard deviations of a normal one, which leaves an error of 2 exp(-pi^2) = 1e-4, and it goes out
    until a side's last weight is below SHARE_TOLERANCE of the sum. A likelihood can have two maxima: where a climb on the way finds a higher
    one than ``point``, the average begins again from there."""
    place = model.ratio_place

    def held_at(log_ratio: float, near: _Point) -> _Point:
        moved = near.parameters.copy()
        moved[place] = log_ratio
        return model.climb(moved, (place,))

    middle = float(point.parameters[place])
    step = float(np.pi / np.sqrt(3.0))  # the prior's standard deviation
    while (fall := point.value - (beside := held_at(middle + step, point)).value) > 1.0:
        step /= float(np.sqrt(2.0 * fall))
    points = {0: point, 1: beside}
    for side in (1, -1):
        number = side
        while True:
            if number not in points:
                points[number] = held_at(middle + number * step, points[number - side])
            values = np.array([known.value for known in points.values()])
            if np.exp(points[number].value - values.max()) < SHARE_TOLERANCE * np.exp(values - values.max()).sum():
                break
            number += side
    highest = max(points.values(), key=lambda known: known.value)
    if highest.value > point.value + FIT_TOLERANCE:
        return _averaged(model, model.climb(highest.parameters))
    weights = scipy.special.softmax([known.value for known in points.values()])
    people = model.occasions.person_count
    mean, square, reliability = np.zeros(people), np.zeros(people), np.zeros(people)
    gross_error = np.zeros(model.occasions.values.size)
    noise, variance, share_of_level = 0.0, 0.0, []
    for weight, known in zip(weights, points.values(), strict=True):
        posterior, ordinary = known.posterior, _ordinary(known.log_shares, known.variances)
        errors = float(posterior.squares[ordinary].sum() / posterior.shares[ordinary].sum())
        gross_error += weight * posterior.shares[~ordinary].sum(axis=0)
        mean += weight * posterior.level_mean
        square += weight * posterior.level_second_moment
        reliability += weight * (1.0 - (posterior.level_second_moment - np.square(posterior.level_mean)) / known.level_variance)
        noise, variance = noise + weight * errors, variance + weight * known.level_variance
        share_of_level.append(known.level_variance / (known.level_variance + errors))
    repeatability = float(weights @ share_of_level)
    return OccasionModelFit(
        exponent=float(point.parameters[model.exponent_place]), fixed_effects=model.fixed_effects(point.parameters), level_variance=float(variance),
        noise_variances=point.variances, noise_shares=np.exp(point.log_shares), level_mean=mean, level_posterior_variance=square - np.square(mean),
        gross_error=gross_error, noise_second_moment=float(noise), log_evidence=model.evidence(point), reliability=reliability, repeatability=repeatability,
        repeatability_deviation=float(np.sqrt(max(float(weights @ np.square(share_of_level)) - repeatability**2, 0.0))),
    )


# One thread for BLAS, as in ``stage2_wiring.fit_models``: with sixteen the fit of 30,000 people took over twice as long, and
# their number showed in its last digits.
@threadpool_limits.wrap(limits=1, user_api="blas")
def fit_occasion_model(occasions: Occasions) -> OccasionModelFit:
    """The fit with the most evidence (``_Model.fit``), averaged over the share."""
    model = _Model(occasions)
    return _averaged(model, model.fit(model.start(1.0)))
