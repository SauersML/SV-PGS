"""The measurement model of a quantitative trait's occasions.

Occasion j of person i is a positive reading y_ij in the trait's canonical unit, and

    z_ij = h(y_ij) = d_ij' gamma + T_i + e_ij,   T_i ~ N(0, t),   e_ij ~ (1 - p) N(0, s) + p N(0, S),   S > s.

- h is the Box-Cox transform m + m ((y / m)^lambda - 1) / lambda (m + m log(y / m) at lambda = 0), m the readings'
  geometric mean. It touches the reading at m, h(m) = m and h'(m) = 1, so at every lambda the level and the noise are
  in the trait's unit, and its log Jacobian (lambda - 1) log(y / m) sums to 0 over the readings.
- T_i is the person's long-run level. The target is E[T_i | occasions], with reliability 1 - Var(T_i | occasions) / t.
- The second, wider noise is for gross errors (a typo, a unit confusion). A reading that has it hardly moves its person's level; none is
  cut at a hand-set range. How many have it is learned, and where none ask for it p goes to 0.
- u = log(t / n), n the ordinary noise before LEAST_NOISE. Only people with several readings tell the level from the noise, and where
  few or none have them, u stays open. Its prior is the standard logistic, under which every share e^u / (1 + e^u) of the two is as likely
  as another, and the targets are averaged over its posterior (``_averaged``), for every trait alike: with many repeated readings that is
  the fit at its maximum, with none the prior speaks.

The ordinary noise is n = r + e^a, and r is the readings' rounding. Recorded values are rounded to a resolution delta (the smallest
gap between distinct recorded values), on the transformed scale to a width w = (y / m)^(lambda - 1) |c| delta, c the
reading's derivative in its recorded value (1 for a reading that is one; an eGFR is computed from recorded creatinine).
A rounded reading's likelihood is a probability, so together their densities are at most prod 1 / w. So r is the mean of w^2 over 2 pi:
at its peak a normal of that variance has density 1 over w's root mean
square, which is at least w's geometric mean. A smaller one takes equal rounded readings for exact repeats, and
gains without limit from them: from the smallest w a wrong lambda could win. (The geometric mean would hold the bound
too, but where many readings sit at the lowest recordable value they are the equal ones, and the widest. The mean's
price is that one reading of a great width, such as a mistyped one at a negative lambda, raises everyone's floor.)

What the fit costs is known before it begins (``level_posterior``):
- Given which of a person's J readings are gross, the level is normal, of variance at least v = 1 / (1 / t + J / s). There are 2^J ways, so
  the level's density is a sum of that many normal ones, none narrower than v. A trapezoid sum with steps of c sqrt(v) errs in each of
  them by at most 2 exp(-2 pi^2 / c^2) of it (Poisson's summation formula), so by no more in all, whatever the readings are.
- The levels go out to where a normal one has float64's rounding as its probability. With s at least LEAST_NOISE t there are at most
  2 REACH sqrt(1 + J / LEAST_NOISE) / c steps for a person, and for a common trait about seventy.

Everything is climbed together, gamma, lambda, u and the noise, on this likelihood and its gradient (Fisher's identity: the expected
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
"""The ordinary noise's variance is at least this share of the level's, 1e-3. With less, one reading settles over .999 of its person's level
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
    # The ordinary noise's and the gross errors', s and S, and their shares of the readings, 1 - p and p.
    noise_variances: F64Array
    noise_shares: F64Array
    level_mean: F64Array
    level_posterior_variance: F64Array
    # The readings' errors' posterior mean square, gross ones included.
    noise_second_moment: float
    # Schwarz's: the log-likelihood with u's prior, less half the log of the number of readings for each parameter.
    log_evidence: float
    # Each person's share of the variance of their level that their readings settle, 1 - Var(T_i | u, z_i) / t, averaged like the rest.
    reliability: F64Array
    # The level's share of a reading's variance, t / (t + noise): its posterior mean and standard deviation.
    repeatability: float
    repeatability_deviation: float


class LevelPosterior(NamedTuple):
    """Every person's log-likelihood and their level's first two moments, and for every reading under that posterior: the probability that it
    is gross, the expected derivative of its log density in itself with its sign turned, E[e / s_e], and its error's square where its noise is
    the ordinary and where it is the wide one."""

    log_likelihood: F64Array
    level_mean: F64Array
    level_second_moment: F64Array
    gross: F64Array
    pull: F64Array
    squares: F64Array


def _level_step(person_count: int) -> float:
    """c of the module docstring: all persons' log-likelihoods together are off by at most FIT_TOLERANCE's square, below what a climb sees."""
    return float(np.pi * np.sqrt(2.0 / np.log(2.0 * person_count / FIT_TOLERANCE**2)))


@compiled(parallel=True, error_model="numpy")
def _posterior_kernel(
    residuals, first, level_variance, step, reach, rounding, log_heights, rates, log_likelihood, level_mean, level_square, gross, pull, squares,
):
    certain = -np.log(rounding)  # log(1 + e^x) is x to rounding above it, and 0 below its negative
    for person in numba.prange(first.shape[0] - 1):
        begin, end = first[person], first[person + 1]
        spacing = step / np.sqrt(1.0 / level_variance + 2.0 * rates[0] * (end - begin))
        side = int(np.ceil(reach * np.sqrt(level_variance) / spacing))
        weights = np.empty(2 * side + 1)
        for node in range(weights.size):
            weights[node] = -0.5 * (spacing * (node - side)) ** 2 / level_variance
        for reading in range(begin, end):
            for node in range(weights.size):
                square = (residuals[reading] - spacing * (node - side)) ** 2
                ahead = log_heights[1] - log_heights[0] + (rates[0] - rates[1]) * square  # the log of gross over ordinary
                weights[node] += log_heights[0] - rates[0] * square
                if ahead > certain:
                    weights[node] += ahead
                elif ahead > -certain:
                    weights[node] += np.log1p(np.exp(ahead))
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
            wide = drawn = near = far = 0.0
            for node in range(weights.size):
                weight = weights[node]
                if weight < rounding * rounding:
                    continue
                error = residuals[reading] - spacing * (node - side)
                square = error * error
                share = 1.0 / (1.0 + np.exp(log_heights[0] - log_heights[1] - (rates[0] - rates[1]) * square))
                wide += weight * share
                drawn += weight * error * 2.0 * ((1.0 - share) * rates[0] + share * rates[1])
                near += weight * (1.0 - share) * square
                far += weight * share * square
            gross[reading], pull[reading], squares[0, reading], squares[1, reading] = wide, drawn, near, far


def level_posterior(residuals: F64Array, first: I64Array, level_variance: float, log_shares: F64Array, variances: F64Array) -> LevelPosterior:
    """Every person's level given their residuals ``residuals[first[i]:first[i + 1]]``, summed over equally spaced levels (module docstring).
    ``log_shares`` and ``variances`` are the ordinary noise's and the gross errors'."""
    persons, readings = first.size - 1, residuals.size
    of_people = np.empty(persons), np.empty(persons), np.empty(persons)
    posterior = LevelPosterior(*of_people, np.empty(readings), np.empty(readings), np.empty((2, readings)))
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
    variances: F64Array
    posterior: LevelPosterior


class _Model:
    """The likelihood of some people's occasions, and its climb. The parameters are gamma for the columns of ``basis``, lambda, u, a, and the gross
    errors' log(S / s - 1) and log(p / (1 - p))."""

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
        """Least squares, moved to the residuals' median, and half of their variance each to the level and the ordinary noise, by their median
        square, which gross errors barely move. Gross are the readings farther out than one of so many normal ones."""
        transformed, log_slopes, _bend = box_cox(self.occasions.values, exponent)
        fixed = self.basis.T @ transformed / transformed.size
        residuals = transformed - self.basis @ fixed
        middle = float(np.median(residuals))
        squares = np.square(residuals - middle)
        spread = max(float(np.median(squares)) / float(chi2.median(1)), float(np.mean(self._rounding(log_slopes))))
        edge = spread * float(chi2.isf(1.0 / squares.size, 1))
        far = squares > edge
        wide = spread + (float(squares[far].mean()) if far.any() else edge)
        gross = (1.0 + far.sum()) / (2.0 + far.size)
        law = exponent, 0.0, np.log(0.5 * spread), np.log(wide / (0.5 * spread) - 1.0), scipy.special.logit(gross)
        return np.concatenate([fixed + middle * np.mean(self.basis, axis=0), law])

    def fixed_effects(self, parameters: F64Array) -> F64Array:
        """gamma for the design's own columns."""
        return scipy.linalg.solve_triangular(self.triangle, parameters[: self.exponent_place])

    def at(self, parameters: F64Array) -> _Point:
        fixed, (exponent, log_ratio, log_noise, log_excess, gross_logit) = np.split(parameters, [self.exponent_place])
        transformed, log_slopes, bend = box_cox(self.occasions.values, exponent)
        rounding = self._rounding(log_slopes)
        ratio, excess = np.exp(log_ratio), np.exp(log_excess)
        noise = rounding.mean() + np.exp(log_noise)
        level_variance, raised = float(noise * ratio), 1.0 + LEAST_NOISE * ratio
        variances = noise * raised * np.array([1.0, 1.0 + excess])
        log_shares = scipy.special.log_expit(np.array([-gross_logit, gross_logit]))
        posterior = level_posterior(transformed - self.basis @ fixed, self.first, level_variance, log_shares, variances)
        gross = posterior.gross.sum()
        # The derivatives in t, s and S.
        by_level = 0.5 * (posterior.level_second_moment.sum() / level_variance - self.first.size + 1) / level_variance
        by_variance = 0.5 * (posterior.squares.sum(axis=1) / variances - np.array([self.log_ratios.size - gross, gross])) / variances
        by_ordinary = by_variance[0] + by_variance[1] * (1.0 + excess)
        by_noise = by_level * ratio + by_ordinary * raised
        gradient = np.concatenate([
            self.basis.T @ posterior.pull,
            [
                by_noise * 2.0 * np.mean(rounding * self.log_ratios) - posterior.pull @ bend,
                by_level * level_variance + by_ordinary * noise * LEAST_NOISE * ratio - np.tanh(0.5 * log_ratio),
                by_noise * np.exp(log_noise),
                by_variance[1] * variances[0] * excess,
                gross - self.log_ratios.size * np.exp(log_shares[1]),
            ],
        ])
        value = float(posterior.log_likelihood.sum()) + _log_share_prior(log_ratio)
        return _Point(parameters, value, gradient, level_variance, log_shares, variances, posterior)

    def climb(self, parameters: F64Array, held: tuple[int, ...] = ()) -> _Point:
        """The maximum above ``parameters``, those of ``held`` where they are. L-BFGS learns the curvature as it goes, so it begins again
        where it ended, until that gains nothing."""
        units = np.ones(parameters.size)
        units[: self.exponent_place] = np.exp(0.5 * parameters[self.ratio_place + 1])
        reach = np.append(np.full(self.exponent_place, np.inf), np.full(parameters.size - self.exponent_place, _LARGEST))
        reach[self.exponent_place] /= np.abs(self.log_ratios).max()
        fixed = np.isin(np.arange(parameters.size), (*self.held, *held))

        def loss(scaled: F64Array) -> tuple[float, F64Array]:
            point = self.at(scaled * units)
            return -point.value, -point.gradient * units

        reached = self.at(parameters)
        while True:
            before, begun = reached.value, reached.parameters / units
            ended = scipy.optimize.minimize(
                loss, begun, jac=True, method="L-BFGS-B",
                bounds=np.column_stack([np.where(fixed, begun, -reach / units), np.where(fixed, begun, reach / units)]),
                options={"ftol": FIT_TOLERANCE**2 / max(abs(before), 1.0), "gtol": 0.0},
            )
            reached = self.at(ended.x * units)
            if reached.value - before < FIT_TOLERANCE:
                break
        if not ended.success:
            LOGGER.warning("a measured trait's fit may end short of its maximum: %s", ended.message)
        return reached

    def evidence(self, point: _Point) -> float:
        return point.value - 0.5 * float(np.log(self.log_ratios.size)) * point.parameters.size


def _log_share_prior(log_ratio: float) -> float:
    """The log density of u where the level's share e^u / (1 + e^u) is uniform: the standard logistic's."""
    return float(log_ratio - 2.0 * np.logaddexp(0.0, log_ratio))


def _averaged(model: _Model, point: _Point) -> OccasionModelFit:
    """The levels' posterior averaged over the share, which the readings may leave open.

    p(u | z) is the likelihood at each u, the other parameters at their maximum there (``climb`` with u held), times u's prior.
    Where nobody has a second reading the likelihood is flat, and p(u | z) is the prior. Its trapezoid's step is one at which the density has
    fallen by at most a nat, sqrt(2) standard deviations of a normal one, which leaves an error of 2 exp(-pi^2) = 1e-4, and it goes out
    until a side's last weight is below SHARE_TOLERANCE of the sum."""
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
    weights = scipy.special.softmax([known.value for known in points.values()])
    people = model.occasions.person_count
    mean, square, reliability = np.zeros(people), np.zeros(people), np.zeros(people)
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
        noise_variances=point.variances, noise_shares=np.exp(point.log_shares), level_mean=mean, level_posterior_variance=square - np.square(mean),
        noise_second_moment=float(noise), log_evidence=model.evidence(point), reliability=reliability, repeatability=repeatability,
        repeatability_deviation=float(np.sqrt(max(float(weights @ np.square(share_of_level)) - repeatability**2, 0.0))),
    )


# One thread for BLAS, as in ``stage2_wiring.fit_models``: with sixteen the fit of 30,000 people took over twice as long, and
# their number showed in its last digits.
@threadpool_limits.wrap(limits=1, user_api="blas")
def fit_occasion_model(occasions: Occasions) -> OccasionModelFit:
    """The fit at its maximum, averaged over the share."""
    model = _Model(occasions)
    return _averaged(model, model.climb(model.start(1.0)))
