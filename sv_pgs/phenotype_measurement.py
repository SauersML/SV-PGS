"""The measurement model of a quantitative trait's occasions.

Occasion j of person i is a positive reading y_ij in the trait's canonical unit, and

    z_ij = h(y_ij) = d_ij' gamma + T_i + e_ij,   T_i ~ N(0, tau^2),   e_ij ~ sum_k pi_k N(0, s_k).

- h is the Box-Cox transform m + m ((y / m)^lambda - 1) / lambda (m + m log(y / m) at lambda = 0), m the readings'
  geometric mean. It touches the reading at m, h(m) = m and h'(m) = 1, so at every lambda the level and the noise are
  in the trait's unit, and its log Jacobian (lambda - 1) log(y / m) sums to 0 over the readings. lambda maximizes the
  profile evidence.
- T_i is the person's long-run level. The target is E[T_i | occasions], with reliability
  1 - Var(T_i | occasions) / tau^2 (the Tweedie identities).
- pi is the lattice form of the noise's continuous mixing density g over t = log s: log g is
  a smooth function of t whose third-difference roughness is penalized with a learned weight, on the
  engine's own one-class prior (``scale_mixture_ep``). A gross error (a typo, a unit confusion) is
  downweighted by the density, not cut at a hand-set range.

The lattice starts where the readings' rounding ends. Recorded values are rounded to a resolution delta (the smallest
gap between distinct recorded values), on the transformed scale to a width w = (y / m)^(lambda - 1) |c| delta, c the
reading's derivative in its recorded value (1 for a reading that is one; an eGFR is computed from recorded creatinine).
A rounded reading's likelihood is a probability, so together their densities are at most prod 1 / w. The smallest noise
variance is therefore the mean of w^2 over 2 pi: at its peak a normal of that variance has density 1 over w's root mean
square, which is at least w's geometric mean. A smaller one takes equal rounded readings for exact repeats, and
gains without limit from them: from the smallest w a wrong lambda could win. (The geometric mean would hold the bound
too, but where many readings sit at the lowest recordable value they are the equal ones, and the widest. The mean's
price is that one reading of a great width, such as a mistyped one at a negative lambda, raises everyone's floor.)
The lattice reaches the largest squared within-person deviation, past it by its own width,
and its spacing is halved until its quadrature in t meets the evidence tolerance. The extent past the largest
deviation is generous, not derived.

Inference is exact in T_i, which is one-dimensional: EM over the complete data
(T_i, each occasion's lattice component), with the density's step on the exact likelihood.
- E-step: p(T_i | z_i) by the trapezoid rule in T. Each person's step is certified by the Trefethen-Weideman
  bound with the mass-weighted strip modulus, bounded in closed form (its strip width searched per person),
  and the ends by a tail bound (``level_posterior``). Duplicated
  readings, whose integrand spikes, need no separate treatment: their modulus bound is large, so their step
  is small. The sums over the lattice's components depend on one residual only, so they are tabulated
  (``_NoiseTables``) and a person costs their nodes times their occasions, however fine the lattice.
- M-steps (ECME, Liu and Rubin 1994): gamma by PX-EM (the levels' prior mean expanded and absorbed
  into the intercept, Liu, Rubin and Wu 1998), then tau^2 and the density's coefficients together by Newton on the exact
  penalized marginal likelihood, whose curvature is the observed information by Louis' identity. Where there is no Laplace
  evidence (far from the maximum, or where components' masses vanish) EM's own
  updates are accelerated by SQUAREM (Varadhan and Roland 2008). Speculative points whose E-step does not exist
  are rejected, never approximated.
- The penalty weight maximizes the Laplace evidence of the exact marginal likelihood (the engine's B + S
  form: the penalty's log pseudo-determinant, the null space profiled), whose curvature is the observed
  information by Louis' identity. At the upper end of its resolvable range it moves to infinity exactly, which the
  evidence tends to; towards 0 the evidence falls without end. A maximum that is not certified (the penalized
  coefficients' curvature not positive definite, or a Newton decrement above FIT_TOLERANCE) counts as the lowest evidence.

Tolerances hold numerical error below statistical error. Every stop resolves EVIDENCE_TOLERANCE, 1/2 nat of
total evidence (within one posterior standard deviation of the parameters it settles), and each person's
quadrature has relative error 1 - e^(-EVIDENCE_TOLERANCE / n), so the n persons together stay within it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import NamedTuple

import numba
import numpy as np
import scipy.linalg
from scipy.special import digamma, polygamma
from scipy.stats import chi2

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.host_kernels import launch
from sv_pgs.scale_mixture_ep import (
    ROUGHNESS_ORDER,
    MixtureHyperparameters,
    ScaleMixturePrior,
    SmoothingBlock,
    class_log_density,
    halved_lattice,
    relattice,
    scale_mixture_prior,
    spacing_bound,
)

# One posterior standard deviation of the parameters, in nats (module docstring).
EVIDENCE_TOLERANCE = 0.5
# Each fit's remaining gain: the searches compare spans of evidence to EVIDENCE_TOLERANCE, which fits short of their
# maxima by at most this much move by at most twice it, half the tolerance.
FIT_TOLERANCE = EVIDENCE_TOLERANCE / 4
_EPSILON = float(np.finfo(np.float64).eps)
_HALF_PRECISION = _EPSILON**0.5
_LOG_TWO_PI = float(np.log(2.0 * np.pi))
_GOLDEN = 0.5 * (3.0 - np.sqrt(5.0))
_FLOAT64_BYTES = 8


def _logsumexp(values: F64Array, axis: int) -> F64Array:
    """log sum exp over ``axis``, shifted by the largest term (-inf where every term is -inf)."""
    largest = np.max(values, axis=axis, keepdims=True)
    shift = np.where(np.isfinite(largest), largest, 0.0)
    shifted = values - shift
    np.exp(shifted, out=shifted)
    with np.errstate(divide="ignore"):
        return np.squeeze(shift, axis=axis) + np.log(np.sum(shifted, axis=axis))


def box_cox(values: F64Array, exponent: float) -> tuple[F64Array, F64Array]:
    """(h(y), log h'(y)) for positive readings y (module docstring)."""
    log_ratios = np.log(values)
    centre = np.mean(log_ratios)
    log_ratios -= centre
    powers = log_ratios if exponent == 0.0 else np.expm1(exponent * log_ratios) / exponent
    return np.exp(centre) * (1.0 + powers), (exponent - 1.0) * log_ratios


READING_ROUNDINGS = 8
"""The rounded float64 operations a recorded value carries before it reaches the model, bounded: a unit conversion and
a same-day mean's sum and division (all_of_us), each at most half an ulp of the value, with margin. Two values closer
than this many ulps of the larger are one value written two ways ((0.1 + 0.2) / 2 against 0.15, 66 x 2.54 against
167.64), never a recording resolution: that gap would put the lattice's floor at a variance near 1e-30."""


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
    prior: ScaleMixturePrior
    hyperparameters: MixtureHyperparameters
    level_mean: F64Array
    level_posterior_variance: F64Array
    # The readings' errors' posterior mean square. The fitted density's own second moment is no measure of it: past the
    # largest error only the roughness penalty decides the density, and a mass of 1e-6 there can outweigh the rest.
    noise_second_moment: float
    log_likelihood: float
    log_evidence: float
    # Louis' observed information for (log tau^2, a), a scaling every noise variance by e^a.
    split_information: F64Array

    @property
    def reliability(self) -> F64Array:
        return 1.0 - self.level_posterior_variance / self.level_variance

    @property
    def split_identified(self) -> bool:
        """Whether the data separate the level variance from the noise, which traits with few within-person
        replicates can fail: the observed information for (log tau^2, a) is positive definite."""
        return _log_determinant(self.split_information) is not None


# ------------------------------------------------------------------ the noise density's tables


def person_tolerance(person_count: int) -> float:
    """Each person's relative error in L_i: 1 - e^(-tol / n), so the n log-likelihoods together move by at most
    EVIDENCE_TOLERANCE."""
    return float(-np.expm1(-EVIDENCE_TOLERANCE / person_count))


class PastMemoryBudget(MemoryError):
    """A noise-density lattice whose matrices or tables, or a person's certified trapezoid rule, that the memory budget
    does not hold."""


# The rows x K float64 matrices live at once, at most, in the tables (a component's share, its relative slope, its value
# and two derivatives before and after they are stacked, the midpoints' shares, interpolated and exact, and a sum's two
# temporaries), points x K. The engine's prior and a refit of its coefficients hold eight, K x K.
_LATTICE_MATRICES = 12


def _check_lattice(rows: int, node_count: int, working_bytes: int) -> None:
    if rows * node_count * _LATTICE_MATRICES * _FLOAT64_BYTES > working_bytes:
        raise PastMemoryBudget(f"a noise-density lattice of {node_count} nodes at {rows} rows exceeds the {working_bytes} byte budget")


class _NoiseTables(NamedTuple):
    """The noise density's functions of one residual e, at the points e_g = c sinh(g h), c^2 the smallest variance.

    Everything the E-step needs of an occasion at a level T depends on e = r - T alone, and is even in e. So the sums
    over the lattice's K components are taken here, once per E-step, and an occasion at a level costs one quintic
    Hermite interpolation in asinh(|e| / c). A table's three entries per point are a function's value and its first
    two derivatives in units of h.
    """

    scale: float
    cells_per_unit: float
    log_density: F64Array  # log f(e): points x 3
    precision: F64Array  # E[1 / s | e]: points x 3
    probabilities: F64Array  # rho_k(e) = P(component k | e): points x 3 x K
    directions: F64Array  # D, R x K: rho's leading singular directions
    features: F64Array  # D rho, then the noise score's mean and variance (``_louis_sums``): points x 3 x (R + 2)
    strips: F64Array  # 0, then strip half-widths b, each twice the last
    squares: F64Array  # e^2 at the points
    envelopes: F64Array  # log sum_k pi_k e^(b^2 / (2 s_k)) N(e; 0, s_k), falling and convex in e^2: strips x points


def _component_tables(
    log_heights: F64Array, rates: F64Array, extent: float, tolerance: float, working_bytes: int
) -> tuple[float, F64Array, F64Array, F64Array]:
    """h, and at the points up to past ``extent`` e^2, log f = log sum_k e^(log_heights_k - rates_k e^2) and each
    component's share of f, each with its derivatives. h is halved until log f and the shares, interpolated at every
    cell's midpoint, where a Hermite interpolant errs most, meet the exact ones within ``tolerance`` (or the rounding
    of their K terms)."""
    spacing, floor = 1.0, 0.5 / rates[0]

    def exact(squares: F64Array) -> tuple[F64Array, F64Array]:
        terms = log_heights - squares[:, None] * rates
        value = _logsumexp(terms, axis=1)
        return value, np.exp(terms - value[:, None])

    def interpolated(table: F64Array) -> F64Array:
        near, far = table[:-1], table[1:]
        return 0.5 * (near[:, 0] + far[:, 0]) + 5.0 / 32.0 * (near[:, 1] - far[:, 1]) + (near[:, 2] + far[:, 2]) / 64.0

    while True:
        points = spacing * np.arange(np.ceil(np.arcsinh(extent / np.sqrt(floor)) / spacing) + 2.0)
        _check_lattice(points.shape[0], rates.shape[0], working_bytes)
        squares = floor * np.stack([np.square(np.sinh(points)), spacing * np.sinh(2.0 * points), 2.0 * spacing * spacing * np.cosh(2.0 * points)], axis=1)
        value, share = exact(squares[:, 0])
        mean = share @ rates
        slope = -squares[:, 1] * mean
        bend = np.square(squares[:, 1]) * (share @ np.square(rates) - np.square(mean)) - squares[:, 2] * mean
        relative = -squares[:, 1:2] * rates - slope[:, None]
        log_density = np.stack([value, slope, bend], axis=1)
        shares = np.stack([share, share * relative, share * (np.square(relative) - squares[:, 2:] * rates - bend[:, None])], axis=1)
        middle, middle_share = exact(floor * np.square(np.sinh(points[:-1] + 0.5 * spacing)))
        errors = np.maximum(np.abs(interpolated(log_density) - middle), np.max(np.abs(interpolated(shares) - middle_share), axis=1))
        if np.all(errors <= tolerance + rates.shape[0] * _EPSILON * (1.0 + np.abs(middle))):
            return spacing, squares, log_density, shares
        spacing *= 0.5


def _product(left: F64Array, right: F64Array) -> F64Array:
    """Two functions' product, each given by its value and first two derivatives along the last axis."""
    value = left[..., 0] * right[..., 0]
    slope = left[..., 1] * right[..., 0] + left[..., 0] * right[..., 1]
    bend = left[..., 2] * right[..., 0] + 2.0 * left[..., 1] * right[..., 1] + left[..., 0] * right[..., 2]
    return np.stack([value, slope, bend], axis=-1)


def _noise_tables(
    log_masses: F64Array, variances: F64Array, extent: float, strips: F64Array, tolerance: float, louis: bool, working_bytes: int
) -> _NoiseTables:
    log_heights, rates = log_masses - 0.5 * (_LOG_TWO_PI + np.log(variances)), 0.5 / variances
    spacing, squares, log_density, probabilities = _component_tables(log_heights, rates, extent, tolerance, working_bytes)
    mean = probabilities @ rates
    directions, features = np.zeros((0, variances.shape[0])), np.zeros((squares.shape[0], 3, 0))
    if louis:
        eigenvalues, vectors = np.linalg.eigh(probabilities[:, 0].T @ probabilities[:, 0])
        directions = vectors[:, eigenvalues > _EPSILON * variances.shape[0] * eigenvalues[-1]].T
        score = _product(squares, mean) - np.array([0.5, 0.0, 0.0])
        spread = _product(_product(squares, squares), probabilities @ np.square(rates) - _product(mean, mean))
        features = np.concatenate([probabilities @ directions.T, score[..., None], spread[..., None]], axis=2)
    envelopes = np.empty((strips.shape[0], squares.shape[0]))
    launch(_fill_envelopes, log_heights, rates, squares[:, 0], strips, envelopes)
    return _NoiseTables(float(np.sqrt(variances[0])), 1.0 / spacing, log_density, 2.0 * mean, probabilities, directions, features, strips, squares[:, 0].copy(), envelopes)


@numba.njit(parallel=True, cache=True, error_model="numpy")
def _fill_envelopes(log_heights, rates, squares, strips, envelopes):
    for point in numba.prange(squares.shape[0]):
        for strip in range(strips.shape[0]):
            terms = log_heights + (strips[strip] * strips[strip] - squares[point]) * rates
            largest = np.max(terms)
            envelopes[strip, point] = largest + np.log(np.sum(np.exp(terms - largest)))


@numba.njit(cache=True, error_model="numpy", inline="always")
def _cell(residual, scale, cells_per_unit):
    """The table cell of a residual, and its place in it from 0 to 1."""
    ratio = abs(residual) / scale
    position = np.log(ratio + np.sqrt(ratio * ratio + 1.0)) * cells_per_unit
    return int(position), position - int(position)


@numba.njit(cache=True, error_model="numpy", inline="always")
def _hermite(place):
    """The quintic Hermite weights of the value, slope and bend at a cell's near end, then at its far end."""
    square, rest = place * place, 1.0 - place
    cube = square * place
    far = cube * (10.0 + place * (6.0 * place - 15.0))
    return (
        1.0 - far, place - cube * (6.0 + place * (3.0 * place - 8.0)), 0.5 * square * rest * rest * rest,
        far, cube * (place * (7.0 - 3.0 * place) - 4.0), 0.5 * cube * rest * rest,
    )


@numba.njit(cache=True, error_model="numpy", inline="always")
def _interpolated(table, cell, weights):
    # By index: a view of a row would count a reference to the shared table, in every worker at once.
    near = weights[0] * table[cell, 0] + weights[1] * table[cell, 1] + weights[2] * table[cell, 2]
    return near + weights[3] * table[cell + 1, 0] + weights[4] * table[cell + 1, 1] + weights[5] * table[cell + 1, 2]


@numba.njit(parallel=True, cache=True, error_model="numpy")
def _interpolate(residuals, scale, cells_per_unit, table, values):
    for row in numba.prange(residuals.shape[0]):
        cell, place = _cell(residuals[row], scale, cells_per_unit)
        values[row] = _interpolated(table, cell, _hermite(place))


# ------------------------------------------------------------------ the exact level posterior


@numba.njit(cache=True, error_model="numpy", inline="always")
def _log_ceiling(own, low, high, envelope, tables):
    """A bound on log prod_j g(r_j - T) over low <= T <= high, log g the envelope: each factor at the reading's
    distance from the interval, where the chord between two table points in e^2 is above a convex function (past the
    table, a falling one is below its last value)."""
    total, last = 0.0, envelope.shape[0] - 1
    for reading in own:
        distance = max(max(low - reading, reading - high), 0.0)
        cell = min(_cell(distance, tables.scale, tables.cells_per_unit)[0], last)
        total += envelope[cell]
        if cell < last:
            below, above = tables.squares[cell], tables.squares[cell + 1]
            total += (envelope[cell + 1] - envelope[cell]) * max(distance * distance - below, 0.0) / (above - below)
    return total


@numba.njit(cache=True, error_model="numpy")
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


@numba.njit(cache=True, error_model="numpy")
def _tail_holds(own, edge, side, step, level_variance, bounds, tables, tail):
    """Whether h sum |T|^m F(T) over the nodes beyond ``edge`` (above it at side 1, below at -1) is within ``bounds``
    (logs), m = 0, 1, 2.

    The occasions' product is at most its ``_log_ceiling`` there. The prior's terms are, on each interval where
    |T|^m N(T; 0, tau^2) is monotone, at most its integral plus h times its largest value: two such pieces for m = 0
    and four for m > 0 (modes at +-sqrt(m) tau), the largest value past the edge at max(edge, sqrt(m) tau).
    """
    ceiling = _log_ceiling(own, edge if side > 0 else -np.inf, np.inf if side > 0 else edge, tables.envelopes[0], tables)
    _prior_tail(side * edge, level_variance, tail)
    for power in range(3):
        peak = max(side * edge, np.sqrt(power * level_variance))
        log_peak = -0.5 * (_LOG_TWO_PI + np.log(level_variance) + peak * peak / level_variance) + (power * np.log(peak) if power else 0.0)
        if not ceiling + np.logaddexp(tail[power], np.log((4.0 if power else 2.0) * step) + log_peak) <= bounds[power]:
            return False
    return True


@numba.njit(cache=True, error_model="numpy")
def _log_moduli(own, first_level, step, count, level_variance, strip, tables, tail, moduli):
    """log of a bound on the strip modulus M_m(b), m = 0, 1, 2: the integral of |T^m F| along |Im T| = y < b.

    There |N(e + i y; 0, s)| = N(e; 0, s) e^(y^2 / (2 s)) and |T^m| <= (|x| + b)^m, so M_m(b) is at most the integral
    of (|x| + b)^m N(x; 0, tau^2) e^(b^2 / (2 tau^2)) prod_j W(r_j - x), log W the strip's envelope. Between two nodes
    each factor is at most its value at the interval's point nearest its centre and (|x| + b)^m at the end farthest
    from 0, an upper Riemann sum on the trapezoid's own nodes; past the end nodes the occasions are at most their
    ``_log_ceiling`` and (|x| + b)^m expands into the prior's tail moments. Every component counts by its own mass, so
    a narrow one of little mass costs little.
    """
    half_width, envelope = tables.strips[strip], tables.envelopes[strip]
    lift, log_width = 0.5 * half_width * half_width / level_variance, np.log(half_width)
    log_prior = lift - 0.5 * (_LOG_TWO_PI + np.log(level_variance)) + np.log(step)
    moduli[:] = -np.inf
    for side in (-1, 1):
        edge = first_level if side < 0 else first_level + (count - 1) * step
        ceiling = lift + _log_ceiling(own, edge if side > 0 else -np.inf, np.inf if side > 0 else edge, envelope, tables)
        _prior_tail(side * edge, level_variance, tail)
        moduli[0] = np.logaddexp(moduli[0], ceiling + tail[0])
        moduli[1] = np.logaddexp(moduli[1], ceiling + np.logaddexp(tail[1], log_width + tail[0]))
        moduli[2] = np.logaddexp(moduli[2], ceiling + np.logaddexp(np.logaddexp(tail[2], np.log(2.0) + log_width + tail[1]), 2.0 * log_width + tail[0]))
    logs = np.empty(count - 1)
    for interval in range(count - 1):
        left = first_level + interval * step
        nearest = max(max(left, -left - step), 0.0)
        logs[interval] = log_prior - 0.5 * nearest * nearest / level_variance + _log_ceiling(own, left, left + step, envelope, tables)
    largest = np.max(logs)
    sums = np.zeros(3)
    for interval in range(count - 1):
        left = first_level + interval * step
        farthest, term = max(abs(left), abs(left + step)) + half_width, np.exp(logs[interval] - largest)
        for power in range(3):
            sums[power] += term
            term *= farthest
    for power in range(3):
        moduli[power] = np.logaddexp(moduli[power], largest + np.log(sums[power]))


@numba.njit(cache=True, error_model="numpy")
def _certified_step(own, first_level, step, count, level_variance, strip, log_shares, tables, tail, moduli):
    """The largest step the strip certifies: the trapezoid rule's error is at most 2 M_m(b) / (e^(2 pi b / h) - 1)
    (Trefethen and Weideman 2014, Theorem 5.1), so h <= 2 pi b / ln(1 + 2 M_m(b) / e^log_shares_m)."""
    _log_moduli(own, first_level, step, count, level_variance, strip, tables, tail, moduli)
    return 2.0 * np.pi * tables.strips[strip] / np.logaddexp(0.0, np.log(2.0) + np.max(moduli - log_shares))


_DONE, _PAST_TABLES, _TOO_MANY_NODES, _NOT_FINITE = range(4)


@numba.njit(cache=True, error_model="numpy")
def _person_posterior(own, person, level_variance, tolerance, node_limit, searching, tables, grid, summary, own_sums, mass, scatter, split):
    """One person's E-step (``level_posterior``), added to their chunk's sums; returns what came of it."""
    step, centre, below, above = grid[0, person], grid[1, person], grid[2, person], grid[3, person]
    last_strip = tables.strips.shape[0] - 1
    strip = int(min(max(np.rint(np.log2(grid[4, person] / tables.strips[1])), 0.0) + 1.0, float(last_strip)))
    log_totals, tail, moduli = np.empty(3), np.empty(3), np.empty(3)
    log_prior = -0.5 * (_LOG_TWO_PI + np.log(level_variance))
    while True:
        low, high = -max(np.ceil(below / step), 1.0), max(np.ceil(above / step), 1.0)
        while True:
            if not high - low < node_limit:
                return _TOO_MANY_NODES
            first_level, count = centre + low * step, int(high - low) + 1
            logs = np.empty(count)
            for node in range(count):
                level = first_level + node * step
                logs[node] = log_prior - 0.5 * level * level / level_variance
                for reading in own:
                    cell, place = _cell(reading - level, tables.scale, tables.cells_per_unit)
                    if cell >= tables.log_density.shape[0] - 1:
                        return _PAST_TABLES
                    logs[node] += _interpolated(tables.log_density, cell, _hermite(place))
            largest = np.max(logs)
            if not np.isfinite(largest):
                return _NOT_FINITE
            weights = np.exp(logs - largest)
            sums = np.zeros(3)
            for node in range(count):
                term = weights[node]
                for power in range(3):
                    sums[power] += term
                    term *= abs(first_level + node * step)
            log_totals[:] = largest + np.log(sums * step)
            # The relative error's shares: half to the trapezoid rule, a quarter to each tail.
            bounds = np.log(0.25 * tolerance) + log_totals
            lower = _tail_holds(own, first_level, -1, step, level_variance, bounds, tables, tail)
            upper = _tail_holds(own, centre + high * step, 1, step, level_variance, bounds, tables, tail)
            if lower and upper:
                break
            low, high = (low if lower else 2.0 * low), (high if upper else 2.0 * high)
        below, above = -low * step, high * step
        # An integral is at least its lattice sum over 1 + tolerance.
        log_shares = np.log(0.5 * tolerance / (1.0 + tolerance)) + log_totals
        certified = _certified_step(own, first_level, step, count, level_variance, strip, log_shares, tables, tail, moduli)
        if searching or step > certified:
            for move in (-1, 1):
                while 1 <= strip + move <= last_strip:
                    trial = _certified_step(own, first_level, step, count, level_variance, strip + move, log_shares, tables, tail, moduli)
                    if not trial > certified:
                        break
                    strip, certified = strip + move, trial
            searching = False
        if step <= certified:
            break
        # A lattice sum moves by at most a factor 1 +- tolerance between certified grids, which moves the certified step
        # by less than a factor 1 + tolerance: shrinking by that much more leaves room below the next certificate, where
        # shrinking to it exactly creeps toward it from above.
        step = certified / (1.0 + tolerance)
    # The next grid's reaches are these, halved while their tail bounds hold.
    while 0.5 * below >= step and _tail_holds(own, centre - 0.5 * below, -1, step, level_variance, bounds, tables, tail):
        below *= 0.5
    while 0.5 * above >= step and _tail_holds(own, centre + 0.5 * above, 1, step, level_variance, bounds, tables, tail):
        above *= 0.5
    weights /= sums[0]
    mean = second = 0.0
    node_sums = np.zeros((count, tables.features.shape[2]))
    for node in range(count):
        level, weight = first_level + node * step, weights[node]
        mean += weight * level
        second += weight * level * level
        for occasion in range(own.shape[0]):
            cell, place = _cell(own[occasion] - level, tables.scale, tables.cells_per_unit)
            parts = _hermite(place)
            precision = weight * _interpolated(tables.precision, cell, parts)
            own_sums[0, occasion] += precision
            own_sums[1, occasion] += precision * level
            # Depositing the weight on the table is the interpolation's adjoint: a table's product with the deposits is
            # its function's posterior expectation, summed over the occasions.
            for part in range(3):
                mass[cell, part] += weight * parts[part]
                mass[cell + 1, part] += weight * parts[3 + part]
                for feature in range(node_sums.shape[1]):
                    node_sums[node, feature] += parts[part] * tables.features[cell, part, feature] + parts[3 + part] * tables.features[cell + 1, part, feature]
    if node_sums.shape[1]:
        _louis_sums(weights, node_sums, first_level, step, own.shape[0], level_variance, scatter, split)
    summary[0, person], summary[1, person], summary[2, person], summary[3, person] = log_totals[0], mean, second, certified
    # The next step starts halfway in log between the certified one and the largest admissible here, so it grows while
    # the certificate allows and falls back by one re-integration when it does not.
    grid[0, person], grid[1, person], grid[2, person], grid[3, person], grid[4, person] = np.sqrt(step * certified), mean, below, above, tables.strips[strip]
    return _DONE


@numba.njit(cache=True, error_model="numpy")
def _louis_sums(weights, node_sums, first_level, step, occasion_count, level_variance, scatter, split):
    """Adds a person's part of Louis' identity: Var_T(sum_j D rho_j(T)), the information for (log tau^2, a), a
    scaling every noise variance by e^a, and the covariance of log tau^2's score with sum_j D rho_j(T).

    The complete-data scores of the two are t = T^2 / (2 tau^2) - 1/2 and sum_j (e_j^2 / (2 s) - 1/2), and minus their
    derivatives t + 1/2 and the sum without its halves. Given T each occasion's component is independent, so the noise
    score's mean and variance at a node are the sums over occasions of the last two features.
    """
    size = node_sums.shape[1] - 2
    means = np.zeros(size)
    level_mean = noise_mean = level_square = noise_square = cross = 0.0
    for node in range(weights.shape[0]):
        weight, sums = weights[node], node_sums[node]
        level_score, noise_score = 0.5 * (first_level + node * step) ** 2 / level_variance - 0.5, sums[size]
        for row in range(size):
            means[row] += weight * sums[row]
            split[3 + row] += weight * level_score * sums[row]
            for column in range(size):
                scatter[row, column] += weight * sums[row] * sums[column]
        level_mean += weight * level_score
        noise_mean += weight * noise_score
        level_square += weight * level_score * level_score
        noise_square += weight * (sums[size + 1] + noise_score * noise_score)
        cross += weight * level_score * noise_score
    for row in range(size):
        split[3 + row] -= level_mean * means[row]
        for column in range(size):
            scatter[row, column] -= means[row] * means[column]
    split[0] += level_mean + 0.5 - level_square + level_mean * level_mean
    split[1] += noise_mean + 0.5 * occasion_count - noise_square + noise_mean * noise_mean
    split[2] += level_mean * noise_mean - cross


@numba.njit(parallel=True, cache=True, error_model="numpy")
def _posterior_kernel(
    residuals, first, chunks, level_variance, tolerance, node_limit, searching, tables, grid, summary, occasion_sums, outcome, mass, scatter, split
):
    for chunk in numba.prange(chunks.shape[0] - 1):
        for person in range(chunks[chunk], chunks[chunk + 1]):
            own = slice(first[person], first[person + 1])
            outcome[person] = _person_posterior(
                residuals[own], person, level_variance, tolerance, node_limit, searching, tables, grid, summary, occasion_sums[:, own],
                mass[chunk], scatter[chunk], split[chunk],
            )


class LevelGrid(NamedTuple):
    """Each person's trapezoid rule in T, the start of their next E-step: the step, the centre, the reach below and
    above it, and the strip half-width b of the step's certificate."""

    step: F64Array
    centre: F64Array
    lower_reach: F64Array
    upper_reach: F64Array
    half_width: F64Array


@dataclass(frozen=True)
class LevelPosterior:
    """The exact E-step: every person's log-likelihood and level moments, the sufficient statistics of the M-step
    (counts per component, each occasion's E[1/s] and E[T/s]) and of Louis' identity, and each person's admissible
    trapezoid step at these parameters and their grid for the next E-step."""

    log_likelihood: F64Array
    level_mean: F64Array
    level_second_moment: F64Array
    counts: F64Array
    occasion_precision: F64Array
    occasion_shift: F64Array
    missing_information: F64Array
    split_information: F64Array
    level_covariance: F64Array  # of log tau^2's score with the counts: their derivative in log tau^2
    admissible_step: F64Array
    grid: LevelGrid


def level_posterior(
    residuals: F64Array, first: I64Array, level_variance: float, log_masses: F64Array, variances: F64Array, relative_tolerance: float,
    start: LevelGrid | None, louis: bool, working_bytes: int,
) -> LevelPosterior:
    """The exact E-step for the persons whose residuals are ``residuals[first[i]:first[i + 1]]``.

    L_i and the absolute moment integrals I_m of |T| F and T^2 F each have relative error at most
    ``relative_tolerance``: half from the trapezoid rule (``_certified_step``), a quarter from each truncated tail
    (``_tail_holds``). The tables add half of double precision times it.

    ``start`` sets only the cost, since every strip half-width b is valid and each side's reach doubles until its tail
    bound holds, and a step above its certified one shrinks to it. Without one a person begins at the Gaussian
    posterior of occasions at the density's harmonic-mean variance s: its mean as the centre, its standard deviation
    as the reaches, and the best strip, b = sqrt(2 ln(2 / eps) / c), and step for J such occasions, whose modulus is
    e^(b^2 c / 2) L with c = 1 / tau^2 + J / s. That b, and the b of a person whose step it does not certify, then
    moves by factors of 2 while the certified step grows.

    People are taken in about sqrt(n) chunks of equally many occasions, each with its own sums, added in order: the
    result does not depend on the number of workers.
    """
    persons, grid_size, share = first.shape[0] - 1, variances.shape[0], 0.5 * relative_tolerance
    occasion_counts = np.diff(first)
    harmonic = float(np.exp(-_logsumexp(log_masses - np.log(variances), axis=0)))
    widest = np.sqrt(2.0 * np.log(2.0 / share) * level_variance)
    extent = 2.0 * (float(np.max(np.abs(residuals))) + widest)
    if not (level_variance > 0.0 and np.isfinite(extent + harmonic)):
        raise FloatingPointError("the level variance, a residual or the noise density is not finite")
    if start is None:
        curvature = 1.0 / level_variance + occasion_counts / harmonic
        deviation, half_width = 1.0 / np.sqrt(curvature), np.sqrt(2.0 * np.log(2.0 / share) / curvature)
        step = 2.0 * np.pi * half_width / np.log1p((2.0 / share) ** 2)
        begun = np.stack([step, np.add.reduceat(residuals, first[:-1]) / harmonic / curvature, deviation, deviation, half_width])
    else:
        begun = np.stack(start)
    # From the best strip of the most occasions, all at the smallest variance, to the prior's own.
    narrowest = widest / np.sqrt(1.0 + float(occasion_counts.max()) * level_variance / variances[0])
    strips = np.concatenate([[0.0], narrowest * np.exp2(np.arange(np.ceil(np.log2(widest / narrowest)) + 1.0))])
    chunks = np.unique(np.append(np.searchsorted(first, np.linspace(0.0, first[-1], int(np.ceil(np.sqrt(persons))) + 1)[:-1]), persons))
    # A person's float64 numbers per node: its log and weight, and its sums of the features.
    node_limit = working_bytes / (_FLOAT64_BYTES * numba.get_num_threads() * (2 + (grid_size + 2) * louis))
    while True:
        tables = _noise_tables(log_masses, variances, extent, strips, _HALF_PRECISION * relative_tolerance, louis, working_bytes)
        directions = tables.directions
        grid, summary, occasion_sums, outcome = begun.copy(), np.empty((4, persons)), np.zeros((2, residuals.shape[0])), np.empty(persons, dtype=np.int64)
        mass = np.zeros((chunks.shape[0] - 1, *tables.log_density.shape))
        scatter, split = np.zeros((chunks.shape[0] - 1, directions.shape[0], directions.shape[0])), np.zeros((chunks.shape[0] - 1, 3 + directions.shape[0]))
        launch(
            _posterior_kernel, residuals, first, chunks, float(level_variance), relative_tolerance, node_limit, start is None, tables, grid, summary,
            occasion_sums, outcome, mass, scatter, split,
        )
        if not np.any(outcome == _PAST_TABLES):
            break
        extent *= 2.0
    if np.any(outcome == _NOT_FINITE):
        raise FloatingPointError("a person's level integral is not finite")
    if np.any(outcome == _TOO_MANY_NODES):
        raise PastMemoryBudget(f"{np.count_nonzero(outcome == _TOO_MANY_NODES)} persons need more than {node_limit:.3g} level nodes each")
    mass, probabilities = mass.sum(axis=0), tables.probabilities
    counts = np.einsum("gd,gdk->k", mass, probabilities)
    missing = np.zeros((grid_size, grid_size))
    if louis:
        # Var(C_i | z_i) = E_T[sum_j (diag rho_j - rho_j rho_j')] + Var_T(sum_j rho_j(T)); the product rho rho' is
        # interpolated by its own derivatives.
        value, slope, bend = probabilities[:, 0], probabilities[:, 1], probabilities[:, 2]
        crossed = value.T @ (0.5 * mass[:, :1] * value + mass[:, 1:2] * slope + mass[:, 2:] * bend) + slope.T @ (mass[:, 2:] * slope)
        missing = np.diag(counts) - crossed - crossed.T + directions.T @ scatter.sum(axis=0) @ directions
    split = split.sum(axis=0)
    return LevelPosterior(
        log_likelihood=summary[0], level_mean=summary[1], level_second_moment=summary[2], counts=counts, occasion_precision=occasion_sums[0],
        occasion_shift=occasion_sums[1], missing_information=missing, split_information=split[np.array([[0, 2], [2, 1]])],
        level_covariance=directions.T @ split[3:],
        admissible_step=summary[3], grid=LevelGrid(*grid),
    )


# ------------------------------------------------------------------ the density's M-step and evidence


def _penalty_matrix(prior: ScaleMixturePrior, log_smoothing: F64Array) -> F64Array:
    penalty = np.zeros((prior.coefficient_size, prior.coefficient_size))
    for block, log_weight in zip(prior.smoothing_blocks, log_smoothing, strict=True):
        if np.isfinite(log_weight):
            penalty[np.ix_(block.coordinates, block.coordinates)] += np.exp(log_weight) * block.matrix
    return penalty


def _allowed(prior: ScaleMixturePrior, log_smoothing: F64Array) -> F64Array:
    """A basis of the coefficients the weights allow: the penalty's null space where a weight is infinite."""
    if np.all(log_smoothing < np.inf):
        return np.eye(prior.coefficient_size)
    return prior.null_basis


def maximize_count_density(prior: ScaleMixturePrior, log_smoothing: F64Array, counts: F64Array, start: F64Array) -> F64Array:
    """x maximizing sum_k c_k log pi_k(x) - 1/2 x' S x over the allowed coefficients.

    The log-softmax of non-negative counts is concave, so Newton with a halving line search reaches the
    maximum; it stops when the Newton step's predicted gain is at the objective's rounding level.
    """
    allowed = _allowed(prior, log_smoothing)
    mapping = prior.coefficient_map[: prior.grid_size] @ allowed
    penalty = allowed.T @ _penalty_matrix(prior, log_smoothing) @ allowed
    total = float(counts.sum())

    def objective(reduced: F64Array) -> float:
        return float(counts @ class_log_density(prior, allowed @ reduced)[0]) - 0.5 * float(reduced @ penalty @ reduced)

    reduced = allowed.T @ start
    value = objective(reduced)
    while True:
        masses = np.exp(class_log_density(prior, allowed @ reduced)[0])
        gradient = mapping.T @ (counts - total * masses) - penalty @ reduced
        curvature = mapping.T @ (total * (np.diag(masses) - np.outer(masses, masses))) @ mapping + penalty
        # At a unit diagonal, or the least squares drop the data's directions beside a large penalty's.
        scale = 1.0 / np.sqrt(np.maximum(np.diag(curvature), np.finfo(np.float64).tiny))
        step = scale * np.linalg.lstsq(scale[:, None] * curvature * scale, scale * gradient, rcond=None)[0]
        if 0.5 * float(gradient @ step) <= _EPSILON * (abs(value) + total):
            return allowed @ reduced
        length = 1.0
        while True:
            candidate = reduced + length * step
            candidate_value = objective(candidate)
            if candidate_value > value:
                reduced, value = candidate, candidate_value
                break
            length *= 0.5
            if length * float(np.linalg.norm(step)) <= _HALF_PRECISION * (1.0 + float(np.linalg.norm(reduced))):
                return allowed @ reduced


def _log_determinant(matrix: F64Array) -> float | None:
    """log det of a symmetric positive definite matrix by its Cholesky factor, or None when it is not positive
    definite (a determinant's sign cannot tell: an even number of negative eigenvalues gives a positive one)."""
    try:
        factor = scipy.linalg.cholesky(0.5 * (matrix + matrix.T), lower=True)
    except np.linalg.LinAlgError:
        return None
    return 2.0 * float(np.sum(np.log(np.diag(factor))))


def laplace_evidence(
    prior: ScaleMixturePrior, log_smoothing: F64Array, coefficients: F64Array, log_likelihood: float, observed_information: F64Array
) -> float:
    """V = l(x) - 1/2 x' S x + 1/2 log|S|_+ - 1/2 log|-H| + 1/2 log|N'(-H)N| (the engine's B + S form).

    -H = M' I M + S in x, with I the observed information in the density's log values (Louis) and N the
    profiled null space, the first coefficients of a prior with a diagonal S (``_separated``). At an infinite
    weight x lies in the null space, every direction of which is profiled, so V is the log-likelihood there.

    The two determinants' ratio is that of the penalized block's Schur complement, which alone has to be positive
    definite: V integrates over the penalized coefficients, at the best null-space ones for each. The null space's own
    curvature may vanish: under Gaussian noise the likelihood rises to the end as the log-normal density narrows to a
    point, and the curvature there is rounding of either sign, as is all that couples it to the rest. The observed
    information of a scale mixture can be indefinite, so elsewhere there may be no maximum, and V is -inf. V is not
    corrected toward the exact integral (the engine's Tierney-Kadane certification is not applied).
    """
    if not np.all(np.isfinite(log_smoothing)):
        return log_likelihood
    mapping, free = prior.coefficient_map[: prior.grid_size], prior.null_basis.shape[1]
    penalty = _penalty_matrix(prior, log_smoothing)
    negative_hessian = mapping.T @ observed_information @ mapping + penalty
    cross = negative_hessian[:free, free:]
    log_determinant = _log_determinant(negative_hessian[free:, free:] - cross.T @ scipy.linalg.pinvh(negative_hessian[:free, :free]) @ cross)
    if log_determinant is None:
        return -np.inf
    fitted = log_likelihood - 0.5 * float(coefficients @ penalty @ coefficients)
    return fitted + 0.5 * (float(np.sum(np.log(np.diag(penalty)[free:]))) - log_determinant)


# ------------------------------------------------------------------ the EM


@dataclass(frozen=True)
class _State:
    fixed_effects: F64Array
    level_variance: float
    prior: ScaleMixturePrior
    hyperparameters: MixtureHyperparameters


def _density_prior(nodes: F64Array, top: float, occasion_count: int) -> ScaleMixturePrior:
    """The noise density's lattice as the engine's one-class prior; every node is a kernel node (no mass below
    the resolution variance, the first node)."""
    return scale_mixture_prior(
        class_index=np.zeros(occasion_count, dtype=np.int64),
        log_variance_offset=np.zeros(occasion_count),
        annotation_design=np.zeros((occasion_count, 0)),
        annotation_groups=(),
        nodes=nodes,
        floor=float(nodes[0]),
        top=float(np.clip(top, nodes[0], nodes[-1])),
    )


def _separated(prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters) -> tuple[ScaleMixturePrior, MixtureHyperparameters]:
    """The same model with the roughness penalty's null space on the first coefficients and a diagonal penalty on the rest.

    In mixed coordinates the rounding of x' S x falls on the null space, where a narrow log-normal density has large
    coefficients.
    """
    (block,), null = prior.smoothing_blocks, prior.null_basis
    _left, singular, rows = np.linalg.svd(block.factor, full_matrices=False)
    basis, free = np.hstack([null, rows.T]), null.shape[1]
    diagonal = SmoothingBlock(block.name, np.arange(free, basis.shape[1]), np.diag(singular))
    separated = replace(prior, coefficient_map=prior.coefficient_map @ basis, null_basis=np.eye(basis.shape[1], free), smoothing_blocks=(diagonal,))
    return separated, MixtureHyperparameters(basis.T @ hyperparameters.coefficients, hyperparameters.log_smoothing)


def _moment_hyperparameters(prior: ScaleMixturePrior, squared_deviations: F64Array, spacing: float) -> MixtureHyperparameters:
    """A start density in the roughness penalty's null space (a normal log-density in t = log s) matching the
    moments of log e^2 over the within-person squared deviations e^2 (each scaled by J / (J - 1) to be unbiased
    for s under Gaussian noise).

    With e^2 = s chi^2_1 and t ~ N(mu, sigma^2), E log e^2 = mu + psi(1/2) + log 2 and
    Var log e^2 = sigma^2 + psi'(1/2). A deviation below the resolution variance is not resolvable, so it counts
    at that floor (the lattice's first node), and sigma is at least the lattice spacing, the narrowest density the
    lattice resolves. The start sets only the EM's cost.
    """
    log_squares = np.log(np.maximum(squared_deviations, float(np.exp(prior.log_variance_grid[0]))))
    mean = float(np.mean(log_squares)) - float(digamma(0.5) + np.log(2.0))
    variance = max(float(np.var(log_squares)) - float(polygamma(1, 0.5)), spacing * spacing)
    log_density = -0.5 * np.square(prior.log_variance_grid - mean) / variance
    mapping = prior.coefficient_map[: prior.grid_size]
    coefficients = np.linalg.lstsq(mapping, log_density - log_density.mean(), rcond=None)[0]
    # The weight starts at unit: this model's own bracketed search below covers its whole resolvable range, so the
    # start sets only the EM's cost (the engine's start at the lambda = infinity edge is not a bracket point).
    return MixtureHyperparameters(coefficients=coefficients, log_smoothing=np.zeros(len(prior.smoothing_blocks)))


class _Model:
    """The EM at one Box-Cox exponent."""

    def __init__(self, occasions: Occasions, exponent: float, working_bytes: int) -> None:
        self.occasions = occasions
        self.exponent = exponent
        self.working_bytes = working_bytes
        self.transformed, log_jacobian = box_cox(occasions.values, exponent)
        self.resolution_variance = float(np.mean(np.square(np.exp(log_jacobian) * occasions.slopes * occasions.resolution))) / (2.0 * np.pi)
        self.first = np.searchsorted(occasions.person_index, np.arange(occasions.person_count + 1))
        self.relative_tolerance = person_tolerance(occasions.person_count)
        # Everyone's last trapezoid rule, the start of the next E-step (None: none yet).
        self.grid: LevelGrid | None = None
        # The level step solves in the design's orthonormal basis: age beside its square makes the design's own normal
        # equations lose about twice the digits its columns do, differently on every processor.
        self.basis, self.triangle = np.linalg.qr(occasions.design)
        # The coefficients that give a constant 1 when the design's columns span it (for PX-EM), else None.
        ones = np.ones(occasions.values.shape[0])
        constant = np.linalg.lstsq(occasions.design, ones, rcond=None)[0]
        spanned = np.max(np.abs(occasions.design @ constant - ones)) <= _HALF_PRECISION
        self.constant = constant if spanned else None

    def start(self) -> _State:
        """Least-squares fixed effects, a robust level variance, and a moment-matched start density on the lattice
        from the resolution variance to the largest squared within-person deviation (past it by its width), with
        at least the engine's minimum of ROUGHNESS_ORDER + 2 nodes (``scale_mixture_prior``)."""
        occasions = self.occasions
        fixed_effects = np.linalg.lstsq(occasions.design, self.transformed, rcond=None)[0]
        residuals = self.transformed - occasions.design @ fixed_effects
        counts = np.bincount(occasions.person_index).astype(np.float64)
        person_mean = np.bincount(occasions.person_index, weights=residuals) / counts
        deviations = residuals - person_mean[occasions.person_index]
        repeated = counts[occasions.person_index] > 1
        if not np.any(repeated):
            # Only tau^2 + E[s] is identified: the target is then the transformed reading (``marginal_transform``).
            raise SplitNotIdentified("no person has a repeated occasion, so the level and the noise are not separable")
        largest = float(np.max(np.square(deviations[repeated])))
        # The person means' variance by their median absolute deviation, which gross errors barely move: it
        # overstates tau^2 by the noise of a mean, which the EM removes.
        level_variance = float(np.median(np.square(person_mean - np.median(person_mean)))) / float(chi2.median(1))
        if not level_variance > 0.0:
            raise SplitNotIdentified("no between-person variance: most persons' mean readings are equal")
        floor = float(np.log(self.resolution_variance))
        top = float(np.log(max(largest, self.resolution_variance)))
        spacing = spacing_bound(float(occasions.values.shape[0]), EVIDENCE_TOLERANCE)
        extent = max(top + (top - floor), floor + (ROUGHNESS_ORDER + 1) * spacing)
        nodes = np.arange(floor + 0.5 * spacing, extent + spacing, spacing)  # midpoints: halved, they stay above the floor
        _check_lattice(nodes.shape[0], nodes.shape[0], self.working_bytes)
        prior = _density_prior(nodes, top, occasions.values.shape[0])
        # J / (J - 1) over the repeated occasions only: a singleton's J - 1 is 0, and it has no deviation to scale.
        repeated_counts = counts[occasions.person_index[repeated]]
        scaled = np.square(deviations[repeated]) * repeated_counts / (repeated_counts - 1.0)
        return _State(fixed_effects, level_variance, *_separated(prior, _moment_hyperparameters(prior, scaled, spacing)))

    def residuals(self, state: _State) -> F64Array:
        return self.transformed - self.occasions.design @ state.fixed_effects

    def expectation(self, state: _State, louis: bool, start: LevelGrid | None) -> LevelPosterior:
        return level_posterior(
            self.residuals(state), self.first, state.level_variance, class_log_density(state.prior, state.hyperparameters.coefficients)[0],
            np.exp(state.prior.log_variance_grid), self.relative_tolerance, start, louis, self.working_bytes,
        )

    def trial(self, state: _State, start: LevelGrid) -> LevelPosterior | None:
        """The E-step, with Louis' information, at a speculative point (an extrapolation or a Newton step), or None
        where its level integrals are not finite, a number in it overflows (SQUAREM can extrapolate log tau^2 by
        hundreds) or a person's certified rule needs more nodes than memory allows: the point is then rejected, never
        approximated."""
        try:
            with np.errstate(over="raise"):
                return self.expectation(state, True, start)
        except (PastMemoryBudget, FloatingPointError):
            return None

    def log_likelihood(self, expectation: LevelPosterior) -> float:
        return float(expectation.log_likelihood.sum())

    def level_step(self, state: _State, expectation: LevelPosterior) -> _State:
        """The PX-EM step (Liu, Rubin and Wu 1998) of gamma and tau^2 at a fixed density.

        EM runs in the model expanded by a prior mean a, T_i ~ N(a, tau^2): gamma by weighted least squares
        (weights E[1/s], shifts E[T/s]), a = mean E[T_i] and tau^2 = mean E[T_i^2] - a^2. Reduced back (a moves
        into the design's constant, when its columns span one), it is an EM step of the original model that
        moves the levels' common offset at once; plain EM moves it only as fast as tau^2 shrinks.
        """
        weighted = self.basis * expectation.occasion_precision[:, None]
        rotated = np.linalg.solve(self.basis.T @ weighted, weighted.T @ self.transformed - self.basis.T @ expectation.occasion_shift)
        fixed_effects = scipy.linalg.solve_triangular(self.triangle, rotated)
        offset = float(np.mean(expectation.level_mean)) if self.constant is not None else 0.0
        if self.constant is not None:
            fixed_effects = fixed_effects + offset * self.constant
        level_variance = float(np.mean(expectation.level_second_moment)) - offset * offset
        return _State(fixed_effects, level_variance, state.prior, state.hyperparameters)

    def newton_step(self, state: _State, expectation: LevelPosterior, log_smoothing: F64Array) -> tuple[_State, float]:
        """gamma by its EM step (``level_step``), and log tau^2 with the density's coefficients by Newton on the exact
        penalized marginal log-likelihood; and that step's decrement (the quadratic model's gain, g' d / 2).

        The gradient is sum_i (E[T_i^2] / tau^2 - 1) / 2 in log tau^2 and M'(C - N pi) - S x in x (Fisher's identity, C the
        expected counts), and the negative curvature is Louis' observed information, plus S in x. Both are taken in units
        of the complete data's curvature. A direction in which the likelihood is convex is climbed by its curvature's size,
        and one whose curvature is rounding is left alone.

        tau^2 cannot be left to EM: near 0 it shrinks slowly, and the density meanwhile runs onto a single node of the
        lattice, where its neighbours' masses and gradients vanish, though they are needed again as tau^2 falls.
        """
        prior = state.prior
        allowed = _allowed(prior, log_smoothing)
        mapping = prior.coefficient_map[: prior.grid_size] @ allowed
        penalty = allowed.T @ _penalty_matrix(prior, log_smoothing) @ allowed
        masses = np.exp(class_log_density(prior, state.hyperparameters.coefficients)[0])
        density_gradient = mapping.T @ (expectation.counts - float(expectation.counts.sum()) * masses) - penalty @ allowed.T @ state.hyperparameters.coefficients
        levels = 0.5 * float(np.sum(expectation.level_second_moment)) / state.level_variance
        gradient = np.append(levels - 0.5 * self.occasions.person_count, density_gradient)
        curvature = np.zeros((gradient.size, gradient.size))
        curvature[0, 0] = expectation.split_information[0, 0]
        curvature[1:, 0] = curvature[0, 1:] = -mapping.T @ expectation.level_covariance
        curvature[1:, 1:] = mapping.T @ self.observed_information(state, expectation) @ mapping + penalty
        complete = np.append(levels, np.diag(curvature)[1:] + np.diag(mapping.T @ expectation.missing_information @ mapping))
        scale = 1.0 / np.sqrt(np.maximum(complete, np.finfo(np.float64).tiny))
        values, vectors = np.linalg.eigh(scale[:, None] * curvature * scale)
        sizes = np.where(np.abs(values) > values.size * _EPSILON, np.abs(values), np.inf)
        direction = scale * (vectors @ (vectors.T @ (scale * gradient) / sizes))
        with np.errstate(over="ignore"):  # an infinite level variance is refused (``trial``)
            level_variance = float(state.level_variance * np.exp(direction[0]))
        moved = _State(self.level_step(state, expectation).fixed_effects, level_variance, prior, state.hyperparameters)
        return self._with_density(moved, state.hyperparameters.coefficients + allowed @ direction[1:], log_smoothing), 0.5 * float(gradient @ direction)

    def em_map(self, state: _State, expectation: LevelPosterior, log_smoothing: F64Array) -> _State:
        """EM's own update from one E-step: gamma and tau^2 (``level_step``) and the density maximizing the expected
        counts' penalized multinomial log-likelihood (``maximize_count_density``). It never lowers the penalized
        log-likelihood."""
        levels = self.level_step(state, expectation)
        coefficients = maximize_count_density(state.prior, log_smoothing, expectation.counts, state.hyperparameters.coefficients)
        return self._with_density(levels, coefficients, log_smoothing)

    def squarem_step(self, state: _State, expectation: LevelPosterior, log_smoothing: F64Array) -> tuple[_State, LevelPosterior]:
        """Two EM updates extrapolated by SQUAREM (Varadhan and Roland 2008, scheme S3): with r = F(x) - x and
        v = F(F(x)) - 2 F(x) + x, x' = x - 2 a r + a^2 v at a = -|r| / |v| (at most -1, where x' = F(F(x))),
        kept when its penalized log-likelihood is at least that of F(F(x)) (and its E-step exists, ``trial``). The
        parameters are gamma, log tau^2 and the density's allowed coefficients."""
        allowed = _allowed(state.prior, log_smoothing)

        def vector(point: _State) -> F64Array:
            return np.concatenate([point.fixed_effects, [np.log(point.level_variance)], allowed.T @ point.hyperparameters.coefficients])

        def point(values: F64Array) -> _State:
            size = state.fixed_effects.shape[0]
            with np.errstate(over="ignore"):  # an infinite level variance is refused (``trial``)
                level_variance = float(np.exp(values[size]))
            return self._with_density(_State(values[:size], level_variance, state.prior, state.hyperparameters), allowed @ values[size + 1 :], log_smoothing)

        first = self.em_map(state, expectation, log_smoothing)
        first_expectation = self.expectation(first, False, expectation.grid)
        second = self.em_map(first, first_expectation, log_smoothing)
        second_expectation = self.expectation(second, True, first_expectation.grid)
        origin, once, twice = vector(state), vector(first), vector(second)
        change, curvature = once - origin, twice - 2.0 * once + origin
        curvature_norm = float(np.linalg.norm(curvature))
        if curvature_norm == 0.0:
            return second, second_expectation
        steplength = min(-float(np.linalg.norm(change)) / curvature_norm, -1.0)
        if steplength == -1.0:
            return second, second_expectation
        extrapolated = point(origin - 2.0 * steplength * change + steplength * steplength * curvature)
        extrapolated_expectation = self.trial(extrapolated, second_expectation.grid)
        if extrapolated_expectation is not None and self.penalized(extrapolated, extrapolated_expectation) >= self.penalized(second, second_expectation):
            return extrapolated, extrapolated_expectation
        return second, second_expectation

    @staticmethod
    def _with_density(state: _State, coefficients: F64Array, log_smoothing: F64Array) -> _State:
        return _State(state.fixed_effects, state.level_variance, state.prior, MixtureHyperparameters(coefficients, log_smoothing.copy()))

    def penalized(self, state: _State, expectation: LevelPosterior) -> float:
        coefficients = state.hyperparameters.coefficients
        return self.log_likelihood(expectation) - 0.5 * float(coefficients @ _penalty_matrix(state.prior, state.hyperparameters.log_smoothing) @ coefficients)

    def converge(self, state: _State, log_smoothing: F64Array) -> tuple[_State, LevelPosterior, bool]:
        """ECME (Liu and Rubin 1994) to the penalized maximum at one penalty weight; returns the state and its
        E-step with Louis' information.

        Each iteration is one ``newton_step`` from one E-step. Where the point has no evidence
        (``laplace_evidence``), or that step does not rise, it takes SQUAREM-accelerated EM updates instead
        (``squarem_step``), which rise. Near
        the maximum the ascent is linear at a rate r, so after an increment d the remaining gain is
        d r / (1 - r). It stops when that bound, with r the ratio of the last two increments, the increment itself
        and (where there is one) the Newton decrement are below FIT_TOLERANCE, or when an increment is not
        positive. Only there is the lattice refined (``_refined``), and the ascent goes on where it was too coarse: on the
        way, a density that has not reached the readings asks for a far finer one. It also says whether the end is certified:
        at a finite weight only a Newton decrement below FIT_TOLERANCE certifies it; at the infinite one, where the evidence
        is the log-likelihood, convergence does.
        """
        allowed = _allowed(state.prior, log_smoothing)
        state = self._with_density(state, allowed @ (allowed.T @ state.hyperparameters.coefficients), log_smoothing)
        expectation = self.expectation(state, True, self.grid)
        previous = np.inf
        while True:
            base = self.penalized(state, expectation)
            candidate_expectation, decrement = None, np.inf
            if evaluable := self.evidence(state, expectation) > -np.inf:
                candidate, decrement = self.newton_step(state, expectation, log_smoothing)
                candidate_expectation = self.trial(candidate, expectation.grid)
            if candidate_expectation is None or self.penalized(candidate, candidate_expectation) <= base:
                candidate, candidate_expectation = self.squarem_step(state, expectation, log_smoothing)
            increment = self.penalized(candidate, candidate_expectation) - base
            state, expectation = candidate, candidate_expectation
            self.grid = expectation.grid
            rate = increment / previous
            remaining = increment * rate / (1.0 - rate) if previous < np.inf and 0.0 <= rate < 1.0 else np.inf
            previous = increment
            # Every step rises in exact arithmetic, so at an increment of 0 or less the quadrature no longer resolves the
            # gain. Else the Newton decrement bounds what is left, where there is an evidence to certify.
            if increment <= 0.0 or (max(increment, remaining) < FIT_TOLERANCE and (decrement < FIT_TOLERANCE or not evaluable)):
                refined = self._refined(state, expectation)
                if refined.prior.grid_size == state.prior.grid_size:
                    return state, expectation, log_smoothing[0] == np.inf or decrement < FIT_TOLERANCE
                state, expectation, previous = refined, self.expectation(refined, True, expectation.grid), np.inf

    def _refined(self, state: _State, expectation: LevelPosterior) -> _State:
        """Halve the lattice's spacing until its trapezoid in t meets the engine's spacing bound for these
        occasions, h <= pi^2 / ln(1 + 2 sum_j M_j / Z_j / tol) (``spacing_bound``), taken in logs: an occasion far
        outside the density's mass has a majorant ratio past double precision's range.

        At t + i pi/2 a node's kernel N(e; 0, i e^t) has modulus (2 pi e^t)^(-1/2), so each occasion's majorant
        ratio is sum_k pi_k (2 pi s_k)^(-1/2) / f(e) = f(0) / f(e), taken at its posterior mean level. A lattice whose
        matrices exceed the memory budget raises ``PastMemoryBudget``.
        """
        residuals = self.residuals(state) - expectation.level_mean[self.occasions.person_index]
        log_densities = np.empty_like(residuals)
        while True:
            log_masses = class_log_density(state.prior, state.hyperparameters.coefficients)[0]
            rates = 0.5 * np.exp(-state.prior.log_variance_grid)
            spacing, _squares, table, _shares = _component_tables(
                log_masses + 0.5 * np.log(rates / np.pi), rates, float(np.max(np.abs(residuals))), _HALF_PRECISION * self.relative_tolerance, self.working_bytes
            )
            launch(_interpolate, residuals, float(np.sqrt(0.5 / rates[0])), 1.0 / spacing, table, log_densities)
            log_ratio_sum = float(_logsumexp(table[0, 0] - log_densities, axis=0))
            bound = np.pi**2 / np.logaddexp(0.0, np.log(2.0) + log_ratio_sum - np.log(EVIDENCE_TOLERANCE))
            nodes = state.prior.log_variance_grid
            if nodes[1] - nodes[0] <= bound:
                return state
            _check_lattice(2 * nodes.shape[0], 2 * nodes.shape[0], self.working_bytes)
            state = _State(state.fixed_effects, state.level_variance, *_separated(*halved_lattice(state.prior, state.hyperparameters)))

    @staticmethod
    def observed_information(state: _State, expectation: LevelPosterior) -> F64Array:
        """Louis' observed information in the density's log values: the complete data's less the missing."""
        masses = np.exp(class_log_density(state.prior, state.hyperparameters.coefficients)[0])
        return float(expectation.counts.sum()) * (np.diag(masses) - np.outer(masses, masses)) - expectation.missing_information

    def evidence(self, state: _State, expectation: LevelPosterior) -> float:
        return laplace_evidence(
            state.prior, state.hyperparameters.log_smoothing, state.hyperparameters.coefficients, self.log_likelihood(expectation),
            self.observed_information(state, expectation),
        )

    def smoothing_range(self, state: _State, expectation: LevelPosterior) -> tuple[float, float]:
        """The log weights double precision resolves: below lambda s = K eps ||D|| the weakest penalized direction is
        lost in the K x K matrix D's rounding, and above lambda s = ||D|| / sqrt(eps) every penalized coefficient is
        frozen to half of double precision, so that the infinite weight can stand in for that end. At the lower end
        itself, a direction the data do not identify can put the evidence off by about log(2) / 2, which is within
        EVIDENCE_TOLERANCE."""
        mapping = state.prior.coefficient_map[: state.prior.grid_size]
        data = mapping.T @ self.observed_information(state, expectation) @ mapping
        block = state.prior.smoothing_blocks[0]
        data_norm = max(float(np.max(np.abs(np.linalg.eigvalsh(0.5 * (data + data.T))))), np.finfo(np.float64).tiny)
        smallest = float(np.min(np.square(np.diag(block.factor))))
        return float(np.log(data.shape[0] * _EPSILON * data_norm / smallest)), float(np.log(data_norm / (_HALF_PRECISION * smallest)))

    def fit(self, start: _State) -> tuple[_State, LevelPosterior, float]:
        """The penalty weight maximizing the evidence (``bracketed_maximum`` over its resolvable range, each EM
        warm-started from the nearest weight fitted), moved to infinity exactly when the ascent reaches the upper end
        of that range, where the penalized directions are gone and the evidence is at its limit. At weight 0 it has
        none, so the lower end's fit stands with its own evidence, which the exponents' search compares."""
        if len(start.prior.smoothing_blocks) != 1:
            raise ValueError("the occasion noise density has one class and one roughness penalty")
        fits: dict[float, tuple[_State, LevelPosterior, float]] = {}
        unevaluated: set[float] = set()

        def at(log_weight: float) -> float:
            if log_weight in unevaluated:
                return -np.inf
            if log_weight not in fits:
                nearest = min(fits, key=lambda known: abs(known - log_weight)) if fits else None
                origin = start if nearest is None else fits[nearest][0]
                try:
                    state, expectation, certified = self.converge(origin, np.array([log_weight]))
                except (MemoryError, FloatingPointError):
                    # Not evaluable within the memory budget, or with finite integrals: never approximated, it
                    # counts as an uncertified maximum.
                    unevaluated.add(log_weight)
                    return -np.inf
                # An uncertified maximum counts as the lowest evidence (the engine's rule).
                fits[log_weight] = (state, expectation, self.evidence(state, expectation) if certified else -np.inf)
            return fits[log_weight][2]

        initial = float(start.hyperparameters.log_smoothing[0])
        at(initial)
        if initial not in fits:
            raise FloatingPointError("the start weight's fit is not evaluable within the memory budget")
        lower, upper = self.smoothing_range(*fits[initial][:2])
        bracketed_maximum(at, initial, lower, upper)
        # The best weight the search evaluated (an uncertified fit anywhere breaks unimodality).
        best = max((weight for weight in fits if np.isfinite(weight)), key=lambda weight: fits[weight][2])
        if fits[best][2] == -np.inf:
            raise FloatingPointError("no penalty weight in the resolvable range reaches a certified maximum")
        # The engine also compares V(infinity) with an interior maximum; that needs the global null-space fit (a grid
        # over the log-normal's location and width, then a polish), which this model does not have.
        return fits[np.inf if best == upper and at(np.inf) > -np.inf else best]


def bracketed_maximum(function: Callable[[float], float], start: float, lower: float, upper: float, first_step: float = 1.0) -> float:
    """A maximizer of ``function`` over [lower, upper], for a function unimodal there.

    From ``start`` (clipped into the range) the ascent steps outward, ``first_step`` first and growing by the golden
    ratio (the steps set only the search's cost), until the function falls, which brackets the maximum, or the
    range ends while it still rises, which returns that end. The bracket then narrows until its ends' and its best
    point's certified values span less than EVIDENCE_TOLERANCE or it is half of double precision wide. Each step
    takes the vertex of the parabola through the three points, or, with the best point there already, the point
    beside it where the parabola has fallen half the tolerance, which closes that side; where no parabola bends
    down inside the bracket it is a golden-section step into the wider side. Values of -inf (uncertified maxima)
    count as the lowest.
    """
    known: dict[float, float] = {}

    def value(point: float) -> float:
        if point not in known:
            known[point] = function(point)
        return known[point]

    growth = 1.0 / _GOLDEN - 1.0
    best = float(np.clip(start, lower, upper))
    value(best)  # first: a fit elsewhere starts from the nearest one known
    low, high = max(best - first_step, lower), min(best + first_step, upper)
    if value(high) > value(best) or value(low) > value(best):
        previous, best = best, high if value(high) > value(best) else low
        while True:
            beyond = float(np.clip(best + growth * (best - previous), lower, upper))
            if beyond == best:
                return best
            if value(beyond) <= value(best):
                break
            previous, best = best, beyond
        low, high = min(previous, beyond), max(previous, beyond)
    while high - low > _HALF_PRECISION * (1.0 + abs(high) + abs(low)):
        certified = [value(point) for point in (low, best, high) if np.isfinite(value(point))]
        if len(certified) > 1 and max(certified) - min(certified) < EVIDENCE_TOLERANCE:
            break
        point = best + _GOLDEN * (high - best) if high - best > best - low else best - _GOLDEN * (best - low)
        if low < best < high and min(value(low), value(high)) > -np.inf:
            rise, fall = (value(best) - value(low)) / (best - low), (value(best) - value(high)) / (high - best)
            curvature = 2.0 * (rise + fall) / (high - low)
            if curvature > 0.0:
                vertex, width = 0.5 * (low + best) + rise / curvature, float(np.sqrt(EVIDENCE_TOLERANCE / curvature))
                beside = best + width if high - best >= best - low else best - width
                step = vertex if abs(vertex - best) > width else beside
                point = step if low < step < high else point
        if value(point) > value(best):
            low, best, high = (best, point, high) if point > best else (low, point, best)
        elif point > best:
            high = point
        else:
            low = point
    return best


def _result(model: _Model, state: _State, expectation: LevelPosterior, evidence: float) -> OccasionModelFit:
    level_posterior_variance = expectation.level_second_moment - np.square(expectation.level_mean)
    person = model.occasions.person_index
    return OccasionModelFit(
        exponent=model.exponent,
        fixed_effects=state.fixed_effects,
        level_variance=state.level_variance,
        prior=state.prior,
        hyperparameters=state.hyperparameters,
        level_mean=expectation.level_mean,
        level_posterior_variance=level_posterior_variance,
        noise_second_moment=float(np.mean(np.square(model.residuals(state) - expectation.level_mean[person]) + level_posterior_variance[person])),
        log_likelihood=model.log_likelihood(expectation),
        log_evidence=evidence,
        split_information=expectation.split_information,
    )


def _carried(start: _State, model: _Model) -> _State:
    """Another exponent's fit as this one's start. Both transforms touch the reading at the readings' geometric mean, so
    the fixed effects, the level variance and the noise density carry over; only the lattice is this exponent's."""
    fresh = model.start().prior
    moved = relattice(start.prior, start.hyperparameters, fresh.log_variance_grid, fresh.kernel_floor, fresh.kernel_top)
    return _State(start.fixed_effects, start.level_variance, *_separated(*moved))


def fit_occasion_model(occasions: Occasions, working_bytes: int) -> OccasionModelFit:
    """The fit at the Box-Cox exponent maximizing the profile evidence (``_profiled``).

    About sqrt(n) of the n people, evenly spaced, are fitted first. They cost next to nothing, and the search among all
    the people starts from their exponent and fit; its first step is the last of theirs. Where that finds nothing the
    search starts from the identity, so the start sets only the cost."""
    stride = int(np.sqrt(occasions.person_count))
    kept = occasions.person_index % stride == 0
    columns = (occasions.values, occasions.design, occasions.recorded, occasions.slopes)
    try:
        few = Occasions(occasions.person_index[kept] // stride, *(column[kept] for column in columns))
        model, fit, step = _profiled(few, working_bytes, None, 1.0, 1.0)
        model, fit, _step = _profiled(occasions, working_bytes, fit[0], model.exponent, step)
    except ValueError:
        # Those people lack what a fit needs, such as a repeated occasion, two recorded values or a design of full rank,
        # or all the people have no certified maximum near their exponent.
        model, fit, _step = _profiled(occasions, working_bytes, None, 1.0, 1.0)
    return _result(model, *fit)


def _profiled(
    occasions: Occasions, working_bytes: int, begun: _State | None, exponent: float, step: float
) -> tuple[_Model, tuple[_State, LevelPosterior, float], float]:
    """The model and the fit at the best exponent (``bracketed_maximum`` from ``exponent`` by ``step``), each exponent's
    EM starting from the nearest one already fitted, the first from ``begun``; and the distance from the best exponent
    to the nearest other one tried."""
    fits: dict[float, tuple[_Model, tuple[_State, LevelPosterior, float] | None]] = {}

    def evidence(exponent: float) -> float:
        if exponent not in fits:
            model = _Model(occasions, exponent, working_bytes)
            fitted = [known for known in fits if fits[known][1] is not None]
            origin = fits[min(fitted, key=lambda known: abs(known - exponent))][1][0] if fitted else begun
            try:
                start = model.start() if origin is None else _carried(origin, model)
                fits[exponent] = (model, model.fit(start))
            except (FloatingPointError, MemoryError, SplitNotIdentified):
                # No certified maximum at this exponent, none evaluable within the memory budget, or no split the
                # occasions identify: it counts as the lowest evidence.
                fits[exponent] = (model, None)
        fit = fits[exponent][1]
        return -np.inf if fit is None else fit[2]

    bracketed_maximum(evidence, exponent, -np.inf, np.inf, step)
    best = max(fits, key=evidence)
    model, fit = fits[best]
    if fit is None or fit[2] == -np.inf:
        raise SplitNotIdentified("no Box-Cox exponent reaches a certified maximum of the per-occasion model")
    return model, fit, min(abs(known - best) for known in fits if known != best)


class SplitNotIdentified(ValueError):
    """The occasions do not certify the level/noise split (no repeated occasion, no between-person variance, or no
    Box-Cox exponent with a certified maximum): the target is then the transformed reading (``marginal_transform``)."""


def marginal_transform(values: F64Array, design: F64Array) -> tuple[float, F64Array]:
    """The Box-Cox exponent learned from the readings' marginal, and the transformed readings: the target of a
    trait whose level and noise are not separable (no within-person replicates, or a split the data do not
    certify), with reliability 1. The noise then stays in the genetic model's residual, where
    it belongs when it cannot be separated.

    The exponent maximizes the Gaussian marginal profile log-likelihood of the readings given the design,
    -(n / 2) log(RSS / n) (Box and Cox 1964), by ``bracketed_maximum`` from the identity.
    """
    def profile(exponent: float) -> float:
        transformed, _log_jacobian = box_cox(values, exponent)
        coefficients = np.linalg.lstsq(design, transformed, rcond=None)[0]
        residual_sum = float(np.sum(np.square(transformed - design @ coefficients)))
        return -0.5 * values.shape[0] * np.log(residual_sum / values.shape[0])

    exponent = bracketed_maximum(profile, 1.0, -np.inf, np.inf)
    return exponent, box_cox(values, exponent)[0]
