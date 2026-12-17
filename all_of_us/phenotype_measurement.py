"""The measurement model of a quantitative trait's occasions.

Occasion j of person i is a positive reading y_ij in the trait's canonical unit, and

    z_ij = h(y_ij) = d_ij' gamma + T_i + e_ij,   T_i ~ N(0, tau^2),   e_ij ~ sum_k pi_k N(0, s_k).

- h is the Box-Cox transform m + m ((y / m)^lambda - 1) / lambda (m + m log(y / m) at lambda = 0), m the readings'
  geometric mean. It touches the reading at m, h(m) = m and h'(m) = 1, so at every lambda the level and the noise are
  in the trait's unit, and its log Jacobian (lambda - 1) log(y / m) sums to 0 over the readings. lambda maximizes the
  profile evidence.
- T_i is the person's long-run level. The target is E[T_i | occasions], with reliability
  1 - Var(T_i | occasions) / tau^2 (the Tweedie identities).
- tau^2 = exp(u + sum_k pi_k log s_k): u is the log of the level's variance over the noise's geometric mean variance. Only people with
  several readings tell the level from the noise, and where few or none have them, u stays open. Its prior is the standard logistic, under
  which every share e^u / (1 + e^u) of the two is as likely as another, and the targets are averaged over its posterior (``_averaged``), for
  every trait alike: with many repeated readings that is the fit at its maximum, with none the prior speaks.
- pi is the lattice form of the noise's continuous mixing density g over t = log s: log g is
  a smooth function of t whose third-difference roughness is penalized with a learned weight, on the
  engine's own one-class prior (``scale_mixture``). A gross error (a typo, a unit confusion) is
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
The lattice reaches the largest squared error of a reading at the start (``_Model.start``), past it by its own width,
and its spacing is halved until its quadrature in t meets the evidence tolerance. The extent past the largest
error is generous, not derived.

Inference is exact in T_i, which is one-dimensional: EM over the complete data
(T_i, each occasion's lattice component), with the density's step on the exact likelihood.
- E-step: p(T_i | z_i) by a trapezoid rule whose nodes lie close together near a reading, as the narrowest noise component that matters
  there needs, and ever wider apart away from it (``level_posterior``). So a person costs a number of nodes that grows with their
  occasions and the log of how much narrower that component is than the level's own spread, not with that ratio itself: readings written
  to .001 beside people who differ by 30 need hundreds of nodes, not tens of thousands. Each person's step is certified by a contour
  bound and the ends by a tail bound. The sums over the lattice's components depend on one residual only, so they are tabulated
  (``_NoiseTables``) and a node costs the person's occasions, however fine the lattice.
- The step up (``_Model.ascent``): gamma by PX-EM (the levels' prior mean expanded and absorbed into the intercept, Liu, Rubin and Wu
  1998), and u and the density's coefficients together by Newton on the exact penalized marginal likelihood, whose curvature is the
  observed information by Louis' identity, damped until it rises. A trial point whose E-step does not exist is rejected, never
  approximated.
- The penalty weight maximizes the Laplace evidence of the exact marginal likelihood (the engine's B + S
  form: the penalty's log pseudo-determinant, the null space profiled), whose curvature is the sum of the persons' own scores' products
  (``laplace_evidence``). At the upper end of its resolvable range it moves to infinity exactly, which the
  evidence tends to; towards 0 the evidence falls without end. A climb ends where Newton's step has less than FIT_TOLERANCE left and the
  evidence has settled to it (``_Model.converge``), so a weight without a value is only one that can't be evaluated at all.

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
import scipy.special
from scipy.special import digamma, polygamma
from scipy.stats import chi2
from threadpoolctl import threadpool_limits

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.compiled import compiled
from sv_pgs.host_kernels import launch
from sv_pgs.scale_mixture import (
    ROUGHNESS_ORDER,
    MixtureHyperparameters,
    ScaleMixturePrior,
    SmoothingBlock,
    _log_sum_exp,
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
# What the noise density's tables and one person's level nodes may take, in bytes. They bound which densities are tried, so they are part
# of the model: neither the memory that is free nor the number of threads decides them. A density that fits its readings needs a few hundred
# nodes a person (``level_posterior``), a thousandth of that; one that asks for more is a trial step gone far astray.
LATTICE_BYTES = 1 << 30
NODE_BYTES = 1 << 26
# A trial step at which somebody needs more than this many times their present nodes is refused, and a shorter one tried.
TRIAL_NODES = 8.0
# The share's average ends on a side where the next weight is below this part of all. Left out, a tail of weight w moves an average
# by at most sqrt(w) of its posterior standard deviation (Cauchy and Schwarz), here FIT_TOLERANCE of one.
SHARE_TOLERANCE = FIT_TOLERANCE**2
_EPSILON = float(np.finfo(np.float64).eps)
_HALF_PRECISION = _EPSILON**0.5
_LOG_TWO_PI = float(np.log(2.0 * np.pi))
_GOLDEN = 0.5 * (3.0 - np.sqrt(5.0))
_FLOAT64_BYTES = 8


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
    # Each person's share of the variance of their level that their readings settle, 1 - Var(T_i | u, z_i) / tau^2, averaged like the rest.
    reliability: F64Array
    # The level's share of a reading's variance, tau^2 / (tau^2 + noise): its posterior mean and standard deviation.
    repeatability: float
    repeatability_deviation: float


# ------------------------------------------------------------------ the noise density's tables


def person_tolerance(person_count: int) -> float:
    """Each person's relative error in L_i: 1 - e^(-tol / n), so the n log-likelihoods together move by at most
    EVIDENCE_TOLERANCE."""
    return float(-np.expm1(-EVIDENCE_TOLERANCE / person_count))


class PastMemoryBudget(MemoryError):
    """A noise-density lattice whose matrices or tables, or a person's level nodes, that LATTICE_BYTES or NODE_BYTES does not hold."""


# The rows x K float64 matrices live at once, at most, in the tables (a component's share, its relative slope, its value
# and two derivatives before and after they are stacked, the midpoints' shares, interpolated and exact, and a sum's two
# temporaries), points x K. The engine's prior and a refit of its coefficients hold eight, K x K.
_LATTICE_MATRICES = 12


def _check_lattice(rows: int, node_count: int) -> None:
    if rows * node_count * _LATTICE_MATRICES * _FLOAT64_BYTES > LATTICE_BYTES:
        raise PastMemoryBudget(f"a noise-density lattice of {node_count} nodes at {rows} rows takes more than {LATTICE_BYTES} bytes")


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
    features: F64Array  # D rho: points x 3 x R
    strips: F64Array  # 0, then strip half-widths b, each twice the last
    squares: F64Array  # e^2 at the points
    envelopes: F64Array  # log sum_k pi_k e^(b^2 / (2 s_k)) N(e; 0, s_k), falling and convex in e^2: strips x points


def _component_tables(
    log_heights: F64Array, rates: F64Array, extent: float, tolerance: float
) -> tuple[float, F64Array, F64Array, F64Array]:
    """h, and at the points up to past ``extent`` e^2, log f = log sum_k e^(log_heights_k - rates_k e^2) and each
    component's share of f, each with its derivatives. h is halved until log f and the shares, interpolated at every
    cell's midpoint, where a Hermite interpolant errs most, meet the exact ones within ``tolerance`` (or the rounding
    of their K terms)."""
    spacing, floor = 1.0, 0.5 / rates[0]

    def exact(squares: F64Array) -> tuple[F64Array, F64Array]:
        terms = log_heights - squares[:, None] * rates
        value = _log_sum_exp(terms, axis=1)
        return value, np.exp(terms - value[:, None])

    def interpolated(table: F64Array) -> F64Array:
        near, far = table[:-1], table[1:]
        return 0.5 * (near[:, 0] + far[:, 0]) + 5.0 / 32.0 * (near[:, 1] - far[:, 1]) + (near[:, 2] + far[:, 2]) / 64.0

    while True:
        points = spacing * np.arange(np.ceil(np.arcsinh(extent / np.sqrt(floor)) / spacing) + 2.0)
        _check_lattice(points.shape[0], rates.shape[0])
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


def _noise_tables(
    log_masses: F64Array, variances: F64Array, extent: float, strips: F64Array, tolerance: float, louis: bool
) -> _NoiseTables:
    log_heights, rates = log_masses - 0.5 * (_LOG_TWO_PI + np.log(variances)), 0.5 / variances
    spacing, squares, log_density, probabilities = _component_tables(log_heights, rates, extent, tolerance)
    mean = probabilities @ rates
    directions, features = np.zeros((0, variances.shape[0])), np.zeros((squares.shape[0], 3, 0))
    if louis:
        eigenvalues, vectors = np.linalg.eigh(probabilities[:, 0].T @ probabilities[:, 0])
        directions = vectors[:, eigenvalues > max(tolerance**2, _EPSILON * variances.shape[0]) * eigenvalues[-1]].T
        features = probabilities @ directions.T
    envelopes = np.empty((strips.shape[0], squares.shape[0]))
    launch(_fill_envelopes, log_heights, rates, squares[:, 0], strips, envelopes)
    return _NoiseTables(float(np.sqrt(variances[0])), 1.0 / spacing, log_density, 2.0 * mean, probabilities, directions, features, strips, squares[:, 0].copy(), envelopes)


@compiled(parallel=True, error_model="numpy")
def _fill_envelopes(log_heights, rates, squares, strips, envelopes):
    for point in numba.prange(squares.shape[0]):
        for strip in range(strips.shape[0]):
            terms = log_heights + (strips[strip] * strips[strip] - squares[point]) * rates
            largest = np.max(terms)
            envelopes[strip, point] = largest + np.log(np.sum(np.exp(terms - largest)))


@compiled(error_model="numpy", inline="always")
def _cell(residual, scale, cells_per_unit):
    """The table cell of a residual, and its place in it from 0 to 1."""
    ratio = abs(residual) / scale
    position = np.log(ratio + np.sqrt(ratio * ratio + 1.0)) * cells_per_unit
    return int(position), position - int(position)


@compiled(error_model="numpy", inline="always")
def _hermite(place):
    """The quintic Hermite weights of the value, slope and bend at a cell's near end, then at its far end."""
    square, rest = place * place, 1.0 - place
    cube = square * place
    far = cube * (10.0 + place * (6.0 * place - 15.0))
    return (
        1.0 - far, place - cube * (6.0 + place * (3.0 * place - 8.0)), 0.5 * square * rest * rest * rest,
        far, cube * (place * (7.0 - 3.0 * place) - 4.0), 0.5 * cube * rest * rest,
    )


@compiled(error_model="numpy", inline="always")
def _interpolated(table, cell, weights):
    # By index: a view of a row would count a reference to the shared table, in every worker at once.
    near = weights[0] * table[cell, 0] + weights[1] * table[cell, 1] + weights[2] * table[cell, 2]
    return near + weights[3] * table[cell + 1, 0] + weights[4] * table[cell + 1, 1] + weights[5] * table[cell + 1, 2]


@compiled(parallel=True, error_model="numpy")
def _interpolate(residuals, scale, cells_per_unit, table, values):
    for row in numba.prange(residuals.shape[0]):
        cell, place = _cell(residuals[row], scale, cells_per_unit)
        values[row] = _interpolated(table, cell, _hermite(place))


# ------------------------------------------------------------------ the exact level posterior


@compiled(error_model="numpy", inline="always")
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
def _tail_holds(own, edge, side, reach, step, widest, level_variance, bounds, tables, tail):
    """Whether sum w |T|^m F(T) over the nodes beyond ``edge`` (above it at side 1, below at -1) is within ``bounds``
    (logs), m = 0, 1, 2. A node's weight w is at most ``widest``, and e^h times its neighbour's, h the ``step`` in u: the log of
    du/dT changes by at most 1 a unit of u.

    The way out is cut into stretches, ``reach`` long and each twice the last, up to past the last reading and then without end. On
    each the occasions' product is at most its ``_log_ceiling``. The prior's terms from a stretch's start on are, on each interval where
    |T|^m N(T; 0, tau^2) is monotone, at most e^h times its integral plus ``widest`` times its largest value: two such pieces for m = 0
    and four for m > 0 (modes at +-sqrt(m) tau), the largest value past the start at max(start, sqrt(m) tau).
    """
    last = np.max(side * own)
    start, totals = side * edge, np.full(3, -np.inf)
    while True:
        end = start + reach if start < last else np.inf
        ceiling = step + _log_ceiling(own, start if side > 0 else -end, end if side > 0 else -start, tables.envelopes[0], tables)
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
                if not miss * miss > _HALF_PRECISION:
                    break
            # The last move is within half of double precision of the place; the density and the ratios follow it to first order.
            levels[last + side], spacings[last + side] = levels[last] + side * move, step / (density + bend * miss / density)
            for occasion in range(own.shape[0]):
                slopes[occasion] = reached[occasion] * (1.0 + slopes_moved[occasion] * miss / density)


@compiled(error_model="numpy")
def _certified_step(own, levels, spacings, positions, smooth, near, step, level_variance, log_prior, log_shares, tables, growth, turns):
    """The largest step in u certified by the path ``_PATH`` dT/du above the levels, and the nodes that it needs.

    The rule's error is at most 2 int |z^m F(z)| / (e^(2 pi Im u(z) / h) - 1) |dz| over a path z above the levels (Trefethen and
    Weideman 2014, Section 5), summed here by the nodes' own rule. On it each occasion is at most its strip's envelope, whose log is
    convex in the height squared and in e^2, so at most its chords between the strips and the tables' points. The bound's log is
    convex in 1 / h: its tangent at ``step`` tells the step where it meets the share, which is at least ``step`` exactly where ``step``
    is certified. The path's height is at most ``_PATH`` (e^2 + d^2)^(1/2) at a residual e, so far from a reading its narrow components, which
    grow without limit above |e|, stay out of the bound, and u's branch points at the height d are above it."""
    last_strip, last_cell = tables.strips.shape[0] - 2, tables.squares.shape[0] - 2
    rate, needed, least = 2.0 * np.pi / step, 0.0, np.inf
    for node in range(levels.shape[0]):
        level = levels[node]
        density = _node_density(own, level, smooth, near)
        height = _PATH / density
        strip = int(min(max(np.floor(2.0 * np.log2(height / tables.strips[1])) + 1.0, 0.0), float(last_strip)))
        inner, outer = tables.strips[strip], tables.strips[strip + 1]
        part = (height * height - inner * inner) / (outer * outer - inner * inner)
        total, turn, across = log_prior + 0.5 * (height * height - level * level) / level_variance, height / smooth, height / near
        for occasion in range(own.shape[0]):
            cell, along = min(int(positions[node, occasion]), last_cell), (own[occasion] - level) / near
            square, below = (own[occasion] - level) * (own[occasion] - level), tables.squares[cell]
            place = min(max((square - below) / (tables.squares[cell + 1] - below), 0.0), 1.0)
            low = tables.envelopes[strip, cell] + place * (tables.envelopes[strip, cell + 1] - tables.envelopes[strip, cell])
            high = tables.envelopes[strip + 1, cell] + place * (tables.envelopes[strip + 1, cell + 1] - tables.envelopes[strip + 1, cell])
            total += low + part * (high - low)
            sine = 2.0 * across / (np.sqrt((1.0 + across) * (1.0 + across) + along * along) + np.sqrt((1.0 - across) * (1.0 - across) + along * along))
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


_DONE, _PAST_TABLES, _PAST_NODES, _NOT_FINITE = range(4)


@compiled(error_model="numpy")
def _person_posterior(own, person, level_variance, tolerance, searching, most, tables, grid, summary, own_sums, mass, scatter, level_sums, products):
    """One person's E-step (``level_posterior``), added to their chunk's sums; returns what came of it."""
    step, centre, below, above = grid[0, person], grid[1, person], grid[2, person], grid[3, person]
    near, side = grid[4, person], grid[5, person]
    smooth, log_prior = tables.strips[-1], -0.5 * (_LOG_TWO_PI + np.log(level_variance))
    log_totals, tail = np.empty(3), np.empty(3)
    if searching or not abs(centre) < smooth:
        # From the likeliest of the prior's mean and the readings: a way from elsewhere could take any number of nodes.
        highest = -np.inf
        for candidate in range(-1, own.shape[0]):
            level = own[candidate] if candidate >= 0 else 0.0
            total = -0.5 * level * level / level_variance
            for reading in own:
                cell, place = _cell(reading - level, tables.scale, tables.cells_per_unit)
                total += _interpolated(tables.log_density, cell, _hermite(place))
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
            levels, spacings, logs, positions = np.empty(count), np.empty(count), np.empty(count), np.empty((count, own.shape[0]))
            _place_nodes(own, centre, smooth, near, step, middle, levels, spacings)
            for node in range(count):
                level = levels[node]
                logs[node] = log_prior - 0.5 * level * level / level_variance
                for occasion in range(own.shape[0]):
                    cell, place = _cell(own[occasion] - level, tables.scale, tables.cells_per_unit)
                    if cell >= tables.log_density.shape[0] - 1:
                        return _PAST_TABLES
                    positions[node, occasion] = cell + place
                    logs[node] += _interpolated(tables.log_density, cell, _hermite(place))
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
            lower = _tail_holds(own, levels[0], -1, centre - levels[0], step, step * smooth, level_variance, bounds, tables, tail)
            upper = _tail_holds(own, levels[-1], 1, levels[-1] - centre, step, step * smooth, level_variance, bounds, tables, tail)
            if lower and upper:
                break
            below, above = (below if lower else 2.0 * (centre - levels[0])), (above if upper else 2.0 * (levels[-1] - centre))
        # An integral is at least its lattice sum over 1 + tolerance.
        log_shares = np.log(0.5 * tolerance / (1.0 + tolerance)) + log_totals
        growth, turns = np.empty(count), np.empty(count)
        certified, needed = _certified_step(own, levels, spacings, positions, smooth, near, step, level_variance, log_prior, log_shares, tables, growth, turns)
        held, reach = step <= certified, near
        # The nodes close up within ``near`` of a reading. Twice or half of it is tried on these nodes, and taken where it needs fewer.
        while (held or searching) and near * 2.0**side >= tables.strips[1]:
            trial, fewer = _certified_step(
                own, levels, spacings, positions, smooth, near * 2.0**side, step, level_variance, log_prior, log_shares, tables, growth, turns
            )
            if not fewer < needed:
                break
            near, certified, needed = near * 2.0**side, trial, fewer
            if not searching:
                break
        if near == reach:
            side = -side
        if held and (near == reach or not searching):
            break
        # The tangent may meet the share a little past the certified step: shrinking by the tolerance more leaves room below it.
        step, searching = certified / (1.0 + tolerance), False
    # The next grid's reaches are these, halved while their tail bounds hold.
    below, above = centre - levels[0], levels[-1] - centre
    while 0.5 * below >= spacings[middle] and _tail_holds(own, centre - 0.5 * below, -1, 0.5 * below, step, step * smooth, level_variance, bounds, tables, tail):
        below *= 0.5
    while 0.5 * above >= spacings[middle] and _tail_holds(own, centre + 0.5 * above, 1, 0.5 * above, step, step * smooth, level_variance, bounds, tables, tail):
        above *= 0.5
    weights /= sums[0]
    mean = second = 0.0
    node_sums = np.zeros((count, tables.features.shape[2]))
    for node in range(count):
        level, weight = levels[node], weights[node]
        mean += weight * level
        second += weight * level * level
        for occasion in range(own.shape[0]):
            cell = int(positions[node, occasion])
            parts = _hermite(positions[node, occasion] - cell)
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
        _louis_sums(weights, node_sums, levels, own.shape[0], level_variance, scatter, level_sums, products)
    summary[0, person], summary[1, person], summary[2, person] = log_totals[0], mean, second
    # The next step starts halfway in log between this one and the largest certified here, so it grows while the certificate allows
    # and falls back by one more pass when it does not.
    grid[0, person], grid[1, person] = min(np.sqrt(step * certified), certified / (1.0 + tolerance)), mean
    grid[2, person], grid[3, person], grid[4, person], grid[5, person], grid[6, person] = below, above, near, side, float(count)
    return _DONE



@compiled(error_model="numpy")
def _louis_sums(weights, node_sums, levels, occasion_count, level_variance, scatter, level_sums, products):
    """Adds a person's part of Louis' identity: Var_T(sum_j D rho_j(T)), the information for log tau^2 and the covariance of its score
    with sum_j D rho_j(T); and the products of the person's own scores: E sum_j D rho_j, their occasions and log tau^2's score.

    The complete data's score of log tau^2 is t = T^2 / (2 tau^2) - 1/2, and minus its derivative t + 1/2."""
    size = node_sums.shape[1]
    scores = np.zeros(size + 2)
    level_square = 0.0
    for node in range(weights.shape[0]):
        weight, sums = weights[node], node_sums[node]
        level_score = 0.5 * levels[node] ** 2 / level_variance - 0.5
        for row in range(size):
            part = weight * sums[row]
            scores[row] += part
            level_sums[1 + row] += part * level_score
            for column in range(size):
                scatter[row, column] += part * sums[column]
        scores[size + 1] += weight * level_score
        level_square += weight * level_score * level_score
    level_mean = scores[size + 1]
    for row in range(size):
        level_sums[1 + row] -= level_mean * scores[row]
        for column in range(size):
            scatter[row, column] -= scores[row] * scores[column]
    level_sums[0] += level_mean + 0.5 - level_square + level_mean * level_mean
    scores[size] = occasion_count
    for row in range(size + 2):
        for column in range(size + 2):
            products[row, column] += scores[row] * scores[column]


@compiled(parallel=True, error_model="numpy")
def _posterior_kernel(
    residuals, first, chunks, level_variance, tolerance, searching, most, tables, grid, summary, occasion_sums, outcome, mass, scatter,
    level_sums, products,
):
    for chunk in numba.prange(chunks.shape[0] - 1):
        for person in range(chunks[chunk], chunks[chunk + 1]):
            own = slice(first[person], first[person + 1])
            outcome[person] = _person_posterior(
                residuals[own], person, level_variance, tolerance, searching, most[person], tables, grid, summary, occasion_sums[:, own],
                mass[chunk], scatter[chunk], level_sums[chunk], products[chunk],
            )


class LevelGrid(NamedTuple):
    """Each person's rule in T, the start of their next E-step: the step in u, the centre, the reach below and above it, how
    near a reading the nodes close up, whether to try twice (1) or half (-1) of that, and how many nodes the last one had."""

    step: F64Array
    centre: F64Array
    lower_reach: F64Array
    upper_reach: F64Array
    near: F64Array
    side: F64Array
    nodes: F64Array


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
    level_information: float  # for log tau^2
    level_covariance: F64Array  # of log tau^2's score with the counts: their derivative in log tau^2
    # Summed over the persons, the products of their expected counts, their occasions and log tau^2's score: K + 2 square.
    score_products: F64Array
    grid: LevelGrid


def level_posterior(
    residuals: F64Array, first: I64Array, level_variance: float, log_masses: F64Array, variances: F64Array, relative_tolerance: float,
    start: LevelGrid | None, louis: bool, growth: float = np.inf,
) -> LevelPosterior:
    """The exact E-step for the persons whose residuals are ``residuals[first[i]:first[i + 1]]``.

    L_i and the absolute moment integrals I_m of |T| F and T^2 F each have relative error at most
    ``relative_tolerance``: half from the trapezoid rule (``_certified_step``), a quarter from each truncated tail
    (``_tail_holds``). The tables add at most a quarter of it.

    The rule has equal steps in u(T) = T / b + sum_j asinh((T - r_j) / d) over the readings r_j. Within d of a reading its nodes are d
    apart in these units, beyond it as far apart as the reading is away, and never farther than b, the height at which a path above the
    levels makes the prior's own factor grow by as much as the rule may leave. That is how far off the real line the integrand can be
    followed: at a distance e from a reading its broad components bend slowly and its narrow ones are gone, up to a height near e.

    ``start`` sets only the cost: each side's reach doubles until its tail bound holds, a step above its certified one shrinks to it, and
    d moves by a factor of 2 a call where that needs fewer nodes. Without one a person begins at the likeliest of 0 and their readings,
    with the smallest d, which then doubles while that needs fewer. Where a person needs more nodes than NODE_BYTES holds, or than
    ``growth`` times those of ``start``, it ends with PastMemoryBudget.

    People are taken in about sqrt(n) chunks of equally many occasions, each with its own sums, added in order: the
    result does not depend on the number of workers.
    """
    persons, grid_size, budget = first.shape[0] - 1, variances.shape[0], float(np.log(4.0 / relative_tolerance))
    occasion_counts = np.diff(first)
    widest = float(np.sqrt(2.0 * budget * level_variance))
    extent = 2.0 * (float(np.max(np.abs(residuals))) + widest)
    if not (level_variance > 0.0 and np.isfinite(extent)):
        raise FloatingPointError("the level variance or a residual is not finite")
    # From the height at which the most occasions, all at the smallest variance, use the budget up, to the prior's own.
    narrowest = widest / np.sqrt(1.0 + float(occasion_counts.max()) * level_variance / variances[0])
    strips = np.append(widest * np.exp2(-0.5 * np.arange(np.ceil(2.0 * np.log2(widest / narrowest)) + 1.0)), 0.0)[::-1]
    if start is None:
        curvature = 1.0 / level_variance + occasion_counts * float(np.exp(_log_sum_exp(log_masses - np.log(variances), axis=0)))
        deviation, step, one = 1.0 / np.sqrt(curvature), np.pi / budget, np.ones(persons)
        begun = np.stack([step * one, 0.0 * one, deviation, deviation, strips[1] * one, one, np.inf * one])
    else:
        begun = np.stack(start)
        begun[4] = np.maximum(begun[4], strips[1])
    # A node holds five numbers, one an occasion and one a component.
    most = np.minimum(NODE_BYTES / (_FLOAT64_BYTES * (5.0 + occasion_counts + grid_size)), growth * begun[6])
    chunks = np.unique(np.append(np.searchsorted(first, np.linspace(0.0, first[-1], int(np.ceil(np.sqrt(persons))) + 1)[:-1]), persons))
    # The tables' error enters an occasion's log density: together at most a quarter of the persons' own.
    table_tolerance = 0.25 * relative_tolerance * persons / residuals.shape[0]
    while True:
        tables = _noise_tables(log_masses, variances, extent, strips, table_tolerance, louis)
        directions = tables.directions
        grid, summary, occasion_sums, outcome = begun.copy(), np.empty((3, persons)), np.zeros((2, residuals.shape[0])), np.empty(persons, dtype=np.int64)
        mass = np.zeros((chunks.shape[0] - 1, *tables.log_density.shape))
        rank, sums = directions.shape[0], chunks.shape[0] - 1
        scatter, level_sums, products = np.zeros((sums, rank, rank)), np.zeros((sums, 1 + rank)), np.zeros((sums, rank + 2, rank + 2))
        launch(
            _posterior_kernel, residuals, first, chunks, float(level_variance), relative_tolerance, start is None, most, tables, grid, summary,
            occasion_sums, outcome, mass, scatter, level_sums, products,
        )
        if not np.any(outcome == _PAST_TABLES):
            break
        extent *= 2.0
    if np.any(outcome == _PAST_NODES):
        raise PastMemoryBudget("a person needs more level nodes than allowed")
    if np.any(outcome == _NOT_FINITE):
        raise FloatingPointError("a person's level integral is not finite")
    mass, probabilities = mass.sum(axis=0), tables.probabilities
    counts = np.einsum("gd,gdk->k", mass, probabilities)
    missing = np.zeros((grid_size, grid_size))
    if louis:
        # Var(C_i | z_i) = E_T[sum_j (diag rho_j - rho_j rho_j')] + Var_T(sum_j rho_j(T)); the product rho rho' is
        # interpolated by its own derivatives.
        value, slope, bend = probabilities[:, 0], probabilities[:, 1], probabilities[:, 2]
        crossed = value.T @ (0.5 * mass[:, :1] * value + mass[:, 1:2] * slope + mass[:, 2:] * bend) + slope.T @ (mass[:, 2:] * slope)
        missing = np.diag(counts) - crossed - crossed.T + directions.T @ scatter.sum(axis=0) @ directions
    level_sums, spread = level_sums.sum(axis=0), scipy.linalg.block_diag(directions, np.eye(2))
    return LevelPosterior(
        log_likelihood=summary[0], level_mean=summary[1], level_second_moment=summary[2], counts=counts, occasion_precision=occasion_sums[0],
        occasion_shift=occasion_sums[1], missing_information=missing, level_information=float(level_sums[0]),
        level_covariance=directions.T @ level_sums[1:], score_products=spread.T @ products.sum(axis=0) @ spread,
        grid=LevelGrid(*grid),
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


def laplace_evidence(
    prior: ScaleMixturePrior, log_smoothing: F64Array, coefficients: F64Array, log_likelihood: float, information: F64Array
) -> float:
    """V = l(x) - 1/2 x' S x + 1/2 log|S|_+ - 1/2 log|M' I M + S| + 1/2 log|N' M' I M N| (the engine's B + S form).

    I is the information in the density's log values, the sum of the persons' own scores' products, and N the profiled null space, the
    first coefficients of a prior with a diagonal S (``_separated``). At an infinite weight x lies in the null space, every direction of
    which is profiled, so V is the log-likelihood there. The products' sum has the observed information's expectation and, unlike it, no
    direction of negative curvature: where the readings leave a direction open, the observed one passes through 0 there, and V with it
    jumps by nats between two weights however close they are, and has no value beyond.

    The two determinants' ratio is that of the penalized block's Schur complement: V integrates over the penalized coefficients, at the
    best null-space ones for each. With R a root of M' I M whose columns are taken off the span of the null space's, it is
    prod (1 + sigma^2)^(-1/2) over the singular values sigma of R S^(-1/2), which rounding can't turn negative however few the people or
    small the weight. V is not corrected toward the exact integral (the engine's Tierney-Kadane certification is not applied).
    """
    if not np.all(np.isfinite(log_smoothing)):
        return log_likelihood
    mapping, free = prior.coefficient_map[: prior.grid_size], prior.null_basis.shape[1]
    penalty = _penalty_matrix(prior, log_smoothing)
    values, vectors = np.linalg.eigh(mapping.T @ information @ mapping)
    root = np.sqrt(np.maximum(values, 0.0))[:, None] * vectors.T
    spanned = scipy.linalg.orth(root[:, :free])
    outside = root[:, free:] - spanned @ (spanned.T @ root[:, free:])
    ratios = scipy.linalg.svdvals(outside / np.sqrt(np.diag(penalty)[free:]))
    return log_likelihood - 0.5 * float(coefficients @ penalty @ coefficients) - 0.5 * float(np.sum(np.log1p(np.square(ratios))))


# ------------------------------------------------------------------ the EM


@dataclass(frozen=True)
class _State:
    fixed_effects: F64Array
    log_ratio: float
    """u, the log of the level's variance over the noise's geometric mean variance (module docstring)."""
    prior: ScaleMixturePrior
    hyperparameters: MixtureHyperparameters

    @property
    def masses(self) -> F64Array:
        return np.exp(class_log_density(self.prior, self.hyperparameters.coefficients)[0])

    @property
    def level_variance(self) -> float:
        with np.errstate(over="ignore"):  # an infinite level variance is refused (``trial``)
            return float(np.exp(self.log_ratio + self.masses @ self.prior.log_variance_grid))


def _log_share_prior(log_ratio: float) -> float:
    """The log density of u where the level's share e^u / (1 + e^u) is uniform: the standard logistic's."""
    return float(log_ratio - 2.0 * np.logaddexp(0.0, log_ratio))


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


def _moment_hyperparameters(prior: ScaleMixturePrior, squared_errors: F64Array, spacing: float) -> MixtureHyperparameters:
    """A start density in the roughness penalty's null space (a normal log-density in t = log s) matching the
    moments of log e^2 over the readings' squared errors e^2 at the start.

    With e^2 = s chi^2_1 and t ~ N(mu, sigma^2), E log e^2 = mu + psi(1/2) + log 2 and
    Var log e^2 = sigma^2 + psi'(1/2). An error below the resolution variance is not resolvable, so it counts
    at that floor (the lattice's first node), and sigma is at least the lattice spacing, the narrowest density the
    lattice resolves. The start sets only the EM's cost.
    """
    log_squares = np.log(np.maximum(squared_errors, float(np.exp(prior.log_variance_grid[0]))))
    mean = float(np.mean(log_squares)) - float(digamma(0.5) + np.log(2.0))
    variance = max(float(np.var(log_squares)) - float(polygamma(1, 0.5)), spacing * spacing)
    log_density = -0.5 * np.square(prior.log_variance_grid - mean) / variance
    mapping = prior.coefficient_map[: prior.grid_size]
    coefficients = np.linalg.lstsq(mapping, log_density - log_density.mean(), rcond=None)[0]
    # The first fit is at an infinite weight, among the densities that this one is of: few parameters, so a short way.
    return MixtureHyperparameters(coefficients=coefficients, log_smoothing=np.full(len(prior.smoothing_blocks), np.inf))


class _Model:
    """The EM at one Box-Cox exponent."""

    def __init__(self, occasions: Occasions, exponent: float) -> None:
        self.occasions = occasions
        self.exponent = exponent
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
        """Least-squares fixed effects, an even share, and a moment-matched start density on the lattice from the resolution
        variance to the largest squared error (past it by its width), with at least the engine's minimum of ROUGHNESS_ORDER + 2
        nodes (``scale_mixture_prior``). A reading's error is taken about its person's level at that share: of J readings of
        level and noise variance v each, the level is their mean times J / (J + 1), with variance v / (J + 1). So a single
        reading's error is half its residual, and many readings' errors are their deviations from their mean."""
        occasions, person = self.occasions, self.occasions.person_index
        fixed_effects = np.linalg.lstsq(occasions.design, self.transformed, rcond=None)[0]
        residuals = self.transformed - occasions.design @ fixed_effects
        counts = np.bincount(person).astype(np.float64)
        person_mean = np.bincount(person, weights=residuals) / counts
        # The person means' variance by their median absolute deviation, which gross errors barely move.
        centre = float(np.median(person_mean))
        spread = max(float(np.median(np.square(person_mean - centre))) / float(chi2.median(1)), self.resolution_variance)
        levels, uncertain = centre + (person_mean - centre) * counts / (counts + 1.0), 0.5 * spread / (counts + 1.0)
        squares = np.square(residuals - levels[person]) + uncertain[person]
        floor = float(np.log(self.resolution_variance))
        top = float(np.log(max(float(np.max(squares)), self.resolution_variance)))
        spacing = spacing_bound(float(occasions.values.shape[0]), EVIDENCE_TOLERANCE)
        extent = max(top + (top - floor), floor + (ROUGHNESS_ORDER + 1) * spacing)
        nodes = np.arange(floor + 0.5 * spacing, extent + spacing, spacing)  # midpoints: halved, they stay above the floor
        _check_lattice(nodes.shape[0], nodes.shape[0])
        prior = _density_prior(nodes, top, occasions.values.shape[0])
        return _State(fixed_effects, 0.0, *_separated(prior, _moment_hyperparameters(prior, squares, spacing)))

    def residuals(self, state: _State) -> F64Array:
        return self.transformed - self.occasions.design @ state.fixed_effects

    def expectation(self, state: _State, louis: bool, start: LevelGrid | None, growth: float = np.inf) -> LevelPosterior:
        return level_posterior(
            self.residuals(state), self.first, state.level_variance, class_log_density(state.prior, state.hyperparameters.coefficients)[0],
            np.exp(state.prior.log_variance_grid), self.relative_tolerance, start, louis, growth,
        )

    def trial(self, state: _State, start: LevelGrid) -> LevelPosterior | None:
        """The E-step, with Louis' information, at a trial step's end, or None where its level integrals are not finite, a number in it
        overflows, its tables don't fit or somebody needs TRIAL_NODES times their nodes at ``start``: the point is then rejected, never
        approximated."""
        try:
            with np.errstate(over="raise"):
                return self.expectation(state, True, start, TRIAL_NODES)
        except (FloatingPointError, MemoryError):
            return None

    def begun(self, state: _State) -> LevelPosterior:
        """The E-step where a climb begins: from the last one's nodes, or from none where the readings' levels lie elsewhere by now."""
        near = None if self.grid is None else self.trial(state, self.grid)
        return self.expectation(state, True, None) if near is None else near

    def log_likelihood(self, expectation: LevelPosterior) -> float:
        return float(expectation.log_likelihood.sum())

    def information(self, state: _State, expectation: LevelPosterior) -> tuple[F64Array, F64Array, float, F64Array]:
        """The log-likelihood's gradient and negative curvature in the density's log values eta at a fixed share, its gradient in u,
        and the row of its negative curvature between u and eta.

        log tau^2 = u + sum_k pi_k t_k moves with the density, by c = pi (t - mean t) in eta. So the gradient in log tau^2,
        sum_i (E[T_i^2] / tau^2 - 1) / 2, and its curvature (Louis' identity) pass on to eta through c and through c's own
        derivative."""
        masses, nodes, counts = state.masses, state.prior.log_variance_grid, expectation.counts
        moved = masses * (nodes - masses @ nodes)
        level_gradient = 0.5 * (float(np.sum(expectation.level_second_moment)) / state.level_variance - self.occasions.person_count)
        level_curvature, across = expectation.level_information, -expectation.level_covariance
        total = float(counts.sum())
        turned = np.diag(moved) - np.outer(moved, masses) - np.outer(masses, moved)
        curvature = (
            total * (np.diag(masses) - np.outer(masses, masses)) - expectation.missing_information
            + np.outer(across, moved) + np.outer(moved, across) + level_curvature * np.outer(moved, moved) - level_gradient * turned
        )
        return counts - total * masses + level_gradient * moved, curvature, level_gradient, across + level_curvature * moved

    def ascent(self, state: _State, expectation: LevelPosterior, log_smoothing: F64Array, held: bool) -> Callable[[float], tuple[_State, float]]:
        """The state one step up from ``state`` in gamma, u and the density's coefficients, by the step's damping, and the gain that a
        quadratic predicts for it.

        gamma takes its PX-EM step (Liu, Rubin and Wu 1998): weighted least squares (weights E[1/s], shifts E[T/s]) and the levels'
        mean absorbed into the design's constant, when its columns span one. u and the coefficients take Newton's step on the
        penalized log-likelihood with u's prior, in units of the complete data's curvature, along the curvature's own directions: one in
        which the objective is convex is climbed by its curvature's size, and the damping is added to every size. Undamped it is Newton's
        step; damped by 1, the curvature of the complete data, it is about EM's, and by more a shorter one, so some damping rises. With
        ``held`` the share stays."""
        prior, coefficients = state.prior, state.hyperparameters.coefficients
        allowed = _allowed(prior, log_smoothing)
        mapping = prior.coefficient_map[: prior.grid_size] @ allowed
        penalty = allowed.T @ _penalty_matrix(prior, log_smoothing) @ allowed
        weighted = self.basis * expectation.occasion_precision[:, None]
        score = weighted.T @ self.residuals(state) - self.basis.T @ expectation.occasion_shift
        turned = np.linalg.solve(self.basis.T @ weighted, score)
        fixed_effects, slope = scipy.linalg.solve_triangular(self.triangle, turned), float(score @ turned)
        if self.constant is not None:
            offset = float(np.mean(expectation.level_mean))
            fixed_effects = fixed_effects + offset * self.constant
            slope += self.occasions.person_count * offset * offset / state.level_variance
        by_density, curvature, by_level, across = self.information(state, expectation)
        share = float(scipy.special.expit(state.log_ratio))
        gradient = np.append(by_level + 1.0 - 2.0 * share, mapping.T @ by_density - penalty @ allowed.T @ coefficients)
        negative = np.empty((gradient.size, gradient.size))
        negative[0, 0] = expectation.level_information + 2.0 * share * (1.0 - share)
        negative[1:, 0] = negative[0, 1:] = mapping.T @ across
        negative[1:, 1:] = mapping.T @ curvature @ mapping + penalty
        if held:
            gradient[0], negative[0, 1:], negative[1:, 0], negative[0, 0] = 0.0, 0.0, 0.0, 1.0
        masses, levels = state.masses, 0.5 * float(np.sum(expectation.level_second_moment)) / state.level_variance
        moved = mapping.T @ (masses * (prior.log_variance_grid - masses @ prior.log_variance_grid))
        spread = np.einsum("ki,k,ki->i", mapping, masses, mapping) - np.square(mapping.T @ masses)
        complete = np.append(1.0 if held else levels + 0.5, float(expectation.counts.sum()) * spread + levels * np.square(moved) + np.diag(penalty))
        scale = 1.0 / np.sqrt(np.maximum(complete, np.finfo(np.float64).tiny))
        values, vectors = np.linalg.eigh(scale[:, None] * negative * scale)
        along = vectors.T @ (scale * gradient)

        def stepped(damping: float) -> tuple[_State, float]:
            sizes = np.abs(values) + damping
            inverse = np.divide(1.0, sizes, out=np.zeros_like(sizes), where=sizes > sizes.size * _EPSILON)
            step = scale * (vectors @ (along * inverse))
            density = MixtureHyperparameters(coefficients + allowed @ step[1:], log_smoothing.copy())
            reached = _State(state.fixed_effects + fixed_effects, state.log_ratio + float(step[0]), prior, density)
            return reached, 0.5 * slope + float(np.square(along) @ (inverse - 0.5 * np.abs(values) * np.square(inverse)))

        return stepped

    @staticmethod
    def _with_density(state: _State, coefficients: F64Array, log_smoothing: F64Array) -> _State:
        return replace(state, hyperparameters=MixtureHyperparameters(coefficients, log_smoothing.copy()))

    def penalized(self, state: _State, expectation: LevelPosterior) -> float:
        coefficients = state.hyperparameters.coefficients
        penalty = _penalty_matrix(state.prior, state.hyperparameters.log_smoothing)
        return self.log_likelihood(expectation) + _log_share_prior(state.log_ratio) - 0.5 * float(coefficients @ penalty @ coefficients)

    def converge(self, state: _State, log_smoothing: F64Array, held: bool = False) -> tuple[_State, LevelPosterior]:
        """The penalized maximum at one penalty weight, and with ``held`` at one share; its E-step with Louis' information.

        Each iteration goes from one E-step up by ``ascent``, undamped at first. A step that falls is damped sixteen times as much,
        from one reading's share of the information on, and tried again; so is the next one where the gain was under a quarter of the
        predicted, and where it was over three quarters, sixteen times less (the factors set only the cost). Near the maximum the ascent
        is linear at a rate r (gamma's step is EM's), so after a change d the remaining one is d r / (1 - r). It stops when the undamped
        step's predicted gain, the last change and that bound are below FIT_TOLERANCE, with d the larger of the objective's change and the
        evidence's: along a direction the readings leave open the objective is flat while the evidence's determinant still moves by nats.
        Where the undamped step promises more and the damped one gave less, all dampings are tried again from none on, and it stops when
        none rises by FIT_TOLERANCE. So every such round gains that much or is the last, and the climb ends for all readings.
        Only there is the lattice refined (``_refined``), and the ascent goes on where it was too coarse: on the way, a density that has
        not reached the readings asks for a far finer one.
        """
        allowed = _allowed(state.prior, log_smoothing)
        state = self._with_density(state, allowed @ (allowed.T @ state.hyperparameters.coefficients), log_smoothing)
        expectation = self.begun(state)
        previous, damping, least, again, evidence = np.inf, 0.0, 1.0 / self.occasions.values.shape[0], False, self.evidence(state, expectation)
        while True:
            base = self.penalized(state, expectation)
            ascent = self.ascent(state, expectation, log_smoothing, held)
            newton = ascent(0.0)[1]
            while True:
                candidate, predicted = ascent(damping)
                reached = self.trial(candidate, expectation.grid)
                increment = -np.inf if reached is None else self.penalized(candidate, reached) - base
                if increment > (FIT_TOLERANCE if again else 0.0) or (reached is not None and predicted < FIT_TOLERANCE) or damping > 1.0 / _HALF_PRECISION:
                    break
                damping = max(16.0 * damping, least)
            change = increment
            if increment > 0.0:
                state, expectation, before, evidence = candidate, reached, evidence, self.evidence(candidate, reached)
                change = max(increment, abs(evidence - before))
                damping = max(16.0 * damping, least) if increment < 0.25 * predicted else damping / 16.0 if increment > 0.75 * predicted else damping
                damping = damping if damping >= least else 0.0
            self.grid = expectation.grid
            rate = change / previous
            remaining = change * rate / (1.0 - rate) if previous < np.inf and 0.0 <= rate < 1.0 else np.inf
            previous = change
            settled = increment <= 0.0 or max(change, remaining, predicted) < FIT_TOLERANCE
            if settled and newton >= FIT_TOLERANCE and not again:
                again, damping, previous = True, 0.0, np.inf
                continue
            if settled or (again and increment < FIT_TOLERANCE):
                refined = self._refined(state, expectation)
                if refined.prior.grid_size == state.prior.grid_size:
                    return state, expectation
                state, expectation, previous, damping = refined, self.begun(refined), np.inf, 0.0
                evidence = self.evidence(state, expectation)
            again = False

    def _refined(self, state: _State, expectation: LevelPosterior) -> _State:
        """Halve the lattice's spacing until its trapezoid in t meets the engine's spacing bound for these
        occasions, h <= pi^2 / ln(1 + 2 sum_j M_j / Z_j / tol) (``spacing_bound``), taken in logs: an occasion far
        outside the density's mass has a majorant ratio past double precision's range.

        At t + i pi/2 a node's kernel N(e; 0, i e^t) has modulus (2 pi e^t)^(-1/2), so each occasion's majorant
        ratio is sum_k pi_k (2 pi s_k)^(-1/2) / f(e) = f(0) / f(e), taken at its posterior mean level. A lattice whose
        matrices exceed LATTICE_BYTES raises ``PastMemoryBudget``.
        """
        residuals = self.residuals(state) - expectation.level_mean[self.occasions.person_index]
        log_densities = np.empty_like(residuals)
        while True:
            log_masses = class_log_density(state.prior, state.hyperparameters.coefficients)[0]
            rates = 0.5 * np.exp(-state.prior.log_variance_grid)
            spacing, _squares, table, _shares = _component_tables(
                log_masses + 0.5 * np.log(rates / np.pi), rates, float(np.max(np.abs(residuals))), 0.25 * self.relative_tolerance * self.occasions.person_count / residuals.size
            )
            launch(_interpolate, residuals, float(np.sqrt(0.5 / rates[0])), 1.0 / spacing, table, log_densities)
            log_ratio_sum = float(_log_sum_exp(table[0, 0] - log_densities, axis=0))
            bound = np.pi**2 / np.logaddexp(0.0, np.log(2.0) + log_ratio_sum - np.log(EVIDENCE_TOLERANCE))
            nodes = state.prior.log_variance_grid
            if nodes[1] - nodes[0] <= bound:
                return state
            _check_lattice(2 * nodes.shape[0], 2 * nodes.shape[0])
            state = _State(state.fixed_effects, state.log_ratio, *_separated(*halved_lattice(state.prior, state.hyperparameters)))

    def evidence(self, state: _State, expectation: LevelPosterior) -> float:
        return laplace_evidence(
            state.prior, state.hyperparameters.log_smoothing, state.hyperparameters.coefficients,
            self.log_likelihood(expectation) + _log_share_prior(state.log_ratio), self.scores(state, expectation),
        )

    def scores(self, state: _State, expectation: LevelPosterior) -> F64Array:
        """The sum over the persons of their scores' products in the density's log values: a person's score is their expected counts less
        their occasions times pi, and c times log tau^2's score (``information``)."""
        masses, nodes = state.masses, state.prior.log_variance_grid
        parts = np.column_stack([np.eye(masses.size), -masses, masses * (nodes - masses @ nodes)])
        return parts @ expectation.score_products @ parts.T

    def smoothing_range(self, state: _State, expectation: LevelPosterior) -> tuple[float, float]:
        """The log weights double precision resolves: below lambda s = K eps ||D|| the weakest penalized direction is
        lost in the K x K matrix D's rounding, and above lambda s = ||D|| / sqrt(eps) every penalized coefficient is
        frozen to half of double precision, so that the infinite weight can stand in for that end. At the lower end
        itself, a direction the data do not identify can put the evidence off by about log(2) / 2, which is within
        EVIDENCE_TOLERANCE."""
        mapping = state.prior.coefficient_map[: state.prior.grid_size]
        data = mapping.T @ self.information(state, expectation)[1] @ mapping
        block = state.prior.smoothing_blocks[0]
        data_norm = max(float(np.max(np.abs(np.linalg.eigvalsh(0.5 * (data + data.T))))), np.finfo(np.float64).tiny)
        smallest = float(np.min(np.square(np.diag(block.factor))))
        return float(np.log(data.shape[0] * _EPSILON * data_norm / smallest)), float(np.log(data_norm / (_HALF_PRECISION * smallest)))

    def fit(self, start: _State) -> tuple[_State, LevelPosterior, float]:
        """The penalty weight maximizing the evidence (``bracketed_maximum`` over its resolvable range, each EM
        warm-started from the nearest weight fitted), moved to infinity exactly when the ascent reaches the upper end
        of that range, where the penalized directions are gone and the evidence is at its limit. At weight 0 it has
        none, so the lower end's fit stands with its own evidence, which the exponents' search compares."""
        fits: dict[float, tuple[_State, LevelPosterior, float]] = {}

        def at(log_weight: float) -> float:
            if log_weight not in fits:
                # The largest weight is the nearest to the infinite one.
                nearest = min(fits, key=lambda known: -known if log_weight == np.inf else abs(known - log_weight)) if fits else None
                origin = start if nearest is None else fits[nearest][0]
                try:
                    state, expectation = self.converge(origin, np.array([log_weight]))
                except (MemoryError, FloatingPointError):
                    # Not evaluable within the model's size, or with finite integrals: never approximated, it
                    # counts as the lowest evidence.
                    return -np.inf
                fits[log_weight] = (state, expectation, self.evidence(state, expectation))
            return fits[log_weight][2]

        initial = float(start.hyperparameters.log_smoothing[0])
        at(initial)
        if initial not in fits:
            raise FloatingPointError("the start weight's fit is not evaluable within the model's size")
        lower, upper = self.smoothing_range(*fits[initial][:2])
        bracketed_maximum(at, initial, lower, upper)
        best = max((weight for weight in fits if np.isfinite(weight)), key=lambda weight: fits[weight][2])
        # The engine also compares V(infinity) with an interior maximum; that needs the global null-space fit (a grid
        # over the log-normal's location and width, then a polish), which this model does not have.
        return fits[np.inf if best == upper and at(np.inf) > -np.inf else best]


def bracketed_maximum(function: Callable[[float], float], start: float, lower: float, upper: float, first_step: float = 1.0) -> float:
    """A maximizer of ``function`` over [lower, upper], for a function unimodal there.

    From ``start`` (clipped into the range) the ascent steps outward, ``first_step`` first and growing by the golden
    ratio (the steps set only the search's cost), until the function falls, which brackets the maximum, or the
    range ends while it still rises, which returns that end. The bracket then narrows until its ends' and its best
    point's values span less than EVIDENCE_TOLERANCE, or to the width at which those of a concave function must: a concave
    function's fall from its best point shrinks at least as fast as the distance. Where they still span more, the function
    jumps there, and no narrower bracket would tell more. Each step
    takes the vertex of the parabola through the three points, or, with the best point there already, the point
    beside it where the parabola has fallen half the tolerance, which closes that side; where no parabola bends
    down inside the bracket it is a golden-section step into the wider side. Values of -inf (fits that can't be evaluated)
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
    falls = [(abs(end - best), value(best) - value(end)) for end in (low, high) if end != best and np.isfinite(value(end))]
    narrow = min((distance * EVIDENCE_TOLERANCE / max(fall, EVIDENCE_TOLERANCE) for distance, fall in falls), default=0.0)
    while high - low > max(narrow, _HALF_PRECISION * (1.0 + abs(high) + abs(low))):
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


def _averaged(model: _Model, state: _State, expectation: LevelPosterior, evidence: float) -> OccasionModelFit:
    """The levels' posterior averaged over the share, which the readings may leave open.

    p(u | z) is the penalized likelihood at each u, the other parameters at their maximum there (``converge`` with u held), times u's prior.
    Where nobody has a second reading the likelihood is flat, and p(u | z) is the prior. Its trapezoid takes steps of its own standard
    deviation at the fit, from its curvature there and at most the prior's, which for a normal or a logistic density leaves an error
    below 1e-8, and goes out until a side's last weight is below SHARE_TOLERANCE of the sum."""
    person, log_smoothing = model.occasions.person_index, state.hyperparameters.log_smoothing
    _gradient, curvature, _by_level, across = model.information(state, expectation)
    mapping = state.prior.coefficient_map[: state.prior.grid_size] @ _allowed(state.prior, log_smoothing)
    allowed = _allowed(state.prior, log_smoothing)
    block = mapping.T @ curvature @ mapping + allowed.T @ _penalty_matrix(state.prior, log_smoothing) @ allowed
    left = expectation.level_information - float(across @ mapping @ scipy.linalg.pinvh(block) @ mapping.T @ across)
    step = 1.0 / np.sqrt(max(left, 0.0) + 3.0 / np.pi**2)
    points = {0: (state, expectation, model.penalized(state, expectation))}
    for side in (1, -1):
        place = side
        while True:
            near = points[place - side][0]
            moved, reached = model.converge(replace(near, log_ratio=state.log_ratio + place * step), log_smoothing, held=True)
            points[place] = (moved, reached, model.penalized(moved, reached))
            values = np.array([value for _state, _expectation, value in points.values()])
            weights = np.exp(values - values.max())
            if weights[-1] < SHARE_TOLERANCE * weights.sum():
                break
            place += side
    weights /= weights.sum()
    mean, square, reliability, noise, variance, share = np.zeros(model.occasions.person_count), 0.0, 0.0, 0.0, 0.0, []
    for weight, (at, posterior, _value) in zip(weights, points.values(), strict=True):
        spread = posterior.level_second_moment - np.square(posterior.level_mean)
        errors = float(np.mean(np.square(model.residuals(at) - posterior.level_mean[person]) + spread[person]))
        mean = mean + weight * posterior.level_mean
        square = square + weight * posterior.level_second_moment
        reliability = reliability + weight * (1.0 - spread / at.level_variance)
        noise, variance = noise + weight * errors, variance + weight * at.level_variance
        share.append(at.level_variance / (at.level_variance + errors))
    repeatability = float(weights @ share)
    return OccasionModelFit(
        exponent=model.exponent, fixed_effects=state.fixed_effects, level_variance=variance, prior=state.prior, hyperparameters=state.hyperparameters,
        level_mean=mean, level_posterior_variance=square - np.square(mean), noise_second_moment=noise, log_likelihood=model.log_likelihood(expectation),
        log_evidence=evidence, reliability=reliability, repeatability=repeatability,
        repeatability_deviation=float(np.sqrt(max(float(weights @ np.square(share)) - repeatability**2, 0.0))),
    )


def _carried(start: _State, model: _Model) -> _State:
    """Another exponent's fit as this one's start. Both transforms touch the reading at the readings' geometric mean, so
    the fixed effects, the share and the noise density carry over; only the lattice is this exponent's."""
    fresh = model.start().prior
    moved = relattice(start.prior, start.hyperparameters, fresh.log_variance_grid, fresh.kernel_floor, fresh.kernel_top)
    return _State(start.fixed_effects, start.log_ratio, *_separated(*moved))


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
    """The fit at the Box-Cox exponent maximizing the profile evidence (``_profiled``), averaged over the share.

    Some people (``_some``) are fitted first, about sqrt(n) and then n^(3/4) of the n. They cost next to nothing, and each search starts
    where the last one ended, its first step where the last evidence had fallen by EVIDENCE_TOLERANCE, less as there are more people.
    That sets only the cost."""
    fit, exponent, step, people = None, 1.0, 1.0, occasions.person_count
    for share in (0.5, 0.75, 1.0):
        those = occasions if share == 1.0 else _some(occasions, int(people**share))
        model, fit, step = _profiled(those, None if fit is None else fit[0], exponent, step)
        exponent, step = model.exponent, step * float(np.sqrt(those.person_count / people ** min(share + 0.25, 1.0)))
    if fit is None:
        raise ValueError("the per-occasion model can be evaluated at no Box-Cox exponent")
    return _averaged(model, *fit)


def _profiled(
    occasions: Occasions, begun: _State | None, exponent: float, step: float
) -> tuple[_Model, tuple[_State, LevelPosterior, float] | None, float]:
    """The model and the fit at the best exponent, None where none can be evaluated (``bracketed_maximum`` from ``exponent`` by ``step``), each exponent's
    EM starting from the nearest one already fitted, the first from ``begun``; and how far from the best exponent the evidence had fallen by
    EVIDENCE_TOLERANCE, of those tried."""
    fits: dict[float, tuple[_Model, tuple[_State, LevelPosterior, float] | None]] = {}

    def evidence(exponent: float) -> float:
        if exponent not in fits:
            model = _Model(occasions, exponent)
            fitted = [known for known in fits if fits[known][1] is not None]
            origin = fits[min(fitted, key=lambda known: abs(known - exponent))][1][0] if fitted else begun
            try:
                start = model.start() if origin is None else _carried(origin, model)
                fits[exponent] = (model, model.fit(start))
            except (FloatingPointError, MemoryError):
                # Not evaluable at this exponent within the model's size: it counts as the lowest evidence.
                fits[exponent] = (model, None)
        fit = fits[exponent][1]
        return -np.inf if fit is None else fit[2]

    bracketed_maximum(evidence, exponent, -np.inf, np.inf, step)
    best = max(fits, key=evidence)
    model, fit = fits[best]
    others = {abs(known - best): evidence(best) - evidence(known) for known in fits if known != best}
    fallen = [distance for distance, fall in others.items() if fall >= EVIDENCE_TOLERANCE]
    return model, None if fit is None or fit[2] == -np.inf else fit, min(fallen) if fallen else max(others)
