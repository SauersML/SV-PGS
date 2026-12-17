"""Binary traits: the Bernoulli likelihood under a Gaussian linear predictor, its variational objective, and calibration.

**Objective.** P(y_i = 1 | eta_i) = sigmoid(eta_i), eta_i = c_i'alpha + x_i'beta with alpha under a flat prior. With m_i and s_i
the mean and variance of eta_i under q(alpha, beta),

    L(q) = sum_i l_i(m_i, s_i) - KL(q(beta) || p(beta)) + H(q(alpha | beta)),
    l_i(m, s) = E log p(y_i | eta) = y_i m - E log(1 + e^eta),   eta ~ N(m, s)   (``logistic_expectations``).

It is the evidence lower bound where eta_i is Gaussian under q, as it nearly is for a product over many small effects; one
dominant non-Gaussian effect makes it an approximation. The predictive E sigmoid(eta_i) uses the same law.

**Sites.** With omega_i = E sigmoid'(eta_i) and b_i = y_i - E sigmoid(eta_i) + omega_i m_i, the quadratic
b_i eta - omega_i eta^2 / 2 has l_i's gradient in both moments, so a q that maximizes the quadratic objective built at itself is
stationary for L. At fixed sites that objective is a Gaussian regression with weights omega, response z = b / omega and unit
noise: the Gaussian solvers take W^1/2 X and W^1/2 z, the covariates projected in the metric W = diag(omega).

**Ascent** (``SiteAscent``). Rebuilding the sites at each solve is a natural-gradient step on L of length one. The quadratic
is not a bound, so L is evaluated at every solve and a step that lowers it is retaken, shorter, from where it began. The first
solve has nothing before it to be compared with, so its sites are a bound (``BernoulliSites.start``).

**The covariates** add k/2 log(2 pi) - 1/2 log pdet(C'WC), k their rank, to the projected Gaussian value
(``covariate_evidence``). Labels that they separate make the posterior improper (``assert_no_separation``)."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Callable, NamedTuple, Sequence

import numpy as np
from scipy import stats
from scipy.optimize import brentq, linprog
from scipy.special import expit, logit, ndtr

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.column_space import column_space
from sv_pgs.fit_journal import Apart

_EPSILON = float(np.finfo(np.float64).eps)
_INVERSE_ROOT_TWO_PI = 1.0 / math.sqrt(2.0 * math.pi)


class SeparatedLabels(ValueError):
    """The covariates alone (quasi-)separate the labels, so the flat-prior posterior is improper."""


def assert_no_separation(covariates: F64Array, labels: F64Array) -> None:
    """Raise ``SeparatedLabels`` if some direction a with C a != 0 has (2 y_i - 1) c_i'a >= 0 for every sample. A linear program
    maximizes sum_i (2 y_i - 1) q_i'a over the unit box, Q an orthonormal basis of C's columns. Its feasibility tolerance t raises
    the maximum by at most t sum_i lambda_i, lambda the constraints' multipliers; more than that and the sum's rounding is a
    separation."""
    outcome = np.asarray(labels, dtype=np.float64)
    if not np.all((outcome == 0.0) | (outcome == 1.0)):
        raise ValueError("labels must be 0/1.")
    basis, singular, right = column_space(covariates)
    if not singular.size:
        return
    # Rows of order one, the scale the solver's tolerances are set for.
    signed = (2.0 * outcome - 1.0)[:, None] * basis * np.sqrt(basis.shape[0])
    feasibility = float(np.sqrt(_EPSILON))
    result = linprog(
        c=-signed.sum(axis=0), A_ub=-signed, b_ub=np.zeros(signed.shape[0]), bounds=[(-1.0, 1.0)] * signed.shape[1],
        method="highs", options={"primal_feasibility_tolerance": feasibility},
    )
    if result.status != 0:
        raise ArithmeticError(f"the separation linear program did not solve: {result.message}")
    slack = feasibility * float(np.sum(np.abs(result.ineqlin.marginals))) + signed.shape[0] * _EPSILON * float(np.sum(np.abs(signed)))
    if -result.fun > slack:
        direction = right @ (result.x / singular)
        raise SeparatedLabels(
            f"the covariates (quasi-)separate the labels along direction {direction.tolist()};"
            " restrict the cohort to the at-risk group or drop the separating covariate."
        )


_TRUNCATION = float(stats.norm.isf(0.5 * _EPSILON))
"""|z| beyond which the standard normal holds eps of mass in its two tails."""
_WIDEST_STRIP = math.sqrt(2.0 * math.log(2.0 / _EPSILON))
"""The strip half-width a at which the step 2 pi a / ln(1 + 2 e^(a^2/2) / eps) is widest."""


def _trapezoid_rule(variance: F64Array) -> tuple[F64Array, I64Array]:
    """Step h and half-width K (nodes k h for |k| <= K) of the trapezoid rule for E[sigmoid(eta + sqrt(v) Z)], to 2 eps.

    On the strip |Im z| <= a = min(pi / (2 sqrt(v)), _WIDEST_STRIP) sigmoid is analytic with |sigmoid| <= 1, so the integrand's
    integral there is at most M = e^(a^2/2), and the infinite sum errs by at most 2 M / (e^(2 pi a / h) - 1) (Trefethen and
    Weideman 2014, Theorem 5.1): eps at h = 2 pi a / ln(1 + 2 M / eps). Nodes beyond K h >= _TRUNCATION omit at most eps."""
    with np.errstate(divide="ignore"):
        strip = np.minimum(np.pi / (2.0 * np.sqrt(variance)), _WIDEST_STRIP)
    step = 2.0 * np.pi * strip / np.log1p(2.0 * np.exp(0.5 * strip * strip) / _EPSILON)
    return step, np.ceil(_TRUNCATION / step).astype(np.int64)


def normal_expectation(function: Callable[[F64Array], F64Array], mean: F64Array, variance: F64Array) -> F64Array:
    """E f(mean + sqrt(variance) Z) per entry [functions, entries] by ``_trapezoid_rule``, to eps relative to |f|'s bound on its
    strip: 1 for sigmoid and its derivative, |Re eta| + log 2 + pi / 2 for log(1 + e^eta). Entries go in order of their node
    count, so the work is the total count and the memory is linear in the entries."""
    step, half_width = _trapezoid_rule(variance)
    order = np.argsort(half_width, kind="stable")
    half_width, step, center, spread = half_width[order], step[order], mean[order], np.sqrt(variance[order])
    total = step * _INVERSE_ROOT_TWO_PI * function(center)
    for node in range(1, int(half_width[-1]) + 1 if half_width.size else 0):
        active = slice(int(np.searchsorted(half_width, node)), None)
        offset = node * step[active]
        weight = step[active] * _INVERSE_ROOT_TWO_PI * np.exp(-0.5 * offset * offset)
        shift = spread[active] * offset
        total[:, active] += weight * (function(center[active] + shift) + function(center[active] - shift))
    result = np.empty_like(total)
    result[:, order] = total
    return result


_LOGISTIC_STEP = math.pi**2 / math.log1p(2.0 * (2.0 * math.sqrt(math.e)) / _EPSILON)
_LOGISTIC_HALF_WIDTH = math.ceil(2.0 * math.log(2.0 / _EPSILON) / _LOGISTIC_STEP)
_FARTHEST_NORMAL = 2.0 * math.sqrt(2.0 * math.log(1.0 / float(np.finfo(np.float64).tiny)))
"""The standard deviation s past which e^(-s^2 / 8) is below every normal double (``_wide_expectations``)."""


def _wide_expectations(mean: F64Array, spread: F64Array) -> F64Array:
    """``logistic_expectations`` at standard deviations ``spread`` of at least pi / 2, by as many nodes whatever they are.

    Sigmoid is the distribution function of a logistic U, so with t = (m - U) / s, over U's law,

        E sigmoid(eta) = E Phi(t),   E sigmoid'(eta) = E phi(t) / s,   E log(1 + e^eta) = s E [t Phi(t) + phi(t)].

    The trapezoid rule runs over U, with the strip |Im u| <= a = pi / 2, half way to the poles of its density as in ``_trapezoid_rule``.
    There |sigmoid'(u)| = 1 / (2 cosh Re u) is at most twice its value on the real line, and the normal factors grow by at most
    e^(a^2 / (2 s^2)) <= sqrt(e), so the step 2 pi a / ln(1 + 4 sqrt(e) / eps) errs by eps of each expectation. The mass past u is
    2 e^-u. In E sigmoid' it counts up to e^(u |m| / s^2) times as much as at zero, so twice the range that leaves eps is enough for
    |m| <= s^2 / 2. Farther out E sigmoid' is below e^(-s^2 / 8) and comes out too small."""

    def terms(node: float) -> F64Array:
        t = (mean - node) / spread
        below, at = ndtr(t), _INVERSE_ROOT_TWO_PI * np.exp(-0.5 * t * t)
        return _LOGISTIC_STEP * expit(node) * expit(-node) * np.stack([below, at / spread, spread * (t * below + at)])

    return sum(terms(node) for node in _LOGISTIC_STEP * np.arange(-_LOGISTIC_HALF_WIDTH, _LOGISTIC_HALF_WIDTH + 1))


def logistic_expectations(mean: F64Array, variance: F64Array) -> F64Array:
    """E sigmoid, E sigmoid' and E log(1 + e^eta) for eta ~ N(``mean``, ``variance``) [3, entries], in a bounded number of nodes
    per entry whatever its variance.

    The nodes of ``normal_expectation`` grow with the predictor's standard deviation: ``_wide_expectations`` takes over where it has
    fewer, unless the mean lies past s^2 / 2 and s is not past ``_FARTHEST_NORMAL``."""
    center, square = np.asarray(mean, dtype=np.float64), np.asarray(variance, dtype=np.float64)
    spread = np.sqrt(square)
    # The count itself is only formed up to the farthest standard deviation: beyond any integer's range it would wrap.
    fewer = _trapezoid_rule(np.minimum(square, _FARTHEST_NORMAL**2))[1] > _LOGISTIC_HALF_WIDTH
    wide = fewer & ((np.abs(center) <= 0.5 * square) | (spread > _FARTHEST_NORMAL))
    # The wide entries stand in at variance 0, a few nodes each, and get their own values after it.
    values = normal_expectation(_logistic_terms, center, np.where(wide, 0.0, square))
    values[:, wide] = _wide_expectations(center[wide], spread[wide])
    # The nodes' weights add up to 1 only to their rounding, and no chance is above 1.
    values[0] = np.minimum(values[0], 1.0)
    return values


def posterior_predictive_probability(
    linear_predictor: F64Array,
    predictor_variance: F64Array,
    intercept_shift: float,
) -> F64Array:
    """P(y = 1) = E[sigmoid(eta + c + sqrt(v) Z)] (``logistic_expectations``)."""
    eta = np.asarray(linear_predictor, dtype=np.float64) + float(intercept_shift)
    variance = np.asarray(predictor_variance, dtype=np.float64)
    if eta.shape != variance.shape:
        raise ValueError("linear_predictor and predictor_variance must have the same shape.")
    if not np.all(np.isfinite(variance)) or np.any(variance < 0.0):
        raise ValueError("predictor_variance must be finite and non-negative.")
    probability = logistic_expectations(eta.ravel(), variance.ravel())[0]
    if not np.all(np.isfinite(probability)):
        raise ValueError("the posterior predictive is not finite: the linear predictor holds NaN.")
    return probability.reshape(eta.shape)


def predictive_intercept_shift(
    linear_predictor: F64Array,
    predictor_variance: F64Array,
    targets: F64Array,
) -> float:
    """The shift c with mean_i P(y_i = 1) = prevalence on the given training samples: unique, since the mean rises strictly
    with c from 0 to 1. A fixed subsample of the training set estimates it."""
    outcome = np.asarray(targets, dtype=np.float64)
    if not np.all((outcome == 0.0) | (outcome == 1.0)):
        raise ValueError("targets must be 0/1.")
    prevalence = float(np.mean(outcome))
    if not 0.0 < prevalence < 1.0:
        raise ValueError("the training targets need both cases and controls.")

    def excess(shift: float) -> float:
        return float(np.mean(posterior_predictive_probability(linear_predictor, predictor_variance, shift))) - prevalence

    # sigmoid' <= 1/4, so a shift resolved to 4 eps min(p, 1 - p) leaves the mean predictive
    # within fp64 resolution of the prevalence; rtol is the smallest brentq accepts.
    eps = float(np.finfo(np.float64).eps)
    lower, upper = -1.0, 1.0
    while excess(lower) > 0.0:
        lower *= 2.0
    while excess(upper) < 0.0:
        upper *= 2.0
    return float(brentq(excess, lower, upper, xtol=4.0 * eps * min(prevalence, 1.0 - prevalence), rtol=4.0 * eps))


def _logistic_terms(eta: F64Array) -> F64Array:
    """sigmoid(eta), sigmoid'(eta) and log(1 + e^eta), each to full relative precision."""
    decay = np.exp(-np.abs(eta))
    upper = 1.0 / (1.0 + decay)
    return np.stack([np.where(eta > 0.0, upper, decay * upper), decay * upper * upper, np.maximum(eta, 0.0) + np.log1p(decay)])


def covariate_evidence(weights: F64Array, covariates: F64Array) -> float:
    """k/2 log(2 pi) - 1/2 log pdet(C'WC) on the rows with weight, over the numerical column space of W^1/2 C
    (``column_space``), from its R factor, whose condition number is not squared."""
    weight = np.asarray(weights, dtype=np.float64)
    rows = weight > 0.0
    design = np.sqrt(weight[rows])[:, None] * np.asarray(covariates, dtype=np.float64)[rows]
    singular = column_space(np.linalg.qr(design, mode="r"), design.shape[0])[1]
    return 0.5 * singular.size * float(np.log(2.0 * np.pi)) - float(np.sum(np.log(singular)))


@dataclass(frozen=True)
class BernoulliSites(Apart):
    """One binary model's quadratic sites a_i + b_i eta - omega_i eta^2 / 2 (module docstring): ``intercept`` a,
    ``pull`` b and ``weights`` omega (n,), all 0 off the ``training`` rows, where ``labels`` are read nowhere."""

    labels: F64Array
    training: BoolArray
    weights: F64Array
    pull: F64Array
    intercept: F64Array
    key: bytes = field(init=False, compare=False)

    def __post_init__(self) -> None:
        if not all(np.all(np.isfinite(values)) for values in (self.weights, self.pull, self.intercept)):
            raise FloatingPointError("a binary model's sites are not finite: its linear predictor diverged.")
        # Names the weighted metric and its response for every cache that holds one.
        object.__setattr__(self, "key", hashlib.sha256(self.training.tobytes() + self.weights.tobytes() + self.pull.tobytes()).digest())

    @classmethod
    def at(cls, labels: F64Array, training: BoolArray, mean: F64Array, variance: F64Array) -> "BernoulliSites":
        """The sites at the predictor moments ``mean`` and ``variance`` (n,)."""
        outcome, center, spread = (np.where(training, values, 0.0) for values in (labels, mean, variance))
        if not (np.all(np.isfinite(center)) and np.all(np.isfinite(spread))):
            raise FloatingPointError("a binary model's linear predictor is not finite.")
        # At the chance of the label a person doesn't have. For a case far above 0 it is the small one, and 1 less the other would be all
        # rounding beside a weight that is smaller still, so the response pull / weight could be anything.
        away = np.where(outcome > 0.0, -1.0, 1.0)
        miss, weights, loss = np.where(training, logistic_expectations(away * center, spread), 0.0)
        pull = weights * center - away * miss
        intercept = 0.5 * weights * (center * center + spread) - pull * center - loss
        return cls(outcome, training, weights, pull, intercept)

    @classmethod
    def below(cls, labels: F64Array, training: BoolArray, mean: F64Array, variance: F64Array) -> "BernoulliSites":
        """The best sites that lie below the log likelihood at every eta, at the predictor moments ``mean`` and ``variance`` (n,)
        (Jaakkola and Jordan 2000): with xi^2 = m^2 + s,

            log p(y | eta) >= (y - 1/2) eta - omega eta^2 / 2 + a,   omega = tanh(xi / 2) / (2 xi).

        A solve at them ends no lower in L than it began in their own objective, whatever the prior."""
        outcome, center, spread = (np.where(training, values, 0.0) for values in (labels, mean, variance))
        xi = np.sqrt(center * center + spread)
        # tanh(xi / 2) / (2 xi) goes to 1 / 4 at xi = 0.
        weights = np.divide(np.tanh(0.5 * xi), 2.0 * xi, out=np.full_like(xi, 0.5**2), where=xi > 0.0)
        intercept = 0.5 * weights * xi * xi - np.logaddexp(0.5 * xi, -0.5 * xi)
        return cls(outcome, training, *(np.where(training, values, 0.0) for values in (weights, outcome - 0.5, intercept)))

    @classmethod
    def start(cls, labels: F64Array, training: BoolArray | None = None) -> "BernoulliSites":
        """The bound ``below`` where everybody's risk is the training prevalence p: it touches the log likelihood there, with its slope.

        Every weight is the same, (p - 1/2) / logit p, so the start is the unweighted Gaussian problem with response (y - 1/2) / omega,
        where Stage 0's unweighted statistics are exact. The likelihood's own curvature there, p (1 - p), bounds nothing: with few cases it is
        far smaller, a variant that one case alone carries has a z of 1 / sqrt(p) under it, and 1 / (2 p) nats where one yes is
        worth at most log(1 / p). The first solve, which no earlier one checks, then went to effects without limit."""
        values = np.asarray(labels, dtype=np.float64)
        mask = np.ones(values.shape[0], dtype=bool) if training is None else np.asarray(training, dtype=bool)
        if not np.all((values[mask] == 0.0) | (values[mask] == 1.0)):
            raise ValueError("a binary model's training labels must be 0 or 1.")
        return cls.below(values, mask, np.full(values.shape[0], float(logit(training_prevalence(values[mask])))), np.zeros(values.shape[0]))

    @property
    def response(self) -> F64Array:
        """z_i = b_i / omega_i on the training rows, 0 elsewhere, where every training row has weight."""
        return np.divide(self.pull, self.weights, out=np.zeros_like(self.pull), where=self.training)

    def constant(self) -> float:
        """The quadratic objective less its weighted Gaussian value E[-||W^1/2 (z - eta)||^2 / 2]: sum_i a_i + b_i^2 / (2 omega_i)."""
        return float(np.sum(self.intercept + 0.5 * self.pull * self.response))

    def constant_size(self) -> float:
        """The sum of the constant's terms' magnitudes, for the objective's rounding bound."""
        return float(np.sum(np.abs(self.intercept) + 0.5 * self.pull * self.response))

    def rounding(self) -> float:
        """The constant's rounding bound: without bound where a row has no weight, as a predictor some 745 from zero leaves none."""
        if not np.all(self.weights[self.training] > 0.0):
            return np.inf
        return (self.labels.shape[0] + 1) * _EPSILON * self.constant_size()

    def updated(self, mean: F64Array, variance: F64Array) -> tuple["BernoulliSites", F64Array, float]:
        """(the sites at these moments, l_i less this site's quadratic there, a bound on what the new sites can gain). The new
        objective's gradient differs by g_i = d(b_i - omega_i m_i) in the predictor's mean and d omega_i in its precision. Where q
        solves this one with at least the likelihood's precision, they gain at most sum_i g_i^2 / (2 omega_i), since X R^-1 X' <=
        W^-1, and, to second order, sum_i (d omega_i / omega_i)^2 omega_i s_i / 4."""
        rows = self.training
        new = BernoulliSites.at(self.labels, rows, mean, variance)
        center, spread = np.where(rows, mean, 0.0), np.where(rows, variance, 0.0)
        change = new.weights - self.weights
        slope = new.pull - self.pull - change * center
        correction = new.intercept - self.intercept + (new.pull - self.pull) * center - 0.5 * change * (center * center + spread)
        weights = new.weights[rows]
        if not np.all(weights > 0.0):
            return new, correction, np.inf
        pending = float(np.sum(0.5 * slope[rows] ** 2 / weights + 0.25 * change[rows] ** 2 / weights * spread[rows]))
        return new, correction, pending

    def toward(self, other: "BernoulliSites", correction: F64Array, length: float) -> "BernoulliSites":
        """The sites a fraction ``length`` of the way to ``other``, built at the moments where this one's quadratic falls
        short of l_i by ``correction``; its own equals l_i there, as ``other``'s does."""
        near, far = 1.0 - length, length
        return BernoulliSites(
            self.labels, self.training, near * self.weights + far * other.weights, near * self.pull + far * other.pull,
            near * (self.intercept + correction) + far * other.intercept,
        )


class _Base(NamedTuple):
    """Where a step of the sites begins: the solver's own ``state``, the sites it solved with ``remaining`` still to gain, their objective's
    ``value``, q's predictor moments, and the whole step's sites with L less the quadratic there and their gain (``BernoulliSites.updated``)."""

    state: Any
    sites: BernoulliSites
    remaining: float
    value: float
    mean: F64Array
    variance: F64Array
    proposal: BernoulliSites
    correction: F64Array
    gain: float


@dataclass
class SiteAscent:
    """The site updates of one solve (module docstring), for a solver that ends early and can put back an earlier state. ``bound`` is L at
    the last accepted solution, ``pending`` an estimate of the gain left there, and ``start`` the objective of the sites last returned
    where their solve begins.

    **Length.** A step of length t takes q to q', the predictor's mean by d, L up by D and the quadratic of the step's sites by P. In the means and
    second moments of the effects that quadratic is its linear part at q less |W^1/2 d|^2 / 2 + KL(q' || q), which is never negative: the size of
    the move. The linear part is t S + u, S what the new sites add to the old ones' and u what the old ones' has left where the solver
    stopped early; L's is S + u. So L falls short of its own by c = (S + u - D) / (t S + u - P) times that size, and the next length is 1 / c, at most
    one (a longer one could leave a weight negative). For an exact solver c is how many times as much as the quadratic L bends.

    **A solve's end** (``enough``). The way still to go in the quadratic is at most half the way made where at most a quarter of its gain is
    left; more sweeps would perfect sites that move next. A solve also ends where what is left is within the tolerance, and where
    the quadratic is so far above any L that the step overshoots however its solve ends. And it ends where the quadratic rises by more than
    the new sites' gain t^2 G and the old ones' rest r allow, (t G^1/2 + r^1/2)^2: q was at a saddle of the old one and is leaving, however short
    the step. Near by L rises that way too, far off it need not, so the sites move along.

    **A step that lowers L** is taken again, shorter. From a base that has more left than a quarter of what the shorter step
    can gain, no length need raise L: the old sites' quadratic rises there, not L. That base is solved on first.

    **The end.** A whole step gains (P + rest) / t^2 of the quadratic. L's own is 1 / c of that where c < 1, and each step takes only a share of
    what is left: of two steps in a row, how much less the second still found, D + rest, over the D that the first took. ``rate`` is what one leaves
    of it. It goes on from a trait's finished solve to its next, whose few steps may not show it. c and the share are measured along one
    direction, so ``pending`` can be below what is left. Where neither L nor the quadratic moved by more than rounding, nothing more can be found."""

    tolerance: float
    rate: float = 0.0
    bound: float = -np.inf
    pending: float = np.inf
    start: float = -np.inf
    _base: _Base | None = None
    _length: float = 1.0
    _curvature: float = 1.0
    _found: tuple[float, float] | None = None
    _wanted: float | None = None

    def enough(self, value: float, remaining: float, rounding: float, ceiling: float) -> bool:
        """Whether a solve at the sites last returned may end, its objective at ``value`` with ``remaining`` still to gain. No L is above ``ceiling``."""
        if self._base is None or self._wanted is not None:
            return remaining <= max(self.tolerance if self._wanted is None else self._wanted, rounding)
        gained = max(value - self.bound, 0.0)
        return (
            remaining <= max(0.5**2 * gained, rounding)
            or (gained + remaining) / self._length**2 <= self.tolerance * self._slowest
            or gained > 2.0 * max(ceiling - self.bound, self.tolerance)
            or gained > (self._length * np.sqrt(self._base.gain) + np.sqrt(self._base.remaining)) ** 2 + rounding
        )

    @property
    def _slowest(self) -> float:
        """What a whole step takes, at least, of what is left."""
        return min(1.0, self._curvature) * (1.0 - self.rate)

    def advance(
        self, sites: BernoulliSites, value: float, rounding: float, moments: tuple[F64Array, F64Array], remaining: float,
        snapshot: Callable[[], Any], restore: Callable[[Any], None], resistance: Callable[[Any], float] | None,
    ) -> BernoulliSites | None:
        """The next sites to solve at, or None at the joint fixed point. The solver is at its solution for ``sites``: the
        quadratic objective ``value`` with its ``rounding``, ``remaining`` still to gain, and q's predictor ``moments``. Where the sites
        returned begin at an earlier state, ``restore`` has put it back. ``resistance(state)`` is, with the
        shift h, the mean m and x'Wx = w that each effect had at ``state`` and its move e since, the sum of (h - w m) e - w e^2 / 2: what KL(q || p) and the
        effects' variances take off u. None for an exact solver, which leaves no u."""
        proposal, correction, gain = sites.updated(*moments)
        bound = value + float(np.sum(correction))
        if not np.isfinite(bound):
            raise FloatingPointError("a binary model's objective is not finite.")
        base, again = self._base, self._wanted is not None
        self._wanted = None
        if base is None or again:
            # The first solution, or an earlier one solved on: L starts anew.
            gained, rise, whole = gain, 0.0, gain + remaining
        else:
            gained, rise = value - self.bound, bound - self.bound
            whole = (max(gained, 0.0) + remaining) / self._length**2
            self._curvature = self._bend(base, moments, gained, rise, rounding, resistance)
            if rise > 0.0:
                if self._found is not None:
                    self.rate = 1.0 - min((self._found[0] - rise - remaining) / self._found[1], 1.0)
                self._found = rise + remaining, rise
        settled = max(gained, abs(rise)) + remaining <= rounding < np.inf
        self.pending = rounding if settled else whole / self._slowest if self._slowest > 0.0 else np.inf
        if settled or self.pending <= self.tolerance and rise >= -rounding:
            self.bound = bound
            return None
        if base is None or again or rise > 0.0:
            if not again:
                self._length = 1.0 / max(1.0, self._curvature)
            if proposal.rounding() > max(self.tolerance, 2.0 * sites.rounding()):
                # The full step's objective has no digits left for the tolerance. Half of one leaves every weight at least half of what it was.
                self._length = min(self._length, 0.5)
            self.bound = self.start = bound
            self._base = _Base(snapshot(), sites, remaining, value, *moments, proposal, correction, gain)
            return sites.toward(proposal, correction, self._length)
        self._length, self._found = min(1.0 / max(1.0, self._curvature), 0.5 * self._length), None
        if not self._length > _EPSILON:
            raise FloatingPointError("no length of a binary model's site update raises its objective.")
        restore(base.state)
        wanted = 0.5**2 * self._length**2 * whole
        if base.remaining > max(wanted, rounding):
            self._wanted, self.start = wanted, base.value
            return base.sites
        self.start = self.bound
        return base.sites.toward(base.proposal, base.correction, self._length)

    def _bend(
        self, base: _Base, moments: tuple[F64Array, F64Array], gained: float, rise: float, rounding: float, resistance: Callable[[Any], float] | None,
    ) -> float:
        """c of the step just solved."""
        moved, spread = moments[0] - base.mean, moments[1] - base.variance
        change = base.proposal.weights - base.sites.weights
        added = float((base.proposal.pull - base.sites.pull - change * base.mean) @ moved - 0.5 * change @ spread)
        left = 0.0 if resistance is None else float((base.sites.pull - base.sites.weights * base.mean) @ moved) - resistance(base.state)
        size = self._length * added + left - gained
        if size > rounding:
            return (added + left - rise) / size
        return 1.0 if rise > 0.0 else 2.0 / self._length


class GaussianStep(NamedTuple):
    """A weighted Gaussian solve at fixed sites: q's predictor moments (n,), the Gaussian value
    E_q[-||W^1/2 (z - eta)||^2 / 2] - KL(q(beta) || p(beta)) + H(q(alpha | beta)), its rounding, and the solver's own result."""

    mean: F64Array
    variance: F64Array
    value: float
    rounding: float
    detail: Any


def bernoulli_ascent(step: Callable[[BernoulliSites], GaussianStep], sites: BernoulliSites, tolerance: float) -> tuple[BernoulliSites, GaussianStep, SiteAscent]:
    """The joint fixed point of a solver that maximizes exactly at fixed sites: (its sites, its last step, the ascent)."""
    ascent = SiteAscent(tolerance)
    while True:
        state = step(sites)
        rounding = state.rounding + sites.rounding()
        following = ascent.advance(
            sites, state.value + sites.constant(), rounding, (state.mean, state.variance), 0.0, lambda: None, lambda _state: None, None,
        )
        if following is None:
            return sites, state, ascent
        sites = following


def fit_binary_covariates(covariates: F64Array, labels: F64Array, tolerance: float) -> tuple[GaussianStep, SiteAscent]:
    """The null genetic model: q(alpha) = N((C'WC)^+ C'W z, (C'WC)^+) at its joint fixed point with the sites, after the
    separation check. The step's ``detail`` is q(alpha)'s mean and covariance."""
    design = np.asarray(covariates, dtype=np.float64)
    assert_no_separation(design, labels)

    def step(sites: BernoulliSites) -> GaussianStep:
        root = np.sqrt(sites.weights)
        left, singular, right = column_space(root[:, None] * design)
        inverse = right / singular
        target = root * sites.response
        alpha = inverse @ (left.T @ target)
        residual = target - root * (design @ alpha)
        square = float(residual @ residual)
        return GaussianStep(
            design @ alpha, np.sum((design @ inverse) ** 2, axis=1), -0.5 * square + covariate_evidence(sites.weights, design),
            design.shape[0] * _EPSILON * square, (alpha, inverse @ inverse.T),
        )

    _sites, state, ascent = bernoulli_ascent(step, BernoulliSites.start(labels), tolerance)
    return state, ascent


LARGEST_LOG_ODDS = math.log(1.0 / _EPSILON)
"""An effect on the log odds that decides an outcome as surely as any larger one: 1 - sigmoid of it is float64's resolution of 1."""


def training_prevalence(labels: F64Array) -> float:
    prevalence = float(np.mean(np.asarray(labels, dtype=np.float64)))
    if not 0.0 < prevalence < 1.0:
        raise ValueError("a binary model's training labels need both cases and controls.")
    return prevalence


@dataclass(frozen=True)
class BinaryComponent:
    """One component of a binary model's mixture in its own metric W, the ``weights`` of the people at its final sites. Given effects b
    the covariates' mean is ``anchor`` - (C'WC)^+ C'W X b, with ``anchor`` (C'WC)^+ C'W z and ``covariance`` (C'WC)^+; ``alpha`` is
    that mean at the component's own effects, and the predictor moments are on the training rows, with their labels. Nothing here is as
    long as the records."""

    alpha: F64Array
    anchor: F64Array
    weights: F64Array
    covariance: F64Array
    predictor_mean: F64Array
    predictor_variance: F64Array
    labels: F64Array


def mixture_covariates(
    components: Sequence[BinaryComponent], weights: F64Array, chosen: I64Array, loaded: F64Array,
) -> tuple[F64Array, F64Array, F64Array, float]:
    """A binary mixture's covariate terms and predictive shift: alpha's mean, each draw's anchor_c - ``loaded[:, k]`` for the
    component c = ``chosen[k]`` it came from (``loaded[:, k]`` = (C'WC)^+ C'W X b in its metric), the within-component covariance's mean
    (the spread between components is the draws'), and the intercept shift that puts the mean predictive over the
    training rows at their prevalence under the mixture's predictor moments."""

    def average(name: str) -> F64Array:
        return np.tensordot(weights, np.array([getattr(component, name) for component in components]), axes=1)

    draws = np.array([component.anchor for component in components])[chosen].T - loaded
    mean = average("predictor_mean")
    between = np.tensordot(weights, (np.array([component.predictor_mean for component in components]) - mean) ** 2, axes=1)
    shift = predictive_intercept_shift(mean, average("predictor_variance") + between, components[0].labels)
    return average("alpha"), draws, average("covariance"), shift
