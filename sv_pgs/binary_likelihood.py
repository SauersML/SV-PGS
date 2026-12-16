"""Binary traits: the Bernoulli likelihood under a Gaussian linear predictor, its variational objective, and calibration.

**Model.** Labels y_i in {0, 1} on the training rows, eta_i = c_i'alpha + x_i'beta (the covariates alpha under a flat
prior, the effects beta under the learned prior), P(y_i = 1 | eta_i) = sigmoid(eta_i).

**Objective.** With m_i and s_i the mean and variance of eta_i under q(alpha, beta),

    L(q) = sum_i l_i(m_i, s_i) - KL(q(beta) || p(beta)) + H(q(alpha | beta)),
    l_i(m, s) = E log p(y_i | eta) = y_i m - E log(1 + e^eta),   eta ~ N(m, s),

by the trapezoid rule of ``normal_expectation``. It is the evidence lower bound where eta_i is Gaussian
under q, as it is for a Gaussian q and, by the central limit theorem, for a product over many small effects; one
dominant non-Gaussian effect makes it an approximation. The predictive P(y_i = 1) = E sigmoid(eta_i) uses the same law.

**Sites.** dl/dm = y - E sigmoid(eta) and dl/ds = -E sigmoid'(eta) / 2, so with

    omega_i = E sigmoid'(eta_i),   b_i = y_i - E sigmoid(eta_i) + omega_i m_i,

the quadratic b_i eta - omega_i eta^2 / 2 + a_i, a_i chosen to equal l_i at (m_i, s_i), has l_i's gradient in both
moments there. A q that maximizes the quadratic objective built at itself is therefore stationary for L. At fixed sites
that objective is a weighted Gaussian regression with weights omega, response z = b / omega and known unit noise, so
every Gaussian solver of this package serves it unchanged, on W^1/2 X and W^1/2 z with the covariates projected in the
metric W = diag(omega).

**Ascent** (``SiteAscent``). Solving at the current sites and rebuilding them there is a natural-gradient step on L of
length one. The quadratic is not a bound, so the step can overshoot: L is evaluated at every solve, and a step that
lowers it is retaken, shorter, from where it began. Fixed points are L's own whatever the lengths taken.

**With C** (``evidence``). The quadratic objective at q plus C stands for the log evidence of these sites under one Gaussian for all
effects, whose slopes in b_i and -omega_i / 2 are that Gaussian's E eta_i and E eta_i^2. So its predictor moments are

    M_i = m_i + a_i,   a_i = dC / db_i,        S_i = s_i - 2 dC / d omega_i - 2 a_i m_i - a_i^2,

C's slopes taken along q's fixed points, and the ascent is the one above at M and S: L = value + sum_i [l_i - site_i](M_i, S_i). Along a
change D of the sites (b, -omega / 2) towards those at M and S its slope is D'H D, H the value's second derivative in them: not negative
where the value is convex, as a log evidence is. At its end L is stationary in every site. C takes a person's genotypes for typical ones,
so S_i can come out below 0, where l_i continues along its slope in s: l_i(m, s) = l_i(m, 0) - sigmoid'(m) s / 2, whose slope in m has
-sigmoid''(m) s / 2 besides. C is of first order in what a solve leaves of q, so L is known less well than without it (``SiteAscent``).

**The covariates.** Given beta, q(alpha | beta) = N((C'WC)^+ C'W (z - X beta), (C'WC)^+), which profiling alpha by the
projector H of W^1/2 C does, and the covariates add k/2 log(2 pi) - 1/2 log pdet(C'WC) (``covariate_evidence``, k the
rank) to the projected Gaussian value. A flat prior needs labels that no direction of the covariates (quasi-)separates
(``assert_no_separation``), or the posterior is improper.

**Deployment prevalence.** Sampling that depends on y alone keeps every logistic slope and moves the intercept by
log(s_1 / s_0) for the sampling fractions s_y (Anderson 1972, Biometrika 59:19; Prentice and Pyke 1979, Biometrika
66:403), so a model fitted at sample prevalence p serves a population of prevalence K after adding
``ascertainment_offset(p, K)`` = logit(K) - logit(p). K must be the prevalence of the same outcome over the same horizon.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Callable, NamedTuple, Sequence

import numpy as np
from scipy import stats
from scipy.optimize import brentq, linprog
from scipy.special import expit, logit

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.column_space import column_space

_EPSILON = float(np.finfo(np.float64).eps)
_INVERSE_ROOT_TWO_PI = 1.0 / math.sqrt(2.0 * math.pi)


class SeparatedLabels(ValueError):
    """The covariates alone (quasi-)separate the labels, so the flat-prior posterior is improper."""


def assert_no_separation(covariates: F64Array, labels: F64Array) -> None:
    """Raise ``SeparatedLabels`` if some direction a with C a != 0 has (2 y_i - 1) c_i'a >= 0 for every sample.

    A linear program maximizes sum_i (2 y_i - 1) q_i'a over the unit box, Q an orthonormal basis of C's columns
    (separation depends on their span alone, and the solver's tolerances are absolute). The solver lets each
    constraint fail by its feasibility tolerance t, which by duality raises the maximum by at most t sum_i lambda_i,
    lambda the constraints' multipliers; a maximum above that and the sum's rounding is a true separation."""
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
    """Step h and half-width K (nodes k h for |k| <= K) of the trapezoid rule for E[sigmoid(eta + sqrt(v) Z)].

    In z the integrand f(z) = sigmoid(eta + sqrt(v) z) phi(z) is analytic in |Im z| < pi / sqrt(v), since
    sigmoid's poles sit at Im w = +-pi. On |Im z| <= a with a <= pi / (2 sqrt(v)), Re e^-w >= 0 gives
    |sigmoid| <= 1, and the integral of |phi(x + i y)| over x is e^(y^2/2), so M = e^(a^2/2). The infinite
    trapezoid sum with step h then errs by at most 2 M / (e^(2 pi a / h) - 1) (Trefethen and Weideman 2014,
    Theorem 5.1), which is eps at h = 2 pi a / ln(1 + 2 e^(a^2/2) / eps). The strip is
    a = min(pi / (2 sqrt(v)), _WIDEST_STRIP). Every omitted node k > K has h phi(k h) below the integral
    of phi over the step before it, and sigmoid <= 1, so the nodes beyond K h >= _TRUNCATION omit at most
    eps. The result is within 2 eps plus the rounding of its sum of the exact predictive.
    """
    with np.errstate(divide="ignore"):
        strip = np.minimum(np.pi / (2.0 * np.sqrt(variance)), _WIDEST_STRIP)
    step = 2.0 * np.pi * strip / np.log1p(2.0 * np.exp(0.5 * strip * strip) / _EPSILON)
    return step, np.ceil(_TRUNCATION / step).astype(np.int64)


def normal_expectation(function: Callable[[F64Array], F64Array], mean: F64Array, variance: F64Array) -> F64Array:
    """E f(mean + sqrt(variance) Z) per entry [functions, entries], ``function`` mapping an array of entries to its
    values [functions, entries], by the a-priori trapezoid rule of ``_trapezoid_rule``.

    The rule's error is eps relative to |f|'s bound on its strip: 1 for sigmoid and its derivative, and
    |Re eta| + log 2 + pi / 2 for log(1 + e^eta). Entries are processed in order of their node count, so the work is
    the total node count and the memory is linear in the entries whatever their variances."""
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


def posterior_predictive_probability(
    linear_predictor: F64Array,
    predictor_variance: F64Array,
    intercept_shift: float,
) -> F64Array:
    """P(y = 1) = E[sigmoid(eta + c + sqrt(v) Z)] (``normal_expectation``)."""
    eta = np.asarray(linear_predictor, dtype=np.float64) + float(intercept_shift)
    variance = np.asarray(predictor_variance, dtype=np.float64)
    if eta.shape != variance.shape:
        raise ValueError("linear_predictor and predictor_variance must have the same shape.")
    if not np.all(np.isfinite(variance)) or np.any(variance < 0.0):
        raise ValueError("predictor_variance must be finite and non-negative.")
    probability = normal_expectation(lambda values: expit(values)[None], eta.ravel(), variance.ravel())[0]
    if not np.all(np.isfinite(probability)):
        raise ValueError("the posterior predictive is not finite: the linear predictor holds NaN.")
    return probability.reshape(eta.shape)


def predictive_intercept_shift(
    linear_predictor: F64Array,
    predictor_variance: F64Array,
    targets: F64Array,
) -> float:
    """The shift c with mean_i P(y_i = 1) = prevalence on the given training samples.

    The mean predictive rises strictly with c from 0 to 1, so the root is unique;
    any fixed subsample of the training set estimates c with an error that shrinks
    with its size.
    """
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
class BernoulliSites:
    """One binary model's quadratic sites a_i + b_i eta - omega_i eta^2 / 2 (module docstring): ``intercept`` a,
    ``pull`` b and ``weights`` omega (n,), all 0 off the ``training`` rows, where ``labels`` are read nowhere."""

    labels: F64Array
    training: BoolArray
    weights: F64Array
    pull: F64Array
    intercept: F64Array
    key: bytes = field(init=False, compare=False)

    def __post_init__(self) -> None:
        if not np.all(self.weights[self.training] > 0.0) or not np.all(np.isfinite(self.pull)) or not np.all(np.isfinite(self.intercept)):
            raise FloatingPointError("a binary model's sites are not finite with positive weights: its linear predictor diverged.")
        # Names the weighted metric and its response for every cache that holds one.
        object.__setattr__(self, "key", hashlib.sha256(self.training.tobytes() + self.weights.tobytes() + self.pull.tobytes()).digest())

    @classmethod
    def at(cls, labels: F64Array, training: BoolArray, mean: F64Array, variance: F64Array) -> "BernoulliSites":
        """The sites at the predictor moments ``mean`` and ``variance`` (n,)."""
        outcome, center, spread = (np.where(training, values, 0.0) for values in (labels, mean, np.maximum(variance, 0.0)))
        below = np.where(training, np.minimum(variance, 0.0), 0.0)
        chance, weights, softplus = np.where(training, normal_expectation(_logistic_terms, center, spread), 0.0)
        pull = outcome - chance - 0.5 * weights * (1.0 - 2.0 * chance) * below + weights * center
        intercept = outcome * center - softplus - pull * center + 0.5 * weights * (center * center + spread)
        return cls(outcome, training, weights, pull, intercept)

    @classmethod
    def start(cls, labels: F64Array, training: BoolArray | None = None) -> "BernoulliSites":
        """The sites at the training prevalence p: every weight p (1 - p), so the start is the unweighted Gaussian problem
        with response logit(p) + (y - p) / (p (1 - p)), where Stage 0's unweighted statistics are exact."""
        values = np.asarray(labels, dtype=np.float64)
        mask = np.ones(values.shape[0], dtype=bool) if training is None else np.asarray(training, dtype=bool)
        if not np.all((values[mask] == 0.0) | (values[mask] == 1.0)):
            raise ValueError("a binary model's training labels must be 0 or 1.")
        null = np.full(values.shape[0], float(logit(training_prevalence(values[mask]))))
        return cls.at(values, mask, null, np.zeros(values.shape[0]))

    @property
    def response(self) -> F64Array:
        """z_i = b_i / omega_i on the training rows, 0 elsewhere."""
        return np.divide(self.pull, self.weights, out=np.zeros_like(self.pull), where=self.training)

    def constant(self) -> float:
        """The quadratic objective less its weighted Gaussian value E[-||W^1/2 (z - eta)||^2 / 2]: sum_i a_i + b_i^2 / (2 omega_i)."""
        return float(np.sum(self.intercept + 0.5 * self.pull * self.response))

    def constant_size(self) -> float:
        """The sum of the constant's terms' magnitudes, for the objective's rounding bound."""
        return float(np.sum(np.abs(self.intercept) + 0.5 * self.pull * self.response))

    def updated(self, mean: F64Array, variance: F64Array) -> tuple["BernoulliSites", F64Array, float]:
        """(the sites at these moments, l_i less this site's quadratic there, a bound on what the new sites can gain).

        The new quadratic objective differs from this one in its gradient, g_i = d(b_i - omega_i m_i) in the predictor's
        mean and d omega_i in its precision. Where q solves this one and its conditional precision is at least the
        likelihood's, the first gains at most sum_i g_i^2 / (2 omega_i), since X R^-1 X' <= W^-1, and the second at most
        sum_i (d omega_i / omega_i)^2 omega_i s_i / 4 to second order, by the same inequality."""
        rows = self.training
        new = BernoulliSites.at(self.labels, rows, mean, variance)
        center, spread = np.where(rows, mean, 0.0), np.where(rows, variance, 0.0)
        change = new.weights - self.weights
        slope = new.pull - self.pull - change * center
        correction = new.intercept - self.intercept + (new.pull - self.pull) * center - 0.5 * change * (center * center + spread)
        weights = new.weights[rows]
        pending = float(np.sum(0.5 * slope[rows] ** 2 / weights + 0.25 * change[rows] ** 2 / weights * np.maximum(spread[rows], 0.0)))
        return new, correction, pending

    def toward(self, other: "BernoulliSites", correction: F64Array, length: float) -> "BernoulliSites":
        """The sites a fraction ``length`` of the way to ``other``, built at the moments where this one's quadratic falls
        short of l_i by ``correction``; its own equals l_i there, as ``other``'s does."""
        near, far = 1.0 - length, length
        return BernoulliSites(
            self.labels, self.training, near * self.weights + far * other.weights, near * self.pull + far * other.pull,
            near * (self.intercept + correction) + far * other.intercept,
        )


@dataclass
class SiteAscent:
    """The site updates of one solve (module docstring), for any solver that can put back an earlier state.

    ``bound`` is L at the last accepted solution and ``pending`` an estimate of the gain left there.

    **The curvature.** Interpolated sites have the fraction t of L's gradient where the step starts, so a step of length
    t whose quadratic objective ends P higher has slope 2 P / t in L. The parabola with that slope and L's realized rise
    D bends c = 2 / t - D / P times as much as the sites' quadratic. Its vertex, the next step's length, is 1 / c, at
    most one (a longer step could leave a weight negative). The full step's quadratic gain, at most the smaller of the
    new sites' bound (``BernoulliSites.updated``) and P / t^2, is 1 / c of L's own: where L bends less than its sites,
    as under a wide prior on nearly separated labels, many updates of that size are still to come. c is measured along the
    last step, and L can bend less in other directions, so ``pending`` can be below what is left.

    **Rounding.** Where neither P nor D is above the value's ``rounding``, the value can't tell the two sites apart. The step
    stands and the length stays, but c was measured along another step, and what is left can lie where L bends far less. The
    new sites' bound g still tells: a step of length t leaves (1 - c t)^2 of it, so its fall from g_0 over m such steps gives
    c = (1 - (g / g_0)^(1 / 2m)) / t, and the smaller c counts. Once g no longer falls, the solves' errors hide the rate: the
    ascent ends, and ``pending`` is infinite."""

    tolerance: float
    bound: float = -np.inf
    pending: float = np.inf
    _taken: tuple[Any, BernoulliSites, BernoulliSites, F64Array] | None = None
    _length: float = 1.0
    _curvature: float = 1.0
    _gains: tuple[float, ...] = ()

    def advance(
        self, sites: BernoulliSites, value: float, rounding: float, moments: tuple[F64Array, F64Array], remaining: float,
        snapshot: Callable[[], Any], restore: Callable[[Any], None],
    ) -> BernoulliSites | None:
        """The next sites to solve at, or None at the joint fixed point. The solver is at its solution for ``sites``: the
        quadratic objective ``value`` with its ``rounding``, ``remaining`` still to gain, and q's predictor ``moments``.
        L starts at ``bound`` under the sites returned; after an overshoot ``restore`` has put back the state they began at."""
        proposal, correction, gain = sites.updated(*moments)
        bound = value + float(np.sum(correction))
        if not np.isfinite(bound):
            raise FloatingPointError("a binary model's objective is not finite.")
        predicted, rise = value - self.bound, bound - self.bound
        level = max(predicted, abs(rise)) <= rounding
        if self._taken is not None and not level:
            self._curvature = 2.0 / self._length - rise / max(predicted, rounding)
        curvature, stalled = self._curvature, False
        self._gains = (*self._gains, gain) if level else ()
        if len(self._gains) > 1:
            stalled = gain >= self._gains[-2]
            fall = (gain / self._gains[0]) ** (0.5 / (len(self._gains) - 1))
            curvature = 0.0 if stalled else min(curvature, (1.0 - fall) / self._length)
        self.pending = min(gain, max(predicted, rounding) / self._length**2) / min(1.0, curvature) if curvature > 0.0 else np.inf
        if stalled or (rise >= -rounding and remaining + self.pending <= self.tolerance):
            self.bound = bound
            return None
        self._length = 1.0 / max(1.0, self._curvature)
        if rise > 0.0 or level:
            self.bound, self._taken = bound, (snapshot(), sites, proposal, correction)
        elif self._taken is None or not self._length > _EPSILON:
            raise FloatingPointError("no length of a binary model's site update raises its objective.")
        else:
            restore(self._taken[0])
        _state, base, proposal, correction = self._taken
        return base.toward(proposal, correction, self._length)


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
        rounding = state.rounding + (sites.labels.shape[0] + 1) * _EPSILON * sites.constant_size()
        following = ascent.advance(
            sites, state.value + sites.constant(), rounding, (state.mean, state.variance), 0.0, lambda: None, lambda _state: None,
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


def ascertainment_offset(sample_prevalence: float, population_prevalence: float) -> float:
    """logit(K) - logit(p): the intercept's move from a case-control sample of prevalence p to a population of
    prevalence K (module docstring)."""
    sample, population = float(sample_prevalence), float(population_prevalence)
    if not (0.0 < sample < 1.0 and 0.0 < population < 1.0):
        raise ValueError("prevalences must lie strictly between 0 and 1.")
    return float(logit(population) - logit(sample))


def training_prevalence(labels: F64Array) -> float:
    prevalence = float(np.mean(np.asarray(labels, dtype=np.float64)))
    if not 0.0 < prevalence < 1.0:
        raise ValueError("a binary model's training labels need both cases and controls.")
    return prevalence


@dataclass(frozen=True)
class BinaryComponent:
    """One component of a binary model's mixture in its own metric W (its final sites). Given effects b the covariates'
    mean is ``anchor`` - ``loading`` b, (C'WC)^+ C'W z less (C'WC)^+ C'W X b, with ``covariance`` (C'WC)^+; ``alpha`` is
    that mean at the component's own effects, and the predictor moments are on the training rows, with their labels."""

    alpha: F64Array
    anchor: F64Array
    loading: F64Array
    covariance: F64Array
    predictor_mean: F64Array
    predictor_variance: F64Array
    labels: F64Array


def mixture_covariates(
    components: Sequence[BinaryComponent], weights: F64Array, chosen: I64Array, loaded: F64Array,
) -> tuple[F64Array, F64Array, F64Array, float]:
    """A binary mixture's covariate terms and predictive shift: alpha's mean, each draw's anchor_c - loading_c b for the
    component c = ``chosen[k]`` it came from (``loaded[:, k]`` = loading_c b), the within-component covariance's mean
    (the spread between components is the draws'), and the intercept shift that puts the mean predictive over the
    training rows at their prevalence under the mixture's predictor moments."""

    def average(name: str) -> F64Array:
        return np.tensordot(weights, np.array([getattr(component, name) for component in components]), axes=1)

    draws = np.array([component.anchor for component in components])[chosen].T - loaded
    mean = average("predictor_mean")
    between = np.tensordot(weights, (np.array([component.predictor_mean for component in components]) - mean) ** 2, axes=1)
    shift = predictive_intercept_shift(mean, average("predictor_variance") + between, components[0].labels)
    return average("alpha"), draws, average("covariance"), shift
