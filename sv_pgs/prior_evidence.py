"""V, the evidence of the prior's penalty weights with the coefficients integrated out, and its maximum over the weights.

Empirical Bayes. At fixed cavities, the evidence's dependence on the prior is
sum_j log Z_j. The coefficients x (eta_bar, the deviations,
theta) maximize it minus the penalties, by Newton on the observed Hessian
where it is negative definite and on its spectrum's magnitudes elsewhere (the
objective is not concave in log g). The penalty weights lambda maximize the
Laplace marginal likelihood of x,

    V(rho) = F(x_rho) + 1/2 log|S_rho|_+ - 1/2 log|-H(x_rho)| + 1/2 log|N'(-H(x_rho))N|,

with rho = log lambda, x_rho the penalized maximizer, H its observed Hessian
and N a basis of any directions no block penalizes (an annotation smooth's
linear part), which are
profiled as fixed effects: integrating them under a flat prior diverges
where the likelihood tends to a positive constant. Its gradient is exact:
dx/drho through the observed Hessian, and the change of H with x through the
third derivatives of log Z. Across the outer loop the curvature is the one
with the fixed point re-solved; at fixed cavities it is H.
"""

from __future__ import annotations

import functools
import time
import weakref
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Callable, Mapping

import numpy as np
from scipy.linalg import qr, solve_triangular

from sv_pgs._typing import F64Array, I64Array
from sv_pgs.fit_journal import recorded
from sv_pgs.line_integrals import _GAUSSIAN_INTEGRAL, _QUADPACK_RELATIVE_FLOOR, _data_value, _line_log_integrals, _lines
from sv_pgs.phase_timer import timing
from sv_pgs.prior_curvature import CurvatureCorrection, _Response, _response, _trace_gradient
from sv_pgs.progress import log
from sv_pgs.scale_mixture import _EPSILON, _HALF_PRECISION, ScaleMixturePrior, SmoothingBlock, _digest, _penalty_matrix, _penalty_value, class_log_density
from sv_pgs.tilted_laws import _PASSES_LEFT, _STEP_CACHE, Cavity, _Objective, _data_objective, _spend_pass


def _penalized(
    prior: ScaleMixturePrior, objective: _Objective, log_smoothing: F64Array, penalty: F64Array, cavity: Cavity, working_bytes: int, coefficients: F64Array
) -> tuple[float, F64Array, F64Array, _Response]:
    """The penalized objective, its gradient and Hessian in x, less the local model's term where the prior has an
    anchor (``_response``; ``penalty`` stays S alone), and that term."""
    mapping = prior.coefficient_map
    penalty_value, penalty_gradient = _penalty_value(prior, log_smoothing, coefficients)
    response = _response(prior, coefficients, cavity, working_bytes)
    hessian = mapping.T @ objective.hessian @ mapping - penalty
    if prior.anchor is not None:
        hessian = hessian - response.curvature
    return objective.value - penalty_value - response.value, mapping.T @ objective.gradient - penalty_gradient - response.gradient, hessian, response


def _determined(hessian: F64Array, response: _Response) -> F64Array:
    """The curvature in V's determinant, which also scales the lines: ``_penalized``'s -H with C's share alone of the response's. The rest of that, the
    metric of the moves, changes with x in a way no closed form here gives, so with it V's slope would be another function's. The lines are integrated over
    the whole response all the same."""
    return -hessian - (response.curvature - response.shared)


def _pulls(prior: ScaleMixturePrior, log_smoothing: F64Array, coefficients: F64Array) -> F64Array:
    """lambda_i S_i x, a column per weight: what a weight's rise pulls x by."""
    pulls = np.zeros((coefficients.shape[0], len(prior.smoothing_blocks)))
    for position, (block, log_weight) in enumerate(zip(prior.smoothing_blocks, log_smoothing)):
        pulls[block.coordinates, position] = float(np.exp(log_weight)) * (block.factor.T @ (block.factor @ coefficients[block.coordinates]))
    return pulls


def _answer(
    prior: ScaleMixturePrior, coefficients: F64Array, hessian: F64Array, inverse: F64Array, response: _Response, right: F64Array,
    cavity: Cavity, working_bytes: int, error: float,
) -> F64Array:
    """(-H)^-1 ``right`` at a maximum x, H the objective's whole second derivative. ``_penalized``'s ``hessian``, with minus its ``inverse``, holds the
    response's moves first order; what that leaves out along a direction comes from the response's gradients on both sides of x. Conjugate
    gradients in the known curvature's metric, from its own answer: at x_k nothing is left out, and one product shows it. It ends within ``error`` in
    that metric, or at half of double precision, or where the objective has no maximum along a direction."""
    answer = inverse @ right
    if prior.anchor is None:
        return answer
    length = float(np.cbrt(_EPSILON)) * (1.0 + float(np.linalg.norm(coefficients)))
    enough = max(error, _HALF_PRECISION * float(np.sqrt(max(right @ answer, 0.0))))

    def curved(direction: F64Array) -> F64Array:
        size = float(np.linalg.norm(direction))
        if not size > 0.0:
            return np.zeros_like(direction)
        ends = []
        for side in (1.0, -1.0):
            _spend_pass()
            ends.append(_response(prior, coefficients + side * length / size * direction, cavity, working_bytes).gradient)
        return -(hessian + response.curvature) @ direction + size * (ends[0] - ends[1]) / (2.0 * length)

    left = right - curved(answer)
    ahead = inverse @ left
    along, squared = ahead, float(left @ ahead)
    for _ in range(right.shape[0]):
        if not squared > enough**2:
            break
        image = curved(along)
        bend = float(along @ image)
        if not bend > 0.0:
            break
        answer = answer + squared / bend * along
        left = left - squared / bend * image
        ahead = inverse @ left
        squared, before = float(left @ ahead), squared
        along = ahead + squared / before * along
    return answer


def _resolved_spectrum(spectrum: tuple[F64Array, F64Array]) -> tuple[F64Array, F64Array]:
    """The spectrum with every eigenvalue within the eigendecomposition's rounding of zero (eps times the dimension
    times the largest magnitude) raised to that floor: such a direction is flat to double precision, neither an
    ascent to follow nor a negative curvature to leave by (on a weak-data verification case the smallest eigenvalue
    of -H sat at +-1e-14 and flipped sign between iterates, and the trust-region step walked 2-10 units along it)."""
    eigenvalues, eigenvectors = spectrum
    floor = _EPSILON * eigenvalues.shape[0] * max(float(np.max(np.abs(eigenvalues))), np.finfo(np.float64).tiny)
    return np.where(np.abs(eigenvalues) <= floor, floor, eigenvalues), eigenvectors


def _spectrum(negative_hessian: F64Array) -> tuple[F64Array, F64Array]:
    """-H's eigendecomposition (of its symmetric part), shared by every step taken at one point."""
    return np.linalg.eigh(0.5 * (negative_hessian + negative_hessian.T))


def _ascent_direction(negative_hessian: F64Array, gradient: F64Array, spectrum: tuple[F64Array, F64Array] | None = None) -> F64Array:
    """The Newton direction on -H with every eigenvalue replaced by its magnitude (an ascent direction where -H is indefinite).

    Eigenvalues below eps times the largest are raised to that floor, the rounding level of the spectrum.
    """
    eigenvalues, eigenvectors = _spectrum(negative_hessian) if spectrum is None else spectrum
    magnitudes = np.maximum(np.abs(eigenvalues), _EPSILON * float(np.max(np.abs(eigenvalues))))
    return eigenvectors @ ((eigenvectors.T @ gradient) / magnitudes)


def _first_radius(gradient: F64Array, spectrum: tuple[F64Array, F64Array], resolution: float, rounding: float) -> float:
    """The first trust radius at gradient g and curvature ``spectrum``: the Cauchy step's length, ||g||^3 / g'|H|g, since Newton's has no bound
    where the data barely curve. What is left of g on a stiff direction can make it shorter than x's ``resolution``, and no step would move x:
    then it is Newton's length on the directions whose own gain, g_i^2 / (2 |h_i|), is above ``rounding``."""
    components = spectrum[1].T @ gradient
    magnitudes = np.abs(spectrum[0])
    curvature = float(np.sum(magnitudes * np.square(components)))
    if not curvature > 0.0:
        return 0.0
    cauchy = float(np.linalg.norm(gradient)) ** 3 / curvature
    if not cauchy <= resolution:
        return cauchy
    gains = magnitudes > 0.0
    gains[gains] = 0.5 * np.square(components[gains]) / magnitudes[gains] > rounding
    return float(np.linalg.norm(components[gains] / magnitudes[gains]))


def _trust_region_step(
    negative_hessian: F64Array, gradient: F64Array, radius: float, spectrum: tuple[F64Array, F64Array] | None = None
) -> F64Array:
    """The maximizer of g's - s'(-H)s/2 over ||s|| <= radius (More and Sorensen), from -H's eigendecomposition.

    s(mu) = (-H + mu I)^-1 g with mu >= max(0, -lambda_min) and ||s(mu)|| = radius unless the Newton
    step of a positive definite -H already fits; ||s(mu)|| falls monotonically in mu, so mu is bisected
    to double precision between its bounds.
    """
    if not radius > 0.0:
        raise FloatingPointError("the trust radius has no positive length")
    eigenvalues, eigenvectors = _spectrum(negative_hessian) if spectrum is None else spectrum
    components = eigenvectors.T @ gradient
    if eigenvalues[0] > 0.0:
        newton = components / eigenvalues
        if float(np.linalg.norm(newton)) <= radius:
            return eigenvectors @ newton
    lower = max(0.0, -float(eigenvalues[0]))
    upper = lower + float(np.linalg.norm(gradient)) / radius
    while upper - lower > _EPSILON * upper:
        middle = 0.5 * (lower + upper)
        if middle in (lower, upper):
            break
        if float(np.linalg.norm(components / (eigenvalues + middle))) > radius:
            lower = middle
        else:
            upper = middle
    shifted = eigenvalues + upper
    # More and Sorensen's hard case: -H is not positive definite, and no mu > -lambda_min reaches the boundary, because
    # g has no part on -H's lowest eigenspace (or one below mu's resolution, where mu = -lambda_min exactly and the
    # shifted eigenvalue there is 0) and the rest of the step at mu = -lambda_min lies inside the radius. The
    # maximizer then keeps the rest at mu = -lambda_min and reaches the boundary along the lowest eigenvector, on g's
    # side where g has a part there (either side ascends equally where it has none).
    at_lower = eigenvalues + lower
    lowest = ~(at_lower > 0.0)
    rest = np.where(lowest, 0.0, components / np.where(lowest, 1.0, at_lower))
    unresolved = not np.all(shifted > 0.0)
    orthogonal = not np.any(components[lowest] != 0.0) and float(rest @ rest) <= radius * radius
    if eigenvalues[0] > 0.0 or not (unresolved or orthogonal):
        return eigenvectors @ (components / shifted)
    reach = float(np.sqrt(max(radius * radius - float(rest @ rest), 0.0)))
    first = int(np.flatnonzero(lowest)[0])
    rest[first] = reach if components[first] >= 0.0 else -reach
    return eigenvectors @ rest


def _data_ceiling(cavity: Cavity) -> float:
    """An upper bound on the data objective sum_j log Z_j over every prior: Z_j = int l_j p_j <= sup_beta l_j(beta) =
    exp(h_j^2 / (2 P_j)) (P_j > 0; infinite where a cavity precision is not positive)."""
    if np.any(cavity.precision <= 0.0):
        return np.inf
    return float(np.sum(0.5 * np.square(cavity.shift) / cavity.precision))


def _objective_ceiling(prior: ScaleMixturePrior, penalty: F64Array, cavity: Cavity) -> float:
    """An upper bound on the penalized objective F - P - A over every x: Z_j = int l_j p_j <= sup_beta l_j(beta) =
    exp(h_j^2 / (2 P_j)) for every prior (P_j > 0; no bound where a cavity precision is not positive), and the
    quadratic P + A = 1/2 x'(S + C)x - b'x + c has a minimum c - 1/2 b'(S + C)^+ b where S + C is positive
    semidefinite with b in its range (none otherwise: the local model is then unbounded, and the maximizer's other
    stops end it). The local model's own term (``_response``) is a part of that quadratic where it is a gain, and no gain otherwise.
    Infinite where either part has no bound."""
    data_bound = _data_ceiling(cavity)
    if not np.isfinite(data_bound):
        return np.inf
    quadratic = penalty.copy()
    linear = np.zeros(penalty.shape[0])
    constant = 0.0
    if prior.anchor is not None:
        quadratic = quadratic + prior.anchor.matrix
        linear = prior.anchor.linear
        constant = 0.5 * prior.anchor.constant
    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (quadratic + quadratic.T))
    floor = _EPSILON * eigenvalues.shape[0] * max(float(np.max(np.abs(eigenvalues))), np.finfo(np.float64).tiny)
    if eigenvalues.size and float(eigenvalues[0]) < -floor:
        return np.inf
    components = eigenvectors.T @ linear
    positive = eigenvalues > floor
    if np.any(np.abs(components[~positive]) > floor * max(float(np.max(np.abs(components), initial=0.0)), 1.0)):
        return np.inf
    minimum = constant - 0.5 * float(np.sum(np.square(components[positive]) / eigenvalues[positive]))
    return data_bound - min(minimum, 0.0)


def _left_out(left_out: F64Array, step: F64Array, before: _Response, after: _Response) -> F64Array:
    """What ``_Response.curvature`` leaves out of the term's second derivative, from its gradients at both ends of a step: the symmetric
    rank-one update (Nocedal and Wright, 6.24, skipped by 6.26)."""
    missed = after.gradient - before.gradient - (after.curvature + left_out) @ step
    along = float(missed @ step)
    if not abs(along) > _HALF_PRECISION * float(np.linalg.norm(missed)) * float(np.linalg.norm(step)):
        return left_out
    return left_out + np.outer(missed, missed) / along


def _maximize_coefficients(
    prior: ScaleMixturePrior, log_smoothing: F64Array, start: F64Array, cavity: Cavity, working_bytes: int, tolerance: float, refused: float = np.inf
) -> tuple[F64Array, _Objective]:
    """Trust-region Newton ascent of the penalized objective at fixed penalty weights.

    The objective is not concave in log g, so each step maximizes the quadratic model inside a radius
    (More-Sorensen); a trial costs one value-only pass, and the radius follows the ratio of actual to
    predicted gain (Nocedal and Wright, Algorithm 4.1). It stops at a strict maximum, where -H is positive
    definite and the Newton step's predicted gain is below ``tolerance`` nats (the resolution the caller
    certifies); a saddle's negative curvature is followed by the trust-region step instead. It also stops when no
    step longer than half of double precision raises the objective. Where the model predicts no gain above the
    objective's rounding inside the radius, a value-only trial would compare two values at their rounding (on
    gene 1's release trials, whose penalized directions carry a data curvature 1e-9 of the penalty's scale, the
    loop once accepted rounding-level gains and doubled its radius without end): such a step is judged on the
    gradient instead, taken where its decrement in the current metric falls, so x reaches a stationary point to the gradient's resolution when the tolerance asks for it (the
    engine's verification harness asks with tolerance 0: the value's rounding is not the gradient's).

    Away from its fixed point the local model's term has more curvature than ``_penalized`` gives; Newton's steps without it close only a fixed
    share of the way each. The climb learns it from the term's gradients on the way (``_left_out``).

    It ends too once the objective is above ``refused``, a level above which the caller takes no point: the ascent
    never comes back below it.
    """
    penalty = _penalty_matrix(prior, log_smoothing)
    ceiling = _objective_ceiling(prior, penalty, cavity)
    coefficients = np.array(start, dtype=np.float64, copy=True)
    objective = _data_objective(prior, coefficients, cavity, working_bytes)
    value, gradient, hessian, term = _penalized(prior, objective, log_smoothing, penalty, cavity, working_bytes, coefficients)
    left_out = np.zeros_like(hessian)
    # -H changes only when a step is accepted: its one eigendecomposition serves the test, the ascent direction and
    # every trust-region trial at that point; a direction flat to rounding counts as flat (``_resolved_spectrum``).
    spectrum = _resolved_spectrum(_spectrum(-hessian))
    ascent = _ascent_direction(-hessian, gradient, spectrum)
    radius = _first_radius(
        gradient, spectrum, _HALF_PRECISION * (1.0 + float(np.linalg.norm(coefficients))), objective.rounding + _EPSILON * abs(value)
    )
    last_contraction: float | None = None
    while True:
        # The objective's own rounding (its terms' and their summation's) plus the penalized value's arithmetic.
        rounding = objective.rounding + _EPSILON * abs(value)
        definite = float(spectrum[0][0]) > 0.0
        if value > refused or (definite and 0.5 * float(gradient @ ascent) <= tolerance):
            return coefficients, objective
        if ceiling - value <= tolerance:
            # No x gains the tolerance over this one: the objective's ceiling (``_objective_ceiling``) is within it.
            # On a gene the data do not see (ENSG00000100385.14 [real]: every |log Z_j| below 1e-9) the objective is
            # flat at its rounding, -H indefinite there at rounding, and the trust region followed that curvature
            # for over an hour at gains of 1e-8.
            return coefficients, objective
        # A NaN radius cannot contract to the limit either.
        if not radius > _HALF_PRECISION * (1.0 + float(np.linalg.norm(coefficients))):
            return coefficients, objective
        step = _trust_region_step(-hessian, gradient, radius, spectrum)
        predicted = float(gradient @ step) + 0.5 * float(step @ hessian @ step)
        if predicted <= rounding:
            # The value cannot resolve this step; the gradient can. The step is taken where the decrement in the
            # current metric falls (a strict maximum), or where the trapezoid
            # gain of the two gradients is positive (a saddle), and the maximization ends otherwise. A step below x's
            # own resolution cannot be told from the point it leaves (the decrements of both sit at their rounding),
            # so it ends the maximization too; and so does a decrement whose ratio to the last one does not fall:
            # Newton approaches a strict maximum quadratically (each ratio smaller than the last), while an objective
            # whose supremum lies at infinity along a direction gives one ratio for ever (the width -> 0 ray on the
            # bench-real genes: steps of one length with the decrement falling by a fixed factor, and a maximization
            # that ran for minutes per start at every release trial).
            if float(np.linalg.norm(step)) <= _HALF_PRECISION * (1.0 + float(np.linalg.norm(coefficients))):
                return coefficients, objective
            candidate = coefficients + step
            candidate_objective = _data_objective(prior, candidate, cavity, working_bytes)
            candidate_value, candidate_gradient, candidate_hessian, candidate_term = _penalized(prior, candidate_objective, log_smoothing, penalty, cavity, working_bytes, candidate)
            decrement = 0.5 * float(gradient @ ascent)
            if definite:
                candidate_decrement = 0.5 * float(candidate_gradient @ _ascent_direction(-hessian, candidate_gradient, spectrum))
                resolved = candidate_decrement < decrement
            else:
                candidate_decrement = np.nan
                resolved = 0.5 * float((gradient + candidate_gradient) @ step) > 0.0
            if not (resolved and np.isfinite(candidate_value)):
                return coefficients, objective
            # The radius follows the same rule as the value's branch, with the trapezoid gain of the two gradients
            # as the step's realized gain: a full-length step that realized three quarters of its model's gain
            # doubles it. Held fixed, a saddle's negative curvature was followed at one radius for ever (on
            # ENSG00000211673.2 [real] steps of 0.0012 along a curvature of -2e-3, each gaining 1e-7 nats, for an
            # hour: the model's gain was below the value's rounding, so the value's branch, whose radius grows,
            # never judged them).
            trapezoid = 0.5 * float((gradient + candidate_gradient) @ step)
            if float(np.linalg.norm(step)) >= radius * (1.0 - _HALF_PRECISION) and trapezoid > 0.75 * predicted:
                radius = 2.0 * radius
            coefficients, objective = candidate, candidate_objective
            if prior.anchor is not None:
                left_out = _left_out(left_out, step, term, candidate_term)
            value, gradient, hessian, term = candidate_value, candidate_gradient, candidate_hessian - left_out, candidate_term
            spectrum = _resolved_spectrum(_spectrum(-hessian))
            ascent = _ascent_direction(-hessian, gradient, spectrum)
            if definite and decrement > 0.0:
                contraction = candidate_decrement / decrement
                if last_contraction is not None and contraction >= last_contraction:
                    return coefficients, objective
                last_contraction = contraction
            continue
        candidate = coefficients + step
        candidate_value = _penalized_at(prior, log_smoothing, candidate, cavity, working_bytes)
        actual = candidate_value - value
        ratio = actual / predicted if predicted > 0.0 else -np.inf
        step_norm = float(np.linalg.norm(step))
        # A gain at the objective's rounding is not a gain: the step is refused, and a refused step shrinks the radius
        # whatever its ratio (a step refused at an unchanged radius would be proposed again without end).
        accepted = bool(np.isfinite(candidate_value)) and actual > rounding
        if not accepted or ratio < 0.25:
            radius = 0.25 * step_norm
        elif ratio > 0.75 and step_norm >= radius * (1.0 - _HALF_PRECISION):
            radius = 2.0 * radius
        if accepted:
            coefficients = candidate
            objective = _data_objective(prior, coefficients, cavity, working_bytes)
            if not np.any(np.abs(objective.gradient) > _EPSILON * objective.magnitude):
                # The data no longer see x: every tilted moment has saturated (the density is a point mass on the
                # lattice to rounding), and what is left moves only by rounding. The point certifies nothing (``_evidence_once``).
                return coefficients, objective
            before = term
            value, gradient, hessian, term = _penalized(prior, objective, log_smoothing, penalty, cavity, working_bytes, coefficients)
            if prior.anchor is not None:
                left_out = _left_out(left_out, step, before, term)
            hessian = hessian - left_out
            spectrum = _resolved_spectrum(_spectrum(-hessian))
            ascent = _ascent_direction(-hessian, gradient, spectrum)


@dataclass(frozen=True)
class _Evidence:
    """V and dV/drho at x_rho; ``responses`` is dx_rho/drho (coefficients x weights), the first-order predictor of x.

    ``laplace_value`` is the Laplace form, whose exact rho-gradient ``gradient`` is; ``value`` is what every
    comparison uses: the Laplace form from ``_evidence``, and after ``_corrected`` V with its line integrals. ``error``
    sums its sources' numerical bounds: the inner maximizer, the determinant's rounding and B's linear response
    (``_evidence``), and after ``_corrected`` the line quadratures' errors. The mixed cumulants between directions are
    left out (``_line_corrections``), so ``error`` does not bound |value - log Z|.
    """

    value: float
    laplace_value: float
    error: float
    gradient: F64Array
    coefficients: F64Array
    responses: F64Array
    penalized_value: float
    newton_decrement: float
    magnitude: float
    # -H at x_rho and the inner maximizer's own decrement 1/2 g'(-H)^-1 g there: x_rho lies within sqrt(2 d) of the
    # maximum it approximates in that metric, which is how two starts are recognized as one basin.
    precision: F64Array
    inner_decrement: float
    # Per weight, the two rho-dependent parts of dV/drho_i: the effective degrees of freedom
    # lambda_i tr((B + S)^-1 S_i) and the penalty's size lambda_i ||R_i x||^2.
    effective_degrees: F64Array
    penalty_sizes: F64Array


def _prior_digest(prior: ScaleMixturePrior) -> tuple[object, ...]:
    """What a view's evidence depends on besides x and rho: its map, blocks, null space and lattice."""
    blocks = tuple(value for block in prior.smoothing_blocks for value in (block.coordinates, block.factor))
    return (
        prior.coefficient_map, prior.null_basis, prior.log_variance_grid, prior.kernel_floor, prior.class_index, prior.log_variance_offset, prior.scale_design,
        prior.pooled_size, prior.offset_groups, *blocks,
    )


def _repeated(name: str, cavity: Cavity, inputs: tuple[object, ...], compute: Callable[[], object], held: object | None = None) -> object:
    """compute() once per distinct ``inputs`` at this cavity within the open cache (a hyper step's, or the outer
    loop's; and, when given, this ``held`` object: compared by identity); outside one, compute() every time."""
    cache = _STEP_CACHE.get()
    if cache is None:
        return compute()
    # One memo per cavity: the outer loop's trials visit other fixed points between two hyper steps at one state (the
    # halved joint trials' own), and a single-cavity memo forgot the state's repeats each time (gene 1 [real]: the
    # certifying replan repeated the polished state's five release trials, 10 s of 40).
    repeats = cache.setdefault("repeats", {}).setdefault(_digest(cavity.precision, cavity.shift), {})
    holder = repeats.get(("held", name))
    if held is not None and (holder is None or holder() is not held):
        # Held by a weak reference: the memo neither keeps a correction's solved directions alive (p x K arrays)
        # nor can mistake a new object at a freed one's address for it.
        for key in [key for key in repeats if isinstance(key, tuple) and key[0] == name]:
            del repeats[key]
        repeats[("held", name)] = weakref.ref(held)
    key = (name, _digest(*inputs))
    if key not in repeats:
        repeats[key] = compute()
    return repeats[key]


def _laplace_corrections(
    prior: ScaleMixturePrior, log_smoothing: F64Array, evidence: _Evidence, cavity: Cavity, correction: CurvatureCorrection, working_bytes: int, tolerance: float
) -> tuple[F64Array, F64Array]:
    """``_line_corrections`` at an evidence's place to ``tolerance`` / 2 in their sum, each distinct input once per cavity
    (and per correction, held by identity). They depend on the evidence's -H and responses, which come from the
    correction, so those are keyed too: equal coefficients can come with a different -H once a lazy correction has grown."""
    share = 0.5 * tolerance / max(prior.coefficient_size - prior.null_basis.shape[1], 1)
    return _repeated(
        "corrections", cavity,
        (*_prior_digest(prior), log_smoothing, evidence.coefficients, evidence.precision, evidence.responses, working_bytes, tolerance),
        lambda: _line_corrections(prior, log_smoothing, evidence.coefficients, cavity, working_bytes, share), held=correction,
    )


def _line_corrections(
    prior: ScaleMixturePrior, log_smoothing: F64Array, coefficients: F64Array, cavity: Cavity, working_bytes: int, share: float
) -> tuple[F64Array, F64Array]:
    """Per standardized direction at x (``_standardized``), the log of its exact line integral over its Laplace term, to
    ``share``, and the error it reached; the limit covers a density collapsing to a point. Every direction is integrated
    whatever the share, so V is one function of the place. It raises where x is not inside a basin or an integral fails.

    What stays uncertified: the integrals are one-dimensional, so the mixed cumulants between directions are not
    represented (-x^2/2 - y^2 - x^2 y^2 has exact Gaussian slices and a joint correction of -0.24)."""
    standardized = _standardized(prior, log_smoothing, coefficients, cavity, working_bytes)
    if standardized is None:
        raise FloatingPointError("the Schur complement of -H is not positive definite at x")
    value, directions = standardized
    started, settled = time.monotonic(), False
    try:
        found = _line_log_integrals(prior, log_smoothing, coefficients, directions, value, cavity, working_bytes, share)[:2]
        settled = True
    finally:
        timing("line_integrals", time.monotonic() - started, lines=directions.shape[1], variants=prior.variant_count, settled=settled)
    return found


def _split_null(prior: ScaleMixturePrior, coefficients: F64Array, negative: F64Array) -> tuple[F64Array, F64Array]:
    """The unpenalized space at x in two orthonormal parts: where the objective still sees x, and where it is at its limit. A density that narrows
    has a limit and no maximum: once its mass sits on a node or two, that direction's whole row of ``negative`` (-H or B + S) is rounding, eps
    times the largest log density, and tells V's determinant nothing. Where that is over half of double precision, all of it counts as seen."""
    null_basis = prior.null_basis
    known = _EPSILON * max(negative.shape[0], float(np.max(np.abs(class_log_density(prior, coefficients)))))
    if not (null_basis.shape[1] and known <= _HALF_PRECISION and np.all(np.isfinite(negative))):
        return null_basis, null_basis[:, :0]
    turned = null_basis @ np.linalg.eigh(null_basis.T @ negative @ null_basis)[1]
    limit = np.linalg.norm(negative @ turned, axis=0) <= known * float(np.linalg.norm(negative))
    return (turned[:, ~limit], turned[:, limit]) if np.any(limit) else (null_basis, null_basis[:, :0])


def _penalized_at(prior: ScaleMixturePrior, log_smoothing: F64Array, coefficients: F64Array, cavity: Cavity, working_bytes: int) -> float:
    """The penalized objective's value at x alone, the local model's term with it where the prior has an anchor: one pass, as a line's step 0."""
    if prior.anchor is None:
        return _data_value(prior, coefficients, cavity, working_bytes) - _penalty_value(prior, log_smoothing, coefficients)[0]
    _spend_pass()
    return float(_lines(prior, log_smoothing, coefficients, np.zeros((coefficients.shape[0], 1)), cavity, working_bytes)({0: np.zeros(1)})[0][0])


def _narrowed(
    prior: ScaleMixturePrior, log_smoothing: F64Array, coefficients: F64Array, negative: F64Array, value: float, rounding: float,
    reached: float | F64Array, cavity: Cavity, working_bytes: int,
) -> tuple[F64Array, F64Array] | None:
    """x with its flattest part doubled, which squares the masses that are left, at no loss of the objective, and each class's largest log density
    there; or None. Shortly before its limit (``_split_null``) a direction's curvature is rounding and its row is not, and V would have no value.
    Each step takes some class's largest log density half again past every earlier one (``reached``), so x goes round in no circle."""
    moving = _split_null(prior, coefficients, negative)[0]
    if not (moving.shape[1] and np.all(np.isfinite(negative))):
        return None
    curvatures, axes = np.linalg.eigh(moving.T @ negative @ moving)
    order = np.argsort(np.abs(curvatures))
    flat = int(np.count_nonzero(np.abs(curvatures) <= _HALF_PRECISION * float(np.linalg.norm(negative))))
    flattest = moving @ axes[:, order[:flat]]
    largest = np.maximum(np.max(np.abs(class_log_density(prior, coefficients)), axis=1), reached)
    # With all of the mass on one node place and width are both flat, and only the two together narrow.
    for count in range(1, flat + 1):
        place = coefficients + flattest[:, :count] @ (flattest[:, :count].T @ coefficients)
        grown = np.max(np.abs(class_log_density(prior, place)), axis=1)
        if not (np.any(grown - largest >= 0.5 * largest) and _EPSILON * float(np.max(grown)) <= _HALF_PRECISION):
            continue
        if _penalized_at(prior, log_smoothing, place, cavity, working_bytes) >= value - rounding:
            return place, np.maximum(largest, grown)
    return None


@recorded
def _gain_beyond(
    prior: ScaleMixturePrior, log_smoothing: F64Array, coefficients: F64Array, directions: F64Array, value: float, rounding: float, refused: float,
    cavity: Cavity, working_bytes: int,
) -> float:
    """The most the penalized objective still gains along ``directions``, where it is at its limit (``_split_null``): each is followed both ways,
    from x's own size and twice as far while it rises by more than ``rounding``. The Newton decrement gives half of that, since gradient and
    curvature fall alike. Infinite past ``refused``, which only the local model's quadratic can reach."""
    gain = 0.0
    for direction in directions.T:
        highest = value
        for side in (1.0, -1.0):
            length = side * (1.0 + float(np.linalg.norm(coefficients)))
            while True:
                place = coefficients + length * direction
                there = _penalized_at(prior, log_smoothing, place, cavity, working_bytes)
                if there > refused:
                    return np.inf
                if not there > highest + rounding:
                    break
                highest, length = there, 2.0 * length
        gain += highest - value
    return gain


def _standardized(
    prior: ScaleMixturePrior, log_smoothing: F64Array, coefficients: F64Array, cavity: Cavity, working_bytes: int
) -> tuple[float, F64Array] | None:
    """(penalized value, standardized directions) at x: the eigenvectors of the Schur complement of ``_determined`` on the complement of
    the profiled null space, each moved with the null coordinates' first-order response and scaled to unit curvature.
    None where the Schur complement is not positive definite (x is not inside a basin)."""
    penalty = _penalty_matrix(prior, log_smoothing)
    objective = _data_objective(prior, coefficients, cavity, working_bytes)
    value, _gradient, hessian, response = _penalized(prior, objective, log_smoothing, penalty, cavity, working_bytes, coefficients)
    negative = _determined(hessian, response)
    null_basis = prior.null_basis
    complement = np.linalg.svd(np.eye(negative.shape[0]) - null_basis @ null_basis.T)[0][:, : negative.shape[0] - null_basis.shape[1]]
    answered = np.eye(negative.shape[0])
    # A direction on which the objective is at its limit does not respond.
    moving = _split_null(prior, coefficients, negative)[0]
    if moving.shape[1]:
        answered = answered - moving @ np.linalg.solve(moving.T @ negative @ moving, moving.T @ negative)
    moved = answered @ complement
    schur = moved.T @ negative @ moved
    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (schur + schur.T))
    if eigenvalues.size and eigenvalues[0] <= 0.0:
        return None
    # An eigenvalue below eps times the largest is rounding, raised to that floor as in ``_ascent_direction``.
    if eigenvalues.size:
        eigenvalues = np.maximum(eigenvalues, _EPSILON * float(np.max(np.abs(eigenvalues))))
    return value, moved @ eigenvectors / np.sqrt(eigenvalues)[None, :]


def _coarse_targets(evidence: _Evidence, interior: F64Array, tolerance: float) -> F64Array:
    """The correction slopes' error per weight before the curvature is known: with s bounding |V''| and
    n interior weights, E^2 / (2 s) = tolerance / (4 n) leaves the error a quarter of the tolerance's gain at that
    curvature (``_stationarity`` tightens it once the difference curvature is in)."""
    count = max(int(np.count_nonzero(interior)), 1)
    scale = np.maximum(0.5 * (evidence.effective_degrees + evidence.penalty_sizes), _EPSILON * evidence.magnitude)
    return np.sqrt(0.5 * tolerance * scale / count)


def _path(
    view: ScaleMixturePrior, weights: F64Array, evidence: _Evidence, inside: I64Array, cavity: Cavity, working_bytes: int, error: float
) -> dict[int, F64Array]:
    """dx/drho of these weights at an evidence's place, with the objective's whole second derivative (``_answer``)."""
    if view.anchor is None:
        return {int(position): evidence.responses[:, position] for position in inside}
    x = evidence.coefficients
    _value, _gradient, hessian, response = _penalized(
        view, _data_objective(view, x, cavity, working_bytes), weights, _penalty_matrix(view, weights), cavity, working_bytes, x,
    )
    pulls, inverse = _pulls(view, weights, x), np.linalg.inv(evidence.precision)
    return {int(position): -_answer(view, x, hessian, inverse, response, pulls[:, position], cavity, working_bytes, error) for position in inside}


def _correction_slopes(
    view: ScaleMixturePrior, weights: F64Array, evidence: _Evidence, interior: F64Array, cavity: Cavity, working_bytes: int, targets: F64Array
) -> tuple[F64Array, F64Array]:
    """The rho-slopes of V's corrections at a corrected evidence and their error estimates, per interior weight (zero elsewhere).

    The corrections are the sum of the directions' line-integral ratios to their Laplace terms, along the
    Schur complement's standardized eigenvectors, which rotate with rho: holding them fixed gave the slope's wrong
    sign where V was then climbing the other way [sim-only, e2e: +0.25 held against +0.04 V's own]. So the slope is
    V's corrections' own, by central differences in rho_i with x on its first-order path x + h dx/drho_i (the
    corrections are smooth there, and no inner maximum is re-solved, so no fold can intervene; x's second-order
    error cancels in the central difference).

    The lines are integrated once, at the evidence's own place; both sides keep the nodes those integrals settled on. The
    rule is then one smooth function of rho, so its error's slope is left and not its error over h: the sides are known to
    rounding, e (eps times the objective's magnitude a line), and the step h = (3 e / s)^(1/3) balances the truncation
    h^2 s / 6 against e / h (s the scale of V's derivatives). The slope the rule leaves is estimated by the embedded Gauss
    rule's at the same nodes, and the lines are integrated finer while that misses ``targets`` (the slope error the
    certificate can carry, ``_stationarity``) and falls. Where a side leaves the basin (the Schur complement is not
    positive definite there), a fold lies within the step, no s bounds V's derivatives, and the slope is unmeasured: a
    shorter step has no error to state. So is a slope whose error is above both what was asked and its own scale s.
    The error estimate is a posteriori; it is not a bound.
    """
    count_weights = weights.shape[0]
    slopes = np.zeros(count_weights)
    errors = np.where(interior, np.inf, 0.0)
    inside = np.flatnonzero(interior)
    count = view.coefficient_size - view.null_basis.shape[1]
    scale = np.maximum(0.5 * (evidence.effective_degrees + evidence.penalty_sizes), _EPSILON * evidence.magnitude)
    share = float(np.min((np.asarray(targets, dtype=np.float64) / scale)[inside], initial=np.inf)) / max(count, 1)
    if not np.isfinite(share):
        # Nothing to measure, or no finite error to measure it to: the slopes stay unmeasured, as outside a basin.
        return slopes, errors
    started = time.monotonic()
    # No integral is resolved past the rounding of the line values it integrates: each exponent is known to eps
    # times the objective's magnitude, and QUADPACK's own floor is 50 eps.
    floor = max(_QUADPACK_RELATIVE_FLOOR, _EPSILON * evidence.magnitude)
    limit = _HALF_PRECISION * (1.0 + float(np.max(np.abs(weights), initial=0.0)))
    base = _standardized(view, weights, evidence.coefficients, cavity, working_bytes)
    if base is None:
        return slopes, errors
    responses = _path(view, weights, evidence, inside, cavity, working_bytes, float(np.min(targets[inside])))

    def total(position: int, length: float, rules: list[tuple[F64Array, F64Array]]) -> F64Array | None:
        """The corrections' sum a step ``length`` along one weight, by the base's nodes: Kronrod's, then Gauss's."""
        at, coefficients = weights.copy(), evidence.coefficients + length * responses[position]
        at[position] += length
        try:
            moved = _standardized(view, at, coefficients, cavity, working_bytes)
            if moved is None:
                return None
            # An eigenvector comes with either sign, and the two half-lines have their own nodes.
            directions = np.where(np.sum(moved[1] * (evidence.precision @ base[1]), axis=0) < 0.0, -moved[1], moved[1])
            heights = _lines(view, at, coefficients, directions, cavity, working_bytes)({column: steps for column, (steps, _rule) in enumerate(rules)})
        except FloatingPointError:
            return None
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            sums = sum(
                np.log1p(rule @ (np.exp(heights[column] - moved[0]) - np.exp(-0.5 * np.square(steps))) / _GAUSSIAN_INTEGRAL)
                for column, (steps, rule) in enumerate(rules)
            )
        return sums if np.all(np.isfinite(sums)) else None

    missed = np.inf
    while True:
        share = max(share, floor)
        try:
            rules = _line_log_integrals(view, weights, evidence.coefficients, base[1], base[0], cavity, working_bytes, share)[2]
        except FloatingPointError:
            break
        left = np.zeros(count_weights)
        for position in inside:
            step = max(float((3.0 * count * floor / scale[position]) ** (1.0 / 3.0)), limit)
            ends = [total(position, side * step, rules) for side in (1.0, -1.0)]
            if ends[0] is None or ends[1] is None:
                slopes[position], errors[position] = 0.0, np.inf
                continue
            slope, by_gauss = (ends[0] - ends[1]) / (2.0 * step)
            slopes[position], left[position] = slope, abs(slope - by_gauss)
            errors[position] = left[position] + step**2 * scale[position] / 6.0 + count * floor / step
        excess = float(np.max(left[inside] / np.asarray(targets)[inside]))
        if excess <= 1.0 or excess >= missed or share <= floor:
            break
        missed, share = excess, share / excess
    unmeasured = interior & ~(errors <= np.maximum(scale, targets))
    slopes[unmeasured], errors[unmeasured] = 0.0, np.inf
    log(
        f"eb slopes: {inside.shape[0]} weights x {count} lines over {view.variant_count} variants, {time.monotonic() - started:.1f} s "
        f"to {float(np.max(errors[inside])):.2g} of {float(np.min(np.asarray(targets)[inside])):.2g} asked"
    )
    return slopes, errors


def _corrected(
    prior: ScaleMixturePrior, log_smoothing: F64Array, evidence: _Evidence | None, cavity: Cavity, correction: CurvatureCorrection, working_bytes: int, tolerance: float
) -> _Evidence | None:
    """V: the Laplace evidence with each direction's Laplace term replaced by its line integral
    (``_line_corrections``).

    It matters most at a fold of the inner maximum, where the data's negative curvature nearly cancels the penalty:
    there -1/2 log|B + S| rises without bound while the integral stays finite, so the Laplace value draws the search
    to the fold [sim-only: a 10-nat correction where the neighbouring basin was 3.6 nats better].
    Its error takes what the integrals reached, usually far less than the ``tolerance`` / 2 they were asked for, which
    would leave a certificate half its tolerance. It is a local numerical diagnostic, no bound on the joint log normalizer.
    Mixed-direction cumulants are not bounded by these line integrals.
    None when the evidence is None or a line quadrature cannot meet its numerical tolerance.
    """
    if evidence is None:
        return None
    try:
        corrections, reached = _laplace_corrections(prior, log_smoothing, evidence, cavity, correction, working_bytes, tolerance)
    except FloatingPointError:
        return None
    return replace(
        evidence, value=evidence.laplace_value + float(np.sum(corrections)),
        error=evidence.error + float(np.sum(reached)),
    )


def _penalty_determinant(prior: ScaleMixturePrior, log_smoothing: F64Array) -> tuple[float, F64Array]:
    """log|S|_+ and its rho-gradient, lambda_i tr(S^+ S_i) per weight, on S's range, the ``penalized_directions``.

    S = M'LM there, with M the blocks' ``stacked_factors`` and L each row's weight. Where M is square, |S| = |M'M| prod L: a
    weight's slope is its number of rows, and only the product moves with the weights. That is so wherever no direction is
    penalized twice over: every prior ``scale_mixture_prior`` makes whose annotation groups share no column, and each of its views.

    Otherwise, with the stack L^1/2 M = Q T, S = T'T, and block i's rows of Q have the squared norm lambda_i tr(S^+ S_i). S itself
    loses a weight below eps times another on the same coordinates; the stack, its rows sorted by size and its columns
    pivoted, keeps each row's own relative accuracy (Cox and Higham 1998)."""
    blocks, stack = prior.smoothing_blocks, prior.stacked_factors
    counts = np.array([block.factor.shape[0] for block in blocks], dtype=np.int64)
    if not stack.shape[1]:
        return 0.0, np.zeros(len(blocks))
    if stack.shape[0] == stack.shape[1]:
        return prior.stacked_log_determinant + float(counts @ log_smoothing), counts.astype(np.float64)
    stack = np.repeat(np.exp(0.5 * np.asarray(log_smoothing)), counts)[:, None] * stack
    owner = np.repeat(np.arange(len(blocks)), counts)
    order = np.argsort(-np.max(np.abs(stack), axis=1), kind="stable")
    rows, triangle, _columns = qr(stack[order], mode="economic", pivoting=True)
    shares = np.bincount(owner[order], weights=np.sum(rows * rows, axis=1), minlength=len(blocks))
    return 2.0 * float(np.sum(np.log(np.abs(np.diag(triangle))))), shares


@dataclass(frozen=True)
class _Profiled:
    """A positive definite M with the null space N profiled, from one Cholesky factor in the basis [N, C]:
    ``schur_log_determinant`` = log|M| - log|N'MN|, ``weight`` W = M^-1 - N (N'MN)^-1 N', ``inverse`` M^-1, and
    ``rounding``, a bound on the Schur log-determinant's rounding error.

    With Q'MQ = L L' (Q = [N, C]), the Schur complement's factor is L's trailing block, and L^-1's trailing rows
    G give W = Q G'G Q': the N block cancels by structure, never by subtracting two inverses. So a direction of N
    that the data barely curve (the profiled location and width where the density's mass has no kernel to see it)
    costs nothing: rounding reaches the complement only through M_CN M_NN^-1 M_NC, at second order.
    The computed factor is exact for M + E with |E_ij| <= (n + 1) eps sqrt(M_ii M_jj) in the basis it is computed in
    (Demmel 1989, componentwise, since each row of L has norm sqrt(M_ii)), which moves the Schur log-determinant by
    |tr(W E)| <= (n + 1) eps sum_ij |W_ij| sqrt(M_ii M_jj): that is ``rounding``. It follows the scaled condition
    number, so penalties of disparate scale on different coordinates cost nothing.
    """

    schur_log_determinant: float
    weight: F64Array
    inverse: F64Array
    rounding: float


def _profiled_factor(matrix: F64Array, null_basis: F64Array, complement: F64Array) -> _Profiled:
    """``_Profiled`` for M; raises LinAlgError when M is not resolvably positive definite: an eigenvalue within the
    eigendecomposition's rounding of zero (eps times the dimension times the largest magnitude) is a direction flat
    to double precision, whose sign the factorization cannot resolve (on a weak-data verification case it sat at
    +-1e-14 and V came out as a value or None by its coin toss), and a point with one is not a strict maximum."""
    basis = np.hstack([null_basis, complement])
    rotated = basis.T @ matrix @ basis
    symmetric = 0.5 * (rotated + rotated.T)
    if not np.all(np.isfinite(symmetric)):
        # eigvalsh and cholesky pass a nan through without raising, and the test below is False for a nan eigenvalue
        # [sim-only, grid-window low_heritability n10000 replicate 1, sample-route refit]
        raise np.linalg.LinAlgError("the profiled curvature is not finite")
    eigenvalues = np.linalg.eigvalsh(symmetric)
    if float(eigenvalues[0]) <= _EPSILON * eigenvalues.shape[0] * max(float(np.max(np.abs(eigenvalues))), np.finfo(np.float64).tiny):
        raise np.linalg.LinAlgError("the profiled curvature is not resolvably positive definite: a direction is flat to rounding")
    factor = np.linalg.cholesky(symmetric)
    inverse_factor = solve_triangular(factor, np.eye(factor.shape[0]), lower=True)
    profiled = null_basis.shape[1]
    trailing = inverse_factor[profiled:]
    rotated_weight = trailing.T @ trailing
    weight = basis @ rotated_weight @ basis.T
    root = np.sqrt(np.diag(rotated))
    return _Profiled(
        schur_log_determinant=2.0 * float(np.sum(np.log(np.diag(factor)[profiled:]))),
        weight=weight,
        inverse=basis @ (inverse_factor.T @ inverse_factor) @ basis.T,
        rounding=_EPSILON * (matrix.shape[0] + 1) * float(np.sum(np.abs(rotated_weight) * np.outer(root, root))),
    )


def _evidence(
    prior: ScaleMixturePrior,
    log_smoothing: F64Array,
    start: F64Array,
    cavity: Cavity,
    correction: CurvatureCorrection,
    working_bytes: int,
    tolerance: float,
    maximize: bool = True,
    screen: float | None = None,
) -> _Evidence | float | None:
    """``_evidence_once``, each distinct input once per cavity (and per correction, held by identity: one per hyper step)."""
    return _repeated(
        "evidence", cavity, (*_prior_digest(prior), log_smoothing, start, working_bytes, tolerance, maximize, screen),
        lambda: _evidence_once(prior, log_smoothing, start, cavity, correction, working_bytes, tolerance, maximize, screen), held=correction,
    )


def _evidence_once(
    prior: ScaleMixturePrior, log_smoothing: F64Array, start: F64Array, cavity: Cavity, correction: CurvatureCorrection, working_bytes: int, tolerance: float, maximize: bool = True,
    screen: float | None = None,
) -> _Evidence | float | None:
    """V(rho) with the total curvature B, and its exact rho-gradient; x_rho re-maximized from ``start``. None when x_rho is not a strict maximum of the objective V integrates, i.e. B + S is not
    positive definite there (such a point is never accepted, and its V never reported).

    With ``maximize`` false, V's formula is taken at ``start`` itself (an outer state's own x, ``_outer_state``): its
    error then carries x's own decrement there, as the inner maximizer's share does.

    With ``screen`` (a release trial's, ``_certified_evidence``), the Laplace V at x_rho alone where it is at or below the screen,
    before its rho-gradient is formed (a failing trial never reads it). The screen is read at x_rho itself, never
    at an earlier iterate through the inner error bound: that bound is first order in x's remaining move, and on
    ENSG00000274602.5 [real] the tightened iterate's V lay 0.45 nats above a first iterate's V plus its bound (the
    determinant's change along a near-flat direction is not first order), which would have discarded the basin.

    V = F + 1/2 log|S|_+ - 1/2 log|B + S| + 1/2 log|N'(B + S)N|: B = -d2 E / dx2 with the fixed point re-solved, taken as A + s C (``CurvatureCorrection``, ``_response``);
    the null space N is profiled. The gradient is V's own (C held, as V holds it): its determinant terms move with
    rho through S and through x_rho, dx/drho_i = -(-H)^-1 lambda_i S_i x, by the third derivatives of log Z
    contracted with W_B (``_curvature_trace_gradient``) and s's; x_rho itself maximizes F - P (less the response's term
    where the prior has an anchor, ``_response``), so F moves only through the penalty (the
    envelope). Every step is still accepted on V itself.
    """
    penalty = _penalty_matrix(prior, log_smoothing)
    complement = prior.penalized_directions
    # F - P is at most the data objective's ceiling (Z_j <= sup l_j for every prior), so an objective above it owes the
    # rest to the anchor's quadratic alone. Where S + C is indefinite the quadratic has no upper bound, and the ascent
    # from such a point runs outwards without end: it is left there. The point is refused below either way, so this only
    # saves steps: 25 fits of 300 people and 200 or 400 variants [sim-only] gave the same results bit for bit without
    # it, but their ascents took 160,425 steps instead of 49,567. The counts hold for one processor: on another, the
    # rounding of a long ascent differs, and one of these fits took 9,346 steps instead of 7,686.
    refused = np.inf if prior.anchor is None else _data_ceiling(cavity) + tolerance
    # V's determinant terms move with x at first order: an inexact x-hat with decrement d moves V by up to
    # sqrt(c'(-H)^-1 c) sqrt(2 d) / 2, c their x-gradient. The inner tolerance tightens until that is below ``tolerance``.
    inner_tolerance = tolerance
    coefficients = np.array(start, dtype=np.float64, copy=True)
    previous: F64Array | None = None
    reached: float | F64Array = 0.0
    while True:
        if maximize:
            coefficients, objective = _maximize_coefficients(prior, log_smoothing, coefficients, cavity, working_bytes, inner_tolerance, refused)
        else:
            objective = _data_objective(prior, coefficients, cavity, working_bytes)
        value, gradient, hessian, response = _penalized(prior, objective, log_smoothing, penalty, cavity, working_bytes, coefficients)
        # The log Z_j have a ceiling and E is below it too: above it the model has left its range.
        if max(value, objective.value - response.value) > refused:
            return None
        rounding = objective.rounding + _EPSILON * abs(value)
        # Towards the limit a direction leaves V's determinants: its row of B + S falls as its own curvature does, so its part of the
        # Schur complement, the row's square over that curvature, goes to zero. V is taken without it, and what is left along it
        # is charged.
        determined = _determined(hessian, response)
        null_basis, narrowing = _split_null(prior, coefficients, determined)
        beyond = _gain_beyond(prior, log_smoothing, coefficients, narrowing, value, rounding, refused, cavity, working_bytes)
        if not np.isfinite(beyond):
            return None
        try:
            fixed = _profiled_factor(determined, null_basis, complement)
            covariance = fixed.inverse if prior.anchor is None else _profiled_factor(-hessian, null_basis, complement).inverse
        except np.linalg.LinAlgError:
            narrowed = _narrowed(prior, log_smoothing, coefficients, determined, value, rounding, reached, cavity, working_bytes) if maximize else None
            if narrowed is None:
                return None
            (coefficients, reached), previous = narrowed, None
            continue
        weight = fixed.weight
        newton_decrement = 0.5 * float(gradient @ covariance @ gradient)
        curvature_gradient = _trace_gradient(prior, coefficients, cavity, weight, response, working_bytes)
        sensitivity = max(float(curvature_gradient @ covariance @ curvature_gradient), np.finfo(np.float64).tiny)
        # x-hat's error moves the determinant terms by this much at first order, and F itself by the decrement (the
        # quadratic model's own gain); together, the inner maximizer's share of V's error. Both are the local
        # quadratic model's estimates, not bounds: they hold to the order the model holds, and the certificate's
        # reader knows them as that (``OuterFit.fixed_point_term_measured``).
        inner_error = 0.5 * float(np.sqrt(sensitivity * 2.0 * newton_decrement)) + newton_decrement + beyond
        if not maximize or 0.5 * np.sqrt(sensitivity * 2.0 * newton_decrement) <= tolerance or newton_decrement <= rounding:
            break
        if previous is not None and np.array_equal(coefficients, previous):
            # The maximizer resolves x no further (its own rounding stop): V is as accurate as double precision gives.
            break
        previous = coefficients
        # Never below the objective's rounding: a decrement under it is unresolvable, and the maximizer asked for one
        # ran 425 iterations to a tolerance of 4e-14 on ENSG00000274602.5 [real] (6.7 s a start) before its own stops.
        inner_tolerance = max(2.0 * tolerance * tolerance / sensitivity, rounding)
    penalty_log_determinant, penalty_shares = _penalty_determinant(prior, log_smoothing)
    # B + S at x_rho: the fixed-cavity A + S there plus the cavities' response held at the fixed point; a relative residual
    # e of that response moves 1/2 log|B + S| by about D e / 2, charged below at the residual the solve reached
    # (``CurvatureCorrection.resolution``: 0 for a correction given whole).
    # That charge is first order in e and blind to conditioning: near a singular B + S the log-determinant moves
    # more than D e / 2 for the same residual (a whitened bound, d (-log(1 - eta)) for eta the whitened
    # perturbation's norm, is not formed here).
    if prior.anchor is not None:
        # With the local model's anchor, C's share is in x_rho's own factor already (``_determined``).
        profiled_total = fixed
    else:
        try:
            profiled_total = _profiled_factor(-hessian + correction.on(prior.coefficient_map), null_basis, complement)
        except np.linalg.LinAlgError:
            return None
    # V is certified to ``tolerance`` only where its determinant is resolved (``_Profiled.rounding``); where that
    # bound exceeds the tolerance (B + S near-singular off the profiled space), the point is not a certified maximum.
    if tolerance > 0.0 and 0.5 * profiled_total.rounding > tolerance:
        return None
    total_covariance = profiled_total.inverse
    evidence_value = value + 0.5 * penalty_log_determinant - 0.5 * profiled_total.schur_log_determinant
    if screen is not None and evidence_value <= screen:
        return float(evidence_value)
    # V's own rho-gradient: W_B = (B + S)^-1 - N (N'(B + S)N)^-1 N' carries both determinants' dependence on rho,
    # through S directly and through x_rho in A(x_rho) (C is held), with dx/drho_i = -(-H)^-1 lambda_i S_i x: H is the objective's whole
    # second derivative there, and one answer to the determinants' x-gradient serves every weight (``_answer``).
    total_weight = profiled_total.weight
    # The gradient's trace term is one pass over the sites' third derivatives; a view with no finite weight (every
    # block at its edge) has no rho-gradient to take.
    total_curvature_gradient = (
        _trace_gradient(prior, coefficients, cavity, total_weight, response, working_bytes) if prior.smoothing_blocks else np.zeros(coefficients.shape[0])
    )
    pulls = _pulls(prior, log_smoothing, coefficients)
    pulled = covariance @ pulls
    reach = float(np.sqrt(max(np.max(np.sum(pulls * pulled, axis=0), initial=0.0), np.finfo(np.float64).tiny)))
    followed = _answer(prior, coefficients, hessian, covariance, response, total_curvature_gradient, cavity, working_bytes, tolerance / reach)
    evidence_gradient = np.empty(len(prior.smoothing_blocks))
    effective_degrees = np.empty(len(prior.smoothing_blocks))
    penalty_sizes = np.empty(len(prior.smoothing_blocks))
    for position, (block, log_weight) in enumerate(zip(prior.smoothing_blocks, log_smoothing)):
        lambda_weight = float(np.exp(log_weight))
        coordinates = block.coordinates
        residual = block.factor @ coefficients[coordinates]
        # -1/2 d tr through x is +1/2 grad . (-H)^-1 pull; N' S_i N = 0. N' S_i = 0, so tr((B + S)^-1 S_i) = tr(W_B S_i), which the profiled factor resolves.
        effective_degrees[position] = lambda_weight * float(np.sum(profiled_total.weight[np.ix_(coordinates, coordinates)] * block.matrix))
        penalty_sizes[position] = lambda_weight * float(residual @ residual)
        evidence_gradient[position] = (
            -0.5 * lambda_weight * float(residual @ residual)
            + 0.5 * penalty_shares[position]
            - 0.5 * lambda_weight * float(np.sum(total_weight[np.ix_(coordinates, coordinates)] * block.matrix))
            + 0.5 * float(followed @ pulls[:, position])
        )
    return _Evidence(
        value=evidence_value,
        laplace_value=evidence_value,
        # The inner maximizer, the records' table, the determinant's rounding, and B's response at the residual its solve reached.
        error=inner_error + objective.looked_up + 0.5 * profiled_total.rounding + 0.5 * coefficients.shape[0] * correction.resolution,
        gradient=evidence_gradient,
        coefficients=coefficients,
        responses=-pulled,
        effective_degrees=effective_degrees,
        penalty_sizes=penalty_sizes,
        penalized_value=value,
        newton_decrement=0.5 * float(gradient @ total_covariance @ gradient) + beyond,
        magnitude=objective.magnitude + abs(evidence_value),
        precision=-hessian,
        inner_decrement=newton_decrement + beyond,
    )


def _smoothing_bounds(prior: ScaleMixturePrior, objective: _Objective) -> list[tuple[float, float]]:
    """The range of rho over which a fit at that weight is resolved in double precision, per weight.

    With D the data curvature of the weight's block and s_min, s_max the extreme nonzero eigenvalues of S_i:
    below lambda s_min = sqrt(eps) ||D|| the weakest penalized direction of -H has a condition number past
    1/sqrt(eps), and above lambda s_max = ||D|| / sqrt(eps) the penalty swamps the data's curvature past
    1/sqrt(eps), so a fit there loses half of double precision. Beyond the upper end the lambda = infinity edge is
    evaluated exactly; below the lower end V only falls (with slope r_i / 2 in rho), so the lower end is the range's
    end, and there is no lambda = 0 edge.
    """
    data = -(prior.coefficient_map.T @ objective.hessian @ prior.coefficient_map)
    bounds = []
    for block in prior.smoothing_blocks:
        block_data = data[np.ix_(block.coordinates, block.coordinates)]
        data_norm = max(float(np.max(np.abs(np.linalg.eigvalsh(0.5 * (block_data + block_data.T))))), np.finfo(np.float64).tiny)
        penalty_eigenvalues = np.linalg.eigvalsh(block.matrix)
        penalty_eigenvalues = penalty_eigenvalues[penalty_eigenvalues > _EPSILON * penalty_eigenvalues.shape[0] * penalty_eigenvalues[-1]]
        bounds.append((
            float(np.log(_HALF_PRECISION * data_norm / penalty_eigenvalues[0])),
            float(np.log(data_norm / (_HALF_PRECISION * penalty_eigenvalues[-1]))),
        ))
    return bounds


def _restricted_prior(prior: ScaleMixturePrior, infinite: frozenset[int]) -> tuple[ScaleMixturePrior, F64Array]:
    """The prior with the weights in ``infinite`` at lambda = infinity, and the basis K of the allowed x.

    At lambda_i = infinity block i's penalized directions are exactly zero, so x = K z with K an orthonormal
    basis of every such block's null space. The other blocks act on z
    through their factors times K, and any direction none of them penalizes is profiled.
    """
    if infinite == frozenset(range(len(prior.smoothing_blocks))):
        # The intersection of every penalty null space is already known. This also avoids the scale-dependent
        # numerical rank decision of a large SVD mistaking a weak proper annotation penalty for a free direction.
        allowed = prior.null_basis
    else:
        constraints = [np.zeros((0, prior.coefficient_size))]
        for position in sorted(infinite):
            block = prior.smoothing_blocks[position]
            embedded = np.zeros((block.factor.shape[0], prior.coefficient_size))
            embedded[:, block.coordinates] = block.factor
            constraints.append(embedded)
        constraint = np.vstack(constraints)
        if constraint.shape[0]:
            _left, singular, right = np.linalg.svd(constraint)
            rank = int(np.sum(singular > _EPSILON * max(constraint.shape) * float(singular[0])))
            allowed = right[rank:].T
        else:
            allowed = np.eye(prior.coefficient_size)
    blocks = []
    for position, block in enumerate(prior.smoothing_blocks):
        if position in infinite:
            continue
        embedded = np.zeros((block.factor.shape[0], prior.coefficient_size))
        embedded[:, block.coordinates] = block.factor
        blocks.append(SmoothingBlock(block.name, np.arange(allowed.shape[1]), embedded @ allowed))
    total = sum((block.matrix for block in blocks), np.zeros((allowed.shape[1], allowed.shape[1])))
    null_eigenvalues, null_vectors = np.linalg.eigh(total)
    scale = max(float(null_eigenvalues[-1]) if null_eigenvalues.size else 0.0, np.finfo(np.float64).tiny)
    null_basis = null_vectors[:, null_eigenvalues <= _EPSILON * allowed.shape[1] * scale]
    view = replace(prior, coefficient_map=prior.coefficient_map @ allowed, smoothing_blocks=tuple(blocks), null_basis=null_basis, anchor=None)
    if prior.anchor is not None:
        view = replace(view, anchor=prior.anchor.viewed(view.coefficient_map))
    return view, allowed


def _ascend_evidence(
    prior: ScaleMixturePrior,
    start_weights: F64Array,
    start: _Evidence,
    cavity: Cavity, correction: CurvatureCorrection,
    working_bytes: int,
    lower: F64Array,
    upper: F64Array,
    tolerance: float,
) -> tuple[F64Array, _Evidence]:
    """Trust-region quasi-Newton ascent of V(rho) inside [lower, upper], from a certified evidence ``start``.

    The model is V's gradient with a BFGS approximation of -V's Hessian: Laplace's part is known, and that of the lines' corrections is
    learned from what they were at each trial, accepted or not (Broyden's update). Each trial maximizes the model inside a
    radius, projected onto the bounds, and the radius follows the ratio of actual to predicted gain
    (Nocedal and Wright, Algorithm 4.1). A trial's x starts from the first-order predictor
    x_rho + (dx/drho) delta; a trial whose inner answer is not a certified maximum counts as V = -infinity.
    It stops when the model's predicted gain falls to ``tolerance`` nats, or the radius to half of double
    precision.
    """
    weights = np.clip(start_weights, lower, upper)
    current = start
    # Every acceptance is on the certified V, and the final stationarity check takes V's own gradient, its corrections' measured
    # (``_stationarity``). Laplace's gradient alone promised a rise at V's own maximum, at any radius: up to 12 trials in a row, each with
    # its lines, and none could rise.
    corrections = np.zeros_like(weights)
    gradient = current.gradient
    hessian = np.eye(weights.shape[0])
    radius = float(np.linalg.norm(gradient))
    while True:
        free = ~(((weights <= lower) & (gradient < 0.0)) | ((weights >= upper) & (gradient > 0.0)))
        if not np.any(free):
            return weights, current
        free_hessian = hessian[np.ix_(free, free)]
        if 0.5 * float(gradient[free] @ np.linalg.solve(free_hessian, gradient[free])) <= max(tolerance, _EPSILON * current.magnitude):
            return weights, current
        # A NaN radius cannot contract to the limit either.
        if not radius > _HALF_PRECISION * (1.0 + float(np.max(np.abs(weights)))):
            return weights, current
        step = np.zeros_like(weights)
        step[free] = _trust_region_step(free_hessian, gradient[free], radius)
        trial_weights = np.clip(weights + step, lower, upper)
        step = trial_weights - weights
        predicted = float(gradient @ step) - 0.5 * float(step @ hessian @ step)
        trial = _certified_evidence(prior, trial_weights, current.coefficients + current.responses @ step, cavity, correction, working_bytes, tolerance)
        actual = -np.inf if trial is None else trial.value - current.value
        log(f"PROBE ascent radius {radius:.3g} step {np.linalg.norm(step):.3g} predicted {predicted:.4g} actual {actual:.4g} "
            f"laplace {np.nan if trial is None else trial.laplace_value - current.laplace_value:.4g} tolerance {tolerance:.3g} weights {np.array2string(weights, precision=3)}")
        ratio = actual / predicted if predicted > 0.0 else -np.inf
        step_norm = float(np.linalg.norm(step))
        if not np.isfinite(ratio) or ratio < 0.25:
            radius = 0.25 * step_norm
        elif ratio > 0.75 and step_norm >= radius * (1.0 - _HALF_PRECISION):
            radius = 2.0 * radius
        if trial is not None and np.isfinite(actual) and step_norm > 0.0:
            unlearned = actual - (trial.laplace_value - current.laplace_value) - float(corrections @ step)
            corrections = corrections + unlearned / step_norm**2 * step
            gradient = current.gradient + corrections
        # A NaN realized change is no rise (``actual <= 0`` is False on NaN, which accepted it).
        if trial is None or not actual > 0.0:
            continue
        trial_gradient = trial.gradient + corrections
        gradient_change = gradient - trial_gradient
        curvature = float(step @ gradient_change)
        if curvature > 0.0:
            image = hessian @ step
            hessian = hessian - np.outer(image, image) / float(step @ image) + np.outer(gradient_change, gradient_change) / curvature
        weights, current, gradient = trial_weights, trial, trial_gradient


def _certified_evidence(
    prior: ScaleMixturePrior, log_smoothing: F64Array, start: F64Array, cavity: Cavity, correction: CurvatureCorrection, working_bytes: int, tolerance: float,
    screen: float | None = None,
) -> _Evidence | float | None:
    """V at the certified inner maximum that ``start`` leads to; None where it leads to none.

    With ``screen``, a Laplace V at or below it is returned as it is, a number, before its rho-gradient and its corrections are formed: a release
    trial (``_maximize_evidence``) then says what the weight gains, as against None, no value.

    One start is enough. The search comes from a fixed point of the outer loop, and x there is near the maximum it asks for. Two more, the flat
    density and the best of a grid of log-normals, took four fifths of all passes over the records. In 556 fits without linkage disequilibrium
    they raised the mean r2 by 1e-5; in 25 fits with it r2 was .0033 higher without them on average, and lower in none [sim-only]. They can find a better
    place: in one of those problems V ended 106 nats higher with them, r2 .911 against .907."""
    found = _evidence(prior, log_smoothing, start, cavity, correction, working_bytes, tolerance, screen=screen)
    return _corrected(prior, log_smoothing, found, cavity, correction, working_bytes, tolerance) if isinstance(found, _Evidence) else found


def _edge_evidence(
    prior: ScaleMixturePrior,
    weights: F64Array,
    infinite: frozenset[int],
    start: F64Array,
    cavity: Cavity, correction: CurvatureCorrection,
    working_bytes: int,
    tolerance: float,
    screen: float | None = None,
) -> tuple[F64Array, _Evidence] | float | None:
    """The certified evidence of the model with ``infinite`` at lambda = infinity, the other weights at
    ``weights``; with its restriction basis. ``screen``, and the number returned with it, as in ``_certified_evidence``."""
    view, allowed = _restricted_prior(prior, infinite)
    finite = [position for position in range(weights.shape[0]) if position not in infinite]
    evidence = _certified_evidence(view, weights[finite], allowed.T @ start, cavity, correction, working_bytes, tolerance, screen)
    return (allowed, evidence) if isinstance(evidence, _Evidence) else evidence


def _weight_trial(
    position: int, base: float, evidence: Callable[[], tuple[F64Array, _Evidence] | float | None]
) -> tuple[F64Array, _Evidence] | float | None:
    """``evidence``, V at one weight moved to or from its edge, with a line in the log: a search has two for each weight, and each can take
    minutes. ``gain`` is V less ``base``, the V it has to pass; none where no start has a value."""
    began, left = time.perf_counter(), _PASSES_LEFT.get()
    before = 0 if left is None else left[0]
    trial = evidence()
    value = trial[1].value if isinstance(trial, tuple) else trial
    timing(
        "weight_trial", time.perf_counter() - began, weight=position, passes=0 if left is None else before - left[0],
        gain="none" if value is None else f"{value - base:.4g}",
    )
    return trial


def _maximize_evidence(
    prior: ScaleMixturePrior,
    start_weights: F64Array,
    start_coefficients: F64Array,
    cavity: Cavity, correction: CurvatureCorrection,
    working_bytes: int,
    bounds: list[tuple[float, float]],
    tolerance: float,
    held_edges: frozenset[int] = frozenset(),
    held_finite: frozenset[int] = frozenset(),
    before: Mapping[frozenset[int], float] = MappingProxyType({}),
    found: dict[frozenset[int], float] | None = None,
) -> tuple[F64Array, F64Array, _Evidence, frozenset[int]]:
    """Maximize V over every weight in (0, infinity]: the interior by the trust-region ascent inside the resolvable
    range, and the lambda = infinity edge evaluated exactly (x confined to the block's null space), never by fitting
    at an extreme weight. Once the interior ascent converges, every finite weight is compared with its infinity edge,
    and the best edge that raises V past the tolerance is taken; an edge weight is released to the
    centre of its resolvable range when the certified V is higher there. That is one probe of the interior per
    block, not a proof over its range: a V below the edge at the centre and above it elsewhere in the range keeps
    the block at its edge, and what the fit then certifies is the stationarity it reached, as
    ``OuterFit`` says. There is no lambda = 0 edge (see the module
    docstring), so a start weight of -inf means its range's lower end, and one past its upper end the edge. Returns the log weights (+inf at an edge), x in full coordinates, V there, and the weights
    for which V had a value at a finite place: of any other the search knows nothing.

    ``before`` holds the V that trials gave with a smaller coupling of the moves (``hyper_step``), by the edges they had, and ``found`` takes this
    search's. V is an integral over x of exp(F - P - term), and the term only grows with the coupling, so such a trial has at most that V here: one
    that doesn't pass this search's V has lost already.
    """
    answered: set[int] = set()
    found = {} if found is None else found
    lower = np.array([bound[0] for bound in bounds])
    upper = np.array([bound[1] for bound in bounds])
    # A finite start weight past its range's resolvable end (the range moves with the data curvature at x: on
    # ENSG00000274602.5 [real] a block's weight of 2.27, found by an earlier search, lay past the range's upper end
    # at a later state) is clipped to the range, never remapped to the lambda = infinity edge: the edge's view
    # projects x onto the block's null space, where the outer state's certified maximum (with the block finite) is
    # no maximum, so the start failed and the search fell back to releasing every block at once, whose
    # maximizations collapsed; at the range's end V is the edge's to the tolerance by construction, with x kept.
    infinite = frozenset(int(position) for position in np.flatnonzero(start_weights == np.inf))
    weights = np.where(np.isin(np.arange(start_weights.shape[0]), list(infinite)), upper, np.clip(start_weights, lower, upper))
    coefficients = np.array(start_coefficients, dtype=np.float64, copy=True)
    entry = _edge_evidence(prior, weights, infinite, coefficients, cavity, correction, working_bytes, tolerance)
    if entry is None:
        # The warm weights (a fit on another lattice, or at a fold of their basin) can have no certified maximum:
        # the search then starts from the canonical start's weights, every edge released except the held ones (the
        # outer loop's refused releases; releasing them here tripped its invariant on the mean-field test problem,
        # seed 23 [sim-only]).
        log(f"eb plan: no certified maximum at the weights it came with, searched again from the middle of {len(bounds) - len(held_edges)} ranges")
        infinite = frozenset(held_edges)
        weights = np.where(np.isin(np.arange(start_weights.shape[0]), list(infinite)), upper, 0.5 * (lower + upper))
        entry = _edge_evidence(prior, weights, infinite, coefficients, cavity, correction, working_bytes, tolerance)
    if entry is None:
        raise FloatingPointError("no certified maximum at the starting penalty weights")
    # Blocks released from their edge below, once each per search: a block the ascent then returns to its edge is
    # not tried again; ``held_edges`` (``hyper_step``) are never released.
    released_once: set[int] = set(held_edges)
    while True:
        edges = infinite
        finite = np.array([position for position in range(len(bounds)) if position not in edges], dtype=np.int64)
        answered.update(finite.tolist())
        view, allowed = _restricted_prior(prior, infinite)
        finite_weights, evidence = _ascend_evidence(
            view, weights[finite], entry[1], cavity, correction, working_bytes, lower[finite], upper[finite], tolerance
        )
        weights[finite] = finite_weights
        coefficients = allowed @ evidence.coefficients
        current_value = evidence.value
        moved = False
        # Every finite weight is compared with its infinity edge, not only one the gradient points to: the certified V
        # can prefer an edge the Laplace gradient does not see. The best edge that raises V past the tolerance is taken.
        best_edge = None
        for position in (int(index) for index in finite):
            if position in held_finite:
                # The outer loop measured this block's move to its edge at its own fixed point and it lost.
                continue
            trial_infinite = infinite | {position}
            if before.get(trial_infinite, np.inf) <= current_value + tolerance:
                found[trial_infinite] = before[trial_infinite]
                continue
            trial = _weight_trial(position, current_value, functools.partial(
                _edge_evidence, prior, weights, trial_infinite, coefficients, cavity, correction, working_bytes, tolerance,
            ))
            if trial is not None:
                found[trial_infinite] = max(found.get(trial_infinite, -np.inf), trial[1].value)
            if trial is not None and trial[1].value > current_value + tolerance and (best_edge is None or trial[1].value > best_edge[1][1].value):
                best_edge = (trial_infinite, trial)
        if best_edge is not None:
            infinite, entry, moved = frozenset(best_edge[0]), best_edge[1], True
        if not moved:
            # An edge weight is released where the certified V at the centre of its resolvable range is above the
            # edge's by more than the tolerance. The centre is the weight at which the penalty's geometric-mean
            # eigenvalue matches the data's curvature (the log-midpoint of the two half-precision ends): the one
            # scale-free point where the two are commensurate. The range's upper end cannot release anything: the
            # penalty swamps the data there past half precision, so V is the edge's to the tolerance by
            # construction and its slope is O(e^-rho) (on the mean-field test problem V's interior maximum sits
            # mid-range, 2.7 nats above the edge on one class, with a slope of -0.0004 +- 0.06 at the upper end).
            # The Laplace form screens the centre (``_certified_evidence``): the corrections are taken only where the
            # Laplace V is itself above the edge, and the ascent from the centre then searches the interior. The
            # screen is a heuristic on the search, not a certificate: a correction can be positive (measured on
            # bench-real chr22 [real]: 2 of 89 on ENSG00000254709.8, the larger +0.55 nats, against 1-66 nats of
            # lowering elsewhere), so a trial whose Laplace V sits within such a correction below
            # the edge is missed, and the fit ends at the edge with its certificate as a local one. What the screen
            # buys: on ENSG00000274602.5 [real] the corrections are 59% of a 412 s fit.
            for position in sorted(edges):
                if position in released_once:
                    continue
                trial_infinite = infinite - {position}
                if before.get(trial_infinite, np.inf) <= current_value + tolerance:
                    found[trial_infinite] = before[trial_infinite]
                    answered.add(position)
                    continue
                trial_weights = weights.copy()
                trial_weights[position] = 0.5 * (lower[position] + upper[position])
                trial = _weight_trial(position, current_value, functools.partial(
                    _edge_evidence, prior, trial_weights, trial_infinite, coefficients, cavity, correction, working_bytes, tolerance,
                    screen=current_value + tolerance,
                ))
                if trial is None:
                    continue
                answered.add(position)
                found[trial_infinite] = max(found.get(trial_infinite, -np.inf), trial if isinstance(trial, float) else trial[1].value)
                if not isinstance(trial, float) and trial[1].value > current_value + tolerance:
                    released_once.add(position)
                    infinite, weights, entry, moved = frozenset(trial_infinite), trial_weights, trial, True
                    break
        if not moved:
            log_smoothing = weights.copy()
            log_smoothing[sorted(infinite)] = np.inf
            return log_smoothing, coefficients, evidence, frozenset(answered)
