"""Empirical Bayes: the search for the prior at fixed points of the posterior.

Outer loop (``fit_hyperparameters``). At a fixed point the evidence's
gradient in x is the fixed-cavity one, and its negative Hessian is the total
curvature B + S, with the cavities re-solved (``curvature_correction``). The loop
ascends one function, V(rho), with x its inner solve: the weights and x move
jointly to the maximum of V's local model (``hyper_step`` on the anchored
objective), accepted on V's realized gain above the tolerance, and x alone by
Newton on B + S at fixed weights, each step taken where E - P at the next fixed
point rises, or does not fall and the two gradients along it say it rises. It never moves by the fixed-cavity maximizer: that EM step solves
with A + S, and it overshoots where (A + S)^-1 (B + S) exceeds 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Generator, Sequence

import numpy as np
from scipy.linalg import solve_triangular

from sv_pgs._typing import F64Array
from sv_pgs.fit_journal import once, pause, recorded
from sv_pgs.line_integrals import _data_value
from sv_pgs.phase_timer import part
from sv_pgs.prior_curvature import CavityCoupling, CavityCurvature, CurvatureCorrection, NoResponse, _anchored, _response, curvature_correction
from sv_pgs.prior_evidence import (
    _Evidence, _best_certified, _coarse_targets, _corrected, _correction_slopes, _evidence, _first_radius, _gain_beyond,
    _maximize_evidence, _penalized, _prior_digest, _repeated, _restricted_prior, _smoothing_bounds, _split_null,
    _trust_region_step,
)
from sv_pgs.progress import log
from sv_pgs.scale_mixture import (
    _EPSILON, _HALF_PRECISION, MixtureHyperparameters, ScaleMixturePrior, _log_sum_exp, _penalty_matrix, _penalty_value,
    initial_hyperparameters, log_normal_hyperparameters, log_scale,
)
from sv_pgs.tilted_laws import PLAN_PASSES, _PASSES_LEFT, Cavity, PlanTooLong, _data_objective, _step_scoped, tilted_moments

EB_STALL_TRIALS = 8
"""The trials (fixed points of a joint or inner step) a model's empirical Bayes may take in a row with no certified rise
of V (no step accepted into a certified state: ``fit_hyperparameters``) before it ends where it is, uncertified. The
loop's own endings do not bound a walk outside every basin: the whole-genome arms reached plans 2-5 after 2-4 h of
EB without one, at about 45 minutes a trial [real]. On the CPU fixtures the longest such run in a fit that certified
was 4 trials and the walks that never certified ran 35-38 [sim]; twice the first. A start far outside every basin can
take longer: the normal-means fixture from smoothing weights 2.0 walks 17 trials before its first certified rise [sim],
and its test raises the budget. It is also the number of polished places in a row that a search may plan from while V
stays within their errors of the place it last rose to."""


@dataclass(frozen=True)
class HyperStep:
    """The result of one empirical-Bayes step at fixed cavities.

    ``evidence`` is V at the returned hyperparameters, and ``smoothing_gradient`` the largest |dV/drho| over
    weights not held at an edge or a bound of their range, from V's analytic
    gradient; ``stationarity_steps`` are the curvature's difference steps,
    ``stationarity_errors`` the gradient's error bounds, and ``stationarity_gain`` the weights' remaining gain
    (``_stationarity``: their Newton decrement, plus what a fold lets them climb; at most the tolerance when the
    step certified), with its parts ``stationarity_floor`` (the gain with exact correction slopes),
    ``stationarity_decrement`` (1/2 g'K^-1 g) and ``stationarity_fold`` (the folded weights'). ``tighten(budget)``
    re-checks the stationarity at the returned weights with the bound tightened to ``budget``, with no new search
    (None where that check finds a better side or no finite bound).
    """

    hyperparameters: MixtureHyperparameters
    evidence: float
    smoothing_gradient: float
    stationarity_steps: F64Array
    stationarity_errors: F64Array
    stationarity_gain: float
    stationarity_floor: float = np.inf
    stationarity_decrement: float = np.inf
    stationarity_fold: float = np.inf
    tighten: Callable[[float], "HyperStep | None"] | None = None
    # ``resolve(budget, C)``: this step with V at its returned weights certified to ``budget``, where a decision needs it.
    resolve: Callable[[float, "CurvatureCorrection"], "HyperStep | None"] | None = None
    # How the effects act together at this step's x, and this step with V at that (``hyper_step``).
    measured: Callable[[], "tuple[float, HyperStep] | None"] | None = None
    # Local numerical diagnostic for approximate evidence, not a joint log-normalizer error bound.
    evidence_error: float = 0.0
    # The weights for which V had a value at a finite place in this step's search (``_maximize_evidence``).
    tried: frozenset[int] = frozenset()

    def __getstate__(self) -> dict[str, object]:
        """Its numbers: what goes on from it needs the search that made it, and is over where the step leaves that search's process."""
        return {**vars(self), "tighten": None, "resolve": None, "measured": None}


@dataclass(frozen=True)
class _Stationarity:
    """The B-evidence's stationarity in the weights at a certified maximum x_rho (``_stationarity``).

    ``gradient`` is V's rho-gradient (the Laplace part's, exact, and the corrections' own slopes,
    ``_correction_slopes``) with its error ``error``; ``curvature`` the matrix -d2V/drho2 (differences of that
    gradient, off the diagonal of its Laplace part only, less what its errors leave open), of steps ``steps``;
    ``folds`` is, per weight, the distance within which its basin ends on the side its gradient climbs to (zero where
    it does not end); ``gain`` the remaining gain; ``better`` a side whose certified V is above the base's
    by more than the tolerance, both at their certified bounds (weights and evidence), when one was found.
    """

    gradient: F64Array
    error: F64Array
    curvature: F64Array
    steps: F64Array
    folds: F64Array
    gain: float
    better: tuple[F64Array, _Evidence] | None
    # The gain's parts: ``floor`` with exact correction slopes (E at its fixed part), ``decrement``
    # 1/2 g'K^-1 g on the open weights, ``fold`` the folded weights' (|g| + E) h; the rest of ``gain`` is E's.
    floor: float = np.inf
    decrement: float = np.inf
    fold: float = np.inf


def _full_gradient(
    view: ScaleMixturePrior, weights: F64Array, evidence: _Evidence, interior: F64Array, cavity: Cavity, working_bytes: int, targets: F64Array
) -> tuple[F64Array, F64Array]:
    """The certified V's rho-gradient and its error: the Laplace part's gradient (exact at x_rho) plus the
    corrections' own slopes to ``targets`` (``_correction_slopes``), each distinct input once per cavity, as ``_laplace_corrections``."""
    correction_slopes, correction_errors = _repeated(
        "slopes", cavity,
        (*_prior_digest(view), weights, evidence.coefficients, evidence.precision, evidence.responses, interior, targets, working_bytes),
        lambda: _correction_slopes(view, weights, evidence, interior, cavity, working_bytes, targets), held=None if view.anchor is None else view.anchor.correction,
    )
    return evidence.gradient + correction_slopes, correction_errors + _laplace_gradient_error(evidence)


def _laplace_gradient_error(evidence: _Evidence) -> F64Array:
    """The Laplace gradient's error per weight, which no slope target lowers: x_rho's own error moves it by its x-slope
    over x's error, sqrt(2 d) in the -H metric, bounded by the gradient's scale s_i times that radius (the same
    logistic bound as V's derivatives), plus the rounding of the objective."""
    radius = float(np.sqrt(2.0 * max(evidence.inner_decrement, 0.0)))
    return 0.5 * (evidence.effective_degrees + evidence.penalty_sizes) * radius + _EPSILON * evidence.magnitude


def _stationarity(
    view: ScaleMixturePrior,
    weights: F64Array,
    evidence: _Evidence,
    interior: F64Array,
    cavity: Cavity,
    correction: CurvatureCorrection,
    working_bytes: int,
    tolerance: float,
    budget: float = np.inf,
    certifying: bool = True,
) -> _Stationarity:
    """The weights' Newton decrement at a certified maximum, from V's analytic gradient (in place of
    central differences of V, which cannot certify where the base's inner basin ends within their step).

    ``budget`` is the gain the certificate leaves the weights (``HyperStep.tighten``): where the bound exceeds it only
    through the correction slopes' error, the slopes are resolved again to the error that meets it, for
    as long as every slope's error falls. Where it exceeds it even with exact slopes (``floor``), the slopes are not
    what stops the certificate. Infinite, the bound is reported as measured.

    Not ``certifying``, the curvature is the Laplace part's alone and the gain infinite: enough for a step, which V itself judges, and no
    certificate. The corrections' slopes at two more places per weight are most of what a check costs.

    The gradient is the Laplace part's (exact) plus the corrections' own slopes (``_correction_slopes``). The curvature
    is -dg/drho by a central difference per interior weight, x at its maximum on both sides (the corrections' mixed
    differences are left out of the local model). It is V's own gradient that is differenced: near V's maximum the
    Laplace part's slope and the corrections' cancel, and a second difference of the corrections, x moved to first
    order over 1e-4, was rounding (where V has curvature .13 it read -4 to 5). With the gradient's error E and V's
    derivatives in rho_i bounded by s_i = (edf_i + lambda_i ||R_i x||^2) / 2 (the logistic bound), a step h errs by
    h^2 s / 6 + E / h, least at h = (3 E / s)^(1/3); what the errors at the two places leave open, (E + E') / (2 h),
    and the truncation h^2 s / 6 come off the diagonal (E + E' over h and h s / 2 where only one side has a value). Where the side the gradient climbs has no certified maximum within h, the basin ends
    there: the difference is taken from the other side to the base, and the gain along that weight is at most
    (|g| + E) h, the most V can climb before the fold. Elsewhere the gain is the most the Newton decrement
    1/2 (g + d)'K^-1 (g + d)
    reaches over the gradient's error box |d| <= E on the other interior weights, 1/2 g'K^-1 g + |K^-1 g|'E +
    1/2 E'|K^-1|E, with K the symmetrized difference matrix; an indefinite K has no decrement (infinite gain),
    as an indefinite B + S has none for x. A side whose certified V beats the base's by the tolerance, both at their
    certified bounds, is returned as ``better`` at once: the base is then not the maximum, and the search resumes
    from it.

    This is a Newton decrement on the local model (K is a difference estimate), with an indefinite model refused: the
    same standard as the x-certificate, not a global curvature bound over the step.
    """
    count = weights.shape[0]
    # The gradient is taken at x_rho resolved to double precision, so x's own error barely enters it.
    refined = _corrected(view, weights, _evidence(view, weights, evidence.coefficients, cavity, correction, working_bytes, 0.0), cavity, correction, working_bytes, tolerance)
    base = evidence if refined is None else refined
    # Where no x is resolved to double precision (a ray along which the objective only approaches its supremum: the
    # density there is its limit's, and V is smooth in rho), the sides are asked for V to the tolerance, as the
    # base was. They start at the base's x, moved to first order, and so end with its decrement, whose error the step is chosen for.
    # Asked for more, they fail at every step down to the least.
    resolved = 0.0 if refined is not None else tolerance
    # The corrections' slopes first to the error the curvature bound s allows (cheap), for the gradient's sign; once
    # the difference curvature K is in, again where K asks for less: E^2 / (2 K) = tolerance / (4 n).
    coarse = _coarse_targets(base, interior, tolerance)
    gradient, error = _full_gradient(view, weights, base, interior, cavity, working_bytes, coarse)
    scale = np.maximum(0.5 * (base.effective_degrees + base.penalty_sizes), _EPSILON * base.magnitude)
    laplace_error = _laplace_gradient_error(base)
    limit = _HALF_PRECISION * (1.0 + float(np.max(np.abs(weights), initial=0.0)))

    def along(position: int, slope: F64Array, known: float, targets: F64Array) -> tuple[F64Array, float, float, float, tuple[F64Array, _Evidence] | None]:
        """K's column for one weight from V's gradients at two places along it, the lines' part in its own row only; what the errors of those
        slopes and the difference itself leave open of K (infinite where a slope is unmeasured); the step; the distance to a fold; and a better side."""
        own = np.arange(count) == position
        climb = 1.0 if slope[position] >= 0.0 else -1.0
        measured = bool(np.isfinite(known))
        lines = measured and certifying
        step = max(float(np.cbrt(3.0 * (known if measured else laplace_error[position]) / scale[position])), limit)
        if not np.isfinite(step):
            raise FloatingPointError("the B-evidence stationarity step is not finite")
        # A weight's penalty grows e-fold over a unit of rho, and its bound s with it: no step is longer.
        step = min(step, 1.0)
        while True:
            fold, places = 0.0, {0.0: (np.where(own & lines, slope, base.gradient), known)}
            for side in (climb, -climb):
                trial_weights = weights + side * step * own
                trial = _corrected(
                    view, trial_weights,
                    _evidence(view, trial_weights, base.coefficients + side * step * base.responses[:, position], cavity, correction, working_bytes, resolved),
                    cavity, correction, working_bytes, tolerance,
                )
                if trial is None:
                    fold = step if side == climb else fold
                    continue
                if trial.value - trial.error > evidence.value + evidence.error + tolerance:
                    return np.zeros(count), np.inf, step, fold, (trial_weights, trial)
                if not lines:
                    places[side * step] = trial.gradient, np.inf
                    continue
                beside, errors = _full_gradient(view, trial_weights, trial, own, cavity, working_bytes, targets)
                if not np.isfinite(errors[position]):
                    # A slope unmeasured at a side leaves the weight as open as one unmeasured at the base.
                    return along(position, base.gradient, np.inf, targets)
                places[side * step] = beside, float(errors[position])
            if len(places) > 1:
                break
            if not step > limit:
                raise FloatingPointError("the B-evidence has no certified maximum in one basin on either side of a fitted penalty weight")
            step = max(0.5 * step, limit)
        low, high = min(places), max(places)
        truncation = scale[position] * (step**2 / 6.0 if len(places) > 2 else 0.5 * step)
        return (places[low][0] - places[high][0]) / (high - low), (places[low][1] + places[high][1]) / (high - low) + truncation, step, fold, None

    curvature = np.zeros((count, count))
    steps, folds = np.zeros(count), np.zeros(count)
    inside = np.flatnonzero(interior)
    for position in inside:
        column, doubt, steps[position], folds[position], better = along(position, gradient, float(error[position]), coarse)
        if better is None and np.isfinite(doubt) and doubt > 0.5 * abs(column[position]):
            # The slopes' errors leave K open: they are taken as accurately as x's own error lets them be, past which they add nothing.
            finest = np.minimum(coarse, laplace_error)
            finer, finer_error = _full_gradient(view, weights, base, np.arange(count) == position, cavity, working_bytes, finest)
            if finer_error[position] < error[position]:
                gradient[position], error[position] = finer[position], finer_error[position]
                column, doubt, steps[position], folds[position], better = along(position, gradient, float(error[position]), finest)
        if better is not None:
            return _Stationarity(gradient, error, curvature, steps, folds, np.inf, better)
        curvature[:, position] = column
        if np.isfinite(doubt):
            # The certificate is held to the least curvature the slopes' errors allow.
            curvature[position, position] -= doubt
        else:
            error[position] = np.inf
    interior_count = max(inside.shape[0], 1)
    fine = np.sqrt(0.5 * tolerance * np.maximum(np.abs(np.diag(curvature)), _EPSILON * scale) / interior_count)
    tighter = interior & np.isfinite(error) & (fine < np.minimum(coarse, error))
    if np.any(tighter):
        refined_gradient, refined_error = _full_gradient(view, weights, base, tighter, cavity, working_bytes, np.minimum(coarse, fine))
        gradient = np.where(tighter, refined_gradient, gradient)
        error = np.where(tighter, refined_error, error)
    curvature[np.ix_(inside, inside)] = 0.5 * (curvature[np.ix_(inside, inside)] + curvature[np.ix_(inside, inside)].T)
    folded = interior & (folds > 0.0)
    open_ = np.flatnonzero(interior & ~folded)

    def terms(gradient: F64Array, fixed: F64Array, slopes: F64Array, curvature: F64Array) -> tuple[float, float, float, float, float]:
        """(alpha, beta, gamma, decrement, fold): the gain bound alpha + beta t + gamma t^2 for the gradient's error
        E = F + t E_c, 1/2 g'K^-1 g, and the folded weights' part at t = 1. On the open weights the bound
        is the most 1/2 (g + d)'K^-1 (g + d) reaches over the box |d| <= E, with the signed g:
        1/2 g'K^-1 g + |K^-1 g|'E + 1/2 E'|K^-1|E (|.| elementwise; K^-1's off-diagonals can be negative, where
        1/2 (|g| + E)'K^-1 (|g| + E) would understate it). On the folded weights it is (|g| + E) h. Infinite where a
        slope is unresolved or K is not positive definite (an indefinite model has no decrement, as an indefinite
        B + S has none for x)."""
        if not all(np.all(np.isfinite(values[interior])) for values in (gradient, fixed, slopes)):
            return np.inf, 0.0, 0.0, np.inf, np.inf
        alpha = float(np.sum((np.abs(gradient) + fixed)[folded] * folds[folded]))
        beta = float(np.sum(slopes[folded] * folds[folded]))
        fold = alpha + beta
        gamma = decrement = 0.0
        if open_.shape[0]:
            try:
                factor = np.linalg.cholesky(curvature[np.ix_(open_, open_)])
            except np.linalg.LinAlgError:
                return np.inf, 0.0, 0.0, np.inf, fold
            root = solve_triangular(factor, np.eye(open_.shape[0]), lower=True)
            inverse = root.T @ root
            absolute = np.abs(inverse)
            reach = np.abs(inverse @ gradient[open_])
            floor, error = fixed[open_], slopes[open_]
            decrement = 0.5 * float(gradient[open_] @ inverse @ gradient[open_])
            alpha += decrement + float(reach @ floor) + 0.5 * float(floor @ absolute @ floor)
            beta += float(reach @ error) + float(floor @ absolute @ error)
            gamma = 0.5 * float(error @ absolute @ error)
        return alpha, beta, gamma, decrement, fold

    # E's part no slope target lowers (x_rho's own error and the rounding), and the slopes' part above it.
    fixed = np.where(interior, _laplace_gradient_error(base), 0.0)
    alpha, beta, gamma, decrement, fold = terms(gradient, fixed, np.maximum(error - fixed, 0.0), curvature)
    gain = alpha + beta + gamma
    while np.isfinite(gain) and alpha <= budget < gain:
        # gain(t) rises in the slopes' error scale t (alpha, beta, gamma >= 0), from at most the budget at t = 0 to
        # above it at t = 1: its one root in [0, 1) is the error that meets the budget.
        room = budget - alpha
        scale_down = 2.0 * room / (beta + float(np.sqrt(beta * beta + 4.0 * gamma * room)))
        slopes = np.maximum(error - fixed, 0.0)
        tighter = interior & (slopes > 0.0)
        resolved = _full_gradient(view, weights, base, tighter, cavity, working_bytes, scale_down * slopes)
        new_gradient, new_error = (np.where(tighter, new, old) for new, old in zip(resolved, (gradient, error)))
        if not np.all(new_error[tighter] < error[tighter]):
            # A slope resolves no finer (its rounding floor, or its differences no longer agree): the bound stands.
            break
        gradient, error = new_gradient, new_error
        alpha, beta, gamma, decrement, fold = terms(gradient, fixed, np.maximum(error - fixed, 0.0), curvature)
        gain = alpha + beta + gamma
    return _Stationarity(gradient, error, curvature, steps, folds, gain, None, floor=alpha, decrement=decrement, fold=fold)


@part("weights")
@_step_scoped
def _searched_step(
    prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters, cavity: Cavity, correction: CurvatureCorrection, working_bytes: int, tolerance: float,
    held_edges: frozenset[int] = frozenset(),
    held_finite: frozenset[int] = frozenset(),
    release_provisional: bool = False,
) -> HyperStep:
    """``hyper_step`` with the moves' coupling as ``correction`` has it."""
    prior = _anchored(prior, correction, prior.coefficient_map @ hyperparameters.coefficients, cavity, working_bytes)
    start_objective = _data_objective(prior, hyperparameters.coefficients, cavity, working_bytes)
    bounds = _smoothing_bounds(prior, start_objective)
    # There is no lambda = 0 edge: a -inf start weight means its range's lower end.
    lowest = np.array([bound[0] for bound in bounds])
    hyperparameters = replace(
        hyperparameters, log_smoothing=np.where(hyperparameters.log_smoothing == -np.inf, lowest, hyperparameters.log_smoothing)
    )
    log_smoothing, coefficients, evidence, tried = _maximize_evidence(
        prior, hyperparameters.log_smoothing, hyperparameters.coefficients, cavity, correction, working_bytes, bounds, tolerance, held_edges, held_finite
    )
    final_infinite = frozenset(int(position) for position in np.flatnonzero(log_smoothing == np.inf))
    final_view, final_allowed = _restricted_prior(prior, final_infinite)
    finite_final = np.isfinite(log_smoothing)
    weights = log_smoothing[finite_final]
    lower = np.array([bound[0] for bound in bounds])[finite_final]
    upper = np.array([bound[1] for bound in bounds])[finite_final]
    evidence = replace(evidence, coefficients=final_allowed.T @ coefficients)
    interior = (weights > lower) & (weights < upper)
    # A search that released a block from its edge is provisional: the outer loop takes it at its own fixed point,
    # polishes x there, and its next hyper step at that state searches the weights afresh, so the released
    # weights' polish and stationarity certificate here would be discarded (on ENSG00000254709.8 [real] a release's
    # hyper step spent 67 s, most of it in the weights' certified moves and difference slopes, before the release
    # was refused at its fixed point). The step returns with an infinite stationarity gain, as a release's certificate
    # is never read.
    released = release_provisional and bool(np.any(finite_final & ~np.isfinite(hyperparameters.log_smoothing)))
    # The weights, evidence and check before a band move (below), until the check after it has judged it.
    band: tuple[F64Array, _Evidence, _Stationarity] | None = None
    recheck_structure = False
    # The curvature is measured once a step by the Laplace part's finds nothing more.
    certifying = False
    # The highest V the search was certified to have reached. V is read again at a place it moved to, and a second reading can
    # lie below the first by more than their errors: judged from the last reading alone, moves can then all rise while the
    # search goes round. A move has to rise above this too, and V is bounded, so the search ends. Two readings that agree
    # within their errors never come to this: the second one's upper bound is above it.
    reached = -np.inf
    while not released:
        interior = (weights > lower) & (weights < upper)
        check = _stationarity(final_view, weights, evidence, interior, cavity, correction, working_bytes, tolerance, certifying=certifying)
        if band is not None:
            if check.better is None and not check.gain < band[2].gain:
                # The band move did not lower the weights' Newton decrement (natural monotonicity): it is undone, and
                # the search ends at the weights before it, with their own interior (the moved weights' mask leaves out
                # a weight the move clipped to its range's end, whose stationarity the certificate then never reads).
                weights, evidence, check = band
                interior = (weights > lower) & (weights < upper)
                break
            band = None
        moved = check.better
        if moved is not None and not moved[1].value - moved[1].error > reached + tolerance:
            break
        structural_retry = False
        if moved is None and check.gain <= tolerance:
            if not recheck_structure:
                break
            # Polishing a finite weight can make an infinity edge worth releasing. Revisit those edges after
            # the finite weights settle; otherwise another identical call finds a better solution.
            moved = (weights, evidence)
            structural_retry = True
            recheck_structure = False
        if moved is None:
            # The stationarity calculation uses a resolved inner solution. Use that same accuracy for move
            # comparisons when a finite weight still needs to move; an obsolete error allowance can hide its gain.
            refined = _corrected(
                final_view, weights, _evidence(final_view, weights, evidence.coefficients, cavity, correction, working_bytes, 0.0),
                cavity, correction, working_bytes, tolerance,
            )
            if refined is not None:
                evidence = refined
            # Newton on the difference curvature over the weights whose basin does not end on their climbing side
            # (on its magnitude where it is indefinite), accepted only when the certified V rises by more than the tolerance.
            open_ = interior & ~(check.folds > 0.0)
            direction = np.zeros_like(weights)
            if np.any(open_):
                eigenvalues, eigenvectors = np.linalg.eigh(check.curvature[np.ix_(open_, open_)])
                magnitudes = np.maximum(np.abs(eigenvalues), _EPSILON * float(np.max(np.abs(eigenvalues))))
                direction[open_] = eigenvectors @ ((eigenvectors.T @ check.gradient[open_]) / magnitudes)
            step_length, rise = 1.0, float(check.gradient[open_] @ direction[open_])
            # On the way, a step whose slope promises no more than the tolerance is left to the measured curvature.
            while step_length * float(np.max(np.abs(direction), initial=0.0)) > _HALF_PRECISION * (1.0 + float(np.max(np.abs(weights)))) and (
                certifying or step_length * rise > tolerance
            ):
                trial_weights = np.clip(weights + step_length * direction, lower, upper)
                # The first-order predictor can carry x into a worse inner basin than the base's own: the trial is the
                # best certified maximum over the predictor, the base's x and the flat start.
                trial = _best_certified(
                    final_view, trial_weights,
                    [evidence.coefficients + evidence.responses @ (trial_weights - weights), evidence.coefficients,
                     final_allowed.T @ initial_hyperparameters(prior).coefficients],
                    cavity, correction, working_bytes, tolerance,
                )
                # The gain's lower bound (both values at their certified bounds, as ``_stationarity``'s better side) must
                # exceed the tolerance: a rise within the certificate's resolution is not resolved, and only a resolved
                # gain per move bounds the number of moves by V's range, so the search ends.
                least = -np.inf if trial is None else trial.value - trial.error
                before = max(evidence.value + evidence.error, reached)
                if least > before + tolerance:
                    moved = (trial_weights, trial)
                    break
                # The band: where the remaining gain is real but within the tolerance, no move resolves it.
                # The full Newton step is then taken on a certified rise, and kept only when the next check's decrement
                # falls (natural monotonicity): Newton's local convergence ends it, not the tolerance's count.
                if certifying and step_length == 1.0 and least > before:
                    moved = (trial_weights, trial)
                    band = (weights, evidence, check)
                    break
                step_length *= 0.5
        if moved is None:
            if certifying:
                break
            certifying = True
            continue
        # The check after a band move is compared with the one before it, so it is measured too.
        certifying = band is not None
        weights, evidence = moved
        reached = max(reached, evidence.value - evidence.error)
        if check.better is None and not structural_retry:
            recheck_structure = True
            continue
        # Revisit edges and structural starts after a better side or a settled finite-weight polish.
        # It keeps the move when the resumed search ends lower (a basin chosen by its corrected V), so V rises at every
        # pass and the loop ends.
        resumed_smoothing = log_smoothing.copy()
        resumed_smoothing[finite_final] = weights
        resumed_bounds = _smoothing_bounds(
            prior, _data_objective(prior, final_allowed @ evidence.coefficients, cavity, working_bytes)
        ) if structural_retry else bounds
        resumed = _maximize_evidence(
            prior, resumed_smoothing, final_allowed @ evidence.coefficients, cavity, correction, working_bytes, resumed_bounds, tolerance, held_edges, held_finite
        )
        tried = tried | resumed[3]
        if resumed[2].value > evidence.value:
            bounds = resumed_bounds
            log_smoothing, coefficients, evidence = resumed[0], resumed[1], resumed[2]
            final_infinite = frozenset(int(position) for position in np.flatnonzero(log_smoothing == np.inf))
            final_view, final_allowed = _restricted_prior(prior, final_infinite)
            finite_final = np.isfinite(log_smoothing)
            weights = log_smoothing[finite_final]
            lower = np.array([bound[0] for bound in bounds])[finite_final]
            upper = np.array([bound[1] for bound in bounds])[finite_final]
            evidence = replace(evidence, coefficients=final_allowed.T @ coefficients)
    log_smoothing = log_smoothing.copy()
    log_smoothing[finite_final] = weights
    if released:
        count = weights.shape[0]
        check = _Stationarity(
            gradient=np.zeros(count), error=np.zeros(count), curvature=np.zeros((count, count)), steps=np.zeros(count), folds=np.zeros(count),
            gain=np.inf, better=None,
        )

    return _checked_hyper_step(
        check, evidence, final_view, weights, interior, cavity, correction, working_bytes, tolerance, final_allowed, log_smoothing, tried,
    )


@recorded
def hyper_step(
    prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters, cavity: Cavity, correction: CurvatureCorrection, working_bytes: int, tolerance: float,
    held_edges: frozenset[int] = frozenset(),
    held_finite: frozenset[int] = frozenset(),
    release_provisional: bool = False,
) -> HyperStep:
    """Maximize the B-evidence over every penalty weight in [0, infinity], with x at the penalized maximum for each, to
    ``tolerance`` nats: the resolution the fit certifies (1/(2K) for a scorer with K posterior draws).

    The search steers by V's own Laplace gradient and accepts on the certified V (with B). At the end, V's
    stationarity is checked from its analytic gradient, corrections included, and a difference of that
    gradient per interior weight (``_stationarity``): while the weights' Newton decrement exceeds ``tolerance``, the
    search takes the Newton step, accepting steps whose gain's certified lower bound exceeds ``tolerance`` (so every
    such move gains a resolved amount: V is bounded above), and, where none does (the band: a real gain within the
    tolerance), the full Newton step on a certified rise, kept only when the next check's decrement falls (natural
    monotonicity, so Newton's local convergence ends it); a weight whose basin ends on its climbing side
    within the difference's step contributes the most V can climb before the fold.

    On the way the step is taken by the curvature of V's Laplace part. V's own, whose slopes cost most of a check, is measured
    where no such step gains more than ``tolerance``, and the search ends by it alone.

    The returned step's ``tighten`` re-checks its stationarity at the final weights with the bound tightened to a
    budget (``_stationarity``), with no new search.

    ``held_edges`` are blocks the search leaves at their lambda = infinity edge: those the outer loop released on
    this model's proposal and returned (``fit_hyperparameters``: x polished at the freed weights certified below
    the state it left), so the local model's account of that interior was measured and refuted at its own fixed
    point, which stands above what the model predicts here. ``held_finite`` are blocks the search never moves to
    their edge: those whose edge the outer loop took on this model's proposal and refused at its own fixed point
    (the same measurement, the other way: on the mean-field test problem the model put a block back at its edge
    from the interior state whose E stood 2.9 nats above the edge's, and the edge lost there by 0.14). With
    ``release_provisional`` (the outer loop's call), a search that released a block returns at once with an infinite
    stationarity gain: the outer loop takes the release at its own fixed point and its next hyper step there searches
    the weights afresh, so the released weights' polish and certificate here would be discarded; a standalone call
    keeps the full certificate.

    The search is over the evidence's local model about the fixed point at ``hyperparameters.coefficients``, where
    ``correction`` was solved (``_Anchor``): x_rho maximizes F - P less the response's term (``_response``), whose curvature
    A + s C + S is the one V's determinant takes, so V is the Laplace evidence of one integrand.

    How the effects act together is measured where the search ends (``HyperStep.measured``). Where that lowers V there, the search starts again
    from x_k with it. The term only grows with that coupling and is 0 at x_k whatever it is, so the step is a place where the measured V is no
    lower than the search had it, and so no lower than where the search began, to ``tolerance``.
    """
    try:
        while True:
            step = _searched_step(prior, hyperparameters, cavity, correction, working_bytes, tolerance, held_edges, held_finite, release_provisional)
            assert step.measured is not None
            found = step.measured()
            if found is None:
                return step
            ratio, judged = found
            if not judged.evidence < step.evidence - tolerance:
                return judged
            log(f"eb hyper step: the moves' coupling is {ratio:.4g}, not {correction.ratio:.4g}: V {judged.evidence:.6g}, not {step.evidence:.6g}; searched again with it")
            correction = correction.coupled(ratio)
    finally:
        # A number per variant and node, formed anew where the step is asked for more.
        if correction.start is not None:
            correction.start.cache_clear()


def _checked_hyper_step(
    check: _Stationarity, evidence: _Evidence, final_view: ScaleMixturePrior, weights: F64Array, interior: F64Array,
    cavity: Cavity, correction: CurvatureCorrection, working_bytes: int, tolerance: float, final_allowed: F64Array,
    log_smoothing: F64Array, tried: frozenset[int],
) -> HyperStep:
    """The step at ``evidence`` (V at the returned weights, as resolved so far) with the stationarity ``check``;
    its ``tighten`` and ``resolve`` compose, each keeping what the other resolved. The factory is a module function:
    a local recursive ``checked`` captured itself, its anchored view and correction, keeping the derivatives and
    posterior's device arrays alive until cyclic GC even after the outer loop replaced the step."""

    @recorded
    def tighten(budget: float) -> HyperStep | None:
        """This step with its stationarity bound tightened to ``budget`` at its final weights; None where the
        check then finds a better side or no finite bound (the search, not the bound, is what is left there)."""
        tightened = _stationarity(final_view, weights, evidence, interior, cavity, correction, working_bytes, tolerance, budget)
        if tightened.better is not None or not np.isfinite(tightened.gain):
            return None
        return _checked_hyper_step(
            tightened, evidence, final_view, weights, interior, cavity, correction, working_bytes, tolerance, final_allowed, log_smoothing, tried,
        )

    def measured() -> tuple[float, HyperStep] | None:
        """The coupling of the means' moves to this step's x, by one genotype product, and this step with V there at it. None where V doesn't depend on
        it to the tolerance."""
        response = _response(final_view, evidence.coefficients, cavity, working_bytes)
        if correction.coupling is None or response.open <= tolerance:
            return None
        ratio = correction.coupling(tilted_moments(final_view, MixtureHyperparameters(evidence.coefficients, weights), cavity, working_bytes).mean)
        moved = response.value - response.at_ratio(ratio)
        known = replace(evidence, value=evidence.value + moved, laplace_value=evidence.laplace_value + moved)
        assert final_view.anchor is not None
        coupled = correction.coupled(ratio)
        return ratio, _checked_hyper_step(
            check, known, _anchored(final_view, coupled, final_view.anchor.center, cavity, working_bytes), weights, interior, cavity, coupled, working_bytes, tolerance,
            final_allowed, log_smoothing, tried,
        )

    @recorded
    def resolve(budget: float, tightened: CurvatureCorrection) -> HyperStep | None:
        """This step with V at its returned weights certified to ``budget`` with C from ``tightened``: x
        re-maximized to the inner tolerance that budget asks (the determinant's first-order move under x's remaining
        decrement), then the line integrals resolved to it; the stationarity check as it stands. None where V has no
        certified value there."""
        assert final_view.anchor is not None
        finer = tightened.coupled(correction.ratio)
        view = _anchored(final_view, finer, final_view.anchor.center, cavity, working_bytes)
        refined = _evidence(view, weights, evidence.coefficients, cavity, finer, working_bytes, budget)
        resolved = _corrected(view, weights, refined, cavity, finer, working_bytes, budget)
        if resolved is None:
            return None
        return _checked_hyper_step(
            check, resolved, view, weights, interior, cavity, finer, working_bytes, tolerance, final_allowed, log_smoothing, tried,
        )

    return HyperStep(
        hyperparameters=MixtureHyperparameters(coefficients=final_allowed @ evidence.coefficients, log_smoothing=log_smoothing),
        evidence=evidence.value,
        smoothing_gradient=float(np.max(np.abs(check.gradient[interior]), initial=0.0)),
        stationarity_steps=check.steps,
        stationarity_errors=check.error,
        stationarity_gain=check.gain,
        stationarity_floor=check.floor,
        stationarity_decrement=check.decrement,
        stationarity_fold=check.fold,
        tighten=tighten,
        resolve=resolve,
        measured=measured,
        evidence_error=evidence.error,
        tried=tried,
    )


# ------------------------------------------------------------------ the outer loop


@dataclass(frozen=True)
class FixedPoint:
    """A model's certified fixed point at a prior's hyperparameters: each variant's cavity, what the cavities' linear response
    there adds to the curvature (valid until the next fixed point is solved), q's mean, ``precision_norm(d)`` = d' Sigma^-1 d in
    q's posterior metric, and the effective number of effects p_eff = sum_j P_j Var_q(beta_j).

    Where one fixed point holds several independently scored models sharing x (the pooled arm's genes),
    ``precision_norm`` returns one move per model and ``effective_effects`` their p_eff: the prediction check then
    holds each model to its own budget, so no model uses another's (fit-api P1)."""

    cavity: Cavity
    curvature: CavityCurvature
    mean: F64Array
    precision_norm: Callable[[F64Array], float | F64Array]
    effective_effects: float | F64Array
    # Puts the oracle back at this fixed point, where it offers that: the outer loop restores its state's point before
    # every trial, so a trial's fixed point is a function of its hyperparameters and the state, warm from the state,
    # never of the refused trials before it (a mean-field solve warm from a refused trial's q reached another fixed
    # point at the state's own hyperparameters on ENSG00000274602.5 [real]: V 867.7 against the state's 819.7, which
    # the path gain along x cannot see, so the trial was refused and the fit ended uncertified).
    restore: Callable[[], None] | None = None
    # The evidence's part this fixed point carries beyond the fixed-cavity F = sum_j log Z_j, where the oracle knows
    # it: at a mean-field fixed point q_j is the tilted law of its pseudo-likelihood, so ELBO = F + G with G the
    # pseudo-likelihoods' Gaussian part (-n/2 log 2 pi sigma^2 - (|r|^2 + sum_j |x_j|^2 v_j) / 2 sigma^2 - sum_j
    # E_q log l_j), whose x-gradient at fixed q is zero: E = F + G has the fixed-cavity gradient and is one function
    # across fixed points, so two states' E differ exactly by their values plus offsets (``_path_gain``), with no
    # path integral, and a release polished at its own fixed point is judged on a comparable value
    # (``settle_release``; V alone moved by 48 nats between two fixed points 2.4 nats of ELBO apart on
    # ENSG00000274602.5 [real]). NaN where the oracle gives none: the path integral then.
    evidence_offset: float = np.nan
    # How far E is expected to stand at other hyperparameters above its value here, before their fixed point is solved
    # (``_expected_rise``). None where the oracle can't tell.
    rise: Callable[[MixtureHyperparameters], float] | None = None
    # How the effects' moves act together (``CavityCoupling``). None where they don't: independent effects.
    coupling: CavityCoupling | None = None


@recorded
def _moves(start: FixedPoint, end: FixedPoint) -> F64Array:
    """How far q's mean goes from one fixed point to the other, in the first one's posterior metric: one move per model scored by itself."""
    return np.atleast_1d(np.asarray(start.precision_norm(end.mean - start.mean), dtype=np.float64))


FixedPoints = Callable[[Sequence[MixtureHyperparameters]], Sequence["FixedPoint | None"]]
"""Each model's certified fixed point at its hyperparameters, warm from the previous call (from the state's point
where the points offer ``restore``); None for a model where none is reached."""


@dataclass
class Course:
    """What one model's fit has been through, over every stage and every fit it was continued from: ``open``, which stages
    ended without meeting their criterion, and why; by their names, the penalty weights for which a plan had a value of V
    at a finite place (``tried``) and those whose planned release was taken back (``refused``), which the outer loop writes as it goes, so
    a loop that raises leaves them; and ``fell``, the most a stage ended below an earlier place of its own
    (``OuterFit.fell``). A plan tries a weight at infinity at the middle of its range only (``_maximize_evidence``), so a
    weight tried in vain can still have an optimum. On another lattice a weight is another weight, not tried yet."""

    open: list[str] = field(default_factory=list)
    tried: set[str] = field(default_factory=set)
    refused: set[str] = field(default_factory=set)
    fell: float = 0.0


@dataclass(frozen=True)
class OuterFit:
    """One model's certified empirical Bayes.

    ``remaining_gain`` is what the last check still found, in nats: the gain V's local model predicts from the last
    state to the weights' maximum, the weights' remaining stationarity gain beyond it, and that prediction's measured
    error (``fit_hyperparameters``); it is at most the tolerance. ``newton_decrement`` is x's own decrement at the
    last state, 1/2 g'(B + S)^-1 g. ``prediction_move`` is the posterior-mean move of the certifying step in q's
    posterior metric, against ``prediction_tolerance`` = 1 / K = 2 tolerance, i.e. KL(q || q') = move / 2 <= 1 / (2K)
    nats (K = 1 / (2 tolerance) draws; in evidence units, as every other certificate, so it stays defined where p_eff
    collapses). A certified fit's ``hyperparameters`` are that step's, from the last state: its own V and curvature
    are not formed (they would cost another curvature solve), so the terms above are the state's, V at the step is its
    local model's to within the model's measured error, and q there is within that KL of the state's. ``iterations``
    counts accepted steps, ``halvings`` the trials refused (by the test, or for having no fixed point), and
    ``unresolved`` those of them that had no fixed point at all, so a loop that keeps refusing near its answer is
    visible in the certificate.

    ``fixed_point_term_measured`` is False while the decisions charge the fixed points' own error along the steps as
    zero (the oracles' perturbation probes are not wired yet); callers treat such a fit as uncertified
    even where ``certified`` holds.
    """

    hyperparameters: MixtureHyperparameters
    step: HyperStep
    newton_decrement: float
    remaining_gain: float
    prediction_move: float
    prediction_tolerance: float
    iterations: int
    halvings: int
    unresolved: int
    # The remaining gain at every outer evaluation, in order: the outer rate.
    history: tuple[float, ...]
    # False when the loop stopped at double precision without certifying (``remaining_gain`` over the tolerance, or the
    # prediction move unchecked): an honest fit, which callers count and report as uncertified, never as certified.
    certified: bool = True
    fixed_point_term_measured: bool = False
    # Why an uncertified fit ended where its own record does not say (the no-progress budget, ``EB_STALL_TRIALS``):
    # a line for its certificate's refusals; empty otherwise.
    refusal: str = ""
    # How far, in nats, the loop's last certified state lies below an earlier one, both on this prior: that one's V less its
    # error, less this one's V and its error. 0 where the errors cover the difference, or no V can be compared (none at the
    # end, or fixed points without ``FixedPoint.evidence_offset``).
    fell: float = 0.0
    # V at the loop's last state and that value's error, in the units that compare fixed points; NaN where it has none.
    evidence: float = np.nan
    evidence_error: float = np.nan


@dataclass(frozen=True)
class _NewtonB:
    """The evidence's quadratic model at x with fixed weights, in the weights' restricted coordinates: the
    fixed-cavity gradient g (the evidence's own at a fixed point) and B + S's spectrum."""

    view: ScaleMixturePrior
    allowed: F64Array
    log_smoothing: F64Array
    origin: F64Array
    gradient: F64Array
    total: F64Array
    eigenvectors: F64Array
    eigenvalues: F64Array
    definite: bool
    decrement: float
    # The rounding of the penalized objective at x with the cavities held.
    rounding: float = 0.0


@recorded
def _penalized_gradient(prior: ScaleMixturePrior, weights: F64Array, coefficients: F64Array, cavity: Cavity, working_bytes: int) -> F64Array:
    """The fixed-cavity gradient of the penalized objective in x: at a fixed point, the evidence's."""
    objective = _data_objective(prior, coefficients, cavity, working_bytes, hessian_too=False)
    return _penalized(prior, objective, weights, _penalty_matrix(prior, weights), cavity, working_bytes, coefficients)[1]


@part("inner")
def _newton_b(
    prior: ScaleMixturePrior, log_smoothing: F64Array, coefficients: F64Array, point: FixedPoint, correction: CurvatureCorrection, working_bytes: int
) -> _NewtonB:
    """The quadratic model of the evidence at x with the weights ``log_smoothing`` (edges included): g, and the
    total curvature B + S, never the fixed-cavity one. ``decrement`` is 1/2 g'(B + S)^-1 g where B + S is positive
    definite (a strict maximum's certificate), and infinite elsewhere (a point that is not a maximum certifies
    nothing, however small g is)."""
    infinite = frozenset(int(position) for position in np.flatnonzero(log_smoothing == np.inf))
    view, allowed = _restricted_prior(prior, infinite)
    weights = log_smoothing[np.isfinite(log_smoothing)]
    origin = allowed.T @ coefficients
    objective = _data_objective(view, origin, point.cavity, working_bytes)
    value, gradient, hessian, _term = _penalized(view, objective, weights, _penalty_matrix(view, weights), point.cavity, working_bytes, origin)
    # At the fixed point the correction makes A + S exactly B + S.
    total = -hessian + correction.on(view.coefficient_map)
    total = 0.5 * (total + total.T)
    rounding = objective.rounding + _EPSILON * abs(value)
    narrowing = _split_null(view, origin, total)[1]
    beyond = _gain_beyond(view, weights, origin, narrowing, value, rounding, np.inf, point.cavity, working_bytes)
    if narrowing.shape[1]:
        # No step goes along a direction on which the evidence is at its limit: it has no gradient there and the largest curvature. What
        # is left along it is counted whole.
        others = np.eye(total.shape[0]) - narrowing @ narrowing.T
        gradient = others @ gradient
        total = others @ total @ others + float(np.linalg.norm(total)) * (narrowing @ narrowing.T)
    eigenvalues, eigenvectors = np.linalg.eigh(total)
    definite = bool(eigenvalues[0] > 0.0)
    components = eigenvectors.T @ gradient
    return _NewtonB(
        view=view, allowed=allowed, log_smoothing=log_smoothing, origin=origin, gradient=gradient, total=total, eigenvectors=eigenvectors,
        eigenvalues=eigenvalues, definite=definite, rounding=rounding,
        decrement=0.5 * float(np.sum(components * components / eigenvalues)) + beyond if definite else np.inf,
    )


def _same_point(first: MixtureHyperparameters, second: MixtureHyperparameters) -> bool:
    """Whether two outer states are one to double precision's resolution: the same edges, and x and the finite weights
    within half precision of their size (the resolution every step test of the outer loop reads x at)."""
    first_weights, second_weights = np.asarray(first.log_smoothing, dtype=np.float64), np.asarray(second.log_smoothing, dtype=np.float64)
    if not np.array_equal(np.isfinite(first_weights), np.isfinite(second_weights)) or not np.array_equal(
        first_weights[~np.isfinite(first_weights)], second_weights[~np.isfinite(second_weights)]
    ):
        return False
    finite = np.isfinite(first_weights)
    for one, other in ((first.coefficients, second.coefficients), (first_weights[finite], second_weights[finite])):
        if one.size and float(np.max(np.abs(one - other))) > _HALF_PRECISION * (1.0 + float(np.max(np.abs(one)))):
            return False
    return True


def _trial(newton: _NewtonB, step: F64Array) -> MixtureHyperparameters:
    return MixtureHyperparameters(coefficients=newton.allowed @ (newton.origin + step), log_smoothing=newton.log_smoothing)


def _proposal(newton: _NewtonB, radius: float) -> F64Array:
    """The step: the maximizer of the quadratic model inside ``radius`` (More and Sorensen): Newton's (B + S)^-1 g
    where B + S is positive definite and that step fits, the boundary maximizer otherwise, which follows B + S's
    negative curvature out of a saddle. The radius binds the definite case too: Newton's step divides each
    direction's gradient by its own curvature, and on a direction the data barely curve (the log-normal family at
    the lambda = infinity edge, curvature 3e-5 against a gradient of 0.02 on the mean-field test problem) it is
    hundreds of units long, which the acceptance test cannot refuse: it lands where the density has collapsed onto
    one lattice node, every derivative is at rounding, and the vanished gradient reads as a maximum."""
    return _trust_region_step(newton.total, newton.gradient, radius, spectrum=(newton.eigenvalues, newton.eigenvectors))


@part("inner")
def _inner_step(newton: _NewtonB, radius: float, rises: Callable[[F64Array], bool]) -> tuple[float, F64Array]:
    """The step inside ``radius``, halved until E - P is expected to rise along it (``rises``), and its radius. The quadratic reaches too far where
    the data barely curve, and a fixed point at an absurd prior takes minutes. What is expected has the gradient at x, so a short enough step rises."""
    resolution = _HALF_PRECISION * (1.0 + float(np.max(np.abs(newton.origin))))
    while True:
        proposal = _proposal(newton, radius)
        length = float(np.linalg.norm(proposal))
        if not (np.isfinite(length) and length > resolution) or rises(proposal):
            return radius, proposal
        radius = 0.5 * length


def _predicted_gain(newton: _NewtonB, proposal: F64Array) -> float:
    """The quadratic model's gain along ``proposal``, g's - s'(B + S)s / 2: the trust-region ratio's denominator. It is
    finite where B + S is indefinite, as the Newton decrement there is not (a trust step on |B + S| predicts a positive
    gain wherever g is not zero)."""
    return float(newton.gradient @ proposal) - 0.5 * float(proposal @ newton.total @ proposal)


def _ratio_defined(realized: float, predicted: float) -> bool:
    """Whether the trust-region ratio of the ``realized`` gain to the ``predicted`` one is defined and positive: both
    gains finite and positive, and their quotient finite. Two finite gains can still give an infinite ratio, as a
    prediction of 1e-320 against a realized 1e-3 does."""
    return bool(np.isfinite(realized) and realized > 0.0 and np.isfinite(predicted) and predicted > 0.0 and np.isfinite(realized / predicted))


def _next_radius(newton: _NewtonB, proposal: F64Array, radius: float, length: float, realized: float, resolution: float) -> float:
    """The trust radius after an accepted inner step of ``length`` inside ``radius``, from the model's measured
    agreement along it (the trust-region update; Nocedal and Wright, Numerical Optimization, 2nd ed., Section 4.1, its
    thresholds replaced by the measured error). A step that stopped short of the radius (Newton's, fitting) keeps it.
    One that reached it: the model predicted m = g's - s'(B + S)s / 2 and the gain realized was G, so the model's
    relative error there is e = |1 - G / m|, known no better than the realized gain's own resolution (e >= resolution
    / m). The model is the quadratic Taylor model, whose remainder is cubic in the length, so its relative error grows
    linearly with the length, e L' / L at L'; the realized gain m(L') (1 - e L' / L), with m(L') growing linearly in
    L' on the boundary of the trust region, is largest at L' = L / (2 e). So the radius goes to L / (2 e) where that is
    past doubling (the polish on bench-sim chr22 [sim] spent four fixed points doubling from the Cauchy radius 4 to 32
    before Newton's step fitted), and doubles otherwise, as an accepted step always did: shrinking the radius after an
    accepted step left three certificate tests uncertified. A measured error of one half or more (the model
    mispredicted the step by half, or the realized gain fell) supports no longer step, L / (2 e) <= L, so the radius
    holds. Where the ratio of the realized gain to the predicted one is undefined (either gain not finite, or a
    prediction of no gain) the radius holds too: it grows only after a step whose ratio is finite and good (the caller
    refuses such a step before it gets here, and keeps the radius after a step that measured no gain of V,
    ``fit_hyperparameters``). Doubling there let a walk with no certified value at either end take its radius from
    0.332 to 130 in six accepted steps of "decrement inf indefinite, gain nan", and the next trial's dual solve needed
    25,018 columns, which no device held [real, aou-m3f-y1 hyperlipidemia]. The extrapolation needs the error measured:
    where the model's deviation from the realized gain is within the gain's resolution, the cubic term is unseen and
    L / (2 e) at e = resolution / m is no bound (the mode objective's gain is resolved to rounding, so that radius was
    some 1e13 L, and the next Newton step on the weak directions ran thousands of units and the fit never
    ended), so the radius doubles."""
    if length < radius * (1.0 - _HALF_PRECISION):
        return radius
    predicted = _predicted_gain(newton, proposal)
    if not (np.isfinite(realized) and np.isfinite(resolution) and np.isfinite(predicted) and predicted > 0.0):
        return radius
    deviation = abs(1.0 - realized / predicted)
    error = max(deviation, resolution / predicted)
    if not error < 0.5:
        return radius
    return max(2.0 * radius, radius / (2.0 * deviation)) if deviation * predicted > resolution else 2.0 * radius


def _penalized_evidence(view: ScaleMixturePrior, weights: F64Array, coefficients: F64Array, point: FixedPoint, working_bytes: int) -> float:
    """E - P at ``coefficients`` (in ``view``, at log ``weights`` below infinity) and their fixed point; NaN where the oracle
    gives E no value."""
    if not np.isfinite(point.evidence_offset):
        return np.nan
    value = _data_value(view, coefficients, point.cavity, working_bytes) + float(point.evidence_offset)
    return value - _penalty_value(view, weights, coefficients)[0]


def _entering_weights(start: MixtureHyperparameters, trial: MixtureHyperparameters) -> F64Array:
    """The log weights at which a trial from a place without V is compared with that place: the trial's, the start's own where the trial's
    is infinite (x has no roughness left there), and none where both are."""
    own = np.where(start.log_smoothing < np.inf, start.log_smoothing, -np.inf)
    return np.where(trial.log_smoothing < np.inf, trial.log_smoothing, own)


def _entering_gain(
    prior: ScaleMixturePrior, start: MixtureHyperparameters, trial: MixtureHyperparameters, cavity: Cavity, correction: CurvatureCorrection, working_bytes: int,
) -> tuple[float, float]:
    """What the plan's model expects of such a trial, the start's cavities held: the rise of F - P, and -1/2 s'Cs for the cavities'
    response. The second is a quadratic and grows with the distance, whether the response does or not."""
    weights = _entering_weights(start, trial)
    before, after = (
        _data_value(prior, end.coefficients, cavity, working_bytes) - _penalty_value(prior, weights, end.coefficients)[0] for end in (start, trial)
    )
    along = (prior.coefficient_map @ (trial.coefficients - start.coefficients))[:, None]
    return after - before, -0.5 * float(correction.on(along)[0, 0])


def _expected_rise(prior: ScaleMixturePrior, start: MixtureHyperparameters, point: FixedPoint, trial: MixtureHyperparameters) -> float:
    """How far E - P is expected to rise from ``start``, solved as ``point``, to ``trial`` before that is solved, with the same weights in P
    (``_entering_weights``). Without bound where the oracle can't tell."""
    if point.rise is None:
        return np.inf
    weights = _entering_weights(start, trial)
    before, after = (_penalty_value(prior, weights, end.coefficients)[0] for end in (start, trial))
    return point.rise(trial) - (after - before)


def _enters_lower(
    prior: ScaleMixturePrior, start: MixtureHyperparameters, start_point: FixedPoint, trial: MixtureHyperparameters, trial_point: FixedPoint,
    working_bytes: int, tolerance: float,
) -> bool:
    """Whether the start stands above the trial in E - P with the same weights in P (``_entering_weights``). False where E has no value.
    A trial at finite weights was placed as the maximum there, so its basin is then the worse one. A right step to infinity can be
    refused too, since V's determinants are not compared: x then climbs from the start, and V judges the next one."""
    weights = _entering_weights(start, trial)
    before, after = (
        _penalized_evidence(prior, weights, end.coefficients, point, working_bytes) for end, point in ((start, start_point), (trial, trial_point))
    )
    return after < before - tolerance


def _inner_step_agreement(start_gradient: F64Array, end_gradient: F64Array, proposal: F64Array) -> tuple[float, float]:
    """Local trapezoid gain for the objective whose gradient defines the inner Newton step.

    This is a trust-region diagnostic, not an evidence-error bound. Inner mode polishing
    optimizes the penalized profile objective; its gradient omits the Laplace determinant
    and directional corrections. Comparing that quadratic prediction with corrected V
    mixes objectives. V's absolute error can also dwarf a valid local step indefinitely.
    Endpoint gradients give the exact gain for a quadratic and a local approximation
    otherwise; final acceptance continues to use the separate corrected objective.
    """
    terms = (np.asarray(start_gradient) + np.asarray(end_gradient)) * np.asarray(proposal) / 2.0
    gain = float(np.sum(terms))
    operations = terms.size + 2
    rounding = operations * np.finfo(np.float64).eps
    scale = float(np.sum((np.abs(start_gradient) + np.abs(end_gradient)) * np.abs(proposal) / 2.0))
    return gain, rounding / (1.0 - rounding) * scale


def _cauchy_radius(newton: _NewtonB) -> float:
    """The outer loop's first trust radius on B + S (``_first_radius``), a step counting as one from half of double precision of x."""
    resolution = _HALF_PRECISION * (1.0 + float(np.max(np.abs(newton.origin))))
    return _first_radius(newton.gradient, (newton.eigenvalues, newton.eigenvectors), resolution, newton.rounding)


@dataclass(frozen=True)
class _State:
    """V's formula at an outer state (x_j, rho_j) and its fixed point, with x_j itself, not re-maximized:
    W_j = E(x_j) - P(x_j) + 1/2 log|S|_+ - 1/2 log|B_j + S|_N + T_j, which V(rho_j) is within ``error`` of
    (x_j's own decrement and its first-order move of the determinant and the corrections, and their rounding:
    ``_evidence``'s and ``_corrected``'s error at x_j). E's value is not needed: ``value`` is W_j with the
    fixed-cavity F_j(x_j) in E's place (the units ``hyper_step``'s V takes at this fixed point), ``rest`` is
    W_j - F_j(x_j), and E's change between two states is the path integral of ``gradient`` (the evidence's
    x-gradient, the fixed-cavity one at a fixed point), corrected by B's change along the step (``fixed_curvature``
    A_j and ``correction`` C_j, in full x). ``decrement`` is x's own Newton decrement delta_j; ``polished`` marks a
    state whose x inner steps have taken to its maximum at rho_j to the certificate's resolution; ``tail`` is the
    remaining gain the inner steps' own geometric contraction bounds where they end (``fit_hyperparameters``:
    a profile that approaches its supremum along a ray, E_inf - c e^{-t/tau}, gives Newton steps of one length
    with gains falling by a fixed ratio r, and its remaining gain is the last gain times r / (1 - r), twice the
    Newton decrement there; zero where the decrement is the bound)."""

    value: float
    rest: float
    gradient: F64Array
    fixed_curvature: F64Array
    correction: CurvatureCorrection
    error: float
    decrement: float
    polished: bool = False
    tail: float = 0.0
    # The fixed point's ``FixedPoint.evidence_offset``: ``value`` + ``offset`` is E's units across fixed points.
    offset: float = np.nan
    # Whether an inner step below x's resolution ended the polish here: no further polish lowers the decrement.
    at_resolution: bool = False


@recorded
@part("evidence")
def _outer_state(
    prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters, point: FixedPoint, correction: CurvatureCorrection, working_bytes: int, tolerance: float
) -> _State | None:
    """``_State`` at ``hyperparameters`` = (x_j, rho_j) and its fixed point, where ``correction`` was solved; None where
    B_j + S has no certified determinant at x_j (x_j is not inside a basin of V's integrand)."""
    data = _data_objective(prior, hyperparameters.coefficients, point.cavity, working_bytes)
    # As in ``hyper_step``: a -inf weight means its range's lower end.
    lowest = np.array([bound[0] for bound in _smoothing_bounds(prior, data)])
    log_smoothing = np.where(hyperparameters.log_smoothing == -np.inf, lowest, hyperparameters.log_smoothing)
    infinite = frozenset(int(position) for position in np.flatnonzero(log_smoothing == np.inf))
    # Restricted first, anchored second: the anchor asks C on the view's own directions (at an all-edge state two per
    # class, not the lattice's K per class), and the correction's lazy solve keeps them for the hyper step's full
    # anchor. The order is exact: z_k is the same in every view, and ``_restricted_prior`` re-anchors a restricted
    # view with the same correction and center.
    view, allowed = _restricted_prior(prior, infinite)
    view = _anchored(view, correction, prior.coefficient_map @ hyperparameters.coefficients, point.cavity, working_bytes)
    weights = log_smoothing[np.isfinite(log_smoothing)]
    place = allowed.T @ hyperparameters.coefficients
    evidence = _evidence(view, weights, place, point.cavity, correction, working_bytes, tolerance, maximize=False)
    corrected = None if evidence is None else _corrected(view, weights, evidence, point.cavity, correction, working_bytes, tolerance)
    if corrected is None:
        # Which test failed: B + S is not finite, or has a direction that is not down, or neither and another term is not resolved.
        total = -_penalized(view, _data_objective(view, place, point.cavity, working_bytes), weights, _penalty_matrix(view, weights), point.cavity, working_bytes, place)[2]
        if np.all(np.isfinite(total)):
            eigenvalues = np.linalg.eigvalsh(total)
            reason = f"B + S has eigenvalues {eigenvalues[0]:.3g} to {eigenvalues[-1]:.3g}, " + (
                "the determinant or the anchor's term is not certified" if evidence is None else "a line integral misses its tolerance"
            )
        else:
            reason = "B + S is not finite"
        log(f"eb state: no certified value at |x| {np.linalg.norm(place):.4g}: {reason}")
        return None
    mapping = prior.coefficient_map
    fixed = -(mapping.T @ data.hessian @ mapping)
    return _State(
        value=corrected.value, rest=corrected.value - data.value, gradient=mapping.T @ data.gradient, fixed_curvature=0.5 * (fixed + fixed.T),
        correction=correction, error=corrected.error, decrement=evidence.inner_decrement, offset=float(point.evidence_offset),
    )


@part("gain")
def _path_gain(prior: ScaleMixturePrior, start: _State, end: _State, move: F64Array) -> tuple[float, float]:
    """(G, eps): V's realized gain from ``start`` to ``end`` over the step ``move`` = x_end - x_start, and its
    resolution. Where a fixed point carries no value of E, E's change is estimated by the trapezoid rule of its path
    integral with its Euler-Maclaurin end correction, (g_start + g_end)'s / 2 + s'(B_end - B_start)s / 12 (exact where E is
    quartic along s), and the end correction's size |s'(B_end - B_start)s| / 12 is charged as the rule's resolution.
    That charge is the next term's size, not a bound on the omitted ones: an E whose end derivatives vanish to
    second order while it rises along s (10t^3 - 15t^4 + 6t^5 on [0, 1]) has estimate 0 and
    charge 0 against a gain of 1. The penalty and the determinant terms change in closed form (the states'
    ``rest``), and eps adds both states' own errors. The fixed points' gradient error along s (their perturbation
    probes) is not charged yet (``OuterFit.fixed_point_term_measured``).

    Where both fixed points carry E's offset (``FixedPoint.evidence_offset``), as the full-data fit's do, the gain is
    exact, (value + offset)_end - (value + offset)_start, with both states' errors as its resolution: no path
    integral, no end correction, and the same E across fixed points."""
    if np.isfinite(start.offset) and np.isfinite(end.offset):
        return (end.value + end.offset) - (start.value + start.offset), start.error + end.error
    if not np.any(move):
        return end.rest - start.rest, start.error + end.error
    along = (prior.coefficient_map @ move)[:, None]

    def curvature(state: _State) -> float:
        return float(move @ state.fixed_curvature @ move) + float(state.correction.on(along)[0, 0])

    end_correction = (curvature(end) - curvature(start)) / 12.0
    gain = 0.5 * float((start.gradient + end.gradient) @ move) + end_correction + end.rest - start.rest
    return gain, abs(end_correction) + start.error + end.error


def _remaining_gain(predicted: float, model_error: float, state: _State, step: HyperStep, tolerance: float) -> float:
    """The gain that may be left at ``state``: ``predicted``, from V there to the end of the weights' search, the model's
    measured error on such a prediction, and what more work can lower. Infinite where that end lies below the state for
    certain: the search began at the state, so it did not end at the maximum of V's model, and a fall bounds no gain."""
    if predicted + state.error + step.evidence_error < -tolerance:
        return np.inf
    return predicted + model_error + state.tail + state.error + step.evidence_error + step.stationarity_gain


def _rises(gain: float, resolution: float, end: _State, tolerance: float) -> bool:
    """Whether a move whose realized gain is ``gain`` with ``resolution`` (``_path_gain``: both states' errors) raises
    V(rho) by more than ``tolerance`` at its lower bound.

    A state's error is two-sided, and its share x's own decrement delta is not: V(rho_end) is the evidence at the
    maximizer of E - P at rho_end, where E - P is at least its value at x_end, so x_end short of that maximizer
    leaves V(rho_end) above W_end by about delta_end, never below. Only the rest of the end's error
    (the determinant's and the corrections' first-order move with x, and the rounding) can put V(rho_end) below
    W_end; the start's whole error bounds how far V(rho_start) lies above W_start. So the lower bound of V's rise is
    the gain less its resolution plus the end's decrement. A joint trial ends at the x the model placed, short of
    its maximum at the trial's own fixed point by a decrement that is most of the trial state's error (up to 0.5 nats
    on the repository's mean-field fixtures): charged as a fall, it refused rises the trial had resolved (3 of the 80
    refused joint trials there), and x was then polished and the step planned and solved again."""
    return gain - resolution + end.decrement > tolerance


def _halved_reach(slope: float, predicted: float, fraction: float) -> float:
    """The largest gain the halvings of a refused joint step (half of ``fraction`` and shorter: the next is tried at
    half, each shorter one only after it) reach under the quadratic q(f) = s f + c f^2 along the segment through the
    state's slope s and the model's gain ``predicted`` for the whole step (c = predicted - s): q at half the fraction,
    or the quadratic's peak where it falls before that, and never below zero. With s twice x's decrement delta (a
    Newton step in x alone) and a prediction delta + g (x's polish and the step's own gain g), the half step reaches
    3 delta / 4 + g / 4, so from an unpolished state, whose error is at least delta, no halving clears that error
    unless g exceeds delta."""
    curvature = predicted - slope
    half = 0.5 * fraction
    reach = max(0.0, slope * half + curvature * half * half)
    if curvature < 0.0 and 0.0 < slope / (2.0 * -curvature) < half:
        reach = max(reach, slope * slope / (4.0 * -curvature))
    return reach


@dataclass(frozen=True)
class _OuterTrial:
    """A pending outer trial: the joint step to ``hyperparameters`` at ``fraction`` of its segment (``newton`` None;
    ``predicted`` the model's gain pi_k for the whole step, ``realized`` the previous, longer halving's realized
    gain), or an inner x step at the state's weights (``newton``, its ``proposal`` and trust ``radius``, and whether
    it ``polishes`` x after a refused joint trial or leaves a saddle). ``remaining`` and ``certifying`` are the
    state's certificate."""

    hyperparameters: MixtureHyperparameters
    step: HyperStep | None
    remaining: float
    certifying: bool
    fraction: float = 1.0
    predicted: float = np.nan
    realized: float = -np.inf
    newton: _NewtonB | None = None
    proposal: F64Array | None = None
    radius: float = np.nan
    polishes: bool = False
    # A joint trial from a state where V's formula has no certified value (x_k outside every basin of its integrand at
    # rho_k): it enters one, accepted where the trial's state is certified and not below x_k (``_enters_lower``).
    enters: bool = False
    # The tolerance the weights were searched to when this trial was planned (``weight_tolerances``).
    weights_tolerance: float = np.nan
    # A halving that moves the step's finite weights by its fraction as well, from rho_k, not at rho-hat: taken once
    # a halving at rho-hat had no certified value (``fit_hyperparameters``).
    blended: bool = False


def _cubic_maximum(low: tuple[float, float, float], high: tuple[float, float, float]) -> tuple[float, float]:
    """Where the cubic through two places' values and slopes, up at ``low`` and down at ``high``, is highest between them, and its value there."""
    width = high[0] - low[0]
    chord = (high[1] - low[1]) / width
    second = (3.0 * chord - 2.0 * low[2] - high[2]) / width
    third = (low[2] + high[2] - 2.0 * chord) / (width * width)
    along = min(low[2] / (np.sqrt(second * second - 3.0 * third * low[2]) - second), width)
    return low[0] + along, low[1] + along * (low[2] + along * (second + along * third))


def _uphill(place: float, lowest: float, highest: float, step: float, tolerance: float) -> Generator[float, tuple[float, float], None]:
    """Search uphill from ``place`` for the maximum of a smooth function on [lowest, highest]: yields each place it asks for and is sent the
    value and the slope there. The caller keeps the highest.

    It goes uphill by ``step``, doubling, until the slope turns, or ends where the range does. Between the last two places it then
    asks for the maximum of the cubic through their values and slopes, or for the middle where the last ask left more than half
    of what was between them. It ends where that cubic promises at most ``tolerance`` and the last ask came out as its own
    cubic said (to ``tolerance`` in either value), or where the slopes leave at most ``tolerance`` between the places. The cubic's
    promise counts only between places less than two of the first ``step`` apart: over more, the whole rise and fall of the evidence
    can lie between two asks beside its flat end. A slope alone ends nothing for the same reason."""
    near, promised = (place, *(yield place)), 2.0 * step
    while True:
        ahead = min(max(near[0] + float(np.copysign(step, near[2])), lowest), highest)
        if near[2] == 0.0 or ahead == near[0]:
            return
        far = (ahead, *(yield ahead))
        if far[2] * near[2] <= 0.0:
            break
        near, step = far, 2.0 * step
    low, high = sorted((near, far))
    as_expected = halve = False
    while low[2] > 0.0 > high[2]:
        width = high[0] - low[0]
        ask, expected = _cubic_maximum(low, high)
        if (as_expected and width < promised and expected - max(low[1], high[1]) <= tolerance) or width * max(low[2], -high[2]) <= tolerance:
            return
        if halve:
            ask, expected = 0.5 * (low[0] + high[0]), np.nan
        asked = (ask, *(yield ask))
        as_expected = abs(asked[1] - expected) <= 2.0 * tolerance
        low, high = (asked, high) if asked[2] > 0.0 else (low, asked)
        # The middle leaves half, to its last digit: that digit doesn't ask for another middle.
        halve = not halve and high[0] - low[0] > 0.5 * width


@dataclass(frozen=True)
class _Highest:
    """Where one model's search of one number found the most: the number, the value there, its hyperparameters and fixed point."""

    place: float
    value: float
    hyperparameters: MixtureHyperparameters
    point: FixedPoint


def _highest(
    prior: ScaleMixturePrior, searches: Sequence[Generator[float, tuple[float, float], None]], trial: Callable[[int, float], MixtureHyperparameters],
    gain: Callable[[int, float, F64Array], tuple[float, float]], fixed_points: FixedPoints, working_bytes: int, label: str,
) -> list[_Highest]:
    """Each model's evidence at its fixed point, searched along one number by its ``_uphill`` of ``searches``: ``trial`` gives a model's
    hyperparameters at a number, and ``gain`` what is added to the evidence there and the sum's slope, from the evidence's fixed-cavity gradient
    (the envelope theorem, as in ``fit_hyperparameters``). The highest value asked for is returned and the oracle left at its fixed point."""
    asked = [next(search) for search in searches]
    highest: list[_Highest | None] = [None] * len(searches)
    solves = [0] * len(searches)
    running = list(range(len(searches)))
    while running:
        trials = [kept.hyperparameters if kept is not None and model not in running else trial(model, asked[model]) for model, kept in enumerate(highest)]
        points = fixed_points(trials)
        for model in list(running):
            point = points[model]
            solves[model] += 1
            if point is not None:
                objective = _data_objective(prior, trials[model].coefficients, point.cavity, working_bytes, hessian_too=False)
                added, slope = gain(model, asked[model], objective.gradient)
                value = objective.value + float(point.evidence_offset) + added
                kept = highest[model]
                if kept is None or value > kept.value:
                    highest[model] = _Highest(asked[model], value, trials[model], point)
                try:
                    asked[model] = searches[model].send((value, slope))
                    continue
                except StopIteration:
                    pass
            kept = highest[model]
            if kept is None:
                raise FloatingPointError("a starting point has no certified fixed point")
            running.remove(model)
            if kept.point.restore is not None:
                kept.point.restore()
            log(f"eb {label}: model {model}: {kept.place:.4g}, evidence {kept.value:.6f}, {solves[model]} fixed points" + (", the last refused" if point is None else ""))
    return [kept for kept in highest if kept is not None]


def _place_moves(prior: ScaleMixturePrior) -> F64Array:
    """d z / d place of a log-normal one spacing of the lattice wide: d eta / d place = t / spacing^2."""
    lattice = prior.log_variance_grid
    pooled = prior.coefficient_map[:, : prior.pooled_size]
    return pooled @ (pooled[: prior.grid_size].T @ (lattice - lattice.mean())) / (lattice[1] - lattice[0]) ** 2


def fit_place(
    prior: ScaleMixturePrior, mean_variances: Sequence[float], fixed_points: FixedPoints, working_bytes: int, tolerance: float
) -> list[MixtureHyperparameters]:
    """Each model's empirical Bayes over one number: the place of a log-normal one lattice spacing wide, which every class has, from
    the place whose mean of e^t is ``mean_variances``' (``initial_hyperparameters``). The oracle is left at the fixed points of what is returned.

    That is one Gaussian prior for every effect as nearly as the lattice holds it: at this width a sum over the nodes doesn't
    depend on where between them the centre lies (to 2 exp(-2 pi^2) of itself), and a narrower one snaps to a node. Every penalty
    weight is at infinity, where nothing is penalized, so V is the evidence at the fixed point. A place at the
    lattice's lower end is no effect. The highest place asked for is returned; it lies within ``tolerance`` of the maximum next to
    the start (``_uphill``), and another maximum is not looked for."""
    return [found.hyperparameters for found in _places(prior, mean_variances, fixed_points, working_bytes, tolerance)]


def _places(
    prior: ScaleMixturePrior, mean_variances: Sequence[float], fixed_points: FixedPoints, working_bytes: int, tolerance: float
) -> list[_Highest]:
    """``fit_place``'s search."""
    lattice, move = prior.log_variance_grid, _place_moves(prior)
    spacing = float(lattice[1] - lattice[0])
    # A log-normal's mean is exp(centre + width^2 / 2).
    centres = np.clip(np.log(mean_variances) - 0.5 * spacing * spacing, lattice[0], lattice[-1])
    return _highest(
        prior, [_uphill(float(centre), float(lattice[0]), float(lattice[-1]), spacing, tolerance) for centre in centres],
        lambda _model, place: log_normal_hyperparameters(prior, place, spacing), lambda _model, _place, gradient: (0.0, float(gradient @ move)),
        fixed_points, working_bytes, "place",
    )


FREQUENCY_SLOPE = (-0.5, 0.15)
"""The Gaussian prior, mean and standard deviation, of the slope of an effect's log prior variance per allele over log(Var(genotype) +
``RARE_VARIANCE``), so over log Var(genotype) among common variants. Published means there are -0.35 over 25 traits (Schoech et al. 2019, Nat Commun
10:790) and -0.58 over 44 (Zeng et al. 2021, Nat Commun 12:1164), with .08 between traits, and none of these traits lies near 0: the width holds
the methods' difference and the traits'."""
RARE_VARIANCE = 0.012
"""The variance of a genotype whose rarer allele has a frequency of .6 %, below which an effect's size hardly depends on frequency in the simulations
of selection of Schoech et al. 2019. Neither paper has a measurement in people for rare variants alone."""
STRUCTURAL_SPREAD = 1.5
"""The standard deviation of the Gaussian prior, centred on 0, of the log ratio of a structural variant's prior effect variance to another
record's. Published ratios lie at 9 in the median of 105 traits and from 6.6 to 61.5 in the 31 where they are significant (Nguyen et al.
2026, a preprint), so 1.5 and up to 2.7 standard deviations from 0; centred on them, traits in which structural variants are nothing special lose accuracy."""


def fit_shift(
    prior: ScaleMixturePrior, mean_variances: Sequence[float], fixed_points: FixedPoints, working_bytes: int, tolerance: float, spread: float
) -> list[float]:
    """Each model's coefficient of the log prior variance on the one annotation of the one-class ``prior``: the maximum of the evidence of one
    variance for every effect and the coefficient's own prior, N(0, ``spread``^2).

    The place is found first, at 0 (``fit_place``). The coefficient is then searched along the line on which the effects' summed variance
    e^place sum_j u_j stays: the data say how large that sum is apart from how it is shared out, so the place is not searched again
    for each coefficient. With d_j the annotation, d place / d coefficient = -sum_j u_j d_j / sum_j u_j there. As with the place, it is the
    maximum next to the start, and another one is not looked for."""
    places = [found.place for found in _places(prior, mean_variances, fixed_points, working_bytes, tolerance)]
    lattice, move, annotation = prior.log_variance_grid, _place_moves(prior), prior.scale_design[:, 0]
    total = float(_log_sum_exp(prior.log_variance_offset, axis=0))

    def shared_out(model: int, shift: float) -> tuple[float, float]:
        """The place at ``shift`` on the line, and its derivative: none where the line leaves the lattice, whose end the place then keeps."""
        log_variances = prior.log_variance_offset + shift * annotation
        summed = float(_log_sum_exp(log_variances, axis=0))
        place = places[model] + (total - summed)
        held = float(np.clip(place, lattice[0], lattice[-1]))
        return held, -float(np.exp(log_variances - summed) @ annotation) if held == place else 0.0

    def trial(model: int, shift: float) -> MixtureHyperparameters:
        started = log_normal_hyperparameters(prior, shared_out(model, shift)[0], float(lattice[1] - lattice[0]))
        started.coefficients[-1] = shift
        return started

    def gain(model: int, shift: float, gradient: F64Array) -> tuple[float, float]:
        along = float(gradient[-1]) + shared_out(model, shift)[1] * float(gradient @ move)
        return -0.5 * (shift / spread) ** 2, along - shift / spread**2

    searches = [_uphill(0.0, -np.inf, np.inf, spread, tolerance) for _place in places]
    return [found.place for found in _highest(prior, searches, trial, gain, fixed_points, working_bytes, "shift")]


@_step_scoped
def fit_hyperparameters(
    prior: ScaleMixturePrior, starts: Sequence[MixtureHyperparameters], fixed_points: FixedPoints, working_bytes: int, tolerance: float,
    courses: Sequence[Course] = (),
) -> list[OuterFit]:
    """Every model's empirical Bayes at its fixed point, run until its remaining gain on the computed V is within
    ``tolerance`` nats (Newton-B, never plain EM), as the ascent of one function: V(rho), the
    Laplace evidence of the weights with its line-integral corrections, with x its inner solve.
    The tolerance is a numerical convergence criterion on that computed V, not a bound on its error
    against the exact evidence (``_line_corrections``).

    At a fixed point x_k the evidence's x-gradient is the fixed-cavity g and its negative Hessian the total
    curvature B = A + C, so its local model there is F_k - 1/2 (x - x_k)'C(x - x_k), which ``hyper_step`` searches
    (``_Anchor``): its V is V's own model at x_k. The fixed-cavity maximizer (the EM step) solves with A + S instead:
    to first order it maps the error e to (I - (A + S)^-1 (B + S)) e, which diverges wherever that pencil has an
    eigenvalue above 2, and where A + S is indefinite the fixed-cavity objective has no maximum near x at all.

    Each outer iteration, at the state (x_k, rho_k) and its fixed point:
    - ``hyper_step`` maximizes the model over the weights, to rho-hat and the model's own maximizer x there; the model
      predicts V to gain pi_k = V_k(rho-hat) - W_k, with W_k V's formula at the state itself (``_outer_state``).
    - The joint trial (rho-hat, x) is solved for its fixed point and its own B, and V's realized gain along the step
      measured (``_path_gain``). It is accepted when that gain less its resolution, with the trial's own decrement
      credited (``_rises``: x short of its maximum leaves V above W, never below), exceeds ``tolerance``: V(rho) then
      rises by more than the fit's resolution at every accepted joint step, so there are at most
      (V* - V(rho_0)) / tolerance of them. A refused joint trial is halved along its segment at rho-hat (where that
      keeps the edges) while each halving raises the realized gain; once a halving at rho-hat has no certified value,
      the later halvings move the finite weights by the same fraction, so they tend to the certified state, not to
      (x_k, rho-hat), and halve while a trial has no certified value or its gain is positive and rising. From a state
      where V's formula has no certified value (x_k outside every basin of its integrand at rho_k, as at an arbitrary
      start) the joint trial enters one: it is accepted where the trial's own state is certified and not below x_k, and
      every accepted joint step lands in a certified state, so only an inner step can leave one (and one from a state
      whose error is mostly x's decrement is refused where it would).
    - Otherwise x takes inner steps at rho_k. An inner step ascends L_rho, not V (a function of the weights alone),
      so L_rho's own values at the fixed points decide wherever they differ by more than ``tolerance``, which each is
      solved to: a rise above the step's start is accepted, a fall below the walk's highest value is refused. Between
      them, and where the oracle gives no value, the trapezoid rule of the gradient's path integral decides. The
      step maximizes the model inside a radius (More and Sorensen), starting at the Cauchy step's length on |B + S|,
      ``_cauchy_radius``; a refused one halves, and one along which the evidence isn't expected to rise is halved before its
      fixed point is solved (``_inner_step``).
      After a refused joint trial they polish x at rho_k until a step halves to double precision, and the state is
      planned once more; where ``hyper_step`` finds no certified maximum (a saddle), one accepted inner step leads to
      a new plan.
    A model is certified when its state is inside a basin, the predicted gain plus the weights' remaining stationarity
    gain and the prediction's measured error (the model's realized remainder at its last whole joint trial and both
    values' own errors) is at most ``tolerance``, and the joint trial then moves q's mean by at most 1 / K in q's
    posterior metric, KL(q || q') <= 1 / (2K) nats (the certificate includes the prediction change; in
    evidence units), at the trial's own fixed point. With K = 1 / (2 tolerance)
    posterior draws that is the scorer's own Monte Carlo resolution. A trial that fails
    the check is taken as an ordinary joint trial. Where the weights' stationarity bound is what stops the
    certificate, it is tightened to the share the rest leaves it (``HyperStep.tighten``). A polished state whose
    joint trial is refused again, or an inner step that halves to double precision at a saddle's weights with an
    evaluated step, is returned uncertified with its measured remaining gain.

    On return the oracle's state is each model's returned fixed point (it is solved there once more where the last
    trial was elsewhere). ``courses`` (one per model) take what the plans tried and what was taken back.
    """
    count = len(starts)
    courses = courses or [Course() for _model in range(count)]
    names = [block.name for block in prior.smoothing_blocks]
    # The highest V each model has certified, less its error, in units that compare fixed points.
    heights = [-np.inf] * count
    hyperparameters = list(starts)
    points = list(fixed_points(hyperparameters))
    if any(point is None for point in points):
        raise FloatingPointError("a starting point has no certified fixed point")

    def solve_state(trial: MixtureHyperparameters, point: FixedPoint) -> tuple[CurvatureCorrection, _State | None]:
        correction = curvature_correction(prior, trial.coefficients, point.cavity, point.curvature, working_bytes, tolerance, point.coupling)
        state = _outer_state(prior, trial, point, correction, working_bytes, tolerance)
        if state is not None and not (np.isfinite(state.value) and np.isfinite(state.error)):
            state = None
        pause()
        return correction, state

    try:
        solved = [solve_state(start, point) for start, point in zip(hyperparameters, points)]
    except NoResponse as error:
        raise FloatingPointError(f"a starting point's fixed point has no response: {error}") from error
    corrections = [correction for correction, _state in solved]
    states = [state for _correction, state in solved]
    # The lists own the current states; the construction temporary must not keep the first corrections and their
    # posteriors alive for the entire fit after those lists move to later fixed points.
    del solved
    fits: list[OuterFit | None] = [None] * count
    pending: list[_OuterTrial | None] = [None] * count
    radii: list[float | None] = [None] * count
    # The last accepted inner step's state and the highest E - P its walk reached: it holds only while the state stands.
    peaks: list[tuple[MixtureHyperparameters | None, float]] = [(None, np.nan)] * count
    iterations, halvings, unresolved = [0] * count, [0] * count, [0] * count
    # |G - pi| at the model's last whole joint trial: the local model's measured error (unknown before the first).
    remainders = [np.inf] * count
    # A release (the step frees an edge weight) is taken as its weights' move first, at x_k and its fixed point
    # (the fixed point does not depend on the weights), and x then follows by inner steps at the freed weights; the
    # joint step stands where x's certified V at the freed weights, once polished, is above the state's it left by
    # more than the tolerance and both errors (``_rises``). ``anchors`` holds that state (and the step's predicted gain) until
    # then, and ``refused_releases`` the blocks a model was returned from, which its next hyper steps hold at their
    # edge (``hyper_step``'s ``held_edges``): the interior there was measured at its own fixed point and lost.
    anchors: list[tuple[MixtureHyperparameters, FixedPoint, CurvatureCorrection, _State, float] | None] = [None] * count
    # What each model's last plan was made from (``plan``: a plan made twice from one state ends the fit).
    planned_at: list[tuple[F64Array, F64Array, bool, frozenset[int], frozenset[int]] | None] = [None] * count
    refused_releases: list[set[frozenset[int]]] = [set() for _model in range(count)]
    # The blocks a model's hyper step moved to their edge and the joint trial refused at its own fixed point: its
    # next hyper steps keep them finite (``hyper_step``'s ``held_finite``).
    refused_edges: list[set[int]] = [set() for _model in range(count)]
    # The gain promised by refused moves of a weight from or to its edge that had no certified value to judge them by.
    # Later plans hold those blocks, so their gain no longer contains it, and nothing has shown that it is not there.
    # A promise is for all its step moved, and a later plan may still gain a part of it elsewhere: the sum can then count
    # that part twice, which can only refuse a certificate.
    unjudged = [0.0] * count
    # Each model's last evaluated hyper step: the certificate an uncertified return at the family's boundary reports.
    last_steps: list[HyperStep | None] = [None] * count
    # The realized gains of each model's consecutive accepted inner steps at its current weights (``_State.tail``).
    inner_gains: list[list[float]] = [[] for _model in range(count)]
    # A provisional release has its own polish; a refused release restores the anchor's gain history.
    anchor_gains: list[list[float]] = [[] for _model in range(count)]
    # Whether the model's last whole joint trial had no certified state: no fixed point, or none certified at it.
    whole_uncertifiable: list[bool] = [False] * count

    def tail_of(model: int) -> float:
        """The remaining gain the last two inner gains' contraction bounds: g r / (1 - r) with r their ratio, where
        two gains are measured and the ratio is below one (the geometric tail of a profile approaching its
        supremum along a ray); infinite where the gains do not contract, zero where none is measured yet."""
        gains = inner_gains[model]
        if len(gains) < 2:
            return 0.0
        previous, last = gains[-2], gains[-1]
        if last <= 0.0:
            return 0.0
        if previous <= 0.0:
            return np.inf
        rate = last / previous
        return last * rate / (1.0 - rate) if rate < 1.0 else np.inf
    # The tolerance each model's weights are searched to: the fit's, until a decision finds their remaining gain is what
    # stops the certificate and their bound cannot be tightened to the share the rest leaves (``decide``).
    weight_tolerances = [tolerance] * count
    # The decrement each model's x is polished to: the fit's tolerance, until a decision finds the state's own error
    # (whose floor is x's decrement there) is what stops the certificate and no re-certification lowers it to the
    # share the rest leaves (``decide``): x then polishes further, to that share.
    polish_tolerances = [tolerance] * count
    # The weights at which a polish was last asked for the state's error, and that error (``sharper``).
    blurred: list[tuple[bytes, float]] = [(b"", np.inf)] * count
    # Whether the oracle's last solve for the model was elsewhere than the point it returns.
    displaced = [False] * count
    histories: list[list[float]] = [[] for _model in range(count)]
    # The trials each model has taken since its last certified rise of V (a step accepted into a certified state): its
    # no-progress budget (``EB_STALL_TRIALS``).
    stalled = [0] * count
    # V at the polished place it last rose to for certain, that value's error, and the polished places planned from since.
    # An accepted step only shows that x's objective rose: V can fall again on the way to the next polished place, or
    # not move at all, and a search that takes such a step after every refused trial would never use up its trials.
    risen: list[tuple[float, float, int]] = [(-np.inf, 0.0, 0)] * count
    # The certified state a polish left where x's decrement was within half its error. A walk that finds no basin
    # again ends there, as a stalled release ends at its anchor, rather than returning the uncertified departure.
    departures: list[tuple | None] = [None] * count

    def progressed(model: int) -> None:
        stalled[model] = 0
        departures[model] = None

    def segment_reach(model: int, segment: F64Array, fraction: float, gain: float) -> float:
        """The largest gain any shorter fraction of a refused joint step can reach, under the quadratic model of the
        gain along the segment through the state's slope (the B-model's gradient at rho_k along it) and the realized
        gain at ``fraction``: infinite where the realized gain is unmeasured, the measured gain where the segment is
        no ascent at the state or the model still rises at ``fraction``, and s^2 / (4 |c|) where the model has
        peaked before it. A halving sequence whose gains are negative and rising toward zero as the fraction shrinks
        halved thirty-one times from an unpolished state on ENSG00000285707.1 [real] (a fixed point and an outer
        state each, 31 of its 75 s) before the fraction fell below x's resolution, and x polished only then. The
        caller compares the reach less the state's own error with the tolerance: a trial's resolution is at least
        that error, so below it no halving can be accepted."""
        if not np.isfinite(gain):
            return np.inf
        newton = _newton_b(prior, hyperparameters[model].log_smoothing, hyperparameters[model].coefficients, points[model], corrections[model], working_bytes)
        slope = float(newton.gradient @ (newton.allowed.T @ segment))
        if slope <= 0.0:
            # No ascent at the state along the segment: a positive gain here is past what the model reads, so the
            # bound is that gain itself (a shorter fraction climbs no higher on a segment that starts downhill).
            return max(gain, 0.0)
        # gain = slope f + c f^2. With c >= 0 the model rises with f (a longer fraction was refused for another
        # reason): the bound is the gain measured. With c < 0 it peaks at f* = slope / (2 |c|): a shorter fraction
        # reaches at most the gain at f where f <= f*, else slope^2 / (4 |c|) (on ENSG00000254709.8's chunk of the
        # 500-gene run [real] eight fits halved for two hours each with positive gains of 0.002 against a resolution
        # of 0.014, which no fraction can exceed).
        curvature = (gain - slope * fraction) / (fraction * fraction)
        if curvature >= 0.0 or fraction <= slope / (2.0 * -curvature):
            return max(gain, 0.0)
        return slope * slope / (4.0 * -curvature)

    def unmeasured_reach(model: int, segment: F64Array, fraction: float, predicted: float) -> float:
        """``_halved_reach`` at the state's slope along the segment (``segment_reach``'s): where a refused joint trial
        from an unpolished state has no measured gain (no fixed point, or no certified value at its end), the largest
        gain its halvings can reach under the model's own quadratic, through that slope and the gain the model
        predicted for the whole step. ``segment_reach`` reads an unmeasured gain as unbounded, so every such trial
        halved; from an unpolished state a halving is refused unless its gain clears the state's error, x's decrement
        there, of which a half step recovers only part. On LDL's whole-genome fit [real, aou-wl1 snv_indel] the whole
        step from a state of error 3.75 (its decrement) predicted 4.964 and had no certified value; its half step
        realized 3.684 and was refused on that error, 31 of the fit's minutes in one fixed point and its curvature,
        after which x polished as it does here at once."""
        newton = _newton_b(prior, hyperparameters[model].log_smoothing, hyperparameters[model].coefficients, points[model], corrections[model], working_bytes)
        return _halved_reach(float(newton.gradient @ (newton.allowed.T @ segment)), predicted, fraction)

    def refuse_release(model: int, freed: MixtureHyperparameters, promised: float) -> None:
        """The model returns to the state its release left, and these blocks are not freed again; ``promised`` is the
        gain that nothing judged (``unjudged``)."""
        anchor = anchors[model]
        assert anchor is not None
        blocks = frozenset(int(position) for position in np.flatnonzero(np.isfinite(freed.log_smoothing) & ~np.isfinite(anchor[0].log_smoothing)))
        refused_releases[model].add(blocks)
        courses[model].refused.update(names[position] for position in blocks)
        unjudged[model] += max(promised, 0.0)
        hyperparameters[model], points[model], corrections[model], states[model] = anchor[:4]
        anchors[model], radii[model], displaced[model] = None, None, True
        inner_gains[model] = anchor_gains[model]

    def settle_release(model: int) -> None:
        """x polished at the freed weights: the release stands where its certified V is above the state's it left by
        more than the tolerance and both errors (``_rises``; its realized gain measured against the step's prediction);
        otherwise the model returns to that state and this release is not planned again."""
        anchor = anchors[model]
        assert anchor is not None
        departures[model] = None
        anchor_state, predicted = anchor[3:]
        polished_state = states[model]
        if polished_state is None:
            realized, resolution = -np.inf, np.inf
        elif np.isfinite(polished_state.offset) and np.isfinite(anchor_state.offset):
            # E across the two fixed points (``FixedPoint.evidence_offset``).
            realized = (polished_state.value + polished_state.offset) - (anchor_state.value + anchor_state.offset)
            resolution = polished_state.error + anchor_state.error
        else:
            realized = polished_state.value - anchor_state.value
            resolution = polished_state.error + anchor_state.error
        remainders[model] = abs(realized - predicted) if np.isfinite(realized) else np.inf
        if polished_state is not None and _rises(realized, resolution, polished_state, tolerance):
            anchors[model], states[model] = None, replace(polished_state, polished=True)
            progressed(model)
            return
        refuse_release(model, hyperparameters[model], predicted if polished_state is None else 0.0)

    def end_walk(model: int, step: HyperStep | None, newton_decrement: float, reason: str) -> None:
        """The model ends uncertified with its refusal, at the state a provisional walk left where it has one.
        The oracle is restored there on return, as at the no-progress budget's ending."""
        departure = departures[model]
        if departure is not None:
            hyperparameters[model], points[model], corrections[model], states[model], inner_gains[model] = departure
            departures[model], displaced[model] = None, True
        anchor = anchors[model]
        if anchor is not None:
            hyperparameters[model], points[model], corrections[model], states[model] = anchor[:4]
            anchors[model], displaced[model] = None, True
        reported = step if step is not None else last_steps[model]
        if reported is None:
            reported = HyperStep(
                hyperparameters=hyperparameters[model], evidence=np.nan, smoothing_gradient=np.inf, stationarity_steps=np.zeros(0),
                stationarity_errors=np.zeros(0), stationarity_gain=np.inf,
            )
        uncertified(model, _OuterTrial(hyperparameters[model], reported, np.inf, False), reported, newton_decrement, reason)

    def rises_along(model: int, newton: _NewtonB) -> Callable[[F64Array], bool]:
        # A fall that two solved points could not tell apart is none: the last steps before a maximum gain less than that.
        least = -max(tolerance, newton.rounding)
        return lambda proposal: _expected_rise(prior, hyperparameters[model], points[model], _trial(newton, proposal)) >= least

    def placed(model: int, entry: _OuterTrial) -> _OuterTrial:
        """A plan's trial, its x moved from the one it leaves only as far as E - P is expected to rise at the trial's weights, each time half as far.
        The weights stay: their maximum over x stands no lower than the x left, and x climbs to it."""
        start, target = hyperparameters[model], entry.hyperparameters
        allowed = _restricted_prior(prior, frozenset(np.flatnonzero(target.log_smoothing == np.inf).tolist()))[1]
        left = allowed @ (allowed.T @ start.coefficients)
        move, share, trial = target.coefficients - left, 1.0, target
        resolution = _HALF_PRECISION * (1.0 + float(np.max(np.abs(left))))
        while share * float(np.linalg.norm(move)) > resolution and not _expected_rise(prior, start, points[model], trial) >= -tolerance:
            share *= 0.5
            trial = replace(target, coefficients=left + share * move)
        if share == 1.0:
            return entry
        log(f"eb outer: model {model} trial's x moved {share:.3g} of its way, where the evidence is expected to rise")
        return replace(entry, hyperparameters=trial, fraction=share * entry.fraction, certifying=False)

    def inner(model: int, step: HyperStep | None, remaining: float, polishes: bool) -> _OuterTrial | None:
        try:
            newton = _newton_b(prior, hyperparameters[model].log_smoothing, hyperparameters[model].coefficients, points[model], corrections[model], working_bytes)
        except (FloatingPointError, np.linalg.LinAlgError) as error:
            end_walk(model, step, np.inf, f"no quadratic model of the evidence at x: {error}")
            return None
        if not all(np.all(np.isfinite(value)) for value in (newton.gradient, newton.eigenvalues, newton.eigenvectors)):
            end_walk(model, step, np.inf, "the quadratic model of the evidence at x is not finite")
            return None
        tail = tail_of(model)
        if polishes and newton.definite and max(newton.decrement, tail) <= polish_tolerances[model] and states[model] is not None:
            # x is at its maximum at rho_k to the certificate's resolution: the model predicts less gain than the
            # tolerance, and so does the inner steps' own contraction (``_State.tail``), so the state is planned
            # once more (a release in flight is settled here). A polish that only ends on a step below x's own
            # resolution walks a flat ray to the family's boundary: on gene 1 [real] the width -> 0 ray, 2.8 units
            # a step with 1e-4 to 1e-7 nats each, until the density collapsed.
            states[model] = replace(states[model], tail=tail)
            if anchors[model] is not None:
                settle_release(model)
            else:
                states[model] = replace(states[model], polished=True)
            return None
        radius = radii[model]
        if radius is None:
            radius = _cauchy_radius(newton)
            radii[model] = radius
        if not radius > 0.0:
            # The Cauchy radius can vanish before the trust step divides by it [real, aou-wt6: ZeroDivisionError].
            end_walk(model, step, newton.decrement, f"trust radius {radius:.3g}, no inner step to take")
            return None
        radius, proposal = _inner_step(newton, radius, rises_along(model, newton))
        radii[model] = radius
        trial = _trial(newton, proposal)
        if not (np.all(np.isfinite(proposal)) and np.all(np.isfinite(trial.coefficients))):
            end_walk(model, step, newton.decrement, f"the inner step at radius {radius:.3g} is not finite")
            return None
        return _OuterTrial(trial, step, remaining, False, newton=newton, proposal=proposal, radius=radius, polishes=polishes)

    def sharper(model: int, state: _State, share: float) -> _State:
        """``state`` with its error at ``share`` where certifying it again brings it there; otherwise a tighter polish is asked of x.

        What certifying leaves is x's distance from its maximum: its decrement, and the determinant's and the corrections' first-order move
        over that distance, which falls only with the decrement's square root. A state polished to a decrement of .007 had an error of .081.
        So the decrement is asked down by the square of what the error has to fall by. An error that the last polish at these weights
        didn't lower isn't x's, and no further one is asked for it."""
        if state.error <= share:
            return state
        resolved = _outer_state(prior, hyperparameters[model], points[model], corrections[model], working_bytes, share)
        if resolved is not None:
            # Re-certified at the same x: x's polish, its contraction and whether it ended below x's resolution
            # stand (a state that dropped ``at_resolution`` here re-opened its polish at the radius that had just
            # ended below resolution, and plan, re-certification and refusal cycled without end: bench-sim's
            # derived refstate arm, 177 cycles a minute for over an hour).
            state = replace(resolved, polished=state.polished, tail=state.tail, at_resolution=state.at_resolution)
        weights = hyperparameters[model].log_smoothing.tobytes()
        before = blurred[model][1] if blurred[model][0] == weights else np.inf
        if share < state.error < before and state.decrement > 0.0:
            blurred[model] = weights, state.error
            polish_tolerances[model] = min(polish_tolerances[model], state.decrement * (share / state.error) ** 2)
        return state

    def decide(model: int, state: _State, step: HyperStep) -> tuple[_State, HyperStep, float, float]:
        """The certificate at the state and its step: (state, step, predicted, remaining), each resolvable piece
        tightened where they, not the decision's fixed part, stop it.

        remaining = predicted + fixed + S, with fixed the model's measured remainder at its last whole joint trial
        and the gain nothing judged (``unjudged``), and S the resolvable pieces: the polish's remaining tail, the state's
        certified V error, the step's, and the weights' remaining gain. The tail can fall through more inner steps, so it is never treated as fixed. Where
        predicted + fixed < tolerance < remaining, every piece is scaled by theta = M / S, M = tolerance - predicted -
        fixed (no fixed shares): each V is re-certified to theta times its
        error (``_outer_state`` and ``HyperStep.resolve``: more directions integrated exactly) and the weights' bound
        is tightened to theta times their gain (``HyperStep.tighten``), and the certificate is read again. A piece
        that cannot reach its share stays as measured, so a decision fails only on what no resolution removes.

        Both values are taken with one C, solved to tolerance / D in relative error and charged d / D of half the
        tolerance in each, d the free coefficients (``curvature_correction``). Held so, it alone took the whole
        tolerance once every weight was free, and no such fit could certify. So it is solved to the smaller of the
        two shares in the same way (``CurvatureCorrection.tightened``: nothing where it is that accurate already),
        except where x's own decrement is over its share: x polishes first there, and a finer C changes nothing."""
        fixed = remainders[model] + unjudged[model]
        predicted = step.evidence - state.value
        if state.polished and tolerance < predicted < np.inf:
            # The trial is accepted where its gain less the errors of both its ends is above the tolerance (``_rises``). One that realizes all
            # of the prediction leaves them this much together, so from a place known less well than its half none is judged. No place is asked
            # for more than a certificate asks of one of its four pieces (below).
            state = sharper(model, state, max(0.5 * (predicted - tolerance), 0.25 * tolerance))
            predicted = step.evidence - state.value
        pieces = (state.tail, state.error, step.evidence_error, step.stationarity_gain)
        resolvable = float(sum(pieces))
        remaining = _remaining_gain(predicted, fixed, state, step, tolerance)
        if not (predicted + fixed < tolerance < remaining < np.inf) or not 0.0 < resolvable < np.inf:
            return state, step, predicted, remaining
        theta = (tolerance - predicted - fixed) / resolvable
        if state.tail > 0.0:
            polish_tolerances[model] = min(polish_tolerances[model], theta * state.tail)
        if state.decrement <= theta * state.error:
            corrections[model] = corrections[model].tightened(theta * min(state.error, step.evidence_error) / prior.coefficient_size)
        if state.error > 0.0:
            state = sharper(model, state, theta * state.error)
        if step.evidence_error > 0.0 and step.resolve is not None:
            resolved_step = step.resolve(theta * step.evidence_error, corrections[model])
            if resolved_step is not None:
                step = resolved_step
        if step.stationarity_gain > 0.0 and step.tighten is not None:
            share = theta * step.stationarity_gain
            tightened = step.tighten(share)
            if tightened is not None:
                step = tightened
            if step.stationarity_gain > share:
                # The weights' bound cannot be tightened to their share at these weights: the next search moves them
                # further, to the resolution their share asks (a continued search, warm from these weights).
                weight_tolerances[model] = min(weight_tolerances[model], share)
        predicted = step.evidence - state.value
        return state, step, predicted, _remaining_gain(predicted, fixed, state, step, tolerance)

    def plan(model: int) -> _OuterTrial | None:
        state = states[model]
        planned = weight_tolerances[model]
        # Keep the polish's contraction history when planning again at the same state. A new
        # accepted joint state or a provisional release starts a new history below.
        # A release is judged from a polished state (below), so every other state's hyper step holds every edge: its
        # release trials (three maximizations per block at the range's centre) would be discarded. That includes a
        # state with no certified value yet (the fit's first plans, and every plan after a joint trial left the
        # basin): on ENSG00000254709.8 [real] three such plans spent 60 of the fit's 206 s on trials whose one
        # release was undone two states later.
        held = frozenset().union(*refused_releases[model])
        if state is None or not state.polished:
            held = held | frozenset(int(position) for position in np.flatnonzero(hyperparameters[model].log_smoothing == np.inf))
        try:
            step = hyper_step(
                prior, hyperparameters[model], points[model].cavity, corrections[model], working_bytes, planned, held_edges=held,
                held_finite=frozenset(refused_edges[model]), release_provisional=True,
            )
        except np.linalg.LinAlgError as error:
            end_walk(model, None, np.inf, f"no quadratic model of the evidence at the weights: {error}")
            return None
        except FloatingPointError as error:
            # V's model has no certified maximum here (an indefinite iterate): the weights wait, and x leaves the saddle.
            log(f"eb outer: model {model} plan without new weights: {error}")
            step = None
        if step is None:
            histories[model].append(np.inf)
            return inner(model, step, np.inf, False)
        last_steps[model] = step
        courses[model].tried.update(names[position] for position in step.tried)
        if state is None:
            histories[model].append(np.inf)
            start, trial = hyperparameters[model], step.hyperparameters
            rise, response = _entering_gain(prior, start, trial, points[model].cavity, corrections[model], working_bytes)
            log(
                f"eb outer: model {model} trial from a place without V: |x| {np.linalg.norm(start.coefficients):.4g} to {np.linalg.norm(trial.coefficients):.4g}, "
                f"largest log scale {np.max(log_scale(prior, trial.coefficients)):.4g}, expected of F - P {rise:+.4g} and of the cavities' response {response:+.4g}"
            )
            return _OuterTrial(trial, step, np.inf, False, enters=True)
        current = hyperparameters[model]
        if not np.isfinite(remainders[model]) and _same_point(step.hyperparameters, current):
            # A zero-length step: its joint trial would be the state itself, whose realized gain is 0 by definition, so
            # the model's remainder there is |0 - predicted| exactly, with no trial. Waiting for a trial to measure it
            # left an annotated search started at its optimum with no measured remainder, and it returned uncertified
            # ("planned twice from one state") where it had nothing left to gain (bench-sim chr22 000 [sim]). Zero to
            # double precision's resolution of x and the weights, not bit for bit: the hyper step's x comes back
            # through its view's basis (x = K K'x), which moves its last bits, so a search at its optimum never
            # matched and paid a trial, a refusal and a polish for its remainder (bench-real, 8 h genes [real]).
            remainders[model] = abs(step.evidence - state.value)
        state, step, predicted, remaining = decide(model, state, step)
        states[model] = state
        if (
            remaining > tolerance and state.polished and not state.at_resolution
            and max(state.decrement, state.tail) > polish_tolerances[model]
        ):
            # Tightening can ask for more inner work at the same coefficients. Do that before
            # the repeated-plan guard declares the state stuck; keep the convergence target unchanged.
            reopened = inner(model, step, remaining, True)
            if reopened is not None:
                states[model] = replace(states[model], polished=False)
                return reopened
        previous = planned_at[model]
        # With whether x was polished there: a polish before the trial (below) that finds x already at its maximum
        # takes no step and marks the state polished, and the state is planned again with no trial between. That plan
        # is a new one (a polished state's hyper step may free the edges an unpolished one holds, and no trial from it
        # has been refused), not the repeated plan the guard below stops. So is one that holds other blocks, after a
        # release or an edge was refused from here.
        planned_at[model] = (
            hyperparameters[model].coefficients.copy(), np.array(hyperparameters[model].log_smoothing, dtype=np.float64, copy=True), state.polished,
            held, frozenset(refused_edges[model]),
        )
        if (
            remaining > tolerance and previous is not None
            and np.array_equal(previous[0], planned_at[model][0]) and np.array_equal(previous[1], planned_at[model][1])
            and previous[2:] == planned_at[model][2:]
        ):
            # The plan is made from the very state its predecessor was made from: the trial it led to was refused
            # and nothing moved, its pieces cannot be tightened further (``decide``: a piece that cannot reach its
            # share stays as measured), and the next plan would be this one again. On ENSG00000113441.16 snv [real]
            # the state's certified error stood at 0.015 against the tolerance 0.0078 whatever share it was
            # re-certified to, each joint trial from it was refused, and the cycle of plan, trial and refusal
            # (thirty seconds of line integrals each) ran for two hours in the 500-gene run. The fit returns
            # uncertified with the remainder as measured.
            histories[model].append(float(remaining))
            uncertified(model, _OuterTrial(step.hyperparameters, step, remaining, False, predicted=predicted, weights_tolerance=planned), step, state.decrement,
                        "planned twice from one state")
            return None
        if state.polished and np.isfinite(state.offset):
            level, (highest, known, rounds) = state.value + state.offset, risen[model]
            risen[model] = (level, state.error, 0) if level - highest > state.error + known else (highest, known, rounds + 1)
            if remaining > tolerance and risen[model][2] >= EB_STALL_TRIALS:
                histories[model].append(float(remaining))
                uncertified(model, _OuterTrial(step.hyperparameters, step, remaining, False, predicted=predicted, weights_tolerance=planned), step, state.decrement,
                            f"no certain rise of V over {EB_STALL_TRIALS} polished places")
                return None
        histories[model].append(float(remaining))
        released = frozenset(
            int(position) for position in np.flatnonzero(np.isfinite(step.hyperparameters.log_smoothing) & ~np.isfinite(hyperparameters[model].log_smoothing))
        )
        # The weights' gain is read by its parts: a release's is never computed (``hyper_step``), and otherwise an
        # infinite decrement is an indefinite difference curvature, as against a fold or the slopes' error.
        weights = (
            f"weights {step.stationarity_gain:.3g} (a release of blocks {sorted(released)})" if released else
            f"weights {step.stationarity_gain:.3g} (decrement {step.stationarity_decrement:.3g}, fold {step.stationarity_fold:.3g}, "
            f"exact-slope floor {step.stationarity_floor:.3g})"
        )
        log(
            f"eb outer: model {model} plan {len(histories[model])}: predicted gain {predicted:.4g}, remaining {remaining:.4g} "
            f"(state error {state.error:.3g}, step error {step.evidence_error:.3g}, curvature's response {corrections[model].resolution:.2g}, {weights}), "
            f"{iterations[model]} accepted steps, {halvings[model]} halvings so far"
        )
        bounded = np.isfinite(remainders[model]) and predicted + remainders[model] <= state.error + tolerance
        if remaining > tolerance and not state.polished and (bounded or (predicted <= state.error and not state.at_resolution)):
            # The joint trial cannot be accepted from here: its realized gain is at most the prediction plus the model's
            # measured remainder, and acceptance needs it above the state's error and the tolerance (``_rises``), of
            # which this state's error alone takes it all. x is polished first, which lowers that error, and the state is
            # planned again from there (on bench-sim chr22 001 [sim] a trial predicted 2.25 realized 2.28 and was
            # refused on its start's error, 4.28, its two fixed points spent). Where the model's prediction alone is
            # within the state's error, x polishes first too, whatever the remainder: the trial is accepted then only
            # where the model under-predicts the step by more than the tolerance, and a refused trial from an
            # unpolished state polishes x anyway, after a fixed point at the trial and any halvings. An unmeasured
            # remainder (the first plans of a fit) or one measured at an early, longer step could not tell such a
            # trial from one that rises; on the repository's empirical-Bayes test problems (at their own tolerances and
            # at 1/128) 51 of 60 such trials were refused, against 6 of 64 from unpolished states whose prediction
            # cleared the state's error. A state whose polish already ended below x's resolution is not asked again.
            log(f"eb outer: model {model} polishes before its trial: predicted {predicted:.4g} + remainder {remainders[model]:.3g} within the state's error {state.error:.3g}")
            return inner(model, step, remaining, True)
        entry = _OuterTrial(step.hyperparameters, step, remaining, remaining <= tolerance, predicted=predicted, weights_tolerance=planned)
        if not released or entry.certifying:
            return entry
        assert not (released & frozenset().union(*refused_releases[model]))
        if not state.polished:
            # A release is judged against a polished state (x at its maximum at these weights, the model's own
            # account of them reliable there), so x polishes here first; the hyper step from the polished state
            # proposes the release again where it still holds.
            return inner(model, step, remaining, True)
        # The joint step to a freed edge cannot be tested as one move: its x-part is the whole distance from the
        # edge's density to the interior's (|move| 43 on the mean-field test problem), where the path integral's
        # end correction alone is 10 nats, and a halving cannot keep the weights at their edge. So the trial is
        # taken at its own fixed point without a gain test, x is polished there by inner steps (accepted on the
        # model as always), and the polished certified V against the state's here decides the release (``anchors``).
        anchor_gains[model] = inner_gains[model].copy()
        anchors[model] = (hyperparameters[model], points[model], corrections[model], state, predicted)
        return entry

    def uncertified(model: int, entry: _OuterTrial, step: HyperStep, newton_decrement: float, reason: str) -> None:
        if fits[model] is not None:
            pending[model] = None
            return
        tail = ", ".join(f"{value:.4g}" for value in histories[model][-8:])
        log(
            f"eb outer: model {model} returns uncertified ({reason}) after {iterations[model]} accepted steps, {halvings[model]} halvings, "
            f"{unresolved[model]} unresolved; remaining gain {entry.remaining:.4g}, decrement {newton_decrement:.4g}; plans' remaining gains [{tail}]"
        )
        fits[model] = OuterFit(
            hyperparameters=hyperparameters[model], step=step, newton_decrement=newton_decrement, remaining_gain=entry.remaining,
            prediction_move=np.inf, prediction_tolerance=2.0 * tolerance, iterations=iterations[model], halvings=halvings[model],
            unresolved=unresolved[model], history=tuple(histories[model]), certified=False,
            refusal=f"model {model}: its empirical Bayes ended ({reason}); it returns where it stood, uncertified",
        )
        pending[model] = None

    def stall(model: int) -> None:
        """The model's empirical Bayes ends at its last certified state (where a release is in flight, the one it
        left), uncertified, with its remaining gain unmeasured: its no-progress budget is spent."""
        departure = departures[model]
        if departure is not None:
            hyperparameters[model], points[model], corrections[model], states[model], inner_gains[model] = departure
            departures[model], displaced[model] = None, True
        anchor = anchors[model]
        if anchor is not None:
            hyperparameters[model], points[model], corrections[model], states[model] = anchor[:4]
            anchors[model], displaced[model] = None, True
        state = states[model]
        entry = pending[model]
        step = entry.step if entry is not None and entry.step is not None else last_steps[model]
        if step is None:
            step = HyperStep(
                hyperparameters=hyperparameters[model], evidence=np.nan, smoothing_gradient=np.inf, stationarity_steps=np.zeros(0),
                stationarity_errors=np.zeros(0), stationarity_gain=np.inf,
            )
        reason = (
            f"no certified rise of V in {stalled[model]} trials, its no-progress budget (``EB_STALL_TRIALS``)"
        )
        log(
            f"eb outer: model {model} returns uncertified ({reason}) after {iterations[model]} accepted steps, {halvings[model]} halvings, "
            f"{unresolved[model]} unresolved"
        )
        fits[model] = OuterFit(
            hyperparameters=hyperparameters[model], step=step, newton_decrement=state.decrement if state is not None else np.inf,
            remaining_gain=np.inf, prediction_move=np.inf, prediction_tolerance=2.0 * tolerance, iterations=iterations[model],
            halvings=halvings[model], unresolved=unresolved[model], history=tuple(histories[model]), certified=False,
            refusal=f"model {model}: its empirical Bayes made {reason}; it returns where it stood, uncertified",
        )
        pending[model] = None

    def reached(model: int, trial: MixtureHyperparameters, point: FixedPoint | None) -> tuple:
        """The trial's fixed point with ``solve_state``'s two; no point where it has none, or one without responses, from
        which no step could be planned: either way the trial is refused."""
        if point is not None:
            try:
                return point, *solve_state(trial, point)
            except NoResponse:
                pass
        unresolved[model] += 1
        return None, None, None

    def fell(model: int) -> float:
        state = states[model]
        return 0.0 if state is None or not np.isfinite(state.offset) else max(heights[model] - (state.value + state.offset + state.error), 0.0)

    def warm_from_states() -> None:
        """The oracle back at the states' points (``FixedPoint.restore``), so the next solve is warm from them."""
        for point in points:
            if point is not None and point.restore is not None:
                point.restore()

    while True:
        for model, state in enumerate(states):
            if state is not None and np.isfinite(state.offset):
                heights[model] = max(heights[model], state.value + state.offset - state.error)
        for model in range(count):
            if fits[model] is None and stalled[model] >= EB_STALL_TRIALS:
                stall(model)
        for model in range(count):
            # A plan that only settled its state (x polished where it stood, a release judged) is made again at once: a fixed
            # point solved again there moves the cavity, and the state's V and curvature would be another cavity's.
            allowance = _PASSES_LEFT.set([PLAN_PASSES])
            try:
                while fits[model] is None and pending[model] is None:
                    pending[model] = plan(model)
            except PlanTooLong as error:
                end_walk(model, None, np.inf, str(error))
            finally:
                _PASSES_LEFT.reset(allowance)
            if fits[model] is not None:
                pending[model] = None
        if all(fit is not None for fit in fits):
            if any(displaced):
                warm_from_states()
                points = list(fixed_points(hyperparameters))
            return [
                replace(
                    fit, fell=fell(model), evidence=np.nan if state is None else state.value + state.offset,
                    evidence_error=np.nan if state is None else state.error,
                )
                for model, (fit, state) in enumerate(zip(fits, states)) if fit is not None
            ]
        for model, entry in enumerate(pending):
            if entry is not None and entry.newton is None:
                pending[model] = placed(model, entry)
        # As they were asked for before a stop: another processor's last digits would belong to other fixed points.
        trials = once("trials", lambda: [hyperparameters[model] if entry is None else entry.hyperparameters for model, entry in enumerate(pending)])
        warm_from_states()
        trial_points = list(fixed_points(trials))
        for model, entry in enumerate(pending):
            if entry is None:
                # A model that has ended; an oracle that refuses refuses every model at once, and it keeps its point then.
                if trial_points[model] is not None:
                    points[model] = trial_points[model]
                displaced[model] = False
                continue
            trial, trial_point = trials[model], trial_points[model]
            displaced[model] = True
            stalled[model] += 1
            if entry.newton is None and entry.enters:
                # The joint trial from a state outside every basin: accepted where the trial's state is certified and no lower.
                assert entry.step is not None
                trial_state = None
                if trial_point is not None and _enters_lower(
                    prior, hyperparameters[model], points[model], trial, trial_point, working_bytes, tolerance,
                ):
                    log(f"eb outer: model {model} first step refused: the start stands higher at the trial's weights")
                else:
                    trial_point, trial_correction, trial_state = reached(model, trial, trial_point)
                if trial_state is not None:
                    # A new state: its polish starts from its own Cauchy radius, not one grown at the state it left.
                    hyperparameters[model], points[model], corrections[model], states[model] = trial, trial_point, trial_correction, trial_state
                    displaced[model], pending[model], radii[model] = False, None, None
                    inner_gains[model] = []
                    iterations[model] += 1
                    progressed(model)
                    continue
                halvings[model] += 1
                pending[model] = inner(model, entry.step, entry.remaining, False)
                continue
            if entry.newton is None and anchors[model] is not None:
                # A release in flight: the trial stands provisionally at its own fixed point, and x polishes there.
                assert entry.step is not None
                trial_point, trial_correction, trial_state = reached(model, trial, trial_point)
                if trial_point is None:
                    refuse_release(model, trial, entry.predicted)
                    pending[model] = None
                    continue
                hyperparameters[model], points[model], corrections[model], states[model] = trial, trial_point, trial_correction, trial_state
                displaced[model], radii[model] = False, None
                inner_gains[model] = []
                iterations[model] += 1
                pending[model] = inner(model, entry.step, entry.remaining, True)
                continue
            if entry.newton is None:
                # The joint trial.
                state = states[model]
                assert state is not None and entry.step is not None
                if trial_point is not None and entry.certifying and entry.fraction == 1.0:
                    moves = _moves(points[model], trial_point)
                    allowed = np.full(moves.shape[0], 2.0 * tolerance)
                    # Reported as the most-used share of a block's budget, in that block's units.
                    with np.errstate(divide="ignore", invalid="ignore"):
                        shares = np.where(allowed > 0.0, moves / allowed, np.where(moves > 0.0, np.inf, 0.0))
                    worst = int(np.argmax(shares))
                    if bool(np.all(moves <= allowed)):
                        # The oracle's state is the trial's certified fixed point: the fit returns the trial, so its
                        # hyperparameters and its fixed point are one model. The certificate covers
                        # the move: V's remaining gain at the state, and q's mean moved by at most 1 / K in its metric.
                        hyperparameters[model], points[model], displaced[model] = trial, trial_point, False
                        fits[model] = OuterFit(
                            hyperparameters=trial, step=entry.step, newton_decrement=state.decrement, remaining_gain=entry.remaining,
                            prediction_move=float(moves[worst]), prediction_tolerance=float(allowed[worst]), iterations=iterations[model],
                            halvings=halvings[model], unresolved=unresolved[model], history=tuple(histories[model]),
                        )
                        pending[model] = None
                        continue
                gain, no_value = -np.inf, False
                previous_remainder = remainders[model]

                def report(outcome: str, trial_state: _State | None = None, resolution: float = np.nan) -> None:
                    log(
                        f"eb outer: model {model} joint trial at fraction {entry.fraction:.4g} of a step{' (x and weights)' if entry.blended else ''} "
                        f"predicted {entry.predicted:.4g}: realized {gain:.4g} "
                        f"(resolution {resolution:.3g}), trial state error {trial_state.error if trial_state is not None else np.inf:.3g}, "
                        f"decrement {trial_state.decrement if trial_state is not None else np.inf:.3g}: {outcome}"
                    )

                trial_point, trial_correction, trial_state = reached(model, trial, trial_point)
                if trial_point is None:
                    # No fixed point at the trial: refused, like a trial the test rejects, and counted. A whole step
                    # without one has no certified value at its end either.
                    if entry.fraction == 1.0:
                        whole_uncertifiable[model] = True
                    report("no fixed point")
                else:
                    if entry.fraction == 1.0:
                        whole_uncertifiable[model] = trial_state is None
                    if trial_state is None:
                        no_value = True
                        report("no certified value")
                    if trial_state is not None:
                        gain, resolution = _path_gain(prior, state, trial_state, trial.coefficients - hyperparameters[model].coefficients)
                        if entry.fraction == 1.0:
                            remainders[model] = abs(gain - entry.predicted)
                        rises = _rises(gain, resolution, trial_state, tolerance)
                        report("accepted" if rises else "refused", trial_state, resolution)
                        if rises:
                            # A new state: its polish starts from its own Cauchy radius (as at an entered trial), and goes as far as
                            # any place's until its own plan asks for more (``sharper``).
                            polish_tolerances[model] = tolerance
                            hyperparameters[model], points[model], corrections[model], states[model] = trial, trial_point, trial_correction, trial_state
                            displaced[model], pending[model], radii[model] = False, None, None
                            inner_gains[model] = []
                            iterations[model] += 1
                            progressed(model)
                            continue
                        measured = _remaining_gain(entry.predicted, remainders[model] + unjudged[model], state, entry.step, tolerance)
                        if entry.fraction == 1.0 and not entry.certifying and measured <= tolerance:
                            # The plan could not certify only because the model's remainder was unmeasured, and this whole
                            # trial measured it: with it the certificate holds at the state (the predicted gain, the
                            # remainder and every error within the tolerance), and this trial is the one a certifying
                            # plan would take. It is read here, at the trial's own fixed point, in place of a refusal
                            # followed by a polish: from a state whose step predicted no gain, bench-real's refused
                            # trials (realized 1e-7 against a resolution of 0.004) polished x along B + S's negative
                            # curvature for hours [real, bench-finish loso runs, c4d92b29].
                            moves = _moves(points[model], trial_point)
                            allowed = np.full(moves.shape[0], 2.0 * tolerance)
                            if bool(np.all(moves <= allowed)):
                                worst = int(np.argmax(np.where(allowed > 0.0, moves / allowed, np.where(moves > 0.0, np.inf, 0.0))))
                                histories[model].append(float(measured))
                                hyperparameters[model], points[model], displaced[model] = trial, trial_point, False
                                fits[model] = OuterFit(
                                    hyperparameters=trial, step=entry.step, newton_decrement=state.decrement, remaining_gain=float(measured),
                                    prediction_move=float(moves[worst]), prediction_tolerance=float(allowed[worst]), iterations=iterations[model],
                                    halvings=halvings[model], unresolved=unresolved[model], history=tuple(histories[model]),
                                )
                                pending[model] = None
                                continue
                        # The remaining gain along the step: the most any fraction up to this one reaches
                        # (``segment_reach``: the quadratic through the state's slope and this fraction's gain peaks before it
                        # where the gain fell, and a measured fall never certifies by itself) or what the plan promises beyond,
                        # which nothing has measured, with the fraction's resolution, the polish's tail, and the step's own
                        # stationarity gain and evidence error (the whole-trial certificate's terms).
                        fraction_remaining = (
                            max(segment_reach(model, entry.step.hyperparameters.coefficients - hyperparameters[model].coefficients, entry.fraction, gain), entry.predicted, 0.0)
                            + unjudged[model] + resolution + state.tail + entry.step.evidence_error + entry.step.stationarity_gain
                        )
                        # (Not from a blended halving: its trial is off the segment at rho-hat that this bound reads.)
                        if state.polished and whole_uncertifiable[model] and not entry.blended and fraction_remaining <= tolerance:
                            # The whole step's end has no certified value (on gene 1 [real] it lies along the width
                            # -> 0 ray where the curvature has saturated), so the plan's remainder cannot be measured. The
                            # fit certifies where the plan promises nothing there either, this fraction reaches nothing, and
                            # its trial moves q's mean within the certificate's budget. A promise beyond stays open: from a
                            # place without effects, where V is flat, a plan promised 88 nats, half its step gained nothing,
                            # and a fit certified there missed a record that explains a fifth of the trait.
                            moves = _moves(points[model], trial_point)
                            allowed = np.full(moves.shape[0], 2.0 * tolerance)
                            if bool(np.all(moves <= allowed)):
                                worst = int(np.argmax(np.where(allowed > 0.0, moves / allowed, 0.0)))
                                fits[model] = OuterFit(
                                    hyperparameters=hyperparameters[model], step=entry.step, newton_decrement=state.decrement,
                                    remaining_gain=fraction_remaining, prediction_move=float(moves[worst]),
                                    prediction_tolerance=float(allowed[worst]), iterations=iterations[model], halvings=halvings[model],
                                    unresolved=unresolved[model], history=tuple(histories[model]),
                                )
                                pending[model] = None
                                continue
                halvings[model] += 1
                target = entry.step.hyperparameters
                segment = target.coefficients - hyperparameters[model].coefficients
                fraction = 0.5 * entry.fraction
                same_edges = np.array_equal(target.log_smoothing == np.inf, hyperparameters[model].log_smoothing == np.inf)
                # A block the step moved to its edge: the move lost at its own fixed point, so the next hyper step
                # keeps it finite (``refused_edges``); a first such refusal replans from the state.
                edged = {
                    int(position) for position in np.flatnonzero(np.isfinite(hyperparameters[model].log_smoothing) & ~np.isfinite(target.log_smoothing))
                }
                newly_refused_edge = bool(edged - refused_edges[model])
                refused_edges[model] |= edged
                if newly_refused_edge and np.isneginf(gain):
                    unjudged[model] += max(entry.predicted, 0.0)
                longer = fraction * float(np.linalg.norm(segment)) > _HALF_PRECISION * (1.0 + float(np.max(np.abs(hyperparameters[model].coefficients))))
                # A halving at rho-hat tends to (x_k, rho-hat) as the fraction falls, not to the certified state, so where
                # one has no certified value no shorter one need have any: on the whole-genome fits [real, aou-ws6
                # snv_indel and 9 more of 19 arms] a polished state's step predicting 764.5 had none at fractions 1 to
                # 0.0625, 45 minutes a trial, and halved on until x's resolution. From there this step's halvings move
                # its finite weights by the fraction too (``blended``), and tend to (x_k, rho_k).
                weights = hyperparameters[model].log_smoothing
                finite = np.isfinite(weights) & np.isfinite(target.log_smoothing)
                blended = entry.blended or (
                    no_value and entry.fraction < 1.0 and bool(np.any(weights[finite] != target.log_smoothing[finite]))
                )
                if state.polished and remainders[model] < previous_remainder:
                    # This whole trial re-measured the model's remainder below the one the plan's certificate carried
                    # (on the mean-field test problem the first whole trial, from the uncertified start, left 0.106
                    # nats of remainder that the polished state's own zero-length trial measured at 1e-6; on gene 1
                    # a 0.0247 the certifying trial measured at 2e-7): the certificate is read again with the fresh
                    # remainder, before any halving. A remainder that did not fall leaves the certificate as it was,
                    # so this replans at most once per measured decrease.
                    pending[model] = None
                elif same_edges and longer and (
                    # A blended halving searches for a certified value (from an unpolished state only where the model's
                    # own reach clears the state's error, as at rho-hat), then for a positive gain while it rises: its
                    # trials tend to the state itself, where the gain is 0, so the rise ends.
                    (np.isneginf(gain) or gain > max(entry.realized, 0.0)) and (
                        state.polished or np.isfinite(gain)
                        or unmeasured_reach(model, segment, entry.fraction, entry.predicted) - state.error > tolerance
                    ) if blended
                    else (np.isneginf(gain) or gain > entry.realized) and (
                        # A polished state whose whole step has no certified end halves toward the fraction-certified
                        # close above (the trial's error falls with the fraction); elsewhere the halving searches a gain,
                        # and ends where the segment's quadratic model reaches none (an unmeasured gain from an unpolished
                        # state: where the model's own reaches none, ``unmeasured_reach``).
                        (state.polished and whole_uncertifiable[model]) or (
                            segment_reach(model, segment, entry.fraction, gain) if state.polished or np.isfinite(gain)
                            else unmeasured_reach(model, segment, entry.fraction, entry.predicted)
                        ) - state.error > tolerance
                    )
                ):
                    log_smoothing = np.array(target.log_smoothing, copy=True)
                    if blended:
                        log_smoothing[finite] = weights[finite] + fraction * (target.log_smoothing[finite] - weights[finite])
                    halved = MixtureHyperparameters(coefficients=hyperparameters[model].coefficients + fraction * segment, log_smoothing=log_smoothing)
                    # A blended halving's gains are along its own path: the first is compared with none.
                    pending[model] = replace(
                        entry, hyperparameters=halved, certifying=False, fraction=fraction, blended=blended,
                        realized=max(gain, entry.realized) if blended == entry.blended else -np.inf,
                    )
                elif state.polished and weight_tolerances[model] < entry.weights_tolerance:
                    # The decision tightened the weights' tolerance since this plan: the polished state is planned once
                    # more, with the weights searched to what their share asks.
                    pending[model] = None
                elif newly_refused_edge:
                    pending[model] = None
                elif (
                    state.polished and not state.at_resolution and max(state.decrement, state.tail) > polish_tolerances[model]
                    and (reopened := inner(model, entry.step, entry.remaining, True)) is not None
                ):
                    # The decision asked a smaller decrement of x than the polish reached (``polish_tolerances``): the
                    # polish continues to it, and the state is planned again from there (where the B-model's decrement
                    # is already within it, ``inner`` proposes nothing and the state stands as measured).
                    states[model] = replace(states[model], polished=False)
                    pending[model] = reopened
                elif state.polished:
                    # x is at its maximum at rho_k to double precision and the joint step still resolves no gain.
                    uncertified(model, entry, entry.step, state.decrement, "polished state's joint trial refused")
                else:
                    pending[model] = inner(model, entry.step, entry.remaining, True)
                continue
            # An inner step at the state's weights. A proposal below double precision's resolution of x cannot be told
            # from the point it leaves: the decrements of both sit at their rounding, where the monotonicity test is a
            # coin toss (a polish that accepted 3,000 such steps on the mean-field test problem), so it is never
            # accepted, and x counts as at its maximum to double precision.
            newton, proposal = entry.newton, entry.proposal
            assert proposal is not None
            length = float(np.linalg.norm(proposal))
            resolved = length > _HALF_PRECISION * (1.0 + float(np.max(np.abs(newton.origin))))
            rise = there = peak = np.nan
            if trial_point is None:
                accepted = False
                unresolved[model] += 1
            elif not resolved:
                accepted = False
            else:
                gradient = _penalized_gradient(
                    newton.view, newton.log_smoothing[np.isfinite(newton.log_smoothing)], newton.origin + proposal, trial_point.cavity, working_bytes,
                )
                if not np.all(np.isfinite(gradient)):
                    end_walk(model, entry.step, newton.decrement, "the inner trial's gradient is not finite")
                    continue
                weights = newton.log_smoothing[np.isfinite(newton.log_smoothing)]
                here = _penalized_evidence(newton.view, weights, newton.origin, points[model], working_bytes)
                there = _penalized_evidence(newton.view, weights, newton.origin + proposal, trial_point, working_bytes)
                walked, highest = peaks[model]
                rise, peak = there - here, max(here, highest) if walked is hyperparameters[model] else here
                falls = there < peak - tolerance
                if not np.any(gradient) and not falls:
                    # The data no longer see x at the trial: every derivative is at rounding, the density has collapsed
                    # onto a lattice node (the mixing density's width -> 0 boundary: on gene 1 [real] with the
                    # mean-field fixed point solved to its Newton decrement, V's supremum lies there, Newton's steps
                    # along the ray being 2.8 units each with the gradient and the curvature falling by the same
                    # factor). x is at its maximum to double precision from here on, and V has no Laplace value there
                    # (the fixed-cavity curvature is singular), so the trial is the fit's state and the fit returns
                    # uncertified with its last evaluated step; the boundary model is the open work.
                    if anchors[model] is not None:
                        # A release's polish that walked to the boundary: the release is judged against the certified
                        # state it left (``settle_release``), never returned as the fit's answer in its place.
                        settle_release(model)
                        pending[model] = None
                        continue
                    hyperparameters[model], points[model], states[model] = trial, trial_point, None
                    displaced[model] = False
                    iterations[model] += 1
                    last_step = last_steps[model]
                    if last_step is None:
                        end_walk(model, entry.step, newton.decrement, "density collapsed to the family's boundary before any hyper step certified a value")
                        continue
                    uncertified(model, replace(entry, remaining=np.inf), last_step, newton.decrement, "density collapsed to the family's boundary")
                    continue
                # Where the values leave it open, the step is an ascent if the trapezoid rule of the two fixed points'
                # gradients along it is positive (the path integral of E's gradient to first order; past a maximum it
                # can be positive over a fall, and a walk that trusts it goes round in circles). A decrement test in
                # the origin's metric refused every step inside the radius on the mean-field test problem: with B +
                # S's eigenvalues 2e-5 and 1e-2 the decrement is the weak direction's g^2 / lambda, which no step
                # shorter than Newton's thousand units lowers, so the loop halved to x's resolution and read a maximum
                # where the state's own error was 9.6 nats.
                mode_gain = 0.5 * float((newton.gradient + gradient) @ proposal)
                # The trust-region test (Nocedal and Wright, Algorithm 4.1): a step whose ratio of realized to predicted
                # gain is undefined (either gain not finite, a prediction of no gain, or a quotient past double
                # precision's range) is refused and shortened.
                accepted = rise > tolerance or (not falls and _ratio_defined(mode_gain, _predicted_gain(newton, proposal)))
            left = False
            # A walk from a state with no certified value and none to return to (no release in flight, no departed
            # state): the model has never held a certified state, and the walk is the search for a first one.
            searching = states[model] is None and anchors[model] is None and departures[model] is None
            if accepted:
                trial_point, trial_correction, trial_state = reached(model, trial, trial_point)
                accepted = trial_point is not None
            if accepted:
                previous_state = states[model]
                inner_gain = np.nan
                if previous_state is not None and trial_state is not None:
                    inner_gain, _resolution = _path_gain(prior, previous_state, trial_state, trial.coefficients - hyperparameters[model].coefficients)
                # A step from a certified state to one outside every basin (no certified V at the trial), or to one
                # whose path gain has no value, is refused and shortened as a descent is: V at the trial has no value
                # to rise by, and the walk out there is blind. On the repository's grouped Gram fixture a polish from a
                # state of error 1.36 (all of it x's decrement) took two such steps (101 and 217 units) and came back
                # to a certified state of error 15.1 five fixed points later, sixteen in all to its maximum; shortened,
                # its third step reached 0.056 and its fourth 0.0007. On LDL's whole-genome fit [real, aou-wl1
                # snv_indel] a polish's first step (5.87 units from a state of error 3.75, all of it the decrement)
                # left every basin, about 7.5 minutes a fixed point; whole-genome steps outside every basin were also
                # accepted with gain nan and state error inf, then overflowed [real, aou-wh6 and aou-wh5]. A polish
                # may still leave where its finite decrement is within half the state's finite error: where the
                # decrement is a sliver of the error no step of x moves the certificate, and the refusals only halve
                # (a release's polish on dbg_eb7 with six sparse records, decrement 0.002 of 7.94 nats, halved a
                # 155-unit step eighteen times to a basin 6e-4 wide, 47 fixed points in the stage where 9 do without
                # the refusal). A step that leaves a saddle may leave the same way. The state it left is kept (``departures``): a walk that ends uncertified from out
                # there (its no-progress budget, an unmoved fixed point or a numeric fault) returns that state.
                departs = bool(
                    trial_state is None and previous_state is not None
                    and np.isfinite(newton.decrement) and np.isfinite(previous_state.decrement) and np.isfinite(previous_state.error)
                    and previous_state.decrement <= 0.5 * previous_state.error
                )
                left = not departs and previous_state is not None and (trial_state is None or not np.isfinite(inner_gain))
                accepted = not left
            if accepted:
                if previous_state is None and trial_state is None and last_steps[model] is not None:
                    moves = _moves(points[model], trial_point)
                    if bool(np.all(moves <= 2.0 * tolerance)):
                        # Outside every basin at both ends (no certified V at x or at the trial) with the fixed point
                        # unmoved at the certificate's own resolution: the data do not see this move of x, and nothing
                        # the fit could certify changes along the walk. On ENSG00000135100.19 snv_sv [real] 782 such
                        # steps were accepted on the gradients' trapezoid at |x| 1.3e5 with the ELBO fixed at
                        # -611.7085 (a released block's weight at its range's lower end let the density collapse), until
                        # the run was killed. x stands as its maximum to the data's resolution and the fit returns
                        # uncertified with its last evaluated step, as at the boundary below; a walk that left a
                        # certified state ends at that state.
                        if anchors[model] is not None:
                            # As at the boundary: a release's polish is judged against the state it left.
                            settle_release(model)
                            pending[model] = None
                            continue
                        if departures[model] is not None:
                            end_walk(model, entry.step, newton.decrement, "fixed point unmoved outside every basin")
                            continue
                        hyperparameters[model], points[model] = trial, trial_point
                        displaced[model] = False
                        iterations[model] += 1
                        uncertified(model, replace(entry, remaining=np.inf), last_steps[model], newton.decrement, "fixed point unmoved outside every basin")
                        continue
                if previous_state is None and trial_state is None and anchors[model] is not None:
                    # A release's polish judges the release by x's certified V at the freed weights (``settle_release``),
                    # and a step with no certified value at either end measures none: it is refused and shortened, as
                    # a step that leaves a basin is, so the polish reaches a basin by shorter steps or the release is
                    # settled against the state it left. On hyperlipidemia's whole-genome fit [real, aou-m3f-y1] a
                    # release of blocks [4, 5, 7] stood at a fixed point with no certified value (x moved 472 units),
                    # and its polish accepted six steps of "decrement inf indefinite, gain nan, state error inf" on the
                    # mode objective's own ratio while the radius grew from 0.332 to 130, until a trial's dual solve
                    # did not fit. A walk from a departed state, or the search for a first certified state, has no
                    # release to judge: its steps stand on the mode objective's ratio (refused, the mean-field test
                    # problem's walk from weights 2.0 departed a state of error 282 and ended outside every basin).
                    accepted, left = False, True
            if accepted:
                if departs:
                    departures[model] = (
                        hyperparameters[model], points[model], corrections[model], previous_state, list(inner_gains[model]),
                    )
                if previous_state is not None and trial_state is not None:
                    inner_gains[model].append(float(inner_gain))
                else:
                    inner_gains[model] = []
                log(
                    f"eb outer: model {model} inner step accepted: length {length:.3g} (radius {entry.radius:.3g}), decrement {newton.decrement:.3g} "
                    f"{'definite' if newton.definite else 'indefinite'}, evidence rose by {rise:.3g}, gain {inner_gain:.4g}, state error "
                    f"{trial_state.error if trial_state is not None else np.inf:.3g} (decrement {trial_state.decrement if trial_state is not None else np.inf:.3g})"
                )
                hyperparameters[model], points[model], corrections[model], states[model] = trial, trial_point, trial_correction, trial_state
                peaks[model] = (trial, max(peak, there))
                displaced[model] = False
                iterations[model] += 1
                if trial_state is not None:
                    # An ascent of x into a certified state: a certified rise of V's integrand at these weights.
                    progressed(model)
                # The radius grows only after a step whose ratio is finite and good, and that measured a finite gain of
                # V (a certified value at both ends) or searched for a first certified state (where the mode objective's
                # is the only gain to measure: held there, the walk from weights 2.0 on the mean-field test problem
                # moved its fixed point too little to tell from unmoved, and ended outside every basin). Every other
                # step without a measured gain of V (a departure, a walk from one, a step into a basin) keeps it.
                mode_gain, mode_rounding = _inner_step_agreement(newton.gradient, gradient, proposal)
                grows = np.isfinite(inner_gain) or searching
                radii[model] = _next_radius(newton, proposal, entry.radius, length, mode_gain, mode_rounding) if grows else entry.radius
                # A polishing step continues at the same weights; one that left a saddle leads to a new plan.
                pending[model] = inner(model, entry.step, entry.remaining, True) if entry.polishes else None
                continue
            halvings[model] += 1
            inner_gains[model] = []
            log(
                f"eb outer: model {model} inner step refused: length {length:.3g} (radius {entry.radius:.3g}), decrement {newton.decrement:.3g}, "
                f"evidence rose by {rise:.3g}, {'unresolved trial' if trial_point is None else 'below resolution' if not resolved else 'no certified value' if left else 'no ascent'}"
            )
            if not resolved:
                if departures[model] is not None:
                    end_walk(model, entry.step, newton.decrement, "the inner step is below resolution outside every basin")
                    continue
                if entry.polishes and anchors[model] is not None:
                    settle_release(model)
                    pending[model] = None
                    continue
                if entry.polishes and states[model] is not None:
                    # x is at its maximum at rho_k to double precision: the state is planned once more, and no
                    # tighter polish is asked of it (``polish_tolerances``: the share the certificate wanted).
                    states[model] = replace(states[model], polished=True, at_resolution=True)
                    pending[model] = None
                    continue
                if newton.definite and entry.step is not None:
                    # x is at its maximum to double precision (no trial can lower a decrement at its rounding) and what
                    # stops the certificate is not x: the fit is returned uncertified with its measured remaining gain.
                    uncertified(model, entry, entry.step, newton.decrement, "x at its maximum to double precision")
                    continue
                if newton.definite and last_steps[model] is not None:
                    # The same, at a state whose own plan had no certified hyper step (a saddle of V's model): the
                    # last evaluated step is the fit's, and the remaining gain is unmeasured. Raising here threw
                    # away a 945 s fit whose x was at its maximum (ENSG00000124596.17 [real], snv_sv).
                    uncertified(model, replace(entry, remaining=np.inf), last_steps[model], newton.decrement,
                                "x at its maximum at a saddle of V's model, no certified hyper step")
                    continue
                end_walk(
                    model, entry.step, newton.decrement, "the Newton-B step makes no certified progress at the fixed point "
                    + ("(B + S is indefinite there)" if not newton.definite else "(the weights have no evaluated step)"),
                )
                continue
            radius, shorter = _inner_step(newton, 0.5 * length, rises_along(model, newton))
            radii[model] = radius
            pending[model] = replace(entry, hyperparameters=_trial(newton, shorter), proposal=shorter, radius=radius, fraction=0.5 * entry.fraction)
