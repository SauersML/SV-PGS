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
from types import MappingProxyType
from typing import Any, Callable, Generator, Mapping, Sequence

import numpy as np
from scipy.linalg import solve_triangular

from sv_pgs._typing import F64Array
from sv_pgs.fit_journal import once, pause, recorded
from sv_pgs.line_integrals import _data_value
from sv_pgs.phase_timer import part
from sv_pgs.prior_curvature import CavityCoupling, CavityCurvature, CurvatureCorrection, NoResponse, _anchored, _response, curvature_correction
from sv_pgs.prior_evidence import (
    _Evidence, _certified_evidence, _coarse_targets, _corrected, _correction_slopes, _evidence, _first_radius,
    _gain_beyond, _maximize_evidence, _penalized, _prior_digest, _repeated, _restricted_prior, _smoothing_bounds,
    _split_null, _trust_region_step,
)
from sv_pgs.progress import log
from sv_pgs.scale_mixture import (
    _EPSILON, _HALF_PRECISION, MixtureHyperparameters, ScaleMixturePrior, _log_sum_exp, _penalty_matrix, _penalty_value,
    log_normal_hyperparameters, log_scale,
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
    before: Mapping[frozenset[int], float] = MappingProxyType({}),
    found: dict[frozenset[int], float] | None = None,
) -> HyperStep:
    """``hyper_step`` with the moves' coupling as ``correction`` has it; ``before`` and ``found`` as in ``_maximize_evidence``."""
    prior = _anchored(prior, correction, prior.coefficient_map @ hyperparameters.coefficients, cavity, working_bytes)
    start_objective = _data_objective(prior, hyperparameters.coefficients, cavity, working_bytes)
    bounds = _smoothing_bounds(prior, start_objective)
    # There is no lambda = 0 edge: a -inf start weight means its range's lower end.
    lowest = np.array([bound[0] for bound in bounds])
    hyperparameters = replace(
        hyperparameters, log_smoothing=np.where(hyperparameters.log_smoothing == -np.inf, lowest, hyperparameters.log_smoothing)
    )
    log_smoothing, coefficients, evidence, tried = _maximize_evidence(
        prior, hyperparameters.log_smoothing, hyperparameters.coefficients, cavity, correction, working_bytes, bounds, tolerance, held_edges, held_finite, before, found,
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
        log(f"PROBE check certifying {certifying} better {check.better is not None} gain {check.gain:.4g} floor {check.floor:.3g} decrement {check.decrement:.3g} fold {check.fold:.3g} "
            f"gradient {np.array2string(check.gradient, precision=3)} laplace {np.array2string(evidence.gradient, precision=3)} error {np.array2string(check.error, precision=2)} "
            f"curvature {np.array2string(np.diag(check.curvature), precision=3)} folds {np.array2string(check.folds, precision=2)} weights {np.array2string(weights, precision=4)}")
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
            # A shorter step is taken only where V rises by more than the tolerance (below), so one whose slope promises no more isn't tried: halved to
            # the last digit, such steps were 123 of the 171 of one yes/no trait, each with its lines. The full Newton step has the band as well.
            while step_length * float(np.max(np.abs(direction), initial=0.0)) > _HALF_PRECISION * (1.0 + float(np.max(np.abs(weights)))) and (
                certifying and step_length == 1.0 or step_length * rise > tolerance
            ):
                trial_weights = np.clip(weights + step_length * direction, lower, upper)
                trial = _certified_evidence(
                    final_view, trial_weights, evidence.coefficients + evidence.responses @ (trial_weights - weights), cavity, correction, working_bytes, tolerance
                )
                # The gain's lower bound (both values at their certified bounds, as ``_stationarity``'s better side) must
                # exceed the tolerance: a rise within the certificate's resolution is not resolved, and only a resolved
                # gain per move bounds the number of moves by V's range, so the search ends.
                least = -np.inf if trial is None else trial.value - trial.error
                _moved = trial_weights - weights
                log(f"PROBE polish certifying {certifying} length {step_length:.3g} size {np.max(np.abs(_moved)):.3g} rise {step_length * rise:.4g} "
                    f"actual {np.nan if trial is None else trial.value - evidence.value:.4g} "
                    f"laplace {np.nan if trial is None else trial.laplace_value - evidence.laplace_value:.4g} by its slope {float(evidence.gradient @ _moved):.4g} "
                    f"errors {evidence.error:.2g} {np.nan if trial is None else trial.error:.2g} reached {reached - evidence.value:.3g} tolerance {tolerance:.3g}")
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
        # Revisit edges after a better side or a settled finite-weight polish.
        # It keeps the move when the resumed search ends lower (a basin chosen by its corrected V), so V rises at every
        # pass and the loop ends.
        resumed_smoothing = log_smoothing.copy()
        resumed_smoothing[finite_final] = weights
        resumed_bounds = _smoothing_bounds(
            prior, _data_objective(prior, final_allowed @ evidence.coefficients, cavity, working_bytes)
        ) if structural_retry else bounds
        resumed = _maximize_evidence(
            prior, resumed_smoothing, final_allowed @ evidence.coefficients, cavity, correction, working_bytes, resumed_bounds, tolerance, held_edges, held_finite, before, found,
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
    lower than the search had it, and so no lower than where the search began, to ``tolerance``. A weight whose trial lost with the smaller
    coupling is tried again only where V has since come down to what that trial had (``_maximize_evidence``).
    """
    before: dict[frozenset[int], float] = {}
    try:
        while True:
            trials: dict[frozenset[int], float] = {}
            step = _searched_step(
                prior, hyperparameters, cavity, correction, working_bytes, tolerance, held_edges, held_finite, release_provisional, before, trials,
            )
            assert step.measured is not None
            found = step.measured()
            if found is None:
                return step
            ratio, judged = found
            if not judged.evidence < step.evidence - tolerance:
                return judged
            log(f"eb hyper step: the moves' coupling is {ratio:.4g}, not {correction.ratio:.4g}: V {judged.evidence:.6g}, not {step.evidence:.6g}; searched again with it")
            correction, before = correction.coupled(ratio), trials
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
    # (``_Search._settle_release``; V alone moved by 48 nats between two fixed points 2.4 nats of ELBO apart on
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


@dataclass(frozen=True)
class _OuterTrial:
    """A pending trial: the joint step to ``hyperparameters`` at ``fraction`` of its segment (``newton`` None), or an inner step of x at the place's weights."""

    hyperparameters: MixtureHyperparameters
    step: HyperStep | None
    remaining: float
    # Whether the place's certificate holds, which leaves only q's move to this trial to check.
    certifying: bool
    fraction: float = 1.0
    # The model's gain for the whole joint step, and the realized gain of the longer halving before this one.
    predicted: float = np.nan
    realized: float = -np.inf
    newton: _NewtonB | None = None
    proposal: F64Array | None = None
    radius: float = np.nan
    # An inner step that takes x to its maximum at these weights, where another leaves a saddle.
    polishes: bool = False
    # A joint trial from a place where V has no certified value.
    enters: bool = False
    # What the weights were searched to when this trial was planned.
    weights_tolerance: float = np.nan
    # A halving that moves the step's finite weights by its fraction too, not only x.
    blended: bool = False


@dataclass(frozen=True)
class _Place:
    """Where a search can stand: hyperparameters, their fixed point, the curvature's correction and V's formula there, None where V has no certified value."""

    hyperparameters: MixtureHyperparameters
    point: FixedPoint
    correction: CurvatureCorrection
    state: _State | None


@dataclass(frozen=True)
class _Anchor:
    """The certified place that a release left, the gain its step predicted, and the inner gains there."""

    place: _Place
    predicted: float
    inner_gains: list[float]


def _unevaluated_step(hyperparameters: MixtureHyperparameters) -> HyperStep:
    """The step of a fit that ended before any plan had one."""
    return HyperStep(
        hyperparameters=hyperparameters, evidence=np.nan, smoothing_gradient=np.inf, stationarity_steps=np.zeros(0), stationarity_errors=np.zeros(0),
        stationarity_gain=np.inf,
    )


def _finite_only_in(first: MixtureHyperparameters, second: MixtureHyperparameters) -> frozenset[int]:
    """The blocks whose weight is finite in ``first`` and at an edge in ``second``."""
    return frozenset(np.flatnonzero(np.isfinite(first.log_smoothing) & ~np.isfinite(second.log_smoothing)).tolist())


class _Search:
    """One model's ascent of V (``fit_hyperparameters``), one fixed point at a time: ``plan`` decides on a trial, ``asked`` says where it is, and
    ``judge`` takes the fixed point found there and moves the search or not. ``fit`` is there once it has ended."""

    def __init__(
        self, model: int, prior: ScaleMixturePrior, start: MixtureHyperparameters, point: FixedPoint, course: Course, working_bytes: int, tolerance: float,
    ) -> None:
        self.model, self.prior, self.course, self.working_bytes, self.tolerance = model, prior, course, working_bytes, tolerance
        self.names = [block.name for block in prior.smoothing_blocks]
        try:
            correction, state = self._solve_state(start, point)
        except NoResponse as error:
            raise FloatingPointError(f"a starting point's fixed point has no response: {error}") from error
        self.at = _Place(start, point, correction, state)
        self.fit: OuterFit | None = None
        self.pending: _OuterTrial | None = None
        # Whether the oracle's last solve was elsewhere than at ``at``.
        self.displaced = False
        self.iterations = self.halvings = self.unresolved = 0
        # The remaining gain at every plan, and the last evaluated hyper step, which a fit that ends uncertified reports.
        self.history: list[float] = []
        self.last_step: HyperStep | None = None
        # The highest V certified so far, less its error, in units that compare fixed points.
        self.height = -np.inf
        # The trials since the last certified rise of V (``EB_STALL_TRIALS``).
        self.stalled = 0
        # V at the polished place it last rose to for certain, its error, and the polished places planned from since (``_stuck``).
        self.risen: tuple[float, float, int] = (-np.inf, 0.0, 0)
        # What the last plan was made from (``_stuck``).
        self.planned_at: tuple[F64Array, F64Array, bool, frozenset[int], frozenset[int]] | None = None
        # |G - pi| at the last whole joint trial, the local model's measured error, and whether that trial had no certified value.
        self.remainder = np.inf
        self.whole_uncertifiable = False
        # The gain promised by refused moves of a weight from or to its edge that had no certified value to judge them by. Later plans hold
        # those blocks, so theirs no longer contains it. A part can count twice, which can only refuse a certificate.
        self.unjudged = 0.0
        # The blocks that were freed, or moved to their edge, and refused at their own fixed point: later steps leave them as they are.
        self.refused_releases: set[frozenset[int]] = set()
        self.refused_edges: set[int] = set()
        # A release in flight, and the certified place that a polish left for one without a value of V (``_judge_inner``).
        self.anchor: _Anchor | None = None
        self.departure: _Place | None = None
        # The trust radius of x's inner steps, the gains of those accepted in a row, and where the last one ended with the highest E - P of its walk.
        self.radius: float | None = None
        self.inner_gains: list[float] = []
        self.peak: tuple[MixtureHyperparameters | None, float] = (None, np.nan)
        # What the weights are searched to and x's decrement is polished to: the fit's tolerance, until a decision needs less (``_decide``).
        self.weight_tolerance = self.polish_tolerance = tolerance
        # The weights at which a polish was last asked for the state's error, and that error (``_sharper``).
        self.blurred: tuple[bytes, float] = (b"", np.inf)

    # what the driver uses

    def plan(self) -> None:
        """Decides on the next trial, unless one waits or the search is over."""
        state = self.at.state
        if state is not None and np.isfinite(state.offset):
            self.height = max(self.height, state.value + state.offset - state.error)
        if self.fit is None and self.stalled >= EB_STALL_TRIALS:
            self._stall()
        allowance = _PASSES_LEFT.set([PLAN_PASSES])
        try:
            # A plan that only settled its place (x polished where it stood, a release judged) is made again at once: a fixed point solved
            # again there moves the cavity, and the place's V and curvature would be another cavity's.
            while self.fit is None and self.pending is None:
                self.pending = self._plan()
        except PlanTooLong as error:
            self._end_walk(None, np.inf, str(error))
        finally:
            _PASSES_LEFT.reset(allowance)
        if self.fit is not None:
            self.pending = None
        elif self.pending is not None and self.pending.newton is None:
            self.pending = self._placed(self.pending)

    @property
    def asked(self) -> MixtureHyperparameters:
        return self.at.hyperparameters if self.pending is None else self.pending.hyperparameters

    def restore(self) -> None:
        """Puts the oracle back at the search's place (``FixedPoint.restore``), so the next solve is warm from there."""
        if self.at.point.restore is not None:
            self.at.point.restore()

    def judge(self, trial: MixtureHyperparameters, point: FixedPoint | None) -> None:
        """Takes the fixed point of ``trial``, None where it has none, and moves there or not."""
        entry, self.pending = self.pending, None
        if entry is None:
            # The search is over. An oracle that refuses refuses every model at once, and this one keeps its point then.
            if point is not None:
                self.at = replace(self.at, point=point)
            self.displaced = False
            return
        self.displaced = True
        self.stalled += 1
        if entry.newton is not None:
            self._judge_inner(entry, entry.newton, trial, point)
        elif entry.enters:
            self._judge_entering(entry, trial, point)
        elif self.anchor is not None:
            self._judge_release(entry, trial, point)
        else:
            self._judge_joint(entry, trial, point)

    def result(self) -> OuterFit:
        assert self.fit is not None
        state = self.at.state
        if state is None:
            return self.fit
        level = state.value + state.offset
        fell = max(self.height - (level + state.error), 0.0) if np.isfinite(state.offset) else 0.0
        return replace(self.fit, fell=fell, evidence=level, evidence_error=state.error)

    # places

    def _solve_state(self, trial: MixtureHyperparameters, point: FixedPoint) -> tuple[CurvatureCorrection, _State | None]:
        correction = curvature_correction(self.prior, trial.coefficients, point.cavity, point.curvature, self.working_bytes, self.tolerance, point.coupling)
        state = _outer_state(self.prior, trial, point, correction, self.working_bytes, self.tolerance)
        if state is not None and not (np.isfinite(state.value) and np.isfinite(state.error)):
            state = None
        pause()
        return correction, state

    def _reached(self, trial: MixtureHyperparameters, point: FixedPoint | None) -> _Place | None:
        """The trial's place; None without a fixed point, or with one that has no response, from which no step could be planned."""
        if point is not None:
            try:
                return _Place(trial, point, *self._solve_state(trial, point))
            except NoResponse:
                pass
        self.unresolved += 1
        return None

    def _step_to(self, place: _Place) -> None:
        self.at, self.displaced = place, False
        self.iterations += 1

    def _jump_to(self, place: _Place) -> None:
        """To a place at other weights: its polish starts from its own Cauchy radius, not one grown at the place it left."""
        self._step_to(place)
        self.radius, self.inner_gains = None, []

    def _restate(self, **changes: Any) -> None:
        assert self.at.state is not None
        self.at = replace(self.at, state=replace(self.at.state, **changes))

    def _progressed(self) -> None:
        self.stalled, self.departure = 0, None

    def _move(self, point: FixedPoint) -> float:
        """How far q's mean goes from here to ``point`` in q's posterior metric. The certificate allows 1 / K = 2 ``tolerance``, KL(q || q') <= 1 / (2 K)."""
        return float(np.max(_moves(self.at.point, point)))

    # ends

    def _end(self, step: HyperStep, decrement: float, remaining: float, move: float, certified: bool = True, refusal: str = "") -> None:
        self.fit = OuterFit(
            hyperparameters=self.at.hyperparameters, step=step, newton_decrement=decrement, remaining_gain=remaining, prediction_move=move,
            prediction_tolerance=2.0 * self.tolerance, iterations=self.iterations, halvings=self.halvings, unresolved=self.unresolved,
            history=tuple(self.history), certified=certified, refusal=refusal,
        )

    def _end_at(self, trial: MixtureHyperparameters, point: FixedPoint, step: HyperStep, decrement: float, remaining: float, move: float) -> None:
        """Certified at ``trial``, where the oracle stands: the certificate covers V's remaining gain at the place before and q's move from it."""
        self.at, self.displaced = replace(self.at, hyperparameters=trial, point=point), False
        self._end(step, decrement, remaining, move)

    def _uncertified(self, step: HyperStep, decrement: float, remaining: float, reason: str) -> None:
        tail = ", ".join(f"{value:.4g}" for value in self.history[-8:])
        log(
            f"eb outer: model {self.model} returns uncertified ({reason}) after {self.iterations} accepted steps, {self.halvings} halvings, "
            f"{self.unresolved} unresolved; remaining gain {remaining:.4g}, decrement {decrement:.4g}; plans' remaining gains [{tail}]"
        )
        self._end(step, decrement, remaining, np.inf, False, f"model {self.model}: its empirical Bayes ended ({reason}); it returns where it stood, uncertified")

    def _back_to_certified(self) -> None:
        """Back to the certified place that a release in flight or a walk left, if there is one."""
        left = self.departure if self.anchor is None else self.anchor.place
        if left is not None:
            self.at, self.displaced = left, True
        self.anchor = self.departure = None

    def _end_walk(self, step: HyperStep | None, decrement: float, reason: str) -> None:
        self._back_to_certified()
        self._uncertified(step or self.last_step or _unevaluated_step(self.at.hyperparameters), decrement, np.inf, reason)

    def _stall(self) -> None:
        """The budget without progress is spent (``EB_STALL_TRIALS``)."""
        self._back_to_certified()
        state, planned = self.at.state, None if self.pending is None else self.pending.step
        reason = f"no certified rise of V in {self.stalled} trials, its no-progress budget (``EB_STALL_TRIALS``)"
        log(
            f"eb outer: model {self.model} returns uncertified ({reason}) after {self.iterations} accepted steps, {self.halvings} halvings, "
            f"{self.unresolved} unresolved"
        )
        self._end(
            planned or self.last_step or _unevaluated_step(self.at.hyperparameters), np.inf if state is None else state.decrement, np.inf, np.inf, False,
            f"model {self.model}: its empirical Bayes made {reason}; it returns where it stood, uncertified",
        )

    # plans

    def _plan(self) -> _OuterTrial | None:
        """The next trial from here, or None where the plan settled the place or ended the search."""
        state, current, planned = self.at.state, self.at.hyperparameters, self.weight_tolerance
        # A release is judged from a polished place, so every other plan holds every edge: its release trials would be thrown away.
        held: frozenset[int] = frozenset().union(*self.refused_releases)
        if state is None or not state.polished:
            held = held | frozenset(np.flatnonzero(current.log_smoothing == np.inf).tolist())
        try:
            step = hyper_step(
                self.prior, current, self.at.point.cavity, self.at.correction, self.working_bytes, planned, held_edges=held,
                held_finite=frozenset(self.refused_edges), release_provisional=True,
            )
        except np.linalg.LinAlgError as error:
            self._end_walk(None, np.inf, f"no quadratic model of the evidence at the weights: {error}")
            return None
        except FloatingPointError as error:
            # V's model has no certified maximum here (a saddle): the weights wait, and x leaves it.
            log(f"eb outer: model {self.model} plan without new weights: {error}")
            self.history.append(np.inf)
            return self._inner(None, np.inf, False)
        self.last_step = step
        self.course.tried.update(self.names[position] for position in step.tried)
        if state is None:
            self.history.append(np.inf)
            return self._entering(step)
        if not np.isfinite(self.remainder) and _same_point(step.hyperparameters, current):
            # The joint trial of a step of length zero is the place itself, whose realized gain is 0: that measures the remainder without a
            # trial. Zero to double precision's resolution, since the step's x comes back through its view's basis.
            self.remainder = abs(step.evidence - state.value)
        state, step, predicted, remaining = self._decide(state, step)
        self.at = replace(self.at, state=state)
        if remaining > self.tolerance and state.polished and not state.at_resolution and max(state.decrement, state.tail) > self.polish_tolerance:
            # The decision can ask for more inner work at the same x. That comes before a repeated plan is called stuck.
            reopened = self._inner(step, remaining, True)
            if self.fit is not None:
                return None
            if reopened is not None:
                self._restate(polished=False)
                return reopened
        self.history.append(float(remaining))
        stuck = self._stuck(state, held)
        if remaining > self.tolerance and stuck:
            self._uncertified(step, state.decrement, remaining, stuck)
            return None
        released = _finite_only_in(step.hyperparameters, self.at.hyperparameters)
        # A release's gain is never computed (``hyper_step``); elsewhere an infinite decrement is an indefinite curvature.
        weights = f"a release of blocks {sorted(released)}" if released else (
            f"decrement {step.stationarity_decrement:.3g}, fold {step.stationarity_fold:.3g}, exact-slope floor {step.stationarity_floor:.3g}"
        )
        log(
            f"eb outer: model {self.model} plan {len(self.history)}: predicted gain {predicted:.4g}, remaining {remaining:.4g} "
            f"(state error {state.error:.3g}, step error {step.evidence_error:.3g}, curvature's response {self.at.correction.resolution:.2g}, "
            f"weights {step.stationarity_gain:.3g} ({weights})), {self.iterations} accepted steps, {self.halvings} halvings so far"
        )
        bounded = np.isfinite(self.remainder) and predicted + self.remainder <= state.error + self.tolerance
        if remaining > self.tolerance and not state.polished and (bounded or (predicted <= state.error and not state.at_resolution)):
            # A joint trial has to gain more than this place's own error (``_rises``), and none is expected to. Polishing x lowers that error,
            # and a refused trial from here would lead to it anyway, one fixed point later.
            log(
                f"eb outer: model {self.model} polishes before its trial: predicted {predicted:.4g} + remainder {self.remainder:.3g} within the state's "
                f"error {state.error:.3g}"
            )
            return self._inner(step, remaining, True)
        entry = _OuterTrial(step.hyperparameters, step, remaining, remaining <= self.tolerance, predicted=predicted, weights_tolerance=planned)
        if not released or entry.certifying:
            return entry
        assert not (released & frozenset().union(*self.refused_releases))
        if not state.polished:
            return self._inner(step, remaining, True)
        # A release can't be tested as one move: x's part of it is the whole way from the edge's density to the interior's. It stands
        # provisionally at its own fixed point, x is polished there, and V then decides between it and this place (``_settle_release``).
        self.anchor = _Anchor(replace(self.at, state=state), predicted, self.inner_gains.copy())
        return entry

    def _entering(self, step: HyperStep) -> _OuterTrial:
        """The joint trial from a place where V has no certified value (x outside every basin of its integrand, as at an arbitrary start)."""
        start, trial = self.at.hyperparameters, step.hyperparameters
        rise, response = _entering_gain(self.prior, start, trial, self.at.point.cavity, self.at.correction, self.working_bytes)
        log(
            f"eb outer: model {self.model} trial from a place without V: |x| {np.linalg.norm(start.coefficients):.4g} to {np.linalg.norm(trial.coefficients):.4g}, "
            f"largest log scale {np.max(log_scale(self.prior, trial.coefficients)):.4g}, expected of F - P {rise:+.4g} and of the cavities' response {response:+.4g}"
        )
        return _OuterTrial(trial, step, np.inf, False, enters=True)

    def _stuck(self, state: _State, held: frozenset[int]) -> str:
        """Why further plans from here would go round in circles, or nothing: this one is the last one again, with the same blocks held, or V hasn't risen for
        certain over ``EB_STALL_TRIALS`` polished places. An accepted step only shows that x's objective rose, so it doesn't count as a rise."""
        current, last = self.at.hyperparameters, self.planned_at
        self.planned_at = (
            current.coefficients.copy(), np.array(current.log_smoothing, dtype=np.float64, copy=True), state.polished, held, frozenset(self.refused_edges),
        )
        repeated = (
            last is not None and np.array_equal(last[0], self.planned_at[0]) and np.array_equal(last[1], self.planned_at[1]) and last[2:] == self.planned_at[2:]
        )
        without_rise = False
        if state.polished and np.isfinite(state.offset):
            level, (highest, known, rounds) = state.value + state.offset, self.risen
            self.risen = (level, state.error, 0) if level - highest > state.error + known else (highest, known, rounds + 1)
            without_rise = self.risen[2] >= EB_STALL_TRIALS
        if repeated:
            return "planned twice from one state"
        return f"no certain rise of V over {EB_STALL_TRIALS} polished places" if without_rise else ""

    def _decide(self, state: _State, step: HyperStep) -> tuple[_State, HyperStep, float, float]:
        """The certificate here: (state, step, predicted, remaining), remaining = predicted + fixed + S, with S what more work can lower: the polish's
        tail, both values' errors and the weights' gain. Where only S stops it, each piece is asked for its share, theta = (tolerance - predicted - fixed) / S."""
        fixed = self.remainder + self.unjudged
        predicted = step.evidence - state.value
        if state.polished and self.tolerance < predicted < np.inf:
            # A trial that realizes all of the prediction is accepted if the errors of both ends leave it more than the tolerance. No place is
            # asked for more than a certificate asks of one of its four pieces.
            state = self._sharper(state, max(0.5 * (predicted - self.tolerance), 0.25 * self.tolerance))
            predicted = step.evidence - state.value
        resolvable = float(sum((state.tail, state.error, step.evidence_error, step.stationarity_gain)))
        remaining = _remaining_gain(predicted, fixed, state, step, self.tolerance)
        if not (predicted + fixed < self.tolerance < remaining < np.inf) or not 0.0 < resolvable < np.inf:
            return state, step, predicted, remaining
        theta = (self.tolerance - predicted - fixed) / resolvable
        if state.tail > 0.0:
            self.polish_tolerance = min(self.polish_tolerance, theta * state.tail)
        if state.decrement <= theta * state.error:
            # Both values are taken with one C, whose own error is charged per free coefficient (``curvature_correction``). While x's decrement
            # is over its share, x polishes first, and a finer C changes nothing.
            finer = self.at.correction.tightened(theta * min(state.error, step.evidence_error) / self.prior.coefficient_size)
            self.at = replace(self.at, correction=finer)
        if state.error > 0.0:
            state = self._sharper(state, theta * state.error)
        if step.evidence_error > 0.0 and step.resolve is not None:
            step = step.resolve(theta * step.evidence_error, self.at.correction) or step
        if step.stationarity_gain > 0.0 and step.tighten is not None:
            share = theta * step.stationarity_gain
            step = step.tighten(share) or step
            if step.stationarity_gain > share:
                # No tighter bound at these weights: the next search moves them further.
                self.weight_tolerance = min(self.weight_tolerance, share)
        predicted = step.evidence - state.value
        return state, step, predicted, _remaining_gain(predicted, fixed, state, step, self.tolerance)

    def _sharper(self, state: _State, share: float) -> _State:
        """``state`` with its error at ``share`` where certifying it again brings it there. What that leaves is x's distance from its maximum, which falls with
        the decrement's square root, so a tighter polish is asked of x, unless the last one at these weights didn't lower the error: then it isn't x's."""
        if state.error <= share:
            return state
        at = self.at
        resolved = _outer_state(self.prior, at.hyperparameters, at.point, at.correction, self.working_bytes, share)
        if resolved is not None:
            # The same x: its polish stands. One opened again here would end below x's resolution again, and so on without end.
            state = replace(resolved, polished=state.polished, tail=state.tail, at_resolution=state.at_resolution)
        weights = at.hyperparameters.log_smoothing.tobytes()
        before = self.blurred[1] if self.blurred[0] == weights else np.inf
        if share < state.error < before and state.decrement > 0.0:
            self.blurred = weights, state.error
            self.polish_tolerance = min(self.polish_tolerance, state.decrement * (share / state.error) ** 2)
        return state

    def _placed(self, entry: _OuterTrial) -> _OuterTrial:
        """A joint trial, its x moved only as far as E - P is expected to rise at the trial's weights, each time half as far. The weights stay: their
        maximum over x stands no lower than the x left, and x climbs to it."""
        start, target = self.at.hyperparameters, entry.hyperparameters
        allowed = _restricted_prior(self.prior, frozenset(np.flatnonzero(target.log_smoothing == np.inf).tolist()))[1]
        left = allowed @ (allowed.T @ start.coefficients)
        move, share, trial = target.coefficients - left, 1.0, target
        resolution = _HALF_PRECISION * (1.0 + float(np.max(np.abs(left))))
        while share * float(np.linalg.norm(move)) > resolution and not _expected_rise(self.prior, start, self.at.point, trial) >= -self.tolerance:
            share *= 0.5
            trial = replace(target, coefficients=left + share * move)
        if share == 1.0:
            return entry
        log(f"eb outer: model {self.model} trial's x moved {share:.3g} of its way, where the evidence is expected to rise")
        return replace(entry, hyperparameters=trial, fraction=share * entry.fraction, certifying=False)

    # x at fixed weights

    def _newton(self) -> _NewtonB:
        at = self.at.hyperparameters
        return _newton_b(self.prior, at.log_smoothing, at.coefficients, self.at.point, self.at.correction, self.working_bytes)

    def _rises_along(self, newton: _NewtonB) -> Callable[[F64Array], bool]:
        # A fall that two solved points could not tell apart is none: the last steps before a maximum gain less than that.
        least = -max(self.tolerance, newton.rounding)
        return lambda proposal: _expected_rise(self.prior, self.at.hyperparameters, self.at.point, _trial(newton, proposal)) >= least

    def _tail(self) -> float:
        """What the last two inner gains leave to gain if the next ones go on contracting as they did, g r / (1 - r) with r their ratio: infinite where they
        don't contract, zero before there are two."""
        if len(self.inner_gains) < 2:
            return 0.0
        previous, last = self.inner_gains[-2:]
        if last <= 0.0:
            return 0.0
        if previous <= 0.0:
            return np.inf
        rate = last / previous
        return last * rate / (1.0 - rate) if rate < 1.0 else np.inf

    def _inner(self, step: HyperStep | None, remaining: float, polishes: bool) -> _OuterTrial | None:
        """The next inner step of x at the place's weights, or None where x is at its maximum there or the search ended."""
        try:
            newton = self._newton()
        except (FloatingPointError, np.linalg.LinAlgError) as error:
            self._end_walk(step, np.inf, f"no quadratic model of the evidence at x: {error}")
            return None
        if not all(np.all(np.isfinite(value)) for value in (newton.gradient, newton.eigenvalues, newton.eigenvectors)):
            self._end_walk(step, np.inf, "the quadratic model of the evidence at x is not finite")
            return None
        tail = self._tail()
        if polishes and newton.definite and max(newton.decrement, tail) <= self.polish_tolerance and self.at.state is not None:
            # A polish that ended only on a step below x's resolution would walk a flat ray to the family's boundary, where the density collapses.
            self._restate(tail=tail)
            if self.anchor is not None:
                self._settle_release()
            else:
                self._restate(polished=True)
            return None
        if self.radius is None:
            self.radius = _cauchy_radius(newton)
        if not self.radius > 0.0:
            self._end_walk(step, newton.decrement, f"trust radius {self.radius:.3g}, no inner step to take")
            return None
        self.radius, proposal = _inner_step(newton, self.radius, self._rises_along(newton))
        trial = _trial(newton, proposal)
        if not (np.all(np.isfinite(proposal)) and np.all(np.isfinite(trial.coefficients))):
            self._end_walk(step, newton.decrement, f"the inner step at radius {self.radius:.3g} is not finite")
            return None
        return _OuterTrial(trial, step, remaining, False, newton=newton, proposal=proposal, radius=self.radius, polishes=polishes)

    def _judge_inner(self, entry: _OuterTrial, newton: _NewtonB, trial: MixtureHyperparameters, point: FixedPoint | None) -> None:
        """An inner step ascends E - P at these weights, not V, so its values at the fixed points decide where they differ by more than the tolerance, which
        each is solved to. Between them, and where the oracle gives none, the trapezoid rule of the gradient's path integral does."""
        proposal = entry.proposal
        assert proposal is not None
        if point is None:
            self.unresolved += 1
            self._shorten(entry, newton, np.nan, "unresolved trial")
            return
        if not self._resolves(newton, proposal):
            self._shorten(entry, newton, np.nan, "below resolution")
            return
        weights = newton.log_smoothing[np.isfinite(newton.log_smoothing)]
        gradient = _penalized_gradient(newton.view, weights, newton.origin + proposal, point.cavity, self.working_bytes)
        if not np.all(np.isfinite(gradient)):
            self._end_walk(entry.step, newton.decrement, "the inner trial's gradient is not finite")
            return
        here = _penalized_evidence(newton.view, weights, newton.origin, self.at.point, self.working_bytes)
        there = _penalized_evidence(newton.view, weights, newton.origin + proposal, point, self.working_bytes)
        walked, highest = self.peak
        rise, peak = there - here, max(here, highest) if walked is self.at.hyperparameters else here
        falls = there < peak - self.tolerance
        if not np.any(gradient) and not falls:
            # The data no longer see x: the density has collapsed onto a lattice node, where V has no Laplace value.
            self._stand_outside(entry, newton, trial, point, "density collapsed to the family's boundary")
            return
        # Not by the decrement at the origin: a weak direction's g^2 / lambda is lowered by no step shorter than Newton's thousands of units.
        mode_gain = 0.5 * float((newton.gradient + gradient) @ proposal)
        if not (rise > self.tolerance or (not falls and _ratio_defined(mode_gain, _predicted_gain(newton, proposal)))):
            self._shorten(entry, newton, rise, "no ascent")
            return
        place = self._reached(trial, point)
        if place is None:
            self._shorten(entry, newton, rise, "unresolved trial")
            return
        before, after, gain = self.at.state, place.state, np.nan
        if before is not None and after is not None:
            gain = _path_gain(self.prior, before, after, trial.coefficients - self.at.hyperparameters.coefficients)[0]
        # A step may leave the certified places only where x's decrement is a sliver of the state's error: no step of x moves the certificate
        # there, and refusals would only halve. Elsewhere V has nothing to rise by out there, and the walk is blind.
        departs = (
            before is not None and after is None and np.isfinite(newton.decrement) and np.isfinite(before.decrement) and np.isfinite(before.error)
            and before.decrement <= 0.5 * before.error
        )
        if before is not None and not departs and not np.isfinite(gain):
            self._shorten(entry, newton, rise, "no certified value")
            return
        if before is None and after is None:
            if self.last_step is not None and self._move(point) <= 2.0 * self.tolerance:
                # The data don't see this move of x, and nothing that could be certified changes along the walk.
                reason = "fixed point unmoved outside every basin"
                if self.anchor is None and self.departure is not None:
                    self._end_walk(entry.step, newton.decrement, reason)
                else:
                    self._stand_outside(entry, newton, trial, point, reason)
                return
            if self.anchor is not None:
                # A release is judged by V at the freed weights, and this step measures none: shorter ones reach a basin or settle it.
                self._shorten(entry, newton, rise, "no certified value")
                return
        # Whether the walk is the search for a first certified place: there the mode objective's gain is the only one to measure.
        searching = before is None and self.anchor is None and self.departure is None
        if departs:
            self.departure = self.at
        self.inner_gains = [*self.inner_gains, float(gain)] if before is not None and after is not None else []
        log(
            f"eb outer: model {self.model} inner step accepted: length {float(np.linalg.norm(proposal)):.3g} (radius {entry.radius:.3g}), decrement "
            f"{newton.decrement:.3g} {'definite' if newton.definite else 'indefinite'}, evidence rose by {rise:.3g}, gain {gain:.4g}, state error "
            f"{np.inf if after is None else after.error:.3g} (decrement {np.inf if after is None else after.decrement:.3g})"
        )
        self._step_to(place)
        self.peak = (trial, max(peak, there))
        if after is not None:
            self._progressed()
        # The radius grows only after a step that measured a gain: of V, or on the search for a first certified place.
        self.radius = entry.radius
        if np.isfinite(gain) or searching:
            agreement = _inner_step_agreement(newton.gradient, gradient, proposal)
            self.radius = _next_radius(newton, proposal, entry.radius, float(np.linalg.norm(proposal)), *agreement)
        if entry.polishes:
            self.pending = self._inner(entry.step, entry.remaining, True)

    @staticmethod
    def _resolves(newton: _NewtonB, proposal: F64Array) -> bool:
        """Whether a step is long enough to tell its end from its start: below that the decrements of both are rounding, and a test is a coin toss."""
        return float(np.linalg.norm(proposal)) > _HALF_PRECISION * (1.0 + float(np.max(np.abs(newton.origin))))

    def _shorten(self, entry: _OuterTrial, newton: _NewtonB, rise: float, why: str) -> None:
        """An inner step is refused: half of it is next, unless that ends at x's resolution."""
        assert entry.proposal is not None
        length = float(np.linalg.norm(entry.proposal))
        self.halvings += 1
        self.inner_gains = []
        log(
            f"eb outer: model {self.model} inner step refused: length {length:.3g} (radius {entry.radius:.3g}), decrement {newton.decrement:.3g}, "
            f"evidence rose by {rise:.3g}, {why}"
        )
        if self._resolves(newton, entry.proposal):
            self.radius, shorter = _inner_step(newton, 0.5 * length, self._rises_along(newton))
            self.pending = replace(entry, hyperparameters=_trial(newton, shorter), proposal=shorter, radius=self.radius, fraction=0.5 * entry.fraction)
        elif self.departure is not None:
            self._end_walk(entry.step, newton.decrement, "the inner step is below resolution outside every basin")
        elif entry.polishes and self.anchor is not None:
            self._settle_release()
        elif entry.polishes and self.at.state is not None:
            # x is at its maximum here to double precision: planned once more, and no tighter polish is asked for.
            self._restate(polished=True, at_resolution=True)
        elif newton.definite and entry.step is not None:
            # What stops the certificate is not x.
            self._uncertified(entry.step, newton.decrement, entry.remaining, "x at its maximum to double precision")
        elif newton.definite and self.last_step is not None:
            self._uncertified(self.last_step, newton.decrement, np.inf, "x at its maximum at a saddle of V's model, no certified hyper step")
        else:
            self._end_walk(
                entry.step, newton.decrement, "the Newton-B step makes no certified progress at the fixed point "
                + ("(the weights have no evaluated step)" if newton.definite else "(B + S is indefinite there)"),
            )

    def _stand_outside(self, entry: _OuterTrial, newton: _NewtonB, trial: MixtureHyperparameters, point: FixedPoint, reason: str) -> None:
        """The search ends at a trial where V has no value and no step can find one. A release's polish that comes there is judged by the place it left."""
        if self.anchor is not None:
            self._settle_release()
            return
        self._step_to(replace(self.at, hyperparameters=trial, point=point, state=None))
        if self.last_step is None:
            self._end_walk(entry.step, newton.decrement, f"{reason} before any hyper step certified a value")
        else:
            self._uncertified(self.last_step, newton.decrement, np.inf, reason)

    # joint trials

    def _judge_entering(self, entry: _OuterTrial, trial: MixtureHyperparameters, point: FixedPoint | None) -> None:
        """Accepted where the trial's place is certified and no lower than this one."""
        place = None
        if point is not None and _enters_lower(self.prior, self.at.hyperparameters, self.at.point, trial, point, self.working_bytes, self.tolerance):
            log(f"eb outer: model {self.model} first step refused: the start stands higher at the trial's weights")
        else:
            place = self._reached(trial, point)
        if place is not None and place.state is not None:
            self._jump_to(place)
            self._progressed()
            return
        self.halvings += 1
        self.pending = self._inner(entry.step, entry.remaining, False)

    def _judge_release(self, entry: _OuterTrial, trial: MixtureHyperparameters, point: FixedPoint | None) -> None:
        place = self._reached(trial, point)
        if place is None:
            self._refuse_release(trial, entry.predicted)
            return
        self._jump_to(place)
        self.pending = self._inner(entry.step, entry.remaining, True)

    def _settle_release(self) -> None:
        """x is polished at the freed weights: the release stands where V rose by it (``_rises``)."""
        anchor, polished = self.anchor, self.at.state
        assert anchor is not None and anchor.place.state is not None
        left = anchor.place.state
        self.departure = None
        realized, resolution = -np.inf, np.inf
        if polished is not None:
            resolution = polished.error + left.error
            if np.isfinite(polished.offset) and np.isfinite(left.offset):
                realized = (polished.value + polished.offset) - (left.value + left.offset)
            else:
                realized = polished.value - left.value
        self.remainder = abs(realized - anchor.predicted) if np.isfinite(realized) else np.inf
        if polished is not None and _rises(realized, resolution, polished, self.tolerance):
            self.anchor = None
            self._restate(polished=True)
            self._progressed()
            return
        self._refuse_release(self.at.hyperparameters, anchor.predicted if polished is None else 0.0)

    def _refuse_release(self, freed: MixtureHyperparameters, promised: float) -> None:
        """Back to the place the release left, whose blocks are not freed again; ``promised`` is the gain that nothing judged (``unjudged``)."""
        anchor = self.anchor
        assert anchor is not None
        blocks = _finite_only_in(freed, anchor.place.hyperparameters)
        self.refused_releases.add(blocks)
        self.course.refused.update(self.names[position] for position in blocks)
        self.unjudged += max(promised, 0.0)
        self.at, self.anchor, self.radius, self.displaced = anchor.place, None, None, True
        self.inner_gains = anchor.inner_gains

    def _judge_joint(self, entry: _OuterTrial, trial: MixtureHyperparameters, point: FixedPoint | None) -> None:
        """Accepted where V's realized gain is above the tolerance for certain (``_rises``), so there are at most (V* - V(rho_0)) / tolerance of them."""
        state, step, whole = self.at.state, entry.step, entry.fraction == 1.0
        assert state is not None and step is not None
        if point is not None and entry.certifying and whole and (move := self._move(point)) <= 2.0 * self.tolerance:
            self._end_at(trial, point, step, state.decrement, entry.remaining, move)
            return
        known = self.remainder
        place = self._reached(trial, point)
        end = None if place is None else place.state
        if whole:
            self.whole_uncertifiable = end is None
        gain, resolution, outcome = -np.inf, np.nan, "no fixed point" if place is None else "no certified value"
        if end is not None:
            gain, resolution = _path_gain(self.prior, state, end, trial.coefficients - self.at.hyperparameters.coefficients)
            if whole:
                self.remainder = abs(gain - entry.predicted)
            outcome = "accepted" if _rises(gain, resolution, end, self.tolerance) else "refused"
        log(
            f"eb outer: model {self.model} joint trial at fraction {entry.fraction:.4g} of a step{' (x and weights)' if entry.blended else ''} "
            f"predicted {entry.predicted:.4g}: realized {gain:.4g} (resolution {resolution:.3g}), trial state error {np.inf if end is None else end.error:.3g}, "
            f"decrement {np.inf if end is None else end.decrement:.3g}: {outcome}"
        )
        if place is not None and outcome == "accepted":
            self.polish_tolerance = self.tolerance
            self._jump_to(place)
            self._progressed()
        elif place is None or end is None or not self._certified_by(entry, step, state, place, gain, resolution):
            self._halve(entry, step, state, gain, place is not None and end is None, known)

    def _certified_by(self, entry: _OuterTrial, step: HyperStep, state: _State, place: _Place, gain: float, resolution: float) -> bool:
        """Whether what a refused joint trial measured certifies the fit, which then ends."""
        if entry.fraction == 1.0 and not entry.certifying:
            # Only the model's remainder was unknown, and this trial measured it. It is also the trial that a certifying plan would take.
            measured = float(_remaining_gain(entry.predicted, self.remainder + self.unjudged, state, step, self.tolerance))
            if measured <= self.tolerance and (move := self._move(place.point)) <= 2.0 * self.tolerance:
                self.history.append(measured)
                self._end_at(place.hyperparameters, place.point, step, state.decrement, measured, move)
                return True
        if state.polished and self.whole_uncertifiable and not entry.blended:
            # The whole step's end has no value, so its remainder can't be measured. What is left is then the most that a fraction up to this
            # one reaches, or what the plan promises beyond it, which nothing has measured: V can be flat here and high there.
            segment = step.hyperparameters.coefficients - self.at.hyperparameters.coefficients
            remaining = (
                max(self._segment_reach(segment, entry.fraction, gain), entry.predicted, 0.0)
                + self.unjudged + resolution + state.tail + step.evidence_error + step.stationarity_gain
            )
            if remaining <= self.tolerance and (move := self._move(place.point)) <= 2.0 * self.tolerance:
                self._end(step, state.decrement, remaining, move)
                return True
        return False

    def _halve(self, entry: _OuterTrial, step: HyperStep, state: _State, gain: float, no_value: bool, known: float) -> None:
        """After a refused joint trial: half of it, a new plan from what it measured, or a polish of x. ``known``: the remainder before it."""
        self.halvings += 1
        current, target = self.at.hyperparameters, step.hyperparameters
        # A block that the step moved to its edge lost there at its own fixed point: the next steps keep it finite.
        edged = _finite_only_in(current, target)
        new_edge = bool(edged - self.refused_edges)
        self.refused_edges |= edged
        if new_edge and np.isneginf(gain):
            self.unjudged += max(entry.predicted, 0.0)
        if state.polished and self.remainder < known:
            # The certificate is read again with the smaller remainder first: at most one plan per measured decrease.
            return
        segment, fraction, weights = target.coefficients - current.coefficients, 0.5 * entry.fraction, current.log_smoothing
        # Halvings at the step's weights tend to this x at those weights, which need not have a value of V either. Once one had none, the finite
        # weights move by the fraction too, so the halvings tend to this place.
        finite = np.isfinite(weights) & np.isfinite(target.log_smoothing)
        blended = entry.blended or (no_value and entry.fraction < 1.0 and bool(np.any(weights[finite] != target.log_smoothing[finite])))
        longer = fraction * float(np.linalg.norm(segment)) > _HALF_PRECISION * (1.0 + float(np.max(np.abs(current.coefficients))))
        same_edges = np.array_equal(target.log_smoothing == np.inf, weights == np.inf)
        if same_edges and longer and self._worth_halving(entry, state, segment, gain, blended):
            log_smoothing = np.array(target.log_smoothing, copy=True)
            if blended:
                log_smoothing[finite] = weights[finite] + fraction * (target.log_smoothing[finite] - weights[finite])
            halved = MixtureHyperparameters(coefficients=current.coefficients + fraction * segment, log_smoothing=log_smoothing)
            # The first blended halving is on a path of its own, so its gain is compared with none.
            realized = max(gain, entry.realized) if blended == entry.blended else -np.inf
            self.pending = replace(entry, hyperparameters=halved, certifying=False, fraction=fraction, blended=blended, realized=realized)
        elif (state.polished and self.weight_tolerance < entry.weights_tolerance) or new_edge:
            # Planned again, with the weights searched further or the edge refused.
            return
        elif not state.polished:
            self.pending = self._inner(entry.step, entry.remaining, True)
        else:
            if not state.at_resolution and max(state.decrement, state.tail) > self.polish_tolerance:
                # The decision asked for a smaller decrement than the polish reached.
                self.pending = self._inner(entry.step, entry.remaining, True)
                if self.pending is not None:
                    self._restate(polished=False)
            if self.pending is None and self.fit is None:
                self._uncertified(step, state.decrement, entry.remaining, "polished state's joint trial refused")

    def _worth_halving(self, entry: _OuterTrial, state: _State, segment: F64Array, gain: float, blended: bool) -> bool:
        """Whether a shorter part of a refused joint step can still be accepted: the gains rise as it gets shorter, or have no value yet, and the most a
        shorter one can reach is more than this place's error, which each has to clear."""
        if not (np.isneginf(gain) or gain > (max(entry.realized, 0.0) if blended else entry.realized)):
            return False
        measured = state.polished or np.isfinite(gain)
        # Blended halvings tend to the place itself, where the gain is 0, so their rise ends. From a polished place whose whole step has no value,
        # the others tend to what ``_certified_by`` can close on.
        if (blended and measured) or (not blended and state.polished and self.whole_uncertifiable):
            return True
        reach = self._segment_reach(segment, entry.fraction, gain) if measured else _halved_reach(self._slope_along(segment), entry.predicted, entry.fraction)
        return reach - state.error > self.tolerance

    def _slope_along(self, segment: F64Array) -> float:
        newton = self._newton()
        return float(newton.gradient @ (newton.allowed.T @ segment))

    def _segment_reach(self, segment: F64Array, fraction: float, gain: float) -> float:
        """The most any shorter part of a refused joint step gains, by the quadratic s f + c f^2 through the slope here and the ``gain`` at ``fraction``: its
        peak s^2 / (4 |c|) where that lies before ``fraction``, else the gain itself. Without bound where the gain has no value."""
        if not np.isfinite(gain):
            return np.inf
        slope = self._slope_along(segment)
        if slope <= 0.0:
            return max(gain, 0.0)
        curvature = (gain - slope * fraction) / (fraction * fraction)
        if curvature >= 0.0 or fraction <= slope / (2.0 * -curvature):
            return max(gain, 0.0)
        return slope * slope / (4.0 * -curvature)


@_step_scoped
def fit_hyperparameters(
    prior: ScaleMixturePrior, starts: Sequence[MixtureHyperparameters], fixed_points: FixedPoints, working_bytes: int, tolerance: float,
    courses: Sequence[Course] = (),
) -> list[OuterFit]:
    """Each model's empirical Bayes at its fixed point: the ascent of V(rho), the Laplace evidence of the penalty weights with its line-integral corrections,
    with x its inner solve (``_Search``), until at most ``tolerance`` nats of the computed V may be left. That is a criterion of convergence, no bound on V's
    error against the exact evidence (``_line_corrections``). ``courses``, one per model, take what the plans tried and what was taken back.

    The oracle is left at the returned fixed points."""
    points = list(fixed_points(list(starts)))
    if any(point is None for point in points):
        raise FloatingPointError("a starting point has no certified fixed point")
    searches = [
        _Search(model, prior, start, point, course, working_bytes, tolerance)
        for model, (start, point, course) in enumerate(zip(starts, points, courses or [Course() for _start in starts])) if point is not None
    ]
    # A search holds its fixed point only while it stands there.
    del points
    while True:
        for search in searches:
            search.plan()
        ended = all(search.fit is not None for search in searches)
        if ended and not any(search.displaced for search in searches):
            return [search.result() for search in searches]
        # As they were asked for before a stop: another processor's last digits would belong to other fixed points.
        trials = [search.asked for search in searches] if ended else once("trials", lambda: [search.asked for search in searches])
        for search in searches:
            search.restore()
        if ended:
            fixed_points(trials)
            return [search.result() for search in searches]
        for search, trial, point in zip(searches, trials, fixed_points(trials)):
            search.judge(trial, point)
