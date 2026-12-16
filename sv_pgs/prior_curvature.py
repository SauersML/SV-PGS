"""The evidence's total curvature in the prior's coefficients at a fixed point.

At a fixed point the evidence E(x) has the fixed-cavity gradient, and its negative Hessian B is the fixed-cavity curvature
A plus the response of every cavity to x with the fixed point solved again (``_total_curvature_columns``). A alone counts
the information of correlated variants more than once.
"""

from __future__ import annotations

import contextvars
import hashlib
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from sv_pgs._typing import F64Array
from sv_pgs.krylov_recycle import block_gcro_dr
from sv_pgs.progress import log
from sv_pgs.scale_mixture_ep import _EPSILON, Cavity, ScaleMixturePrior
from sv_pgs.tilted_moments import _data_objective, _through_z, _through_z_transposed, _variant_derivatives, _VariantDerivatives

# The directions a curvature is being solved for (a digest of their bytes): a posterior that keeps its solves' answers
# per directions warm-starts the next fixed point's solves for the same directions from them (``full_data_fit``).
solve_key: contextvars.ContextVar[bytes | None] = contextvars.ContextVar("prior_curvature_solve_key", default=None)


@dataclass(frozen=True)
class GaussianPosterior:
    """q's linear responses at the fixed point, for the total curvature B: ``solve(R, e)`` is Sigma R, each column
    to relative error e in the posterior metric, and ``variance_jvp(W)`` is -(Sigma o Sigma) W, both (p x r). Stage 2
    answers them with extra right-hand sides of its solve and with ``marginal_variances.variance_jvp``.

    ``linear_response(left, right, diagonal, weight, B)``, when a posterior can give it, is the exact solution X of
    (I - (I - diag(weight) (Sigma o Sigma)) (diag(left) Sigma diag(right) + diag(diagonal))) X = B: the linear response
    ``_total_curvature_columns`` otherwise finds by GMRES (the small-n route factors this p x p matrix once).

    ``cavity_response(m_x E, s2_x E)``, for a fixed point that is not EP's (the mean-field fixed point, whose cavity
    is the pseudo-likelihood: ``mean_field``), is that fixed point's own response (dh, dP) of every variant's cavity
    to the directions' fixed-cavity moment changes (both p x r); ``_total_curvature_columns`` then takes B from it
    directly and never asks ``solve`` or ``variance_jvp``, which such a posterior leaves None."""

    solve: Callable[[F64Array, float], F64Array] | None = None
    variance_jvp: Callable[[F64Array], F64Array] | None = None
    linear_response: Callable[[F64Array, F64Array, F64Array, F64Array, F64Array], F64Array] | None = None
    # ``local_response(left, right, diagonal, weight)``: V -> M^-1 V for the same matrix with Sigma replaced by its
    # block-local part (read-free), the preconditioner of the Krylov route (``krylov_recycle``).
    local_response: Callable[[F64Array, F64Array, F64Array, F64Array], Callable[[F64Array], F64Array]] | None = None
    cavity_response: Callable[[F64Array, F64Array, float], tuple[F64Array, F64Array]] | None = None
    # The largest relative error any of this posterior's solves has returned a column at (``full_data_fit``'s
    # ``_relative_solve``): above the request where a column stopped at float64's floor short of it, which
    # ``TotalCurvature`` reports. None where every solve meets its request.
    reached: Callable[[], float] | None = None

    def __post_init__(self) -> None:
        if self.cavity_response is None and (self.solve is None or self.variance_jvp is None):
            raise ValueError("a GaussianPosterior answers by solve and variance_jvp, or by cavity_response.")


class LinearResponseError(RuntimeError):
    """B's linear response could not be solved to its tolerance. Not a FloatingPointError: the outer loop reads those
    as "no certified maximum here" and steps on; without B the fit cannot be certified at all."""


def _total_curvature_columns(
    prior: ScaleMixturePrior,
    coefficients: F64Array,
    cavity: Cavity,
    posterior: GaussianPosterior,
    working_bytes: int,
    relative_tolerance: float,
    directions: F64Array,
    derivatives: _VariantDerivatives | None = None,
    fixed_cavity: F64Array | None = None,
) -> F64Array:
    """B_z E for the given z-space directions E (columns): B = -d2 log Z_EP / dz2 with EP re-solved, without
    re-solving EP; B in x on a view is (M K)' B_z (M K). ``derivatives`` and
    ``fixed_cavity`` (the variants' derivatives and A at this x and cavity) are formed here when not given.

    B_z E = A E - m_x' dh + s2_x' dP / 2 (d grad_x log Z_j / dh_j = m_x and d grad_x log Z_j / dP_j = -s2_x / 2, with
    B the negative derivative), where the cavity response (dh, dP) to a direction E solves the linear response of the
    EP fixed point:
        (Q + diag tau) dm = (m + m_P / v) dP + m_x E / v          (``posterior.solve``)
        dh = (dm - m_P dP - m_x E) / v
        v^2 dP = -(Sigma o Sigma)_off (dv / v^2 + dP),  dv = v_h dh + v_P dP + v_x E   (``posterior.variance_jvp``)
    dP is the fixed point of that affine map, found by GMRES on all directions at once to ``relative_tolerance``, with
    the restart length that fits ``working_bytes``.
    """
    if derivatives is None:
        derivatives = _variant_derivatives(prior, coefficients, cavity, working_bytes)
    if fixed_cavity is None:
        fixed_cavity = -_data_objective(prior, coefficients, cavity, working_bytes).hessian
    mean_by_z = _through_z(prior, derivatives.density_blocks("mean_by_density", prior), derivatives.mean_by_log_scale, directions)
    variance_by_z = (
        _through_z(prior, derivatives.density_blocks("second_by_density", prior), derivatives.second_by_log_scale, directions)
        - 2.0 * derivatives.mean[:, None] * mean_by_z
    )
    if posterior.cavity_response is not None:
        # The fixed point's own cavity response (a mean-field fixed point: ``mean_field``), exact by construction.
        shift_step, precision_step = posterior.cavity_response(mean_by_z, variance_by_z, relative_tolerance)
        return _total_from_response(prior, fixed_cavity, derivatives, directions, shift_step, precision_step)
    solve, variance_jvp = posterior.solve, posterior.variance_jvp
    assert solve is not None and variance_jvp is not None
    # A variant whose tilted law is a point mass at zero (all its prior mass where v = u e^t underflows to 0) does not
    # respond: its mean and every derivative are zero for every cavity, so dh = dP = 0 exactly (the limit of the map,
    # whose 1/v factors are 0/0 there). Its rows are identity rows of the fixed point, with zero offset.
    live = derivatives.variance > 0.0
    inverse = np.where(live, 1.0 / np.where(live, derivatives.variance, 1.0), 0.0)
    inverse_column = inverse[:, None]
    live_column = live[:, None].astype(np.float64)

    def through(precision_step: F64Array, inner: float, affine: bool = True) -> tuple[F64Array, F64Array, F64Array]:
        # The map is affine in dP. With ``affine`` False its constant (the E terms) is dropped, which leaves its linear
        # part exactly: GMRES applies that, so each solve inside is accurate relative to what it applies, not to the
        # constant, as a difference of two solves would be.
        # A scalar zero, so the linear part applies to any number of columns (a block Krylov step's).
        mean_constant = mean_by_z if affine else 0.0
        mean_step = solve(
            (derivatives.mean + derivatives.mean_by_precision * inverse)[:, None] * precision_step + mean_constant * inverse_column, inner
        )
        shift_step = (mean_step - derivatives.mean_by_precision[:, None] * precision_step - mean_constant) * inverse_column
        variance_step = derivatives.variance_by_shift[:, None] * shift_step + derivatives.variance_by_precision[:, None] * precision_step
        if affine:
            variance_step = variance_step + variance_by_z
        response = variance_step * inverse_column**2 + live_column * precision_step
        return shift_step, response + variance_jvp(response) * inverse_column**2, response

    shape = mean_by_z.shape
    # ``through`` is affine in dP, with linear part (I - diag(1/v^2) (Sigma o Sigma)) R and R = diag(v_h / v^3) Sigma
    # diag(m + m_P / v) + diag(1 + v_P / v^2 - v_h m_P / v^3) (a point mass's rows the identity's).
    left = derivatives.variance_by_shift * inverse**3
    gain = derivatives.mean + derivatives.mean_by_precision * inverse
    diagonal = live + derivatives.variance_by_precision * inverse**2 - derivatives.variance_by_shift * derivatives.mean_by_precision * inverse**3
    weight = inverse**2
    if posterior.linear_response is not None:
        # The posterior solves its fixed point exactly.
        _shift, offset, _start = through(np.zeros(shape), relative_tolerance)
        try:
            precision_step = posterior.linear_response(left, gain, diagonal, weight, offset)
        except np.linalg.LinAlgError as error:
            # I - L singular: the EP fixed point is not locally stable, and its linear response does not exist.
            raise LinearResponseError(f"the EP fixed point's linear response is singular: {error}") from error
        return _total_from_response(prior, fixed_cavity, derivatives, directions, through(precision_step, relative_tolerance)[0], precision_step)
    # The linear part applies one p x p operator to every direction column, so the solve is block Krylov over the
    # columns (``krylov_recycle.block_gcro_dr``): each application serves them all, restarts keep the
    # slowest harmonic Ritz space, and ``local_response`` (read-free) preconditions it; it stops where a cycle no longer
    # lowers its residual. Each product solves the posterior only to ``inner``, so the operator itself errs,
    # and the Krylov residual estimate can sit far below the true one (inexact Krylov: Simoncini and Szyld, SIAM J. Sci.
    # Comput. 25, 2003): half the tolerance goes to the Krylov solve, half to the products. The true residual is
    # measured once the solve meets its own tolerance; while it exceeds the tolerance, the inner solves tighten by the
    # measured excess (the operator's own amplification of their error) and the solve continues from where it stopped.
    precondition = None if posterior.local_response is None else posterior.local_response(left, gain, diagonal, weight)
    inner = relative_tolerance
    solution = np.zeros(shape)
    floor_residual = np.inf
    while True:
        try:
            _shift, offset, start_response = through(np.zeros(shape), inner)
        except ValueError as error:
            if inner >= relative_tolerance:
                raise
            # The solver cannot reach the tightened accuracy in float64: the response is not resolvable here.
            raise LinearResponseError(f"the EP fixed point's linear response cannot be resolved: {error}") from error
        # The map's last step cancels the diagonal of Sigma o Sigma against v^2: its value is known only to eps times
        # the terms that cancel, which is where the residual can stop.
        rounding = _EPSILON * float(np.linalg.norm(start_response))

        def linear_part(values: F64Array, inner: float = inner) -> F64Array:
            return values - through(values, inner, affine=False)[1]

        try:
            result = block_gcro_dr(
                linear_part, offset, relative_tolerance=0.5 * relative_tolerance, absolute_tolerance=rounding, working_bytes=working_bytes,
                start=solution, precondition=precondition,
            )
        except (FloatingPointError, ValueError) as error:
            raise LinearResponseError(f"the EP fixed point's linear response did not converge: {error}") from error
        solution = result.solution
        target = max(relative_tolerance * float(np.linalg.norm(offset)), rounding)
        residual = result.residual_norm
        if residual <= target:
            break
        # The residual is measured with products at ``inner``, so it carries their error: the inner solves tighten by
        # the measured excess each round, which ends where they reach float64's attainable accuracy rather than on one
        # noisy comparison (3.61 then 4.26 against 3.34). That end is either the solver refusing (above)
        # or, where it returns a certificate above the request instead, float64's unit roundoff:
        # no solve delivers a request below it, so the solves stay there, and the Krylov solve continues from its true
        # residual for as long as each such round lowers it.
        tightened = inner * 0.5 * target / residual
        if tightened < _EPSILON:
            if not residual < floor_residual:
                raise LinearResponseError(
                    f"the EP fixed point's linear response cannot be resolved in float64: its true residual {residual:.3e} stays above "
                    f"{target:.3e} with the posterior solves at float64's unit roundoff"
                )
            floor_residual, tightened = residual, _EPSILON
        inner = tightened
    return _total_from_response(prior, fixed_cavity, derivatives, directions, through(solution, inner)[0], solution)


def _total_from_response(
    prior: ScaleMixturePrior, fixed_cavity: F64Array, derivatives: _VariantDerivatives, directions: F64Array, shift_step: F64Array, precision_step: F64Array
) -> F64Array:
    """B_z E from A (``fixed_cavity``) and the cavity response (dh, dP) to each direction E (``_total_curvature_columns``)."""
    return fixed_cavity @ directions - _through_z_transposed(prior, derivatives.density_blocks("mean_by_density", prior), derivatives.mean_by_log_scale, shift_step) + 0.5 * (
        _through_z_transposed(prior, derivatives.density_blocks("second_by_density", prior), derivatives.second_by_log_scale, precision_step)
    )


class TotalCurvature:
    """B at a fixed point, on the coefficient directions it is asked for. The linear response is solved for the directions
    asked first (the free coefficients of the current edges) and extended by the new ones when a view adds some, to the
    relative accuracy at which log|B + S| is known to ``tolerance``."""

    def __init__(
        self, prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, posterior: GaussianPosterior, working_bytes: int, tolerance: float,
        fixed_cavity: F64Array,
    ) -> None:
        self._arguments = (prior, coefficients, cavity, posterior, working_bytes, max(tolerance / coefficients.shape[0], _EPSILON))
        self._fixed_cavity = fixed_cavity
        self._derivatives: _VariantDerivatives | None = None
        # An orthonormal basis Q of the directions solved so far, and M' B_z M Q.
        self._basis = np.zeros((coefficients.shape[0], 0))
        self._total = np.zeros((coefficients.shape[0], 0))

    def on(self, directions: F64Array) -> F64Array:
        """K' B K for the orthonormal directions K (columns, in x)."""
        missing = directions - self._basis @ (self._basis.T @ directions)
        # A direction is new where it leaves the solved span by more than the span's rounding.
        values, vectors = np.linalg.eigh(missing.T @ missing)
        new = values > _EPSILON * directions.shape[0]
        if np.any(new):
            added = missing @ vectors[:, new] / np.sqrt(values[new])
            added = np.linalg.qr(added - self._basis @ (self._basis.T @ added))[0]
            self._basis, self._total = np.column_stack([self._basis, added]), np.column_stack([self._total, self._solved(added)])
        total = directions.T @ self._total @ (self._basis.T @ directions)
        return 0.5 * (total + total.T)

    def _solved(self, directions: F64Array) -> F64Array:
        prior, coefficients, cavity, posterior, working_bytes, relative_tolerance = self._arguments
        started = time.perf_counter()
        if self._derivatives is None:
            self._derivatives = _variant_derivatives(prior, coefficients, cavity, working_bytes)
        formed = time.perf_counter()
        directions_z = prior.coefficient_map @ directions
        token = solve_key.set(hashlib.sha256(np.ascontiguousarray(directions_z).tobytes()).digest())
        try:
            total = _total_curvature_columns(
                prior, coefficients, cavity, posterior, working_bytes, relative_tolerance, directions_z,
                derivatives=self._derivatives, fixed_cavity=self._fixed_cavity,
            )
        finally:
            solve_key.reset(token)
        reached = posterior.reached() if posterior.reached is not None else 0.0
        log(
            f"eb curvature: {directions.shape[1]} directions over {prior.variant_count} variants, {prior.class_count} classes x "
            f"{prior.grid_size} nodes; derivatives {formed - started:.1f} s, response {time.perf_counter() - formed:.1f} s"
            f"{f', its solves short of the {relative_tolerance:.1e} asked at {reached:.1e}' if reached > relative_tolerance else ''}"
        )
        return prior.coefficient_map.T @ total
