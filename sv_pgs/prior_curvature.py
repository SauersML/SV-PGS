"""The curvature of the evidence in the prior's coefficients with the fixed point solved again."""

from __future__ import annotations

import copy
import functools
import time
from dataclasses import dataclass, replace
from typing import Callable, Iterator, NamedTuple, Protocol

import numba
import numpy as np

from sv_pgs import engine_kernels
from sv_pgs._typing import F64Array, I64Array
from sv_pgs.compiled import compiled
from sv_pgs.host_kernels import _block_side, _launch_blas, product as dense_product, row_kernel, workers_for
from sv_pgs.looked_up_moves import LookedUpMoves, Moved
from sv_pgs.memory_broker import _CUPY_ALLOCATION_ALIGNMENT, current_broker, device_pool, grantable, to_host
from sv_pgs.phase_timer import part
from sv_pgs.progress import log
from sv_pgs.scale_mixture import _EPSILON, _TINY, ScaleMixturePrior, _Anchor, _density_and_scale, class_log_density, log_scale
from sv_pgs.tilted_laws import (
    _DEVICE, _RECORD_PARTS, _ROWS_TOGETHER, _STEP_CACHE, Cavity, _class_terms, _condensed, _data_objective,
    _device_inputs, _dot, _looked_up, _node_terms, _responses, _row_chunks, _variance_terms, device_scope,
)


class CavityMoves(Protocol):
    """What the variants' means and variances change by at fixed cavities along r directions E of the coefficients: Y = m_x E and W = v_x E. Held for all variants they would be the
    largest arrays of a fit, so what is wanted of them is formed in one pass over the variants."""

    def sums(self, weight: F64Array, by_mean: F64Array, by_variance: F64Array) -> tuple[F64Array, F64Array]:
        """Y' diag(weight) Y (r x r), and Y' by_mean + W' by_variance (r)."""

    def columns(self, combinations: F64Array, weight: F64Array, out: F64Array) -> None:
        """diag(weight) Y T for the ``combinations`` T (r x s), into the leading s columns of ``out``."""


CavityCurvature = Callable[[CavityMoves, int, float], tuple[F64Array, float]]
"""(those changes, r, e) -> E'(B - A)E (r x r) and the relative error of its solve, e or less where float64 has that: what the cavities' response to the prior adds to the fixed-cavity
curvature (``band_solve.mean_field_curvature``)."""
CavityCoupling = Callable[[F64Array | None], float]
"""q's means at another prior -> D'OD over sum_j P_j D_j^2 for their moves D from the fixed point's, O the precision of q's data off its diagonal: one read
of the genotypes. None -> the same for the fixed point's means themselves, D from zero, without a read."""


class NoCertifiedProgress(FloatingPointError):
    """The outer loop's step shrank to double precision with every trial refused, where no uncertified fit can be
    returned honestly (the weights have no evaluated step, or B + S is indefinite there)."""


class NoResponse(np.linalg.LinAlgError):
    """A fixed point whose responses cannot be solved: their linear system has no factor, or no room for one. The outer loop
    refuses a trial there; asked for at the place a model stands, it ends that model's walk."""


class CurvatureCorrection:
    """C = B - A at a fixed point: the part of the total curvature from the cavities' response, in the full prior's x coordinates.

    V evaluates B + S at the x_rho its search re-maximizes, where no fixed point has been solved; the correction is held
    at the fixed point x_k and A moves with x, so B + S is taken as A(x_rho) + S + C. At x_rho = x_k that is B + S
    exactly, which is where the certificate is taken; elsewhere it is B to first order in x_rho - x_k, as A is. A
    view's coordinates are x = K x_view with M_view = M K, so the correction there is K' C K. For independent effects
    (normal means) the cavities do not move with the prior, so C = 0.

    Either given whole (``coefficient_map`` and ``matrix``), or formed only where it is asked (``form``, from
    ``curvature_correction``): first on the free coefficients of the current edges, and once more, on all of them, when a
    view releases an edge. ``form(E, e)`` is E'B_z E with its response to relative error e, and the error it
    reached; ``tightened`` forms it again where that one stops a certificate.
    """

    def __init__(
        self,
        coefficient_map: F64Array | None = None,
        matrix: F64Array | None = None,
        *,
        mapping: F64Array | None = None,
        form: Callable[[F64Array, float], tuple[F64Array, float]] | None = None,
        fixed_curvature: F64Array | None = None,
        relative_tolerance: float = 0.0,
        start: functools._lru_cache_wrapper[_Start | LookedUpMoves] | None = None,
        coupling: CavityCoupling | None = None,
    ) -> None:
        self.start = start
        self.coupling = coupling
        # o over sum_j P_j D_j^2 for the means' moves D (``_response``): the means' own at first, then what ``hyper_step`` measured.
        self.ratio = 0.0 if coupling is None else coupling(None)
        self.coefficient_map = coefficient_map
        self.matrix = matrix
        self._mapping = mapping
        self._form = form
        self._fixed = fixed_curvature
        # The relative error B's response is asked for; none for a given C.
        self._relative_tolerance = relative_tolerance
        # The directions Q it was formed on (x coordinates, orthonormal), Q'M'B_z M Q and the relative error that reached.
        self._solved: tuple[F64Array, F64Array, float] | None = None

    @property
    def resolution(self) -> float:
        """The relative error of B's response: none for a correction given whole."""
        return 0.0 if self._solved is None else self._solved[2]

    def coupled(self, ratio: float) -> CurvatureCorrection:
        """The same C with another coupling of the means' moves."""
        other = copy.copy(self)
        other.ratio = ratio
        return other

    def tightened(self, relative_tolerance: float) -> CurvatureCorrection:
        """C with B's response to ``relative_tolerance``, on the directions this one has. This correction itself where it is that
        accurate already, or where there is no finer answer: its solve missed what it was asked for, at float64's floor, or a finer
        one has no answer."""
        relative_tolerance = max(relative_tolerance, _EPSILON)
        if self._solved is None or self.resolution <= relative_tolerance or self.resolution > self._relative_tolerance:
            return self
        tightened = CurvatureCorrection(
            mapping=self._mapping, form=self._form, fixed_curvature=self._fixed, relative_tolerance=relative_tolerance, start=self.start, coupling=self.coupling
        )
        tightened.ratio = self.ratio
        try:
            tightened._solve(self._solved[0])
        except NoResponse:
            return self
        return tightened

    def _solve(self, directions: F64Array) -> None:
        assert self._mapping is not None and self._form is not None
        self._solved = directions, *self._form(self._mapping @ directions, self._relative_tolerance)

    def on(self, coefficient_map: F64Array) -> F64Array:
        size = int(coefficient_map.shape[1])
        if self._form is not None:
            return self._lazy(coefficient_map)
        if self.matrix is None or self.coefficient_map is None:
            return np.zeros((size, size))
        basis = np.linalg.lstsq(self.coefficient_map, coefficient_map, rcond=None)[0]
        return basis.T @ self.matrix @ basis

    def _lazy(self, coefficient_map: F64Array) -> F64Array:
        assert self._mapping is not None and self._fixed is not None
        view = np.linalg.lstsq(self._mapping, coefficient_map, rcond=None)[0]
        if view.shape[1] == 0:
            return np.zeros((0, 0))
        missing = view if self._solved is None else view - self._solved[0] @ (self._solved[0].T @ view)
        # A direction is new when the view has a part outside the solved span beyond the span's own rounding.
        values, vectors = np.linalg.eigh(missing.T @ missing)
        new = values > _EPSILON * view.shape[0] * max(float(np.max(np.linalg.eigvalsh(view.T @ view))), np.finfo(np.float64).tiny)
        if np.any(new):
            # Where an edge was released more follow: every direction at once costs about what the next few would, since the form's
            # solve takes the columns' few independent ones.
            self._solve(np.linalg.qr(missing @ vectors[:, new] / np.sqrt(values[new]))[0] if self._solved is None else np.eye(self._mapping.shape[1]))
        assert self._solved is not None
        directions, solved, _reached = self._solved
        weights = directions.T @ view
        total = weights.T @ solved @ weights
        return 0.5 * (total + total.T) - coefficient_map.T @ self._fixed @ coefficient_map


def _records(prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity) -> tuple[ScaleMixturePrior, Cavity, F64Array]:
    """The records a sum over the variants runs over, with their weights: the condensed ones without a scale design, else the variants."""
    return (prior, cavity, np.ones(prior.variant_count)) if prior.scale_size else _condensed(prior, coefficients, cavity)


class _Start(NamedTuple):
    """The fixed point x_k of a local model, per record (``_records``): its weight, the tilted mean m_k and variance v_k there, and the mean's first-order moves J
    per node of the density and in log u; and Q = J' V_k^-1 J in z. ``size`` is sum_j m_kj^2 / v_kj, at whose size a sum of moves is rounded."""

    records: ScaleMixturePrior
    weights: F64Array
    mean: F64Array
    variance: F64Array
    by_density: F64Array
    by_log_scale: F64Array
    metric: F64Array
    size: float

    def first_moves(self, directions_z: F64Array) -> F64Array:
        """J times each direction, a column of records each."""
        out = self.by_log_scale[:, None] * (self.records.scale_design @ directions_z[self.records.density_size :])
        for position, class_rows in enumerate(self.records.class_rows):
            rows, span = _contiguous_rows(class_rows), slice(position * self.records.grid_size, (position + 1) * self.records.grid_size)
            out[rows] += dense_product(self.by_density[rows], directions_z[span])
        return out

    def pulled(self, pulls: F64Array) -> F64Array:
        """J' times a pull per record."""
        gradient = np.zeros(self.metric.shape[0])
        for position, class_rows in enumerate(self.records.class_rows):
            rows = _contiguous_rows(class_rows)
            gradient[position * self.records.grid_size : (position + 1) * self.records.grid_size] = pulls[rows] @ self.by_density[rows]
        gradient[self.records.density_size :] = (pulls * self.by_log_scale) @ self.records.scale_design
        return gradient


def _metric_piece(metric: F64Array, span: slice, scales: slice, by_mean: F64Array, by_scale: F64Array, pull: F64Array) -> None:
    """Adds J' diag(pull) J of one class's rows to the upper blocks of ``metric`` in z: J their means' moves per node ``by_mean`` and per scale column ``by_scale``."""
    pulled = (pull[:, None] * by_mean).T
    metric[span, span] += to_host(pulled @ by_mean)
    if by_scale.shape[1]:
        metric[span, scales] += to_host(pulled @ by_scale)
        metric[scales, scales] += to_host((pull[:, None] * by_scale).T @ by_scale)


def _whole_metric(metric: F64Array, density_size: int) -> F64Array:
    """``metric`` with its lower blocks, exactly symmetric."""
    metric[density_size:, :density_size] = metric[:density_size, density_size:].T
    return 0.5 * (metric + metric.T)


def _start_at(prior: ScaleMixturePrior, center: F64Array, cavity: Cavity, working_bytes: int) -> _Start | LookedUpMoves:
    """The fixed point z_k = ``center``: from the records' table where a plan with a scale design has one, else ``_Start``."""
    one, there = np.ones(1), replace(prior, coefficient_map=center[:, None], anchor=None)
    table = _looked_up(there, one, cavity) if prior.scale_size else None
    if table is not None:
        return LookedUpMoves(table, class_log_density(there, one), center[prior.density_size :])
    records, few_cavity, weights = _records(there, one, cavity)
    kept, by_density = np.empty((weights.shape[0], 3)), np.empty((weights.shape[0], prior.grid_size))
    metric, scales = np.zeros((center.shape[0], center.shape[0])), slice(prior.density_size, center.shape[0])
    with device_scope(_DEVICE.get() if prior.scale_size else np):
        for class_position, rows, fields, by_mean, _by_second in _derivative_pieces(records, one, few_cavity, working_bytes):
            xp = np if isinstance(fields, np.ndarray) else _DEVICE.get()
            pull = xp.asarray(weights[rows]) / xp.maximum(fields[:, 2], _TINY)
            span = slice(class_position * prior.grid_size, (class_position + 1) * prior.grid_size)
            _metric_piece(metric, span, scales, by_mean, fields[:, 6][:, None] * xp.asarray(records.scale_design[rows]), pull)
            kept[rows], by_density[rows] = to_host(fields[:, _KEPT_FIELDS]), to_host(by_mean)
    mean, variance, by_log_scale = kept.T.copy()
    size = float(np.sum(weights * np.square(mean) / np.maximum(variance, _TINY)))
    return _Start(records, weights, mean, variance, by_density, by_log_scale, _whole_metric(metric, prior.density_size), size)


class _Moves(NamedTuple):
    """What ``_response`` reads of the variants' moves from x_k to one x, or to each step of a line: c; D_1^2 and D^2 over v_k, D^2 over v_x, D D_1 over v_k; and D^2 times P."""

    response: F64Array | float
    first: F64Array | float
    against_start: F64Array | float
    against_own: F64Array | float
    along_first: F64Array | float
    alone: F64Array | float



_OF_LOST = [_Moves._fields.index(name) for name in ("against_own", "alone")]


def _move_sums(
    prior: ScaleMixturePrior, coefficients: F64Array, away_z: F64Array, cavity: Cavity, working_bytes: int, start: _Start
) -> tuple[F64Array, F64Array, F64Array]:
    """``_Moves``' last four at x, z_k and ``away_z`` apart, their gradients in z, a row each, and J' diag(1 / v) J and J' diag(P) J, J the means' first-order moves at x.

    A sum with pulls y on the moves D has the gradient J'y at x; over v_x the variances move too: 2 J'(D / v) - K'(D / v)^2,
    K = dv / dz = ds2 / dz - 2 m dm / dz; and in D D_1 the first-order moves do, by J_k'(D / v_k)."""
    records, few_cavity, weights = _records(prior, coefficients, cavity)
    size, scales = away_z.shape[0], slice(prior.density_size, away_z.shape[0])
    first, variances_k = start.first_moves(away_z[:, None])[:, 0], np.maximum(start.variance, _TINY)
    sums, metrics, pulls = np.zeros(len(_Moves._fields) - 2), np.zeros((2, size, size)), np.empty(weights.shape[0])
    gradients = np.zeros((sums.shape[0], size))
    with device_scope(_DEVICE.get() if prior.scale_size else np):
        for class_position, rows, fields, by_mean, by_second in _derivative_pieces(records, coefficients, few_cavity, working_bytes):
            xp = np if isinstance(fields, np.ndarray) else _DEVICE.get()
            weight, mean, own_first, alone = xp.asarray(weights[rows]), fields[:, 0], xp.asarray(first[rows]), xp.asarray(weights[rows] * few_cavity.precision[rows])
            moves, inverse, own_inverse = mean - xp.asarray(start.mean[rows]), 1.0 / xp.asarray(variances_k[rows]), 1.0 / xp.maximum(fields[:, 2], _TINY)
            by_start, by_own = weight * moves * inverse, moves * own_inverse
            pulls[rows] = to_host(by_start)
            sums += to_host(xp.stack([by_start @ moves, weight @ (by_own * moves), by_start @ own_first, alone @ xp.square(moves)]))
            squared = -weight * xp.square(by_own)
            of_mean = xp.stack([2.0 * by_start, 2.0 * weight * by_own - 2.0 * mean * squared, weight * own_first * inverse, 2.0 * alone * moves])
            by_node, by_scale = of_mean @ by_mean, of_mean * fields[:, 6]
            by_node[1] += squared @ by_second
            by_scale[1] += squared * fields[:, 7]
            span, design = slice(class_position * prior.grid_size, (class_position + 1) * prior.grid_size), xp.asarray(prior.scale_design[rows] if prior.scale_size else records.scale_design[rows])
            gradients[:, span] += to_host(by_node)
            gradients[:, scales] += to_host(by_scale @ design)
            for metric, pull in zip(metrics, (weight * own_inverse, alone), strict=True):
                _metric_piece(metric, span, scales, by_mean, fields[:, 6][:, None] * design, pull)
    gradients[2] += start.pulled(pulls)
    return sums, gradients, np.stack([_whole_metric(metric, prior.density_size) for metric in metrics])


def _anchored(prior: ScaleMixturePrior, correction: CurvatureCorrection, center: F64Array, cavity: Cavity, working_bytes: int) -> ScaleMixturePrior:
    """``prior`` with the local model about z_k = ``center`` in its own coordinates (``_Anchor``), all of it formed when first used."""
    start = correction.start or functools.cache(lambda: _start_at(prior, center, cavity, working_bytes))
    return replace(prior, anchor=_Anchor(correction, center, start, prior.coefficient_map))


class _Loss(NamedTuple):
    """``_response``'s term and its slopes in ``_Moves``' fields; the share of C in its curvature and that share's slopes."""

    value: F64Array
    slopes: F64Array
    share: F64Array
    share_slopes: F64Array
    # The weights of J' diag(1 / v) J and J' diag(P) J in the curvature, and what the term could still be off by with another coupling.
    metrics: F64Array
    open: F64Array


def _loss(moves: _Moves, ratio: float, rounding: float) -> _Loss:
    """``_response``'s formula at one x, or at each step of a line."""
    c, first, against_start, against_own, along_first, alone = np.broadcast_arrays(*(np.asarray(value, dtype=np.float64) for value in moves))
    nothing = np.zeros_like(c)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # How much of D the first-order moves explain; where they are rounding, all of a D that is rounding too and nothing of any other.
        explained = np.where(first > rounding, np.maximum((2.0 * along_first - against_start) / first, 0.0), np.where(against_start > rounding, 0.0, 1.0))
        slope = np.where((first > rounding) & (explained > 0.0), 1.0 / first, 0.0)
        explained_slopes = np.stack([nothing, -explained * slope, -slope, nothing, 2.0 * slope, nothing])
        part = np.where(against_own > 0.0, against_start / against_own, 0.0)
        room = first - c > 0.0
        inverse = 1.0 / (np.maximum(first - c, 0.0) + c * part)
        cut = (c > 0.0) & (first > rounding) & (explained > 0.0) & np.isfinite(inverse)
        # A gain, and a loss without a bound of its own: C's response for as many moves as are made.
        share = np.where(cut, against_start * inverse, np.where(slope > 0.0, against_start * slope, 1.0))
        share_slopes = np.where(cut, np.stack([
            share * inverse * (room - part), -share * inverse * room, inverse * (1.0 - c * part * inverse), np.square(share) * c / np.square(against_own), nothing, nothing,
        ]), np.stack([nothing, -against_start * np.square(slope), slope, nothing, nothing, nothing]))
        # The moves' own coupling o, and what is lost to it where they give way.
        coupled = ratio * alone
        kept = np.where(coupled > 0.0, 1.0 / (1.0 + coupled / against_own), 1.0)
        lost = 0.5 * coupled * kept
        lost_slopes = np.stack([nothing, nothing, nothing, 0.5 * np.square(1.0 - kept), nothing, 0.5 * ratio * np.square(kept)])
    known, weight = 0.5 * c * share, np.square(explained)
    known_slopes = 0.5 * c * share_slopes
    known_slopes[0] += 0.5 * share
    return _Loss(
        value=weight * known + (1.0 - weight) * lost,
        slopes=weight * known_slopes + (1.0 - weight) * lost_slopes + 2.0 * explained * (known - lost) * explained_slopes,
        share=weight * share, share_slopes=weight * share_slopes + 2.0 * explained * share * explained_slopes,
        metrics=2.0 * (1.0 - weight) * lost_slopes[_OF_LOST], open=0.5 * (1.0 - weight) * against_own,
    )


class _Response(NamedTuple):
    """The local model's term at x with its gradient and curvature, the share of C in that with its own gradient, and what it is made of (``_response``)."""

    value: float
    gradient: F64Array
    curvature: F64Array | float
    share_gradient: F64Array
    moves: _Moves | None = None
    rounding: float = 0.0
    # The most another coupling could take away.
    open: float = 0.0

    def at_ratio(self, ratio: float) -> float:
        """The term at this x with another coupling of the moves."""
        assert self.moves is not None
        return float(_loss(self.moves, ratio, self.rounding).value)


def _response(prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int) -> _Response:
    """What the cavities' response takes from the evidence at x: E(x) = F_k(x) - L(x), zero without an anchor.

    F_k holds the cavities of the fixed point x_k, whose stationarity makes E and F_k share their gradient there, with Hessians -B and -A.
    To second order L is 1/2 c with c = (x - x_k)'C(x - x_k), C = B - A: a quadratic form in the variants' first-order moves
    D_1 = J (x - x_k). But the means' moves D end where the density stops changing, and the quadratic does not; and where no effect moves
    to first order, C is 0 and F_k counts one signal once for every variant that carries it. Either made hills of hundreds of nats, or without end,
    where the fixed point solved again has none [sim-only].

    With a_1, a_k and a_1k the sums of D_1^2, D^2 and D D_1 over the tilted variances v_k at x_k, a_x that of D^2 over v_x, and o = D'OD, O the
    precision of q's data off its diagonal, L is w K + (1 - w) G:

        w = max(1 - |D - D_1|^2 / a_1, 0)^2 in the norm of 1 / v_k, how much of D the first-order moves explain: 1 to second order at x_k;
        K = 1/2 c a_k / a_1 where c <= 0, a gain, and 1/2 c a_k / (a_1 - c + c a_k / a_x) where it is a loss: C's coupling per move at the moves made. Where c
        is 0 both have one value, slope and share of C, so V has no jump there; w > 0 only where a_k < 4 a_1, so w a_k / a_1 is below 1.41;
        G = 1/2 o a_x / (a_x + o), or 1/2 o where o < 0: the ELBO at the moved means is F_k - 1/2 o, and where o > 0 the best share of the moves loses this. E
        is F_k - G at least.

    o is a number of the genotypes, not of the cavities: within one plan it is taken as ``CurvatureCorrection.ratio`` times sum_j P_j D_j^2, and
    ``hyper_step`` measures it where the plan ends. Away from x_k the curvature is C's share w K / (1/2 c) and G's at the moves held first order."""
    anchor = prior.anchor
    if anchor is None:
        return _Response(0.0, np.zeros_like(coefficients), 0.0, np.zeros_like(coefficients))
    mapping = prior.coefficient_map
    response, by_response, first, by_first, rounding = anchor.quadratics(coefficients)
    start, place = anchor.start(), mapping @ coefficients
    moved = Moved(start, class_log_density(prior, coefficients), place[prior.density_size :], place - anchor.center) if isinstance(start, LookedUpMoves) else None
    if moved is None:
        assert isinstance(start, _Start)
        sums, gradients, metrics = _move_sums(prior, coefficients, place - anchor.center, cavity, working_bytes, start)
    else:
        sums = moved.sums
    moves, ratio = _Moves(response, first, *(float(value) for value in sums)), anchor.correction.ratio
    loss = _loss(moves, ratio, rounding)
    wanted = np.stack([loss.slopes, loss.share_slopes])
    if moved is None:
        by_sums, metric = wanted[:, 2:] @ gradients, np.tensordot(loss.metrics, metrics, axes=1)
    else:
        by_sums, metric = moved.gradients(wanted[:, 2:]), moved.place.metric(*loss.metrics)
    gradient, share_gradient = wanted[:, :2] @ np.vstack([by_response, by_first]) + by_sums @ mapping
    return _Response(
        float(loss.value), gradient, float(loss.share) * anchor.matrix + mapping.T @ metric @ mapping, share_gradient, moves, rounding, float(loss.open),
    )


@part("correction")
def curvature_correction(
    prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, curvature: CavityCurvature, working_bytes: int, tolerance: float, coupling: CavityCoupling | None = None,
) -> CurvatureCorrection:
    """C = B - A at the fixed point whose cavities' response adds ``curvature``, solved lazily for the directions asked
    (``CurvatureCorrection``): one linear-response solve per outer step on the free coefficients, and one more where an
    edge is released.

    B is the evidence's negative curvature with the fixed point solved anew at every x, found without solving it. It is formed
    to the tolerance over the dimension (a relative error e in B moves log|B + S| by at most D e for well-scaled
    B + S), never past what double precision resolves."""
    relative_tolerance = max(tolerance / coefficients.shape[0], _EPSILON)
    fixed = -_data_objective(prior, coefficients, cavity, working_bytes).hessian

    def form(directions: F64Array, relative_tolerance: float) -> tuple[F64Array, float]:
        started = time.perf_counter()
        # Two numbers per variant and node, formed when the solve first asks and gone with it: they take a hundredth of its time, and kept
        # with every correction that a fit holds they were most of its memory.
        moves = _DensityMoves(lambda: _variant_derivatives(prior, coefficients, cavity, working_bytes), prior, directions)
        response, reached = curvature(moves, directions.shape[1], relative_tolerance)
        total = directions.T @ fixed @ directions + response
        log(
            f"eb curvature: {directions.shape[1]} directions over {prior.variant_count} variants, {prior.class_count} classes x "
            f"{prior.grid_size} nodes; {time.perf_counter() - started:.1f} s to {reached:.2g} of {relative_tolerance:.2g} asked"
        )
        return 0.5 * (total + total.T), reached

    return CurvatureCorrection(
        mapping=prior.coefficient_map, form=form, fixed_curvature=0.5 * (fixed + fixed.T), relative_tolerance=relative_tolerance,
        start=functools.cache(lambda: _start_at(prior, prior.coefficient_map @ coefficients, cavity, working_bytes)),
        coupling=coupling,
    )


@dataclass(frozen=True)
class _VariantDerivatives:
    """Per variant at its cavity: the tilted mean m, variance v and second moment s2, their derivatives in the
    cavity shift (v_h) and precision (m_P, v_P), and in z: per node of the class density (m_eta, s2_eta, p x K)
    and in log u (m_logu, s2_logu), which the scale-design row carries to the scale coefficients."""

    mean: F64Array
    variance: F64Array
    second: F64Array
    variance_by_shift: F64Array
    mean_by_precision: F64Array
    variance_by_precision: F64Array
    mean_by_density: F64Array
    second_by_density: F64Array
    mean_by_log_scale: F64Array
    second_by_log_scale: F64Array


class _DensityMoves:
    """``CavityMoves`` along the directions ``along`` (C K + L) x r in z. A variance changes by the second moment's change less 2 m times the mean's."""

    def __init__(self, derivatives: Callable[[], _VariantDerivatives], prior: ScaleMixturePrior, along: F64Array) -> None:
        self._derivatives, self._prior, self._along = functools.cache(derivatives), prior, along

    def _classes(self, directions: F64Array) -> Iterator[tuple[I64Array, F64Array, F64Array]]:
        """Each class's rows and the directions' part on its own nodes, and that on the scale coefficients."""
        prior = self._prior
        nodes = directions[: prior.density_size].reshape(prior.class_count, prior.grid_size, -1)
        for rows, density in zip(prior.class_rows, nodes):
            if rows.size:
                yield rows, np.ascontiguousarray(density), np.ascontiguousarray(directions[prior.density_size :])

    @part("moves")
    def sums(self, weight: F64Array, by_mean: F64Array, by_variance: F64Array) -> tuple[F64Array, F64Array]:
        held, count = self._derivatives(), self._along.shape[1]
        square, pull = np.zeros((count, count)), np.zeros(count)
        design, span = np.ascontiguousarray(self._prior.scale_design), _block_side()
        for rows, density, scale in self._classes(self._along):
            # Each task has a sum of its own: no more of them than are together as large as the derivatives.
            tasks = min(max(rows.size * density.shape[0] // max(count * count, 1), 1), -(-rows.size // span))
            squares, pulls = np.empty((tasks, count, count)), np.empty((tasks, count))
            with workers_for(rows.size * count * (density.shape[0] + count)):
                _launch_blas(
                    _moved_sums, rows, held.mean_by_density, held.second_by_density, held.mean_by_log_scale, held.second_by_log_scale, held.mean, design, density, scale,
                    weight, by_mean, by_variance, span, squares, pulls,
                )
            square += squares.sum(axis=0)
            pull += pulls.sum(axis=0)
        return square, pull

    @part("moves")
    def columns(self, combinations: F64Array, weight: F64Array, out: F64Array) -> None:
        if not combinations.shape[1]:  # BLAS takes no operand without columns
            return
        held, design, span = self._derivatives(), np.ascontiguousarray(self._prior.scale_design), _block_side()
        for rows, density, scale in self._classes(self._along @ combinations):
            with workers_for(rows.size * density.size):
                _launch_blas(_moved_columns, rows, held.mean_by_density, held.mean_by_log_scale, design, density, scale, weight, span, out)


@compiled(nogil=True)
def _moved(rows, by_density, by_log_scale, design, density, scale, nodes, records, along, out):
    """out = the change of a moment of the variants ``rows`` along each direction; ``nodes``, ``records`` and ``along`` are room for it."""
    for i in range(rows.shape[0]):
        for k in range(density.shape[0]):
            nodes[i, k] = by_density[rows[i], k]
    np.dot(nodes, density, out)
    if scale.shape[0]:
        for i in range(rows.shape[0]):
            for k in range(scale.shape[0]):
                records[i, k] = design[rows[i], k]
        np.dot(records, scale, along)
        for i in range(rows.shape[0]):
            for s in range(scale.shape[1]):
                out[i, s] += by_log_scale[rows[i]] * along[i, s]


@compiled(parallel=True, nogil=True)
def _moved_sums(
    rows, mean_by_density, second_by_density, mean_by_log_scale, second_by_log_scale, mean, design, density, scale, weight, by_mean, by_variance, span, squares, pulls,
):
    """For each task's variants Y' diag(weight) Y, and Y' by_mean + W' by_variance."""
    (nodes, count), width, tasks = density.shape, scale.shape[0], squares.shape[0]
    for task in numba.prange(tasks):
        squares[task] = 0.0
        pulls[task] = 0.0
        room, records, along = np.empty((span, nodes)), np.empty((span, width)), np.empty((span, count))
        means, seconds, square = np.empty((span, count)), np.empty((span, count)), np.empty((count, count))
        for start in range(rows.shape[0] * task // tasks, rows.shape[0] * (task + 1) // tasks, span):
            own = rows[start : min(start + span, rows.shape[0] * (task + 1) // tasks)]
            size = own.shape[0]
            _moved(own, mean_by_density, mean_by_log_scale, design, density, scale, room[:size], records[:size], along[:size], means[:size])
            _moved(own, second_by_density, second_by_log_scale, design, density, scale, room[:size], records[:size], along[:size], seconds[:size])
            for i in range(size):
                row = own[i]
                for s in range(count):
                    pulls[task, s] += by_mean[row] * means[i, s] + by_variance[row] * (seconds[i, s] - 2.0 * mean[row] * means[i, s])
                    seconds[i, s] = weight[row] * means[i, s]
            np.dot(means[:size].T, seconds[:size], square)
            squares[task] += square


@compiled(parallel=True, nogil=True)
def _moved_columns(rows, mean_by_density, mean_by_log_scale, design, density, scale, weight, span, out):
    """The leading columns of ``out`` = diag(weight) Y at the variants ``rows``."""
    (nodes, count), width = density.shape, scale.shape[0]
    for task in numba.prange(-(-rows.shape[0] // span)):
        own = rows[np.int64(task) * span : min((np.int64(task) + 1) * span, rows.shape[0])]
        size = own.shape[0]
        means = np.empty((size, count))
        _moved(own, mean_by_density, mean_by_log_scale, design, density, scale, np.empty((size, nodes)), np.empty((size, width)), np.empty((size, count)), means)
        for i in range(size):
            for s in range(count):
                out[own[i], s] = weight[own[i]] * means[i, s]


def _contiguous_rows(rows: I64Array) -> slice | I64Array:
    """A slice where the class's ordered rows are consecutive, their gather otherwise. Class rows are sorted by
    construction; slicing keeps a one-class p x K derivative as a view and lets a device download write straight
    into its host output. An interleaved class still gathers in its original row order."""
    if not rows.size:
        return slice(0, 0)
    if int(rows[-1]) - int(rows[0]) + 1 == rows.size:
        return slice(int(rows[0]), int(rows[-1]) + 1)
    return rows


@compiled(parallel=True, error_model="numpy")
def _derivative_rows(log_density, grid, log_scale_rows, precision, shift, with_scale, fields, by_mean, by_second):
    """The host twin of ``engine_kernels``' derivative_rows: per row, the node weights, then two passes over its nodes
    (the weighted means, the centred moments and the per-node outputs), no row's terms held past them. Returns whether
    some 1 + v P <= 0.

    The weights are ``_objective_rows``' linear terms, pi_k sqrt(r_k) exp(h^2 c_k / 2 - m) from one exponential per row
    for the node variances, held for the two passes, which then take each node's terms from its variance by arithmetic
    alone (``_variance_terms``): the log form recomputed exp and log1p in each of three passes. Where the row's scales
    leave the normal range or its sum falls below tiny / eps, the weights are the log form's (a running log-sum-exp)."""
    rows, nodes = log_scale_rows.shape[0], grid.shape[0]
    tiny = np.finfo(np.float64).tiny
    lost_below = tiny / np.finfo(np.float64).eps
    exp_grid = np.exp(grid)
    density = np.exp(log_density)
    bad = np.zeros(rows, dtype=np.bool_)
    for row in numba.prange(rows):
        scale_value, cavity_precision, h = log_scale_rows[row], precision[row], shift[row]
        shift_square = h * h
        weights = np.empty(nodes)
        base = np.exp(scale_value)
        low, top = base * exp_grid[0], base * exp_grid[nodes - 1]
        fast = base > 0.0 and low > 0.0 and np.isfinite(top) and np.isfinite(top * cavity_precision)
        fast = fast and 1.0 + low * cavity_precision > 0.0 and 1.0 + top * cavity_precision > 0.0
        if fast:
            m = 0.5 * shift_square * (top / (1.0 + top * cavity_precision))
            total = 0.0
            for node in range(nodes):
                retained, _qr, _c, signal = _variance_terms(base * exp_grid[node], cavity_precision, shift_square, tiny)
                weights[node] = density[node] * np.exp(0.5 * signal - m) * np.sqrt(retained)
                total += weights[node]
            fast = total >= lost_below and np.isfinite(total)
        if not fast:
            peak, total = -np.inf, 0.0
            for node in range(nodes):
                _r, _qr, _c, signal, log_root, improper = _node_terms(scale_value, grid[node], cavity_precision, shift_square, tiny)
                if improper:
                    bad[row] = True
                exponent = log_density[node] + 0.5 * signal + log_root
                weights[node] = exponent
                if np.isinf(exponent) or np.isnan(exponent):
                    continue
                if exponent > peak:
                    total = total * np.exp(peak - exponent) + 1.0
                    peak = exponent
                else:
                    total += np.exp(exponent - peak)
            for node in range(nodes):
                exponent = weights[node]
                weights[node] = 0.0 if (np.isinf(exponent) or np.isnan(exponent)) else np.exp(exponent - peak)
        inverse_total = 1.0 / total
        for node in range(nodes):
            weights[node] *= inverse_total
        m = s2 = mean_f = mu_c = c_terms = mu_r = raw_r = 0.0
        for node in range(nodes):
            w = weights[node]
            if w == 0.0:
                continue
            variance = base * exp_grid[node] if fast else np.exp(scale_value + grid[node])
            retained, ratio_retained, conditional, signal = _variance_terms(variance, cavity_precision, shift_square, tiny)
            mu = h * conditional
            raw = conditional + mu * mu
            m += w * mu
            s2 += w * raw
            mu_c += w * mu * conditional
            c_terms += w * (conditional * conditional + 2.0 * mu * mu * conditional)
            if with_scale:
                mean_f += w * 0.5 * (retained * signal - ratio_retained)
                mu_r += w * mu * retained
                raw_r += w * (conditional + 2.0 * mu * mu) * retained
        mean_ell = -0.5 * s2
        third = c_dev = ell_mu = ell_raw = f_mu = f_raw = 0.0
        for node in range(nodes):
            w = weights[node]
            variance = base * exp_grid[node] if fast else np.exp(scale_value + grid[node])
            retained, ratio_retained, conditional, signal = _variance_terms(variance, cavity_precision, shift_square, tiny)
            mu = h * conditional
            raw = conditional + mu * mu
            deviation = mu - m
            raw_deviation = raw - s2
            ell_deviation = -0.5 * raw - mean_ell
            by_mean[row, node] = w * deviation
            by_second[row, node] = w * raw_deviation
            if w == 0.0:
                continue
            third += w * deviation * deviation * deviation
            c_dev += w * conditional * deviation
            ell_mu += w * ell_deviation * deviation
            ell_raw += w * ell_deviation * raw_deviation
            if with_scale:
                f_deviation = 0.5 * (retained * signal - ratio_retained) - mean_f
                f_mu += w * f_deviation * deviation
                f_raw += w * f_deviation * raw_deviation
        mean_by_precision = ell_mu - mu_c
        fields[row, 0] = m
        fields[row, 1] = s2
        fields[row, 2] = s2 - m * m
        fields[row, 3] = third + 3.0 * c_dev
        fields[row, 4] = mean_by_precision
        fields[row, 5] = ell_raw - c_terms - 2.0 * m * mean_by_precision
        fields[row, 6] = f_mu + mu_r if with_scale else 0.0
        fields[row, 7] = f_raw + raw_r if with_scale else 0.0
    improper = False
    for row in range(rows):
        if bad[row]:
            improper = True
    return improper


_DERIVATIVE_FIELDS = ("mean", "second", "variance", "variance_by_shift", "mean_by_precision", "variance_by_precision", "mean_by_log_scale", "second_by_log_scale")


_KEPT_FIELDS = [_DERIVATIVE_FIELDS.index(name) for name in ("mean", "variance", "mean_by_log_scale")]


def _derivative_chunk(working_bytes: int, grid_size: int, largest_class: int) -> tuple[int, int]:
    """(rows, device bytes sized from) for a derivative pass. One device-wide wave of threads is the minimum
    useful chunk, bounded by the largest class and the caller's working budget. Beside the row bytes, allow one
    allocation quantum for each of the three outputs, the three gathered inputs and the improper flag (the flag
    fits in one quantum; each other allocation rounds up by less than one). The mandatory request evicts idle
    caches before admitting that floor, or refuses with the ledger's live holdings instead of running one kernel
    per variant. A truly full device cannot promise throughput by silently shrinking the computation.

    The row cache is only saved recomputation, but is not a broker cache lease: the caller drops it before sizing.
    Inputs shared with the objective have already been uploaded, so their live bytes are counted here too."""
    xp = _DEVICE.get()
    row_bytes = engine_kernels.derivative_row_bytes(grid_size)
    attributes = xp.cuda.Device().attributes
    wave = int(attributes["MultiProcessorCount"]) * int(attributes["MaxThreadsPerMultiProcessor"])
    overhead = 7 * _CUPY_ALLOCATION_ALIGNMENT
    floor = max(1, min(largest_class, wave, (int(working_bytes) - overhead) // row_bytes))
    broker = current_broker()
    pool = device_pool(int(xp.cuda.Device().id))
    budget = max(overhead + floor * row_bytes, grantable(xp, working_bytes))
    chunk = max(floor, min(largest_class, (budget - overhead) // row_bytes))
    if broker is not None and pool in broker.capacities:
        broker.make_room(pool, overhead + chunk * row_bytes, "EB derivative chunk")
    return chunk, budget


def _derivative_pieces(
    prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int
) -> Iterator[tuple[int, I64Array, F64Array, F64Array, F64Array]]:
    """(class, rows, ``_DERIVATIVE_FIELDS``, m_eta, s2_eta) of ``_variant_derivatives`` for one piece of the records after the other, on the fit's device.

    Device chunks are sized from the ledger's reclaimable bytes with a mandatory device-wide floor (``_derivative_chunk``); a piece must be
    let go before the next is asked for. Shared inputs are uploaded once for the pass."""
    scales, log_density, with_scale = log_scale(prior, coefficients), class_log_density(prior, coefficients), bool(prior.scale_size)
    xp = _DEVICE.get()
    if xp is np:
        for class_position, class_rows in enumerate(prior.class_rows):
            for rows in _row_chunks(class_rows, prior.grid_size, working_bytes):
                fields, (by_mean, by_second) = np.empty((rows.shape[0], len(_DERIVATIVE_FIELDS))), np.empty((2, rows.shape[0], prior.grid_size))
                if row_kernel(_derivative_rows, rows.shape[0] * prior.grid_size, log_density[class_position], prior.log_variance_grid, scales[rows],
                              cavity.precision[rows], cavity.shift[rows], with_scale, fields, by_mean, by_second):
                    raise FloatingPointError("a cavity is improper on the lattice: 1 + v P <= 0")
                yield class_position, rows, fields, by_mean, by_second
        return
    # Kernel rows are an optional objective cache, not part of the derivative pass. Unlike leased caches they
    # cannot be evicted by the allocator, so release them before the mandatory chunk asks for its workspace.
    cache = _STEP_CACHE.get()
    if cache is not None:
        cache.pop("rows", None)
    device_rows, device_scales, precision, shift, _design = _device_inputs(prior, scales, cavity)
    density, grid = xp.asarray(log_density), xp.asarray(prior.log_variance_grid)
    node_variance = xp.exp(grid)
    chunk, budget = _derivative_chunk(working_bytes, prior.grid_size, max(rows.size for rows in prior.class_rows))
    chunks = sum((rows.size + chunk - 1) // chunk for rows in prior.class_rows)
    log(f"eb curvature chunks: {chunks} chunks, {chunk} rows per chunk, sized from {budget} device bytes")
    for class_position, class_rows in enumerate(prior.class_rows):
        for first in range(0, class_rows.shape[0], chunk):
            rows = class_rows[first : first + chunk]
            place = _contiguous_rows(rows)
            source = place if isinstance(place, slice) else device_rows[class_position][first : first + chunk]
            fields, by_mean, by_second, improper = engine_kernels.variant_derivatives(
                xp, density[class_position], device_scales[source], grid, precision[source], shift[source], with_scale, node_variance=node_variance,
            )
            yield class_position, rows, fields, by_mean, by_second
            engine_kernels._raise_if_improper(to_host(improper))
            del fields, by_mean, by_second, improper


def _variant_derivatives(prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int) -> _VariantDerivatives:
    """Given node k the tilted law is N(mu_k, c_k) with mu_k = h c_k; with weights w and ell_k = -(c_k + mu_k^2)/2
    (d log Z_k / dP), f_k = d log Z_k / d eta and dc_k / d eta = c_k r_k (r_k = 1/(1 + v_k P)):
        v_h = E[(mu - m)^3] + 3 E[c (mu - m)],   m_P = Cov(ell, mu) - E[mu c],   s2_P = Cov(ell, c + mu^2) - E[c^2 + 2 mu^2 c],
        m_eta = w (mu - m),   s2_eta = w (c + mu^2 - s2),
        m_logu = Cov(f, mu) + E[mu r],   s2_logu = Cov(f, c + mu^2) + E[(c + 2 mu^2) r]
    (the eta derivatives are the same in normalized and unnormalized coordinates, since sum_k w_k (mu_k - m) = 0).

    One fused pass per row (``_derivative_rows`` on the host, ``engine_kernels.derivative_rows`` on the device):
    three passes over its nodes, the covariances centred, and no rows x K temporaries but the two outputs
    (``_derivative_pieces``)."""
    fields = np.empty((prior.variant_count, len(_DERIVATIVE_FIELDS)))
    mean_by_density, second_by_density = np.empty((prior.variant_count, prior.grid_size)), np.empty((prior.variant_count, prior.grid_size))
    for _class, rows, *piece in _derivative_pieces(prior, coefficients, cavity, working_bytes):
        place = _contiguous_rows(rows)
        for output, values in zip((fields, mean_by_density, second_by_density), piece, strict=True):
            if isinstance(place, slice) and not isinstance(values, np.ndarray):
                # These slices are C-contiguous, so the copies are queued on the kernel's stream; the improper flag's blocking read
                # completes them before the buffers die.
                values.get(out=output[place], blocking=False)
            else:
                output[place] = to_host(values)
        del piece, values
    return _VariantDerivatives(
        mean_by_density=mean_by_density, second_by_density=second_by_density,
        **{name: np.ascontiguousarray(fields[:, position]) for position, name in enumerate(_DERIVATIVE_FIELDS)},
    )


def _trace_gradient(
    prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, weight: F64Array, response: _Response, working_bytes: int
) -> F64Array:
    """d tr(W (-H)) / dx of the penalized objective: the data's (``_curvature_trace_gradient``), and the response's through its share."""
    by_data = _curvature_trace_gradient(prior, coefficients, cavity, weight, working_bytes)
    return by_data if prior.anchor is None else by_data + float(np.sum(weight * prior.anchor.matrix)) * response.share_gradient


# ------------------------------------------------------- the Laplace evidence for the weights


@compiled(error_model="numpy", fastmath={"reassoc", "contract"})
def _apply_to_rows(matrix, weights, out):
    """out[k, i] = matrix[k] . weights[i] over ``_ROWS_TOGETHER`` rows."""
    a, b, c, d, e, f, g, h = weights
    for k in range(matrix.shape[0]):
        row = matrix[k]
        q = r = s = t = u = v = w = x = 0.0
        for j in range(row.shape[0]):
            q += row[j] * a[j]
            r += row[j] * b[j]
            s += row[j] * c[j]
            t += row[j] * d[j]
            u += row[j] * e[j]
            v += row[j] * f[j]
            w += row[j] * g[j]
            x += row[j] * h[j]
        out[k] = q, r, s, t, u, v, w, x


@compiled(parallel=True, error_model="numpy")
def _trace_sums(position, log_density, density, grid, rows, log_scales, precision, shift, design, density_density, density_scale, scale_scale):
    """The sums over class ``position``'s records in ``_curvature_trace_gradient``, for the density and for the scales, from Sigma_z's blocks."""
    count, nodes, columns = rows.shape[0], grid.shape[0], design.shape[1]
    parts = min(_RECORD_PARTS, count // _ROWS_TOGETHER + 1)
    exp_grid, diagonal = np.exp(grid), np.diag(density_density).copy()
    by_density, by_scale = np.zeros((parts, nodes)), np.zeros((parts, columns))
    for part in numba.prange(parts):
        powers, along, inner = np.empty(nodes), np.empty(nodes), np.empty(nodes)
        weights, applied = np.zeros((_ROWS_TOGETHER, nodes)), np.empty((nodes, _ROWS_TOGETHER))
        firsts, seconds, thirds = np.empty((_ROWS_TOGETHER, nodes)), np.empty((_ROWS_TOGETHER, nodes)), np.empty((_ROWS_TOGETHER, nodes))
        start, stop = count * part // parts, count * (part + 1) // parts
        for first in range(start, stop, _ROWS_TOGETHER):
            here = min(_ROWS_TOGETHER, stop - first)
            for i in range(here):
                row = rows[first + i]
                _responses(position, log_density, density, grid, exp_grid, log_scales[row], precision[row], shift[row] * shift[row], weights[i], powers, firsts[i], seconds[i], thirds[i])
            _apply_to_rows(density_density, weights, applied)
            for i in range(here):
                own, weight, one, two = design[rows[first + i]], weights[i], firsts[i], seconds[i]
                size = 0.0
                for column in range(columns):
                    size += own[column] * _dot(scale_scale[column], own)
                for k in range(nodes):
                    along[k] = _dot(density_scale[k], own)
                mean_one, mean_two, mean_along = _dot(weight, one), _dot(weight, two), _dot(weight, along)
                for k in range(nodes):
                    inner[k] = (
                        diagonal[k] + 2.0 * along[k] * one[k] + size * one[k] * one[k] + size * two[k]
                        - 2.0 * (applied[k, i] + along[k] * mean_one + one[k] * mean_along + size * one[k] * mean_one)
                    )
                mean_inner = _dot(weight, inner)
                scale = size * _dot(weight, thirds[i])
                for k in range(nodes):
                    moved = weight[k] * (inner[k] - mean_inner)
                    by_density[part, k] -= moved
                    scale += one[k] * moved + 2.0 * (along[k] + one[k] * size) * weight[k] * (two[k] - mean_two)
                for column in range(columns):
                    by_scale[part, column] -= scale * own[column]
    for part in range(1, parts):
        by_density[0] += by_density[part]
        by_scale[0] += by_scale[part]
    return by_density[0], by_scale[0]


def _curvature_trace_gradient(
    prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, weight: F64Array, working_bytes: int
) -> F64Array:
    """d tr(W (-H(x))) / dx for a fixed symmetric W: the third derivatives of sum_j log Z_j contracted with W.

    With W = (-H)^-1 it is d log|-H| / dx. Computed in z with Sigma_z = M W M' and carried back by M'. Variant j
    depends on z through a = (eta_c, e_j), e_j = log u_j, with
    log Z_j = LSE(eta_c + L_j(e)) - LSE(eta_c). With w = softmax(eta_c + L),
    Q = diag(w) - w w', M_j = J_j Sigma_z J_j' and N = [I, L'] M_j [I, L']', the
    gradient of tr(M_j Hess) is
        in eta:  Q [diag N - 2 N w + M_ee L'']
        in e:    L'.Q[...] + 2 (M_pe + L' M_ee).Q L'' + M_ee w.L'''.
    The -LSE(eta_c) term adds p_c Q_pi (diag M_pp - 2 M_pp pi) in eta (its Hessian enters -H with a plus sign).
    """
    mapping = prior.coefficient_map
    covariance_z = mapping @ weight @ mapping.T
    grid_size = prior.grid_size
    scale_span = slice(prior.density_size, prior.density_size + prior.scale_size)
    scale_covariance = covariance_z[scale_span, scale_span]
    gradient_z = np.zeros(covariance_z.shape[0])
    density_gradient = np.zeros((prior.class_count, grid_size))
    xp = _DEVICE.get()
    log_density = class_log_density(prior, coefficients)
    table = _looked_up(prior, coefficients, cavity)
    if table is not None:
        return -mapping.T @ table.trace_gradient(log_density, _density_and_scale(prior, coefficients)[1], covariance_z)
    density = np.exp(log_density)
    if prior.scale_size and xp is np:
        scales = log_scale(prior, coefficients)
        for class_position, rows in enumerate(prior.class_rows):
            span = slice(class_position * grid_size, (class_position + 1) * grid_size)
            blocks = (np.ascontiguousarray(block) for block in (covariance_z[span, span], covariance_z[span, scale_span], scale_covariance))
            density_gradient[class_position], by_scale = row_kernel(
                _trace_sums, rows.shape[0] * grid_size, class_position, log_density, density, prior.log_variance_grid, rows, scales,
                cavity.precision, cavity.shift, prior.scale_design, *blocks,
            )
            gradient_z[scale_span] += by_scale
    elif not prior.scale_size:
        # Without a scale design every scale term is zero: the eta gradient is Q [diag N - 2 N w] alone, with N = Sigma_eta.
        records, few_cavity, record_weights = _condensed(prior, coefficients, cavity)
        for class_position, rows, terms in _class_terms(records, coefficients, few_cavity, working_bytes):
            span = slice(class_position * grid_size, (class_position + 1) * grid_size)
            weights = terms.responsibility
            inner = np.diag(covariance_z[span, span])[None, :] - 2.0 * (weights @ covariance_z[span, span])
            inner -= np.sum(weights * inner, axis=1)[:, None]
            density_gradient[class_position] -= record_weights[rows] @ (weights * inner)
    else:
        for class_position, rows, terms in _class_terms(prior, coefficients, cavity, working_bytes):
            span = slice(class_position * grid_size, (class_position + 1) * grid_size)
            density_density = xp.asarray(covariance_z[span, span])
            weights = terms.responsibility
            density_scale = xp.asarray(covariance_z[span, scale_span])
            first, second, third = terms.first, terms.second, terms.third
            design = xp.asarray(prior.scale_design[rows])
            scale_scale = np.sum((design @ xp.asarray(scale_covariance)) * design, axis=1)
            density_row = design @ density_scale.T
            first_dot_weights = np.sum(first * weights, axis=1)
            density_row_dot_weights = np.sum(density_row * weights, axis=1)
            diagonal = np.diag(density_density)[None, :] + 2.0 * density_row * first + scale_scale[:, None] * np.square(first)
            applied = (
                weights @ density_density
                + density_row * first_dot_weights[:, None]
                + first * density_row_dot_weights[:, None]
                + scale_scale[:, None] * first * first_dot_weights[:, None]
            )
            inner = diagonal - 2.0 * applied + scale_scale[:, None] * second
            weighted_inner = weights * (inner - np.sum(weights * inner, axis=1)[:, None])
            weighted_second = weights * (second - np.sum(weights * second, axis=1)[:, None])
            scale_gradient = (
                np.sum(first * weighted_inner, axis=1)
                + 2.0 * np.sum((density_row + first * scale_scale[:, None]) * weighted_second, axis=1)
                + scale_scale * np.sum(weights * third, axis=1)
            )
            density_gradient[class_position] -= to_host(weighted_inner.sum(axis=0))
            gradient_z[scale_span] -= to_host(design.T @ scale_gradient)
    for class_position, class_rows in enumerate(prior.class_rows):
        span = slice(class_position * grid_size, (class_position + 1) * grid_size)
        density_density = covariance_z[span, span]
        class_density = density[class_position]
        prior_inner = np.diag(density_density) - 2.0 * density_density @ class_density
        gradient_z[span] = density_gradient[class_position] + class_rows.shape[0] * class_density * (prior_inner - float(class_density @ prior_inner))
    return mapping.T @ gradient_z
