"""The curvature of the evidence in the prior's coefficients with the fixed point solved again."""

from __future__ import annotations

import functools
import time
from dataclasses import replace
from typing import Any, Callable, Iterator, Protocol

import numba
import numpy as np

from sv_pgs import engine_kernels
from sv_pgs._typing import F64Array, I64Array
from sv_pgs.compiled import compiled
from sv_pgs.fit_journal import named, tell
from sv_pgs.host_kernels import _block_side, _launch_blas, row_kernel, workers_for
from sv_pgs.shared_arrays import shared
from sv_pgs.memory_broker import _CUPY_ALLOCATION_ALIGNMENT, HOST_PIECE_BYTES, current_broker, device_pool, grantable, to_host
from sv_pgs.phase_timer import part
from sv_pgs.progress import log
from sv_pgs.scale_mixture import _EPSILON, ScaleMixturePrior, _Anchor, _density_and_scale, class_log_density, log_scale
from sv_pgs.tilted_laws import (
    _DEVICE, _RECORD_PARTS, _ROWS_TOGETHER, _STEP_CACHE, Cavity, _class_terms, _condensed, _data_objective,
    _device_inputs, _dot, _looked_up, _node_terms, _responses, _row_chunks, _variance_terms,
)


class CavityMoves(Protocol):
    """What the variants' means and variances change by at fixed cavities along r directions E of the coefficients: Y = m_x E and W = v_x E. Held for all variants they would be the
    largest arrays of a fit, so what is wanted of them is formed in one pass over the variants."""

    def sums(self, weight: F64Array, by_mean: F64Array, by_variance: F64Array) -> tuple[F64Array, F64Array]:
        """Y' diag(weight) Y (r x r), and Y' by_mean + W' by_variance (r)."""

    def columns(self, combinations: F64Array, weight: F64Array, beside: int) -> F64Array:
        """diag(weight) Y T for the ``combinations`` T (r x s), and ``beside`` columns more for the caller to fill."""


CavityCurvature = Callable[[CavityMoves, int, float], tuple[F64Array, float]]
"""(those changes, r, e) -> E'(B - A)E (r x r) and the relative error of its solve, e or less where float64 has that: what the cavities' response to the prior adds to the fixed-cavity
curvature (``band_solve.mean_field_curvature``)."""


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
    ) -> None:
        self.coefficient_map = coefficient_map
        self.matrix = matrix
        self._mapping = mapping
        self._form = form
        self._fixed = fixed_curvature
        # The relative error B's response is asked for; none for a given C.
        self._relative_tolerance = relative_tolerance
        # The directions Q it was formed on (x coordinates, orthonormal), Q'M'B_z M Q and the relative error that reached.
        self._solved: tuple[F64Array, F64Array, float] | None = None
        named(self)

    @property
    def resolution(self) -> float:
        """The relative error of B's response: none for a correction given whole."""
        return 0.0 if self._solved is None else self._solved[2]

    def tightened(self, relative_tolerance: float) -> CurvatureCorrection:
        """C with B's response to ``relative_tolerance``, on the directions this one has. This correction itself where it is that
        accurate already, or where there is no finer answer: its solve missed what it was asked for, at float64's floor, or a finer
        one has no answer."""
        relative_tolerance = max(relative_tolerance, _EPSILON)
        if self._solved is None or self.resolution <= relative_tolerance or self.resolution > self._relative_tolerance:
            return self
        tightened = CurvatureCorrection(mapping=self._mapping, form=self._form, fixed_curvature=self._fixed, relative_tolerance=relative_tolerance)
        try:
            tightened._solve(self._solved[0])
        except NoResponse:
            return self
        return tightened

    def _solve(self, directions: F64Array) -> None:
        assert self._mapping is not None and self._form is not None
        tell(self, "_hold", directions, *self._form(self._mapping @ directions, self._relative_tolerance))

    def _hold(self, directions: F64Array, solved: F64Array, reached: float) -> None:
        self._solved = directions, solved, reached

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


def _anchored(prior: ScaleMixturePrior, correction: CurvatureCorrection, center: F64Array) -> ScaleMixturePrior:
    """``prior`` with the local model about z_k = ``center`` in its own coordinates (``_Anchor``): C on the prior's
    directions and on x_k's, from the correction's own lazy solve, formed when first used."""
    return replace(prior, anchor=_Anchor(correction, center, prior.coefficient_map))


def _anchor_value(prior: ScaleMixturePrior, coefficients: F64Array) -> tuple[float, F64Array]:
    """1/2 (x - x_k)'C(x - x_k) and its gradient in the prior's coordinates (zero without an anchor)."""
    anchor = prior.anchor
    if anchor is None:
        return 0.0, np.zeros_like(coefficients)
    moved = anchor.matrix @ coefficients
    return 0.5 * float(coefficients @ moved) - float(anchor.linear @ coefficients) + 0.5 * anchor.constant, moved - anchor.linear


@part("correction")
def curvature_correction(
    prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, curvature: CavityCurvature, working_bytes: int, tolerance: float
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
        # Two numbers per variant and node, formed piece by piece each time they are asked for: all together they were most of a fit's memory.
        moves = _DensityMoves(functools.partial(_derivative_pieces, prior, coefficients, cavity, working_bytes), prior, directions)
        response, reached = curvature(moves, directions.shape[1], relative_tolerance)
        total = directions.T @ fixed @ directions + response
        log(
            f"eb curvature: {directions.shape[1]} directions over {prior.variant_count} variants, {prior.class_count} classes x "
            f"{prior.grid_size} nodes; {time.perf_counter() - started:.1f} s to {reached:.2g} of {relative_tolerance:.2g} asked"
        )
        return 0.5 * (total + total.T), reached

    return CurvatureCorrection(mapping=prior.coefficient_map, form=form, fixed_curvature=0.5 * (fixed + fixed.T), relative_tolerance=relative_tolerance)


_DERIVATIVE_FIELDS = ("mean", "second", "variance", "variance_by_shift", "mean_by_precision", "variance_by_precision", "mean_by_log_scale", "second_by_log_scale")
_MEAN, _MEAN_BY_LOG_SCALE, _SECOND_BY_LOG_SCALE = (_DERIVATIVE_FIELDS.index(name) for name in ("mean", "mean_by_log_scale", "second_by_log_scale"))


class _DensityMoves:
    """``CavityMoves`` along the directions ``along`` (C K + L) x r in z. A variance changes by the second moment's change less 2 m times the mean's.
    ``pieces``: ``_derivative_pieces`` for pieces of whole parts, the number of records it is given."""

    stays_here = True  # with what the pieces are made of (``own_process``)

    def __init__(self, pieces: Callable[[int], Iterator[tuple[int, I64Array, Any, Any, Any]]], prior: ScaleMixturePrior, along: F64Array) -> None:
        self._pieces, self._prior, self._along = pieces, prior, along

    def _parts(self, directions: F64Array) -> Iterator[tuple[I64Array, F64Array, F64Array, F64Array, F64Array, F64Array]]:
        """The rows of one part after the other, their ``_DERIVATIVE_FIELDS``, m_eta and s2_eta, and the directions' part on their class's nodes and that on
        the scale coefficients. Where a class is cut never hangs on the memory that is free, so neither do the last digits of a sum over the parts."""
        prior, span = self._prior, _block_side()
        nodes = directions[: prior.density_size].reshape(prior.class_count, prior.grid_size, -1)
        size = max(HOST_PIECE_BYTES // (2 * prior.grid_size * directions.itemsize) // span, 1) * span
        scale = np.ascontiguousarray(directions[prior.density_size :])
        for position, rows, *piece in self._pieces(size):
            density = np.ascontiguousarray(nodes[position])
            for start in range(0, rows.size, size):
                fields, by_mean, by_second = (np.ascontiguousarray(to_host(values[start : start + size])) for values in piece)
                yield rows[start : start + size], fields, by_mean, by_second, density, scale
            del piece  # before the next is asked for

    @part("moves")
    def sums(self, weight: F64Array, by_mean: F64Array, by_variance: F64Array) -> tuple[F64Array, F64Array]:
        count = self._along.shape[1]
        square, pull = np.zeros((count, count)), np.zeros(count)
        design, span = np.ascontiguousarray(self._prior.scale_design), _block_side()
        for rows, fields, means, seconds, density, scale in self._parts(self._along):
            # Each task has a sum of its own: no more of them than are together as large as Y.
            tasks = -(-rows.size // max(span, count))
            squares, pulls = np.empty((tasks, count, count)), np.empty((tasks, count))
            with workers_for(rows.size * count * (density.shape[0] + count)):
                _launch_blas(_moved_sums, rows, fields, means, seconds, design, density, scale, weight, by_mean, by_variance, span, squares, pulls)
            square += squares.sum(axis=0)
            pull += pulls.sum(axis=0)
        return square, pull

    @part("moves")
    def columns(self, combinations: F64Array, weight: F64Array, beside: int) -> F64Array:
        # A fit's largest array, and another process may solve with it.
        out = shared((self._prior.scale_design.shape[0], combinations.shape[1] + beside))
        if not combinations.shape[1]:  # BLAS takes no operand without columns
            return out
        design, span = np.ascontiguousarray(self._prior.scale_design), _block_side()
        for rows, fields, means, _seconds, density, scale in self._parts(self._along @ combinations):
            with workers_for(rows.size * density.size):
                _launch_blas(_moved_columns, rows, fields, means, design, density, scale, weight, span, out)
        return out


@compiled(nogil=True)
def _moved(rows, by_density, by_log_scale, design, density, scale, records, along, out):
    """out = the change of a moment of the variants ``rows`` along each direction; ``records`` and ``along`` are room for it."""
    np.dot(by_density, density, out)
    if scale.shape[0]:
        for i in range(rows.shape[0]):
            for k in range(scale.shape[0]):
                records[i, k] = design[rows[i], k]
        np.dot(records, scale, along)
        for i in range(rows.shape[0]):
            for s in range(scale.shape[1]):
                out[i, s] += by_log_scale[i] * along[i, s]


@compiled(parallel=True, nogil=True)
def _moved_sums(rows, fields, mean_by_density, second_by_density, design, density, scale, weight, by_mean, by_variance, span, squares, pulls):
    """For each task's variants Y' diag(weight) Y, and Y' by_mean + W' by_variance."""
    count, width, tasks = density.shape[1], scale.shape[0], squares.shape[0]
    for task in numba.prange(tasks):
        squares[task] = 0.0
        pulls[task] = 0.0
        records, along = np.empty((span, width)), np.empty((span, count))
        means, seconds, square = np.empty((span, count)), np.empty((span, count)), np.empty((count, count))
        for start in range(rows.shape[0] * task // tasks, rows.shape[0] * (task + 1) // tasks, span):
            stop = min(start + span, rows.shape[0] * (task + 1) // tasks)
            own, size = rows[start:stop], stop - start
            _moved(own, mean_by_density[start:stop], fields[start:stop, _MEAN_BY_LOG_SCALE], design, density, scale, records[:size], along[:size], means[:size])
            _moved(own, second_by_density[start:stop], fields[start:stop, _SECOND_BY_LOG_SCALE], design, density, scale, records[:size], along[:size], seconds[:size])
            for i in range(size):
                row = own[i]
                for s in range(count):
                    pulls[task, s] += by_mean[row] * means[i, s] + by_variance[row] * (seconds[i, s] - 2.0 * fields[start + i, _MEAN] * means[i, s])
                    seconds[i, s] = weight[row] * means[i, s]
            np.dot(means[:size].T, seconds[:size], square)
            squares[task] += square


@compiled(parallel=True, nogil=True)
def _moved_columns(rows, fields, mean_by_density, design, density, scale, weight, span, out):
    """The leading columns of ``out`` = diag(weight) Y at the variants ``rows``."""
    count, width = density.shape[1], scale.shape[0]
    for task in numba.prange(-(-rows.shape[0] // span)):
        start = np.int64(task) * span
        stop = min(start + span, rows.shape[0])
        own, size = rows[start:stop], stop - start
        means = np.empty((size, count))
        _moved(own, mean_by_density[start:stop], fields[start:stop, _MEAN_BY_LOG_SCALE], design, density, scale, np.empty((size, width)), np.empty((size, count)), means)
        for i in range(size):
            for s in range(count):
                out[own[i], s] = weight[own[i]] * means[i, s]


def _contiguous_rows(rows: I64Array) -> slice | I64Array:
    """A slice where the class's ordered rows are consecutive, and the rows themselves, sorted by construction, otherwise."""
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
    prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int, together: int = 1
) -> Iterator[tuple[int, I64Array, Any, Any, Any]]:
    """(class, rows, ``_DERIVATIVE_FIELDS``, m_eta, s2_eta) for one piece of the records after the other, on the fit's device: per variant at its cavity
    the tilted mean m, second moment s2 and variance v, their derivatives in the cavity's shift (v_h) and precision (m_P, v_P), in log u (m_logu,
    s2_logu), which the scale-design row carries to the scale coefficients, and per node of the class density (m_eta, s2_eta, rows x K).

    Given node k the tilted law is N(mu_k, c_k) with mu_k = h c_k; with weights w and ell_k = -(c_k + mu_k^2)/2
    (d log Z_k / dP), f_k = d log Z_k / d eta and dc_k / d eta = c_k r_k (r_k = 1/(1 + v_k P)):
        v_h = E[(mu - m)^3] + 3 E[c (mu - m)],   m_P = Cov(ell, mu) - E[mu c],   s2_P = Cov(ell, c + mu^2) - E[c^2 + 2 mu^2 c],
        m_eta = w (mu - m),   s2_eta = w (c + mu^2 - s2),
        m_logu = Cov(f, mu) + E[mu r],   s2_logu = Cov(f, c + mu^2) + E[(c + 2 mu^2) r]
    (the eta derivatives are the same in normalized and unnormalized coordinates, since sum_k w_k (mu_k - m) = 0). One fused pass per row
    (``_derivative_rows`` on the host, ``engine_kernels.derivative_rows`` on the device).

    Each piece but a class's last has a multiple of ``together`` records. Device chunks are sized from the ledger's reclaimable bytes with a mandatory
    device-wide floor (``_derivative_chunk``); a piece must be let go before the next is asked for. Shared inputs are uploaded once for the pass."""
    scales, log_density, with_scale = log_scale(prior, coefficients), class_log_density(prior, coefficients), bool(prior.scale_size)
    xp = _DEVICE.get()
    if xp is np:
        for class_position, class_rows in enumerate(prior.class_rows):
            for rows in _row_chunks(class_rows, prior.grid_size, working_bytes, together):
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
    chunk = max(chunk // together, 1) * together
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
