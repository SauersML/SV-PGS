"""Every effect's law under the prior at its cavity, and the evidence of all of them as a function of the prior's coefficients.

Cavities. What the data and the other effects say about effect j is a Gaussian
likelihood N(beta; h_j / P_j, 1 / P_j), written through its precision P_j and
shift h_j; q_j is the prior times it, normalized by Z_j. At node k the
integrand integrates to

    Z_jk = (1 + v P)^(-1/2) exp(h^2 v / (2 (1 + v P))),   v = u_j e^t_k,

and given t_k it is Gaussian with mean h c_k and variance c_k = v / (1 + v P).

Every derivative is computed in z = (eta_1, ..., eta_C, theta), where each variant's log Z_j depends on its
class's eta_c and its own log u_j, and carried to x by the linear map M.

Noise. A quantitative trait's residual variance maximizes the evidence bound with q held:
sigma^2 = (|r|^2 + sum_j |x_j|^2 v_j) / (n - k), with r the residual at q's mean, v_j q's variances and the
covariates' flat prior removing k.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import math
from dataclasses import dataclass, replace
from decimal import Decimal
from types import ModuleType
from typing import Callable, Iterator

import numba
import numpy as np

from sv_pgs import engine_kernels
from sv_pgs._typing import F64Array, I64Array
from sv_pgs.compiled import compiled
from sv_pgs.condensed_records import condense
from sv_pgs.fit_journal import recorded
from sv_pgs.host_kernels import row_kernel
from sv_pgs.looked_up_records import LookedUpRecords
from sv_pgs.memory_broker import grantable, piece_rows
from sv_pgs.phase_timer import part
from sv_pgs.progress import log
from sv_pgs import linked_trial
from sv_pgs.scale_mixture import (
    _EPSILON, _LOST_BELOW, MixtureHyperparameters, ScaleMixturePrior, _density_and_scale, _log_sum_exp,
    class_log_density, halved_lattice, log_scale,
)

# At most this many (rows x K) float64 arrays are alive at once in a chunk: the nine of its ``_KernelRows``, the
# responsibilities, and what a pass forms from them.
_ROW_INTERMEDIATES = 20


PLAN_PASSES = 50_000
"""The passes over the records, each the objective at one x, that a model may take between two fixed points. Every loop of a
plan ends in exact arithmetic, most of them because each round has to gain more than the tolerance or the rounding, but nothing
says after how many rounds: plans have run until their job ended. A plan that spends this ends the model's empirical Bayes where
it stands, uncertified (``PlanTooLong``)."""


@dataclass(frozen=True)
class Cavity:
    """Every record's cavity. ``home``: the scale coefficients that its fixed point was solved at."""

    precision: F64Array
    shift: F64Array
    home: F64Array | None = None
    linked: linked_trial.Linked | None = None


@dataclass(frozen=True)
class TiltedMoments:
    log_normalizer: F64Array
    mean: F64Array
    variance: F64Array


@dataclass(frozen=True)
class LatticeCheck:
    """What the lattice may hide at a fitted state, in nats. The refined lattice (half the spacing) holds the same model:
    ``refined_log_normalizer`` is |sum_j log Z_j' - sum_j log Z_j|, the evidence's change, and ``refined_moments`` is
    1/2 sum_j |P_j| ((m_j' - m_j)^2 + |v_j' - v_j|), the moments' change in the metric of the data each effect sees (P_j its
    cavity precision): the expected data fit -P (beta - h / P)^2 / 2 moves by at most this much, so an effect the data cannot
    see counts for nothing. ``gain_past_top`` is what mass past the lattice's top could add (``_gain_past_top``).

    The start lattice's floor, top and spacing come from single-variant likelihoods at the start (``derived_lattice``); a
    fitted density sharper than those kernels, or effects larger than its top, are what they do not certify."""

    refined_log_normalizer: float
    refined_moments: float
    gain_past_top: float
    tolerance: float

    @property
    def refine(self) -> bool:
        return self.refined_log_normalizer > self.tolerance or self.refined_moments > self.tolerance

    @property
    def extend(self) -> bool:
        return self.gain_past_top > self.tolerance

    def record(self) -> dict[str, float | bool]:
        return {name: getattr(self, name) for name in ("refined_log_normalizer", "refined_moments", "gain_past_top", "tolerance", "refine", "extend")}


def lattice_check(
    prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters, cavity: Cavity, working_bytes: int, draw_count: int, highest: float = np.inf,
) -> LatticeCheck:
    """``LatticeCheck`` of the fitted ``hyperparameters`` at the fitted state's ``cavity``, at the lattice tolerance
    1 / (2K) of ``derived_lattice``'s callers. Nothing is missing past a lattice that reaches ``highest``, where it was meant to end."""
    base = tilted_moments(prior, hyperparameters, cavity, working_bytes, np)
    refined = tilted_moments(*halved_lattice(prior, hyperparameters), cavity, working_bytes, np)
    moved = np.square(refined.mean - base.mean) + np.abs(refined.variance - base.variance)
    return LatticeCheck(
        refined_log_normalizer=abs(float(np.sum(refined.log_normalizer) - np.sum(base.log_normalizer))),
        refined_moments=0.5 * float(np.sum(np.abs(np.asarray(cavity.precision, dtype=np.float64)) * moved)),
        gain_past_top=0.0 if prior.log_variance_grid[-1] >= highest else _gain_past_top(prior, hyperparameters, cavity, base.log_normalizer, working_bytes),
        tolerance=0.5 / draw_count,
    )


def _gain_past_top(prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters, cavity: Cavity, log_normalizer: F64Array, working_bytes: int) -> float:
    """The most that mass past the lattice's top can add to sum_j log Z_j at these cavities: sum_c max(0, max_t D_c(t)) over
    ``extended_lattice``'s new nodes, D_c(t) = sum_{j in c} (K_j(t) / Z_j - 1), K_j(t) the normalizer of effect j at the
    variance u_j e^t alone. Z_j is linear in the density, so sum_j log Z_j is concave in it and rises toward a mixture with
    any density past the top by no more than its slope that way."""
    nodes = prior.log_variance_grid
    past = nodes[-1] + float(nodes[1] - nodes[0]) * np.arange(1, nodes.shape[0])
    scales = log_scale(prior, hyperparameters.coefficients)
    gain = 0.0
    for class_rows in prior.class_rows:
        slope = np.zeros(past.shape[0])
        for rows in _row_chunks(class_rows, past.shape[0], working_bytes):
            alone = _kernel_terms(np.zeros(past.shape[0]), scales[rows], past, cavity.precision[rows], cavity.shift[rows])[3]
            with np.errstate(over="ignore"):  # an effect far past the top: a gain without bound
                slope += np.expm1(alone - log_normalizer[rows, None]).sum(axis=0)
        gain += max(float(slope.max()), 0.0)
    return gain


def _row_chunks(rows: I64Array, grid_size: int, working_bytes: int, together: int = 1) -> Iterator[I64Array]:
    """Pieces of ``rows`` whose (rows x K) float64 intermediates (``_ROW_INTERMEDIATES`` of them) are one piece of a sum
    (``memory_broker.piece_rows``), or the least multiple of ``together`` rows above it."""
    chunk = piece_rows(_DEVICE.get(), _ROW_INTERMEDIATES * np.dtype(np.float64).itemsize * max(grid_size, 1), rows.shape[0], working_bytes)
    chunk = -(-chunk // together) * together
    for start in range(0, rows.shape[0], chunk):
        yield rows[start : start + chunk]


# ------------------------------------------------------------------ the tilted moments


class _Components:
    """Per variant and node: responsibilities w, conditional variances c and the derivatives of log Z_jk in eta = log u_j
    (``first`` to ``third``, formed by the kernel rows on first use: a pass without a scale design never asks for
    them); ``rounding`` bounds each log Z_j's rounding (``_KernelRows.components``)."""

    __slots__ = ("log_normalizer", "responsibility", "conditional_variance", "rounding", "_rows")

    def __init__(
        self, log_normalizer: F64Array, responsibility: F64Array, conditional_variance: F64Array, rounding: F64Array, rows: "_KernelRows"
    ) -> None:
        self.log_normalizer, self.responsibility, self.conditional_variance, self.rounding, self._rows = (
            log_normalizer, responsibility, conditional_variance, rounding, rows
        )

    @property
    def first(self) -> F64Array:
        return self._rows.derivatives()[0]

    @property
    def second(self) -> F64Array:
        return self._rows.derivatives()[1]

    @property
    def third(self) -> F64Array:
        return self._rows.derivatives()[2]


def _kernel_terms(
    log_density: F64Array, log_scale_rows: F64Array, grid: F64Array, precision: F64Array, shift: F64Array
) -> tuple[F64Array, F64Array, F64Array, F64Array, F64Array]:
    """(v r = v/(1 + vP), r = 1/(1 + vP), qr = vP/(1 + vP), log pi_k + log Z_jk, h^2 v r) at every node, with the
    node's own variance v = u e^t (below the kernel floor too: the floor only bounds log Z's error there, and a flat
    kernel's v = 0 would make those nodes a point mass at zero, which the model does not have).
    Written so that an overflowing v (a node far past every effect's scale, at a finite log v) gives its limits
    v r = 1/P, r = 0, qr = 1 and the log component's own limit, -1/2 (log v + log P) + h^2 / (2P): finite, as the
    mathematical value is (log v = 1000 at P = 1 and h = 0 is -500, not -inf), and never inf * 0;
    an underflowing v gives v r = 0 and r = 1 exactly."""
    with np.errstate(over="ignore", divide="ignore"):
        log_variance = log_scale_rows[:, None] + grid[None, :]
        variance = np.exp(log_variance)
        column_precision = precision[:, None]
        ratio = variance * column_precision
        if np.any(ratio <= -1.0):
            raise FloatingPointError("a cavity is improper on the lattice: 1 + v P <= 0")
        retained = 1.0 / (1.0 + ratio)
        ratio_retained = 1.0 / (1.0 + 1.0 / ratio)
        conditional = 1.0 / (1.0 / variance + column_precision)
        log_one_plus = np.log1p(ratio)
    overflowed = ~np.isfinite(variance) & (column_precision > 0.0)
    if np.any(overflowed):
        # log(1 + v P) = log v + log P to rounding where v P overflowed double precision.
        rows, nodes = np.nonzero(overflowed)
        log_one_plus[rows, nodes] = log_variance[rows, nodes] + np.log(precision[rows])
    signal = np.square(shift)[:, None] * conditional
    log_component = log_density - 0.5 * log_one_plus + 0.5 * signal
    return conditional, retained, ratio_retained, log_component, signal


class _KernelRows:
    """One chunk's kernel at a cavity and its log scales: every per-node quantity of ``_components`` except the class
    density's part, which enters log Z_jk = log pi_ck + L_jk additively (L the kernel's log with a flat density).

    So log Z_j = LSE_k(L_jk + log pi_ck) is one product of exp(L - max_k L) with exp(log pi - max log pi) over the
    nodes (a GEMV of positive terms: exact to K eps in relative terms), with a row whose product falls to where
    subnormal terms could matter taken exactly, as ``_lines`` takes its fixed rows. The derivatives in eta = log u are
    formed on first use."""

    def __init__(self, log_scale_rows: F64Array, grid: F64Array, precision: F64Array, shift: F64Array) -> None:
        # A flat density on the grid's own device (a device grid takes a device zero: no host array meets it).
        self.conditional, self.retained, self._ratio_retained, self.kernel, self._signal = _kernel_terms(
            np.zeros_like(grid), log_scale_rows, grid, precision, shift
        )
        # For the rounding bound of ``components``, per row: the largest size of a node term's kernel pieces,
        # log(1 + vP)/2 + h^2 c/2 (both non-negative), and the kernel's range over the nodes, both over the nodes
        # of weight above zero (a node past the overflow limit, retained 0, has an infinite piece and weight zero).
        with np.errstate(divide="ignore", invalid="ignore"):
            pieces = -0.5 * np.log(self.retained) + 0.5 * self._signal
            finite = np.isfinite(self.kernel)
            self._pieces_max = np.max(np.where(finite, pieces, -np.inf), axis=1)
            self._kernel_range = np.max(np.where(finite, self.kernel, -np.inf), axis=1) - np.min(np.where(finite, self.kernel, np.inf), axis=1)
        # Shifted by each row's largest term, as ``_log_sum_exp`` shifts (by 0 where that term is not finite).
        peak = np.max(self.kernel, axis=1)
        self.peak = np.where(np.isfinite(peak), peak, 0.0)
        with np.errstate(invalid="ignore"):
            self.exponentials = np.exp(self.kernel - self.peak[:, None])
        self._derivatives: tuple[F64Array, F64Array, F64Array] | None = None
        # Held from one pass to the next (``_kernel_chunks``): read-only, so no caller can change a later pass's rows.
        for held in (self.conditional, self.retained, self.kernel, self.exponentials, self._pieces_max, self._kernel_range):
            if hasattr(held, "setflags"):
                held.setflags(write=False)

    def derivatives(self) -> tuple[F64Array, F64Array, F64Array]:
        """(first, second, third): see ``_components``."""
        if self._derivatives is None:
            retained, ratio_retained, signal = self.retained, self._ratio_retained, self._signal
            self._derivatives = (
                0.5 * (retained * signal - ratio_retained),
                0.5 * signal * retained * (2.0 * retained - 1.0) - 0.5 * ratio_retained * retained,
                0.5 * signal * retained * (6.0 * retained * retained - 6.0 * retained + 1.0)
                - 0.5 * ratio_retained * retained * (2.0 * retained - 1.0),
            )
            for held in self._derivatives:
                if hasattr(held, "setflags"):
                    held.setflags(write=False)
        return self._derivatives

    def normalizers(self, log_density: F64Array) -> tuple[F64Array, F64Array, F64Array, F64Array]:
        """(log Z_j, exp(log pi - max log pi), the products, the rows taken exactly)."""
        if hasattr(self.kernel, "get") and not hasattr(log_density, "get"):
            log_density = _DEVICE.get().asarray(log_density)
        density_peak = float(np.max(log_density))
        scaled = np.exp(log_density - density_peak)
        products = self.exponentials @ scaled
        # Rows at subnormal level, and rows with a non-finite term (a kernel at its overflow limit), are taken exactly.
        lost = ~np.isfinite(products) | (products < np.finfo(np.float64).tiny / _EPSILON)
        with np.errstate(divide="ignore"):
            log_normalizer = np.log(products) + self.peak + density_peak
        if np.any(lost):
            log_normalizer[lost] = _log_sum_exp(self.kernel[lost] + log_density[None, :], axis=1)
        return log_normalizer, scaled, products, lost

    def components(self, log_density: F64Array) -> _Components:
        # On the device, as ``normalizers`` takes it: the lost rows' exact terms add it to the device kernel below.
        if hasattr(self.kernel, "get") and not hasattr(log_density, "get"):
            log_density = _DEVICE.get().asarray(log_density)
        log_normalizer, scaled, products, lost = self.normalizers(log_density)
        responsibility = self.exponentials * scaled[None, :] / np.where(lost, 1.0, products)[:, None]
        if np.any(lost):
            responsibility[lost] = np.exp(self.kernel[lost] + log_density[None, :] - log_normalizer[lost, None])
        # log Z_j's rounding (the verification harness's bound, tests/test_engine_verification._objective_rounding):
        # each node's term x_k = log pi_k - log(1 + vP)/2 + h^2 c/2 rounds by about four ulps of its pieces' sizes,
        # the log-sum-exp adds eps times sum_k w_k (1 + |x_k - max|) relative to its sum, and its maximum's own ulp.
        # |log Z_j| alone understates this wherever the terms are large and cancel. Each responsibility-weighted
        # mean is bounded by its largest term (the weights sum to one), which the kernel rows hold per row, so the
        # bound costs a pass over the rows, not the nodes: |x_k - max| <= the kernel's range plus the density's.
        finite_density = log_density[np.isfinite(log_density)]
        density_range = float(np.max(finite_density) - np.min(finite_density)) if finite_density.size else 0.0
        density_size = float(np.max(np.abs(finite_density))) if finite_density.size else 0.0
        rounding = _EPSILON * (np.abs(log_normalizer) + 1.0 + self._kernel_range + density_range + 4.0 * (density_size + self._pieces_max))
        return _Components(log_normalizer, responsibility, self.conditional, rounding, self)


def _components(
    log_density: F64Array, log_scale_rows: F64Array, grid: F64Array, precision: F64Array, shift: F64Array
) -> _Components:
    """With q = vP, r = 1/(1+q) and a = h^2 v r (so dr/deta = -r(1 - r) and da/deta = a r), each derivative of
    log Z_k in eta = log u is a A_n(r) - B_n(r): d1 = (a - q) r / 2, then A_(n+1) = r A_n - r(1 - r) A_n' and
    B_(n+1) = -r(1 - r) B_n', giving A_2 = r^2 - r/2, B_2 = r(1 - r)/2, A_3 = 3r^3 - 3r^2 + r/2
    and B_3 = r(1 - r)(2r - 1)/2.
    Every node takes its own variance v = u e^t (``_kernel_terms``)."""
    return _KernelRows(log_scale_rows, grid, precision, shift).components(log_density)


# One hyper step's caches, opened by ``hyper_step`` and ended with it (context-local, so no two calls share one): the
# kernel rows held between its passes (``_kernel_chunks``) and its exact repeats (``_repeated``). Outside a hyper step
# nothing is held.
_STEP_CACHE: contextvars.ContextVar[dict | None] = contextvars.ContextVar("step_cache", default=None)

# The array module every data objective and tilted-moment evaluation runs on (numpy, or CuPy for the fused device
# kernels of ``engine_kernels``), set for a fit's duration by ``device_scope``: the objective is the fit's most
# repeated call (3,337 of them on ENSG00000254709.8 [real, 37,106 members, 88 nodes]), at 196 ms on one core and
# 7 ms on the device for the same values (to 5e-13), so the route that chose the device sets it once here rather
# than threading it through every caller.
_DEVICE: contextvars.ContextVar[ModuleType] = contextvars.ContextVar("device", default=np)

# The passes a plan has left (``PLAN_PASSES``), as a list of one number; None outside a plan of the outer loop.
_PASSES_LEFT: contextvars.ContextVar[list[int] | None] = contextvars.ContextVar("passes_left", default=None)


def _device_room(working_bytes: int) -> int:
    """The bytes that may be held on the fit's device beside a pass's own without evicting a cache (``grantable``)."""
    return grantable(_DEVICE.get(), working_bytes, evicting=False)


@contextlib.contextmanager
def device_scope(array_module: ModuleType | None) -> Iterator[None]:
    """Every objective and moment evaluation inside runs on ``array_module`` (None: numpy)."""
    token = _DEVICE.set(np if array_module is None else array_module)
    try:
        yield
    finally:
        _DEVICE.reset(token)


def _device_inputs(prior: ScaleMixturePrior, scales: F64Array, cavity: Cavity) -> tuple[list, F64Array, F64Array, F64Array, F64Array]:
    """(class rows, log scales, cavity precision, cavity shift, scale design) on the fit's device for the fused
    kernels, held for the hyper step while they are the ones they were formed for: the kernels took a host copy of
    each per call, and on ENSG00000254709.8 [real] those uploads were 3.5 s of a 73 s device fit (69,643 of them).
    The scale design is the prior's own, uploaded once per prior (the objective gathered and uploaded its rows on
    every one of 2,055 calls)."""
    xp = _DEVICE.get()
    cache = _STEP_CACHE.get()
    held = None if cache is None else cache.get("device_inputs")
    if held is not None and held[0] is prior.class_rows and np.array_equal(held[1], scales) and held[2] is cavity:
        return held[3]
    if held is not None and held[0] is prior.class_rows:
        class_rows, design = held[3][0], held[3][4]
    else:
        class_rows, design = [xp.asarray(np.asarray(rows, dtype=np.int64)) for rows in prior.class_rows], xp.asarray(prior.scale_design)
    formed = (class_rows, xp.asarray(scales), xp.asarray(cavity.precision), xp.asarray(cavity.shift), design)
    if cache is not None:
        cache["device_inputs"] = (prior.class_rows, scales.copy(), cavity, formed)
    return formed


def _step_scoped(function: Callable) -> Callable:
    """``function`` with a ``_STEP_CACHE`` for the call's duration: its own where none is open, the open one otherwise
    (a hyper step inside the outer loop shares the loop's, so its exact repeats at an unchanged fixed point, the
    release trials of one polished state's successive hyper steps among them, are answered once)."""

    @functools.wraps(function)
    def scoped(*arguments, **keywords):
        if _STEP_CACHE.get() is not None:
            return function(*arguments, **keywords)
        token = _STEP_CACHE.set({})
        try:
            return function(*arguments, **keywords)
        finally:
            _STEP_CACHE.reset(token)

    return scoped


# Each held row set is nine p x K arrays: the six ``_KernelRows`` forms and the three derivatives once formed (its two
# rounding-bound rows are p-vectors). The outer
# loop holds its own cache across its iterations (``fit_hyperparameters`` is step-scoped too): every evaluation at one
# fixed point's cavity (its state, its Newton model, the gradient at a trial that becomes the next state, its hyper
# steps) shares the kernel rows and the exact repeats, which the cavity key keeps exact.
_HELD_ARRAYS_PER_ROW_SET = 9


def _kernel_chunks(
    prior: ScaleMixturePrior, scales: F64Array, cavity: Cavity, working_bytes: int
) -> Iterator[tuple[int, I64Array, _KernelRows]]:
    """(class, rows, kernel rows) over every chunk of every class. Within a hyper step, while the cavity, the log scales,
    the lattice and the chunks are the ones they were formed for (a hyper step holds its cavity, and without an
    annotation design the log scales too), later passes reuse the rows: held only where they fit in ``working_bytes``
    beside a pass's own (twice their size), so holding them stays inside the budget. Held or not, the chunks are the same."""
    cache = _STEP_CACHE.get()
    held = None if cache is None else cache.get("rows")
    if (
        held is not None and held[0] is prior.class_rows and held[1] is prior.log_variance_grid and held[2] == working_bytes
        and np.array_equal(held[3], scales) and np.array_equal(held[4], cavity.precision) and np.array_equal(held[5], cavity.shift)
    ):
        yield from held[6]
        return
    if cache is not None:
        cache.pop("rows", None)
    held = None
    # Without a scale design the records are few (``_condensed``), and every reader of their rows works on the host.
    budget, xp = (_device_room(working_bytes), _DEVICE.get()) if prior.scale_size else (working_bytes, np)
    chunks = [list(_row_chunks(class_rows, prior.grid_size, grantable(xp, working_bytes))) for class_rows in prior.class_rows]

    def form(rows: I64Array) -> _KernelRows:
        # On the fit's device (``device_scope``): the rows' kernel and every per-node quantity live there, and each
        # consumer takes host copies of its row-wise results at its own boundary (``to_host``).
        return _KernelRows(
            xp.asarray(scales[rows]), xp.asarray(prior.log_variance_grid), xp.asarray(cavity.precision[rows]), xp.asarray(cavity.shift[rows])
        )

    # Decided before allocating, with a second copy for the pass.
    held_bytes = _HELD_ARRAYS_PER_ROW_SET * prior.grid_size * scales.dtype.itemsize * sum(rows.size for rows in prior.class_rows)
    key_bytes = scales.nbytes + cavity.precision.nbytes + cavity.shift.nbytes
    if cache is not None and 2 * held_bytes + key_bytes <= budget:
        try:
            formed = [(class_position, rows, form(rows)) for class_position, pieces in enumerate(chunks) for rows in pieces]
        except MemoryError:
            # Refused though the budget held them (the room fell since): formed piecewise below, and not held.
            formed = None
            log("the step's held kernel rows were refused; formed piecewise and not held")
        if formed is not None:
            cache["rows"] = (
                prior.class_rows, prior.log_variance_grid, working_bytes, scales.copy(), cavity.precision.copy(), cavity.shift.copy(), formed,
            )
            yield from formed
            return
    for class_position, pieces in enumerate(chunks):
        for rows in pieces:
            yield class_position, rows, form(rows)


def _condensed(prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity) -> tuple[ScaleMixturePrior, Cavity, F64Array]:
    """The records of a prior without a scale design as fewer, weighted ones (``condensed_records``): their prior, their cavity and
    their weights, whose weighted sum of log Z is the records' own at every x. Each record's log Z is kept to the rounding
    of a sum over the nodes, K + 1 eps. Held in the open cache while the records are the ones it was formed for."""
    scales = log_scale(prior, coefficients)
    cache = _STEP_CACHE.get()
    held = None if cache is None else cache.get("condensed")
    if (
        held is None or held[0] is not prior.class_rows or not np.array_equal(held[1], scales)
        or not np.array_equal(held[2], cavity.precision) or not np.array_equal(held[3], cavity.shift)
    ):
        classes = [condense(scales[rows], cavity.precision[rows], cavity.shift[rows], (prior.grid_size + 1) * _EPSILON) for rows in prior.class_rows]
        ends = np.cumsum([0] + [records.weight.shape[0] for records in classes])
        few = dict(
            class_index=np.repeat(np.arange(prior.class_count), np.diff(ends)), class_rows=tuple(np.arange(*ends[c : c + 2]) for c in range(prior.class_count)),
            log_variance_offset=np.concatenate([records.log_scale for records in classes]), scale_design=np.zeros((ends[-1], 0)), offset_groups=None,
        )
        few_cavity = Cavity(np.concatenate([records.precision for records in classes]), np.concatenate([records.shift for records in classes]))
        held = prior.class_rows, scales, cavity.precision.copy(), cavity.shift.copy(), few, few_cavity, np.concatenate([records.weight for records in classes])
        if cache is not None:
            cache["condensed"] = held
    return replace(prior, **held[4]), held[5], held[6]


# The most that a record's log Z may be off in the table, in nats: 2e-5 in all at ten million records, under a hundredth of what a search
# resolves.
_LOOKED_UP = _EPSILON**0.75


def _looked_up(prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity) -> LookedUpRecords | None:
    """The records at ``cavity`` in a table (``looked_up_records``), each one's log Z within ``_LOOKED_UP`` nats at every x. None where every
    record is visited by itself: on a device, outside a plan, which alone asks often enough to pay for a table, and where the table has
    as many points as there are records, for a point costs what a record does. Settled once for a plan and held in the open cache: the views
    of one prior share their arrays, and every fixed point has a cavity of its own, about whose home the table is laid out."""
    cache = _STEP_CACHE.get()
    if cache is None or (prior.scale_size and _DEVICE.get() is not np):
        return None
    given = cavity, prior.class_rows, prior.scale_design, prior.log_variance_offset, prior.log_variance_grid
    held = cache.get("looked up")
    if held is None or not all(ours is theirs for ours, theirs in zip(given, held[0], strict=True)):
        cache.pop("looked up", None)
        table, precision = None, cavity.precision
        if np.any(precision > 0.0) and np.all((precision > 0.0) | ((precision == 0.0) & (cavity.shift == 0.0))):
            theta = _density_and_scale(prior, coefficients)[1] if cavity.home is None else cavity.home
            table = LookedUpRecords(
                prior.class_rows, prior.log_variance_offset + prior.scale_design @ theta, prior.scale_design, theta, prior.log_variance_grid, precision,
                cavity.shift, _LOOKED_UP,
            )
            if table.points(theta) >= prior.variant_count:
                table = None
        held = cache["looked up"] = given, table
    return held[1]


def _class_terms(
    prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int
) -> Iterator[tuple[int, I64Array, _Components]]:
    """(class, rows, components) over every chunk of every class."""
    log_density = class_log_density(prior, coefficients)
    scales = log_scale(prior, coefficients)
    for class_position, rows, kernel_rows in _kernel_chunks(prior, scales, cavity, working_bytes):
        yield class_position, rows, kernel_rows.components(log_density[class_position])


def tilted_moments(
    prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters, cavity: Cavity, working_bytes: int,
    array_module: ModuleType | None = None,
) -> TiltedMoments:
    """log Z_j and the exact tilted mean and variance of every effect; with ``array_module`` CuPy, by the fused
    device kernel (``engine_kernels``) within ``working_bytes`` of device memory; None takes the fit's device."""
    if array_module is None:
        array_module = _DEVICE.get()
    if array_module is not np:
        on_device = engine_kernels.tilted_moments(
            array_module, prior.class_index, class_log_density(prior, hyperparameters.coefficients),
            log_scale(prior, hyperparameters.coefficients), prior.log_variance_grid, cavity.precision, cavity.shift, working_bytes,
        )
        log_normalizer, mean, variance = (array_module.asnumpy(values) for values in on_device[:3])
        return TiltedMoments(log_normalizer=log_normalizer, mean=mean, variance=variance)
    log_normalizer = np.empty(prior.variant_count)
    mean = np.empty(prior.variant_count)
    variance = np.empty(prior.variant_count)
    # The host's moments are the host's terms: the scope's device would otherwise form them (``_class_terms`` reads it).
    with device_scope(np):
        for _class, rows, terms in _class_terms(prior, hyperparameters.coefficients, cavity, working_bytes):
            shift = cavity.shift[rows]
            conditional = terms.conditional_variance
            first_moment = np.sum(terms.responsibility * conditional, axis=1)
            # Var = E_w[c] + h^2 Var_w(c): both terms are non-negative, so nothing cancels.
            spread = np.sum(terms.responsibility * np.square(conditional - first_moment[:, None]), axis=1)
            log_normalizer[rows] = terms.log_normalizer
            mean[rows] = shift * first_moment
            variance[rows] = first_moment + np.square(shift) * spread
    return TiltedMoments(log_normalizer=log_normalizer, mean=mean, variance=variance)


def noise_gain(new_noise: float, old_noise: float, sample_count: int, covariate_count: int) -> float:
    """The evidence gain of moving sigma^2 from ``old_noise`` to its stationary value ``new_noise`` with q held:
    1/2 (n - k) (r - 1 - log r), r = new / old. It is never negative, since r - 1 >= log r."""
    ratio = float(new_noise) / float(old_noise)
    return 0.5 * (sample_count - covariate_count) * (ratio - 1.0 - float(np.log(ratio)))


# ------------------------------------------------------------------ the hyper objective


@dataclass(frozen=True)
class _Objective:
    """sum_j log Z_j at fixed cavities, its gradient and Hessian in z, the sum of |log Z_j| (its scale), and ``rounding``,
    a bound on |value - sum_j log Z_j| in double precision: each term's own (``_Components.rounding``) plus the
    recursive summation's, at most (p - 1) eps of the terms' sizes (Higham, Accuracy and Stability of Numerical
    Algorithms, 2nd ed., Lemma 3.1)."""

    value: float
    gradient: F64Array
    hessian: F64Array
    magnitude: float
    rounding: float
    # What the records' table adds to the value at most (``_looked_up``), within ``rounding`` too: gradient and Hessian are the exact derivatives of
    # the table's own sum, but some values that a search compares with this one visit every record. V's error takes it once.
    looked_up: float = 0.0


@compiled(error_model="numpy", inline="always")
def _variance_terms(variance, precision, shift_square, tiny):
    """One effect's terms at a node of variance v, as ``engine_kernels``' node_terms computes them: (retained r,
    q r, v r, a = h^2 v r)."""
    ratio = variance * precision
    retained = 1.0 / (1.0 + ratio)
    if abs(ratio) * tiny < 0.5:
        ratio_retained = ratio * retained
        conditional = variance * retained
    else:
        ratio_retained = 1.0 / (1.0 + 1.0 / ratio)
        conditional = 1.0 / (1.0 / variance + precision)
    return retained, ratio_retained, conditional, shift_square * conditional


@compiled(error_model="numpy", inline="always")
def _node_terms(log_scale_value, node, precision, shift_square, tiny):
    """One effect's terms at one node, as ``engine_kernels``' node_terms computes them: (retained r, q r, v r,
    a = h^2 v r, log sqrt(r), improper)."""
    variance = np.exp(log_scale_value + node)
    ratio = variance * precision
    retained, ratio_retained, conditional, signal = _variance_terms(variance, precision, shift_square, tiny)
    if np.isinf(variance) and precision > 0.0:
        log_root = -0.5 * (log_scale_value + node + np.log(precision))
    else:
        log_root = -0.5 * np.log1p(ratio)
    return retained, ratio_retained, conditional, signal, log_root, ratio <= -1.0


# The records an annotated pass takes together, whose products are one sum of eight terms an entry, and the most parts it sums apart. Both only set
# the speed; the parts are as many whatever the threads, and so is the result.
_ROWS_TOGETHER = 8
_RECORD_PARTS = 64


@compiled(error_model="numpy")
def _responses(position, log_density, density, grid, exp_grid, log_scale_value, P, h2, terms, powers, firsts, seconds, thirds):
    """One record of class ``position``: its responsibilities r in ``terms``, the derivatives of its nodes' log terms in log u
    (``_components``), and (log Z, whether some 1 + v P <= 0). Summed in linear terms as ``_moving_line_rows`` sums a row, or by
    ``_moving_exact`` where that cannot."""
    base = np.exp(log_scale_value)
    low, top = base * exp_grid[0], base * exp_grid[-1]
    for k in range(exp_grid.shape[0]):
        # The limits where a variance leaves the normal range, as in ``_kernel_terms``.
        variance = base * exp_grid[k]
        ratio = variance * P
        retained, gone, signal = 1.0 / (1.0 + ratio), 1.0 / (1.0 + 1.0 / ratio), h2 / (1.0 / variance + P)
        firsts[k] = 0.5 * (retained * signal - gone)
        seconds[k] = 0.5 * signal * retained * (2.0 * retained - 1.0) - 0.5 * gone * retained
        thirds[k] = 0.5 * signal * retained * (6.0 * retained * retained - 6.0 * retained + 1.0) - 0.5 * gone * retained * (2.0 * retained - 1.0)
    if base > 0.0 and low > 0.0 and np.isfinite(top) and np.isfinite(top * P) and 1.0 + top * P > 0.0 and 1.0 + low * P > 0.0:
        m = 0.5 * h2 * (top / (1.0 + top * P))
        _moving_node_terms(density[position], exp_grid, base, P, h2, m, terms, powers)
        total = _moving_node_sum(terms, powers, powers.view(np.int64))
        if total >= _LOST_BELOW and np.isfinite(total):
            for k in range(terms.shape[0]):
                terms[k] *= powers[k] / total
            return np.log(total) + m, False
    value, _first, _second, improper = _moving_exact(log_density, position, log_scale_value, grid, P, h2, terms)
    for k in range(terms.shape[0]):
        terms[k] = np.exp(terms[k] - value)
    return value, improper


@compiled(error_model="numpy", fastmath={"reassoc", "contract"})
def _dot(left, right):
    total = 0.0
    for k in range(left.shape[0]):
        total += left[k] * right[k]
    return total


@compiled(error_model="numpy", fastmath={"contract"})
def _add_products(left, right, out, symmetric):
    """out += left' right over ``_ROWS_TOGETHER`` rows; its lower triangle alone where it is ``symmetric``."""
    a, b, c, d, e, f, g, h = right
    for i in range(left.shape[1]):
        q, r, s, t, u, v, w, x = left[:, i]
        into = out[i]
        for j in range(i + 1 if symmetric else right.shape[1]):
            into[j] += q * a[j] + r * b[j] + s * c[j] + t * d[j] + u * e[j] + v * f[j] + w * g[j] + x * h[j]


@compiled(error_model="numpy", fastmath={"contract"})
def _add_band(weight, rows, band, out):
    """The ``band``-th ``_ROWS_TOGETHER`` rows of ``_weighted_squares``."""
    first = _ROWS_TOGETHER * band
    last = min(rows.shape[1], first + _ROWS_TOGETHER)
    whole = rows.shape[0] - rows.shape[0] % _ROWS_TOGETHER
    for start in range(0, whole, _ROWS_TOGETHER):
        a, b, c, d, e, f, g, h = rows[start : start + _ROWS_TOGETHER]
        for i in range(first, last):
            q, r, s, t = weight[start] * a[i], weight[start + 1] * b[i], weight[start + 2] * c[i], weight[start + 3] * d[i]
            u, v, w, x = weight[start + 4] * e[i], weight[start + 5] * f[i], weight[start + 6] * g[i], weight[start + 7] * h[i]
            into = out[i]
            for j in range(i + 1):
                into[j] += q * a[j] + r * b[j] + s * c[j] + t * d[j] + u * e[j] + v * f[j] + w * g[j] + x * h[j]
    for row in range(whole, rows.shape[0]):
        one = rows[row]
        for i in range(first, last):
            into, factor = out[i], weight[row] * one[i]
            for j in range(i + 1):
                into[j] += factor * one[j]


@compiled(parallel=True, error_model="numpy")
def _weighted_squares(weight, rows):
    """rows' diag(weight) rows, its lower triangle. A task has bands of the result and no sum of its own: one from the top and one from the
    bottom, so all have the same work."""
    nodes = rows.shape[1]
    out = np.zeros((nodes, nodes))
    bands = (nodes + _ROWS_TOGETHER - 1) // _ROWS_TOGETHER
    for task in numba.prange((bands + 1) // 2):
        _add_band(weight, rows, task, out)
        if bands - 1 - task > task:
            _add_band(weight, rows, bands - 1 - task, out)
    return out


@compiled(parallel=True, error_model="numpy")
def _objective_sums(position, log_density, density, grid, rows, log_scales, precision, shift, design, hessian_too):
    """Over the records ``rows`` of class ``position``, with D = r - pi and G = r (d1 - mean d1) a record's rows over the nodes, S its design
    row and c = Var_r(d1) + E_r[d2]: the sums of log Z, of its size, of D, of D'D (the lower triangle), of G'S, of S mean d1 and of
    S'c S; and whether some 1 + v P <= 0. No array of records x nodes is formed: at 100,000 records and 135 nodes those were 220 MB a call,
    and their pages, not the arithmetic, took most of the time."""
    count, nodes, columns = rows.shape[0], grid.shape[0], design.shape[1]
    parts = min(_RECORD_PARTS, count // _ROWS_TOGETHER + 1)
    exp_grid = np.exp(grid)
    squares = nodes if hessian_too else 0
    values, summed, slope = np.zeros((parts, 2)), np.zeros((parts, nodes)), np.zeros((parts, columns))
    outer, cross, curve = np.zeros((parts, squares, nodes)), np.zeros((parts, squares, columns)), np.zeros((parts, columns, columns))
    bad = np.zeros(parts, dtype=np.bool_)
    for part in numba.prange(parts):
        terms, powers, firsts, seconds, thirds = np.empty(nodes), np.empty(nodes), np.empty(nodes), np.empty(nodes), np.empty(nodes)
        deviations, centred = np.zeros((_ROWS_TOGETHER, nodes)), np.zeros((_ROWS_TOGETHER, nodes))
        designs, curved = np.zeros((_ROWS_TOGETHER, columns)), np.zeros((_ROWS_TOGETHER, columns))
        start, stop = count * part // parts, count * (part + 1) // parts
        for first in range(start, stop, _ROWS_TOGETHER):
            here = min(_ROWS_TOGETHER, stop - first)
            for unused in range(here, _ROWS_TOGETHER):
                deviations[unused], centred[unused], designs[unused], curved[unused] = 0.0, 0.0, 0.0, 0.0
            for i in range(here):
                row = rows[first + i]
                value, improper = _responses(position, log_density, density, grid, exp_grid, log_scales[row], precision[row], shift[row] * shift[row], terms, powers, firsts, seconds, thirds)
                if improper:
                    bad[part] = True
                values[part, 0] += value
                values[part, 1] += abs(value)
                mean = _dot(terms, firsts)
                for k in range(nodes):
                    firsts[k] -= mean
                    deviations[i, k] = terms[k] - density[position, k]
                    centred[i, k] = terms[k] * firsts[k]
                    summed[part, k] += deviations[i, k]
                curvature = _dot(centred[i], firsts) + _dot(terms, seconds)
                for column in range(columns):
                    designs[i, column] = design[row, column]
                    curved[i, column] = curvature * designs[i, column]
                    slope[part, column] += mean * designs[i, column]
            if hessian_too:
                _add_products(deviations, deviations, outer[part], True)
                _add_products(centred, designs, cross[part], False)
                _add_products(designs, curved, curve[part], False)
    for part in range(1, parts):
        values[0] += values[part]
        summed[0] += summed[part]
        slope[0] += slope[part]
        outer[0] += outer[part]
        cross[0] += cross[part]
        curve[0] += curve[part]
        bad[0] = bad[0] or bad[part]
    return values[0, 0], values[0, 1], summed[0], outer[0], cross[0], slope[0], curve[0], bad[0]


def _host_objective(prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, hessian_too: bool) -> _Objective:
    """``_data_objective`` on the host where the log scales move with x (an annotation scale design): one pass over the
    records of each class (``_objective_sums``). The held kernel rows (``_kernel_chunks``) are keyed by the scales, so
    every evaluation inside a maximization formed them afresh. So is the rounding bound the device kernel's."""
    grid_size = prior.grid_size
    dimension = prior.density_size + prior.scale_size
    scale_span = slice(prior.density_size, dimension)
    log_density = class_log_density(prior, coefficients)
    density = np.exp(log_density)
    scales = log_scale(prior, coefficients)
    gradient, hessian = np.zeros(dimension), np.zeros((dimension, dimension))
    value = magnitude = 0.0
    for class_position, rows in enumerate(prior.class_rows):
        total, size, summed, outer, cross, slope, curve, improper = row_kernel(
            _objective_sums, rows.shape[0] * grid_size, class_position, log_density, density, prior.log_variance_grid, rows, scales,
            cavity.precision, cavity.shift, prior.scale_design, hessian_too,
        )
        if improper:
            raise FloatingPointError("a cavity is improper on the lattice: 1 + v P <= 0")
        value, magnitude = value + float(total), magnitude + float(size)
        span, mass = slice(class_position * grid_size, (class_position + 1) * grid_size), density[class_position]
        gradient[span] = summed
        gradient[scale_span] += slope
        if hessian_too:
            hessian[span, span] = np.diag(summed) - np.tril(outer) - np.tril(outer, -1).T - np.outer(summed, mass) - np.outer(mass, summed)
            hessian[span, scale_span] = cross
            hessian[scale_span, span] = cross.T
            hessian[scale_span, scale_span] += curve
    return _Objective(
        value=value, gradient=gradient, hessian=hessian, magnitude=magnitude,
        rounding=(grid_size + 1 + prior.variant_count) * _EPSILON * magnitude,
    )


class PlanTooLong(Exception):
    """A model's plans took ``PLAN_PASSES`` passes with no new fixed point. No numerical error, so nothing in a plan that goes on
    after one of those, with another start or a shorter step, goes on after this."""


def _spend_pass() -> None:
    left = _PASSES_LEFT.get()
    if left is not None:
        left[0] -= 1
        if left[0] < 0:
            raise PlanTooLong(f"its plan took {PLAN_PASSES} passes over the records (``PLAN_PASSES``)")
        if left[0] % (PLAN_PASSES // 10) == 0:
            log(f"eb plan: {PLAN_PASSES - left[0]:,} of at most {PLAN_PASSES:,} passes over the records")


@recorded
def _data_objective(
    prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int, array_module: ModuleType | None = None, hessian_too: bool = True
) -> _Objective:
    """For variant j of class c, with responsibilities w_j, component derivatives g_jk and their mean gbar_j, in z:
    d/deta_c = w_j - pi_c and d/d(scale) = gbar_j d_j (d_j the variant's scale-design row);
    d2/deta_c2 = diag(w_j) - w_j w_j' - (diag pi_c - pi_c pi_c'), d2/deta_ck d(scale) = w_jk (g_jk - gbar_j) d_j,
    and d2/d(scale)2 = (Var_w(g_j) + E_w[dg_j/deta]) d_j d_j'. With ``array_module`` CuPy, by the fused device kernel.
    With ``hessian_too`` false the Hessian is left zero (a gradient's pass: the p x K^2 responsibility products are the
    pass's bulk), on the host path. ``array_module`` None takes the fit's device (``device_scope``), and the host for a prior
    without a scale design, whose records are few there (``_condensed``). On the host a plan's many records are read from their
    table (``_looked_up``)."""
    _spend_pass()
    if array_module is None:
        array_module = _DEVICE.get() if prior.scale_size else np
    if array_module is not np:
        class_rows, scales, precision, shift, scale_design = _device_inputs(prior, log_scale(prior, coefficients), cavity)
        value, gradient, hessian, magnitude = engine_kernels.objective_statistics(
            array_module, class_rows, class_log_density(prior, coefficients), scales, prior.log_variance_grid, precision, shift,
            scale_design,
        )
        # The device kernel returns the terms' sizes, not their pieces: the bound is the summation lemma's on K-term
        # log-sum-exps and p terms, (K + 1 + p) eps of the sizes.
        found = _Objective(
            value=value, gradient=gradient, hessian=hessian, magnitude=magnitude,
            rounding=(prior.grid_size + 1 + prior.variant_count) * _EPSILON * magnitude,
        )
    elif (table := _looked_up(prior, coefficients, cavity)) is not None:
        value, error, magnitude, gradient, hessian = table.objective(
            class_log_density(prior, coefficients), _density_and_scale(prior, coefficients)[1], hessian_too,
        )
        found = _Objective(
            value=value, gradient=gradient, hessian=hessian, magnitude=magnitude,
            rounding=(prior.grid_size + 1 + prior.variant_count) * _EPSILON * magnitude + error, looked_up=error,
        )
    elif prior.scale_size:
        found = _host_objective(prior, coefficients, cavity, hessian_too)
    else:
        found = _held_rows_objective(prior, coefficients, cavity, working_bytes, hessian_too)
    _balance(prior, coefficients, found)
    return found if cavity.linked is None else linked_trial.added(prior, coefficients, cavity.linked, found)


def _balance(prior: ScaleMixturePrior, coefficients: F64Array, objective: _Objective) -> None:
    """Make ``objective``'s gradient and Hessian sum to zero over each class's nodes, as they do exactly, in place. A node that holds nearly all
    of its class has entries that are differences of large sums, whose rounding drowns the curvature V's determinant reads. So the diagonal
    is the negative sum of its row's other entries, and the heaviest node's gradient and scale entries are minus the sums over the others."""
    scales = slice(prior.density_size, prior.density_size + prior.scale_size)
    for class_position, node in enumerate(np.argmax(class_log_density(prior, coefficients), axis=1)):
        start = class_position * prior.grid_size
        span, own = slice(start, start + prior.grid_size), start + int(node)
        block = objective.hessian[span, span]
        np.fill_diagonal(block, 0.0)
        np.fill_diagonal(block, -np.sum(block, axis=1))
        objective.gradient[own] = 0.0
        objective.gradient[own] = -float(np.sum(objective.gradient[span]))
        objective.hessian[own, scales] = 0.0
        objective.hessian[own, scales] = objective.hessian[scales, own] = -np.sum(objective.hessian[span, scales], axis=0)


def _held_rows_objective(prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int, hessian_too: bool) -> _Objective:
    """``_data_objective`` on the host without a scale design, from the condensed records' kernel rows (``_condensed``,
    ``_kernel_chunks``), held across a hyper step's passes."""
    grid_size = prior.grid_size
    gradient = np.zeros(prior.density_size)
    hessian = np.zeros((prior.density_size, prior.density_size))
    value = magnitude = 0.0
    rounding = prior.variant_count * (grid_size + 1) * _EPSILON
    density = np.exp(class_log_density(prior, coefficients))
    for class_position, class_rows in enumerate(prior.class_rows):
        mass, span = density[class_position], slice(class_position * grid_size, (class_position + 1) * grid_size)
        gradient[span] = -class_rows.shape[0] * mass
        if hessian_too:
            hessian[span, span] = class_rows.shape[0] * (np.outer(mass, mass) - np.diag(mass))
    records, few_cavity, weights = _condensed(prior, coefficients, cavity)
    for class_position, rows, terms in _class_terms(records, coefficients, few_cavity, working_bytes):
        weight, span = weights[rows], slice(class_position * grid_size, (class_position + 1) * grid_size)
        value += float(weight @ terms.log_normalizer)
        magnitude += float(np.abs(weight) @ np.abs(terms.log_normalizer))
        rounding += float(np.abs(weight) @ terms.rounding)
        summed = np.einsum("i,ij->j", weight, terms.responsibility)
        gradient[span] += summed
        if hessian_too:
            lower = row_kernel(_weighted_squares, terms.responsibility.size, weight, terms.responsibility)
            hessian[span, span] += np.diag(summed) - lower - np.tril(lower, -1).T
    return _Objective(
        value=value, gradient=gradient, hessian=hessian, magnitude=magnitude, rounding=rounding + max(weights.shape[0] - 1, 0) * _EPSILON * magnitude,
    )


    # newton_decrement is 1/2 g'(B + S)^-1 g: what the fit's certificate records (math-epeb: the fixed-cavity form
    # understates the remaining gain by up to 100x).


@compiled(error_model="numpy", inline="always")
def _moving_exact(log_density, step, eta, grid, P, h2, terms):
    """log Z at one (row, step) with each node term exactly ``_kernel_terms``'s (its overflow limit included); the nodes' mean
    conditional variance and mean squared one; and whether some 1 + v P <= 0."""
    nodes = grid.shape[0]
    bad = False
    peak = -np.inf
    for k in range(nodes):
        log_variance = eta + grid[k]
        variance = np.exp(log_variance)
        ratio = variance * P
        if ratio <= -1.0:
            bad = True
        conditional = 1.0 / (1.0 / variance + P)
        if not np.isfinite(variance) and P > 0.0:
            log_one_plus = log_variance + np.log(P)
        else:
            log_one_plus = np.log1p(ratio)
        terms[k] = log_density[step, k] - 0.5 * log_one_plus + 0.5 * (h2 * conditional)
        if terms[k] > peak:
            peak = terms[k]
    shift_peak = peak if np.isfinite(peak) else 0.0
    total, first, second = 0.0, 0.0, 0.0
    for k in range(nodes):
        term = np.exp(terms[k] - shift_peak)
        conditional = 1.0 / (1.0 / np.exp(eta + grid[k]) + P)
        total += term
        first += term * conditional
        second += term * conditional * conditional
    return np.log(total) + shift_peak, first / total, second / total, bad


# exp(x) = 2^n exp(r) with n the whole number nearest to x / log 2, so |r| <= log(2) / 2, where the Taylor terms past r^13 / 13! are below
# 1e-17. The high part of log 2 has 24 bits, so n times it is exact.
_LOG_2_HIGH = float(np.float32(math.log(2.0)))
_LOG_2_LOW = float(Decimal(2).ln() - Decimal(_LOG_2_HIGH))
_PER_LOG_2 = 1.0 / math.log(2.0)
_EXP_TAYLOR = np.array([1.0 / math.factorial(order) for order in range(14)])
# fp64 holds 52 bits below its leading one and, above them, the exponent plus 1023: n plus this has n + 1023 in its lowest bits.
_FRACTION_BITS = 52
_EXPONENT_BIAS = 1023.0
_TO_LOWEST_BITS = 2.0**_FRACTION_BITS + _EXPONENT_BIAS


@compiled(error_model="numpy", fastmath={"contract"})
def _moving_node_terms(weights, exp_grid, base, P, h2, m, terms, powers):
    """Each node's pi_k (1 + v_k P)^-1/2 exp(h^2 c_k / 2 - m) (``_moving_line_rows``) as terms[k] 2^n, with n added to
    ``_TO_LOWEST_BITS`` in powers[k]. n stops at -1023, which stands for 2^n = 0; r is larger there, and where its polynomial
    overflows the node is not finite and ``_moving_exact`` takes the row. No calls, no branches and no sum: it runs in vector
    instructions."""
    for k in range(exp_grid.shape[0]):
        variance = base * exp_grid[k]
        one_plus = 1.0 + variance * P
        x = 0.5 * h2 * (variance / one_plus) - m
        n = np.floor(x * _PER_LOG_2 + 0.5)
        n = n if n > -_EXPONENT_BIAS else -_EXPONENT_BIAS
        r = (x - n * _LOG_2_HIGH) - n * _LOG_2_LOW
        exp_r = _EXP_TAYLOR[-1]
        for order in range(_EXP_TAYLOR.shape[0] - 2, -1, -1):
            exp_r = exp_r * r + _EXP_TAYLOR[order]
        terms[k] = weights[k] * exp_r / np.sqrt(one_plus)
        powers[k] = n + _TO_LOWEST_BITS


@compiled(error_model="numpy", fastmath={"reassoc", "contract"})
def _moving_node_sum(terms, powers, power_bits):
    """sum_k terms[k] 2^n of ``_moving_node_terms``; ``power_bits`` is ``powers``' memory as integers, where the shift leaves 2^n."""
    for k in range(power_bits.shape[0]):
        power_bits[k] <<= _FRACTION_BITS
    total = 0.0
    for k in range(terms.shape[0]):
        total += terms[k] * powers[k]
    return total
