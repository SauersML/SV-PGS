"""Every effect's tilted law under the scale-mixture prior at its cavity: moments, derivatives and their sums.

The cavity of site j is N(beta; h_j / P_j, 1 / P_j), written through its precision P_j and shift h_j. At node k of the
prior's lattice the tilted integrand integrates to

    Z_jk = (1 + v P)^(-1/2) exp(h^2 v / (2 (1 + v P))),   v = u_j e^t_k,

and given t_k it is Gaussian with mean h c_k and variance c_k = v / (1 + v P). Sites are moment-matched and never
clipped: a site precision may be negative while the posterior precision stays positive definite, because clipping breaks
the identity that makes the fixed-cavity gradient the evidence's gradient.

Every derivative is taken in z = (eta_1, ..., eta_C, theta), where log Z_j depends on its class's eta_c and its own
log u_j, and carried to the coefficients x by the prior's linear map M (``ScaleMixturePrior.coefficient_map``).
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
from dataclasses import dataclass, field
from types import ModuleType
from typing import Iterator

import numba
import numpy as np

from sv_pgs import engine_kernels
from sv_pgs._typing import F64Array, I64Array
from sv_pgs.host_kernels import row_kernel
from sv_pgs.memory_broker import _CUPY_ALLOCATION_ALIGNMENT, current_broker, device_pool
from sv_pgs.progress import log
from sv_pgs.scale_mixture_ep import (
    Cavity,
    MixtureHyperparameters,
    ScaleMixturePrior,
    _log_sum_exp,
    class_log_density,
    extended_lattice,
    halved_lattice,
    log_scale,
    prior_second_moment,
)

# The (rows x K) float64 arrays alive at once in a chunk: nine kernel terms, the responsibilities, three derivatives and
# the seven products of ``_curvature_trace_gradient``.
_ROW_INTERMEDIATES = 20

# The array module every pass over the variants runs on (numpy, or CuPy for the fused device kernels of
# ``engine_kernels``), set for a fit's duration by ``device_scope``.
_DEVICE: contextvars.ContextVar[ModuleType] = contextvars.ContextVar("tilted_moments_device", default=np)


@dataclass(frozen=True)
class TiltedMoments:
    log_normalizer: F64Array
    mean: F64Array
    variance: F64Array


def _host(values):
    """A host array for ``values`` (a device array's copy, a host array itself)."""
    return values.get() if hasattr(values, "get") else values


def _device_budget(working_bytes: int) -> int:
    """The bytes a pass may allocate at once on the fit's device: ``working_bytes`` (sized for the host) bounded by what the
    current ledger's device pool can still grant, its idle caches included; ``working_bytes`` itself on the host or
    outside a ledger's scope."""
    xp = _DEVICE.get()
    if xp is np:
        return int(working_bytes)
    broker = current_broker()
    if broker is None:
        return int(working_bytes)
    pool = device_pool(int(xp.cuda.Device().id))
    if pool not in broker.capacities:
        return int(working_bytes)
    return max(1, min(int(working_bytes), int(broker.reclaimable(pool))))


def _device_room(working_bytes: int) -> int:
    """``_device_budget`` without evicting a cache: what the device pool has left now. Each pass reads it again."""
    xp = _DEVICE.get()
    broker = current_broker()
    if xp is np or broker is None:
        return int(working_bytes)
    pool = device_pool(int(xp.cuda.Device().id))
    if pool not in broker.capacities:
        return int(working_bytes)
    return max(1, min(int(working_bytes), int(broker.remaining(pool))))


@contextlib.contextmanager
def device_scope(array_module: ModuleType | None) -> Iterator[None]:
    """Every objective and moment evaluation inside runs on ``array_module`` (None: numpy)."""
    token = _DEVICE.set(np if array_module is None else array_module)
    try:
        yield
    finally:
        _DEVICE.reset(token)


def _row_chunks(rows: I64Array, grid_size: int, working_bytes: int) -> Iterator[I64Array]:
    """Pieces of ``rows`` whose (rows x K) float64 intermediates (``_ROW_INTERMEDIATES`` of them) fit ``working_bytes``."""
    if working_bytes <= 0:
        raise ValueError("working_bytes must be positive")
    chunk = max(1, int(working_bytes) // (_ROW_INTERMEDIATES * np.dtype(np.float64).itemsize * max(grid_size, 1)))
    for start in range(0, rows.shape[0], chunk):
        yield rows[start : start + chunk]


@dataclass(frozen=True)
class _Components:
    """Per variant and node: responsibilities w, conditional variances c and, on first use, the derivatives of log Z_jk
    in eta = log u_j (``_components``)."""

    log_normalizer: F64Array
    responsibility: F64Array
    conditional_variance: F64Array
    retained: F64Array
    ratio_retained: F64Array
    signal: F64Array

    @functools.cached_property
    def first(self) -> F64Array:
        return 0.5 * (self.retained * self.signal - self.ratio_retained)

    @functools.cached_property
    def second(self) -> F64Array:
        return 0.5 * self.retained * (self.signal * (2.0 * self.retained - 1.0) - self.ratio_retained)

    @functools.cached_property
    def third(self) -> F64Array:
        r = self.retained
        return 0.5 * r * (self.signal * (6.0 * r * r - 6.0 * r + 1.0) - self.ratio_retained * (2.0 * r - 1.0))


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


def _components(log_density: F64Array, log_scale_rows: F64Array, grid: F64Array, precision: F64Array, shift: F64Array) -> _Components:
    """With q = vP, r = 1/(1+q) and a = h^2 v r (so dr/deta = -r(1 - r) and da/deta = a r), each derivative of
    log Z_k in eta = log u is a A_n(r) - B_n(r): d1 = (a - q) r / 2, then A_(n+1) = r A_n - r(1 - r) A_n' and
    B_(n+1) = -r(1 - r) B_n', giving A_2 = r^2 - r/2, B_2 = r(1 - r)/2, A_3 = 3r^3 - 3r^2 + r/2 and
    B_3 = r(1 - r)(2r - 1)/2. Every node takes its own variance v = u e^t (``_kernel_terms``)."""
    conditional, retained, ratio_retained, log_component, signal = _kernel_terms(log_density, log_scale_rows, grid, precision, shift)
    log_normalizer = _log_sum_exp(log_component, axis=1)
    return _Components(log_normalizer, np.exp(log_component - log_normalizer[:, None]), conditional, retained, ratio_retained, signal)


def _class_terms(prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int) -> Iterator[tuple[int, I64Array, _Components]]:
    """(class, rows, components) over every chunk of every class, on the fit's device. A chunk the device refuses is
    halved, and so is every later one of the pass; a single row's refusal is raised."""
    xp = _DEVICE.get()
    densities, grid = xp.asarray(class_log_density(prior, coefficients)), xp.asarray(prior.log_variance_grid)
    scales = log_scale(prior, coefficients)
    limit = prior.variant_count
    for class_position, class_rows in enumerate(prior.class_rows):
        for chunk in _row_chunks(class_rows, prior.grid_size, _device_room(working_bytes)):
            start = 0
            while start < chunk.shape[0]:
                rows = chunk[start : start + limit]
                try:
                    terms = _components(
                        densities[class_position], xp.asarray(scales[rows]), grid, xp.asarray(cavity.precision[rows]), xp.asarray(cavity.shift[rows])
                    )
                except MemoryError:
                    if rows.shape[0] == 1:
                        raise
                    limit = (rows.shape[0] + 1) // 2
                    log(f"a kernel chunk of {rows.shape[0]} rows was refused; chunks of {limit} rows from here in this pass")
                    continue
                yield class_position, rows, terms
                del terms
                start += rows.shape[0]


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


def tilted_cumulants(
    prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters, cavity: Cavity, working_bytes: int
) -> tuple[F64Array, F64Array]:
    """The third and fourth cumulants of every effect's tilted law, exact.

    Given node k the tilted law is N(h c_k, c_k), with responsibility w_k, so its central moments come from the
    components' own: with d_k = h c_k - m, m2 = E_w[d^2 + c], m3 = E_w[d^3 + 3 d c] and m4 = E_w[d^4 + 6 d^2 c + 3 c^2],
    each a weighted sum of terms whose signs are known, and kappa3 = m3, kappa4 = m4 - 3 m2^2.
    """
    third = np.empty(prior.variant_count)
    fourth = np.empty(prior.variant_count)
    xp = _DEVICE.get()
    for _class, rows, terms in _class_terms(prior, hyperparameters.coefficients, cavity, working_bytes):
        shift = xp.asarray(cavity.shift[rows])[:, None]
        conditional = terms.conditional_variance
        weights = terms.responsibility
        component_mean = shift * conditional
        mean = np.sum(weights * component_mean, axis=1)[:, None]
        offset = component_mean - mean
        second = np.sum(weights * (np.square(offset) + conditional), axis=1)
        third[rows] = _host(np.sum(weights * (offset ** 3 + 3.0 * offset * conditional), axis=1))
        fourth[rows] = _host(np.sum(weights * (offset ** 4 + 6.0 * np.square(offset) * conditional + 3.0 * np.square(conditional)), axis=1) - 3.0 * np.square(second))
    return third, fourth


def site_targets(moments: TiltedMoments, cavity: Cavity) -> tuple[F64Array, F64Array]:
    """Mean-matched sites from the exact tilted moments: q's marginal becomes N(tilted mean, tilted variance)."""
    precision = 1.0 / moments.variance - cavity.precision
    return precision, moments.mean / moments.variance - cavity.shift


def moment_matched_prior_sites(prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters) -> tuple[F64Array, F64Array]:
    """The sites of the Gaussian with the prior's own variance: q starts at the prior."""
    return 1.0 / prior_second_moment(prior, hyperparameters), np.zeros(prior.variant_count)


def noise_variance(
    *, residual_sum_of_squares: float, sample_count: int, covariate_count: int, site_precision: F64Array, posterior_variance: F64Array, noise: float
) -> float:
    """sigma^2' = (RSS + tr(Xt Sigma Xt')) / (n - k): the evidence's stationarity in sigma^2 with q held, always positive.

    q's precision is Xt'Xt / sigma^2 + diag tau, so tr(Xt Sigma Xt') = sigma^2 gamma with gamma = p - sum_j tau_j
    Sigma_jj, the effective number of effects. Its fixed point is the MacKay form RSS / (n - k - gamma), which has no
    solution where gamma >= n - k (p far above n); this form is defined everywhere.
    """
    effective_effects = float(site_precision.shape[0] - np.sum(site_precision * posterior_variance))
    return (float(residual_sum_of_squares) + float(noise) * effective_effects) / (sample_count - covariate_count)


def noise_gain(new_noise: float, old_noise: float, sample_count: int, covariate_count: int) -> float:
    """The evidence gain of moving sigma^2 from ``old_noise`` to its stationary value ``new_noise`` with q held:
    1/2 (n - k) (r - 1 - log r), r = new / old. It is never negative, since r - 1 >= log r."""
    ratio = float(new_noise) / float(old_noise)
    return 0.5 * (sample_count - covariate_count) * (ratio - 1.0 - float(np.log(ratio)))


@dataclass(frozen=True)
class LatticeCheck:
    """The quadrature's a-posteriori check at a fitted state: the fixed-cavity normalizers and tilted moments of every
    effect on the fitted lattice against the same model on the refined lattice (half the spacing) and on the extended
    one (twice the extent, past its top: ``extended_lattice``), both in nats. ``*_log_normalizer`` is |sum_j log Z_j' - sum_j log Z_j|, the evidence's
    change; ``*_moments`` is 1/2 sum_j |P_j| ((m_j' - m_j)^2 + |v_j' - v_j|), the moments' change in the metric of the
    data each effect sees (P_j its cavity precision): the expected data fit -P (beta - h / P)^2 / 2 moves by at most
    this much, so an effect the data cannot see (a near-zero effect whose density sits below the kernel floor, whose
    relative variance depends on where the lattice ends) contributes what it is worth to the fit, nothing. The lattice
    passes where all four are within ``tolerance``, the lattice's own (the error its construction was derived for).

    This is a numerical comparison at the actual state, not a bound: the start lattice's floor, top and spacing are
    derived from single-variant likelihoods at the start (``derived_lattice``), and a fitted density concentrated more
    sharply than those kernels, or with its mass at a lattice end, is exactly what they do not certify."""

    refined_log_normalizer: float
    extended_log_normalizer: float
    refined_moments: float
    extended_moments: float
    tolerance: float

    @property
    def refine(self) -> bool:
        return self.refined_log_normalizer > self.tolerance or self.refined_moments > self.tolerance

    @property
    def extend(self) -> bool:
        return self.extended_log_normalizer > self.tolerance or self.extended_moments > self.tolerance

    def record(self) -> dict[str, float | bool]:
        return {name: getattr(self, name) for name in (
            "refined_log_normalizer", "extended_log_normalizer", "refined_moments", "extended_moments", "tolerance", "refine", "extend",
        )}


def lattice_check(
    prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters, cavity: Cavity, working_bytes: int, draw_count: int,
) -> LatticeCheck:
    """``LatticeCheck`` of the fitted ``hyperparameters`` at the fitted state's ``cavity`` (EP's cavities, or mean
    field's pseudo-likelihoods), at the lattice tolerance 1 / (2K) of ``derived_lattice``'s callers."""
    base = tilted_moments(prior, hyperparameters, cavity, working_bytes, np)
    weight = np.abs(np.asarray(cavity.precision, dtype=np.float64))
    changes = []
    # These priors contain dense quadratic-size penalty and coefficient maps. Do not construct both eagerly or
    # retain the previous one while constructing the next (the chr22 GPU run exhausted 96 GiB on refined lattices).
    for move in (halved_lattice, extended_lattice):
        moved_prior, moved = move(prior, hyperparameters)
        other = tilted_moments(moved_prior, moved, cavity, working_bytes, np)
        moments = 0.5 * float(np.sum(weight * (np.square(other.mean - base.mean) + np.abs(other.variance - base.variance))))
        changes.append((abs(float(np.sum(other.log_normalizer) - np.sum(base.log_normalizer))), moments))
        del moved_prior, moved, other
    (refined_z, refined_m), (extended_z, extended_m) = changes
    return LatticeCheck(
        refined_log_normalizer=refined_z, extended_log_normalizer=extended_z, refined_moments=refined_m, extended_moments=extended_m,
        tolerance=0.5 / draw_count,
    )


@dataclass(frozen=True)
class _Objective:
    """sum_j log Z_j at fixed cavities, its gradient and Hessian in z, and sum_j |log Z_j|, the scale of the value's rounding."""

    value: float
    gradient: F64Array
    hessian: F64Array
    magnitude: float


@numba.njit(cache=True, error_model="numpy", inline="always")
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


@numba.njit(cache=True, error_model="numpy", inline="always")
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


@numba.njit(cache=True, error_model="numpy", inline="always")
def _objective_row_exact(row, log_density, density, grid, scale_value, cavity_precision, shift_square, tiny, deviations, centred, log_normalizer, curvature):
    """One row of ``_objective_rows`` in log terms, with the device's running log-sum-exp and weighted Welford updates;
    returns whether some 1 + v P <= 0."""
    nodes = grid.shape[0]
    bad = False
    peak, total, first_mean, first_square, second_mean = -np.inf, 0.0, 0.0, 0.0, 0.0
    for node in range(nodes):
        retained, ratio_retained, _conditional, signal, log_root, improper = _node_terms(scale_value, grid[node], cavity_precision, shift_square, tiny)
        if improper:
            bad = True
        exponent = log_density[node] + 0.5 * signal + log_root
        first = 0.5 * (retained * signal - ratio_retained)
        second = 0.5 * signal * retained * (2.0 * retained - 1.0) - 0.5 * ratio_retained * retained
        if np.isinf(exponent) or np.isnan(exponent):
            continue
        if exponent > peak:
            rescale = np.exp(peak - exponent)
            total *= rescale
            first_square *= rescale
            peak = exponent
            weight = 1.0
        else:
            weight = np.exp(exponent - peak)
        updated = total + weight
        share = weight / updated
        deviation = first - first_mean
        step = deviation * share
        first_mean += step
        first_square += total * deviation * step
        second_mean += (second - second_mean) * share
        total = updated
    inverse_total = 1.0 / total
    for node in range(nodes):
        retained, ratio_retained, _conditional, signal, log_root, _improper = _node_terms(scale_value, grid[node], cavity_precision, shift_square, tiny)
        exponent = log_density[node] + 0.5 * signal + log_root
        first = 0.5 * (retained * signal - ratio_retained)
        responsibility = 0.0 if (np.isinf(exponent) or np.isnan(exponent)) else np.exp(exponent - peak) * inverse_total
        deviations[row, node] = responsibility - density[node]
        centred[row, node] = responsibility * (first - first_mean)
    deviations[row, nodes] = 1.0
    centred[row, nodes] = first_mean
    log_normalizer[row] = peak + np.log(total)
    curvature[row] = first_square / total + second_mean
    return bad


@numba.njit(parallel=True, cache=True, error_model="numpy")
def _objective_rows(log_density, density, grid, log_scale_rows, precision, shift, deviations, centred, log_normalizer, curvature):
    """The host twin of ``engine_kernels``' objective_rows, one row per iteration, no row's terms held past its two
    passes: per row log Z and Var_r(d1) + E_r[d2] (``curvature``), and per node its deviation D = r - pi and centred
    G = r (d1 - mean d1), with a last column of ones under D and mean d1 under G (the Grams D'[D 1] and G'S then
    carry sum D and the scale gradient). Returns whether some 1 + v P <= 0.

    A row is summed in linear terms, pi_k sqrt(r_k) exp(h^2 c_k / 2 - m) with r = 1 / (1 + v P), c = v r, the node
    variances v_k = u e^(g_k) from one exponential per row and m the largest h^2 c_k / 2 (the top node's: c grows with
    v). The mean and variance of d1 are two-pass sums over the held weights. Where the row's scales leave the normal
    range, or its sum falls below tiny / eps (where subnormal terms could matter), the row is taken in log terms with
    the device's running log-sum-exp and Welford updates (``_objective_row_exact``)."""
    rows, nodes = log_scale_rows.shape[0], grid.shape[0]
    tiny = np.finfo(np.float64).tiny
    lost_below = tiny / np.finfo(np.float64).eps
    exp_grid = np.exp(grid)
    bad = np.zeros(rows, dtype=np.bool_)
    for row in numba.prange(rows):
        scale_value, cavity_precision = log_scale_rows[row], precision[row]
        shift_square = shift[row] * shift[row]
        base = np.exp(scale_value)
        low, top = base * exp_grid[0], base * exp_grid[nodes - 1]
        if base > 0.0 and low > 0.0 and np.isfinite(top * cavity_precision) and np.isfinite(top) and 1.0 + low * cavity_precision > 0.0 and 1.0 + top * cavity_precision > 0.0:
            weights = np.empty(nodes)
            firsts = np.empty(nodes)
            m = 0.5 * shift_square * (top / (1.0 + top * cavity_precision))
            total = 0.0
            for node in range(nodes):
                retained, ratio_retained, _conditional, signal = _variance_terms(base * exp_grid[node], cavity_precision, shift_square, tiny)
                weight = density[node] * np.exp(0.5 * signal - m) * np.sqrt(retained)
                weights[node] = weight
                firsts[node] = 0.5 * (retained * signal - ratio_retained)
                total += weight
            if total >= lost_below and np.isfinite(total):
                inverse_total = 1.0 / total
                first_mean = 0.0
                for node in range(nodes):
                    first_mean += weights[node] * firsts[node]
                first_mean *= inverse_total
                first_square, second_mean = 0.0, 0.0
                for node in range(nodes):
                    retained, ratio_retained, _conditional, signal = _variance_terms(base * exp_grid[node], cavity_precision, shift_square, tiny)
                    second = 0.5 * signal * retained * (2.0 * retained - 1.0) - 0.5 * ratio_retained * retained
                    responsibility = weights[node] * inverse_total
                    deviation = firsts[node] - first_mean
                    first_square += responsibility * deviation * deviation
                    second_mean += responsibility * second
                    deviations[row, node] = responsibility - density[node]
                    centred[row, node] = responsibility * deviation
                deviations[row, nodes] = 1.0
                centred[row, nodes] = first_mean
                log_normalizer[row] = np.log(total) + m
                curvature[row] = first_square + second_mean
                continue
        if _objective_row_exact(row, log_density, density, grid, scale_value, cavity_precision, shift_square, tiny, deviations, centred, log_normalizer, curvature):
            bad[row] = True
    improper = False
    for row in range(rows):
        if bad[row]:
            improper = True
    return improper


def _host_objective(prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int) -> _Objective:
    """``_data_objective`` on the host by one fused pass per row (``_objective_rows``). Chunks' D and G are
    (rows x (K + 1)), sized by ``working_bytes``, and the Grams are BLAS products, as the device kernel's
    (``engine_kernels.objective_statistics``)."""
    grid_size = prior.grid_size
    scale_size = prior.scale_size
    scale_span = slice(prior.density_size, prior.density_size + scale_size)
    dimension = prior.density_size + scale_size
    log_density = class_log_density(prior, coefficients)
    density = np.exp(log_density)
    scales = log_scale(prior, coefficients)
    gradient = np.zeros(dimension)
    hessian = np.zeros((dimension, dimension))
    value = magnitude = 0.0
    # Per row: D and G (K + 1 each), the design row and its curvature-scaled copy, and the two outputs.
    row_bytes = np.dtype(np.float64).itemsize * (2 * (grid_size + 1) + 2 * scale_size + 2)
    chunk = max(1, int(working_bytes) // row_bytes)
    for class_position, class_rows in enumerate(prior.class_rows):
        mass = density[class_position]
        summed = np.zeros(grid_size)
        outer = np.zeros((grid_size, grid_size))
        cross = np.zeros((grid_size, scale_size))
        for start in range(0, class_rows.shape[0], chunk):
            rows = class_rows[start : start + chunk]
            count = rows.shape[0]
            deviations = np.empty((count, grid_size + 1))
            centred = np.empty((count, grid_size + 1))
            log_normalizer = np.empty(count)
            curvature = np.empty(count)
            if row_kernel(_objective_rows, count * grid_size, log_density[class_position], mass, prior.log_variance_grid, scales[rows], cavity.precision[rows], cavity.shift[rows],
                               deviations, centred, log_normalizer, curvature):
                raise FloatingPointError("a cavity is improper on the lattice: 1 + v P <= 0")
            value += float(np.sum(log_normalizer))
            magnitude += float(np.sum(np.abs(log_normalizer)))
            summed += deviations[:, :grid_size].sum(axis=0)
            if scale_size:
                design = prior.scale_design[rows]
                products = centred.T @ design
                gradient[scale_span] += products[grid_size]
                cross += products[:grid_size]
                hessian[scale_span, scale_span] += design.T @ (curvature[:, None] * design)
            outer += deviations[:, :grid_size].T @ deviations[:, :grid_size]
        span = slice(class_position * grid_size, (class_position + 1) * grid_size)
        gradient[span] = summed
        hessian[span, span] = np.diag(summed) - outer - np.outer(summed, mass) - np.outer(mass, summed)
        hessian[span, scale_span] = cross
        hessian[scale_span, span] = cross.T
    return _Objective(value, gradient, hessian, magnitude)


def _data_objective(prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int) -> _Objective:
    """For variant j of class c, with responsibilities w_j, component derivatives g_jk and their mean gbar_j, in z:
    d/deta_c = w_j - pi_c and d/d(scale) = gbar_j d_j (d_j the variant's scale-design row);
    d2/deta_c2 = diag(w_j) - w_j w_j' - (diag pi_c - pi_c pi_c'), d2/deta_ck d(scale) = w_jk (g_jk - gbar_j) d_j,
    and d2/d(scale)2 = (Var_w(g_j) + E_w[dg_j/deta]) d_j d_j'. On the fit's device by the fused device kernel."""
    xp = _DEVICE.get()
    if xp is np:
        return _host_objective(prior, coefficients, cavity, working_bytes)
    return _Objective(*engine_kernels.objective_statistics(
        xp, [xp.asarray(np.asarray(rows, dtype=np.int64)) for rows in prior.class_rows], class_log_density(prior, coefficients),
        xp.asarray(log_scale(prior, coefficients)), prior.log_variance_grid, xp.asarray(cavity.precision), xp.asarray(cavity.shift),
        xp.asarray(prior.scale_design), working_bytes,
    ))


def _data_value(prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int) -> float:
    """sum_j log Z_j alone."""
    hyperparameters = MixtureHyperparameters(coefficients=coefficients, log_smoothing=np.zeros(0))
    return float(np.sum(tilted_moments(prior, hyperparameters, cavity, working_bytes).log_normalizer))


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
    # Each density derivative's rows gathered by class, contiguous, formed on first use (``density_blocks``).
    _blocks: dict = field(default_factory=dict, compare=False, repr=False)

    def density_blocks(self, name: str, prior: ScaleMixturePrior) -> tuple[F64Array, ...]:
        """``name`` (``mean_by_density`` or ``second_by_density``) with its rows gathered per class of ``prior``, once
        per fixed point: every direction the curvature is asked for reads the same p x K array."""
        key = (name, id(prior.class_rows))
        blocks = self._blocks.get(key)
        if blocks is None:
            values = getattr(self, name)
            blocks = tuple(np.ascontiguousarray(values[_contiguous_rows(rows)]) for rows in prior.class_rows)
            self._blocks[key] = blocks
        return blocks


def _contiguous_rows(rows: I64Array) -> slice | I64Array:
    """A slice where the class's ordered rows are consecutive, their gather otherwise. Class rows are sorted by
    construction; slicing keeps a one-class p x K derivative as a view and lets a device download write straight
    into its host output. An interleaved class still gathers in its original row order."""
    if not rows.size:
        return slice(0, 0)
    if int(rows[-1]) - int(rows[0]) + 1 == rows.size:
        return slice(int(rows[0]), int(rows[-1]) + 1)
    return rows


@numba.njit(parallel=True, cache=True, error_model="numpy")
def _derivative_rows(log_density, grid, log_scale_rows, precision, shift, with_scale, fields, by_mean, by_second):
    """The host twin of ``engine_kernels``' derivative_rows: per row, the node weights, then two passes over its nodes
    (the weighted means, the centred moments and the per-node outputs), no row's terms held past them. Returns whether
    some 1 + v P <= 0. The weights are ``_objective_rows``' linear terms, or the log form's where the row's scales leave
    the normal range or its sum falls below tiny / eps."""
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


def _derivative_chunk(working_bytes: int, grid_size: int, largest_class: int) -> tuple[int, int]:
    """(rows, device bytes sized from) for a derivative pass. One device-wide wave of threads is the minimum
    useful chunk, bounded by the largest class and the caller's working budget. Beside the row bytes, allow one
    allocation quantum for each of the three outputs, the three gathered inputs and the improper flag (the flag
    fits in one quantum; each other allocation rounds up by less than one). The mandatory request evicts idle
    caches before admitting that floor, or refuses with the ledger's live holdings instead of running one kernel
    per variant."""
    xp = _DEVICE.get()
    row_bytes = engine_kernels.derivative_row_bytes(grid_size)
    attributes = xp.cuda.Device().attributes
    wave = int(attributes["MultiProcessorCount"]) * int(attributes["MaxThreadsPerMultiProcessor"])
    overhead = 7 * _CUPY_ALLOCATION_ALIGNMENT
    floor = max(1, min(largest_class, wave, (int(working_bytes) - overhead) // row_bytes))
    broker = current_broker()
    pool = device_pool(int(xp.cuda.Device().id))
    available = _device_budget(working_bytes)
    if broker is None or pool not in broker.capacities:
        free, _total = xp.cuda.runtime.memGetInfo()
        available = min(available, int(free) + int(xp.get_default_memory_pool().free_bytes()))
    budget = max(overhead + floor * row_bytes, available)
    chunk = max(floor, min(largest_class, (budget - overhead) // row_bytes))
    if broker is not None and pool in broker.capacities:
        broker.make_room(pool, overhead + chunk * row_bytes, "EB derivative chunk")
    return chunk, budget


def _variant_derivatives(prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int) -> _VariantDerivatives:
    """Given node k the tilted law is N(mu_k, c_k) with mu_k = h c_k; with weights w and ell_k = -(c_k + mu_k^2)/2
    (d log Z_k / dP), f_k = d log Z_k / d eta and dc_k / d eta = c_k r_k (r_k = 1/(1 + v_k P)):
        v_h = E[(mu - m)^3] + 3 E[c (mu - m)],   m_P = Cov(ell, mu) - E[mu c],   s2_P = Cov(ell, c + mu^2) - E[c^2 + 2 mu^2 c],
        m_eta = w (mu - m),   s2_eta = w (c + mu^2 - s2),
        m_logu = Cov(f, mu) + E[mu r],   s2_logu = Cov(f, c + mu^2) + E[(c + 2 mu^2) r]
    (the eta derivatives are the same in normalized and unnormalized coordinates, since sum_k w_k (mu_k - m) = 0).

    One fused pass per row (``_derivative_rows`` on the host, ``engine_kernels.derivative_rows`` on the device), with no
    rows x K temporaries but the two outputs. Device chunks are sized by ``_derivative_chunk``."""
    variant_count, grid_size = prior.variant_count, prior.grid_size
    fields = np.empty((variant_count, len(_DERIVATIVE_FIELDS)))
    mean_by_density = np.empty((variant_count, grid_size))
    second_by_density = np.empty((variant_count, grid_size))
    scales = log_scale(prior, coefficients)
    log_density = class_log_density(prior, coefficients)
    with_scale = bool(prior.scale_size)
    xp = _DEVICE.get()
    if xp is not np:
        device_rows = [xp.asarray(np.asarray(rows, dtype=np.int64)) for rows in prior.class_rows]
        device_scales, precision, shift = xp.asarray(scales), xp.asarray(cavity.precision), xp.asarray(cavity.shift)
        density = xp.asarray(log_density)
        grid = xp.asarray(prior.log_variance_grid)
        node_variance = xp.exp(grid)
        chunk, budget = _derivative_chunk(working_bytes, grid_size, max(rows.size for rows in prior.class_rows))
        chunks = sum((rows.size + chunk - 1) // chunk for rows in prior.class_rows)
        log(f"eb curvature chunks: {chunks} chunks, {chunk} rows per chunk, sized from {budget} device bytes")
        for class_position, class_rows in enumerate(prior.class_rows):
            for start in range(0, class_rows.shape[0], chunk):
                rows = class_rows[start : start + chunk]
                destination = _contiguous_rows(rows)
                source = destination if isinstance(destination, slice) else device_rows[class_position][start : start + chunk]
                values, by_mean, by_second, improper = engine_kernels.variant_derivatives(
                    xp, density[class_position], device_scales[source], grid, precision[source], shift[source], with_scale,
                    node_variance=node_variance,
                )
                if isinstance(destination, slice):
                    # These slices are C-contiguous, including the fields' row matrix. Queue all three copies on
                    # the kernel's stream; the improper flag's blocking read completes them before buffers die.
                    values.get(out=fields[destination], blocking=False)
                    by_mean.get(out=mean_by_density[destination], blocking=False)
                    by_second.get(out=second_by_density[destination], blocking=False)
                else:
                    fields[rows] = _host(values)
                    mean_by_density[rows] = _host(by_mean)
                    second_by_density[rows] = _host(by_second)
                engine_kernels._raise_if_improper(_host(improper))
                del values, by_mean, by_second, improper
    else:
        for class_position, rows in enumerate(prior.class_rows):
            values = np.empty((rows.shape[0], len(_DERIVATIVE_FIELDS)))
            by_mean = np.empty((rows.shape[0], grid_size))
            by_second = np.empty((rows.shape[0], grid_size))
            if _derivative_rows(log_density[class_position], prior.log_variance_grid, scales[rows], cavity.precision[rows], cavity.shift[rows],
                                with_scale, values, by_mean, by_second):
                raise FloatingPointError("a cavity is improper on the lattice: 1 + v P <= 0")
            fields[rows], mean_by_density[rows], second_by_density[rows] = values, by_mean, by_second
    return _VariantDerivatives(
        mean_by_density=mean_by_density, second_by_density=second_by_density,
        **{name: np.ascontiguousarray(fields[:, position]) for position, name in enumerate(_DERIVATIVE_FIELDS)},
    )


def _through_z(prior: ScaleMixturePrior, by_density: tuple[F64Array, ...], by_log_scale: F64Array, directions_z: F64Array) -> F64Array:
    """(p x r): each variant's derivative in z applied to the directions (C K + L) x r; ``by_density`` is the p x K
    derivative's rows per class (``_VariantDerivatives.density_blocks``)."""
    grid_size = prior.grid_size
    density_part = directions_z[: prior.density_size].reshape(prior.class_count, grid_size, -1)
    # One GEMM per class (the same sums; gathering the class directions per variant would hold p x K x r at once).
    result = np.empty((prior.variant_count, directions_z.shape[1]))
    for class_position, rows in enumerate(prior.class_rows):
        result[rows] = by_density[class_position] @ density_part[class_position]
    if prior.scale_size:
        result += by_log_scale[:, None] * (prior.scale_design @ directions_z[prior.density_size :])
    return result


def _through_z_transposed(prior: ScaleMixturePrior, by_density: tuple[F64Array, ...], by_log_scale: F64Array, values: F64Array) -> F64Array:
    """(C K + L) x r: the transpose of ``_through_z`` applied to (p x r) values (``by_density`` per class, as there)."""
    grid_size = prior.grid_size
    result = np.zeros((prior.density_size + prior.scale_size, values.shape[1]))
    for class_position, rows in enumerate(prior.class_rows):
        result[class_position * grid_size : (class_position + 1) * grid_size] = by_density[class_position].T @ values[rows]
    result[prior.density_size :] = prior.scale_design.T @ (by_log_scale[:, None] * values)
    return result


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
    for class_position, rows, terms in _class_terms(prior, coefficients, cavity, working_bytes):
        span = slice(class_position * grid_size, (class_position + 1) * grid_size)
        density_density = xp.asarray(covariance_z[span, span])
        weights = terms.responsibility
        if not prior.scale_size:
            # Without a scale design every scale term is zero: the eta gradient is Q [diag N - 2 N w] alone, with
            # N = Sigma_eta, and the kernel's derivatives are never formed.
            inner = np.diag(density_density)[None, :] - 2.0 * (weights @ density_density)
            density_gradient[class_position] -= _host(np.sum(weights * (inner - np.sum(weights * inner, axis=1)[:, None]), axis=0))
            continue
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
        density_gradient[class_position] -= _host(weighted_inner.sum(axis=0))
        gradient_z[scale_span] -= _host(design.T @ scale_gradient)
    density = np.exp(class_log_density(prior, coefficients))
    for class_position, class_rows in enumerate(prior.class_rows):
        span = slice(class_position * grid_size, (class_position + 1) * grid_size)
        density_density = covariance_z[span, span]
        class_density = density[class_position]
        prior_inner = np.diag(density_density) - 2.0 * density_density @ class_density
        gradient_z[span] = density_gradient[class_position] + class_rows.shape[0] * class_density * (prior_inner - float(class_density @ prior_inner))
    return mapping.T @ gradient_z
