"""The evidence along lines through a point of the prior's coefficients, and its integrals over them."""

from __future__ import annotations

import math
from types import ModuleType
from typing import Callable

import numba
import numpy as np
from scipy.special import log_ndtr

from sv_pgs import engine_kernels
from sv_pgs._typing import F64Array
from sv_pgs.compiled import compiled
from sv_pgs.fit_journal import recorded
from sv_pgs.host_kernels import _block_side, row_kernel
from sv_pgs.looked_up_moves import LookedUpMoves
from sv_pgs.looked_up_records import LookedUpRecords
from sv_pgs.memory_broker import HOST_PIECE_BYTES, grantable, piece_rows, to_host
from sv_pgs.phase_timer import part
from sv_pgs.prior_curvature import _Moves, _loss
from sv_pgs import linked_trial
from sv_pgs.scale_mixture import (
    _EPSILON, _HALF_PRECISION, _LOST_BELOW, _TINY, ScaleMixturePrior, _density_and_scale, _log_normalized,
    _penalty_matrix, _penalty_value, class_log_density, log_scale,
)
from sv_pgs.tilted_laws import (
    _DEVICE, _FRACTION_BITS, _LOG_2_HIGH, _LOG_2_LOW, _TO_LOWEST_BITS, Cavity, _condensed, _device_inputs,
    _kernel_chunks, _looked_up, _moving_exact, _moving_node_sum, _moving_node_terms, _spend_pass,
)

# QUADPACK's relative accuracy is bounded below by 50 eps (scipy.integrate.quad raises under it).
_QUADPACK_RELATIVE_FLOOR = 50.0 * _EPSILON
# QUADPACK's QK15I (dqk15i, Piessens et al. 1983): the 15-point Kronrod nodes on [0, 1) and their weights, with the
# embedded 7-point Gauss rule's weights at the same nodes (zero where a node is Kronrod's alone), and its error
# estimate's scale and power: err = asc min(1, (200 |K - G| / asc)^1.5).
_KRONROD_NODES = np.array([
    0.991455371120812639206854697526329, 0.949107912342758524526189684047851, 0.864864423359769072789712788640926,
    0.741531185599394439863864773280788, 0.586087235467691130294144845693013, 0.405845151377397166906606412076961,
    0.207784955007898467600689403773245, 0.0,
])
_KRONROD_WEIGHTS = np.array([
    0.022935322010529224963732008058970, 0.063092092629978553290700663189204, 0.104790010322250183839876322541518,
    0.140653259715525918745189590510238, 0.169004726639267902826583426598550, 0.190350578064785409913256402421014,
    0.204432940075298892414161999234649, 0.209482141084727828012999174891714,
])
_GAUSS_WEIGHTS = np.array([
    0.0, 0.129484966168869693270611432679082, 0.0, 0.279705391489276667901467771423780, 0.0,
    0.381830050505118944950369775488975, 0.0, 0.417959183673469387755102040816327,
])
_QUADPACK_ERROR_SCALE = 200.0
_QUADPACK_ERROR_POWER = 1.5
# The rule's first nodes on a half-line, t = (1 - u) / u falling towards 0, and the log of the unit normal's mass in the
# cell from each of them to the next, the last cell ending at 0.
_GAUSSIAN_INTEGRAL = float(np.sqrt(2.0 * np.pi))
_FIRST_STEPS = np.concatenate([1.0 + _KRONROD_NODES[:-1], 1.0 - _KRONROD_NODES[::-1]]) / np.concatenate([1.0 - _KRONROD_NODES[:-1], 1.0 + _KRONROD_NODES[::-1]])
_FIRST_LOG_MASSES = log_ndtr(-np.append(_FIRST_STEPS[1:], 0.0))
_FIRST_LOG_MASSES += np.log1p(-np.exp(log_ndtr(-_FIRST_STEPS) - _FIRST_LOG_MASSES))
_FIRST_WIDTHS = -np.diff(_FIRST_STEPS, append=0.0)


@recorded
def _data_value(
    prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int, array_module: ModuleType | None = None
) -> float:
    value = _own_value(prior, coefficients, cavity, working_bytes, array_module)
    return value if cavity.linked is None else value + linked_trial.value(prior, coefficients, cavity.linked)


def _own_value(
    prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int, array_module: ModuleType | None = None
) -> float:
    """sum_j log Z_j alone: a trial point's evaluation; ``array_module`` as in ``_data_objective``."""
    _spend_pass()
    log_density = class_log_density(prior, coefficients)
    scales = log_scale(prior, coefficients)
    if array_module is None:
        array_module = _DEVICE.get() if prior.scale_size else np
    if array_module is not np:
        _rows, device_scales, precision, shift, _design = _device_inputs(prior, scales, cavity)
        log_normalizer, _mean, _variance, improper = engine_kernels.tilted_moments(
            array_module, prior.class_index, log_density, device_scales, prior.log_variance_grid, precision, shift, working_bytes, check=False,
        )
        # The value and the improper flag in one transfer (each read is a sync; this is a trial's evaluation).
        total, flag = to_host(array_module.stack([log_normalizer.sum(), improper[0].astype(array_module.float64)]))
        engine_kernels._raise_if_improper(np.array([flag]))
        return float(total)
    table = _looked_up(prior, coefficients, cavity)
    if table is not None:
        return float(table.values(log_density[None], _density_and_scale(prior, coefficients)[1][None])[0][0])
    if prior.scale_size:
        # The log scales move with x: one fused pass per row (``_moving_line_sum`` at a single step), not held rows.
        zero = np.zeros(1)
        return float(sum(
            _moving_line_sum(log_density[class_position][None, :], scales[rows], np.zeros(rows.shape[0]), zero, prior.log_variance_grid,
                             cavity.precision[rows], cavity.shift[rows], working_bytes, array_module=np)[0, 0]
            for class_position, rows in enumerate(prior.class_rows) if rows.shape[0]
        ))
    records, few_cavity, weights = _condensed(prior, coefficients, cavity)
    return sum(
        float(weights[rows] @ kernel_rows.normalizers(log_density[class_position])[0])
        for class_position, rows, kernel_rows in _kernel_chunks(records, records.log_variance_offset, few_cavity, working_bytes)
    )


@compiled(parallel=True, error_model="numpy")
def _moving_line_rows(log_density, log_scale_rows, slopes, steps, grid, precision, shift, lost_below, out, means, variances):
    """log Z_j at every step for rows whose log scale moves along the line: out[j, s] = LSE_k(log_density[s, k] +
    L(log u_j + slope_j t_s, k)), fused over (row, step, node) so no rows x steps x K array is formed; and in means[j, s] and
    variances[j, s] the tilted ones there, unless ``means`` is empty. Returns whether some 1 + v P <= 0.

    Each (row, step) is summed in linear terms, pi_k (1 + v_k P)^-1/2 exp(h^2 c_k / 2 - m) with pi_k the step's
    density over its largest node (shared by every row), v_k = u e^(g_k) from one exponential per (row, step), and m
    the largest h^2 c_k / 2 (c = v / (1 + v P) grows with v, so it is the top node's): one exponential and one square
    root a node in place of two exponentials and a log (``_moving_exact``'s), each term to a few roundings as before
    (``_moving_node_terms``). A term below the normal range counts as 0.
    Where a scale leaves the normal range, or the sum falls below ``lost_below`` (where such terms could matter),
    the (row, step) is taken by ``_moving_exact``."""
    rows, count, nodes = log_scale_rows.shape[0], steps.shape[0], grid.shape[0]
    density_peak = np.empty(count)
    weights = np.empty((count, nodes))
    for step in range(count):
        peak = -np.inf
        for k in range(nodes):
            if log_density[step, k] > peak:
                peak = log_density[step, k]
        density_peak[step] = peak if np.isfinite(peak) else 0.0
        for k in range(nodes):
            weights[step, k] = np.exp(log_density[step, k] - density_peak[step])
    exp_grid = np.exp(grid)
    bad, with_moments = np.zeros(rows, dtype=np.bool_), means.size > 0
    for row in numba.prange(rows):
        terms, powers = np.empty(nodes), np.empty(nodes)
        power_bits = powers.view(np.int64)
        P, h2 = precision[row], shift[row] * shift[row]
        for step in range(count):
            eta = log_scale_rows[row] + slopes[row] * steps[step]
            base = np.exp(eta)
            top = base * exp_grid[nodes - 1]
            fast = base > 0.0 and np.isfinite(top) and np.isfinite(top * P) and base * exp_grid[0] > 0.0 and 1.0 + top * P > 0.0 and 1.0 + base * exp_grid[0] * P > 0.0
            total, first, second = 0.0, 0.0, 0.0
            if fast:
                m = 0.5 * h2 * (top / (1.0 + top * P))
                _moving_node_terms(weights[step], exp_grid, base, P, h2, m, terms, powers)
                total = _moving_node_sum(terms, powers, power_bits)
                fast = total >= lost_below and np.isfinite(total)
            if fast:
                out[row, step] = np.log(total) + m + density_peak[step]
                if with_moments:
                    for k in range(nodes):
                        variance = base * exp_grid[k]
                        conditional = variance / (1.0 + variance * P)
                        first += terms[k] * powers[k] * conditional
                        second += terms[k] * powers[k] * conditional * conditional
                    first, second = first / total, second / total
            else:
                out[row, step], first, second, improper = _moving_exact(log_density, step, eta, grid, P, h2, terms)
                if improper:
                    bad[row] = True
            if with_moments:
                means[row, step] = shift[row] * first
                variances[row, step] = first + h2 * max(second - first * first, 0.0)
    improper = False
    for row in range(rows):
        if bad[row]:
            improper = True
    return improper


def _moving_line_sum(
    class_density: F64Array, log_scale_rows: F64Array, slopes: F64Array, steps: F64Array, grid: F64Array, precision: F64Array, shift: F64Array,
    working_bytes: int, start: F64Array | None = None, array_module: ModuleType | None = None,
) -> F64Array:
    """``_DataLines``' rows over records whose log scale moves along the line, per step (``_lines``): on the fit's device
    the fused tilted kernel (``engine_kernels.tilted_moments``) over (row, step) pairs, each step its own class
    density row; on the host ``_moving_line_rows``. ``start`` has their m_k, v_k and first-order moves to x and along the line. Records go
    in chunks whose rows x steps outputs are one piece (``memory_broker.piece_rows``)."""
    count = steps.shape[0]
    rows = log_scale_rows.shape[0]
    xp = _DEVICE.get() if array_module is None else array_module
    budget = grantable(xp, working_bytes)
    # Per row and step: the device's inputs, its copies of them (``engine_kernels.tilted_moments``) and three outputs.
    chunk = piece_rows(xp, max(count, 1) * (2 * engine_kernels._tilted_row_bytes() + 3 * np.dtype(np.float64).itemsize), rows, budget)
    total = np.zeros((_LINE_ROWS, count))
    for first in range(0, rows, chunk):
        piece = slice(first, min(first + chunk, rows))
        size = piece.stop - piece.start
        if xp is not np:
            device_steps = xp.asarray(steps)
            scales = (xp.asarray(log_scale_rows[piece])[:, None] + xp.asarray(slopes[piece])[:, None] * device_steps[None, :]).ravel()
            out, means, variances, _improper = engine_kernels.tilted_moments(
                xp, xp.tile(xp.arange(count, dtype=xp.int64), size), class_density, scales, grid,
                xp.repeat(xp.asarray(precision[piece]), count), xp.repeat(xp.asarray(shift[piece]), count), budget,
            )
            out, means, variances = (values.reshape(size, count) for values in (out, means, variances))
        else:
            out, (means, variances) = np.empty((size, count)), np.empty((2, 0 if start is None else size, count))
            if row_kernel(_moving_line_rows, size * count * grid.size, np.ascontiguousarray(class_density), log_scale_rows[piece], slopes[piece], steps, grid,
                          precision[piece], shift[piece], _LOST_BELOW, out, means, variances):
                raise FloatingPointError("a cavity is improper on the lattice: 1 + v P <= 0")
        total[0] += to_host(out.sum(axis=0))
        if start is not None:
            means_k, variances_k, to_x, along = (xp.asarray(values[piece])[:, None] for values in start)
            moves = means - means_k
            pulls = moves / variances_k
            for row, terms in enumerate((pulls * moves, xp.square(moves) / xp.maximum(variances, _TINY), pulls * to_x, pulls * along, xp.asarray(precision[piece])[:, None] * xp.square(moves)), start=1):
                total[row] += to_host(terms.sum(axis=0))
    return total


# log(x) = n log 2 + log(m) with m in [sqrt(1/2), sqrt(2)), and log(m) = 2 artanh(f), f = (m - 1) / (m + 1): |f| <= 0.172, where the series'
# terms past f^21 / 21 are below 1e-17. Taking n + 1023 out of the lowest bits of a float64 is ``_moving_node_terms``' way back.
_ROOT_HALF_BITS = int(np.array(math.sqrt(0.5)).view(np.int64)[()])
_ONE_BITS = int(np.array(1.0).view(np.int64)[()])
_LOWEST_BITS = int(np.array(2.0**_FRACTION_BITS).view(np.int64)[()])
_ARTANH_SERIES = np.array([2.0 / (2 * order + 1) for order in range(1, 11)])


@compiled(error_model="numpy", fastmath={"contract"})
def _add_logs(values, value_bits, weight, fractions, fraction_bits, exponents, exponent_bits, out):
    """out += weight log(values), for normal positive values; the ``_bits`` are the arrays' memory as integers."""
    for s in range(values.shape[0]):
        power = (value_bits[s] - _ROOT_HALF_BITS + _ONE_BITS) >> _FRACTION_BITS
        exponent_bits[s] = power + _LOWEST_BITS
        fraction_bits[s] = value_bits[s] - (power << _FRACTION_BITS) + _ONE_BITS
    for s in range(values.shape[0]):
        n = exponents[s] - _TO_LOWEST_BITS
        f = (fractions[s] - 1.0) / (fractions[s] + 1.0)
        square = f * f
        series = _ARTANH_SERIES[-1]
        for order in range(_ARTANH_SERIES.shape[0] - 2, -1, -1):
            series = series * square + _ARTANH_SERIES[order]
        out[s] += weight * (n * _LOG_2_HIGH + (n * _LOG_2_LOW + (2.0 * f + f * square * series)))


_LINE_FIELDS = ("log_normalizer", "against_start", "against_own", "to_x", "along", "alone")
_LINE_ROWS = len(_LINE_FIELDS)
_DataLines = Callable[[dict[int, F64Array]], dict[int, F64Array]]
"""Each line's steps t -> ``_LINE_FIELDS`` over them, a row each: the data's part sum_j log Z_j; and of the tilted means' moves D from the anchor's fixed
point (``_Moves``) D^2 over v_k and over v_x, D's products with the first-order moves to x and with those along the line, whose sum
with the second times t is a_1k, and D^2 times P. All but the first are 0 without an anchor."""


@compiled(parallel=True, error_model="numpy")
def _fixed_line_sums(kernel, peak, exponentials, conditional, precision, shift, weight, start, log_weights, directions, column, steps, lost_below, side, out):
    """``_DataLines``' rows in out[:, s], where the class's log weights are eta = log_weights + steps[s] directions[column[s]]:
    out[0, s] = sum_g weight_g log Z_g with log Z_g = log sum_k exp(kernel_gk + eta_k) - log sum_k exp(eta_k) and
    exponentials = exp(kernel - peak); the others, unless ``start`` is empty, from the nodes' mean ``conditional`` variance
    and mean squared one. ``start`` has a record's m_k, v_k and its first-order moves to x and along each direction. A sum below
    ``lost_below`` is taken again from its logarithms. ``side`` steps and rows go at a time, whatever the number of threads."""
    rows, nodes = kernel.shape
    with_moments = start.size > 0
    peaks = 0.0
    counts = 0.0
    for g in range(rows):
        peaks += weight[g] * peak[g]
        counts += weight[g]
    for task in numba.prange(-(-steps.shape[0] // side)):
        first_step = np.int64(task) * side
        width = min(side, steps.shape[0] - first_step)
        eta, scaled = np.empty((nodes, width)), np.empty((nodes, width))
        top, mass = np.full(width, -np.inf), np.zeros(width)
        for k in range(nodes):
            for s in range(width):
                eta[k, s] = log_weights[k] + steps[first_step + s] * directions[column[first_step + s], k]
                top[s] = max(top[s], eta[k, s])
        for k in range(nodes):
            for s in range(width):
                scaled[k, s] = np.exp(eta[k, s] - top[s])
                mass[s] += scaled[k, s]
        totals, fractions, exponents = np.zeros((_LINE_ROWS, width)), np.empty(width), np.empty(width)
        products, firsts, seconds, weighted = np.empty((side, width)), np.empty((side, width)), np.empty((side, width)), np.empty((side, nodes))
        for low in range(0, rows, side):
            size = min(side, rows - low)
            part, first, second = products[:size], firsts[:size], seconds[:size]
            np.dot(exponentials[low : low + size], scaled, part)
            if with_moments:
                for g in range(size):
                    for k in range(nodes):
                        weighted[g, k] = exponentials[low + g, k] * conditional[low + g, k]
                np.dot(weighted[:size], scaled, first)
                for g in range(size):
                    for k in range(nodes):
                        weighted[g, k] *= conditional[low + g, k]
                np.dot(weighted[:size], scaled, second)
            for g in range(size):
                row = low + g
                for s in range(width):
                    if not part[g, s] >= lost_below:
                        largest = -np.inf
                        for k in range(nodes):
                            largest = max(largest, kernel[row, k] + eta[k, s])
                        again, once, twice = 0.0, 0.0, 0.0
                        for k in range(nodes):
                            term = np.exp(kernel[row, k] + eta[k, s] - largest)
                            again += term
                            once += term * conditional[row, k]
                            twice += term * conditional[row, k] * conditional[row, k]
                        totals[0, s] += weight[row] * (np.log(again) + largest - peak[row] - top[s])
                        part[g, s], first[g, s], second[g, s] = 1.0, once / again, twice / again
                    if with_moments:
                        mean = first[g, s] / part[g, s]
                        variance = mean + shift[row] * shift[row] * max(second[g, s] / part[g, s] - mean * mean, 0.0)
                        move = shift[row] * mean - start[row, 0]
                        pull = weight[row] * move / start[row, 1]
                        totals[1, s] += pull * move
                        totals[2, s] += weight[row] * move * move / max(variance, _TINY)
                        totals[3, s] += pull * start[row, 2]
                        totals[4, s] += pull * start[row, 3 + column[first_step + s]]
                        totals[5, s] += weight[row] * precision[row] * move * move
                _add_logs(part[g], part[g].view(np.int64), weight[row], fractions, fractions.view(np.int64), exponents, exponents.view(np.int64), totals[0])
        for s in range(width):
            totals[0, s] += peaks - counts * np.log(mass[s])
            for part_row in range(_LINE_ROWS):
                out[part_row, first_step + s] = totals[part_row, s]


def _fixed_lines(prior: ScaleMixturePrior, origin: F64Array, directions: F64Array, cavity: Cavity, working_bytes: int) -> _DataLines:
    """``_DataLines`` for a prior without a scale design, over the condensed records.

    A record's kernel row L_gk does not move along a line, so its log Z(t) = LSE_k(L_gk + log pi_ck(t)) is one product of
    exp(L - max) with exp(log pi(t) - max) over the nodes for all steps of all lines (a GEMM of positive terms: exact to K eps in
    relative terms), with the rows whose product falls to where subnormal terms could matter taken exactly. The moments
    are two more, of the same terms times the nodes' conditional variances and their squares."""
    log_weights, _scale = _density_and_scale(prior, origin)
    steps_z = prior.coefficient_map @ directions
    steps_by_class = steps_z.T.reshape(directions.shape[1], prior.class_count, prior.grid_size)
    records, few_cavity, weights = _condensed(prior, origin, cavity)
    start = np.zeros((weights.shape[0], 0)) if prior.anchor is None else prior.anchor.before(origin, steps_z)

    def values(requests: dict[int, F64Array]) -> dict[int, F64Array]:
        ends = np.cumsum([0] + [steps.shape[0] for steps in requests.values()])
        column, steps = np.repeat(np.array(list(requests), dtype=np.int64), np.diff(ends)), np.concatenate(list(requests.values()), dtype=np.float64)
        out, part = np.zeros((_LINE_ROWS, steps.shape[0])), np.empty((_LINE_ROWS, steps.shape[0]))
        for class_position, rows, terms in _kernel_chunks(records, records.log_variance_offset, few_cavity, working_bytes):
            row_kernel(
                _fixed_line_sums, terms.kernel.size * steps.shape[0], terms.kernel, terms.peak, terms.exponentials, terms.conditional, few_cavity.precision[rows], few_cavity.shift[rows],
                weights[rows], start[rows], log_weights[class_position], np.ascontiguousarray(steps_by_class[:, class_position]), column, steps, _LOST_BELOW,
                _block_side() // 2, part, blas=True,
            )
            out += part
        return {position: out[:, ends[at] : ends[at + 1]] for at, position in enumerate(requests)}

    return values


def _moving_lines(prior: ScaleMixturePrior, origin: F64Array, directions: F64Array, cavity: Cavity, working_bytes: int) -> _DataLines:
    """``_DataLines`` for a prior with a scale design: every variant's log scale moves, so its kernel is evaluated per step, in one
    fused pass over (variant, step, node) (``_moving_line_sum``)."""
    density, _scale = _density_and_scale(prior, origin)
    scales = log_scale(prior, origin)
    moves = [(density_step, prior.scale_design @ scale_step) for density_step, scale_step in (_density_and_scale(prior, direction) for direction in directions.T)]
    start = None if prior.anchor is None else prior.anchor.before(origin, prior.coefficient_map @ directions)

    def values(requests: dict[int, F64Array]) -> dict[int, F64Array]:
        found = {}
        for column, steps in requests.items():
            density_step, slopes = moves[column]
            log_density = _log_normalized(density[None] + steps[:, None, None] * density_step[None], axis=2)
            found[column] = np.sum([
                _moving_line_sum(
                    log_density[:, class_position], scales[rows], slopes[rows], steps, prior.log_variance_grid, cavity.precision[rows], cavity.shift[rows],
                    working_bytes, None if start is None else start[np.ix_(rows, [0, 1, 2, 3 + column])].T,
                )
                for class_position, rows in enumerate(prior.class_rows)
            ], axis=0)
        return found

    return values


def _looked_up_lines(
    prior: ScaleMixturePrior, table: LookedUpRecords, start: LookedUpMoves | None, origin: F64Array, directions: F64Array
) -> _DataLines:
    """``_DataLines`` with every step of every line a place in the records' table. Without an anchor's ``start`` the sums over the moves are zero."""
    density, scale_origin = _density_and_scale(prior, origin)
    along = [_density_and_scale(prior, direction) for direction in directions.T]
    if start is not None:
        assert prior.anchor is not None
        steps_z = prior.coefficient_map @ directions
        first = start.first_moves(np.column_stack([prior.coefficient_map @ origin - prior.anchor.center, steps_z]))

    def values(requests: dict[int, F64Array]) -> dict[int, F64Array]:
        ends = np.cumsum([0] + [steps.shape[0] for steps in requests.values()])
        out = np.zeros((_LINE_ROWS, ends[-1]))
        log_densities = [_log_normalized(density[None] + steps[:, None, None] * along[column][0][None], axis=2) for column, steps in requests.items()]
        thetas = [scale_origin[None] + steps[:, None] * along[column][1][None] for column, steps in requests.items()]
        if start is not None:
            for at, column in enumerate(requests):
                out[:, ends[at] : ends[at + 1]] = start.along(log_densities[at], thetas[at], np.ascontiguousarray(first[:, [0, 1 + column]]))
        elif ends[-1]:
            out[0] = table.values(np.concatenate(log_densities), np.concatenate(thetas))[0]
        return {column: out[:, ends[at] : ends[at + 1]] for at, column in enumerate(requests)}

    return values


def _data_lines(prior: ScaleMixturePrior, origin: F64Array, directions: F64Array, cavity: Cavity, working_bytes: int) -> _DataLines:
    own, held = _own_lines(prior, origin, directions, cavity, working_bytes), cavity.linked
    if held is None:
        return own

    def values(requests: dict[int, F64Array]) -> dict[int, F64Array]:
        found = own(requests)
        for column, steps in requests.items():
            found[column][0] += np.array([linked_trial.value(prior, origin + step * directions[:, column], held) for step in steps])
        return found

    return values


def _own_lines(prior: ScaleMixturePrior, origin: F64Array, directions: F64Array, cavity: Cavity, working_bytes: int) -> _DataLines:
    start = None if prior.anchor is None else prior.anchor.start()
    looked_up = start if isinstance(start, LookedUpMoves) else None
    table = looked_up.table if looked_up is not None else _looked_up(prior, origin, cavity) if start is None else None
    if table is not None:
        return _looked_up_lines(prior, table, looked_up, origin, directions)
    return (_moving_lines if prior.scale_size else _fixed_lines)(prior, origin, directions, cavity, working_bytes)


def _lines(
    prior: ScaleMixturePrior, log_smoothing: F64Array, origin: F64Array, directions: F64Array, cavity: Cavity, working_bytes: int,
) -> Callable[[dict[int, F64Array]], dict[int, F64Array]]:
    """The penalized objective along each direction b (a column), as a function of each one's steps t: every call one pass over
    the variants for all the directions' steps it is given. z = M x is affine in t, so every step's class log densities and
    log scales follow from those of x and b, and P, c and a_1 (``_response``) are exactly quadratic in t."""
    penalty, penalty_gradient = _penalty_value(prior, log_smoothing, origin)
    penalty_line = penalty, penalty_gradient @ directions, 0.5 * np.sum(directions * (_penalty_matrix(prior, log_smoothing) @ directions), axis=0)
    data = _data_lines(prior, origin, directions, cavity, working_bytes)
    anchor = prior.anchor
    if anchor is not None:
        response, by_response, first_moves, by_first_moves, rounding = anchor.quadratics(origin)
        response_line = response, by_response @ directions, np.sum(directions * (anchor.matrix @ directions), axis=0)
        steps_z = prior.coefficient_map @ directions
        first_line = first_moves, by_first_moves @ directions, np.sum(steps_z * (anchor.start().metric @ steps_z), axis=0)

    def values(requests: dict[int, F64Array]) -> dict[int, F64Array]:
        found = {}
        for column, (log_normalizers, against_start, against_own, to_x, on, alone) in data(requests).items():
            steps = requests[column]

            def along(line: tuple[float, F64Array, F64Array]) -> F64Array:
                return line[0] + steps * line[1][column] + np.square(steps) * line[2][column]

            found[column] = log_normalizers - along(penalty_line)
            if anchor is not None:
                moves = _Moves(along(response_line), along(first_line), against_start, against_own, to_x + steps * on, alone)
                found[column] -= _loss(moves, anchor.correction.ratio, rounding).value
        return found

    return values


def _line_log_integrals(
    prior: ScaleMixturePrior, log_smoothing: F64Array, origin: F64Array, directions: F64Array, value: float, cavity: Cavity, working_bytes: int, share: float
) -> tuple[F64Array, F64Array, list[tuple[F64Array, F64Array]]]:
    """For each standardized direction b (a column, unit curvature at the maximum x): the log of the line integral
    of exp(F - P - value) over its Laplace term sqrt(2 pi), each to ``share`` in its log,
    and the error it reached.

    Most of these lines are close to the unit Gaussian exp(-t^2 / 2), whose integral is known, so only the integrand's
    difference from it is integrated, and the error to settle is the difference's. Returned with them, per direction: the
    nodes t its integral settled on and, over them, Kronrod's weights and the embedded Gauss rule's (two rows). The first round is judged on both
    half-lines at once, whose nodes are the same. It assumes that the integrand at t plus that at -t, in which a line's
    skew cancels, is monotone between two nodes, and so is its ratio to the Gaussian: each bounds the integral over the
    cell between them, by the cell's width and by the Gaussian's mass in it, and the tighter bound counts (the ratio's is
    useless in the outermost cell, from 38 to 233, where a skew of .001 makes it exp(2000)). A cliff in a cell shows
    wherever in the cell it is, where the rule's own estimate can vanish by accident (at 30 nodes it missed .057 nats at
    two cliffs [sim-only]); so a first round that fails settles no interval by that estimate either. A second hill that
    lies wholly between two nodes breaks the assumption unseen: one of width .2 at 5.25, a sixth of the integral, is missed.

    QUADPACK's rule for a half-infinite range on each half-line, vectorized: QAGI maps t in [0, inf) onto u in (0, 1]
    by t = (1 - u) / u (and t in (-inf, 0] by its mirror), and each interval takes QK15I's 15-point Kronrod rule with
    its embedded 7-point Gauss rule and QUADPACK's own error estimate (Piessens et al. 1983). Every round evaluates the
    nodes of every open interval of every direction in one pass over the variants (``_lines``), subdivides the
    intervals whose error is over their share of the target by width, and stops a direction once its errors sum to
    ``share`` of its integral (or to half of double precision when rounding is what stops it). It raises when an
    interval can no longer be halved, as QUADPACK reports a failure. (QUADPACK's epsilon extrapolation is not used:
    the integrands are analytic, and subdivision alone meets the tolerance.)

    Along some directions the integrand falls off a cliff: the class density's mass switches between nodes
    within a small step, and V drops by up to 4.5e5 nats past it on one side [real, ENSG00000204859.13]. Inside an
    interval holding the cliff the rule cannot resolve it: QUADPACK's estimate saturates at the interval's absolute
    deviation, which only halves with the interval, so bisection zoomed in over 8-12 rounds per cliff while the
    integral was already within 1e-5 shares of its value. So an unsettled interval is cut at its midpoint and, where
    its estimate is saturated, also at the two adjacent nodes between which the integrand changes most (the rule's
    own bracket of the cliff, a fifteenth of the interval or less): every piece is at most half the interval, as in
    bisection, and the cliff's bracket shrinks by the node spacing per round. The half-lines are integrated apart
    (each QAGI's inf = 1 case), so zooming in on one side's cliff does not evaluate the other side's nodes.

    Fixed Gauss-Hermite rules cannot certify these integrals: at such a cliff consecutive rules agree to the share at
    values up to 560 shares from the integral, in over a tenth of the cases [sim-only].
    """
    count = directions.shape[1]
    if not count:
        return np.zeros(0), np.zeros(0), []
    lines = _lines(prior, log_smoothing, origin, directions, cavity, working_bytes)
    tolerance = max(share, _HALF_PRECISION)
    nodes = np.concatenate([-_KRONROD_NODES[:-1], _KRONROD_NODES[::-1]])
    kronrod = np.concatenate([_KRONROD_WEIGHTS[:-1], _KRONROD_WEIGHTS[::-1]])
    gauss = np.concatenate([_GAUSS_WEIGHTS[:-1], _GAUSS_WEIGHTS[::-1]])
    # Per direction: the open intervals' ends in u and the half-line each is on (+1: t >= 0, -1: t <= 0). The two
    # half-lines' u ranges have total width 2, which an interval's share of the target is taken of.
    intervals = [(np.zeros(2), np.ones(2), np.array([1.0, -1.0])) for _column in range(count)]
    done_value, done_error = np.full(count, _GAUSSIAN_INTEGRAL), np.zeros(count)
    logs, reached = np.full(count, np.nan), np.zeros(count)
    settled_rules: list[list[tuple[F64Array, F64Array]]] = [[] for _column in range(count)]
    open_, first_round = list(range(count)), True
    while open_:
        points_of, steps_of = {}, {}
        for column in open_:
            lows, highs, signs = intervals[column]
            centres, halves = 0.5 * (lows + highs), 0.5 * (highs - lows)
            points_of[column] = centres[:, None] + halves[:, None] * nodes[None, :]
            steps_of[column] = (signs[:, None] * (1.0 - points_of[column]) / points_of[column]).ravel()
        evaluated = lines({column: steps_of[column] for column in open_})
        still_open = []
        for column in open_:
            lows, highs, signs = intervals[column]
            halves = 0.5 * (highs - lows)
            points = points_of[column]
            with np.errstate(over="ignore", invalid="ignore"):
                whole = np.exp(evaluated[column] - value).reshape(points.shape) / np.square(points)
                folded = whole - np.exp(-0.5 * np.square(steps_of[column])).reshape(points.shape) / np.square(points)
                kronrod_value = folded @ kronrod
                gauss_value = folded @ gauss
                # QUADPACK's error estimate (dqk15i): |K - G| scaled against the integrand's mean absolute deviation.
                deviation = np.abs(folded - 0.5 * kronrod_value[:, None]) @ kronrod
                error = np.abs(kronrod_value - gauss_value) * halves
                scale = deviation * halves
                ratio = np.where(scale > 0.0, np.minimum(1.0, (_QUADPACK_ERROR_SCALE * error / np.where(scale > 0.0, scale, 1.0)) ** _QUADPACK_ERROR_POWER), 1.0)
                saturated = (scale > 0.0) & (ratio >= 1.0)
                error = np.where((scale > 0.0) & (error > 0.0), scale * ratio, error)
                error = np.maximum(error, _QUADPACK_RELATIVE_FLOOR * whole @ kronrod * halves)
                estimates = kronrod_value * halves
                total = done_value[column] + float(np.sum(estimates))
                total_error = done_error[column] + float(np.sum(error))
            if not np.isfinite(total + total_error):
                # The objective along this line rises past the maximum's value by more than double precision holds, at
                # a node or in the nodes' sum: x is not its maximum along it (an anchored model's indefinite C at a
                # freed weight), and subdivision would take a nan error for "unsettled" without end.
                raise FloatingPointError("the exact integral along a direction is not finite: the objective rises past its value at x")
            if first_round:
                with np.errstate(over="ignore", invalid="ignore"):
                    heights = (evaluated[column] - value).reshape(points.shape)
                    log_ratios = heights + 0.5 * np.square(_FIRST_STEPS)
                    far = np.exp(log_ratios + _FIRST_LOG_MASSES).sum(axis=0)
                    near = np.append(np.exp(log_ratios[:, 1:] + _FIRST_LOG_MASSES[:-1]).sum(axis=0), 2.0 * np.exp(_FIRST_LOG_MASSES[-1]))
                    sums = np.append(np.exp(heights).sum(axis=0), 2.0)
                    far_height, near_height = (_FIRST_WIDTHS * ends / _GAUSSIAN_INTEGRAL for ends in (sums[:-1], sums[1:]))
                    # Also where the ratio's bound is not a number.
                    by_height = ~(np.abs(far - near) <= np.abs(far_height - near_height))
                    far, near = np.where(by_height, far_height, far), np.where(by_height, near_height, near)
                    total_error = abs(total - 0.5 * _GAUSSIAN_INTEGRAL * float(np.sum(far + near))) + 0.5 * _GAUSSIAN_INTEGRAL * float(np.sum(np.abs(far - near)))
            target = tolerance * total
            node_weights = (halves[:, None] / np.square(points))[None] * np.stack([kronrod, gauss])[:, None, :]
            node_steps = steps_of[column].reshape(points.shape)
            if total_error <= target:
                settled_rules[column].append((node_steps.ravel(), node_weights.reshape(2, -1)))
                logs[column], reached[column] = float(np.log(total) - 0.5 * np.log(2.0 * np.pi)), total_error / total
                continue
            settled = (error <= 0.5 * target * (highs - lows)) & (not first_round)
            if np.all(settled):
                # Every open interval is within its share, yet the sum is over the target: the intervals settled in
                # earlier rounds were held to an earlier, larger total (resolving a cliff lowers it), and their errors
                # take more than the open intervals leave. Refining the open intervals is the only slack left, and
                # none is left where the settled errors alone reach the target [sim-only, grid-window common_sv
                # n10000 replicate 6, where nothing was left to subdivide].
                if done_error[column] >= target:
                    raise FloatingPointError("the exact integral along a direction did not converge: intervals settled against an earlier total exceed its target")
                settled[:] = False
            done_value[column] += float(np.sum(estimates[settled]))
            done_error[column] += float(np.sum(error[settled]))
            settled_rules[column].append((node_steps[settled].ravel(), node_weights[:, settled].reshape(2, -1)))
            if np.any((highs[~settled] - lows[~settled]) <= _EPSILON * np.maximum(highs[~settled], _EPSILON)):
                raise FloatingPointError("the exact integral along a direction did not converge: an interval cannot be halved further")
            pieces_low, pieces_high, pieces_sign = [], [], []
            for index in np.flatnonzero(~settled):
                cuts = [lows[index], 0.5 * (lows[index] + highs[index]), highs[index]]
                if saturated[index]:
                    jump = int(np.argmax(np.abs(np.diff(folded[index]))))
                    cuts += [points[index, jump], points[index, jump + 1]]
                cuts = np.unique(np.asarray(cuts))
                pieces_low.append(cuts[:-1])
                pieces_high.append(cuts[1:])
                pieces_sign.append(np.full(cuts.shape[0] - 1, signs[index]))
            intervals[column] = (np.concatenate(pieces_low), np.concatenate(pieces_high), np.concatenate(pieces_sign))
            if 2 * intervals[column][0].shape[0] * nodes.shape[0] * prior.density_size * np.dtype(np.float64).itemsize > HOST_PIECE_BYTES:
                # ``_lines`` holds every step's class log densities at once (C x K each, the raw and the normalized). The
                # next round's would be more than one piece, thousands of open intervals: subdivision alone would grow
                # them without end.
                raise FloatingPointError("the exact integral along a direction did not converge within the steps that one piece holds")
            still_open.append(column)
        open_, first_round = still_open, False
    return logs, reached, [(np.concatenate([steps for steps, _ in rule]), np.concatenate([rows for _, rows in rule], axis=1)) for rule in settled_rules]
