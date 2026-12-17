"""The mean-field sweep's kernels on the host's cores (``device_sweep.PanelSweeps``): every model's panel on the int8 codes where
they lie.

The samples are taken in blocks of a size set by a core's second-level cache, never by the number of threads, and the blocks'
sums are added in one order, so a sweep is the same to the bit on any number of threads. Up to ``_FEW`` models go straight from the
codes, each the same to the bit whichever share its sweep; more go as matrix products, each the same but for rounding. No kernel raises for a value: a model
whose sums overflow or divide by zero gets infinities or NaN in its own totals, and the models swept with it are untouched.
"""
from __future__ import annotations

from typing import Any, Sequence

import numba
import numpy as np

from sv_pgs.device_sweep import PANEL
from sv_pgs.host_kernels import _FEW, _LINE, HostCodes, _add4, _block_side, _launch_blas, launch
from sv_pgs.mean_field import law_moments, node_terms
from sv_pgs.memory_broker import HOST


@numba.njit(nogil=True, cache=True, fastmath={"reassoc", "contract"})
def _project4(p, q, r, s, values):
    """Four variants' codes' products with ``values``."""
    a = b = c = d = 0.0
    for i in range(values.shape[0]):
        value = values[i]
        a += np.float64(p[i]) * value
        b += np.float64(q[i]) * value
        c += np.float64(r[i]) * value
        d += np.float64(s[i]) * value
    return a, b, c, d


@numba.njit(nogil=True, cache=True)
def _read(codes, out):
    for i in range(out.shape[0]):
        out[i] = np.float64(codes[i])


@numba.njit(nogil=True, cache=True)
def _add(step, values, out):
    for i in range(out.shape[0]):
        out[i] += step * values[i]


@numba.njit(nogil=True, cache=True, fastmath={"reassoc", "contract"})
def _weigh(mask, values, out):
    """out = mask values, and its sum."""
    total = 0.0
    for i in range(out.shape[0]):
        out[i] = mask[i] * values[i]
        total += out[i]
    return total


@numba.njit(nogil=True, cache=True, error_model="numpy")
def _update(
    means, scales, rows, signs, first, model, panel_first, partials, totals, gram, coupling, noise, squares, base, conditional, steps, covariate_steps,
    mean, variance, shift, third, fourth, pieces,
):
    """One model's panel, its members ``rows`` in order: each one's law given the members before it, its moments and ELBO pieces
    (``device_sweep.PIECE_COLUMNS``), then the steps of the covariates."""
    width, total = rows.shape[0], 0.0
    products, weights = np.zeros(width), np.empty(base.shape[2])
    for block in range(totals.shape[0]):
        total += totals[block]
        for member in range(width):
            products[member] += partials[block, member]
    for member in range(width):
        products[member] = signs[member] * (products[member] - means[rows[member]] * total) / scales[rows[member]]
    for member in range(width):
        at, held = first + member, mean[first + member]
        h = (products[member] + squares[at] * held) / noise
        log_normalizer, m, v, third[at], fourth[at] = law_moments(h, base[panel_first + member, model], conditional[panel_first + member, model], weights)
        mean[at], variance[at], shift[at], steps[member] = m, v, h, m - held
        for later in range(member + 1, width):
            products[later] -= gram[member, later] * steps[member]
        pull, shrink = h * m, 0.5 * squares[at] / noise * (m * m + v)
        pieces[at, 0], pieces[at, 1], pieces[at, 2] = pull - shrink - log_normalizer, squares[at] * v, abs(pull) + shrink + abs(log_normalizer)
    for index in range(coupling.shape[0]):
        covariate_steps[index] = 0.0
        for member in range(width):
            covariate_steps[index] += coupling[index, member] * steps[member]


@numba.njit(nogil=True, cache=True)
def _few_models(codes, place, moving, coming, scaled, centre, covariate_steps, covariates, low, high, masks, residuals, partials, totals):
    """``_panel_step`` on the samples from ``low`` to ``high``, four members at a time straight from their codes: past the panel's end
    the last one's again, with a step of 0 or their products unread."""
    line, last_moving, last_coming = np.empty(high - low), moving.shape[0] - 1, coming.shape[0] - 1
    for model in range(residuals.shape[0]):
        mask, residual, step = masks[model], residuals[model], scaled[model]
        if moving.shape[0]:
            line[:] = -centre[model]
            for four in range(0, moving.shape[0], _FEW):
                p, q = codes[place[moving[four]], low:high], codes[place[moving[min(four + 1, last_moving)]], low:high]
                r, s = codes[place[moving[min(four + 2, last_moving)]], low:high], codes[place[moving[min(four + 3, last_moving)]], low:high]
                _add4(line, p, q, r, s, step[four], step[four + 1], step[four + 2], step[four + 3], 0.0)
            for index in range(covariates.shape[0]):
                _add(-covariate_steps[model, index], covariates[index], line)
            for i in range(high - low):
                residual[i] -= mask[i] * line[i]
        if coming.shape[0]:
            totals[model] = _weigh(mask, residual, line)
            for four in range(0, coming.shape[0], _FEW):
                p, q = codes[place[coming[four]], low:high], codes[place[coming[min(four + 1, last_coming)]], low:high]
                r, s = codes[place[coming[min(four + 2, last_coming)]], low:high], codes[place[coming[min(four + 3, last_coming)]], low:high]
                products = _project4(p, q, r, s, line)
                for member in range(four, min(four + _FEW, coming.shape[0])):
                    partials[model, member] = products[member - four]


@numba.njit(nogil=True, cache=True)
def _many_models(codes, place, moving, coming, scaled, centre, covariate_steps, covariates, low, high, masks, residuals, partials, totals):
    """The same as two matrix products, for which the codes are converted once for all models."""
    models, width, own = residuals.shape[0], high - low, covariates.shape[0]
    held, lines = np.empty((max(moving.shape[0] + own, coming.shape[0]), width)), np.empty((models, width))
    if moving.shape[0]:
        for member in range(moving.shape[0]):
            _read(codes[place[moving[member]], low:high], held[member])
        for index in range(own):
            held[moving.shape[0] + index] = covariates[index]
        steps = np.empty((models, moving.shape[0] + own))
        steps[:, : moving.shape[0]] = scaled[:, : moving.shape[0]]
        steps[:, moving.shape[0] :] = -covariate_steps
        np.dot(steps, held[: steps.shape[1]], lines)
        for model in range(models):
            mask, residual, line = masks[model], residuals[model], lines[model]
            for i in range(width):
                residual[i] -= mask[i] * (line[i] - centre[model])
    if coming.shape[0]:
        for member in range(coming.shape[0]):
            _read(codes[place[coming[member]], low:high], held[member])
        for model in range(models):
            totals[model] = _weigh(masks[model], residuals[model], lines[model])
        partials[:, : coming.shape[0]] = np.dot(lines, held[: coming.shape[0]].T)


@numba.njit(parallel=True, nogil=True, cache=True, error_model="numpy")
def _panel_step(
    codes, place, means, scales, rows, signs, applied, projected, panel_first, size, covariates, masks, residuals, partials, totals, grams, couplings,
    noise, squares, base, conditional, steps, covariate_steps, mean, variance, shift, third, fourth, pieces,
):
    """Per model, r -= M (X d - C a) for the steps d of the members ``applied`` and a of the covariates, and then the members
    ``projected`` updated in order (``_update``) from their products with M r; each of the two is (its first position, its width)."""
    models, samples = residuals.shape
    moving, coming = rows[applied[0] : applied[0] + applied[1]], rows[projected[0] : projected[0] + projected[1]]
    scaled, centre = np.zeros((models, PANEL)), np.zeros(models)
    for model in range(models):
        for member in range(moving.shape[0]):
            scaled[model, member] = signs[applied[0] + member] * steps[model, member] / scales[moving[member]]
            centre[model] += scaled[model, member] * means[moving[member]]
    for task in numba.prange(partials.shape[1]):
        block = np.int64(task)
        low = block * size
        high = min(low + size, samples)
        if models <= _FEW:
            _few_models(
                codes, place, moving, coming, scaled, centre, covariate_steps, covariates[:, low:high], low, high, masks[:, low:high], residuals[:, low:high],
                partials[:, block], totals[:, block],
            )
        else:
            _many_models(
                codes, place, moving, coming, scaled, centre, covariate_steps, covariates[:, low:high], low, high, masks[:, low:high], residuals[:, low:high],
                partials[:, block], totals[:, block],
            )
    if coming.shape[0]:
        panel, last = panel_first // PANEL, projected[0] + projected[1]
        for one in numba.prange(models):
            model = np.int64(one)
            _update(
                means, scales, coming, signs[projected[0] : last], projected[0], model, panel_first, partials[model], totals[model], grams[panel, model],
                couplings[panel, model], noise[model], squares[:, model], base, conditional, steps[model], covariate_steps[model],
                mean[:, model], variance[:, model], shift[:, model], third[:, model], fourth[:, model], pieces[:, model],
            )


@numba.njit(parallel=True, nogil=True, cache=True, error_model="numpy")
def _panel_grams(codes, place, means, scales, rows, signs, masks, covariates, factors, size, grams, couplings):
    """Per model, with W its squared mask and F its factor, and per panel P of the members ``rows``: X_P'W X_P - B B' in ``grams`` and
    F B' in ``couplings``, B = X_P'W C F. X_P'W X_P is linear in W: the products of every two of the panel's columns, formed once,
    times the models' weights."""
    (models, samples), own = masks.shape, covariates.shape[1]
    for task in numba.prange(grams.shape[1]):
        panel = np.int64(task)
        first = panel * PANEL
        width = min(PANEL, rows.shape[0] - first)
        pairs = width * (width + 1) // 2
        sums, cross = np.zeros((pairs, models)), np.zeros((width, models * own))
        columns, products, weights, weighted = np.empty(width * size), np.empty(pairs * size), np.empty(size * models), np.empty(size * models * own)
        for low in range(0, samples, size):
            held = min(size, samples - low)
            column, product = columns[: width * held].reshape((width, held)), products[: pairs * held].reshape((pairs, held))
            weight, weighted_covariates = weights[: held * models].reshape((held, models)), weighted[: held * models * own].reshape((held, models * own))
            for member in range(width):
                row = rows[first + member]
                values, out, mean, share = codes[place[row], low : low + held], column[member], means[row], signs[first + member] / scales[row]
                for i in range(held):
                    out[i] = (np.float64(values[i]) - mean) * share
            pair = 0
            for member in range(width):
                for other in range(member + 1):
                    left, right, both = column[member], column[other], product[pair]
                    for i in range(held):
                        both[i] = left[i] * right[i]
                    pair += 1
            for i in range(held):
                for model in range(models):
                    value = masks[model, low + i] * masks[model, low + i]
                    weight[i, model] = value
                    for index in range(own):
                        weighted_covariates[i, model * own + index] = value * covariates[low + i, index]
            sums += np.dot(product, weight)
            cross += np.dot(column, weighted_covariates)
        for model in range(models):
            whitened = np.dot(np.ascontiguousarray(cross[:, model * own : (model + 1) * own]), factors[model])
            spans, pair = np.dot(whitened, whitened.T), 0
            for member in range(width):
                for other in range(member + 1):
                    grams[model, panel, member, other] = grams[model, panel, other, member] = sums[pair, model] - spans[member, other]
                    pair += 1
            couplings[model, panel, :, :width] = np.dot(factors[model], whitened.T)


class CpuPanelKernels:
    """``PanelSweeps``' kernels on the host's cores."""

    checking = 0
    """No sweep is checked against dense columns: what the check is for is a card's compiler and memory."""

    def threads(self, sample_count: int) -> int:
        """A block's samples, whatever their number: two panels of float64 fill a core's second-level cache."""
        return max(1, _block_side() ** 2 // (2 * PANEL * _LINE)) * _LINE

    def pool(self, _device_id: int) -> str:
        """The memory pool a panel's Gram is charged to."""
        return HOST

    def codes(self, tile: Any) -> HostCodes:
        """A block's codes as ``panel_step`` takes them."""
        return tile.host_codes

    def node_terms(self, *, log_scale, squares, classes, log_density, grid, noise, first, width, conditional, base) -> None:
        """As ``CudaPanelKernels.node_terms``: each (member, model) is a row of ``mean_field.node_terms``, each (model, class) one of its densities."""
        members, nodes = slice(first, first + width), grid.shape[-1]
        densities = classes[members, None] + log_density.shape[1] * np.arange(noise.shape[0])
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            omega = squares[members] / noise
        launch(
            node_terms, log_scale[members].ravel(), grid.reshape(-1, nodes), omega.ravel(), densities.ravel(), log_density.reshape(-1, nodes),
            base[:width].reshape(-1, nodes), conditional[:width].reshape(-1, nodes),
        )

    def panel_step(self, device, state, codes, residuals, applied, projected, panel_first, grams, couplings) -> None:
        """As ``CudaPanelKernels.panel_step``, with every moment and ELBO piece of the members ``projected``."""
        (launch if residuals.shape[0] <= _FEW else _launch_blas)(
            _panel_step, codes.codes, codes.place, codes.means, codes.scales, device.rows, device.signs, applied, projected, panel_first, state.threads,
            device.covariates_t, state.masks, residuals, state.partials, state.partial_totals, grams, couplings, state.noise, state.squares, state.base,
            state.conditional, state.steps, state.covariate_steps, state.mean, state.variance, state.shift, state.third, state.fourth, state.pieces,
        )

    def node_moments(self, **_arrays: Any) -> None:
        """Nothing: ``panel_step`` leaves the moments."""

    def piece_grams(
        self, tile: Any, rows: np.ndarray, signs: np.ndarray, covariates: np.ndarray, metrics: Sequence[tuple], _columns: int,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """As ``device_sweep._piece_grams``, the codes read a block of samples at a time instead of some members: as many as let the
        products of a panel's columns fill half a core's second-level cache."""
        codes, models, panels = tile.host_codes, len(metrics), -(-rows.shape[0] // PANEL)
        grams, couplings = np.zeros((models, panels, PANEL, PANEL)), np.zeros((models, panels, covariates.shape[1], PANEL))
        _launch_blas(
            _panel_grams, codes.codes, codes.place, codes.means, codes.scales, rows, signs, np.stack([mask for mask, _factor in metrics]),
            np.ascontiguousarray(covariates), np.stack([factor for _mask, factor in metrics]), max(1, _block_side() ** 2 // (PANEL * (PANEL + 1)) // _LINE) * _LINE,
            grams, couplings,
        )
        return [(grams[model].copy(), couplings[model].copy()) for model in range(models)]
