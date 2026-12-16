"""The device sweep's kernels (``device_sweep._SOURCE``) in numpy, operation for operation where numpy allows (no fused
multiply-adds, its own order within the node and sample sums), with the same layouts, the same blocks of ``threads``
samples and the same partial sums: the reference the CUDA kernels are checked against, and ``PanelSweeps``' on the host."""
from __future__ import annotations

import numpy as np

from sv_pgs.device_sweep import PANEL


def _tilted(conditional: np.ndarray, base: np.ndarray, shift: float) -> tuple[float, np.ndarray]:
    log_weight = base + 0.5 * shift * shift * conditional
    peak = np.max(log_weight)
    return peak, np.exp(log_weight - peak)


class HostPanelKernels:
    def __init__(self, threads: int) -> None:
        self._threads = int(threads)

    def threads(self, sample_count: int) -> int:
        return self._threads

    def node_terms(self, *, log_scale, squares, classes, log_density, grid, noise, first, width, conditional, base) -> None:
        rows = slice(first, first + width)
        omega = (squares[rows] / noise[None, :])[:, :, None]
        log_variance = log_scale[rows][:, :, None] + grid[None, None, :]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            variance = np.exp(log_variance)
            ratio = variance * omega
            density = log_density[np.arange(noise.shape[0])[None, :], classes[rows][:, None], :]
            overflow = np.isinf(ratio)
            conditional[:width] = np.where(overflow, 1.0 / omega, np.where(variance > 0.0, 1.0 / (1.0 / variance + omega), 0.0))
            base[:width] = np.where(overflow, density - 0.5 * (log_variance + np.log(omega)), density - 0.5 * np.log1p(ratio))

    def panel_step(self, device, state, codes, residuals, applied, projected, panel_first, grams, couplings) -> None:
        codes, code_means, code_scales = codes
        rows, signs, covariates, masks, steps, covariate_steps = device.rows, device.signs, device.covariates_t, state.masks, state.steps, state.covariate_steps
        partials, partial_totals, squares, noise, mean, shift = state.partials, state.partial_totals, state.squares, state.noise, state.mean, state.shift
        (applied, applied_width), (projected, projected_width) = applied, projected
        models, count = residuals.shape
        blocks, threads, panel = state.blocks, state.threads, panel_first // PANEL
        if applied_width:
            members = slice(applied, applied + applied_width)
            for model in range(models):
                scaled_steps = signs[members] * steps[model, :applied_width] / code_scales[rows[members]]
                moved, covariate = np.zeros(count), np.zeros(count)
                for row, scaled_step in zip(rows[members], scaled_steps):
                    moved += scaled_step * (codes[row, :count].astype(np.float64) - code_means[row])
                for index in range(covariates.shape[0]):
                    covariate += covariates[index] * covariate_steps[model, index]
                residuals[model] -= moved * masks[model] - covariate * masks[model]
        if not projected_width:
            return
        members = slice(projected, projected + projected_width)
        code_rows = rows[members]
        for model in range(models):
            weighted = masks[model] * residuals[model]
            for block in range(blocks):
                samples = slice(block * threads, min((block + 1) * threads, count))
                partials[model, block, :projected_width] = codes[code_rows, samples].astype(np.float64) @ weighted[samples]
                partial_totals[model, block] = np.sum(weighted[samples])
            product = np.sum(partials[model, :blocks, :projected_width], axis=0)
            c = signs[members] * (product - code_means[code_rows] * np.sum(partial_totals[model, :blocks])) / code_scales[code_rows]
            for member in range(projected_width):
                at = projected + member
                held = state.conditional[panel_first + member, model]
                h = (c[member] + squares[at, model] * mean[at, model]) / noise[model]
                _peak, weight = _tilted(held, state.base[panel_first + member, model], h)
                new_mean = np.sum(weight * h * held) / np.sum(weight)
                steps[model, member] = new_mean - mean[at, model]
                mean[at, model], shift[at, model] = new_mean, h
                c = c - grams[panel, model, :projected_width, member] * steps[model, member]
            covariate_steps[model] = couplings[panel, model, :, :projected_width] @ steps[model, :projected_width]

    def node_moments(self, *, conditional, base, squares, noise, first, width, mean, shift, variance, third, fourth, pieces) -> None:
        for member in range(width):
            for model in range(noise.shape[0]):
                at = first + member, model
                held, h = conditional[member, model], shift[at]
                peak, weight = _tilted(held, base[member, model], h)
                normalized = weight / np.sum(weight)
                offset = h * held - mean[at]
                square = offset * offset
                variance[at] = np.sum(normalized * (held + square))
                third[at] = np.sum(normalized * (square * offset + 3.0 * held * offset))
                fourth[at] = np.sum(normalized * (square * square + 6.0 * held * square + 3.0 * held * held))
                log_normalizer = peak + np.log(np.sum(weight))
                pull = h * mean[at]
                shrink = 0.5 * squares[at] / noise[model] * (mean[at] * mean[at] + variance[at])
                pieces[at] = pull - shrink - log_normalizer, squares[at] * variance[at], abs(pull) + shrink + abs(log_normalizer)
