"""``device_sweep.PanelSweeps``' kernels in NumPy: what a card's are held against, and what stands in for them where the tests have none."""
from __future__ import annotations

from typing import Any

import numpy as np

from sv_pgs.device_sweep import PANEL
from sv_pgs.mean_field import law_moments, node_terms
from sv_pgs.memory_broker import HOST


class PlainPanelKernels:
    checking = 0

    def threads(self, sample_count: int) -> int:
        return sample_count

    def pool(self, _device_id: int) -> str:
        return HOST

    def codes(self, tile: Any) -> Any:
        return tile.host_codes

    def node_terms(self, *, log_scale, squares, classes, log_density, grid, noise, first, width, conditional, base) -> None:
        members, nodes = slice(first, first + width), grid.shape[-1]
        densities = classes[members, None] + log_density.shape[1] * np.arange(noise.shape[0])
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            omega = squares[members] / noise
        node_terms(
            log_scale[members].ravel(), grid.reshape(-1, nodes), omega.ravel(), densities.ravel(), log_density.reshape(-1, nodes),
            base[:width].reshape(-1, nodes), conditional[:width].reshape(-1, nodes),
        )

    def panel_step(self, device, state, codes, residuals, applied, projected, panel_first, grams, couplings) -> None:
        """A model at a time, so that each has the same bits whichever others there are."""

        def columns(first: int, width: int) -> np.ndarray:
            return codes.columns(device.rows[first : first + width]) * device.signs[first : first + width]

        moving, coming = (columns(*panel) if panel[1] else None for panel in (applied, projected))
        first, width = projected
        for model in range(residuals.shape[0]):
            mask, residual, steps, noise = state.masks[model], residuals[model], state.steps[model], state.noise[model]
            if moving is not None:
                residual -= mask * (moving @ steps[: applied[1]] - device.covariates @ state.covariate_steps[model])
            if coming is None:
                continue
            products, count = coming.T @ (mask * residual), state.node_counts[model]
            gram, coupling, weights = grams[panel_first // PANEL, model], couplings[panel_first // PANEL, model], np.empty(count)
            steps[:] = 0.0
            for member in range(width):
                at, row = (first + member, model), panel_first + member
                held, square = state.mean[at], state.squares[at]
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    h = (products[member] + square * held) / noise
                    log_normalizer, mean, variance, third, fourth = law_moments(h, state.base[row, model, :count], state.conditional[row, model, :count], weights)
                    pull, shrink = h * mean, 0.5 * square / noise * (mean * mean + variance)
                    state.pieces[at] = pull - shrink - log_normalizer, square * variance, abs(pull) + shrink + abs(log_normalizer)
                    steps[member] = mean - held
                    products[member + 1 :] -= gram[member, member + 1 : width] * steps[member]
                state.mean[at], state.variance[at], state.shift[at], state.third[at], state.fourth[at] = mean, variance, h, third, fourth
            state.covariate_steps[model] = coupling[:, :width] @ steps[:width]

    def node_moments(self, **_arrays: Any) -> None:
        """Nothing: ``panel_step`` leaves the moments."""

    def piece_grams(self, tile: Any, rows: np.ndarray, signs: np.ndarray, covariates: np.ndarray, metrics: Any, _columns: int) -> list[np.ndarray]:
        built, columns = [], tile.host_codes.columns(rows) * signs
        for mask, factor in metrics:
            grams, masked = np.zeros((-(-rows.shape[0] // PANEL), PANEL, PANEL)), columns * mask[:, None]
            spans = masked.T @ (covariates * mask[:, None]) @ factor
            for panel, gram in enumerate(grams):
                own = slice(panel * PANEL, (panel + 1) * PANEL)
                width = spans[own].shape[0]
                gram[:width, :width] = masked[:, own].T @ masked[:, own] - spans[own] @ spans[own].T
            built.append(grams)
        return built
