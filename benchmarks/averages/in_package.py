"""``solvers.sampler`` on the package's own products: what an average by sampling costs inside a fit.

The chains stand beside each other as the models of ``piece_sweeps.PieceSweeps`` do. One product with a piece's genotypes gives every chain its
records' x_j'r; the sweeps inside the piece take the steps off by the piece's table of correlations; one product moves the residuals. So a read of the
genotypes costs what one sweep of as many models costs, and the residual is exact whatever the table rounds away.
A yes/no trait's people have weights, and stay at those of the fit. The records' own squares and x_j'r have them exactly. The table of correlations is that of all people alike: it differs from the
weighted one by about cv / sqrt(people) in each entry, cv the weights' coefficient of variation, and only for the steps inside a piece until its next product."""
from __future__ import annotations

import time
from dataclasses import fields, replace
from typing import Any

import numba
import numpy as np
from scipy import linalg

from sv_pgs.compiled import compiled
from sv_pgs.dual_solve import BlockWork
from sv_pgs.host_kernels import launch
from sv_pgs.piece_sweeps import _BY_MODEL, _KL, _MEAN, _SIZE, _UNIT, _VARIANCE, Part, PieceSweeps, _add_row, _law, _nodes

SWAP_LINK = 0.3


@compiled(nogil=True)
def _linked(table, least, bounds, partners):
    """Fills ``partners`` with the members linked to each one, one list after the other, and ``bounds``; how many there are, or would be."""
    found = 0
    for j in range(table.shape[0]):
        bounds[j] = found
        for i in range(table.shape[0]):
            if i != j and abs(np.int64(table[j, i])) > least:
                if found < partners.shape[0]:
                    partners[found] = i
                found += 1
    bounds[table.shape[0]] = found
    return found


@compiled(parallel=True, nogil=True, error_model="numpy")
def _draw(products, record, signs, table, partners, bounds, classes, squares, log_scale, log_density, grid, noise, sweeps, keys, effect, node, steps, sums):
    """``sweeps`` Gibbs sweeps of a piece in every chain, with swaps of linked members' effects after each: ``effect`` and ``node`` [chains, members] in place, the
    ``steps`` in all, and in ``sums`` [chains, 3, members] what the conditional means, the shifts and the conditional variances add up to."""
    count, nodes = record.shape[0], grid.shape[1]
    for one in numba.prange(effect.shape[0]):
        k = np.int64(one)
        np.random.seed(keys[k])
        scratch, moved, root = np.empty((count, 5, nodes)), np.zeros(count, dtype=np.float32), np.empty(count)
        for j in range(count):
            _nodes(squares[j] / noise, log_scale[j], log_density[classes[j]], grid[classes[j]], scratch[j])
            root[j] = signs[j] * np.sqrt(squares[j])
            steps[k, j] = effect[k, j]
        for _sweep in range(sweeps):
            for j in range(count):
                own, held = squares[j], effect[k, j]
                omega = own / noise
                h = (signs[j] * products[record[j], k] - root[j] * np.float64(moved[j]) + own * held) / noise
                _top, mean, variance = _law(h, omega, scratch[j])
                sums[k, 0, j] += mean
                sums[k, 1, j] += h
                sums[k, 2, j] += variance
                total = 0.0
                for at in range(nodes):
                    total += scratch[j, 3, at]
                reach, running, chosen = np.random.random() * total, scratch[j, 3, 0], 0
                while running < reach and chosen < nodes - 1:
                    chosen += 1
                    running += scratch[j, 3, chosen]
                spread = scratch[j, 1, chosen] / omega
                value = h * spread + np.sqrt(spread) * np.random.standard_normal()
                effect[k, j], node[k, j] = value, chosen
                _add_row(np.float32(root[j] * (value - held) * _UNIT), table[j], moved)
            for _proposal in range(count):
                j = np.random.randint(count)
                if bounds[j + 1] == bounds[j]:
                    continue
                i = partners[bounds[j] + np.random.randint(bounds[j + 1] - bounds[j])]
                link = root[i] * root[j] * table[j, i] * _UNIT
                sign = 1.0 if link > 0.0 else -1.0
                step_j, step_i = sign * effect[k, i] - effect[k, j], sign * effect[k, j] - effect[k, i]
                at_j = signs[j] * products[record[j], k] - root[j] * np.float64(moved[j])
                at_i = signs[i] * products[record[i], k] - root[i] * np.float64(moved[i])
                change = (step_j * at_j + step_i * at_i - 0.5 * (step_j**2 * squares[j] + step_i**2 * squares[i]) - step_i * step_j * link) / noise
                a, b = node[k, j], node[k, i]
                j_a, j_b = log_scale[j] + grid[classes[j], a], log_scale[j] + grid[classes[j], b]
                i_a, i_b = log_scale[i] + grid[classes[i], a], log_scale[i] + grid[classes[i], b]
                change += log_density[classes[j], b] + log_density[classes[i], a] - log_density[classes[j], a] - log_density[classes[i], b]
                change -= 0.5 * (j_b + i_a - j_a - i_b)
                change -= 0.5 * (effect[k, i]**2 * (np.exp(-j_b) - np.exp(-i_b)) + effect[k, j]**2 * (np.exp(-i_a) - np.exp(-j_a)))
                if np.log(np.random.random()) < change:
                    effect[k, j] += step_j
                    effect[k, i] += step_i
                    node[k, j], node[k, i] = b, a
                    _add_row(np.float32(root[j] * step_j * _UNIT), table[j], moved)
                    _add_row(np.float32(root[i] * step_i * _UNIT), table[i], moved)
        for j in range(count):
            steps[k, j] = effect[k, j] - steps[k, j]


class Chains(PieceSweeps):
    """Chains of one model from its fixed point, all on ``part``'s prior."""

    def __init__(self, source: Any, oracle: Any, part: Part, chains: int, inner: int, seed: int) -> None:
        many = {own.name: getattr(part, own.name) * chains if own.name in _BY_MODEL else np.repeat(getattr(part, own.name), chains, axis=0) for own in fields(Part)}
        many["held"] = tuple(held.copy() for held in many["held"])
        for held in many["held"]:
            held[[_KL, _SIZE, _VARIANCE]] = 0.0
        super().__init__(source, oracle.ties.group, oracle.sign, oracle.gaussian.adjusted.values, [Part(**many)])
        self.effect = np.stack([held[_MEAN] for held in self._models.held])
        self.node = np.zeros(self.effect.shape, dtype=np.int64)
        self.sums, self._inner, self._keys, self._partners = np.zeros((chains, 3, self.effect.shape[1])), inner, np.random.default_rng([seed, 3]), {}
        self.sweeps = 0

    def _links(self, number: int, table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if number not in self._partners:
            bounds, least = np.empty(table.shape[0] + 1, dtype=np.int64), int(SWAP_LINK / _UNIT)
            partners = np.empty(_linked(table, least, bounds, np.empty(0, dtype=np.int64)), dtype=np.int64)
            _linked(table, least, bounds, partners)
            self._partners[number] = partners, bounds
        return self._partners[number]

    def _sweep_piece(self, number: int, here: slice, genotypes: Any) -> None:
        state, models = self._models, np.arange(self.model_count)
        products = genotypes.codes.back(self._carried, self._sums)
        effect, node, sums = (np.ascontiguousarray(values[..., here]) for values in (self.effect, self.node, self.sums))
        steps = np.empty(effect.shape)
        launch(
            _draw, products, genotypes.record, self._signs[here], genotypes.table, *self._links(number, genotypes.table), state.classes[0][here], state.squares[0][here],
            state.log_scale[0][here], state.log_density[0], state.grid[0], float(self._noise[0]), self._inner, self._keys.integers(2**31, size=models.size), effect, node, steps, sums,
        )
        self.effect[..., here], self.node[..., here], self.sums[..., here] = effect, node, sums
        self._move_by(genotypes, here, models, steps)


class Corrected(PieceSweeps):
    """``solvers._corrected`` by pieces: the read of the genotypes that it takes. The model stands at the average of the conditional means."""

    shift: np.ndarray
    spread: np.ndarray
    found: np.ndarray

    def _sweep_piece(self, number: int, here: slice, genotypes: Any) -> None:
        state, noise, signs = self._models, float(self._noise[0]), self._signs[here]
        squares, mean = state.squares[0][here], state.held[0][_MEAN, here]
        omega, root = squares / noise, signs * np.sqrt(squares)
        gap = signs * genotypes.codes.back(self._carried, self._sums)[genotypes.record, 0] / noise - self.shift[here] + omega * mean
        widest = np.exp(-state.log_scale[0][here] - state.grid[0][state.classes[0][here]].max(axis=1))
        matrix = genotypes.table * (_UNIT / noise) * root[:, None] * root[None, :]
        matrix[np.diag_indices(mean.size)] = omega + np.maximum(1.0 / self.spread[here] - omega, widest)
        self.found[here] = mean + linalg.solve(matrix, gap, assume_a="pos", overwrite_a=True, check_finite=False)


def _one_read(source: Any, wanted: list[tuple[PieceSweeps, np.ndarray]]) -> BlockWork:
    for sweeps, noise in wanted:
        sweeps.begin(noise)

    def block(start: int, _stop: int, tile: Any, _shared: dict, _rows: dict) -> None:
        for sweeps, _noise in wanted:
            sweeps.step(start, tile)

    return BlockWork(block=block, answers=lambda: [sweeps.end() for sweeps, _noise in wanted], in_order=True)


def _corrected(main: Any, part: Part, noise: np.ndarray, mean: np.ndarray, shift: np.ndarray, spread: np.ndarray) -> np.ndarray:
    """[members], from the averages of the chains' conditional means, shifts and conditional variances in the pieces' order."""
    source, members = main.gaussian.source, np.empty(mean.size)
    members[main.pieces.members] = mean
    held = part.held[0].copy()
    held[_MEAN], held[[_KL, _SIZE, _VARIANCE]] = mean, 0.0
    residual = main.projected_targets[0] - main._image(members[:, None], 0)[:, 0]
    last = Corrected(source, main.ties.group, main.sign, main.gaussian.adjusted.values, [replace(part, held=(held,), residuals=residual[None, :])])
    last.shift, last.spread, last.found = shift, spread, np.empty(mean.size)
    source.together(_one_read, (last, noise))
    corrected = np.empty(mean.size)
    corrected[main.pieces.members] = last.found
    return corrected


def sampled(main: Any, hyperparameters: Any, chains: int, inner: int, burn: int, kept: int, seed: int) -> dict:
    """The corrected average of ``chains`` chains from ``main``'s fixed point, its only model's: ``mean`` [members] and what it took."""
    began, noise = time.perf_counter(), np.asarray(main.noise[:1], dtype=np.float64)
    part = main._part({0: hyperparameters})
    moving = Chains(main.gaussian.source, main, part, chains, inner, seed)
    for turn in range(burn + kept):
        if turn == burn:
            moving.sums[:] = 0.0
        main.gaussian.source.together(_one_read, (moving, np.repeat(noise, chains)))
    swept = time.perf_counter()
    mean, shift, spread = moving.sums.mean(axis=0) / (kept * inner)
    members = np.empty(mean.size)
    members[main.pieces.members] = mean
    corrected, ended = _corrected(main, part, noise, mean, shift, spread), time.perf_counter()
    return {"mean": corrected, "uncorrected": members, "seconds": ended - began, "reads": burn + kept, "sampling": swept - began, "correction": ended - swept}


class Trace:
    """Every read of ``chains`` chains by itself, summed over ``groups`` groups of them: which chains and which reads are enough can be asked afterwards."""

    def __init__(self, main: Any, hyperparameters: Any, chains: int, groups: int, inner: int, reads: int, seed: int) -> None:
        self._main, self._part, self._noise = main, main._part({0: hyperparameters}), np.asarray(main.noise[:1], dtype=np.float64)
        moving = Chains(main.gaussian.source, main, self._part, chains, inner, seed)
        self.chains, self.sums, self.seconds = chains, np.empty((reads, groups, *moving.sums.shape[1:]), dtype=np.float32), []
        for read in range(reads):
            began, moving.sums[:] = time.perf_counter(), 0.0
            main.gaussian.source.together(_one_read, (moving, np.repeat(self._noise, chains)))
            self.seconds.append(time.perf_counter() - began)
            self.sums[read] = moving.sums.reshape(groups, chains // groups, *moving.sums.shape[1:]).mean(axis=1) / inner

    def means(self, groups: slice, reads: slice) -> np.ndarray:
        """[members], the average of those groups over those reads."""
        members = np.empty(self.sums.shape[-1])
        members[self._main.pieces.members] = self.sums[reads, groups, 0].mean(axis=(0, 1), dtype=np.float64)
        return members

    def corrected(self, groups: slice, reads: slice) -> tuple[np.ndarray, float]:
        """The same with the correction, and its seconds."""
        began = time.perf_counter()
        return _corrected(self._main, self._part, self._noise, *self.sums[reads, groups].mean(axis=(0, 1), dtype=np.float64)), time.perf_counter() - began
