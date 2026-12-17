"""A measured trait's posterior given its learned prior, by sampling: the average of its effects and states of its chains.

Between linked records the posterior has many far modes, and any solution of a mean-field ascent is one of them. A Gibbs chain goes from one to the next: each effect in turn is drawn given all others,
its place on the prior's lattice first and then its value there, and linked records trade their effects (``_draw``). What is averaged are the means that each effect has given the others, which vary less than
the effects drawn. The chains start at the fit's fixed point, so a few reads bring them away from it (``BURN``), and each has a noise variance of its own, drawn given its residual after every read.

The chains stand beside each other as the models of ``piece_sweeps.PieceSweeps`` do. One product with a piece's genotypes gives every chain its records' x_j'r; the ``SWEEPS`` inside the piece take the steps
off by the piece's table of correlations; one product moves the residuals. So a read of the genotypes costs what one sweep of as many models costs, and the residuals are exact whatever the table rounds away.

A score's interval needs the effects together, linked ones above all, so the draws kept are whole states of the chains."""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import numba
import numpy as np

from sv_pgs._typing import F32Array, F64Array
from sv_pgs.compiled import compiled
from sv_pgs.dual_solve import BlockWork
from sv_pgs.host_kernels import launch
from sv_pgs.piece_sweeps import _BY_MODEL, _KL, _MEAN, _SIZE, _UNIT, _VARIANCE, Part, PieceSweeps, _add_row, _law, _nodes
from sv_pgs.progress import log

CHAINS, SWEEPS, BURN, READS = 32, 10, 2, 8
"""Chains, sweeps inside a piece at each read of the genotypes, the reads before anything is averaged and those after."""
SWAP_LINK = 0.3
"""Records of a piece with at least this correlation trade their effects."""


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
    """``sweeps`` Gibbs sweeps of a piece in every chain at its ``noise``, with swaps of linked members' effects after each: ``effect`` and ``node`` [chains, members] in place,
    the ``steps`` in all, and in ``sums`` [chains, 3, members] what the conditional means, the shifts and the conditional variances add up to. Which pair is to trade never depends on the effects, and a trade
    undoes itself, so the posterior's ratio alone decides."""
    count, nodes = record.shape[0], grid.shape[1]
    for one in numba.prange(effect.shape[0]):
        k = np.int64(one)
        np.random.seed(keys[k])
        scratch, moved, root = np.empty((count, 5, nodes)), np.zeros(count, dtype=np.float32), np.empty(count)
        for j in range(count):
            _nodes(squares[j] / noise[k], log_scale[j], log_density[classes[j]], grid[classes[j]], scratch[j])
            root[j] = signs[j] * np.sqrt(squares[j])
            steps[k, j] = effect[k, j]
        for _sweep in range(sweeps):
            for j in range(count):
                own, held = squares[j], effect[k, j]
                omega = own / noise[k]
                h = (signs[j] * products[record[j], k] - root[j] * np.float64(moved[j]) + own * held) / noise[k]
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
                change = (step_j * at_j + step_i * at_i - 0.5 * (step_j**2 * squares[j] + step_i**2 * squares[i]) - step_i * step_j * link) / noise[k]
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
    """Chains of one model from where it stands, all on ``part``'s prior, and since the last ``restart`` their sums in ``groups`` groups of them [groups, 3, members], a sweep's average over a group."""

    def __init__(self, source: Any, oracle: Any, part: Part, chains: int, groups: int, inner: int, seed: int) -> None:
        many = {own.name: getattr(part, own.name) * chains if own.name in _BY_MODEL else np.repeat(getattr(part, own.name), chains, axis=0) for own in fields(Part)}
        many["held"] = tuple(held.copy() for held in many["held"])
        for held in many["held"]:
            held[[_KL, _SIZE, _VARIANCE]] = 0.0
        super().__init__(source, oracle.ties.group, oracle.sign, oracle.gaussian.adjusted.values, [Part(**many)])
        self.effect = np.stack([held[_MEAN] for held in self._models.held])
        self.node = np.zeros(self.effect.shape, dtype=np.int16)
        self.sums, self.sweeps = np.zeros((groups, 3, self.effect.shape[1])), 0
        self._inner, self._keys = inner, np.random.default_rng([seed, 3])
        self._partners: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def restart(self) -> None:
        self.sums[:], self.sweeps = 0.0, 0

    def _links(self, number: int, table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if number not in self._partners:
            bounds, least = np.empty(table.shape[0] + 1, dtype=np.int64), int(SWAP_LINK / _UNIT)
            partners = np.empty(_linked(table, least, bounds, np.empty(0, dtype=np.int16)), dtype=np.int16)
            _linked(table, least, bounds, partners)
            self._partners[number] = partners, bounds
        return self._partners[number]

    def _sweep_piece(self, number: int, here: slice, genotypes: Any) -> None:
        state, models = self._models, np.arange(self.model_count)
        products = genotypes.codes.back(self._carried, self._sums)
        effect, node = (np.ascontiguousarray(values[:, here]) for values in (self.effect, self.node))
        steps, sums = np.empty(effect.shape), np.zeros((models.size, 3, effect.shape[1]))
        launch(
            _draw, products, genotypes.record, self._signs[here], genotypes.table, *self._links(number, genotypes.table), state.classes[0][here], state.squares[0][here],
            state.log_scale[0][here], state.log_density[0], state.grid[0], self._noise, self._inner, self._keys.integers(2**31, size=models.size), effect, node, steps, sums,
        )
        self.effect[:, here], self.node[:, here] = effect, node
        self.sums[..., here] += sums.reshape(len(self.sums), -1, *sums.shape[1:]).mean(axis=1)
        self._move_by(genotypes, here, models, steps)

    def end(self) -> tuple[np.ndarray, np.ndarray]:
        self.sweeps += self._inner
        return super().end()


def one_read(source: Any, wanted: list[tuple[PieceSweeps, np.ndarray]]) -> BlockWork:
    """A sweep of each of ``wanted`` at its noise, all in one read of the genotypes."""
    for sweeps, noise in wanted:
        sweeps.begin(noise)

    def block(start: int, _stop: int, tile: Any, _shared: dict, _rows: dict) -> None:
        for sweeps, _noise in wanted:
            sweeps.step(start, tile)

    return BlockWork(block=block, answers=lambda: [sweeps.end() for sweeps, _noise in wanted], in_order=True)


@dataclass(frozen=True)
class Posterior:
    """A model's posterior: its effects' ``mean`` [members], ``draws`` of all of them together [members, K] and the average ``noise`` variance."""

    mean: F64Array
    draws: F32Array
    noise: float


def sample_posterior(main: Any, model: int, hyperparameters: Any, draw_count: int, seed: int) -> Posterior:
    """The posterior of ``model`` at ``hyperparameters``, from its fixed point in ``main``."""
    source, members = main.gaussian.source, main.pieces.members
    moving = Chains(source, main, main._part({model: hyperparameters}), CHAINS, 2, SWEEPS, seed)
    random, noise, degrees = np.random.default_rng([seed, 5]), np.full(CHAINS, float(main.noise[model])), float(main.residual_dimension[model])
    states = -(-draw_count // CHAINS)
    # The states kept lie evenly over the reads that count, the last one among them.
    keeping = {BURN + READS * (number + 1) // states - 1: number for number in range(states)}
    draws, noises = np.empty((members.size, draw_count), dtype=np.float32), []
    for read in range(BURN + READS):
        if read == BURN:
            moving.restart()
        residuals, _totals = source.together(one_read, (moving, noise))
        noise = np.square(residuals).sum(axis=1) / random.chisquare(degrees, size=CHAINS)
        if read >= BURN:
            noises.append(noise)
        if (number := keeping.get(read)) is not None:
            first = number * CHAINS
            draws[members, first : first + CHAINS] = moving.effect[: draw_count - first].T
    halves = moving.sums[:, 0] / moving.sweeps
    mean = np.empty(members.size)
    mean[members] = halves.mean(axis=0)
    apart = np.empty((members.size, 1))
    apart[members, 0] = 0.5 * (halves[0] - halves[1])
    wrong, whole = (float(np.sum(np.square(main._image(values, model)))) for values in (apart, mean[:, None]))
    log(
        f"posterior: model {model}: {CHAINS} chains, {BURN} + {READS} reads of {SWEEPS} sweeps; noise {np.mean(noises):.6g} from {float(main.noise[model]):.6g} at the fixed point; "
        f"the chains' error is {wrong / whole if whole else 0.0:.3g} of the score's variance"
    )
    return Posterior(mean=mean, draws=draws, noise=float(np.mean(noises)))
