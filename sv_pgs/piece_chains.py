"""Samples from the posterior of the effects, by Gibbs sweeps over the pieces of ``piece_sweeps``.

A chain is a model of a ``Part``: it has its own law, noise and weights, and shares with others what is the same for them. At a piece one product with its genotypes
gives every chain its records' x_j'r. Then each chain goes through the piece's members several times and draws each effect from its law given all others, its node summed
over; the steps come off by the piece's table of correlations. One product moves all residuals. So the residual is that of the effects as they are held, and what the table
rounds away is gone at the piece's next product. These products are most of a read, and in single precision: what that rounds in x_j'r is far below the spread that the
people's noise gives it.

After every pass linked members may trade places: the effects of two records, with their nodes, or their negatives where the correlation is negative. Without that a chain
leaves an effect at the record that found it first. Which pair is proposed depends on the correlations alone, and a trade undoes itself, so it is taken by the ratio of
the posterior's densities."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import fields
from typing import Any

import numba
import numpy as np

from sv_pgs.compiled import compiled
from sv_pgs.host_kernels import launch
from sv_pgs.piece_sweeps import _BY_MODEL, _MEAN, _UNIT, PIECE, Part, PieceSweeps, _add_row, _Genotypes, _largest, _nodes

SUMS = ("mean", "square of the mean", "variance", "shift")
"""What the sums of a set are over its chains' visits to a member: of the conditional law's mean, its square, the variance and the shift h."""

LINKED = 0.3
"""Members with a correlation above this may trade places."""

_LANES = 8
"""The single-precision numbers that a processor takes at once: a member's nodes are filled up to whole ones."""

_TERMS = ("level", "loss", "share", "root")
"""What a member's laws take of each node, in single precision: the ``share`` of 1 / omega that is its variance once it is seen (``piece_sweeps._nodes``), the ``loss``
1 - share, and its weight at a shift of 0 as the ``root`` times the exponential of the ``level``, which counts from the member's largest."""

_LEAST = np.sqrt(np.finfo(np.float32).tiny)
"""A precision below this adds nothing to a node's own, so it counts as this one, and the shares stay numbers of single precision."""

_LOWEST = np.float32(np.ceil(np.log(np.finfo(np.float32).tiny)))
"""Below this an exponential counts as this one's, for beside a law's largest weight, near 1, it is nothing."""

_ROUNDS = np.float32(1.5 * 2.0**23)
"""Added to a small number it leaves the nearest whole one in the lowest bits."""

_PER_LN2, _LN2_HIGH, _LN2_LOW = np.float32(1.0 / np.log(2.0)), np.float32(0.693359375), np.float32(np.log(2.0) - 0.693359375)
"""log 2 in two parts: the first has 9 bits, so its product with an exponent is exact."""

_SERIES = tuple(np.float32(1.0 / factorial) for factorial in (2, 6, 24, 120, 720, 5040))
"""The terms of the exponential series from x^2 to x^7: the next is below the last digit where |x| is at most log 2 / 2."""


@compiled(nogil=True, fastmath={"contract"})
def _exponentials(values, powers):
    """values = e^values for values of at most 0, in single precision, as ``piece_sweeps._exponentials`` in double."""
    second, third, fourth, fifth, sixth, seventh = _SERIES
    one, bias = np.float32(1.0), np.int32(127)
    bits = powers.view(np.int32)
    for i in range(values.shape[0]):
        value = _LOWEST if values[i] < _LOWEST else values[i]
        powers[i] = value * _PER_LN2 + _ROUNDS
        whole = powers[i] - _ROUNDS
        x = (value - whole * _LN2_HIGH) - whole * _LN2_LOW
        values[i] = one + x * (one + x * (second + x * (third + x * (fourth + x * (fifth + x * (sixth + x * seventh))))))
    for i in range(values.shape[0]):
        bits[i] = np.int32((bits[i] + bias) << 23)
    for i in range(values.shape[0]):
        values[i] *= powers[i]


@compiled(nogil=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _weigh(half, level, loss, share, root, weights, powers):
    """The nodes' ``weights`` at a shift whose h^2 / (2 omega) is ``half``, and the mean and the variance of their shares. With the losses in the exponent, which are small where
    the shift is large, nothing large cancels."""
    for node in range(level.shape[0]):
        weights[node] = level[node] - half * loss[node]
    peak = _largest(weights)
    for node in range(level.shape[0]):
        weights[node] -= peak
    _exponentials(weights, powers)
    total = centre = spread = np.float32(0.0)
    for node in range(level.shape[0]):
        weights[node] *= root[node]
        total += weights[node]
        centre += weights[node] * share[node]
    middle = centre / total
    for node in range(level.shape[0]):
        away = share[node] - middle
        spread += weights[node] * away * away
    return np.float64(middle), np.float64(spread / total)


@compiled(nogil=True)
def _drawn_node(weights, count, uniform):
    """A node by its weight: first which of the ``_LANES`` lanes, whose sums a processor makes at once, then which of its nodes."""
    a = b = c = d = e = f = g = h = np.float32(0.0)
    for at in range(0, weights.shape[0], _LANES):
        a += weights[at]
        b += weights[at + 1]
        c += weights[at + 2]
        d += weights[at + 3]
        e += weights[at + 4]
        f += weights[at + 5]
        g += weights[at + 6]
        h += weights[at + 7]
    lanes = (np.float64(a), np.float64(b), np.float64(c), np.float64(d), np.float64(e), np.float64(f), np.float64(g), np.float64(h))
    left, lane = 0.0, 0
    for own in lanes:
        left += own
    left *= uniform
    while lane < _LANES - 1 and left >= lanes[lane]:
        left -= lanes[lane]
        lane += 1
    node = lane
    while node + _LANES < weights.shape[0] and left >= weights[node]:
        left -= np.float64(weights[node])
        node += _LANES
    return min(node, count - 1)


@compiled(nogil=True, error_model="numpy")
def _lay_out(squares, log_scale, classes, log_density, grid, count, noise, terms):
    """``terms`` [members, ``_TERMS``, nodes] at a noise. Those behind the ``count`` nodes of the law have no weight."""
    scratch = np.empty((5, count))
    level, share, root, small = scratch[0], scratch[1], scratch[2], scratch[3]
    for j in range(squares.shape[0]):
        own, of = terms[j], classes[j]
        _nodes(max(squares[j] / noise, _LEAST), log_scale[j], log_density[of, :count], grid[of, :count], scratch)
        top = _largest(level)
        for node in range(count):
            own[0, node] = level[node] - top
            own[1, node] = 1.0 - share[node] if share[node] < 0.5 else small[node] * share[node]
            own[2, node], own[3, node] = share[node], root[node]
        own[0, count:], own[1, count:], own[2, count:], own[3, count:] = -np.inf, 1.0, 0.0, 0.0


@compiled(nogil=True, error_model="numpy")
def _trade(products, k, record, signs, table, linked, bounds, partners, classes, squares, log_scale, log_density, grid, noise, root, effect, node, moved):
    """As many proposals as members have a partner: two linked ones trade their effects and nodes."""
    for _proposal in range(linked.shape[0]):
        j = linked[np.random.randint(linked.shape[0])]
        i = partners[bounds[j] + np.random.randint(bounds[j + 1] - bounds[j])]
        link = root[i] * root[j] * table[j, i] * _UNIT
        sign = 1.0 if link > 0.0 else -1.0
        held_j, held_i, a, b = np.float64(effect[j]), np.float64(effect[i]), node[j], node[i]
        step_j, step_i = sign * held_i - held_j, sign * held_j - held_i
        at_j = signs[j] * products[record[j], k] - root[j] * np.float64(moved[j])
        at_i = signs[i] * products[record[i], k] - root[i] * np.float64(moved[i])
        change = (step_j * at_j + step_i * at_i - 0.5 * (step_j * step_j * squares[j] + step_i * step_i * squares[i]) - step_i * step_j * link) / noise
        of_j, of_i = classes[j], classes[i]
        j_a, j_b = log_scale[j] + grid[of_j, a], log_scale[j] + grid[of_j, b]
        i_a, i_b = log_scale[i] + grid[of_i, a], log_scale[i] + grid[of_i, b]
        change += log_density[of_j, b] + log_density[of_i, a] - log_density[of_j, a] - log_density[of_i, b] - 0.5 * (j_b + i_a - j_a - i_b)
        change -= 0.5 * (held_i * held_i * (np.exp(-j_b) - np.exp(-i_b)) + held_j * held_j * (np.exp(-i_a) - np.exp(-j_a)))
        if change >= 0.0 or np.random.random() < np.exp(change):
            effect[j], effect[i], node[j], node[i] = sign * held_i, sign * held_j, b, a
            _add_row(np.float32(root[j] * step_j * _UNIT), table[j], moved)
            _add_row(np.float32(root[i] * step_i * _UNIT), table[i], moved)


@compiled(parallel=True, nogil=True, error_model="numpy")
def _draw(
    products, record, signs, table, linked, bounds, partners, classes, squares, log_scale, log_density, grid, node_counts, noise, passes, keys, effect, node, steps, found,
):
    """``passes`` Gibbs passes of every chain over a piece, trades after each: ``effect`` and ``node`` [chains, members] in place, the ``steps`` from what stands there, and in
    ``found`` [chains, ``SUMS``, members] the sums of these passes."""
    for one in numba.prange(effect.shape[0]):
        k = np.int64(one)
        np.random.seed(keys[k])
        members, count, s = record.shape[0], node_counts[k], noise[k]
        mine, own_node, sums, nodes = effect[k], node[k], found[k], -(-count // _LANES) * _LANES
        terms, weights, powers = np.empty((members, len(_TERMS), nodes), dtype=np.float32), np.empty(nodes, dtype=np.float32), np.empty(nodes, dtype=np.float32)
        moved, root = np.zeros(members, dtype=np.float32), signs * np.sqrt(squares[k])
        _lay_out(squares[k], log_scale[k], classes[k], log_density[k], grid[k], count, s, terms)
        sums[:] = 0.0
        for _pass in range(passes):
            for j in range(members):
                held = np.float64(mine[j])
                unit = 1.0 / max(squares[k, j] / s, _LEAST)
                h = (signs[j] * products[record[j], k] - root[j] * np.float64(moved[j]) + squares[k, j] * held) / s
                middle, spread = _weigh(np.float32(0.5 * h * h * unit), terms[j, 0], terms[j, 1], terms[j, 2], terms[j, 3], weights, powers)
                mean = h * unit * middle
                sums[0, j] += mean
                sums[1, j] += mean * mean
                sums[2, j] += unit * middle + h * unit * h * unit * spread
                sums[3, j] += h
                chosen = _drawn_node(weights, count, np.random.random())
                variance = unit * np.float64(terms[j, 2, chosen])
                mine[j], own_node[j] = h * variance + np.sqrt(variance) * np.random.standard_normal(), chosen
                _add_row(np.float32(root[j] * (np.float64(mine[j]) - held) * _UNIT), table[j], moved)
            _trade(
                products, k, record, signs, table, linked, bounds, partners, classes[k], squares[k], log_scale[k], log_density[k], grid[k], s, root, mine, own_node, moved,
            )
        for j in range(members):
            steps[k, j] = np.float64(mine[j]) - steps[k, j]


@compiled(nogil=True)
def _partners(table, least, bounds, partners):
    """Fills ``partners`` with the members linked to each one, one list after the other, and ``bounds`` with the lists' ends; how many there are, or would be."""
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


def links(table: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The members of a piece that have a partner to trade places with, where each member's partners begin, and all partners."""
    bounds, least = np.empty(table.shape[0] + 1, dtype=np.int64), int(LINKED / _UNIT)
    partners = np.empty(_partners(table, least, bounds, np.empty(0, dtype=np.int64)), dtype=np.int64)
    _partners(table, least, bounds, partners)
    return np.flatnonzero(np.diff(bounds)), bounds, partners


def chains_of(part: Part, count: int) -> Part:
    """``count`` chains of each of ``part``'s models, one model's after the other's. What has an entry for each model is shared, for chains only read it."""
    models = np.repeat(np.arange(len(part.pieces)), count)
    return Part(**{
        own.name: tuple(getattr(part, own.name)[model] for model in models) if own.name in _BY_MODEL else getattr(part, own.name)[models] for own in fields(Part)
    })


def chain_bytes(members: int, samples: int, nodes: int) -> int:
    """The host's bytes of one chain, beside its ``Part`` and its set's sums: its effects and nodes, its people's weights, image and residuals, its terms at a piece."""
    of_member = np.dtype(np.float32).itemsize + np.min_scalar_type(nodes - 1).itemsize
    of_piece = PIECE * len(_TERMS) * (nodes + _LANES) * np.dtype(np.float32).itemsize
    return of_member * members + len(("weights", "image", "carried")) * np.dtype(np.float32).itemsize * samples + of_piece


class PieceChains(PieceSweeps):
    """The models of ``parts`` as chains, each from the means its ``Part`` holds: ``begin``, ``step`` and ``end`` as for sweeps, at ``end`` the residuals alone. In a piece each
    goes ``passes`` times through the members. ``sets``: the set of sums that each chain adds to."""

    def __init__(
        self, source: Any, group: np.ndarray, sign: np.ndarray, covariates: np.ndarray, parts: Sequence[Part], *, sets: Sequence[int], passes: int, seed: int,
    ) -> None:
        super().__init__(source, group, sign, covariates, parts)
        if len(sets) != self.model_count:
            raise ValueError(f"{self.model_count} chains need a set of sums each, not {len(sets)}")
        held, nodes = self._models.held, self._models.grid.shape[-1]
        self._before: list[np.ndarray] | None = [own[_MEAN] for own in held]  # the residuals are of these until the first read has moved them
        self.effect = np.stack([own[_MEAN].astype(np.float32) for own in held])
        self.node = np.zeros(self.effect.shape, dtype=np.min_scalar_type(nodes - 1))
        self.sums, self.visits = np.zeros((max(sets) + 1, len(SUMS), self.effect.shape[1])), np.zeros(max(sets) + 1, dtype=np.int64)
        self._sets, self._passes, self._seed, self.reads = np.asarray(sets, dtype=np.int64), passes, seed, 0
        self._links: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._weights, self._image = self._weights.astype(np.float32), self._image.astype(np.float32)

    def restart(self) -> None:
        """The sums begin again: what came before was the way there."""
        self.sums[:], self.visits[:] = 0.0, 0

    def go_on(self, effect: np.ndarray, node: np.ndarray, residuals: np.ndarray, reads: int) -> None:
        """The chains stand as others with the same seed did after so many ``reads``, and go on as those would have."""
        self.effect[:], self.node[:], self._models.residuals[:], self.reads, self._before = effect, node, residuals, reads, None

    def begin(self, noise: np.ndarray) -> None:
        """A read begins, each chain at its ``noise``."""
        self._open(noise)
        self._carried = self._carried.astype(np.float32)

    def end(self) -> np.ndarray:
        """After the last block: the residuals [chains, n]."""
        self._close()
        self._before, self.reads = None, self.reads + 1
        self.visits += self._passes * np.bincount(self._sets, minlength=self.visits.size)
        return self.residuals()

    def _sweep_piece(self, number: int, here: slice, genotypes: _Genotypes) -> None:
        products = genotypes.codes.back(self._carried, self._sums, np.float32)
        self._move_by(genotypes, here, np.arange(self.model_count), self._drawn(number, here, genotypes, products))

    def _drawn(self, number: int, here: slice, genotypes: _Genotypes, products: np.ndarray) -> np.ndarray:
        """Every chain's passes over a piece: its members' steps [chains, members]."""
        state = self._models
        if number not in self._links:
            self._links[number] = links(genotypes.table)
        classes, squares, log_scale = (np.stack([values[here] for values in own]) for own in (state.classes, state.squares, state.log_scale))
        effect, node = np.ascontiguousarray(self.effect[:, here]), np.ascontiguousarray(self.node[:, here])
        steps = effect.astype(np.float64) if self._before is None else np.stack([own[here] for own in self._before])
        found = np.empty((self.model_count, len(SUMS), here.stop - here.start))
        keys = np.random.default_rng([self._seed, self.reads, number]).integers(2**32, size=self.model_count)
        launch(
            _draw, products, genotypes.record, self._signs[here], genotypes.table, *self._links[number], classes, squares, log_scale, state.log_density, state.grid,
            state.node_counts, self._noise, self._passes, keys, effect, node, steps, found,
        )
        self.effect[:, here], self.node[:, here] = effect, node
        for own, into in zip(found, self._sets):
            self.sums[into][:, here] += own
        return steps
