"""The mean-field sweep on the host's cores: any number of traits and of orders in one read, with one start of the threads a block of records.

A sweep is a chain: a panel's members (``device_sweep.PANEL``) need the residual that the panels before have left. So each lane, one trait
in one order, goes from stage to stage. A stage has a task for every block of people of the shared codes, which moves their part of the
residual by the last panel's steps and sums their products for the next panel, and a few for the terms of that panel's nodes. Whoever ends
a stage's last task updates its members and opens the next stage. A thread takes the next free task of its lane, and of another lane where
its own has none, so many lanes keep every thread busy without waiting, and one lane is swept by all of them.

The sums over blocks of people are added in the blocks' order: a lane has the same bits on any number of threads, alone and beside others.
No kernel raises for a value: a lane whose sums overflow or divide by zero gets infinities or NaN in its own totals."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numba
import numpy as np

from sv_pgs.compiled import compiled
from sv_pgs.device_sweep import MOMENTS, PANEL, PIECE_COLUMNS, PanelGrams
from sv_pgs.host_kernels import _FOUR, _LINE, _add4, _launch_blas, launch
from sv_pgs.mean_field import _node_term, law_moments
from sv_pgs.memory_broker import HOST
from sv_pgs.shared_codes import PART, PEOPLE, stretch
from sv_pgs.shared_numbers import add, floats_at, give_way, integers_at, load, store, swap

_TERM_TASKS = PANEL // PART
"""A stage's tasks for the terms of its panel's nodes."""


class Lane(NamedTuple):
    """One trait's sweep of a block of records in one order. ``order`` are the block's members as it visits them. By a member's number stand its
    variant (``group``), prior ``classes``, ``signs``, ``squares`` ||xp_j||^2, ``log_scale``, moments and ``pieces`` of the ELBO
    (``device_sweep.PIECE_COLUMNS``), and by a variant's the ``spans`` x'M^2 C F. Then come the ``grams`` Xp'Xp of the order's panels, the ``mask`` M and
    ``residual`` r of the people, F and the classes' nodes."""

    order: Any
    group: Any
    classes: Any
    signs: Any
    squares: Any
    log_scale: Any
    mean: Any
    variance: Any
    shift: Any
    third: Any
    fourth: Any
    pieces: Any
    spans: Any
    grams: Any
    mask: Any
    residual: Any
    factor: Any
    density: Any
    grid: Any


class Block(NamedTuple):
    """What all lanes share of a block of records beside its codes: its records' ``place`` there, ``means`` and ``scales``, its first variant (``start``),
    how many members it has (``width``) and the fit, and the ``covariates`` (k x n)."""

    place: Any
    means: Any
    scales: Any
    start: int
    width: int
    members: int
    variants: int
    covariates: Any


@compiled(nogil=True)
def _lane(at, shape, block):
    """The lane whose arrays lie at the addresses ``at``, in the order of its fields; ``shape``: its classes and nodes."""
    members, covariates, people = (block.members,), block.covariates.shape[0], (block.covariates.shape[1],)
    return Lane(
        numba.carray(integers_at(at[0]), (block.width,)), numba.carray(integers_at(at[1]), members), numba.carray(integers_at(at[2]), members),
        numba.carray(floats_at(at[3]), members), numba.carray(floats_at(at[4]), members), numba.carray(floats_at(at[5]), members),
        numba.carray(floats_at(at[6]), members), numba.carray(floats_at(at[7]), members), numba.carray(floats_at(at[8]), members),
        numba.carray(floats_at(at[9]), members), numba.carray(floats_at(at[10]), members), numba.carray(floats_at(at[11]), (block.members, PIECE_COLUMNS)),
        numba.carray(floats_at(at[12]), (block.variants, covariates)), numba.carray(floats_at(at[13]), (-(-block.width // PANEL), PANEL, PANEL)),
        numba.carray(floats_at(at[14]), people), numba.carray(floats_at(at[15]), people), numba.carray(floats_at(at[16]), (covariates, covariates)),
        numba.carray(floats_at(at[17]), (shape[0], shape[1])), numba.carray(floats_at(at[18]), (shape[0], shape[1])),
    )


@compiled(nogil=True)
def _records(block, lane, first):
    """The rows in the block of the panel's records from its member ``first`` on."""
    own = lane.order[first : first + PANEL]
    rows = np.empty(own.shape[0], np.int64)
    for k in range(own.shape[0]):
        rows[k] = lane.group[own[k]] - block.start
    return rows


@compiled(nogil=True, fastmath={"reassoc", "contract"})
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


@compiled(nogil=True, fastmath={"reassoc", "contract"})
def _weigh(mask, values, out):
    """out = mask values, and its sum."""
    total = 0.0
    for i in range(out.shape[0]):
        out[i] = mask[i] * values[i]
        total += out[i]
    return total


@compiled(nogil=True)
def _four(codes, place, rows, first, low, high, held):
    """The codes of the members ``first`` and the three after it at the people from ``low`` to ``high``; past the last the last one's again."""
    last = rows.shape[0] - 1
    return (
        stretch(codes, place[rows[first]], low, high, held[0]), stretch(codes, place[rows[min(first + 1, last)]], low, high, held[1]),
        stretch(codes, place[rows[min(first + 2, last)]], low, high, held[2]), stretch(codes, place[rows[min(first + 3, last)]], low, high, held[3]),
    )


@compiled(nogil=True)
def _spread(codes, place, rows, steps, low, high, held, line):
    """line += the codes of the members ``rows`` times their ``steps``."""
    for four in range(0, rows.shape[0], _FOUR):
        p, q, r, s = _four(codes, place, rows, four, low, high, held)
        _add4(line, p, q, r, s, steps[four], steps[four + 1], steps[four + 2], steps[four + 3], 0.0)


@compiled(nogil=True)
def _gather(codes, place, rows, low, high, held, line, products):
    """products = the codes of the members ``rows`` times ``line``."""
    for four in range(0, rows.shape[0], _FOUR):
        found = _project4(*_four(codes, place, rows, four, low, high, held), line)
        for member in range(four, min(four + _FOUR, rows.shape[0])):
            products[member] = found[member - four]


@compiled(nogil=True)
def _people(codes, block, lane, stage, last, own, steps, back, line, held, products):
    """A stage's task for the block ``own`` of people: r -= M X d for the panel before it, whose ``steps`` d are in units of the codes, and then the
    ``products`` of its own panel with M r, whose sum is returned. At the end of the records come the covariates' steps, ``back``."""
    low = own * PEOPLE
    high = min(low + PEOPLE, lane.mask.shape[0])
    mask, residual, line = lane.mask[low:high], lane.residual[low:high], line[: high - low]
    if stage:
        line[:] = back[0]
        _spread(codes, block.place, _records(block, lane, (stage - 1) * PANEL), steps, low, high, held, line)
        if stage == last:
            for index in range(block.covariates.shape[0]):
                values, step = block.covariates[index, low:high], back[1 + index]
                for i in range(high - low):
                    line[i] += step * values[i]
        for i in range(high - low):
            residual[i] -= mask[i] * line[i]
    if stage == last:
        return 0.0
    total = _weigh(mask, residual, line)
    _gather(codes, block.place, _records(block, lane, stage * PANEL), low, high, held, line, products)
    return total


@compiled(nogil=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _terms(lane, noise, first, stop, base, conditional):
    """The terms of the members from the ``first`` to the ``stop`` of the order that no residual moves (``mean_field.node_terms``)."""
    for k in range(first, stop):
        at, own = lane.order[k], k % PANEL
        omega, density, grid = lane.squares[at] / noise, lane.density[lane.classes[at]], lane.grid[lane.classes[at]]
        for node in range(grid.shape[0]):
            log_variance = lane.log_scale[at] + grid[node]
            base[own, node], conditional[own, node] = _node_term(np.exp(log_variance), log_variance, omega, density[node])


@compiled(nogil=True, error_model="numpy")
def _update(block, lane, noise, stage, partials, totals, base, conditional, moved, steps, back):
    """A stage's end: its members in order, each one's law given the members before it, its moments and pieces of the ELBO, and its step.
    ``moved`` are the block's steps so far in the span of the covariates, x_j'M^2 C F d_j summed: what the residual lacks of them."""
    own, rows, covariates, nodes = lane.order[stage * PANEL : (stage + 1) * PANEL], _records(block, lane, stage * PANEL), moved.shape[0], lane.grid.shape[1]
    products, weights, gram, apart, total = np.zeros(own.shape[0]), np.empty(nodes), lane.grams[stage], np.zeros(covariates), 0.0
    for people in range(totals.shape[0]):
        total += totals[people]
        for k in range(own.shape[0]):
            products[k] += partials[people, k]
    for k in range(own.shape[0]):
        spans = lane.spans[lane.group[own[k]]]
        value = (products[k] - block.means[rows[k]] * total) / block.scales[rows[k]]
        for index in range(covariates):
            value += spans[index] * moved[index]
        products[k] = lane.signs[own[k]] * value
    steps[:], back[0] = 0.0, 0.0
    for k in range(own.shape[0]):
        at, spans = own[k], lane.spans[lane.group[own[k]]]
        held, square = lane.mean[at], lane.squares[at]
        h = (products[k] + square * held) / noise
        log_normalizer, m, v, lane.third[at], lane.fourth[at] = law_moments(h, base[k, :nodes], conditional[k, :nodes], weights)
        lane.mean[at], lane.variance[at], lane.shift[at], step = m, v, h, m - held
        for later in range(k + 1, own.shape[0]):
            products[later] -= gram[k, later] * step
        pull, shrink = h * m, 0.5 * square / noise * (m * m + v)
        lane.pieces[at, 0], lane.pieces[at, 1], lane.pieces[at, 2] = pull - shrink - log_normalizer, square * v, abs(pull) + shrink + abs(log_normalizer)
        for index in range(covariates):
            apart[index] += spans[index] * lane.signs[at] * step
        steps[k] = lane.signs[at] * step / block.scales[rows[k]]
        back[0] -= steps[k] * block.means[rows[k]]
    for index in range(covariates):
        moved[index] += apart[index]
    for index in range(covariates):
        back[1 + index] = 0.0
        for other in range(covariates):
            back[1 + index] -= lane.factor[index, other] * moved[other]


@compiled(nogil=True)
def _claim(begun, opened, lane):
    """The next free task of a lane, or -1 while its stage has none."""
    task = load(begun, lane)
    while task < load(opened, lane):
        if swap(begun, lane, task, task + 1):
            return task
        task = load(begun, lane)
    return -1


@compiled(nogil=True)
def _work(codes, block, addresses, shapes, noise, begun, opened, ended, left, partials, totals, base, conditional, moved, steps, back, home):
    """One thread's part of a block of records: free tasks for as long as any lane has not ended, those of the lane ``home`` first."""
    lanes, last = addresses.shape[0], -(-block.width // PANEL)
    tasks, line, held = _TERM_TASKS + totals.shape[1], np.empty(PEOPLE), np.empty((_FOUR, PEOPLE), np.int8)
    at, known, lane, vain = home, home, _lane(addresses[home], shapes[home], block), 0
    while load(left, 0):
        task = _claim(begun, opened, at * _LINE)
        if task < 0:
            vain, at = vain + 1, at + 1 if at + 1 < lanes else 0
            if vain == lanes:
                give_way()
                vain = 0
            continue
        vain = 0
        if at != known:
            known, lane = at, _lane(addresses[at], shapes[at], block)
        stage, part = task // tasks, task % tasks
        if part < _TERM_TASKS:
            first = stage * PANEL + part * PART
            _terms(lane, noise[at], first, min(first + PART, block.width), base[at], conditional[at])
        else:
            people = part - _TERM_TASKS
            totals[at, people] = _people(codes, block, lane, stage, last, people, steps[at], back[at], line, held, partials[at, people])
        if add(ended, at * _LINE, 1) + 1 == (stage + 1) * tasks:
            if stage == last:
                add(left, 0, -1)
            else:
                _update(block, lane, noise[at], stage, partials[at], totals[at], base[at], conditional[at], moved[at], steps[at], back[at])
                store(opened, at * _LINE, (stage + 2) * tasks)


@compiled(parallel=True, nogil=True)
def _sweep(codes, block, addresses, shapes, noise, nodes, threads):
    """Every lane's sweep of a block of records."""
    (covariates, people), lanes = block.covariates.shape, addresses.shape[0]
    blocks = -(-people // PEOPLE)
    begun, ended, opened = np.zeros(lanes * _LINE, np.int64), np.zeros(lanes * _LINE, np.int64), np.full(lanes * _LINE, _TERM_TASKS + blocks)
    left, partials, totals = np.full(1, lanes), np.zeros((lanes, blocks, PANEL)), np.zeros((lanes, blocks))
    base, conditional = np.empty((lanes, PANEL, nodes)), np.empty((lanes, PANEL, nodes))
    moved, steps, back = np.zeros((lanes, covariates)), np.zeros((lanes, PANEL)), np.zeros((lanes, 1 + covariates))
    for thread in numba.prange(threads):
        _work(
            codes, block, addresses, shapes, noise, begun, opened, ended, left, partials, totals, base, conditional, moved, steps, back, np.int64(thread) % lanes,
        )


@compiled(parallel=True, nogil=True, error_model="numpy")
def _panel_grams(codes, block, order, group, signs, mask, spans, grams):
    """Xp'Xp = Z'Z - W W' per panel of the members in ``order``, with Z = M X and their variants' ``spans`` W."""
    for task in numba.prange(grams.shape[0]):
        own = order[np.int64(task) * PANEL : (np.int64(task) + 1) * PANEL]
        width, covariates = own.shape[0], spans.shape[1]
        gram, across, buffer, held = np.zeros((width, width)), np.empty((width, covariates)), np.empty(width * PEOPLE), np.empty(PEOPLE, np.int8)
        for k in range(width):
            for index in range(covariates):
                across[k, index] = spans[group[own[k]], index] * signs[own[k]]
        for low in range(0, mask.shape[0], PEOPLE):
            high = min(low + PEOPLE, mask.shape[0])
            columns = buffer[: width * (high - low)].reshape((width, high - low))
            for k in range(width):
                row = group[own[k]] - block.start
                values, out, mean, share = stretch(codes, block.place[row], low, high, held), columns[k], block.means[row], signs[own[k]] / block.scales[row]
                for i in range(high - low):
                    out[i] = (np.float64(values[i]) - mean) * share * mask[low + i]
            gram += np.dot(columns, columns.T)
        grams[task, :width, :width] = gram - np.dot(across, across.T)


class HostSweeps:
    """``device_sweep.PanelSweeps`` on the host: sweeps of M traits over every member, block by block (``member_blocks``, whose variants ``bounds`` are)
    in the order given, their moments kept from one sweep to the next. ``group``, ``sign`` and ``classes`` are the members', ``covariates`` C (n x k), and the
    rest as there. ``sweep_block`` sweeps several of them side by side."""

    def __init__(
        self, member_blocks: Sequence[np.ndarray], bounds: Sequence[tuple[int, int]], group: np.ndarray, sign: np.ndarray, classes: np.ndarray, covariates: np.ndarray, *,
        grams: Sequence[PanelGrams], names: Sequence[int], masks: np.ndarray, residuals: np.ndarray, log_density: np.ndarray, grid: np.ndarray, log_scale: np.ndarray,
        squares: np.ndarray, mean: np.ndarray, covariate_factors: Sequence[np.ndarray], regressions: Sequence[np.ndarray], node_counts: Sequence[int] | None = None,
    ) -> None:
        models, members = len(names), group.shape[0]
        counts = [grid.shape[2]] * models if node_counts is None else node_counts
        self.names, self._grams, self._blocks = names, grams, [(int(start), own.shape[0]) for (start, _stop), own in zip(bounds, member_blocks, strict=True)]
        self.covariates = np.ascontiguousarray(covariates.T, dtype=np.float64)

        def by_model(values: np.ndarray) -> list[np.ndarray]:
            return list(np.array(values.T, dtype=np.float64, order="C"))

        order = np.concatenate(member_blocks).astype(np.int64)
        shared = {"order": order, "group": np.ascontiguousarray(group, np.int64), "classes": np.ascontiguousarray(classes, np.int64), "signs": np.ascontiguousarray(sign, np.float64)}
        self._held: dict[str, list[np.ndarray]] = {name: [values] * models for name, values in shared.items()} | {
            "squares": by_model(squares), "log_scale": by_model(log_scale), "mean": by_model(mean), **{name: list(np.empty((models, members))) for name in MOMENTS[1:]},
            "pieces": list(np.empty((models, members, PIECE_COLUMNS))), "spans": [np.ascontiguousarray(own, np.float64) for own in regressions],
            "mask": by_model(masks.T), "residual": by_model(residuals.T), "factor": [np.ascontiguousarray(own, np.float64) for own in covariate_factors],
            **{name: [np.array(own[:, :count], np.float64, order="C") for own, count in zip(values, counts, strict=True)] for name, values in (("density", log_density), ("grid", grid))},
        }
        self.shapes = np.array([own.shape for own in self._held["grid"]], dtype=np.int64)
        self._addresses = {name: np.array([own.ctypes.data for own in values], dtype=np.int64) for name, values in self._held.items()}

    @property
    def model_count(self) -> int:
        return len(self.names)

    def begin(self, noise: np.ndarray) -> None:
        """One sweep of each trait at its ``noise`` sigma^2 begins: ``step`` with every block in order, then ``end``."""
        self.noise, self._ahead, self._offset = np.array(noise, dtype=np.float64), iter(self._blocks), 0

    def block(self, start: int, tile: Any) -> tuple[Block, np.ndarray, list[np.ndarray]]:
        """The next block, whose first variant is ``start``, the addresses of each trait's ``Lane`` there, and the Grams, which must outlive them."""
        first, width = next(self._ahead, (None, 0))
        if first != int(start):
            raise ValueError("a block's tile is not where the sweep places it")
        codes, spans = tile.host_codes, self._held["spans"][0]
        block = Block(codes.place, codes.means, codes.scales, int(start), width, self._held["group"][0].shape[0], spans.shape[0], self.covariates)
        order = self._held["order"][0][self._offset : self._offset + width]
        self._offset += width
        grams = self._grams_of(codes.packed.arrays, block, order)
        at = self._addresses | {"order": np.full(len(grams), order.ctypes.data), "grams": np.array([own.ctypes.data for own in grams])}
        return block, np.column_stack([at[name] for name in Lane._fields]), grams

    def _grams_of(self, codes: Any, block: Block, order: np.ndarray) -> list[np.ndarray]:
        """Each trait's Grams of a block's panels, kept from an earlier sweep (``PanelGrams``) or built from the codes."""
        found, held = [], self._held
        for model, (cache, number) in enumerate(zip(self._grams, self.names, strict=True)):
            name = number, order.tobytes()
            grams = cache.find(HOST, name)
            if grams is None:
                grams = np.zeros((-(-block.width // PANEL), PANEL, PANEL))
                _launch_blas(_panel_grams, codes, block, order, held["group"][model], held["signs"][model], held["mask"][model], held["spans"][model], grams)
                cache.keep(HOST, name, grams)
            found.append(grams)
        return found

    def step(self, start: int, tile: Any) -> None:
        """The next block of this sweep alone."""
        sweep_block([self], start, tile)

    def end(self) -> tuple[np.ndarray, np.ndarray]:
        """After the sweep's last block: (the residuals (M, n), the ELBO pieces' totals (M, PIECE_COLUMNS))."""
        if next(self._ahead, None) is not None:
            raise ValueError("a sweep ends before its last block")
        return self.residuals(), np.stack([own.sum(axis=0) for own in self._held["pieces"]])

    def residuals(self, models: slice = slice(None)) -> np.ndarray:
        """Each of ``models``' residual after the last sweep, (M, n)."""
        return np.stack(self._held["residual"][models])

    def moments(self, models: slice = slice(None)) -> dict[str, np.ndarray]:
        """Each of ``MOMENTS`` of ``models`` after the last sweep, (members, M)."""
        return {name: np.stack(self._held[name][models], axis=1) for name in MOMENTS}


def sweep_block(sweeps: Sequence[HostSweeps], start: int, tile: Any) -> None:
    """The next block of each of ``sweeps``, whose first variant is ``start``: all their traits and orders side by side."""
    lanes, shapes = [one.block(start, tile) for one in sweeps], np.concatenate([one.shapes for one in sweeps])
    addresses, noise = np.concatenate([at for _block, at, _grams in lanes]), np.concatenate([one.noise for one in sweeps])
    launch(_sweep, tile.host_codes.packed.arrays, lanes[0][0], addresses, shapes, noise, int(shapes[:, 1].max()), numba.get_num_threads())
