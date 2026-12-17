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
from sv_pgs.device_sweep import MOMENTS, PANEL, PIECE_COLUMNS, PanelGrams, SweepLayout
from sv_pgs.host_kernels import _FOUR, _LINE, _add4, _launch_blas, launch
from sv_pgs.mean_field import _node_term, law_moments
from sv_pgs.memory_broker import HOST
from sv_pgs.shared_codes import PART, PEOPLE, stretch
from sv_pgs.shared_numbers import add, floats_at, give_way, integers_at, load, store, swap

_TERM_TASKS = PANEL // PART
"""A stage's tasks for the terms of its panel's nodes."""


class Lane(NamedTuple):
    """One trait's sweep of a block of records in one order. In that order stand its members' ``rows`` in the block, prior ``classes``, ``signs``,
    ``squares`` ||xp_j||^2 and ``log_scale``, their moments, their ``pieces`` of the ELBO (``device_sweep.PIECE_COLUMNS``) and their ``spans``
    x_j'M^2 C F. Then come the ``grams`` Xp'Xp of its panels, the ``mask`` M and ``residual`` r of the people, F and the classes' nodes."""

    rows: Any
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


_BY_MEMBER = ("rows", "classes", "signs", "squares", "log_scale", *MOMENTS, "pieces", "spans")


@compiled(nogil=True)
def _lane(addresses, shape, members, people, covariates):
    """The lane whose arrays lie at ``addresses``, in the order of its fields; ``shape``: its classes and nodes."""
    of_members, at = (members,), addresses
    return Lane(
        numba.carray(integers_at(at[0]), of_members), numba.carray(integers_at(at[1]), of_members), numba.carray(floats_at(at[2]), of_members),
        numba.carray(floats_at(at[3]), of_members), numba.carray(floats_at(at[4]), of_members), numba.carray(floats_at(at[5]), of_members),
        numba.carray(floats_at(at[6]), of_members), numba.carray(floats_at(at[7]), of_members), numba.carray(floats_at(at[8]), of_members),
        numba.carray(floats_at(at[9]), of_members), numba.carray(floats_at(at[10]), (members, PIECE_COLUMNS)), numba.carray(floats_at(at[11]), (members, covariates)),
        numba.carray(floats_at(at[12]), (-(-members // PANEL), PANEL, PANEL)), numba.carray(floats_at(at[13]), (people,)), numba.carray(floats_at(at[14]), (people,)),
        numba.carray(floats_at(at[15]), (covariates, covariates)), numba.carray(floats_at(at[16]), (shape[0], shape[1])),
        numba.carray(floats_at(at[17]), (shape[0], shape[1])),
    )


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
def _people(codes, place, lane, covariates, stage, last, block, steps, back, line, held, products):
    """A stage's task for a block of people: r -= M X d for the panel before it, whose ``steps`` d are in units of the codes, and then the
    ``products`` of its own panel with M r, whose sum is returned. At the end of the records come the covariates' steps, ``back``."""
    low, members = block * PEOPLE, lane.rows.shape[0]
    high, middle = min(low + PEOPLE, lane.mask.shape[0]), min(stage * PANEL, members)
    mask, residual, line = lane.mask[low:high], lane.residual[low:high], line[: high - low]
    if stage:
        line[:] = back[0]
        _spread(codes, place, lane.rows[(stage - 1) * PANEL : middle], steps, low, high, held, line)
        if stage == last:
            for index in range(covariates.shape[0]):
                own, step = covariates[index, low:high], back[1 + index]
                for i in range(high - low):
                    line[i] += step * own[i]
        for i in range(high - low):
            residual[i] -= mask[i] * line[i]
    if stage == last:
        return 0.0
    total = _weigh(mask, residual, line)
    _gather(codes, place, lane.rows[middle : min(middle + PANEL, members)], low, high, held, line, products)
    return total


@compiled(nogil=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _terms(lane, noise, first, stop, base, conditional):
    """The terms of the members ``first`` to ``stop`` that no residual moves (``mean_field.node_terms``)."""
    for at in range(first, stop):
        omega, own, density, grid = lane.squares[at] / noise, at % PANEL, lane.density[lane.classes[at]], lane.grid[lane.classes[at]]
        for node in range(grid.shape[0]):
            log_variance = lane.log_scale[at] + grid[node]
            base[own, node], conditional[own, node] = _node_term(np.exp(log_variance), log_variance, omega, density[node])


@compiled(nogil=True, error_model="numpy")
def _update(lane, means, scales, noise, stage, partials, totals, base, conditional, moved, steps, back):
    """A stage's end: its members in order, each one's law given the members before it, its moments and pieces of the ELBO, and its step.
    ``moved`` are the block's steps so far in the span of the covariates, x_j'M^2 C F d_j summed: what the residual lacks of them."""
    first, covariates = stage * PANEL, moved.shape[0]
    width, nodes, total = min(PANEL, lane.rows.shape[0] - first), lane.grid.shape[1], 0.0
    products, weights, gram, apart = np.zeros(width), np.empty(nodes), lane.grams[stage], np.zeros(covariates)
    for block in range(totals.shape[0]):
        total += totals[block]
        for member in range(width):
            products[member] += partials[block, member]
    for member in range(width):
        at = first + member
        products[member] = lane.signs[at] * (products[member] - means[lane.rows[at]] * total) / scales[lane.rows[at]]
        for index in range(covariates):
            products[member] += lane.spans[at, index] * moved[index]
    steps[:], back[0] = 0.0, 0.0
    for member in range(width):
        at = first + member
        held, square = lane.mean[at], lane.squares[at]
        h = (products[member] + square * held) / noise
        log_normalizer, m, v, lane.third[at], lane.fourth[at] = law_moments(h, base[member, :nodes], conditional[member, :nodes], weights)
        lane.mean[at], lane.variance[at], lane.shift[at], step = m, v, h, m - held
        for later in range(member + 1, width):
            products[later] -= gram[member, later] * step
        pull, shrink = h * m, 0.5 * square / noise * (m * m + v)
        lane.pieces[at, 0], lane.pieces[at, 1], lane.pieces[at, 2] = pull - shrink - log_normalizer, square * v, abs(pull) + shrink + abs(log_normalizer)
        for index in range(covariates):
            apart[index] += lane.spans[at, index] * step
        steps[member] = lane.signs[at] * step / scales[lane.rows[at]]
        back[0] -= steps[member] * means[lane.rows[at]]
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
def _work(
    codes, place, means, scales, addresses, shapes, noise, members, covariates, begun, opened, ended, left, partials, totals, base, conditional, moved, steps,
    back, home,
):
    """One thread's part of a block of records: free tasks for as long as any lane has not ended, those of the lane ``home`` first."""
    lanes, blocks, last, people = addresses.shape[0], totals.shape[1], -(-members // PANEL), covariates.shape[1]
    tasks, line, held = _TERM_TASKS + blocks, np.empty(PEOPLE), np.empty((_FOUR, PEOPLE), np.int8)
    at, own, vain = home, _lane(addresses[home], shapes[home], members, people, covariates.shape[0]), 0
    known = home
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
            known, own = at, _lane(addresses[at], shapes[at], members, people, covariates.shape[0])
        stage, part = task // tasks, task % tasks
        if part < _TERM_TASKS:
            first = stage * PANEL + part * PART
            _terms(own, noise[at], first, min(first + PART, members), base[at], conditional[at])
        else:
            block = part - _TERM_TASKS
            totals[at, block] = _people(codes, place, own, covariates, stage, last, block, steps[at], back[at], line, held, partials[at, block])
        if add(ended, at * _LINE, 1) + 1 == (stage + 1) * tasks:
            if stage == last:
                add(left, 0, -1)
            else:
                _update(own, means, scales, noise[at], stage, partials[at], totals[at], base[at], conditional[at], moved[at], steps[at], back[at])
                store(opened, at * _LINE, (stage + 2) * tasks)


@compiled(parallel=True, nogil=True)
def _sweep(codes, place, means, scales, addresses, shapes, noise, members, covariates, nodes, threads):
    """Every lane's sweep of a block of records."""
    lanes, blocks, own = addresses.shape[0], -(-covariates.shape[1] // PEOPLE), covariates.shape[0]
    begun, ended, opened = np.zeros(lanes * _LINE, np.int64), np.zeros(lanes * _LINE, np.int64), np.full(lanes * _LINE, _TERM_TASKS + blocks)
    left, partials, totals = np.full(1, lanes), np.zeros((lanes, blocks, PANEL)), np.zeros((lanes, blocks))
    base, conditional = np.empty((lanes, PANEL, nodes)), np.empty((lanes, PANEL, nodes))
    moved, steps, back = np.zeros((lanes, own)), np.zeros((lanes, PANEL)), np.zeros((lanes, 1 + own))
    for thread in numba.prange(threads):
        _work(
            codes, place, means, scales, addresses, shapes, noise, members, covariates, begun, opened, ended, left, partials, totals, base, conditional, moved,
            steps, back, np.int64(thread) % lanes,
        )


@compiled(parallel=True, nogil=True, error_model="numpy")
def _panel_grams(codes, place, means, scales, rows, signs, mask, spans, grams):
    """Xp'Xp = Z'Z - W W' per panel of the members ``rows``, with Z = M X and their ``spans`` W."""
    for task in numba.prange(grams.shape[0]):
        panel = np.int64(task)
        first, own = panel * PANEL, rows[panel * PANEL : (panel + 1) * PANEL]
        width = own.shape[0]
        gram, buffer, held = np.zeros((width, width)), np.empty(width * PEOPLE), np.empty(PEOPLE, np.int8)
        for low in range(0, mask.shape[0], PEOPLE):
            high = min(low + PEOPLE, mask.shape[0])
            block = buffer[: width * (high - low)].reshape((width, high - low))
            for member in range(width):
                values, out, mean, share = stretch(codes, place[own[member]], low, high, held), block[member], means[own[member]], signs[first + member] / scales[own[member]]
                for i in range(high - low):
                    out[i] = (np.float64(values[i]) - mean) * share * mask[low + i]
            gram += np.dot(block, block.T)
        across = spans[first : first + width]
        grams[panel, :width, :width] = gram - np.dot(across, across.T)


class HostSweeps:
    """Sweeps of M traits over every member in the order of ``layout``, their moments kept from one sweep to the next.

    Per trait: ``grams`` its panels' cache, ``names`` its number there, ``masks`` M (n), ``residuals`` r (n, in the projected space), ``log_density`` its classes'
    log pi (C x K) and ``grid`` their nodes (C x K), ``log_scale`` log u_j, ``squares`` ||xp_j||^2 and ``mean`` per member (members x M),
    ``covariate_factors`` F (k x k), F F' = (C'M^2 C)^+, and ``regressions`` X'M^2 C F of the groups' columns (groups x k)."""

    def __init__(
        self, layout: SweepLayout, *, grams: Sequence[PanelGrams], names: Sequence[int], masks: np.ndarray, residuals: np.ndarray, log_density: Sequence[np.ndarray],
        grid: Sequence[np.ndarray], log_scale: np.ndarray, squares: np.ndarray, mean: np.ndarray, covariate_factors: Sequence[np.ndarray], regressions: Sequence[np.ndarray],
    ) -> None:
        members, models = np.concatenate([block.members for block in layout.blocks]), len(names)
        starts = np.concatenate([np.full(block.members.shape[0], block.start) for block in layout.blocks])
        self.layout, self.names, self._grams, self._members = layout, names, grams, members
        self.covariates, self._offset, self._ahead = layout.devices[0].covariates_t, 0, iter(layout.blocks)
        group, sign = layout.group[members], layout.sign[members]
        classes = np.empty(layout.group.shape[0], dtype=np.int64)
        for device in layout.devices:
            classes[device.members] = device.classes

        def by_trait(values: np.ndarray) -> np.ndarray:
            return np.ascontiguousarray(values[members].T)

        self._held = {
            "rows": np.repeat((group - starts)[None], models, axis=0), "classes": np.repeat(classes[members][None], models, axis=0), "signs": np.repeat(sign[None], models, axis=0),
            "squares": by_trait(squares), "log_scale": by_trait(log_scale), "mean": by_trait(mean), **{name: np.empty((models, members.size)) for name in MOMENTS[1:]},
            "pieces": np.empty((models, members.size, PIECE_COLUMNS)), "spans": np.stack([own[group] * sign[:, None] for own in regressions]),
            "mask": np.array(masks, dtype=np.float64), "residual": np.array(residuals, dtype=np.float64), "factor": np.stack(covariate_factors).astype(np.float64),
        }
        self._nodes = {"density": [np.array(values, dtype=np.float64) for values in log_density], "grid": [np.array(values, dtype=np.float64) for values in grid]}
        self.shapes = np.array([values.shape for values in self._nodes["grid"]], dtype=np.int64)
        self._strides = {name: values.nbytes // max(1, values.shape[0] * values.shape[1]) for name, values in self._held.items() if name in _BY_MEMBER}
        self._begins = {name: np.array([one.ctypes.data for one in values], dtype=np.int64) for name, values in (self._held | self._nodes).items()}

    @property
    def model_count(self) -> int:
        return len(self.names)

    def begin(self, noise: np.ndarray) -> None:
        """One sweep of each trait at its ``noise`` sigma^2 begins: ``step`` with every block in order, then ``end``."""
        self.noise, self._offset, self._ahead = np.array(noise, dtype=np.float64), 0, iter(self.layout.blocks)

    def lanes(self, start: int, tile: Any) -> tuple[np.ndarray, int, list[np.ndarray]]:
        """The addresses of each trait's ``Lane`` for the next block, whose first variant is ``start``, its members' number, and the Grams, which must outlive them."""
        block = next(self._ahead, None)
        if block is None or int(start) != block.start:
            raise ValueError("a block's tile is not where the sweep's layout places it")
        own = slice(self._offset, self._offset + block.members.shape[0])
        grams = self._grams_of(block.members, own, tile)
        at = self._begins | {name: self._begins[name] + own.start * stride for name, stride in self._strides.items()}
        at["grams"] = np.array([one.ctypes.data for one in grams], dtype=np.int64)
        self._offset = own.stop
        return np.column_stack([at[name] for name in Lane._fields]), block.members.shape[0], grams

    def _grams_of(self, members: np.ndarray, own: slice, tile: Any) -> list[np.ndarray]:
        """Each trait's Grams of a block's panels, kept from an earlier sweep (``PanelGrams``) or built from the codes."""
        name, codes, found = np.ascontiguousarray(members, dtype=np.int64).tobytes(), tile.host_codes, []
        for model, (cache, number) in enumerate(zip(self._grams, self.names)):
            grams = cache.find(HOST, (number, name))
            if grams is None:
                grams = np.zeros((-(-members.shape[0] // PANEL), PANEL, PANEL))
                _launch_blas(
                    _panel_grams, codes.packed.arrays, codes.place, codes.means, codes.scales, self._held["rows"][model, own], self._held["signs"][model, own],
                    self._held["mask"][model], self._held["spans"][model, own], grams,
                )
                cache.keep(HOST, (number, name), grams)
            found.append(grams)
        return found

    def step(self, start: int, tile: Any) -> None:
        """The next block of this sweep alone."""
        sweep_block([self], start, tile)

    def end(self) -> tuple[np.ndarray, np.ndarray]:
        """After the sweep's last block: (the residuals (M, n), the ELBO pieces' totals (M, PIECE_COLUMNS))."""
        if next(self._ahead, None) is not None:
            raise ValueError("a sweep ends before its last block")
        return self.residuals(), np.stack([pieces.sum(axis=0) for pieces in self._held["pieces"]])

    def residuals(self, models: slice = slice(None)) -> np.ndarray:
        """Each of ``models``' residual after the last sweep, (M, n)."""
        return self._held["residual"][models].copy()

    def moments(self, models: slice = slice(None)) -> dict[str, np.ndarray]:
        """Each of ``MOMENTS`` of ``models`` after the last sweep, (members, M)."""
        found = {}
        for name in MOMENTS:
            own = self._held[name][models]
            found[name] = np.empty(own.shape[::-1])
            found[name][self._members] = own.T
        return found


def sweep_block(sweeps: Sequence[HostSweeps], start: int, tile: Any) -> None:
    """The next block of each of ``sweeps``, whose first variant is ``start``: all their traits and orders side by side."""
    lanes, codes = [one.lanes(start, tile) for one in sweeps], tile.host_codes
    addresses, shapes = np.concatenate([at for at, _members, _grams in lanes]), np.concatenate([one.shapes for one in sweeps])
    launch(
        _sweep, codes.packed.arrays, codes.place, codes.means, codes.scales, addresses, shapes, np.concatenate([one.noise for one in sweeps]), lanes[0][1],
        sweeps[0].covariates, int(shapes[:, 1].max()), numba.get_num_threads(),
    )
