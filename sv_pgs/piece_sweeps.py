"""Mean-field sweeps of many models side by side on the host, a piece of ``PIECE`` neighbouring members at a time.

One product with the genotypes gives every model x_j'u for a piece's members, u = W (z - X m - C g) its weighted residual. Inside the piece a model
visits the members in its own turns, and each step is taken off the products of all members by one table of correlations, the same for every model.
One product then moves every u by the steps as they were made. So the table has no part in what a solve ends at, where every step is 0, and the exact
change of a model's objective over the piece is known. A model whose people have other correlations than all goes only a part of its way where the
whole of it might raise the objective, so no piece makes a model worse.

With F = ||r||^2 / (2 s) + sum_j D_j the objective to lower, D_j = KL_j + w_j v_j / 2 the law's part, w_j = ||x_j||^2 / s and s the noise, the steps d move F by

    C + Q / 2,  C = sum_j (D_j' - D_j) - d'X'u / s,  Q = d'X'W X d / s (X without the covariates' part).

A law whose mean goes a part a of the way costs no more than that part of KL_j + w_j (m_j^2 + v_j) / 2, convex in the mean, so F moves by at most
a (C + S / 2) + a^2 (Q - S) / 2 with S = sum_j w_j d_j^2. The table foresees Q~ in place of Q. With E = -2 C - S the length a = E / (E + Q - Q~) makes that at
most -a^2 times the fall foreseen, and is 1 where the table is exact. Where E <= 0 no length is sure to lower F: then nothing moves, and half as many members go
together; a piece that goes its whole way takes twice as many the next time. One member's step needs no table, so a model never gets stuck.
A model's first sweep compares with the laws that have the means it starts from, so it makes none worse either.

The models may differ in people, noise, lattice and turns. Each one's sums are its own and run in one order, whichever models stand beside it
(``HostCodes.share``).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, fields
from typing import Any, Sequence

import numba
import numpy as np

from sv_pgs.column_space import column_space
from sv_pgs.compiled import compiled
from sv_pgs.device_sweep import MOMENTS, PIECE_COLUMNS
from sv_pgs.host_kernels import HostCodes, _column_sums, _launch_blas, launch
from sv_pgs.mean_field import _node_term, law_moments
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.packed_codes import room, stretch

PIECE = 1024
"""The members that share one table of correlations."""

_SQUARE = 64
"""The members on a side of the part of a table that one task makes."""

_SAMPLES = 1024
"""The samples of a task, whatever their number and the threads', so that every sum over the samples runs in one order."""

_SINGLE, _DOUBLE = float(np.finfo(np.float32).eps), float(np.finfo(np.float64).eps)

_UNIT = 1.0 / np.iinfo(np.int16).max
"""What 1 in a table stands for: a correlation takes 16 bits."""

_KL, _SIZE, _MEAN, _VARIANCE, _SHIFT, _THIRD, _FOURTH = range(7)
"""What a law leaves per member, on the second axis of the laws held. ``_SIZE`` is that of the KL term's pieces."""

_QUANTITIES = _FOURTH + 1


class Pieces:
    """The blocks' members in the order of their visits, cut into pieces of ``PIECE``: a piece's members in their own order, whichever order they are
    visited in, and each piece's ``turns``. Orders with equal ``key`` have the same pieces, so their models can share sweeps and tables."""

    def __init__(self, member_blocks: Sequence[np.ndarray]) -> None:
        visits = [np.split(members, range(PIECE, members.shape[0], PIECE)) if members.shape[0] else [] for members in member_blocks]
        own = [np.sort(run) for runs in visits for run in runs]
        self.of_block = [len(runs) for runs in visits]
        self.bounds = np.concatenate([[0], np.cumsum([run.shape[0] for run in own], dtype=np.int64)]).astype(np.int64)
        self.members = np.concatenate(own) if own else np.zeros(0, dtype=np.int64)
        self.turns = np.concatenate([np.searchsorted(sorted_run, run) for sorted_run, run in zip(own, (run for runs in visits for run in runs))] or [self.members]).astype(np.int64)
        self.key = hashlib.blake2b(b"".join(run.tobytes() + b"|" for run in own)).digest()


@compiled(nogil=True)
def _standard(codes, mean, scale, out):
    for i in range(out.shape[0]):
        out[i] = (np.float64(codes[i]) - mean) / scale


@compiled(parallel=True, nogil=True)
def _products(codes, samples, place, means, scales, across, pairs, table):
    """table = X'X - across across' for the standardized columns X of the codes' records ``place``, a square of members for each of ``pairs`` and its mirror."""
    for task in numba.prange(pairs.shape[0]):
        rows, columns = pairs[task, 0] * _SQUARE, pairs[task, 1] * _SQUARE
        height, width = min(_SQUARE, place.shape[0] - rows), min(_SQUARE, place.shape[0] - columns)
        total = np.zeros((height, width))
        left, right = np.empty(height * _SAMPLES, dtype=np.float32), np.empty(width * _SAMPLES, dtype=np.float32)
        held = np.empty(room(_SAMPLES), np.int8)
        for first in range(0, samples, _SAMPLES):
            last = min(first + _SAMPLES, samples)
            upper, lower = left[: height * (last - first)].reshape((height, last - first)), right[: width * (last - first)].reshape((width, last - first))
            for i in range(height):
                _standard(stretch(codes, place[rows + i], first, last, held), means[rows + i], scales[rows + i], upper[i])
            for i in range(width):
                _standard(stretch(codes, place[columns + i], first, last, held), means[columns + i], scales[columns + i], lower[i])
            total += np.dot(upper, lower.T)
        for i in range(height):
            for k in range(width):
                value = total[i, k]
                for c in range(across.shape[1]):
                    value -= across[rows + i, c] * across[columns + k, c]
                table[rows + i, columns + k] = value
                table[columns + k, rows + i] = value


def correlations(codes: HostCodes, basis: np.ndarray) -> np.ndarray:
    """The correlations of the columns of ``codes`` without their part in the span of the orthonormal ``basis`` [samples, k], in single precision.
    A column that the basis spans to half of its digits has none."""
    count = codes.place.shape[0]
    squares = -(-count // _SQUARE)
    table, across = np.empty((count, count)), codes.back(basis)
    pairs = np.array([(row, column) for row in range(squares) for column in range(row, squares)], dtype=np.int64)
    _launch_blas(_products, codes.codes, codes.samples, codes.place, codes.means, codes.scales, across, pairs, table)
    own = np.diagonal(table).copy()
    varies = own > np.sqrt(_SINGLE) * (own + np.einsum("jk,jk->j", across, across))
    root = np.sqrt(1.0 / np.where(varies, own, np.inf))
    table *= root[:, None]
    table *= root
    np.fill_diagonal(table, 1.0)
    return table.astype(np.float32)


def table_bytes(members: int) -> int:
    """The host's bytes that the tables of ``members`` take at the most, for any number of models."""
    return np.dtype(np.int16).itemsize * members * min(PIECE, members)


class _Tables:
    """The table of each of ``pieces``, made when a sweep first comes to it. Their memory is one mandatory lease, taken whole before the first."""

    def __init__(self, pieces: Pieces) -> None:
        self._widths = np.diff(pieces.bounds)
        self._starts = np.concatenate([[0], np.cumsum(self._widths**2)])
        count, broker = int(self._starts[-1]), current_broker()
        if broker is not None:
            broker.reserve(HOST, np.dtype(np.int16).itemsize * count, "the correlations within pieces of records").release_with(self)
        self._entries, self._made = np.empty(count, dtype=np.int16), np.zeros(self._widths.shape[0], dtype=bool)

    def of(self, piece: int, codes: HostCodes, basis: np.ndarray) -> np.ndarray:
        """The correlations of ``piece``, whose records have ``codes``, in ``_UNIT``."""
        table = self._entries[self._starts[piece] : self._starts[piece + 1]].reshape(self._widths[piece], -1)
        if not self._made[piece]:
            table[:] = np.rint(correlations(codes, basis) / np.float32(_UNIT))
            self._made[piece] = True
        return table


@compiled(nogil=True, error_model="numpy")
def _law(h, omega, log_scale, log_density, grid, base, conditional, weights):
    """The law at shift ``h``, as ``law_moments`` gives it, on a model's own nodes."""
    for node in range(base.shape[0]):
        log_variance = log_scale + grid[node]
        base[node], conditional[node] = _node_term(np.exp(log_variance), log_variance, omega, log_density[node])
    return law_moments(h, base, conditional, weights)


@compiled(nogil=True)
def _add_row(step, row, out):
    for i in range(out.shape[0]):
        out[i] += step * np.float32(row[i])


@compiled(parallel=True, nogil=True, error_model="numpy")
def _walk(products, signs, table, turns, begins, ends, models, classes, squares, log_scale, log_density, grid, node_counts, noise, held, steps, laws, sums):
    """Each of ``models``' members in its turns ``begins`` to ``ends``: their laws given the members before, beside the ``held`` ones, their ``steps``, and in
    ``sums`` C, S, Q~ and the size of the terms of C."""
    for one in numba.prange(models.shape[0]):
        k = np.int64(one)
        model = models[k]
        count, s = node_counts[model], noise[model]
        base, conditional, weights = np.empty(count), np.empty(count), np.empty(count)
        moved = np.zeros(table.shape[0], dtype=np.float32)
        change = square = foreseen = size = 0.0
        steps[k] = 0.0
        for turn in range(begins[k], ends[k]):
            j = turns[k, turn]
            own, mean = squares[model, j], held[model, _MEAN, j]
            omega, root, product = own / s, signs[j] * np.sqrt(own), signs[j] * products[j, k]
            h = (product - root * np.float64(moved[j]) + own * mean) / s
            log_normalizer, m, v, third, fourth = _law(
                h, omega, log_scale[model, j], log_density[model, classes[j], :count], grid[model, classes[j], :count], base, conditional, weights,
            )
            step = m - mean
            steps[k, j] = step
            _add_row(np.float32(root * step * _UNIT), table[j], moved)
            pull, shrink = h * m, 0.5 * omega * (m * m + v)
            kl, along = pull - shrink - log_normalizer, step * product / s
            laws[k, _KL, j], laws[k, _SIZE, j] = kl, abs(pull) + shrink + abs(log_normalizer)
            laws[k, _MEAN, j], laws[k, _VARIANCE, j], laws[k, _SHIFT, j], laws[k, _THIRD, j], laws[k, _FOURTH, j] = m, v, h, third, fourth
            change += kl - held[model, _KL, j] + 0.5 * omega * (v - held[model, _VARIANCE, j]) - along
            square += omega * step * step
            size += laws[k, _SIZE, j] + abs(along)
        for turn in range(begins[k], ends[k]):
            j = turns[k, turn]
            foreseen += signs[j] * np.sqrt(squares[model, j]) * steps[k, j] * np.float64(moved[j]) / s
        sums[k, 0], sums[k, 1], sums[k, 2], sums[k, 3] = change, square, foreseen, size


@compiled(nogil=True, error_model="numpy")
def _law_with_mean(wanted, h, omega, log_scale, log_density, grid, base, conditional, weights, out):
    """``out``: the law's quantities where its mean is ``wanted``, looked for from the shift ``h``. The mean rises with the shift, at the rate of the variance.
    So Newton's steps, and the middle of two shifts whose means lie on either side where such a step leaves them or isn't half of the one before the last."""
    low, high, before, last = -np.inf, np.inf, np.inf, np.inf
    while True:
        log_normalizer, m, v, third, fourth = _law(h, omega, log_scale, log_density, grid, base, conditional, weights)
        reach = max(np.sqrt(omega), abs(h))
        missing, least = (wanted - m) / v, 4.0 * _DOUBLE * reach
        if not (least < abs(missing) < np.inf):
            break
        if m > wanted:
            high = h
        else:
            low = h
        following = h + min(max(missing, -reach), reach)
        if high - low < np.inf and not (low < following < high and abs(following - h) <= 0.5 * before):
            following = 0.5 * (low + high)
        before, last = last, abs(following - h)
        if not last > least:
            break
        h = following
    pull, shrink = h * wanted, 0.5 * omega * (wanted * wanted + v)
    out[_KL], out[_SIZE] = pull - shrink - log_normalizer, abs(pull) + shrink + abs(log_normalizer)
    out[_MEAN], out[_VARIANCE], out[_SHIFT], out[_THIRD], out[_FOURTH] = wanted, v, h, third, fourth


@compiled(parallel=True, nogil=True, error_model="numpy")
def _shorten(which, turns, begins, ends, models, classes, squares, log_scale, log_density, grid, node_counts, noise, held, steps, laws):
    """The laws of the models at ``which`` become those whose means are the held ones plus ``steps``, already shortened."""
    for one in numba.prange(which.shape[0]):
        k = which[np.int64(one)]
        model = models[k]
        count = node_counts[model]
        base, conditional, weights = np.empty(count), np.empty(count), np.empty(count)
        for turn in range(begins[k], ends[k]):
            j = turns[k, turn]
            _law_with_mean(
                held[model, _MEAN, j] + steps[k, j], held[model, _SHIFT, j], squares[model, j] / noise[model], log_scale[model, j],
                log_density[model, classes[j], :count], grid[model, classes[j], :count], base, conditional, weights, laws[k, :, j],
            )


@compiled(parallel=True, nogil=True, error_model="numpy")
def _begin_laws(models, classes, squares, log_scale, log_density, grid, node_counts, noise, held):
    """The laws that ``models`` start from: those with the means they hold, looked for from the shifts they hold."""
    members = classes.shape[0]
    for task in numba.prange(models.shape[0] * (-(-members // _SQUARE))):
        model, first = models[np.int64(task) // (-(-members // _SQUARE))], np.int64(task) % (-(-members // _SQUARE)) * _SQUARE
        count = node_counts[model]
        base, conditional, weights = np.empty(count), np.empty(count), np.empty(count)
        for j in range(first, min(first + _SQUARE, members)):
            _law_with_mean(
                held[model, _MEAN, j], held[model, _SHIFT, j], squares[model, j] / noise[model], log_scale[model, j],
                log_density[model, classes[j], :count], grid[model, classes[j], :count], base, conditional, weights, held[model, :, j],
            )


@compiled(parallel=True, nogil=True)
def _settle(which, turns, begins, ends, models, laws, held):
    for one in numba.prange(which.shape[0]):
        k = which[np.int64(one)]
        for quantity in range(laws.shape[1]):
            for turn in range(begins[k], ends[k]):
                j = turns[k, turn]
                held[models[k], quantity, j] = laws[k, quantity, j]


@compiled(parallel=True, nogil=True, fastmath={"contract"})
def _move(image, carried, weights, covariates, factors, across, parts, curvature, sums):
    """carried -= W (image - C a) with a = F F' C'W image, and per column d'X'W X d without the covariates' part (``curvature``) and the new column ``sums``.
    The image is left 0. ``across`` [task, k, column] and ``parts`` [task, 2, column] are the tasks' sums, added in their order."""
    samples, columns = image.shape
    count = covariates.shape[1]
    for task in numba.prange(parts.shape[0]):
        first, part, scaled = np.int64(task) * _SAMPLES, across[task], np.empty(columns)
        part[:] = 0.0
        for i in range(first, min(first + _SAMPLES, samples)):
            for k in range(columns):
                scaled[k] = weights[i, k] * image[i, k]
            for c in range(count):
                value = covariates[i, c]
                for k in range(columns):
                    part[c, k] += value * scaled[k]
    steps = np.zeros((count, columns))
    for k in range(columns):
        for direction in range(count):
            along = 0.0
            for c in range(count):
                total = 0.0
                for task in range(parts.shape[0]):
                    total += across[task, c, k]
                along += factors[k, c, direction] * total
            for c in range(count):
                steps[c, k] += factors[k, c, direction] * along
    for task in numba.prange(parts.shape[0]):
        first, part, line = np.int64(task) * _SAMPLES, parts[task], np.empty(columns)
        part[:] = 0.0
        for i in range(first, min(first + _SAMPLES, samples)):
            for k in range(columns):
                line[k] = image[i, k]
                image[i, k] = 0.0
            for c in range(count):
                value = covariates[i, c]
                for k in range(columns):
                    line[k] -= value * steps[c, k]
            for k in range(columns):
                step = weights[i, k] * line[k]
                carried[i, k] -= step
                part[0, k] += step * line[k]
                part[1, k] += carried[i, k]
    for k in range(columns):
        curvature[k] = sums[k] = 0.0
        for task in range(parts.shape[0]):
            curvature[k] += parts[task, 0, k]
            sums[k] += parts[task, 1, k]


@dataclass(frozen=True)
class Part:
    """Some models between two sweeps, on the first axis of every array: ``masks`` W^1/2 and ``residuals`` W^1/2 (z - X m - C g) [M, n], ``factors`` F [M, k, k]
    with F F' = (C'W C)^+, ``log_density`` and ``grid`` [M, classes, nodes], of which the first ``node_counts`` are a model's own, ``log_scale`` and
    ``squares`` ||x_j||^2 [M, members], the laws ``held`` [M, quantity, members], and how many members of a piece go ``together`` [M, pieces]. The members are in
    the order of their ``pieces``, one ``Pieces`` a model."""

    pieces: tuple[Pieces, ...]
    masks: np.ndarray
    residuals: np.ndarray
    factors: np.ndarray
    log_density: np.ndarray
    grid: np.ndarray
    node_counts: np.ndarray
    log_scale: np.ndarray
    squares: np.ndarray
    held: np.ndarray
    together: np.ndarray


def entering(
    pieces: Pieces, *, masks: np.ndarray, residuals: np.ndarray, factors: Sequence[np.ndarray], log_density: np.ndarray, grid: np.ndarray, log_scale: np.ndarray,
    squares: np.ndarray, mean: np.ndarray, shift: np.ndarray,
) -> Part:
    """Models before their first sweep at this prior: ``log_scale``, ``squares``, ``mean`` and ``shift`` [members, M] in the members' own order. Their laws are
    those with these means (``PieceSweeps.begin``); the shifts are only where the search for them begins."""
    models, members = masks.shape[0], pieces.members
    held = np.full((models, _QUANTITIES, members.shape[0]), np.nan)
    held[:, _MEAN], held[:, _SHIFT] = mean[members].T, shift[members].T
    return Part(
        pieces=(pieces,) * models, masks=masks, residuals=residuals, factors=np.stack(factors), log_density=log_density, grid=grid,
        node_counts=np.full(models, grid.shape[-1], dtype=np.int64), log_scale=log_scale[members].T, squares=squares[members].T, held=held,
        together=np.full((models, pieces.bounds.shape[0] - 1), PIECE, dtype=np.int64),
    )


def swept_bytes(members: int, samples: int) -> int:
    """The host's bytes of one model in sweeps: its ``Part`` as it was and beside the others', and its columns of weights, image and residuals."""
    per_member = 2 * (_QUANTITIES + len(("log_scale", "squares")))
    per_sample = 2 * len(("masks", "residuals")) + len(("weights", "image", "carried"))
    return np.dtype(np.float64).itemsize * (per_member * members + per_sample * samples)


def _joined(parts: Sequence[Part]) -> Part:
    """All parts' models in one; a shorter lattice's arrays end in zeros, which no kernel reads."""
    nodes = max(part.grid.shape[-1] for part in parts)

    def of(name: str) -> Any:
        values = [getattr(part, name) for part in parts]
        if name == "pieces":
            return sum(values, ())
        if name in ("log_density", "grid"):
            values = [np.pad(own, ((0, 0), (0, 0), (0, nodes - own.shape[-1]))) for own in values]
        return np.ascontiguousarray(np.concatenate(values))

    return Part(**{field.name: of(field.name) for field in fields(Part)})


class PieceSweeps:
    """Sweeps of the models of ``parts`` over ``source``'s genotypes, their laws and residuals kept from one to the next, with
    ``device_sweep.PanelSweeps``' calls. ``group``, ``sign``, ``class_index``: each member's column, its sign there and its prior class."""

    def __init__(self, source: Any, group: np.ndarray, sign: np.ndarray, class_index: np.ndarray, covariates: np.ndarray, parts: Sequence[Part]) -> None:
        self._pieces = parts[0].pieces[0]
        if any(own.key != self._pieces.key for part in parts for own in part.pieces):
            raise ValueError("models that share a sweep need the same pieces")
        self._models = _joined(parts)
        members = self._pieces.members
        kept, name = source.kept(), (_Tables, self._pieces.key)
        if name not in kept:
            kept[name] = _Tables(self._pieces)
        self._tables: _Tables = kept[name]
        self._rows, self._signs = np.asarray(group, dtype=np.int64)[members], np.asarray(sign, dtype=np.float64)[members]
        self._classes = np.asarray(class_index, dtype=np.int64)[members]
        self._covariates = np.ascontiguousarray(covariates, dtype=np.float64)
        self._basis = np.ascontiguousarray(column_space(self._covariates)[0])
        self._weights = np.ascontiguousarray(np.square(self._models.masks).T)
        self._image = np.zeros(self._weights.shape)

    @property
    def model_count(self) -> int:
        return len(self._models.pieces)

    def part(self, models: Any = slice(None)) -> Part:
        """``models`` as they stand after a sweep, to go on beside others."""
        rows = np.arange(self.model_count)[models]
        arrays = {field.name: getattr(self._models, field.name)[rows] for field in fields(Part) if field.name != "pieces"}
        return Part(pieces=tuple(self._models.pieces[row] for row in rows), **arrays)

    def begin(self, noise: np.ndarray) -> None:
        """One sweep of each model at its ``noise`` begins: ``step`` with every block in order, then ``end``. It begins from the residuals as ``end`` gives them,
        so a model that goes on elsewhere (``part``) goes on to the bit."""
        self._noise, self._ahead, self._next = np.array(noise, dtype=np.float64), iter(self._pieces.of_block), 0
        self._carried = np.ascontiguousarray((self._models.masks * self._models.residuals).T)
        self._sums = _column_sums(self._carried)
        state = self._models
        entered = np.flatnonzero(np.isnan(state.held[:, _VARIANCE]).all(axis=1))
        if entered.size:
            launch(_begin_laws, entered, self._classes, state.squares, state.log_scale, state.log_density, state.grid, state.node_counts, self._noise, state.held)

    def step(self, start: int, tile: Any) -> None:
        """The next block, whose first column is ``start``."""
        count = next(self._ahead, None)
        if count is None:
            raise ValueError("a sweep has no block left")
        for number in range(self._next, self._next + count):
            here = slice(*self._pieces.bounds[number : number + 2])
            rows = self._rows[here] - start
            if rows.min() < 0 or rows.max() >= tile.host_codes.place.shape[0]:
                raise ValueError("a block's tile is not where the sweep's pieces place it")
            self._sweep_piece(number, here, tile.host_codes.part(rows))
        self._next += count

    def end(self) -> tuple[np.ndarray, np.ndarray]:
        """After the last block: (the residuals [M, n], the totals [M, ``PIECE_COLUMNS``] of the ELBO's pieces)."""
        if next(self._ahead, None) is not None:
            raise ValueError("a sweep ends before its last block")
        totals = np.empty((self.model_count, PIECE_COLUMNS))
        for model, (held, squares) in enumerate(zip(self._models.held, self._models.squares)):
            totals[model] = held[_KL].sum(), (squares * held[_VARIANCE]).sum(), held[_SIZE].sum()
        masks = self._models.masks
        np.divide(self._carried.T, masks, out=self._models.residuals, where=masks > 0.0)
        return self.residuals(), totals

    def _sweep_piece(self, number: int, here: slice, codes: HostCodes) -> None:
        count, table = here.stop - here.start, self._tables.of(number, codes, self._basis)
        done, together, whole = np.zeros(self.model_count, dtype=np.int64), self._models.together[:, number], np.ones(self.model_count, dtype=bool)
        while (left := np.flatnonzero(done < count)).size:
            ends = np.minimum(done[left] + together[left], count)
            lengths = self._advance(here, codes, table, left, done[left], ends)
            refused = lengths == 0.0
            whole[left] &= lengths == 1.0
            together[left[refused]] = (ends - done[left])[refused] // 2
            done[left] = np.where(refused, done[left], ends)
        together[whole] = np.minimum(2 * together[whole], PIECE)

    def _advance(self, here: slice, codes: HostCodes, table: np.ndarray, models: np.ndarray, begins: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """The members ``begins`` to ``ends`` in each of ``models``' turns go together. Returns the part of its way that each went, 0 where it did not move."""
        chosen = slice(None) if models.size == self.model_count else models
        state, shape = self._models, (models.size, here.stop - here.start)
        products = codes.back(np.ascontiguousarray(self._carried[:, chosen]), self._sums[chosen])
        turns = np.ascontiguousarray(np.stack([state.pieces[model].turns[here] for model in models]))
        steps, laws, sums = np.zeros(shape), np.empty((shape[0], _QUANTITIES, shape[1])), np.empty((models.size, 4))
        # The kernels take whole arrays with the members last.
        prior = models, self._classes[here], state.squares[:, here], state.log_scale[:, here], state.log_density, state.grid, state.node_counts, self._noise
        held = state.held[:, :, here]
        launch(_walk, products, self._signs[here], table, turns, begins, ends, *prior, held, steps, laws, sums)
        curvature = self._move_by(codes, here, models, steps) / self._noise[models]
        change, square, foreseen, size = sums.T
        with np.errstate(invalid="ignore", over="ignore"):
            # A table's entry is off by its rounding, so the curvature it foresees by at most its width times that; and C by its terms' sum.
            rounding = 0.5 * PIECE * (0.5 * _UNIT + _SINGLE) * square + (state.node_counts[models] + shape[1]) * _DOUBLE * size
            excess, room = curvature - foreseen, -(2.0 * change + square)
            exceeds = (ends - begins > 1) & (0.5 * excess > rounding)
            refused = exceeds & ~(room > 0.0) & (change + 0.5 * curvature > rounding)
            short = exceeds & (room > 0.0)
            lengths = np.where(short, room / (room + excess), np.where(refused, 0.0, 1.0))
        back = np.flatnonzero(lengths < 1.0)
        if back.size:
            self._move_by(codes, here, models[back], (lengths[back] - 1.0)[:, None] * steps[back])
            steps *= lengths[:, None]
            launch(_shorten, np.flatnonzero(short), turns, begins, ends, *prior, held, steps, laws)
        launch(_settle, np.flatnonzero(~refused), turns, begins, ends, models, laws, held)
        return lengths

    def _move_by(self, codes: HostCodes, here: slice, models: np.ndarray, steps: np.ndarray) -> np.ndarray:
        """The ``models``' residuals after their members' ``steps``, and d'X'W X d of each."""
        whole = models.size == self.model_count
        image, carried, weights = (
            (self._image, self._carried, self._weights) if whole
            else (np.zeros((self._image.shape[0], models.size)), np.ascontiguousarray(self._carried[:, models]), np.ascontiguousarray(self._weights[:, models]))
        )
        codes.accumulate(np.ascontiguousarray((steps * self._signs[here]).T), image)
        tasks, sums, curvature = -(-image.shape[0] // _SAMPLES), np.empty(models.size), np.empty(models.size)
        across, parts = np.empty((tasks, self._covariates.shape[1], models.size)), np.empty((tasks, 2, models.size))
        launch(_move, image, carried, weights, self._covariates, self._models.factors[models], across, parts, curvature, sums)
        self._sums[models] = sums
        if not whole:
            self._carried[:, models] = carried
        return curvature

    def residuals(self, models: slice = slice(None)) -> np.ndarray:
        """Each of ``models``' residual W^1/2 (z - X m - C g) after the last sweep, [M, n]."""
        return self._models.residuals[models].copy()  # the next sweep's end writes to its own

    def moments(self, models: slice = slice(None)) -> dict[str, np.ndarray]:
        """Each of ``MOMENTS`` of ``models`` after the last sweep, [members, M]."""
        found = {}
        for name, quantity in zip(MOMENTS, (_MEAN, _VARIANCE, _SHIFT, _THIRD, _FOURTH), strict=True):
            values = self._models.held[models, quantity]
            found[name] = np.empty(values.shape[::-1])
            found[name][self._pieces.members] = values.T
        return found
