"""Mean-field sweeps of many models side by side on the host, a piece of ``PIECE`` neighbouring members at a time.

One product with the genotypes gives every model x_j'u for a piece's members, u = W (z - X m - C g) its weighted residual. Inside the piece a model
visits the members in its own turns, and each step is taken off the products of all members by one table of correlations, the same for every model. It goes
over them again while that gains more in its time than the visit has so far (``_PRODUCTS``), as each model finds for itself.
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

Sweeps slow down at a saddle of F and gain more again behind it (``PieceSweeps.onward``). In the means, each in its law's standard deviations, F's second derivative is
(1 - A^2) + A R A with A^2 = w_j v_j on the diagonal and R the correlations. R is never negative, so F falls both ways from a flat place only where some w_j v_j is above 1:
where a law has two far modes, and a neighbour that could have the effect as well.

The models may differ in people, covariates, classes, noise, lattice and turns. Each one's sums are its own and run in one order, whichever models stand beside it
and however many threads there are.
"""
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, fields, replace
from functools import cached_property
from typing import Any, Callable, Iterator, NamedTuple, Sequence

import numba
import numpy as np

from sv_pgs.compiled import compiled
from sv_pgs.device_sweep import MOMENTS, PIECE_COLUMNS
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.host_kernels import _launch_blas, launch, row_sums
from sv_pgs.dual_solve import BlockWork
from sv_pgs.memory_broker import HOST, MemoryBroker, current_broker, to_host
from sv_pgs.shared_codes import SharedCodes
from sv_pgs.shared_crosses import WHOLE, Crosses, covariance, cross_bytes, crosses, without
from sv_pgs.shared_rows import SharedRows, column_sums

PIECE = 1024
"""The members that share one table of correlations."""

_LENGTHS = 2.0 ** np.arange(-6.0, 4.0)
"""The lengths tried along each way that may lead further, in standard deviations of the laws. Which are tried decides only how much of a fall is found."""

_SQUARE = 128
"""The members whose first laws one task makes."""

_SIDE = 64
"""The rows and columns of a table that are written together with their mirror image: both squares stay in a core's cache."""

_SAMPLES = 1024
"""The samples of a task, whatever their number and the threads', so that every sum over the samples runs in one order."""

_SINGLE, _DOUBLE = float(np.finfo(np.float32).eps), float(np.finfo(np.float64).eps)

_UNIT = 1.0 / np.iinfo(np.int16).max
"""What 1 in a table stands for: a correlation takes 16 bits."""

_LOWEST = np.ceil(np.log(np.finfo(np.float64).tiny))
"""Below this an exponential counts as this one's, 10^-307 or so, for beside a law's largest weight, near 1, it is nothing."""

_LN2_HIGH, _LN2_LOW = 0.693147180369123816490, 1.90821492927058770002e-10
"""log 2 in two parts: the first has 32 bits, so its product with an exponent is exact."""

_PER_LN2 = 1.0 / np.log(2.0)

_NO_PRECISION = np.sqrt(np.finfo(np.float64).tiny)
"""A precision below this adds nothing to a node's own, so it counts as this one: a record that the covariates span has none."""

_ROUNDS = 1.5 * 2.0**52
"""Added to a small number it leaves the nearest whole one in the lowest bits."""

_PRODUCTS = 10.0
"""What the products with a piece's genotypes take, in passes over its members, at 100,000 people. After p passes a visit has taken ``_PRODUCTS`` + p, and what it has gained in
that time is what the next piece can be expected to gain: a model goes on to it once a pass gains less than its share of that."""

_KL, _SIZE, _MEAN, _VARIANCE, _SHIFT, _LEFT = range(6)
"""What a law leaves per member, on the second axis of the laws held. ``_SIZE`` is that of the KL term's pieces."""

_QUANTITIES = _LEFT + 1

_GOING_ON = (_KL, _MEAN, _VARIANCE, _SHIFT)
"""What a sweep reads of the laws held before it: of each member it writes the others first."""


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


@compiled(parallel=True, nogil=True, error_model="numpy")
def _correlate(own, least, table):
    """``correlations`` from the records' ``Crosses``. A variance of at most ``least`` is what rounding leaves of none."""
    count = table.shape[0]
    root, blocks = np.empty(count), -(-count // _SIDE)
    for j in range(count):
        variance = covariance(own, j, j)
        root[j] = 1.0 / np.sqrt(variance) if variance > least else 0.0
    # The blocks' rows two by two, a short one and a long one, are the same work for every task.
    for pair in numba.prange((blocks + 1) // 2):
        for down in (np.int64(pair), blocks - 1 - np.int64(pair)):
            for across in range(down + 1):
                for j in range(down * _SIDE, min((down + 1) * _SIDE, count)):
                    for k in range(across * _SIDE, min((across + 1) * _SIDE, j)):
                        table[j, k] = table[k, j] = np.int16(np.rint(min(max(covariance(own, j, k) * root[j] * root[k], -1.0), 1.0) / _UNIT))
    for j in range(count):
        table[j, j] = np.int16(np.rint(1.0 / _UNIT))


def correlations(own: Crosses) -> np.ndarray:
    """The records' correlations, in ``_UNIT``, among the people whose ``Crosses`` these are: they follow from the genotypes and the people's shares alone, whatever a model adjusts for. A record that
    doesn't vary among them has none."""
    table = np.empty((own.sums.size, own.sums.size), dtype=np.int16)
    launch(_correlate, own, _DOUBLE * np.square(own.count * CODES_PER_DOSAGE), table)
    return table


def shares_of(weights: np.ndarray) -> np.ndarray | None:
    """The people's ``weights`` as shares of the largest one, in ``WHOLE``; None where all are the same."""
    shares = np.rint(weights * (WHOLE / weights.max())).astype(np.int32)
    return None if (shares == WHOLE).all() else shares


def table_bytes(members: int, people: int) -> int:
    """The host's bytes that everybody's products within the pieces of ``members`` take at the most, for any number of models."""
    piece = max(min(PIECE, members), 1)
    return -(-members * cross_bytes(piece, people) // piece)


class _Genotypes(NamedTuple):
    """A piece's genotypes: the products with its different records, and each member's among them."""

    codes: SharedRows
    record: np.ndarray


class _Tables:
    """The genotypes of each of ``pieces``, and the products of its records with one another, which its table of correlations is made from each time it is asked for. People count by their ``shares``,
    or all alike.

    The products are made when a table is first asked for. Everybody's stay: their memory is one mandatory lease, taken whole before the first. Those by ``shares`` stay as far as the ledger has room and
    nobody needs it for more, and else are made again at every read: they are the same to the bit."""

    def __init__(self, pieces: Pieces, shares: np.ndarray | None = None) -> None:
        self._shares, self._widths, self._lease = shares, np.diff(pieces.bounds), None
        self.made, self._records, self._crosses = dict[int, _Genotypes](), dict[int, np.ndarray](), dict[int, Crosses]()

    def of(self, piece: int, codes: SharedRows, rows: np.ndarray) -> _Genotypes:
        """``piece``, whose members have the ``rows`` of ``codes``."""
        if piece not in self.made:
            own, record = np.unique(rows, return_inverse=True)
            self.made[piece] = _Genotypes(SharedRows(codes.packed, codes.place[own], codes.means[own], codes.scales[own]), record)
            self._records[piece] = record
        return self.made[piece]

    def beside_card(self, piece: int, tile: Any, rows: np.ndarray, array_module: Any) -> None:
        """The products of ``piece``, whose members have the ``rows`` of a ``tile`` on one of several cards: its codes come to the host for them and don't stay."""
        if piece not in self._crosses:
            own, self._records[piece] = np.unique(rows, return_inverse=True)
            chosen = array_module.asarray(own)
            signed = np.ascontiguousarray(to_host(tile.codes_of(chosen)))
            self._make(piece, SharedRows(SharedCodes.of(signed), np.arange(own.shape[0]), to_host(tile.means[chosen]), to_host(tile.scales[chosen])))

    def crosses(self, piece: int) -> Crosses:
        """The products of the different records of ``piece`` with one another."""
        found = self._crosses.get(piece)
        return self._make(piece, self.made[piece].codes) if found is None else found

    def table(self, piece: int) -> np.ndarray:
        """The correlations of the members of ``piece``, in ``_UNIT``."""
        return _among_members(correlations(self.crosses(piece)), self._records[piece])

    def _make(self, piece: int, part: SharedRows) -> Crosses:
        """The products of ``piece``, whose different records are those of ``part``."""
        broker = current_broker()
        if self._shares is None and self._lease is None and broker is not None:
            self._lease = broker.reserve(HOST, sum(cross_bytes(int(width), part.samples) for width in self._widths), "the products within pieces of records")
            self._lease.release_with(self)
        found = self._crosses[piece] = crosses(part, self._shares)
        if self._shares is not None and broker is not None and not self._stays(broker, cross_bytes(found.sums.size, part.samples)):
            self._crosses.pop(piece, None)
        return found

    def _stays(self, broker: MemoryBroker, size: int) -> bool:
        """Whether the ledger has room for ``size`` bytes more of these products. One lease grows with them, for a ledger is slow with very many."""
        if self._lease is not None and self._lease.live:
            if admitted := broker.admits(HOST, size):
                self._lease.resize(self._lease.nbytes + size)
            return admitted
        # What the lease holds on to are the products alone: whoever lets go of these tables gives it back.
        self._lease = broker.admit(HOST, size, "a trait's own products within pieces of records", self._crosses.clear)
        if self._lease is not None:
            self._lease.release_with(self)
        return self._lease is not None


class _TablesOfSome:
    """The tables among the people who have a share, all alike, beside those of everybody (``whole``). At every read only the products among the fewer are made, those with a share or those without. The
    latter's come off everybody's in whole numbers, so both ways give the same table to the bit, and nothing stays."""

    def __init__(self, whole: _Tables, shares: np.ndarray) -> None:
        self._whole, self._off = whole, 2 * np.count_nonzero(shares) > shares.size
        self._fewer = WHOLE - shares if self._off else shares

    def of(self, piece: int, codes: SharedRows, rows: np.ndarray) -> _Genotypes:
        return self._whole.of(piece, codes, rows)

    def table(self, piece: int) -> np.ndarray:
        genotypes = self._whole.made[piece]
        fewer = crosses(genotypes.codes, self._fewer)
        return _among_members(correlations(without(self._whole.crosses(piece), fewer) if self._off else fewer), genotypes.record)


def _among_members(table: np.ndarray, record: np.ndarray) -> np.ndarray:
    """The ``table`` of a piece's different records for its members, whose ``record`` is each one's."""
    return table if np.array_equal(record, np.arange(table.shape[0])) else table[np.ix_(record, record)]


def _tables(source: Any, pieces: Pieces) -> _Tables:
    """The tables of ``pieces``, one set for as long as ``source`` lives."""
    kept, name = source.kept(), (_Tables, pieces.key)
    if name not in kept:
        kept[name] = _Tables(pieces)
    return kept[name]


def _made_tables(source: Any, wanted: list[tuple[Pieces, np.ndarray]]) -> BlockWork:
    """``held_tables`` of each of ``wanted``, in one read of the genotypes."""
    held, begins = [_tables(source, pieces) for pieces, _group in wanted], [np.cumsum([0, *pieces.of_block]) for pieces, _group in wanted]
    block_of = {start: number for number, (start, _stop) in enumerate(source.block_bounds)}

    def block(start: int, _stop: int, tile: Any, _shared: dict, _rows: dict) -> None:
        for tables, (pieces, group), begin in zip(held, wanted, begins):
            for number in range(*begin[block_of[start] : block_of[start] + 2]):
                rows = group[pieces.members[slice(*pieces.bounds[number : number + 2])]] - start
                if tile.host_codes is None:
                    tables.beside_card(number, tile, rows, source.array_module)
                else:
                    tables.of(number, tile.host_codes, rows)
                    tables.crosses(number)

    return BlockWork(block=block, answers=lambda: [tables.table for tables in held])


def held_tables(source: Any, pieces: Pieces, group: np.ndarray) -> Callable[[int], np.ndarray]:
    """What gives the correlations of a piece's members, on the columns ``group``, in ``_UNIT``: those that sweeps over ``pieces`` go by. The products they are made from come here where none have yet."""
    return source.together(_made_tables, (pieces, group))


@compiled(nogil=True, fastmath={"contract"})
def _exponentials(values, powers):
    """values = e^values for values of at most 0, or not much more. With n the nearest whole number to value / log 2 the rest is at most log 2 / 2, where the terms
    of the exponential series after the 13th are below the last digit; and 2^n is a number whose bits are n + 1023 followed by zeros."""
    bits = powers.view(np.int64)
    for i in range(values.shape[0]):
        value = _LOWEST if values[i] < _LOWEST else values[i]
        powers[i] = value * _PER_LN2 + _ROUNDS
        whole = powers[i] - _ROUNDS
        x = (value - whole * _LN2_HIGH) - whole * _LN2_LOW
        tail = 1.0 / 5040.0 + x * (1.0 / 40320.0 + x * (1.0 / 362880.0 + x * (1.0 / 3628800.0 + x * (1.0 / 39916800.0 + x * (1.0 / 479001600.0 + x * (1.0 / 6227020800.0))))))
        values[i] = 1.0 + x * (1.0 + x * (1.0 / 2.0 + x * (1.0 / 6.0 + x * (1.0 / 24.0 + x * (1.0 / 120.0 + x * (1.0 / 720.0 + x * tail))))))
    for i in range(values.shape[0]):
        bits[i] = (bits[i] + 1023) << 52
    for i in range(values.shape[0]):
        values[i] *= powers[i]


@compiled(nogil=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _nodes(omega, log_scale, log_density, grid, scratch):
    """A member's nodes at precision ``omega``, what every law of it takes from them. A node of variance v = e^y / omega has the log weight log pi - log(1 + e^y) / 2 and
    the share e^y / (1 + e^y) of 1 / omega, its variance once it is seen. Both come from e = e^-|y|, never above 1: log(1 + e^y) = max(y, 0) + log(1 + e)."""
    level, share, root, small, powers = scratch[0], scratch[1], scratch[2], scratch[3], scratch[4]
    middle = log_scale + np.log(max(omega, _NO_PRECISION))
    for node in range(level.shape[0]):
        small[node] = -abs(middle + grid[node])
    _exponentials(small, powers)
    for node in range(level.shape[0]):
        y, whole = middle + grid[node], 1.0 / (1.0 + small[node])
        level[node] = log_density[node] - 0.5 * max(y, 0.0)
        share[node] = whole if y > 0.0 else whole * small[node]
        root[node] = np.sqrt(whole)


@compiled(nogil=True, fastmath={"reassoc", "contract", "nnan", "nsz"})
def _largest(values):
    found = values[0]
    for i in range(values.shape[0]):
        found = max(found, values[i])
    return found


@compiled(nogil=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _law(h, omega, scratch):
    """The law at shift ``h`` on the nodes that ``_nodes`` left in ``scratch``, as (log normalizer, mean, variance)."""
    level, share, root, weights, powers = scratch[0], scratch[1], scratch[2], scratch[3], scratch[4]
    unit = 1.0 / max(omega, _NO_PRECISION)
    half = 0.5 * h * h * unit
    for node in range(level.shape[0]):
        weights[node] = level[node] + half * share[node]
    peak = _largest(weights)
    for node in range(level.shape[0]):
        weights[node] -= peak
    _exponentials(weights, powers)
    total = centre = second = 0.0
    for node in range(level.shape[0]):
        weights[node] *= root[node]
        total += weights[node]
        centre += weights[node] * share[node]
    mean = h * (centre / total * unit)
    for node in range(level.shape[0]):
        own = share[node] * unit
        offset = h * own - mean
        second += weights[node] * (own + offset * offset)
    return peak + np.log(total), mean, second / total


@compiled(nogil=True)
def _add_row(step, row, out):
    for i in range(out.shape[0]):
        out[i] += step * np.float32(row[i])


@compiled(parallel=True, nogil=True, error_model="numpy")
def _walk(products, record, signs, table, turns, begins, ends, models, classes, squares, log_scale, log_density, grid, node_counts, noise, held, steps, laws, sums):
    """Each of ``models``' members in its turns ``begins`` to ``ends``, as often as it pays: their laws given all others, beside the ``held`` ones, their ``steps``
    from those, and in ``sums`` C, S, Q~ and the size of the terms of C. A step d to a law of variance v gains d^2 / (2 v), to the second order."""
    for one in numba.prange(models.shape[0]):
        k = np.int64(one)
        model = models[k]
        count, s = node_counts[model], noise[model]
        scratch = np.empty((5, count))
        moved = np.zeros(table.shape[0], dtype=np.float32)
        change = square = foreseen = size = 0.0
        steps[k] = 0.0
        for turn in range(begins[k], ends[k]):
            laws[k, _MEAN, turns[k, turn]] = held[model, _MEAN, turns[k, turn]]
        gained, taken, before = 0.0, _PRODUCTS, np.inf
        while True:
            gain = terms = 0.0
            for turn in range(begins[k], ends[k]):
                j = turns[k, turn]
                own, mean = squares[model, j], laws[k, _MEAN, j]
                omega, root, product = own / s, signs[j] * np.sqrt(own), signs[j] * products[record[j], k]
                h = (product - root * np.float64(moved[j]) + own * mean) / s
                _nodes(omega, log_scale[model, j], log_density[model, classes[model, j], :count], grid[model, classes[model, j], :count], scratch)
                log_normalizer, m, v = _law(h, omega, scratch)
                step = m - mean
                _add_row(np.float32(root * step * _UNIT), table[j], moved)
                pull, shrink = h * m, 0.5 * omega * (m * m + v)
                laws[k, _KL, j], laws[k, _SIZE, j] = pull - shrink - log_normalizer, abs(pull) + shrink + abs(log_normalizer)
                laws[k, _MEAN, j], laws[k, _VARIANCE, j], laws[k, _SHIFT, j] = m, v, h
                gain += 0.5 * step * step / v
                terms += laws[k, _SIZE, j]
            gained, taken = gained + gain, taken + 1.0
            if not (gain * taken > gained and _SINGLE * terms < gain < before):  # passes that gain more and more have no end by this table
                break
            before = gain
        for turn in range(begins[k], ends[k]):
            j = turns[k, turn]
            omega, root, product = squares[model, j] / s, signs[j] * np.sqrt(squares[model, j]), signs[j] * products[record[j], k]
            step = laws[k, _MEAN, j] - held[model, _MEAN, j]
            along = step * product / s
            steps[k, j], laws[k, _LEFT, j] = step, product - root * np.float64(moved[j])
            change += laws[k, _KL, j] - held[model, _KL, j] + 0.5 * omega * (laws[k, _VARIANCE, j] - held[model, _VARIANCE, j]) - along
            square += omega * step * step
            size += laws[k, _SIZE, j] + abs(along)
            foreseen += root * step * np.float64(moved[j]) / s
        sums[k, 0], sums[k, 1], sums[k, 2], sums[k, 3] = change, square, foreseen, size


@compiled(nogil=True, error_model="numpy")
def _law_with_mean(wanted, h, omega, log_scale, log_density, grid, scratch, out):
    """``out``: the law's quantities where its mean is ``wanted``, looked for from the shift ``h``. The mean rises with the shift, at the rate of the variance.
    So Newton's steps, and the middle of two shifts whose means lie on either side where such a step leaves them or isn't half of the one before the last."""
    low, high, before, last = -np.inf, np.inf, np.inf, np.inf
    _nodes(omega, log_scale, log_density, grid, scratch)
    while True:
        log_normalizer, m, v = _law(h, omega, scratch)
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
    out[_MEAN], out[_VARIANCE], out[_SHIFT] = wanted, v, h


@compiled(parallel=True, nogil=True, error_model="numpy")
def _shorten(which, turns, begins, ends, models, classes, squares, log_scale, log_density, grid, node_counts, noise, held, steps, laws):
    """The laws of the models at ``which`` become those whose means are the held ones plus ``steps``, already shortened."""
    for one in numba.prange(which.shape[0]):
        k = which[np.int64(one)]
        model = models[k]
        count = node_counts[model]
        scratch = np.empty((5, count))
        for turn in range(begins[k], ends[k]):
            j = turns[k, turn]
            _law_with_mean(
                held[model, _MEAN, j] + steps[k, j], held[model, _SHIFT, j], squares[model, j] / noise[model], log_scale[model, j],
                log_density[model, classes[model, j], :count], grid[model, classes[model, j], :count], scratch, laws[k, :, j],
            )


@compiled(parallel=True, nogil=True, error_model="numpy")
def _begin_laws(models, classes, squares, log_scale, log_density, grid, node_counts, noise, held):
    """The laws that ``models`` start from: those with the means they hold, looked for from the shifts they hold."""
    members = classes.shape[1]
    for task in numba.prange(models.shape[0] * (-(-members // _SQUARE))):
        model, first = models[np.int64(task) // (-(-members // _SQUARE))], np.int64(task) % (-(-members // _SQUARE)) * _SQUARE
        count = node_counts[model]
        scratch = np.empty((5, count))
        for j in range(first, min(first + _SQUARE, members)):
            _law_with_mean(
                held[model, _MEAN, j], held[model, _SHIFT, j], squares[model, j] / noise[model], log_scale[model, j],
                log_density[model, classes[model, j], :count], grid[model, classes[model, j], :count], scratch, held[model, :, j],
            )


@compiled(nogil=True)
def _form(table, amplitudes, rows, columns):
    """Part of 1 - A^2 + A R A: the members ``rows`` by ``columns``, ``amplitudes`` their signed w_j^1/2 v_j^1/2."""
    form = np.empty((rows.shape[0], columns.shape[0]))
    for a in range(rows.shape[0]):
        for b in range(columns.shape[0]):
            form[a, b] = _UNIT * table[rows[a], columns[b]] * amplitudes[rows[a]] * amplitudes[columns[b]] if rows[a] != columns[b] else 1.0
    return form


@compiled(nogil=True, error_model="numpy")
def _led(table, amplitudes, chosen, rest, slope, tolerance):
    """Who of the ``rest`` goes along as the members ``chosen`` move, and by how much: a column for each of those and one for the ``slope``. Then the form and the slope
    that the chosen ones have with them. Whoever stays would add no more than the tolerance, all of them together, to a step of one standard deviation in any direction:
    where the others' steps pull at them with g, that is at most sum g_j^2 / 2 (1 - w_j v_j), for the rest's own form is no less than 1 - A^2, also beside those who go."""
    whole, count = _form(table, amplitudes, chosen, chosen), chosen.shape[0]
    led, follow, own, left = np.empty(0, dtype=np.int64), np.zeros((0, count + 1)), whole, slope[chosen]
    pull = _form(table, amplitudes, rest, chosen)
    while True:
        share = np.zeros(rest.shape[0])
        for i in range(rest.shape[0]):
            for a in range(count):
                share[i] += pull[i, a] ** 2 / (1.0 - amplitudes[rest[i]] ** 2)
        weakest = np.argsort(share)
        more = np.cumsum(share[weakest]) > 2.0 * tolerance
        if not np.any(more):
            return led, follow, own, left
        led, rest = np.concatenate((led, rest[weakest[more]])), rest[weakest[~more]]
        across, right = _form(table, amplitudes, chosen, led), np.empty((led.shape[0], count + 1))
        for i in range(led.shape[0]):
            right[i, :-1], right[i, -1] = across[:, i], slope[led[i]]
        follow = np.ascontiguousarray(np.linalg.solve(_form(table, amplitudes, led, led), right))
        taken = np.dot(across, follow)
        own, left = whole - taken[:, :-1], slope[chosen] - taken[:, -1]
        if not rest.shape[0]:
            return led, follow, own, left
        pull = _form(table, amplitudes, rest, chosen) - np.dot(_form(table, amplitudes, rest, led), follow)[:, :-1]


@compiled(nogil=True, error_model="numpy")
def _look(table, signs, squares, classes, log_scale, log_density, grid, noise, held, tolerance, steps):
    """``steps`` becomes the best way out of a piece's place. Returns how much F falls along it as the table foresees. Tried are the direction in which F curves the
    least and all others in which it curves downward, both ways, and Newton's step where there is none. The members with w_j v_j below 1 follow the others at their own
    best, which they have, for without the others F curves upward. A law counts as it is, but where its price to second order, half the square of its
    standard deviations, is within its share of the tolerance. The products x_j'u are those that the sweep left, so no genotype is read."""
    weights, spread, products = squares / noise, np.sqrt(held[_VARIANCE]), held[_LEFT]
    ratios, slope = weights * held[_VARIANCE], spread * (products / noise + weights * held[_MEAN] - held[_SHIFT])
    # The table's rounding is left to the wide ones, so that the others' part of the form is positive with it too.
    wide = ratios > 1.0 - 0.5 * products.shape[0] * _UNIT
    chosen, amplitudes = np.flatnonzero(wide), signs * np.sqrt(ratios)
    rest, follow, own, left = _led(table, amplitudes, chosen, np.flatnonzero(~wide), slope, tolerance)
    values, vectors = np.linalg.eigh(0.5 * (own + own.T))
    newton = np.linalg.solve(own, left) if values[0] > 0.0 else np.zeros(chosen.shape[0])
    downward = max(1, np.sum(values < 0.0))
    scratch, law, best = np.empty((5, grid.shape[1])), np.empty(held.shape[0]), 0.0
    for way in range(2 * downward + 1):
        last, side = way == 2 * downward, -1.0 if way % 2 else 1.0
        leading, move = newton if last else side * vectors[:, way // 2], np.empty(products.shape[0])
        move[:] = 0.0
        move[chosen], move[rest] = leading, (1.0 if last else 0.0) * follow[:, -1]
        for a in range(chosen.shape[0]):
            for i in range(rest.shape[0]):
                move[rest[i]] -= follow[i, a] * leading[a]
        bend = (np.sum(slope * move) if last else values[way // 2]) - np.sum((1.0 - ratios) * move**2)
        changes = 0.5 * bend * _LENGTHS**2 - np.sum(spread * move * products) / noise * _LENGTHS
        for j in np.flatnonzero(move):
            shift = held[_SHIFT, j]
            for length in range(_LENGTHS.shape[0]):
                part = _LENGTHS[length] * move[j]
                if 0.5 * part**2 <= tolerance / products.shape[0]:
                    changes[length] += part * spread[j] * (held[_SHIFT, j] - weights[j] * held[_MEAN, j]) + 0.5 * (1.0 - ratios[j]) * part**2
                    continue
                _law_with_mean(held[_MEAN, j] + part * spread[j], shift, weights[j], log_scale[j], log_density[classes[j]], grid[classes[j]], scratch, law)
                shift = law[_SHIFT]
                changes[length] += law[_KL] - held[_KL, j] + 0.5 * weights[j] * (law[_VARIANCE] - held[_VARIANCE, j])
        for length in range(_LENGTHS.shape[0]):
            if -changes[length] > best:
                best = -changes[length]
                steps[:] = _LENGTHS[length] * spread * move
    return best


_LOOKING = ("form", "with its transpose", "half of that", "vectors", "the solver's", "and its second")
"""The most that one look (``_look``) holds at once, each the square of its piece's width."""


def look_bytes(width: int) -> int:
    return np.dtype(np.float64).itemsize * len(_LOOKING) * width**2


def ways_on(look: Callable[[int], float], widths: np.ndarray, tolerance: float) -> Iterator[int]:
    """Which pieces to move, of those with ``widths`` members: whoever's way on (``look``, how much it foresees) promises most first, until the rest together
    promise no more than ``tolerance``."""
    broker, scratch, count = current_broker(), look_bytes(int(widths.max())), widths.shape[0]

    def looks() -> list[float]:
        # The room is asked for within the launch, so of the fits side by side one at a time has it.
        workers = min(numba.get_num_threads(), count, max(1, broker.reclaimable(HOST) // scratch if broker else count))
        with broker.reserve(HOST, workers * scratch, "the look beyond a solve's end") if broker else nullcontext(), ThreadPoolExecutor(workers) as pool:
            return list(pool.map(look, range(count)))

    foreseen = np.array(_launch_blas(looks))
    left = float(foreseen.sum())
    for at in np.argsort(-foreseen, kind="stable").tolist():
        if left <= tolerance:
            return
        left -= foreseen[at]
        yield at


@compiled(parallel=True, nogil=True)
def _settle(which, turns, begins, ends, models, laws, held):
    for one in numba.prange(which.shape[0]):
        k = which[np.int64(one)]
        for quantity in range(laws.shape[1]):
            for turn in range(begins[k], ends[k]):
                j = turns[k, turn]
                held[models[k], quantity, j] = laws[k, quantity, j]


@compiled(nogil=True, inline="always")
def _look_up(values, covariates, person, place, shared, owns, counts):
    """``values`` [column]: the person's value of the covariate that each column has at ``place``, 0 where it has none. Only this goes by which columns are
    moved together: what is calculated with them is one loop for all, so a column's last digits don't depend on the others."""
    if shared[place] >= 0:
        values[:] = covariates[person, shared[place]]
    else:
        for k in range(values.shape[0]):
            values[k] = covariates[person, owns[k, place]] if place < counts[k] else 0.0


@compiled(parallel=True, nogil=True, fastmath={"contract"})
def _move(image, carried, weights, covariates, shared, owns, counts, factors, across, parts, curvature, sums):
    """carried -= W (image - C a) with a = F F' C'W image, and per column d'X'W X d without the covariates' part (``curvature``) and the new column ``sums``.
    The image is left 0. ``across`` [task, place, column] and ``parts`` [task, 2, column] are the tasks' sums, added in their order. A column's C are the
    ``covariates`` that the first ``counts`` places of its ``owns`` name, taken in their order. ``shared``: the covariate that all columns have at a place, or -1."""
    samples, columns = image.shape
    count = owns.shape[1]
    for task in numba.prange(parts.shape[0]):
        first, part, scaled, values = np.int64(task) * _SAMPLES, across[task], np.empty(columns), np.empty(columns)
        part[:] = 0.0
        for i in range(first, min(first + _SAMPLES, samples)):
            for k in range(columns):
                scaled[k] = weights[i, k] * image[i, k]
            for c in range(count):
                _look_up(values, covariates, i, c, shared, owns, counts)
                for k in range(columns):
                    part[c, k] += values[k] * scaled[k]
    steps = np.zeros((count, columns))
    for k in range(columns):
        for direction in range(counts[k]):
            along = 0.0
            for c in range(counts[k]):
                total = 0.0
                for task in range(parts.shape[0]):
                    total += across[task, c, k]
                along += factors[k, c, direction] * total
            for c in range(counts[k]):
                steps[c, k] += factors[k, c, direction] * along
    for task in numba.prange(parts.shape[0]):
        first, part, line, values = np.int64(task) * _SAMPLES, parts[task], np.empty(columns), np.empty(columns)
        part[:] = 0.0
        for i in range(first, min(first + _SAMPLES, samples)):
            for k in range(columns):
                line[k] = image[i, k]
                image[i, k] = 0.0
            for c in range(count):
                _look_up(values, covariates, i, c, shared, owns, counts)
                for k in range(columns):
                    line[k] -= values[k] * steps[c, k]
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
    """Some models between two sweeps, on the first axis of every array: ``masks`` W^1/2 and ``residuals`` W^1/2 (z - X m - C g) [M, n], ``log_density`` and
    ``grid`` [M, classes, nodes], of which the first ``node_counts`` are a model's own, and how many members of a piece go ``together`` [M, pieces]. The others have
    an entry for each model: its ``columns`` of the covariates, which are its C, and ``factors`` F [k, k] with F F' = (C'W C)^+, and in the order of its ``pieces``
    the prior ``classes``, ``log_scale`` and ``squares`` ||x_j||^2 [members] and the laws ``held`` [quantity, members]. The sweeps that a model joins take these over
    without a copy, and those it leaves are done with it."""

    pieces: tuple[Pieces, ...]
    masks: np.ndarray
    residuals: np.ndarray
    columns: tuple[np.ndarray, ...]
    factors: tuple[np.ndarray, ...]
    classes: tuple[np.ndarray, ...]
    log_density: np.ndarray
    grid: np.ndarray
    node_counts: np.ndarray
    log_scale: tuple[np.ndarray, ...]
    squares: tuple[np.ndarray, ...]
    held: tuple[np.ndarray, ...]
    together: np.ndarray


_BY_MODEL = ("pieces", "columns", "factors", "classes", "log_scale", "squares", "held")
"""The fields of a ``Part`` with an entry for each model in place of an array for all."""


def entering(
    pieces: Pieces, *, masks: np.ndarray, residuals: np.ndarray, columns: np.ndarray, factors: Sequence[np.ndarray], classes: np.ndarray, log_density: np.ndarray, grid: np.ndarray, log_scale: np.ndarray,
    squares: np.ndarray, mean: np.ndarray, shift: np.ndarray,
) -> Part:
    """Models with the same covariates ``columns`` and ``classes`` [members] before their first sweep at this prior: these, ``log_scale``, ``squares``, ``mean``
    and ``shift`` [members, M] in the members' own order. Their laws are
    those with these means (``PieceSweeps.begin``); the shifts are only where the search for them begins."""
    models, members = masks.shape[0], pieces.members
    held = tuple(np.full((_QUANTITIES, members.shape[0]), np.nan) for _model in range(models))
    for model, own in enumerate(held):
        own[_MEAN], own[_SHIFT] = mean[members, model], shift[members, model]
    return Part(
        pieces=(pieces,) * models, masks=masks, residuals=residuals, columns=(columns,) * models, factors=tuple(factors),
        # A store has fewer classes than a byte has values.
        classes=(classes[members].astype(np.uint8),) * models, log_density=log_density, grid=grid,
        node_counts=np.full(models, grid.shape[-1], dtype=np.int64), log_scale=tuple(log_scale[members, model] for model in range(models)),
        squares=tuple(squares[members, model] for model in range(models)), held=held,
        together=np.full((models, pieces.bounds.shape[0] - 1), PIECE, dtype=np.int64),
    )


def resumed(part: Part, *, laws: Sequence[Sequence[np.ndarray]], residuals: np.ndarray, together: np.ndarray) -> Part:
    """Models that are ``entering``, as earlier sweeps had left them (``PieceSweeps.standing``)."""
    for held, own in zip(part.held, laws, strict=True):
        for quantity, values in zip(_GOING_ON, own, strict=True):
            held[quantity] = values
    return replace(part, residuals=residuals, together=together)


_WHILE_JOINING = ("the sweeps it leaves", "a part of its own", "the sweeps it joins")
"""Where the people's part of a model that goes on beside others is held at once."""

_WHILE_ENTERING = ("log scales in the members' own order", "a column on its way")
"""What a model holds once a member, beside its ``Part``, until it has entered."""


def swept_bytes(members: int, samples: int) -> int:
    """The host's bytes of one model in sweeps ``_WHILE_JOINING``, where both sweeps have its columns of weights, image and residuals."""
    per_member = _QUANTITIES + len(("log_scale", "squares")) + len(_WHILE_ENTERING)
    per_sample = len(_WHILE_JOINING) * len(("masks", "residuals")) + 2 * len(("weights", "image", "carried"))
    return np.dtype(np.float64).itemsize * (per_member * members + per_sample * samples) + np.dtype(np.uint8).itemsize * members


def _joined(parts: Sequence[Part]) -> Part:
    """All parts' models in one; a shorter lattice's arrays end in zeros, which no kernel reads."""
    nodes = max(part.grid.shape[-1] for part in parts)

    def of(name: str) -> Any:
        values = [getattr(part, name) for part in parts]
        if name in _BY_MODEL:
            return sum(values, ())
        if name in ("log_density", "grid"):
            values = [np.pad(own, ((0, 0), (0, 0), (0, nodes - own.shape[-1]))) for own in values]
        return np.ascontiguousarray(np.concatenate(values))

    return Part(**{field.name: of(field.name) for field in fields(Part)})


class PieceSweeps:
    """Sweeps of the models of ``parts`` over ``source``'s genotypes, their laws and residuals kept from one to the next, with
    ``device_sweep.PanelSweeps``' calls. ``group``, ``sign``: each member's column and its sign there. ``covariates`` [n, columns]: those of all models that
    ever share these genotypes."""

    _KEPT_IN: type = np.float64
    """What the models' weights and images over the people are."""

    def __init__(self, source: Any, group: np.ndarray, sign: np.ndarray, covariates: np.ndarray, parts: Sequence[Part]) -> None:
        self._pieces = parts[0].pieces[0]
        if any(own.key != self._pieces.key for part in parts for own in part.pieces):
            raise ValueError("models that share a sweep need the same pieces")
        self._models = _joined(parts)
        members = self._pieces.members
        self._source = source
        self._rows, self._signs = np.asarray(group, dtype=np.int64)[members], np.asarray(sign, dtype=np.float64)[members]
        self._covariates = np.ascontiguousarray(covariates, dtype=np.float64)
        self._counts = np.array([own.shape[0] for own in self._models.columns], dtype=np.int64)
        shape = self.model_count, int(self._counts.max())
        self._owns, self._factors = np.full(shape, -1, dtype=np.int64), np.zeros((*shape, shape[1]))
        for model, (own, factor) in enumerate(zip(self._models.columns, self._models.factors)):
            self._owns[model, : own.shape[0]], self._factors[model, : own.shape[0], : own.shape[0]] = own, factor
        self._image = np.zeros(self._models.masks.shape[::-1], dtype=self._KEPT_IN)
        # Straight into their place: here every mask and residual is held twice already, by ``parts`` too.
        self._weights = np.square(self._models.masks.T, out=np.empty_like(self._image), casting="same_kind")

    @property
    def model_count(self) -> int:
        return len(self._models.pieces)

    @cached_property
    def _tables(self) -> _Tables:
        """Of all people alike. Chains whose people all count by weights of their own never ask for them."""
        return _tables(self._source, self._pieces)

    def _genotypes(self, number: int, codes: SharedRows, rows: np.ndarray) -> _Genotypes:
        """Those of the piece ``number``, whose members have the ``rows`` of ``codes``."""
        return self._tables.of(number, codes, rows)

    def part(self, models: Any = slice(None)) -> Part:
        """``models`` as they stand after a sweep, to go on beside others and no longer here."""
        rows, state = np.arange(self.model_count)[models], self._models
        return Part(**{
            field.name: tuple(getattr(state, field.name)[row] for row in rows) if field.name in _BY_MODEL else getattr(state, field.name)[rows]
            for field in fields(Part)
        })

    def begin(self, noise: np.ndarray) -> None:
        """One sweep of each model at its ``noise`` begins: ``step`` with every block in order, then ``end``. It begins from the residuals as ``end`` gives them,
        so a model that goes on elsewhere (``part``) goes on to the bit."""
        self._open(noise)
        state = self._models
        for model, held in enumerate(state.held):
            if np.isnan(held[_VARIANCE]).all():
                own = slice(model, model + 1)
                launch(
                    _begin_laws, np.zeros(1, dtype=np.int64), state.classes[model][None], state.squares[model][None], state.log_scale[model][None],
                    state.log_density[own], state.grid[own], state.node_counts[own], self._noise[own], held[None],
                )

    def _open(self, noise: np.ndarray, pieces: Sequence[int] | None = None) -> None:
        """Before the first block: each model's weighted residuals beside each other. ``pieces``: those that the sweep moves, where not all."""
        self._moving = frozenset(range(len(self._pieces.bounds) - 1) if pieces is None else pieces)
        self._noise, self._ahead, self._next = np.array(noise, dtype=np.float64), iter(self._pieces.of_block), 0
        self._carried = np.ascontiguousarray((self._models.masks * self._models.residuals).T)
        self._sums = column_sums(self._carried)

    def _close(self) -> None:
        """After the last block: the residuals as the blocks have left them."""
        if next(self._ahead, None) is not None:
            raise ValueError("a sweep ends before its last block")
        masks = self._models.masks
        np.divide(self._carried.T, masks, out=self._models.residuals, where=masks > 0.0)

    def step(self, start: int, tile: Any) -> None:
        """The next block, whose first column is ``start``."""
        count = next(self._ahead, None)
        if count is None:
            raise ValueError("a sweep has no block left")
        for number in range(self._next, self._next + count):
            if number not in self._moving:
                continue
            here = slice(*self._pieces.bounds[number : number + 2])
            rows = self._rows[here] - start
            if rows.min() < 0 or rows.max() >= tile.host_codes.place.shape[0]:
                raise ValueError("a block's tile is not where the sweep's pieces place it")
            self._sweep_piece(number, here, self._genotypes(number, tile.host_codes, rows))
        self._next += count

    def end(self) -> tuple[np.ndarray, np.ndarray]:
        """After the last block: (the residuals [M, n], the totals [M, ``PIECE_COLUMNS``] of the ELBO's pieces)."""
        self._close()
        totals = np.empty((self.model_count, PIECE_COLUMNS))
        for model, (held, squares) in enumerate(zip(self._models.held, self._models.squares)):
            totals[model] = held[_KL].sum(), (squares * held[_VARIANCE]).sum(), held[_SIZE].sum()
        return self.residuals(), totals

    def onward(self, model: int, tolerance: float) -> float:
        """How much further F falls from where ``model`` stands after a sweep, the model moved there. Where all pieces' best ways (``_look``) together foresee no more
        than ``tolerance``, it stays as it is: so does each without a law that has w_j v_j above 1."""
        state, noise = self._models, self._noise[model]
        wide = np.flatnonzero(state.squares[model] * state.held[model][_VARIANCE] > noise)
        numbers = np.unique(np.searchsorted(self._pieces.bounds, wide, side="right") - 1).tolist()
        if not numbers:
            return 0.0
        nodes, steps = state.node_counts[model], np.zeros(state.held[model].shape[1])

        def look(at: int) -> float:
            here = slice(*self._pieces.bounds[numbers[at] : numbers[at] + 2])
            return _look(
                self._tables.table(numbers[at]), self._signs[here], state.squares[model][here], state.classes[model][here], state.log_scale[model][here],
                state.log_density[model, :, :nodes], state.grid[model, :, :nodes], noise, state.held[model][:, here], tolerance, steps[here],
            )

        fell = sum((self._go(model, numbers[at], steps) for at in ways_on(look, np.diff(self._pieces.bounds)[numbers], tolerance)), 0.0)
        if fell > 0.0:
            np.divide(self._carried[:, model], state.masks[model], out=state.residuals[model], where=state.masks[model] > 0.0)
        return fell

    def _go(self, model: int, number: int, steps: np.ndarray) -> float:
        """How much F falls as the piece ``number`` goes its ``steps``; where F would rise it goes back, to the last digits."""
        here, state, one, noise = slice(*self._pieces.bounds[number : number + 2]), self._models, np.array([model]), self._noise[model]
        genotypes, own, steps = self._tables.made[number], slice(model, model + 1), steps[None, here]
        classes, squares, log_scale, laid = self._side_by_side([model], here)
        held = laid[0]
        products = self._signs[here] * genotypes.codes.back(np.ascontiguousarray(self._carried[:, one]), self._sums[one])[genotypes.record, 0]
        laws, first, last, turns = laid.copy(), np.zeros(1, dtype=np.int64), np.array([held.shape[1]]), np.arange(held.shape[1])[None]
        prior = first, classes, squares, log_scale, state.log_density[own], state.grid[own], state.node_counts[own], self._noise[own]
        launch(_shorten, first, turns, first, last, *prior, laid, steps, laws)
        change = laws[0] - held
        linear = np.sum(change[_KL] + 0.5 * squares[0] / noise * change[_VARIANCE] - steps[0] * products / noise)
        fell = -float(linear + 0.5 * self._move_by(genotypes, here, one, steps)[0] / noise)
        if not fell > 0.0:
            self._move_by(genotypes, here, one, -steps)
            return 0.0
        state.held[model][:, here] = laws[0]
        return fell

    def _side_by_side(self, models: Sequence[int], here: slice) -> tuple[np.ndarray, ...]:
        """``models``' classes, squares, log scales and laws of one piece's members, with the members last."""
        state = self._models
        return tuple(np.stack([values[model][..., here] for model in models]) for values in (state.classes, state.squares, state.log_scale, state.held))

    def _sweep_piece(self, number: int, here: slice, genotypes: _Genotypes) -> None:
        count, laid = here.stop - here.start, self._side_by_side(range(self.model_count), here)
        done, together, whole = np.zeros(self.model_count, dtype=np.int64), self._models.together[:, number], np.ones(self.model_count, dtype=bool)
        table = self._tables.table(number)
        while (left := np.flatnonzero(done < count)).size:
            ends = np.minimum(done[left] + together[left], count)
            lengths = self._advance(here, genotypes, table, left, done[left], ends, laid)
            refused = lengths == 0.0
            whole[left] &= lengths == 1.0
            together[left[refused]] = (ends - done[left])[refused] // 2
            done[left] = np.where(refused, done[left], ends)
        together[whole] = np.minimum(2 * together[whole], PIECE)
        for held, own in zip(self._models.held, laid[-1], strict=True):
            held[:, here] = own

    def _advance(
        self, here: slice, genotypes: _Genotypes, table: np.ndarray, models: np.ndarray, begins: np.ndarray, ends: np.ndarray, laid: tuple[np.ndarray, ...],
    ) -> np.ndarray:
        """The members ``begins`` to ``ends`` in each of ``models``' turns go together, their laws in ``laid`` (``_side_by_side``). Returns the part of its way
        that each went, 0 where it did not move."""
        chosen = slice(None) if models.size == self.model_count else models
        state, shape = self._models, (models.size, here.stop - here.start)
        products = genotypes.codes.back(np.ascontiguousarray(self._carried[:, chosen]), self._sums[chosen])
        turns = np.ascontiguousarray(np.stack([state.pieces[model].turns[here] for model in models]))
        steps, laws, sums = np.zeros(shape), np.empty((shape[0], _QUANTITIES, shape[1])), np.empty((models.size, 4))
        classes, squares, log_scale, held = laid
        prior = models, classes, squares, log_scale, state.log_density, state.grid, state.node_counts, self._noise
        launch(_walk, products, genotypes.record, self._signs[here], table, turns, begins, ends, *prior, held, steps, laws, sums)
        curvature = self._move_by(genotypes, here, models, steps) / self._noise[models]
        change, square, foreseen, size = sums.T
        with np.errstate(invalid="ignore", over="ignore"):
            # C is off by its terms' rounding, and the curvature that a table foresees by at most the table's width times that of an entry. The latter is no
            # reason to go a shorter way, unless the objective does rise.
            exact = (state.node_counts[models] + shape[1]) * _DOUBLE * size
            rounding = 0.5 * PIECE * (0.5 * _UNIT + _SINGLE) * square + exact
            excess, room, rises = curvature - foreseen, -(2.0 * change + square), change + 0.5 * curvature > exact
            exceeds = (ends - begins > 1) & (excess > 0.0) & ((0.5 * excess > rounding) | rises)
            refused = exceeds & ~(room > 0.0) & rises
            lengths = np.where(exceeds & (room > 0.0), room / (room + excess), np.where(refused, 0.0, 1.0))
        back = np.flatnonzero(lengths < 1.0)
        if back.size:
            self._move_by(genotypes, here, models[back], (lengths[back] - 1.0)[:, None] * steps[back])
            steps *= lengths[:, None]
            launch(_shorten, np.flatnonzero((lengths > 0.0) & (lengths < 1.0)), turns, begins, ends, *prior, held, steps, laws)
        launch(_settle, np.flatnonzero(~refused), turns, begins, ends, models, laws, held)
        return lengths

    def _move_by(self, genotypes: _Genotypes, here: slice, models: np.ndarray, steps: np.ndarray) -> np.ndarray:
        """The ``models``' residuals after their members' ``steps``, and d'X'W X d of each."""
        whole = models.size == self.model_count
        image, carried, weights = (
            (self._image, self._carried, self._weights) if whole
            else (np.zeros((self._image.shape[0], models.size)), np.ascontiguousarray(self._carried[:, models]), np.ascontiguousarray(self._weights[:, models]))
        )
        genotypes.codes.accumulate(row_sums(genotypes.record, self._signs[here], np.ascontiguousarray(steps.T), genotypes.codes.place.shape[0]), image)
        tasks, sums, curvature = -(-image.shape[0] // _SAMPLES), np.empty(models.size), np.empty(models.size)
        owns = self._owns[models]
        across, parts = np.empty((tasks, owns.shape[1], models.size)), np.empty((tasks, 2, models.size))
        shared = np.where((owns == owns[0]).all(axis=0), owns[0], -1)
        launch(_move, image, carried, weights, self._covariates, shared, owns, self._counts[models], self._factors[models], across, parts, curvature, sums)
        self._sums[models] = sums
        if not whole:
            self._carried[:, models] = carried
        return curvature

    def residuals(self, models: slice = slice(None)) -> np.ndarray:
        """Each of ``models``' residual W^1/2 (z - X m - C g) after the last sweep, [M, n]."""
        return self._models.residuals[models].copy()  # the next sweep's end writes to its own

    def standing(self, models: slice) -> dict[str, Any]:
        """What the sweeps so far have made of ``models``' ``Part``, as far as the next one reads it: ``resumed`` goes on from it to the bit."""
        state = self._models
        laws = tuple(tuple(own[quantity] for quantity in _GOING_ON) for own in state.held[models])
        return {"laws": laws, "residuals": state.residuals[models], "together": state.together[models]}

    def moments(self, models: slice = slice(None)) -> dict[str, np.ndarray]:
        """Each of ``MOMENTS`` of ``models`` after the last sweep, [members, M]."""
        found, held = {}, self._models.held[models]
        for name, quantity in zip(MOMENTS, (_MEAN, _VARIANCE, _SHIFT), strict=True):
            found[name] = np.empty((self._pieces.members.shape[0], len(held)))
            for column, own in enumerate(held):
                found[name][self._pieces.members, column] = own[quantity]
        return found
