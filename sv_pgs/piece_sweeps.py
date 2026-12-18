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

The models may differ in people, covariates, classes, noise, lattice and turns. Each one's sums are its own and run in one order, whichever models stand beside it
and however many threads there are.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, fields, replace
from functools import cached_property
from typing import Any, Callable, Iterator, NamedTuple, Sequence

import numba
import numpy as np

from sv_pgs.compiled import compiled
from sv_pgs.device_sweep import MOMENTS, PIECE_COLUMNS
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.host_kernels import launch, row_sums
from sv_pgs.dual_solve import BlockWork
from sv_pgs.memory_broker import HOST, MemoryBroker, current_broker, to_host
from sv_pgs.shared_codes import SharedCodes
from sv_pgs.shared_crosses import WHOLE, Crosses, covariance, cross_bytes, crosses, without
from sv_pgs.shared_rows import SharedRows, column_sums

PIECE = 1024
"""The members that share one table of correlations."""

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

_KL, _SIZE, _MEAN, _VARIANCE, _SHIFT = range(5)
"""What a law leaves per member, on the second axis of the laws held. ``_SIZE`` is that of the KL term's pieces."""

_QUANTITIES = _SHIFT + 1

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


def _folded(table: np.ndarray) -> np.ndarray:
    """The lower triangle of a symmetric ``table``, row after row."""
    return np.concatenate([row[: number + 1] for number, row in enumerate(table)])


@compiled(parallel=True, nogil=True)
def _unfold(half, table):
    """The symmetric ``table`` that ``half`` is the lower triangle of (``_folded``)."""
    count = table.shape[0]
    blocks = -(-count // _SIDE)
    for pair in numba.prange((blocks + 1) // 2):
        for down in (np.int64(pair), blocks - 1 - np.int64(pair)):
            for across in range(down + 1):
                for j in range(down * _SIDE, min((down + 1) * _SIDE, count)):
                    row = j * (j + 1) // 2
                    for k in range(across * _SIDE, min((across + 1) * _SIDE, j + 1)):
                        table[j, k] = table[k, j] = half[row + k]


def shares_of(weights: np.ndarray) -> np.ndarray | None:
    """The people's ``weights`` as shares of the largest one, in ``WHOLE``; None where all are the same."""
    shares = np.rint(weights * (WHOLE / weights.max())).astype(np.int32)
    return None if (shares == WHOLE).all() else shares


def table_bytes(members: int, people: int) -> int:
    """The host's bytes that everybody's products within the pieces of ``members`` take at the most, for any number of models."""
    piece = max(min(PIECE, members), 1)
    return -(-members * cross_bytes(piece, people) // piece)


def own_table_bytes(members: int) -> int:
    """The host's bytes that the tables of ``members`` take at the most for each set of people by shares of their own."""
    piece = max(min(PIECE, members), 1)
    return -(-members * half_bytes(piece) // piece)


def half_bytes(records: int) -> int:
    """The bytes of a table of so many ``records`` as it is kept, ``_folded``."""
    return np.dtype(np.int16).itemsize * (records * (records + 1) // 2)


class _Genotypes(NamedTuple):
    """A piece's genotypes: the products with its different records, and each member's among them."""

    codes: SharedRows
    record: np.ndarray


class _Tables:
    """The genotypes of each of ``pieces``, and its table of correlations, where people count by their ``shares`` or all alike.

    A table is made from the products of the records with one another when it is first asked for. Everybody's products stay, for others come off them: their memory is one mandatory lease, taken whole
    before the first. By ``shares`` the table itself stays, half as large, as far as the ledger has room and nobody needs it for more, and else is made again at every read: it is the same to the bit.

    ``everybody``: the tables of all people alike, for ``shares`` that are all or nothing. Then only the products among the fewer are made, those with a share or those without, whose products come off
    everybody's. All of it is whole numbers, so both ways give the same."""

    def __init__(self, pieces: Pieces, shares: np.ndarray | None = None, everybody: _Tables | None = None) -> None:
        self._shares, self._everybody, self._widths, self._lease = shares, everybody, np.diff(pieces.bounds), None
        self._off = shares is not None and everybody is not None and 2 * np.count_nonzero(shares) > shares.size
        if self._off:
            self._shares = WHOLE - shares
        self.made: dict[int, _Genotypes] = {} if everybody is None else everybody.made
        self._records: dict[int, np.ndarray] = {} if everybody is None else everybody._records
        self._crosses, self._halves, self._before = dict[int, Crosses](), dict[int, np.ndarray](), set[int]()
        self._again, self._seconds = 0, 0.0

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
        """The products of the different records of ``piece`` with one another, where all people count alike."""
        found = self._crosses.get(piece)
        return self._make(piece, self.made[piece].codes) if found is None else found

    def table(self, piece: int) -> np.ndarray:
        """The correlations of the members of ``piece``, in ``_UNIT``."""
        half = self._halves.get(piece)
        if self._shares is None:
            found = correlations(self.crosses(piece))
        elif half is None:
            found = self._make_own(piece, self.made[piece].codes)
        else:
            found = np.empty((self.made[piece].codes.place.size,) * 2, dtype=np.int16)
            launch(_unfold, half, found)
        return _among_members(found, self._records[piece])

    def _make(self, piece: int, part: SharedRows) -> Crosses:
        """Everybody's products of ``piece``, whose different records are those of ``part``."""
        broker = current_broker()
        if self._lease is None and broker is not None:
            self._lease = broker.reserve(HOST, sum(cross_bytes(int(width), part.samples) for width in self._widths), "the products within pieces of records")
            self._lease.release_with(self)
        self._crosses[piece] = crosses(part)
        return self._crosses[piece]

    def _make_own(self, piece: int, part: SharedRows) -> np.ndarray:
        """The correlations of the different records of ``piece``, those of ``part``, where people count by their shares."""
        broker, began = current_broker(), time.perf_counter()
        products = crosses(part, self._shares)
        found = correlations(without(self._everybody.crosses(piece), products) if self._off else products)
        self._halves[piece] = _folded(found)
        if broker is not None and not self._stays(broker, self._halves[piece].nbytes):
            self._halves.pop(piece, None)
        if piece in self._before:
            self._again, self._seconds = self._again + 1, self._seconds + time.perf_counter() - began
        self._before.add(piece)
        return found

    def made_again(self) -> tuple[int, float]:
        """How many pieces' tables were made once more for want of room since this was last asked, and the seconds it took."""
        found = self._again, self._seconds
        self._again, self._seconds = 0, 0.0
        return found

    def _stays(self, broker: MemoryBroker, size: int) -> bool:
        """Whether the ledger has room for ``size`` bytes more of these tables. One lease grows with them, for a ledger is slow with very many."""
        if self._lease is not None and self._lease.live:
            if admitted := broker.admits(HOST, size):
                self._lease.resize(self._lease.nbytes + size)
            return admitted
        # What the lease holds on to are the halves alone: whoever lets go of these tables gives it back.
        self._lease = broker.admit(HOST, size, "a trait's own tables of pieces of records", self._halves.clear)
        if self._lease is not None:
            self._lease.release_with(self)
        return self._lease is not None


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
            steps[k, j] = step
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

    def looks_at(self, number: int) -> np.ndarray | None:
        """The columns of block ``number`` that this read's pieces have, None where all of them move (``BlockWork``)."""
        if len(self._moving) == len(self._pieces.bounds) - 1:
            return None
        first = sum(self._pieces.of_block[:number])
        here = [piece for piece in range(first, first + self._pieces.of_block[number]) if piece in self._moving]
        rows = [self._rows[slice(*self._pieces.bounds[piece : piece + 2])] for piece in here]
        return np.concatenate([np.zeros(0, dtype=np.int64), *rows]) - self._source.block_bounds[number][0]

    def step(self, start: int, tile: Any) -> None:
        """The next block, whose first column is ``start``."""
        for _number in self.through(start, tile):
            pass

    def through(self, start: int, tile: Any) -> Iterator[int]:
        """``step`` piece by piece: the number of each, moved or not, when it is done."""
        for number in self._of_block():
            if number in self._moving:
                self._sweep_piece(number, *self._there(number, start, tile))
            yield number

    def _of_block(self) -> range:
        """The numbers of the next block's pieces."""
        count = next(self._ahead, None)
        if count is None:
            raise ValueError("a sweep has no block left")
        self._next += count
        return range(self._next - count, self._next)

    def _there(self, number: int, start: int, tile: Any) -> tuple[slice, _Genotypes]:
        """Where the members of the piece ``number`` are, and their genotypes in the block's ``tile``, whose first column is ``start``."""
        here = slice(*self._pieces.bounds[number : number + 2])
        rows = self._rows[here] - start
        if rows.min() < 0 or rows.max() >= tile.host_codes.place.shape[0]:
            raise ValueError("a block's tile is not where the sweep's pieces place it")
        return here, self._genotypes(number, tile.host_codes, rows)

    def end(self) -> tuple[np.ndarray, np.ndarray]:
        """After the last block: (the residuals [M, n], the totals [M, ``PIECE_COLUMNS``] of the ELBO's pieces)."""
        self._close()
        totals = np.empty((self.model_count, PIECE_COLUMNS))
        for model, (held, squares) in enumerate(zip(self._models.held, self._models.squares)):
            totals[model] = held[_KL].sum(), (squares * held[_VARIANCE]).sum(), held[_SIZE].sum()
        return self.residuals(), totals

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
