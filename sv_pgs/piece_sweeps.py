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
import weakref
from dataclasses import dataclass, fields, replace
from typing import Any, Iterable, NamedTuple, Sequence

import numba
import numpy as np

from sv_pgs.compiled import compiled
from sv_pgs.device_sweep import MOMENTS, PIECE_COLUMNS
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.host_kernels import launch, row_sums
from sv_pgs.memory_broker import HOST, MemoryBroker, current_broker
from sv_pgs.shared_crosses import WHOLE, Crosses, all_or_nothing, covariance, each_crosses, steps_of, without
from sv_pgs.shared_rows import SharedRows, column_sums

# The records with one correlation for all orders and traits: 2 kB a record, which stays in a core's share of the third-level cache. The solution does not
# depend on it. Pieces of 512 made whole fits of a million records 2 to 15 % slower on each of four simulated traits (one fit each, 16 processors), and the
# sampled r2 moved both ways, by -.0019 to +.0014.
PIECE = 1024
"""The members that share one table of correlations."""

_SQUARE = 128
"""The members whose first laws one task makes."""

# The rows and columns of a table written with their mirror image: 8 kB each, so both stay in the first-level cache; it changes the time alone.
_SIDE = 64
"""The rows and columns of a table that are written together with their mirror image: both squares stay in a core's cache."""

_LINE = 64 // np.dtype(np.int16).itemsize
"""The entries of a table in one line of a cache, 64 bytes: from so many on, a run is copied at once."""

# The samples of a task: 8 kB a column, so that a few columns stay in the first-level cache; it orders the terms of a sum and changes nothing else.
_SAMPLES = 1024
"""The samples of a task, whatever their number and the threads', so that every sum over the samples runs in one order."""

_SINGLE, _DOUBLE = float(np.finfo(np.float32).eps), float(np.finfo(np.float64).eps)

_UNIT = 1.0 / np.iinfo(np.int16).max
"""What 1 in a table stands for: a correlation takes 16 bits."""

_LOWEST = np.ceil(np.log(np.finfo(np.float64).tiny))
"""Below this an exponential counts as this one's, 10^-307 or so, for beside a law's largest weight, near 1, it is nothing."""

# Log 2 split after 32 bits (fdlibm, e_exp.c).
_LN2_HIGH, _LN2_LOW = 0.693147180369123816490, 1.90821492927058770002e-10
"""log 2 in two parts: the first has 32 bits, so its product with an exponent is exact."""

_PER_LN2 = 1.0 / np.log(2.0)

_NO_PRECISION = np.sqrt(np.finfo(np.float64).tiny)
"""A precision below this adds nothing to a node's own, so it counts as this one: a record that the covariates span has none."""

# The bits of a double after its first: from 2^52 on, doubles are whole numbers.
_ROUNDS = 1.5 * 2.0**52
"""Added to a small number it leaves the nearest whole one in the lowest bits."""

# Measured: a visit's products with the genotypes took 4 to 23 passes over its members at 100,000 people, 2.5 to 4.4 at 12,000. Another value changes the time:
# 3 took 2 to 3 % more, and solves ended no lower with either.
_PRODUCTS = 10.0
"""What the products with a piece's genotypes take, in passes over its members, at 100,000 people. After p passes a visit has taken ``_PRODUCTS`` + p, and what it has gained in
that time is what the next piece can be expected to gain: a model goes on to it once a pass gains less than its share of that."""

# The five quantities named.
_KL, _SIZE, _MEAN, _VARIANCE, _SHIFT = range(5)
"""What a law leaves per member, on the second axis of the laws held. ``_SIZE`` is that of the KL term's pieces."""

_QUANTITIES = _SHIFT + 1

_GOING_ON = (_KL, _MEAN, _VARIANCE, _SHIFT)
"""What a sweep reads of the laws held before it: of each member it writes the others first."""


class Pieces:
    """The blocks' members in the order of their visits, cut into pieces of ``PIECE``: a piece's members in their own order, whichever order they are
    visited in, and each piece's ``turns``. Orders with equal ``key`` have the same pieces, so their models can share sweeps and tables."""

    def __init__(self, member_blocks: Sequence[np.ndarray]) -> None:
        sizes = [members.shape[0] for members in member_blocks]
        ends = [np.append(np.arange(PIECE, size, PIECE), size) if size else np.zeros(0, dtype=np.int64) for size in sizes]
        self.of_block = [own.size for own in ends]
        self.bounds = np.concatenate([[0], *(start + own for start, own in zip(np.cumsum([0, *sizes]), ends))]).astype(np.int64)
        visited = np.concatenate([np.zeros(0, dtype=np.int64), *member_blocks])
        piece = np.repeat(np.arange(self.bounds.size - 1), np.diff(self.bounds))
        # One sort of everything: a sort for each piece gives Python's lock away thousands of times, and each time another thread may keep it for a while.
        order = np.argsort(piece * (1 + visited.max(initial=0)) + visited, kind="stable")
        self.members, self.turns = visited[order], np.empty(visited.size, dtype=np.int64)
        self.turns[order] = np.arange(visited.size) - self.bounds[piece]
        self.key = hashlib.blake2b(self.bounds.tobytes() + self.members.tobytes()).digest()


@compiled(nogil=True, error_model="numpy")
def _roots(own, least, root):
    """A variance of at most ``least`` is what rounding leaves of none."""
    for j in range(root.shape[0]):
        variance = covariance(own, j, j)
        root[j] = 1.0 / np.sqrt(variance) if variance > least else 0.0


@compiled(nogil=True)
def _rounded(correlation):
    return np.int16(np.rint(min(max(correlation, -1.0), 1.0) / _UNIT))


@compiled(nogil=True, error_model="numpy")
def _correlate(own, root, half):
    """``half_table`` from the records' ``Crosses``."""
    for j in range(root.shape[0]):
        row = half[j * (j + 1) // 2 :]
        for k in range(j):
            row[k] = _rounded(covariance(own, j, k) * root[j] * root[k])
        row[j] = _rounded(1.0)


def half_table(own: Crosses) -> np.ndarray:
    """The lower triangle, row after row, of the records' ``correlations``. It takes one thread."""
    root, half = np.empty(own.sums.size), np.empty(own.half.size, dtype=np.int16)
    _roots(own, _DOUBLE * np.square(own.count * CODES_PER_DOSAGE), root)
    _correlate(own, root, half)
    return half


def correlations(own: Crosses) -> np.ndarray:
    """The records' correlations, in ``_UNIT``, among the people whose ``Crosses`` these are: they follow from the genotypes and the people's shares alone, whatever a model adjusts for. A record that
    doesn't vary among them has none."""
    table = np.empty((own.sums.size, own.sums.size), dtype=np.int16)
    launch(_lay, half_table(own), np.arange(own.sums.size), table)
    return table


@compiled(nogil=True)
def _runs(numbers):
    """The stretches of ``numbers`` one after the other, as [start, end, 1 where each number is one more than the last]. Shorter runs than ``_LINE`` count together with their neighbours as one stretch without order."""
    # 3 numbers a stretch: its start, its end and whether it has an order.
    found, many, start = np.empty((numbers.shape[0], 3), np.int64), 0, 0
    while start < numbers.shape[0]:
        end = start + 1
        while end < numbers.shape[0] and numbers[end] == numbers[end - 1] + 1:
            end += 1
        whole = end - start >= _LINE
        if many > 0 and not whole and found[many - 1, 2] == 0:
            found[many - 1, 1] = end
        else:
            found[many, 0], found[many, 1], found[many, 2] = start, end, whole
            many += 1
        start = end
    return found[:many]


@compiled(nogil=True)
def _copy(values, into):
    for k in range(into.shape[0]):
        into[k] = values[k]


@compiled(nogil=True)
def _mirror(table, top, bottom, left, right, tile):
    """The entries of ``table`` across its diagonal from the rows ``top`` to ``bottom`` and the columns ``left`` to ``right``. They go by way of the ``tile``, whose lines follow each other: the
    lines of a table with 1,024 columns push each other out of a core's cache."""
    for j in range(top, bottom):
        line = table[j, left:right]
        for k in range(line.shape[0]):
            tile[k, j - top] = line[k]
    for k in range(left, right):
        _copy(tile[k - left], table[k, top:bottom])


@compiled(parallel=True, nogil=True)
def _lay(half, record, table):
    """Both halves of the ``table`` of correlations of members that are copies of different records, whose ``record`` is each one's, from the lower triangle ``half`` of those records' (``half_table``)."""
    count, runs = record.shape[0], _runs(record)
    blocks = -(-count // _SIDE)
    # The blocks' rows two by two, a short one and a long one, are the same work for every task.
    for pair in numba.prange((blocks + 1) // 2):
        tile = np.empty((_SIDE, _SIDE), table.dtype)
        for down in (np.int64(pair), blocks - 1 - np.int64(pair)):
            top, bottom = down * _SIDE, min((down + 1) * _SIDE, count)
            for j in range(top, bottom):
                own, line = record[j], table[j, : j + 1]
                row = own * (own + 1) // 2
                for run in range(runs.shape[0]):
                    start, end = runs[run, 0], min(runs[run, 1], line.shape[0])
                    if start >= end:
                        break
                    if runs[run, 2] and record[end - 1] <= own:
                        _copy(half[row + record[start] :], line[start:end])
                    else:
                        for k in range(start, end):
                            its = record[k]
                            line[k] = half[row + its if its <= own else its * (its + 1) // 2 + own]
                for k in range(top, j):
                    table[k, j] = table[j, k]
            for across in range(down):
                _mirror(table, top, bottom, across * _SIDE, (across + 1) * _SIDE, tile)


def shares_of(weights: np.ndarray) -> np.ndarray | None:
    """The people's ``weights`` as shares of the largest one, in ``WHOLE``; None where all are the same."""
    shares, _step = steps_of(weights)
    return None if (shares == WHOLE).all() else shares


def table_bytes(members: int) -> int:
    """The host's bytes that the tables of ``members`` take at the most, for all people alike or for each set of people by shares of their own."""
    piece = max(min(PIECE, members), 1)
    return -(-members * half_bytes(piece) // piece)


def half_bytes(records: int) -> int:
    """The bytes of a table of so many ``records`` as it is kept (``_Tables``)."""
    return np.dtype(np.int16).itemsize * (records * (records + 1) // 2)


def drawing_bytes(members: int) -> int:
    """What a trait takes beside its tables while one of its pieces is drawn: the table laid out."""
    return np.dtype(np.int16).itemsize * min(PIECE, members) ** 2


class _Genotypes(NamedTuple):
    """A piece's genotypes: the products with its different records, and each member's among them."""

    codes: SharedRows
    record: np.ndarray


def _those(codes: SharedRows, records: np.ndarray) -> SharedRows:
    """The products with these of the records of ``codes``."""
    return SharedRows(codes.packed, codes.place[records], codes.means[records], codes.scales[records])


def genotypes_among(codes: SharedRows, rows: np.ndarray) -> _Genotypes:
    """Those of members that have these ``rows`` of ``codes``."""
    own, record = np.unique(rows, return_inverse=True)
    return _Genotypes(_those(codes, own), record)


def genotypes_at(source: Any, pieces: Pieces, group: np.ndarray, number: int, codes: SharedRows, start: int) -> _Genotypes:
    """Those of the piece ``number``, in the block of ``codes`` whose first column is ``start``. ``group``: each member's column."""
    seen = _seen(source, pieces)
    if number not in seen:
        seen[number] = genotypes_among(codes, group[pieces.members[slice(*pieces.bounds[number : number + 2])]] - start)
    return seen[number]


def _seen(source: Any, pieces: Pieces) -> dict[int, _Genotypes]:
    """The genotypes of those of ``pieces`` that reads have come by, for as long as ``source`` lives, which holds the codes themselves."""
    return source.kept().setdefault((_Genotypes, pieces.key), {})


class _Tables:
    """The correlations of the members of each of ``pieces``, whose genotypes are ``seen``, where people count by their ``shares`` or all alike.

    A table is made from the products of the records with one another, and stays as its lower triangle: a read lays it out where the draws take it from. Those of a block's pieces are made side by side
    before the first one moves (``make_ready``). Those of all people alike have one mandatory lease, taken whole before the first. Those by ``shares`` stay as far as the ledger has room and nobody needs
    it for more, and else are made again at every read, when they are asked for: they are the same to the bit.

    ``everybody``: the tables of all people alike, for ``shares`` that are all or nothing. Then only the products among the fewer are made, those with a share or those without, whose products come off
    everybody's. All of it is whole numbers, so both ways give the same."""

    def __init__(self, seen: dict[int, _Genotypes], pieces: Pieces, shares: np.ndarray | None = None, everybody: _Tables | None = None) -> None:
        self._seen, self._pieces, self._shares, self._everybody, self._lease = seen, pieces, shares, everybody, None
        self._off = shares is not None and everybody is not None and 2 * np.count_nonzero(shares) > shares.size
        if self._off:
            self._shares = WHOLE - shares
        self._stay, self._before = dict[int, np.ndarray](), set[int]()
        self._products: dict[int, Crosses] = {}
        """Everybody's, of the pieces whose tables were made last: all traits of a read are at a piece before the next one comes, and each may take its own from these."""
        self._again, self._seconds = 0, 0.0

    @property
    def pieces(self) -> Pieces:
        """Those whose tables these are."""
        return self._pieces

    def table(self, piece: int) -> np.ndarray:
        """The correlations of the members of ``piece``, in ``_UNIT``."""
        count = self._seen[piece].record.size
        table = np.empty((count, count), dtype=np.int16)
        self.lay(piece, table)
        return table

    def lay(self, piece: int, table: np.ndarray) -> None:
        """``table`` [members, members] becomes that of ``piece``."""
        launch(_lay, self.kept(piece), self._seen[piece].record, table)

    def kept(self, piece: int) -> np.ndarray:
        """What is kept of ``piece``, the lower triangle of its different records' table: from before where it could stay."""
        found = self._stay.get(piece)
        return _made([(self, piece)])[0] if found is None else found

    def coming(self, pieces: range) -> bool:
        """Whether a read that comes by ``pieces`` makes the tables that these lack, also of those that it doesn't move: where they serve later reads too and have room. People who count by weights may
        have others by the next read."""
        broker, lacking = current_broker(), sum(half_bytes(int(np.diff(self._pieces.bounds[piece : piece + 2])[0])) for piece in pieces if piece not in self._stay)
        return lacking > 0 and (self._shares is None or self._everybody is not None and (broker is None or broker.admits(HOST, lacking)))

    def _reserve(self) -> None:
        """The room for everybody's tables is there afterwards."""
        broker = current_broker()
        if self._shares is None and self._lease is None and broker is not None:
            self._lease = broker.reserve(HOST, sum(half_bytes(int(width)) for width in np.diff(self._pieces.bounds)), "everybody's tables of pieces of records")
            self._lease.release_with(self)

    def _keep(self, piece: int, found: np.ndarray, seconds: float) -> None:
        """The table of ``piece``, made in so many ``seconds``, stays if it can."""
        broker, self._stay[piece] = current_broker(), found
        if self._shares is not None and broker is not None and not self._stays(broker, found.nbytes):
            self._stay.pop(piece, None)
        if piece in self._before:
            self._again, self._seconds = self._again + 1, self._seconds + seconds
        self._before.add(piece)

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
        # What the lease holds on to are the tables alone: whoever lets go of them gives it back.
        self._lease = broker.admit(HOST, size, "a trait's own tables of pieces of records", self._stay.clear)
        if self._lease is not None:
            self._lease.release_with(self)
        return self._lease is not None


def _made(wanted: Sequence[tuple[_Tables, int]]) -> list[np.ndarray]:
    """What is kept of each of ``wanted``, some tables and a piece: made side by side, and all with the same people from the same products."""
    began = time.perf_counter()
    for tables in dict.fromkeys(tables for tables, _piece in wanted):
        tables._reserve()
    whole = dict.fromkeys((tables if tables._shares is None else tables._everybody, piece) for tables, piece in wanted if tables._shares is None or tables._off)
    asked = [(tables, piece) for tables, piece in whole if piece not in tables._products]
    for tables in dict.fromkeys(tables for tables, _piece in asked):
        tables._products = {piece: own for piece, own in tables._products.items() if (tables, piece) in whole}
    found = dict[tuple[_Tables, int], np.ndarray]()
    everybody = [(tables._seen[piece].codes, None) for tables, piece in asked]
    for (tables, piece), (own, half) in zip(asked, each_crosses(everybody, lambda number, own: (own, half_table(own) if asked[number] in wanted else None))):
        tables._products[piece] = own
        if half is not None:
            found[tables, piece] = half
    few = [(tables, piece) for tables, piece in wanted if tables._shares is not None]

    def of_few(number: int, own: Crosses) -> np.ndarray:
        tables, piece = few[number]
        return half_table(without(tables._everybody._products[piece], own) if tables._off else own)

    found |= zip(few, each_crosses([(tables._seen[piece].codes, tables._shares) for tables, piece in few], of_few))
    halves = [found[own] if own in found else half_table(own[0]._products[own[1]]) for own in wanted]
    seconds = (time.perf_counter() - began) / len(wanted)
    for (tables, piece), half in zip(wanted, halves):
        tables._keep(piece, half, seconds)
    return halves


def make_ready(wanted: Iterable[tuple[_Tables, int]]) -> None:
    """The tables of each of ``wanted``, some tables and a piece that was seen, are there afterwards, made side by side. Those that have no room to stay are left until they are asked for, one at a time."""
    lacking, size, broker = [(tables, piece) for tables, piece in dict.fromkeys(wanted) if piece not in tables._stay], 0, current_broker()
    for tables, _piece in lacking:
        tables._reserve()
    now = list[tuple[_Tables, int]]()
    for tables, piece in lacking:
        more = 0 if tables._shares is None else half_bytes(tables._seen[piece].codes.place.size)
        if not more or broker is None or broker.admits(HOST, size + more):
            size += more
            now.append((tables, piece))
    if now:
        _made(now)


def _tables(source: Any, pieces: Pieces, shares: np.ndarray | None = None) -> _Tables:
    """The tables of ``pieces`` where people count by ``shares``, one set for all who go by them: everybody's for as long as ``source`` lives, others' for as long as somebody does."""
    kept: Any = source.kept()
    name: Any = (_Tables, pieces.key)
    if shares is not None:
        kept, name = kept.setdefault((*name, "by shares"), weakref.WeakValueDictionary()), hashlib.blake2b(shares).digest()
    found = kept.get(name)
    if found is None:
        everybody = _tables(source, pieces) if shares is not None and all_or_nothing(shares) else None
        found = kept[name] = _Tables(_seen(source, pieces), pieces, shares, everybody)
    return found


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
        # 5040, 40320, 362880, 3628800, 39916800, 479001600, 6227020800, 6, 24, 120, 720, 1023, 52: the factorials 3! to 13! of the exponential series, and the
        # exponent bias and mantissa bits of a double (IEEE 754).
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
        # The rows of scratch that _nodes and _law name.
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
        # The roundings in a shift that a Newton step can no longer tell apart: the shift, the mean, the variance and their quotient, one each.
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
        # The rows of scratch that _nodes and _law name.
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
        # The rows of scratch that _nodes and _law name.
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


def move(
    genotypes: _Genotypes, signs: np.ndarray, steps: np.ndarray, image: np.ndarray, carried: np.ndarray, weights: np.ndarray, covariates: np.ndarray, owns: np.ndarray, counts: np.ndarray,
    factors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``carried`` [n, models], the weighted residuals, after the ``steps`` [models, members] of a piece's members, whose ``signs`` these are. Returns each model's d'X'W X d and the new sum of its
    column. ``image`` [n, models] is 0 before and after; the others are as for ``_move``."""
    genotypes.codes.accumulate(row_sums(genotypes.record, signs, np.ascontiguousarray(steps.T), genotypes.codes.place.shape[0]), image)
    tasks, models = -(-image.shape[0] // _SAMPLES), image.shape[1]
    curvature, sums, across, parts = np.empty(models), np.empty(models), np.empty((tasks, owns.shape[1], models)), np.empty((tasks, 2, models))
    shared = np.where((owns == owns[0]).all(axis=0), owns[0], -1)
    launch(_move, image, carried, weights, covariates, shared, owns, counts, factors, across, parts, curvature, sums)
    return curvature, sums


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

    def __init__(self, source: Any, group: np.ndarray, sign: np.ndarray, covariates: np.ndarray, parts: Sequence[Part]) -> None:
        self._pieces = parts[0].pieces[0]
        if any(own.key != self._pieces.key for part in parts for own in part.pieces):
            raise ValueError("models that share a sweep need the same pieces")
        self._models = _joined(parts)
        members = self._pieces.members
        self._source = source
        self._group, self._signs = np.asarray(group, dtype=np.int64), np.asarray(sign, dtype=np.float64)[members]
        self._rows = self._group[members]
        self._covariates = np.ascontiguousarray(covariates, dtype=np.float64)
        self._counts = np.array([own.shape[0] for own in self._models.columns], dtype=np.int64)
        shape = self.model_count, int(self._counts.max())
        self._owns, self._factors = np.full(shape, -1, dtype=np.int64), np.zeros((*shape, shape[1]))
        for model, (own, factor) in enumerate(zip(self._models.columns, self._models.factors)):
            self._owns[model, : own.shape[0]], self._factors[model, : own.shape[0], : own.shape[0]] = own, factor
        self._image = np.zeros(self._models.masks.shape[::-1])
        # Straight into their place: here every mask and residual is held twice already, by ``parts`` too.
        self._weights = np.square(self._models.masks.T, out=np.empty_like(self._image))

    @property
    def model_count(self) -> int:
        return len(self._models.pieces)

    @property
    def _tables(self) -> _Tables:
        """Of all people alike."""
        return _tables(self._source, self._pieces)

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
        state = self._models
        self._noise, self._ahead, self._next = np.array(noise, dtype=np.float64), iter(self._pieces.of_block), 0
        self._carried = np.ascontiguousarray((state.masks * state.residuals).T)
        self._sums = column_sums(self._carried)
        for model, held in enumerate(state.held):
            if np.isnan(held[_VARIANCE]).all():
                own = slice(model, model + 1)
                launch(
                    _begin_laws, np.zeros(1, dtype=np.int64), state.classes[model][None], state.squares[model][None], state.log_scale[model][None],
                    state.log_density[own], state.grid[own], state.node_counts[own], self._noise[own], held[None],
                )

    def step(self, start: int, tile: Any) -> None:
        """The next block, whose first column is ``start``."""
        count = next(self._ahead, None)
        if count is None:
            raise ValueError("a sweep has no block left")
        self._next += count
        there = dict[int, tuple[slice, _Genotypes]]()
        for number in range(self._next - count, self._next):
            here = slice(*self._pieces.bounds[number : number + 2])
            rows = self._rows[here] - start
            if rows.min() < 0 or rows.max() >= tile.host_codes.place.shape[0]:
                raise ValueError("a block's tile is not where the sweep's pieces place it")
            there[number] = here, genotypes_at(self._source, self._pieces, self._group, number, tile.host_codes, start)
        make_ready((self._tables, number) for number in there)
        for number, own in there.items():
            self._sweep_piece(number, *own)

    def end(self) -> tuple[np.ndarray, np.ndarray]:
        """After the last block: (the residuals [M, n], the totals [M, ``PIECE_COLUMNS``] of the ELBO's pieces)."""
        if next(self._ahead, None) is not None:
            raise ValueError("a sweep ends before its last block")
        masks = self._models.masks
        np.divide(self._carried.T, masks, out=self._models.residuals, where=masks > 0.0)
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
        # The sums of a walk: C, S, Q~ and the size of the terms of C.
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
            else (np.zeros((self._image.shape[0], models.size), self._image.dtype), np.ascontiguousarray(self._carried[:, models]), np.ascontiguousarray(self._weights[:, models]))
        )
        curvature, self._sums[models] = move(
            genotypes, self._signs[here], steps, image, carried, weights, self._covariates, self._owns[models], self._counts[models], self._factors[models],
        )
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
