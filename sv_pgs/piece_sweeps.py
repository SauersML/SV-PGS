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
from typing import Any, Callable, NamedTuple, Sequence

import numba
import numpy as np

from sv_pgs.compiled import compiled
from sv_pgs.device_sweep import MOMENTS, PIECE_COLUMNS
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.exponentials import exponential, logarithm
from sv_pgs.host_kernels import launch, row_sums
from sv_pgs.lanes import LANES, every, larger, read, size_of, where, write
from sv_pgs.memory_broker import HOST, MemoryBroker, current_broker
from sv_pgs.shared_crosses import WHOLE, Crosses, all_or_nothing, count_of, covariance, crosses, products_between, steps_of, without
from sv_pgs.shared_rows import SharedRows, column_sums

# The records with one correlation for all orders and traits: 2 kB a record, which stays in a core's share of the third-level cache. The solution does not
# depend on it.
PIECE = 1024
"""The members that share one table of correlations."""

_SQUARE = 128
"""The members whose first laws one task makes."""

# The rows and columns of a table written with their mirror image: 8 kB each, so both stay in the first-level cache; it changes the time alone.
_SIDE = 64
"""The rows and columns of a table that are written together with their mirror image: both squares stay in a core's cache."""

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
    visited in, and each piece's ``turns``. Orders with equal ``key`` have the same pieces, so their models can share sweeps and tables. A block longer than a piece begins with one of
    ``first`` members, or a whole piece. ``origin``: the pieces that these were moved from, if they were."""

    def __init__(self, member_blocks: Sequence[np.ndarray], first: int | None = None, origin: Pieces | None = None) -> None:
        self.origin, first = origin, PIECE if first is None else first
        visits = [
            np.split(members, range(first if members.shape[0] > PIECE else PIECE, members.shape[0], PIECE)) if members.shape[0] else [] for members in member_blocks
        ]
        own = [np.sort(run) for runs in visits for run in runs]
        self.of_block = [len(runs) for runs in visits]
        self.bounds = np.concatenate([[0], np.cumsum([run.shape[0] for run in own], dtype=np.int64)]).astype(np.int64)
        self.members = np.concatenate(own) if own else np.zeros(0, dtype=np.int64)
        self.turns = np.concatenate([np.searchsorted(sorted_run, run) for sorted_run, run in zip(own, (run for runs in visits for run in runs))] or [self.members]).astype(np.int64)
        self.key = hashlib.blake2b(b"".join(run.tobytes() + b"|" for run in own)).digest()

    def moved(self, first: int) -> Pieces:
        """The same members in the same order, cut so that a block begins with a piece of ``first``: what has an entry for each member stands for both."""
        blocks = np.split(self.members, self.bounds[np.cumsum(self.of_block)[:-1]])
        found = Pieces(blocks, first, self)
        if not np.array_equal(found.members, self.members):
            raise ValueError("pieces can only end elsewhere where the members of a block are neighbours in their own order")
        return found

    def lying(self, piece: int) -> list[tuple[int, slice]]:
        """The one or two pieces of the ``origin`` that ``piece`` lies in, and which of the members there are its own."""
        assert self.origin is not None
        (start, stop), bounds = self.bounds[piece : piece + 2], self.origin.bounds
        within = range(int(np.searchsorted(bounds, start, side="right")) - 1, int(np.searchsorted(bounds, stop)))
        return [(number, slice(max(start - bounds[number], 0), min(stop, bounds[number + 1]) - bounds[number])) for number in within]


class _Alone(NamedTuple):
    """What a correlation takes of each record by itself: the sums of its codes by the people's shares, those of its lines (``Crosses``), and one over the root of its variance, 0 where it has none."""

    sums: Any
    lines: Any
    root: Any


@compiled(nogil=True, error_model="numpy")
def _roots(own, least, root):
    """A variance of at most ``least`` is what rounding leaves of none."""
    for j in range(root.shape[0]):
        variance = covariance(own, j, j)
        root[j] = 1.0 / np.sqrt(variance) if variance > least else 0.0


def alone(own: Crosses) -> _Alone:
    """That of the records whose ``Crosses`` these are."""
    root = np.empty(own.sums.size)
    launch(_roots, own, _DOUBLE * np.square(own.count * CODES_PER_DOSAGE), root)
    return _Alone(own.sums, own.lines, root)


@compiled(nogil=True)
def _rounded(correlation):
    return np.int16(np.rint(min(max(correlation, -1.0), 1.0) / _UNIT))


@compiled(parallel=True, nogil=True, error_model="numpy")
def _correlate(own, root, table):
    """``correlations`` from the records' ``Crosses``."""
    count = table.shape[0]
    blocks = -(-count // _SIDE)
    # The blocks' rows two by two, a short one and a long one, are the same work for every task.
    for pair in numba.prange((blocks + 1) // 2):
        for down in (np.int64(pair), blocks - 1 - np.int64(pair)):
            for across in range(down + 1):
                for j in range(down * _SIDE, min((down + 1) * _SIDE, count)):
                    for k in range(across * _SIDE, min((across + 1) * _SIDE, j)):
                        table[j, k] = table[k, j] = _rounded(covariance(own, j, k) * root[j] * root[k])
    for j in range(count):
        table[j, j] = _rounded(1.0)


def correlations(own: Crosses) -> np.ndarray:
    """The records' correlations, in ``_UNIT``, among the people whose ``Crosses`` these are: they follow from the genotypes and the people's shares alone, whatever a model adjusts for. A record that
    doesn't vary among them has none."""
    table = np.empty((own.sums.size, own.sums.size), dtype=np.int16)
    launch(_correlate, own, alone(own).root, table)
    return table


@compiled(parallel=True, nogil=True, error_model="numpy")
def _correlate_between(products, count, sums, root, lines, roots, table):
    for j in numba.prange(table.shape[0]):
        for k in range(table.shape[1]):
            table[j, k] = _rounded((count * np.float64(products[j, k]) - sums[j] * lines[k]) * roots[k] * root[j])


def correlations_between(products: np.ndarray, count: float, left: _Alone, right: _Alone) -> np.ndarray:
    """``correlations`` of records with others, whose ``products`` with each other these are (``products_between``), among people whose weights add up to ``count`` (``Crosses``)."""
    table = np.empty(products.shape, dtype=np.int16)
    launch(_correlate_between, products, count, left.sums, left.root, right.lines, right.root, table)
    return table


def _folded(table: np.ndarray) -> np.ndarray:
    """The lower triangle of a symmetric ``table``, row after row."""
    return np.concatenate([row[: number + 1] for number, row in enumerate(table)])


@compiled(parallel=True, nogil=True)
def _lay(half, record, table, first):
    """The correlations of members that are copies of different records, whose ``record`` is each one's, from the lower triangle ``half`` of those records' (``_folded``): both halves of the
    ``table``, from its row and column ``first`` on."""
    count = record.shape[0]
    blocks = -(-count // _SIDE)
    # The blocks' rows two by two, as in ``_correlate``.
    for pair in numba.prange((blocks + 1) // 2):
        for down in (np.int64(pair), blocks - 1 - np.int64(pair)):
            for across in range(down + 1):
                for j in range(down * _SIDE, min((down + 1) * _SIDE, count)):
                    own = record[j]
                    row = own * (own + 1) // 2
                    for k in range(across * _SIDE, min((across + 1) * _SIDE, j + 1)):
                        its = record[k]
                        table[first + j, first + k] = table[first + k, first + j] = half[row + its if its <= own else its * (its + 1) // 2 + own]


@compiled(parallel=True, nogil=True)
def _lay_between(across, rows, columns, table):
    """In both halves of the ``table`` the correlations of its first members with the others, whose records are these ``rows`` and ``columns`` of ``across``."""
    first = rows.shape[0]
    for down in numba.prange(-(-first // _SIDE)):
        for block in range(-(-columns.shape[0] // _SIDE)):
            for j in range(np.int64(down) * _SIDE, min((np.int64(down) + 1) * _SIDE, first)):
                for k in range(block * _SIDE, min((block + 1) * _SIDE, columns.shape[0])):
                    table[j, first + k] = table[first + k, j] = across[rows[j], columns[k]]


def shares_of(weights: np.ndarray) -> np.ndarray | None:
    """The people's ``weights`` as shares of the largest one, in ``WHOLE``; None where all are the same."""
    shares, _step = steps_of(weights)
    return None if (shares == WHOLE).all() else shares


def _by_piece(members: int, bytes_of: Callable[[int], int]) -> int:
    """What pieces of ``members`` take at the most, if one of so many takes ``bytes_of`` it."""
    piece = max(min(PIECE, members), 1)
    return -(-members * bytes_of(piece) // piece)


def table_bytes(members: int, layouts: int = 1) -> int:
    """The host's bytes that the tables of ``members`` take at the most in so many ``layouts``, for all people alike or for each set of people by shares of their own."""
    return _by_piece(members, lambda piece: half_bytes(piece) + (layouts - 1) * np.dtype(np.int16).itemsize * (-(-piece // 2)) ** 2)


def half_bytes(records: int) -> int:
    """The bytes of a table of so many ``records`` as it is kept (``_Tables``)."""
    return np.dtype(np.int16).itemsize * (records * (records + 1) // 2) + np.dtype(np.float64).itemsize * len(_Alone._fields) * records


def drawing_bytes(members: int, layouts: int = 1) -> int:
    """What a trait takes beside its tables while one of its pieces is drawn: the table laid out, and in a moved layout what is kept of the two pieces that this one lies in."""
    piece = min(PIECE, members)
    return np.dtype(np.int16).itemsize * piece**2 + 2 * (layouts > 1) * half_bytes(piece)


class _Lying(NamedTuple):
    """What a moved piece has in one of those that it was moved from: the number of that one, which of its different records these are, and each member's among them."""

    piece: int
    records: np.ndarray
    record: np.ndarray


class _Genotypes(NamedTuple):
    """A piece's genotypes: the products with its different records, and each member's among them. And, for a moved piece, what it has in those that it was moved from."""

    codes: SharedRows
    record: np.ndarray
    lying: tuple[_Lying, ...] = ()


def _those(codes: SharedRows, records: np.ndarray) -> SharedRows:
    """The products with these of the records of ``codes``."""
    return SharedRows(codes.packed, codes.place[records], codes.means[records], codes.scales[records])


def genotypes_among(codes: SharedRows, rows: np.ndarray) -> _Genotypes:
    """Those of members that have these ``rows`` of ``codes``."""
    own, record = np.unique(rows, return_inverse=True)
    return _Genotypes(_those(codes, own), record)


def genotypes_at(source: Any, pieces: Pieces, group: np.ndarray, number: int, codes: SharedRows, start: int) -> _Genotypes:
    """Those of the piece ``number``, in the block of ``codes`` whose first column is ``start``. ``group``: each member's column."""

    def of(own: Pieces, piece: int) -> _Genotypes:
        return genotypes_among(codes, group[own.members[slice(*own.bounds[piece : piece + 2])]] - start)

    seen = _seen(source, pieces)
    if number not in seen:
        lying = []
        for piece, there in () if pieces.origin is None else pieces.lying(number):
            whole = _seen(source, pieces.origin)
            if piece not in whole:  # where a stopped fit goes on with a moved read
                whole[piece] = of(pieces.origin, piece)
            lying.append(_Lying(piece, *np.unique(whole[piece].record[there], return_inverse=True)))
        seen[number] = of(pieces, number)._replace(lying=tuple(lying))
    return seen[number]


def _seen(source: Any, pieces: Pieces) -> dict[int, _Genotypes]:
    """The genotypes of those of ``pieces`` that reads have come by, for as long as ``source`` lives, which holds the codes themselves."""
    return source.kept().setdefault((_Genotypes, pieces.key), {})


class _Tables:
    """The correlations of the members of each of ``pieces``, whose genotypes are ``seen``, where people count by their ``shares`` or all alike.

    A table is made from the products of the records with one another when it is first asked for, and stays as its lower triangle: a read lays it out where the draws take it from. Those of all people
    alike have one mandatory lease, taken whole before the first. Those by ``shares`` stay as far as the ledger has room and nobody needs it for more, and else are made again at every read: they are
    the same to the bit.

    ``everybody``: the tables of all people alike, for ``shares`` that are all or nothing. Then only the products among the fewer are made, those with a share or those without, whose products come off
    everybody's. All of it is whole numbers, so both ways give the same."""

    def __init__(self, seen: dict[int, _Genotypes], pieces: Pieces, shares: np.ndarray | None = None, everybody: _Tables | None = None) -> None:
        self._seen, self._pieces, self._shares, self._everybody, self._lease = seen, pieces, shares, everybody, None
        self._off = shares is not None and everybody is not None and 2 * np.count_nonzero(shares) > shares.size
        if self._off:
            self._shares = WHOLE - shares
        self._stay, self._before = dict[int, tuple[np.ndarray, ...]](), set[int]()
        self._at_work: tuple[int, Any] | None = None
        self._again, self._seconds = 0, 0.0

    def table(self, piece: int) -> np.ndarray:
        """The correlations of the members of ``piece``, in ``_UNIT``."""
        count = self._seen[piece].record.size
        table = np.empty((count, count), dtype=np.int16)
        self.lay(piece, table)
        return table

    def lay(self, piece: int, table: np.ndarray) -> None:
        """``table`` [members, members] becomes that of ``piece``."""
        launch(_lay, self.kept(piece)[0], self._seen[piece].record, table, 0)

    def products(self, piece: int) -> Any:
        """Everybody's products of the records of ``piece``, where all people count alike. They stay until another piece's are asked for: all traits of a read are at a piece before the next one comes, and
        each of them has its table from these once in a fit."""
        if self._at_work is None or self._at_work[0] != piece:
            self._at_work = piece, self._multiplied(piece, None)
        return self._at_work[1]

    def _tables_bytes(self) -> int:
        return sum(half_bytes(int(width)) for width in np.diff(self._pieces.bounds))

    def _multiplied(self, piece: int, shares: np.ndarray | None) -> Any:
        return crosses(self._seen[piece].codes, shares)

    def _counted(self, piece: int) -> Any:
        """The products among the people who count, by their shares."""
        if self._shares is None:
            return self.products(piece)
        found = self._multiplied(piece, self._shares)
        return self._less(self._everybody.products(piece), found) if self._off else found

    def _less(self, everybody: Any, others: Any) -> Any:
        return without(everybody, others)

    def _made(self, piece: int) -> tuple[np.ndarray, ...]:
        """What is kept of ``piece``: the lower triangle of its different records' table, and what records of other pieces need of each for theirs (``_Alone``)."""
        own = self._counted(piece)
        return _folded(correlations(own)), *alone(own)

    def kept(self, piece: int) -> tuple[np.ndarray, ...]:
        """``_made``, from before where it could stay."""
        if (found := self._stay.get(piece)) is not None:
            return found
        broker, began, of_all = current_broker(), time.perf_counter(), self._shares is None
        if of_all and self._lease is None and broker is not None:
            self._lease = broker.reserve(HOST, self._tables_bytes(), "everybody's tables of pieces of records")
            self._lease.release_with(self)
        found = self._stay[piece] = self._made(piece)
        if not of_all and broker is not None and not self._stays(broker, sum(own.nbytes for own in found)):
            self._stay.pop(piece, None)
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
        # What the lease holds on to are the tables alone: whoever lets go of them gives it back.
        self._lease = broker.admit(HOST, size, "a trait's own tables of pieces of records", self._stay.clear)
        if self._lease is not None:
            self._lease.release_with(self)
        return self._lease is not None


class _MovedTables(_Tables):
    """``_Tables`` of pieces that were moved, beside those of the pieces that they come ``first`` from, for the same people. Two records that are together there too have their correlation from there. So
    only the products across a border are made and kept here, half of what a whole table takes."""

    def __init__(self, first: _Tables, seen: dict[int, _Genotypes], pieces: Pieces, shares: np.ndarray | None = None, everybody: _Tables | None = None) -> None:
        super().__init__(seen, pieces, shares, everybody)
        self._first, self._count = first, None if shares is None else count_of(shares)
        self._at_hand: dict[int, tuple[np.ndarray, ...]] = {}  # the last two of the first ones, for the next piece lies in the second

    def lay(self, piece: int, table: np.ndarray) -> None:
        lying = self._seen[piece].lying
        self._at_hand = {own.piece: self._at_hand.get(own.piece) or self._first.kept(own.piece) for own in lying}
        for own, first in zip(lying, (0, lying[0].record.size)):
            launch(_lay, self._at_hand[own.piece][0], own.records[own.record], table, first)
        if len(lying) > 1:
            launch(_lay_between, self.kept(piece)[0], lying[0].record, lying[1].record, table)

    def _across(self) -> list[list[int]]:
        """How many members each piece with a border inside has on its two sides."""
        widths = [[there.stop - there.start for _piece, there in self._pieces.lying(piece)] for piece in range(len(self._pieces.bounds) - 1)]
        return [own for own in widths if len(own) > 1]

    def _tables_bytes(self) -> int:
        return sum(np.dtype(np.int16).itemsize * left * right for left, right in self._across())

    def _multiplied(self, piece: int, shares: np.ndarray | None) -> np.ndarray:
        left, right = (_those(self._first._seen[own.piece].codes, own.records) for own in self._seen[piece].lying)
        return products_between(left, right, shares)

    def _less(self, everybody: np.ndarray, others: np.ndarray) -> np.ndarray:
        return everybody - others

    def _made(self, piece: int) -> tuple[np.ndarray, ...]:
        """The correlations of the different records on one side of the border with those on the other."""
        left, right = (_Alone(*(values[own.records] for values in self._at_hand[own.piece][1:])) for own in self._seen[piece].lying)
        return (correlations_between(self._counted(piece), float(self._seen[piece].codes.samples) if self._count is None else self._count, left, right),)

    def made_again(self) -> tuple[int, float]:
        (here, seconds), (there, others) = super().made_again(), self._first.made_again()
        return here + there, seconds + others


def _tables(source: Any, pieces: Pieces, shares: np.ndarray | None = None) -> _Tables:
    """The tables of ``pieces`` where people count by ``shares``, one set for all who go by them: everybody's for as long as ``source`` lives, others' for as long as somebody does."""
    kept: Any = source.kept()
    name: Any = (_Tables, pieces.key)
    if shares is not None:
        kept, name = kept.setdefault((*name, "by shares"), weakref.WeakValueDictionary()), hashlib.blake2b(shares).digest()
    found = kept.get(name)
    if found is None:
        own = _seen(source, pieces), pieces, shares, _tables(source, pieces) if shares is not None and all_or_nothing(shares) else None
        found = kept[name] = _Tables(*own) if pieces.origin is None else _MovedTables(_tables(source, pieces.origin, shares), *own)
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
def _beside(image, weights, covariates, shared, owns, counts, factors, across):
    """a = F F' C'W image [place, column], what the covariates take of each column of the ``image``, as ``_move`` has them. ``across`` [task, place, column] are the tasks' sums, added in their order."""
    samples, columns = image.shape
    count = owns.shape[1]
    for task in numba.prange(across.shape[0]):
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
                for task in range(across.shape[0]):
                    total += across[task, c, k]
                along += factors[k, c, direction] * total
            for c in range(counts[k]):
                steps[c, k] += factors[k, c, direction] * along
    return steps


@compiled(parallel=True, nogil=True, fastmath={"contract"})
def _move(image, carried, weights, covariates, shared, owns, counts, factors, across, parts, curvature, sums):
    """carried -= W (image - C a) with a = F F' C'W image (``_beside``), and per column d'X'W X d without the covariates' part (``curvature``) and the new column ``sums``.
    The image is left 0. ``parts`` [task, 2, column] are the tasks' sums, added in their order. A column's C are the
    ``covariates`` that the first ``counts`` places of its ``owns`` name, taken in their order. ``shared``: the covariate that all columns have at a place, or -1."""
    samples, columns = image.shape
    count, steps = owns.shape[1], _beside(image, weights, covariates, shared, owns, counts, factors, across)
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


class People(NamedTuple):
    """The people of some chains of yes/no traits, as ``_ask`` takes them: by trait, of everybody the label's sign, 0 for one who doesn't count, the response times the weight, and 1 over the weight [people, traits, 3];
    the place and the strength of its weak prior [traits, 2]. ``of`` [chains]: each one's trait here. ``beside`` [places, chains]: how far the covariates' coefficients are from the best in the metric of what the likelihood is
    written about, and ``led``: how far of that the people's own slope there leads (``_led``). The rest stays while effects move. ``slope`` [people, chains] is room for that slope."""

    said: np.ndarray
    weak: np.ndarray
    of: np.ndarray
    beside: np.ndarray
    led: np.ndarray
    slope: np.ndarray

    def of_chains(self, chains: np.ndarray) -> People:
        return self._replace(of=self.of[chains], beside=np.ascontiguousarray(self.beside[:, chains]), led=np.ascontiguousarray(self.led[:, chains]), slope=np.empty((len(self.slope), chains.size), dtype=np.float32))


class Adjusting(NamedTuple):
    """The ``covariates`` of some chains, and by chain which are its ``owns`` [chains, places], the first ``counts`` of them, and the ``factors`` F, as ``_move`` has them."""

    covariates: np.ndarray
    owns: np.ndarray
    counts: np.ndarray
    factors: np.ndarray

    @property
    def shared(self) -> np.ndarray:
        """The covariate that all chains have at a place, or -1."""
        return np.where((self.owns == self.owns[0]).all(axis=0), self.owns[0], -1)

    def taken_up(self, image: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """``_beside``."""
        across = np.empty((-(-image.shape[0] // _SAMPLES), self.owns.shape[1], image.shape[1]))
        return launch(_beside, image, weights, self.covariates, self.shared, self.owns, self.counts, self.factors, across)


@compiled(nogil=True, error_model="numpy", fastmath={"contract"})
def _missed(along):
    """log(1 + e^-along) in eight lanes: how unlikely a label is, in nats, whose log odds are ``along``."""
    none = every(np.float32(0.0))
    return logarithm(exponential(none - size_of(along))) + larger(none - along, none)


@compiled(parallel=True, nogil=True, error_model="numpy", fastmath={"contract"})
def _ask(image, carried, steps, now, then, covariates, shared, owns, counts, said, weak, of, parts):
    """The log likelihood that the people of each chain have to gain by the ``image`` less the covariates' part ``steps``, which takes the image's place, while the covariates' coefficients go from ``now`` to ``then`` beside
    their best. ``parts`` [task, column] are the tasks' sums."""
    samples, columns = image.shape
    lanes, count, half = -(-columns // LANES) * LANES, owns.shape[1], np.float32(0.5)
    level, strength = np.zeros(lanes, dtype=np.float32), np.zeros(lanes, dtype=np.float32)
    for k in range(columns):
        level[k], strength[k] = weak[of[k]]
    for task in numba.prange(parts.shape[0]):
        first, values, part, line, aside, along = np.int64(task) * _SAMPLES, np.empty(columns), np.zeros(lanes, dtype=np.float32), np.empty(columns), np.empty(columns), np.empty(columns)
        sign, odds, moved = np.zeros(lanes, dtype=np.float32), np.zeros(lanes, dtype=np.float32), np.zeros(lanes, dtype=np.float32)
        for i in range(first, min(first + _SAMPLES, samples)):
            for k in range(columns):
                line[k], aside[k], along[k] = image[i, k], 0.0, 0.0
            for c in range(count):
                _look_up(values, covariates, i, c, shared, owns, counts)
                for k in range(columns):
                    line[k] -= values[k] * steps[c, k]
                    aside[k] += values[k] * now[c, k]
                    along[k] += values[k] * (then[c, k] - now[c, k])
            for k in range(columns):
                own, image[i, k], moved[k] = said[i, of[k]], line[k], line[k] + along[k]
                sign[k], odds[k] = own[0], (own[1] - carried[i, k]) * own[2] + aside[k]
            for at in range(0, lanes, LANES):
                way, here, by = read(sign, at), read(odds, at), read(moved, at)
                gain = _missed(way * here) - _missed(way * (here + by)) - read(strength, at) * way * way * by * (here - read(level, at) + half * by)
                write(part, at, read(part, at) + gain)
        for k in range(columns):
            parts[task, k] = part[k]


@compiled(parallel=True, nogil=True, error_model="numpy", fastmath={"contract"})
def _lean(image, towards, carried, steps, beside, covariates, shared, owns, counts, said, weak, of, slope):
    """``slope`` [people, chains]: that of the people's log likelihood over their weights where each chain's log odds have the image and the covariates' part of it (``steps``) ``towards`` 1 more, or -1 less, and the
    covariates' coefficients are ``beside`` their best."""
    samples, columns = image.shape
    lanes, count = -(-columns // LANES) * LANES, owns.shape[1]
    level, strength = np.zeros(lanes, dtype=np.float32), np.zeros(lanes, dtype=np.float32)
    for k in range(columns):
        level[k], strength[k] = weak[of[k]]
    for task in numba.prange(-(-samples // _SAMPLES)):
        first, values, there = np.int64(task) * _SAMPLES, np.empty(columns), np.empty(columns)
        sign, odds, over = np.zeros(lanes, dtype=np.float32), np.zeros(lanes, dtype=np.float32), np.zeros(lanes, dtype=np.float32)
        for i in range(first, min(first + _SAMPLES, samples)):
            for k in range(columns):
                there[k] = towards * np.float64(image[i, k])
            for c in range(count):
                _look_up(values, covariates, i, c, shared, owns, counts)
                for k in range(columns):
                    there[k] += values[k] * (beside[c, k] - towards * steps[c, k])
            for k in range(columns):
                own = said[i, of[k]]
                sign[k], odds[k], over[k] = own[0], (own[1] - carried[i, k]) * own[2] + there[k], own[2]
            for at in range(0, lanes, LANES):
                way, here, none, one = read(sign, at), read(odds, at), every(np.float32(0.0)), every(np.float32(1.0))
                fall = exponential(none - size_of(here))
                away = where(way * here, none, fall, one) / (one + fall)  # the chance of the label that the person doesn't have
                write(odds, at, (way * away - read(strength, at) * way * way * (here - read(level, at))) * read(over, at))
            for k in range(columns):
                slope[i, k] = odds[k]


def _led(image: np.ndarray, towards: float, steps: np.ndarray, carried: np.ndarray, weights: np.ndarray, adjusting: Adjusting, people: People) -> np.ndarray:
    """Where the covariates' coefficients go from their best by the written likelihood in one step up the people's own, in its metric [places, chains]. With few cases the constant has to give way by more than weights from
    elsewhere say as effects grow, or everybody's chances grow with them; and this goes by the effects alone."""
    launch(_lean, image, towards, carried, steps, np.zeros_like(steps), adjusting.covariates, adjusting.shared, adjusting.owns, adjusting.counts, people.said, people.weak, people.of, people.slope)
    return adjusting.taken_up(people.slope, weights)


def led_now(image: np.ndarray, carried: np.ndarray, weights: np.ndarray, adjusting: Adjusting, people: People) -> np.ndarray:
    """``People.led`` of chains as they stand. The ``image`` is 0."""
    return _led(image, 1.0, np.zeros((adjusting.owns.shape[1], image.shape[1])), carried, weights, adjusting, people)


@compiled(parallel=True, nogil=True, fastmath={"contract"})
def _onto(slope, weights, steps, covariates, shared, owns, counts, parts, sums):
    """W (slope - C ``steps``) takes the ``slope``'s place, and ``sums`` are the new columns'. ``parts`` [task, column] are the tasks' sums."""
    samples, columns = slope.shape
    count = owns.shape[1]
    for task in numba.prange(parts.shape[0]):
        first, part, line, values = np.int64(task) * _SAMPLES, parts[task], np.empty(columns), np.empty(columns)
        part[:] = 0.0
        for i in range(first, min(first + _SAMPLES, samples)):
            for k in range(columns):
                line[k] = slope[i, k]
            for c in range(count):
                _look_up(values, covariates, i, c, shared, owns, counts)
                for k in range(columns):
                    line[k] -= values[k] * steps[c, k]
            for k in range(columns):
                slope[i, k] = weights[i, k] * line[k]
                part[k] += slope[i, k]
    for k in range(columns):
        sums[k] = 0.0
        for task in range(parts.shape[0]):
            sums[k] += parts[task, k]


def slopes_there(genotypes: _Genotypes, signs: np.ndarray, beyond: np.ndarray | None, image: np.ndarray, carried: np.ndarray, weights: np.ndarray, adjusting: Adjusting, people: People) -> np.ndarray:
    """The products of a piece's records [records, models] with the slope of the ``people``'s log likelihood, the covariates' part taken out, where each chain's effects are ``beyond`` [models, members] less than they are, or
    where they are. The first place is the same wherever in the piece the chain is, for its other effects are in it as they are, and so is what of its covariates' coefficients doesn't go along (``People``). ``image`` [n,
    models] is 0 before and after, and the others are as for ``move_if``."""
    models, steps, beside = image.shape[1], np.zeros_like(people.beside), people.beside
    if beyond is not None:
        genotypes.codes.accumulate(row_sums(genotypes.record, signs, np.ascontiguousarray(beyond.astype(np.float64).T), genotypes.codes.place.shape[0]), image)
        steps = adjusting.taken_up(image, weights)
        beside = people.beside - people.led + _led(image, -1.0, steps, carried, weights, adjusting, people)
    given = adjusting.covariates, adjusting.shared, adjusting.owns, adjusting.counts
    launch(_lean, image, -1.0, carried, steps, beside, *given, people.said, people.weak, people.of, people.slope)
    sums = np.empty(models)
    launch(_onto, people.slope, weights, adjusting.taken_up(people.slope, weights), *given, np.empty((-(-image.shape[0] // _SAMPLES), models)), sums)
    if beyond is not None:
        image[:] = 0.0
    return genotypes.codes.back(people.slope, sums, np.float32)


@compiled(parallel=True, nogil=True, fastmath={"contract"})
def _go(image, carried, weights, taken, parts, sums):
    """carried -= W image in the columns that are ``taken``, and all columns' ``sums``. The image is left 0."""
    samples, columns = image.shape
    for task in numba.prange(parts.shape[0]):
        first, part = np.int64(task) * _SAMPLES, parts[task]
        part[:] = 0.0
        for i in range(first, min(first + _SAMPLES, samples)):
            for k in range(columns):
                carried[i, k] = carried[i, k] - weights[i, k] * image[i, k] if taken[k] else carried[i, k]
                image[i, k] = 0.0
                part[k] += carried[i, k]
    for k in range(columns):
        sums[k] = 0.0
        for task in range(parts.shape[0]):
            sums[k] += parts[task, k]


def move_if(
    genotypes: _Genotypes, signs: np.ndarray, steps: np.ndarray, image: np.ndarray, carried: np.ndarray, weights: np.ndarray, adjusting: Adjusting, people: People, bar: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``move`` for chains of yes/no traits. A chain's steps are taken where its ``people`` gain more than the ``bar`` [chains] by them, in nats, and else all of them are left. The covariates' coefficients go along, in
    ``people`` too. Returns which chains took theirs, and the sums of their columns."""
    genotypes.codes.accumulate(row_sums(genotypes.record, signs, np.ascontiguousarray(steps.T), genotypes.codes.place.shape[0]), image)
    models = image.shape[1]
    sums, parts, aside = np.empty(models), np.empty((-(-image.shape[0] // _SAMPLES), models)), adjusting.taken_up(image, weights)
    led = _led(image, 1.0, aside, carried, weights, adjusting, people)
    beside = people.beside - people.led + led
    launch(_ask, image, carried, aside, people.beside, beside, adjusting.covariates, adjusting.shared, adjusting.owns, adjusting.counts, people.said, people.weak, people.of, parts)
    # A gain that isn't a number takes nothing.
    taken = parts.sum(axis=0) > bar
    launch(_go, image, carried, weights, taken, parts, sums)
    people.beside[:, taken], people.led[:, taken] = beside[:, taken], led[:, taken]
    return taken, sums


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
        for number in range(self._next - count, self._next):
            here = slice(*self._pieces.bounds[number : number + 2])
            rows = self._rows[here] - start
            if rows.min() < 0 or rows.max() >= tile.host_codes.place.shape[0]:
                raise ValueError("a block's tile is not where the sweep's pieces place it")
            self._sweep_piece(number, here, genotypes_at(self._source, self._pieces, self._group, number, tile.host_codes, start))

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
