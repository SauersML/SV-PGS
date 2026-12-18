"""The pieces of ``PIECE`` neighbouring records by which chains go through the genome: how a piece's records are correlated, and what their steps change for every person.

One product with the genotypes gives every chain x_j'r for a piece's records, r its residual. Within the piece each step comes off the products of all its records by one table of
correlations (``_Tables``), so the genotypes aren't needed again until all steps are made. One product then moves every residual by these steps, less what the covariates explain of them (``piece_chains``). What the table rounds away is gone at the piece's next product.

Each chain's sums are its own and run in one order, whichever chains stand beside it and however many threads there are."""
from __future__ import annotations

import hashlib
import time
import weakref
from typing import Any, Iterable, NamedTuple, Sequence

import numba
import numpy as np

from sv_pgs.compiled import compiled
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.host_kernels import launch
from sv_pgs.memory_broker import HOST, MemoryBroker, current_broker
from sv_pgs.shared_crosses import WHOLE, Crosses, all_or_nothing, covariance, each_crosses, steps_of, without
from sv_pgs.shared_rows import SharedRows

# 2 kB of correlations a record, so that a table stays in a core's share of the third-level cache. The size changes which draws are made and how fast a chain moves, not the
# posterior that they are drawn from, but for what a table rounds.
PIECE = 1024
"""The members that share one table of correlations."""


# The rows and columns of a table written with their mirror image: 8 kB each, so both stay in the first-level cache; it changes the time alone.
_SIDE = 64
"""The rows and columns of a table that are written together with their mirror image: both squares stay in a core's cache."""

_LINE = 64 // np.dtype(np.int16).itemsize
"""The entries of a table in one line of a cache, 64 bytes: from so many on, a run is copied at once."""

_DOUBLE = float(np.finfo(np.float64).eps)

_UNIT = 1.0 / np.iinfo(np.int16).max
"""What 1 in a table stands for: a correlation takes 16 bits."""

_LOWEST = np.ceil(np.log(np.finfo(np.float64).tiny))
"""Below this an exponential counts as this one's, 10^-307 or so, for beside a law's largest weight, near 1, it is nothing."""

# Log 2 split after 32 bits (fdlibm, e_exp.c).
_LN2_HIGH, _LN2_LOW = 0.693147180369123816490, 1.90821492927058770002e-10
"""log 2 in two parts: the first has 32 bits, so its product with an exponent is exact."""

_PER_LN2 = 1.0 / np.log(2.0)

# The bits of a double after its first: from 2^52 on, doubles are whole numbers.
_ROUNDS = 1.5 * 2.0**52
"""Added to a small number it leaves the nearest whole one in the lowest bits."""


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


@compiled(nogil=True, fastmath={"reassoc", "contract", "nnan", "nsz"})
def _largest(values):
    found = values[0]
    for i in range(values.shape[0]):
        found = max(found, values[i])
    return found


@compiled(nogil=True)
def _add_row(step, row, out):
    for i in range(out.shape[0]):
        out[i] += step * np.float32(row[i])
