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
from typing import Any, NamedTuple, Sequence

import numba
import numpy as np

from sv_pgs.compiled import compiled
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.host_kernels import launch, row_sums
from sv_pgs.memory_broker import HOST, MemoryBroker, current_broker
from sv_pgs.shared_crosses import WHOLE, Crosses, covariance, cross_bytes, crosses, without
from sv_pgs.shared_rows import SharedRows

# The records with one correlation for all orders and traits: 2 kB a record, which stays in a core's share of the third-level cache. The solution does not
# depend on it.
PIECE = 1024
"""The members that share one table of correlations."""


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


# The five quantities named.
_KL, _SIZE, _MEAN, _VARIANCE, _SHIFT = range(5)
"""What a law leaves per member, on the second axis of the laws held. ``_SIZE`` is that of the KL term's pieces."""

_QUANTITIES = _SHIFT + 1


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


@compiled(parallel=True, nogil=True)
def _repeat(table, record, found):
    """``found`` [members, members]: what the ``table`` of different records has for two members, whose ``record`` is each one's."""
    for j in numba.prange(record.shape[0]):
        own = table[record[j]]
        for k in range(record.shape[0]):
            found[j, k] = own[record[k]]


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
        self._crosses, self._halves, self._before = dict[int, Crosses](), dict[int, np.ndarray](), set[int]()
        self._again, self._seconds = 0, 0.0

    def of(self, piece: int, codes: SharedRows, rows: np.ndarray) -> _Genotypes:
        """``piece``, whose members have the ``rows`` of ``codes``."""
        if piece not in self.made:
            own, record = np.unique(rows, return_inverse=True)
            self.made[piece] = _Genotypes(SharedRows(codes.packed, codes.place[own], codes.means[own], codes.scales[own]), record)
        return self.made[piece]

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
        return _among_members(found, self.made[piece].record)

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
    if np.array_equal(record, np.arange(table.shape[0])):
        return table
    # Every read asks for the table of every piece, and numpy's index by two lists runs on one processor.
    found = np.empty((record.shape[0], record.shape[0]), dtype=table.dtype)
    launch(_repeat, table, record, found)
    return found


def _tables(source: Any, pieces: Pieces) -> _Tables:
    """The tables of ``pieces``, one set for as long as ``source`` lives."""
    kept, name = source.kept(), (_Tables, pieces.key)
    if name not in kept:
        kept[name] = _Tables(pieces)
    return kept[name]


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


@compiled(nogil=True)
def _add_row(step, row, out):
    for i in range(out.shape[0]):
        out[i] += step * np.float32(row[i])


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
