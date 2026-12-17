"""What a mean-field solution's bound leaves out because it takes linked records as independent.

A solution q = prod_j q_j with variances v_j has a bound on the evidence. Moving every mean m_j by u_j v_j^1/2 at the same prior changes that bound
by -u'J u / 2 to second order, with

    J = D + A R A,    a_j^2 = v_j x_j'W x_j / noise,    D = diag(1 - a_j^2),

R the records' correlations in the trait's metric after the covariates. The solution's surroundings then hold

    T = -1/2 log|J|

more than the solution by itself, and for normal effects bound + T is the evidence. An effect whose law is split between sizes can have a_j^2 above one. At a
maximum of the bound J is positive definite all the same, and T is at least zero, for J has ones on its diagonal. Where J has a negative direction the bound
rises along it: the solution is a saddle, T has no value, and ``LinkedEffects.negative`` counts such directions.

**Members on one record** have correlation one. Two with shares q and b of it are, for all other records, one with (q + b - 2 q b) / (1 - q b), and |J| has the
factor 1 - q b besides: negative where the bound rises when one of the two takes the effect alone.

**Records of one window** are held exactly: ``CohortLinks`` keeps each window's correlations over all people, made once for a cohort and all its traits. A
trait's own weights change a correlation by no more than chance does.

**LD between windows** is read from the cohort's directions (``thin_factors``): with the loadings n_j = Z'x_j / |x_j| they give the model
R^ = N Z'Z N' + diag(1 - n_j'Z'Z n_j), whose determinants cost next to nothing. What the windows lose of the model stands for what they lose of R:

    log|J| = L(R) + log|J^| - L(R^),    J^ = D + A R^ A,

L the value that windows alone give (below). Inside a window nothing rests on the model. What the directions leave of a record, 1 - n_j'n_j, goes with no other
in the model, not even by chance, so L(R^) has J^_P(s) = 1 - A^2 diag(n'n) + s A N N'A: without directions L(R^) and log|J^| are zero, and with all of them R^ is R.

**Records of different windows by chance.** Their other correlations are about n^-1/2, but there are so many that they change log|J| by about (sum a^2)^2 / 2n,
thousands of nats for a trait on which every record acts. The column spaces of different windows P lie at random to each other, so the X_P (D^-1 A^2)_P X_P' are
free of each other as n grows, and the log-determinant of 1 + a sum of free matrices is known from each one's alone:

    L = sum_P [log|J_P(s_P)| + n log(1 - t_P / n)] + sum_i log(1 + w_i tau),    J_P(s) = D + s A R_P A,
    t_P = tr[J_P(s_P)^-1 s_P A R_P A] = kappa tau_P,    tau = sum_P tau_P / n,
    kappa = mean_i w_i / (1 + w_i tau),    s_P = kappa / (1 - t_P / n).

n are the directions of the people that the covariates leave, w_i a trait's weights of the people, their mean one, and kappa the share of the people that the
effects leave: 1 / (1 + tau) where all weigh alike.

**The traces.** L is stationary in the tau_P, so an error in them enters squared. A window's trace t_P at any s_P gives tau_P = t_P / kappa_P with
kappa_P = s_P (1 - t_P / n), taken as the next one. The model's own are the first ones for R. J_P(s) has no fewer negative directions than J_P, for s is at most
one and A R A has none.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Callable, NamedTuple

import numba
import numpy as np
from threadpoolctl import threadpool_limits

from sv_pgs import host_kernels
from sv_pgs._typing import F64Array, I64Array
from sv_pgs.compiled import compiled
from sv_pgs.dual_solve import covariate_whitener
from sv_pgs.memory_broker import to_host
from sv_pgs.thin_factors import CohortDirections

WINDOW = 1024
"""The records whose correlations with each other are held: 4 KB a record."""

_SIDE = 64
"""The records that a window's elimination takes at once."""

_STEP = float(np.cbrt(np.finfo(np.float64).eps))
"""The relative move of s that gives t_P = d log|J_P| / d log s: a central difference is off by about its square, and by the rounding over it."""

Window = Callable[[float], tuple[float, float, int]]
"""s -> (log|J_P(s)|, t_P, how many negative directions J_P(s) has)."""


@dataclass(frozen=True)
class CohortLinks:
    """Each window's correlations [window, window] after the covariates, float32, for every trait of a cohort. Window w holds the records ``edges[w]`` to
    ``edges[w + 1]``, ``squares`` are the records' |x_j|^2, ``free`` the people less the covariates' rank, and ``directions`` carry the LD between windows."""

    edges: I64Array
    tables: tuple[np.ndarray, ...]
    squares: F64Array
    free: int
    directions: CohortDirections

    @property
    def nbytes(self) -> int:
        return sum(table.nbytes for table in self.tables) + self.squares.nbytes

    @cached_property
    def model(self) -> tuple[tuple[np.ndarray, ...], tuple[tuple[tuple[tuple[int, slice], ...], F64Array], ...]]:
        """The directions' correlations. Per window the n_j [window, r_b], float32, on its block's directions turned by the root of Z_b'Z_b, so that n_i'n_j is
        what they give two records of a block. And per chromosome its windows, each with its block's rows of C^1/2 [r, r]: n_i'C_ab n_j is what they give a record
        of block a and one of block b."""
        loadings, chromosomes, blocks = {}, [], np.cumsum([0, *(part.shape[0] for part in self.directions.loadings)])
        inverse = np.divide(1.0, np.sqrt(self.squares), out=np.zeros(self.squares.shape), where=self.squares > 0.0)
        window_block = np.searchsorted(blocks, self.edges[:-1], side="right") - 1
        for members, middle in self.directions.middles:
            starts = np.cumsum([0, *(self.directions.loadings[block].shape[1] for block in members)])
            turn, windows = np.zeros(middle.shape), []
            for block, first, last in zip(members, starts[:-1], starts[1:]):
                own = slice(int(first), int(last))
                root = _root(middle[own, own])
                turn[own, own] = _root(middle[own, own], inverse=True)
                for window in np.flatnonzero(window_block == block).tolist():
                    here = slice(int(self.edges[window]), int(self.edges[window + 1]))
                    part = self.directions.loadings[block][here.start - blocks[block] : here.stop - blocks[block]]
                    loadings[window] = (inverse[here, None] * (part @ root)).astype(np.float32)
                    windows.append((window, own))
            chromosomes.append((tuple(windows), _root(turn @ middle @ turn)))
        return tuple(loadings[window] for window in range(len(loadings))), tuple(chromosomes)


class LinkedEffects(NamedTuple):
    """T in nats and each window's part of it, not a number where J has ``negative`` directions, counted window by window, or between windows where none has one."""

    term: float
    windows: F64Array
    negative: int = 0


def cohort_links(source: Any, covariates: Any, directions: CohortDirections) -> CohortLinks:
    """The links of ``source``'s records (``dual_solve.DualTileSource``), one read. A window ends where a block does."""
    xp = source.array_module
    whitener = covariate_whitener(xp, xp.asarray(covariates))
    basis = xp.asarray(covariates) @ whitener
    edges, tables, squares = [0], [], []
    for start, stop, tile in source.blocks():
        for first in range(0, stop - start, WINDOW):
            columns = tile.columns(np.arange(first, min(first + WINDOW, stop - start)))
            columns = columns - _product(xp, basis, _cross(xp, basis, columns))
            square = xp.sum(columns * columns, axis=0)
            # A record that the covariates determine has no effect of its own and no correlation.
            columns = columns * xp.where(square > 0.0, 1.0 / xp.sqrt(xp.where(square > 0.0, square, 1.0)), 0.0)
            tables.append(np.asarray(to_host(_cross(xp, columns, columns)), dtype=np.float32))
            squares.append(np.asarray(to_host(square), dtype=np.float64))
            edges.append(edges[-1] + tables[-1].shape[0])
    rank = int(np.count_nonzero(np.any(np.asarray(to_host(whitener)) != 0.0, axis=0)))
    return CohortLinks(np.array(edges, dtype=np.int64), tuple(tables), np.concatenate(squares), int(source.sample_count) - rank, directions)


def linked_effects(links: CohortLinks, record: I64Array, shares: F64Array, weights: F64Array | None, tolerance: float) -> LinkedEffects:
    """T within ``tolerance`` nats of its formula, for members whose a_j^2 are ``shares``, each on its ``record``; ``weights`` are a yes/no trait's of the people."""
    square, factor = _joined(record, shares, int(links.edges[-1]))
    parts = [square[first:last] for first, last in zip(links.edges[:-1], links.edges[1:])]
    # The covariates take as large a share of the people at every weight.
    each_weighs = np.ones(1) if weights is None else weights / np.mean(weights)

    loadings, chromosomes = links.model
    with ThreadPoolExecutor(numba.get_num_threads()) as pool, threadpool_limits(1, user_api="blas"):

        def alone(windows: list[Window], start: F64Array) -> tuple[F64Array, F64Array, int]:
            return _by_windows(pool, windows, start, float(links.free), each_weighs, tolerance)

        inner = list(pool.map(_inner, loadings, parts))
        whole = list(pool.map(lambda chromosome: _of_chromosome(inner, *chromosome), chromosomes))
        lost, slopes, _negative = alone(list(pool.map(_of_model, inner)), np.zeros(len(parts)))
        each, slopes, negative = alone([_of_table(table, part) for table, part in zip(links.tables, parts)], slopes)
    negative += int(np.count_nonzero(factor <= 0.0))
    negative = negative or sum(count for _value, count in whole)
    if negative:
        return LinkedEffects(np.nan, np.full(len(parts), np.nan), negative)
    # What lies between windows goes to them by their traces.
    between, total = sum(value for value, _count in whole) - float(np.sum(lost)), float(np.sum(slopes))
    each += np.add.reduceat(np.log(factor), links.edges[:-1]) + (between * slopes / total if total > 0.0 else 0.0)
    return LinkedEffects(-0.5 * float(np.sum(each)), -0.5 * each)


def _joined(record: I64Array, shares: F64Array, count: int) -> tuple[F64Array, F64Array]:
    """Each record's share as its members have it together, and the factor of |J| that they bring besides."""
    order = np.argsort(record, kind="stable")
    held = record[order]
    first = np.flatnonzero(np.concatenate([[True], held[1:] != held[:-1]]))
    place = np.arange(held.size) - np.repeat(first, np.diff(np.append(first, held.size)))
    square, factor = np.zeros(count), np.ones(count)
    for turn in range(int(place.max(initial=-1)) + 1):
        members = order[place == turn]
        at, own = record[members], shares[members]
        left = 1.0 - square[at] * own
        factor[at] *= left
        # A record whose members have a negative direction among themselves is told by its factor.
        square[at] = np.where(factor[at] > 0.0, (square[at] + own - 2.0 * square[at] * own) / np.where(left > 0.0, left, 1.0), 0.0)
    return square, factor


def _by_windows(
    pool: ThreadPoolExecutor, windows: list[Window], slopes: F64Array, people: float, each_weighs: F64Array, tolerance: float,
) -> tuple[F64Array, F64Array, int]:
    """L's part for each window, the tau_P n where it is stationary, looked for from ``slopes`` on, and the negative directions of the J_P(s_P)."""

    def at(slopes: F64Array) -> tuple[F64Array, F64Array]:
        """The s_P, and L without the windows' own determinants, by windows."""
        total = float(np.sum(slopes)) / people
        kappa = float(np.mean(each_weighs / (1.0 + each_weighs * total)))
        left, apart = 1.0 - kappa * slopes / people, people * float(np.mean(np.log1p(each_weighs * total)))
        return kappa / left, people * np.log(left) + (apart * slopes / (total * people) if total > 0.0 else 0.0)

    scales, rest = at(slopes)
    while True:
        values, traces, negative = (np.array(column) for column in zip(*pool.map(lambda window, scale: window(scale), windows, scales)))
        if np.any(negative):
            return values, slopes, int(np.sum(negative))
        slopes = traces / (scales * (1.0 - traces / people))
        before, own = float(np.sum(values + rest)), scales
        scales, rest = at(slopes)
        # The windows' own determinants at the next s_P, from their traces.
        each = values + traces * np.log(scales / own) + rest
        if abs(float(np.sum(each)) - before) <= tolerance:
            return each, slopes, 0


def _of_table(table: np.ndarray, square: F64Array) -> Window:
    def window(scale: float) -> tuple[float, float, int]:
        value, negative = _eliminated(_filled(table, square, scale))
        if negative:
            return value, 0.0, negative
        above, below = (_eliminated(_filled(table, square, scale * (1.0 + step)))[0] for step in (_STEP, -_STEP))
        return value, (above - below) / (2.0 * _STEP), 0

    return window


class _Inner(NamedTuple):
    """A window of the model, J^_P(s) = d + s A N N'A with d = 1 - a^2 n'n: |d| |1 + s G|, G = N'A d^-1 A N [r_b, r_b]."""

    value: float  # log|d|
    negative: int  # of d
    square: F64Array  # G


def _inner(loadings: np.ndarray, square: F64Array) -> _Inner:
    own = 1.0 - square * np.einsum("ij,ij->i", loadings, loadings, dtype=np.float64)
    return _Inner(float(np.sum(np.log(np.abs(own)))), int(np.count_nonzero(own < 0.0)), loadings.T @ (loadings * (square / own)[:, None]))


def _of_model(inner: _Inner) -> Window:
    lengths = np.linalg.eigvalsh(inner.square)

    def window(scale: float) -> tuple[float, float, int]:
        each = 1.0 + scale * lengths
        return inner.value + float(np.sum(np.log(np.abs(each)))), float(np.sum(scale * lengths / each)), inner.negative - int(np.count_nonzero(each < 0.0))

    return window


def _of_chromosome(inner: list[_Inner], windows: tuple[tuple[int, slice], ...], root: F64Array) -> tuple[float, int]:
    """log|J^| over a chromosome and how many negative directions it has (``CohortLinks.model``)."""
    joint = np.eye(root.shape[1])
    for window, rows in windows:
        joint += root[rows].T @ inner[window].square @ root[rows]
    value, fewer = _eliminated(joint)
    return value + sum(inner[window].value for window, _rows in windows), sum(inner[window].negative for window, _rows in windows) - fewer


def _root(square: F64Array, inverse: bool = False) -> F64Array:
    """The symmetric root of a matrix without negative directions, or its inverse on the directions that rounding leaves."""
    lengths, axes = np.linalg.eigh(0.5 * (square + square.T))
    kept = lengths > np.finfo(np.float64).eps * lengths.size * float(np.max(lengths, initial=0.0))
    powers = np.where(kept, lengths, 1.0) ** (-0.5 if inverse else 0.5) * kept
    return (axes * powers) @ axes.T


@compiled(nogil=True, error_model="numpy")
def _filled(table, square, scale):
    """D + scale A R A, its lower half."""
    count = square.shape[0]
    root, matrix = np.sqrt(scale * square), np.zeros((count, count))
    for i in range(count):
        for k in range(i):
            matrix[i, k] = root[i] * root[k] * table[i, k]
        matrix[i, i] = 1.0 - square[i] + scale * square[i]
    return matrix


@compiled(nogil=True, error_model="numpy")
def _eliminated(matrix):
    """The logarithm of the determinant's size and the negative directions of ``matrix`` = L diag(d) L', whose lower half is read and overwritten: as many as there
    are negative pivots d (Sylvester)."""
    count = matrix.shape[0]
    total, negative = 0.0, 0
    for first in range(0, count, _SIDE):
        last = min(first + _SIDE, count)
        for i in range(first, count):
            for k in range(first, min(i, last)):
                # L_ik d_k, before its division
                for c in range(first, k):
                    matrix[i, k] -= matrix[i, c] * matrix[k, c]
            if i < last:
                for k in range(first, i):
                    held = matrix[i, k] / matrix[k, k]
                    matrix[i, i] -= matrix[i, k] * held
                    matrix[i, k] = held
                pivot = matrix[i, i]
                total += np.log(abs(pivot))
                negative += pivot <= 0.0
        if last < count:
            below = matrix[last:, first:last].copy()
            divided = np.empty(below.shape)
            for i in range(below.shape[0]):
                for k in range(below.shape[1]):
                    divided[i, k] = below[i, k] / matrix[first + k, first + k]
            for start in range(0, below.shape[0], 2 * _SIDE):
                stop = min(start + 2 * _SIDE, below.shape[0])
                matrix[last + start :, last + start : last + stop] -= np.dot(below[start:], divided[start:stop].T)
    return total, negative


def _product(xp: Any, left: Any, right: Any) -> Any:
    return host_kernels.product(left, right) if xp is np else left @ right


def _cross(xp: Any, left: Any, right: Any) -> Any:
    return host_kernels.cross(left, right) if xp is np else left.T @ right
