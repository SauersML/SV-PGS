"""What a mean-field solution's bound leaves out because it takes linked records as independent.

A solution q = prod_j q_j with variances v_j has a bound on the evidence. Moving every mean m_j by u_j v_j^1/2 at the same prior changes that bound
by -u'J u / 2 to second order, with

    J = D + A R A,    a_j^2 = v_j x_j'W x_j / noise,    D = diag(1 - a_j^2),

R the records' correlations in the trait's metric after the covariates. The solution's surroundings then hold

    T = -1/2 log|J|

more than the solution by itself, and for normal effects bound + T is the evidence. An effect whose law is split between sizes can have a_j^2 above one. At a
maximum of the bound J is positive definite all the same, and T is at least zero, for J has ones on its diagonal. Where J has a negative direction the bound
rises along it: the solution is a saddle, T has no value, and ``LinkedEffects.negative`` counts such directions.

**Members of one window**, a piece of the sweeps, are held exactly, by the table of correlations over all people that the sweeps go by (``piece_sweeps``). Two on
one record have correlation one there. A trait's own weights change a correlation by no more than chance does.

**LD between windows** is read from the cohort's directions (``thin_factors``), orthonormal within a block: with the loadings n_j = Z'x_j / |x_j| they give the
model R^ = N C N' + diag(1 - n_j'n_j), C = Z'Z, whose determinants cost next to nothing. What the windows lose of the model stands for what they lose of R:

    log|J| = L(R) + log|J^| - L(R^),    J^ = D + A R^ A,

L the value that windows alone give (below). Inside a window nothing rests on the model. What the directions leave of a record, 1 - n_j'n_j, goes with no other
in the model, not even by chance, so L(R^) has J^_P(s) = 1 - A^2 diag(n'n) + s A N N'A: without directions L(R^) and log|J^| are zero, and with all of them R^
is R. With d = 1 - A^2 diag(n'n) and G = N'A d^-1 A N, which has no part between blocks,

    log|J^| = log|d| + log|C| + log|C^-1 + G|.

**Records of different windows by chance.** Their other correlations are about n^-1/2, but there are so many that they change log|J| by about (sum a^2)^2 / 2n,
thousands of nats for a trait on which every record acts. The column spaces of different windows P lie at random to each other, so the X_P (D^-1 A^2)_P X_P' are
free of each other as n grows, and the log-determinant of 1 + a sum of free matrices is known from each one's alone:

    L = sum_P [log|J_P(s_P)| + n log(1 - t_P / n)] + sum_i log(1 + w_i tau),    J_P(s) = D + s A R_P A,
    t_P = tr[J_P(s_P)^-1 s_P A R_P A] = kappa tau_P,    tau = sum_P tau_P / n,
    kappa = mean_i w_i / (1 + w_i tau),    s_P = kappa / (1 - t_P / n).

n are the directions of the people that the covariates leave, w_i a trait's weights of the people, their mean one, and kappa the share of the people that the
effects leave: 1 / (1 + tau) where all weigh alike.

**The traces.** L is stationary in the tau_P, so an error in them enters squared. A window's trace t_P at any s_P gives tau_P = t_P / kappa_P with
kappa_P = s_P (1 - t_P / n), taken as the next one. The model's own are the first ones for R. log|J_P(s)| has the slope t_P in log s, and where no a_j^2 is above
one it bends by no more than t_P, so a move of the s_P that leaves half of sum_P t_P (their moves)^2 within the tolerance needs no new determinant.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

import numba
import numpy as np
from threadpoolctl import threadpool_limits

from sv_pgs._typing import F64Array, I64Array
from sv_pgs.compiled import compiled
from sv_pgs.piece_sweeps import _UNIT, Pieces, held_tables
from sv_pgs.thin_factors import CohortDirections

_SIDE = 64
"""The records that a window's elimination takes at once."""

_STEP = float(np.cbrt(np.finfo(np.float64).eps))
"""The move of log s either way whose two determinants give log|J_P| by their mean and t_P by their difference: both are off by about its square."""

Window = Callable[[float], tuple[float, float, int]]
"""s -> (log|J_P(s)|, t_P, how many negative directions J_P(s) has)."""


@dataclass(frozen=True)
class CohortLinks:
    """What every trait of a cohort shares, its members in ``pieces``' order. Window w holds the members ``edges[w]`` to ``edges[w + 1]``, whose correlations are
    ``tables[w]``, in the sweeps' unit, and whose n_j are ``loadings[w]``, float32. Per chromosome its windows, each with its block's place among the directions,
    C^-1 and log|C|. ``free``: the people less the covariates' rank."""

    members: I64Array
    edges: I64Array
    tables: tuple[np.ndarray, ...]
    loadings: tuple[np.ndarray, ...]
    chromosomes: tuple[tuple[tuple[tuple[int, slice], ...], F64Array, float], ...]
    free: int


class LinkedEffects(NamedTuple):
    """T in nats, not a number where J has ``negative`` directions, counted window by window, or between windows where none has one."""

    term: float
    negative: int = 0


def cohort_links(source: Any, pieces: Pieces, record: I64Array, squares: F64Array, free: int, directions: CohortDirections | None = None) -> CohortLinks:
    """The links of members on the ``record`` each, whose |x_j|^2 over all people are ``squares``, by record. The tables are those of the sweeps over ``pieces``.
    Without ``directions`` nothing is said of LD between windows, only of what chance links there."""
    tables = held_tables(source, pieces, record)
    if directions is None:
        return CohortLinks(pieces.members, pieces.bounds, tables, tuple(np.zeros((table.shape[0], 0), dtype=np.float32) for table in tables), (), free)
    starts, block = [start for start, _stop in source.block_bounds], np.repeat(np.arange(len(pieces.of_block)), pieces.of_block)
    lengths = np.sqrt(squares)
    inverse = np.divide(1.0, lengths, out=np.zeros(lengths.shape), where=lengths > 0.0)
    loadings = []
    for own, first, last in zip(block, pieces.bounds[:-1], pieces.bounds[1:]):
        records = record[pieces.members[first:last]]
        loadings.append((directions.loadings[own][records - starts[own]] * inverse[records, None]).astype(np.float32))
    chromosomes = []
    for members, middle in directions.middles:
        ends = np.cumsum([0, *(directions.loadings[own].shape[1] for own in members)])
        places = {own: slice(int(first), int(last)) for own, first, last in zip(members, ends[:-1], ends[1:])}
        # Directions that two blocks share leave C singular. This much more of each changes log|J^| by its share of the trace of G.
        joint = middle + np.sqrt(np.finfo(np.float64).eps) * np.eye(middle.shape[0])
        chromosomes.append((
            tuple((window, places[own]) for window, own in enumerate(block.tolist()) if own in places), np.linalg.inv(joint), float(np.linalg.slogdet(joint)[1]),
        ))
    return CohortLinks(pieces.members, pieces.bounds, tables, tuple(loadings), tuple(chromosomes), free)


def linked_effects(links: CohortLinks, shares: F64Array, weights: F64Array | None, tolerance: float) -> LinkedEffects:
    """T within about ``tolerance`` nats of its formula, for members whose a_j^2 are ``shares``; ``weights`` are the trait's of the people, 0 for one it leaves out."""
    parts = np.split(shares[links.members], links.edges[1:-1])
    # The covariates take as large a share of the people at every weight.
    each_weighs = np.ones(1) if weights is None else weights / np.mean(weights)
    with ThreadPoolExecutor(numba.get_num_threads()) as pool, threadpool_limits(1, user_api="blas"):

        def alone(windows: list[Window], start: F64Array) -> tuple[float, F64Array, int]:
            return _by_windows(pool, windows, start, float(links.free), each_weighs, tolerance)

        inner = list(pool.map(_inner, links.loadings, parts))
        whole = list(pool.map(lambda chromosome: _of_chromosome(inner, *chromosome), links.chromosomes))
        lost, slopes, _negative = alone(list(pool.map(_of_model, inner)), np.zeros(len(parts)))
        held, _slopes, negative = alone([_of_table(table, part) for table, part in zip(links.tables, parts)], slopes)
    negative = negative or sum(count for _value, count in whole)
    return LinkedEffects(np.nan, negative) if negative else LinkedEffects(-0.5 * (held + sum(value for value, _count in whole) - lost))


def _by_windows(
    pool: ThreadPoolExecutor, windows: list[Window], slopes: F64Array, people: float, each_weighs: F64Array, tolerance: float,
) -> tuple[float, F64Array, int]:
    """L, the tau_P n where it is stationary, looked for from ``slopes`` on, and the negative directions of the J_P(s_P)."""

    def at(slopes: F64Array) -> tuple[F64Array, float]:
        """The s_P, and L without the windows' own determinants."""
        total = float(np.sum(slopes)) / people
        kappa = float(np.mean(each_weighs / (1.0 + each_weighs * total)))
        left = 1.0 - kappa * slopes / people
        return kappa / left, people * float(np.sum(np.log(left)) + np.mean(np.log1p(each_weighs * total)))

    scales, _rest = at(slopes)
    while True:
        values, traces, negative = (np.array(column) for column in zip(*pool.map(lambda window, scale: window(scale), windows, scales)))
        if np.any(negative):
            return np.nan, slopes, int(np.sum(negative))
        slopes, own = traces / (scales * (1.0 - traces / people)), scales
        scales, rest = at(slopes)
        moved = np.log(scales / own)
        if 0.5 * float(traces @ moved**2) <= tolerance:
            return float(np.sum(values + traces * moved)) + rest, slopes, 0


def _of_table(table: np.ndarray, square: F64Array) -> Window:
    def window(scale: float) -> tuple[float, float, int]:
        (above, more), (below, fewer) = (_eliminated(_filled(table, square, scale * np.exp(step))) for step in (_STEP, -_STEP))
        return 0.5 * (above + below), (above - below) / (2.0 * _STEP), max(more, fewer)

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


def _of_chromosome(inner: list[_Inner], windows: tuple[tuple[int, slice], ...], inverse: F64Array, logarithm: float) -> tuple[float, int]:
    """log|J^| over a chromosome and how many negative directions it has (``CohortLinks``)."""
    joint = inverse.copy()
    for window, own in windows:
        joint[own, own] += inner[window].square
    value, fewer = _eliminated(joint)
    return logarithm + value + sum(inner[window].value for window, _own in windows), sum(inner[window].negative for window, _own in windows) - fewer


@compiled(nogil=True, error_model="numpy")
def _filled(table, square, scale):
    """D + scale A R A, its lower half."""
    count = square.shape[0]
    root, matrix = np.sqrt(scale * square), np.zeros((count, count))
    for i in range(count):
        for k in range(i):
            matrix[i, k] = root[i] * root[k] * _UNIT * table[i, k]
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
