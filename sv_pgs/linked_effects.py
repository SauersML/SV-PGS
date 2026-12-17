"""What a mean-field solution's bound leaves out because it takes linked records as independent.

A solution q = prod_j q_j with variances v_j has a bound on the evidence. Moving every mean m_j by u_j v_j^1/2 at the same prior changes that bound
by -u'J u / 2 to second order, with

    J = D + A R A,    a_j^2 = v_j x_j'W x_j / noise,    D = diag(1 - a_j^2),

R the records' correlations. The solution's surroundings then hold

    T = -1/2 log|J|

more than the solution by itself, and for normal effects bound + T is the evidence. An effect whose law is split between sizes can have a_j^2 above one. At a
maximum of the bound J is positive definite all the same, and T is at least zero, for J has ones on its diagonal. Where J has a negative direction the bound
rises along it: the solution is a saddle, T has no value, and ``LinkedEffects.negative`` counts such directions.

**Members of one piece** of the sweeps are held exactly, by the table of correlations that the sweeps go by (``piece_sweeps``). Two on one record have
correlation one there. The table is of the genotypes over all people, whatever a trait adjusts for and however it weighs them.

**Records of different pieces are linked by chance here.** Their correlations are about n^-1/2, but there are so many that they change log|J| by about
(sum a^2)^2 / 2n, thousands of nats for a trait on which every record acts. The column spaces of different pieces P lie at random to each other, so the
X_P (D^-1 A^2)_P X_P' are free of each other as n grows, and the log-determinant of 1 + a sum of free matrices is known from each one's alone:

    log|J| = sum_P [log|J_P(s_P)| + n log(1 - t_P / n)] + sum_i log(1 + w_i tau),    J_P(s) = D + s A R_P A,
    t_P = tr[J_P(s_P)^-1 s_P A R_P A] = kappa tau_P,    tau = sum_P tau_P / n,
    kappa = mean_i w_i / (1 + w_i tau),    s_P = kappa / (1 - t_P / n).

n are the directions of the people that the covariates leave, w_i a trait's weights of the people, their mean one, and kappa the share of the people that the
effects leave: 1 / (1 + tau) where all weigh alike. LD that reaches from one piece to another is not in T, and no saddle between two pieces is seen. On 16,000
records of 60,000 people, about 3,000 a megabase, T was a quarter to a third too small for it.

**The slope.** The formula is stationary in the tau_P, so an error in them enters squared, and T moves with a_j^2 as if they stood still:

    dT / d log a_j^2 = (P_jj - 1) / 2,    P = J_P(s_P)^-1.

One elimination of a piece gives log|J_P|, P_jj and t_P = sum_j [1 - (1 - a_j^2) P_jj]. log|J_P(s)| has the slope t_P in log s, and where no a_j^2 is above one it
bends by no more than t_P: a move of the s_P that leaves half of sum_P t_P (their moves)^2 within the tolerance needs no new elimination.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable, NamedTuple

import numba
import numpy as np
from threadpoolctl import threadpool_limits

from sv_pgs._typing import F64Array
from sv_pgs.compiled import compiled
from sv_pgs.piece_sweeps import _UNIT, PIECE, Pieces

_SIDE = 64
"""The records that a piece's elimination takes at once."""

DETERMINED = 1.0 - PIECE * _UNIT
"""The largest a_j^2 with which J is positive definite whatever the law: D is then at least twice as large as all that the tables' rounding can take away. An effect
that is split between two sizes counts as one that the data alone hold this tightly."""


class LinkedEffects(NamedTuple):
    """T in nats, each member's P_jj, each piece's smallest pivot and how many directions J has along which the bound rises: where there is one, T and the P_jj
    are not numbers."""

    term: float
    inverse: F64Array
    pivots: F64Array
    negative: int


def linked_effects(table_of: Callable[[int], np.ndarray], pieces: Pieces, shares: F64Array, free: int, weights: F64Array | None, tolerance: float) -> LinkedEffects:
    """T within about ``tolerance`` nats of its formula, for members whose a_j^2 are ``shares``. ``table_of`` gives the table of each of
    ``pieces`` when its turn comes (``piece_sweeps.held_tables``, ``wide_sweeps.card_tables``); signs of the members in it change nothing here. ``free`` the trait's people less its covariates' rank, ``weights`` its weights of the people, 0 for one it leaves out."""
    parts, people = np.split(shares[pieces.members], pieces.bounds[1:-1]), float(free)
    # The covariates take as large a share of the people at every weight.
    each_weighs = np.ones(1) if weights is None else weights / np.mean(weights)

    def at(slopes: F64Array) -> tuple[F64Array, float]:
        """The s_P at the tau_P n ``slopes``, and log|J| there without the pieces' own determinants."""
        total = float(np.sum(slopes)) / people
        kappa = float(np.mean(each_weighs / (1.0 + each_weighs * total)))
        left = 1.0 - kappa * slopes / people
        return kappa / left, people * float(np.sum(np.log(left)) + np.mean(np.log1p(each_weighs * total)))

    scales, _rest = at(np.zeros(len(parts)))
    # Each piece has a thread of its own, and none for its matrix products.
    with ThreadPoolExecutor(numba.get_num_threads()) as pool, threadpool_limits(1, user_api="blas"):
        while True:
            found = list(pool.map(lambda piece, part, scale: _inverted(_filled(table_of(piece), part, scale)), range(len(parts)), parts, scales))
            values, pivots, negative = map(np.array, zip(*(one[:-1] for one in found)))
            if np.any(negative):
                return LinkedEffects(np.nan, np.full(shares.shape, np.nan), pivots, int(np.sum(negative)))
            traces = np.array([np.sum(1.0 - (1.0 - part) * one[3]) for part, one in zip(parts, found)])
            own = scales
            scales, rest = at(traces / (own * (1.0 - traces / people)))
            moved = np.log(scales / own)
            if not 0.5 * float(traces @ moved**2) > tolerance:  # also where a share is not a number, and then neither is T
                inverse = np.empty(shares.shape)
                inverse[pieces.members] = np.concatenate([one[3] for one in found])
                return LinkedEffects(-0.5 * (float(np.sum(values + traces * moved)) + rest), inverse, pivots, 0)


@compiled(nogil=True, error_model="numpy")
def _filled(table, square, scale):
    """D + scale A R A, its lower half, in single precision: the table's own rounding is 256 times coarser."""
    count = square.shape[0]
    root, matrix = np.empty(count, dtype=np.float32), np.zeros((count, count), dtype=np.float32)
    for i in range(count):
        root[i] = np.float32(np.sqrt(scale * square[i]))
    unit = np.float32(_UNIT)
    for i in range(count):
        for k in range(i):
            matrix[i, k] = root[i] * unit * root[k] * np.float32(table[i, k])
        matrix[i, i] = np.float32(1.0 - square[i] + scale * square[i])
    return matrix


@compiled(nogil=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _inverted(matrix):
    """(log of the determinant's size, the smallest pivot, how many are negative, the inverse's diagonal) of ``matrix`` = L diag(d) L', whose lower half is read and
    overwritten by L. There are as many negative directions as negative pivots d (Sylvester), and the inverse's diagonal is sum_i (L^-1)_ij^2 / d_i."""
    count = matrix.shape[0]
    total, negative, pivots = 0.0, 0, np.empty(count)
    for first in range(0, count, _SIDE):
        last = min(first + _SIDE, count)
        for i in range(first, count):
            for k in range(first, min(i, last)):
                # L_ik d_k, before its division
                taken = np.float32(0.0)
                for c in range(first, k):
                    taken += matrix[i, c] * matrix[k, c]
                matrix[i, k] -= taken
            if i < last:
                for k in range(first, i):
                    held = np.float32(matrix[i, k] / pivots[k])
                    matrix[i, i] -= matrix[i, k] * held
                    matrix[i, k] = held
                pivots[i] = matrix[i, i]
                total += np.log(abs(pivots[i]))
                negative += pivots[i] <= 0.0
        if last < count:
            below = matrix[last:, first:last].copy()
            for i in range(last, count):
                for k in range(first, last):
                    matrix[i, k] = np.float32(matrix[i, k] / pivots[k])
            divided = matrix[last:, first:last].copy()
            for start in range(0, below.shape[0], 2 * _SIDE):
                stop = min(start + 2 * _SIDE, below.shape[0])
                matrix[last + start :, last + start : last + stop] -= np.dot(below[start:], divided[start:stop].T)
    inverse, diagonal = np.zeros((count, count), dtype=np.float32), np.zeros(count)  # L^-1, whose rows follow from those above
    for first in range(0, count, _SIDE):
        last = min(first + _SIDE, count)
        rows = np.zeros((last - first, last), dtype=np.float32)
        for start in range(0, first, 2 * _SIDE):
            stop = min(start + 2 * _SIDE, first)
            rows[:, start:stop] = -np.dot(matrix[first:last, start:first].copy(), inverse[start:first, start:stop].copy())
        for i in range(last - first):
            rows[i, first + i] = np.float32(1.0)
            for k in range(i):
                held = matrix[first + i, first + k]
                for c in range(first + k + 1):
                    rows[i, c] -= held * rows[k, c]
            for c in range(first + i + 1):
                diagonal[c] += np.float64(rows[i, c]) ** 2 / pivots[first + i]
        inverse[first:last, :last] = rows
    return total, pivots.min(), negative, diagonal
