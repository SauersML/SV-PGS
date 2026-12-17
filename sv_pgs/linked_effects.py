"""What a mean-field solution's bound leaves out because it takes linked records as independent.

A solution q = prod_j q_j with variances V has the bound ELBO(q). Let C be the records' products X'WX / noise without its diagonal and J = I + V^1/2 C V^1/2.
Moving every mean m_j by u_j v_j^1/2 at the same prior changes the bound by -u'J u / 2 to second order: that is the solution's surroundings, and

    T = -1/2 log|J|

is what they hold beyond the solution itself. For normal effects ELBO + T is the evidence. Where J has a negative direction the bound rises along it: such a
solution is a saddle and not a maximum, however little the last sweeps gained, and ``negative`` counts these directions. There T is no evidence.

J comes from the windows of a fit's rounds (``window_rounds.CohortWindows``): two records of one window are linked as in its directions, and those of windows further
apart through the windows between them, as in a chain. With D what is left of the diagonal, which is negative where a record's variance is above what the data
alone would give it, L_w a window's loadings and M_w = L_w' V D^-1 L_w,

    log|J| = log|D| + sum_w log|I + P_w M_w|,    P_1 = I,    P_(w+1) = I - C'(I - Q_w) C,    Q_w = (P_w^-1 + M_w)^-1,    C = Z_w'Z_(w+1):

P_w is what the windows before leave open of the directions of w. J has as many negative directions as D, less those of every P_w^-1 + M_w, and more those of every P_w (Sylvester).

What a window's directions leave between two of its records, E_jk, is orthogonal to them, so the products L_j'L_k are too large just where E takes from them. To second order
in the effects' shares a_j = v_j x_j'W x_j / noise that adds sum_(j != k) a_j a_k (2 L_j'L_k E_jk + E_jk^2) / 4, whose sum over k needs one number a record (``crossed``) where
the a_k around it are alike; their mean over the window stands for them.
"""
from __future__ import annotations

from typing import NamedTuple

import numba
import numpy as np

from sv_pgs._typing import F64Array, I64Array
from sv_pgs.compiled import compiled
from sv_pgs.host_kernels import _launch_blas
from sv_pgs.window_rounds import CohortWindows


class LinkedEffects(NamedTuple):
    """T in nats, and how many directions J has along which the bound rises: with any, the solution isn't a maximum."""

    term: float
    negative: int


@compiled(parallel=True, nogil=True, error_model="numpy")
def _chains(chains, edges, ranks, loading_starts, beside_starts, joined, loadings, beside, weight, found):
    """For each window log|I + P_w M_w|, M_w = L'diag(weight) L, and how many negative eigenvalues P_w^-1 + M_w has more than P_w. With P_w = R S R', S its signs,
    both come from S + R'M_w R. Where no weight so far is negative, neither is an eigenvalue, and R and the determinant are Cholesky's."""
    for task in numba.prange(chains.shape[0] - 1):
        first_window, last_window = chains[np.int64(task)], chains[np.int64(task) + 1]
        open_part, positive = np.eye(ranks[first_window]), True
        for window in range(first_window, last_window):
            first, count, rank = edges[window], edges[window + 1] - edges[window], ranks[window]
            part = loadings[loading_starts[window] : loading_starts[window + 1]].reshape((count, rank))
            scaled, turned = np.empty((count, rank)), np.empty((count, rank))
            for local in range(count):
                for index in range(rank):
                    scaled[local, index] = part[local, index]
                    turned[local, index] = weight[first + local] * scaled[local, index]
                positive = positive and weight[first + local] >= 0.0
            if positive:
                root, sides = np.linalg.cholesky(open_part), np.ones(rank)
            else:
                values, root = np.linalg.eigh(open_part)
                sides = np.where(values < 0.0, -1.0, 1.0)
                root = np.ascontiguousarray(root * np.sqrt(np.abs(values)))
            within = np.dot(root.T, np.dot(np.dot(scaled.T, turned), root))
            for index in range(rank):
                within[index, index] += sides[index]
            sizes = np.square(np.diag(np.linalg.cholesky(within))) if positive else np.linalg.eigvalsh(within)
            found[window, 0], found[window, 1] = np.log(np.abs(sizes)).sum(), (sizes < 0.0).sum() - (sides < 0.0).sum()
            if window + 1 < last_window:
                following = ranks[window + 1]
                link = np.empty((rank, following))
                flat = beside[beside_starts[window + 1] : beside_starts[window + 2]].reshape((joined[window + 1], following))
                for row in range(rank):
                    for column in range(following):
                        link[row, column] = flat[row, column]
                seen = np.dot(root.T, link)
                open_part = np.dot(seen.T, np.linalg.solve(within, seen)) - np.dot(link.T, link)
                for index in range(following):
                    open_part[index, index] += 1.0


def linked_effects(windows: CohortWindows, record: I64Array, variance: F64Array, squares: F64Array, noise: float) -> LinkedEffects:
    """T of a solution with ``variance`` v_j a member, each on its ``record``, in the metric where a record's x'Wx is ``squares``, at this ``noise``.

    Members on one record are fully linked. Their part of D is diag(1 - v_j w) + e v^1/2 v^1/2', w = x'Wx / noise and e the share of w outside the directions, whose
    determinant and inverse need only the sum of v_j / (1 - v_j w) over them."""
    omega = squares / noise
    own = 1.0 - variance * omega[record]
    own = np.where(own == 0.0, np.finfo(np.float64).eps, own)
    together = np.bincount(record, weights=variance / own, minlength=omega.shape[0])
    rest = 1.0 + together * windows.left * omega
    scale = np.divide(omega, windows.squares, out=np.zeros_like(omega), where=windows.squares > 0.0)
    found, chains = np.empty((windows.ranks.shape[0], 2)), np.append(np.flatnonzero(windows.joined == 0), windows.ranks.shape[0])
    loading_starts, _direction_starts, beside_starts = windows.starts
    _launch_blas(_chains, chains, windows.edges, windows.ranks, loading_starts, beside_starts, windows.joined, windows.loadings, windows.beside, together / rest * scale, found)
    size = float(np.log(np.abs(own)).sum() + np.log(np.abs(rest)).sum() + found[:, 0].sum())
    share = np.bincount(record, weights=variance, minlength=omega.shape[0]) * omega
    around = np.repeat(np.add.reduceat(share, windows.edges[:-1]), np.diff(windows.edges)) - share
    left = 0.25 * float((share * around / np.repeat(np.maximum(np.diff(windows.edges) - 1, 1), np.diff(windows.edges))) @ windows.crossed)
    return LinkedEffects(left - 0.5 * size, int(np.count_nonzero(own < 0.0) - np.count_nonzero(rest < 0.0) - int(found[:, 1].sum())))
