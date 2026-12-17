"""What a mean-field solution's bound leaves out because it takes linked records as independent.

A solution q = prod_j q_j with variances V has the bound ELBO(q). Let C be the records' products X'WX / noise without its diagonal and J = I + V^1/2 C V^1/2.
Moving every mean m_j by u_j v_j^1/2 at the same prior changes the bound by -u'J u / 2 to second order: that is the solution's surroundings, and

    T = -1/2 log|J|

is what they hold beyond the solution itself. For normal effects ELBO + T is the evidence. Where J has a negative direction the bound rises along it: such a
solution is a saddle and not a maximum, however little the last sweeps gained, and ``negative`` counts these directions. There T is no evidence.

J is taken window by window (``window_rounds.CohortWindows``), from each one's own directions: LD between windows and what the directions leave between
two records are not in it. With a window's x_j'W x_k / noise = l_j'l_k for j != k, J = D + A A' with A = V^1/2 L and D what is left of the diagonal, which is negative where
a record's variance is above what the data alone would give it. Then

    log|J| = log|D| + log|I + A'D^-1 A|,    and J has as many negative directions as D, less those of I + A'D^-1 A (Sylvester).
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
def _inner(edges, ranks, starts, loadings, weight, found):
    """For each window log|I + L'diag(weight) L| and how many of its eigenvalues are negative."""
    for task in numba.prange(ranks.shape[0]):
        window = np.int64(task)
        first, count, rank = edges[window], edges[window + 1] - edges[window], ranks[window]
        part = loadings[starts[window] : starts[window + 1]].reshape((count, rank))
        scaled, turned, positive = np.empty((count, rank)), np.empty((count, rank)), True
        for local in range(count):
            size = np.sqrt(abs(weight[first + local]))
            side = 1.0 if weight[first + local] >= 0.0 else -1.0
            positive = positive and side > 0.0
            for index in range(rank):
                scaled[local, index] = size * part[local, index]
                turned[local, index] = side * scaled[local, index]
        inner = np.dot(scaled.T, turned)
        for index in range(rank):
            inner[index, index] += 1.0
        total = 0.0
        if positive:
            factor = np.linalg.cholesky(inner)
            for index in range(rank):
                total += 2.0 * np.log(factor[index, index])
            found[window, 0], found[window, 1] = total, 0.0
        else:
            values, below = np.linalg.eigvalsh(inner), 0.0
            for index in range(rank):
                total += np.log(abs(values[index]))
                below += values[index] < 0.0
            found[window, 0], found[window, 1] = total, below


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
    found = np.empty((windows.ranks.shape[0], 2))
    _launch_blas(_inner, windows.edges, windows.ranks, windows.starts[0], windows.loadings, together / rest * scale, found)
    size = float(np.log(np.abs(own)).sum() + np.log(np.abs(rest)).sum() + found[:, 0].sum())
    return LinkedEffects(-0.5 * size, int(np.count_nonzero(own < 0.0) - np.count_nonzero(rest < 0.0) - int(found[:, 1].sum())))
