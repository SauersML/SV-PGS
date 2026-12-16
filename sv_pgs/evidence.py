"""What the mean-field ELBO misses of log p(y), and its slope in anything the fixed point depends on.

At a fixed point q_j has mean m_j, variance v_j, third central moment mu_3j, shift h_j and precision P_j = ||x_j||^2 / sigma^2.
With O = Xp'Xp / sigma^2 - diag P, whose diagonal is 0, exactly

    log p(y) = ELBO + log E_q exp(-1/2 (beta - m)'O(beta - m)).

**The correction.** Were q Gaussian the last term would be -1/2 log|I + diag(v) O|. But q_j is a mixture over the prior's nodes,
beta_j | k ~ N(h_j c_jk, c_jk), and v_j = w_j + b_j: w_j = E c_jk = m_j / h_j within the nodes, b_j between their means. The first
part answers the other effects as a Gaussian does. The second is a choice among nodes and keeps its variance:

    C = min over l > 0 of 1/2 [sum_j (l_j - 1 - log l_j) - log|I + T O|],    T = diag(w_j + b_j / l_j).

C >= 0 is exact for a Gaussian prior (b = 0) and to second order in O for every prior. It is finite at every state: a node's
c_jk is below 1 / P_j, so w_j is, and I + T O is positive definite for l large enough. With l = 1 it would be infinite where a
solution splits in two. At such a fixed point, where I + diag(v) O is not positive definite, q is a saddle between two solutions:
C may steer a search through it, but ELBO + C is no evidence there. Several solutions c of one model enter its evidence with
ELBO_c + C_c in the ELBO's place (docs/model.md).

**The determinant from the LD blocks.** Let G_b = X_b'X_b / sigma^2 over block b, u = 1 / t - P with t the diagonal of T, and n'
the residual dimension. The sum of the blocks' own log-determinants leaves out the chance LD between blocks: tiny for each pair,
about (sum_j v_j P_j)^2 / 4n' nats over all of them. The matrices X_b diag(u_b)^-1 X_b' of independent blocks are free of each
other, which gives, for n' large,

    log|diag(u) + G| = sum_b F_b - n' log(1 - d / n'),    F_b = log|diag(u_b) + a_b G_b| + n' log(1 - d_b / n'),
    a_b = (1 - d / n') / (1 - d_b / n'),    d_b = sum_{j in b} (1 - u_j rho_j),    d = sum_b d_b,

rho_b the diagonal of (diag(u_b) + a_b G_b)^-1. With one block it is the determinant itself. LD between neighbouring blocks
enters by the chain rule: F and d are summed over the pairs of neighbours, less the blocks that two pairs share, which is exact
where a block says nothing about the block after next that the one between does not.

**Unequal rows** (a binary trait's weights omega_i, with X'WX in the place of X'X / sigma^2). Where a person's weight says nothing
about its genotypes, the same limit holds with the unweighted Grams, each scaled to the diagonal P: only what all blocks share
changes, -n' log(1 - d / n') to sum_i log(1 + omega_i q) and 1 - d / n' in a_b to A = sum_i omega_i / (1 + omega_i q) over
sum_i omega_i, q being where sum_i omega_i q / (1 + omega_i q) = d (``_Rows``).

The value is stationary in l and in every d_b, so its slopes are those at fixed l and a: with e_j = rho_j / t_j - 1, they are
e_j / 2t_j in w_j, e_j / 2t_j l_j in b_j, and -1/2 sum_j e_j in log sigma^2 at fixed w and b.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numba
import numpy as np
from scipy.linalg import solve_triangular
from threadpoolctl import threadpool_limits

from sv_pgs._typing import F64Array, I64Array
from sv_pgs.dual_solve import _host
from sv_pgs.progress import log
from sv_pgs.tie_members import TieGroups

if TYPE_CHECKING:
    from sv_pgs.genotype_statistics import LdGramStore


@dataclass(frozen=True)
class BlockGrams:
    """Consecutive LD blocks: each one's columns, its Gram, and its Gram with the next, None where they share no LD. All are in one
    unit, whatever it is (``_Windows`` scales them to P), and may be views of Stage 0's memory-mapped arrays."""

    blocks: tuple[I64Array, ...]
    within: tuple[np.ndarray, ...]
    next_cross: tuple[np.ndarray | None, ...]

    @classmethod
    def stored(cls, ld: LdGramStore) -> BlockGrams:
        """Stage 0's projected Grams over its own blocks."""
        blocks = [ld.block(index) for index in range(ld.block_count)]
        return cls(
            blocks=tuple(np.asarray(block.reduced_columns, dtype=np.int64) for block in blocks), within=tuple(block.projected_gram for block in blocks),
            next_cross=tuple(ld.adjacent_block(index) for index in range(1, ld.block_count)),
        )

    def cut(self, width: int) -> BlockGrams:
        """The same columns in near-equal consecutive parts of at most ``width``, no array copied."""
        spans = []
        for block, columns in enumerate(self.blocks):
            cuts = np.linspace(0, columns.shape[0], max(1, -(-columns.shape[0] // width)) + 1).round().astype(np.int64)
            spans += [(block, slice(int(start), int(stop))) for start, stop in zip(cuts, cuts[1:])]

        def cross(first: tuple[int, slice], second: tuple[int, slice]) -> np.ndarray | None:
            stored = self.within[first[0]] if first[0] == second[0] else self.next_cross[first[0]]
            return None if stored is None else stored[first[1], second[1]]

        return BlockGrams(
            blocks=tuple(self.blocks[block][span] for block, span in spans), within=tuple(self.within[block][span, span] for block, span in spans),
            next_cross=tuple(map(cross, spans, spans[1:])),
        )


@dataclass(frozen=True)
class EvidenceCorrection:
    """C in nats and its slopes: per effect in w_j, in b_j and in log P_j, and in the rows' weights at fixed P where they were given.
    ``levels`` holds l per window and ``shares`` the windows' d_b, both where C is stationary."""

    value: float
    by_within: F64Array
    by_between: F64Array
    by_log_precision: F64Array
    by_weight: F64Array | None
    levels: tuple[F64Array, ...]
    shares: F64Array

    @property
    def by_log_noise(self) -> float:
        """C's slope in log sigma^2 at fixed w and b."""
        return -float(np.sum(self.by_log_precision))


@dataclass(frozen=True)
class _Rows:
    """The rows' part of the determinant at a given d: n' residual dimensions of equal weight, or of ``weights``, whose mean is 1."""

    dimension: float
    weights: F64Array | None

    def reach(self, taken: float) -> float:
        """q at d = ``taken``."""
        reach = taken / (self.dimension - taken)
        if self.weights is None or not taken > 0.0:
            return reach
        if not taken < np.count_nonzero(self.weights) * self.dimension / self.weights.shape[0]:
            raise FloatingPointError("the effects take more dimensions than the rows with weight have: C has no value here")
        # d(q) is concave and at most its value for equal weights, so Newton from their q rises to the root.
        step, each = math.inf, self.dimension / self.weights.shape[0]
        while step > np.finfo(np.float64).eps * reach * self.weights.shape[0]:
            open_ = 1.0 / (1.0 + self.weights * reach)
            slope = each * float(np.sum(self.weights * open_ * open_))
            step = (taken - each * reach * float(self.weights @ open_)) / slope
            reach += step
        return reach

    def at(self, taken: float) -> tuple[float, float, float]:
        """(log of A = the weight left over all of it, -dlog A / dd, sum_i log(1 + omega_i q)) at d = ``taken``."""
        left = self.dimension - taken
        if self.weights is None or not taken > 0.0:
            return math.log(left / self.dimension), 1.0 / left, -self.dimension * math.log(left / self.dimension)
        reach, each = self.reach(taken), self.dimension / self.weights.shape[0]
        open_ = 1.0 / (1.0 + self.weights * reach)
        free = each * float(self.weights @ open_)
        falls = each * float(np.sum(np.square(self.weights * open_)))
        rises = each * float(np.sum(self.weights * open_ * open_))
        return math.log(free / self.dimension), falls / (free * rises), each * float(np.sum(np.log1p(self.weights * reach)))

    def slope(self, taken: float) -> F64Array | None:
        """C's slope in each weight at fixed P: -1/2 q / (1 + omega_i q), less what the weights' mean, which P holds, takes back."""
        if self.weights is None:
            return None
        reach = self.reach(taken)
        open_ = reach / (1.0 + self.weights * reach)
        return -0.5 * self.dimension / self.weights.shape[0] * (open_ - float(np.mean(self.weights * open_)))


def _variance_parts(mean: F64Array, variance: F64Array, shift: F64Array) -> tuple[F64Array, F64Array]:
    """(w, b), the variance within q_j's nodes and between their means. At h_j = 0 every node's mean is 0."""
    moved = shift != 0.0
    within = np.where(moved, mean / np.where(moved, shift, 1.0), variance)
    return within, np.maximum(variance - within, 0.0)


class _Windows:
    """The pairs of neighbouring blocks, counted once, and the blocks alone, counted once less than the pairs they are in: each
    window's effects, in ``order``, and their Gram over sigma^2. Neighbours whose cross Gram is absent or zero make no pair.

    A Gram is scaled to the diagonal ``precision``, the P of q's own update: stored Grams are in single precision, and under a wide
    prior 1 - t_j P_j is below their rounding; under unequal rows P is not the stored diagonal at all. Between distinct columns that
    rounding stays: with more effects than people a Gram stored so is indefinite, and C is refused where t P / (1 - t P) times the
    rounding passes 1."""

    def __init__(self, grams: BlockGrams, ties: TieGroups, precision: F64Array, array_module: Any) -> None:
        self.grams, self.ties, self.precision, self.array_module = grams, ties, precision, array_module
        self.order = np.argsort(ties.group, kind="stable")
        count = len(grams.blocks)
        self._starts = np.searchsorted(ties.group[self.order], [block[0] for block in grams.blocks] + [ties.group_count])
        pairs = [(block, block + 1) for block, cross in enumerate(grams.next_cross) if cross is not None and np.any(cross)]
        linked = np.bincount(np.array(pairs, dtype=np.int64).ravel(), minlength=count)
        self.windows = pairs + [(block,) for block in range(count) if linked[block] != 1]
        self.counted = np.array([1.0] * len(pairs) + [1.0 - linked[block] for block in range(count) if linked[block] != 1])

    def rows(self, position: int) -> slice:
        window = self.windows[position]
        return slice(int(self._starts[window[0]]), int(self._starts[window[-1] + 1]))

    def gram(self, position: int) -> Any:
        window, xp = self.windows[position], self.array_module
        gram = self.grams.within[window[0]]
        if len(window) > 1:
            cross = self.grams.next_cross[window[0]]
            gram = np.block([[gram, cross], [cross.T, self.grams.within[window[1]]]])
        members = self.order[self.rows(position)]
        column = xp.asarray(self.ties.group[members] - self.grams.blocks[window[0]][0])
        square = xp.asarray(gram, dtype=xp.float64)
        stored = square[column, column]
        scale = xp.asarray(self.ties.sign[members]) * xp.sqrt(xp.asarray(self.precision[members]) / xp.where(stored > 0.0, stored, 1.0))
        return square[column[:, None], column] * scale * scale[:, None]


def _factored(gram: Any, prior: Any, scale: float, array_module: Any) -> tuple[Any, Any, Any]:
    """(t P, E, L) of a window with T = diag ``prior``: E_jj = -(1 - a) t_j P_j, E_ij = a sqrt(t_i t_j) x_i'x_j / sigma^2 and
    I + E = L L', L None where that is not positive definite."""
    on, root = array_module.arange(gram.shape[0]), array_module.sqrt(prior)
    share = prior * gram[on, on]
    coupled = scale * gram * root * root[:, None]
    coupled[on, on] -= share
    correlation = coupled.copy()
    correlation[on, on] += 1.0
    try:
        lower = array_module.linalg.cholesky(correlation)
    except np.linalg.LinAlgError:
        return share, coupled, None
    # A device factorization leaves a pivot that is not positive on the diagonal instead.
    return share, coupled, lower if bool(array_module.all(array_module.diagonal(lower) > 0.0)) else None


def _solve_lower(lower: Any, right: Any, array_module: Any) -> Any:
    """L^-1 ``right``. On the host in about sqrt(n) pieces of sqrt(n) rows: the work is then in matrix products, which run beside
    other windows', where scipy's triangular solve holds the interpreter."""
    if array_module is not np:
        from cupyx.scipy.linalg import solve_triangular as triangular

        return triangular(lower, right, lower=True)
    solved, step = np.empty_like(right), math.isqrt(right.shape[0])
    for start in range(0, right.shape[0], step):
        rows = slice(start, start + step)
        solved[rows] = solve_triangular(lower[rows, rows], right[rows] - lower[rows, :start] @ solved[:start], lower=True)
    return solved


_HALF_PRECISION = math.sqrt(np.finfo(np.float64).eps)

# What one window holds at a time, each its Gram's size.
_WINDOW_ARRAYS = ("gram", "signed gram", "coupled", "correlation", "factor", "solved")


def _side_by_side(held: _Windows, working_bytes: int, function: Callable[..., Any], *arguments: Any) -> list[Any]:
    """``function`` over the windows' positions and ``arguments``: on the host as many at once as ``working_bytes`` holds, up to the
    sweeps' threads, which BLAS shares among them. Many narrow windows so have one BLAS thread each, a single wide one all."""
    count = len(held.windows)
    widest = max(rows.stop - rows.start for rows in map(held.rows, range(count)))
    fitting = working_bytes // (len(_WINDOW_ARRAYS) * np.dtype(np.float64).itemsize * widest**2)
    threads = max(1, min(count, numba.get_num_threads(), fitting)) if held.array_module is np else 1
    with threadpool_limits(limits=max(1, numba.get_num_threads() // threads), user_api="blas"):
        if threads == 1:
            # A device's current card and its allocator belong to the calling thread.
            return list(map(function, range(count), *arguments))
        with ThreadPoolExecutor(max_workers=threads) as pool:
            return list(pool.map(function, range(count), *arguments))


def narrowed(grams: BlockGrams, excess: F64Array, sample_count: int, draw_count: int, working_bytes: int) -> BlockGrams:
    """``grams`` cut into parts as narrow as leaves at most 1/2K of the blocks' LD between effects more than a part apart, K =
    ``draw_count``, and no wider than C may cost. ``excess`` [blocks, lags] is the sum of the pairs' r^2 less 1/n at each lag
    (``LdGramStore.lag_profiles``).

    To second order C = 1/4 sum_(i != j) v_i P_i v_j P_j r_ij^2, so leaving out a share s of the r^2 leaves out s C. The evidence's
    curvature in the log prior variance is at least 2 C (1 - vP)^2 and C's slope 2 C (1 - vP): the learned prior then loses at most
    s^2 C nats. Real LD loses less: with .29 of it left out, 5,000 people's C of 18.7 nats lost .024 of itself.

    One factorization of all windows of 2 w effects takes 4/3 (2 w)^3 p / w operations, one product of the n p genotypes with r
    columns and back 4 n p r: the same at w = sqrt(3 n r / 8). Parts narrower than that at r = 1 save nothing. None is wider than it
    at r = K, a round of the solve for the fit's draws: where people of several ancestries share a cohort every pair has some LD,
    and no width would leave out little enough."""
    linked = np.maximum(np.append(np.cumsum(excess.sum(axis=0)[::-1])[::-1], 0.0), 0.0)
    share = linked[1:] / linked[0] if linked[0] > 0.0 else np.zeros(linked.shape[0] - 1)
    least, most = (math.isqrt(3 * sample_count * columns // 8) for columns in (1, draw_count))
    most = min(most, math.isqrt(working_bytes // (len(_WINDOW_ARRAYS) * np.dtype(np.float64).itemsize)) // 2)
    width = max(1, min(max(int(np.argmax(share <= 0.5 / draw_count)), least), most))
    log(
        f"evidence correction: LD blocks of up to {max(block.shape[0] for block in grams.blocks)} columns in parts of at most {width}, "
        f"which leaves out {share[min(width, share.shape[0] - 1)]:.2g} of their LD"
    )
    return grams.cut(width)


def evidence_correction(
    grams: BlockGrams, ties: TieGroups, precision: F64Array, mean: F64Array, variance: F64Array, shift: F64Array, residual_dimension: float, tolerance: float,
    working_bytes: int, array_module: Any = np, start: EvidenceCorrection | None = None, weights: F64Array | None = None,
) -> EvidenceCorrection:
    """C to ``tolerance`` nats at q's moments and the ``precision`` P they were formed with, one of each per effect; tied effects
    share a column of ``grams``, whose scale is P's. ``weights`` are the rows' where they differ, over their mean, which P holds.

    A window finds its own l at a given a_b: l_j -> 1 + b_j e_j / (l_j t_j) is a descent direction, halved until the value
    falls. The d_b are found by substitution, all scaled to a secant step in their sum d. Each stops where its second-order
    distance from the stationary value is within the tolerance; until then the windows are solved no closer than d is known, and at
    least twice closer in each round. All is taken in correlation form (``_factored``): e_j = -E_jj + |L^-1 E_j|^2.

    ``start``, the correction at an earlier point, saves rounds and does not change the answer: a window has one stationary l. With
    r = b / (l t) < 1 the second derivative in log l is at least (1 - r) [(1 + r) / 2 + e r] on the diagonal plus a positive
    semidefinite matrix, so every stationary point is a strict minimum, and where l is allowed every larger l is."""
    held = _Windows(grams, ties, precision, array_module)
    order, counted, count = held.order, held.counted, len(held.windows)
    within, between = (array_module.asarray(part[order]) for part in _variance_parts(mean, variance, shift))
    if start is None:
        levels, effective = [array_module.ones(rows.stop - rows.start) for rows in map(held.rows, range(count))], np.zeros(count)
    else:
        levels, effective = [array_module.asarray(level) for level in start.levels], start.shares.copy()

    def solved(position: int, scale: float, allowed: float) -> tuple[float, float, F64Array, F64Array]:
        """(1/2 [sum_j (l_j - 1 - log l_j) - log|I + E|], d_b, e, e / t) of one window at a_b = ``scale``, its l, which ``levels``
        then holds, within ``allowed`` / count nats of the least."""
        rows, gram = held.rows(position), held.gram(position)
        on = array_module.arange(gram.shape[0])
        # To half precision: 1 / P itself is the limit of a flat prior.
        if not bool(array_module.all((within[rows] >= 0.0) & (within[rows] * gram[on, on] <= 1.0 + _HALF_PRECISION))):
            raise ValueError("the means, variances and shifts are not one fixed point's at this sigma^2: m_j / h_j is not in [0, 1 / P_j]")
        level = at = levels[position]
        best = np.inf
        while True:
            prior = within[rows] + between[rows] / level
            share, coupled, lower = _factored(gram, prior, scale, array_module)
            if lower is None and best == np.inf:
                if bool(array_module.all(prior == within[rows])):
                    raise FloatingPointError("a window's Gram is not positive semidefinite to its rounding: C has no value here")
                level = 2.0 * level
                continue
            value = np.inf
            if lower is not None:
                value = float(array_module.sum(0.5 * (level - 1.0 - array_module.log(level)) - array_module.log(lower[on, on])))
            if value <= best:
                excess = array_module.sum(_solve_lower(lower, coupled, array_module) ** 2, axis=0) - coupled[on, on]
                relative = excess / array_module.where(prior > 0.0, prior, 1.0)
                own = float(array_module.sum(share * (1.0 + excess) - excess))
                best, at = value, level
                level = 1.0 + between[rows] * relative / level
            else:
                level = 0.5 * (level + at)
            if float(array_module.sum((0.5 * (level - at)) ** 2 / at)) <= allowed / count:
                levels[position] = at if allowed <= tolerance else level
                return best, own, _host(excess), _host(relative)

    rows_left = _Rows(residual_dimension, weights)
    before: tuple[float, float] | None = None
    allowed = np.inf
    while True:
        total = float(counted @ effective)
        open_share, fall, shared = rows_left.at(total)
        scales = math.exp(open_share) / (1.0 - effective / residual_dimension)
        values, shares, excesses, relatives = zip(*_side_by_side(held, working_bytes, solved, scales, np.full(count, allowed)))
        updated = np.array(shares)
        # At the d_b it was formed with, the value is off by n' (da / 2a)^2 or less.
        moved = float(counted @ (updated - effective))
        left = residual_dimension * (0.5 * float(np.sum(np.abs(updated - effective))) * fall) ** 2
        if max(left, allowed) <= tolerance:
            break
        allowed = max(tolerance, min(left, 0.5 * allowed))
        # As a function of d the sum of the new d_b falls, by at most -d dlog A / dd: what is left of d - sum has a slope between 1
        # and 1 more than that, the secant's within it. Never more than half the way to n', which d stays below.
        slope = 1.0 if before is None or total == before[0] else (before[1] - moved) / (total - before[0])
        before = total, moved
        aim = total + min(moved / min(max(slope, 1.0), 1.0 + total * fall), 0.5 * (residual_dimension - total))
        effective = updated * (aim / (total + moved)) if total + moved > 0.0 else updated
    remaining = -shared - residual_dimension * float(counted @ np.log1p(-effective / residual_dimension))
    by_within, by_between, by_log_precision = (np.zeros(order.shape[0]) for _slope in ("w", "b", "log P"))
    kept = tuple(_host(level) for level in levels)
    for position, (times, relative, level, excess) in enumerate(zip(counted, relatives, kept, excesses)):
        rows = order[held.rows(position)]
        by_within[rows] += 0.5 * times * relative
        by_between[rows] += 0.5 * times * relative / level
        by_log_precision[rows] += 0.5 * times * excess
    return EvidenceCorrection(
        value=float(counted @ np.array(values)) + 0.5 * remaining, by_within=by_within, by_between=by_between,
        by_log_precision=by_log_precision, by_weight=rows_left.slope(total),
        levels=kept, shares=effective,
    )


def correction_curvature(
    correction: EvidenceCorrection, grams: BlockGrams, ties: TieGroups, precision: F64Array, mean: F64Array, variance: F64Array, shift: F64Array, residual_dimension: float,
    within_moves: F64Array, between_moves: F64Array, noise_moves: F64Array, working_bytes: int, array_module: Any = np, weights: F64Array | None = None,
) -> F64Array:
    """C's second derivative in (w, b, log sigma^2) between any directions, the columns of (dw, db, dlog sigma^2), l and d_b
    following.

    In a window let k = -e, H the elementwise square of E (I + E)^-1, pi_j = t_j P_j and tau = dt / t, and let O move by
    alpha O + beta diag P: alpha = -1, beta = 0 for log sigma^2, both 1 for log a_b. The first derivative of -1/2 log|I + T O| is
    -1/2 [k'tau + alpha sum k + beta sum pi (1 - k)], and twice its second is

        tau'H tau' - (tau'(k - H 1) alpha' + tau'(pi - 2 k pi + H pi) beta' + transposed) + alpha alpha' (1'H 1 - 1'k)
            + (alpha beta' + beta alpha') (pi'k - pi'H 1 - pi'(1 - k)) + beta beta' (pi'pi - 2 (pi^2)'k + pi'H pi + pi'(1 - k)).

    By elimination l takes F'J^-1 F from it: with rho = b / (l t), F is the slope of (1/2 [(l - 1) + k rho]) in the directions
    at fixed l and J = diag(l - 1/2) + 1/2 rho rho' o H that in log l. The shares d_b then move with log a_b."""
    held = _Windows(grams, ties, precision, array_module)
    xp, order, counted = array_module, held.order, held.counted
    open_share, fall, _shared = _Rows(residual_dimension, weights).at(float(counted @ correction.shares))
    parts = [xp.asarray(part[order]) for part in (*_variance_parts(mean, variance, shift), within_moves, between_moves)]
    # The directions, and last the window's own log a_b.
    alpha, beta = xp.asarray(np.append(-noise_moves, 1.0)), xp.asarray(np.append(np.zeros_like(noise_moves), 1.0))

    def second(position: int, level: Any, scale: float) -> F64Array:
        rows, gram, level = held.rows(position), held.gram(position), xp.asarray(level)
        within, between, within_move, between_move = (part[rows] for part in parts)
        prior = within + between / level
        share, coupled, lower = _factored(gram, prior, scale, xp)
        if lower is None:
            raise np.linalg.LinAlgError("the correction is not at its stationary l")
        half = _solve_lower(lower, coupled, xp)
        kernel = coupled - half.T @ half
        k, square = xp.diagonal(kernel).copy(), kernel * kernel
        inverse = 1.0 / xp.where(prior > 0.0, prior, 1.0)
        zero = xp.zeros((k.shape[0], 1))
        relative = xp.concatenate([(within_move + between_move / level[:, None]) * inverse[:, None], zero], axis=1)
        by_scale, by_precision = k - xp.sum(square, axis=1), share - 2.0 * k * share + square @ share
        image = square @ relative - by_scale[:, None] * alpha - by_precision[:, None] * beta
        crossed = relative.T @ (by_scale[:, None] * alpha + by_precision[:, None] * beta)
        rest = float(share @ (1.0 - k))
        both = float(share @ by_scale) - rest
        result = relative.T @ square @ relative - crossed - crossed.T + xp.outer(alpha, alpha) * float(-xp.sum(by_scale))
        result += (xp.outer(alpha, beta) + xp.outer(beta, alpha)) * both + xp.outer(beta, beta) * (float(share @ by_precision) + rest)
        rho = between * inverse / level
        if bool(xp.any(rho > 0.0)):
            slope = xp.concatenate([between_move * (k * inverse / level)[:, None], zero], axis=1) - rho[:, None] * image
            own = rho * rho[:, None] * square
            on = xp.arange(k.shape[0])
            own[on, on] += 2.0 * level - 1.0
            result = result - slope.T @ xp.linalg.solve(own, slope)
        return 0.5 * _host(result)

    found = np.array(_side_by_side(held, working_bytes, second, correction.levels, math.exp(open_share) / (1.0 - correction.shares / residual_dimension)))
    # d_b = -2 dC_b / dlog a_b moves by A_b at a fixed a_b and by kappa_b dlog a_b, dlog a_b = dd_b / (n' - d_b) + (dlog A / dd) dd.
    moves, own = -(2.0 * found[:, :-1, -1]), -(2.0 * found[:, -1, -1])
    room = residual_dimension - correction.shares
    gain = 1.0 / (1.0 - own / room)
    total = (counted * gain) @ moves
    result = np.einsum("b,bij->ij", counted, found[:, :-1, :-1]) - 0.5 * (moves.T * (counted * gain / room)) @ moves
    return result + 0.5 * np.outer(total, total) / (1.0 / fall + float(np.sum(counted * own * gain)))


@dataclass(frozen=True)
class CorrectionSlope:
    """dC = by_variance'dv + by_mean'dm + by_log_noise dlog sigma^2 along any path of fixed points, dv and dm the changes of q_j's
    variance and mean at a fixed residual, where P_j and h_j move by -P_j and -h_j along log sigma^2 and not at all along the prior.
    ``by_ratio`` is C's slope in the mean at fixed v and h, ``adjoint`` the multiplier of the shifts' own equation."""

    by_variance: F64Array
    by_mean: F64Array
    by_log_noise: float
    by_ratio: F64Array
    adjoint: F64Array


def correction_slope(
    correction: EvidenceCorrection, mean: F64Array, variance: F64Array, shift: F64Array, third: F64Array, solve: Callable[[F64Array], F64Array],
) -> CorrectionSlope:
    """C's slope at a fixed point; ``solve`` is R^-1 on one vector, R = diag(1 / v - P) + Xp'Xp / sigma^2.

    The means move by R dm^total = dm / v, the shifts by dh = (dm^total - dm) / v besides, the variances by dv + mu_3 dh,
    and w = m / h with both."""
    live, moved = variance > 0.0, shift != 0.0
    held = np.where(live, variance, 1.0)
    within, _between = _variance_parts(mean, variance, shift)
    by_ratio = np.where(moved, (correction.by_within - correction.by_between) / np.where(moved, shift, 1.0), 0.0)
    by_shift = np.where(live, (correction.by_between * third - by_ratio * within) / held, 0.0)
    adjoint = np.where(live, solve(by_ratio + by_shift), 0.0)
    return CorrectionSlope(
        by_variance=correction.by_between, by_mean=adjoint / held - by_shift, by_log_noise=correction.by_log_noise + float(by_ratio @ mean),
        by_ratio=by_ratio, adjoint=adjoint,
    )
