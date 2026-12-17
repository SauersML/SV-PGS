"""Ways to average a posterior that has many solutions, all under one given prior and noise.

A ``Problem`` is one trait after its fit: P = Xp'Xp / sigma^2 and a = Xp'y / sigma^2 over the records, and each record's prior on a lattice of
variances. Every way starts from the fit's first solution and returns the posterior mean of the effects.

``whole``      mean field from zero in random orders of the records, one weight exp(ELBO) for each solution: what the package does;
``places``     the same solutions, weighed piece by piece with the rest at the first solution;
``mixture``    q = prod_b sum_k w_bk prod_(j in b) q_bkj: each piece solved in many orders with all other pieces at their averages, round after round
               until the averages stand. Its stationary points are those of the bound with the mixtures' entropy at its largest;
``sampler``    Gibbs sampling: some sweeps inside a piece for each time the other pieces' effects are taken anew, swaps between linked records,
               and every record's exact conditional mean averaged;
``matching``   expectation propagation inside each piece, one Gaussian with the piece's full covariance, the other pieces at their means.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np
from numba import njit
from scipy import linalg

DRAWS = 64
SWAP_LINK = 0.3


@dataclass
class Problem:
    precision: np.ndarray  # P, records x records
    score: np.ndarray  # a
    log_density: np.ndarray  # classes x nodes
    class_index: np.ndarray
    log_scale: np.ndarray
    nodes: np.ndarray
    first: np.ndarray  # the fit's first solution
    base: np.ndarray = field(init=False)
    conditional: np.ndarray = field(init=False)
    log_prior: np.ndarray = field(init=False)
    inverse: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.precision = np.ascontiguousarray(self.precision)
        log_variance = self.log_scale[:, None] + self.nodes[None, :]
        own, omega = self.log_density[self.class_index], np.diag(self.precision).astype(np.float64)[:, None]
        with np.errstate(over="ignore"):
            self.inverse = np.exp(-log_variance)
        self.base = np.ascontiguousarray(own - 0.5 * np.logaddexp(0.0, log_variance + np.log(omega)))
        self.conditional = np.ascontiguousarray(1.0 / (self.inverse + omega))
        self.log_prior = np.ascontiguousarray(own - 0.5 * log_variance)
        self.inverse = np.ascontiguousarray(self.inverse)

    @property
    def count(self) -> int:
        return self.score.size


@njit(cache=True, nogil=True, fastmath={"reassoc", "contract"})
def _law(shift, base, conditional, weights):
    """log Z, mean and variance of one record's law at ``shift``; ``weights`` holds the nodes' shares afterwards."""
    half, peak = 0.5 * shift * shift, -np.inf
    for k in range(base.size):
        weights[k] = base[k] + half * conditional[k]
        peak = max(peak, weights[k])
    total = centre = second = 0.0
    for k in range(base.size):
        weights[k] = np.exp(weights[k] - peak)
        total += weights[k]
    for k in range(base.size):
        weights[k] /= total
        centre += weights[k] * conditional[k]
        second += weights[k] * (conditional[k] + (shift * conditional[k]) ** 2)
    mean = shift * centre
    return peak + np.log(total), mean, second - mean * mean


@njit(cache=True, nogil=True, fastmath={"reassoc", "contract"})
def _ascend(precision, score, base, conditional, order, mean, tolerance, limit):
    """Coordinate ascent in place on ``mean``. Returns the variances, the divergences, the ELBO (its constant left out) and the sweeps."""
    count = score.size
    variance, divergence, weights = np.zeros(count), np.zeros(count), np.empty(base.shape[1])
    fields = score.copy()
    for j in range(count):
        if mean[j] != 0.0:
            for i in range(count):
                fields[i] -= precision[j, i] * mean[j]
    elbo, sweep = 0.0, 0
    while sweep < limit:
        sweep += 1
        rise = 0.0
        for j in order:
            square = precision[j, j]
            shift = fields[j] + square * mean[j]
            top, new, spread = _law(shift, base[j], conditional[j], weights)
            step = new - mean[j]
            variance[j], divergence[j] = spread, shift * new - 0.5 * square * (new * new + spread) - top
            mean[j] = new
            if step != 0.0:
                for i in range(count):
                    fields[i] -= precision[j, i] * step
            rise += square * step * step
        if rise < tolerance:
            break
    for j in range(count):
        elbo += 0.5 * mean[j] * (score[j] + fields[j]) - divergence[j] - 0.5 * precision[j, j] * variance[j]
    return variance, divergence, elbo, sweep


def cuts(problem: Problem, width: int) -> np.ndarray:
    """Borders of pieces of ``width`` / 2 to ``width`` records, each where the strongest link across it is weakest."""
    count, reach = problem.count, width
    size = np.sqrt(np.diag(problem.precision).astype(np.float64))
    across = np.zeros(count + 1)
    for right in range(1, count):
        left = max(0, right - reach)
        link = np.abs(problem.precision[right, left:right]) / (size[right] * size[left:right])
        # a link between i and right crosses every border from i + 1 to right
        np.maximum.at(across, np.arange(left + 1, right + 1), np.maximum.accumulate(link))
    borders = [0]
    while count - borders[-1] > width:
        window = np.arange(borders[-1] + width // 2, borders[-1] + width + 1)
        window = window[window <= count - 1]
        borders.append(int(window[np.argmin(np.round(across[window], 3))]))
    return np.array([*borders, count])


def _weights(evidence: np.ndarray) -> np.ndarray:
    weight = np.exp(evidence - evidence.max())
    return weight / weight.sum()


def _distinct(means: np.ndarray, evidence: np.ndarray, precision: np.ndarray) -> np.ndarray:
    """The solutions that differ, best first: of two within the draws' resolution the better one stays."""
    images, kept = means @ precision, []
    for one in np.argsort(-evidence, kind="stable"):
        if all((means[one] - means[other]) @ (images[one] - images[other]) > 4.0 / DRAWS for other in kept):
            kept.append(int(one))
    return np.array(kept)


@dataclass
class State:
    """Where a sampler's chains are, and the classes' summed shares of the nodes over the sweeps it kept last (classes x nodes)."""

    effect: np.ndarray
    node: np.ndarray
    shares: np.ndarray | None = None


@dataclass
class Solutions:
    means: np.ndarray
    variances: np.ndarray
    divergences: np.ndarray
    evidence: np.ndarray
    sweeps: np.ndarray


def solutions(problem: Problem, orders: int, seed: int, blocks: np.ndarray) -> Solutions:
    """The first solution again, one from the ridge means, and one from zero in each of ``orders`` random orders within ``blocks``."""
    rng, count = np.random.default_rng([seed, 1]), problem.count
    spread = np.sum(np.exp(problem.log_density)[problem.class_index] * np.exp(problem.log_scale[:, None] + problem.nodes), axis=1)
    ridge = np.linalg.solve(problem.precision.astype(np.float64) + np.diag(1.0 / spread), problem.score)
    rows = []
    for index in range(orders + 2):
        order = np.arange(count) if index < 2 else np.concatenate([rng.permutation(np.arange(lo, hi)) for lo, hi in zip(blocks[:-1], blocks[1:])])
        mean = (problem.first if index == 0 else ridge if index == 1 else np.zeros(count)).copy()
        rows.append((mean, *_ascend(problem.precision, problem.score, problem.base, problem.conditional, order, mean, 1e-6, 5000)))
    return Solutions(*(np.array([row[part] for row in rows]) for part in range(5)))


def whole(problem: Problem, found: Solutions, orders: int) -> np.ndarray:
    chosen = np.arange(orders + 2)
    kept = _distinct(found.means[chosen], found.evidence[chosen], problem.precision)
    return _weights(found.evidence[kept]) @ found.means[kept]


def places(problem: Problem, found: Solutions, orders: int, borders: np.ndarray) -> np.ndarray:
    chosen, mean = np.arange(orders + 2), found.means[0].copy()
    residual = problem.score - problem.precision @ found.means[0]
    size = np.diag(problem.precision)
    for lo, hi in zip(borders[:-1], borders[1:]):
        part, own = slice(lo, hi), problem.precision[lo:hi, lo:hi]
        moves = found.means[chosen][:, part] - found.means[0, part]
        cost = (0.5 * size[part] * found.variances[chosen][:, part] + found.divergences[chosen][:, part]).sum(axis=1)
        evidence = moves @ residual[part] - 0.5 * np.einsum("ci,ij,cj->c", moves, own, moves, optimize=True) - cost + cost[0]
        kept = _distinct(moves, evidence, own)
        mean[part] += _weights(evidence[kept]) @ moves[kept]
    return mean


def mixture(problem: Problem, borders: np.ndarray, fresh: tuple[int, ...], seed: int, limit: int = 40) -> tuple[np.ndarray, dict]:
    """``fresh``: how many new orders every piece is solved in, round by round; the solutions of earlier rounds go on from where they were."""
    rng, mean = np.random.default_rng([seed, 2]), problem.first.copy()
    fields = problem.score - problem.precision @ mean
    pieces = list(zip(borders[:-1], borders[1:]))
    pools: list[np.ndarray] = [mean[None, lo:hi].copy() for lo, hi in pieces]
    done = {"rounds": 0, "sweeps": 0.0, "solutions": 0.0}
    for turn in range(limit):
        moved = 0.0
        for index, (lo, hi) in enumerate(pieces):
            own = np.ascontiguousarray(problem.precision[lo:hi, lo:hi])
            score = fields[lo:hi] + own @ mean[lo:hi]
            many = fresh[turn] if turn < len(fresh) else 0
            starts = np.concatenate([pools[index], np.zeros((many, hi - lo))])
            evidence = np.empty(len(starts))
            for one, start in enumerate(starts):
                order = np.arange(hi - lo) if one < len(pools[index]) else rng.permutation(hi - lo)
                _v, _d, evidence[one], sweeps = _ascend(own, score, problem.base[lo:hi], problem.conditional[lo:hi], order, start, 1e-5, 5000)
                done["sweeps"] += sweeps * (hi - lo) / problem.count
            kept = _distinct(starts, evidence, own)
            pools[index] = starts[kept].copy()
            step = _weights(evidence[kept]) @ starts[kept] - mean[lo:hi]
            moved += float(step @ own @ step)
            fields -= problem.precision[:, lo:hi] @ step
            mean[lo:hi] += step
        done["rounds"] = turn + 1
        if turn + 1 >= len(fresh) and moved <= 1.0 / DRAWS:
            break
    done["solutions"] = float(np.mean([len(pool) for pool in pools]))
    return mean, done


def _partners(own: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    size = np.sqrt(np.diag(own))
    linked = np.abs(own) > SWAP_LINK * size[:, None] * size[None, :]
    np.fill_diagonal(linked, False)
    return np.flatnonzero(linked) % len(own), np.concatenate([[0], np.cumsum(linked.sum(axis=1))])


@njit(cache=True, nogil=True, fastmath={"reassoc", "contract"})
def _gibbs(precision, fields, base, conditional, log_prior, inverse, partners, bounds, effect, node, sweeps, swaps, seed, totals, shifts, spreads, class_index, shares):
    """``sweeps`` Gibbs sweeps of one piece in place, ``fields`` = score - P effect; adds every record's conditional means to ``totals``, the
    shifts they came from to ``shifts`` its conditional variances to ``spreads`` and its nodes'
    shares to its class's row of ``shares``."""
    np.random.seed(seed)
    count, weights = effect.size, np.empty(base.shape[1])
    for _sweep in range(sweeps):
        for j in range(count):
            shift = fields[j] + precision[j, j] * effect[j]
            _top, mean, spread = _law(shift, base[j], conditional[j], weights)
            totals[j] += mean
            spreads[j] += spread
            shifts[j] += shift
            for k in range(weights.size):
                shares[class_index[j], k] += weights[k]
            target, running, chosen = np.random.random(), weights[0], 0
            while running < target and chosen < weights.size - 1:
                chosen += 1
                running += weights[chosen]
            value = shift * conditional[j, chosen] + np.sqrt(conditional[j, chosen]) * np.random.standard_normal()
            step = value - effect[j]
            effect[j], node[j] = value, chosen
            for i in range(count):
                fields[i] -= precision[j, i] * step
        for _proposal in range(count if swaps else 0):
            j = np.random.randint(count)
            if bounds[j + 1] == bounds[j]:
                continue
            i = partners[bounds[j] + np.random.randint(bounds[j + 1] - bounds[j])]
            sign = 1.0 if precision[i, j] > 0.0 else -1.0
            step_j, step_i = sign * effect[i] - effect[j], sign * effect[j] - effect[i]
            change = step_j * fields[j] + step_i * fields[i] - 0.5 * (step_j**2 * precision[j, j] + step_i**2 * precision[i, i]) - step_i * step_j * precision[i, j]
            a, b = node[j], node[i]
            change += log_prior[j, b] + log_prior[i, a] - log_prior[j, a] - log_prior[i, b]
            change -= 0.5 * (effect[i] ** 2 * (inverse[j, b] - inverse[i, b]) + effect[j] ** 2 * (inverse[i, a] - inverse[j, a]))
            if np.log(np.random.random()) < change:
                effect[j] += step_j
                effect[i] += step_i
                node[j], node[i] = b, a
                for other in range(count):
                    fields[other] -= precision[j, other] * step_j + precision[i, other] * step_i


def _joint(own: np.ndarray, fields: np.ndarray, effect: np.ndarray, spread: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A piece's effects given their nodes (standard deviations ``spread``) and the other pieces: their mean, and one draw of all together."""
    core = own * spread[:, None] * spread[None, :]
    core[np.diag_indices(len(own))] += 1.0
    lower = linalg.cholesky(core, lower=True, overwrite_a=True, check_finite=False)
    half = linalg.solve_triangular(lower, spread * (fields + own @ effect), lower=True, check_finite=False)
    noise = rng.standard_normal(len(own))
    mean, draw = (spread * linalg.solve_triangular(lower, side, lower=True, trans="T", check_finite=False) for side in (half, half + noise))
    return mean, draw


def _corrected(problem: Problem, borders: np.ndarray | None, mean: np.ndarray, shift: np.ndarray, spread: np.ndarray) -> np.ndarray:
    """An average of conditional means with the noise taken out that a normal posterior would have.

    The averages of the sweeps' conditional means m and of the shifts h they came from miss what holds for the posterior's own, h = a - P_off E[effects],
    P_off being P without its diagonal. The gap a - h - P_off m has mean zero, so any fixed matrix times it may be added to m. With (P + T)^-1, T what
    a record's own law adds to its precision, the result is the exact mean where every law is normal: there h = (diag P + T) m, and the sum is
    (P + T)^-1 a whatever was drawn. With ``borders`` the matrix has the pieces' blocks alone."""
    size = np.diag(problem.precision).astype(np.float64)
    gap = problem.score - shift - problem.precision @ mean + size * mean
    own = np.maximum(1.0 / spread - size, problem.inverse.min(axis=1))
    found = mean.copy()
    borders = np.array([0, problem.count]) if borders is None else borders
    for lo, hi in zip(borders[:-1], borders[1:]):
        matrix = problem.precision[lo:hi, lo:hi].astype(np.float64)
        matrix[np.diag_indices(hi - lo)] += own[lo:hi]
        found[lo:hi] += linalg.solve(matrix, gap[lo:hi], assume_a="pos", overwrite_a=True, check_finite=False)
    return found


def sampler(
    problem: Problem, borders: np.ndarray, chains: int, inner: int, burn: int, kept: int, seed: int, swaps: bool = True, joint: bool = False, average: str = "sweeps",
    state: State | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The posterior mean, each chain's own (chains x records), and the chains' last effects. ``joint``: after a piece's sweeps all its effects are drawn
    anew together, given their nodes. ``average``: of the "sweeps"' conditional means, of the "joint" draws' means, or the sweeps' ``_corrected``, by
    "pieces" or as a "whole". A ``state`` is gone on from and moved, and takes the classes' summed shares of the kept sweeps."""
    rng, count = np.random.default_rng([seed, 3]), problem.count
    pieces = list(zip(borders[:-1], borders[1:]))
    owns = [np.ascontiguousarray(problem.precision[lo:hi, lo:hi]) for lo, hi in pieces]
    linked = [_partners(own) for own in owns]
    totals, shifts, spreads, together = (np.zeros((chains, count)) for _sum in range(4))
    state = State(np.tile(problem.first, (chains, 1)), np.zeros((chains, count), dtype=np.int64)) if state is None else state
    effect, node, shares = state.effect, state.node, np.zeros((chains, *problem.log_density.shape))
    fields = problem.score - effect @ problem.precision
    classes = np.ascontiguousarray(problem.class_index, dtype=np.int64)

    def visit(index: int, chain: int, key: int) -> None:
        lo, hi = pieces[index]
        inside = fields[chain, lo:hi].copy()
        _gibbs(
            owns[index], inside, problem.base[lo:hi], problem.conditional[lo:hi], problem.log_prior[lo:hi], problem.inverse[lo:hi], *linked[index],
            effect[chain, lo:hi], node[chain, lo:hi], inner, swaps, key, totals[chain, lo:hi], shifts[chain, lo:hi], spreads[chain, lo:hi], classes[lo:hi], shares[chain],
        )
        if joint:
            deviation = 1.0 / np.sqrt(problem.inverse[np.arange(lo, hi), node[chain, lo:hi]])
            mean, effect[chain, lo:hi] = _joint(owns[index].astype(np.float64), inside, effect[chain, lo:hi], deviation, np.random.default_rng(key))
            together[chain, lo:hi] += mean

    with ThreadPoolExecutor(int(os.environ.get("NUMBA_NUM_THREADS", "1"))) as pool:
        for turn in range(burn + kept):
            if turn == burn:
                for values in (totals, shifts, spreads, together, shares):
                    values[:] = 0.0
            for index, (lo, hi) in enumerate(pieces):
                before = effect[:, lo:hi].copy()
                list(pool.map(visit, [index] * chains, range(chains), rng.integers(2**31, size=chains).tolist()))
                fields -= (effect[:, lo:hi] - before) @ problem.precision[lo:hi]
    state.shares = shares.sum(axis=0)
    means, sweeps = (together / kept if average == "joint" else totals / (kept * inner)), kept * inner
    if average in ("pieces", "whole"):
        found = _corrected(problem, borders if average == "pieces" else None, means.mean(axis=0), shifts.mean(axis=0) / sweeps, spreads.mean(axis=0) / sweeps)
        return found, means, effect
    return means.mean(axis=0), means, effect


def relearned(problem: Problem, borders: np.ndarray, rounds: int, seed: int) -> Problem:
    """The same trait with the classes' densities where the exact evidence is highest near the fit's own: EM, each round's expectation from one read of
    eight chains that go on from round to round. In the second half the steps get smaller, which takes the sampling's noise out. No penalty, and
    each record's scale stays."""
    density, state = np.exp(problem.log_density), State(np.tile(problem.first, (8, 1)), np.zeros((8, problem.count), dtype=np.int64))
    density = 0.99 * density / density.sum(axis=1, keepdims=True) + 0.01 / density.shape[1]  # a node without mass never gets any
    now = problem
    for step in range(rounds):
        now = replace(problem, log_density=np.log(density))
        sampler(now, borders, 8, 10, 0, 1, seed + step, state=state)
        weight = 1.0 if step < rounds // 2 else (step - rounds // 2 + 1.0) ** -0.7
        density += weight * (state.shares / state.shares.sum(axis=1, keepdims=True) - density)
        density = np.maximum(density, 1e-12)
    return replace(problem, log_density=np.log(density / density.sum(axis=1, keepdims=True)))


@njit(cache=True, nogil=True)
def _match(shift, omega, log_density, log_variance, weights):
    """Mean and variance of a record's prior times exp(shift b - omega b^2 / 2)."""
    peak = -np.inf
    for k in range(weights.size):
        ratio = np.exp(log_variance[k])
        within = ratio / (1.0 + ratio * omega)
        weights[k] = log_density[k] - 0.5 * np.log1p(ratio * omega) + 0.5 * shift * shift * within
        peak = max(peak, weights[k])
    total = mean = second = 0.0
    for k in range(weights.size):
        ratio = np.exp(log_variance[k])
        within = ratio / (1.0 + ratio * omega)
        weight = np.exp(weights[k] - peak)
        total += weight
        mean += weight * shift * within
        second += weight * (within + (shift * within) ** 2)
    mean /= total
    return mean, second / total - mean * mean


def matching(problem: Problem, borders: np.ndarray, inner: int, damping: float, limit: int) -> tuple[np.ndarray, dict]:
    """Sites start at the prior's mean variance; a site stays at zero precision or above."""
    log_variance = problem.log_scale[:, None] + problem.nodes[None, :]
    own_density = problem.log_density[problem.class_index]
    site = 1.0 / np.sum(np.exp(own_density + log_variance), axis=1)
    pull, mean, weights = np.zeros(problem.count), np.zeros(problem.count), np.empty(problem.nodes.size)
    fields, done = problem.score.copy(), {"rounds": 0, "moved": np.inf}
    for turn in range(limit):
        moved = 0.0
        for lo, hi in zip(borders[:-1], borders[1:]):
            own = problem.precision[lo:hi, lo:hi].astype(np.float64)
            score, before = fields[lo:hi] + own @ mean[lo:hi], mean[lo:hi].copy()
            for step in range(inner + 1):
                covariance = np.linalg.inv(own + np.diag(site[lo:hi]))
                now, spread = covariance @ (score + pull[lo:hi]), np.diag(covariance)
                if step == inner:
                    break
                omega, shift = 1.0 / spread - site[lo:hi], now / spread - pull[lo:hi]
                for j in range(hi - lo):
                    if omega[j] <= 0.0:
                        continue
                    centre, width = _match(shift[j], omega[j], own_density[lo + j], log_variance[lo + j], weights)
                    fresh = max(1.0 / width - omega[j], 0.0)
                    site[lo + j] += damping * (fresh - site[lo + j])
                    pull[lo + j] += damping * (centre * (fresh + omega[j]) - shift[j] - pull[lo + j])
            mean[lo:hi] = now
            change = now - before
            moved += float(change @ own @ change)
            fields -= problem.precision[:, lo:hi] @ change
        done["rounds"], done["moved"] = turn + 1, moved
        if moved <= 1.0 / DRAWS:
            break
    return mean, done
