"""The exact posterior of one LD block under the engine's lattice prior, by Gibbs sampling in Gram space.

beta_j | node k ~ N(0, v_jk), node k with probability pi_c(j)k, and the likelihood is exp(s'beta / noise - beta'G beta /
(2 noise)). One sweep draws each (node, effect) pair given the other effects, then proposes to swap the pairs of
correlated records: between near-copies one effect otherwise stays where it started for a very long time. Every few
sweeps all effects the data speak of are drawn together given the nodes. Every reported expectation is a mean of each
record's exact conditional expectation, whose Monte Carlo error is the spread of the independent chains' means.
"""
from __future__ import annotations

from dataclasses import dataclass

import numba
import numpy as np
from scipy import linalg
from scipy.special import logsumexp

SWEEPS_PER_JOINT_DRAW = 10  # and a thirtieth of the records where that is more: a joint draw costs about as much as so many sweeps
SWAP_CORRELATION = 0.3
UNSEEN = 1e-3
"""A record's effect is taken out of the others' scores anew once its change since the last time could move one of them by this
much of its standard error. Until then the change waits. Most effects under a sparse prior never get there."""


@numba.njit(cache=True, nogil=True, fastmath={"reassoc", "contract"})
def _take(gram, field, seen, j, value):
    """The field with record j's effect at ``value``."""
    step = value - seen[j]
    for other in range(field.size):
        field[other] -= gram[j, other] * step
    seen[j] = value


@numba.njit(cache=True, nogil=True, fastmath={"reassoc", "contract"})
def _sweeps(gram, field, noise, log_weight, conditional, log_prior, inverse_variance, class_index, partners, bounds, beta, seen, node, count, seed, totals, by_class):
    """``count`` sweeps in place. ``field`` is the score less what the effects ``seen`` explain; ``beta`` are the effects now
    (``UNSEEN``). ``log_weight`` = log pi - log(1 + v P) / 2 and ``conditional`` = v / (1 + v P) at
    P = G_jj / noise; ``log_prior`` = log pi - log(v) / 2. Adds to ``totals`` (records x 3) each record's conditional
    mean, second moment and d log Z / d log v, and to ``by_class`` the classes' node responsibilities."""
    np.random.seed(seed)
    records, nodes = log_weight.shape
    weights, reach = np.empty(nodes), UNSEEN * np.sqrt(noise / np.maximum(np.diag(gram), 1e-300))
    for _sweep in range(count):
        for j in range(records):
            square = gram[j, j]
            shift = (field[j] + square * seen[j]) / noise
            half = 0.5 * shift * shift
            peak = -np.inf
            for k in range(nodes):
                weights[k] = log_weight[j, k] + half * conditional[j, k]
                peak = max(peak, weights[k])
            total = 0.0
            for k in range(nodes):
                weights[k] = np.exp(weights[k] - peak)
                total += weights[k]
            mean = second = slope = 0.0
            for k in range(nodes):
                weight = weights[k] / total
                c = conditional[j, k]
                moment = c + shift * shift * c * c
                mean += weight * c
                second += weight * moment
                slope += weight * (moment * inverse_variance[j, k] - 1.0)
                by_class[class_index[j], k] += weight
            totals[j, 0] += shift * mean
            totals[j, 1] += second
            totals[j, 2] += 0.5 * slope
            target = np.random.random() * total
            chosen = 0
            running = weights[0]
            while running < target and chosen < nodes - 1:
                chosen += 1
                running += weights[chosen]
            value = shift * conditional[j, chosen] + np.sqrt(conditional[j, chosen]) * np.random.standard_normal()
            beta[j] = value
            if abs(value - seen[j]) > reach[j]:
                _take(gram, field, seen, j, value)
            node[j] = chosen
        for _proposal in range(records):
            j = np.random.randint(records)
            if bounds[j + 1] == bounds[j]:
                continue
            i = partners[bounds[j] + np.random.randint(bounds[j + 1] - bounds[j])]
            sign = 1.0 if gram[i, j] > 0.0 else -1.0
            step_j, step_i = sign * beta[i] - beta[j], sign * beta[j] - beta[i]
            waits_j, waits_i = beta[j] - seen[j], beta[i] - seen[i]
            field_j, field_i = field[j] - gram[j, j] * waits_j - gram[i, j] * waits_i, field[i] - gram[i, i] * waits_i - gram[i, j] * waits_j
            change = (step_j * field_j + step_i * field_i - 0.5 * (step_j**2 * gram[j, j] + step_i**2 * gram[i, i]) - step_i * step_j * gram[i, j]) / noise
            a, b = node[j], node[i]
            change += log_prior[j, b] + log_prior[i, a] - log_prior[j, a] - log_prior[i, b]
            change -= 0.5 * (beta[i]**2 * (inverse_variance[j, b] - inverse_variance[i, b]) + beta[j]**2 * (inverse_variance[i, a] - inverse_variance[j, a]))
            if np.log(np.random.random()) < change:
                beta[j] += step_j
                beta[i] += step_i
                node[j], node[i] = b, a
                for record in (j, i):
                    if abs(beta[record] - seen[record]) > reach[record]:
                        _take(gram, field, seen, record, beta[record])


@dataclass(frozen=True)
class Posterior:
    """Per chain (first axis): the records' means and second moments, their d log Z / d log v, and the classes' summed node
    responsibilities; ``draws`` holds thinned draws of all effects (chains x draws x records)."""

    mean: np.ndarray
    second: np.ndarray
    slope: np.ndarray
    responsibility: np.ndarray
    draws: np.ndarray

    @property
    def variance(self) -> np.ndarray:
        return self.second.mean(axis=0) - self.mean.mean(axis=0) ** 2


def _tables(gram, noise, log_density, class_index, node_variance) -> tuple[np.ndarray, ...]:
    """``_sweeps``' ``log_weight``, ``conditional``, ``log_prior`` and ``inverse_variance``."""
    ratio, prior = node_variance * (np.diag(gram) / noise)[:, None], log_density[class_index]
    return (np.ascontiguousarray(prior - 0.5 * np.log1p(ratio)), np.ascontiguousarray(node_variance / (1.0 + ratio)),
            np.ascontiguousarray(prior - 0.5 * np.log(node_variance)), np.ascontiguousarray(1.0 / node_variance))


def _swaps(gram) -> tuple[np.ndarray, np.ndarray]:
    """The records each one may swap its effect with, one list after the other, and where each list begins."""
    root = np.sqrt(np.diag(gram))
    linked = np.abs(gram) > SWAP_CORRELATION * root[:, None] * root[None, :]
    np.fill_diagonal(linked, False)
    return np.flatnonzero(linked) % len(gram), np.concatenate([[0], np.cumsum(linked.sum(axis=1))])


def highest_evidence(gram, score, noise, log_density, class_index, node_variance, rounds: int, sweeps: int, seed: int) -> np.ndarray:
    """The classes' log densities where the exact evidence is highest near ``log_density``, no penalty on them: EM, each round's
    expectation from ``sweeps`` sweeps of one long chain. In the first half of the rounds the density is the last round's node
    responsibilities, then their average with falling weights, which takes the sampling's noise out. A node without mass
    never gets any, so the start needs some on every node."""
    gram, score = np.ascontiguousarray(gram, dtype=np.float64), np.asarray(score, dtype=np.float64)
    class_index, swaps, rng = np.asarray(class_index, dtype=np.int64), _swaps(gram), np.random.default_rng(seed)
    beta, seen, field, node = np.zeros(len(gram)), np.zeros(len(gram)), score.copy(), np.argmax(log_density, axis=1)[class_index].astype(np.int64)
    density = np.exp(log_density)
    for step in range(rounds):
        totals, by_class = np.zeros((len(gram), 3)), np.zeros(density.shape)
        tables = _tables(gram, noise, np.log(np.maximum(density, 1e-300)), class_index, node_variance)
        _sweeps(gram, field, noise, *tables, class_index, *swaps, beta, seen, node, sweeps, int(rng.integers(2**31)), totals, by_class)
        weight = 1.0 if step < rounds // 2 else (step - rounds // 2 + 1.0) ** -0.7
        density += weight * (by_class / by_class.sum(axis=1, keepdims=True) - density)
    return np.log(np.maximum(density, 1e-300))


def sample(gram, score, noise, log_density, class_index, node_variance, sweeps: int, seed: int, chains: int = 4, starts: np.ndarray | None = None, draws: int = 200) -> Posterior:
    """``chains`` chains of ``sweeps`` sweeps after a fifth as many of burn-in, from zero or from ``starts`` (chains x records)."""
    gram, score = np.ascontiguousarray(gram, dtype=np.float64), np.asarray(score, dtype=np.float64)
    records, nodes = node_variance.shape
    class_index = np.asarray(class_index, dtype=np.int64)
    tables, (partners, bounds) = _tables(gram, noise, log_density, class_index, node_variance), _swaps(gram)
    rng = np.random.default_rng(seed)
    between = min(max(SWEEPS_PER_JOINT_DRAW, records // 30), max(1, sweeps // 2))
    rounds, burn = max(1, sweeps // between), max(1, sweeps // (5 * between))
    out = {name: [] for name in ("mean", "second", "slope", "responsibility", "draws")}
    for chain in range(chains):
        beta = np.zeros(records) if starts is None else np.array(starts[chain], dtype=np.float64)
        node = np.argmax(log_density, axis=1)[class_index].astype(np.int64)
        totals, by_class, kept = np.zeros((records, 3)), np.zeros(log_density.shape), []
        for step in range(burn + rounds):
            if step == burn:
                totals[:], by_class[:] = 0.0, 0.0
            field = score - gram @ beta
            _sweeps(gram, field, noise, *tables, class_index, partners, bounds, beta, beta.copy(), node, between, int(rng.integers(2**31)), totals, by_class)
            deviation = np.sqrt(node_variance[np.arange(records), node])
            # Together are drawn, given the others, the effects that the data say anything about at their nodes: a sweep draws the rest as well as this.
            told = np.flatnonzero(np.square(deviation) * np.diag(gram) > UNSEEN * noise)
            if told.size:
                others, deviation = np.where(np.isin(np.arange(records), told), 0.0, beta), deviation[told]
                core = gram[np.ix_(told, told)] * deviation[:, None] * deviation[None, :] / noise
                core[np.diag_indices(told.size)] += 1.0
                lower = linalg.cholesky(core, lower=True, overwrite_a=True, check_finite=False)
                half = linalg.solve_triangular(lower, deviation * (score - gram @ others)[told] / noise, lower=True, check_finite=False) + rng.standard_normal(told.size)
                beta[told] = deviation * linalg.solve_triangular(lower, half, lower=True, trans="T", check_finite=False)
            if step >= burn and (step - burn) % max(1, rounds // draws) == 0:
                kept.append(beta.copy())
        total = rounds * between
        for name, value in (("mean", totals[:, 0] / total), ("second", totals[:, 1] / total), ("slope", totals[:, 2] / total), ("responsibility", by_class / total),
                            ("draws", np.array(kept))):
            out[name].append(value)
    return Posterior(**{name: np.array(values) for name, values in out.items()})


def log_evidence(gram, score, noise, log_density, class_index, node_variance, sweeps: int, seed: int, chains: int = 2, points: int = 64, depth: float = 14.0) -> tuple[float, float]:
    """log Z over the null model's, and its Monte Carlo error: the likelihood is raised to a power e^a, a from -``depth`` to
    0, along Gauss-Legendre points. d log Z / da is the mean of the tempered log likelihood, which integration by parts
    turns into s'E beta / (2 noise) + sum_j d log Z / d log v_j, both conditional expectations of the sampler. At the start
    the likelihood is nearly flat and the records are taken one by one. (A path that shrinks the prior instead does not
    start at zero: a wide density keeps mass on large effects however far it is shrunk.)"""
    nodes, weights = np.polynomial.legendre.leggauss(points)
    first = np.exp(-depth) / noise
    relative = 1.0 + node_variance * (first * np.diag(gram))[:, None]
    singles = log_density[class_index] - 0.5 * np.log(relative) + 0.5 * (first * score)[:, None] ** 2 * node_variance / relative
    total, spread = float(np.sum(logsumexp(singles, axis=1))), 0.0
    for index, (position, weight) in enumerate(zip(0.5 * depth * (nodes - 1.0), 0.5 * depth * weights)):
        tempered = noise * np.exp(-position)
        found = sample(gram, score, tempered, log_density, class_index, node_variance, sweeps, seed + index, chains)
        slopes = 0.5 * found.mean @ score / tempered + found.slope.sum(axis=1)
        total += weight * float(slopes.mean())
        spread += weight**2 * float(slopes.var(ddof=1)) / chains
    return total, float(np.sqrt(spread))
