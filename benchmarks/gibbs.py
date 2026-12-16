"""The exact posterior of one LD block under the engine's lattice prior, by Gibbs sampling in Gram space.

beta_j | node k ~ N(0, v_jk), node k with probability pi_c(j)k, and the likelihood is exp(s'beta / noise - beta'G beta /
(2 noise)). One sweep draws each (node, effect) pair given the other effects, then proposes to swap the pairs of
correlated records: between near-copies one effect otherwise stays where it started for a very long time. Every few
sweeps all effects are drawn together given the nodes. Every reported expectation is a mean of each record's exact
conditional expectation, whose Monte Carlo error is the spread of the independent chains' means.
"""
from __future__ import annotations

from dataclasses import dataclass

import numba
import numpy as np
from scipy import linalg
from scipy.special import logsumexp

SWEEPS_PER_JOINT_DRAW = 10  # and a thirtieth of the records where that is more: a joint draw costs about as much as so many sweeps
SWAP_CORRELATION = 0.3


@numba.njit(cache=True, nogil=True, fastmath={"reassoc", "contract"})
def _sweeps(gram, field, noise, log_weight, conditional, log_prior, inverse_variance, class_index, partners, starts, beta, node, count, seed, totals, by_class):
    """``count`` sweeps in place. ``log_weight`` = log pi - log(1 + v P) / 2 and ``conditional`` = v / (1 + v P) at
    P = G_jj / noise; ``log_prior`` = log pi - log(v) / 2. Adds to ``totals`` (records x 3) each record's conditional
    mean, second moment and d log Z / d log v, and to ``by_class`` the classes' node responsibilities."""
    np.random.seed(seed)
    records, nodes = log_weight.shape
    weights = np.empty(nodes)
    accepted = 0
    for _sweep in range(count):
        for j in range(records):
            square = gram[j, j]
            shift = (field[j] + square * beta[j]) / noise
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
            step = value - beta[j]
            for other in range(records):
                field[other] -= gram[j, other] * step
            beta[j] = value
            node[j] = chosen
        for _proposal in range(records):
            j = np.random.randint(records)
            if starts[j + 1] == starts[j]:
                continue
            i = partners[starts[j] + np.random.randint(starts[j + 1] - starts[j])]
            sign = 1.0 if gram[i, j] > 0.0 else -1.0
            step_j, step_i = sign * beta[i] - beta[j], sign * beta[j] - beta[i]
            change = (step_j * field[j] + step_i * field[i] - 0.5 * (step_j**2 * gram[j, j] + step_i**2 * gram[i, i]) - step_i * step_j * gram[i, j]) / noise
            a, b = node[j], node[i]
            change += log_prior[j, b] + log_prior[i, a] - log_prior[j, a] - log_prior[i, b]
            change -= 0.5 * (beta[i]**2 * (inverse_variance[j, b] - inverse_variance[i, b]) + beta[j]**2 * (inverse_variance[i, a] - inverse_variance[j, a]))
            if np.log(np.random.random()) < change:
                for other in range(records):
                    field[other] -= gram[j, other] * step_j + gram[i, other] * step_i
                beta[j] += step_j
                beta[i] += step_i
                node[j], node[i] = b, a
                accepted += 1
    return accepted


@dataclass(frozen=True)
class Posterior:
    """Per chain (first axis): the records' means and second moments, their d log Z / d log v, the classes' summed node
    responsibilities, and ``fitted`` = E|X beta|^2; ``draws`` holds thinned draws of all effects (chains x draws x records)."""

    mean: np.ndarray
    second: np.ndarray
    slope: np.ndarray
    responsibility: np.ndarray
    fitted: np.ndarray
    draws: np.ndarray

    @property
    def variance(self) -> np.ndarray:
        return self.second.mean(axis=0) - self.mean.mean(axis=0) ** 2


def sample(gram, score, noise, log_density, class_index, node_variance, sweeps: int, seed: int, chains: int = 4, starts: np.ndarray | None = None, draws: int = 200) -> Posterior:
    """``chains`` chains of ``sweeps`` sweeps after a fifth as many of burn-in, from zero or from ``starts`` (chains x records)."""
    gram, score = np.ascontiguousarray(gram, dtype=np.float64), np.asarray(score, dtype=np.float64)
    records, nodes = node_variance.shape
    class_index = np.asarray(class_index, dtype=np.int64)
    ratio = node_variance * (np.diag(gram) / noise)[:, None]
    prior = log_density[class_index]
    tables = (np.ascontiguousarray(prior - 0.5 * np.log1p(ratio)), np.ascontiguousarray(node_variance / (1.0 + ratio)),
              np.ascontiguousarray(prior - 0.5 * np.log(node_variance)), np.ascontiguousarray(1.0 / node_variance))
    root = np.sqrt(np.diag(gram))
    linked = np.abs(gram) > SWAP_CORRELATION * root[:, None] * root[None, :]
    np.fill_diagonal(linked, False)
    partners, bounds = np.flatnonzero(linked) % records, np.concatenate([[0], np.cumsum(linked.sum(axis=1))])
    rng = np.random.default_rng(seed)
    between = min(max(SWEEPS_PER_JOINT_DRAW, records // 30), max(1, sweeps // 2))
    rounds, burn = max(1, sweeps // between), max(1, sweeps // (5 * between))
    out = {name: [] for name in ("mean", "second", "slope", "responsibility", "fitted", "draws")}
    for chain in range(chains):
        beta = np.zeros(records) if starts is None else np.array(starts[chain], dtype=np.float64)
        node = np.argmax(log_density, axis=1)[class_index].astype(np.int64)
        totals, by_class, fitted, kept = np.zeros((records, 3)), np.zeros(log_density.shape), 0.0, []
        for step in range(burn + rounds):
            if step == burn:
                totals[:], by_class[:], fitted = 0.0, 0.0, 0.0
            field = score - gram @ beta
            _sweeps(gram, field, noise, *tables[:3], tables[3], class_index, partners, bounds, beta, node, between, int(rng.integers(2**31)), totals, by_class)
            deviation = np.sqrt(node_variance[np.arange(records), node])
            core = gram * deviation[:, None] * deviation[None, :] / noise
            core[np.diag_indices(records)] += 1.0
            lower = linalg.cholesky(core, lower=True, overwrite_a=True, check_finite=False)
            half = linalg.solve_triangular(lower, deviation * score / noise, lower=True, check_finite=False) + rng.standard_normal(records)
            beta = deviation * linalg.solve_triangular(lower, half, lower=True, trans="T", check_finite=False)
            fitted += float(beta @ (gram @ beta))
            if step >= burn and (step - burn) % max(1, rounds // draws) == 0:
                kept.append(beta.copy())
        total = rounds * between
        for name, value in (("mean", totals[:, 0] / total), ("second", totals[:, 1] / total), ("slope", totals[:, 2] / total), ("responsibility", by_class / total),
                            ("fitted", fitted / rounds), ("draws", np.array(kept))):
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
