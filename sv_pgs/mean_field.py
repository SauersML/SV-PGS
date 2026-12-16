"""The mean-field sweep's kernels: q(beta) = prod_j q_j by coordinate ascent on the evidence lower bound (ELBO).

With Xp and y_P the covariate-projected design and target (n' residual dimensions), noise sigma^2 and the prior
beta_j ~ sum_k pi_{c(j) k} N(0, u_j e^{t_k}) (``ScaleMixturePrior``),

    ELBO(q) = -n'/2 log(2 pi sigma^2) - (||r||^2 + sum_j ||x_j||^2 v_j) / (2 sigma^2) - sum_j KL(q_j || p_j),

r = y_P - Xp m, (m_j, v_j) q_j's mean and variance. Its maximizer over one q_j with the rest held is the prior tilted by
exp(h_j b - omega_j b^2 / 2), omega_j = ||x_j||^2 / sigma^2 and h_j = x_j'(r + x_j m_j) / sigma^2 (``tilted_law``), and then
KL(q_j || p_j) = h_j m_j - omega_j (m_j^2 + v_j) / 2 - log Z_j. So a sweep never lowers the ELBO, and its accumulated terms
give the ELBO exactly at its end.
"""

from __future__ import annotations

import numba
import numpy as np


@numba.njit(cache=True, fastmath={"reassoc", "contract"})
def tilted_law(h, omega, row, member, log_density, node_variance, log_node_variance, log_weights, conditional):
    """Member ``member``'s q_j at precision ``omega`` and shift ``h``: its prior's scale mixture times exp(h b - omega
    b^2 / 2) over the lattice, as (log normalizer, mean, variance, third and fourth central moments); ``log_weights``
    and ``conditional`` are scratch (the nodes' weights and conditional variances). With d_k = h c_k - m, mu_3 = sum_k w_k
    (d_k^3 + 3 c_k d_k) and mu_4 = sum_k w_k (d_k^4 + 6 c_k d_k^2 + 3 c_k^2).

    A node whose variance overflows has the limits log(1 + v omega) = log v + log omega and c = 1 / omega. Compiled with
    reassociation and contraction only: full fastmath assumes no infinities, which deletes that branch."""
    node_count = node_variance.shape[1]
    peak = -np.inf
    for node in range(node_count):
        variance_node = node_variance[member, node]
        ratio = variance_node * omega
        if ratio == np.inf:
            conditional[node] = 1.0 / omega
            log_weights[node] = log_density[row, node] - 0.5 * (log_node_variance[member, node] + np.log(omega)) + 0.5 * h * h * conditional[node]
        else:
            conditional[node] = 1.0 / (1.0 / variance_node + omega) if variance_node > 0.0 else 0.0
            log_weights[node] = log_density[row, node] - 0.5 * np.log1p(ratio) + 0.5 * h * h * conditional[node]
        if log_weights[node] > peak:
            peak = log_weights[node]
    total = 0.0
    for node in range(node_count):
        log_weights[node] = np.exp(log_weights[node] - peak)
        total += log_weights[node]
    log_normalizer = peak + np.log(total)
    new_mean = 0.0
    for node in range(node_count):
        new_mean += log_weights[node] / total * h * conditional[node]
    new_variance = 0.0
    new_third = 0.0
    new_fourth = 0.0
    for node in range(node_count):
        offset = h * conditional[node] - new_mean
        weight = log_weights[node] / total
        new_variance += weight * (conditional[node] + offset * offset)
        new_third += weight * (offset * offset * offset + 3.0 * conditional[node] * offset)
        new_fourth += weight * (offset**4 + 6.0 * conditional[node] * offset * offset + 3.0 * conditional[node] * conditional[node])
    return log_normalizer, new_mean, new_variance, new_third, new_fourth


@numba.njit(parallel=True, cache=True)
def tilted_laws(h, omega, rows, log_density, node_variance, log_node_variance):
    """Every member's ``tilted_law``, one a row."""
    laws = np.empty((h.shape[0], 5))
    for member in numba.prange(h.shape[0]):
        scratch = np.empty((2, node_variance.shape[1]))
        law = tilted_law(h[member], omega[member], rows[member], member, log_density, node_variance, log_node_variance, scratch[0], scratch[1])
        for quantity in range(laws.shape[1]):
            laws[member, quantity] = law[quantity]
    return laws


@numba.njit(cache=True, fastmath={"reassoc", "contract"})
def sweep(design, squares, members, class_index, log_density, node_variance, log_node_variance, noise, mean, residual, variance, shift, third, fourth, order):
    """One coordinate-ascent sweep over the members in ``order``, in place: each q_j's moments (``mean`` to ``fourth``),
    ``residual`` (r = y_P - Xp mean) and ``shift`` (the h_j each q_j was built from). Returns (sum_j KL(q_j || p_j),
    sum_j ||x_j||^2 v_j, ||r||^2, the sizes of the KL terms' pieces: the scale of the ELBO's rounding bound).

    ``design`` is Xp over the groups (n x groups, Fortran order), ``squares`` their ||x_g||^2, ``members[j]`` member j's
    group, ``log_density`` (classes x nodes), ``node_variance`` (members x nodes) u_j e^{t_k} and ``log_node_variance`` its
    log."""
    divergence = 0.0
    weighted_variance = 0.0
    sizes = 0.0
    log_weights = np.empty(node_variance.shape[1])
    conditional = np.empty(node_variance.shape[1])
    for member in order:
        group = members[member]
        omega = squares[group] / noise
        projection = 0.0
        for sample in range(design.shape[0]):
            projection += design[sample, group] * residual[sample]
        old_mean = mean[member]
        h = (projection + squares[group] * old_mean) / noise
        log_normalizer, new_mean, new_variance, new_third, new_fourth = tilted_law(
            h, omega, class_index[member], member, log_density, node_variance, log_node_variance, log_weights, conditional,
        )
        step = new_mean - old_mean
        if step != 0.0:
            for sample in range(design.shape[0]):
                residual[sample] -= design[sample, group] * step
        mean[member] = new_mean
        variance[member] = new_variance
        third[member] = new_third
        fourth[member] = new_fourth
        shift[member] = h
        pull = h * new_mean
        shrink = 0.5 * omega * (new_mean * new_mean + new_variance)
        divergence += pull - shrink - log_normalizer
        sizes += abs(pull) + shrink + abs(log_normalizer)
        weighted_variance += squares[group] * new_variance
    residual_square = 0.0
    for sample in range(design.shape[0]):
        residual_square += residual[sample] * residual[sample]
    return divergence, weighted_variance, residual_square, sizes


@numba.njit(parallel=True, cache=True, fastmath={"reassoc", "contract"})
def gibbs_sweeps(gram, squares, class_index, log_density, node_variance, log_node_variance, noise, effect, field, law_sum, uniform, normal):
    """Gibbs sweeps over a piece's members in order, in place, each chain on its own: ``sweep`` with each effect moved to a
    draw from its law given all the others (``tilted_law``), not to that law's mean, so the stationary law is the posterior
    itself at this prior and noise, given the other pieces' effects. ``effect`` and ``field``, x_j' (y_P - Xp effect), are
    chains x members, ``gram`` is Xp' Xp of the members, and ``law_sum`` adds up each law's mean, whose average over the
    sweeps estimates the posterior mean with less noise than the draws' own.

    ``uniform`` (chains x sweeps x members) picks a member's node, the first whose cumulative weight reaches it, capped at
    the last, and ``normal`` its value there, N(h c, c)."""
    node_count = node_variance.shape[1]
    for chain in numba.prange(effect.shape[0]):
        log_weights = np.empty(node_count)
        conditional = np.empty(node_count)
        for index in range(uniform.shape[1]):
            for member in range(effect.shape[1]):
                old = effect[chain, member]
                h = (field[chain, member] + squares[member] * old) / noise
                law_sum[chain, member] += tilted_law(
                    h, squares[member] / noise, class_index[member], member, log_density, node_variance, log_node_variance, log_weights, conditional,
                )[1]
                total = 0.0
                for node in range(node_count):
                    total += log_weights[node]
                reach = uniform[chain, index, member] * total
                chosen = 0
                cumulative = log_weights[0]
                while cumulative < reach and chosen < node_count - 1:
                    chosen += 1
                    cumulative += log_weights[chosen]
                effect[chain, member] = h * conditional[chosen] + np.sqrt(conditional[chosen]) * normal[chain, index, member]
                step = effect[chain, member] - old
                for other in range(effect.shape[1]):
                    field[chain, other] -= gram[member, other] * step
