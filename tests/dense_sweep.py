"""The mean-field sweep on dense projected columns, a member at a time: the reference of the sweeps that read a panel's codes
(``device_sweep``) or a Gram (``gram_space``)."""
from __future__ import annotations

import numba
import numpy as np

from sv_pgs.device_sweep import MOMENTS
from sv_pgs.mean_field import tilted_law
from sv_pgs.scale_mixture_ep import class_log_density, log_scale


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


def oracle_sweep(oracle, model: int, hyperparameters) -> tuple[float, float, float, float]:
    """One model's share of ``_FullDataMeanField._sweeps`` on a host oracle, by ``sweep`` of each block."""
    prior, totals, residual = oracle.priors[model], np.zeros(4), oracle.residual[model]
    scales, log_density = log_scale(prior, hyperparameters.coefficients), np.ascontiguousarray(class_log_density(prior, hyperparameters.coefficients))
    for (start, _stop, tile), members in zip(oracle.gaussian.source.blocks(), oracle.member_blocks):
        count = members.shape[0]
        masked = tile.columns(oracle.ties.group[members] - start) * (oracle.root[:, model, None] * oracle.sign[members])
        design = np.asfortranarray(oracle.models.complement(masked, np.full(count, model)))
        log_node_variance = scales[members][:, None] + prior.log_variance_grid
        state = {name: np.ascontiguousarray(getattr(oracle, name)[members, model]) for name in MOMENTS}
        totals += sweep(
            design, np.ascontiguousarray(oracle.member_squares[members, model]), np.arange(count), oracle.class_index[members], log_density,
            np.exp(log_node_variance), log_node_variance, float(oracle.noise[model]), state["mean"], residual, state["variance"], state["shift"],
            state["third"], state["fourth"], np.arange(count),
        )
        for name, values in state.items():
            getattr(oracle, name)[members, model] = values
    return float(totals[0]), float(totals[1]), float(residual @ residual), float(totals[3])
