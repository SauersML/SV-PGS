"""The mean-field sweep's kernels (sv_pgs/mean_field.py): a sweep is the sequential tilted-moment update of the engine's
own components, no sweep lowers the ELBO, and the node sampler is the inverse CDF. Synthetic data only."""

import numpy as np
import pytest

from sv_pgs.mean_field import gibbs_sweep, sample_nodes, sweep
from sv_pgs.scale_mixture_ep import _components


def _problem(tied: bool):
    """A design projected off an intercept, two classes on a lattice, and with ``tied`` two members more on column 1."""
    rng = np.random.default_rng(3)
    dosage = rng.binomial(2, rng.uniform(0.05, 0.5, 40), size=(80, 40)).astype(np.float64)
    design = np.asfortranarray((dosage - dosage.mean(axis=0)) / dosage.std(axis=0))
    target = design[:, [2, 11, 25]] @ [0.9, -0.7, 0.6] + rng.standard_normal(80)
    members = np.concatenate([np.arange(40), [1, 1] if tied else []]).astype(np.int64)
    class_index = (members % 3 == 0).astype(np.int64)
    grid = np.linspace(-12.0, 1.0, 17)
    log_density = np.log(rng.dirichlet(np.ones(17), size=2))
    return design, target - target.mean(), members, class_index, grid, log_density, rng.normal(-1.0, 0.3, members.shape[0])


@pytest.mark.parametrize("tied", [False, True])
def test_a_sweep_is_the_sequential_tilted_moment_update_and_never_lowers_the_elbo(tied):
    design, target, members, class_index, grid, log_density, scales = _problem(tied)
    squares, noise, count = np.sum(design**2, axis=0), 0.8, members.shape[0]
    log_node_variance = scales[:, None] + grid[None, :]
    mean, variance, shift, third, fourth = (np.zeros(count) for _name in range(5))
    residual = target.copy()
    expected_mean, elbos = np.zeros(count), []
    order = np.random.default_rng(1).permutation(count)
    for _pass in range(6):
        divergence, weighted_variance, residual_square, _sizes = sweep(
            design, squares, members, class_index, log_density, np.exp(log_node_variance), log_node_variance, noise, mean, residual, variance, shift,
            third, fourth, order,
        )
        elbos.append(-(residual_square + weighted_variance) / (2.0 * noise) - divergence)
        kl = 0.0
        for member in order:
            column, omega = design[:, members[member]], squares[members[member]] / noise
            h = column @ (target - design[:, members] @ expected_mean + column * expected_mean[member]) / noise
            terms = _components(log_density[class_index[member]], scales[[member]], grid, np.array([omega]), np.array([h]))
            weights, conditional = terms.responsibility[0], terms.conditional_variance[0]
            offsets = h * conditional - weights @ (h * conditional)
            expected_mean[member] = weights @ (h * conditional)
            expected = [expected_mean[member], weights @ (conditional + offsets**2), h, weights @ (offsets**3 + 3.0 * conditional * offsets),
                        weights @ (offsets**4 + 6.0 * conditional * offsets**2 + 3.0 * conditional**2)]
            np.testing.assert_allclose([values[member] for values in (mean, variance, shift, third, fourth)], expected, rtol=1e-9, atol=1e-12)
            # KL(q_j || p_j) by its definition over (node, effect), node by node.
            prior_variance = np.exp(log_node_variance[member])
            node_kl = 0.5 * (np.log(prior_variance / conditional) + (conditional + (h * conditional) ** 2) / prior_variance - 1.0)
            kl += weights @ (np.log(weights) - log_density[class_index[member]] + node_kl)
        np.testing.assert_allclose(divergence, kl, rtol=1e-9)
        np.testing.assert_allclose(residual, target - design[:, members] @ mean, atol=1e-10)
        np.testing.assert_allclose([weighted_variance, residual_square], [squares[members] @ variance, residual @ residual], rtol=1e-12)
    assert np.all(np.diff(elbos) >= -1e-9 * np.abs(elbos[1:]))


def test_the_compiled_sweep_keeps_the_overflow_limit_of_a_finite_log_variance():
    """A node whose variance u_j e^{t_k} overflows (finite log variance, infinite variance) contributes the
    pseudo-likelihood's own conditional variance 1 / omega: the compiled sweep keeps that limit (full fastmath's
    no-infinity assumption removed it and divided by zero)."""
    mean, residual, variance, shift, third, fourth = (np.zeros(1) for _name in range(6))
    totals = sweep(
        np.ones((1, 1), order="F"), np.ones(1), np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64), np.zeros((1, 1)),
        np.array([[np.inf]]), np.array([[1000.0]]), 1.0, mean, residual, variance, shift, third, fourth, np.zeros(1, dtype=np.int64),
    )
    assert np.all(np.isfinite(np.asarray(totals)))
    assert variance[0] == 1.0


def test_the_node_sampler_is_the_inverse_cdf_of_the_responsibilities():
    """``sample_nodes`` returns, per row and draw, the number of that row's cumulative responsibilities strictly below
    the draw's uniform, capped at the last node, and its node frequencies are the responsibilities."""
    rng = np.random.default_rng(5)
    weights = rng.random((7, 11))
    responsibility = weights / weights.sum(axis=1, keepdims=True)
    uniform = rng.random((7, 100_000))
    nodes = np.empty(uniform.shape, dtype=np.int64)
    sample_nodes(responsibility, uniform, nodes)
    cumulative = np.cumsum(responsibility, axis=1)
    np.testing.assert_array_equal(
        nodes, np.minimum(np.sum(cumulative[:, :, None] < uniform[:, None, :], axis=1), responsibility.shape[1] - 1)
    )
    frequency = np.stack([np.bincount(row, minlength=responsibility.shape[1]) for row in nodes]) / uniform.shape[1]
    # Five standard errors of a binomial frequency, at its widest: 77 cells, so no seed of this size fails by chance.
    assert np.max(np.abs(frequency - responsibility)) <= 5.0 * np.sqrt(0.25 / uniform.shape[1])


def test_a_gibbs_sweep_moves_each_effect_to_the_draw_its_two_numbers_pick():
    design, target, members, class_index, grid, log_density, scales = _problem(tied=True)
    squares, noise, count = np.sum(design**2, axis=0), 0.8, members.shape[0]
    log_node_variance = scales[:, None] + grid[None, :]
    rng = np.random.default_rng(8)
    effect, expected = np.zeros(count), np.zeros(count)
    residual, law_mean = target.copy(), np.zeros(count)
    order = np.arange(count)
    for _pass in range(4):
        uniform, normal = rng.random(count), rng.standard_normal(count)
        gibbs_sweep(
            design, squares, members, class_index, log_density, np.exp(log_node_variance), log_node_variance, noise, effect, residual, law_mean,
            uniform, normal, order,
        )
        for member in order:
            column, omega = design[:, members[member]], squares[members[member]] / noise
            h = column @ (target - design[:, members] @ expected + column * expected[member]) / noise
            terms = _components(log_density[class_index[member]], scales[[member]], grid, np.array([omega]), np.array([h]))
            weights, conditional = terms.responsibility[0], terms.conditional_variance[0]
            node = min(int(np.sum(np.cumsum(weights) < uniform[member])), grid.size - 1)
            expected[member] = h * conditional[node] + np.sqrt(conditional[node]) * normal[member]
            np.testing.assert_allclose([law_mean[member], effect[member]], [weights @ (h * conditional), expected[member]], rtol=1e-8, atol=1e-12)
        np.testing.assert_allclose(residual, target - design[:, members] @ effect, atol=1e-10)
