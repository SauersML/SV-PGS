"""The mean-field sweep's kernels (sv_pgs/mean_field.py): a sweep is the sequential tilted-moment update of the engine's
own components, no sweep lowers the ELBO, and a Gibbs sweep moves each effect to a draw from the same law. Synthetic data only."""

import numba
import numpy as np
import pytest

from sv_pgs.mean_field import gibbs_sweeps, sweep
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


def test_the_gibbs_sweeps_move_each_effect_to_the_draw_its_two_numbers_pick():
    design, target, members, class_index, grid, log_density, scales = _problem(tied=True)
    columns = design[:, members]
    squares, noise, count, chains, sweeps = np.sum(columns**2, axis=0), 0.8, members.shape[0], 3, 4
    log_node_variance = scales[:, None] + grid[None, :]
    rng = np.random.default_rng(8)
    uniform, normal = rng.random((chains, sweeps, count)), rng.standard_normal((chains, sweeps, count))
    results = []
    for threads in (1, numba.get_num_threads()):
        effect, field, law_sum = np.zeros((chains, count)), np.tile(target @ columns, (chains, 1)), np.zeros((chains, count))
        with_threads = numba.get_num_threads()
        numba.set_num_threads(threads)
        gibbs_sweeps(
            columns.T @ columns, squares, class_index, log_density, np.exp(log_node_variance), log_node_variance, noise, effect, field, law_sum, uniform, normal,
        )
        numba.set_num_threads(with_threads)
        results.append(np.concatenate([effect, field, law_sum]))
    np.testing.assert_array_equal(*results)
    for chain in range(chains):
        expected, means = np.zeros(count), np.zeros(count)
        for index in range(sweeps):
            for member in range(count):
                column, omega = columns[:, member], squares[member] / noise
                h = column @ (target - columns @ expected + column * expected[member]) / noise
                terms = _components(log_density[class_index[member]], scales[[member]], grid, np.array([omega]), np.array([h]))
                weights, conditional = terms.responsibility[0], terms.conditional_variance[0]
                node = min(int(np.sum(np.cumsum(weights) < uniform[chain, index, member])), grid.size - 1)
                expected[member] = h * conditional[node] + np.sqrt(conditional[node]) * normal[chain, index, member]
                means[member] += weights @ (h * conditional)
        np.testing.assert_allclose(effect[chain], expected, rtol=1e-7, atol=1e-11)
        np.testing.assert_allclose(law_sum[chain], means, rtol=1e-7, atol=1e-11)
        np.testing.assert_allclose(field[chain], columns.T @ (target - columns @ expected), atol=1e-8)
