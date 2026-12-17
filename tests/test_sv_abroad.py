"""benchmarks/sv_abroad.py against brute force and against its limits."""
import numpy as np
import pytest

from benchmarks.sv_abroad import explained, posterior, worth


def test_the_posterior_mean_equals_a_sum_over_a_grid_of_effects():
    gram, estimate, causal = np.array([[9.0, 6.0], [6.0, 9.0]]), np.array([[2.5, 3.5]]), (0.2, 0.1)
    grid = np.linspace(-7.0, 7.0, 1401)
    step = grid[1] - grid[0]
    prior = np.exp(-0.5 * grid**2) / np.sqrt(2.0 * np.pi) * step
    masses = [chance * prior + (1.0 - chance) * (np.abs(grid) < step / 2) for chance in causal]
    a, b = np.meshgrid(grid, grid, indexing="ij")
    fit = np.exp(estimate[0, 0] * a + estimate[0, 1] * b - 0.5 * (gram[0, 0] * a**2 + 2.0 * gram[0, 1] * a * b + gram[1, 1] * b**2))
    weight = fit * masses[0][:, None] * masses[1][None, :]
    brute = np.array([(weight * a).sum(), (weight * b).sum()]) / weight.sum()
    np.testing.assert_allclose(posterior(estimate, gram, [((chance, 1.0),) for chance in causal])[0], brute, rtol=1e-6)


@pytest.mark.parametrize("tagging", [0.1, 0.65])
@pytest.mark.parametrize("kept", [1.0, 0.7])
def test_with_ever_more_people_the_genotype_is_worth_what_the_tag_does_not_carry(tagging, kept):
    assert worth(1e6, tagging, kept) == pytest.approx(1.0 - tagging * (2.0 * kept - 1.0), abs=0.01)


def test_a_perfect_tag_that_keeps_its_hold_leaves_nothing_to_add_and_no_signal_teaches_nothing():
    assert worth(300.0, 0.999, 1.0) == pytest.approx(0.0, abs=0.01)
    assert abs(explained(0.01, 0.5, 1.0, 0.01, True)) < 0.001
