import numpy as np

from benchmarks.breaking_variants import different, least_squares, products, rho, shared_parts


def test_two_variants_with_the_same_carriers_count_once() -> None:
    carriers = np.array([[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1, 0, 0]])
    assert different(carriers) == [0, 2]


def test_the_shared_part_is_found_again_from_effects_with_errors() -> None:
    rng, mean, gene, own = np.random.default_rng(1), -0.8, 0.4, 0.2
    basis = np.linalg.qr(np.column_stack([np.ones(400), rng.standard_normal((400, 3))]))[0]
    estimates = []
    for _ in range(1500):
        columns = (rng.random((rng.integers(1, 4), 400)) < 0.03).astype(np.float64)
        columns[:, :2] = 1.0, 0.0
        columns[np.arange(len(columns)), 2 + np.arange(len(columns))] = 1.0
        effects = mean + np.sqrt(gene) * rng.standard_normal() + np.sqrt(own) * rng.standard_normal(len(columns))
        estimates.append(least_squares(columns, effects @ columns + rng.standard_normal(400), basis))
    parts = shared_parts(estimates)
    np.testing.assert_allclose(parts, (mean, gene, own), atol=0.08)
    assert abs(rho(parts)[0] - (mean**2 + gene) / (mean**2 + gene + own)) < 0.06
    values, errors, _, _ = products(estimates, 1.2)
    truth = np.array([mean**2 + gene, mean**2, mean**2 + gene + own, (mean**2 + gene) / (mean**2 + gene + own), gene / (gene + own)])
    assert np.all(np.abs(values - truth) < 4 * errors) and np.all(errors < 0.12)
    # An SV and a small variant: only pairs of one with the other.
    sides = [np.arange(len(effects)) == 0 for effects, _ in estimates]
    value, error = (part[0] for part in products(estimates, 1.2, sides)[:2])
    assert abs(value - (mean**2 + gene)) < 4 * error
