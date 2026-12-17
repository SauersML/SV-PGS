"""A cohort's directions (``thin_factors``) against the dense matrices they stand for."""

import numpy as np
import pytest

from sv_pgs.dual_solve import DualModels
from sv_pgs.thin_factors import cohort_directions, direction_count
from tests.oracles import DenseDualSource


def _cohort(samples: int, bounds: list[tuple[int, int]], seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Columns in LD within each of ``bounds`` and covariates, one of them twice."""
    generator = np.random.default_rng(seed)
    design = generator.standard_normal((samples, bounds[-1][1]))
    for start, stop in bounds:
        for column in range(start + 1, stop):
            design[:, column] = 0.9 * design[:, column - 1] + np.sqrt(1.0 - 0.9**2) * design[:, column]
    covariates = np.column_stack([np.ones(samples), generator.standard_normal((samples, 2))])
    return design + 0.3 * covariates[:, 1:2], np.column_stack([covariates, covariates[:, 1]])


def test_the_directions_are_orthonormal_off_the_covariates_and_a_trait_enters_through_them() -> None:
    """Six blocks in two groups; two traits, one of whose weights are zero for some people."""
    bounds = [(0, 30), (30, 70), (70, 75), (75, 130), (130, 131), (131, 180)]
    design, covariates = _cohort(400, bounds, 1)
    directions = cohort_directions(DenseDualSource(design, bounds), covariates, [0, 75], 3)
    assert directions.groups == ((0, 1, 2), (3, 4, 5))
    counts = [part.shape[1] for part in directions.loadings]
    assert all(1 <= count <= stop - start for count, (start, stop) in zip(counts, bounds)) and directions.people.shape == (400, sum(counts))
    assert sum(counts[:3]) <= direction_count(400, 75) and directions.nbytes == 4 * (400 * sum(counts) + sum(r * (b - a) for r, (a, b) in zip(counts, bounds)))
    basis = np.linalg.qr(covariates[:, :3])[0]
    off = design - basis @ (basis.T @ design)
    first = 0
    for part, (start, stop) in zip(directions.loadings, bounds):
        people = directions.people[:, first : first + part.shape[1]].astype(np.float64)
        np.testing.assert_allclose(people.T @ people, np.eye(part.shape[1]), atol=1e-6)
        np.testing.assert_allclose(basis.T @ people, 0.0, atol=1e-6)
        np.testing.assert_allclose(part, off[:, start:stop].T @ people, atol=1e-5 * np.sqrt(400))
        first += part.shape[1]
    weights = np.column_stack([np.ones(400), np.random.default_rng(2).gamma(2.0, 0.5, 400) * (np.arange(400) % 5 > 0)])
    models = DualModels(weights, np.zeros((180, 2)), covariates)
    for model in range(2):
        root = np.sqrt(weights[:, model])[:, None]
        frame = np.linalg.qr(root * covariates[:, :3])[0]
        seen = root * directions.people.astype(np.float64)
        dense = (seen - frame @ (frame.T @ seen)).T @ seen
        first = 0
        for group, middle in directions.middles(models, model):
            last = first + sum(counts[block] for block in group)
            np.testing.assert_allclose(middle, dense[first:last, first:last], atol=1e-5 * np.max(np.abs(dense)))
            np.testing.assert_array_equal(middle, middle.T)
            first = last
        assert first == directions.people.shape[1]


def test_the_directions_hold_what_stands_out_of_a_block() -> None:
    """Six strong directions under noise: what is left out is no more than the noise has by itself."""
    generator = np.random.default_rng(4)
    noise = generator.standard_normal((2_000, 300))
    strong = generator.standard_normal((2_000, 6)) @ generator.standard_normal((6, 300)) + noise
    part = cohort_directions(DenseDualSource(strong, [(0, 300)]), np.zeros((2_000, 1)), [0], 5).loadings[0].astype(np.float64)
    assert part.shape[1] == direction_count(2_000, 300) == 84
    left = np.linalg.eigvalsh(strong.T @ strong - part @ part.T)
    assert left[0] >= -1e-3 * left[-1] and left[-1] <= 1.05 * np.linalg.eigvalsh(noise.T @ noise)[-1]
    assert np.linalg.eigvalsh(strong.T @ strong)[-6] > 20.0 * left[-1]


@pytest.mark.parametrize(("samples", "variants"), [(100_000, 100_000), (12_000, 10_000_000), (5, 1_000), (1_000, 3), (1, 1)])
def test_there_are_as_many_directions_as_their_small_matrix_is_worth(samples: int, variants: int) -> None:
    count = direction_count(samples, variants)
    assert 1 <= count <= min(samples, variants) and count**3 <= samples * variants
    assert count == min(samples, variants) or (count + 1) ** 3 > samples * variants * (1.0 - 1e-9)
