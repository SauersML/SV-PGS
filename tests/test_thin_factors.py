"""A cohort's directions (``thin_factors``) against the dense matrices they stand for."""

import numpy as np
import pytest

from sv_pgs.band_solve import ThinPreparation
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


def test_the_loadings_and_the_matrix_between_the_directions_are_those_of_one_basis() -> None:
    """Six blocks in two groups. The basis is not kept: with G the design off the covariates, N_b = G_b'Z_b gives Z_b = G_b (G_b'G_b)^-1 N_b."""
    bounds = [(0, 30), (30, 70), (70, 75), (75, 130), (130, 131), (131, 180)]
    design, covariates = _cohort(400, bounds, 1)
    directions = cohort_directions(DenseDualSource(design, bounds), covariates, [0, 75], 3)
    assert [blocks for blocks, _middle in directions.middles] == [(0, 1, 2), (3, 4, 5)]
    counts = [part.shape[1] for part in directions.loadings]
    assert all(1 <= count <= stop - start for count, (start, stop) in zip(counts, bounds)) and directions.count == sum(counts)
    assert sum(counts[:3]) <= direction_count(400, 75)
    assert directions.nbytes == 4 * sum(r * (b - a) for r, (a, b) in zip(counts, bounds)) + 8 * (sum(counts[:3]) ** 2 + sum(counts[3:]) ** 2)
    basis = np.linalg.qr(covariates[:, :3])[0]
    off = design - basis @ (basis.T @ design)
    people = [np.linalg.lstsq(off[:, start:stop].T, part.astype(np.float64), rcond=None)[0] for part, (start, stop) in zip(directions.loadings, bounds)]
    for blocks, middle in directions.middles:
        beside = np.hstack([people[block] for block in blocks])
        np.testing.assert_allclose(middle, beside.T @ beside, atol=1e-5)
        np.testing.assert_array_equal(middle, middle.T)


def test_the_directions_of_a_block_with_nothing_off_the_covariates_hold_nothing() -> None:
    bounds = [(0, 20), (20, 24), (24, 50)]
    design, covariates = _cohort(200, bounds, 7)
    design[:, 20:24] = 0.0
    directions = cohort_directions(DenseDualSource(design, bounds), covariates, [0], 3)
    assert not np.any(directions.loadings[1]) and np.all(np.any(directions.loadings[2], axis=1))
    omega, right = np.sum(np.square(design), axis=0), np.eye(50)
    solved = ThinPreparation(directions.loadings, directions.middles, np.full(50, 100.0), omega).solve(right)
    np.testing.assert_allclose(solved[20:24], right[20:24] / 100.0, rtol=1e-12)
    assert np.linalg.eigvalsh(0.5 * (solved + solved.T))[0] > 0.0


def test_copies_of_records_take_nothing_from_the_directions() -> None:
    """Twenty columns three times over have fewer independent directions than are asked for: all of the block is held, and nothing more than it."""
    single, covariates = _cohort(400, [(0, 20)], 11)
    design = np.tile(single, 3)
    part = cohort_directions(DenseDualSource(design, [(0, 60)]), covariates, [0], 3).loadings[0].astype(np.float64)
    assert part.shape[1] == direction_count(400, 60) > 20
    basis = np.linalg.qr(covariates[:, :3])[0]
    off = design - basis @ (basis.T @ design)
    whole = off.T @ off
    left = np.linalg.eigvalsh(whole - part @ part.T)
    assert np.max(np.abs(left)) <= 1e-5 * np.linalg.eigvalsh(whole)[-1]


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
