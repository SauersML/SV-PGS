"""A cohort's directions (``thin_factors``) against the dense matrices they stand for."""

import numpy as np
import pytest

from sv_pgs.band_solve import ThinPreparation, inverse_form
from sv_pgs.thin_factors import cohort_directions, direction_count, with_strong_records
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
    solved = ThinPreparation([(part,) for part in directions.loadings], directions.middles, np.full(50, 100.0), omega).solve(right)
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


@pytest.mark.parametrize(("samples", "variants"), [(100_000, 100_000), (10_000, 10_000_000), (5, 1_000), (1_000, 3), (1, 1)])
def test_there_are_as_many_directions_as_their_small_matrix_is_worth(samples: int, variants: int) -> None:
    count = direction_count(samples, variants)
    assert 1 <= count <= min(samples, variants) and count**3 <= samples * variants
    assert count == min(samples, variants) or (count + 1) ** 3 > samples * variants * (1.0 - 1e-9)


class _CountedSource(DenseDualSource):
    """How often its genotypes are read."""

    reads = 0

    def read(self, works):
        self.reads += 1
        return super().read(works)


def _strong_problem(noise: float) -> tuple[_CountedSource, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Two blocks, every tenth record with a wide prior, one of them twice over: the source, covariates, R = diag(t) + G'G / noise, t and the strong."""
    bounds = [(0, 120), (120, 260)]
    design, covariates = _cohort(500, bounds, 21)
    strong = np.arange(5, 260, 10)
    design[:, 16] = design[:, 15]
    strong = np.sort(np.append(strong, 16))
    basis = np.linalg.qr(covariates[:, :3])[0]
    off = design - basis @ (basis.T @ design)
    precision = np.full(260, 5_000.0 / noise)
    precision[strong] = 1.0 / noise
    precision[25] = -1.0 / noise
    return _CountedSource(design, bounds), covariates, np.diag(precision) + off.T @ off / noise, precision, strong


def test_the_preparation_is_exact_in_a_strong_record_s_block() -> None:
    """M e_j = R e_j over j's block for each strong record j, with |t_j| in t_j's place, so the preparation takes R's own columns back to the records."""
    source, covariates, total, precision, strong = _strong_problem(0.8)
    directions = cohort_directions(source, covariates, [0, 120], 3)
    omega = np.diagonal(total) - precision
    loadings, middles, count = with_strong_records(directions, source, covariates, 1.0 / 0.8, precision, omega)
    assert count == strong.size and [parts[1].shape[1] for parts in loadings] == [int(np.sum(strong < 120)), int(np.sum(strong >= 120))]
    assert all(parts[0] is part for parts, part in zip(loadings, directions.loadings))
    inverse = ThinPreparation(loadings, middles, precision, omega).solve
    positive = total + np.diag(np.abs(precision) - precision)
    for start, stop in source.block_bounds:
        own = strong[(strong >= start) & (strong < stop)]
        columns = np.zeros((260, own.size))
        columns[start:stop] = positive[start:stop][:, own]
        # In units of the posterior deviations, where the preparation's own rounding is even.
        size = np.sqrt(np.diagonal(np.linalg.inv(positive)))
        np.testing.assert_allclose(inverse(columns) / size[:, None] * size[own], np.eye(260)[:, own], atol=2e-3)


def test_strong_records_as_directions_save_products_and_leave_the_form_alone() -> None:
    source, covariates, total, precision, _strong = _strong_problem(0.8)
    directions = cohort_directions(source, covariates, [0, 120], 3)
    omega = np.diagonal(total) - precision
    right = np.sqrt(omega + np.abs(precision))[:, None] * np.random.default_rng(2).standard_normal((260, 4))
    dense = right.T @ np.linalg.solve(total, right)
    products = []
    for loadings, middles in (
        ([(part,) for part in directions.loadings], [(blocks, middle / 0.8) for blocks, middle in directions.middles]),
        with_strong_records(directions, source, covariates, 1.0 / 0.8, precision, omega)[:2],
    ):
        found = inverse_form(lambda values: total @ values, ThinPreparation(loadings, middles, precision, omega).solve, right, 1e-6)
        assert np.linalg.norm(found.form - dense) <= 1e-5 * np.linalg.norm(dense)
        products.append(found.products)
    assert products[1] <= products[0] - 2


def test_a_strong_record_s_products_are_read_once_for_every_trait() -> None:
    source, covariates, total, precision, strong = _strong_problem(0.8)
    directions = cohort_directions(source, covariates, [0, 120], 3)
    omega, source.reads = np.diagonal(total) - precision, 0
    first = with_strong_records(directions, source, covariates, 1.0 / 0.8, precision, omega)
    assert source.reads == 1 and sorted(directions.remainders) == strong.tolist()
    again = with_strong_records(directions, source, covariates, 1.0 / 0.8, precision, omega)
    fewer = np.where(np.arange(260) < 100, precision, 5_000.0 / 0.8)  # another trait, its strong records among them
    with_strong_records(directions, source, covariates, 0.5 / 0.8, 0.5 * fewer, 0.5 * omega)
    assert source.reads == 1
    for one, two in zip(first[0], again[0]):
        np.testing.assert_array_equal(one[1], two[1])
    loadings, middles, count = with_strong_records(directions, source, covariates, 1.0 / 0.8, np.full(260, 1e6), omega)
    assert source.reads == 1 and count == 0 and all(len(parts) == 1 for parts in loadings)
    for (blocks, middle), (own, plain) in zip(middles, directions.middles):
        assert blocks == own
        np.testing.assert_allclose(middle, plain / 0.8, rtol=1e-14)
