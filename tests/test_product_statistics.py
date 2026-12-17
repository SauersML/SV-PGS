"""Stage 0 from products alone (``sv_pgs.product_statistics``) against Stage 0 from Grams and against dense algebra."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sv_pgs import product_statistics
from sv_pgs.dosage_store import DosageStore
from sv_pgs.genotype_statistics import DosageStoreTileSource, compute_genotype_statistics
from sv_pgs.shared_codes import SharedCodes
from sv_pgs.product_statistics import PROBES, _borders, _copies, compute_product_statistics
from sv_pgs.training_codes import TrainingCodes
from tests.budgets import cpu_budget
from tests.stage0_support import bubble_groups, mosaic_codes
from tests.stores import write_store

SAMPLES, TRAINING, WORKSPACE = 500, 400, 1 << 28


def _problem(root: Path, seed: int):
    """Two chromosomes, with exact copies of both signs in each and one record far from the record it copies, and a third whose only
    record is constant."""
    rng = np.random.default_rng(seed)
    halves = {}
    for name, records in (("chr20", 1), ("chr21", 300), ("chr22", 170)):
        codes = mosaic_codes(rng, SAMPLES, records)
        codes[1::10] = codes[0::10][: codes[1::10].shape[0]]
        codes[6::10] = 254 - codes[5::10][: codes[6::10].shape[0]]
        codes[150:151] = codes[3:4]
        halves[name] = np.rint(codes / 127.0 * 1000.0).astype(np.int64)
    write_store(root, [halves])
    training = np.sort(rng.choice(SAMPLES, TRAINING, replace=False))
    covariates = np.column_stack([np.ones(TRAINING), rng.standard_normal((TRAINING, 3))])
    return DosageStore.open(root), training, covariates, rng.standard_normal((TRAINING, 2))


def test_products_give_the_statistics_of_the_grams(tmp_path: Path) -> None:
    store, training, covariates, targets = _problem(tmp_path / "store", 5)
    rows = np.arange(store.n_variants)
    found = compute_product_statistics(store, TrainingCodes(store, rows, training), covariates, targets, tmp_path / "products", 1, cpu_budget(), WORKSPACE)
    # one block a chromosome in both, so that both look for copies among the same records
    expected = compute_genotype_statistics(DosageStoreTileSource(store, rows), training, covariates, targets, cpu_budget(), 320, tmp_path / "grams")
    assert found.ld.block_count == expected.ld.block_count == 3
    for name in ("active_rows", "means", "scales", "block_of_reduced"):
        np.testing.assert_array_equal(getattr(found, name), getattr(expected, name))
    for name in ("kept_indices", "original_to_reduced", "signs"):
        np.testing.assert_array_equal(getattr(found.tie_map, name), getattr(expected.tie_map, name))
    copies = found.tie_map.original_to_reduced.shape[0] - found.tie_map.kept_indices.shape[0]
    assert copies > 80 and np.any(found.tie_map.signs < 0.0)
    np.testing.assert_allclose(found.ld.ld_diagonal(), expected.ld.ld_diagonal(), rtol=1e-6)  # the Grams' is float32
    for index in range(3):
        mine, theirs = found.ld.block(index), expected.ld.block(index)
        assert mine.projected_gram is None and not found.ld.has_adjacent(index)
        np.testing.assert_allclose(mine.projected_score, theirs.projected_score, atol=1e-9)
        np.testing.assert_allclose(mine.covariate_cross, theirs.covariate_cross, atol=1e-9)
    signed = store.read_codes(0, store.n_variants)[:, training].astype(np.int64) - 127

    # E (G w)_j^2 = ||G e_j||^2 over all records, and the sum over the probes varies by 2 tr G^4
    chosen = found.tie_map.kept_indices
    design = (signed[found.active_rows[chosen]] - found.means[chosen, None]) / found.scales[chosen, None]
    gram = design @ (np.eye(TRAINING) - covariates @ np.linalg.pinv(covariates)) @ design.T
    sizes = np.concatenate([found.ld.square_columns(index) for index in range(3)])
    square = gram @ gram
    assert abs(sizes.sum() - np.trace(square)) < 4.0 * np.sqrt(2.0 * np.sum(square * square) / PROBES)
    assert sum(found.ld.square_sum(index) for index in range(3)) == pytest.approx(sizes.sum())
    # each record's own estimate is its size times a chi-square of PROBES degrees over PROBES
    ratio = sizes / np.diag(square)
    assert 0.2 < ratio.min() and ratio.max() < 3.0
    store.close()


def test_the_statistics_of_some_of_the_people_are_those_they_have_alone(tmp_path: Path) -> None:
    store, training, covariates, targets = _problem(tmp_path / "store", 5)
    rows, counted = np.arange(store.n_variants), np.random.default_rng(8).random(TRAINING) < 0.6
    covariates[~counted], targets[~counted] = np.nan, np.nan  # nobody else's are read
    found = compute_product_statistics(store, TrainingCodes(store, rows, training), covariates, targets, tmp_path / "among", 1, cpu_budget(), WORKSPACE, counted)
    alone = compute_product_statistics(store, TrainingCodes(store, rows, training[counted]), covariates[counted], targets[counted], tmp_path / "alone", 1, cpu_budget(), WORKSPACE)
    assert found.sample_count == alone.sample_count == np.count_nonzero(counted)
    for name in ("active_rows", "means", "scales", "block_of_reduced"):
        np.testing.assert_array_equal(getattr(found, name), getattr(alone, name))
    for name in ("kept_indices", "original_to_reduced", "signs"):
        np.testing.assert_array_equal(getattr(found.tie_map, name), getattr(alone.tie_map, name))
    np.testing.assert_allclose(found.ld.ld_diagonal(), alone.ld.ld_diagonal(), rtol=1e-12)
    for index in range(found.ld.block_count):
        np.testing.assert_allclose(found.ld.block(index).projected_score, alone.ld.block(index).projected_score, atol=1e-9)
        np.testing.assert_allclose(found.ld.square_columns(index), alone.ld.square_columns(index), rtol=1e-9)
    store.close()


def test_a_record_that_varies_only_as_the_covariates_do_is_left_out(tmp_path: Path) -> None:
    """Every carrier is in one group and everyone in it is a carrier, so its effect and the group's can't be told apart. The birth year
    and its square are nearly one covariate beside the intercept, and no other record is lost by that."""
    rng = np.random.default_rng(23)
    codes, group = mosaic_codes(rng, TRAINING, 60), rng.random(TRAINING) < 0.1
    codes[30] = codes[31] = 127 * group
    codes[32] = 254 - 127 * group
    codes[31, np.flatnonzero(~group)[0]] = 127  # one carrier outside the group
    write_store(tmp_path / "store", [{"chr22": np.rint(codes / 127.0 * 1000.0).astype(np.int64)}])
    year = rng.integers(1930, 2000, TRAINING).astype(np.float64)
    covariates, targets = np.column_stack([np.ones(TRAINING), group, year, year**2]), rng.standard_normal((TRAINING, 2))
    store, training = DosageStore.open(tmp_path / "store"), np.arange(TRAINING)
    statistics = compute_product_statistics(store, TrainingCodes(store, np.arange(60), training), covariates, targets, tmp_path / "ld", 1, cpu_budget(), WORKSPACE)
    np.testing.assert_array_equal(statistics.active_rows, np.setdiff1d(np.flatnonzero(np.ptp(codes, axis=1)), [30, 32]))
    assert statistics.covariate_rank == 4 and statistics.ld.ld_diagonal().min() > 1e-4
    store.close()


def test_where_the_blocks_are_cut_changes_only_which_copies_are_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, training, covariates, targets = _problem(tmp_path / "store", 7)
    codes = TrainingCodes(store, np.arange(store.n_variants), training)
    whole = compute_product_statistics(store, codes, covariates, targets, tmp_path / "whole", 1, cpu_budget(), WORKSPACE)
    monkeypatch.setattr(product_statistics, "BLOCK_RECORDS", 32)
    cut = compute_product_statistics(store, codes, covariates, targets, tmp_path / "cut", 1, cpu_budget(), WORKSPACE)
    assert cut.ld.block_count == 1 + 10 + 6 and max(cut.ld.block_width(index) for index in range(17)) <= 32
    assert [index for index in range(17) if cut.ld.starts_chromosome(index)] == [0, 1, 11]
    for name in ("active_rows", "means", "scales"):
        np.testing.assert_array_equal(getattr(cut, name), getattr(whole, name))
    # a record and its far copy lie in two blocks now, so the cut pass keeps both
    first, second = whole.tie_map.kept_indices, cut.tie_map.kept_indices
    assert first.shape[0] < second.shape[0] and np.isin(first, second).all()
    scores, crosses = (
        [np.concatenate([getattr(found.ld.block(index), name) for index in range(found.ld.block_count)]) for found in (whole, cut)]
        for name in ("projected_score", "covariate_cross")
    )
    shared = np.searchsorted(second, first)
    np.testing.assert_allclose(scores[1][shared], scores[0], atol=1e-9)
    np.testing.assert_allclose(crosses[1][shared], crosses[0], atol=1e-9)
    store.close()


def test_the_same_seed_gives_the_same_statistics(tmp_path: Path) -> None:
    store, training, covariates, targets = _problem(tmp_path / "store", 6)
    first, second = (
        compute_product_statistics(
            store, TrainingCodes(store, np.arange(7, store.n_variants, 2), training), covariates, targets, tmp_path / name, 3, cpu_budget(), WORKSPACE)
        for name in ("once", "again")
    )
    for index in range(first.ld.block_count):
        np.testing.assert_array_equal(first.ld.square_columns(index), second.ld.square_columns(index))
        np.testing.assert_array_equal(first.ld.block(index).projected_score, second.ld.block(index).projected_score)
    store.close()


def test_a_copy_may_count_its_alleles_another_way() -> None:
    """Records whose standardized columns are equal or opposite: other steps between the codes, another origin, and the same with the
    alleles swapped; a record that differs in one person is none."""
    rng = np.random.default_rng(2)
    carriers = rng.random(300) < 0.1
    near = carriers.copy()
    near[np.flatnonzero(carriers)[0]] = False
    codes = np.stack([
        rng.integers(-127, 128, 300), np.where(carriers, 0, -127), np.where(carriers, 127, -127), np.where(carriers, 0, 127), np.where(carriers, 5, 4),
        np.where(near, 0, -127),
    ]).astype(np.int8)
    held = SharedCodes.of(codes)
    sums, variances = held.sums, 300 * held.squares - held.sums**2
    standardized = (codes - sums[:, None] / 300) / (np.sqrt(variances[:, None]) / 300)
    representative, sign = _copies(held, np.arange(6), sums, variances, standardized @ rng.standard_normal(300), np.full(6, 1e-9), np.ones(300, dtype=bool))
    np.testing.assert_array_equal(representative, [0, 1, 1, 1, 1, 5])
    np.testing.assert_array_equal(sign, [1, 1, 1, -1, 1, 1])
    # records that only look alike to the random column are compared and stay apart
    np.testing.assert_array_equal(_copies(held, np.arange(6), sums, variances, np.ones(6), np.zeros(6), np.ones(300, dtype=bool))[0], representative)


def test_borders_are_at_most_the_width_apart_and_never_inside_a_group() -> None:
    groups = bubble_groups(np.random.default_rng(3), 1000)
    groups[500:560] = groups[500]
    borders = _borders(groups, 40)
    assert borders[0] == 0 and borders[-1] == 1000 and np.all(np.diff(borders) > 0)
    assert np.all(groups[borders[1:-1]] != groups[borders[1:-1] - 1])
    wide = np.diff(borders) > 40
    assert wide.sum() == 1 and set(groups[borders[:-1][wide][0] : borders[1:][wide][0]]) == {groups[500]}
