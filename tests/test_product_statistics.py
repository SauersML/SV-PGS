"""Stage 0 from products alone (``store_block_source.compute_product_statistics``) against dense algebra."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs import store_block_source, trait_data
from sv_pgs.dosage_store import DosageStore
from sv_pgs.shared_codes import SharedCodes, TrainingCodes
from sv_pgs.store_block_source import PROBES, TieGroups, TrainingSet, _copies, compute_product_statistics
from tests.budgets import cpu_budget
from tests.stage0_support import mosaic_codes
from tests.stores import statistics_of, write_store

SAMPLES, TRAINING, WORKSPACE = 500, 400, 1 << 28


def _problem(root: Path, seed: int):
    """Two chromosomes, with exact copies of both signs in each and one record far from the record it copies, and a third whose only
    record is constant. In the second, record 160 has the smallest variance there is, 161 three carriers, and 162 varies among the other
    people only."""
    rng = np.random.default_rng(seed)
    halves = {}
    for name, records in (("chr20", 1), ("chr21", 300), ("chr22", 170)):
        codes = mosaic_codes(rng, SAMPLES, records)
        codes[1::10] = codes[0::10][: codes[1::10].shape[0]]
        codes[6::10] = 254 - codes[5::10][: codes[6::10].shape[0]]
        codes[150:151] = codes[3:4]
        codes[160:163] = 0
        halves[name] = np.rint(codes / 127.0 * 1000.0).astype(np.int64)
    training = np.sort(rng.choice(SAMPLES, TRAINING, replace=False))
    halves["chr21"][160, training[0]] = 8  # one code step, the smallest variance there is
    halves["chr21"][161, training[:3]] = 1000
    halves["chr21"][162, np.setdiff1d(np.arange(SAMPLES), training)] = 1000
    write_store(root, [halves])
    covariates = np.column_stack([np.ones(TRAINING), rng.standard_normal((TRAINING, 3))])
    return DosageStore.open(root), training, covariates, rng.standard_normal((TRAINING, 2))


def _dense(store: DosageStore, training: np.ndarray, covariates: np.ndarray, targets: np.ndarray) -> SimpleNamespace:
    """Stage 0 by dense algebra on the codes, in whole numbers as far as they go: N = n S - u u' of every pair of records, a record's
    representative the first of its chromosome with N_jk^2 = N_jj N_kk."""
    signed = store.read_codes(0, store.n_variants)[:, training].astype(np.int64) - 127
    sums = signed.sum(axis=1)
    pairs = TRAINING * (signed @ signed.T) - np.outer(sums, sums)
    active = np.flatnonzero(np.diag(pairs) > 0)
    pairs = pairs[np.ix_(active, active)]
    variances = np.diag(pairs)
    chromosome = np.searchsorted(store.chromosome_starts, active, side="right") - 1
    copies = (np.square(pairs) == np.outer(variances, variances)) & (chromosome[:, None] == chromosome)
    first = np.argmax(copies, axis=1)
    kept, reduced = np.unique(first, return_inverse=True)
    means, scales = sums[active] / TRAINING, np.sqrt(variances.astype(np.float64)) / TRAINING
    design = ((signed[active[kept]] - means[kept, None]) / scales[kept, None]).T
    basis = np.linalg.qr(covariates)[0]
    projected, outcome = (values - basis @ (basis.T @ values) for values in (design, targets))
    return SimpleNamespace(
        active_rows=active, means=means, scales=scales, chromosome_starts=np.searchsorted(chromosome[kept], np.arange(3)), kept=kept,
        group=reduced, sign=np.sign(pairs[np.arange(active.shape[0]), first]),
        gram=projected.T @ projected, score=projected.T @ outcome, target_square=np.sum(np.square(outcome), axis=0),
    )


def test_products_give_the_statistics_of_dense_algebra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, training, covariates, targets = _problem(tmp_path / "store", 5)
    codes = TrainingCodes(store, np.arange(store.n_variants), training)
    found = statistics_of(store, codes, covariates, targets, 1, cpu_budget(), WORKSPACE)
    expected = _dense(store, training, covariates, targets)
    assert np.isin([161, 162, 163], expected.active_rows).tolist() == [True, True, False]  # after chr20's one record
    assert len(found.blocks()) == 3  # one a chromosome, so copies are looked for in all of it
    for name in ("active_rows", "means", "scales", "chromosome_starts"):
        np.testing.assert_array_equal(getattr(found, name), getattr(expected, name))
    for name in ("kept", "group", "sign"):
        np.testing.assert_array_equal(getattr(found.ties, name), getattr(expected, name))
    assert expected.active_rows.shape[0] - expected.kept.shape[0] > 80 and np.any(expected.sign < 0)
    np.testing.assert_allclose(found.diagonal, np.diag(expected.gram) / TRAINING, rtol=1e-10)
    np.testing.assert_array_equal(found.block_boundaries, [*expected.chromosome_starts, expected.kept.shape[0]])
    np.testing.assert_allclose(found.score, expected.score, atol=1e-9)
    np.testing.assert_allclose(found.target_square, expected.target_square, rtol=1e-10)

    # E (G w)_j^2 = ||G e_j||^2 over all records, and the sum over the probes varies by 2 tr G^4
    sizes = found.square_columns
    square = expected.gram @ expected.gram
    spread = np.sqrt(2.0 * np.sum(square * square) / PROBES)
    assert abs(sizes.sum() - np.trace(square)) < 4.0 * spread
    # each record's own estimate is its size times a chi-square of PROBES degrees over PROBES
    ratio = sizes / np.diag(square)
    assert 0.2 < ratio.min() and ratio.max() < 3.0

    # what the empirical Bayes starts from: a copy's prior variance goes to its representative, and only the squares are estimates
    offset = np.random.default_rng(32).normal(scale=0.5, size=expected.active_rows.shape[0])
    weights = np.bincount(expected.group, np.exp(offset))
    weighted = expected.gram @ (weights[:, None] * expected.gram)
    weighted_spread = np.sqrt(2.0 * np.sum(weighted * weighted) / PROBES)
    monkeypatch.setattr(trait_data, "moment_start", lambda **moments: moments)
    starts = trait_data.moment_starts(found, offset)
    assert len(starts) == targets.shape[1]
    for moments, target_square, score in zip(starts, expected.target_square, expected.score.T):
        assert abs(moments.pop("gram_square") - np.trace(square)) < 4.0 * spread
        assert abs(moments.pop("weighted_square") - np.trace(weighted)) < 4.0 * weighted_spread
        assert moments == pytest.approx(dict(
            target_square=target_square, residual_dimension=TRAINING - 4, score_square=score @ score, gram_trace=np.trace(expected.gram),
            weighted_diagonal=weights @ np.diag(expected.gram),
        ), rel=1e-6)
    store.close()


def test_the_statistics_of_some_of_the_people_are_those_they_have_alone(tmp_path: Path) -> None:
    store, training, covariates, targets = _problem(tmp_path / "store", 5)
    rows, counted = np.arange(store.n_variants), np.random.default_rng(8).random(TRAINING) < 0.6
    covariates[~counted], targets[~counted] = np.nan, np.nan  # nobody else's are read
    found = statistics_of(store, TrainingCodes(store, rows, training), covariates, targets, 1, cpu_budget(), WORKSPACE, counted)
    alone = statistics_of(store, TrainingCodes(store, rows, training[counted]), covariates[counted], targets[counted], 1, cpu_budget(), WORKSPACE)
    assert found.sample_count == alone.sample_count == np.count_nonzero(counted)
    for name in ("active_rows", "means", "scales", "block_boundaries", "chromosome_starts"):
        np.testing.assert_array_equal(getattr(found, name), getattr(alone, name))
    for name in ("kept", "group", "sign"):
        np.testing.assert_array_equal(getattr(found.ties, name), getattr(alone.ties, name))
    np.testing.assert_allclose(found.diagonal, alone.diagonal, rtol=1e-12)
    np.testing.assert_allclose(found.score, alone.score, atol=1e-9)
    np.testing.assert_allclose(found.square_columns, alone.square_columns, rtol=1e-9)
    store.close()


@pytest.mark.parametrize("workspace", [WORKSPACE, 1 << 19], ids=["side by side", "one after another"])
def test_several_sets_of_people_have_to_the_bit_what_each_has_by_itself(tmp_path: Path, workspace: int) -> None:
    """Everybody without a target, some of the people, and those of whom a record that others have doesn't vary, with fewer covariates."""
    store, training, covariates, targets = _problem(tmp_path / "store", 5)
    codes, everybody = TrainingCodes(store, np.arange(store.n_variants), training), np.ones(TRAINING, dtype=bool)
    few = np.asarray(codes.signed(np.array([161])))[0]
    sets = [
        TrainingSet(everybody, np.ones((TRAINING, 1)), np.zeros((TRAINING, 0)), 1), TrainingSet(np.random.default_rng(8).random(TRAINING) < 0.6, covariates, targets, 2),
        TrainingSet(few == np.median(few), covariates[:, :2], targets[:, :1], 3),
    ]
    assert (workspace // max(own.bytes_beside(codes) for own in sets) >= len(sets)) is (workspace == WORKSPACE)
    found = list(compute_product_statistics(store, codes, sets, cpu_budget(), workspace))
    assert len({own.active_rows.size for own in found}) > 1
    for own, together in zip(sets, found, strict=True):
        alone = statistics_of(store, codes, own.covariates, own.targets, own.seed, cpu_budget(), WORKSPACE, own.counted)
        for name in ("sample_count", "active_rows", "means", "scales", "block_boundaries", "chromosome_starts", "score", "diagonal", "square_columns", "covariate_rank", "target_square"):
            np.testing.assert_array_equal(getattr(together, name), getattr(alone, name), err_msg=name)
        for name in ("kept", "group", "sign"):
            np.testing.assert_array_equal(getattr(together.ties, name), getattr(alone.ties, name), err_msg=name)
    store.close()


def test_the_start_of_a_trait_with_missing_people_is_the_average_over_random_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    """Records in three blocks, all unrelated, so that what a record shares with those of other blocks is most of its column's size."""
    rng, people, records, share = np.random.default_rng(41), 400, 300, 0.5
    design, weights = rng.standard_normal((people, records)), rng.uniform(0.5, 1.5, records)
    gram = design.T @ design
    statistics = SimpleNamespace(
        ties=TieGroups(np.arange(records), np.arange(records), np.ones(records)), covariate_rank=1,
        target_square=np.ones(1), score=np.zeros((records, 1)), sample_count=people,
        diagonal=np.diag(gram) / people, square_columns=np.sum(np.square(gram), axis=0), block_boundaries=np.arange(0, records + 1, records // 3),
    )
    monkeypatch.setattr(trait_data, "moment_start", lambda **moments: moments)
    found, = trait_data.moment_starts(statistics, np.log(weights), np.array([int(share * people)]))
    sizes = np.zeros(records)
    for _ in range(40):
        kept = design[rng.permutation(people)[: int(share * people)]]
        sizes += np.sum(np.square(kept.T @ kept), axis=0) / 40
    assert found["gram_square"] == pytest.approx(sizes.sum(), rel=0.03)  # a block's own records alone would give a fifth less
    assert found["weighted_square"] == pytest.approx(weights @ sizes, rel=0.03)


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
    statistics = statistics_of(store, TrainingCodes(store, np.arange(60), training), covariates, targets, 1, cpu_budget(), WORKSPACE)
    np.testing.assert_array_equal(statistics.active_rows, np.setdiff1d(np.flatnonzero(np.ptp(codes, axis=1)), [30, 32]))
    assert statistics.covariate_rank == 4 and statistics.diagonal.min() > 1e-4
    store.close()


def test_where_the_blocks_are_cut_changes_only_which_copies_are_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, training, covariates, targets = _problem(tmp_path / "store", 7)
    codes = TrainingCodes(store, np.arange(store.n_variants), training)
    whole = statistics_of(store, codes, covariates, targets, 1, cpu_budget(), WORKSPACE)
    monkeypatch.setattr(store_block_source, "BLOCK_RECORDS", 32)
    cut = statistics_of(store, codes, covariates, targets, 1, cpu_budget(), WORKSPACE)
    assert len(cut.blocks()) == 1 + 10 + 6 and np.diff(cut.block_boundaries).max() <= 32
    np.testing.assert_array_equal(cut.chromosome_starts, cut.block_boundaries[[0, 1, 11]])
    for name in ("active_rows", "means", "scales"):
        np.testing.assert_array_equal(getattr(cut, name), getattr(whole, name))
    # a record and its far copy lie in two blocks now, so the cut pass keeps both
    first, second = whole.ties.kept, cut.ties.kept
    assert first.shape[0] < second.shape[0] and np.isin(first, second).all()
    shared = np.searchsorted(second, first)
    np.testing.assert_allclose(cut.score[shared], whole.score, atol=1e-9)
    store.close()


def test_covariates_that_lose_rank_on_the_training_set_project_onto_their_column_space(tmp_path: Path) -> None:
    """As a disease of one sex does to the covariates every trait shares: its indicator of the sex is the constant, and what goes with the
    other sex is zero."""
    store, training, covariates, targets = _problem(tmp_path / "store", 5)
    codes = TrainingCodes(store, np.arange(store.n_variants), training)
    basis = statistics_of(store, codes, covariates, targets, 1, cpu_budget(), WORKSPACE)
    restricted = np.column_stack([covariates, np.ones(TRAINING), np.zeros(TRAINING)])
    found = statistics_of(store, codes, restricted, targets, 1, cpu_budget(), WORKSPACE)
    assert found.covariate_rank == basis.covariate_rank == 4
    np.testing.assert_allclose(found.score, basis.score, atol=1e-9)
    np.testing.assert_allclose(found.diagonal, basis.diagonal, rtol=1e-10)
    store.close()


def test_a_target_has_the_same_statistics_to_the_bit_whichever_stand_beside_it(tmp_path: Path) -> None:
    store, training, covariates, _targets = _problem(tmp_path / "store", 6)
    targets = np.random.default_rng(7).standard_normal((TRAINING, 5))

    def statistics(own: list[int]):
        return statistics_of(store, TrainingCodes(store, np.arange(store.n_variants), training), covariates, targets[:, own], 3, cpu_budget(), WORKSPACE)

    together, turned = statistics([0, 1, 2, 3, 4]), statistics([4, 2, 0])
    for beside, places in ((together, range(5)), (turned, (4, 2, 0))):
        for place, target in enumerate(places):
            alone = statistics([target])
            np.testing.assert_array_equal(beside.score[:, [place]], alone.score)
            assert beside.target_square[place] == alone.target_square[0]
            np.testing.assert_array_equal(beside.square_columns, alone.square_columns)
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
    groups = np.repeat(np.arange(1000), np.random.default_rng(3).integers(1, 5, 1000))[:1000]
    groups[500:560] = groups[500]
    borders = store_block_source._borders(groups, 40)
    assert borders[0] == 0 and borders[-1] == 1000 and np.all(np.diff(borders) > 0)
    assert np.all(groups[borders[1:-1]] != groups[borders[1:-1] - 1])
    wide = np.diff(borders) > 40
    assert wide.sum() == 1 and set(groups[borders[:-1][wide][0] : borders[1:][wide][0]]) == {groups[500]}
