"""The other methods beside an All of Us run read its store, rows and covariates as the fit and the report do."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from all_of_us.held_out import partial_r2
from benchmarks import methods
from benchmarks.bench_real import aou_rivals
from sv_pgs.config import TraitType
from tests.stores import SAMPLES, trait_store


def _cohort(generator: np.random.Generator, held_out_count: int) -> SimpleNamespace:
    """A one-trait cohort over every store column in shuffled order, two structure covariates and one of the trait's own
    beside another trait's, and one model whose last ``held_out_count`` rows are held out."""
    held_out = np.zeros((SAMPLES, 1), dtype=bool)
    held_out[-held_out_count:] = True
    return SimpleNamespace(
        store_columns=generator.permutation(SAMPLES), covariates=generator.normal(size=(SAMPLES, 4)), covariate_columns=np.array([[True, True, True, False]]),
        targets=generator.normal(size=(SAMPLES, 1)), training=~held_out, held_out=held_out, trait_names=("trait",), families=np.arange(SAMPLES) // 2,
        all_rows_model=lambda trait: 0,
    )


def _two_folds(generator: np.random.Generator) -> SimpleNamespace:
    """The same with two folds and a model of all rows, which holds nobody out."""
    cohort = _cohort(generator, 100)
    cohort.held_out = np.zeros((SAMPLES, 3), dtype=bool)
    cohort.held_out[: SAMPLES // 2, 0] = cohort.held_out[SAMPLES // 2 :, 1] = True
    cohort.training = ~cohort.held_out
    cohort.trait_models, cohort.all_rows_model = lambda trait: np.arange(3), lambda trait: 2
    return cohort


def _means(train: aou_rivals.StoreView) -> np.ndarray:
    return train.codes(np.arange(train.records.size)).astype(np.float64).mean(axis=1) / 127.0


def _fits(monkeypatch: pytest.MonkeyPatch, effects: np.ndarray) -> None:
    """LDpred2 with these effects."""
    monkeypatch.setattr(aou_rivals, "fold_effects", lambda train, tuning, wanted, cores: (_means(train), {"ldpred2": (["auto"], effects[:, None])}))


def _no_fit(monkeypatch: pytest.MonkeyPatch, why: str) -> None:
    monkeypatch.setattr(aou_rivals, "fold_effects", lambda *arguments: pytest.fail(why))


def test_the_view_reads_its_records_over_its_columns_and_offsets_each_chromosome(tmp_path: Path) -> None:
    store = trait_store(tmp_path / "store", 3)[0]
    records = np.r_[np.arange(5, 40), np.arange(41, 60, 3), np.arange(175, 200)]
    columns = np.sort(np.random.default_rng(1).choice(SAMPLES, size=120, replace=False))
    view = aou_rivals.StoreView(store, records, columns, np.zeros((120, 1)), np.zeros(120))
    rows = np.r_[2, 3, np.arange(30, 50)]
    np.testing.assert_array_equal(view.codes(rows), store.read_codes(0, store.n_variants)[records[rows]][:, columns])
    assert np.all(np.diff(view.centimorgans) > 0.0)
    chromosome = np.asarray(store.variant_table.chromosome)[records]
    second = chromosome != chromosome[0]
    assert view.centimorgans[second].min() - view.centimorgans[~second].max() > methods.CHROMOSOME_SPACING_CM / 2


def test_the_codes_are_the_stores_whatever_is_read_in_one_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = trait_store(tmp_path / "store", 3)[0]
    dense = store.read_codes(0, store.n_variants)
    records = np.r_[np.arange(3, 40), np.arange(41, 120, 7), np.arange(150, 300, 2)]
    columns = np.sort(np.random.default_rng(5).choice(SAMPLES, 90, replace=False))
    for gap, span in ((1, 4096), (64, 4096), (64, 5)):
        monkeypatch.setattr(aou_rivals, "MERGE_GAP", gap)
        monkeypatch.setattr(aou_rivals, "MAX_SPAN", span)
        np.testing.assert_array_equal(aou_rivals.read_codes(store, records, columns, threads=3), dense[records][:, columns])


def test_a_trait_view_pairs_each_store_column_with_its_row(tmp_path: Path) -> None:
    store = trait_store(tmp_path / "store", 3)[0]
    cohort = _cohort(np.random.default_rng(2), 60)
    view = aou_rivals.cohort_view(store, np.arange(10), cohort, cohort.held_out[:, 0], 0)
    assert np.all(np.diff(view.columns) > 0)
    rows = np.flatnonzero(cohort.held_out[:, 0])
    order = np.argsort(cohort.store_columns[rows])
    np.testing.assert_array_equal(view.columns, cohort.store_columns[rows][order])
    np.testing.assert_array_equal(view.phenotype, cohort.targets[rows, 0][order])
    np.testing.assert_array_equal(view.covariates, cohort.covariates[rows][order][:, :3])


def test_the_held_out_score_and_its_partial_r2_are_the_dense_ones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = trait_store(tmp_path / "store", 3)[0]
    generator = np.random.default_rng(4)
    cohort = _cohort(generator, 100)
    records = np.r_[np.arange(0, 50), np.arange(150, 260)]
    effects = generator.normal(size=records.size)
    monkeypatch.setattr(methods, "CHUNK", 64)
    _fits(monkeypatch, effects)
    [result], rows, scores = aou_rivals.trait_scores(store, records, cohort, 0)
    dosage = store.read_codes(0, store.n_variants)[records].astype(np.float64).T / 127.0
    training, held_out = np.flatnonzero(cohort.training[:, 0]), np.flatnonzero(cohort.held_out[:, 0])
    score = (dosage[cohort.store_columns[held_out]] - dosage[cohort.store_columns[training]].mean(axis=0)) @ effects
    expected = partial_r2(cohort.targets[held_out, 0], score, cohort.covariates[held_out][:, :3])
    assert result == {"trait": "trait", "held_out_rows": 100, "variants": records.size, "pgs_partial_r2": pytest.approx(expected, rel=1e-9)}
    # Each held-out person's own score, by cohort row.
    assert sorted(rows.tolist()) == held_out.tolist()
    np.testing.assert_allclose(scores[np.argsort(rows), 0], score, rtol=1e-9)


@pytest.mark.parametrize("count", [0, 1, 20])
def test_empty_or_suppressed_evaluation_fits_and_shows_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int) -> None:
    store = trait_store(tmp_path / "store", 3)[0]
    cohort = _cohort(np.random.default_rng(5), max(count, 1))
    if count == 0:
        cohort.held_out[:], cohort.training[:] = False, True
    _no_fit(monkeypatch, "an empty or suppressed held-out cell must not start a fit")
    [result], rows, scores = aou_rivals.trait_scores(store, np.arange(30), cohort, 0)
    assert result["held_out_rows"] == (0 if count == 0 else "<21") and result["pgs_partial_r2"] is None
    assert rows.shape == (0,) and scores.shape == (0, 1)


def test_a_diseases_row_uses_the_workspace_case_suppression(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = trait_store(tmp_path / "store", 3)[0]
    cohort = _cohort(np.random.default_rng(5), 100)
    cohort.trait_types = (TraitType.BINARY,)
    cohort.targets[:] = 0.0
    cohort.targets[-20:] = 1.0
    _no_fit(monkeypatch, "suppressed cell")
    [result], rows, _scores = aou_rivals.trait_scores(store, np.arange(30), cohort, 0)
    assert result["held_out_rows"] == 100 and result["cases"] == "suppressed" and result["pgs_partial_r2"] is None and rows.shape == (0,)
    # 40 cases and 60 controls are both shown.
    cohort.targets[-40:] = 1.0
    _fits(monkeypatch, np.ones(30))
    [result], rows, _scores = aou_rivals.trait_scores(store, np.arange(30), cohort, 0)
    assert result["cases"] == "40" and result["pgs_partial_r2"] is not None and sorted(rows.tolist()) == np.flatnonzero(cohort.held_out[:, 0]).tolist()


def test_each_fold_trains_on_its_own_rows_and_the_folds_are_weighted_by_their_people(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = trait_store(tmp_path / "store", 3)[0]
    cohort, records, trained = _two_folds(np.random.default_rng(6)), np.arange(30), []
    effects = np.linspace(-1.0, 1.0, records.size)

    def fit(train, tuning, wanted, cores):
        trained.append(train.columns.copy())
        return _means(train), {"ldpred2": (["auto"], effects[:, None])}

    monkeypatch.setattr(aou_rivals, "fold_effects", fit)
    [result], rows, scores = aou_rivals.trait_scores(store, records, cohort, 0)
    by_row, values = dict(zip(rows.tolist(), scores[:, 0])), []
    for model in (0, 1):
        np.testing.assert_array_equal(trained[model], np.sort(cohort.store_columns[cohort.training[:, model]]))
        train, test = (aou_rivals.cohort_view(store, records, cohort, mask[:, model], 0) for mask in (cohort.training, cohort.held_out))
        score = (test.codes(records).astype(np.float64).T / 127.0 - _means(train)) @ effects
        values.append((test.columns.size, partial_r2(test.phenotype, score, test.covariates)))
        # Each held-out person's score is the one of the model that left them out.
        np.testing.assert_allclose([by_row[row] for row in aou_rivals.cohort_rows(cohort, cohort.held_out[:, model]).tolist()], score, rtol=1e-9)
    assert len(trained) == 2 and result["held_out_rows"] == SAMPLES and sorted(by_row) == list(range(SAMPLES))
    assert result["pgs_partial_r2"] == pytest.approx(sum(count * value for count, value in values) / sum(count for count, _ in values), rel=1e-9)


def test_a_fold_kept_as_it_ends_is_not_fitted_again_after_a_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A task stopped after one fold's fit, started again, fits only the other fold and writes the line and held-out
    scores an uninterrupted pass writes; a kept fold of other code or steps, or one damaged on the disk, is fitted again."""
    store = trait_store(tmp_path / "store", 3)[0]
    cohort, records, fitted = _two_folds(np.random.default_rng(7)), np.arange(30), []

    def fits(stop=None):
        def fit(train, tuning, wanted, cores):
            if len(fitted) == stop:
                raise RuntimeError("preempted fit")
            fitted.append(train.columns.copy())
            return _means(train), {"ldpred2": (["auto"], (np.linspace(-1.0, 1.0, records.size) * (1 + len(fitted) % 2))[:, None])}

        monkeypatch.setattr(aou_rivals, "fold_effects", fit)

    def run(units=None):
        return aou_rivals.trait_scores(store, records, cohort, 0, units=units)

    fits()
    expected = run()
    units = aou_rivals.FoldUnits(tmp_path / "units", {"steps": {"cohort": "a"}, "code": "b"})
    fitted.clear()
    fits(stop=1)
    with pytest.raises(RuntimeError, match="preempted fit"):
        run(units)
    assert len(list((tmp_path / "units").glob("*.npz"))) == 1 and not list((tmp_path / "units").glob(".*"))
    # The restart fits the second fold only, as the uninterrupted pass's second fit (the stub's effects say which).
    fitted[:] = [None]
    fits()
    resumed = run(units)
    assert len(fitted) == 2 and np.array_equal(fitted[1], np.sort(cohort.store_columns[cohort.training[:, 1]]))
    assert resumed[0] == expected[0] and np.array_equal(resumed[1], expected[1]) and np.array_equal(resumed[2], expected[2])
    # Every fold is kept now: nothing is fitted again. Another step key (or code) is another fit.
    _no_fit(monkeypatch, "fitted again")
    again = run(units)
    assert again[0] == expected[0] and np.array_equal(again[2], expected[2])
    with pytest.raises(pytest.fail.Exception, match="fitted again"):
        run(aou_rivals.FoldUnits(tmp_path / "units", {"steps": {"cohort": "c"}, "code": "b"}))
    # A kept fold cut short on the disk (no ZIP directory left) is fitted again, not fatal.
    damaged = sorted((tmp_path / "units").glob("*.npz"))[0]
    damaged.write_bytes(damaged.read_bytes()[: damaged.stat().st_size // 2])
    fitted.clear()
    fits()
    run(units)
    assert len(fitted) == 1


def test_a_setting_is_chosen_in_the_training_people_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = trait_store(tmp_path / "store", 3)[0]
    cohort, records = _cohort(np.random.default_rng(8), 100), np.arange(30)
    dosage = store.read_codes(0, store.n_variants)[records].astype(np.float64).T / 127.0
    own = np.zeros((records.size, 3))
    own[4, 0], own[9, 1], own[9, 2] = 1.0, 1.0, -1.0
    held_out = cohort.held_out[:, 0]
    # Record 9 carries the trait in the training people, record 4 in the held-out ones.
    cohort.targets[:, 0] = np.where(held_out, dosage[cohort.store_columns, 4], dosage[cohort.store_columns, 9]) + 0.1 * cohort.targets[:, 0]
    sliced = []

    def fit(train, tuning, wanted, cores):
        sliced.append(tuning)
        return _means(train), {"ct": (["a", "b", "against"], own), "ldpred2": (["auto"], own[:, :1])}

    monkeypatch.setattr(aou_rivals, "fold_effects", fit)
    (ldpred2, ct), rows, scores = aou_rivals.trait_scores(store, records, cohort, 0, ("ldpred2", "ct"))
    assert ct["settings"] == ["b"] and "settings" not in ldpred2 and scores.shape == (100, 2)
    assert ldpred2["pgs_partial_r2"] > ct["pgs_partial_r2"]
    families = cohort.families[aou_rivals.cohort_rows(cohort, ~held_out)]
    assert 0 < sliced[0].mean() < 0.5 and not set(families[sliced[0]]) & set(families[~sliced[0]])


def test_the_tuning_slice_takes_whole_families_and_is_fixed_by_its_seed() -> None:
    families = np.repeat(np.arange(5000), np.random.default_rng(4).integers(1, 4, 5000))
    tuning = aou_rivals.tuning_slice(families, [1, 7])
    share = np.bincount(families, tuning) / np.bincount(families)
    assert set(share) == {0.0, 1.0} and 0.18 < share.mean() < 0.22
    np.testing.assert_array_equal(aou_rivals.tuning_slice(families, [1, 7]), tuning)
    assert not np.array_equal(aou_rivals.tuning_slice(families, [2, 7]), tuning)


def _linked(records: int, people: int) -> SimpleNamespace:
    """Correlated dosages (most records a noisy copy of the one before), two covariates and a target on ten of the records."""
    generator = np.random.default_rng(3)
    dosages = generator.uniform(0, 2, (records, people))
    for row in range(1, records):
        if generator.random() < 0.8:
            dosages[row] = np.clip(dosages[row - 1] + generator.normal(0, 0.5, people), 0, 2)
    codes, covariates = np.rint(dosages * 127).astype(np.uint8), generator.normal(size=(people, 2))
    phenotype = codes[generator.choice(records, 10, replace=False)].sum(axis=0) / 127.0 + covariates[:, 0] + generator.normal(0, 2, people)
    return SimpleNamespace(records=np.arange(records), centimorgans=0.1 * np.arange(records) + np.repeat([0.0, 1e4], records // 2), covariates=covariates,
                           phenotype=phenotype, all_codes=codes, codes=lambda rows: codes[rows])


def test_the_methods_get_everybodys_correlations_and_the_tuned_ones_the_others_gwas(monkeypatch: pytest.MonkeyPatch) -> None:
    train, tuning = _linked(200, 150), np.arange(150) % 5 == 0
    train.all_codes[40] = 30  # the same for everybody: no effect, and no correlation
    seen = {}

    def session(method, folder, cores, threads):
        seen[method] = np.fromfile(folder / "sumstats.bin", dtype="<f8").reshape(-1, 2), float((folder / "meta.txt").read_text().split()[1])
        seen["band"] = np.fromfile(folder / "ld_values.bin", dtype="<f4")
        if method == "lassosum2":
            (folder / "grid.tsv").write_text("lambda\tdelta\n0.012345678\t0.001\n0.5\t1\n")
        np.arange(200.0 * (2 if method == "lassosum2" else 1)).tofile(folder / "beta.bin")

    monkeypatch.setattr(methods, "CHUNK", 32)
    monkeypatch.setattr(methods, "run_r", session)
    means, found = aou_rivals.fold_effects(train, tuning, ("ldpred2", "lassosum2", "ct"), 1)
    np.testing.assert_allclose(means, train.all_codes.mean(axis=1) / 127.0, rtol=1e-6)
    whole = np.setdiff1d(np.arange(200), [40])
    for method, people in (("ldpred2", np.ones(150, dtype=bool)), ("lassosum2", ~tuning)):
        statistics, count = seen[method]
        _, effects, errors, _ = methods.Marginal(lambda rows: train.all_codes[rows][:, people], train.covariates[people], train.phenotype[people])(whole)
        assert count == people.sum() and statistics[40].tolist() == [0.0, 1.0]
        np.testing.assert_allclose(statistics[whole], np.column_stack([effects, errors]), rtol=1e-5, atol=2e-6)  # an effect can be near zero
    lo, hi = methods.windows(train.centimorgans)
    band = np.split(seen["band"], np.cumsum(hi - lo)[:-1])
    np.testing.assert_array_equal(band[40], (np.arange(lo[40], hi[40]) == 40).astype(np.float32))
    assert found["ldpred2"][0] == ["auto"] and found["lassosum2"][0] == ["delta=0.001 lambda=0.01235", "delta=1 lambda=0.5"]
    np.testing.assert_array_equal(found["lassosum2"][1], np.arange(400.0).reshape(2, 200).T)

    # Clumping leaves no correlated pair, and every other record gave way to a better one.
    labels, effects = found["ct"]
    statistics = seen["lassosum2"][0]
    strength, index = np.abs(statistics[:, 0] / statistics[:, 1]), effects[:, -1] != 0
    for record in whole:
        near = np.arange(lo[record], hi[record])
        linked = near[(band[record].astype(np.float64) ** 2 > aou_rivals.CLUMP_R2) & (near != record)]
        assert not index[linked].any() if index[record] else np.any(index[linked] & (strength[linked] > strength[record]))
    np.testing.assert_allclose(effects[index, -1], statistics[index, 0])
    assert len(labels) == effects.shape[1] and np.all(np.diff(np.count_nonzero(effects, axis=0)) >= 0)


def test_the_best_setting_agrees_with_the_target_and_has_finite_scores() -> None:
    generator = np.random.default_rng(6)
    target, covariates = generator.normal(size=300), generator.normal(size=(300, 2))
    scores = np.column_stack([generator.normal(size=300) + weight * target for weight in (0.1, 0.5, 0.0, 0.3)])
    scores[:, 2] = np.nan
    assert aou_rivals.best_setting(scores, target, covariates) == 1
    scores[:, 1] *= -1.0
    assert aou_rivals.best_setting(scores, target, covariates) == 3
