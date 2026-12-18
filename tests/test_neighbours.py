"""A variant that new people's files lack is told by its neighbours: fully where they fix it, as a regression on them does elsewhere, and not at all where there are none."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from sv_pgs.artifact import FittedModel, predict
from sv_pgs.dosage_store import DosageStore
from sv_pgs.genotype_files import SITES_FILE, import_genotypes
from sv_pgs.neighbours import KEPT, Neighbours, learn, told_rows
from sv_pgs.other_records import carried_over
from tests.budgets import cpu_budget
from tests.test_artifact import _model
from tests.test_genotype_files import _vcf

RECORDS = 20
DELETION, FIRST, SECOND = 5, 3, 8


def _people(rng: np.random.Generator, count: int) -> np.ndarray:
    """Genotypes [records, people]: the deletion lies on the haplotypes with the first or the second marker, which never have both; the other records have nothing to do with each other."""
    kind = rng.choice(3, size=(count, 2), p=[0.6, 0.2, 0.2])
    values = rng.binomial(2, 0.3, (RECORDS, count)).astype(float)
    values[FIRST], values[SECOND], values[DELETION] = (kind == 1).sum(axis=1), (kind == 2).sum(axis=1), (kind > 0).sum(axis=1)
    return values


def _store(folder: Path, name: str, values: np.ndarray, records: np.ndarray) -> Path:
    sites = [("chr1", 1_000 + 1_000 * int(number), f"own{number}", "A" if number != DELETION else "N", "G" if number != DELETION else "<DEL>") for number in records]
    import_genotypes([_vcf(folder / f"{name}.vcf", sites, values[records], [f"{name}{person}" for person in range(values.shape[1])])], folder / name, None, 1, 1 << 30)
    return folder / name


def _on_columns(model: FittedModel, store: DosageStore) -> FittedModel:
    """The measured trait's model on every record of the ``store``, whose columns have the means and sizes they have there."""
    codes = np.array(store.read_codes(0, store.n_variants)).astype(float) - 127.0
    return replace(model, scoring=tuple(
        replace(scoring, store_rows=(rows := np.arange(scoring.store_rows.size)), signed_means=codes[rows].mean(axis=1), signed_scales=codes[rows].std(axis=1)) for scoring in model.scoring
    ))


def test_neighbours_that_fix_a_missing_deletion_leave_every_new_person_s_score_as_it_was(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    train = _store(tmp_path, "train", _people(rng, 400), np.arange(RECORDS))
    new_people, everybody, covariates = _people(rng, 60), np.arange(60), np.zeros((60, 2))
    whole, without = _store(tmp_path, "whole", new_people, np.arange(RECORDS)), _store(tmp_path, "without", new_people, np.delete(np.arange(RECORDS), DELETION))
    with DosageStore.open(train) as own, DosageStore.open(whole) as called, DosageStore.open(without) as lacking:
        model = _on_columns(_model(np.random.default_rng(4), train), own)
        neighbours = learn(own, np.arange(400), np.arange(RECORDS), 1)
        expected = predict(replace(model, provenance=carried_over(model, train / SITES_FILE, called, whole / SITES_FILE, None)[0].provenance), called, everybody, covariates, cpu_budget())
        found, said = {}, {}
        for name, kept in (("told", neighbours), ("untold", None)):
            moved, said[name] = carried_over(model, train / SITES_FILE, lacking, without / SITES_FILE, kept)
            found[name] = predict(moved, lacking, everybody, covariates, cpu_budget())
    # A correlation is kept to 1.5e-5, and the deletion's is one of up to KEPT in a sum.
    size = np.abs(expected.genetic.means).max()
    np.testing.assert_allclose(found["told"].genetic.means, expected.genetic.means, atol=1e-3 * size)
    np.testing.assert_allclose(found["told"].genetic_range, expected.genetic_range, atol=1e-2 * size)
    assert np.abs(found["untold"].genetic.means - expected.genetic.means).max() > 0.05 * size
    assert any(line.startswith("for 1 of the missing ones") for line in said["told"]) and any("Fit again" in line for line in said["untold"])


def test_what_neighbours_tell_is_the_regression_on_those_that_are_there(tmp_path: Path) -> None:
    """Records in a chain, each a noisy copy of the one before; of a missing record's neighbours one is missing as well."""
    rng, people = np.random.default_rng(5), 1_000
    alleles = np.empty((RECORDS, people, 2))
    alleles[0] = rng.random((people, 2)) < 0.4
    for record in range(1, RECORDS):
        alleles[record] = np.where(rng.random((people, 2)) < 0.15, rng.random((people, 2)) < 0.4, alleles[record - 1])
    store = _store(tmp_path, "chain", alleles.sum(axis=2), np.arange(RECORDS))
    with DosageStore.open(store) as own:
        neighbours = learn(own, np.arange(people), np.array([DELETION, 12]), 1)
    neighbours.write(tmp_path / "neighbours.npz")
    neighbours = Neighbours.read(tmp_path / "neighbours.npz")
    assert neighbours is not None and set(neighbours.beside[0, :2]) == {DELETION - 1, DELETION + 1}
    there = np.ones(RECORDS, dtype=bool)
    there[[DELETION, DELETION + 1]] = False
    beside, weights, told = neighbours.tell(np.array([2, DELETION]), there)
    assert told[0] == 0.0 and not weights[0].any()
    columns = alleles.sum(axis=2)
    columns = (columns - columns.mean(axis=1, keepdims=True)) / columns.std(axis=1, keepdims=True)
    use = weights[1] != 0.0
    ratios = np.linalg.lstsq(columns[beside[1, use]].T, columns[DELETION], rcond=None)[0]
    assert DELETION + 1 not in beside[1, use] and 1 <= use.sum() < KEPT
    np.testing.assert_allclose(weights[1, use], ratios, atol=1e-3)
    np.testing.assert_allclose(told[1], 1.0 - np.mean((columns[DELETION] - ratios @ columns[beside[1, use]]) ** 2), atol=1e-3)


def test_the_variants_that_get_neighbours_carry_the_score() -> None:
    rows, effects = np.array([2, 5, 9, 11]), np.array([0.01, -3.0, 0.0, 1.0])
    assert told_rows([rows, rows + 20], [effects, np.zeros(4)]).tolist() == [5, 11]
