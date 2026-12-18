"""A variant that new people's files lack is told by its neighbours: fully where they fix it, as a regression on them does elsewhere, and not at all where there are none."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from sv_pgs.artifact import FittedModel, predict
from sv_pgs.dosage_store import DosageStore
from sv_pgs.genotype_files import SITES_FILE, import_genotypes
from sv_pgs.neighbours import GAUGES, KEPT, Neighbours, gauge_rows, learn, told_rows
from sv_pgs.other_records import Found, _drawn_together, carried_over, further_off, moved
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
        neighbours = learn(own, np.arange(400), np.array([DELETION]), 1)
        expected = predict(replace(model, provenance=carried_over(model, train / SITES_FILE, called, whole / SITES_FILE, None)[0].provenance), called, everybody, covariates, cpu_budget())
        found, said = {}, {}
        for name, kept in (("told", neighbours), ("untold", None)):
            moved, said[name] = carried_over(model, train / SITES_FILE, lacking, without / SITES_FILE, kept)
            found[name] = predict(moved, lacking, everybody, covariates, cpu_budget())
    # A correlation is kept to 1.5e-5, and the deletion's is one of up to KEPT in a sum.
    size = np.abs(expected.genetic.means).max()
    np.testing.assert_allclose(found["told"].genetic.means, expected.genetic.means, atol=1e-3 * size)
    np.testing.assert_allclose(found["told"].genetic_range, expected.genetic_range, atol=1e-2 * size)
    # Without them somebody is off by more than ten times what is allowed above.
    assert np.abs(found["untold"].genetic.means - expected.genetic.means).max() > 1e-2 * size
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


def _pairs(rng: np.random.Generator, linked: np.ndarray) -> np.ndarray:
    """Genotypes [records, people] of pairs, each a marker and a variant that has the marker's allele on the part ``linked`` of a person's chromosomes, and on the others one of its own, as common as the marker's."""
    markers, own = rng.random((2, 80, linked.size, 2)) < 0.3
    return np.stack([markers, np.where(rng.random(own.shape) < linked[:, None], markers, own)], axis=1).reshape(160, linked.size, 2).sum(axis=2).astype(float)


def test_rare_variants_that_share_a_carrier_by_accident_are_no_neighbours(tmp_path: Path) -> None:
    """300 variants with 2 to 6 carriers among 1,000 people have nothing to do with each other, but most of them share a carrier with one of the others. Only the last two are really linked: both have the same three carriers."""
    rng, values = np.random.default_rng(12), np.zeros((300, 1_000))
    for record, carriers in enumerate(rng.integers(2, 7, 300)):
        values[record, rng.choice(1_000, carriers, replace=False)] = 1.0
    values[298:] = 0.0
    values[298:, [5, 17, 400]] = 1.0
    store = _store(tmp_path, "rare", values, np.arange(300))
    shared = values[:298] @ values[:298].T - np.diag(values[:298].sum(axis=1))
    with DosageStore.open(store) as own:
        neighbours = learn(own, np.arange(1_000), np.arange(300), 1)
    assert np.mean(shared.max(axis=1) > 0) > 0.9
    # Counted in 1,490 such variants: .97 of them share a carrier with another, and .04 share more than is an accident by the rule.
    assert np.mean(neighbours.beside[:298, 0] >= 0) < 0.1
    assert neighbours.beside[298, 0] == 299 and neighbours.beside[299, 0] == 298


def test_the_range_is_as_wide_as_neighbours_are_off_in_each_person(tmp_path: Path) -> None:
    """In half of the new people the pairs are linked as in the fit's, in the others hardly. Every second variant is missing, and every third record is there turned round."""
    rng, home = np.random.default_rng(8), np.arange(400) < 200
    values = _pairs(rng, np.where(home, 0.95, 0.4))
    records = np.arange(160)
    kept, turned = records[records % 4 != 1], records % 3 == 0
    train = _store(tmp_path, "train", _pairs(rng, np.full(1_000, 0.95)), records)
    new = _store(tmp_path, "new", np.where(turned[:, None], 2.0 - values, values), kept)
    row = np.full(160, -1)
    row[kept] = np.arange(kept.size)
    found = Found(row, turned & (row >= 0), np.zeros(160, dtype=np.int8), np.zeros(160, dtype=bool), np.ones(160))
    with DosageStore.open(train) as own, DosageStore.open(new) as others:
        codes = np.array(own.read_codes(0, 160)).astype(float) - 127.0
        means, scales = codes.mean(axis=1), codes.std(axis=1)
        neighbours = learn(own, np.arange(1_000), records, 1)
        further = further_off(neighbours, found, means, scales, others)
        model = _model(np.random.default_rng(4), train).scoring[0]
        rows = model.store_rows
        scoring, _lost = moved(replace(model, signed_means=means[rows], signed_scales=scales[rows]), found, np.zeros(160), neighbours, further.untold)
    lacking = np.flatnonzero(row < 0)
    beside, weights, told = neighbours.tell(lacking, row >= 0)
    # A copy is 127 codes in these files.
    columns = (127.0 * values - 127.0 - means[:, None]) / scales[:, None]
    off = np.square(columns[lacking] - np.einsum("vk,vkp->vp", weights, columns[beside])).mean(axis=0)
    kinds = np.array([(1.0 - told).mean(), told.mean()])
    claimed, whole = kinds[0] + kinds @ further.untold, 1.0 + kinds @ further.whole
    assert further.measured >= 80 and scoring.strays is not None
    np.testing.assert_allclose(whole.mean(), np.square(columns[lacking]).mean(), rtol=0.1)
    # From 40 pairs one person's own excess is known to about half of what is open at home, and it is never below 0.
    for people, within in ((home, 0.5), (~home, 0.15)):
        np.testing.assert_allclose(claimed[people].mean(), off[people].mean(), rtol=within)
    assert off[~home].mean() > 5.0 * (1.0 - told).mean()
    assert scoring.strays[~home].mean() > 5.0 * scoring.strays[home].mean()


def test_a_new_carrier_of_a_record_that_hardly_varied_decides_nothing(tmp_path: Path) -> None:
    """Everybody is linked as the fit's people are. 40 more variants have one carrier each among the fit's 1,000 people, and three of them one among the new ones. Such a copy is 32 standard deviations, and says nothing about linkage."""
    rng, records = np.random.default_rng(10), np.arange(200)
    rare, few = np.zeros((40, 1_000)), np.zeros((40, 100))
    rare[np.arange(40), np.arange(40)], few[np.arange(3), np.arange(3)] = 1.0, 1.0
    kept = records[1:]
    train = _store(tmp_path, "train", np.concatenate([_pairs(rng, np.full(1_000, 0.95)), rare]), records)
    new = _store(tmp_path, "new", np.concatenate([_pairs(rng, np.full(100, 0.95)), few]), kept)
    found = Found(np.concatenate([[-1], np.arange(kept.size)]), np.zeros(200, dtype=bool), np.zeros(200, dtype=np.int8), np.zeros(200, dtype=bool), np.ones(200))
    with DosageStore.open(train) as own, DosageStore.open(new) as others:
        codes = np.array(own.read_codes(0, 200)).astype(float) - 127.0
        further = further_off(learn(own, np.arange(1_000), records, 1), found, codes.mean(axis=1), codes.std(axis=1), others)
    # Were all 40 counted like the others, one such copy, 1,000 variances, would make about 1,000 / 40 of the first number.
    assert further.untold[0].max() < 3.0 and further.untold[1].max() < 0.5


def test_chance_makes_nobody_s_range_wider_and_a_real_difference_does() -> None:
    """400 variants, told from hardly to nearly fully, in 1,000 people of whom all are alike, or 100 differ by 1 in both numbers. Chance alone would spread one person's number by 0.3 in the first case and 0.1 in the second."""
    rng, told, half = np.random.default_rng(9), np.linspace(0.05, 0.95, 400), np.arange(400) % 2
    kinds, strangers = np.stack([1.0 - told, told]), np.arange(1_000) < 100

    def found(own: np.ndarray, chance: float) -> np.ndarray:
        seen = own + rng.normal(0.0, chance, (400, own.size))
        parts = [kinds[:, half == number] for number in range(2)]
        return _drawn_together(np.stack([part @ part.T for part in parts]), np.stack([part @ seen[half == number] for number, part in enumerate(parts)]))

    assert found(np.zeros(1_000), 3.0).std(axis=1).max() < 0.1
    assert found(np.zeros(1), 3.0).shape == (2, 1)
    apart = found(strangers.astype(float), 1.0)
    np.testing.assert_allclose(apart[:, strangers].mean(axis=1), 1.0, atol=0.05)
    np.testing.assert_allclose(apart[:, ~strangers].mean(axis=1), 0.0, atol=0.05)


def test_variants_to_measure_on_are_those_that_the_scores_depend_on() -> None:
    rows, sizes = np.arange(10, 5_010), np.where(np.arange(5_000) % 2, 1.0, 0.0)
    chosen = gauge_rows([rows, np.array([3])], [sizes, np.array([1.0])], 1)
    assert chosen.size == GAUGES and 3 in chosen and np.all(np.diff(chosen) > 0) and np.all(chosen[1:] % 2 == 1)
    assert not gauge_rows([rows], [np.zeros(5_000)], 1).size


def test_the_variants_that_get_neighbours_carry_the_score() -> None:
    rows, effects = np.array([2, 5, 9, 11]), np.array([0.01, -3.0, 0.0, 1.0])
    assert told_rows([rows, rows + 20], [effects, np.zeros(4)]).tolist() == [5, 11]
