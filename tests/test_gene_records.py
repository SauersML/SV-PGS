"""The genes' own records: what they sum, and that a score stays the same when their effects go to their variants."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from all_of_us.effects import variant_effects
from sv_pgs.artifact import load_model, save_model
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import CODES_PER_DOSAGE, DosageStore
from sv_pgs.draw_laws import SampledDraws
from sv_pgs.effects_by_type import ALL, effect_report
from sv_pgs.fast_scoring import SIGNED_CODE_OFFSET, ScoringModel
from sv_pgs.fit_model import fit, needed_memory
from sv_pgs.function_annotations import GENE_CHANGES
from sv_pgs.gene_records import ALL_COPIES, GENE_EFFECTS, WithGenes, gene_effects
from sv_pgs.known_genes import add_gene_columns
from tests.stores import TRAINING, trait_request, trait_store
from tests.test_function_annotations import made, records, write_inputs  # noqa: F401  (made: a fixture)
from tests.test_known_genes import known, typed  # noqa: F401  (known: a fixture)


@pytest.fixture
def store(made: dict, known: Path, tmp_path: Path) -> DosageStore:  # noqa: F811
    opened = DosageStore.open(typed(records(made["bases"]), tmp_path)[0])
    add_gene_columns(opened, known)
    return opened


def test_a_genes_record_is_the_sum_of_the_copies_that_its_variants_change(store: DosageStore, made: dict) -> None:  # noqa: F811
    rows, codes = records(made["bases"]), store.read_codes(0, store.n_variants).astype(np.int64)
    # The deletion of both genes takes part in both. The new stop isn't known without the sequence, and a doubled part has no whole copy.
    both, takes = {row for row, one in enumerate(rows) if one[6] == 2.0}, {}
    for row, one in enumerate(rows):
        if one[5] in ("copy lost", "copy added") and len(one[1]) + len(one[2]) > 2:
            for gene in ("ENSG01", "ENSG02") if row in both else (one[7].partition(".")[0],):  # the package's table has no version numbers
                takes.setdefault(f"{gene}: {ALL_COPIES[one[5] == 'copy added']}", set()).add(row)
    genes = WithGenes(store, np.zeros(store.n_variants))
    assert set(genes.names) == set(takes)
    everything = genes.read_codes(0, genes.n_variants)
    assert np.array_equal(everything[genes.store_row >= 0], codes)
    table = genes.variant_table
    for record, name in enumerate(genes.names):
        row, own = int(genes.gene_row[record]), sorted(takes[name])
        assert genes.store_row[row + 1 : row + 1 + len(genes.names)].max() >= own[0] and genes.member_row[genes.member_record == record].tolist() == own
        assert np.array_equal(everything[row], codes[own].sum(axis=0) * genes.codes_per_copy[record] // CODES_PER_DOSAGE)
        assert table.annotation_legends["gene_change"][table.annotations["gene_change"][row]] == name.partition(": ")[2]
        assert (table.sum_code[row], table.sum_code2[row]) == (everything[row].sum(dtype=np.int64), np.square(everything[row], dtype=np.int64).sum())
    assert table.annotation_legends["gene_change"][: len(GENE_CHANGES)] == GENE_CHANGES and np.all(genes.log_reliability == 0.0)
    some = np.array([3, 4, 17])
    assert np.array_equal(genes.read_codes(1, 9, some), everything[1:9, some])


def test_a_score_stays_the_same_when_the_genes_effects_go_to_their_variants(store: DosageStore, tmp_path: Path) -> None:
    genes, rng = WithGenes(store, np.zeros(store.n_variants)), np.random.default_rng(3)
    codes, alike = store.read_codes(0, store.n_variants), int(genes.member_row[0])
    people = np.flatnonzero(codes[alike] == codes[alike, 0])  # one of a gene's variants doesn't vary among those of the fit
    signed = genes.read_codes(0, genes.n_variants).astype(np.float64) - SIGNED_CODE_OFFSET
    rows = np.flatnonzero(signed[:, people].std(axis=1) > 0)
    assert alike not in genes.store_row[rows]
    means, scales, effects = signed[rows][:, people].mean(axis=1), signed[rows][:, people].std(axis=1), rng.standard_normal((rows.size, 5)).astype(np.float32)
    mean = effects.mean(axis=1, dtype=np.float64)
    law = SampledDraws(effects, mean, np.ones(rows.size), np.full(rows.size, 0.5), np.ones(rows.size), (1, 2))
    model = ScoringModel(
        store_rows=rows, signed_means=means, signed_scales=scales, coefficients=mean, posterior_draws=law, alpha=np.zeros(1), trait_type=TraitType.QUANTITATIVE,
        predictive_intercept_shift=0.0, genetic_variance=0.0, covariate_draws=np.zeros((1, 5)), covariate_spread=np.zeros((1, 1)),
    )
    found = genes.on_variants(model, int(people[0]), tmp_path / "draws")
    assert alike in found.store_rows and np.all(np.diff(found.store_rows) > 0)
    before = (signed[rows] - means[:, None]) / scales[:, None]
    after = (codes[found.store_rows].astype(np.float64) - SIGNED_CODE_OFFSET - found.signed_means[:, None]) / found.signed_scales[:, None]
    assert np.allclose(after.T @ found.coefficients, before.T @ mean, atol=1e-9)
    assert np.allclose(after.T @ np.asarray(found.posterior_draws.effects), before.T @ effects, atol=1e-4)
    assert np.allclose(found.posterior_draws.mean, found.coefficients)
    untouched = ~np.isin(found.store_rows, genes.member_row)
    assert np.all(found.posterior_draws.variance[untouched] == 1.0) and np.all(found.posterior_draws.positive[untouched] == 0.5)
    # What is a variant's own is what the fit found for its own record, and the rest comes through its genes.
    own = np.zeros(found.store_rows.size)
    own[np.searchsorted(found.store_rows, genes.store_row[rows][genes.store_row[rows] >= 0])] = mean[genes.store_row[rows] >= 0]
    through = found.posterior_draws.through_genes
    assert np.allclose(found.posterior_draws.mean - through, own) and np.all(through[untouched] == 0.0) and through[found.store_rows == alike] != 0.0
    lines = [dict(zip(GENE_EFFECTS, line, strict=True)) for line in gene_effects(["height"], [found], store)]
    changing = sorted({row for row, _gene, _copies in store.gene_copies} & set(found.store_rows.tolist()))
    assert [line["variant"] for line in lines] == store.variant_table.variant_ids(np.array(changing))
    assert all(np.isclose(line["own"] + line["through_genes"], line["effect"]) and line["genes"] for line in lines)
    among, drawn = found.posterior_draws.genes.tile(0, found.store_rows.size)
    left = np.asarray(found.posterior_draws.effects, dtype=np.float64)
    left[among] -= drawn
    own = np.zeros_like(left)
    own[np.searchsorted(found.store_rows, genes.store_row[rows][genes.store_row[rows] >= 0])] = effects[genes.store_row[rows] >= 0]
    assert np.allclose(left, own, atol=1e-5)
    kept = found.posterior_draws.subset(~untouched)
    assert np.array_equal(kept.through_genes, through[~untouched]) and np.array_equal(SampledDraws.from_arrays(kept.arrays()).through_genes, kept.through_genes)


@pytest.mark.parametrize("kind", [TraitType.QUANTITATIVE, TraitType.BINARY])
def test_a_fit_finds_what_a_genes_variants_share_and_gives_it_to_them(tmp_path: Path, kind: TraitType) -> None:
    """Eight variants take away a copy of one gene, each copy with the same effect. The model has records of the store alone, says that much of these effects comes through the gene, and predicts people
    outside the fit."""
    store, covariate, _target, _genetic = trait_store(tmp_path / "store", 5)
    taking = np.arange(20, 28)
    change = np.zeros(store.n_variants, dtype=np.uint8)
    change[taking] = GENE_CHANGES.index("copy lost")
    table = store.variant_table
    store.variant_table = replace(table, annotations=table.annotations | {"gene_change": change}, annotation_legends=table.annotation_legends | {"gene_change": GENE_CHANGES})
    store.gene_copies = [(int(row), "ENSG01", -1) for row in taking]
    copies = store.read_codes(20, 28).astype(np.float64).sum(axis=0) / CODES_PER_DOSAGE
    trait = 0.5 * copies + 0.3 * covariate + np.random.default_rng(6).normal(size=copies.size)
    training = np.arange(store.n_samples) < TRAINING
    if kind == TraitType.BINARY:
        trait = (trait > np.median(trait)).astype(np.float64)
    request = trait_request(store, covariate, trait, training, tmp_path / "work", trait_types=(kind,))
    assert needed_memory(request) is not None and request.with_genes.names == [f"ENSG01: {ALL_COPIES[0]}"]
    save_model(tmp_path / "model", fit(request))
    (scoring,) = load_model(tmp_path / "model").scoring
    law, own = scoring.posterior_draws, np.isin(scoring.store_rows, taking)
    (lines,) = effect_report([load_model(tmp_path / "model")], store, np.flatnonzero(training), {}, 10**9, 2)
    shares = {(line[2], line[4]): line[5] for line in lines if line[4].startswith("share")}
    assert 0.5 < shares[ALL, "share_through_genes"] < 1.0
    said = variant_effects(scoring, table.codes_per_unit)
    assert np.allclose(said.through_genes[own], said.through_genes[own][0], rtol=1e-5) and np.all(said.through_genes[~own] == 0.0)
    assert scoring.store_rows.max() < store.n_variants and own.sum() == taking.size
    assert np.all(law.through_genes[own] > 0.0) and np.all(law.through_genes[~own] == 0.0)
    assert np.isclose(np.ptp(law.through_genes[own] / scoring.signed_scales[own]), 0.0, atol=1e-6)  # a copy counts the same whichever variant takes it
    signed = store.read_codes(0, store.n_variants).astype(np.float64)[scoring.store_rows] - SIGNED_CODE_OFFSET
    score = ((signed - scoring.signed_means[:, None]) / scoring.signed_scales[:, None]).T @ scoring.coefficients
    assert np.corrcoef(score[~training], copies[~training])[0, 1] > 0.8
