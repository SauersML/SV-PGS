"""From the files to new people's scores: which allele is counted, what a unit is worth and who trains, in one fit."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from sv_pgs.artifact import load_model, write_predictions
from sv_pgs.code_arrays import code_sums
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.config import VariantClass
from sv_pgs.copy_number import allele_count_decode, copy_number_codes_per_unit, modal_copy_numbers
from sv_pgs.dosage_store import CODES_PER_DOSAGE, VARIANT_CLASSES, VariantTable, write_dosage_store
from sv_pgs.fit_model import write_model

PEOPLE, TRAINED, SILENT = 300, 240, 60
SNV, MIRRORED, ABSENT, IMPUTED, COPIES = range(5)
RECORDS = 5 + SILENT


def _genotypes(rng: np.random.Generator, trained: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every record's stored values [records, people], and the true genotype of the imputed one. The people who are held out have other frequencies, a record that
    nobody in training carries, and two records apart that are one, counted from both alleles, in training."""
    values = rng.binomial(2, rng.uniform(0.1, 0.5, RECORDS)[:, None], (RECORDS, PEOPLE)).astype(np.float64)
    values[SNV] = rng.binomial(2, np.where(trained, 0.3, 0.7))
    values[MIRRORED] = np.where(trained, 2.0 - values[SNV], rng.binomial(2, 0.5, PEOPLE))
    values[ABSENT] = np.where(trained, 0.0, rng.binomial(2, 0.5, PEOPLE))
    chances = np.rint(CODES_PER_DOSAGE * rng.beta(0.5, 0.75, (2, PEOPLE))) / CODES_PER_DOSAGE  # that each haplotype carries it
    values[IMPUTED] = chances.sum(axis=0)
    values[COPIES] = rng.choice(5, PEOPLE, p=[0.05, 0.2, 0.4, 0.25, 0.1])
    return values, (rng.random((2, PEOPLE)) < chances).sum(axis=0)


def _write_store(path: Path, values: np.ndarray, r2: float) -> None:
    codes_per_unit, value_origin = allele_count_decode(RECORDS)
    copies = values[[COPIES]].astype(np.int64)
    codes_per_unit[COPIES] = copy_number_codes_per_unit(copies.max(axis=1))[0]
    value_origin[COPIES] = -modal_copy_numbers(copies, np.ones_like(copies, dtype=bool))[0]
    codes = np.rint(values * codes_per_unit[:, None]).astype(np.uint8)
    classes, lengths, quality = np.full(RECORDS, VARIANT_CLASSES.index(VariantClass.SNV), dtype=np.uint8), np.ones(RECORDS), np.ones(RECORDS)
    classes[COPIES], lengths[COPIES], quality[IMPUTED] = VARIANT_CLASSES.index(VariantClass.COPY_NUMBER), 5000.0, r2
    names, (sum_code, sum_code2) = [f"record{record}".encode() for record in range(RECORDS)], code_sums(codes)
    table = VariantTable(
        chromosome=np.full(RECORDS, 22, dtype=np.int8), position=20_000_000 + 10_000 * np.arange(RECORDS), genetic_position_cm=0.01 * np.arange(RECORDS),
        ref_length=np.ones(RECORDS, dtype=np.int32), alt_length=np.ones(RECORDS, dtype=np.int32), variant_class=classes, codes_per_unit=codes_per_unit, value_origin=value_origin,
        group_first=np.arange(RECORDS), sum_code=sum_code, sum_code2=sum_code2, annotations={"sv_length": lengths, "quality": quality}, annotation_legends={},
        id_bytes=np.frombuffer(b"".join(names), dtype=np.uint8), id_offsets=np.cumsum([0, *map(len, names)]),
    )
    write_dosage_store(path, PEOPLE, table, [codes], codec="zstd")


def test_a_new_person_s_prediction_is_the_trait_that_the_genotypes_say_in_its_own_units(tmp_path: Path) -> None:
    """Three records act by a known amount per allele or copy, far above the noise. The prediction is compared with the trait itself, not by a correlation, so a flipped allele, another
    zero or unit of a record, people in another order and a held-out person in the fit all fail it: those have outcomes a thousand times too large."""
    rng = np.random.default_rng(11)
    trained = np.zeros(PEOPLE, dtype=bool)
    trained[rng.permutation(PEOPLE)[:TRAINED]] = True
    values, imputed_truth = _genotypes(rng, trained)
    age = rng.normal(size=PEOPLE)

    def trait(imputed: np.ndarray) -> np.ndarray:
        # Nothing tells the two records apart that are one in training, so each has half of their effect.
        one = np.where(trained, values[SNV], 0.5 * (values[SNV] + 2.0 - values[MIRRORED]))
        return 3.0 + 0.5 * age + 1.0 * one + 0.4 * imputed - 0.5 * values[COPIES]

    expected = trait(values[IMPUTED])
    outcomes = np.where(trained, trait(imputed_truth) + 0.2 * rng.normal(size=PEOPLE), 1000.0)
    _write_store(tmp_path / "store", values, float(values[IMPUTED].var() / imputed_truth.var()))
    listed = rng.permutation(PEOPLE)  # the cohort's order is not the store's
    np.savez(
        tmp_path / "cohort.npz", research_ids=np.array([f"person{person}" for person in listed]), store_columns=listed, covariates=age[listed, None], covariate_names=np.array(["age"]),
        covariate_columns=np.array([[True]]), targets=outcomes[listed, None], training=trained[listed, None], model_names=np.array(["trait"]), trait_types=np.array(["quantitative"]),
    )
    new = rng.permutation(np.flatnonzero(~trained))
    np.savez(tmp_path / "people.npz", sample_indices=new, covariates=age[new, None], covariate_names=np.array(["age"]))
    store, model, scores = (tmp_path / name for name in ("store", "model", "scores.npz"))
    assert write_model(store, tmp_path / "cohort.npz", model, detect_compute_budget()) == {}
    assert write_predictions(model, store, tmp_path / "people.npz", scores, detect_compute_budget()) == {}

    # What a record is centred on and divided by comes from the people in training alone; one that they all have alike has no effect.
    scoring = load_model(model).scoring[0]
    rows = np.asarray(scoring.store_rows)
    assert ABSENT not in rows and {SNV, MIRRORED, IMPUTED, COPIES} <= set(rows.tolist())
    own = values[SNV, trained] * CODES_PER_DOSAGE - CODES_PER_DOSAGE
    at = int(np.flatnonzero(rows == SNV)[0])
    np.testing.assert_allclose([scoring.signed_means[at], scoring.signed_scales[at]], [own.mean(), own.std()], rtol=1e-12)

    with np.load(scores) as found:
        assert found["sample_indices"].tolist() == new.tolist()
        predicted = found["linear_predictor"][:, 0]
    # The noise and the imputed record's lost part leave about a twentieth of the trait's spread. The weakest record's other allele alone would make it a half.
    assert np.sqrt(np.mean(np.square(predicted - expected[new]))) < 0.2 * expected[new].std()
