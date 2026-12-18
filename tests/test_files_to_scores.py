"""From the files to new people's scores: which allele is counted, what a unit is worth and who trains, in one fit; and for people whose own files say it otherwise."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from sv_pgs.artifact import load_model, predict, write_predictions
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.dosage_store import CODES_PER_DOSAGE, DosageStore
from sv_pgs.fit_model import write_model
from sv_pgs.genotype_files import SITES_FILE, import_genotypes
from sv_pgs.other_records import carried_over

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


ALLELES = {SNV: ("A", "G"), MIRRORED: ("A", "C"), IMPUTED: ("N", "<DEL>"), COPIES: ("N", "<CNV>")}


def _import(store: Path, values: np.ndarray, people: list[str], r2: float | None, records: list[int], turned: tuple[int, ...] = ()) -> None:
    """The store of a VCF with these ``records``, those ``turned`` with REF and ALT the other way round. With ``r2`` the imputed one has its dosages and says how well it is imputed;
    without, everything is a call."""
    lines = [
        "##fileformat=VCFv4.2", "##contig=<ID=chr22>", *(f'##INFO=<ID={name},Number=1,Type={kind},Description="{name}">' for name, kind in (("SVTYPE", "String"), ("SVLEN", "Integer"), ("END", "Integer"), ("DR2", "Float"))),
        *(f'##FORMAT=<ID={name},Number=1,Type={kind},Description="{name}">' for name, kind in (("GT", "String"), ("DS", "Float"), ("CN", "Integer"))),
        "\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", *people]),
    ]
    for record in records:
        (ref, alt), own, position = ALLELES.get(record, ("T", "C")), values[record], 20_000_000 + 10_000 * record
        if record in turned:
            ref, alt, own = alt, ref, 2.0 - own
        facts = {IMPUTED: f"SVTYPE=DEL;SVLEN=-900;END={position + 900}", COPIES: f"SVTYPE=CNV;SVLEN=5000;END={position + 5000}"}.get(record, ".")
        if record == COPIES:
            form, shown = "CN", [f"{value:.0f}" for value in own]
        elif record == IMPUTED and r2 is not None:
            facts, form, shown = f"{facts};DR2={r2}", "DS", [f"{value:.4f}" for value in own]
        else:
            form, shown = "GT", [("0/0", "0/1", "1/1")[int(value)] for value in own]
        lines.append("\t".join(["chr22", str(position), f"record{record}", ref, alt, ".", ".", facts, form, *shown]))
    vcf = store.with_suffix(".vcf")
    vcf.write_text("\n".join(lines) + "\n")
    import_genotypes([vcf], store, None, 1, 1 << 30)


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
    _import(tmp_path / "store", values, [f"person{person}" for person in range(PEOPLE)], float(values[IMPUTED].var() / imputed_truth.var()), list(range(RECORDS)))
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

    # The same people from a laboratory of their own: calls only, the other allele of one record, another order, and some records not there. Who lacks the record that is one with
    # another in training has half of that one's effect left, and what everybody in training has on average for the other half.
    calls = np.where(np.arange(RECORDS)[:, None] == IMPUTED, imputed_truth, values)[:, new]
    _import(tmp_path / "theirs", calls, [f"new{person}" for person in new], None, [*range(RECORDS - 1, 2, -1), SNV][10:], turned=(SNV,))
    with DosageStore.open(tmp_path / "theirs") as theirs:
        moved, said = carried_over(load_model(model), store / SITES_FILE, theirs, tmp_path / "theirs" / SITES_FILE, None)
        second = predict(moved, theirs, np.arange(new.size), age[new, None], detect_compute_budget())
    assert said[0].startswith(f"{len(rows) - 11} of the {len(rows)} records") and "2 of its 2 structural" in said[0] and any(line.startswith("1 of them") for line in said)
    expected = 3.0 + 0.5 * age[new] + 0.5 * (calls[SNV] + values[SNV, trained].mean()) + 0.4 * calls[IMPUTED] - 0.5 * calls[COPIES]
    assert np.sqrt(np.mean(np.square(second.linear_predictor[:, 0] - expected))) < 0.2 * expected.std()
