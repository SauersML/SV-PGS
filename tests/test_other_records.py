"""A model on other people's files: the same people have the same scores however their files are written, and of what a file lacks everybody has what is expected."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sv_pgs.artifact import FittedModel, predict
from sv_pgs.config import InputError
from sv_pgs.dosage_store import DosageStore
from sv_pgs.genotype_files import SITES_FILE, import_genotypes
from sv_pgs.other_records import SNV, Found, _allele, _find, _unlisted, carried_over
from tests.budgets import cpu_budget
from tests.test_artifact import _model
from tests.test_genotype_files import LENGTH, _plink, _vcf

PEOPLE = 24
MIRRORED = (20, 21)
Record = tuple[str, int, str, str, tuple[str, ...], np.ndarray]
"""Chromosome, position, ID, REF, the ALT alleles, and which allele each person has on each chromosome [people, 2], or how many copies [people]."""


def _records(rng: np.random.Generator) -> list[Record]:
    """Thirty records, as the model's own file has them: SNVs, two that look the same on both strands, an insertion and a deletion, two alleles of one place, a structural variant with a
    sequence, one without, and a copy number."""
    def carried(alleles: int = 1) -> np.ndarray:
        return rng.integers(0, alleles + 1, (PEOPLE, 2))

    two = carried(2)
    return [
        *(("chr1", 1_000 + 100 * number, f"snv{number}", "A", ("G",), carried()) for number in range(20)),
        ("chr1", 4_000, "at", "A", ("T",), carried()), ("chr1", 4_100, "cg", "C", ("G",), carried()), ("chr1", 4_200, "deletion", "CTT", ("C",), carried()),
        ("chr1", 4_300, "first", "A", ("C",), (two == 1).astype(int)), ("chr1", 4_300, "second", "A", ("G",), (two == 2).astype(int)), ("chr1", 4_400, "padded", "C", ("T",), carried()),
        ("chr1", 5_000, "symbolic", "N", ("<DEL>",), carried()), ("chr1", 9_000, "long", "G", ("G" + "ACGTTGCA" * 8,), carried()),
        ("chr1", 9_500, "copies", "N", ("<CNV>",), np.minimum(rng.integers(0, 9, PEOPLE), np.where(np.arange(PEOPLE) < 12, 5, 9))), ("chr2", 700, "last", "T", ("C",), carried()),
    ]


def _turned(record: Record) -> Record:
    chromosome, position, name, ref, (alt,), carried = record
    return chromosome, position, name, alt, (ref,), 1 - carried


def _import(folder: Path, name: str, records: list[Record], people: np.ndarray, build: str | None = None) -> Path:
    """The store of a VCF of these records for some of the people."""
    lines = [
        "##fileformat=VCFv4.2", "##contig=<ID=chr1>", "##contig=<ID=chr2>", '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="t">', '##INFO=<ID=SVLEN,Number=1,Type=Integer,Description="l">',
        '##INFO=<ID=END,Number=1,Type=Integer,Description="e">', '##FORMAT=<ID=GT,Number=1,Type=String,Description="g">', '##FORMAT=<ID=CN,Number=1,Type=Integer,Description="c">',
        "\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", *(f"P{person}" for person in people)]),
    ]
    for chromosome, position, own, ref, alts, carried in records:
        facts = {"<DEL>": f"SVTYPE=DEL;SVLEN=-800;END={position + 800}", "<CNV>": f"SVTYPE=CNV;SVLEN=300;END={position + 300}"}.get(alts[0], ".")
        values = [f"./.:{carried[person]}" if carried.ndim == 1 else f"{carried[person, 0]}|{carried[person, 1]}:." for person in people]
        lines.append("\t".join([chromosome, str(position), own, ref, ",".join(alts), ".", ".", facts, "GT:CN", *values]))
    (folder / f"{name}.vcf").write_text("\n".join(lines) + "\n")
    import_genotypes([folder / f"{name}.vcf"], folder / name, None, 1, 1 << 30, build)
    return folder / name


def _fitted(tmp_path: Path) -> tuple[list[Record], Path, FittedModel]:
    records = _records(np.random.default_rng(1))
    store = _import(tmp_path, "own", records, np.arange(PEOPLE))
    return records, store, _model(np.random.default_rng(2), store)


def test_the_same_people_have_the_same_scores_from_files_that_say_it_otherwise(tmp_path: Path) -> None:
    """The other file has half of the people in another order, its records in another order, some that count the other allele, two alleles of one place in one record, an SNV with the base
    beside it, and copy numbers whose largest and commonest differ."""
    records, store, model = _fitted(tmp_path)
    people = np.random.default_rng(3).permutation(12)
    both = records[23][-1] + 2 * records[24][-1]
    padded = records[25][:3] + ("CT", ("TT",), records[25][-1])
    other = [
        *(_turned(record) for record in records[:6]), *records[6:20], records[20], _turned(records[21]), records[22], ("chr1", 4_300, "both", "A", ("C", "G"), both), padded, *records[26:],
        ("chr1", 777, "new", "A", ("C",), records[0][-1]),
    ]
    new = _import(tmp_path, "new", [other[place] for place in np.random.default_rng(4).permutation(len(other))], people)
    covariates = np.random.default_rng(5).normal(size=(12, 2))
    with DosageStore.open(store) as own, DosageStore.open(new) as others:
        with pytest.raises(InputError, match="different variant layout"):
            predict(model, others, np.arange(12), covariates[people], cpu_budget())
        moved, said = carried_over(model, store / SITES_FILE, others, new / SITES_FILE, None)
        read = np.union1d(*(scoring.store_rows for scoring in model.scoring)).size
        assert said[0].startswith(f"{read} of the {read} records") and all("carry all of" in line for line in said[-2:])
        expected, found = predict(model, own, np.arange(12), covariates, cpu_budget()), predict(moved, others, np.arange(12), covariates[people], cpu_budget())
    for name in ("linear_predictor", "predictive_mean", "predictive_variance"):
        np.testing.assert_allclose(getattr(found, name), getattr(expected, name)[people], rtol=1e-9, err_msg=name)
    np.testing.assert_allclose(found.genetic.means, expected.genetic.means[people], rtol=1e-9)
    np.testing.assert_allclose(found.genetic.variances, expected.genetic.variances[people], rtol=1e-9)
    np.testing.assert_allclose(found.genetic_range, expected.genetic_range[:, people], rtol=1e-9)


def test_what_a_file_lacks_adds_nothing_and_makes_the_range_wider(tmp_path: Path) -> None:
    """The other file has some SNVs on the other strand, so those that look the same on both can't be used, and it has no structural variants."""
    records, store, model = _fitted(tmp_path)
    strand = [(*record[:3], "T", ("C",), record[-1]) for record in records[:3]]
    new = _import(tmp_path, "new", strand + records[3:26] + records[29:], np.arange(PEOPLE))
    lacking = [*MIRRORED, 26, 27, 28]
    with DosageStore.open(store) as own, DosageStore.open(new) as others:
        moved, said = carried_over(model, store / SITES_FILE, others, new / SITES_FILE, None)
        codes = np.array(own.read_codes(0, own.n_variants)).astype(float) - 127.0
        there = predict(moved, others, np.arange(PEOPLE), np.zeros((PEOPLE, 2)), cpu_budget())
        known = predict(replace(moved, scoring=tuple(replace(scoring, missing_variance=0.0) for scoring in moved.scoring)), others, np.arange(PEOPLE), np.zeros((PEOPLE, 2)), cpu_budget())
    assert any("not which of their two alleles" in line for line in said) and any(scoring.missing_variance for scoring in moved.scoring)
    for index, scoring in enumerate(model.scoring):
        kept = ~np.isin(scoring.store_rows, lacking)
        effects = np.where(kept, scoring.coefficients, 0.0)
        expected = effects @ ((codes[scoring.store_rows] - scoring.signed_means[:, None]) / scoring.signed_scales[:, None])
        np.testing.assert_allclose(there.genetic.means[:, index], expected, rtol=1e-9, atol=1e-9)
        missing = moved.scoring[index].missing_variance
        assert (missing > 0.0) == (not kept.all())
        np.testing.assert_allclose(there.genetic.variances[:, index], known.genetic.variances[:, index] + missing)
        wider = np.array([-1.0, 1.0])[:, None] * (there.genetic_range[:, :, index] - known.genetic_range[:, :, index])
        assert np.all(wider > 0.0) if missing else not wider.any()


@pytest.mark.parametrize("told_by", ["ID", "type and length", "nothing"])
def test_a_file_with_letters_for_structural_variants_has_all_of_them(tmp_path: Path, told_by: str) -> None:
    """The model's file has <DEL> and whole sequences, and the same people's PLINK file has A and B, for every second one with the variant's letter behind the other. One variant is on half of the
    chromosomes, so how common it is doesn't tell which letter it is."""
    rng, names = np.random.default_rng(7), [f"P{person}" for person in range(40)]
    first, sequence = 12, "ACGTTGCA" * (LENGTH // 8)
    alleles = [("A", "G")] * first + [("C", "<DEL>")] * 14 + [("G" + sequence, "G"), ("T", "T" + sequence)] * 2
    sites = [("chr1", 1_000 + 10_000 * number, f"own{number}", ref, alt) for number, (ref, alt) in enumerate(alleles)]
    values = rng.binomial(2, np.where(np.arange(len(sites)) % 7 == 0, 0.85, 0.15)[:, None], (len(sites), len(names))).astype(float)
    values[first + 1] = np.tile([0, 1, 1, 2], 10)
    turned = np.arange(len(sites)) % 2 == 1
    prefix = "own" if told_by == "ID" else "other"
    theirs = [
        (chromosome, position, f"{prefix}{number}", *((alt, ref) if turned[number] else (ref, alt)))
        for number, (chromosome, position, _name, ref, alt) in enumerate((*site[:3], *(("A", "B") if number >= first else site[3:])) for number, site in enumerate(sites))
    ]
    table = None
    if told_by == "type and length":
        table = tmp_path / "svs.tsv"
        table.write_text("id\ttype\tlength\n" + "".join(f"other{number}\t{'INS' if len(sites[number][4]) > LENGTH else 'DEL'}\t{LENGTH}\n" for number in range(first, len(sites))))
    import_genotypes([_vcf(tmp_path / "own.vcf", sites, values, names)], tmp_path / "own", None, 1, 1 << 30)
    import_genotypes([_plink(tmp_path / "new.bed", theirs, np.where(turned[:, None], 2 - values, values), names)], tmp_path / "new", table, 1, 1 << 30)
    model, everybody, covariates = _model(np.random.default_rng(8), tmp_path / "own"), np.arange(len(names)), np.zeros((len(names), 2))
    with DosageStore.open(tmp_path / "own") as own, DosageStore.open(tmp_path / "new") as others:
        means = np.array(own.read_codes(0, own.n_variants)).mean(axis=1) - 127.0
        reads = (np.arange(10, 30), model.scoring[1].store_rows)
        model = replace(model, scoring=tuple(replace(scoring, store_rows=rows, signed_means=means[rows]) for scoring, rows in zip(model.scoring, reads, strict=True)))
        moved, said = carried_over(model, tmp_path / "own" / SITES_FILE, others, tmp_path / "new" / SITES_FILE, None)
        expected, found = (predict(one, store, everybody, covariates, cpu_budget()).genetic.means for one, store in ((model, own), (moved, others)))
    if told_by == "nothing":
        assert "0 of its 18 structural variants" in said[0] and any("The 18 structural variants that are missing carry at most" in line for line in said)
    else:
        assert "18 of its 18 structural variants" in said[0] and any("letters such as" in line for line in said)
        np.testing.assert_allclose(found, expected, rtol=1e-9)


def test_a_file_of_another_genome_build_is_refused(tmp_path: Path) -> None:
    records, store, model = _fitted(tmp_path)
    new = _import(tmp_path, "new", [(*record[:3], "C", ("A",), record[-1]) for record in records[:18]] + records[18:20], np.arange(PEOPLE))
    with DosageStore.open(new) as others, pytest.raises(InputError, match="same genome build"):
        carried_over(model, store / SITES_FILE, others, new / SITES_FILE, None)
    # Where both say their build, no record is compared.
    named, new = _import(tmp_path, "named", records, np.arange(PEOPLE), "GRCh38"), _import(tmp_path, "older", records[:-1], np.arange(PEOPLE), "GRCh37")
    with DosageStore.open(new) as others, pytest.raises(InputError, match="older is of the genome build GRCh37 and the model of GRCh38"):
        carried_over(_model(np.random.default_rng(2), named), named / SITES_FILE, others, new / SITES_FILE, None)


@pytest.mark.parametrize("copies", [1, 2])
@pytest.mark.parametrize("listed", [0.0, 0.1, 1.0])
def test_a_list_of_one_person_s_variants_says_what_that_person_does_not_have(listed: float, copies: int) -> None:
    """A tenth of the records was never looked for, and of those looked for the ones the person has no allele of are in the file with the chance ``listed``. The dosages
    expected of the missing ones add up to the true ones, also on X, of which a man has one copy."""
    rng, records = np.random.default_rng(6), 40_000
    frequency = rng.uniform(0.01, 0.6, records)
    dosage = rng.binomial(copies, frequency)
    there = (rng.random(records) < 0.9) & ((dosage > 0) | (rng.random(records) < listed))
    row = np.where(there, np.cumsum(there) - 1, -1)
    found = Found(row, np.zeros(records, dtype=bool), np.full(records, SNV), np.zeros(records, dtype=bool), np.ones(records))
    chance = _unlisted(found, frequency, there & (dosage == 0), np.full(records, copies))
    assert not chance[there].any()
    expected, true = ((1.0 - chance) * copies * frequency)[~there].sum(), dosage[~there].sum()
    assert abs(expected - true) < 5.0 * np.sqrt((copies * frequency)[~there].sum())


@pytest.mark.parametrize(("alt", "own", "other", "same"), [
    ("<DEL>", "a END=900", "b END=900;SVLEN=400", True),
    ("<DEL>", "a END=900;SVLEN=400", "a END=900;SVLEN=300", False),
    ("<INS>", "a END=500", "a END=500;SVLEN=300", True),
    ("<INS>", "a END=500", "b END=500;SVLEN=300", False),
    ("<INS>", "chr1:500:insertion:nan END=500", "chr1:500:insertion:nan END=500", False),
    ("<CNV>", "a END=900;CODES=50", "a END=900", False),
    ("N[chr2:321682[", "a .", "b .", True),
])
def test_alleles_without_a_sequence_are_one_only_if_something_says_so(alt: str, own: str, other: str, same: bool) -> None:
    first, second = (_allele(["chr1", "500", name, "N", alt, ".", ".", info]) for name, info in (own.split(), other.split()))
    assert first[:3] == second[:3] and _find([first], [second]).row.tolist() == [0 if same else -1]
