"""The made-up biobank study: its imputed files as their reader sees them, and its records through the pipeline's own query."""

import csv
from types import SimpleNamespace

import numpy as np
import pytest
from cyvcf2 import VCF

from all_of_us import phenotypes, query_cost, trait_definitions, trait_queries
from benchmarks import bcf, made_up_records
from benchmarks.panel_people import CLASSES
from benchmarks.rehearsal import alleles
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.known_genes import FILE, read_known_genes


def test_a_batch_reads_back_as_it_was_written(tmp_path):
    codes = np.array([[0, CODES_PER_DOSAGE, 2 * CODES_PER_DOSAGE], [13, 100, 200]], dtype=np.uint8)
    batch = bcf.Batch(tmp_path / "batch.bcf", "chr21", ["a", "b", "c"])
    batch.write([bcf.site(100, "A", "C", "first", 0.5, None), bcf.site(70_000, "A" * 301, "A", "second", 0.9, 300)], codes)
    batch.close()
    reader = VCF(str(tmp_path / "batch.bcf"))
    assert reader.samples == ["a", "b", "c"]
    records = [(record.CHROM, record.POS, len(record.REF), record.ALT, record.INFO.get("ID"), record.INFO.get("SVLEN"),
                record.format("DS").copy(), record.format("GP").copy(), [genotype[:2] for genotype in record.genotypes]) for record in reader]
    assert [record[:6] for record in records] == [("chr21", 100, 1, ["C"], "first", None), ("chr21", 70_000, 301, ["A"], "second", 300)]
    for row, (*_site, dosage, probabilities, genotypes) in enumerate(records):
        assert dosage[:, 0] == pytest.approx(codes[row] / CODES_PER_DOSAGE, abs=6e-4)
        assert probabilities.sum(axis=1) == pytest.approx(1, abs=1e-6)
        assert probabilities @ [0, 1, 2] == pytest.approx(dosage[:, 0], abs=1e-6)
        assert [sum(genotype) for genotype in genotypes] == np.rint(codes[row] / CODES_PER_DOSAGE).tolist()


def test_the_pipelines_query_finds_the_made_up_cases(tmp_path, monkeypatch):
    rng, people = np.random.default_rng(1), 500
    ids, has_it = 1_000_000 + np.arange(people), rng.random(people) < 0.3
    disease = trait_definitions.disease_of({"name": "made_up_disease", "snomed_codes": ["999000010", "999000011"]})
    levels = {name: rng.normal(size=people) for name in made_up_records.LEVELS}
    made_up_records.write_records(tmp_path / "omop.duckdb", ids, rng.integers(0, 2, people), rng.uniform(20, 80, people), [(disease, has_it)], levels, rng)
    monkeypatch.setattr(made_up_records, "PAGE", 60)  # so that the client has to turn pages
    server = made_up_records.serve(tmp_path / "omop.duckdb", 0)
    try:
        made_up_records.credentials(tmp_path / "account.json", server.server_port)
        for name, value in (("BIGQUERY_EMULATOR_HOST", f"http://localhost:{server.server_port}"), ("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "account.json")),
                            ("GOOGLE_PROJECT", "rehearsal"), ("WORKSPACE_CDR", made_up_records.DATASET)):
            monkeypatch.setenv(name, value)
        client = trait_queries.workspace_client()
        sizes = query_cost.sizes_of(client, [disease])
        limited = query_cost.LimitedClient(client, sizes)
        before = limited.left
        phenotypes.prepare_sample_table(disease, tmp_path / "table.tsv", limited)
    finally:
        server.shutdown()
        server.server_close()
    with (tmp_path / "table.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    # Google's own client reads the size of the codes' query and the disease's from dry runs, and the bill of the one that ran.
    size = (tmp_path / "omop.duckdb").stat().st_size
    assert sizes == {"made_up_disease": [size, size]} and limited.left == before - size
    truth, found = set(ids[has_it].tolist()), {int(row["person_id"]) for row in rows if row["target"] == "1"}
    assert found <= truth and len(found) > 0.85 * len(truth)
    assert len(rows) > 0.8 * people
    assert not truth & {int(row["person_id"]) for row in rows if row["target"] == "0"}


def test_a_made_up_letter_of_a_coding_sequence_replaces_the_genome_s():
    """Three alleles at one coding place, one beside every gene, and a deletion that begins in the same coding sequence."""
    coding = read_known_genes(FILE, "chr22").bases
    inside, outside = int(coding.parts[0, 0]) + 1, 1
    records = {
        "position": np.array([outside, inside, inside, inside, inside + 1]), "ref_length": np.array([1, 1, 1, 1, 3]), "alt_length": np.ones(5, dtype=np.int64),
        "sv_length": np.zeros(5),
    }
    chromosome = SimpleNamespace(records=records, kind=np.full(5, CLASSES.index("snv")))
    made, lengths = alleles(chromosome, np.arange(5), coding)
    genome = coding[inside - 1]
    assert made[0] == ("A", "C") and made[4] == ("AAA", "A") and not lengths.any()
    assert [ref for ref, _alt in made[1:4]] == [genome] * 3 and {alt for _ref, alt in made[1:4]} == set("ACGT") - {genome}
