"""A run whose only genotypes are calls: no imputed half, no reported r^2."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from all_of_us.config import WorkspaceConfig
from all_of_us.output_tables import read_table
from all_of_us.pipeline import run_pipeline
from all_of_us.run import STEP_NAMES
from sv_pgs.dosage_store import DosageStore, HalfSamples
from sv_pgs.store_converter import encode_dosage_milli
from tests.workspace import BUDGET, CHROMOSOMES, RECORDS, _bindings, _info, _persons, _Recorder, _Synthetic, _vcf_header, workspace  # noqa: F401 (fixture)

BATCHES = {"first": slice(0, 30), "second": slice(30, None)}
MISSING = (("5003", 0), ("5004", 0), ("5003", 7))
"""The calls that are missing on chr21: a person and a record."""


def _called(synthetic: _Synthetic, alt: str | None = None, **changes) -> WorkspaceConfig:
    """The workspace's config on calls of its people in two batches, the first record's ALT ``alt`` where given."""
    folder = synthetic.root / "called"
    folder.mkdir()
    for name, part in BATCHES.items():
        people = _persons()[part]
        for chromosome in CHROMOSOMES:
            lines = _vcf_header(people, ("GT",))
            for record, (position, ref, own, *_rest) in enumerate(RECORDS):
                calls = [
                    "./." if chromosome == "chr21" and (person, record) in MISSING else ("0/0", "0/1", "1/1")[int(synthetic.genotypes[(chromosome, person)][record])]
                    for person in people
                ]
                lines.append("\t".join([chromosome, str(position), f"{chromosome}:{record}", ref, own if record or alt is None else alt, ".", "PASS", _info(chromosome, record), "GT", *calls]))
            (folder / f"{chromosome}.{name}.vcf").write_text("\n".join(lines) + "\n")
    return WorkspaceConfig.from_mapping({
        **synthetic.raw, "imputed_halves": [], "truth_calls": None, "strata_directory": None, "bubble_split": None,
        "called_genotypes": {"batches": list(BATCHES), "batch_path": str(folder / "{chromosome}.{batch}.vcf")},
        "direct_sv": {"gatksv_calls": synthetic.gatksv_pattern}, "traits": [], "export": [], **changes,
    })


def test_a_run_on_called_genotypes_goes_from_the_calls_to_the_report(workspace) -> None:  # noqa: F811
    synthetic, client = workspace
    config = _called(synthetic)
    summaries = run_pipeline(config, _bindings(_Recorder(), client), BUDGET)
    run, people = config.run_directory, _persons()
    assert tuple(summaries) == STEP_NAMES and summaries["store"]["input"] == "called" and summaries["store"]["halves"] == ["called_genotypes"]
    assert summaries["store"]["no_calls"] == len(MISSING) and summaries["store"]["gates"]["reported_r2"].startswith("NOT_APPLICABLE")

    # Everybody is one half, named by research ID, and stays: nobody was imputed beside a call.
    rows = read_table(run / "samples" / "rows.tsv")
    assert len(rows) == len(people) and {(row["genotype_source"], row["half"]) for row in rows} == {("called", "called")}
    names = json.loads((run / "cohort" / "cohort.json").read_text())["covariate_names"]
    assert not [name for name in names if name.startswith(("pipeline_half", "genotype_source"))]

    # The codes are the ALT counts, and a missing call takes its ancestry group's mean, drawn towards the common one.
    with DosageStore.open(run / "store" / "store") as store:
        assert store.half_samples() == (HalfSamples("research_id", tuple(people)),)
        stored = store.read_codes(0, len(RECORDS), np.arange(len(people)))
    truth = np.column_stack([synthetic.genotypes[("chr21", person)] for person in people])
    missing = np.zeros(truth.shape, dtype=bool)
    for person, record in MISSING:
        missing[record, people.index(person)] = True
    np.testing.assert_array_equal(stored[~missing], encode_dosage_milli((truth * 1000).astype(np.uint16))[~missing])
    assert np.all((stored[missing] > 0) & (stored[missing] < 254)) and np.count_nonzero(np.isin(stored[missing], (127,))) < len(MISSING)

    # A record's r^2 is the share of the people called at it, and the measurement model starts from it.
    reported = np.load(run / "store" / "reported" / "chr21.npy")
    expected = np.ones(len(RECORDS))
    expected[[0, 7]] = 1 - np.array([2, 1]) / len(people)
    np.testing.assert_allclose(reported, expected, rtol=1e-15)
    with np.load(run / "measurement" / "measurement_model.npz") as model:
        reliability = np.exp(model["log_reliability"][: len(RECORDS)])
    assert np.all(reliability[expected == 1] == 1) and np.all((reliability[expected < 1] > 0.9) & (reliability[expected < 1] < 1))
    assert summaries["direct_sv"]["direct_rows"] > 0


def test_called_genotypes_are_the_only_ones_and_hold_no_base_that_another_record_deletes(workspace) -> None:  # noqa: F811
    synthetic, client = workspace
    config = _called(synthetic, alt="*")
    with pytest.raises(ValueError, match=r"ALT is '\*'"):
        run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="store")
    called = {"batches": ["first"], "batch_path": str(Path("calls") / "{chromosome}.{batch}.vcf")}
    for changes in ({}, {"imputed_halves": [], "strata_directory": None, "bubble_split": None}, {"imputed_halves": [], "truth_calls": None}):
        with pytest.raises(ValueError, match="all of a run's genotypes"):
            WorkspaceConfig.from_mapping({**synthetic.raw, "called_genotypes": called, **changes})
    for wrong in ("calls.vcf", {"batches": [], "batch_path": "calls.vcf"}, {"batch_path": "calls.vcf"}):
        with pytest.raises(ValueError, match="called_genotypes must be"):
            WorkspaceConfig.from_mapping({**synthetic.raw, "called_genotypes": wrong})
