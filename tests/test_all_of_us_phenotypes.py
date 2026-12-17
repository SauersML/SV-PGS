"""All of Us phenotypes: the disease panel and the quantitative traits.

Covers the disease and trait catalogues, the BigQuery SQL against the OMOP CDM
v5.4 schema and its parameters, the disease case and control rules, the
per-person quantitative target (treatment precedence and corrections, variance components, the empirical
BLUP against the dense Henderson mixed-model solution), the sample-table
writers, and the CLI commands that prepare them.
"""
from __future__ import annotations

import dataclasses
import datetime
import itertools
import json
import math
import re
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from google.cloud import bigquery

from all_of_us.output_tables import read_table
from all_of_us.phenotype_measurement import Occasions, box_cox, marginal_transform
from all_of_us.phenotypes import (
    CKD_EPI_2021_SEX_COEFFICIENTS,
    DISEASE_COVARIATES,
    DISEASE_DEFINITIONS,
    LDL_LOWERING,
    MEASUREMENT_DEFINITIONS,
    MEASUREMENT_EXCLUSION_REASONS,
    MIN_DISEASE_OCCURRENCES,
    TRAIT_COVARIATES,
    UNBOUNDED_WINDOW_DAYS,
    ClinicalWindow,
    DiseaseDefinition,
    LabCriterion,
    MeasurementDefinition,
    TreatmentCorrection,
    TreatmentRule,
    UnitConversion,
    WindowConcept,
    _occasion_design,
    cases_and_controls,
    ckd_epi_2021,
    criterion_measurement,
    criterion_parameters,
    disease_named,
    disease_parameters,
    disease_sql,
    lab_criterion_evidence,
    measurement_parameters,
    measurement_sql,
    measurement_targets,
    person_occasions,
    phenotype_fingerprint,
    prepare_sample_table,
    query_config,
    reportable_count,
    reportable_partition,
    suppressed_levels,
    trait_named,
    workspace_client,
)
from tests.oracles import fit_at_exponent
from tests.phenotype_bounds import (
    rounding_gamma,
    within_rounding,
)

DATASET = "aou_workspace.cdr_dataset"


@pytest.fixture(autouse=True)
def _workspace_cdr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WORKSPACE_CDR", DATASET)


class _FakeQueryJob:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self._rows = rows

    def result(self):
        # BigQuery's RowIterator pages its rows in once.
        return iter([_FakeRow(row) for row in self._rows])


class _FakeRow:
    def __init__(self, payload: dict[str, object]) -> None:
        self._payload = payload

    def items(self):
        return self._payload.items()


class _FakeBigQueryClient:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self.rows = rows
        self.sql: str | None = None
        self.job_config = None

    def query(self, sql: str, job_config):
        self.sql = sql
        self.job_config = job_config
        return _FakeQueryJob(self.rows)


def _disease_row(
    person_id: int,
    *,
    occurrence_count: int,
    sex_at_birth_concept_id: int = 45878463,
    pre_landmark_condition_dates: int = 12,
    condition_dates: int = 20,
    control_exclusion: bool = False,
    ambiguous: bool = False,
    case_medication_dates: int = 0,
    control_exclusion_medication: bool = False,
    case_procedure_dates: int = 0,
) -> dict[str, object]:
    """One row shaped like the disease query output."""
    return {
        "sample_id": str(person_id),
        "person_id": str(person_id),
        "phenotype_occurrence_count": occurrence_count,
        "first_condition_date": "2020-01-01" if occurrence_count else None,
        "observation_start_date": "2015-01-01",
        "observation_end_date": "2024-01-01",
        "year_of_birth": 1975,
        "age_at_first_condition": 40.0 + person_id % 30 if occurrence_count else None,
        "age_at_first_case_procedure": 50.0 if case_procedure_dates else None,
        "age_at_observation_end": 45.0 + person_id % 30,
        "pre_landmark_condition_dates": pre_landmark_condition_dates,
        "condition_dates": condition_dates,
        "has_control_exclusion_code": control_exclusion,
        "has_ambiguous_code": ambiguous,
        "case_medication_dates": case_medication_dates,
        "has_control_exclusion_medication": control_exclusion_medication,
        "case_procedure_dates": case_procedure_dates,
        "sex_at_birth_concept_id": sex_at_birth_concept_id,
        "sex_at_birth_name": {45878463: "female", 45880669: "male"}.get(sex_at_birth_concept_id),
    }


def _lab_row(count: int, first: str, last: str) -> dict[str, object]:
    return {"qualifying_occasion_count": count, "first_qualifying_date": first, "last_qualifying_date": last}


def _person_rows(
    person_id: int,
    occasions: Sequence[tuple[float, float]] = (),
    *,
    treated_occasions: Sequence[tuple[float, float]] = (),
    sex_at_birth_concept_id: int | None = 45878463,
    excluded: Mapping[str, int] | None = None,
    unrecognized_unit_labels: Sequence[str] = (),
) -> list[dict[str, object]]:
    """A person's row of the measurement query, in a list: an occasion on the day nearest each (age, value), those of
    ``treated_occasions`` from the first treatment date on, and the excluded rows' counts."""
    birthday = datetime.date(1950, 7, 1)
    days = [((birthday - datetime.date(1970, 1, 1)).days + round(age * 365.25), value) for age, value in (*occasions, *treated_occasions)]
    days.sort(key=lambda occasion: occasion[0])
    counts = dict.fromkeys(MEASUREMENT_EXCLUSION_REASONS, 0) | dict(excluded or {})
    first_treatment = min((birthday + datetime.timedelta(days=round(age * 365.25)) for age, _value in treated_occasions), default=None)
    return [{
        "person_id": person_id, "row_count": len(days) + sum(counts.values()),
        **{f"{reason}_row_count": count for reason, count in counts.items()},
        "occasion_days": [day for day, _value in days], "occasion_values": [value for _day, value in days],
        "unrecognized_unit_labels": "\n".join(unrecognized_unit_labels) or None,
        "first_treatment_date": first_treatment, "year_of_birth": birthday.year,
        "sex_at_birth_concept_id": sex_at_birth_concept_id,
        "sex_at_birth_name": {45878463: "female", 45880669: "male"}.get(sex_at_birth_concept_id),
    }]


def _synthetic_person_rows(
    person_count: int,
    *,
    level_variance: float,
    noise_variance: float,
    seed: int,
) -> tuple[list[dict[str, object]], np.ndarray]:
    """Rows of the measurement query simulated from the per-occasion model on the linear scale, recorded to 0.1 unit as a lab
    reports them; returns the rows and each person's true long-run level net of the age and sex terms."""
    generator = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    levels = generator.normal(0.0, math.sqrt(level_variance), person_count)
    for person_index in range(person_count):
        female = person_index % 2 == 0
        ages = generator.uniform(25.0, 80.0, int(generator.integers(1, 7)))
        values = 90.0 + 0.03 * (ages - 50.0) + (0.5 if female else 0.0) + levels[person_index]
        values = np.round(values + generator.normal(0.0, math.sqrt(noise_variance), ages.shape[0]), 1)
        rows += _person_rows(
            person_index,
            [(float(age), float(value)) for age, value in zip(ages, values, strict=True)],
            sex_at_birth_concept_id=45878463 if female else 45880669,
        )
    return rows, levels


_BASE_DEFINITION = MeasurementDefinition(
    canonical_name="test_trait",
    aliases=(),
    description="test",
    loinc_codes=("1-1",),
    canonical_unit="milligram per deciliter",
    unit_conversions=(UnitConversion("milligram per deciliter", 1.0),),
)


def _definition(**overrides: object) -> MeasurementDefinition:
    return dataclasses.replace(_BASE_DEFINITION, **overrides)


def _captured_occasions(monkeypatch, definition: MeasurementDefinition, rows) -> tuple[Occasions, list, dict]:
    """Run the target builder with the model replaced by a stand-in; return the occasions it was given, and the
    training rows and summary it built from the stand-in's levels (each person's index, reliability one half)."""
    captured: dict[str, Occasions] = {}

    def stand_in(occasions: Occasions, working_bytes: int):
        captured["occasions"] = occasions
        persons = occasions.person_count
        return type("Fit", (), {
            "exponent": 1.0, "level_variance": 1.0, "noise_second_moment": 1.0, "log_evidence": 0.0, "split_identified": True,
            "level_mean": np.arange(persons, dtype=np.float64), "reliability": np.full(persons, 0.5),
        })()

    monkeypatch.setattr("all_of_us.phenotypes.fit_occasion_model", stand_in)
    training_rows, summary = measurement_targets(definition, rows, 1 << 28)
    return captured["occasions"], training_rows, summary


# ---------------------------------------------------------------------------
# Diseases
# ---------------------------------------------------------------------------


def test_the_disease_query_does_not_read_the_observation_table(monkeypatch):
    """Nothing it returns comes from that table, one of the largest, and a query is paid for by what it reads."""
    monkeypatch.setenv("WORKSPACE_CDR", DATASET)
    assert f"{DATASET}.observation`" not in disease_sql()


def test_a_disease_s_table_its_query_and_its_metadata_are_written(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("WORKSPACE_CDR", "aou_workspace.cdr_dataset")
    fake_client = _FakeBigQueryClient(
        rows=[
            _disease_row(101, occurrence_count=3, sex_at_birth_concept_id=45880669),
            _disease_row(102, occurrence_count=0, sex_at_birth_concept_id=45880669),
            _disease_row(103, occurrence_count=1, sex_at_birth_concept_id=45878463),
        ]
    )

    output_path = tmp_path / "diseases" / "atrial_fibrillation.tsv"
    prepare_sample_table(disease_named("atrial_fibrillation"), output_path, fake_client)

    assert output_path.with_name("atrial_fibrillation.tsv.sql").read_text(encoding="utf-8").strip() == disease_sql()
    assert fake_client.sql is not None
    assert "atrial_fibrillation" not in fake_client.sql
    assert fake_client.job_config is not None
    parameter_values = {parameter.name: parameter for parameter in fake_client.job_config.query_parameters}
    assert parameter_values["case_snomed_codes"].values == ["49436004", "5370000"]

    rows = read_table(output_path)
    assert rows[0]["sample_id"] == "101"
    assert rows[0]["person_id"] == "101"
    assert rows[0]["target"] == "1"
    assert rows[1]["sample_id"] == "102"
    assert rows[0]["sex_at_birth_concept_id"] == "45880669"
    metadata_payload = _metadata(output_path)
    # Three participants: each of their counts is 1 to 20, so none is written (All of Us dissemination rule).
    assert metadata_payload["raw_row_count"] == "1-20 (suppressed)"
    assert metadata_payload["row_count"] == metadata_payload["n_excluded_one_date"] == "suppressed"
    assert metadata_payload["n_excluded_sex"] == "0"
    assert metadata_payload["covariate_columns"] == list(DISEASE_COVARIATES)
    assert metadata_payload["phenotype_fingerprint"] == phenotype_fingerprint(disease_named("afib"))
    definition = metadata_payload["definition"]
    assert definition["canonical_name"] == "atrial_fibrillation"
    assert definition["case_snomed_codes"] == metadata_payload["query_parameters"]["case_snomed_codes"] == ["49436004", "5370000"]
    assert definition["case_medication"]["atc_codes"] == ["C01B", "C01AA"]
    assert definition["lab_criteria"] == []
    assert metadata_payload["min_condition_dates"] == 2
    assert metadata_payload["cdr_dataset"] == "aou_workspace.cdr_dataset"


def _metadata(table: Path) -> dict[str, object]:
    return json.loads(table.with_name(table.name + ".metadata.json").read_text(encoding="utf-8"))


def test_a_count_partition_suppresses_every_count_of_one_to_twenty_and_what_would_give_it_back():
    # One part of 1 to 20 takes the smallest other with it; two take others until they hold 21 or more together.
    assert reportable_partition("1000", {"few": 5, "some": 30, "most": 965}) == {"few": "suppressed", "some": "suppressed", "most": "965"}
    assert reportable_partition("1000", {"few": 5, "fewer": 3, "half": 500, "rest": 492}) == {
        "few": "suppressed", "fewer": "suppressed", "half": "500", "rest": "suppressed",
    }
    assert reportable_partition("1000", {"none": 0, "all": 1000}) == {"none": "0", "all": "1000"}
    # Under a suppressed total every part but a 0 is suppressed, so the parts never give the total back.
    assert reportable_partition("suppressed", {"many": 50, "none": 0, "more": 30}) == {"many": "suppressed", "none": "0", "more": "suppressed"}


def test_no_small_count_is_written_or_left_over_whatever_a_total_and_its_parts_are():
    hides = lambda count: 1 <= count <= 20  # noqa: E731 - the rule, written out beside the package's own
    for counts in itertools.product((0, 1, 12, 20, 21, 22, 60), repeat=3):
        total, parts = sum(counts), dict(zip("abc", counts))
        assert reportable_count(total).isdigit() is not hides(total)
        shown = {name: int(text) for name, text in reportable_partition(reportable_count(total), parts).items() if text.isdigit()}
        assert all(shown[name] == parts[name] and not hides(parts[name]) for name in shown)
        assert not any(shown.values()) if hides(total) else not hides(total - sum(shown.values()))
        assert len(shown) == 3 or any(map(hides, (total, *counts)))
    # People, cases and controls at once: the hidden levels of each hold none or at least 21 together, unless all of them hold 1 to 20.
    levels = [(cases + controls, cases, controls) for cases, controls in itertools.product((0, 8, 21, 50), repeat=2)]
    for chosen in itertools.product(levels, repeat=3):
        hidden = suppressed_levels(dict(zip("abc", chosen)))
        assert all(name in hidden or not any(map(hides, counts)) for name, counts in zip("abc", chosen))
        assert bool(hidden) is any(hides(count) for counts in chosen for count in counts)
        for kind in zip(*chosen):
            left = sum(count for name, count in zip("abc", kind) if name in hidden)
            assert not hides(left) or left == sum(kind)


def _written_counts(value: object) -> list[str]:
    """Every count a metadata value writes (nested in dicts), as written."""
    return [count for item in value.values() for count in _written_counts(item)] if isinstance(value, dict) else [str(value)]


def _participant_counts_are_reportable(counts: list[str]) -> bool:
    return all(not count.isdigit() or int(count) == 0 or int(count) >= 21 for count in counts)


def test_disease_metadata_and_log_write_no_count_of_one_to_twenty(tmp_path: Path, caplog):
    # 40 cases, 100 controls, 25 with one condition date and 3 with one diagnosis date: the 3 is suppressed, and with it
    # the 25, the smallest other count, so that 168 - 140 - 25 does not give it back.
    rows = [_disease_row(person_id, occurrence_count=3) for person_id in range(40)]
    rows += [_disease_row(person_id, occurrence_count=0) for person_id in range(40, 140)]
    rows += [_disease_row(person_id, occurrence_count=0, condition_dates=1) for person_id in range(140, 165)]
    rows += [_disease_row(person_id, occurrence_count=1) for person_id in range(165, 168)]
    with caplog.at_level("INFO", logger="all_of_us.phenotypes"):
        prepare_sample_table(disease_named("afib"), tmp_path / "afib.tsv", _FakeBigQueryClient(rows))
    metadata = _metadata(tmp_path / "afib.tsv")
    assert (metadata["raw_row_count"], metadata["row_count"], metadata["n_cases"], metadata["n_controls"]) == ("168", "140", "40", "100")
    assert metadata["n_excluded_one_date"] == metadata["n_excluded_sparse_ehr"] == "suppressed"
    assert metadata["n_cases_by_evidence"] == {"diagnosis": "40"}
    assert "n_cases=40 n_controls=100" in caplog.text

    # Five cases: they and the controls, which would give them back, are suppressed, in the log as well.
    caplog.clear()
    with caplog.at_level("INFO", logger="all_of_us.phenotypes"):
        prepare_sample_table(disease_named("afib"), tmp_path / "few.tsv", _FakeBigQueryClient(rows[35:]))
    metadata = _metadata(tmp_path / "few.tsv")
    assert metadata["row_count"] == "105" and metadata["n_cases"] == metadata["n_controls"] == "suppressed"
    assert metadata["n_cases_by_evidence"] == {"diagnosis": "suppressed"}
    assert "n_cases=suppressed n_controls=suppressed" in caplog.text
    count_fields = ("raw_row_count", "row_count", "n_cases", "n_controls", "n_cases_by_evidence", *(name for name in metadata if name.startswith("n_excluded")))
    assert _participant_counts_are_reportable([count for name in count_fields for count in _written_counts(metadata[name])])


def test_the_disease_panel_is_the_fifteen_preregistered_diseases():
    # The study abstract's five (hypertension first), then the panel's ten others, then Alzheimer's disease, the
    # APOE locus's regional score's outcome, which is not one of the panel. The wide screen's diseases
    # (benchmarks/bench_real/FASTPGS_SCREEN_PRESPEC.txt) follow.
    assert [definition.canonical_name for definition in DISEASE_DEFINITIONS[:16]] == [
        "hypertension", "coronary_artery_disease", "asthma", "hyperlipidemia", "breast_cancer",
        "type2_diabetes", "atrial_fibrillation", "hypothyroidism", "copd", "depression", "gout", "cataract",
        "chronic_kidney_disease", "psoriasis", "prostate_cancer", "alzheimers_disease",
    ]


def test_a_case_support_drug_always_excludes_a_control():
    # A drug that confirms a single diagnosis date lies inside the class that excludes a control, so no clean
    # control takes a drug that supports a case.
    for definition in DISEASE_DEFINITIONS:
        if definition.case_medication is None or definition.control_exclusion_medication is None:
            continue
        for code in definition.case_medication.atc_codes:
            assert code.startswith(definition.control_exclusion_medication.atc_codes), definition.canonical_name


def test_alzheimers_disease_cases_come_from_its_codes_and_its_controls_are_old_and_cognitively_unremarkable():
    """Two Alzheimer's dates, or one with a licensed Alzheimer's drug, make a case, another dementia's code beside them
    included; a control is 65 or older with no dementia, cognitive decline or memory code and no anti-dementia drug;
    Down syndrome is in neither group."""
    alzheimers = disease_named("alzheimer's disease")
    parameters = disease_parameters(alzheimers)
    assert parameters["case_snomed_codes"] == ("STRING", ["26929004"])
    # Dementia, mild neurocognitive disorder, age-related cognitive decline and memory impairment.
    assert parameters["control_exclusion_snomed_codes"] == ("STRING", ["52448006", "386805003", "102891000", "386807006"])
    assert parameters["ambiguous_snomed_codes"] == ("STRING", ["41040004"])
    # Anticholinesterases, memantine and the anti-amyloid antibodies confirm a code; Ginkgo folium does not, though it
    # (like every anti-dementia drug) excludes a control.
    assert parameters["case_medication_atc_codes"] == ("STRING", ["N06DA", "N06DX01", "N06DX03", "N06DX04", "N06DX05"])
    assert parameters["control_exclusion_medication_atc_codes"] == ("STRING", ["N06D"])
    assert alzheimers.minimum_control_age_years == 65.0 and alzheimers.minimum_case_age_years == 0.0 and alzheimers.required_sex is None
    # Ages at the end of observation are 45 + id % 30: 620 is 65, 615 is 60.
    rows = [
        _disease_row(601, occurrence_count=2),  # two Alzheimer's dates: case
        _disease_row(602, occurrence_count=1, case_medication_dates=1),  # one date and donepezil: case
        _disease_row(603, occurrence_count=1),  # one date alone: neither
        _disease_row(604, occurrence_count=2, control_exclusion=True),  # two dates and a vascular dementia code: case
        _disease_row(605, occurrence_count=2, ambiguous=True),  # Down syndrome: neither
        _disease_row(620, occurrence_count=0),  # 65, nothing: control
        _disease_row(621, occurrence_count=0, control_exclusion=True),  # an unspecified dementia or memory code: neither
        _disease_row(622, occurrence_count=0, control_exclusion_medication=True),  # memantine without a code: neither
        _disease_row(615, occurrence_count=0),  # 60, nothing: too young to be a control
    ]
    training_rows, counts = cases_and_controls(alzheimers, rows, [])
    assert [(row["person_id"], row["target"]) for row in training_rows] == [("601", 1), ("602", 1), ("604", 1), ("620", 0)]
    assert counts["n_cases_by_evidence"] == {"diagnosis": 3}
    assert (counts["n_excluded_one_date"], counts["n_excluded_ambiguous_code"], counts["n_excluded_control_exclusion"], counts["n_excluded_age"]) == (1, 1, 2, 1)


def test_every_lab_criterion_reads_a_known_measurement():
    for definition in DISEASE_DEFINITIONS:
        for criterion in definition.lab_criteria:
            assert criterion_measurement(criterion).canonical_name == criterion.measurement
            # Only the lab-criterion path bounds its rows, by the criterion's own range.
            parameters = criterion_parameters(criterion)
            assert (parameters["plausible_low"][1], parameters["plausible_high"][1]) == criterion.plausible_range



def test_kidney_disease_cases_come_from_repeated_labs_or_staged_codes():
    kidney = disease_named("chronic_kidney_disease")
    rows = [
        _disease_row(201, occurrence_count=0),  # eGFR < 60 repeatedly over 90 days: case
        _disease_row(202, occurrence_count=0),  # eGFR < 60 twice, 89 days apart: neither
        _disease_row(203, occurrence_count=0),  # albuminuria twice, 200 days apart: case
        _disease_row(204, occurrence_count=2),  # two stage 3-5 diagnosis dates: case
        _disease_row(205, occurrence_count=0),  # nothing: control
        _disease_row(206, occurrence_count=0, control_exclusion=True),  # unstaged CKD code: neither
    ]
    egfr = {"201": _lab_row(3, "2019-01-01", "2019-04-01"), "202": _lab_row(2, "2019-01-01", "2019-03-31")}
    albuminuria = {"203": _lab_row(2, "2021-03-01", "2021-09-17")}

    training_rows, counts = cases_and_controls(kidney, rows, [egfr, albuminuria])

    by_person = {row["person_id"]: row for row in training_rows}
    assert {person: row["target"] for person, row in by_person.items()} == {"201": 1, "203": 1, "204": 1, "205": 0}
    # A lab case's onset is its first qualifying occasion (mid-year 1975 birthday).
    assert by_person["201"]["age_at_onset"] == (datetime.date(2019, 1, 1) - datetime.date(1975, 7, 1)).days / 365.25
    assert counts["n_cases_by_evidence"] == {"diagnosis": 1, "lab": 2}
    assert counts["n_excluded_lab_evidence"] == 1 and counts["n_excluded_control_exclusion"] == 1


def test_case_support_medication_procedures_sex_and_age_rules():
    hypothyroidism = disease_named("hypothyroidism")
    rows = [
        _disease_row(301, occurrence_count=1, case_medication_dates=2),  # one code + two levothyroxine dates
        _disease_row(302, occurrence_count=1, case_medication_dates=1),  # one levothyroxine date: neither
        _disease_row(303, occurrence_count=0, control_exclusion_medication=True),  # thyroid drug, no code
        _disease_row(304, occurrence_count=0),
    ]
    training_rows, counts = cases_and_controls(hypothyroidism, rows, [])
    assert [(row["person_id"], row["target"]) for row in training_rows] == [("301", 1), ("304", 0)]
    assert counts["n_excluded_one_date"] == 1 and counts["n_excluded_control_exclusion"] == 1

    cataract = disease_named("cataract")
    with_procedures = [
        _disease_row(401, occurrence_count=0, case_procedure_dates=1),
        _disease_row(402, occurrence_count=0),
        _disease_row(403, occurrence_count=2, case_procedure_dates=1),  # diagnosed at 53, operated on at 50
    ]
    training_rows, counts = cases_and_controls(cataract, with_procedures, [])
    assert [(row["person_id"], row["target"], row["age_at_onset"]) for row in training_rows] == [
        ("401", 1, 50.0), ("402", 0, None), ("403", 1, 50.0)
    ]
    assert counts["n_cases_by_evidence"] == {"diagnosis+procedure": 1, "procedure": 1}
    assert training_rows[0]["age_at_observation_end_squared"] == 56.0**2

    prostate = disease_named("prostate_cancer")
    men_and_women = [
        _disease_row(501, occurrence_count=2, sex_at_birth_concept_id=45880669),
        _disease_row(502, occurrence_count=2, sex_at_birth_concept_id=45878463),
        # Controls must be men aged 50 or more: 45 + 503 % 30 = 58, 45 + 480 % 30 = 45.
        _disease_row(503, occurrence_count=0, sex_at_birth_concept_id=45880669),
        _disease_row(480, occurrence_count=0, sex_at_birth_concept_id=45880669),
    ]
    training_rows, counts = cases_and_controls(prostate, men_and_women, [])
    assert [(row["person_id"], row["target"]) for row in training_rows] == [("501", 1), ("503", 0)]
    assert counts["n_excluded_sex"] == 1 and counts["n_excluded_age"] == 1

    copd = disease_named("copd")
    # First COPD diagnosis at 40 + 480 % 30 = 40 counts; one at 39 does not.
    early_onset = dict(_disease_row(482, occurrence_count=2), age_at_first_condition=39.0)
    training_rows, counts = cases_and_controls(copd, [_disease_row(480, occurrence_count=2), early_onset], [])
    assert [row["person_id"] for row in training_rows] == ["480"]
    assert counts["n_excluded_age"] == 1


def test_a_reading_at_a_lab_criterion_s_threshold_is_on_its_upper_side():
    people = person_occasions(_person_rows(1, [(50.0, 6.4), (51.0, 6.5), (52.0, 6.6)]))
    for at_or_above, count in ((True, 2), (False, 1)):
        criterion = LabCriterion("hemoglobin_a1c", at_or_above, 6.5, 90, (3.0, 20.0))
        assert lab_criterion_evidence(criterion, people)["1"]["qualifying_occasion_count"] == count


def test_lab_evidence_must_cover_every_criterion():
    with pytest.raises(ValueError, match="one person table per lab criterion"):
        cases_and_controls(disease_named("ckd"), [_disease_row(1, occurrence_count=0)], [])


def test_a_control_needs_the_condition_dates_a_diagnosis_takes(tmp_path: Path):
    # Early EHR depth is a covariate, not a floor: 101 and 103 have no condition date in their first year and stay.
    rows = [
        _disease_row(101, occurrence_count=3, pre_landmark_condition_dates=0, condition_dates=MIN_DISEASE_OCCURRENCES + 1),
        _disease_row(102, occurrence_count=0, pre_landmark_condition_dates=0, condition_dates=MIN_DISEASE_OCCURRENCES - 1),
        _disease_row(103, occurrence_count=0, pre_landmark_condition_dates=0, condition_dates=MIN_DISEASE_OCCURRENCES),
        _disease_row(104, occurrence_count=0, pre_landmark_condition_dates=0, condition_dates=0),
    ]
    prepare_sample_table(disease_named("gout"), tmp_path / "gout.tsv", _FakeBigQueryClient(rows))
    assert [row["person_id"] for row in read_table(tmp_path / "gout.tsv")] == ["101", "103"]
    assert cases_and_controls(disease_named("gout"), rows, [])[1]["n_excluded_sparse_ehr"] == 2
    metadata = _metadata(tmp_path / "gout.tsv")
    # Two of four participants: the metadata writes no count of 1 to 20.
    assert metadata["n_excluded_sparse_ehr"] == "suppressed"
    assert metadata["min_condition_dates"] == MIN_DISEASE_OCCURRENCES


def test_a_table_is_made_only_in_a_workspace_with_its_project_and_dataset(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("GOOGLE_PROJECT", raising=False)
    monkeypatch.delenv("WORKSPACE_CDR", raising=False)
    with pytest.raises(ValueError, match="GOOGLE_PROJECT"):
        workspace_client()
    monkeypatch.setenv("GOOGLE_PROJECT", "billing-project")
    for definition in (disease_named("gout"), trait_named("total_bilirubin")):
        with pytest.raises(ValueError, match="WORKSPACE_CDR"):
            prepare_sample_table(definition, tmp_path / "out.tsv", _FakeBigQueryClient([]))


def test_a_table_is_read_from_the_workspace_s_cdr(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("WORKSPACE_CDR", "fc-aou-cdr-prod-ct.C2024Q3R9")
    fake_client = _FakeBigQueryClient(
        rows=[_disease_row(101, occurrence_count=2), _disease_row(102, occurrence_count=0)],
    )

    prepare_sample_table(disease_named("atrial_fibrillation"), tmp_path / "atrial_fibrillation.tsv", fake_client)

    assert fake_client.sql is not None
    assert "fc-aou-cdr-prod-ct.C2024Q3R9" in fake_client.sql
    metadata_payload = _metadata(tmp_path / "atrial_fibrillation.tsv")
    assert metadata_payload["cdr_dataset"] == "fc-aou-cdr-prod-ct.C2024Q3R9"


# ---------------------------------------------------------------------------
# Quantitative traits: catalogue
# ---------------------------------------------------------------------------


def test_every_disease_and_trait_name_resolves_to_exactly_its_own_definition():
    definitions: tuple[DiseaseDefinition | MeasurementDefinition, ...] = (
        *DISEASE_DEFINITIONS,
        *MEASUREMENT_DEFINITIONS,
    )
    names_per_definition = [
        {name.strip().lower().replace("-", "_").replace(" ", "_") for name in (definition.canonical_name, *definition.aliases)}
        for definition in definitions
    ]
    all_names = [name for names in names_per_definition for name in names]
    assert len(set(all_names)) == len(all_names)
    for disease in DISEASE_DEFINITIONS:
        for name in (disease.canonical_name, *disease.aliases):
            assert disease_named(name) is disease
    for measurement in MEASUREMENT_DEFINITIONS:
        for name in (measurement.canonical_name, *measurement.aliases):
            assert trait_named(name) is measurement


def test_catalogue_is_the_panels_fifteen_quantitative_traits():
    # The wide screen's laboratory traits (benchmarks/bench_real/FASTPGS_SCREEN_PRESPEC.txt) follow the panel's.
    assert sorted(definition.canonical_name for definition in MEASUREMENT_DEFINITIONS[:15]) == sorted([
        "height", "body_mass_index", "systolic_blood_pressure", "diastolic_blood_pressure", "heart_rate",
        "mean_corpuscular_volume", "platelet_count", "white_blood_cell_count", "total_bilirubin", "egfr_ckd_epi_2021",
        "ldl_cholesterol", "hdl_cholesterol", "triglycerides", "total_cholesterol", "hemoglobin_a1c",
    ])


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"canonical_unit": "millimole per liter"}, "canonical unit"),
        (
            {"unit_conversions": (UnitConversion("milligram per deciliter", 1.0), UnitConversion("milligram per deciliter", 2.0))},
            "unique and lower case",
        ),
        ({"unit_conversions": (UnitConversion("milligram per deciliter", 1.0), UnitConversion("mg/dL", 1.0))}, "lower case"),
        ({"value_formula": "mdrd"}, "unknown value formula"),
        ({"loinc_codes": ("1-1", "1-1")}, "LOINC codes"),
    ],
)
def test_measurement_definition_rejects_inconsistent_definitions(overrides, message):
    with pytest.raises(ValueError, match=message):
        _definition(**overrides)


@pytest.mark.parametrize(
    ("message", "kind", "arguments"),
    [
        ("amount", TreatmentRule, (LDL_LOWERING, TreatmentCorrection.EXCLUDE, 0.7, "test")),
        ("amount", TreatmentRule, (LDL_LOWERING, TreatmentCorrection.DIVIDE, None, "test")),
        ("domains", ClinicalWindow, ("test", (WindowConcept("visit", "SNOMED", "1"),), 0, 0)),
        ("needs concepts", ClinicalWindow, ("test", (), 0, 0)),
        ("window days", ClinicalWindow, ("test", (WindowConcept("drug", "ATC", "A10"),), -2, 0)),
        ("minimum_span_days", LabCriterion, ("test", True, 1.0, -1, (1.0, 2.0))),
        ("plausible range", LabCriterion, ("test", True, 1.0, 0, (0.0, 2.0))),
        ("plausible range", LabCriterion, ("test", True, 1.0, 0, (2.0, 2.0))),
        ("diagnosis codes", DiseaseDefinition, ("test", (), "", ())),
        ("minimum_dates", partial(DiseaseDefinition, case_medication_minimum_dates=0), ("test", (), "", ("1",))),
        ("required_sex", partial(DiseaseDefinition, required_sex="women"), ("test", (), "", ("1",))),
    ],
)
def test_the_parts_of_a_definition_reject_inconsistent_arguments(message, kind, arguments):
    with pytest.raises(ValueError, match=message):
        kind(*arguments)


def test_a_trait_is_found_by_its_aliases_and_a_disease_is_none():
    assert trait_named("Mean corpuscular-volume") is trait_named("MCV")
    assert trait_named("MCV").canonical_name == "mean_corpuscular_volume"
    assert trait_named("creatinine").canonical_name == "egfr_ckd_epi_2021"
    with pytest.raises(ValueError, match="no trait is called 'gout'"):
        trait_named("gout")


# ---------------------------------------------------------------------------
# SQL and parameters
# ---------------------------------------------------------------------------


def test_measurement_sql_scans_the_measurement_table_once(monkeypatch):
    # BigQuery re-executes a non-recursive CTE at every reference, so each CTE
    # downstream of the measurement scan must be referenced exactly once.
    monkeypatch.setenv("WORKSPACE_CDR", DATASET)
    sql = measurement_sql()
    assert sql.count(f"`{DATASET}.measurement`") == 1
    for common_table in ("exclusion_windows", "measurement_rows", "analyte_rows", "classified_rows", "person_days", "person_rows"):
        assert f"{common_table} AS (" in sql
        assert len(re.findall(rf"\b(?:FROM|JOIN) {common_table}\b", sql)) == 1, common_table


def test_egfr_is_the_race_free_ckd_epi_2021_equation():
    # Inker et al. 2021 (NEJM 385:1737), piecewise: 142 (Scr / kappa)^a 0.9938^age (x 1.012 for women), with
    # kappa 0.7 and a = -0.241 for women, kappa 0.9 and a = -0.302 for men, and a = -1.200 above kappa.
    ages = np.array([40.0, 75.0])
    for sex, kappa, below, sex_factor in (("female", 0.7, -0.241, 1.012), ("male", 0.9, -0.302, 1.0)):
        for creatinine in (0.5, kappa, 1.4):
            exponent = below if creatinine <= kappa else -1.2
            egfr, slopes = ckd_epi_2021(np.full(2, creatinine), ages, sex)
            # A ratio, two powers and three products on either side.
            for value, target in zip(egfr, 142.0 * (creatinine / kappa) ** exponent * 0.9938**ages * sex_factor, strict=True):
                assert value == within_rounding(target, 8)
            if creatinine == kappa:
                # At the kink, the derivative to its right.
                np.testing.assert_allclose(slopes, -1.2 * egfr / kappa, rtol=rounding_gamma(2))
            else:
                # The derivative in creatinine against a central difference. With f = c S^a, f' = a f / S and the third
                # derivative is a (a - 1) (a - 2) f / S^3, so relative to f' the truncation is step^2 |(a - 1) (a - 2)|
                # / (6 S^2), and the rounding, each side within 10 roundings of f (the shifted argument's included),
                # gamma_10 S / (|a| step).
                step = np.finfo(np.float64).eps ** (1.0 / 3.0)
                shifted = [ckd_epi_2021(np.full(2, creatinine + sign * step), ages, sex)[0] for sign in (1.0, -1.0)]
                truncation = step**2 * abs((exponent - 1.0) * (exponent - 2.0)) / (6.0 * creatinine**2)
                rounding = rounding_gamma(10) * creatinine / (abs(exponent) * step)
                np.testing.assert_allclose(slopes, (shifted[0] - shifted[1]) / (2.0 * step), rtol=truncation + rounding)
    # No race coefficient, and no sex at birth but these two.
    assert set(CKD_EPI_2021_SEX_COEFFICIENTS) == {"female", "male"}


def test_measurement_query_config_types_every_parameter():
    definition = trait_named("systolic_blood_pressure")
    config = query_config(measurement_parameters(definition))
    parameters = {parameter.name: parameter for parameter in config.query_parameters}
    assert isinstance(parameters["loinc_codes"], bigquery.ArrayQueryParameter)
    assert parameters["loinc_codes"].values == ["8480-6", "8459-0", "76534-7"]
    assert parameters["physical_measurement_concept_ids"].array_type == "INT64"
    assert parameters["physical_measurement_concept_ids"].values == [903118]
    assert parameters["excluded_source_concept_ids"].values == [903109, 903114, 903130]
    assert parameters["unit_labels"].values == ["millimeter mercury column", "no unit", "unit"]
    assert parameters["unit_scales"].array_type == "FLOAT64"
    assert parameters["treatment_atc_codes"].values == ["C02", "C03", "C07", "C08", "C09"]
    # A trait keeps every positive reading: its range parameters are typed NULLs.
    assert isinstance(parameters["plausible_low"], bigquery.ScalarQueryParameter)
    assert parameters["plausible_low"].type_ == "FLOAT64"
    assert parameters["plausible_low"].value is None and parameters["plausible_high"].value is None
    assert parameters["minimum_age_years"].value == 18
    assert parameters["window_domains"].values == []
    height = {
        parameter.name: parameter
        for parameter in query_config(measurement_parameters(trait_named("height"))).query_parameters
    }
    assert height["treatment_atc_codes"].values == []
    assert height["minimum_age_years"].value == 20.0


def test_clinical_windows_flatten_to_one_parameter_entry_per_root_concept():
    parameters = measurement_parameters(trait_named("mcv"))
    roots = list(zip(
        parameters["window_domains"][1],
        parameters["window_vocabularies"][1],
        parameters["window_concept_codes"][1],
        parameters["window_days_before"][1],
        parameters["window_days_after"][1],
        strict=True,
    ))
    assert parameters["window_days_before"][0] == "INT64"
    assert roots == [
        ("condition", "SNOMED", "93143009", 180, UNBOUNDED_WINDOW_DAYS),
        ("condition", "SNOMED", "118600007", 180, UNBOUNDED_WINDOW_DAYS),
        ("condition", "SNOMED", "109989006", 180, UNBOUNDED_WINDOW_DAYS),
        ("condition", "SNOMED", "109995007", 180, UNBOUNDED_WINDOW_DAYS),
        ("condition", "SNOMED", "425333006", 180, UNBOUNDED_WINDOW_DAYS),
        ("drug", "ATC", "L01", 0, 90),
        ("procedure", "SNOMED", "116762002", 0, 120),
        ("procedure", "CPT4", "36430", 0, 120),
    ]


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------


def test_untreated_occasions_take_precedence_and_treated_ones_are_corrected(monkeypatch):
    ldl = trait_named("ldl_cholesterol")
    rows, _levels = _synthetic_person_rows(30, level_variance=400.0, noise_variance=100.0, seed=4)
    rows += _person_rows(1001, [(50.0, 150.0), (50.5, 140.0)], treated_occasions=[(55.0, 90.0), (56.0, 85.0), (57.0, 95.0)])
    rows += _person_rows(1002, treated_occasions=[(60.0, 70.0), (61.0, 72.0)])
    rows += _person_rows(1003, excluded={"nonpositive": 2})
    occasions, training_rows, summary = _captured_occasions(monkeypatch, ldl, rows)
    by_person = {row["person_id"]: row for row in training_rows}
    assert "1003" not in by_person
    assert len(by_person) == 32
    assert by_person["1001"]["measurement_source"] == "untreated"
    assert by_person["1001"]["occasion_count"] == 2
    assert by_person["1001"]["age_at_measurement"] == np.mean([round(age * 365.25) / 365.25 for age in (50.0, 50.5)])
    assert by_person["1002"]["measurement_source"] == "treated_corrected"
    assert summary["n_persons_by_source"] == {"untreated": 31, "treated_corrected": 1}
    assert summary["n_persons_without_retained_occasion"] == 1
    assert summary["excluded_row_counts"]["nonpositive"] == 2
    assert occasions.values.shape[0] == sum(row["occasion_count"] for row in training_rows)


@pytest.mark.parametrize(
    ("trait", "treated", "expected"),
    [
        # LDL / 0.7 and SBP + 15 mmHg, occasion by occasion on the linear scale.
        ("ldl_cholesterol", [70.0, 63.0], [100.0, 90.0]),
        ("systolic_blood_pressure", [130.0, 125.0], [145.0, 140.0]),
    ],
)
def test_treatment_corrections_apply_to_every_treated_occasion(monkeypatch, trait, treated, expected):
    rows = _person_rows(1, treated_occasions=[(60.0, value) for value in treated])
    rows += _person_rows(2, [(40.0, 100.0), (41.0, 110.0)], sex_at_birth_concept_id=45880669)
    occasions, _training_rows, _summary = _captured_occasions(monkeypatch, trait_named(trait), rows)
    corrected = occasions.values[occasions.person_index == 0]
    # One division or addition each.
    for value, target in zip(corrected, expected, strict=True):
        assert value == within_rounding(target, 2)
    # The recorded values stay the treated ones, so the recording resolution is theirs; a division scales the
    # corrected reading's rounding by its derivative, 1 / 0.7.
    np.testing.assert_array_equal(occasions.recorded[occasions.person_index == 0], treated)
    slope = 1.0 / 0.7 if trait == "ldl_cholesterol" else 1.0
    np.testing.assert_array_equal(occasions.slopes, np.where(occasions.person_index == 0, slope, 1.0))


def test_treated_only_persons_are_dropped_when_no_correction_exists(monkeypatch):
    heart_rate = trait_named("heart_rate")
    rows, _levels = _synthetic_person_rows(40, level_variance=50.0, noise_variance=20.0, seed=3)
    rows += _person_rows(1000, treated_occasions=[(62.0, 62.0), (63.0, 66.0)])
    _occasions, training_rows, summary = _captured_occasions(monkeypatch, heart_rate, rows)
    assert "1000" not in {row["person_id"] for row in training_rows}
    assert summary["n_persons_treated_only_excluded"] == 1
    assert summary["n_persons"] == 40


def test_treated_occasions_for_a_trait_without_a_medication_rule_raise():
    height = trait_named("height")
    with pytest.raises(ValueError, match="without a medication rule"):
        measurement_targets(height, _person_rows(1, treated_occasions=[(50.0, 170.0)]), 1 << 28)


def test_person_occasions_gives_each_occasion_its_age_and_treatment():
    rows = _person_rows(1, [(50.0, 1.0), (51.0, 2.0)], excluded={"censored": 2}, unrecognized_unit_labels=["percent", "no unit"])
    rows += _person_rows(2, [(40.0, 3.0)], treated_occasions=[(41.0, 4.0), (42.0, 5.0)], sex_at_birth_concept_id=45880669)
    # BigQuery gives an empty array, not NULL, for a person with no occasion; DuckDB gives NULL.
    rows += [row | {"occasion_days": empty, "occasion_values": empty} for empty in ([], None) for row in _person_rows(3, excluded={"nonpositive": 1})]
    first, second, *without = person_occasions(iter(rows))
    assert first.values.tolist() == [1.0, 2.0] and first.row_count == 4 and first.person_id == "1"
    assert first.excluded_row_counts["censored"] == 2 and first.unrecognized_unit_labels == {"percent", "no unit"}
    assert first.dates.tolist() == [datetime.date(2000, 6, 30), datetime.date(2001, 7, 1)] and not first.treated.any()
    np.testing.assert_array_equal(first.ages, [18262 / 365.25, 18628 / 365.25])
    assert second.treated.tolist() == [False, True, True] and second.sex_at_birth_name == "male"
    for person in without:
        assert person.values.size == person.ages.size == person.treated.size == 0 and person.excluded_row_counts["nonpositive"] == 1


def test_occasion_design_models_age_by_sex_and_drops_columns_that_add_no_rank():
    ages = np.array([40.0, 50.0, 60.0, 70.0, 45.0, 55.0])
    female = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 1.0])
    levels = ["45880669" if value == 0.0 else "45878463" for value in female]
    design = _occasion_design(ages, female, levels)
    centered = ages - ages.mean()
    np.testing.assert_array_equal(design[:, -1], centered * female)
    assert design.shape == (6, 5)
    # One sex only: no sex indicator and no interaction column.
    assert _occasion_design(ages, np.zeros(6), ["45880669"] * 6).shape == (6, 3)
    # Four occasions cannot carry five columns: the last, the interaction, adds no rank.
    assert _occasion_design(ages[:4], female[:4], levels[:4]).shape == (4, 4)


def test_the_model_target_tracks_the_true_level_better_than_the_raw_mean():
    # The full fit, the Box-Cox exponent included.
    rows, levels = _synthetic_person_rows(150, level_variance=1.0, noise_variance=2.0, seed=7)
    definition = trait_named("mean_corpuscular_volume")
    training_rows, summary = measurement_targets(definition, rows, 1 << 28)
    people = {person.person_id: person for person in person_occasions(rows)}
    # At the fitted transform, both are compared with the true level on that scale's own standardization.
    targets = np.array([row["target"] for row in training_rows])
    raw_means = np.array([people[row["person_id"]].values.mean() for row in training_rows])
    true_levels = levels[[int(row["person_id"]) for row in training_rows]]
    assert np.corrcoef(targets, true_levels)[0, 1] > np.corrcoef(raw_means, true_levels)[0, 1]
    assert 0.0 < summary["repeatability"] < 1.0


def _replicate_rows(person_count: int, repeated: int, seed: int) -> list[dict[str, object]]:
    """Rows of a trait with one occasion per person except the first ``repeated`` persons, who have three,
    simulated from the per-occasion model (level variance 4, noise variance 1) at 0.1 resolution."""
    generator = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for person in range(person_count):
        level = generator.normal(0.0, 2.0)
        ages = generator.uniform(25.0, 80.0, 3 if person < repeated else 1)
        values = np.round(90.0 + level + generator.normal(0.0, 1.0, ages.shape[0]), 1)
        rows += _person_rows(person, [(float(age), float(value)) for age, value in zip(ages, values, strict=True)],
                             sex_at_birth_concept_id=45878463 if person % 2 else 45880669)
    return rows


def test_single_readings_give_the_transformed_reading_with_reliability_one(caplog):
    # Without replicates only tau^2 + E[s] is identified: the target is the transformed reading.
    rows = _replicate_rows(120, 0, seed=8)
    definition = trait_named("mean_corpuscular_volume")
    with caplog.at_level("INFO", logger="all_of_us.phenotypes"):
        training_rows, summary = measurement_targets(definition, rows, 1 << 28)
    assert summary["measurement_model"] == "transformed reading: no person has a repeated occasion"
    assert "no person has a repeated occasion" in caplog.text
    assert summary["level_variance"] is None and summary["repeatability"] is None
    people = {person.person_id: person for person in person_occasions(rows)}
    values = np.array([people[row["person_id"]].values[0] for row in training_rows])
    ages = np.array([people[row["person_id"]].ages[0] for row in training_rows])
    female = np.array([people[row["person_id"]].sex_at_birth_name == "female" for row in training_rows], dtype=np.float64)
    sexes = [str(people[row["person_id"]].sex_at_birth_concept_id) for row in training_rows]
    exponent, transformed = marginal_transform(values, _occasion_design(ages, female, sexes))
    assert summary["box_cox_exponent"] == exponent
    np.testing.assert_array_equal([row["target"] for row in training_rows], transformed)
    np.testing.assert_array_equal(transformed, box_cox(values, exponent)[0])
    assert all(row["target_reliability"] == 1.0 for row in training_rows)


def test_sparse_replicates_give_a_certified_split_or_the_logged_fallback(caplog, monkeypatch):
    _identity_transform_fit(monkeypatch)
    definition = trait_named("mean_corpuscular_volume")
    for repeated in (3, 60):
        caplog.clear()
        with caplog.at_level("INFO", logger="all_of_us.phenotypes"):
            training_rows, summary = measurement_targets(definition, _replicate_rows(120, repeated, seed=9), 1 << 28)
        reliabilities = np.array([row["target_reliability"] for row in training_rows])
        if summary["measurement_model"] == "per-occasion model":
            # The model's targets: every level shrunk (reliability below 1), and the split's variances reported.
            assert np.all(reliabilities < 1.0) and summary["level_variance"] > 0.0
        else:
            # Never a silent pooling: the fallback is the transformed reading, logged.
            assert summary["measurement_model"] == "transformed reading: the data do not certify the level/noise split"
            assert "do not certify the level/noise split" in caplog.text
            assert np.all(reliabilities == 1.0) and summary["level_variance"] is None
    # With half the persons replicated three times the split is identified.
    assert summary["measurement_model"] == "per-occasion model"


def test_no_statistic_of_the_occasions_is_a_trait_covariate(monkeypatch):
    # How often a trait is measured depends on its level, so adjusting the
    # genetic fit for the occasion count attenuates every effect
    # (novel-pheno Theorem 5); precision enters through target_reliability.
    assert not any("occasion" in column for column in TRAIT_COVARIATES)
    rows, _levels = _synthetic_person_rows(50, level_variance=1.0, noise_variance=1.0, seed=6)
    _occasions, training_rows, _summary = _captured_occasions(monkeypatch, trait_named("mcv"), rows)
    assert "log_occasion_count" not in training_rows[0]


def test_training_rows_carry_targets_covariates_and_sex_at_birth(monkeypatch):
    rows, _levels = _synthetic_person_rows(200, level_variance=1.0, noise_variance=1.0, seed=1)
    rows += _person_rows(900, [(50.0, 90.0)], unrecognized_unit_labels=["millimole per liter"], excluded={"unrecognized_unit": 2})
    rows += _person_rows(901, [(51.0, 91.0)], unrecognized_unit_labels=["millimole per liter", "unit_concept_id=9999"], excluded={"unrecognized_unit": 2})
    occasions, training_rows, summary = _captured_occasions(monkeypatch, trait_named("mcv"), rows)
    people = {person.person_id: person for person in person_occasions(rows)}
    female_row, male_row = training_rows[0], training_rows[1]
    ages = people[female_row["person_id"]].ages
    assert female_row["age_at_measurement"] == ages.mean()
    assert female_row["age_at_measurement_squared"] == np.mean(np.square(ages))
    assert female_row["age_at_measurement_x_female"] == ages.mean()
    assert male_row["age_at_measurement_x_female"] == 0.0
    assert female_row["occasion_count"] == ages.shape[0]
    assert (female_row["sex_at_birth_concept_id"], male_row["sex_at_birth_concept_id"]) == (45878463, 45880669)
    assert female_row["target_reliability"] == 0.5
    assert "target_inverse_normal" not in female_row
    # Persons, not days, per unrecognized unit label.
    assert summary["unrecognized_unit_person_counts"] == {"millimole per liter": 2, "unit_concept_id=9999": 1}
    assert occasions.design.shape == (occasions.values.shape[0], 5)


# ---------------------------------------------------------------------------
# Sample tables and CLI
# ---------------------------------------------------------------------------


def _identity_transform_fit(monkeypatch) -> None:
    """The occasion model at the identity transform in a 256 MiB budget, for tests of the plumbing around it (the
    exponent's search is tested in test_the_model_target_tracks_the_true_level_better_than_the_raw_mean)."""
    monkeypatch.setattr(
        "all_of_us.phenotypes.fit_occasion_model", lambda occasions, working_bytes: fit_at_exponent(occasions, 1.0, min(working_bytes, 1 << 28))
    )


def test_prepare_measurement_sample_table_writes_table_sql_and_metadata(tmp_path: Path, monkeypatch):
    _identity_transform_fit(monkeypatch)
    monkeypatch.setenv("WORKSPACE_CDR", DATASET)
    rows, _levels = _synthetic_person_rows(120, level_variance=1.0, noise_variance=1.0, seed=2)
    fake_client = _FakeBigQueryClient(rows)
    definition = trait_named("total_bilirubin")
    table_path = tmp_path / "total_bilirubin.tsv"
    prepare_sample_table(definition, table_path, fake_client)
    assert fake_client.sql == measurement_sql()
    parameters = {parameter.name: parameter for parameter in fake_client.job_config.query_parameters}
    assert parameters["loinc_codes"].values == ["1975-2"]
    table = read_table(table_path)
    assert len(table) == 120
    assert list(table[0]) == [
        "sample_id", "person_id", "target", "occasion_count", "target_reliability", "measurement_source",
        "age_at_measurement", "age_at_measurement_squared", "age_at_measurement_x_female", "sex_at_birth_concept_id",
    ]
    assert (tmp_path / "total_bilirubin.tsv.sql").read_text(encoding="utf-8").strip() == measurement_sql()
    metadata = _metadata(table_path)
    assert metadata["definition"]["canonical_name"] == "total_bilirubin"
    assert metadata["phenotype_fingerprint"] == phenotype_fingerprint(definition)
    assert metadata["covariate_columns"] == list(TRAIT_COVARIATES)
    assert metadata["analysis_scale"].startswith("Box-Cox exponent ")
    assert metadata["definition"]["treatment"] is None
    assert [window["name"] for window in metadata["definition"]["clinical_windows"]] == ["acute_hepatobiliary", "cirrhosis"]
    assert metadata["query_parameters"]["loinc_codes"] == ["1975-2"]
    assert metadata["cdr_dataset"] == DATASET
    assert metadata["n_persons"] == metadata["n_persons_with_analyte_rows"] == "120"
    assert 0.0 < metadata["repeatability"] < 1.0


def test_trait_metadata_and_log_write_no_count_of_one_to_twenty(tmp_path: Path, monkeypatch, caplog):
    _identity_transform_fit(monkeypatch)
    rows, _levels = _synthetic_person_rows(120, level_variance=1.0, noise_variance=1.0, seed=2)
    # Three persons whose only rows are censored, in a unit the trait does not know: their count is suppressed, and
    # with it the 120 kept, which 123 less it would give back; so are the rows of theirs.
    for person_id in (900, 901, 902):
        rows += _person_rows(person_id, excluded={"censored": 2, "unrecognized_unit": 1}, unrecognized_unit_labels=["percent"])
    with caplog.at_level("INFO", logger="all_of_us.phenotypes"):
        prepare_sample_table(trait_named("total_bilirubin"), tmp_path / "bilirubin.tsv", _FakeBigQueryClient(rows))
    metadata = _metadata(tmp_path / "bilirubin.tsv")
    assert metadata["n_persons_with_analyte_rows"] == "123"
    assert metadata["n_persons"] == metadata["n_persons_without_retained_occasion"] == "suppressed"
    assert metadata["n_persons_sex_at_birth_unknown"] == metadata["n_persons_treated_only_excluded"] == "0"
    assert metadata["n_persons_by_source"] == {"untreated": "suppressed"} and metadata["n_occasions"] == "suppressed"
    assert metadata["excluded_row_person_counts"]["censored"] == "1-20 (suppressed)"
    assert metadata["excluded_row_counts"]["censored"] == "suppressed" and metadata["excluded_row_counts"]["nonpositive"] == "0"
    assert metadata["unrecognized_unit_person_counts"] == {"percent": "1-20 (suppressed)"}
    assert metadata["n_measurement_rows"] == str(sum(int(row["row_count"]) for row in rows))
    assert "n_persons=suppressed" in caplog.text
    count_fields = [name for name in metadata if name.startswith("n_") or name.endswith("_counts")]
    assert _participant_counts_are_reportable([count for name in count_fields for count in _written_counts(metadata[name])])


def test_phenotype_fingerprint_changes_with_the_definition_and_the_cdr(monkeypatch):
    monkeypatch.setenv("WORKSPACE_CDR", DATASET)
    height = trait_named("height")
    fingerprint = phenotype_fingerprint(height)
    assert fingerprint == phenotype_fingerprint(height)
    assert fingerprint != phenotype_fingerprint(dataclasses.replace(height, minimum_age_years=21.0))
    assert fingerprint != phenotype_fingerprint(disease_named("gout"))
    # A disease's lab criterion reads a trait's definition: kidney disease is not current once the eGFR's changes.
    kidney = phenotype_fingerprint(disease_named("chronic_kidney_disease"))
    egfr = trait_named("egfr")
    changed = [dataclasses.replace(egfr, loinc_codes=egfr.loinc_codes[:1]) if trait is egfr else trait for trait in MEASUREMENT_DEFINITIONS]
    monkeypatch.setattr("all_of_us.phenotypes.MEASUREMENT_DEFINITIONS", tuple(changed))
    assert kidney != phenotype_fingerprint(disease_named("chronic_kidney_disease"))
    monkeypatch.setenv("WORKSPACE_CDR", "fc-aou-cdr-prod-ct.C2025Q4R5")
    assert fingerprint != phenotype_fingerprint(height)


def test_phenotype_fingerprint_reads_the_statement_not_its_comments_or_layout(monkeypatch):
    monkeypatch.setenv("WORKSPACE_CDR", DATASET)
    gout = disease_named("gout")

    def fingerprint(sql: str) -> str:
        monkeypatch.setattr("all_of_us.phenotypes.disease_sql", lambda: sql)
        return phenotype_fingerprint(gout)

    statement = fingerprint("SELECT a\nFROM `t`\nWHERE b = 'Consent -- PII'")
    assert statement == fingerprint("SELECT a  -- the person's own\n  -- a second line\n  FROM `t` WHERE b = 'Consent -- PII'")
    for changed in ("Consent --  PII", "Consent", "consent -- PII"):
        assert statement != fingerprint(f"SELECT a\nFROM `t`\nWHERE b = '{changed}'")
    assert statement != fingerprint("SELECT a\nFROM `t`\n-- WHERE b = 'Consent -- PII'")
