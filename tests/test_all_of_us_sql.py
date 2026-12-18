"""Execute the All of Us phenotype queries on synthetic OMOP CDM v5.4 tables.

The BigQuery queries from measurement_sql and
disease_sql are transpiled to DuckDB with sqlglot, their
@parameters replaced by the literal values of the parameter builders, and run
against in-memory tables laid out as `aou_workspace.cdr_dataset.<table>`. Each
test checks the per-person output rows against values computed independently
here.
"""
from __future__ import annotations

import datetime
import math
from types import SimpleNamespace

import numpy as np
import pytest
import sqlglot
from sqlglot.optimizer.scope import traverse_scope

from all_of_us.phenotypes import PersonOccasions, _reported_trait_counts, cases_and_controls, measurement_targets, person_occasions
from all_of_us.trait_definitions import DISEASE_DEFINITIONS, disease_named, disease_of, trait_named
from all_of_us.trait_queries import check_diagnosis_codes, diagnosis_codes_sql, disease_sql, measurement_sql
from tests.made_up_cdr import CONCEPTS, CONCEPT_ANCESTORS, DATASET, FEMALE, MALE, PAIN, SELF_REPORT_TYPE, SYNTHETIC_CONCEPTS, SYNTHETIC_CONCEPT_ANCESTORS, _Cdr, _date, cdr  # noqa: F401
from tests.oracles import fit_at_exponent
from tests.phenotype_bounds import sampling_bound, within_rounding


def _identity_transform_fit(monkeypatch) -> None:
    """The occasion model at the identity transform, for tests of the SQL feeding it (the exponent's search is
    tested in tests/test_all_of_us_phenotypes.py)."""
    monkeypatch.setattr("all_of_us.phenotypes.fit_occasion_model", lambda occasions: fit_at_exponent(occasions, 1.0))


# A plain trait's occasion value: the unit conversion (2) and the same-day mean (2).
_IDENTITY_OPERATIONS = 4
# An eGFR reading of given creatinine and age: the ratio (1), two powers (4), the age term's power (2) and four
# products (4).
_EGFR_OPERATIONS = 11


def _age(date: str, year_of_birth: int) -> float:
    return (_date(date) - datetime.date(year_of_birth, 7, 1)).days / 365.25


def _ckd_epi_2021(creatinine_mg_dl: float, age: float, female: bool) -> float:
    kappa, alpha, sex_factor = (0.7, -0.241, 1.012) if female else (0.9, -0.302, 1.0)
    ratio = creatinine_mg_dl / kappa
    return 142.0 * min(ratio, 1.0) ** alpha * max(ratio, 1.0) ** -1.2 * 0.9938**age * sex_factor


def _excluded(person: PersonOccasions) -> dict[str, int]:
    return {reason: count for reason, count in person.excluded_row_counts.items() if count}


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------


def test_row_rules_units_and_same_day_collapse(cdr: _Cdr):
    egfr = trait_named("egfr_ckd_epi_2021")
    cdr.person(1, 1960, FEMALE)
    cdr.measurement(1, "2015-03-01", 0.8)
    cdr.measurement(1, "2015-03-01", 0.9, unit_concept_id=None)
    cdr.measurement(1, "2016-05-10", 1.0, operator_concept_id=4172703, source_concept_id=3016723, concept_id=0)
    # 25 mg/dL is a gross value, which a trait keeps for its noise density to weigh.
    cdr.measurement(1, "2017-01-01", 25.0)
    cdr.measurement(1, "2017-01-15", 0.0)
    cdr.measurement(1, "2017-02-01", 0.3, operator_concept_id=4171756)
    cdr.measurement(1, "2017-03-01", 0.2, value_source_value="<0.2")
    cdr.measurement(1, "2017-04-01", 0.07, unit_concept_id=8753)
    cdr.measurement(1, "2017-05-01", 0.9, unit_concept_id=8554)
    cdr.measurement(1, "2017-08-01", 0.9, type_concept_id=SELF_REPORT_TYPE)
    cdr.measurement(1, "2018-01-01", None)
    cdr.measurement(1, "2018-02-01", 95.0, concept_id=3004501)
    cdr.person(2, 2000, MALE)
    cdr.measurement(2, "2015-01-01", 0.6)
    cdr.measurement(2, "2020-06-01", 1.1)
    cdr.measurement(2, "2021-06-01", 0.9)
    cdr.person(3, 1970, 903096)
    cdr.measurement(3, "2020-01-01", 1.0)

    people = cdr.measurement_people(egfr)
    assert set(people) == {"1", "2", "3"}

    first = people["1"]
    # A row whose standard concept is unmapped (0) still counts through its source LOINC.
    assert first.row_count == 10
    assert _excluded(first) == {"censored": 2, "unrecognized_unit": 2, "nonpositive": 1, "self_reported": 1}
    assert sorted(first.unrecognized_unit_labels) == ["millimole per liter", "percent"]
    # 2015-03-01 has two rows (mg/dL and no unit): one occasion, the mean of their creatinine on the linear scale.
    ages = [_age(date, 1960) for date in ("2015-03-01", "2016-05-10", "2017-01-01")]
    assert first.dates.tolist() == [_date("2015-03-01"), _date("2016-05-10"), _date("2017-01-01")]
    for value, target in zip(first.values, (0.85, 1.0, 25.0), strict=True):
        assert value == within_rounding(target, _IDENTITY_OPERATIONS)
    for age, target in zip(first.ages, ages, strict=True):
        assert age == within_rounding(target, 1)
    assert not first.treated.any()
    assert first.sex_at_birth_name == "female"

    second = people["2"]
    assert _excluded(second) == {"under_minimum_age": 1}
    for value, target in zip(second.values, (1.1, 0.9), strict=True):
        assert value == within_rounding(target, _IDENTITY_OPERATIONS)

    # The query keeps creatinine whatever the sex at birth; the eGFR equation, which needs it, is applied in Python.
    third = people["3"]
    assert _excluded(third) == {}
    assert third.values.size == 1


def test_egfr_readings_are_the_ckd_epi_2021_equation_of_each_days_creatinine(cdr: _Cdr, monkeypatch):
    egfr = trait_named("egfr_ckd_epi_2021")
    for person_id, sex, creatinine in ((1, FEMALE, (0.6, 1.3)), (2, MALE, (0.8, 1.5)), (3, 903096, (1.0, 2.0))):
        cdr.person(person_id, 1960, sex)
        for year, value in zip((2015, 2016), creatinine, strict=True):
            cdr.measurement(person_id, f"{year}-03-01", value)
    cdr.measurement(1, "2015-03-01", 0.7, unit_concept_id=None)
    captured: dict[str, object] = {}

    def stand_in(occasions):
        captured["occasions"] = occasions
        persons = occasions.person_count
        return type("Fit", (), {
            "exponent": 1.0, "level_variance": 1.0, "noise_second_moment": 1.0, "log_evidence": 0.0, "repeatability": 0.5, "repeatability_deviation": 0.1,
            "gross_error": np.zeros(occasions.values.size),
            "level_mean": np.arange(1.0, persons + 1.0), "reliability": np.arange(1.0, persons + 1.0) / 8.0,
        })()

    monkeypatch.setattr("all_of_us.phenotypes.fit_occasion_model", stand_in)
    rows = cdr.measurement_rows(egfr)
    training_rows, summary = measurement_targets(egfr, rows)
    # A skipped sex at birth is not guessed: the eGFR is not one value, so the trait leaves the person out.
    assert [(row["person_id"], row["target"], row["target_reliability"]) for row in training_rows] == [("1", 1.0, 0.125), ("2", 2.0, 0.25)]
    assert summary["n_persons_sex_at_birth_unknown"] == 1
    # Each day's creatinine (the same-day mean of 0.6 and 0.7 on the first) through the person's own equation.
    people = {person.person_id: person for person in person_occasions(rows)}
    expected = [
        _ckd_epi_2021(creatinine, age, female=person_id == "1")
        for person_id in ("1", "2")
        for creatinine, age in zip(people[person_id].values, people[person_id].ages, strict=True)
    ]
    assert people["1"].values[0] == within_rounding(0.65, _IDENTITY_OPERATIONS)
    occasions = captured["occasions"]
    for value, target in zip(occasions.values, expected, strict=True):
        assert value == within_rounding(target, _EGFR_OPERATIONS)
    # The recording resolution is creatinine's, the smallest gap between 0.65, 0.8, 1.3 and 1.5 mg/dL, carried to each
    # eGFR by the equation's derivative: the exponent of creatinine on its side of kappa times eGFR over creatinine.
    np.testing.assert_array_equal(occasions.recorded, np.concatenate([people["1"].values, people["2"].values]))
    assert occasions.resolution == within_rounding(0.15, _IDENTITY_OPERATIONS, (0.65 + 0.8) / 0.15)
    for slope, exponent, value, creatinine in zip(occasions.slopes, (-0.241, -1.2, -0.302, -1.2), occasions.values, occasions.recorded, strict=True):
        assert slope == within_rounding(exponent * value / creatinine, 2)


def test_acute_care_windows_span_thirty_days_around_each_stay(cdr: _Cdr):
    mcv = trait_named("mcv")
    cdr.person(1, 1960, FEMALE)
    cdr.visit(1, 8717, "2017-06-01", "2017-06-05")
    cdr.visit(1, 262, "2019-01-10", "2019-01-10")
    cdr.visit(1, 9202, "2020-01-10", "2020-01-10")
    for date, value in (
        ("2017-05-01", 80.0),  # 31 days before admission: kept
        ("2017-05-02", 81.0),  # 30 days before: excluded
        ("2017-06-03", 82.0),  # during the stay: excluded
        ("2017-07-05", 83.0),  # 30 days after discharge: excluded
        ("2017-07-06", 84.0),  # 31 days after: kept
        ("2019-01-20", 85.0),  # 10 days after an ER-and-inpatient visit: excluded
        ("2020-01-10", 86.0),  # at an outpatient visit: kept
    ):
        cdr.measurement(1, date, value, concept_id=3023599, unit_concept_id=8583)
    person = cdr.measurement_people(mcv)["1"]
    assert _excluded(person) == {"acute_care": 4}
    np.testing.assert_array_equal(person.values, [80.0, 84.0, 86.0])


def test_pregnancy_windows_come_from_conditions_and_antenatal_observations(cdr: _Cdr):
    mcv = trait_named("mcv")
    cdr.person(1, 1985, FEMALE)
    cdr.condition(1, 4299535, "2019-06-01")
    cdr.condition(1, 4243056, "2012-01-01")
    cdr.observation(1, 4047564, "2023-01-01")
    for date, value in (
        ("2018-08-12", 80.0),  # 293 days before the pregnancy code: excluded
        ("2018-08-10", 81.0),  # 295 days before: kept
        ("2020-06-13", 82.0),  # 378 days after: excluded
        ("2020-06-14", 83.0),  # 379 days after: kept
        ("2012-02-01", 84.0),  # after a "Not pregnant" finding: kept
        ("2023-02-01", 85.0),  # after routine antenatal care (observation): excluded
    ):
        cdr.measurement(1, date, value, concept_id=3023599, unit_concept_id=8583)
    person = cdr.measurement_people(mcv)["1"]
    assert _excluded(person) == {"pregnancy": 3}
    np.testing.assert_array_equal(np.sort(person.values), [81.0, 83.0, 84.0])


def test_clinical_windows_cover_conditions_procedures_and_drugs(cdr: _Cdr):
    mcv = trait_named("mcv")
    cdr.person(1, 1960, MALE)
    cdr.procedure(1, 2788717, "2016-01-01")  # ICD10PCS transfusion, a descendant of the SNOMED root
    cdr.procedure(1, 2108119, "2017-01-01")  # CPT 36430
    cdr.drug(1, 1305058, "2018-01-01")  # methotrexate (L01)
    cdr.condition(1, 317510, "2020-01-01")  # leukemia: excluded from 180 days before, forever after
    for date, value in (
        ("2015-12-31", 90.0),  # kept
        ("2016-04-30", 91.0),  # 120 days after the transfusion: excluded
        ("2016-05-01", 92.0),  # 121 days after: kept
        ("2017-03-01", 93.0),  # after the CPT transfusion: excluded
        ("2018-03-31", 94.0),  # 89 days after methotrexate: excluded
        ("2018-04-02", 95.0),  # 91 days after: kept
        ("2019-07-06", 96.0),  # 179 days before leukemia: excluded
        ("2019-07-01", 97.0),  # 184 days before: kept
        ("2024-01-01", 98.0),  # after leukemia: excluded
    ):
        cdr.measurement(1, date, value, concept_id=3023599, unit_concept_id=8583)
    person = cdr.measurement_people(mcv)["1"]
    assert _excluded(person) == {"clinical_exclusion": 5}
    np.testing.assert_array_equal(np.sort(person.values), [90.0, 92.0, 95.0, 97.0])


def test_diabetes_removes_every_hba1c_value_of_the_person(cdr: _Cdr):
    hba1c = trait_named("hba1c")
    cdr.person(1, 1960, FEMALE)
    cdr.condition(1, 201826, "2021-01-01")
    cdr.person(2, 1960, FEMALE)
    cdr.drug(2, 1503297, "2021-01-01")
    cdr.person(3, 1960, FEMALE)
    for person_id in (1, 2, 3):
        cdr.measurement(person_id, "2015-01-01", 5.6, concept_id=3004410, unit_concept_id=8554)
        cdr.measurement(person_id, "2016-01-01", 5.8, concept_id=3004410, unit_concept_id=None)
    ifcc = 53.0
    cdr.measurement(3, "2017-01-01", ifcc, concept_id=3004410, unit_concept_id=91000053)
    people = cdr.measurement_people(hba1c)
    assert _excluded(people["1"]) == {"clinical_exclusion": 2}
    assert _excluded(people["2"]) == {"clinical_exclusion": 2}
    assert _excluded(people["3"]) == {}
    *in_percent, converted = people["3"].values
    assert in_percent == [5.6, 5.8]
    # IFCC = 10.93 * NGSP - 23.50, so 53 mmol/mol is NGSP 7.0%. The two published
    # equations are rounded forms of one line, so they agree to half a unit in the
    # last digit of each of their four coefficients.
    coefficient_rounding = 0.000005 * ifcc + 0.0005 + 0.005 / 10.93 + 0.005 * (ifcc + 23.50) / 10.93**2
    assert abs(converted - (ifcc + 23.50) / 10.93) <= coefficient_rounding


def test_physical_measurements_use_protocol_means_and_convert_inches(cdr: _Cdr):
    height = trait_named("height")
    systolic = trait_named("sbp")
    cdr.person(1, 1960, MALE)
    # Enrollment height (PPI source concept, cm) and EHR heights in inches and with no unit.
    cdr.measurement(1, "2018-05-01", 180.0, concept_id=903133, source_concept_id=903133, unit_concept_id=8582)
    cdr.measurement(1, "2019-05-01", 71.0, concept_id=3036277, unit_concept_id=9330)
    cdr.measurement(1, "2020-05-01", 70.0, concept_id=3036277, unit_concept_id=0)
    # Enrollment blood pressure: the protocol mean counts, the individual readings do not.
    cdr.measurement(1, "2018-05-01", 131.0, concept_id=903118, source_concept_id=903118, unit_concept_id=8876)
    cdr.measurement(1, "2018-05-01", 150.0, concept_id=3004249, source_concept_id=903109, unit_concept_id=8876)
    cdr.measurement(1, "2019-05-01", 125.0, concept_id=3004249, unit_concept_id=None)
    heights = cdr.measurement_people(height)["1"]
    for value, target in zip(heights.values, [180.0, 71.0 * 2.54000508, 70.0 * 2.54], strict=True):
        assert value == within_rounding(target, _IDENTITY_OPERATIONS)
    pressures = cdr.measurement_people(systolic)["1"]
    assert pressures.row_count == 2
    np.testing.assert_array_equal(pressures.values, [131.0, 125.0])


def test_occasions_on_or_after_the_first_exposure_are_treated(cdr: _Cdr):
    ldl = trait_named("ldl_cholesterol")
    cdr.person(1, 1950, MALE)
    cdr.drug(1, 1545958, "2018-01-01")
    cdr.drug(1, 1545958, "2019-01-01")
    cdr.measurement(1, "2017-06-01", 160.0, concept_id=3028437)
    cdr.measurement(1, "2018-01-01", 110.0, concept_id=3028437)
    cdr.measurement(1, "2018-06-01", 90.0, concept_id=3028437)
    cdr.person(2, 1955, FEMALE)
    cdr.measurement(2, "2017-06-01", 104.0, concept_id=3028437, unit_concept_id=None)
    people = cdr.measurement_people(ldl)
    treated_person = people["1"]
    np.testing.assert_array_equal(treated_person.values, [160.0, 110.0, 90.0])
    np.testing.assert_array_equal(treated_person.treated, [False, True, True])
    np.testing.assert_array_equal(people["2"].values, [104.0])
    assert not people["2"].treated.any()


def _mcv_cohort(cdr: _Cdr, generator: np.random.Generator, persons: int) -> dict[str, float]:
    """MCV readings recorded to 0.1 fL, as analyzers report them; returns each person's true effect."""
    effects = {}
    for person_id in range(1, persons + 1):
        cdr.person(person_id, int(generator.integers(1940, 1990)), FEMALE if person_id % 2 else MALE)
        effects[str(person_id)] = generator.normal(0.0, 5.0)
        for occasion in range(int(generator.integers(1, 6))):
            cdr.measurement(
                person_id,
                f"{2010 + occasion}-0{1 + occasion}-15",
                round(90.0 + effects[str(person_id)] + generator.normal(0.0, 3.0), 1),
                concept_id=3023599,
                unit_concept_id=8583,
            )
    return effects


def test_query_rows_feed_the_target_builder_end_to_end(cdr: _Cdr, monkeypatch):
    _identity_transform_fit(monkeypatch)
    generator = np.random.default_rng(0)
    mcv = trait_named("mean_corpuscular_volume")
    effects = _mcv_cohort(cdr, generator, 150)
    training_rows, summary = measurement_targets(mcv, cdr.measurement_rows(mcv))
    assert summary["n_persons"] == 150
    targets = np.array([row["target"] for row in training_rows])
    true_effects = np.array([effects[row["person_id"]] for row in training_rows])
    # The target correlates with the true effect by about the root mean reliability.
    reliability = np.array([row["target_reliability"] for row in training_rows])
    expected_correlation = float(np.sqrt(reliability.mean()))
    correlation_standard_error = (1.0 - expected_correlation**2) / np.sqrt(len(training_rows))
    assert np.corrcoef(targets, true_effects)[0, 1] > expected_correlation - sampling_bound(correlation_standard_error)


def test_gross_errors_reach_the_model_and_are_downweighted_by_its_learned_density(cdr: _Cdr, monkeypatch):
    # Typos of x10 in MCV: the trait keeps them (no plausible range) and the learned noise density keeps them from
    # moving a person's level. Both fits at the identity transform, so their levels share a scale.
    _identity_transform_fit(monkeypatch)
    generator = np.random.default_rng(5)
    mcv = trait_named("mean_corpuscular_volume")
    clean = _Cdr()
    clean.connection.execute(f"SET search_path = '{DATASET}'")
    effects = _mcv_cohort(cdr, generator, 150)
    _mcv_cohort(clean, np.random.default_rng(5), 150)
    typo_people = [str(person_id) for person_id in range(1, 151, 15)]
    for position, person_id in enumerate(typo_people):
        cdr.measurement(int(person_id), f"2019-0{1 + position % 9}-20", round(10.0 * (90.0 + effects[person_id]), 1), concept_id=3023599, unit_concept_id=8583)
    contaminated_rows, contaminated_summary = measurement_targets(mcv, cdr.measurement_rows(mcv))
    clean_rows, clean_summary = measurement_targets(mcv, clean.measurement_rows(mcv))
    assert contaminated_summary["n_occasions"] == clean_summary["n_occasions"] + len(typo_people)
    # The metadata say how many people have one, as a count of people may be written, and the repeatability stays that of the ordinary readings.
    typos = len(typo_people) / contaminated_summary["n_occasions"]
    assert (contaminated_summary["n_persons_with_gross_errors"], contaminated_summary["gross_error_share"]) == (len(typo_people), pytest.approx(typos))
    assert (clean_summary["n_persons_with_gross_errors"], clean_summary["gross_error_share"]) == (0, 0.0)
    assert abs(contaminated_summary["repeatability"] - clean_summary["repeatability"]) < clean_summary["repeatability_sd"]
    written = [_reported_trait_counts(summary) for summary in (contaminated_summary, clean_summary)]
    assert [each["n_persons_with_gross_errors"] for each in written] == ["1-20 (suppressed)", "0"]
    assert [each["gross_error_share"] for each in written] == ["suppressed", 0.0]
    contaminated = {row["person_id"]: row for row in contaminated_rows}
    reference = {row["person_id"]: row for row in clean_rows}
    level_variance = contaminated_summary["level_variance"]
    for person_id in typo_people:
        # Within one posterior standard deviation of the person's level in the fit without the typo.
        sd = np.sqrt(level_variance * (1.0 - contaminated[person_id]["target_reliability"]))
        assert abs(contaminated[person_id]["target"] - reference[person_id]["target"]) < sd


# ---------------------------------------------------------------------------
# Diseases
# ---------------------------------------------------------------------------


def _observed_with_early_ehr(cdr: _Cdr, person_id: int, year_of_birth: int, sex: int) -> None:
    """A person observed 2010-2024 with the five early condition dates the EHR-depth floor needs."""
    cdr.person(person_id, year_of_birth, sex)
    cdr.observation_period(person_id, "2010-01-01", "2024-01-01")
    for month in range(2, 7):
        cdr.condition(person_id, PAIN, f"2010-0{month}-01")


def test_type2_diabetes_cases_need_two_dates_or_non_metformin_support(cdr: _Cdr):
    type2_diabetes = disease_named("t2d")
    for person_id in range(1, 8):
        _observed_with_early_ehr(cdr, person_id, 1950 + person_id, FEMALE if person_id % 2 else MALE)
    cdr.condition(1, 201826, "2015-01-01")
    cdr.condition(1, 201826, "2015-01-01")
    cdr.condition(1, 201826, "2016-01-01")
    cdr.condition(2, 201826, "2016-01-01")
    cdr.drug(2, 91000002, "2016-02-01")  # one code + a sulfonylurea: a case
    cdr.condition(3, 201826, "2017-01-01")
    cdr.drug(3, 1503297, "2017-02-01")  # one code + metformin only: neither
    cdr.condition(4, 201820, "2018-01-01")  # unspecified diabetes: not a control
    cdr.drug(5, 1503297, "2019-01-01")  # metformin without a code: not a control
    cdr.condition(6, 201826, "2015-01-01")
    cdr.condition(6, 201254, "2015-06-01")  # type 1 diabetes: ambiguous

    rows = cdr.disease_rows(type2_diabetes)
    assert rows["1"]["phenotype_occurrence_count"] == 2
    assert rows["1"]["age_at_first_condition"] == within_rounding(_age("2015-01-01", 1951), 1)
    assert rows["1"]["year_of_birth"] == 1951
    assert rows["2"]["case_medication_dates"] == 1
    assert rows["3"]["case_medication_dates"] == 0
    assert rows["3"]["has_control_exclusion_medication"] is True
    assert rows["4"]["has_control_exclusion_code"] is True
    assert rows["5"]["has_control_exclusion_medication"] is True
    assert rows["7"]["has_control_exclusion_medication"] is False

    training_rows, counts = cases_and_controls(type2_diabetes, list(rows.values()), [{}])
    assert {row["person_id"]: row["target"] for row in training_rows} == {"1": 1, "2": 1, "7": 0}
    assert counts["n_excluded_one_date"] == 1
    assert counts["n_excluded_control_exclusion"] == 2
    assert counts["n_excluded_ambiguous_code"] == 1


def test_diagnosis_roots_distinct_drug_dates_and_case_procedures(cdr: _Cdr):
    for person_id in range(1, 6):
        _observed_with_early_ehr(cdr, person_id, 1950, FEMALE)
    cdr.condition(1, 91000003, "2015-01-01")
    cdr.condition(1, 91000004, "2016-01-01")  # atrial fibrillation then flutter: two dates of the disease
    cdr.condition(2, 91000010, "2015-01-01")
    cdr.drug(2, 91000009, "2015-02-01")
    cdr.drug(2, 91000009, "2015-02-01")
    cdr.drug(2, 91000009, "2015-05-01")  # levothyroxine on two distinct dates
    cdr.procedure(3, 91000006, "2019-04-01")  # cataract extraction alone
    cdr.condition(4, 91000005, "2018-01-01")
    cdr.condition(4, 91000005, "2019-01-01")
    cdr.condition(4, 91000007, "2019-01-01")  # congenital cataract: ambiguous
    cdr.procedure(5, 91000052, "2020-06-01")  # a CPT-4 cataract extraction alone

    atrial_fibrillation = cdr.disease_rows(disease_named("afib"))
    assert atrial_fibrillation["1"]["phenotype_occurrence_count"] == 2
    hypothyroidism = cdr.disease_rows(disease_named("hypothyroidism"))
    assert hypothyroidism["2"]["case_medication_dates"] == 2
    assert hypothyroidism["2"]["has_control_exclusion_medication"] is True
    cataract_definition = disease_named("cataract")
    cataract = cdr.disease_rows(cataract_definition)
    assert cataract["3"]["case_procedure_dates"] == 1
    assert cataract["3"]["age_at_first_case_procedure"] == within_rounding(_age("2019-04-01", 1950), 1)
    assert cataract["4"]["has_ambiguous_code"] is True

    training_rows, counts = cases_and_controls(cataract_definition, list(cataract.values()), [])
    assert {row["person_id"]: row["target"] for row in training_rows} == {"1": 0, "2": 0, "3": 1, "5": 1}
    assert counts["n_cases_by_evidence"] == {"procedure": 2} and counts["n_excluded_ambiguous_code"] == 1


def test_everyone_observed_is_a_row_with_their_first_and_last_dates(cdr: _Cdr):
    # Person 1 has three observation periods and nothing else on record, not even a sex at birth.
    cdr.person(1, 1950, None)
    for start, end in (("2012-01-01", "2015-01-01"), ("2010-01-01", "2024-01-01"), ("2016-01-01", "2020-01-01")):
        cdr.observation_period(1, start, end)
    cdr.person(2, 1950, FEMALE)
    cdr.observation_period(2, "2010-01-01", "2024-01-01")
    for date in ("2019-04-01", "2017-04-01", "2018-04-01"):
        cdr.procedure(2, 91000006, date)
    rows = cdr.disease_rows(disease_named("cataract"))
    assert (rows["1"]["observation_start_date"], rows["1"]["observation_end_date"]) == (_date("2010-01-01"), _date("2024-01-01"))
    assert rows["1"]["sex_at_birth_name"] is None and rows["1"]["condition_dates"] == rows["1"]["case_procedure_dates"] == 0
    assert rows["2"]["case_procedure_dates"] == 3
    assert rows["2"]["age_at_first_case_procedure"] == within_rounding(_age("2017-04-01", 1950), 1)


def test_egfr_lab_criterion_counts_retained_occasions_below_sixty(cdr: _Cdr):
    kidney = disease_named("ckd")
    egfr_criterion, albuminuria_criterion = kidney.lab_criteria
    for person_id in (1, 2, 3):
        _observed_with_early_ehr(cdr, person_id, 1960, FEMALE)
    # Person 1: eGFR about 44 and 41 (creatinine 1.4 and 1.5 mg/dL at 54), 151 days
    # apart, then a normal value: a case by the lab criterion.
    cdr.measurement(1, "2015-01-10", 1.4)
    cdr.measurement(1, "2015-06-10", 1.5)
    cdr.measurement(1, "2016-01-10", 0.7)
    # Person 2: one low value outside the hospital and one during an inpatient
    # stay (acute kidney injury), which never counts.
    cdr.measurement(2, "2015-01-10", 1.6)
    cdr.visit(2, 9201, "2016-03-01", "2016-03-05")
    cdr.measurement(2, "2016-03-02", 3.0)
    # Person 3: staged chronic kidney disease on two dates.
    cdr.condition(3, 91000012, "2017-01-01")
    cdr.condition(3, 91000012, "2018-01-01")

    # Person 4: creatinine 25 mg/dL twice, outside the criterion's plausible range: no evidence, although the
    # eGFR trait keeps such readings for its noise density.
    _observed_with_early_ehr(cdr, 4, 1960, FEMALE)
    cdr.measurement(4, "2015-01-10", 25.0)
    cdr.measurement(4, "2015-06-10", 25.0)
    # Sex at birth skipped: each eGFR lies between the female and male equations' values. Person 5's creatinine of
    # 1.2 mg/dL at 54 is an eGFR of about 54 by the female equation and 72 by the male one, so it may be below 60
    # but need not be: never a control, nor a case. Person 6's 2.0 mg/dL is below 60 by both: a case.
    for person_id, creatinine in ((5, 1.2), (6, 2.0)):
        _observed_with_early_ehr(cdr, person_id, 1960, 903096)
        cdr.measurement(person_id, "2015-01-10", creatinine)
        cdr.measurement(person_id, "2015-06-10", creatinine)
    egfr_evidence = cdr.lab_evidence(egfr_criterion)
    assert egfr_evidence["1"] == {
        "qualifying_occasion_count": 2, "first_qualifying_date": _date("2015-01-10"), "last_qualifying_date": _date("2015-06-10"),
    }
    assert egfr_evidence["2"]["qualifying_occasion_count"] == 1
    assert "3" not in egfr_evidence and "4" not in egfr_evidence
    assert cdr.measurement_people(trait_named("egfr"))["4"].values.shape == (2,)
    assert egfr_evidence["5"] == {"qualifying_occasion_count": 0, "first_qualifying_date": None, "last_qualifying_date": None}
    assert egfr_evidence["6"]["qualifying_occasion_count"] == 2

    rows = list(cdr.disease_rows(kidney).values())
    training_rows, counts = cases_and_controls(kidney, rows, [egfr_evidence, {}])
    assert {row["person_id"]: row["target"] for row in training_rows} == {"1": 1, "3": 1, "4": 0, "6": 1}
    assert counts["n_cases_by_evidence"] == {"diagnosis": 1, "lab": 2} and counts["n_excluded_lab_evidence"] == 2
    assert albuminuria_criterion.measurement == "urine_albumin_creatinine_ratio"


def test_hypertension_cases_need_codes_first_line_support_or_repeated_systolic_readings_of_160(cdr: _Cdr):
    hypertension = disease_named("hypertension")
    for person_id in range(1, 12):
        _observed_with_early_ehr(cdr, person_id, 1950 + person_id, FEMALE if person_id % 2 else MALE)
    cdr.condition(1, 320128, "2015-01-01")
    cdr.condition(1, 320128, "2016-01-01")  # essential hypertension on two dates: a case
    cdr.condition(2, 91000014, "2015-01-01")
    cdr.drug(2, 91000020, "2015-02-01")  # hypertensive heart disease (filed apart) + lisinopril: a case
    cdr.condition(3, 320128, "2015-01-01")
    cdr.drug(3, 1307046, "2015-02-01")  # one code + metoprolol, a beta blocker that confirms nothing: neither
    cdr.drug(4, 1307046, "2015-02-01")  # metoprolol without a code: not a control
    cdr.condition(5, 320128, "2015-01-01")
    cdr.condition(5, 320128, "2019-01-01")
    cdr.condition(5, 91000016, "2016-03-01")  # pre-eclampsia: ambiguous, whatever else is coded
    cdr.condition(6, 91000017, "2015-01-01")
    cdr.condition(6, 91000017, "2016-01-01")  # secondary hypertension: ambiguous
    cdr.condition(7, 91000018, "2015-01-01")  # an elevated reading without a diagnosis: not a control
    # Systolic readings (mmHg): person 8's two of 160 or more make a case; person 9's 150 and 155 are past the
    # guidelines' 140 but not this criterion's 160, so person 9 is a control; person 10's single 162 is no case
    # and no control.
    for person_id, readings in ((8, (165.0, 172.0)), (9, (150.0, 155.0)), (10, (162.0, 128.0))):
        for date, value in zip(("2016-04-01", "2017-04-01"), readings, strict=True):
            cdr.measurement(person_id, date, value, concept_id=3004249, unit_concept_id=8876)
    [systolic] = hypertension.lab_criteria
    evidence = cdr.lab_evidence(systolic)
    assert {person: row["qualifying_occasion_count"] for person, row in evidence.items()} == {"8": 2, "10": 1}

    rows = cdr.disease_rows(hypertension)
    assert rows["2"]["phenotype_occurrence_count"] == 1 and rows["2"]["case_medication_dates"] == 1
    assert rows["3"]["case_medication_dates"] == 0 and rows["3"]["has_control_exclusion_medication"] is True
    assert rows["5"]["has_ambiguous_code"] is True and rows["6"]["has_ambiguous_code"] is True
    assert rows["7"]["has_control_exclusion_code"] is True

    training_rows, counts = cases_and_controls(hypertension, list(rows.values()), [evidence])
    assert {row["person_id"]: row["target"] for row in training_rows} == {"1": 1, "2": 1, "8": 1, "9": 0, "11": 0}
    assert counts["n_cases_by_evidence"] == {"diagnosis": 2, "lab": 1} and counts["n_excluded_lab_evidence"] == 1
    assert counts["n_excluded_ambiguous_code"] == 2 and counts["n_excluded_one_date"] == 1
    assert counts["n_excluded_control_exclusion"] == 2


def test_coronary_artery_disease_cases_come_from_codes_or_revascularization(cdr: _Cdr):
    coronary = disease_named("coronary_artery_disease")
    for person_id in range(1, 10):
        _observed_with_early_ehr(cdr, person_id, 1945 + person_id, MALE if person_id % 2 else FEMALE)
    cdr.condition(1, 91000025, "2015-01-01")
    cdr.condition(1, 91000025, "2016-01-01")  # coronary arteriosclerosis, filed apart from ischemic heart disease
    cdr.condition(2, 91000022, "2015-01-01")
    cdr.condition(2, 91000025, "2015-06-01")  # myocardial infarction, then arteriosclerosis: two dates of the disease
    cdr.procedure(3, 91000027, "2018-03-01")  # percutaneous coronary intervention alone: a case
    cdr.condition(4, 91000022, "2015-01-01")  # one date: neither
    cdr.condition(5, 91000026, "2015-01-01")  # coronary artery stenosis: not a control
    cdr.drug(6, 91000029, "2015-01-01")  # isosorbide mononitrate without a code: not a control
    cdr.condition(7, 91000023, "2015-01-01")
    cdr.condition(7, 91000023, "2015-01-03")  # type 2 (demand) myocardial infarction: ambiguous
    cdr.procedure(9, 91000051, "2019-05-01")  # a CPT-4 coronary stent alone: a case

    rows = cdr.disease_rows(coronary)
    assert rows["2"]["phenotype_occurrence_count"] == 2
    assert rows["3"]["case_procedure_dates"] == 1
    assert rows["7"]["phenotype_occurrence_count"] == 2 and rows["7"]["has_ambiguous_code"] is True

    training_rows, counts = cases_and_controls(coronary, list(rows.values()), [])
    assert {row["person_id"]: row["target"] for row in training_rows} == {"1": 1, "2": 1, "3": 1, "8": 0, "9": 1}
    assert counts["n_cases_by_evidence"] == {"diagnosis": 2, "procedure": 2} and counts["n_excluded_one_date"] == 1
    assert counts["n_excluded_control_exclusion"] == 2 and counts["n_excluded_ambiguous_code"] == 1


def test_asthma_cases_need_two_dates_or_repeated_controllers_and_copd_is_ambiguous(cdr: _Cdr):
    asthma = disease_named("asthma")
    for person_id in range(1, 8):
        _observed_with_early_ehr(cdr, person_id, 1960 + person_id, FEMALE if person_id % 2 else MALE)
    cdr.condition(1, 91000030, "2015-01-01")
    cdr.condition(1, 91000030, "2016-01-01")
    cdr.condition(2, 91000031, "2015-01-01")
    cdr.drug(2, 91000036, "2015-01-01")
    cdr.drug(2, 91000036, "2015-04-01")  # allergic asthma + fluticasone on two dates: a case
    cdr.condition(3, 91000030, "2015-01-01")
    cdr.drug(3, 91000036, "2015-01-01")  # one controller date: neither
    cdr.drug(4, 91000038, "2015-01-01")  # albuterol alone: no controller, and not a control
    cdr.condition(5, 91000030, "2015-01-01")
    cdr.condition(5, 91000030, "2016-01-01")
    cdr.condition(5, 91000032, "2019-01-01")  # COPD as well: ambiguous
    cdr.condition(6, 91000033, "2015-01-01")
    cdr.condition(6, 91000033, "2016-01-01")  # the asthma-COPD overlap syndrome: ambiguous

    rows = cdr.disease_rows(asthma)
    assert rows["2"]["case_medication_dates"] == 2
    assert rows["3"]["case_medication_dates"] == 1
    assert rows["4"]["case_medication_dates"] == 0 and rows["4"]["has_control_exclusion_medication"] is True

    training_rows, counts = cases_and_controls(asthma, list(rows.values()), [])
    assert {row["person_id"]: row["target"] for row in training_rows} == {"1": 1, "2": 1, "7": 0}
    assert counts["n_excluded_one_date"] == 1 and counts["n_excluded_control_exclusion"] == 1
    assert counts["n_excluded_ambiguous_code"] == 2


def test_hyperlipidemia_cases_come_from_codes_ldl_lowering_support_or_repeated_ldl_of_160(cdr: _Cdr):
    hyperlipidemia = disease_named("hyperlipidemia")
    for person_id in range(1, 11):
        _observed_with_early_ehr(cdr, person_id, 1955 + person_id, FEMALE if person_id % 2 else MALE)
    cdr.condition(1, 91000040, "2015-01-01")
    cdr.condition(1, 91000040, "2016-01-01")  # mixed hyperlipidemia on two dates
    cdr.condition(2, 91000039, "2015-01-01")
    cdr.drug(2, 1545958, "2015-02-01")  # one code + atorvastatin: a case
    cdr.condition(3, 91000039, "2015-01-01")
    cdr.drug(3, 91000045, "2015-02-01")  # one code + fenofibrate, which barely moves LDL: neither
    cdr.drug(4, 91000045, "2015-02-01")  # fenofibrate without a code: not a control
    cdr.condition(5, 91000042, "2015-01-01")
    cdr.condition(5, 91000042, "2016-01-01")  # raised HDL, filed under hypercholesterolemia: ambiguous
    cdr.condition(6, 91000043, "2015-01-01")  # dyslipidemia: not a control
    # LDL cholesterol (mg/dL): person 7's two values of 160 or more make a case, person 8's single one is no case
    # and no control, and person 9's values below 160 leave a control.
    for person_id, values in ((7, (175.0, 182.0)), (8, (165.0, 120.0)), (9, (150.0, 155.0))):
        for date, value in zip(("2016-04-01", "2017-04-01"), values, strict=True):
            cdr.measurement(person_id, date, value, concept_id=3028437)
    [ldl] = hyperlipidemia.lab_criteria
    evidence = cdr.lab_evidence(ldl)
    assert {person: row["qualifying_occasion_count"] for person, row in evidence.items()} == {"7": 2, "8": 1}

    rows = cdr.disease_rows(hyperlipidemia)
    assert rows["2"]["case_medication_dates"] == 1
    assert rows["3"]["case_medication_dates"] == 0 and rows["3"]["has_control_exclusion_medication"] is True

    training_rows, counts = cases_and_controls(hyperlipidemia, list(rows.values()), [evidence])
    assert {row["person_id"]: row["target"] for row in training_rows} == {"1": 1, "2": 1, "7": 1, "9": 0, "10": 0}
    assert counts["n_cases_by_evidence"] == {"diagnosis": 2, "lab": 1} and counts["n_excluded_lab_evidence"] == 1
    assert counts["n_excluded_one_date"] == 1 and counts["n_excluded_control_exclusion"] == 2
    assert counts["n_excluded_ambiguous_code"] == 1


def test_breast_cancer_cases_are_invasive_and_female_and_controls_are_women_of_40_or_more(cdr: _Cdr):
    breast = disease_named("breast_cancer")
    for person_id, year_of_birth, sex in (
        (1, 1950, FEMALE), (2, 1950, MALE), (3, 1955, FEMALE), (4, 1955, FEMALE),
        (5, 1960, FEMALE), (6, 1960, FEMALE), (7, 1990, FEMALE), (8, 1960, MALE),
    ):
        _observed_with_early_ehr(cdr, person_id, year_of_birth, sex)
    for person_id in (1, 2):
        cdr.condition(person_id, 91000047, "2015-01-01")
        cdr.condition(person_id, 91000047, "2015-03-01")  # infiltrating duct carcinoma on two dates
    cdr.condition(3, 91000050, "2015-01-01")
    cdr.condition(3, 91000050, "2016-01-01")  # ductal carcinoma in situ alone: neither
    cdr.condition(4, 91000050, "2014-01-01")
    cdr.condition(4, 91000046, "2016-01-01")
    cdr.condition(4, 91000046, "2017-01-01")  # in situ, then invasive: a case
    cdr.condition(5, 91000048, "2015-01-01")
    cdr.condition(5, 91000048, "2016-01-01")  # lymphoma of the breast: ambiguous

    rows = cdr.disease_rows(breast)
    assert rows["3"]["phenotype_occurrence_count"] == 0 and rows["3"]["has_control_exclusion_code"] is True
    assert rows["5"]["phenotype_occurrence_count"] == 2 and rows["5"]["has_ambiguous_code"] is True

    training_rows, counts = cases_and_controls(breast, list(rows.values()), [])
    # Person 7 is 33 at the end of observation, under the controls' 40; persons 2 and 8 are men.
    assert {row["person_id"]: row["target"] for row in training_rows} == {"1": 1, "4": 1, "6": 0}
    assert counts["n_excluded_sex"] == 2 and counts["n_excluded_age"] == 1
    assert counts["n_excluded_control_exclusion"] == 1 and counts["n_excluded_ambiguous_code"] == 1


def test_pre_landmark_depth_leaves_out_every_day_no_control_can_have(cdr: _Cdr):
    coronary = disease_named("coronary_artery_disease")
    for person_id in (1, 2, 3):
        cdr.person(person_id, 1950, MALE)
        cdr.observation_period(person_id, "2010-01-01", "2024-01-01")
    # Person 1's only pre-landmark days (the landmark is 2011-01-01) are diagnosis days, one also coded with pain.
    cdr.condition(1, 91000025, "2010-03-01")
    cdr.condition(1, PAIN, "2010-03-01")
    cdr.condition(1, 91000025, "2010-09-01")
    cdr.condition(1, PAIN, "2015-01-01")
    # Person 2: a coronary intervention on a day coded with pain only, and one more day of pain.
    cdr.procedure(2, 91000027, "2010-05-01")
    cdr.condition(2, PAIN, "2010-05-01")
    cdr.condition(2, PAIN, "2010-07-01")
    # Person 3: coronary stenosis, which bars a control and makes no case, and a day of pain; diagnosed after the landmark.
    cdr.condition(3, 91000026, "2010-04-01")
    cdr.condition(3, PAIN, "2010-06-01")
    cdr.condition(3, 91000025, "2012-01-01")
    cdr.condition(3, 91000025, "2013-01-01")

    rows = cdr.disease_rows(coronary)
    assert rows["1"]["phenotype_occurrence_count"] == 2 and rows["1"]["condition_dates"] == 3
    assert rows["1"]["pre_landmark_condition_dates"] == 0
    assert rows["2"]["case_procedure_dates"] == 1 and rows["2"]["condition_dates"] == 2
    assert rows["2"]["pre_landmark_condition_dates"] == 1
    assert rows["3"]["phenotype_occurrence_count"] == 2 and rows["3"]["pre_landmark_condition_dates"] == 1

    training_rows, _counts = cases_and_controls(coronary, list(rows.values()), [])
    covariates = {row["person_id"]: (row["target"], row["log1p_pre_landmark_condition_dates"]) for row in training_rows}
    assert covariates == {"1": (1, 0.0), "2": (1, math.log1p(1)), "3": (1, math.log1p(1))}


def test_pre_landmark_depth_of_a_control_is_every_condition_date_to_the_landmark_and_drug_days_stay(cdr: _Cdr):
    hypertension = disease_named("hypertension")
    for person_id in (1, 2):
        cdr.person(person_id, 1950, FEMALE)
        cdr.observation_period(person_id, "2010-01-01", "2024-01-01")
    # Person 1, a control: pain twice on one day, on two more days up to the landmark itself, and on two after it.
    control_days = ("2010-02-01", "2010-02-01", "2010-06-01", "2011-01-01", "2011-01-02", "2015-01-01")
    for date in control_days:
        cdr.condition(1, PAIN, date)
    landmark = _date("2010-01-01") + datetime.timedelta(days=365)
    # Person 2, a case by one diagnosis and lisinopril: the drug's pre-landmark day, coded with pain, still counts.
    cdr.condition(2, 320128, "2015-01-01")
    cdr.drug(2, 91000020, "2010-04-01")
    cdr.condition(2, PAIN, "2010-04-01")
    cdr.condition(2, PAIN, "2010-08-01")

    rows = cdr.disease_rows(hypertension)
    assert rows["1"]["pre_landmark_condition_dates"] == len({date for date in control_days if _date(date) <= landmark}) == 3
    assert rows["1"]["condition_dates"] == len(set(control_days))
    assert rows["2"]["case_medication_dates"] == 1 and rows["2"]["pre_landmark_condition_dates"] == 2

    training_rows, _counts = cases_and_controls(hypertension, list(rows.values()), [{}])
    covariates = {row["person_id"]: (row["target"], row["log1p_pre_landmark_condition_dates"]) for row in training_rows}
    assert covariates == {"1": (0, math.log1p(3)), "2": (1, math.log1p(2))}


def test_a_code_counts_in_its_own_vocabulary_only_and_a_disease_code_where_it_is_standard(cdr: _Cdr):
    """Another vocabulary's concepts carry the same codes, and SNOMED keeps a retired one: what is filed under them counts as nothing."""
    foreign, retired = 10**9, 2 * 10**9
    cdr.insert("concept", [(row[0] + foreign, *row[1:3], "Nebraska Lexicon", *row[4:]) for row in CONCEPTS + SYNTHETIC_CONCEPTS])
    cdr.insert("concept_ancestor", [(above + foreign, below + foreign, *levels) for above, below, *levels in CONCEPT_ANCESTORS + SYNTHETIC_CONCEPT_ANCESTORS])
    cdr.insert("concept", [(201826 + retired, "Type 2 diabetes mellitus", "Condition", "SNOMED", "Clinical Finding", None, "44054006")])
    cdr.insert("concept_ancestor", [(201826 + retired, 201826 + retired, 0, 0)])
    _observed_with_early_ehr(cdr, 1, 1950, FEMALE)
    for date in ("2015-01-01", "2016-01-01"):
        for concept_id in (201826 + foreign, 201820 + foreign, 201254 + foreign, 201826 + retired):
            cdr.condition(1, concept_id, date)
        cdr.drug(1, 91000002 + foreign, date)
        cdr.procedure(1, 91000006 + foreign, date)
        cdr.measurement(1, date, 104.0, concept_id=3028437 + foreign)
    cdr.measurement(1, "2017-06-01", 5.5, concept_id=3004410, unit_concept_id=8554)

    diabetes = cdr.disease_rows(disease_named("t2d"))["1"]
    assert (diabetes["phenotype_occurrence_count"], diabetes["case_medication_dates"]) == (0, 0)
    assert not (diabetes["has_control_exclusion_code"] or diabetes["has_ambiguous_code"] or diabetes["has_control_exclusion_medication"])
    assert cdr.disease_rows(disease_named("cataract"))["1"]["case_procedure_dates"] == 0
    assert "1" not in cdr.measurement_people(trait_named("ldl_cholesterol"))
    np.testing.assert_array_equal(cdr.measurement_people(trait_named("hba1c"))["1"].values, [5.5])


def test_a_disease_the_config_defines_finds_its_cases_and_a_code_that_would_find_none_is_named(cdr: _Cdr):
    """A code counts as known exactly where the disease's own query would find a concept by it: not a retired one, nor another vocabulary's."""
    cdr.insert("concept", [
        (3 * 10**9, "Retired", "Condition", "SNOMED", "Clinical Finding", None, "1001"),
        (3 * 10**9 + 1, "Foreign", "Condition", "Nebraska Lexicon", "Clinical Finding", "S", "1002"),
    ])
    client = SimpleNamespace(query=lambda sql, job_config: SimpleNamespace(result=lambda: cdr._all_rows(
        sql, {parameter.name: (parameter.array_type, parameter.values) for parameter in job_config.query_parameters})))
    pain = disease_of({"name": "any_pain", "snomed_codes": ["22253000"]})
    check_diagnosis_codes(pain, client)
    for person in (1, 2):
        _observed_with_early_ehr(cdr, person, 1950, FEMALE)
    for date in ("2015-01-01", "2016-01-01"):
        cdr.condition(1, 320128, date)
    hypertension = disease_of({"name": "high_pressure", "snomed_codes": ["38341003"], "sex": "female"})
    people, _counts = cases_and_controls(hypertension, list(cdr.disease_rows(hypertension).values()), [])
    assert {row["person_id"]: row["target"] for row in people} == {"1": 1, "2": 0}

    with pytest.raises(ValueError, match="no standard SNOMED concept with the code 1001, 1002, 1003$"):
        check_diagnosis_codes(disease_of({"name": "any_pain", "snomed_codes": ["1001", "22253000", "1002", "1003"]}), client)


def test_no_query_correlates_a_subquery_with_an_outer_table(monkeypatch):
    """BigQuery refuses a subquery that reads an outer query's table unless it can turn it into a join ("Correlated
    subqueries that reference other tables are not supported"); DuckDB, which runs these tests, takes it, so every
    query is checked here for a subquery naming an outer table's column. Uncorrelated IN (SELECT ...) reads no
    outer column by its table."""
    monkeypatch.setenv("WORKSPACE_CDR", DATASET)
    queries = {
        "measurement": measurement_sql(),
        "diagnosis codes": diagnosis_codes_sql(),
        **{definition.canonical_name: disease_sql() for definition in DISEASE_DEFINITIONS},
    }
    correlated = {
        name: sorted({column.sql() for scope in traverse_scope(sqlglot.parse_one(sql, read="bigquery")) for column in scope.external_columns if column.table})
        for name, sql in queries.items()
    }
    assert {name: columns for name, columns in correlated.items() if columns} == {}
