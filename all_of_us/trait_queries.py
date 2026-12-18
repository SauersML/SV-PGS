"""The queries that read a disease or a measured trait from the workspace's tables, and the fingerprint of all that one asks."""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import TYPE_CHECKING, Any, Iterator, Mapping

from all_of_us.trait_definitions import (
    ACUTE_CARE_VISIT_CODES, ACUTE_CARE_WINDOW_DAYS, DiseaseDefinition, EHR_DEPTH_LANDMARK_DAYS, EQUALS_OPERATOR_SNOMED_CODE, LabCriterion,
    MEASUREMENT_EXCLUSION_REASONS, MeasurementDefinition, MedicationClass, NON_PREGNANCY_SNOMED_CODES, NO_UNIT_LABEL,
    PREGNANCY_SNOMED_CODES, PREGNANCY_WINDOW_DAYS_AFTER, PREGNANCY_WINDOW_DAYS_BEFORE, SELF_REPORT_TYPE_CONCEPT_ID, UNBOUNDED_WINDOW_DAYS,
    criterion_measurement,
)

if TYPE_CHECKING:
    from google.cloud import bigquery

    from all_of_us.query_cost import LimitedClient


def workspace_name(variable: str) -> str:
    """The BigQuery project or dataset an environment variable of the workspace names. It stands in the queries between backticks,
    so it may hold no character that could end them."""
    name = os.environ.get(variable, "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_\-]+(?:\.[A-Za-z0-9_\-]+)*", name):
        raise ValueError(f"{variable} is {name!r}: set it to the workspace's BigQuery name, of letters, digits, _, - and dots between them.")
    return name


def workspace_client() -> bigquery.Client:
    from google.cloud import bigquery

    return bigquery.Client(project=workspace_name("GOOGLE_PROJECT"))


def _descendant_concepts_sql(dataset: str, vocabulary_id: str, codes_parameter: str) -> str:
    return f"""SELECT DISTINCT concept_ancestor.descendant_concept_id AS concept_id
  FROM `{dataset}.concept` AS concept
  JOIN `{dataset}.concept_ancestor` AS concept_ancestor
    ON concept_ancestor.ancestor_concept_id = concept.concept_id
  WHERE concept.vocabulary_id = '{vocabulary_id}'
    AND concept.concept_code IN UNNEST(@{codes_parameter})"""


def disease_sql() -> str:
    """The query of every disease, which its parameters name (``disease_parameters``): one row per EHR participant, with diagnosis
    dates, exclusion flags, the disease's drug and procedure evidence, the EHR depth (all condition dates, and those before the
    landmark that a control can have) and the ages of the first evidence. Lab evidence comes from the measurement query
    (``lab_criterion_evidence``); ``cases_and_controls`` applies the rules."""
    dataset = workspace_name("WORKSPACE_CDR")
    return f"""
WITH ehr_participants AS (
  SELECT
    person_id,
    MIN(observation_period_start_date) AS observation_start_date,
    MAX(observation_period_end_date) AS observation_end_date
  FROM `{dataset}.observation_period`
  GROUP BY person_id
),
disease_root AS (
  SELECT concept_id
  FROM `{dataset}.concept`
  WHERE vocabulary_id = 'SNOMED'
    AND standard_concept = 'S'
    AND concept_code IN UNNEST(@case_snomed_codes)
),
disease_concepts AS (
  SELECT DISTINCT concept_ancestor.descendant_concept_id AS concept_id
  FROM `{dataset}.concept_ancestor` AS concept_ancestor
  JOIN disease_root ON disease_root.concept_id = concept_ancestor.ancestor_concept_id
),
control_exclusion_concepts AS (
  {_descendant_concepts_sql(dataset, "SNOMED", "control_exclusion_snomed_codes")}
),
ambiguous_concepts AS (
  {_descendant_concepts_sql(dataset, "SNOMED", "ambiguous_snomed_codes")}
),
case_medication_concepts AS (
  {_descendant_concepts_sql(dataset, "ATC", "case_medication_atc_codes")}
),
control_exclusion_medication_concepts AS (
  {_descendant_concepts_sql(dataset, "ATC", "control_exclusion_medication_atc_codes")}
),
case_procedure_concepts AS (
  {_descendant_concepts_sql(dataset, "SNOMED", "case_procedure_snomed_codes")}
  UNION DISTINCT
  {_descendant_concepts_sql(dataset, "CPT4", "case_procedure_cpt4_codes")}
),
condition_days AS (
  -- One pass over condition_occurrence, a row per person and condition date:
  -- several condition rows on one day (one visit coded twice) are one
  -- occurrence, not a confirmation.
  SELECT
    condition_occurrence.person_id,
    condition_occurrence.condition_start_date,
    LOGICAL_OR(disease_concepts.concept_id IS NOT NULL) AS has_disease_code,
    LOGICAL_OR(control_exclusion_concepts.concept_id IS NOT NULL) AS has_control_exclusion_code,
    LOGICAL_OR(ambiguous_concepts.concept_id IS NOT NULL) AS has_ambiguous_code
  FROM `{dataset}.condition_occurrence` AS condition_occurrence
  LEFT JOIN disease_concepts
    ON disease_concepts.concept_id = condition_occurrence.condition_concept_id
  LEFT JOIN control_exclusion_concepts
    ON control_exclusion_concepts.concept_id = condition_occurrence.condition_concept_id
  LEFT JOIN ambiguous_concepts
    ON ambiguous_concepts.concept_id = condition_occurrence.condition_concept_id
  GROUP BY condition_occurrence.person_id, condition_occurrence.condition_start_date
),
case_procedure_days AS (
  SELECT DISTINCT person_id, procedure_date
  FROM `{dataset}.procedure_occurrence`
  WHERE procedure_concept_id IN (SELECT concept_id FROM case_procedure_concepts)
),
condition_summaries AS (
  -- Occurrences are the days with a diagnosis code. The EHR depth counts
  -- condition dates of any kind: all of them, and, for the covariate, those on
  -- or before the landmark without a diagnosis code, a control-exclusion code
  -- or a case procedure: no control has such a day, so counting it would raise
  -- the covariate of cases alone. Where such a code is repeated at visits held
  -- for other reasons, leaving the day out makes the case look shallower.
  -- Case-medication and lab days stay: a drug only supports a diagnosis, has
  -- other indications and recurs on unrelated visits through medication lists,
  -- and a lab is drawn at visits held whatever its value, so leaving them out
  -- would take routine visits from the treated and the tested alone.
  SELECT
    condition_days.person_id,
    COUNTIF(condition_days.has_disease_code) AS phenotype_occurrence_count,
    MIN(IF(condition_days.has_disease_code, condition_days.condition_start_date, NULL)) AS first_condition_date,
    LOGICAL_OR(condition_days.has_control_exclusion_code) AS has_control_exclusion_code,
    LOGICAL_OR(condition_days.has_ambiguous_code) AS has_ambiguous_code,
    COUNTIF(
      condition_days.condition_start_date
        <= DATE_ADD(ehr_participants.observation_start_date, INTERVAL {EHR_DEPTH_LANDMARK_DAYS} DAY)
      AND NOT condition_days.has_disease_code
      AND NOT condition_days.has_control_exclusion_code
      AND case_procedure_days.person_id IS NULL
    ) AS pre_landmark_condition_dates,
    COUNT(*) AS condition_dates
  FROM condition_days
  JOIN ehr_participants
    ON ehr_participants.person_id = condition_days.person_id
  LEFT JOIN case_procedure_days
    ON case_procedure_days.person_id = condition_days.person_id
    AND case_procedure_days.procedure_date = condition_days.condition_start_date
  GROUP BY condition_days.person_id
),
medication_summaries AS (
  -- One pass over drug_exposure: distinct exposure dates of the case
  -- medication, and any exposure to the control-exclusion medication.
  SELECT
    drug_exposure.person_id,
    COUNT(
      DISTINCT IF(case_medication_concepts.concept_id IS NOT NULL, drug_exposure.drug_exposure_start_date, NULL)
    ) AS case_medication_dates,
    LOGICAL_OR(control_exclusion_medication_concepts.concept_id IS NOT NULL) AS has_control_exclusion_medication
  FROM `{dataset}.drug_exposure` AS drug_exposure
  LEFT JOIN case_medication_concepts
    ON case_medication_concepts.concept_id = drug_exposure.drug_concept_id
  LEFT JOIN control_exclusion_medication_concepts
    ON control_exclusion_medication_concepts.concept_id = drug_exposure.drug_concept_id
  WHERE case_medication_concepts.concept_id IS NOT NULL
    OR control_exclusion_medication_concepts.concept_id IS NOT NULL
  GROUP BY drug_exposure.person_id
),
procedure_summaries AS (
  SELECT
    person_id,
    COUNT(*) AS case_procedure_dates,
    MIN(procedure_date) AS first_case_procedure_date
  FROM case_procedure_days
  GROUP BY person_id
)
SELECT
  CAST(ehr_participants.person_id AS STRING) AS sample_id,
  CAST(ehr_participants.person_id AS STRING) AS person_id,
  COALESCE(condition_summaries.phenotype_occurrence_count, 0) AS phenotype_occurrence_count,
  condition_summaries.first_condition_date,
  ehr_participants.observation_start_date,
  ehr_participants.observation_end_date,
  -- year_of_birth is the only birth field OMOP requires; a mid-year birthday
  -- makes the ages unbiased with error at most half a year.
  person.year_of_birth,
  DATE_DIFF(condition_summaries.first_condition_date, DATE(person.year_of_birth, 7, 1), DAY) / 365.25
    AS age_at_first_condition,
  DATE_DIFF(procedure_summaries.first_case_procedure_date, DATE(person.year_of_birth, 7, 1), DAY) / 365.25
    AS age_at_first_case_procedure,
  DATE_DIFF(ehr_participants.observation_end_date, DATE(person.year_of_birth, 7, 1), DAY) / 365.25
    AS age_at_observation_end,
  COALESCE(condition_summaries.pre_landmark_condition_dates, 0) AS pre_landmark_condition_dates,
  COALESCE(condition_summaries.condition_dates, 0) AS condition_dates,
  COALESCE(condition_summaries.has_control_exclusion_code, FALSE) AS has_control_exclusion_code,
  COALESCE(condition_summaries.has_ambiguous_code, FALSE) AS has_ambiguous_code,
  COALESCE(medication_summaries.case_medication_dates, 0) AS case_medication_dates,
  COALESCE(medication_summaries.has_control_exclusion_medication, FALSE) AS has_control_exclusion_medication,
  COALESCE(procedure_summaries.case_procedure_dates, 0) AS case_procedure_dates,
  person.sex_at_birth_concept_id,
  LOWER(sex_concept.concept_name) AS sex_at_birth_name
FROM ehr_participants
JOIN `{dataset}.person` AS person
  ON person.person_id = ehr_participants.person_id
LEFT JOIN `{dataset}.concept` AS sex_concept
  ON sex_concept.concept_id = person.sex_at_birth_concept_id
LEFT JOIN condition_summaries
  ON condition_summaries.person_id = ehr_participants.person_id
LEFT JOIN medication_summaries
  ON medication_summaries.person_id = ehr_participants.person_id
LEFT JOIN procedure_summaries
  ON procedure_summaries.person_id = ehr_participants.person_id
ORDER BY ehr_participants.person_id
""".strip()


def disease_parameters(definition: DiseaseDefinition) -> dict[str, tuple[str, Any]]:
    """Query parameter name -> (GoogleSQL type, value); list values are ARRAY<type>."""
    def drugs(medication: MedicationClass | None) -> list[str]:
        return [] if medication is None else list(medication.atc_codes)

    return {
        "case_snomed_codes": ("STRING", list(definition.case_snomed_codes)),
        "control_exclusion_snomed_codes": ("STRING", list(definition.control_exclusion_snomed_codes)),
        "ambiguous_snomed_codes": ("STRING", list(definition.ambiguous_snomed_codes)),
        "case_medication_atc_codes": ("STRING", drugs(definition.case_medication)),
        "control_exclusion_medication_atc_codes": ("STRING", drugs(definition.control_exclusion_medication)),
        "case_procedure_snomed_codes": ("STRING", list(definition.case_procedure_snomed_codes)),
        "case_procedure_cpt4_codes": ("STRING", list(definition.case_procedure_cpt4_codes)),
    }


def diagnosis_codes_sql() -> str:
    """Those of a disease's diagnosis codes that ``disease_sql`` finds a concept by."""
    return f"""SELECT DISTINCT concept_code
  FROM `{workspace_name("WORKSPACE_CDR")}.concept`
  WHERE vocabulary_id = 'SNOMED'
    AND standard_concept = 'S'
    AND concept_code IN UNNEST(@case_snomed_codes)"""


def measurement_sql() -> str:
    """One parameterized query for every trait; the trait enters only through
    measurement_parameters. Returns one row per person
    with at least one analyte row (see the module comment above
    MEASUREMENT_DEFINITIONS for the per-row rules): the row count, the
    per-reason exclusion counts, and an occasion for each day with a retained
    row, as two arrays by date: the day, in days from 1970-01-01, and the value
    on the linear scale of the canonical unit (same-day repeats averaged). An
    occasion's age and whether it is on treatment follow from the day, the year
    of birth and the first treatment date (person_occasions), so a vital sign's
    tens of millions of person-days cross the network as two numbers each. A
    value formula (the CKD-EPI 2021 eGFR of the day's creatinine) is applied in
    Python too (_possible_readings).

    Each CTE downstream of the measurement scan is referenced once, so
    BigQuery scans `measurement` once (it re-executes a non-recursive CTE at
    each reference).
    """
    dataset = workspace_name("WORKSPACE_CDR")
    # exclusion_reason is NULL on retained rows; the COALESCE keeps the
    # predicate two-valued so the count is 0, never NULL, on every engine.
    day_exclusion_counts = ",\n".join(
        f"    COUNTIF(COALESCE(exclusion_reason = '{reason}', FALSE)) AS {reason}_row_count"
        for reason in MEASUREMENT_EXCLUSION_REASONS
    )
    person_exclusion_counts = ",\n".join(
        f"    SUM({reason}_row_count) AS {reason}_row_count" for reason in MEASUREMENT_EXCLUSION_REASONS
    )
    return f"""
WITH analyte_concepts AS (
  SELECT concept_id
  FROM `{dataset}.concept`
  WHERE vocabulary_id = 'LOINC'
    AND concept_code IN UNNEST(@loinc_codes)
  UNION DISTINCT
  SELECT concept_id
  FROM UNNEST(@physical_measurement_concept_ids) AS concept_id
),
unit_conversions AS (
  SELECT
    unit_label,
    @unit_scales[OFFSET(unit_position)] AS unit_scale,
    @unit_offsets[OFFSET(unit_position)] AS unit_offset
  FROM UNNEST(@unit_labels) AS unit_label WITH OFFSET AS unit_position
),
acute_care_visit_concepts AS (
  {_descendant_concepts_sql(dataset, "Visit", "acute_care_visit_codes")}
),
pregnancy_concepts AS (
  {_descendant_concepts_sql(dataset, "SNOMED", "pregnancy_snomed_codes")}
  EXCEPT DISTINCT
  {_descendant_concepts_sql(dataset, "SNOMED", "non_pregnancy_snomed_codes")}
),
pregnancy_evidence_dates AS (
  SELECT person_id, condition_start_date AS evidence_date
  FROM `{dataset}.condition_occurrence`
  WHERE condition_concept_id IN (SELECT concept_id FROM pregnancy_concepts)
  UNION DISTINCT
  SELECT person_id, observation_date AS evidence_date
  FROM `{dataset}.observation`
  WHERE observation_concept_id IN (SELECT concept_id FROM pregnancy_concepts)
),
window_roots AS (
  SELECT
    window_domain,
    @window_vocabularies[OFFSET(window_position)] AS vocabulary_id,
    @window_concept_codes[OFFSET(window_position)] AS concept_code,
    @window_days_before[OFFSET(window_position)] AS days_before,
    @window_days_after[OFFSET(window_position)] AS days_after
  FROM UNNEST(@window_domains) AS window_domain WITH OFFSET AS window_position
),
window_concepts AS (
  SELECT DISTINCT
    window_roots.window_domain,
    window_roots.days_before,
    window_roots.days_after,
    concept_ancestor.descendant_concept_id AS concept_id
  FROM window_roots
  JOIN `{dataset}.concept` AS concept
    ON concept.vocabulary_id = window_roots.vocabulary_id
    AND concept.concept_code = window_roots.concept_code
  JOIN `{dataset}.concept_ancestor` AS concept_ancestor
    ON concept_ancestor.ancestor_concept_id = concept.concept_id
),
window_evidence AS (
  SELECT clinical_events.person_id, clinical_events.evidence_date, window_concepts.days_before, window_concepts.days_after
  FROM (
    SELECT person_id, 'condition' AS window_domain, condition_concept_id AS concept_id, condition_start_date AS evidence_date
    FROM `{dataset}.condition_occurrence`
    UNION ALL
    SELECT person_id, 'procedure', procedure_concept_id, procedure_date
    FROM `{dataset}.procedure_occurrence`
    UNION ALL
    SELECT person_id, 'drug', drug_concept_id, drug_exposure_start_date
    FROM `{dataset}.drug_exposure`
  ) AS clinical_events
  JOIN window_concepts
    ON window_concepts.concept_id = clinical_events.concept_id
    AND window_concepts.window_domain = clinical_events.window_domain
),
exclusion_windows AS (
  -- Priority 1: acute care; 2: pregnancy; 3: the trait's clinical windows.
  SELECT
    person_id,
    1 AS window_priority,
    DATE_SUB(visit_start_date, INTERVAL {ACUTE_CARE_WINDOW_DAYS} DAY) AS window_start,
    DATE_ADD(COALESCE(visit_end_date, visit_start_date), INTERVAL {ACUTE_CARE_WINDOW_DAYS} DAY) AS window_end
  FROM `{dataset}.visit_occurrence`
  WHERE visit_concept_id IN (SELECT concept_id FROM acute_care_visit_concepts)
  UNION ALL
  SELECT
    person_id,
    2,
    DATE_SUB(evidence_date, INTERVAL {PREGNANCY_WINDOW_DAYS_BEFORE} DAY),
    DATE_ADD(evidence_date, INTERVAL {PREGNANCY_WINDOW_DAYS_AFTER} DAY)
  FROM pregnancy_evidence_dates
  UNION ALL
  SELECT
    person_id,
    3,
    IF(days_before = {UNBOUNDED_WINDOW_DAYS}, DATE '0001-01-01', DATE_SUB(evidence_date, INTERVAL days_before DAY)),
    IF(days_after = {UNBOUNDED_WINDOW_DAYS}, DATE '9999-12-31', DATE_ADD(evidence_date, INTERVAL days_after DAY))
  FROM window_evidence
),
treatment_concepts AS (
  {_descendant_concepts_sql(dataset, "ATC", "treatment_atc_codes")}
),
treatment_starts AS (
  SELECT person_id, MIN(drug_exposure_start_date) AS first_treatment_date
  FROM `{dataset}.drug_exposure`
  WHERE drug_concept_id IN (SELECT concept_id FROM treatment_concepts)
  GROUP BY person_id
),
-- Each analyte row joined to every exclusion window over its date (BigQuery refuses the correlated
-- subquery MIN(window_priority) over them), then folded back to one row per measurement_id, the OMOP key.
window_rows AS (
  SELECT
    measurement.measurement_id,
    measurement.person_id,
    measurement.measurement_date,
    measurement.value_as_number,
    -- year_of_birth is the only birth field OMOP requires; a mid-year birthday
    -- makes the age unbiased with error at most half a year.
    DATE_DIFF(measurement.measurement_date, DATE(person.year_of_birth, 7, 1), DAY) / 365.25 AS age_years,
    CASE
      WHEN measurement.unit_concept_id IS NULL OR measurement.unit_concept_id = 0 THEN '{NO_UNIT_LABEL}'
      ELSE COALESCE(
        LOWER(unit.concept_name),
        CONCAT('unit_concept_id=', CAST(measurement.unit_concept_id AS STRING))
      )
    END AS unit_label,
    (operator.concept_id IS NOT NULL AND operator.concept_code != '{EQUALS_OPERATOR_SNOMED_CODE}')
      OR COALESCE(measurement.value_source_value, '') LIKE '%<%'
      OR COALESCE(measurement.value_source_value, '') LIKE '%>%' AS censored,
    measurement.measurement_type_concept_id = {SELF_REPORT_TYPE_CONCEPT_ID} AS self_reported,
    exclusion_windows.window_priority
  FROM `{dataset}.measurement` AS measurement
  JOIN `{dataset}.person` AS person
    ON person.person_id = measurement.person_id
  LEFT JOIN `{dataset}.concept` AS unit
    ON unit.concept_id = measurement.unit_concept_id
  LEFT JOIN `{dataset}.concept` AS operator
    ON operator.concept_id = measurement.operator_concept_id
    AND operator.concept_id != 0
  LEFT JOIN exclusion_windows
    ON exclusion_windows.person_id = measurement.person_id
    AND measurement.measurement_date BETWEEN exclusion_windows.window_start AND exclusion_windows.window_end
  -- An analyte row matches on its concept or its source concept. BigQuery cannot de-correlate
  -- IN (SELECT ... FROM analyte_concepts), a UNION DISTINCT, so each key is a join (analyte_concepts is distinct).
  LEFT JOIN analyte_concepts AS by_concept
    ON by_concept.concept_id = measurement.measurement_concept_id
  LEFT JOIN analyte_concepts AS by_source
    ON by_source.concept_id = measurement.measurement_source_concept_id
  WHERE measurement.value_as_number IS NOT NULL
    AND (by_concept.concept_id IS NOT NULL OR by_source.concept_id IS NOT NULL)
    AND COALESCE(measurement.measurement_source_concept_id, 0) NOT IN UNNEST(@excluded_source_concept_ids)
),
measurement_rows AS (
  SELECT
    ANY_VALUE(person_id) AS person_id,
    ANY_VALUE(measurement_date) AS measurement_date,
    ANY_VALUE(value_as_number) AS value_as_number,
    ANY_VALUE(age_years) AS age_years,
    ANY_VALUE(unit_label) AS unit_label,
    ANY_VALUE(censored) AS censored,
    ANY_VALUE(self_reported) AS self_reported,
    MIN(window_priority) AS exclusion_window
  FROM window_rows
  GROUP BY measurement_id
),
analyte_rows AS (
  SELECT
    measurement_rows.*,
    measurement_rows.value_as_number * unit_conversions.unit_scale + unit_conversions.unit_offset AS canonical_value,
    unit_conversions.unit_label IS NOT NULL AS unit_recognized
  FROM measurement_rows
  LEFT JOIN unit_conversions
    ON unit_conversions.unit_label = measurement_rows.unit_label
),
classified_rows AS (
  SELECT
    *,
    CASE
      WHEN censored THEN 'censored'
      WHEN NOT unit_recognized THEN 'unrecognized_unit'
      WHEN canonical_value <= 0 THEN 'nonpositive'
      WHEN @plausible_low IS NOT NULL
        AND (canonical_value < @plausible_low OR canonical_value > @plausible_high) THEN 'implausible'
      WHEN self_reported THEN 'self_reported'
      WHEN age_years < @minimum_age_years THEN 'under_minimum_age'
      WHEN exclusion_window = 1 THEN 'acute_care'
      WHEN exclusion_window = 2 THEN 'pregnancy'
      WHEN exclusion_window = 3 THEN 'clinical_exclusion'
    END AS exclusion_reason
  FROM analyte_rows
),
person_days AS (
  -- One occasion per person-day: same-day repeats are averaged on the linear
  -- scale of the canonical unit, NULL on a day with no row retained.
  SELECT
    person_id,
    measurement_date,
    COUNT(*) AS row_count,
{day_exclusion_counts},
    AVG(IF(exclusion_reason IS NULL, canonical_value, NULL)) AS occasion_value,
    STRING_AGG(DISTINCT IF(exclusion_reason = 'unrecognized_unit', unit_label, NULL), '\\n') AS unrecognized_unit_labels
  FROM classified_rows
  GROUP BY person_id, measurement_date
),
person_rows AS (
  SELECT
    person_id,
    SUM(row_count) AS row_count,
{person_exclusion_counts},
    ARRAY_AGG(IF(occasion_value IS NULL, NULL, UNIX_DATE(measurement_date)) IGNORE NULLS ORDER BY measurement_date) AS occasion_days,
    ARRAY_AGG(occasion_value IGNORE NULLS ORDER BY measurement_date) AS occasion_values,
    STRING_AGG(unrecognized_unit_labels, '\\n') AS unrecognized_unit_labels
  FROM person_days
  GROUP BY person_id
)
SELECT
  person_rows.*,
  treatment_starts.first_treatment_date,
  person.year_of_birth,
  person.sex_at_birth_concept_id,
  LOWER(sex_concept.concept_name) AS sex_at_birth_name
FROM person_rows
JOIN `{dataset}.person` AS person
  ON person.person_id = person_rows.person_id
LEFT JOIN treatment_starts
  ON treatment_starts.person_id = person_rows.person_id
LEFT JOIN `{dataset}.concept` AS sex_concept
  ON sex_concept.concept_id = person.sex_at_birth_concept_id
ORDER BY person_rows.person_id
""".strip()


def measurement_parameters(definition: MeasurementDefinition) -> dict[str, tuple[str, Any]]:
    """The measurement query's parameters for a trait, as ``disease_parameters``."""
    treatment_atc_codes = () if definition.treatment is None else definition.treatment.medication.atc_codes
    window_roots = [
        (concept, window) for window in definition.clinical_windows for concept in window.concepts
    ]
    return {
        "loinc_codes": ("STRING", list(definition.loinc_codes)),
        "physical_measurement_concept_ids": ("INT64", list(definition.physical_measurement_concept_ids)),
        "excluded_source_concept_ids": ("INT64", list(definition.excluded_source_concept_ids)),
        "unit_labels": ("STRING", [conversion.unit_label for conversion in definition.unit_conversions]),
        "unit_scales": ("FLOAT64", [conversion.scale for conversion in definition.unit_conversions]),
        "unit_offsets": ("FLOAT64", [conversion.offset for conversion in definition.unit_conversions]),
        # A trait keeps every positive reading; only a lab criterion bounds them.
        "plausible_low": ("FLOAT64", None),
        "plausible_high": ("FLOAT64", None),
        "minimum_age_years": ("FLOAT64", definition.minimum_age_years),
        "treatment_atc_codes": ("STRING", list(treatment_atc_codes)),
        "acute_care_visit_codes": ("STRING", list(ACUTE_CARE_VISIT_CODES)),
        "pregnancy_snomed_codes": ("STRING", list(PREGNANCY_SNOMED_CODES)),
        "non_pregnancy_snomed_codes": ("STRING", list(NON_PREGNANCY_SNOMED_CODES)),
        "window_domains": ("STRING", [concept.domain for concept, _window in window_roots]),
        "window_vocabularies": ("STRING", [concept.vocabulary_id for concept, _window in window_roots]),
        "window_concept_codes": ("STRING", [concept.concept_code for concept, _window in window_roots]),
        "window_days_before": ("INT64", [window.days_before for _concept, window in window_roots]),
        "window_days_after": ("INT64", [window.days_after for _concept, window in window_roots]),
    }


def criterion_parameters(criterion: LabCriterion) -> dict[str, tuple[str, Any]]:
    """The criterion's analyte query, with its rows bounded by the criterion's plausible range."""
    low, high = criterion.plausible_range
    return measurement_parameters(criterion_measurement(criterion)) | {"plausible_low": ("FLOAT64", low), "plausible_high": ("FLOAT64", high)}


_Query = tuple[str, dict[str, tuple[str, Any]]]


def queries_of(definition: DiseaseDefinition | MeasurementDefinition) -> list[_Query]:
    """The definition's query with its parameters, then a disease's one for each of its lab criteria."""
    if isinstance(definition, MeasurementDefinition):
        return [(measurement_sql(), measurement_parameters(definition))]
    return [(disease_sql(), disease_parameters(definition)), *((measurement_sql(), criterion_parameters(criterion)) for criterion in definition.lab_criteria)]


def query_config(parameters: Mapping[str, tuple[str, Any]]) -> bigquery.QueryJobConfig:
    from google.cloud import bigquery

    return bigquery.QueryJobConfig(query_parameters=[
        (bigquery.ArrayQueryParameter if isinstance(value, list) else bigquery.ScalarQueryParameter)(name, kind, value)
        for name, (kind, value) in parameters.items()
    ])


def query_rows(client: bigquery.Client | LimitedClient, query: _Query) -> Iterator[dict[str, Any]]:
    """The query's rows, one dict at a time, as BigQuery pages them in."""
    sql, parameters = query
    return (dict(row.items()) for row in client.query(sql, job_config=query_config(parameters)).result())


def codes_query(definition: DiseaseDefinition) -> _Query:
    """The query for the disease's diagnosis codes that the CDR has a concept of (``check_diagnosis_codes``)."""
    return diagnosis_codes_sql(), {"case_snomed_codes": disease_parameters(definition)["case_snomed_codes"]}


def check_diagnosis_codes(definition: DiseaseDefinition, client: bigquery.Client | LimitedClient) -> None:
    """Refuse a disease with a diagnosis code the CDR has no concept of: its cases would be missing, or counted as controls, unseen."""
    found = {row["concept_code"] for row in query_rows(client, codes_query(definition))}
    if unknown := [code for code in definition.case_snomed_codes if code not in found]:
        raise ValueError(f"the CDR has no standard SNOMED concept with the code {', '.join(unknown)}")


def _statement(sql: str) -> str:
    """The query without its comments, and each run of space outside a quoted string as one space."""
    return re.sub(r"""('[^']*'|"[^"]*"|`[^`]*`)|(?:--[^\n]*|\s)+""", lambda part: part[1] or " ", sql)


def phenotype_fingerprint(definition: DiseaseDefinition | MeasurementDefinition) -> str:
    """SHA-256 over the phenotype's queries (their statements, not their comments or layout), their parameters and its
    definition, a disease's lab criteria and their measurements included."""
    of_criteria = map(criterion_measurement, definition.lab_criteria) if isinstance(definition, DiseaseDefinition) else ()
    statements = [(_statement(sql), parameters) for sql, parameters in queries_of(definition)]
    payload = json.dumps({"queries": statements, "definitions": repr([definition, *of_criteria])}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
