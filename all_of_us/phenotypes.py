"""From the rows of a query to a disease's cases and controls, or to a measured trait's targets, one row a person."""
from __future__ import annotations

import csv
import datetime
import json
import logging
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

import numpy as np

from all_of_us.phenotype_measurement import Occasions, fit_occasion_model
from all_of_us.small_counts import reportable_count, reportable_partition
from all_of_us.trait_definitions import (
    DiseaseDefinition, LabCriterion, MEASUREMENT_EXCLUSION_REASONS, MIN_DISEASE_OCCURRENCES, MeasurementDefinition, TreatmentCorrection,
    TreatmentRule, criterion_measurement,
)
from all_of_us.trait_queries import phenotype_fingerprint, queries_of, query_rows, workspace_name

if TYPE_CHECKING:
    from google.cloud import bigquery

    from all_of_us.query_cost import LimitedClient

LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# A trait's occasions
# ---------------------------------------------------------------------------


def _as_date(value: Any) -> datetime.date:
    return value if isinstance(value, datetime.date) else datetime.date.fromisoformat(str(value))


def _age_on(date: datetime.date | np.ndarray, year_of_birth: int) -> Any:
    """Age in years at a date, or at each of an array's, from the mid-year birthday the queries take."""
    # 7, 365.25: only the birth year is released, so July 1 (month 7) is the unbiased birthday; 365.25-day Julian year.
    days = np.asarray(date, dtype="datetime64[D]") - np.datetime64(datetime.date(year_of_birth, 7, 1))
    return days.astype(np.int64) / 365.25


# CKD-EPI 2021 creatinine equation (Inker et al. 2021 NEJM 385:1737), serum
# creatinine Scr in mg/dL:
#   eGFR = 142 * min(Scr/kappa, 1)^alpha * max(Scr/kappa, 1)^-1.200 * 0.9938^age * sex_factor
# with (kappa, alpha, sex_factor) by sex at birth.
CKD_EPI_2021_SEX_COEFFICIENTS: dict[str, tuple[float, float, float]] = {
    "female": (0.7, -0.241, 1.012),
    "male": (0.9, -0.302, 1.0),
}
# 142, -1.2, 0.9938: CKD-EPI 2021 creatinine equation (Inker et al. 2021, NEJM 385:1737).
CKD_EPI_2021_SCALE = 142.0
CKD_EPI_2021_UPPER_EXPONENT = -1.2
CKD_EPI_2021_AGE_FACTOR = 0.9938
LAB_CRITERION_COLUMNS = ("qualifying_occasion_count", "first_qualifying_date", "last_qualifying_date")


def ckd_epi_2021(creatinine: np.ndarray, ages: np.ndarray, sex_at_birth: str) -> tuple[np.ndarray, np.ndarray]:
    """The race-free CKD-EPI 2021 eGFR (mL/min/1.73m2) of serum creatinine in mg/dL at the given ages, and its
    derivative in creatinine: on either side of kappa the equation is a power of creatinine, so the derivative is that
    power's exponent times eGFR over creatinine (the right derivative at kappa)."""
    kappa, alpha, sex_factor = CKD_EPI_2021_SEX_COEFFICIENTS[sex_at_birth]
    exponents = np.where(creatinine < kappa, alpha, CKD_EPI_2021_UPPER_EXPONENT)
    egfr = CKD_EPI_2021_SCALE * np.power(creatinine / kappa, exponents) * np.power(CKD_EPI_2021_AGE_FACTOR, ages) * sex_factor
    return egfr, exponents * egfr / creatinine


@dataclass(frozen=True, slots=True)
class PersonOccasions:
    """One person's measurement query row: the retained occasions (linear scale, by date, dates as datetime64[D])
    and the row counts."""

    person_id: str
    sex_at_birth_concept_id: Any
    sex_at_birth_name: str | None
    dates: np.ndarray
    ages: np.ndarray
    values: np.ndarray
    treated: np.ndarray
    row_count: int
    excluded_row_counts: dict[str, int]
    unrecognized_unit_labels: frozenset[str]


def person_occasions(rows: Iterable[Mapping[str, Any]]) -> list[PersonOccasions]:
    """The measurement query's rows, one per person, with each occasion's age and whether it is on treatment."""
    people = []
    for row in rows:
        dates = np.array(row["occasion_days"] or (), dtype="datetime64[D]")
        first_treatment, labels = row["first_treatment_date"], row["unrecognized_unit_labels"]
        people.append(PersonOccasions(
            person_id=str(row["person_id"]),
            sex_at_birth_concept_id=row["sex_at_birth_concept_id"],
            sex_at_birth_name=row["sex_at_birth_name"],
            dates=dates,
            ages=_age_on(dates, int(row["year_of_birth"])),
            values=np.array(row["occasion_values"] or (), dtype=np.float64),
            treated=np.zeros(dates.shape, dtype=bool) if first_treatment is None else dates >= np.datetime64(_as_date(first_treatment)),
            row_count=int(row["row_count"]),
            excluded_row_counts={reason: int(row[f"{reason}_row_count"]) for reason in MEASUREMENT_EXCLUSION_REASONS},
            unrecognized_unit_labels=frozenset(labels.split("\n") if labels else ()),
        ))
    return people


def _possible_readings(definition: MeasurementDefinition, person: PersonOccasions) -> list[tuple[np.ndarray, np.ndarray]]:
    """The person's occasion readings, with each one's derivative in its recorded value, under each sex at birth they
    may have: the recorded values, or the CKD-EPI 2021 eGFR of the recorded creatinine at their sex at birth, under
    each sex when it is unknown (a skipped answer is not guessed). More than one pair means the readings are not
    determined."""
    if definition.value_formula == "identity":
        return [(person.values, np.ones_like(person.values))]
    sexes = (person.sex_at_birth_name,) if person.sex_at_birth_name in CKD_EPI_2021_SEX_COEFFICIENTS else tuple(CKD_EPI_2021_SEX_COEFFICIENTS)
    return [ckd_epi_2021(person.values, person.ages, sex) for sex in sexes]


def lab_criterion_evidence(criterion: LabCriterion, people: Sequence[PersonOccasions]) -> dict[str, dict[str, Any]]:
    """LAB_CRITERION_COLUMNS for every person with a retained occasion that may be on the criterion's qualifying side,
    the count and dates being those of the occasions that surely are.

    The two differ only for an eGFR whose sex at birth is unknown: the CKD-EPI 2021 equation needs it, so such an
    occasion's eGFR is known only to lie between the female and male equations' values (_possible_readings). It counts
    toward a case when both are on the qualifying side, and removes the person from the controls when either is
    (``cases_and_controls``): an unknown sex at birth never makes a control of a repeatedly low eGFR.
    """
    evidence: dict[str, dict[str, Any]] = {}
    definition = criterion_measurement(criterion)
    for person in people:
        qualifying = np.array([
            readings >= criterion.threshold if criterion.qualifies_at_or_above else readings < criterion.threshold
            for readings, _slopes in _possible_readings(definition, person)
        ])
        if qualifying.any():
            dates = person.dates[qualifying.all(axis=0)].tolist()
            evidence[person.person_id] = dict(
                zip(LAB_CRITERION_COLUMNS, (len(dates), min(dates, default=None), max(dates, default=None)), strict=True)
            )
    return evidence


# ---------------------------------------------------------------------------
# The sample tables
# ---------------------------------------------------------------------------


DISEASE_COVARIATES = (
    "age_at_observation_end", "age_at_observation_end_squared", "age_at_observation_end_x_female", "sex_at_birth_concept_id",
    "log1p_pre_landmark_condition_dates",
)
OLDEST_AGE = 130.0
"""Years; nobody has reached it, so a number above it, such as a year of birth, is no age."""
TRAIT_COVARIATES = ("age_at_measurement", "age_at_measurement_squared", "age_at_measurement_x_female", "sex_at_birth_concept_id")
"""The covariates of a disease's and of a trait's fit. Every phenotype adjusts for sex at birth, not gender identity; ancestry enters
through genetic PCs, not self-reported race or ethnicity.

A trait's occasion count is not one: how often a trait is measured depends on its level, and with T = beta x + u and K = a T + v,
regressing T on (x, K) shrinks the genetic coefficient to beta sigma_v^2 / (a^2 sigma_u^2 + sigma_v^2). Its legitimate role, each
person's precision, is target_reliability's."""


def prepare_sample_table(definition: DiseaseDefinition | MeasurementDefinition, table: Path, client: bigquery.Client | LimitedClient) -> None:
    """The definition's people, a row each, in ``table``; beside it its query (.sql) and what the table was made from
    (.metadata.json): the definition and the query's parameters as they are, the CDR, and counts that no participant shows in."""
    query, *of_criteria = queries_of(definition)
    rows = query_rows(client, query)
    if isinstance(definition, MeasurementDefinition):
        columns, people, made = _trait_table(definition, rows)
    else:
        evidence = [
            lab_criterion_evidence(criterion, person_occasions(query_rows(client, of_it)))
            for criterion, of_it in zip(definition.lab_criteria, of_criteria, strict=True)
        ]
        columns, people, made = _disease_table(definition, list(rows), evidence)
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, columns, extrasaction="ignore", delimiter="\t")
        writer.writeheader()
        writer.writerows(people)
    sql, parameters = query
    table.with_name(table.name + ".sql").write_text(sql + "\n", encoding="utf-8")
    metadata = {
        "phenotype_fingerprint": phenotype_fingerprint(definition),
        "definition": asdict(definition),
        "query_parameters": {name: value for name, (_kind, value) in parameters.items()},
        "cdr_dataset": workspace_name("WORKSPACE_CDR"),
        **made,
    }
    # The one value of a definition JSON does not know is an enum's member.
    table.with_name(table.name + ".metadata.json").write_text(json.dumps(metadata, indent=2, default=lambda member: member.value), encoding="utf-8")


OWN_TABLE = ("research_id", "value", "age", "sex")
"""The columns of a user's own table of a measured trait."""
SEXES = ("female", "male")
TOLD = 10
"""How many wrong lines of a table are named at once: enough to see what is wrong with it."""


def read_own_table(source: Path) -> list[tuple[Any, ...]]:
    """The people of a user's own table ``source`` of a measured trait, as its sample table has them: tab-separated, OWN_TABLE's columns among its own,
    one line for each person who has a value, which is taken as it is. Another word than SEXES is an unrecorded sex, as it is in the health
    records' traits. What is wrong is told at once, by its lines, never by a person or a value."""
    if not source.is_file():
        raise ValueError(f"there is no table {source} on this machine. A job reads the ops bucket under /mnt/disks/ops.")
    people: dict[str, tuple[Any, ...]] = {}
    wrong: dict[str, list[int]] = {}
    nines: list[int] = []
    with source.open(newline="", encoding="utf-8-sig") as handle:
        rows = csv.DictReader(handle, delimiter="\t", strict=True)
        try:
            if missing := [name for name in OWN_TABLE if name not in (rows.fieldnames or ())]:
                raise ValueError(f"{source} lacks the columns {missing}; it needs {', '.join(OWN_TABLE)}, with tabs between them.")
            for row in rows:
                person, sex = (row["research_id"] or "").strip(), (row["sex"] or "").strip().casefold()
                value, age = (_number(row[name]) for name in ("value", "age"))
                found = [what for what, so in (
                    ("no research ID", not person), ("a person who has a line above", person != "" and person in people), ("a value that is no number", not np.isfinite(value)),
                    ("an age that isn't one in years", not 0.0 < age < OLDEST_AGE),
                ) if so]
                for what in found:
                    wrong.setdefault(what, []).append(rows.line_num)
                if (row["value"] or "").strip() == "-9":
                    nines.append(rows.line_num)
                people[person] = (person, value, age, age * age, age if sex == "female" else 0.0, sex if sex in SEXES else "")
        except csv.Error as error:
            raise ValueError(f"line {rows.line_num} of {source} has a quotation mark without its other one, or another fault of form: {error}.") from None
    # PLINK's -9 is a value only where others are below 0 as well, as in the tool's own tables of people (``sv_pgs.tables``).
    if nines and not any(value < 0.0 and value != -9.0 for _person, value, *_rest in people.values()):
        wrong["-9, which PLINK writes for a missing value (a measured one is -9.0),"] = nines
    if wrong:
        told = "; ".join(f"{what} in line {', '.join(map(str, lines[:TOLD]))}{' and others' if len(lines) > TOLD else ''}" for what, lines in wrong.items())
        raise ValueError(f"{source} has {told}. Give each person one line, and leave out a person without a value.")
    if not any(person[-1] for person in people.values()):
        raise ValueError(f"{source} has nobody whose sex is {' or '.join(SEXES)}: write it with these words.")
    return list(people.values())


def _number(text: str | None) -> float:
    try:
        return float(text or "")
    except ValueError:
        return np.nan


def own_table_in_words(source: Path) -> str:
    """How many people a user's own table has, and how many of them count as people without a recorded sex: all, if it writes sex in other words."""
    people = read_own_table(source)
    return f"{reportable_count(len(people))} people, {reportable_count(sum(not person[-1] for person in people))} of them without a recorded sex"


def write_own_table(source: Path, table: Path) -> None:
    """A measured trait's sample table and its metadata from the user's own table (``read_own_table``)."""
    people = read_own_table(source)
    with table.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, delimiter="\t").writerows([("person_id", "target", *TRAIT_COVARIATES), *people])
    metadata = {"covariate_columns": TRAIT_COVARIATES, "target_definition": "the values of the user's own table, as they are"}
    table.with_name(table.name + ".metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


_Table = tuple[tuple[str, ...], list[dict[str, Any]], dict[str, Any]]
"""A sample table's columns, its people and what its metadata says of them."""


def _disease_table(definition: DiseaseDefinition, rows: Sequence[Mapping[str, Any]], lab_evidence: Sequence[Mapping[str, Mapping[str, Any]]]) -> _Table:
    people, counts = cases_and_controls(definition, rows, lab_evidence)
    reported = _reported_disease_counts(len(rows), len(people), counts)
    LOGGER.info("All of Us disease %s: n_cases=%s n_controls=%s", definition.canonical_name, reported["n_cases"], reported["n_controls"])
    columns = (
        "sample_id", "person_id", "target", "age_at_onset", "phenotype_occurrence_count", "first_condition_date", "observation_start_date",
        "observation_end_date", "age_at_first_condition", *DISEASE_COVARIATES,
    )
    return columns, people, {"covariate_columns": DISEASE_COVARIATES, "min_condition_dates": MIN_DISEASE_OCCURRENCES, **reported}


def _trait_table(definition: MeasurementDefinition, rows: Iterable[Mapping[str, Any]]) -> _Table:
    people, summary = measurement_targets(definition, rows)
    reported = _reported_trait_counts(summary)
    LOGGER.info(
        "All of Us trait %s: n_persons=%s repeatability=%.3f+-%.3f mean_reliability=%.3f n_persons_with_gross_errors=%s",
        definition.canonical_name, reported["n_persons"], summary["repeatability"], summary["repeatability_sd"], summary["mean_target_reliability"],
        reported["n_persons_with_gross_errors"],
    )
    columns = ("sample_id", "person_id", "target", "occasion_count", "target_reliability", "measurement_source", *TRAIT_COVARIATES)
    return columns, people, {
        "covariate_columns": TRAIT_COVARIATES,
        "analysis_scale": f"Box-Cox exponent {summary['box_cox_exponent']:.6g}, learned; in the canonical unit at the readings' geometric mean",
        "target_definition": (
            "E[T_i | occasions] and 1 - Var(T_i | occasions) / tau^2 under the per-occasion model "
            "z_ij = h(y_ij) = d_ij'gamma + T_i + e_ij (phenotype_measurement): h a learned Box-Cox "
            "transform, T_i ~ N(0, tau^2), e_ij normal of a few learned sizes, each with its learned "
            "share of the readings; d_ij: intercept, age, age squared, sex at birth, age x female. Averaged over the "
            "level's share of a reading's variance, every share as likely as another before the readings"
        ),
        **summary,
        **reported,
    }


_PHENOTYPE_EXCLUSION_COUNTS = (
    "n_excluded_sparse_ehr",
    "n_excluded_ambiguous_code",
    "n_excluded_sex",
    "n_excluded_age",
    "n_excluded_one_date",
    "n_excluded_lab_evidence",
    "n_excluded_control_exclusion",
)


def cases_and_controls(
    definition: DiseaseDefinition, rows: Sequence[Mapping[str, Any]], lab_evidence: Sequence[Mapping[str, Mapping[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The cases and the controls (``DiseaseDefinition``) among the disease query's rows, and how many people went where.

    ``lab_evidence`` holds ``lab_criterion_evidence`` of each lab criterion.
    Everyone who is neither case nor control is left out and counted by reason:
    fewer than MIN_DISEASE_OCCURRENCES condition dates, an ambiguous code, the
    wrong sex, an age below the minimum, one diagnosis date without supporting
    evidence, qualifying lab values short of the criterion, or a control
    exclusion code or drug. A case's age of onset is its earliest evidence:
    first diagnosis, first case procedure or first qualifying lab occasion of a
    met criterion. Cases are counted by their evidence, the kinds they have
    joined by "+" ("diagnosis+lab"), so the counts partition them.
    """
    criteria = definition.lab_criteria
    if len(lab_evidence) != len(criteria):
        raise ValueError("lab_evidence must hold one person table per lab criterion")
    training_rows: list[dict[str, Any]] = []
    exclusion_counts: Counter[str] = Counter()
    case_evidence_counts: Counter[str] = Counter()
    for row in rows:
        person_id = str(row["person_id"])
        occurrence_count = int(row["phenotype_occurrence_count"])
        met_lab_ages: list[float] = []
        has_qualifying_lab = False
        for criterion, evidence in zip(criteria, lab_evidence, strict=True):
            lab_row = evidence.get(person_id)
            if lab_row is None:
                continue
            # A listed person has an occasion that may qualify; the count and dates are of those that surely do.
            has_qualifying_lab = True
            if int(lab_row["qualifying_occasion_count"]) < 2:
                continue
            first_date = _as_date(lab_row["first_qualifying_date"])
            if (_as_date(lab_row["last_qualifying_date"]) - first_date).days >= criterion.minimum_span_days:
                met_lab_ages.append(_age_on(first_date, int(row["year_of_birth"])))
        medication_supported = (
            definition.case_medication is not None
            and int(row["case_medication_dates"]) >= definition.case_medication_minimum_dates
        )
        diagnosed = occurrence_count >= MIN_DISEASE_OCCURRENCES or (occurrence_count == 1 and medication_supported)
        procedure_case = int(row["case_procedure_dates"]) > 0
        onset_ages = [
            *([float(row["age_at_first_condition"])] if diagnosed else []),
            *([float(row["age_at_first_case_procedure"])] if procedure_case else []),
            *met_lab_ages,
        ]
        if int(row["condition_dates"]) < MIN_DISEASE_OCCURRENCES:
            exclusion_counts["n_excluded_sparse_ehr"] += 1
        elif bool(row["has_ambiguous_code"]):
            exclusion_counts["n_excluded_ambiguous_code"] += 1
        elif definition.required_sex is not None and row.get("sex_at_birth_name") != definition.required_sex:
            exclusion_counts["n_excluded_sex"] += 1
        elif onset_ages:
            onset_age = min(onset_ages)
            if onset_age < definition.minimum_case_age_years:
                exclusion_counts["n_excluded_age"] += 1
                continue
            evidence = (("diagnosis", diagnosed), ("procedure", procedure_case), ("lab", bool(met_lab_ages)))
            case_evidence_counts["+".join(name for name, present in evidence if present)] += 1
            training_rows.append(dict(row, target=1, age_at_onset=onset_age))
        elif occurrence_count >= 1:
            # One diagnosis date without supporting evidence: neither a clean
            # control nor a case.
            exclusion_counts["n_excluded_one_date"] += 1
        elif has_qualifying_lab:
            exclusion_counts["n_excluded_lab_evidence"] += 1
        elif bool(row["has_control_exclusion_code"]) or bool(row["has_control_exclusion_medication"]):
            exclusion_counts["n_excluded_control_exclusion"] += 1
        elif float(row["age_at_observation_end"]) < definition.minimum_control_age_years:
            exclusion_counts["n_excluded_age"] += 1
        else:
            training_rows.append(dict(row, target=0, age_at_onset=None))
    for row in training_rows:
        age = float(row["age_at_observation_end"])
        row["age_at_observation_end_squared"] = age * age
        row["age_at_observation_end_x_female"] = age if row.get("sex_at_birth_name") == "female" else 0.0
        row["log1p_pre_landmark_condition_dates"] = math.log1p(int(row["pre_landmark_condition_dates"]))
    return training_rows, {
        "n_cases": case_evidence_counts.total(),
        "n_controls": len(training_rows) - case_evidence_counts.total(),
        "n_cases_by_evidence": dict(sorted(case_evidence_counts.items())),
        **{name: exclusion_counts[name] for name in _PHENOTYPE_EXCLUSION_COUNTS},
    }


def _reported_disease_counts(raw_row_count: int, row_count: int, phenotype_counts: Mapping[str, Any]) -> dict[str, Any]:
    """The disease's participant counts as its metadata and log write them: the participants the query returned split
    into the sample table's rows and each exclusion reason, the rows into cases and controls, and the cases by their
    evidence, each split by reportable_partition, so no count of 1 to 20 is written or follows from those written."""
    raw = reportable_count(raw_row_count)
    reported: dict[str, Any] = {"raw_row_count": raw} | reportable_partition(
        raw, {"row_count": row_count, **{name: phenotype_counts[name] for name in _PHENOTYPE_EXCLUSION_COUNTS}}
    )
    reported |= reportable_partition(
        reported["row_count"], {name: phenotype_counts[name] for name in ("n_cases", "n_controls")}
    )
    reported["n_cases_by_evidence"] = reportable_partition(reported["n_cases"], phenotype_counts["n_cases_by_evidence"])
    return reported


def measurement_targets(
    definition: MeasurementDefinition, rows: Iterable[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Turn the measurement query's rows, one per person, into training rows.

    Returns (training rows, summary for the metadata).
    A person's readings are their occasions through the trait's value formula,
    so a person whose eGFR needs the sex at birth they lack is dropped. Their
    occasions are the untreated ones when there are any, otherwise
    the treated ones corrected to their untreated equivalent (DIVIDE/ADD), or
    none (EXCLUDE). Persons with no occasion left are dropped. The target is
    E[T_i | occasions] under phenotype_measurement's per-occasion model, with
    its reliability. What the readings don't say of the level's share of their
    variance, all of it where nobody has a second occasion, stays open there
    and is averaged over.
    """
    people = person_occasions(rows)
    # Each kept person with the mask of their occasions kept, those occasions' readings and the readings' derivatives
    # in their recorded values, and the readings' source.
    kept: list[tuple[PersonOccasions, np.ndarray, np.ndarray, np.ndarray, str]] = []
    n_without_retained_occasion = 0
    n_sex_at_birth_unknown = 0
    n_treated_only_excluded = 0
    for person in people:
        if person.treated.any() and definition.treatment is None:
            raise ValueError(
                f"{definition.canonical_name}: treated occasions returned for a trait without a medication rule"
            )
        possible = _possible_readings(definition, person)
        if not person.values.size:
            n_without_retained_occasion += 1
        elif len(possible) > 1:
            n_sex_at_birth_unknown += 1
        elif not person.treated.all():
            untreated = ~person.treated
            readings, slopes = possible[0]
            kept.append((person, untreated, readings[untreated], slopes[untreated], "untreated"))
        elif definition.treatment is None or definition.treatment.correction is TreatmentCorrection.EXCLUDE:
            n_treated_only_excluded += 1
        else:
            kept.append((person, person.treated, *_untreated_equivalent(*possible[0], definition.treatment), "treated_corrected"))
    if not kept:
        raise ValueError(f"{definition.canonical_name}: no person has a retained measurement occasion")

    counts = np.array([readings.shape[0] for _person, _selected, readings, _slopes, _source in kept])
    person_index = np.repeat(np.arange(len(kept)), counts)
    ages = np.concatenate([person.ages[selected] for person, selected, *_rest in kept])
    female = np.repeat([person.sex_at_birth_name == "female" for person, *_rest in kept], counts)
    sex_levels = np.repeat(
        ["missing" if person.sex_at_birth_concept_id in (None, "") else str(person.sex_at_birth_concept_id) for person, *_rest in kept],
        counts,
    )
    occasions = Occasions(
        person_index=person_index,
        values=np.concatenate([readings for _person, _selected, readings, _slopes, _source in kept]),
        design=_occasion_design(ages, female.astype(np.float64), list(sex_levels)),
        recorded=np.concatenate([person.values[selected] for person, selected, *_rest in kept]),
        slopes=np.concatenate([slopes for _person, _selected, _readings, slopes, _source in kept]),
    )
    fit = fit_occasion_model(occasions)
    gross = fit.gross_error > 0.5  # more likely than not
    training_rows = []
    for position, (person, selected, _readings, _slopes, source) in enumerate(kept):
        occasion_ages = person.ages[selected]
        is_female = person.sex_at_birth_name == "female"
        mean_age = float(occasion_ages.mean())
        training_rows.append({
            "sample_id": person.person_id,
            "person_id": person.person_id,
            "target": float(fit.level_mean[position]),
            "occasion_count": int(occasion_ages.shape[0]),
            "target_reliability": float(fit.reliability[position]),
            "measurement_source": source,
            "age_at_measurement": mean_age,
            "age_at_measurement_squared": float(np.mean(np.square(occasion_ages))),
            "age_at_measurement_x_female": mean_age if is_female else 0.0,
            "sex_at_birth_concept_id": person.sex_at_birth_concept_id,
        })
    unrecognized_unit_persons: Counter[str] = Counter()
    for person in people:
        unrecognized_unit_persons.update(person.unrecognized_unit_labels)
    # 0.25, 0.75: quartiles of a metadata summary.
    summary = {
        "n_persons_with_analyte_rows": len(people),
        "n_persons": len(training_rows),
        "n_persons_by_source": dict(Counter(source for *_rest, source in kept)),
        "n_persons_without_retained_occasion": n_without_retained_occasion,
        "n_persons_sex_at_birth_unknown": n_sex_at_birth_unknown,
        "n_persons_treated_only_excluded": n_treated_only_excluded,
        "n_measurement_rows": sum(person.row_count for person in people),
        "excluded_row_counts": {
            reason: sum(person.excluded_row_counts[reason] for person in people) for reason in MEASUREMENT_EXCLUSION_REASONS
        },
        "excluded_row_person_counts": {
            reason: sum(person.excluded_row_counts[reason] > 0 for person in people) for reason in MEASUREMENT_EXCLUSION_REASONS
        },
        "unrecognized_unit_person_counts": dict(unrecognized_unit_persons.most_common()),
        "n_occasions": int(counts.sum()),
        "occasions_per_person_quartiles": [float(value) for value in np.quantile(counts, (0.25, 0.5, 0.75))],
        "box_cox_exponent": fit.exponent,
        "level_variance": fit.level_variance,
        "n_persons_with_gross_errors": int(np.unique(person_index[gross]).size),
        "gross_error_share": float(np.mean(gross)),
        "noise_second_moment": fit.noise_second_moment,
        "repeatability": fit.repeatability,
        "repeatability_sd": fit.repeatability_deviation,
        "log_evidence": fit.log_evidence,
        "mean_target_reliability": float(np.mean(fit.reliability)),
        "target_mean": float(np.mean(fit.level_mean)),
        "target_sd": float(np.std(fit.level_mean)),
    }
    return training_rows, summary


def _untreated_equivalent(values: np.ndarray, slopes: np.ndarray, treatment: TreatmentRule) -> tuple[np.ndarray, np.ndarray]:
    """Each treated occasion's untreated equivalent on the linear scale, value / amount or value + amount, and its
    derivative in the recorded value (the reading's, divided by the amount or not)."""
    if treatment.correction is TreatmentCorrection.ADD:
        return values + treatment.amount, slopes
    return values / treatment.amount, slopes / treatment.amount


def _occasion_design(ages: np.ndarray, female: np.ndarray, sex_levels: list[str]) -> np.ndarray:
    """Every occasion's fixed-effect row: intercept, centered age and squared age, one indicator per sex-at-birth
    level other than the most common one (a missing value is its own level) and centered age x female. A column
    that adds no rank to the ones before it (one sex only, or too few distinct ages) is left out."""
    level_counts = Counter(sex_levels)
    reference_level = max(level_counts, key=lambda level: (level_counts[level], level))
    centered_ages = ages - ages.mean()
    squared_ages = np.square(ages)
    columns = [
        np.ones_like(ages),
        centered_ages,
        squared_ages - squared_ages.mean(),
        *(
            np.array([1.0 if sex_level == level else 0.0 for sex_level in sex_levels])
            for level in sorted(level_counts)
            if level != reference_level
        ),
        centered_ages * female,
    ]
    kept: list[np.ndarray] = []
    for column in columns:
        if np.linalg.matrix_rank(np.column_stack([*kept, column])) > len(kept):
            kept.append(column)
    return np.column_stack(kept)


def _reported_trait_counts(summary: Mapping[str, Any]) -> dict[str, Any]:
    """The trait summary's participant counts as its metadata and log write them: the persons with analyte rows split
    by what became of them and the kept ones by their occasions' source (reportable_partition), and each exclusion
    reason's and unit label's persons on their own (reportable_count). A count of rows or occasions is written only
    beside a written count of the participants it belongs to."""
    persons = reportable_count(summary["n_persons_with_analyte_rows"])
    reported: dict[str, Any] = {"n_persons_with_analyte_rows": persons} | reportable_partition(persons, {
        name: summary[name]
        for name in ("n_persons", "n_persons_without_retained_occasion", "n_persons_sex_at_birth_unknown", "n_persons_treated_only_excluded")
    })
    reported["n_persons_by_source"] = reportable_partition(reported["n_persons"], summary["n_persons_by_source"])
    reported["n_measurement_rows"] = _beside(persons, summary["n_measurement_rows"])
    reported["n_occasions"] = _beside(reported["n_persons"], summary["n_occasions"])
    reported["n_persons_with_gross_errors"] = reportable_count(summary["n_persons_with_gross_errors"])
    reported["gross_error_share"] = summary["gross_error_share"] if reported["n_persons_with_gross_errors"].isdigit() else "suppressed"
    reported["excluded_row_person_counts"] = {
        reason: reportable_count(count) for reason, count in summary["excluded_row_person_counts"].items()
    }
    reported["excluded_row_counts"] = {
        reason: _beside(reported["excluded_row_person_counts"][reason], count) for reason, count in summary["excluded_row_counts"].items()
    }
    reported["unrecognized_unit_person_counts"] = {
        label: reportable_count(count) for label, count in summary["unrecognized_unit_person_counts"].items()
    }
    return reported


def _beside(participants: str, count: int) -> str:
    """A count of rows or occasions, written only beside a written count of the participants it belongs to."""
    return str(count) if participants.isdigit() else "suppressed"
