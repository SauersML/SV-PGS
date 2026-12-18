"""Made-up health records of made-up people, as OMOP tables in DuckDB behind a small server that speaks BigQuery's REST interface.

``write_records`` turns who has which disease and everybody's level of the measured traits into diagnoses, prescriptions, procedures,
visits and readings, with what makes real records hard: people without any, a diagnosis on one date only, drugs without a diagnosis, wrong
units, treated readings, readings of a hospital stay. The codes are those of the package's own definitions, because only they reach its
queries; no number here says anything about the disease that a code names.

``serve`` answers the queries that the pipeline sends, so its own command, Google's client and every query run as they are:

    export BIGQUERY_EMULATOR_HOST=http://localhost:PORT GOOGLE_APPLICATION_CREDENTIALS=... GOOGLE_PROJECT=rehearsal WORKSPACE_CDR=omop.cdr
"""

from __future__ import annotations

import datetime
import json
import threading
from collections.abc import Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from all_of_us import phenotypes, trait_definitions

DATASET = "omop.cdr"
FEMALE, MALE = 45878463, 45880669
FIRST_DAY, LAST_DAY = np.datetime64("2012-01-01"), np.datetime64("2024-01-01")
WITHOUT_RECORDS, SPARSE = 0.03, 0.02
"""The share of people with no health records at all, and with a single day of them."""
SINGLE_DIAGNOSIS = 0.3
"""People with a disease's code on one date only, as a share of its cases."""
BY_DRUG, WITH_PROCEDURE = 0.3, 0.1
"""The shares of a disease's cases with one diagnosis and its drug, and with a procedure, where the definition knows any."""
EXCLUDED, AMBIGUOUS, DRUG_WITHOUT_DISEASE = 0.01, 0.003, 0.01
IN_HOSPITAL, PREGNANT, GROSS_ERROR = 0.1, 0.05, 0.003
READINGS = 3.5
"""Readings of each measured trait a person, on average, before those outside the records are dropped."""
IN_WINDOW = 0.02
"""The share of people with a record that opens one of a measured trait's clinical windows, for each window."""
ENROLLED = 0.6
"""The share of people whom the programme measured itself: it writes three readings, and their mean as a concept of its own."""
PAGE = 10_000
"""Rows in one answer, so that the client has to turn pages."""

TABLES = {
    "person": "person_id BIGINT, year_of_birth BIGINT, sex_at_birth_concept_id BIGINT",
    "observation_period": "person_id BIGINT, observation_period_start_date DATE, observation_period_end_date DATE",
    "condition_occurrence": "person_id BIGINT, condition_concept_id BIGINT, condition_start_date DATE",
    "drug_exposure": "person_id BIGINT, drug_concept_id BIGINT, drug_exposure_start_date DATE",
    "procedure_occurrence": "person_id BIGINT, procedure_concept_id BIGINT, procedure_date DATE",
    "visit_occurrence": "person_id BIGINT, visit_concept_id BIGINT, visit_start_date DATE, visit_end_date DATE",
    "observation": "person_id BIGINT, observation_concept_id BIGINT, observation_date DATE",
    "measurement": (
        "person_id BIGINT, measurement_concept_id BIGINT, measurement_date DATE, value_as_number DOUBLE, unit_concept_id BIGINT, measurement_id BIGINT, "
        "measurement_type_concept_id BIGINT, operator_concept_id BIGINT, measurement_source_concept_id BIGINT, value_source_value VARCHAR"
    ),
    "concept": "concept_id BIGINT, concept_name VARCHAR, vocabulary_id VARCHAR, standard_concept VARCHAR, concept_code VARCHAR",
    "concept_ancestor": "ancestor_concept_id BIGINT, descendant_concept_id BIGINT",
}

LEVELS = {
    "white_blood_cell_count": (lambda level, female: 6.8 * np.exp(0.22 * level), 0.9, (("thousand per microliter", 1.0, 0.7), ("billion per liter", 1.0, 0.2), ("", 1.0, 0.1)), None),
    "ldl_cholesterol": (lambda level, female: 115.0 * np.exp(0.25 * level), 12.0, (("milligram per deciliter", 1.0, 0.95), ("millimole per liter", 1 / 38.67, 0.05)), lambda value: 0.7 * value),
    "systolic_blood_pressure": (lambda level, female: 124.0 + 17.0 * level, 9.0, (("millimeter mercury column", 1.0, 1.0),), lambda value: value - 15.0),
    "egfr_ckd_epi_2021": (lambda level, female: (0.95 - 0.2 * female) * np.exp(-0.18 * level), 0.06, (("milligram per deciliter", 1.0, 1.0),), None),
}
"""Each measured trait's value at a person's level (a standard normal number), the noise of one reading, the units it is written in with
their scale and share, and what its treatment does to it."""


def usual_value(name: str, level: np.ndarray, female: np.ndarray, age: np.ndarray) -> np.ndarray:
    """Everybody's value of a measured trait without the noise of a reading, as a disease's lab criterion reads it: of creatinine the eGFR."""
    value = LEVELS[name][0](level, female)
    if trait_definitions.trait_named(name).value_formula == "identity":
        return value
    return np.where(female == 1, *(phenotypes.ckd_epi_2021(value, age, sex)[0] for sex in ("female", "male")))


class Vocabulary:
    """The concepts of the package's definitions. Every code has a more special one below it, which the records carry; of ATC codes, a
    longer one also lies below the shorter that begins it."""

    def __init__(self) -> None:
        self.names: dict[tuple[str, str], int] = {}
        self.rows: list[tuple[int, str, str, str, str]] = [(FEMALE, "Female", "PPI", "", "SexAtBirth_Female"), (MALE, "Male", "PPI", "", "SexAtBirth_Male")]

    def concept(self, vocabulary: str, code: str, name: str = "") -> int:
        if (vocabulary, code) not in self.names:
            self.names[vocabulary, code] = number = 10_000_000 + 2 * len(self.names)
            self.rows += [(number, name or f"{vocabulary} {code}", vocabulary, "S", code), (number + 1, f"special {vocabulary} {code}", "made up", "S", f"special-{vocabulary}-{code}")]
        return self.names[vocabulary, code]

    def carried(self, vocabulary: str, codes: Sequence[str], rng: np.random.Generator, size: int) -> np.ndarray:
        """What ``size`` records carry: concepts below ones of ``codes``."""
        return rng.choice([self.concept(vocabulary, code) + 1 for code in codes], size)

    def ancestors(self) -> list[tuple[int, int]]:
        pairs = [(number, number + below) for number in self.names.values() for below in (0, 1)]
        drugs = [(code, number) for (vocabulary, code), number in self.names.items() if vocabulary == "ATC"]
        return pairs + [(above, number + below) for short, above in drugs for code, number in drugs if code != short and code.startswith(short) for below in (0, 1)]


def _table(connection: Any, name: str, columns: Sequence[Any]) -> None:
    """The table ``name`` of ``columns``, in the order of TABLES."""
    fields = [field.split() for field in TABLES[name].split(", ")]
    frame = pd.DataFrame({field: column for (field, _kind), column in zip(fields, columns, strict=True)})
    connection.register("made", frame)
    connection.execute(f"CREATE TABLE {DATASET}.{name} AS SELECT {', '.join(f'CAST({field} AS {kind}) AS {field}' for field, kind in fields)} FROM made")
    connection.unregister("made")


def write_records(
    path: Path, ids: np.ndarray, female: np.ndarray, age: np.ndarray, diseases: Sequence[tuple[trait_definitions.DiseaseDefinition, np.ndarray]],
    levels: Mapping[str, np.ndarray], rng: np.random.Generator,
) -> None:
    """The records in the DuckDB file at ``path``: ``diseases`` has each definition and who has it, ``levels`` everybody's level of each
    measured trait. ``ids`` are whole numbers."""
    import duckdb

    count, words = ids.size, Vocabulary()
    seen = rng.random(count) >= WITHOUT_RECORDS
    sparse = seen & (rng.random(count) < SPARSE)
    start = FIRST_DAY + rng.integers(0, 5 * 365, count)
    length = (LAST_DAY - start).astype(np.int64)
    none = np.zeros(0, dtype=np.int64)
    events: dict[str, list[tuple[np.ndarray, ...]]] = {  # a kind that nobody has is an empty table
        kind: [(none, none, none.astype("datetime64[D]"), *more)]
        for kind, more in (("condition", ()), ("drug", ()), ("procedure", ()), ("visit", (none.astype("datetime64[D]"),)), ("observation", ()), ("measurement", (none, none, none)))
    }

    def add(kind: str, people: np.ndarray, concepts: Any, after: np.ndarray, *more: np.ndarray) -> None:
        """Records of ``people`` (rows) ``after`` so many days, but for those without records and days after the last."""
        kept = seen[people] & ~sparse[people] & (after >= 0) & (after < length[people])
        events[kind].append((ids[people][kept], np.broadcast_to(concepts, people.shape)[kept], (start[people] + after)[kept], *(column[kept] for column in more)))

    everyone = np.arange(count)
    early, later = np.repeat(everyone, 1 + rng.poisson(4, count)), np.repeat(everyone, rng.poisson(20, count))
    visit = words.concept("SNOMED", "made-up-visit") + 1
    add("condition", early, visit, rng.integers(0, 365, early.size))
    add("condition", later, visit, rng.integers(365, 12 * 365, later.size))
    lone = np.flatnonzero(sparse)
    events["condition"].append((ids[lone], np.full(lone.size, visit), start[lone] + 30))

    for rule, case in diseases:
        cases, others = np.flatnonzero(case), np.flatnonzero(~case)
        onset = 366 + np.floor(rng.random(count) * np.maximum(length - 1_200, 1)).astype(np.int64)
        drug = rule.case_medication
        treated = cases[rng.random(cases.size) < BY_DRUG] if drug else cases[:0]
        diagnosed = np.setdiff1d(cases, treated)
        dates = np.repeat(diagnosed, 2 + rng.poisson(1.5, diagnosed.size))
        turn = np.arange(dates.size) - np.searchsorted(dates, dates)
        add("condition", dates, words.carried("SNOMED", rule.case_snomed_codes, rng, dates.size), onset[dates] + 90 * turn + rng.integers(0, 60, dates.size))
        once = np.concatenate([treated, others[rng.random(others.size) < SINGLE_DIAGNOSIS * case.mean()]])
        add("condition", once, words.carried("SNOMED", rule.case_snomed_codes, rng, once.size), onset[once])
        if drug:
            doses = np.repeat(treated, rule.case_medication_minimum_dates + 1)
            add("drug", doses, words.carried("ATC", drug.atc_codes, rng, doses.size), onset[doses] + 30 * (np.arange(doses.size) - np.searchsorted(doses, doses)))
        if rule.control_exclusion_medication:
            taking = others[rng.random(others.size) < DRUG_WITHOUT_DISEASE]
            add("drug", taking, words.carried("ATC", rule.control_exclusion_medication.atc_codes, rng, taking.size), onset[taking])
        for vocabulary, codes in (("SNOMED", rule.case_procedure_snomed_codes), ("CPT4", rule.case_procedure_cpt4_codes)):
            if codes:
                operated = cases[rng.random(cases.size) < WITH_PROCEDURE]
                add("procedure", operated, words.carried(vocabulary, codes, rng, operated.size), onset[operated] + 20)
        for codes, people, share in ((rule.control_exclusion_snomed_codes, others, EXCLUDED), (rule.ambiguous_snomed_codes, everyone, AMBIGUOUS)):
            if codes:
                chosen = people[rng.random(people.size) < share]
                add("condition", chosen, words.carried("SNOMED", codes, rng, chosen.size), onset[chosen])

    for name, level in levels.items():
        rule = trait_definitions.trait_named(name)
        value_at, noise, units, effect = LEVELS[name]
        people = np.repeat(everyone, rng.poisson(READINGS, count))
        after = rng.integers(0, 12 * 365, people.size)
        values = value_at(level, female)[people] + noise * rng.normal(size=people.size)
        if rule.treatment is not None and effect is not None:
            treated = np.flatnonzero(rng.random(count) < 0.15)
            begun = np.full(count, np.iinfo(np.int64).max)
            begun[treated] = np.floor(rng.random(treated.size) * length[treated]).astype(np.int64)
            add("drug", treated, words.carried("ATC", rule.treatment.medication.atc_codes, rng, treated.size), begun[treated])
            values = np.where(after >= begun[people], effect(values), values)
        values = np.where(rng.random(people.size) < GROSS_ERROR, 10 * values, values)
        unit = rng.choice(len(units), people.size, p=[share for _name, _scale, share in units])
        concepts = np.array([words.concept("UCUM", label, label) if label else 0 for label, _scale, _share in units])
        written = (values * np.array([scale for _name, scale, _share in units])[unit]).round(3)
        add("measurement", people, words.carried("LOINC", rule.loinc_codes, rng, people.size) - 1, after, written, concepts[unit], np.zeros(people.size))
        if rule.physical_measurement_concept_ids:
            enrolled = np.flatnonzero(rng.random(count) < ENROLLED)
            day, readings = rng.integers(0, 365, enrolled.size), value_at(level, female)[enrolled][:, None] + noise * rng.normal(size=(enrolled.size, 3))
            shown = [(words.concept("LOINC", rule.loinc_codes[0]), source, readings[:, turn]) for turn, source in enumerate(rule.excluded_source_concept_ids)]
            for concept, source, reading in [*shown, (rule.physical_measurement_concept_ids[0], 0, readings[:, 1:].mean(axis=1))]:
                add("measurement", enrolled, concept, day, reading.round(1), np.full(enrolled.size, concepts[0]), np.full(enrolled.size, source))
        for window in rule.clinical_windows:
            inside = np.flatnonzero(rng.random(count) < IN_WINDOW)
            chosen = rng.integers(0, len(window.concepts), inside.size)
            for index, concept in enumerate(window.concepts):
                some = inside[chosen == index]
                add(concept.domain, some, words.concept(concept.vocabulary_id, concept.concept_code) + 1, rng.integers(0, 12 * 365, some.size))

    stays = np.flatnonzero(rng.random(count) < IN_HOSPITAL)
    arrived = np.floor(rng.random(stays.size) * length[stays]).astype(np.int64)
    add("visit", stays, words.carried("Visit", trait_definitions.ACUTE_CARE_VISIT_CODES, rng, stays.size), arrived, start[stays] + arrived + rng.integers(0, 10, stays.size))
    mothers = np.flatnonzero((female == 1) & (age < 45) & (rng.random(count) < PREGNANT / 0.2))
    for kind, code in (("condition", 0), ("observation", 1)):
        add(kind, mothers, words.carried("SNOMED", trait_definitions.PREGNANCY_SNOMED_CODES[code : code + 1], rng, mothers.size), rng.integers(0, 12 * 365, mothers.size))

    connection = duckdb.connect(str(path))
    connection.execute("CREATE SCHEMA cdr")
    _table(connection, "person", (ids, np.floor(2024 - age), np.where(female == 1, FEMALE, MALE)))
    _table(connection, "observation_period", (ids[seen], start[seen], np.full(int(seen.sum()), LAST_DAY)))
    for kind, name in (("condition", "condition_occurrence"), ("drug", "drug_exposure"), ("procedure", "procedure_occurrence"), ("visit", "visit_occurrence"), ("observation", "observation")):
        _table(connection, name, [np.concatenate(column) for column in zip(*events[kind])])
    readings = [np.concatenate(column) for column in zip(*events["measurement"])]
    source, size = readings.pop(), readings[0].size
    _table(connection, "measurement", (*readings, np.arange(size), np.full(size, 32856), np.zeros(size), source, np.full(size, "")))
    _table(connection, "concept", list(zip(*words.rows)))
    _table(connection, "concept_ancestor", list(zip(*words.ancestors())))
    connection.close()


def translated(sql: str, parameters: Mapping[str, tuple[str, Any]]) -> str:
    """A BigQuery query as DuckDB reads it, each parameter (its type, its value) in its place."""
    import sqlglot
    from sqlglot import exp

    def literal(kind: str, value: Any) -> exp.Expression:
        if isinstance(value, list):
            return exp.Array(expressions=[literal(kind, element) for element in value])
        if kind == "STRING":
            return exp.Literal.string(str(value))
        # Only the types the queries use: DuckDB would take a value whatever its type is called, BigQuery refuses it.
        name, number = {"INT64": ("BIGINT", int), "FLOAT64": ("DOUBLE", float)}[kind]
        return exp.cast(exp.Null() if value is None else exp.Literal.number(repr(number(value))), name)

    def substitute(node: exp.Expression) -> exp.Expression:
        return literal(*parameters[node.this.name]) if isinstance(node, exp.Parameter) else node

    return sqlglot.parse_one(sql, read="bigquery").transform(substitute).sql(dialect="duckdb")


def _parameters(listed: Sequence[Mapping[str, Any]]) -> dict[str, tuple[str, Any]]:
    """The query parameters of a request, as ``translated`` takes them."""
    result = {}
    for entry in listed:
        kind, value = entry["parameterType"], entry["parameterValue"]
        if kind["type"] == "ARRAY":
            result[entry["name"]] = kind["arrayType"]["type"], [element.get("value") for element in value.get("arrayValues", [])]
        else:
            result[entry["name"]] = kind["type"], value.get("value")
    return result


def _cell(value: Any) -> dict[str, Any]:
    if isinstance(value, (list, tuple)):
        return {"v": [_cell(element) for element in value]}
    if isinstance(value, bool):
        return {"v": "true" if value else "false"}
    return {"v": None if value is None else value.isoformat() if isinstance(value, datetime.date) else str(value)}


def _schema(description: Sequence[Sequence[Any]]) -> list[dict[str, str]]:
    """BigQuery's names for the columns that DuckDB's DESCRIBE lists."""
    fields = []
    for name, kind, *_rest in description:
        single = kind.removesuffix("[]")
        type_ = next((known for start, known in (("DATE", "DATE"), ("BOOL", "BOOLEAN"), ("VARCHAR", "STRING"), ("DOUBLE", "FLOAT"), ("DECIMAL", "FLOAT")) if single.startswith(start)), "INTEGER")
        fields.append({"name": name, "type": type_, "mode": "REPEATED" if single != kind else "NULLABLE"})
    return fields


def credentials(path: Path, port: int) -> None:
    """A made-up service account, whose tokens come from the server itself."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048).private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    path.write_text(json.dumps({"type": "service_account", "project_id": "rehearsal", "private_key_id": "made-up", "private_key": key.decode(),
                                "client_email": "rehearsal@localhost", "client_id": "0", "token_uri": f"http://localhost:{port}/token"}))
    path.chmod(0o600)


def serve(path: Path, port: int) -> ThreadingHTTPServer:
    """The server of the database at ``path``, answering on localhost in a thread of its own until ``shutdown``."""
    import duckdb

    connection, turn, jobs = duckdb.connect(str(path), read_only=True), threading.Lock(), {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_arguments: Any) -> None:
            pass

        def answer(self, body: Mapping[str, Any], status: int = 200) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def refuse(self, reason: str) -> None:
            self.answer({"error": {"code": 400, "message": reason, "errors": [{"reason": "invalidQuery", "message": reason}]}}, 400)

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.path == "/token":
                return self.answer({"access_token": "made-up", "expires_in": 3600, "token_type": "Bearer"})
            request = json.loads(raw)
            job, query = request["jobReference"], request["configuration"]["query"]
            try:
                sql = translated(query["query"], _parameters(query.get("queryParameters", [])))
                with turn:
                    schema = _schema(connection.execute(f"DESCRIBE {sql}").fetchall())
                    if request["configuration"].get("dryRun"):  # what it would read: the whole database, at most
                        return self.answer({"kind": "bigquery#job", "jobReference": job, "configuration": request["configuration"], "status": {"state": "DONE"},
                                            "statistics": {"query": {"totalBytesProcessed": str(path.stat().st_size)}}})
                    jobs[job["jobId"]] = {"schema": schema, "rows": connection.execute(sql).fetchall(), "resource": {
                        "kind": "bigquery#job", "id": f"{job['projectId']}:{job['jobId']}", "jobReference": job, "configuration": {"jobType": "QUERY", "query": query},
                        "status": {"state": "DONE"}, "statistics": {"query": {"statementType": "SELECT", "totalBytesBilled": str(path.stat().st_size)}},
                    }}
            except Exception as error:  # the client shows it as BigQuery's own refusal
                return self.refuse(f"{type(error).__name__}: {error}")
            self.answer(jobs[job["jobId"]]["resource"])

        def do_GET(self) -> None:
            address = urlparse(self.path)
            asked, (_, _, _, _project, kind, name) = parse_qs(address.query), address.path.strip("/").split("/")[-6:]
            if name not in jobs:
                return self.refuse(f"no job {name}")
            job = jobs[name]
            if kind == "jobs":
                return self.answer(job["resource"])
            first = int(asked.get("pageToken", ["0"])[0])
            last = min(first + min(PAGE, int(asked.get("maxResults", [PAGE])[0])), len(job["rows"]))
            repeated = [field["mode"] == "REPEATED" for field in job["schema"]]
            body = {"kind": "bigquery#getQueryResultsResponse", "jobReference": job["resource"]["jobReference"], "jobComplete": True, "schema": {"fields": job["schema"]},
                    "totalRows": str(len(job["rows"])),
                    "rows": [{"f": [_cell([] if value is None and many else value) for value, many in zip(row, repeated)]} for row in job["rows"][first:last]]}
            if last < len(job["rows"]):
                body["pageToken"] = str(last)
            self.answer(body)

    server = ThreadingHTTPServer(("localhost", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
