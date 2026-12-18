"""A made-up CDR: tables of OMOP CDM v5.4 as All of Us has them, in memory, with the concepts that the phenotype queries look for. The queries are written for BigQuery;
sqlglot translates them for DuckDB, with the literal values of their parameters."""
from __future__ import annotations

import datetime

import duckdb
import pytest
import sqlglot
from sqlglot import exp

from all_of_us.phenotypes import PersonOccasions, lab_criterion_evidence, person_occasions
from all_of_us.trait_definitions import DiseaseDefinition, LabCriterion, MeasurementDefinition
from all_of_us.trait_queries import criterion_parameters, disease_parameters, disease_sql, measurement_parameters, measurement_sql

DATASET = "aou_workspace.cdr_dataset"


OMOP_TABLES = {
    "person": (
        "person_id BIGINT, gender_concept_id BIGINT, year_of_birth BIGINT, race_concept_id BIGINT, "
        "ethnicity_concept_id BIGINT, sex_at_birth_concept_id BIGINT"
    ),
    "observation_period": (
        "observation_period_id BIGINT, person_id BIGINT, observation_period_start_date DATE, "
        "observation_period_end_date DATE"
    ),
    "measurement": (
        "measurement_id BIGINT, person_id BIGINT, measurement_concept_id BIGINT, measurement_date DATE, "
        "measurement_type_concept_id BIGINT, operator_concept_id BIGINT, value_as_number DOUBLE, "
        "unit_concept_id BIGINT, visit_occurrence_id BIGINT, measurement_source_concept_id BIGINT, "
        "value_source_value VARCHAR"
    ),
    "observation": "observation_id BIGINT, person_id BIGINT, observation_concept_id BIGINT, observation_date DATE",
    "condition_occurrence": (
        "condition_occurrence_id BIGINT, person_id BIGINT, condition_concept_id BIGINT, condition_start_date DATE"
    ),
    "procedure_occurrence": (
        "procedure_occurrence_id BIGINT, person_id BIGINT, procedure_concept_id BIGINT, procedure_date DATE"
    ),
    "drug_exposure": "drug_exposure_id BIGINT, person_id BIGINT, drug_concept_id BIGINT, drug_exposure_start_date DATE",
    "visit_occurrence": (
        "visit_occurrence_id BIGINT, person_id BIGINT, visit_concept_id BIGINT, visit_start_date DATE, "
        "visit_end_date DATE"
    ),
    "concept": (
        "concept_id BIGINT, concept_name VARCHAR, domain_id VARCHAR, vocabulary_id VARCHAR, "
        "concept_class_id VARCHAR, standard_concept VARCHAR, concept_code VARCHAR"
    ),
    "concept_ancestor": (
        "ancestor_concept_id BIGINT, descendant_concept_id BIGINT, min_levels_of_separation BIGINT, "
        "max_levels_of_separation BIGINT"
    ),
}
# (concept_id, concept_name, domain_id, vocabulary_id, concept_class_id, standard_concept, concept_code);
# the ids are the real OMOP vocabulary ids.
CONCEPTS = (
    (3016723, "Creatinine [Mass/volume] in Serum or Plasma", "Measurement", "LOINC", "Lab Test", "S", "2160-0"),
    (3004501, "Glucose [Mass/volume] in Serum or Plasma", "Measurement", "LOINC", "Lab Test", "S", "2345-7"),
    (3028437, "Cholesterol in LDL [Mass/volume] in Serum or Plasma by Direct assay", "Measurement", "LOINC",
     "Lab Test", "S", "18262-6"),
    (3023599, "MCV [Entitic volume] by Automated count", "Measurement", "LOINC", "Lab Test", "S", "787-2"),
    (3004410, "Hemoglobin A1c/Hemoglobin.total in Blood", "Measurement", "LOINC", "Lab Test", "S", "4548-4"),
    (3036277, "Body height", "Measurement", "LOINC", "Clinical Observation", "S", "8302-2"),
    (3004249, "Systolic blood pressure", "Measurement", "LOINC", "Clinical Observation", "S", "8480-6"),
    (903133, "Height", "Measurement", "PPI", "Clinical Observation", None, "height"),
    (903118, "Computed systolic blood pressure, mean of 2nd and 3rd measures", "Measurement", "PPI",
     "Clinical Observation", None, "blood-pressure-systolic-mean"),
    (903109, "Systolic blood pressure 1st reading", "Measurement", "PPI", "Clinical Observation", None,
     "blood-pressure-systolic-1"),
    (8840, "milligram per deciliter", "Unit", "UCUM", "Unit", "S", "mg/dL"),
    (8749, "micromole per liter", "Unit", "UCUM", "Unit", "S", "umol/L"),
    (8753, "millimole per liter", "Unit", "UCUM", "Unit", "S", "mmol/L"),
    (8582, "centimeter", "Unit", "UCUM", "Unit", "S", "cm"),
    (9330, "inch (US)", "Unit", "UCUM", "Unit", "S", "[in_us]"),
    (8876, "millimeter mercury column", "Unit", "UCUM", "Unit", "S", "mm[Hg]"),
    (8583, "femtoliter", "Unit", "UCUM", "Unit", "S", "fL"),
    (8554, "percent", "Unit", "UCUM", "Unit", "S", "%"),
    (0, "No matching concept", "Metadata", "None", "Undefined", None, "No matching concept"),
    (4172703, "=", "Meas Value Operator", "SNOMED", "Qualifier Value", "S", "276136004"),
    (4171756, "<", "Meas Value Operator", "SNOMED", "Qualifier Value", "S", "276139006"),
    (9201, "Inpatient Visit", "Visit", "Visit", "Visit", "S", "IP"),
    (9202, "Outpatient Visit", "Visit", "Visit", "Visit", "S", "OP"),
    (9203, "Emergency Room Visit", "Visit", "Visit", "Visit", "S", "ER"),
    (262, "Emergency Room and Inpatient Visit", "Visit", "Visit", "Visit", "S", "ERIP"),
    (8717, "Inpatient Hospital", "Visit", "CMS Place of Service", "Visit", "S", "21"),
    (4088927, "Pregnancy, childbirth and puerperium finding", "Condition", "SNOMED", "Clinical Finding", "S",
     "248982007"),
    (4299535, "Pregnancy", "Condition", "SNOMED", "Clinical Finding", "S", "77386006"),
    (4243056, "Not pregnant", "Condition", "SNOMED", "Clinical Finding", "S", "60001007"),
    (4047564, "Routine antenatal care", "Observation", "SNOMED", "Procedure", "S", "134435003"),
    (317510, "Leukemia", "Condition", "SNOMED", "Clinical Finding", "S", "93143009"),
    (4022139, "Administration of blood product", "Procedure", "SNOMED", "Procedure", "S", "116762002"),
    (2788717, "Transfusion of Nonautologous Red Blood Cells into Peripheral Vein, Percutaneous Approach",
     "Procedure", "ICD10PCS", "ICD10PCS", "S", "30233N1"),
    (2108119, "Transfusion, blood or blood components", "Procedure", "CPT4", "CPT4", "S", "36430"),
    (21601386, "ANTINEOPLASTIC AGENTS", "Drug", "ATC", "ATC 2nd", "C", "L01"),
    (1305058, "methotrexate", "Drug", "RxNorm", "Ingredient", "S", "6851"),
    (201820, "Diabetes mellitus", "Condition", "SNOMED", "Clinical Finding", "S", "73211009"),
    (201826, "Type 2 diabetes mellitus", "Condition", "SNOMED", "Clinical Finding", "S", "44054006"),
    (201254, "Type 1 diabetes mellitus", "Condition", "SNOMED", "Clinical Finding", "S", "46635009"),
    (4024659, "Gestational diabetes mellitus", "Condition", "SNOMED", "Clinical Finding", "S", "11687002"),
    (21600712, "DRUGS USED IN DIABETES", "Drug", "ATC", "ATC 2nd", "C", "A10"),
    (1503297, "metformin", "Drug", "RxNorm", "Ingredient", "S", "6809"),
    (21601853, "LIPID MODIFYING AGENTS", "Drug", "ATC", "ATC 2nd", "C", "C10"),
    (21601855, "HMG CoA reductase inhibitors", "Drug", "ATC", "ATC 4th", "C", "C10AA"),
    (1545958, "atorvastatin", "Drug", "RxNorm", "Ingredient", "S", "83367"),
    (320128, "Essential hypertension", "Condition", "SNOMED", "Clinical Finding", "S", "59621000"),
    (316866, "Hypertensive disorder", "Condition", "SNOMED", "Clinical Finding", "S", "38341003"),
    (21600381, "ANTIHYPERTENSIVES", "Drug", "ATC", "ATC 2nd", "C", "C02"),
    (21601664, "BETA BLOCKING AGENTS", "Drug", "ATC", "ATC 2nd", "C", "C07"),
    (1307046, "metoprolol", "Drug", "RxNorm", "Ingredient", "S", "6918"),
    (4001450, "Consent PII", "Observation", "PPI", "Module", None, "ConsentPII"),
    (4329041, "Pain", "Condition", "SNOMED", "Clinical Finding", "S", "22253000"),
    (45878463, "Female", "Meas Value", "LOINC", "Answer", "S", "LA3-6"),
    (45880669, "Male", "Meas Value", "LOINC", "Answer", "S", "LA2-8"),
    (903096, "PMI: Skip", "Observation", "PPI", "Answer", None, "PMI_Skip"),
)
# (ancestor, descendant, min, max); every standard or classification concept is its own ancestor.
CONCEPT_ANCESTORS = (
    (9201, 9201, 0, 0), (9201, 8717, 1, 1), (9202, 9202, 0, 0), (9203, 9203, 0, 0), (262, 262, 0, 0),
    (4088927, 4088927, 0, 0), (4088927, 4299535, 2, 2), (4088927, 4243056, 2, 2),
    (4299535, 4299535, 0, 0), (4243056, 4243056, 0, 0), (4047564, 4047564, 0, 0),
    (317510, 317510, 0, 0), (4022139, 4022139, 0, 0), (4022139, 2788717, 1, 1), (2788717, 2788717, 0, 0),
    (2108119, 2108119, 0, 0), (21601386, 21601386, 0, 0), (21601386, 1305058, 3, 3), (1305058, 1305058, 0, 0),
    (201820, 201820, 0, 0), (201820, 201826, 1, 1), (201820, 201254, 1, 1), (201820, 4024659, 1, 1),
    (201826, 201826, 0, 0), (201254, 201254, 0, 0), (4024659, 4024659, 0, 0),
    (21600712, 21600712, 0, 0), (21600712, 1503297, 3, 3), (1503297, 1503297, 0, 0),
    (21601853, 21601853, 0, 0), (21601853, 21601855, 2, 2), (21601855, 21601855, 0, 0),
    (21601853, 1545958, 3, 3), (21601855, 1545958, 1, 1), (1545958, 1545958, 0, 0),
    (320128, 320128, 0, 0), (316866, 316866, 0, 0), (316866, 320128, 1, 1),
    (21600381, 21600381, 0, 0), (21601664, 21601664, 0, 0), (21601664, 1307046, 2, 2), (1307046, 1307046, 0, 0),
    (4329041, 4329041, 0, 0),
)
# Concepts of the disease panel that the tests below need, under synthetic ids
# (91000001-) that no real OMOP concept uses.
SYNTHETIC_CONCEPTS = (
    (91000001, "Sulfonylureas", "Drug", "ATC", "ATC 4th", "C", "A10BB"),
    (91000002, "glipizide", "Drug", "RxNorm", "Ingredient", "S", "4821"),
    (91000003, "Atrial fibrillation", "Condition", "SNOMED", "Clinical Finding", "S", "49436004"),
    (91000004, "Atrial flutter", "Condition", "SNOMED", "Clinical Finding", "S", "5370000"),
    (91000005, "Cataract", "Condition", "SNOMED", "Clinical Finding", "S", "193570009"),
    (91000006, "Extraction of cataract", "Procedure", "SNOMED", "Procedure", "S", "54885007"),
    (91000007, "Congenital cataract", "Condition", "SNOMED", "Clinical Finding", "S", "79410001"),
    (91000008, "levothyroxine sodium", "Drug", "ATC", "ATC 5th", "C", "H03AA01"),
    (91000009, "levothyroxine", "Drug", "RxNorm", "Ingredient", "S", "10582"),
    (91000010, "Hypothyroidism", "Condition", "SNOMED", "Clinical Finding", "S", "40930008"),
    (91000011, "THYROID PREPARATIONS", "Drug", "ATC", "ATC 3rd", "C", "H03A"),
    (91000012, "Chronic kidney disease stage 3", "Condition", "SNOMED", "Clinical Finding", "S", "433144002"),
    (91000013, "Chronic kidney disease", "Condition", "SNOMED", "Clinical Finding", "S", "709044004"),
    # Hypertension.
    (91000014, "Hypertensive heart disease", "Condition", "SNOMED", "Clinical Finding", "S", "64715009"),
    (91000015, "Maternal hypertension", "Condition", "SNOMED", "Clinical Finding", "S", "288250001"),
    (91000016, "Pre-eclampsia", "Condition", "SNOMED", "Clinical Finding", "S", "398254007"),
    (91000017, "Secondary hypertension", "Condition", "SNOMED", "Clinical Finding", "S", "31992008"),
    (91000018, "Elevated blood-pressure reading without diagnosis of hypertension", "Condition", "SNOMED",
     "Clinical Finding", "S", "371622005"),
    (91000019, "AGENTS ACTING ON THE RENIN-ANGIOTENSIN SYSTEM", "Drug", "ATC", "ATC 2nd", "C", "C09"),
    (91000020, "lisinopril", "Drug", "RxNorm", "Ingredient", "S", "29046"),
    # Coronary artery disease.
    (91000021, "Ischemic heart disease", "Condition", "SNOMED", "Clinical Finding", "S", "414545008"),
    (91000022, "Myocardial infarction", "Condition", "SNOMED", "Clinical Finding", "S", "22298006"),
    (91000023, "Myocardial infarction due to demand ischemia", "Condition", "SNOMED", "Clinical Finding", "S",
     "16837681000119104"),
    (91000024, "Disorder of coronary artery", "Condition", "SNOMED", "Clinical Finding", "S", "414024009"),
    (91000025, "Coronary arteriosclerosis", "Condition", "SNOMED", "Clinical Finding", "S", "53741008"),
    (91000026, "Coronary artery stenosis", "Condition", "SNOMED", "Clinical Finding", "S", "233970002"),
    (91000027, "Percutaneous coronary intervention", "Procedure", "SNOMED", "Procedure", "S", "415070008"),
    (91000028, "Organic nitrates", "Drug", "ATC", "ATC 4th", "C", "C01DA"),
    (91000029, "isosorbide mononitrate", "Drug", "RxNorm", "Ingredient", "S", "6058"),
    # Asthma.
    (91000030, "Asthma", "Condition", "SNOMED", "Clinical Finding", "S", "195967001"),
    (91000031, "Allergic asthma", "Condition", "SNOMED", "Clinical Finding", "S", "389145006"),
    (91000032, "Chronic obstructive pulmonary disease", "Condition", "SNOMED", "Clinical Finding", "S", "13645005"),
    (91000033, "Asthma-chronic obstructive pulmonary disease overlap syndrome", "Condition", "SNOMED",
     "Clinical Finding", "S", "10692761000119107"),
    (91000034, "DRUGS FOR OBSTRUCTIVE AIRWAY DISEASES", "Drug", "ATC", "ATC 2nd", "C", "R03"),
    (91000035, "Glucocorticoids", "Drug", "ATC", "ATC 4th", "C", "R03BA"),
    (91000036, "fluticasone", "Drug", "RxNorm", "Ingredient", "S", "41126"),
    (91000037, "Selective beta-2-adrenoreceptor agonists", "Drug", "ATC", "ATC 4th", "C", "R03AC"),
    (91000038, "albuterol", "Drug", "RxNorm", "Ingredient", "S", "435"),
    # Hyperlipidemia.
    (91000039, "Hyperlipidemia", "Condition", "SNOMED", "Clinical Finding", "S", "55822004"),
    (91000040, "Mixed hyperlipidemia", "Condition", "SNOMED", "Clinical Finding", "S", "267434003"),
    (91000041, "Hypercholesterolemia", "Condition", "SNOMED", "Clinical Finding", "S", "13644009"),
    (91000042, "Hyperalphalipoproteinemia", "Condition", "SNOMED", "Clinical Finding", "S", "238080004"),
    (91000043, "Dyslipidemia", "Condition", "SNOMED", "Clinical Finding", "S", "370992007"),
    (91000044, "Fibrates", "Drug", "ATC", "ATC 4th", "C", "C10AB"),
    (91000045, "fenofibrate", "Drug", "RxNorm", "Ingredient", "S", "8703"),
    # Breast cancer.
    (91000046, "Malignant neoplasm of breast", "Condition", "SNOMED", "Clinical Finding", "S", "254837009"),
    (91000047, "Infiltrating duct carcinoma of breast", "Condition", "SNOMED", "Clinical Finding", "S", "408643008"),
    (91000048, "Malignant lymphoma of breast", "Condition", "SNOMED", "Clinical Finding", "S", "278052009"),
    (91000049, "Carcinoma in situ of breast", "Condition", "SNOMED", "Clinical Finding", "S", "189336000"),
    (91000050, "Ductal carcinoma in situ of breast", "Condition", "SNOMED", "Clinical Finding", "S", "109889007"),
    # CPT-4 procedures, which concept_ancestor does not file under any SNOMED procedure.
    (91000051, "Percutaneous transcatheter placement of intracoronary stent(s), single major coronary artery or branch",
     "Procedure", "CPT4", "CPT4", "S", "92928"),
    (91000052, "Extracapsular cataract removal with insertion of intraocular lens prosthesis", "Procedure", "CPT4", "CPT4", "S",
     "66984"),
    (91000053, "millimole per mole", "Unit", "UCUM", "Unit", "S", "mmol/mol"),
)
SYNTHETIC_CONCEPT_ANCESTORS = (
    *((concept[0], concept[0], 0, 0) for concept in SYNTHETIC_CONCEPTS),
    (21600712, 91000001, 2, 2), (21600712, 91000002, 3, 3), (91000001, 91000002, 1, 1),
    (91000005, 91000007, 1, 1),
    (91000011, 91000008, 1, 1), (91000011, 91000009, 2, 2), (91000008, 91000009, 1, 1),
    (91000013, 91000012, 1, 1),
    # Hypertensive disorder over pre-eclampsia (by maternal hypertension) and secondary hypertension; hypertensive
    # heart disease is filed apart from it.
    (316866, 91000015, 1, 1), (316866, 91000016, 2, 2), (91000015, 91000016, 1, 1), (316866, 91000017, 1, 1),
    (91000019, 91000020, 2, 2),
    # Myocardial infarction (type 2 included) under ischemic heart disease; coronary arteriosclerosis and stenosis
    # under disorder of coronary artery.
    (91000021, 91000022, 1, 1), (91000021, 91000023, 2, 2), (91000022, 91000023, 1, 1),
    (91000024, 91000025, 1, 1), (91000024, 91000026, 1, 1),
    (91000028, 91000029, 1, 1),
    # The overlap syndrome under both asthma and COPD; fluticasone and albuterol under their R03 classes.
    (91000030, 91000031, 1, 1), (91000030, 91000033, 1, 1), (91000032, 91000033, 1, 1),
    (91000034, 91000035, 2, 2), (91000034, 91000036, 3, 3), (91000035, 91000036, 1, 1),
    (91000034, 91000037, 2, 2), (91000034, 91000038, 3, 3), (91000037, 91000038, 1, 1),
    # Mixed hyperlipidemia and hypercholesterolemia under hyperlipidemia, raised HDL under hypercholesterolemia.
    (91000039, 91000040, 1, 1), (91000039, 91000041, 1, 1), (91000039, 91000042, 3, 3), (91000041, 91000042, 2, 2),
    (21601853, 91000044, 2, 2), (21601853, 91000045, 3, 3), (91000044, 91000045, 1, 1),
    (91000046, 91000047, 2, 2), (91000046, 91000048, 1, 1), (91000049, 91000050, 1, 1),
)
FEMALE = 45878463
MALE = 45880669
PAIN = 4329041
LAB_RESULT_TYPE = 32856
SELF_REPORT_TYPE = 32865


def _duckdb_query(sql: str, parameters: dict[str, tuple[str, object]]) -> str:
    def literal(parameter_type: str, value: object) -> exp.Expression:
        if isinstance(value, list):
            return exp.Array(expressions=[literal(parameter_type, element) for element in value])
        if parameter_type == "STRING":
            return exp.Literal.string(str(value))
        # Only the types the queries use: DuckDB would take a value whatever its type is called, BigQuery refuses it.
        duckdb_type, number = {"INT64": ("BIGINT", int), "FLOAT64": ("DOUBLE", float)}[parameter_type]
        return exp.cast(exp.Null() if value is None else exp.Literal.number(repr(number(value))), duckdb_type)

    def substitute(node: exp.Expression) -> exp.Expression:
        if isinstance(node, exp.Parameter):
            parameter_type, value = parameters[node.this.name]
            return literal(parameter_type, value)
        return node

    return sqlglot.parse_one(sql, read="bigquery").transform(substitute).sql(dialect="duckdb")


def _date(text: str) -> datetime.date:
    return datetime.date.fromisoformat(text)


class _Cdr:
    """In-memory OMOP CDR with the shared vocabulary preloaded."""

    def __init__(self) -> None:
        self.connection = duckdb.connect()
        self.connection.execute("ATTACH ':memory:' AS aou_workspace")
        self.connection.execute("CREATE SCHEMA aou_workspace.cdr_dataset")
        for table, columns in OMOP_TABLES.items():
            self.connection.execute(f"CREATE TABLE {DATASET}.{table} ({columns})")
        self.insert("concept", CONCEPTS + SYNTHETIC_CONCEPTS)
        self.insert("concept_ancestor", CONCEPT_ANCESTORS + SYNTHETIC_CONCEPT_ANCESTORS)
        self._next_id = 1

    def insert(self, table: str, rows) -> None:
        rows = list(rows)
        placeholders = ", ".join("?" * len(rows[0]))
        self.connection.executemany(f"INSERT INTO {DATASET}.{table} VALUES ({placeholders})", rows)

    def next_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def person(self, person_id: int, year_of_birth: int, sex_at_birth_concept_id: int | None) -> None:
        self.insert("person", [(person_id, 0, year_of_birth, 8527, 38003564, sex_at_birth_concept_id)])

    def observation_period(self, person_id: int, start: str, end: str) -> None:
        self.insert("observation_period", [(self.next_id(), person_id, _date(start), _date(end))])

    def measurement(
        self,
        person_id: int,
        date: str,
        value: float | None,
        *,
        concept_id: int = 3016723,
        source_concept_id: int | None = None,
        unit_concept_id: int | None = 8840,
        operator_concept_id: int | None = None,
        type_concept_id: int = LAB_RESULT_TYPE,
        value_source_value: str | None = None,
    ) -> None:
        self.insert(
            "measurement",
            [(
                self.next_id(), person_id, concept_id, _date(date), type_concept_id, operator_concept_id, value,
                unit_concept_id, None, source_concept_id, value_source_value,
            )],
        )

    def visit(self, person_id: int, concept_id: int, start: str, end: str) -> None:
        self.insert("visit_occurrence", [(self.next_id(), person_id, concept_id, _date(start), _date(end))])

    def condition(self, person_id: int, concept_id: int, date: str) -> None:
        self.insert("condition_occurrence", [(self.next_id(), person_id, concept_id, _date(date))])

    def procedure(self, person_id: int, concept_id: int, date: str) -> None:
        self.insert("procedure_occurrence", [(self.next_id(), person_id, concept_id, _date(date))])

    def observation(self, person_id: int, concept_id: int, date: str) -> None:
        self.insert("observation", [(self.next_id(), person_id, concept_id, _date(date))])

    def drug(self, person_id: int, concept_id: int, date: str) -> None:
        self.insert("drug_exposure", [(self.next_id(), person_id, concept_id, _date(date))])

    def _run(self, sql: str, parameters: dict[str, tuple[str, object]]) -> dict[str, dict[str, object]]:
        cursor = self.connection.execute(_duckdb_query(sql, parameters))
        columns = [description[0] for description in cursor.description]
        return {row[0]: dict(zip(columns, row, strict=True)) for row in cursor.fetchall()}

    def _all_rows(self, sql: str, parameters: dict[str, tuple[str, object]]) -> list[dict[str, object]]:
        cursor = self.connection.execute(_duckdb_query(sql, parameters))
        columns = [description[0] for description in cursor.description]
        return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]

    def measurement_rows(self, definition: MeasurementDefinition) -> list[dict[str, object]]:
        return self._all_rows(measurement_sql(), measurement_parameters(definition))

    def measurement_people(self, definition: MeasurementDefinition) -> dict[str, PersonOccasions]:
        return {person.person_id: person for person in person_occasions(self.measurement_rows(definition))}

    def lab_evidence(self, criterion: LabCriterion) -> dict[str, dict[str, object]]:
        rows = self._all_rows(measurement_sql(), criterion_parameters(criterion))
        return lab_criterion_evidence(criterion, person_occasions(rows))

    def disease_rows(self, definition: DiseaseDefinition) -> dict[str, dict[str, object]]:
        return self._run(disease_sql(), disease_parameters(definition))


@pytest.fixture
def cdr(monkeypatch: pytest.MonkeyPatch) -> _Cdr:
    monkeypatch.setenv("WORKSPACE_CDR", DATASET)
    return _Cdr()
