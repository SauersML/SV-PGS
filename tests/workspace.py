"""A made-up workspace for the pipeline's tests: a synthetic store and synthetic OMOP.

The inputs mimic the imputation's deliverables:
popped GT:DS:GP batches in two imputation halves, long-read hard calls on the same sites, the
strata sidecar v2 with its chrK.json manifest of md5s and its _done marker, bubble.split path records, a repeat BED, the
CDR crosswalk, ancestry and relatedness tables, and OMOP rows through a fake BigQuery client. The
measurement model, fit, model files and prediction are bound to doubles with the production
signatures.
"""
from __future__ import annotations

import dataclasses
import datetime
import gzip
import hashlib
import json
import pickle
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from all_of_us import measurement_model
from all_of_us.config import WorkspaceBindings, WorkspaceConfig
from all_of_us.trait_definitions import MEASUREMENT_EXCLUSION_REASONS
from all_of_us.trait_queries import diagnosis_codes_sql, measurement_sql
from all_of_us.pipeline import run_pipeline
from all_of_us.run import COMPLETE_FILE, KEY_FILE, STEP_NAMES
from all_of_us.store_converter import refalt_digest
from sv_pgs import artifact, fit_model
from sv_pgs.config import TraitType, VariantClass
from sv_pgs.dosage_store import DosageStore, VARIANT_CLASSES, VariantTable
from sv_pgs.effect_law import SavedLaw
from sv_pgs.fast_scoring import ScoringModel, ScoringPlan, score_genetic, score_linear_predictor
from sv_pgs.fit_model import FitRequest
from sv_pgs.model_acceptance import ENDING_TERMS, FINITE_TERMS
from tests.budgets import cpu_budget
from tests.oracles import fit_at_exponent, normal_law


CHROMOSOMES = ("chr21", "chr22")

# (POS, REF, ALT, n_paths, n_paths_total, SVLEN) per popped record, the same layout on each chromosome.
RECORDS = (
    (1000, "A", "G", 1, 1, None),
    (2000, "ACGT", "A", 2, 3, None),
    (2000, "A", "AT", 2, 3, None),
    (3000, "GA", "G", 3, 12, None),
    (3000, "G", "GTT", 2, 12, None),
    (3000, "GAA", "G", 8, 12, None),
    (4000, "CA", "C", 1, 1, None),
    (5000, "C", "T", 1, 1, None),
    (6000, "T", "T" + "ACGT" * 13, 1, 1, 52),
)

# bubble.split: each bubble's paths as the records (indices into RECORDS) they carry; one path is
# written with ',' and one with ':' between its IDs.
BUBBLES = ((2000, ((1,), (1, 2), (2,))), (3000, ((3,), (4,)) + ((5,),) * 8 + ((3, 4), (3,))))

REPEATS = ((3995, 4010),)

# One GENCODE gene (1-based closed) over the 2000 and 3000 sites, with one exon over the 2000 site.
GENE = (1500, 3500)

EXON = (1990, 2010)

HALVES = (("A", (("001", 20), ("002", 20))), ("B", (("001", 24),)))

TRUTH = ("7001", "7002", "7003", "7004", "7005", "7006", "7099")

# Imputed samples the crosswalk maps to truth persons (three per ancestry group, by parity); everyone
# else is research ID 5000 + index. 7099 has only a truth row.
TRUTH_OF_SEQUENCING = {"SA001": "7001", "SA002": "7003", "SA003": "7005", "SB001": "7002", "SB002": "7004", "SB003": "7006"}

KINSHIP = (("7003", "5010", 0.45), ("5020", "5021", 0.25), ("5030", "5031", 0.05))

FEMALE, MALE = 45878463, 45880669

# The GATK-SV call set per chromosome: (POS, ID, ALT, FILTER, INFO, kind). A deletion at an imputed record's POS, an
# insertion that is imputed record 8's own event (it pairs with it), a breakend and a HIGH_NCR deletion (both dropped), a
# multi-allelic copy number, and a duplication shorter than 50 bp (a direct row, so structural whatever its length).
GATKSV_RECORDS = (
    (1000, "gsv_del_1000", "<DEL>", "PASS", "SVTYPE=DEL;SVLEN=300;END=1300", "deletion"),
    (6000, "gsv_ins_6000", "<INS>", "PASS", "SVTYPE=INS;SVLEN=52;END=6001", "paired"),
    (6500, "gsv_bnd_6500", "N[chr21:90000[", "UNRESOLVED", "SVTYPE=BND", "deletion"),
    (7000, "gsv_cnv_7000", "<CN=0>,<CN=2>,<CN=3>,<CN=4>", "MULTIALLELIC", "SVTYPE=CNV;SVLEN=5000;END=12000", "copy_number"),
    (8000, "gsv_del_8000", "<DEL>", "HIGH_NCR", "SVTYPE=DEL;SVLEN=700;END=8700", "deletion"),
    (9000, "gsv_dup_9000", "<DUP>", "PASS", "SVTYPE=DUP;SVLEN=40;END=9040", "deletion"),
)

# People the call set does not carry: their store columns are no-calls, filled like any other.
GATKSV_ABSENT = ("5001", "5045")

GATKSV_QUALITY = 30

BUDGET = cpu_budget(1 << 32, 1)


def _identifier(chromosome: str, record: int) -> str:
    position, _ref, alt, *_rest = RECORDS[record]
    return f"{chromosome}-{position}-allele{record}-{len(alt)}"


def _sequencing_names() -> list[list[list[str]]]:
    return [
        [[f"S{label}{start + column + 1:03d}" for column in range(width)] for start, (_batch, width) in zip(np.cumsum([0] + [w for _b, w in batches]), batches)]
        for label, batches in HALVES
    ]


def _research_of(name: str) -> str:
    """Imputed samples of half A are 5000..5039 and of half B 5040..5063, except the truth persons'."""
    if name in TRUTH_OF_SEQUENCING:
        return TRUTH_OF_SEQUENCING[name]
    offset = 0 if name[1] == "A" else sum(width for _batch, width in HALVES[0][1])
    return str(5000 + offset + int(name[2:]) - 1)


def _vcf_header(samples: list[str], formats: tuple[str, ...]) -> list[str]:
    lines = [
        "##fileformat=VCFv4.2",
        '##INFO=<ID=ID,Number=A,Type=String,Description="atomic ids">',
        '##INFO=<ID=CM,Number=1,Type=Float,Description="genetic position">',
        '##INFO=<ID=INFO,Number=1,Type=Float,Description="imputation r2">',
        '##INFO=<ID=SVLEN,Number=A,Type=Integer,Description="SV length">',
        *(f'##FORMAT=<ID={name},Number={"G" if name == "GP" else 1},Type={"String" if name == "GT" else "Float"},Description="{name}">' for name in formats),
        *(f"##contig=<ID={chromosome},length=50000000>" for chromosome in CHROMOSOMES),
    ]
    return lines + ["\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", *(["FORMAT"] if formats else []), *samples])]


def _reported_info(record: int) -> float:
    """The synthetic INFO/INFO of a record, the same in every batch."""
    return 0.5 + 0.05 * record


def _info(chromosome: str, record: int) -> str:
    fields = [f"ID={_identifier(chromosome, record)}", f"CM={0.001 * RECORDS[record][0]:.4f}", f"INFO={_reported_info(record):.3f}"]
    if RECORDS[record][5] is not None:
        fields.append(f"SVLEN={RECORDS[record][5]}")
    return ";".join(fields)


def _persons() -> list[str]:
    return sorted({_research_of(name) for half in _sequencing_names() for batch in half for name in batch} | set(TRUTH))


@dataclasses.dataclass
class _Synthetic:
    root: Path
    raw: dict
    genotypes: dict[tuple[str, str], np.ndarray]
    dosages: dict[tuple[str, str], np.ndarray]
    gatksv_calls: dict[tuple[str, str], tuple[int | None, ...]]
    gatksv_pattern: str


def _write_gatksv(root: Path, persons: list[str], genotypes: dict[tuple[str, str], np.ndarray], rng: np.random.Generator) -> dict:
    """The synthetic GATK-SV VCFs (GATKSV_RECORDS), samples named by research ID, and each (chromosome, person)'s calls
    per record: an ALT count or copy number, None at a no-call. FORMAT is AoU's GT:CN:CNQ, GT '.' on a copy number."""
    (root / "gatksv").mkdir()
    called = [person for person in persons if person not in GATKSV_ABSENT]
    calls: dict[tuple[str, str], tuple[int | None, ...]] = {}
    for chromosome in CHROMOSOMES:
        per_record = []
        for _position, _identifier, _alt, _filter, _info, kind in GATKSV_RECORDS:
            if kind == "paired":
                values = [int(genotypes[(chromosome, person)][8]) for person in called]
            elif kind == "copy_number":
                values = rng.choice([1, 2, 3, 4], size=len(called), p=[0.1, 0.6, 0.2, 0.1]).tolist()
            else:
                values = rng.binomial(2, 0.25, len(called)).tolist()
            missing = rng.random(len(called)) < 0.1
            per_record.append([None if gap else int(value) for value, gap in zip(values, missing)])
        for column, person in enumerate(called):
            calls[(chromosome, person)] = tuple(record[column] for record in per_record)
        lines = [
            "##fileformat=VCFv4.2",
            *(f"##contig=<ID={name},length=50000000>" for name in CHROMOSOMES),
            '##FILTER=<ID=UNRESOLVED,Description="unresolved">',
            '##FILTER=<ID=HIGH_NCR,Description="high no-call rate">',
            '##FILTER=<ID=MULTIALLELIC,Description="multi-allelic CNV">',
            '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="type">',
            '##INFO=<ID=SVLEN,Number=1,Type=Integer,Description="length">',
            '##INFO=<ID=END,Number=1,Type=Integer,Description="end">',
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="genotype">',
            '##FORMAT=<ID=CN,Number=1,Type=Integer,Description="copy number">',
            '##FORMAT=<ID=CNQ,Number=1,Type=Integer,Description="copy number quality">',
            "\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", *called]),
        ]
        for record, (position, identifier, alt, filter_value, info, kind) in enumerate(GATKSV_RECORDS):
            fields = []
            for person in called:
                value = calls[(chromosome, person)][record]
                if kind == "copy_number":
                    fields.append(".:.:." if value is None else f".:{value}:{GATKSV_QUALITY}")
                else:
                    fields.append("./.:.:." if value is None else f"{('0/0', '0/1', '1/1')[value]}:.:.")
            row_alt = alt.replace("chr21", chromosome)
            lines.append("\t".join([chromosome, str(position), f"{identifier}_{chromosome}", "N", row_alt, ".", filter_value, info, "GT:CN:CNQ", *fields]))
        (root / "gatksv" / f"{chromosome}.vcf").write_text("\n".join(lines) + "\n")
    return calls


def _write_inputs(root: Path) -> _Synthetic:
    """Every input file, and the genotypes and imputed dosages [records] per (chromosome, person) they were written from."""
    rng = np.random.default_rng(20260919)
    root.mkdir(parents=True)
    names = _sequencing_names()
    persons = _persons()
    frequencies = rng.uniform(0.15, 0.5, len(RECORDS))
    genotypes, dosages = {}, {}
    for chromosome in CHROMOSOMES:
        called = rng.binomial(2, frequencies[:, None], (len(RECORDS), len(persons)))
        called[:, persons.index("5010")] = called[:, persons.index("7003")]  # one genome under two research IDs
        noisy = np.round(np.clip(called + rng.normal(0.0, 0.2, called.shape), 0.0, 2.0), 3)
        single_path = np.array([record[4] == 1 for record in RECORDS])[:, None]
        # The single-path background q = w / (1 + w) rounds to 0.001: half of the zero dosages carry it.
        noisy[(noisy == 0.0) & single_path & (rng.random(noisy.shape) < 0.5)] = 0.001
        for column, person in enumerate(persons):
            genotypes[(chromosome, person)] = called[:, column]
            dosages[(chromosome, person)] = noisy[:, column]

    for half_index, (label, batches) in enumerate(HALVES):
        (root / label).mkdir()
        for (batch, _width), samples in zip(batches, names[half_index]):
            for chromosome in CHROMOSOMES:
                lines = _vcf_header(samples, ("GT", "DS", "GP"))
                for record, (position, ref, alt, *_rest) in enumerate(RECORDS):
                    fields = []
                    for sample in samples:
                        dosage = float(dosages[(chromosome, _research_of(sample))][record])
                        second = max(dosage - 1.0, 0.0)
                        first = dosage - 2.0 * second
                        fields.append(f"0|0:{dosage:.3f}:{1.0 - first - second:.3f},{first:.3f},{second:.3f}")
                    lines.append("\t".join([chromosome, str(position), ".", ref, alt, ".", "PASS", _info(chromosome, record), "GT:DS:GP", *fields]))
                (root / label / f"{chromosome}.{batch}.vcf").write_text("\n".join(lines) + "\n")
    (root / "truth").mkdir()
    for chromosome in CHROMOSOMES:
        lines = _vcf_header(list(TRUTH), ("GT",))
        for record, (position, ref, alt, *_rest) in enumerate(RECORDS):
            calls = [("0/0", "0/1", "1/1")[int(genotypes[(chromosome, person)][record])] for person in TRUTH]
            if chromosome == "chr21" and record == 0:
                calls[1] = "./."
            lines.append("\t".join([chromosome, str(position), ".", ref, alt, ".", "PASS", _info(chromosome, record), "GT", *calls]))
        (root / "truth" / f"{chromosome}.vcf").write_text("\n".join(lines) + "\n")

    strata = root / "strata"
    (strata / "_done").mkdir(parents=True)
    (root / "bubbles").mkdir()
    for chromosome in CHROMOSOMES:
        rows = ["#idx\tpos\tid\trefalt_md5\tref_len\talt_len\tclass\tn_paths\tn_paths_total\tcx"]
        sites, ids = hashlib.md5(), hashlib.md5()
        for record, (position, ref, alt, carried, total, _length) in enumerate(RECORDS):
            identifier = _identifier(chromosome, record)
            rows.append(f"{record}\t{position}\t{identifier}\t{refalt_digest(ref, alt):016x}\t{len(ref)}\t{len(alt)}\tsnv\t{carried}\t{total}\t{int(total > 1)}")
            sites.update(f"{chromosome}\t{position}\t{ref}\t{alt}\n".encode())
            ids.update(f"{identifier}\n".encode())
        with gzip.open(strata / f"{chromosome}.strata.tsv.gz", "wt") as handle:
            handle.write("\n".join(rows) + "\n")
        (strata / f"{chromosome}.json").write_text(json.dumps({"sites_md5": sites.hexdigest(), "ids_md5": ids.hexdigest()}))
        (strata / "_done" / f"{chromosome}.json").write_text(json.dumps({"chrom": chromosome}))
        lines = _vcf_header([], ())
        for bubble, (position, paths) in enumerate(BUBBLES):
            for path, carried in enumerate(paths):
                separator = "," if (bubble, path) == (1, 10) else ":"
                listed = separator.join(_identifier(chromosome, record) for record in carried)
                lines.append("\t".join([chromosome, str(position), ".", "A", "C", ".", "PASS", f"ID={listed}"]))
        (root / "bubbles" / f"{chromosome}.bubble.split.vcf").write_text("\n".join(lines) + "\n")
    with gzip.open(root / "repeats.bed.gz", "wt") as handle:
        handle.write("".join(f"{chromosome}\t{start}\t{end}\tTR\n" for chromosome in CHROMOSOMES for start, end in REPEATS))
    with gzip.open(root / "genes.gtf.gz", "wt") as handle:
        handle.write("##description: synthetic\n" + "".join(
            f"{chromosome}\tSYN\t{feature}\t{start}\t{end}\t.\t+\t.\tgene_id \"G1\";\n"
            for chromosome in CHROMOSOMES for feature, (start, end) in (("gene", GENE), ("transcript", GENE), ("exon", EXON))
        ))

    all_names = [name for half in names for batch in half for name in batch]
    (root / "crosswalk.tsv").write_text("research_id\tsequencing_id\n" + "".join(f"{_research_of(name)}\t{name}\n" for name in all_names))
    (root / "ancestry.tsv").write_text(
        "research_id\tancestry_pred\tpca_features\n"
        + "".join(f"{person}\t{('afr', 'eur')[int(person) % 2]}\t{json.dumps(rng.normal(size=3).round(4).tolist())}\n" for person in persons)
    )
    (root / "relatedness.tsv").write_text("i.s\tj.s\tkin\n" + "".join(f"{first}\t{second}\t{kinship}\n" for first, second, kinship in KINSHIP))
    raw = {
        "run_directory": str(root.parent / "run"),
        "marker_directory": str(root.parent / "markers"),
        "chromosomes": list(CHROMOSOMES),
        "imputed_halves": [
            {"label": label, "batches": [batch for batch, _width in batches], "batch_path": str(root / label / "{chromosome}.{batch}.vcf")}
            for label, batches in HALVES
        ],
        "truth_calls": str(root / "truth" / "{chromosome}.vcf"),
        "strata_directory": str(strata),
        "bubble_split": str(root / "bubbles" / "{chromosome}.bubble.split.vcf"),
        "genetic_map": None,
        "tandem_repeats": str(root / "repeats.bed.gz"),
        "gene_annotation": str(root / "genes.gtf.gz"),
        "crosswalk": str(root / "crosswalk.tsv"),
        "crosswalk_columns": ["research_id", "sequencing_id"],
        "ancestry": str(root / "ancestry.tsv"),
        "relatedness": str(root / "relatedness.tsv"),
        "relatedness_columns": ["i.s", "j.s", "kin"],
        "diseases": ["atrial_fibrillation"],
        "traits": ["total_bilirubin"],
        "fold_count": 2,
        "seed": 7,
        "codec": "zstd",
        "export": ["accuracy.tsv", "comparison.tsv", "effects_by_class.tsv", "genetic_variance.tsv"],
        "direct_sv": None,
        "disease_likelihood": "bernoulli",
        "fit_memory_gb": {"host": 3.0, "card": 0.5},
    }
    gatksv_calls = _write_gatksv(root, persons, genotypes, rng)
    return _Synthetic(
        root=root, raw=raw, genotypes=genotypes, dosages=dosages, gatksv_calls=gatksv_calls, gatksv_pattern=str(root / "gatksv" / "{chromosome}.vcf"),
    )


UNKNOWN_CODE = "999999999"


def _omop_rows(persons: list[str]) -> tuple[list[dict], list[dict]]:
    """Disease-query and measurement-query rows: every person has EHR and 9001 has no genotypes. 5049 has one
    afib date (neither case nor control, so no disease row) and, like every person numbered 1 mod 8, no
    bilirubin occasion, so no table lists it."""
    rng = np.random.default_rng(3)
    disease, measurement = [], []
    for person in persons + ["9001"]:
        number = int(person)
        sex = FEMALE if number % 2 == 0 else MALE
        occurrences = 1 if person == "5049" else (3 if number % 3 == 0 else 0)
        disease.append({
            "sample_id": person, "person_id": person, "phenotype_occurrence_count": occurrences,
            "first_condition_date": "2020-01-01" if occurrences else None, "observation_start_date": "2015-01-01",
            "observation_end_date": "2024-01-01", "year_of_birth": 1975,
            "age_at_first_condition": 40.0 + number % 30 if occurrences else None, "age_at_first_case_procedure": None,
            "age_at_observation_end": 45.0 + number % 30, "pre_landmark_condition_dates": 6 + number % 7, "condition_dates": 9 + number % 7,
            "has_control_exclusion_code": False, "has_ambiguous_code": False, "case_medication_dates": 0,
            "has_control_exclusion_medication": False, "case_procedure_dates": 0, "sex_at_birth_concept_id": sex,
            "sex_at_birth_name": "female" if sex == FEMALE else "male",
        })
        if number % 8 == 1:
            continue
        birthday = (datetime.date(1975, 7, 1) - datetime.date(1970, 1, 1)).days
        occasions = sorted(
            (birthday + round(float(rng.uniform(30.0, 70.0)) * 365.25), round(float(1.0 + 0.2 * rng.normal()), 1))
            for _occasion in range(int(rng.integers(2, 5)))
        )
        measurement.append({
            "person_id": int(person), "row_count": len(occasions), **{f"{reason}_row_count": 0 for reason in MEASUREMENT_EXCLUSION_REASONS},
            "occasion_days": [day for day, _value in occasions], "occasion_values": [value for _day, value in occasions],
            "unrecognized_unit_labels": None, "first_treatment_date": None, "year_of_birth": 1975,
            "sex_at_birth_concept_id": sex, "sex_at_birth_name": "female" if sex == FEMALE else "male",
        })
    return disease, measurement


class _FakeBigQuery:
    """Every disease's rows are the same, and the CDR has a concept of every code but UNKNOWN_CODE."""

    project = "billing-project"

    def __init__(self, disease: list[dict], measurement: list[dict]) -> None:
        self.disease, self.measurement = disease, measurement
        self.asked: list = []
        self.bytes_read = 1 << 30

    def query(self, sql: str, job_config):
        rows = self.measurement if sql == measurement_sql() else self.disease
        if sql == diagnosis_codes_sql():
            (codes,) = job_config.query_parameters
            rows = [{"concept_code": code} for code in codes.values if code != UNKNOWN_CODE]
        self.asked.append((sql, job_config))
        return SimpleNamespace(result=lambda: [SimpleNamespace(items=row.items) for row in rows], total_bytes_processed=self.bytes_read, total_bytes_billed=self.bytes_read, cache_hit=False)


@dataclasses.dataclass
class _Fitted:
    model_names: tuple[str, ...]
    covariate_names: tuple[str, ...]
    scoring: tuple[ScoringModel, ...]
    noise_variance: np.ndarray
    certificate: dict[str, np.ndarray]
    refusals: tuple[str, ...] = ()
    covariate_columns: np.ndarray | None = None
    hyperparameters: tuple = ()
    provenance: artifact.Provenance | None = None

    def __post_init__(self):
        if self.covariate_columns is None:
            self.covariate_columns = np.ones((len(self.model_names), len(self.covariate_names)), dtype=bool)
        if not self.hyperparameters:
            self.hyperparameters = (None,) * len(self.model_names)


class _Recorder:
    def __init__(self, fits_before_failing: int | None = None) -> None:
        self.fit_calls: list[FitRequest] = []
        self.fits_before_failing = fits_before_failing

    def fit(self, request: FitRequest) -> _Fitted:
        """A stand-in for the engine behind the real ``fit_model.FitRequest``: each model's own covariates by least
        squares, then marginal effects of the standardized codes on the training rows, over the records the request's
        offsets give any signal (a -inf offset leaves a record out, as the real fit does)."""
        if self.fits_before_failing is not None and len(self.fit_calls) >= self.fits_before_failing:
            raise RuntimeError("preempted")
        assert isinstance(request, FitRequest)
        self.fit_calls.append(request)
        store, store_columns, covariates = request.store, request.store_columns, request.covariates
        covariate_columns, targets, training = request.covariate_columns, request.targets, request.training
        model_names, trait_types, work_dir = request.model_names, request.trait_types, request.work_dir
        offset = request.log_variance_offset
        assert offset.shape == (store.n_variants,) and np.all(offset <= 0.0) and work_dir.is_dir()
        codes = store.read_codes(0, store.n_variants, np.asarray(store_columns)).astype(np.float64) - 127.0
        models = []
        for model, trait_type in enumerate(trait_types):
            rows, own = training[:, model], covariate_columns[model]
            signed = codes[:, rows]
            means, scales = signed.mean(axis=1), signed.std(axis=1)
            active = np.flatnonzero((scales > 0.0) & np.isfinite(offset))
            target = targets[rows, model]
            design = np.column_stack([np.ones(rows.sum()), covariates[rows][:, own]])
            coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
            standardized = (signed[active] - means[active, None]) / scales[active, None]
            effects = standardized @ (target - design @ coefficients) / rows.sum() / len(active)
            draws = normal_law(effects, np.full(len(active), 1e-3), 4)
            alpha = np.zeros(1 + covariates.shape[1])
            # A disease that is fitted as a yes/no trait has no covariates' part here: its linear predictor is the genetic score alone, and the sums over it that
            # ``data/step_outputs.json`` holds are about a twentieth of those with "gaussian_working".
            if trait_type != TraitType.BINARY:
                alpha[0], alpha[1:][own] = coefficients[0], coefficients[1:]
            models.append(ScoringModel(active.astype(np.int64), means[active], scales[active], effects, draws, alpha, trait_type, 0.0, 0.0,
                                      np.repeat(alpha[:, None], draws.shape[1], axis=1), np.zeros((alpha.size, alpha.size))))
        certificate = {name: np.zeros(len(models)) for name in ("unresolved", "budget_unresolved", "restored_best", *FINITE_TERMS)}
        certificate |= {name: np.zeros(len(models), dtype=np.int64) for name in ENDING_TERMS} | {"outer_criterion_met": np.ones(len(models), dtype=bool), "untried_weights": np.full(len(models), "")}
        return _Fitted(tuple(model_names), tuple(request.covariate_names), tuple(models), np.ones(len(models)), certificate, covariate_columns=np.asarray(request.covariate_columns), provenance=artifact.Provenance(
            code_digest="synthetic fitter", store_digest=store.digest, sites_digest=artifact.sites_digest(store.root),
            cohort_digest=artifact.cohort_digest(request.research_ids), offset_digest=artifact.offset_digest(offset),
            problem_digest=fit_model.request_problem(request), prior_digest="synthetic prior",
        ))


def _save_model(path: Path, model: _Fitted) -> None:
    (path / "model.pickle").write_bytes(pickle.dumps(model))


def _load_model(path: Path) -> _Fitted:
    return pickle.loads((path / "model.pickle").read_bytes())


def _predict(models: list[_Fitted], store: DosageStore, sample_indices, covariates, budget):
    scorings = tuple(scoring for model in models for scoring in model.scoring)
    genetic = score_genetic(store, ScoringPlan.from_models(scorings), budget, np.asarray(sample_indices), variances=False).means
    return SimpleNamespace(genetic=genetic, linear_predictor=score_linear_predictor(genetic, covariates, scorings))


def _bindings(recorder: _Recorder, client: _FakeBigQuery) -> WorkspaceBindings:
    return WorkspaceBindings(
        bigquery_client=lambda: client,
        group_measurement_model=measurement_model.group_measurement_model,
        pooled_measurement_model=measurement_model.pooled_measurement_model,
        load_measurement_model=measurement_model.MeasurementModel.load,
        fit=recorder.fit,
        save_model=_save_model,
        load_model=_load_model,
        predict=_predict,
    )


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    return make_workspace(tmp_path, monkeypatch)


def make_workspace(directory: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[_Synthetic, _FakeBigQuery]:
    _in_the_workspace(monkeypatch)
    return _write_inputs(directory / "inputs"), _FakeBigQuery(*_omop_rows(_persons()))


def _in_the_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_PROJECT", "billing-project")
    monkeypatch.setenv("WORKSPACE_CDR", "aou_workspace.cdr_dataset")
    # The occasion model at the identity transform in a small budget; its exponent search is tested in test_all_of_us_phenotypes.
    monkeypatch.setattr("all_of_us.phenotypes.fit_occasion_model", lambda occasions: fit_at_exponent(occasions, 1.0))


@pytest.fixture(scope="module")
def before_the_fit(tmp_path_factory: pytest.TempPathFactory) -> tuple[_Synthetic, _FakeBigQuery]:
    """The synthetic workspace with its run's steps before the fit made."""
    with pytest.MonkeyPatch.context() as patch:
        synthetic, client = make_workspace(tmp_path_factory.mktemp("before_the_fit"), patch)
        run_pipeline(WorkspaceConfig.from_mapping(synthetic.raw), _bindings(_Recorder(), client), BUDGET, through=STEP_NAMES[STEP_NAMES.index("fit") - 1])
    return synthetic, client


@pytest.fixture
def fitting(before_the_fit, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[_Synthetic, _FakeBigQuery]:
    """``workspace``, its run a copy with the steps before the fit made: a test of what follows them makes again only the
    steps whose keys its own config changes. The input files are shared, so such a test never writes them."""
    synthetic, client = before_the_fit
    _in_the_workspace(monkeypatch)
    run = tmp_path / "run"
    shutil.copytree(synthetic.raw["run_directory"], run, symlinks=True)
    return dataclasses.replace(synthetic, raw={**synthetic.raw, "run_directory": str(run), "marker_directory": str(tmp_path / "markers")}), client


def _completed_at(run: Path, step: str) -> float:
    return (run / step / "_COMPLETE.json").stat().st_mtime_ns


def _two_counts_and_three_copy_numbers(values: list[np.ndarray], units: np.ndarray) -> tuple[np.ndarray, VariantTable]:
    """The codes of five records, their people's ``values`` at ``units`` codes each, and the table a store would hold of
    them: two ALT counts, then three copy numbers stored as copies less their mode, 2."""
    codes = np.stack(values) * units[:, None]
    classes = [VariantClass.SNV, VariantClass.SNV, *[VariantClass.COPY_NUMBER] * 3]
    count = len(classes)
    table = VariantTable(
        chromosome=np.ones(count, dtype=np.int8), position=np.arange(1, count + 1), genetic_position_cm=np.zeros(count),
        ref_length=np.ones(count, dtype=np.int32), alt_length=np.ones(count, dtype=np.int32),
        variant_class=np.array([VARIANT_CLASSES.index(name) for name in classes], dtype=np.uint8), codes_per_unit=units.astype(np.uint8),
        value_origin=np.array([0, 0, -2, -2, -2]), group_first=np.arange(count, dtype=np.int64), sum_code=codes.sum(axis=1).astype(np.uint64),
        sum_code2=(codes * codes).sum(axis=1).astype(np.uint64), annotations={"sv_length": np.zeros(count), "gene_change": np.zeros(count, dtype=np.uint8)}, annotation_legends={},
        id_bytes=np.frombuffer(b"abcde", dtype=np.uint8), id_offsets=np.arange(count + 1, dtype=np.int64),
    )
    return codes, table


def _postfit_outputs(directory: Path) -> dict[str, bytes | dict[str, np.ndarray]]:
    """The step's public outputs, comparing gzip's table bytes, not its wall-clock header, and NPZ's arrays."""
    outputs = {}
    for path in directory.iterdir():
        if not path.is_file() or path.name in (COMPLETE_FILE, KEY_FILE):
            continue
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as arrays:
                outputs[path.name] = {name: arrays[name] for name in arrays.files}
        else:
            outputs[path.name] = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    return outputs


def _assert_postfit_outputs(directory: Path, expected) -> None:
    actual = _postfit_outputs(directory)
    assert actual.keys() == expected.keys()
    for name, values in expected.items():
        if isinstance(values, dict):
            assert actual[name].keys() == values.keys()
            for column, array in values.items():
                np.testing.assert_array_equal(actual[name][column], array)
        else:
            assert actual[name] == values


def _artifact_bindings(recorder: _Recorder, client: _FakeBigQuery, *, flagged: str | None = None) -> WorkspaceBindings:
    """The synthetic fitter with production artifacts and prediction, so a dry run crosses the actual saved-model
    boundary. The certificate can miss convergence or refuse a model; the scorer's numerical parameters stay finite.
    Neither a failed nor an uncertified fit is simulated by corrupting an array that the artifact cannot load."""
    def fit(request: FitRequest):
        fitted = recorder.fit(request)
        if flagged == "uncertified":
            fitted.certificate["outer_criterion_met"][0] = False
        elif flagged == "quarantined":
            fitted.refusals = ("model 0: the fit failed: synthetic refusal",)
        return artifact.FittedModel(
            model_names=fitted.model_names, covariate_names=fitted.covariate_names, covariate_columns=request.covariate_columns,
            scoring=fitted.scoring, noise_variance=fitted.noise_variance, certificate=fitted.certificate, refusals=fitted.refusals,
            hyperparameters=tuple(SavedLaw.none() for _ in fitted.scoring), fit_counts={},
            provenance=fitted.provenance,
        )

    return dataclasses.replace(_bindings(recorder, client), fit=fit, save_model=artifact.save_model, load_model=artifact.load_model, predict=artifact.predict_models)


def _finished_outputs(run: Path) -> dict[str, dict[str, bytes | dict[str, np.ndarray]]]:
    """Every output of the steps from the fit on that a reader sees: each step's files (``_postfit_outputs``) and the fit's
    summary."""
    outputs: dict[str, dict] = {step: _postfit_outputs(run / step) for step in ("score", "effects", "report", "export")}
    outputs["fit"] = {"summary": json.dumps(json.loads((run / "fit" / COMPLETE_FILE).read_text())["summary"], sort_keys=True).encode()}
    return outputs


def _assert_finished_outputs(run: Path, expected) -> None:
    for step, outputs in expected.items():
        if step == "fit":
            assert _finished_outputs(run)["fit"] == outputs
        else:
            _assert_postfit_outputs(run / step, outputs)


def _fail(*args, **kwargs):
    pytest.fail("a run that has every arm's parts fits, predicts or reads the store or the measurement model")
