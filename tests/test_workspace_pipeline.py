"""The in-workspace pipeline's synthetic dry run: every step on a synthetic store and synthetic OMOP.

The inputs mimic the imputation's deliverables:
popped GT:DS:GP batches in two imputation halves, long-read hard calls on the same sites, the
strata sidecar v2 with its chrK.json manifest of md5s and its _done marker, bubble.split path records, a repeat BED, the
CDR crosswalk, ancestry and relatedness tables, and OMOP rows through a fake BigQuery client. The
measurement model, fit, model files and prediction are bound to doubles with the production
signatures.
"""
from __future__ import annotations

import csv
import dataclasses
import datetime
import gzip
import hashlib
import inspect
import json
import pickle
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sv_pgs import all_of_us, artifact, content_identity, fit_model, held_out_comparison, output_tables
from sv_pgs.all_of_us import DISEASE_DEFINITIONS, MEASUREMENT_EXCLUSION_REASONS, build_all_of_us_measurement_sql
from sv_pgs.cohort import pipeline_half_levels
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.config import TraitType, VariantClass
from sv_pgs.dosage_store import VARIANT_CLASS_LEGEND, VARIANT_CLASSES, DosageStore, HalfSamples, VariantTable, encode_dosage_milli
from sv_pgs.draw_laws import ProductMixtureDraws
from sv_pgs.fast_scoring import (
    ScoringModel,
    ScoringPlan,
    score_genetic,
    score_linear_predictor,
)
from sv_pgs.fit_model import FitRequest
from tests.oracles import fit_at_exponent
from tests.test_store_converter import recalibrated_codes
from sv_pgs.ld_partition import cut_allowed_from_groups, validate_cut_allowed
from sv_pgs.output_tables import check_exportable
from sv_pgs.store_converter import refalt_digest, tr_loci, value_matched_background
from sv_pgs import workspace_pipeline
from sv_pgs.workspace_pipeline import (
    ARMS,
    COMPLETE_FILE,
    STEP_NAMES,
    StrataSites,
    WorkspaceBindings,
    WorkspaceConfig,
    fit_filtered,
    path_counts,
    run_pipeline,
    store_group_first,
)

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
# The imputation reference panel: 7099 has no imputed row and 5030 is no truth person's relative, so every pair calibrates.
IMPUTATION_REFERENCE = ("7099", "5030")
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
BUDGET = ComputeBudget(
    device_kind="cpu", device_ids=(), device_names=(), device_bytes=(), device_compute_capabilities=(), host_bytes=1 << 29, cpu_threads=1
)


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
    (root / "reference_ids.tsv").write_text("research_id\n" + "".join(f"{person}\n" for person in IMPUTATION_REFERENCE))
    raw = {
        "run_directory": str(root.parent / "run"),
        "marker_directory": str(root.parent / "markers"),
        "chromosomes": list(CHROMOSOMES),
        "imputed_halves": [
            {"label": label, "batches": [batch for batch, _width in batches], "batch_path": str(root / label / "{chromosome}.{batch}.vcf")}
            for label, batches in HALVES
        ],
        "truth_calls": str(root / "truth" / "{chromosome}.vcf"),
        "imputation_reference_ids": str(root / "reference_ids.tsv"),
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
        "fit_memory_gb": {"host": 0.5, "card": 0.5},
    }
    gatksv_calls = _write_gatksv(root, persons, genotypes, rng)
    return _Synthetic(
        root=root, raw=raw, genotypes=genotypes, dosages=dosages, gatksv_calls=gatksv_calls, gatksv_pattern=str(root / "gatksv" / "{chromosome}.vcf"),
    )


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
            "observation_end_date": "2024-01-01", "primary_consent_date": "2018-06-01", "year_of_birth": 1975,
            "age_at_first_condition": 40.0 + number % 30 if occurrences else None, "age_at_first_case_procedure": None,
            "age_at_observation_end": 45.0 + number % 30, "pre_landmark_condition_dates": 6 + number % 7, "condition_dates": 9 + number % 7,
            "has_control_exclusion_code": False, "has_ambiguous_code": False, "case_medication_dates": 0,
            "has_control_exclusion_medication": False, "case_procedure_dates": 0, "sex_at_birth_concept_id": sex,
            "sex_at_birth_name": "female" if sex == FEMALE else "male",
        })
        if number % 8 == 1:
            continue
        for day in range(int(rng.integers(2, 5))):
            measurement.append({
                "sample_id": person, "person_id": person, "measurement_date": datetime.date(2016, 1, 1) + datetime.timedelta(days=day),
                "age_at_occasion": float(rng.uniform(30.0, 70.0)), "treated": False, "row_count": 1,
                **{f"{reason}_row_count": 0 for reason in MEASUREMENT_EXCLUSION_REASONS}, "retained_row_count": 1,
                "occasion_value": round(float(1.0 + 0.2 * rng.normal()), 1), "unrecognized_unit_labels": [],
                "sex_at_birth_concept_id": sex, "sex_at_birth_name": "female" if sex == FEMALE else "male",
            })
    return disease, measurement


class _FakeBigQuery:
    project = "billing-project"

    def __init__(self, disease: list[dict], measurement: list[dict]) -> None:
        self.disease, self.measurement = disease, measurement

    def query(self, sql: str, job_config):
        rows = self.measurement if sql == build_all_of_us_measurement_sql() else self.disease
        return SimpleNamespace(result=lambda: [SimpleNamespace(items=row.items) for row in rows])


@dataclasses.dataclass(frozen=True)
class _Moments:
    pair_counts: np.ndarray
    dosage_mean: np.ndarray
    truth_mean: np.ndarray
    dosage_variance: np.ndarray
    truth_variance: np.ndarray
    covariance: np.ndarray


def _calibration_moments(dosage: np.ndarray, truth: np.ndarray) -> _Moments:
    complete = np.isfinite(dosage) & np.isfinite(truth)
    counts = complete.sum(axis=1)
    d, t = np.where(complete, dosage, 0.0), np.where(complete, truth, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        dm, tm = d.sum(axis=1) / counts, t.sum(axis=1) / counts
        return _Moments(
            counts, dm, tm, (np.where(complete, d - dm[:, None], 0.0) ** 2).sum(axis=1) / counts,
            (np.where(complete, t - tm[:, None], 0.0) ** 2).sum(axis=1) / counts,
            (np.where(complete, (d - dm[:, None]) * (t - tm[:, None]), 0.0)).sum(axis=1) / counts,
        )


def _fit_measurement_model(calibration, cohort_dosage_mean, cohort_dosage_variance, strata, reported_reliability):
    """A stand-in with the production signature: kappa = Cov(T, D) / Var(D) where there are three pairs, else 1, and
    the reported r^2 as every record's reliability."""
    assert strata.shape == cohort_dosage_mean.shape == cohort_dosage_variance.shape and set(strata) <= set(VARIANT_CLASS_LEGEND)
    assert np.all((reported_reliability >= 0.0) & (reported_reliability <= 1.0))
    scales = np.ones_like(cohort_dosage_variance)
    if calibration is not None:
        moments = calibration.moments
        usable = (moments.pair_counts >= 3) & (moments.dosage_variance > 0.0) & (moments.covariance > 0.0)
        scales[usable] = moments.covariance[usable] / moments.dosage_variance[usable]
    certificate = {"recalibration": "not applied: no truth genotypes were supplied" if calibration is None else "applied"}
    return SimpleNamespace(
        scales=scales, residual_variance=np.zeros_like(scales), log_reliability=np.log(reported_reliability), certificate=certificate,
    )


@dataclasses.dataclass(frozen=True)
class _MeasurementModel:
    """A stand-in for measurement_model.MeasurementModel's arrays and certificate, and its npz save and load."""

    scales: np.ndarray
    residual_variance: np.ndarray
    log_reliability: np.ndarray
    certificate: dict = dataclasses.field(default_factory=dict)

    def save(self, path: Path) -> None:
        np.savez(path, scales=self.scales, residual_variance=self.residual_variance, log_reliability=self.log_reliability,
                 certificate=json.dumps(self.certificate))

    @classmethod
    def load(cls, path: Path) -> _MeasurementModel:
        with np.load(path) as archive:
            return cls(archive["scales"], archive["residual_variance"], archive["log_reliability"], json.loads(str(archive["certificate"])))


def _pooled_measurement_model(models, cohort_dosage_mean, cohort_dosage_variance, group_counts) -> _MeasurementModel:
    """A stand-in with the production signature: log Var(D*) / (Var(D*) + v) of the stacked groups, -inf without variance."""
    scales = np.column_stack([model.scales for model in models])
    residual = np.column_stack([model.residual_variance for model in models])
    weights = group_counts / group_counts.sum()
    mean = cohort_dosage_mean @ weights
    variance = (scales**2 * cohort_dosage_variance + (cohort_dosage_mean - mean[:, None]) ** 2) @ weights
    total = variance + residual @ weights
    with np.errstate(divide="ignore", invalid="ignore"):
        log_reliability = np.where(total > 0.0, np.log(variance / total), -np.inf)
    return _MeasurementModel(np.ones_like(mean), residual @ weights, log_reliability)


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
            draws = effects[:, None] + np.random.default_rng(model).normal(0.0, 1e-3, (len(active), 4))
            alpha = np.zeros(1 + covariates.shape[1])
            if trait_type != TraitType.BINARY:
                alpha[0], alpha[1:][own] = coefficients[0], coefficients[1:]
            models.append(ScoringModel(active.astype(np.int64), means[active], scales[active], effects, draws, alpha, trait_type, 0.0,
                                      np.repeat(alpha[:, None], draws.shape[1], axis=1), np.zeros((alpha.size, alpha.size))))
        return _Fitted(tuple(model_names), tuple(request.covariate_names), tuple(models), np.ones(len(models)), {"outer_criterion_met": np.ones(len(models), dtype=bool), "unresolved": np.zeros(len(models)), "budget_unresolved": np.zeros(len(models)), "restored_best": np.zeros(len(models)), "far_field_scale": np.zeros(len(models))}, covariate_columns=np.asarray(request.covariate_columns), provenance=artifact.Provenance(
            code_digest="synthetic fitter", store_digest=artifact.store_digest(store.root), sites_digest=artifact.sites_digest(store.root),
            cohort_digest=artifact.cohort_digest(request.research_ids), offset_digest=artifact.offset_digest(offset),
            problem_digest=fit_model.request_problem(request), prior_digest="synthetic prior",
        ))


def _save_model(path: Path, model: _Fitted) -> None:
    path.mkdir()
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
        calibration_moments=_calibration_moments,
        concatenate_calibration_moments=lambda parts: _Moments(
            *(np.concatenate([getattr(part, field.name) for part in parts]) for field in dataclasses.fields(_Moments))
        ),
        calibration_pairs=lambda sample_ids, moments, blocks=(): SimpleNamespace(sample_ids=sample_ids, moments=moments, blocks=blocks),
        fit_measurement_model=_fit_measurement_model,
        pooled_measurement_model=_pooled_measurement_model,
        load_measurement_model=_MeasurementModel.load,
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
    monkeypatch.setattr("sv_pgs.all_of_us.fit_occasion_model", lambda occasions, working_bytes: fit_at_exponent(occasions, 1.0, min(working_bytes, 1 << 28)))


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


def test_the_production_bindings_hand_the_fit_step_s_request_to_the_real_fitter() -> None:
    """No stand-in: the modules the run imports are the real ones, and ``fit`` takes the ``FitRequest`` the fit step
    builds, so the step's call cannot drift from the fitter's input."""
    from sv_pgs import measurement_model
    from sv_pgs.workspace_pipeline import workspace_bindings

    bindings = workspace_bindings()
    assert bindings.fit is fit_model.fit and bindings.save_model is artifact.save_model
    assert bindings.load_model is artifact.load_model and bindings.predict is artifact.predict_models
    assert bindings.load_measurement_model == measurement_model.MeasurementModel.load
    (parameter,) = inspect.signature(fit_model.fit).parameters.values()
    assert parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD and parameter.default is inspect.Parameter.empty
    # The request the fit step builds is the fitter's own class, not a copy of its fields.
    assert workspace_pipeline.FitRequest is fit_model.FitRequest is FitRequest


def test_a_dry_run_builds_every_step_from_synthetic_inputs(workspace) -> None:
    synthetic, client = workspace
    recorder = _Recorder()
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    summaries = run_pipeline(config, _bindings(recorder, client), BUDGET)
    run = config.run_directory
    assert tuple(summaries) == STEP_NAMES and all((run / step / "_COMPLETE.json").is_file() for step in STEP_NAMES)
    assert {path.name.split("_", 1)[1] for path in config.marker_directory.iterdir()} >= {f"{step}_completed" for step in STEP_NAMES}

    # Cohort rows: each truth row wins over its imputed row; 5010, which duplicates 7003's genome, is dropped.
    rows = {row.split("\t")[0]: row.split("\t") for row in (run / "samples" / "rows.tsv").read_text().splitlines()[1:]}
    assert {person for person, row in rows.items() if row[1] == "long_read"} == set(TRUTH)
    assert "5010" not in rows and rows["5020"][5] == rows["5021"][5]
    # Second-degree relatives form one family; a pair below the KING second-degree bound does not.
    assert rows["5020"][6] == rows["5021"][6] and rows["5030"][6] != rows["5031"][6]
    assert summaries["samples"]["calibration_pairs"] == len(TRUTH_OF_SEQUENCING)
    assert summaries["samples"]["calibration"]["reference_members_left_out"] == summaries["samples"]["calibration"]["relatives_left_out"] == "0"

    # The store: typed half manifests, background-corrected imputed codes, long-read hard calls.
    with DosageStore.open(run / "store" / "store") as store:
        halves = store.half_samples()
        assert [half.namespace for half in halves] == ["dragen_sample", "dragen_sample", "research_id"]
        assert halves[2] == HalfSamples("research_id", TRUTH)
        names = [name for batch in _sequencing_names()[0] for name in batch]
        stored = store.read_codes(0, len(RECORDS), np.arange(len(names)))
        milli = np.rint(np.column_stack([synthetic.dosages[("chr21", _research_of(name))] for name in names]) * 1000).astype(np.uint16)
        kept = np.array([min(10, record[4]) for record in RECORDS])
        carrying = np.array([1, 2, 2, 1, 1, 8, 1, 1, 1])
        np.testing.assert_array_equal(stored, encode_dosage_milli(value_matched_background(milli, kept, carrying).dosage_milli))
        truth_codes = store.read_codes(0, len(RECORDS), np.arange(store.n_samples - len(TRUTH), store.n_samples))
        called = np.column_stack([synthetic.genotypes[("chr21", person)] for person in TRUTH]) * 127
        # 7002's no-call at the first record is filled with its group's measured mean; every call is its ALT count.
        assert truth_codes[0, 1] != 255
        np.testing.assert_array_equal(np.delete(truth_codes[0], 1), np.delete(called[0], 1))
        np.testing.assert_array_equal(truth_codes[1:], called[1:])
        table = store.variant_table
        classes = [VARIANT_CLASS_LEGEND[code] for code in table.variant_class[: len(RECORDS)]]
        assert classes == ["snv", "deletion", "insertion", "deletion", "insertion", "deletion", "str_vntr_repeat", "snv", "insertion"]
        assert table.group_first[: len(RECORDS)].tolist() == [0, 1, 1, 3, 3, 3, 6, 7, 8]
        assert table.annotations["n_paths_total"][: len(RECORDS)].tolist() == [record[4] for record in RECORDS]
        assert table.annotations["in_gene"][: len(RECORDS)].tolist() == [0, 1, 1, 1, 1, 1, 0, 0, 0]
        assert table.annotations["in_exon"][: len(RECORDS)].tolist() == [0, 1, 1, 0, 0, 0, 0, 0, 0]
    assert summaries["store"]["background_zeroed"] > 0 and summaries["store"]["no_calls"] == 1
    # The reported r^2 the measurement model falls back on is the batches' INFO/INFO, not a dosage-variance ratio.
    np.testing.assert_allclose(np.load(run / "store" / "reported" / "chr21.npy"), [_reported_info(record) for record in range(len(RECORDS))])

    # D*: the imputed halves were rewritten with the measurement's scales; the MANIFEST says so.
    measurement = np.load(run / "measurement" / "measurement.npz")
    assert summaries["measurement"]["recalibrated"] and np.any(measurement["scales"] != 1.0)
    with DosageStore.open(run / "store" / "store", half_indices=[0]) as before, DosageStore.open(run / "measurement" / "store", half_indices=[0]) as after:
        groups = np.load(run / "samples" / "groups_half0.npy")
        expected = recalibrated_codes(before.read_codes(0, before.n_variants), groups, measurement["scales"])
        np.testing.assert_array_equal(after.read_codes(0, after.n_variants), expected)
        assert after.manifest_attributes["recalibrated"] is True
    # direct_sv is null here: the step adds no row, and the fit reads the measurement step's store and model.
    assert summaries["direct_sv"]["direct_rows"] == 0 and summaries["direct_sv"]["store"] == "measurement/store"
    assert summaries["direct_sv"]["measurement_model"] == "measurement/measurement_model.npz" and "direct_sv is null" in summaries["direct_sv"]["gatksv_calls"]

    # The fit saw, per arm and trait, the trait's fold training sets and its all-rows set, with no held-out row, no
    # intercept column, and the trait's own covariates only.
    cohort = np.load(run / "cohort" / "cohort.npz")
    design = json.loads((run / "cohort" / "cohort.json").read_text())
    traits = ["atrial_fibrillation", "total_bilirubin"]
    assert design["model_names"] == [f"{trait}/{fold}" for trait in traits for fold in ("fold0", "fold1", "all")]
    # One fit per arm holds every trait's models, so the models that share training rows share the store's passes.
    assert [call.model_names for call in recorder.fit_calls] == [tuple(design["model_names"])] * len(ARMS)
    names = design["covariate_names"]
    structure = {"intercept", "pipeline_half=B", "genotype_source=long_read", "PC1", "PC2", "PC3"}
    own = {
        "atrial_fibrillation": {
            "atrial_fibrillation:age_at_observation_end", "atrial_fibrillation:age_at_observation_end_squared",
            "atrial_fibrillation:age_at_observation_end_x_female", "atrial_fibrillation:log1p_pre_landmark_condition_dates",
            "atrial_fibrillation:sex_at_birth_concept_id=45880669",
        },
        "total_bilirubin": {
            "total_bilirubin:age_at_measurement", "total_bilirubin:age_at_measurement_squared",
            "total_bilirubin:age_at_measurement_x_female", "total_bilirubin:sex_at_birth_concept_id=45880669",
        },
    }
    assert set(names) == structure | own["atrial_fibrillation"] | own["total_bilirubin"]
    assert summaries["cohort"]["covariates"] == {trait: [name for name in names if name in structure | columns] for trait, columns in own.items()}
    saved = _MeasurementModel.load(run / "measurement" / "measurement_model.npz")
    with DosageStore.open(run / "measurement" / "store") as store:
        structural = np.asarray(store.variant_table.annotations["sv_length"]) >= 50
    # The SNV/indel arm leaves out exactly the structural records (the 52 bp insertion), through a -inf offset.
    assert structural.sum() == len(CHROMOSOMES)
    fit_rows = cohort["training"].any(axis=1)
    for arm, call in zip(ARMS, recorder.fit_calls):
        assert call.covariates.shape[1] == len(call.covariate_names) == len(names) - 1
        assert len(call.research_ids) == len(call.store_columns) == fit_rows.sum()
        # Every model, a disease's included, is fitted on the Gaussian working likelihood (FIT_TRAIT_TYPE).
        assert call.trait_types == (TraitType.QUANTITATIVE,) * 6
        folds = cohort["folds"][fit_rows]
        for model, model_name in enumerate(call.model_names):
            trait, fold = model_name.split("/")
            observed = np.isfinite(cohort["targets"][fit_rows, traits.index(trait)])
            used = {name for name, used in zip(names[1:], call.covariate_columns[model]) if used}
            assert used == (structure | own[trait]) - {"intercept"}
            assert np.all(np.isnan(call.targets[~call.training[:, model], model]))
            # A fold model holds its fold out; the all-rows model trains on every row that observes its trait.
            held = folds == int(fold.removeprefix("fold")) if fold != "all" else np.zeros_like(observed)
            np.testing.assert_array_equal(call.training[:, model], observed & ~held)
        expected = np.where(structural, -np.inf, saved.log_reliability) if arm == "snv_indel" else saved.log_reliability
        np.testing.assert_array_equal(call.log_variance_offset, expected)
    # Both arms' fits have the run's seed and the same models in the same order: each group's probes and draws are
    # common random numbers across the arms.
    assert [call.seed for call in recorder.fit_calls] == [config.seed] * len(ARMS)
    # A trait's own columns are 0 on the rows it does not observe.
    bilirubin_age = cohort["covariates"][:, names.index("total_bilirubin:age_at_measurement")]
    assert np.all(bilirubin_age[~np.isfinite(cohort["targets"][:, 1])] == 0.0) and np.all(bilirubin_age[np.isfinite(cohort["targets"][:, 1])] > 0.0)
    families = cohort["families"]
    assert np.array_equal(np.unique(families), np.arange(families.max() + 1)) and len(set(families.tolist())) == len(families) - 1
    # 5049 is genotyped but in no table: a cohort row with no target and no fit row.
    untabled = list(cohort["research_ids"]).index("5049")
    assert np.all(np.isnan(cohort["targets"][untabled])) and not fit_rows[untabled] and "7099" in cohort["research_ids"]
    assert all(json.loads((run / "fit" / "models" / arm / f"{trait}.json").read_text())["outer_criterion_met"] == [True] * 3 for arm in ARMS for trait in traits)

    # Scores: in both arms every observed target has its own fold's held-out prediction, and the arms differ.
    predictions = np.load(run / "score" / "predictions.npz")
    assert tuple(predictions["arms"]) == ARMS and predictions["linear_predictor"].shape == (len(ARMS), len(cohort["research_ids"]), 6)
    for name in ("held_out_linear_predictor", "held_out_genetic"):
        assert all(np.array_equal(np.isfinite(predictions[name][arm]), np.isfinite(cohort["targets"])) for arm in range(len(ARMS)))
    assert not np.allclose(predictions["genetic_mean"][0], predictions["genetic_mean"][1])

    # Effects: each trait's all-rows model in both arms, record by record, and summaries by class and length.
    for arm in ARMS:
        for trait in traits:
            effects = pd.read_csv(run / "effects" / f"{trait}.{arm}.tsv.gz", sep="\t")
            assert (effects["length"] >= 50).any() == (arm == "with_sv")
            assert np.all((effects["probability_positive"] >= 0.0) & (effects["probability_positive"] <= 1.0))
    by_class = pd.read_csv(run / "effects" / "effects_by_class.tsv", sep="\t")
    assert set(by_class["length_bin"]) == {"<50", "50-499"} and set(by_class["arm"]) == set(ARMS)
    assert by_class[by_class["length_bin"] == "50-499"]["arm"].eq("with_sv").all()
    # The structural records' share of each with_sv score's variance over the trait's observed rows is the split of
    # beta' Sigma beta, Sigma the covariance of the standardized genotypes the all-rows model scores, LD terms included.
    variance = pd.read_csv(run / "effects" / "genetic_variance.tsv", sep="\t")
    assert list(variance.columns) == list(output_tables.GENETIC_VARIANCE.columns)
    with DosageStore.open(run / "measurement" / "store") as store:
        for trait_index, trait in enumerate(traits):
            observed = np.isfinite(cohort["targets"][:, trait_index])
            fitted = _load_model(run / "fit" / "models" / "with_sv" / trait)
            scoring = fitted.scoring[fitted.model_names.index(f"{trait}/all")]
            signed = store.read_codes(0, store.n_variants, cohort["store_columns"][observed]).astype(np.float64) - 127.0
            standardized = (signed[scoring.store_rows] - scoring.signed_means[:, None]) / scoring.signed_scales[:, None]
            covariance = np.cov(standardized, bias=True)
            in_part = structural[scoring.store_rows]
            assert in_part.any() and not in_part.all()
            whole = scoring.coefficients
            part, rest = np.where(in_part, whole, 0.0), np.where(in_part, 0.0, whole)
            expected = {
                "total_variance": whole @ covariance @ whole, "structural_variance": part @ covariance @ part,
                "small_variance": rest @ covariance @ rest, "covariance_term": 2.0 * part @ covariance @ rest,
                "structural_share": part @ covariance @ whole / (whole @ covariance @ whole),
            }
            rows = variance[variance["trait"] == trait].set_index("quantity")
            assert rows["n"].tolist() == [int(observed.sum())] * len(expected)
            np.testing.assert_allclose(rows.loc[list(expected), "value"], list(expected.values()), rtol=1e-5, atol=1e-5 * expected["total_variance"])

    # The report suppresses cells of 1-20 people; export stages the approved files and nothing is sent.
    report = [line.split("\t") for line in (run / "report" / "accuracy.tsv").read_text().splitlines()]
    assert report[0] == list(output_tables.ACCURACY.columns)
    long_read = [line for line in report if line[2:4] == ["half", "long_read"]]
    assert long_read and all(line[4] == "1-20 (suppressed)" and line[7] == "" for line in long_read)
    assert any(line[2] == "fold" and line[7] for line in report[1:])
    assert {line[1] for line in report[1:]} == set(ARMS)
    comparison = [line.split("\t") for line in (run / "report" / "comparison.tsv").read_text().splitlines()]
    assert comparison[0] == list(output_tables.COMPARISON.columns)
    assert any(line[0] == "total_bilirubin" and line[5] == "delta_pgs_partial_r2" and line[6] for line in comparison[1:])
    for name in synthetic.raw["export"]:
        source = run / ("report" if name in ("accuracy.tsv", "comparison.tsv") else "effects") / name
        assert (run / "export" / name).read_text() == source.read_text()


def test_a_rerun_skips_completed_steps_and_resumes_after_a_failure(fitting) -> None:
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    with pytest.raises(RuntimeError, match="preempted"):
        run_pipeline(config, _bindings(_Recorder(fits_before_failing=1), client), BUDGET)
    run = config.run_directory
    assert (run / "fit.partial").is_dir() and any(path.name.endswith("_fit_failed-RuntimeError") for path in config.marker_directory.iterdir())
    # The first arm's fit finished before the preemption and every trait of it was saved; the rerun fits the other arm.
    assert all((run / "fit.partial" / "models" / ARMS[0] / f"{trait}.json").is_file() for trait in ("atrial_fibrillation", "total_bilirubin"))
    assert not (run / "fit.partial" / "models" / ARMS[1]).exists()
    finished = {step: _completed_at(run, step) for step in STEP_NAMES[:5]}
    recorder = _Recorder()
    run_pipeline(config, _bindings(recorder, client), BUDGET)
    assert {step: _completed_at(run, step) for step in STEP_NAMES[:5]} == finished
    assert len(recorder.fit_calls) == len(ARMS) - 1 and (run / "export" / "_COMPLETE.json").is_file()

    # A changed phenotype set re-runs the steps that read it and keeps the store.
    fewer = WorkspaceConfig.from_mapping({**synthetic.raw, "traits": []})
    # The finished fit reads them, so the run stops at the first of them, before it moves or makes anything.
    before = sorted(path.name for path in run.iterdir())
    with pytest.raises(RuntimeError, match="holds a finished fit.*the phenotypes step's input files or its config.*--refit"):
        run_pipeline(fewer, _bindings(_Recorder(), client), BUDGET)
    assert sorted(path.name for path in run.iterdir()) == before
    run_pipeline(fewer, _bindings(_Recorder(), client), BUDGET, refit=True)
    assert _completed_at(run, "store") == finished["store"] and _completed_at(run, "samples") == finished["samples"]
    assert json.loads((run / "cohort" / "cohort.json").read_text())["trait_names"] == ["atrial_fibrillation"]
    assert any(path.name.startswith("phenotypes.superseded-") for path in run.iterdir())


def test_what_a_changed_step_would_repeat_is_every_finished_store_or_fit_that_reads_it(tmp_path) -> None:
    steps = {step.name: step for step in workspace_pipeline._STEPS}

    def stopped(name: str, refit: bool = False) -> str:
        config = SimpleNamespace(run_directory=tmp_path, truth_calls=None, diseases=("gout",), traits=(), fit_regions=None, model_folds=lambda: (0,))
        run = SimpleNamespace(config=config, repeats={"fit"} if refit else set())
        try:
            workspace_pipeline._stop_before_repeating(run, steps[name])
        except RuntimeError as error:
            return re.search(" holds an? (?:un)?finished ([a-z]+)", str(error))[1]
        return ""

    assert not any(map(stopped, STEP_NAMES))
    # A finished store is repeated only by its own step, which reads no other.
    (tmp_path / "store").mkdir()
    (tmp_path / "store/_COMPLETE.json").write_text("{}")
    assert {name: stopped(name) for name in STEP_NAMES if stopped(name)} == {"store": "store"} and stopped("store", refit=True) == "store"
    # A region's fit with one saved model is repeated by every step up to it, unless a person says so.
    (tmp_path / "regions/apoe/fit.partial/models/snv_indel/gout").mkdir(parents=True)
    assert [name for name in STEP_NAMES if stopped(name) == "fit"] == ["samples", "phenotypes", "cohort", "measurement", "direct_sv", "fit"]
    assert not any(stopped(name, refit=True) for name in STEP_NAMES if name != "store")


FIT_VERSION = workspace_pipeline.STEP_VERSIONS["fit"]


@pytest.mark.parametrize("record, held, why", [
    ({"versions": {"fit": 0}}, "fit holds a finished fit (of version 0)", f"the fit step there is of version 0, and this code writes version {FIT_VERSION}. "),
    ({"versions": {"fit": FIT_VERSION}}, f"fit holds a finished fit (of version {FIT_VERSION})", "the fit step's input files or its config are not those "),
    ({}, "fit holds a finished fit (finished before steps had versions)", f"and this code writes version {FIT_VERSION}, or its input files or config have changed. "),
    (None, "fit.partial holds an unfinished fit with 3 saved models", "the fit step begun there is of another version, config or input. "),
])
def test_the_stop_at_an_older_fit_says_which_why_and_what_a_refit_costs(workspace, tmp_path, record, held, why) -> None:
    synthetic, _client = workspace
    run_directory = tmp_path / "older"
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "run_directory": str(run_directory)})
    if record is None:
        for model in ("with_sv/atrial_fibrillation", "with_sv/total_bilirubin", "snv_indel/total_bilirubin"):
            (run_directory / "fit.partial/models" / model).mkdir(parents=True)
        (run_directory / "fit.partial/models/with_sv/total_bilirubin.json").write_text("{}")
    else:
        (run_directory / "fit").mkdir(parents=True)
        (run_directory / "fit" / COMPLETE_FILE).write_text(json.dumps(record))
    run = workspace_pipeline._Run(config, None, BUDGET, {})
    step = next(step for step in workspace_pipeline._STEPS if step.name == "fit")
    with pytest.raises(RuntimeError) as stop:
        workspace_pipeline._stop_before_repeating(run, step)
    assert held in str(stop.value) and why in str(stop.value)
    # Two arms of the two traits, each on both folds and on all rows.
    assert "fits 2 arms of 2 traits again, 12 models" in str(stop.value) and "nothing here is changed" in str(stop.value)


def test_the_cost_of_a_refit_counts_every_region(workspace, tmp_path) -> None:
    """A stop before the fit names all regions' models; one at a region's own fit names its own and says that others may follow."""
    synthetic, _client = workspace
    regions = [{"name": name, "chromosome": 21, "start": 1, "end": 1_000_000} for name in ("apoe", "lpa")]
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "run_directory": str(tmp_path / "older"), "fit_regions": regions})
    (_apoe, region), _lpa = config.region_runs()
    (region.run_directory / "fit").mkdir(parents=True)
    (region.run_directory / "fit" / COMPLETE_FILE).write_text(json.dumps({"versions": {"fit": 0}}))
    steps = {step.name: step for step in workspace_pipeline._STEPS}
    for whose, name, cost in ((config, "cohort", "again in each of 2 regions, 24 models, hours on a GPU. "),
                              (region, "fit", "again, 12 models, hours on a GPU, and as many in each other region ")):
        with pytest.raises(RuntimeError, match=re.escape("regions/apoe/fit holds a finished fit (of version 0)")) as stop:
            workspace_pipeline._stop_before_repeating(workspace_pipeline._Run(whose, None, BUDGET, {}), steps[name])
        assert cost in str(stop.value)


def test_an_uncertified_fit_is_scored_and_reported_and_named(fitting) -> None:
    """A model that misses certification must not withhold its trait: held-out accuracy measures it whatever its
    convergence, so the trait is scored and in every table, and uncertified.tsv names it with its arm and codes."""
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    recorder = _Recorder()
    fit = recorder.fit

    def uncertified(request: FitRequest) -> _Fitted:
        fitted = fit(request)
        if len(recorder.fit_calls) == 1:
            fitted.certificate["outer_criterion_met"][0] = False
        return fitted

    recorder.fit = uncertified
    run_pipeline(config, _bindings(recorder, client), BUDGET)
    run = config.run_directory
    arms = json.loads((run / "fit" / "_COMPLETE.json").read_text())["summary"]["arms"]
    assert len(arms[ARMS[0]]["uncertified"]) == 1 and arms[ARMS[1]]["uncertified"] == []
    cohort = json.loads((run / "cohort" / "cohort.json").read_text())
    flagged = cohort["trait_names"][0]
    score = json.loads((run / "score" / "_COMPLETE.json").read_text())["summary"]
    assert score["quarantined"] == {} and list(score["uncertified"]) == [flagged]
    assert "outer_criterion_met" in score["uncertified"][flagged][0]
    predictions = np.load(run / "score" / "predictions.npz")
    assert np.any(np.isfinite(predictions["held_out_genetic"][:, :, 0])) and np.any(np.isfinite(predictions["held_out_genetic"][:, :, 1]))
    for table in ("accuracy.tsv", "comparison.tsv"):
        traits = {line.split("\t")[0] for line in (run / "report" / table).read_text().splitlines()[1:]}
        assert flagged in traits and cohort["trait_names"][1] in traits
    named = [line.split("\t") for line in (run / "report" / "uncertified.tsv").read_text().splitlines()]
    assert named[0] == list(output_tables.UNCERTIFIED.columns) and [line[0] for line in named[1:]] == [flagged]
    assert (run / "report" / "quarantined.tsv").read_text().splitlines() == ["\t".join(output_tables.QUARANTINED.columns)]
    assert list((run / "effects").glob(f"{flagged}.*.tsv.gz"))
    assert (run / "export" / "_COMPLETE.json").is_file()


def test_without_truth_calls_the_run_says_so_and_keeps_the_stored_dosages(workspace) -> None:
    synthetic, client = workspace
    two_threads = dataclasses.replace(BUDGET, cpu_threads=2)
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "truth_calls": None, "imputation_reference_ids": None})
    summaries = run_pipeline(config, _bindings(_Recorder(), client), two_threads, through="measurement")
    run = config.run_directory
    assert summaries["samples"]["calibration_pairs"] == 0 and summaries["store"]["halves"] == ["imputed_dosage", "imputed_dosage"]
    assert not summaries["measurement"]["recalibrated"] and summaries["measurement"]["store"] == "store/store"
    certificate = json.loads((run / "measurement" / "certificate.json").read_text())
    assert all(entry["pairs_supplied"] == 0 and entry["recalibration"].startswith("not applied") for entry in certificate.values())
    rows = (run / "samples" / "rows.tsv").read_text()
    assert "long_read" not in rows and "\n5010\t" in rows


def test_the_calibration_pairs_leave_out_the_imputation_reference_and_its_members_close_relatives(workspace) -> None:
    """7001's genome was in the imputation reference, and 7004 is a first-degree relative of 5004, whose genome was too:
    both imputed rows are leave-in imputations, so neither calibrates. 7006, only third-degree to 5004, does."""
    synthetic, client = workspace
    (synthetic.root / "reference_ids.tsv").write_text("research_id\n7001\n5004\n")
    with (synthetic.root / "relatedness.tsv").open("a") as handle:
        handle.write("5004\t7004\t0.25\n7006\t5004\t0.05\n")
    summaries = run_pipeline(WorkspaceConfig.from_mapping(synthetic.raw), _bindings(_Recorder(), client), BUDGET, through="samples")
    record = json.loads((Path(synthetic.raw["run_directory"]) / "samples" / "samples.json").read_text())
    # The store still gathers every pair's codes; the measurement model is fitted on the others.
    assert len(record["calibration_pairs"]) == len(TRUTH_OF_SEQUENCING)
    assert {record["calibration_pairs"][position][0] for position in record["calibrating"]} == {"7002", "7003", "7005", "7006"}
    account = summaries["samples"]["calibration"]
    assert summaries["samples"]["calibration_pairs"] == 4 and account["reference_overlap"].startswith("checked")
    # The list states the panel; the run cannot see which genomes the imputation read, and says so.
    assert "cannot verify" in account["reference_overlap"]
    # One member and one relative: a count of 1 to 20 is never written.
    assert account["reference_members_left_out"] == account["relatives_left_out"] == "1-20 (suppressed)"


def test_with_truth_calls_and_no_reference_list_no_pair_calibrates_and_the_run_says_why(workspace) -> None:
    """Without the reference list, whether a truth person's imputed row is a leave-in imputation is unchecked, so the
    measurement model takes its no-truth form. The list, once given, recalibrates without rebuilding the store."""
    synthetic, client = workspace
    unchecked = WorkspaceConfig.from_mapping({**synthetic.raw, "imputation_reference_ids": None})
    summaries = run_pipeline(unchecked, _bindings(_Recorder(), client), BUDGET, through="measurement")
    run = unchecked.run_directory
    account = summaries["samples"]["calibration"]
    assert summaries["samples"]["calibration_pairs"] == 0 and account["reference_overlap"].startswith("unchecked")
    assert account["pairs_withheld"] == "1-20 (suppressed)" and summaries["store"]["halves"][-1] == "long_read_calls"
    assert not summaries["measurement"]["recalibrated"] and summaries["measurement"]["calibration"] == account
    certificate = json.loads((run / "measurement" / "certificate.json").read_text())
    assert all(entry["pairs_supplied"] == 0 and entry["calibration"] == account for entry in certificate.values())
    stored = _completed_at(run, "store")
    summaries = run_pipeline(WorkspaceConfig.from_mapping(synthetic.raw), _bindings(_Recorder(), client), BUDGET, through="measurement")
    assert summaries["measurement"]["recalibrated"] and _completed_at(run, "store") == stored


def _store_research_ids() -> list[str]:
    """Each store sample's research ID in store column order: the imputed halves' through the crosswalk, then TRUTH."""
    return [_research_of(name) for half in _sequencing_names() for batch in half for name in batch] + list(TRUTH)


def test_a_gatksv_call_set_adds_direct_rows_that_only_with_sv_fits(fitting) -> None:
    """The direct read-based channel on the dry-run cohort: every kept GATK-SV record a store row in coordinate order,
    filled no-calls, its reported r^2 from its calls' and fills' errors, left out of snv_indel and fitted by
    with_sv, and carried by the effects tables with its class and length; a rerun skips every completed step."""
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "direct_sv": {"gatksv_calls": synthetic.gatksv_pattern}})
    recorder = _Recorder()
    # Two threads: the chromosomes are merged in two processes.
    summaries = run_pipeline(config, _bindings(recorder, client), dataclasses.replace(BUDGET, cpu_threads=2), through="effects")
    run = config.run_directory
    direct = summaries["direct_sv"]
    kept = [record for record in GATKSV_RECORDS if record[3] in ("PASS", "MULTIALLELIC")]
    assert direct["store"] == "direct_sv/store" and direct["measurement_model"] == "direct_sv/measurement_model.npz"
    assert direct["direct_rows"] == len(kept) * len(CHROMOSOMES)
    assert direct["skipped_records"] == {"FILTER UNRESOLVED": len(CHROMOSOMES), "FILTER HIGH_NCR": len(CHROMOSOMES)}
    # The insertion is imputed record 8's own event: it pairs one to one and fills its no-calls from that DS.
    assert direct["pairs"] == len(CHROMOSOMES) and direct["filled_from_paired_imputed_ds"] == len(CHROMOSOMES)
    assert direct["pairs_in_conflict"] == 0
    assert direct["reliability_rules"]["hard_call"] == 3 * len(CHROMOSOMES) and direct["reliability_rules"]["copy_number_quality"] == len(CHROMOSOMES)
    certificate = json.loads((run / "direct_sv" / "certificate.json").read_text())
    assert certificate["uncalibrated_records"] == direct["direct_rows"]
    assert "hard-call ALT count" in certificate["reliability_source"] and "CNQ" in certificate["reliability_source"]

    store_ids = _store_research_ids()
    parity = np.array([int(person) % 2 for person in store_ids])
    with DosageStore.open(run / "measurement" / "store") as before, DosageStore.open(run / "direct_sv" / "store") as after:
        table = after.variant_table
        assert after.n_variants == before.n_variants + direct["direct_rows"]
        assert after.manifest_attributes["direct_calls"]["rows"] == direct["direct_rows"]
        assert after.manifest_attributes["half_measurements"] == before.manifest_attributes["half_measurements"]
        assert table.annotation_legends["row_source"] == ("imputed", "direct")
        is_direct = np.asarray(table.annotations["row_source"]) == 1
        # Each direct row after the imputed records at its POS: on chr21, after record 0 (POS 1000) and record 8 (POS 6000).
        assert np.flatnonzero(is_direct[: len(RECORDS) + len(kept)]).tolist() == [1, 10, 11, 12]
        assert np.all(np.diff(table.position[: len(RECORDS) + len(kept)]) >= 0)
        # The imputed records keep their codes, classes and annotations.
        np.testing.assert_array_equal(after.read_codes(0, after.n_variants)[~is_direct], before.read_codes(0, before.n_variants))
        np.testing.assert_array_equal(table.variant_class[~is_direct], before.variant_table.variant_class)
        np.testing.assert_array_equal(table.annotations["sv_length"][~is_direct], before.variant_table.annotations["sv_length"])
        rows = np.flatnonzero(is_direct)[: len(kept)]
        assert [VARIANT_CLASS_LEGEND[code] for code in table.variant_class[rows]] == ["deletion", "insertion", "copy_number", "duplication"]
        assert table.annotations["sv_length"][rows].tolist() == [300.0, 52.0, 5000.0, 40.0]
        assert table.variant_ids(rows) == [f"{record[1]}_chr21" for record in kept]
        # The pair is one unbreakable group with imputed record 8.
        assert table.group_first[rows[1]] == table.group_first[9]
        codes = after.read_codes(0, after.n_variants)[rows]
        for row, (_position, _identifier, _alt, _filter, _info, kind) in enumerate(kept):
            record = GATKSV_RECORDS.index(kept[row])
            calls = [synthetic.gatksv_calls.get(("chr21", person), (None,) * len(GATKSV_RECORDS))[record] for person in store_ids]
            called = np.array([value is not None for value in calls])
            values = np.array([0 if value is None else value for value in calls])
            unit = int(table.codes_per_unit[rows[row]])
            # A called entry is stored exactly; a copy number at floor(254 / its largest called copy number) per copy.
            assert unit == (254 // values[called].max() if kind == "copy_number" else 127)
            np.testing.assert_array_equal(codes[row][called], values[called] * unit)
            if kind != "paired":
                # An unpaired record's no-calls (absent people's included) take their ancestry group's observed mean.
                for group in (0, 1):
                    mean = values[called & (parity == group)].mean()
                    np.testing.assert_array_equal(codes[row][~called & (parity == group)], int(np.floor(mean * unit + 0.5)))
        assert int(table.value_origin[rows[2]]) == -2
        # The reported r^2: the filled row's variance within the groups, of which the calls' error (CNQ; none for a hard
        # call) is no part of the genotype's, against the fills' error (their group's called variance, shrunk to the pooled
        # one by its sampling error, less the calls' error). A paired record's DS adds to it.
        reported = np.load(run / "direct_sv" / "rows" / "chr21.npz")["reported_reliability"]
        for row, record in enumerate(kept):
            calls = [synthetic.gatksv_calls.get(("chr21", person), (None,) * len(GATKSV_RECORDS))[GATKSV_RECORDS.index(record)] for person in store_ids]
            values = np.array([np.nan if value is None else value for value in calls])
            miscall = 10.0 ** (-GATKSV_QUALITY / 10.0) if record[-1] == "copy_number" else 0.0
            called = [values[(parity == group) & np.isfinite(values)] for group in (0, 1)]
            missing = np.array([np.count_nonzero((parity == group) & ~np.isfinite(values)) for group in (0, 1)])
            squares = [own.size * own.var() for own in called]
            signal, counted = sum(squares), sum(own.size for own in called)
            pooled = signal / (counted - 2)
            fourth = sum(np.sum((own - own.mean()) ** 4) for own in called) / counted
            variances = np.array([own.var(ddof=1) for own in called])
            noise = (fourth - pooled**2) / np.array([own.size for own in called])
            between = max(variances.var(ddof=1) - noise.mean(), 0.0)
            unexplained = missing @ np.maximum(pooled + between / (between + noise) * (variances - pooled) - miscall, 0.0)
            shared = signal - counted * miscall
            expected = shared**2 / (signal * (shared + unexplained))
            if record[-1] == "paired":
                assert expected < reported[row] <= 1.0
            else:
                assert reported[row] == pytest.approx(expected)

    # snv_indel leaves every direct row out, the 40 bp duplication included; with_sv fits them.
    model = _MeasurementModel.load(run / "direct_sv" / "measurement_model.npz")
    imputed_model = _MeasurementModel.load(run / "measurement" / "measurement_model.npz")
    np.testing.assert_array_equal(model.log_reliability[~is_direct], imputed_model.log_reliability)
    assert np.all(np.isfinite(model.log_reliability[is_direct]))
    arms = set()
    for call in recorder.fit_calls:
        assert call.log_variance_offset.shape == (is_direct.shape[0],)
        arm = "snv_indel" if np.all(np.isneginf(call.log_variance_offset[is_direct])) else "with_sv"
        arms.add(arm)
        if arm == "with_sv":
            np.testing.assert_array_equal(call.log_variance_offset, model.log_reliability)
    assert arms == set(ARMS)
    for trait in ("atrial_fibrillation", "total_bilirubin"):
        for arm in ARMS:
            effects = pd.read_csv(run / "effects" / f"{trait}.{arm}.tsv.gz", sep="\t")
            own = effects[effects["row_source"] == "direct"]
            if arm == "snv_indel":
                assert own.empty
            else:
                assert set(own["variant_class"]) == {"deletion", "insertion", "copy_number", "duplication"}
                assert set(own["length"]) == {300.0, 52.0, 5000.0, 40.0}

    # A rerun skips every completed step.
    finished = {step: _completed_at(run, step) for step in STEP_NAMES[: STEP_NAMES.index("effects") + 1]}
    rerun = _Recorder()
    run_pipeline(config, _bindings(rerun, client), BUDGET, through="effects")
    assert {step: _completed_at(run, step) for step in finished} == finished and not rerun.fit_calls


def test_a_null_direct_sv_adds_no_row_and_says_so(fitting) -> None:
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "direct_sv": None})
    summaries = run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="direct_sv")
    direct = summaries["direct_sv"]
    assert direct["direct_rows"] == 0 and direct["store"] == summaries["measurement"]["store"]
    assert direct["measurement_model"] == "measurement/measurement_model.npz" and "direct_sv is null" in direct["gatksv_calls"]
    certificate = json.loads((config.run_directory / "direct_sv" / "certificate.json").read_text())
    assert certificate["gatksv_calls"] == direct["gatksv_calls"] and not (config.run_directory / "direct_sv" / "store").exists()


@pytest.mark.parametrize("contradicting", [CHROMOSOMES[:1], CHROMOSOMES])
def test_direct_sv_stops_where_most_pairs_contradict_their_rows_r2(workspace, monkeypatch, contradicting) -> None:
    """Each chromosome has one pair: a single contradiction is counted, and more than half of all pairs stop the step."""
    synthetic, client = workspace
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "direct_sv": {"gatksv_calls": synthetic.gatksv_pattern}})
    built = workspace_pipeline.gatksv_block_rows

    def block_rows(gatksv, imputed, groups):
        rows, evidence = built(gatksv, imputed, groups)
        assert np.all(evidence.conflicts < 1.0)
        return rows, dataclasses.replace(evidence, conflicts=evidence.conflicts + 6.0 * (gatksv.chromosomes[0] in contradicting))

    monkeypatch.setattr(workspace_pipeline, "gatksv_block_rows", block_rows)
    if contradicting == CHROMOSOMES:
        with pytest.raises(ValueError, match="2 of the 2 rows that have an imputed record of the same SV"):
            run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="direct_sv")
    else:
        direct = run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="direct_sv")["direct_sv"]
        assert (direct["pairs"], direct["pairs_in_conflict"]) == (2, 1)


def test_direct_sv_takes_the_call_sets_path_pattern_and_nothing_else(workspace) -> None:
    synthetic, _client = workspace
    for named in ({}, {"gatksv_calls": synthetic.gatksv_pattern, "copy_numbers": "calls.tsv"}):
        with pytest.raises(ValueError, match="names gatksv_calls and nothing else"):
            WorkspaceConfig.from_mapping({**synthetic.raw, "direct_sv": named})
    for calls in ("calls.vcf.gz", None):
        with pytest.raises(ValueError, match=r"over \{chromosome\}"):
            WorkspaceConfig.from_mapping({**synthetic.raw, "direct_sv": {"gatksv_calls": calls}})
    # A missing direct_sv says where the CDR keeps the call set.
    with pytest.raises(ValueError, match=r"AoU_srWGS_SV\.v8\.\{chromosome\}\.vcf\.gz"):
        WorkspaceConfig.from_mapping({key: value for key, value in synthetic.raw.items() if key != "direct_sv"})


def test_a_sidecar_that_disagrees_with_the_popped_records_stops_the_store(workspace) -> None:
    synthetic, client = workspace
    manifest = synthetic.root / "strata" / "chr22.json"
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "ids_md5": "0" * 32}))
    with pytest.raises(ValueError, match="md5"):
        run_pipeline(WorkspaceConfig.from_mapping(synthetic.raw), _bindings(_Recorder(), client), BUDGET, through="store")


def test_store_shards_on_their_own_disks_meet_in_the_mirror_and_make_the_store_one_run_makes(workspace, monkeypatch) -> None:
    """A fan-out store job's tasks (store_shard) start on new disks from one mirror, each converts its chromosome and
    pushes it without completing the step; the next job, restored from the mirror, writes the store a single run writes
    and converts nothing again."""
    from sv_pgs.run_mirror import push, restore
    from tests.directory_remote import DirectoryRemote

    synthetic, client = workspace
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    run = config.run_directory
    whole = run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="store")
    # Every file but the completion record, whose time differs (its summary is compared).
    tree = lambda root: {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file() and path.name != COMPLETE_FILE}
    expected = tree(run / "store")
    shutil.rmtree(run)
    remote = DirectoryRemote(run.with_name("mirror"))
    run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="samples")
    push(run, remote)
    shutil.rmtree(run)
    shards = []
    for shard, chromosome in enumerate(CHROMOSOMES):
        restore(run, remote)
        summaries = run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="export", store_shard=shard)
        assert list(summaries) == ["samples"] and not (run / "store").exists()
        assert sorted(path.name for path in (run / "store.partial" / "chromosomes").iterdir()) == [f"{chromosome}.json"]
        shards.append(run.rename(run.with_name(f"shard{shard}")))
    events = {path.name.split("_", 1)[1] for path in config.marker_directory.iterdir()}
    assert {f"store_converted-{chromosome}" for chromosome in CHROMOSOMES} | {"store_part-done"} <= events
    for directory in shards:
        push(directory, remote)
    restore(run, remote)
    monkeypatch.setattr(workspace_pipeline, "_convert_chromosome", lambda *arguments: pytest.fail("a mirrored chromosome was converted again"))
    merged = run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="store")
    assert merged["store"] == whole["store"] and tree(run / "store") == expected
    with pytest.raises(ValueError, match="store_shard"):
        run_pipeline(config, _bindings(_Recorder(), client), BUDGET, store_shard=len(CHROMOSOMES))


def test_a_run_restored_from_a_base_mirror_makes_none_of_its_steps_again_and_pushes_none_of_them(workspace, monkeypatch) -> None:
    """A new run whose mirror is empty names another run's mirror as its base (run_mirror.Base): restored from it, the
    driver finds the samples and store steps under its own keys and skips them, and its pushes send neither to its own
    mirror, which names the base instead."""
    from sv_pgs.run_mirror import Base, push, restore
    from tests.directory_remote import DirectoryRemote

    synthetic, client = workspace
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    run = config.run_directory
    whole = run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="store")
    base = Base(DirectoryRemote(run.with_name("base")), "gs://ops/svpgs/base/run", run.with_name("base"))
    push(run, base.remote)
    shutil.rmtree(run)
    shutil.rmtree(config.marker_directory)
    remote = DirectoryRemote(run.with_name("mirror"))
    restore(run, remote, run.with_name("mirror"), bases=[base])
    monkeypatch.setattr(workspace_pipeline, "_convert_chromosome", lambda *arguments: pytest.fail("the base's store was converted again"))
    again = run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="store")
    assert again["store"] == whole["store"]
    events = {path.name.split("_", 1)[1] for path in config.marker_directory.iterdir()}
    assert {"samples_skipped", "store_skipped"} <= events and not any(event.endswith("_started") for event in events)
    push(run, remote, bases=[base])
    assert sorted(path.relative_to(run.with_name("mirror")).as_posix() for path in run.with_name("mirror").rglob("*") if path.is_file()) == [
        ".bases/ops/svpgs/base/run"
    ]


def test_each_arm_can_be_fitted_by_its_own_run(fitting) -> None:
    """A run given fit_arms fits only those and leaves the fit step to the run that finds every arm on disk."""
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    partial = config.run_directory / "fit.partial" / "models"
    first = _Recorder()
    summaries = run_pipeline(config, _bindings(first, client), BUDGET, through="fit", fit_arms=("with_sv",))
    assert "fit" not in summaries and len(first.fit_calls) == 1
    assert (partial / "with_sv").is_dir() and not (partial / "snv_indel").exists()
    assert any(path.name.endswith("_fit_part-done") for path in config.marker_directory.iterdir())
    second = _Recorder()
    summaries = run_pipeline(config, _bindings(second, client), BUDGET, through="fit", fit_arms=("snv_indel",))
    assert "fit" in summaries and len(second.fit_calls) == 1
    # The snv_indel arm leaves every structural record out; the with_sv arm fitted some.
    assert np.isinf(second.fit_calls[0].log_variance_offset).sum() > np.isinf(first.fit_calls[0].log_variance_offset).sum()
    assert set(summaries["fit"]["arms"]) == set(ARMS)
    with pytest.raises(ValueError, match="fit_arms"):
        run_pipeline(config, _bindings(_Recorder(), client), BUDGET, fit_arms=("all",))


def test_both_arms_plan_with_the_same_memory_on_any_machine(fitting) -> None:
    """A fit plans with the config's memory and not with what its machine has free, its record names it, and another
    number is another fit. Without one, or with less free than it names, no fit starts."""
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    first, second = _Recorder(), _Recorder()
    larger = dataclasses.replace(BUDGET, host_bytes=1 << 34)
    for lacking, error, message in (
        (dataclasses.replace(config, fit_memory_gb=None), ValueError, "sets no fit_memory_gb"),
        (dataclasses.replace(config, fit_memory_gb=(1.0, 0.5)), MemoryError, "more than is free here"),
    ):
        with pytest.raises(error, match=message):
            run_pipeline(lacking, _bindings(first, client), BUDGET, through="fit", fit_arms=("with_sv",))
        assert not first.fit_calls
    run_pipeline(config, _bindings(first, client), BUDGET, through="fit", fit_arms=("with_sv",))
    summaries = run_pipeline(config, _bindings(second, client), larger, through="fit", fit_arms=("snv_indel",))
    (one,), (other,) = first.fit_calls, second.fit_calls
    assert one.budget == other.budget and one.budget.host_bytes == 500_000_000
    assert json.loads((config.run_directory / "fit" / COMPLETE_FILE).read_text())["summary"]["memory_gb"] == [0.5, 0.5] == list(summaries["fit"]["memory_gb"])
    two_cards = dataclasses.replace(larger, device_kind="cuda", device_ids=(0, 1), device_names=("a", "b"), device_bytes=(39 * 10**9, 40 * 10**9),
                                    device_compute_capabilities=((8, 0), (8, 0)))
    assert workspace_pipeline.fit_budget(config, two_cards).device_bytes == (500_000_000, 500_000_000)
    step = next(step for step in workspace_pipeline._STEPS if step.name == "fit")
    assert step.inputs(config) != step.inputs(dataclasses.replace(config, fit_memory_gb=(0.5, 0.4)))


def test_a_marker_that_cannot_be_written_does_not_stop_the_run(workspace, monkeypatch) -> None:
    """Markers are status signals: on the bucket mount, fan-out tasks touching one name in one second raised Stale file
    handle, which must not end the step."""
    synthetic, client = workspace
    config = WorkspaceConfig.from_mapping(synthetic.raw)

    def stale(self, *arguments, **keywords):
        raise OSError(116, "Stale file handle")

    monkeypatch.setattr(Path, "touch", stale)
    summaries = run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="samples")
    assert list(summaries) == ["samples"] and (config.run_directory / "samples" / COMPLETE_FILE).is_file()


def test_the_code_moments_split_over_threads_are_the_exact_moments_of_each_group_s_columns(fitting) -> None:
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="store")
    with DosageStore.open(config.run_directory / "store" / "store") as store:
        codes = store.read_codes(0, store.n_variants).astype(np.int64)
        columns = np.arange(1, store.n_samples, 2)
        groups = np.arange(columns.shape[0]) % 3
        for threads in (1, 3, 64):
            counts, sums, squares = workspace_pipeline._group_code_moments(store, columns, groups, 4, dataclasses.replace(BUDGET, cpu_threads=threads))
            assert counts.tolist() == [int((groups == group).sum()) for group in range(4)]
            for group in range(4):
                values = codes[:, columns[groups == group]]
                assert np.array_equal(sums[:, group], values.sum(axis=1)) and np.array_equal(squares[:, group], (values * values).sum(axis=1))


def test_popped_records_without_info_cm_take_their_genetic_positions_from_the_genetic_map(workspace) -> None:
    """AoU's popped batches declare INFO/CM but carry it on no record: the store interpolates every record's genetic
    position from genetic_map and says so, and stops naming genetic_map where it is null."""
    synthetic, client = workspace
    for label, batches in HALVES:
        for batch, _width in batches:
            for chromosome in CHROMOSOMES:
                path = synthetic.root / label / f"{chromosome}.{batch}.vcf"
                path.write_text(re.sub(r";CM=[0-9.]+", "", path.read_text()))
    with pytest.raises(ValueError, match=r"chr21: the batches' records lack INFO/CM.*genetic_map"):
        run_pipeline(WorkspaceConfig.from_mapping(synthetic.raw), _bindings(_Recorder(), client), BUDGET, through="store")
    (synthetic.root / "maps").mkdir()
    for chromosome in CHROMOSOMES:
        (synthetic.root / "maps" / f"plink.{chromosome}.GRCh38.map").write_text(f"{chromosome} . 0.0 1\n{chromosome} . 20.0 10001\n")
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "genetic_map": str(synthetic.root / "maps" / "plink.{chromosome}.GRCh38.map")})
    summaries = run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="store")
    assert summaries["store"]["genetic_position"] == {
        chromosome: f"genetic_map plink.{chromosome}.GRCh38.map, as INFO/CM is on 0 of {len(RECORDS)} records" for chromosome in CHROMOSOMES
    }
    with DosageStore.open(config.run_directory / "store" / "store") as store:
        np.testing.assert_allclose(store.variant_table.genetic_position_cm, [0.002 * (position - 1) for position, *_rest in RECORDS] * len(CHROMOSOMES))


def _strata(identifiers, carried, totals) -> StrataSites:
    count = len(identifiers)
    zeros = np.zeros(count, dtype=np.int64)
    return StrataSites(zeros, tuple(identifiers), zeros.astype(np.uint64), zeros, zeros, np.array(carried), np.array(totals), zeros.astype(float), None, "", "")


def test_path_counts_count_only_the_first_kept_paths_and_check_the_sidecar() -> None:
    bubble = [frozenset({"x"})] + [frozenset({"y"})] * 10 + [frozenset({"x", "y"})]
    counts = path_counts(_strata(["x", "y", "z"], [2, 11, 1], [12, 12, 1]), [bubble])
    assert counts.kept.tolist() == [10, 10, 1] and counts.carrying.tolist() == [1, 9, 1] and counts.bubble.tolist() == [0, 0, -1]
    with pytest.raises(ValueError, match="sidecar says"):
        path_counts(_strata(["x"], [3], [12]), [bubble])
    with pytest.raises(ValueError, match="no bubble.split path"):
        path_counts(_strata(["w"], [1], [2]), [bubble])


def test_a_row_that_does_not_fill_its_table_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    table = output_tables.QUARANTINED
    whole = table.row("height", "with_sv: FLAT")
    for row in (whole[:-1], (*whole, "")):
        with pytest.raises(ValueError, match="its row 2 has"):
            output_tables.write_table(tmp_path / table.name, [whole, row])
        assert not (tmp_path / table.name).exists()
    output_tables.write_table(tmp_path / table.name, [whole])
    assert output_tables.read_table(tmp_path / table.name)


def test_export_refuses_a_count_of_one_to_twenty(tmp_path: Path) -> None:
    table = tmp_path / "accuracy.tsv"
    table.write_text("trait\tcell\tlevel\tn\tmetric\tvalue\nldl\tfold\t0\t25\tr2\t0.1\nldl\thalf\tlong_read\t1-20 (suppressed)\t\t\n")
    check_exportable(table)
    table.write_text("trait\tcell\tlevel\tn\tmetric\tvalue\nldl\thalf\tlong_read\t7\tr2\t0.3\n")
    with pytest.raises(ValueError, match="below 21"):
        check_exportable(table)
    # A disease cell's case count is a participant count too.
    table.write_text("trait\tarm\tcell\tlevel\tn\tcases\tmetric\tvalue\naf\twith_sv\tall\tall\t400\t12\tauc\t0.7\n")
    with pytest.raises(ValueError, match="below 21"):
        check_exportable(table)


def test_a_case_count_is_shown_only_where_neither_it_nor_the_controls_it_implies_is_one_to_twenty() -> None:
    assert output_tables.cases_text(400, 30) == "30" and output_tables.cases_text(400, 0) == "0"
    # 25 cases of 30 imply 5 controls; 400 rows with 390 cases imply 10.
    assert output_tables.cases_text(30, 25) == "suppressed" and output_tables.cases_text(400, 390) == "suppressed"
    assert output_tables.cases_text(400, 12) == "suppressed" and output_tables.cases_text(50, None) == ""
    assert not output_tables.values_shown(30, 25) and output_tables.values_shown(60, 30) and output_tables.values_shown(21, None)


def test_a_long_read_row_takes_the_reference_half_so_the_indicators_differ() -> None:
    assert pipeline_half_levels(["B", "A", "long_read"], ["imputed", "imputed", "long_read"]) == ("B", "A", "A")


def test_the_config_names_every_key_and_canonical_phenotypes(workspace) -> None:
    synthetic, _client = workspace
    with pytest.raises(ValueError, match="every key is required"):
        WorkspaceConfig.from_mapping({key: value for key, value in synthetic.raw.items() if key != "truth_calls"})
    # A missing gene_annotation says which public file to point it at.
    with pytest.raises(ValueError, match=r"gencode\.v38\.basic\.annotation\.gtf\.gz"):
        WorkspaceConfig.from_mapping({key: value for key, value in synthetic.raw.items() if key != "gene_annotation"})
    with pytest.raises(ValueError, match="reference panel"):
        WorkspaceConfig.from_mapping({key: value for key, value in synthetic.raw.items() if key != "imputation_reference_ids"})
    # The reference list is read only for the truth calls' calibration pairs.
    with pytest.raises(ValueError, match="imputation_reference_ids"):
        WorkspaceConfig.from_mapping({**synthetic.raw, "truth_calls": None})
    with pytest.raises(ValueError, match="canonical name"):
        WorkspaceConfig.from_mapping({**synthetic.raw, "diseases": ["afib"]})


LAUNCHER = Path(__file__).resolve().parents[1] / "launcher" / "workspace"


def _filled(text: str) -> str:
    """A template with its numeric placeholders set to 1, the two half labels to A and B, and every other
    placeholder to its own name in lower case."""
    for name, value in (("FOLD_SEED", "1"), ("MAX_RETRIES", "1"), ("GPU_COUNT", "1"), ("RUN_DISK_GB", "1"), ("TASK_COUNT", "1"), ("STORE_SHARDS", ""), ("FIT_HOST_GB", "1"), ("FIT_CARD_GB", "1"), ("HALF_A_LABEL", "A"), ("HALF_B_LABEL", "B")):
        text = text.replace("${" + name + "}", value)
    return re.sub(r"\$\{([A-Z_]+)\}", lambda match: match.group(1).lower(), text)


def test_the_launcher_templates_parse_and_name_the_preregistered_panel() -> None:
    raw = json.loads(_filled((LAUNCHER / "run_config.template.json").read_text()))
    config = WorkspaceConfig.from_mapping(raw)
    # The study's panel is its diseases; the quantitative traits are left out of the template to keep the fit in budget.
    assert (len(config.diseases), len(config.traits), config.fold_count) == (15, 0, 5) and config.truth_calls is None
    # The direct channel reads the CDR's GATK-SV call set, one VCF per chromosome.
    assert config.direct_sv is not None and config.direct_sv.gatksv_calls == (
        "/mnt/disks/cdr/wgs/short_read/structural_variants/vcf/full/AoU_srWGS_SV.v8.{chromosome}.vcf.gz"
    )
    # Every catalogued disease of the panel, in the catalogue's order (the study abstract's five first, hypertension
    # leading); Alzheimer's disease, catalogued next for the APOE locus's regional run, and the wide screen's diseases
    # after it are not part of it.
    assert config.diseases == tuple(definition.canonical_name for definition in DISEASE_DEFINITIONS[:15])
    assert DISEASE_DEFINITIONS[15].canonical_name == "alzheimers_disease"
    for job in ("job_store.json.template", "job_fit.json.template"):
        network = json.loads(_filled((LAUNCHER / job).read_text()))["allocationPolicy"]["network"]["networkInterfaces"][0]
        assert network["noExternalIpAddress"] is True


def test_the_launcher_sends_nothing_outside_the_workspace() -> None:
    text = "\n".join(path.read_text().lower() for path in LAUNCHER.iterdir() if path.is_file())
    # The service account's "email" key names an identity inside the workspace; it sends nothing.
    assert not re.search(r"https?://|curl|wget|webhook|notif|sendmail|smtp|\bmail\b|slack|pubsub|scp |rsync", text)


def test_a_record_spanning_several_repeats_chains_no_unsplittable_group_past_the_block_cap() -> None:
    """Three repeats of 40 TR indels each with SNVs between them, and one long deletion over all three: the deletion
    is inside no repeat (``tr_loci``), so it is a deletion, not a TR, and bridges nothing; each locus groups its TR
    records alone, and every unsplittable group fits a block cap of one repeat's records. Merging bridged intervals
    and grouping every record of a locus chained the public chr22 panel sites into a 34,180-record group."""
    repeats = (np.array([1_000, 3_000, 5_000]), np.array([1_200, 3_200, 5_200]))
    tr_positions = np.concatenate([start + 5 + 4 * np.arange(40) for start in repeats[0]])
    snv_positions = np.arange(1_500, 5_000, 500)
    positions = np.sort(np.concatenate([tr_positions, snv_positions, [900]]))
    is_tr = np.isin(positions, tr_positions)
    deletion = positions == 900
    core_starts = positions - 1
    core_ends = np.where(deletion, 5_500, core_starts + np.where(is_tr, 2, 1))
    changes = np.where(is_tr, -2, np.where(deletion, -4_600, 0))
    loci = tr_loci(*repeats, core_starts, core_ends, changes)
    assert loci.record_locus[deletion][0] == np.iinfo(np.uint32).max
    code = {variant_class: index for index, variant_class in enumerate(VARIANT_CLASSES)}
    classes = np.where(is_tr, code[VariantClass.STR_VNTR_REPEAT], np.where(deletion, code[VariantClass.DELETION], code[VariantClass.SNV]))
    group_first = store_group_first(np.full(positions.shape[0], -1), positions, classes, loci.record_locus)
    validate_cut_allowed(cut_allowed_from_groups(group_first), 40)
    assert np.unique(group_first[is_tr]).shape[0] == 3


def test_the_genetic_variance_decomposition_is_beta_sigma_beta_under_ld() -> None:
    """On synthetic genotypes where each structural column tags a small one, the decomposition of the scores' variance
    is beta' Sigma beta split by part, and the per-record sum of squared effects (no LD) is not the variance."""
    rng = np.random.default_rng(11)
    small = rng.binomial(2, 0.3, (4000, 6)).astype(np.float64)
    structural = np.clip(small[:, :2] + rng.binomial(1, 0.1, (4000, 2)), 0.0, 2.0)
    genotypes = np.column_stack([structural, small])
    standardized = (genotypes - genotypes.mean(axis=0)) / genotypes.std(axis=0)
    covariance = np.cov(standardized, rowvar=False, bias=True)
    whole = np.array([0.4, -0.3, 0.5, 0.2, -0.1, 0.3, 0.2, -0.4])
    in_part = np.arange(whole.shape[0]) < 2
    part, rest = np.where(in_part, whole, 0.0), np.where(in_part, 0.0, whole)
    result = workspace_pipeline.genetic_variance_decomposition(standardized @ whole, standardized @ part)
    assert result["total_variance"] == pytest.approx(whole @ covariance @ whole)
    assert result["structural_variance"] == pytest.approx(part @ covariance @ part)
    assert result["small_variance"] == pytest.approx(rest @ covariance @ rest)
    assert result["covariance_term"] == pytest.approx(2.0 * part @ covariance @ rest)
    assert result["structural_share"] == pytest.approx(part @ covariance @ whole / (whole @ covariance @ whole))
    assert result["total_variance"] == pytest.approx(result["structural_variance"] + result["small_variance"] + result["covariance_term"])
    # The structural columns' LD with the small ones moves the share away from their sum of squared effects.
    assert abs(result["covariance_term"]) > 0.1 * result["total_variance"]
    assert result["structural_share"] != pytest.approx(np.sum(part**2) / np.sum(whole**2), rel=0.05)
    assert np.isnan(workspace_pipeline.genetic_variance_decomposition(np.ones(30), np.ones(30))["structural_share"])


def test_scoring_holds_at_most_a_quarter_of_the_host_in_saved_models_per_store_read() -> None:
    # A quarter of 80 bytes is 20: two 10-byte models share a read; a model past the quarter is read alone.
    assert workspace_pipeline.score_batches([10, 10, 10], 80) == [range(0, 2), range(2, 3)]
    assert workspace_pipeline.score_batches([30, 5, 5], 80) == [range(0, 1), range(1, 3)]
    assert workspace_pipeline.score_batches([], 80) == []
    with pytest.raises(MemoryError, match="before it is loaded"):
        workspace_pipeline.score_batches([5], 1)


def test_the_simpler_prior_reaches_every_fit_call(fitting):
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping({**synthetic.raw, 'annotated_prior': False})
    recorder = _Recorder()
    run_pipeline(config, _bindings(recorder, client), BUDGET, through='fit')
    assert recorder.fit_calls and all(not call.annotated_prior for call in recorder.fit_calls)


def test_warm_start_models_key_the_fit_and_seed_it_only_where_a_saved_model_matches(fitting):
    """``warm_start_models`` is a list of saved-model patterns, in the fit step's key: a run given them after its fit
    completed stops, and fits again only where told to (a start elsewhere can end at another mode). A request is seeded
    only where a pattern finds a saved model (``test_warm_seeds`` fits from real ones); a run without them keeps its fit
    key as it was."""
    synthetic, client = fitting
    for wrong in ("fit/models/{arm}/{trait}", [""], [7]):
        with pytest.raises(ValueError, match="warm_start_models"):
            WorkspaceConfig.from_mapping({**synthetic.raw, "warm_start_models": wrong})
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    assert config.warm_start_models == ()
    steps = {step.name: step for step in workspace_pipeline._STEPS}
    assert all(not isinstance(value, tuple) or value[:1] != ("warm_start_models",) for value in steps["fit"].inputs(config))
    recorder = _Recorder()
    run_pipeline(config, _bindings(recorder, client), BUDGET, through="fit")
    assert recorder.fit_calls and all(getattr(call, "seeds", None) is None for call in recorder.fit_calls)
    pattern = str(config.run_directory.parent / "earlier" / "fit" / "models" / "{arm}" / "{trait}")
    seeded = WorkspaceConfig.from_mapping({**synthetic.raw, "warm_start_models": [pattern]})
    assert seeded.warm_start_models == (pattern,) and steps["fit"].inputs(seeded) != steps["fit"].inputs(config)
    assert all(steps[name].inputs(seeded) == steps[name].inputs(config) for name in STEP_NAMES[:STEP_NAMES.index("fit")])
    again = _Recorder()
    with pytest.raises(RuntimeError, match="holds a finished fit.*the fit step.*--refit"):
        run_pipeline(seeded, _bindings(again, client), BUDGET, through="fit")
    assert not again.fit_calls and (config.run_directory / "fit/_COMPLETE.json").is_file()
    run_pipeline(seeded, _bindings(again, client), BUDGET, through="fit", refit=True)
    assert again.fit_calls and all(getattr(call, "seeds", None) is None for call in again.fit_calls)
    assert any(path.name.startswith("fit.superseded-") for path in config.run_directory.iterdir())


def test_mode_orders_make_every_fit_s_mode_search_the_seeded_one_and_key_the_fit(fitting):
    """``mode_orders`` makes every fit's mode search the seeded one (``full_data_fit._mode_mixture``), alike in both
    arms, and ``mode_seed_models`` (which needs it) names the saved models that start it; both are in the fit step's
    key and no earlier step's, and a run without them keeps its fit key. A pattern that finds no saved model leaves
    each model's mode seeds empty, so its search is the main fixed point, the ridge start and the orders
    (``test_warm_seeds`` searches from real ones)."""
    synthetic, client = fitting
    pattern = "/nowhere/{arm}/{trait}"
    for wrong, match in (
        ({"mode_orders": -1}, "mode_orders"), ({"mode_orders": True}, "mode_orders"), ({"mode_orders": 65}, "mode_orders"),
        ({"mode_seed_models": [pattern]}, "mode_seed_models needs mode_orders"), ({"mode_seed_models": pattern, "mode_orders": 0}, "mode_seed_models"),
    ):
        with pytest.raises(ValueError, match=match):
            WorkspaceConfig.from_mapping({**synthetic.raw, **wrong})
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    assert config.mode_seed_models == () and config.mode_orders is None
    steps = {step.name: step for step in workspace_pipeline._STEPS}
    assert all(not isinstance(value, tuple) or value[:1] != ("mode_search",) for value in steps["fit"].inputs(config))
    short = WorkspaceConfig.from_mapping({**synthetic.raw, "mode_orders": 0})
    seeded = WorkspaceConfig.from_mapping({**synthetic.raw, "mode_orders": 2, "mode_seed_models": [pattern]})
    assert seeded.mode_seed_models == (pattern,) and seeded.mode_orders == 2
    recorder = _Recorder()
    run_pipeline(seeded, _bindings(recorder, client), BUDGET, through="fit")
    assert recorder.fit_calls and all(
        call.mode_orders == 2 and call.mode_seeds == ((),) * len(call.model_names) for call in recorder.fit_calls
    )
    keys = [steps["fit"].inputs(entry) for entry in (config, short, seeded)]
    assert len({repr(key) for key in keys}) == 3
    assert all(steps[name].inputs(seeded) == steps[name].inputs(config) for name in STEP_NAMES[:STEP_NAMES.index("fit")])


def test_frozen_probability_calibration_uses_only_reserved_development_families(fitting):
    from sv_pgs.probability_calibration import FrozenCalibration
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping({**synthetic.raw, 'calibration_fraction': .3, 'annotated_prior': False})
    recorder = _Recorder()
    run_pipeline(config, _bindings(recorder, client), BUDGET, through='score')
    assert all(not call.annotated_prior for call in recorder.fit_calls)
    cohort = np.load(config.run_directory / 'cohort' / 'cohort.npz')
    predictions = np.load(config.run_directory / 'score' / 'predictions.npz')
    records = json.loads((config.run_directory / 'score' / 'calibrators.json').read_text())
    names = json.loads((config.run_directory / 'cohort' / 'cohort.json').read_text())['model_names']
    assert records
    assert not np.any(cohort['calibration'] & (cohort['training'] | cohort['held_out']))
    for entry in records:
        model = names.index(entry['model'])
        arm = ARMS.index(entry['arm'])
        rows = cohort['calibration'][:, model]
        trait = cohort['model_traits'][model]
        assert not set(cohort['families'][rows]) & set(cohort['families'][cohort['training'][:, model]])
        frozen = FrozenCalibration.fit(predictions['linear_predictor'][arm, rows, model], cohort['targets'][rows, trait])
        np.testing.assert_allclose([entry['intercept'], entry['slope']], [frozen.intercept, frozen.slope])
        np.testing.assert_allclose(predictions['calibrated_logits'][arm, :, model], frozen.logits(predictions['linear_predictor'][arm, :, model]))


def test_a_model_whose_reserved_family_holds_one_class_has_no_probabilities_and_the_run_goes_on(fitting):
    synthetic, client = fitting
    # A fraction this small reserves one family for each disease model.
    config = WorkspaceConfig.from_mapping({**synthetic.raw, 'calibration_fraction': .001})
    summaries = run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through='report')
    cohort = np.load(config.run_directory / 'cohort' / 'cohort.npz')
    names = json.loads((config.run_directory / 'cohort' / 'cohort.json').read_text())['model_names']
    one_class = {
        name for model, name in enumerate(names)
        if cohort['calibration'][:, model].any() and np.unique(cohort['targets'][cohort['calibration'][:, model], cohort['model_traits'][model]]).size == 1
    }
    uncalibrated = summaries['score']['uncalibrated']
    assert one_class and one_class <= set(uncalibrated)
    logits = np.load(config.run_directory / 'score' / 'predictions.npz')['calibrated_logits']
    calibrated = {(entry['arm'], entry['model']) for entry in json.loads((config.run_directory / 'score' / 'calibrators.json').read_text())}
    for arm_index, arm in enumerate(ARMS):
        for model, name in enumerate(names):
            assert np.isfinite(logits[arm_index, :, model]).all() == ((arm, name) in calibrated)
            assert not ((arm, name) in calibrated and arm in uncalibrated.get(name, []))


def test_two_diseases_with_the_same_eligible_rows_reserve_the_same_families_and_are_fitted_together() -> None:
    from sv_pgs.stage2_wiring import model_groups

    generator = np.random.default_rng(5)
    rows, fold_count, diseases = 240, 2, 3
    families = generator.integers(0, 80, size=rows)
    folds = families % fold_count
    # The third disease observes fewer people than the other two.
    observed = np.ones((rows, diseases), dtype=bool)
    observed[families < 10, 2] = False
    model_traits = np.repeat(np.arange(diseases), fold_count + 1)
    model_folds = np.tile(np.arange(fold_count + 1), diseases)
    training = observed[:, model_traits] & (folds[:, None] != model_folds[None, :])
    calibration = workspace_pipeline.development_calibration(training, model_traits, model_folds, diseases, families, 0.2, 7)
    assert np.all(calibration.any(axis=0)) and not np.any(calibration & ~training)
    for fold in range(fold_count + 1):
        np.testing.assert_array_equal(calibration[:, fold], calibration[:, fold_count + 1 + fold])
    groups = model_groups(np.arange(rows), np.ones((model_traits.shape[0], 1), dtype=bool), training & ~calibration, (TraitType.QUANTITATIVE,) * model_traits.shape[0])
    assert [group.tolist() for group in groups] == [[0, 3], [1, 4], [2, 5], [6], [7], [8]]


def test_a_single_split_fits_one_model_per_trait_and_reports_its_test_fold_alone(fitting) -> None:
    """cross_fit false: each trait's one model trains on every fold but the test fold (fold 0 without a panel), is
    scored on that fold alone, and is the model the effects step reads; the report's cells hold the test fold only."""
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "cross_fit": False, "panel": None})
    assert config.model_folds() == (0,)
    run_pipeline(config, _bindings(_Recorder(), client), BUDGET)
    run = config.run_directory
    cohort = np.load(run / "cohort" / "cohort.npz")
    design = json.loads((run / "cohort" / "cohort.json").read_text())
    traits = len(design["trait_names"])
    assert cohort["model_traits"].tolist() == list(range(traits)) and cohort["model_folds"].tolist() == [0] * traits
    assert design["model_names"] == [f"{name}/fold0" for name in design["trait_names"]]
    observed = np.isfinite(cohort["targets"])
    np.testing.assert_array_equal(cohort["held_out"], observed & (cohort["folds"] == 0)[:, None])
    assert not np.any(cohort["training"] & (cohort["folds"] == 0)[:, None])
    with (run / "report" / "accuracy.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert {row["level"] for row in rows if row["cell"] == "fold"} == {"0"}
    assert all(row["value"] != "nan" for row in rows if row["cell"] == "all" and row["value"])
    # A baseline's held-out scores placed in the run make the report again with the baseline beside both arms, on the
    # same people and covariates; nothing upstream is redone, and every table the report lists passes the export check.
    loaded = workspace_pipeline._read_cohort(workspace_pipeline._Run(config, _bindings(_Recorder(), client), BUDGET, {}))
    genetic = np.load(run / "score" / "predictions.npz")["held_out_genetic"]
    noise = np.random.default_rng(3).normal(size=genetic.shape[1])
    (run / workspace_pipeline.BASELINE_DIRECTORY).mkdir()
    workspace_pipeline.write_baseline_scores(
        run / workspace_pipeline.BASELINE_DIRECTORY / "ldpred2_auto.npz", loaded,
        {name: genetic[0, :, trait] + noise for trait, name in enumerate(loaded.trait_names)},
    )
    scored = _completed_at(run, "score")
    recorder = _Recorder()
    summaries = run_pipeline(config, _bindings(recorder, client), BUDGET)
    assert not recorder.fit_calls and _completed_at(run, "score") == scored and summaries["report"]["baselines"] == ["ldpred2_auto"]
    assert summaries["report"]["baselines_refused"] == {} and summaries["report"]["baselines_incomplete"] == []
    partial = pd.read_csv(run / "report" / "partial_r2.tsv", sep="\t", dtype=str, keep_default_na=False)
    stacks = {"ldpred2_auto+with_sv", "ldpred2_auto+structural"}
    assert set(partial["method"]) == {*ARMS, "ldpred2_auto", *stacks} and set(partial["cell"]) == {"all", "ancestry"}
    paired = pd.read_csv(run / "report" / "paired_differences.tsv", sep="\t", dtype=str, keep_default_na=False)
    assert set(zip(paired["candidate"], paired["baseline"])) == {
        ("with_sv", "snv_indel"), ("with_sv", "ldpred2_auto"), ("snv_indel", "ldpred2_auto"), *((stack, "ldpred2_auto") for stack in stacks),
    }
    # The stacks' weights are cross-fitted within the test fold: each stack is finite wherever the baseline is read.
    shown = partial[(partial["cell"] == "all") & (partial["partial_r2"] != "")]
    assert set(shown.groupby("trait")["method"].apply(frozenset)) <= {frozenset({*ARMS, "ldpred2_auto", *stacks})}
    assert summaries["report"]["files"] == [
        "accuracy.tsv", "comparison.tsv", "quarantined.tsv", "uncertified.tsv", "partial_r2.tsv", "paired_differences.tsv", "meta_analysis.tsv",
        "trait_covariance.tsv", "heterogeneity.tsv",
    ]
    for name in summaries["report"]["files"]:
        check_exportable(run / "report" / name)
    # The cross-fitting default keeps its cohort key, so its runs are not redone.
    assert WorkspaceConfig.from_mapping(synthetic.raw).cross_fit and WorkspaceConfig.from_mapping(synthetic.raw).model_folds() == (0, 1, 2)


def test_fit_keeps_listed_substitutions_and_every_structural_record(tmp_path: Path, workspace) -> None:
    # (chromosome, POS, ID, REF length, ALT length, SVLEN): a listed A/G site's A>G (kept) and A>T (other alleles),
    # an rsID substitution at a listed position (kept on position), an unlisted substitution, an indel at a listed
    # position, a substitution listed on the other strand (kept), and an unlisted structural record (kept).
    records = (
        (2, 100, "chr2:100:A:G", 1, 1, 0.0), (2, 100, "chr2:100:A:T", 1, 1, 0.0), (2, 200, "rs7", 1, 1, 0.0), (2, 300, "chr2:300:C:T", 1, 1, 0.0),
        (2, 400, "chr2:400:AT:A", 2, 1, 1.0), (5, 100, "chr5:100:G:A", 1, 1, 0.0), (5, 150, "sv1", 1, 1, 5000.0),
    )
    chromosome, position, ids, ref_length, alt_length, sv_length = zip(*records)
    count = len(records)
    table = VariantTable(
        chromosome=np.array(chromosome, dtype=np.int8), position=np.array(position, dtype=np.int64), genetic_position_cm=np.zeros(count),
        ref_length=np.array(ref_length, dtype=np.int32), alt_length=np.array(alt_length, dtype=np.int32),
        variant_class=np.full(count, VARIANT_CLASSES.index(VariantClass.SNV), dtype=np.uint8), codes_per_unit=np.full(count, 254, dtype=np.uint8),
        value_origin=np.zeros(count, dtype=np.int64), group_first=np.arange(count, dtype=np.int64), sum_code=np.full(count, 254 * 40, dtype=np.uint64),
        sum_code2=np.zeros(count, dtype=np.uint64), annotations={"sv_length": np.array(sv_length)}, annotation_legends={},
        id_bytes=np.frombuffer("".join(ids).encode(), dtype=np.uint8), id_offsets=np.concatenate([[0], np.cumsum([len(name) for name in ids])]).astype(np.int64),
    )
    sites = tmp_path / "sites.tsv"
    sites.write_text("chromosome\tposition\tallele_a\tallele_b\n2\t100\tA\tG\n2\t200\tC\tT\n2\t400\tA\tT\n5\t100\tC\tT\n")
    log_reliability = np.log(np.linspace(0.9, 0.6, count))
    kept = fit_filtered(table, 100, log_reliability, 0.0, 0.0, sites)
    assert np.isfinite(kept).tolist() == [True, False, True, False, False, True, True]
    np.testing.assert_array_equal(kept[np.isfinite(kept)], log_reliability[[0, 2, 5, 6]])
    np.testing.assert_array_equal(fit_filtered(table, 100, log_reliability, 0.0, 0.0), log_reliability)
    synthetic, _client = workspace
    assert WorkspaceConfig.from_mapping({**synthetic.raw, "fit_variant_sites": str(sites)}).fit_variant_sites == str(sites)
    assert WorkspaceConfig.from_mapping(synthetic.raw).fit_variant_sites is None
    with pytest.raises(ValueError, match="fit_variant_sites"):
        WorkspaceConfig.from_mapping({**synthetic.raw, "fit_variant_sites": 7})


def test_the_steps_name_their_input_files_by_the_same_values_when_read_together(tmp_path: Path, monkeypatch, capsys) -> None:
    """The samples, store and direct_sv keys name each input file as one file at a time did, in the config's order: the
    keys of steps a finished run holds must not move when their files are read on several threads."""
    synthetic = _write_inputs(tmp_path / "inputs")
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "direct_sv": {"gatksv_calls": synthetic.gatksv_pattern}})

    def whole(path) -> str:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def fingerprint(path) -> tuple[int, str]:
        return Path(path).stat().st_size, whole(path)

    chromosomes = config.chromosomes
    assert workspace_pipeline._samples_inputs(config) == {
        "chromosomes": chromosomes,
        "halves": [(half.label, half.batches, [fingerprint(half.path(chromosome, batch)) for chromosome in chromosomes for batch in half.batches]) for half in config.imputed_halves],
        "truth": [fingerprint(config.truth_path(chromosome)) for chromosome in chromosomes],
        "imputation_reference_ids": whole(config.imputation_reference_ids),
        "crosswalk": (whole(config.crosswalk), config.crosswalk_columns),
        "ancestry": whole(config.ancestry),
        "relatedness": (whole(config.relatedness), config.relatedness_columns),
        "folds": (config.fold_count, config.seed),
    }
    assert workspace_pipeline._samples_inputs(dataclasses.replace(config, imputation_reference_ids=None))["imputation_reference_ids"] is None
    monkeypatch.setattr(workspace_pipeline, "_store_sample_layout", lambda _config: "the samples step's layout")
    assert workspace_pipeline._store_inputs(config) == {
        "input": "popped",
        "genome_build": config.genome_build,
        "chromosomes": chromosomes,
        "halves": [(half.label, half.batches, [fingerprint(half.path(chromosome, batch)) for chromosome in chromosomes for batch in half.batches]) for half in config.imputed_halves],
        "truth": [fingerprint(config.truth_path(chromosome)) for chromosome in chromosomes],
        "strata": [whole(workspace_pipeline.strata_manifest(config.popped.strata_directory, chromosome)) for chromosome in chromosomes],
        "bubble_split": [fingerprint(config.popped.bubble_split_path(chromosome)) for chromosome in chromosomes],
        "genetic_map": None,
        "tandem_repeats": whole(config.tandem_repeats),
        "gene_annotation": whole(config.gene_annotation),
        "codec": config.codec,
        "samples": "the samples step's layout",
    }
    paths = [config.direct_sv.gatksv_path(chromosome) for chromosome in chromosomes]
    assert workspace_pipeline._direct_sv_inputs(config) == {
        "gatksv_calls": [(path.name, fingerprint(path)) for path in paths], "codec": config.codec, "genome_build": config.genome_build,
    }
    # Each batch of identities has its timing line: which identity, its files and its slowest file's seconds.
    timed = [line.split("timing: ", 1)[1].split() for line in capsys.readouterr().err.splitlines() if "timing: " in line]
    assert timed and all(fields[2] == "s" and fields[3].startswith("files=") and fields[4].startswith("slowest=") for fields in timed)
    assert timed[0][:1] + timed[0][3:4] == ["bytes_digest", "files=4"]
    assert {fields[0] for fields in timed} == {"bytes_digest", "genotype_file_fingerprint"}
    # Whole 256 KiB pieces, a part piece and no piece at all.
    generator = np.random.default_rng(5)
    for size in (0, 1, 2**18, 3 * 2**18 + 5):
        path = tmp_path / f"bytes_{size}"
        path.write_bytes(generator.integers(0, 256, size, dtype=np.uint8).tobytes())
        assert content_identity.bytes_digest(path) == whole(path)


def test_a_mounted_input_file_is_hashed_from_its_object_and_never_through_the_mount(tmp_path: Path, monkeypatch) -> None:
    """A step key's whole-file digest of a file on a bucket mount is the SHA-256 of the object's bytes at the generation
    its metadata names, the bytes the mount shows, read through the storage API; a gzip-encoded object, which the API
    would decompress, is read through the mount as before."""
    generator = np.random.default_rng(11)
    stored = generator.integers(0, 256, 3 * 2**18 + 5, dtype=np.uint8).tobytes()
    compressed = gzip.compress(b"chr1\t10\t20\tTR\n")
    mount = tmp_path / "mount"
    (mount / "cdr").mkdir(parents=True)
    (mount / "cdr" / "ancestry.tsv").write_bytes(stored)
    (mount / "cdr" / "repeats.bed.gz").write_bytes(compressed)
    objects = {("ops-bucket", "copies/cdr/ancestry.tsv"): (stored, None), ("ops-bucket", "copies/cdr/repeats.bed.gz"): (compressed, "gzip")}
    downloads, mounted = [], []

    def blob(bucket: str, name: str, user_project: str | None):
        if (bucket, name) not in objects:
            return None
        content, encoding = objects[(bucket, name)]

        def download_as_bytes(**options):
            downloads.append((bucket, name, user_project, options))
            return content if encoding is None else gzip.decompress(content)

        return SimpleNamespace(generation=5, size=len(stored), content_encoding=encoding, download_as_bytes=download_as_bytes)

    client = SimpleNamespace(bucket=lambda bucket, user_project=None: SimpleNamespace(get_blob=lambda name: blob(bucket, name, user_project)))
    monkeypatch.setattr(content_identity, "_storage_client", lambda: client)
    monkeypatch.setenv("GOOGLE_PROJECT", "workspace-project")
    monkeypatch.setenv(content_identity.GCS_MOUNTS, json.dumps({str(mount): "gs://ops-bucket/copies"}))
    opened = Path.open

    def recorded(self, *args, **kwargs):
        if self.resolve().is_relative_to(mount.resolve()):
            mounted.append(self.name)
        return opened(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", recorded)
    assert content_identity.bytes_digest(mount / "cdr" / "ancestry.tsv") == hashlib.sha256(stored).hexdigest()
    assert downloads == [("ops-bucket", "copies/cdr/ancestry.tsv", "workspace-project", {"if_generation_match": 5})] and mounted == []
    assert content_identity.bytes_digest(mount / "cdr" / "repeats.bed.gz") == hashlib.sha256(compressed).hexdigest()
    assert len(downloads) == 1 and mounted == ["repeats.bed.gz"]
    # Files off the mounts are read from the disk, as before.
    (tmp_path / "local.tsv").write_bytes(b"local bytes")
    assert content_identity.bytes_digest(tmp_path / "local.tsv") == hashlib.sha256(b"local bytes").hexdigest() and len(downloads) == 1
    with pytest.raises(FileNotFoundError, match="gs://ops-bucket/copies/cdr/absent.tsv"):
        content_identity.bytes_digest(mount / "cdr" / "absent.tsv")
    # A download short of the size the metadata gives is refused.
    objects[("ops-bucket", "copies/cdr/ancestry.tsv")] = (stored[:-1], None)
    with pytest.raises(RuntimeError, match="bytes of its"):
        content_identity.bytes_digest(mount / "cdr" / "ancestry.tsv")


def test_a_group_without_fitted_people_takes_the_moments_of_all() -> None:
    codes, groups = np.array([[0, 2, 4, 6], [1, 1, 1, 3]]), np.array([0, 0, 2, 2])
    counts = np.bincount(groups, minlength=3)
    sums, squares = (np.column_stack([values[:, groups == group].sum(axis=1) for group in range(3)]) for values in (codes, codes**2))
    means, variances = workspace_pipeline._group_moments(counts, sums, squares, 2)
    for group, people in enumerate((groups == 0, np.ones(4, dtype=bool), groups == 2)):
        np.testing.assert_allclose(means[group], (codes[:, people] / 2).mean(axis=1))
        np.testing.assert_allclose(variances[group], (codes[:, people] / 2).var(axis=1))


def test_the_frequency_floor_reads_a_copy_number_by_its_variance() -> None:
    samples = 1000
    # An ALT count and a duplication (mode 2) at one frequency, below and above a floor of 0.01: 16 and 24 heterozygotes.
    # Then a copy number of many states whose highest, one person's 254, leaves one code per copy.
    rare, common = np.repeat([1, 0], [16, 984]), np.repeat([1, 0], [24, 976])
    many = np.concatenate([np.repeat([1, 2, 3, 4], [250, 400, 249, 100]), [254]])
    units = np.array([127, 127, 84, 84, 1])
    codes = np.stack([rare, common, rare + 2, common + 2, many]) * units[:, None]
    classes = [VariantClass.SNV, VariantClass.SNV, *[VariantClass.COPY_NUMBER] * 3]
    count = len(classes)
    table = VariantTable(
        chromosome=np.ones(count, dtype=np.int8), position=np.arange(1, count + 1), genetic_position_cm=np.zeros(count),
        ref_length=np.ones(count, dtype=np.int32), alt_length=np.ones(count, dtype=np.int32),
        variant_class=np.array([VARIANT_CLASSES.index(name) for name in classes], dtype=np.uint8), codes_per_unit=units.astype(np.uint8),
        value_origin=np.array([0, 0, -2, -2, -2]), group_first=np.arange(count, dtype=np.int64), sum_code=codes.sum(axis=1).astype(np.uint64),
        sum_code2=(codes * codes).sum(axis=1).astype(np.uint64), annotations={}, annotation_legends={},
        id_bytes=np.frombuffer(b"abcde", dtype=np.uint8), id_offsets=np.arange(count + 1, dtype=np.int64),
    )
    reliability = np.zeros(count)
    # The duplications are kept exactly where the ALT counts are, and the common copy number of many states is kept.
    assert np.isfinite(fit_filtered(table, samples, reliability, 0.01, 0.0)).tolist() == [False, True, False, True, True]
    # Read as allele frequencies, the mean codes kept the rare duplication and dropped the common copy number.
    mean = codes.mean(axis=1) / 254
    assert mean[2] > 0.6 and mean[4] < 0.01
    assert np.isfinite(fit_filtered(table, samples, reliability, 0.0, 0.0)).all()


def test_a_fit_region_keeps_the_records_in_its_window_of_every_class(workspace, caplog) -> None:
    # (chromosome, POS, ID, REF length, ALT length, SVLEN, class): a substitution, a short deletion and a structural
    # deletion inside chr5:100-200 (its ends included), a substitution before it, after it and at its position on chr2.
    records = (
        (5, 100, "a", 1, 1, 0.0, VariantClass.SNV), (5, 150, "b", 3, 1, 2.0, VariantClass.DELETION), (5, 200, "c", 1, 1, 0.0, VariantClass.DELETION),
        (5, 160, "d", 900, 1, 899.0, VariantClass.DELETION), (5, 99, "e", 1, 1, 0.0, VariantClass.SNV), (5, 201, "f", 1, 1, 0.0, VariantClass.SNV),
        (2, 150, "g", 1, 1, 0.0, VariantClass.SNV),
    )
    chromosome, position, ids, ref_length, alt_length, sv_length, classes = zip(*records)
    count = len(records)
    table = VariantTable(
        chromosome=np.array(chromosome, dtype=np.int8), position=np.array(position, dtype=np.int64), genetic_position_cm=np.zeros(count),
        ref_length=np.array(ref_length, dtype=np.int32), alt_length=np.array(alt_length, dtype=np.int32),
        variant_class=np.array([VARIANT_CLASSES.index(name) for name in classes], dtype=np.uint8), codes_per_unit=np.full(count, 254, dtype=np.uint8),
        value_origin=np.zeros(count, dtype=np.int64), group_first=np.arange(count, dtype=np.int64), sum_code=np.full(count, 254 * 40, dtype=np.uint64),
        sum_code2=np.zeros(count, dtype=np.uint64), annotations={"sv_length": np.array(sv_length)}, annotation_legends={},
        id_bytes=np.frombuffer("".join(ids).encode(), dtype=np.uint8), id_offsets=np.arange(count + 1, dtype=np.int64),
    )
    log_reliability = np.log(np.linspace(0.9, 0.6, count))
    with caplog.at_level("INFO", logger="sv_pgs.workspace_pipeline"):
        kept = fit_filtered(table, 100, log_reliability, 0.0, 0.0, None, (5, 100, 200))
    assert np.isfinite(kept).tolist() == [True, True, True, True, False, False, False]
    np.testing.assert_array_equal(kept[:4], log_reliability[:4])
    # The window's records by class, short and structural apart: the snv_indel arm fits the short ones.
    assert "the fit region chr5:100-200 keeps 2 deletion short, 1 deletion structural, 1 snv short" in caplog.text
    # The floors still apply inside the window.
    assert np.isfinite(fit_filtered(table, 100, log_reliability, 0.0, 0.82, None, (5, 100, 200))).tolist() == [True, True, False, False, False, False, False]
    with pytest.raises(ValueError, match="holds no record"):
        fit_filtered(table, 100, log_reliability, 0.0, 0.0, None, (5, 300, 400))
    synthetic, _client = workspace
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "fit_region": {"chromosome": 22, "start": 1500, "end": 6500}})
    assert config.fit_region == (22, 1500, 6500) and WorkspaceConfig.from_mapping(synthetic.raw).fit_region is None
    # The region is part of the fit step's key, and of no earlier step's.
    steps = {step.name: step for step in workspace_pipeline._STEPS}
    unbounded = WorkspaceConfig.from_mapping(synthetic.raw)
    assert steps["fit"].inputs(config) != steps["fit"].inputs(unbounded)
    assert all(steps[name].inputs(config) == steps[name].inputs(unbounded) for name in ("cohort", "measurement", "direct_sv"))
    for region in (
        {"chromosome": 19, "start": 1, "end": 2}, {"chromosome": 22, "start": 7, "end": 6}, {"chromosome": 22, "start": 0, "end": 6},
        {"chromosome": 22, "start": 1.0, "end": 6}, {"chromosome": True, "start": 1, "end": 6}, {"chromosome": 22, "start": 1}, [22, 1, 6],
        {"chromosome": "chr22", "start": 1, "end": 6},
    ):
        with pytest.raises(ValueError, match="fit_region"):
            WorkspaceConfig.from_mapping({**synthetic.raw, "fit_region": region})


def test_a_regional_alzheimers_run_fits_its_window_suppresses_its_few_cases_and_compares_ldpred2_on_its_people(
    fitting, monkeypatch, tmp_path: Path
) -> None:
    """The APOE run's shape: one disease with few cases (Alzheimer's: cases by their codes, controls 65 and over), a
    single split, both arms fitted on one window's records alone, every report table exportable, then LDpred2 on exactly
    the snv_indel arm's records and the arms and LDpred2 compared on the same held-out people."""
    from benchmarks.bench_real import aou_compare, aou_ldpred2

    synthetic, client = fitting
    region = (22, 1500, 6500)
    raw = {
        **synthetic.raw, "diseases": ["alzheimers_disease"], "traits": [], "cross_fit": False,
        "panel": {"primary_fold": 0, "weights": {"alzheimers_disease": 1.0}}, "fit_region": dict(zip(("chromosome", "start", "end"), region)),
        "export": ["accuracy.tsv", "comparison.tsv", "panel.tsv", "effects_by_class.tsv", "genetic_variance.tsv"],
    }
    config_path = tmp_path / "run_config.json"
    config_path.write_text(json.dumps(raw))
    config = WorkspaceConfig.read(config_path)
    recorder = _Recorder()
    # Saved models with their provenance, so the driver's handoff check recomputes the window's arm offsets.
    bindings = _artifact_bindings(recorder, client)
    run_pipeline(config, bindings, BUDGET)
    run = config.run_directory
    assert json.loads((run / "cohort" / "cohort.json").read_text())["model_names"] == ["alzheimers_disease/fold0"]
    # Each arm fits the window's records alone: snv_indel its short ones, with_sv those and its structural ones.
    snv_indel, with_sv = recorder.fit_calls
    table = snv_indel.store.variant_table
    inside, structural = workspace_pipeline.region_records(table, region), workspace_pipeline.structural_records(table)
    short_fitted, all_fitted = np.isfinite(snv_indel.log_variance_offset), np.isfinite(with_sv.log_variance_offset)
    assert short_fitted.any() and not np.any(short_fitted & ~inside) and not np.any(short_fitted & structural)
    assert not np.any(all_fitted & ~inside) and np.any(all_fitted & structural)
    np.testing.assert_array_equal(all_fitted & ~structural, short_fitted)
    # Every count of 1 to 20 is suppressed in every staged table (the export step refuses any other).
    assert sorted(path.name for path in (run / "export").glob("*.tsv")) == sorted(raw["export"])
    for name in raw["export"]:
        check_exportable(run / "export" / name)

    # LDpred2 reads exactly the snv_indel arm's records and scores exactly the model's held-out people.
    monkeypatch.setattr(aou_ldpred2, "workspace_bindings", lambda: bindings)
    monkeypatch.setattr(aou_compare, "workspace_bindings", lambda: bindings)
    monkeypatch.setattr(aou_ldpred2, "detect_compute_budget", lambda: BUDGET)
    monkeypatch.setattr(aou_compare, "detect_compute_budget", lambda: BUDGET)
    read: list[np.ndarray] = []

    def posterior_effects(train, rows):
        read.append(train.records.copy())
        return train.codes(rows).astype(np.float64).mean(axis=1) / 127.0, np.random.default_rng(3).normal(size=rows.shape[0])

    monkeypatch.setattr(aou_ldpred2.ldpred2_auto_allvar, "posterior_effects", posterior_effects)
    # The synthetic disease's held-out cases are too few to show, which would leave LDpred2 unfitted: fit it anyway here.
    monkeypatch.setattr(aou_ldpred2, "values_shown", lambda count, cases: count > 0)
    scores_path = tmp_path / "ldpred2_held_out.npz"
    assert aou_ldpred2.main(["--config", str(config_path), "--out", str(tmp_path / "ldpred2.jsonl"), "--scores", str(scores_path)]) == 0
    [records] = read
    np.testing.assert_array_equal(records, np.flatnonzero(short_fitted))
    cohort = np.load(run / "cohort" / "cohort.npz")
    with np.load(scores_path) as saved:
        assert saved["research_ids"].tolist() == cohort["research_ids"].tolist() and saved["trait_names"].tolist() == ["alzheimers_disease"]
        # One region, unnamed: the run's own window.
        assert saved["regions"].tolist() == [""] and saved["variants"].tolist() == [records.shape[0]]
        np.testing.assert_array_equal(np.isfinite(saved["held_out_score"][0, :, 0]), cohort["held_out"][:, 0] & np.isfinite(cohort["targets"][:, 0]))
    [line] = (tmp_path / "ldpred2.jsonl").read_text().splitlines()
    assert json.loads(line)["variants"] == records.shape[0]
    compared = tmp_path / "compare.tsv"
    assert aou_compare.main(["--config", str(config_path), "--scores", str(scores_path), "--out", str(compared)]) == 0
    with compared.open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert {row["region"] for row in rows} == {""} and [(row["score"], row["metric"]) for row in rows] == [
        (score, metric) for metric in ("pgs_partial_r2", "pgs_auc") for score in ("snv_indel", "with_sv", "ldpred2", "with_sv - snv_indel", "snv_indel - ldpred2", "with_sv - ldpred2")
    ]
    # The synthetic disease's few held-out cases and controls are never shown, nor any value read on them.
    check_exportable(compared)
    assert all(row["estimate"] == "" for row in rows)


def test_report_cells_hide_the_levels_from_which_a_small_count_would_follow() -> None:
    """Each family of cells partitions the held-out rows, so a level's small count is hidden with the smallest others
    until the hidden ones hold at least MINIMUM_REPORTED_PARTICIPANTS rows, cases and controls."""
    from sv_pgs.workspace_pipeline import _HeldOutCell, _partition_hidden

    # (ancestry, rows, cases) and (half, rows): every level's rows and cases are its first ones.
    ancestry = (("eur", 300, 40), ("afr", 100, 25), ("amr", 30, 10), ("eas", 25, 0))
    total = sum(rows for _level, rows, _cases in ancestry)
    targets = np.zeros(total)
    starts = np.cumsum([0] + [rows for _level, rows, _cases in ancestry])
    members = {}
    for (level, rows, cases), start in zip(ancestry, starts):
        targets[start : start + cases] = 1.0
        members[level] = np.arange(start, start + rows)
    cells = [("all", "all", _HeldOutCell((np.arange(total),)))]
    cells += [("ancestry", level, _HeldOutCell((rows,))) for level, rows in members.items()]
    cells += [("half", "A", _HeldOutCell((np.arange(440),))), ("half", "B", _HeldOutCell((np.arange(440, total),)))]
    # Cases: amr's 10 hides afr's 25 (the smallest other) with it; controls: amr's 20 hides eas's 25; rows: half B's 15
    # hides half A's.
    assert _partition_hidden(cells, targets, True) == {
        ("ancestry", "amr"): "cases", ("ancestry", "afr"): "cases", ("ancestry", "eas"): "cases", ("half", "A"): "rows", ("half", "B"): "rows",
    }
    assert _partition_hidden(cells, targets, False) == {("half", "A"): "rows", ("half", "B"): "rows"}
    # A total itself suppressed hides every level that is not empty.
    small = [("all", "all", _HeldOutCell((np.arange(15),))), ("ancestry", "eur", _HeldOutCell((np.arange(15),))), ("ancestry", "afr", _HeldOutCell((np.arange(0),)))]
    assert _partition_hidden(small, np.zeros(15), False) == {("ancestry", "eur"): "rows"}



def test_fit_regions_name_windows_each_fitted_as_a_run_of_its_own_on_the_runs_shared_steps(workspace) -> None:
    synthetic, _client = workspace
    regions = [{"name": "apoe", "chromosome": 22, "start": 1500, "end": 6500}, {"name": "lpa_kiv2", "chromosome": 21, "start": 1, "end": 9000}]
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "fit_regions": regions})
    assert config.fit_regions == (("apoe", (22, 1500, 6500)), ("lpa_kiv2", (21, 1, 9000))) and config.fit_region is None
    runs = dict(config.region_runs())
    assert list(runs) == ["apoe", "lpa_kiv2"] and WorkspaceConfig.from_mapping(synthetic.raw).region_runs() == ()
    apoe = runs["apoe"]
    assert apoe.run_directory == config.run_directory / workspace_pipeline.REGIONS_DIRECTORY / "apoe"
    assert apoe.marker_directory == config.marker_directory / workspace_pipeline.REGIONS_DIRECTORY / "apoe"
    assert apoe.fit_region == (22, 1500, 6500) and apoe.fit_regions is None
    # A region's window keys its fit alone (the steps before it are the run's, which a region never makes again).
    steps = {step.name: step for step in workspace_pipeline._STEPS}
    assert all(steps[name].inputs(apoe) == steps[name].inputs(config) for name in ("cohort", "measurement", "direct_sv"))
    assert steps["fit"].inputs(apoe) != steps["fit"].inputs(runs["lpa_kiv2"])
    window = {key: value for key, value in regions[0].items() if key != "name"}
    for bad, match in (
        ([], "non-empty list"), (regions[0], "non-empty list"), (["apoe"], "non-empty list"), ([regions[0], regions[0]], "distinct name"),
        ([{**regions[0], "name": "APOE"}], "distinct name"), ([{**regions[0], "name": "a-b"}], "distinct name"),
        ([{**regions[0], "name": ""}], "distinct name"), ([window], "distinct name"), ([{**regions[0], "chromosome": 19}], r"fit_regions\[0\]"),
        ([regions[0], {**regions[1], "start": 0}], r"fit_regions\[1\]"), ([{**regions[0], "strand": "+"}], r"fit_regions\[0\]"),
    ):
        with pytest.raises(ValueError, match=match):
            WorkspaceConfig.from_mapping({**synthetic.raw, "fit_regions": bad})
    with pytest.raises(ValueError, match="never both"):
        WorkspaceConfig.from_mapping({**synthetic.raw, "fit_regions": regions, "fit_region": window})


def test_a_run_of_regions_fits_each_window_on_the_shared_steps_mirrors_each_once_and_compares_each_with_ldpred2(
    fitting, monkeypatch, tmp_path: Path
) -> None:
    """Two named windows on one store: the steps before the fit made once, each region's fit and later steps in its own
    directory on its window alone; the mirror carries each region's own steps and the shared ones once, and a fresh disk
    restored from it fits nothing again; LDpred2 and the comparison run region by region."""
    from benchmarks.bench_real import aou_compare, aou_ldpred2
    from sv_pgs.run_mirror import push, restore
    from tests.directory_remote import DirectoryRemote

    synthetic, client = fitting
    windows = {"left": (21, 1, 4500), "right": (22, 2500, 9500)}
    raw = {**synthetic.raw, "fit_regions": [{"name": name, **dict(zip(("chromosome", "start", "end"), window))} for name, window in windows.items()]}
    config_path = tmp_path / "run_config.json"
    config_path.write_text(json.dumps(raw))
    config = WorkspaceConfig.read(config_path)
    recorder = _Recorder()
    bindings = _artifact_bindings(recorder, client)
    assert not workspace_pipeline.completed_through(config, "export")
    summaries = run_pipeline(config, bindings, BUDGET)
    run, shared = config.run_directory, STEP_NAMES[:STEP_NAMES.index("fit")]
    own = STEP_NAMES[STEP_NAMES.index("fit"):]
    assert list(summaries) == [*shared, *(f"{workspace_pipeline.REGIONS_DIRECTORY}/{name}/{step}" for name in windows for step in own)]
    assert not any((run / step).exists() for step in own)
    assert workspace_pipeline.completed_through(config, "export") and workspace_pipeline.completed_through(config, "direct_sv")
    keys = {}
    for name in windows:
        region = run / workspace_pipeline.REGIONS_DIRECTORY / name
        assert all((region / step).is_symlink() and (region / step).resolve() == (run / step).resolve() for step in shared)
        assert all((region / step / COMPLETE_FILE).is_file() and not (region / step).is_symlink() for step in own)
        keys[name] = json.loads((region / "fit" / COMPLETE_FILE).read_text())["key"]
        for table in raw["export"]:
            check_exportable(region / "export" / table)
    assert keys["left"] != keys["right"]
    # Each region's two arms fit its window alone, the regions in the config's order.
    assert len(recorder.fit_calls) == len(ARMS) * len(windows)
    for position, window in enumerate(windows.values()):
        calls = recorder.fit_calls[len(ARMS) * position:len(ARMS) * (position + 1)]
        inside = workspace_pipeline.region_records(calls[0].store.variant_table, window)
        assert all(np.isfinite(call.log_variance_offset).any() and not np.any(np.isfinite(call.log_variance_offset) & ~inside) for call in calls)

    mirror = DirectoryRemote(tmp_path / "mirror")
    push(run, mirror)
    held = mirror.sizes("")
    for name in windows:
        prefix = f"{workspace_pipeline.REGIONS_DIRECTORY}/{name}/"
        assert all(f"{prefix}{step}/{COMPLETE_FILE}" in held for step in own)
        assert not any(entry.startswith(f"{prefix}{step}") for entry in held for step in shared)
    assert all(f"{step}/{COMPLETE_FILE}" in held for step in shared)
    restored = dataclasses.replace(config, run_directory=tmp_path / "restored")
    restore(restored.run_directory, mirror)
    resumed = _Recorder(fits_before_failing=0)
    run_pipeline(restored, _artifact_bindings(resumed, client), BUDGET)
    assert not resumed.fit_calls
    for name in windows:
        relative = Path(workspace_pipeline.REGIONS_DIRECTORY) / name / "report" / "accuracy.tsv"
        assert (restored.run_directory / relative).read_bytes() == (run / relative).read_bytes()

    # LDpred2 region by region, each on its region's snv_indel records, then the comparison of each region's arms with it.
    for module in (aou_ldpred2, aou_compare):
        monkeypatch.setattr(module, "workspace_bindings", lambda: bindings)
        monkeypatch.setattr(module, "detect_compute_budget", lambda: BUDGET)
    read: list[np.ndarray] = []

    def posterior_effects(train, rows):
        read.append(train.records.copy())
        return train.codes(rows).astype(np.float64).mean(axis=1) / 127.0, np.random.default_rng(3).normal(size=rows.shape[0])

    monkeypatch.setattr(aou_ldpred2.ldpred2_auto_allvar, "posterior_effects", posterior_effects)
    monkeypatch.setattr(aou_ldpred2, "values_shown", lambda count, cases: count > 0)
    scores_path, ldpred2_path = tmp_path / "ldpred2_held_out.npz", tmp_path / "ldpred2.jsonl"
    assert aou_ldpred2.main(["--config", str(config_path), "--out", str(ldpred2_path), "--scores", str(scores_path)]) == 0
    short = [np.flatnonzero(np.isfinite(recorder.fit_calls[len(ARMS) * position].log_variance_offset)) for position in range(len(windows))]
    assert read and all(any(np.array_equal(records, region) for region in short) for records in read)
    lines = [json.loads(line) for line in ldpred2_path.read_text().splitlines()]
    traits = [*config.diseases, *config.traits]
    assert [(line["region"], line["trait"]) for line in lines] == [(name, trait) for name in windows for trait in traits]
    assert [line["variants"] for line in lines] == [region.shape[0] for region in short for _trait in traits]
    with np.load(scores_path) as saved:
        assert saved["regions"].tolist() == list(windows) and saved["held_out_score"].shape[0] == len(windows)
    # The saved scores make the same baselines with no fit, and another cohort's are refused.
    monkeypatch.setattr(aou_ldpred2.ldpred2_auto_allvar, "posterior_effects", lambda *arguments: pytest.fail("refitted"))
    rebuilt = tmp_path / "rebuilt"
    assert aou_ldpred2.main(["--config", str(config_path), "--from-scores", str(scores_path), "--baselines", str(rebuilt)]) == 0
    for name, region in config.region_runs():
        made_path = rebuilt / workspace_pipeline.REGIONS_DIRECTORY / name / "ldpred2_auto.npz"
        with np.load(region.baselines() / "ldpred2_auto.npz") as fitted, np.load(made_path) as made:
            assert fitted.files == made.files and all(np.array_equal(fitted[key], made[key]) for key in fitted.files)
    with np.load(scores_path) as saved:
        np.savez(tmp_path / "other.npz", **{**{key: saved[key] for key in saved.files}, "trait_names": saved["trait_names"][::-1]})
    with pytest.raises(ValueError, match="another run's"):
        aou_ldpred2.main(["--config", str(config_path), "--from-scores", str(tmp_path / "other.npz"), "--baselines", str(rebuilt)])
    compared = tmp_path / "compare.tsv"
    assert aou_compare.main(["--config", str(config_path), "--scores", str(scores_path), "--out", str(compared)]) == 0
    with compared.open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert list(dict.fromkeys(row["region"] for row in rows)) == list(windows)
    check_exportable(compared)


def _single_model_batches(model_bytes, host_bytes):
    """Give the dry run several production-shaped score batches without reducing the scorer's working memory."""
    return [range(position, position + 1) for position in range(len(model_bytes))]


def _postfit_outputs(directory: Path) -> dict[str, bytes | dict[str, np.ndarray]]:
    """The step's public outputs, comparing gzip's table bytes, not its wall-clock header, and NPZ's arrays."""
    outputs = {}
    for path in directory.iterdir():
        if not path.is_file() or path.name in (COMPLETE_FILE, workspace_pipeline.KEY_FILE):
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
    from sv_pgs.scale_mixture_ep import MixtureHyperparameters

    def fit(request: FitRequest):
        fitted = recorder.fit(request)
        if flagged == "uncertified":
            fitted.certificate["outer_criterion_met"][0] = False
        elif flagged == "quarantined":
            fitted.refusals = ("model 0: the fit failed: synthetic refusal",)
        return artifact.FittedModel(
            model_names=fitted.model_names, covariate_names=fitted.covariate_names, covariate_columns=request.covariate_columns,
            scoring=fitted.scoring, noise_variance=fitted.noise_variance, certificate=fitted.certificate, refusals=fitted.refusals,
            hyperparameters=tuple(MixtureHyperparameters(np.zeros(1), np.zeros(1)) for _ in fitted.scoring), fit_counts={},
            provenance=fitted.provenance,
        )

    return dataclasses.replace(_bindings(recorder, client), fit=fit, save_model=artifact.save_model, load_model=artifact.load_model, predict=artifact.predict_models)


@pytest.mark.parametrize("likelihood,cross_fit,flagged", [
    ("gaussian_working", True, "uncertified"),
    ("bernoulli", False, "uncertified"),
    ("gaussian_working", False, "quarantined"),
])
def test_two_runs_merge_their_finished_arms_and_reach_the_report_without_fitting(fitting, likelihood, cross_fit, flagged) -> None:
    """The expensive handoff: independent arm runs with one fit key, their mirrors merged by copying a whole arm,
    then restored to a fresh disk. Real artifact loading and prediction take the result through effects and report,
    including a reordered saved fold axis, a binary and a quantitative trait, and an uncertified or refused arm."""
    from sv_pgs.run_mirror import push, restore
    from tests.directory_remote import DirectoryRemote

    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "disease_likelihood": likelihood, "cross_fit": cross_fit,
                                           "calibration_fraction": 0.25 if likelihood == "bernoulli" else 0.0})
    first, second = _Recorder(), _Recorder()
    run_pipeline(config, _artifact_bindings(first, client), BUDGET, through="fit", fit_arms=(ARMS[0],))
    mirror_a = config.run_directory.with_name("mirror-a")
    push(config.run_directory, DirectoryRemote(mirror_a))
    other = dataclasses.replace(config, run_directory=config.run_directory.with_name("run-b"))
    restore(other.run_directory, DirectoryRemote(mirror_a))
    # Each job starts with the same upstream steps but keeps only its own arm's output.
    shutil.rmtree(other.run_directory / "fit.partial")
    run_pipeline(other, _artifact_bindings(second, client, flagged=flagged), BUDGET, through="fit", fit_arms=(ARMS[1],))
    partial_a, partial_b = config.run_directory / "fit.partial", other.run_directory / "fit.partial"
    assert (partial_a / workspace_pipeline.KEY_FILE).read_bytes() == (partial_b / workspace_pipeline.KEY_FILE).read_bytes()
    assert len(first.fit_calls) == len(second.fit_calls) == 1
    trait = config.traits[0]
    folder = partial_b / "models" / ARMS[1] / trait
    fitted = artifact.load_model(folder)
    shutil.rmtree(folder)
    artifact.save_model(folder, artifact.model_subset(fitted, tuple(reversed(fitted.model_names))))
    mirror_b = config.run_directory.with_name("mirror-b")
    push(other.run_directory, DirectoryRemote(mirror_b))
    shutil.copytree(mirror_b / "fit.partial" / "models" / ARMS[1], mirror_a / "fit.partial" / "models" / ARMS[1])
    shutil.rmtree(config.run_directory)
    restore(config.run_directory, DirectoryRemote(mirror_a))
    resumed = _Recorder(fits_before_failing=0)
    summaries = run_pipeline(config, _artifact_bindings(resumed, client), BUDGET)
    assert not resumed.fit_calls and set(summaries) == set(STEP_NAMES)
    assert all((config.run_directory / step / COMPLETE_FILE).is_file() for step in ("fit", "score", "effects", "report", "export"))
    disease = config.diseases[0]
    assert summaries["score"][flagged][disease]
    assert disease not in summaries["score"]["quarantined" if flagged == "uncertified" else "uncertified"]
    cohort = workspace_pipeline._read_cohort(workspace_pipeline._Run(config, _artifact_bindings(resumed, client), BUDGET, {}))
    run = workspace_pipeline._Run(config, _artifact_bindings(resumed, client), BUDGET, {})
    with DosageStore.open(workspace_pipeline._final_store(run)) as store:
        signed = store.read_codes(0, store.n_variants, cohort.store_columns).astype(np.float64) - 127.0
    with np.load(config.run_directory / "score" / "predictions.npz") as scores:
        for arm_index, arm in enumerate(ARMS):
            for name in cohort.trait_names:
                if name == disease and flagged == "quarantined":
                    continue
                model = artifact.load_model(config.run_directory / "fit" / "models" / arm / name)
                for model_name, scoring in zip(model.model_names, model.scoring):
                    column = cohort.model_names.index(model_name)
                    expected = ((signed[scoring.store_rows] - scoring.signed_means[:, None]) / scoring.signed_scales[:, None]).T @ scoring.coefficients
                    np.testing.assert_allclose(scores["genetic_mean"][arm_index, :, column], expected, rtol=1e-12, atol=1e-12)
        for trait_index, name in enumerate(cohort.trait_names):
            for model in cohort.trait_models(trait_index):
                held = cohort.held_out[:, model]
                if name == disease and flagged == "quarantined":
                    assert np.all(np.isnan(scores["genetic_mean"][:, :, model]))
                else:
                    np.testing.assert_array_equal(scores["held_out_genetic"][:, held, trait_index], scores["genetic_mean"][:, held, model])
            assert set(cohort.evaluated_folds(trait_index, config.fold_count)) == (set(range(config.fold_count)) if cross_fit else {0})
    with (config.run_directory / "report" / "accuracy.tsv").open() as handle:
        accuracy = list(csv.DictReader(handle, delimiter="\t"))
    assert any(row["trait"] == trait and row["metric"] == "pgs_partial_r2" and row["value"] for row in accuracy)
    assert (disease in {row["trait"] for row in accuracy}) == (flagged == "uncertified")
    assert (config.run_directory / "effects" / f"{trait}.{ARMS[1]}.tsv.gz").is_file()
    assert bool(list((config.run_directory / "effects").glob(f"{disease}.*.tsv.gz"))) == (flagged == "uncertified")
    # Repeating the complete handoff is also a no-fit operation, including a mirror restore of the finalized run.
    push(config.run_directory, DirectoryRemote(mirror_a))
    shutil.rmtree(config.run_directory)
    restore(config.run_directory, DirectoryRemote(mirror_a))
    run_pipeline(config, _artifact_bindings(resumed, client), BUDGET)
    assert not resumed.fit_calls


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


def test_the_report_precedes_effects_with_the_same_keys_and_outputs(fitting, monkeypatch) -> None:
    """The held-out report uses no effects file. Moving it before effects keeps every step's key and public output,
    and a run through report leaves effects and export for the next invocation."""
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    bindings = _bindings(_Recorder(), client)
    steps = {step.name: step for step in workspace_pipeline._STEPS}
    assert steps["report"].upstream == ("cohort", "score")
    assert steps["export"].upstream == ("report", "effects")
    before = [step for step in workspace_pipeline._STEPS if step.name not in ("effects", "report", "export")]
    with monkeypatch.context() as patched:
        patched.setattr(workspace_pipeline, "_STEPS", (*before, steps["effects"], steps["report"], steps["export"]))
        run_pipeline(config, bindings, BUDGET)
    run = config.run_directory
    expected = _finished_outputs(run)
    keys = {step: json.loads((run / step / COMPLETE_FILE).read_text())["key"] for step in STEP_NAMES}
    for step in ("report", "effects", "export"):
        shutil.rmtree(run / step)
    summaries = run_pipeline(config, bindings, BUDGET, through="report")
    assert tuple(summaries)[-1] == "report"
    assert not (run / "effects").exists() and not (run / "export").exists()
    _assert_postfit_outputs(run / "report", expected["report"])
    summaries = run_pipeline(config, bindings, BUDGET)
    assert tuple(summaries) == STEP_NAMES
    assert list(summaries).index("report") < list(summaries).index("effects") < list(summaries).index("export")
    assert {step: json.loads((run / step / COMPLETE_FILE).read_text())["key"] for step in STEP_NAMES} == keys
    _assert_finished_outputs(run, expected)


@pytest.mark.parametrize("partial,through,expected", [
    ("fit", "report", ("fit", "score", "effects")),
    ("fit", "export", ("fit", "score", "effects")),
    ("fit", "score", ("fit", "score")),
    ("fit", "fit", ("fit",)),
    ("store", "report", ("store",)),
])
def test_a_partial_fit_skips_the_report_and_keeps_its_arm_parts(monkeypatch, partial, through, expected) -> None:
    """A partial fit reaches its effects and handoff past the report; a partial store shard still stops at the store."""
    called, closed = [], []
    run = SimpleNamespace(parts=set(), store=SimpleNamespace(close=lambda: closed.append(True)))

    def part(run, step):
        called.append(step.name)
        run.parts.add(step.name)
        raise workspace_pipeline.StepPart(step.name)

    monkeypatch.setattr(workspace_pipeline, "_run_step", part)
    steps = workspace_pipeline._STEPS[STEP_NAMES.index(partial):]
    assert workspace_pipeline._steps(run, steps, through, "") == {}
    assert tuple(called) == expected and closed == [True] and run.store is None


def _fail(*args, **kwargs):
    pytest.fail("a finishing run fits, predicts or reads the store or the measurement model")


@pytest.mark.parametrize("likelihood,cross_fit", [("bernoulli", False), ("gaussian_working", True)])
def test_arm_runs_score_their_own_arm_and_either_finishes_the_run_with_one_run_s_tables(fitting, monkeypatch, likelihood, cross_fit) -> None:
    """Each arm's run scores and summarizes its own arm after its fit, with the store on its disk (ARM_PARTS), and leaves
    those parts in its mirror; a run holding the other arm's parts too (adopted from that run's mirror) finishes the
    steps from the fit on with no store, no fitter, no prediction and no measurement model, on a disk restored without
    the store or any restart unit. Every report, effects, score and export file is bitwise the one a run holding both arms' models makes
    today (both arms scored in one job), and the arms' parts survive a new disk without being made again."""
    from sv_pgs.run_mirror import adopt, push, restore
    from tests.directory_remote import DirectoryRemote

    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "disease_likelihood": likelihood, "cross_fit": cross_fit,
                                           "calibration_fraction": 0.25 if likelihood == "bernoulli" else 0.0})
    root = config.run_directory.parent

    def runs(name: str) -> WorkspaceConfig:
        return dataclasses.replace(config, run_directory=root / name)

    first, second = runs("arm-a"), runs("arm-b")
    recorder = _Recorder()
    summaries = run_pipeline(first, _artifact_bindings(recorder, client), BUDGET, through="report", fit_arms=(ARMS[0],))
    assert len(recorder.fit_calls) == 1 and {"fit", "score", "effects", "report"}.isdisjoint(summaries)
    for step in ("fit", "score", "effects"):
        assert (first.run_directory / f"{step}.partial").is_dir() and not (first.run_directory / step).exists()
    assert list((first.run_directory / "effects.partial" / "batches").glob("*/handoff.json"))
    assert not (first.run_directory / "report").exists()
    mirror_a, mirror_b = DirectoryRemote(root / "mirror-a"), DirectoryRemote(root / "mirror-b")
    push(first.run_directory, mirror_a)
    # The other arm's job starts from the same steps before the fit and makes its own arm's parts.
    restore(second.run_directory, mirror_a)
    for step in ("fit", "score", "effects"):
        shutil.rmtree(second.run_directory / f"{step}.partial")
    run_pipeline(second, _artifact_bindings(recorder, client), BUDGET, fit_arms=(ARMS[1],))
    assert len(recorder.fit_calls) == 2

    # Today's path: one run holding both arms' saved models scores both and makes every table.
    single = runs("single")
    restore(single.run_directory, mirror_a)
    for step in ("score", "effects"):
        shutil.rmtree(single.run_directory / f"{step}.partial")
    shutil.copytree(second.run_directory / "fit.partial" / "models" / ARMS[1], single.run_directory / "fit.partial" / "models" / ARMS[1])
    run_pipeline(single, _artifact_bindings(recorder, client), BUDGET)
    assert len(recorder.fit_calls) == 2
    expected = _finished_outputs(single.run_directory)

    # The first arm's parts survive a new disk: restored from its mirror, its run makes none of them again.
    shutil.rmtree(first.run_directory)
    restore(first.run_directory, mirror_a)
    run_pipeline(first, dataclasses.replace(_artifact_bindings(recorder, client), fit=_fail, predict=_fail), BUDGET, through="report", fit_arms=(ARMS[0],))
    assert not (first.run_directory / "effects").exists()

    # A finishing job elsewhere restores no store and no fit checkpoint, and waits while the partner has no parts.
    finishing = runs("finishing")
    restore(finishing.run_directory, mirror_a, finishing=True)
    for step in STEP_NAMES[: STEP_NAMES.index("fit")]:
        restored = sorted(path.name for path in (finishing.run_directory / step).iterdir())
        assert restored == [COMPLETE_FILE] or step in workspace_pipeline.FINISH_INPUTS
    assert not (finishing.run_directory / workspace_pipeline.RESTART_DIRECTORY).exists()
    assert adopt(finishing.run_directory, DirectoryRemote(root / "empty-mirror")) is False
    push(second.run_directory, mirror_b)
    assert adopt(finishing.run_directory, mirror_b) is True
    assert adopt(finishing.run_directory, mirror_b) is True
    unpredicting = dataclasses.replace(_artifact_bindings(recorder, client), fit=_fail, predict=_fail, load_measurement_model=_fail)
    with monkeypatch.context() as patched:
        patched.setattr(DosageStore, "open", _fail)
        summaries = run_pipeline(finishing, unpredicting, BUDGET, through="report", finish=True)
        assert "report" in summaries and "effects" not in summaries and "export" not in summaries
        assert not (finishing.run_directory / "effects").exists()
        _assert_postfit_outputs(finishing.run_directory / "report", expected["report"])
        summaries = run_pipeline(finishing, unpredicting, BUDGET, finish=True)
        assert set(summaries) == set(STEP_NAMES)
        _assert_finished_outputs(finishing.run_directory, expected)
        # The first arm's own job, its parts on its disk, finishes the same way.
        assert adopt(first.run_directory, mirror_b) is True
        run_pipeline(first, unpredicting, BUDGET, finish=True)
        _assert_finished_outputs(first.run_directory, expected)
    assert len(recorder.fit_calls) == 2

    # A finishing run fits nothing and makes no step before the fit, and a partner of another key is not adopted.
    unfinished = runs("unfinished")
    restore(unfinished.run_directory, mirror_a, finishing=True)
    with pytest.raises(ValueError, match="adopt"):
        run_pipeline(unfinished, unpredicting, BUDGET, finish=True)
    shutil.copytree(root / "mirror-b", root / "mirror-c")
    (root / "mirror-c" / "effects.partial" / workspace_pipeline.KEY_FILE).write_text("another key")
    with pytest.raises(ValueError, match="keyed"):
        adopt(unfinished.run_directory, DirectoryRemote(root / "mirror-c"))
    # The handoff names the arm's batches; an adopted batch damaged on the disk is adopted again whole.
    (handoff,) = (root / "mirror-b" / "effects.partial" / "batches").glob("*/handoff.json")
    listed = json.loads(handoff.read_text())
    assert listed["arm"] == ARMS[1]
    assert sorted(listed["models"]) == sorted(path.stem for path in (second.run_directory / "fit.partial" / "models" / ARMS[1]).glob("*.json"))
    assert adopt(unfinished.run_directory, mirror_b) is True
    batch = unfinished.run_directory / "score.partial" / "batches" / listed["score"][-1]
    payload = next(path for path in batch.iterdir() if path.name != "complete.json")
    damaged = bytearray(payload.read_bytes())
    damaged[0] ^= 1
    payload.write_bytes(damaged)
    shutil.rmtree(unfinished.run_directory / "effects.partial" / "batches" / handoff.parent.name)
    assert adopt(unfinished.run_directory, mirror_b) is True
    assert payload.read_bytes() == (root / "mirror-b" / "score.partial" / "batches" / listed["score"][-1] / payload.name).read_bytes()
    shutil.rmtree(unfinished.run_directory / "cohort")
    with pytest.raises(ValueError, match="before the fit"):
        run_pipeline(unfinished, unpredicting, BUDGET, finish=True)


def test_records_carry_the_arms_offsets_and_a_disagreement_or_their_absence_stops_a_finishing_fit(fitting) -> None:
    """The arms' expected record offsets travel in their records, read once from the store by each arm's run: records
    that disagree stop the fit, and a finishing run, which reads no store, stops at a record without them."""
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    bindings = _artifact_bindings(_Recorder(), client)
    run_pipeline(config, bindings, BUDGET, through="fit", fit_arms=(ARMS[0],))
    records = sorted((config.run_directory / "fit.partial" / "models" / ARMS[0]).glob("*.json"))
    contents = [json.loads(record.read_text()) for record in records]
    assert len(records) > 1 and all(set(content["offset_digests"]) == set(ARMS) for content in contents)
    assert contents[0]["offset_digests"][ARMS[0]] != contents[0]["offset_digests"][ARMS[1]]
    disagreeing = {**contents[0], "offset_digests": {arm: "another store" for arm in ARMS}}
    records[0].write_text(json.dumps(disagreeing))
    with pytest.raises(ValueError, match="disagree on the arms' record offsets"):
        run_pipeline(config, bindings, BUDGET, through="fit", fit_arms=(ARMS[0],))
    # Alike in every record, the missing arm's is compared with the store's before anything is fitted.
    for record, content in zip(records, contents):
        record.write_text(json.dumps({**content, "offset_digests": {**content["offset_digests"], ARMS[1]: "another store"}}))
    with pytest.raises(ValueError, match="fitted on another store"):
        run_pipeline(config, dataclasses.replace(bindings, fit=_fail), BUDGET, through="fit")
    for record, content in zip(records, contents):
        content.pop("offset_digests")
        record.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="no arm offsets"):
        run_pipeline(config, bindings, BUDGET, finish=True)


@pytest.mark.parametrize("damage", ["missing_directory", "missing_trait", "wrong_key", "wrong_names", "wrong_covariates", "wrong_record", "truncated_file"])
def test_a_bad_arm_handoff_stops_before_any_fitter_is_called(fitting, damage) -> None:
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="fit", fit_arms=(ARMS[0],))
    root = config.run_directory / "fit.partial" / "models" / ARMS[0]
    folder, record = root / config.diseases[0], root / (config.diseases[0] + ".json")
    if damage in ("missing_directory", "missing_trait"):
        shutil.rmtree(folder)
        if damage == "missing_trait":
            record.unlink()
    elif damage in ("wrong_key", "wrong_record", "truncated_file"):
        content = json.loads(record.read_text())
        if damage == "wrong_key":
            content["fit_key"] = "other run"
        elif damage == "wrong_record":
            content["models"] = ["other_trait/fold0"]
        else:
            content["model_files"] = {"model.pickle": (folder / "model.pickle").stat().st_size + 1}
        record.write_text(json.dumps(content))
    else:
        model = _load_model(folder)
        if damage == "wrong_names":
            model.model_names = tuple("other/" + name for name in model.model_names)
        else:
            model.covariate_names = tuple(reversed(model.covariate_names))
        (folder / "model.pickle").write_bytes(pickle.dumps(model))
    recorder = _Recorder(fits_before_failing=0)
    with pytest.raises(ValueError):
        run_pipeline(config, _bindings(recorder, client), BUDGET, through="fit")
    assert not recorder.fit_calls and not (config.run_directory / "fit").exists()


@pytest.mark.parametrize("all_traits", [False, True])
def test_nonfinite_predictions_quarantine_both_arms_and_finish_the_remaining_tables(fitting, all_traits) -> None:
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    bindings = _bindings(_Recorder(), client)
    calls = []

    def predict(models, store, sample_indices, covariates, budget):
        calls.append(tuple(name for model in models for name in model.model_names))
        prediction = _predict(models, store, sample_indices, covariates, budget)
        for index, name in enumerate(calls[-1]):
            if all_traits or name.startswith(config.diseases[0] + "/"):
                prediction.linear_predictor[:, index] = np.nan
        return prediction

    summary = run_pipeline(config, dataclasses.replace(bindings, predict=predict), BUDGET)
    expected = set((*config.diseases, *config.traits) if all_traits else config.diseases)
    assert set(summary["score"]["quarantined"]) == expected and not summary["score"]["uncertified"]
    assert len(calls) > 1 and (config.run_directory / "report" / COMPLETE_FILE).is_file()
    with (config.run_directory / "report" / "accuracy.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert not ({row["trait"] for row in rows} & expected)
    with np.load(config.run_directory / "score" / "predictions.npz") as scores:
        assert np.all(np.isnan(scores["held_out_genetic"][:, :, 0]))
        if not all_traits:
            assert np.any(np.isfinite(scores["held_out_genetic"][:, :, 1]))


def test_empty_held_out_folds_keep_named_report_rows_and_do_not_enter_the_panel(fitting) -> None:
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    bindings = _bindings(_Recorder(), client)
    run_pipeline(config, bindings, BUDGET, through="score")
    run = workspace_pipeline._Run(config, bindings, BUDGET, {})
    cohort = workspace_pipeline._read_cohort(run)
    cohort.held_out[:] = False
    # These are report inputs alone: no retraining, and no changes to a keyed cohort on disk.
    from unittest.mock import patch
    directory = config.run_directory / "empty-report"
    directory.mkdir()
    panel = workspace_pipeline.PanelInputs(0, tuple((name, 1.0) for name in cohort.trait_names))
    run.config = dataclasses.replace(config, panel=panel)
    with patch.object(workspace_pipeline, "_fit_cohort", return_value=cohort):
        summary = workspace_pipeline._report_step(run, directory)
    assert summary["panel"]["left_out"] == list(cohort.trait_names)
    with (directory / "accuracy.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert rows and all(row["n"] == "0" and row["metric"] and not row["value"] for row in rows)
    assert all(cell.count == 0 for _, _, cell in workspace_pipeline._cells(cohort, 0, config.fold_count))


def test_prediction_workspace_excludes_loaded_models_shared_arrays_and_results() -> None:
    values = np.zeros(128, dtype=np.float64)
    assert workspace_pipeline._array_bytes([values, values[::2], {"again": values}]) == values.nbytes
    cohort = SimpleNamespace(store_columns=np.arange(50), covariates=np.zeros((50, 3)))
    model = SimpleNamespace(scoring=[SimpleNamespace(store_rows=np.arange(100), draw_count=64)])
    budget = workspace_pipeline._prediction_budget(BUDGET, cohort, [model], {"output": values})
    assert 0 < budget.host_bytes < BUDGET.host_bytes // 2
    with pytest.raises(MemoryError, match="no host memory"):
        workspace_pipeline._prediction_budget(dataclasses.replace(BUDGET, host_bytes=values.nbytes), cohort, [model], {"output": values})


@pytest.mark.parametrize("damage", ["other_arm", "other_problem"])
def test_saved_provenance_rejects_an_arm_or_training_problem_swap(fitting, damage) -> None:
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    bindings = _artifact_bindings(_Recorder(), client)
    run_pipeline(config, bindings, BUDGET, through="fit", fit_arms=(ARMS[0],))
    root = config.run_directory / "fit.partial" / "models"
    if damage == "other_arm":
        shutil.copytree(root / ARMS[0], root / ARMS[1])
    else:
        folder = root / ARMS[0] / config.diseases[0]
        fitted = artifact.load_model(folder)
        shutil.rmtree(folder)
        artifact.save_model(folder, dataclasses.replace(fitted, provenance=dataclasses.replace(fitted.provenance, problem_digest="other training rows")))
    resumed = _Recorder(fits_before_failing=0)
    with pytest.raises(ValueError, match="different arm offsets|different cohort or training problem"):
        run_pipeline(config, _artifact_bindings(resumed, client), BUDGET, through="fit")
    assert not resumed.fit_calls


def test_unbound_records_are_checked_and_their_verdicts_come_from_the_model(workspace) -> None:
    synthetic, client = workspace
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="fit", fit_arms=(ARMS[0],))
    root = config.run_directory / "fit.partial" / "models" / ARMS[0]
    for record in root.glob("*.json"):
        content = json.loads(record.read_text())
        content.pop("fit_key")
        content.pop("acceptance")
        record.write_text(json.dumps(content))
    recorder = _Recorder()
    run_pipeline(config, _bindings(recorder, client), BUDGET, through="report")
    assert len(recorder.fit_calls) == 1
    assert (config.run_directory / "report" / COMPLETE_FILE).is_file()


def test_an_entirely_unscorable_fit_finishes_with_only_quarantine_rows(fitting) -> None:
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    recorder = _Recorder()
    bindings = _bindings(recorder, client)

    def fit(request):
        model = recorder.fit(request)
        model.refusals = tuple(f"model {index}: the fit failed: synthetic refusal" for index in range(len(model.model_names)))
        return model

    def unexpected_prediction(*args, **kwargs):
        pytest.fail("no quarantined trait is passed to prediction")

    summary = run_pipeline(config, dataclasses.replace(bindings, fit=fit, predict=unexpected_prediction), BUDGET)
    assert set(summary["score"]["quarantined"]) == set((*config.diseases, *config.traits))
    assert summary["score"]["prediction_batches"] == 0 and summary["score"]["models"] == 0
    assert summary["effects"]["variant_tables"].startswith("0 ")
    assert (config.run_directory / "report" / "accuracy.tsv").read_text().splitlines() == ["\t".join(output_tables.ACCURACY.columns)]
    assert (config.run_directory / "export" / COMPLETE_FILE).is_file()


def test_a_validation_split_tests_another_fold_and_reuses_every_step_before_the_fit(fitting) -> None:
    """test_fold: each trait's model trains on neither the reserved fold 0 nor the test fold and is scored on the test
    fold; the steps before the fit keep their keys, so the final split reuses them and refits."""
    synthetic, client = fitting
    raw = {**synthetic.raw, "cross_fit": False, "panel": None, "fold_count": 3}
    for change, message in (({"test_fold": 0}, "test_fold must be a fold"), ({"test_fold": 3}, "test_fold must be a fold"),
                            ({"fold_count": 2, "test_fold": 1}, "fold_count >= 3"), ({"cross_fit": True, "test_fold": 1}, "cross_fit false"),
                            ({"test_fold": True}, "cross_fit false"), ({"locus_panel": ""}, "locus_panel must be a path")):
        with pytest.raises(ValueError, match=message):
            WorkspaceConfig.from_mapping({**raw, **change})
    panel = synthetic.raw["run_directory"] + "_panel.json"
    names = [*synthetic.raw["diseases"], *synthetic.raw["traits"]]
    chromosome = workspace_pipeline.chromosome_number(synthetic.raw["chromosomes"][0])
    Path(panel).write_text(json.dumps({"loci": [{"name": "whole", "kind": "control", "chromosome": chromosome, "start": 0, "end": 10**9, "traits": names}]}))
    config = WorkspaceConfig.from_mapping({**raw, "test_fold": 1, "locus_panel": panel})
    summaries = run_pipeline(config, _bindings(_Recorder(), client), BUDGET)
    run = config.run_directory
    # The cohort step's masks are the final split's; every step after the ones before the fit reads the validation split.
    stored = np.load(run / "cohort" / "cohort.npz")
    np.testing.assert_array_equal(stored["held_out"], np.isfinite(stored["targets"]) & (stored["folds"] == 0)[:, None])
    cohort = workspace_pipeline._fit_cohort(workspace_pipeline._Run(config, _bindings(_Recorder(), client), BUDGET, {}))
    assert not np.any(cohort.training & np.isin(cohort.folds, (0, 1))[:, None]) and np.any(cohort.training)
    np.testing.assert_array_equal(cohort.held_out, np.isfinite(cohort.targets)[:, cohort.model_traits] & (cohort.folds == 1)[:, None])
    assert cohort.model_names == tuple(f"{cohort.trait_names[trait]}/fold1" for trait in cohort.model_traits.tolist())
    with (run / "report" / "accuracy.tsv").open() as handle:
        assert {row["level"] for row in csv.DictReader(handle, delimiter="\t") if row["cell"] == "fold"} == {"1"}
    # The panel's window, per trait and arm, in the effects step's tables.
    locus = pd.read_csv(run / "effects" / "locus_variance.tsv", sep="\t", dtype=str, keep_default_na=False)
    whole = locus[locus["variant_class"] == "all"]
    assert set(zip(whole["trait"], whole["arm"])) == {(name, arm) for name in names for arm in ARMS} - {
        (name, arm) for name in summaries["score"]["quarantined"] for arm in ARMS
    }
    check_exportable(run / "effects" / "locus_variance.tsv")
    # The final split reuses every step before the fit and refits.
    reused = [step for step in STEP_NAMES[:STEP_NAMES.index("fit")] if (run / step / "_COMPLETE.json").is_file()]
    assert {"store", "cohort", "measurement"} <= set(reused)
    before = {step: _completed_at(run, step) for step in reused}
    recorder = _Recorder()
    run_pipeline(dataclasses.replace(config, test_fold=None), _bindings(recorder, client), BUDGET, refit=True)
    assert {step: _completed_at(run, step) for step in reused} == before and recorder.fit_calls


def test_the_locus_table_counts_short_indels_apart_from_the_structural_classes() -> None:
    classes = np.array(["snv", "deletion", "deletion", "insertion", "duplication"], dtype=object)
    lengths = np.array([1.0, 3.0, 400.0, 20.0, 5000.0])
    split = workspace_pipeline.locus_classes(classes, workspace_pipeline.length_bins(lengths))
    assert split.tolist() == ["snv", "short_indel", "deletion", "short_indel", "duplication"]


def test_locus_variance_sums_a_window_s_records_by_class_and_leaves_out_those_with_few_carriers(tmp_path: Path) -> None:
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps({"loci": [
        {"name": "apoe", "kind": "sv_candidate", "chromosome": 19, "start": 100, "end": 200, "traits": ["ldl_cholesterol"]},
        {"name": "other", "kind": "snv_control", "chromosome": 1, "start": 0, "end": 10, "traits": ["asthma"]},
    ]}))
    loci = workspace_pipeline.read_locus_panel(panel)
    chromosomes, positions = np.array([19, 19, 19, 19, 19, 1]), np.array([100, 150, 160, 200, 201, 5])
    classes = np.array(["snv", "snv", "deletion", "deletion", "snv", "snv"], dtype=object)
    second = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    carriers = np.array([500.0, 10.0, 300.0, 20.5, 500.0, 500.0])

    def rows() -> dict[str, dict]:
        lines = workspace_pipeline.locus_variance("ldl_cholesterol", "with_sv", loci, chromosomes, positions, classes, second, carriers)
        return {line[7]: dict(zip(output_tables.LOCUS_VARIANCE.columns, line)) for line in lines}

    found = rows()
    assert list(found) == ["deletion", "snv", "all"] and {row["locus"] for row in found.values()} == {"apoe"}
    # The SNV with 10 expected carriers and the deletion with 20.5 are counted as left out, and in no value.
    assert (found["snv"]["variants"], found["snv"]["rare_left_out"], found["snv"]["genetic_variance"]) == (1, 1, "1")
    assert (found["deletion"]["variants"], found["deletion"]["rare_left_out"], found["deletion"]["genetic_variance"]) == (1, 1, "3")
    assert found["all"]["genetic_variance"] == "4" and float(found["all"]["genome_share"]) == pytest.approx(4.0 / 21.0, rel=1e-5)
    assert float(found["deletion"]["window_share"]) == pytest.approx(0.75, rel=1e-5)
    with (tmp_path / "locus_variance.tsv").open("w", newline="") as handle:
        csv.writer(handle, delimiter="\t").writerows([output_tables.LOCUS_VARIANCE.columns, *(tuple(row.values()) for row in found.values())])
    check_exportable(tmp_path / "locus_variance.tsv")
    # A class of rare records alone shows no value.
    carriers[2] = 5.0
    assert rows()["deletion"]["genetic_variance"] == rows()["deletion"]["window_share"] == "" and rows()["deletion"]["rare_left_out"] == 2
    panel.write_text(json.dumps({"loci": [{"name": "bad", "kind": "control", "chromosome": 1, "start": 10, "end": 5, "traits": []}]}))
    with pytest.raises(ValueError, match="start <= end"):
        workspace_pipeline.read_locus_panel(panel)


def test_the_fewest_carriers_of_a_copy_number_are_the_samples_off_its_modal_copy_number() -> None:
    samples = 1000
    # ALT counts: 30 heterozygotes, and an allele everyone but 10 heterozygotes is homozygous for.
    common, near_fixed = np.repeat([1, 0], [30, 970]), np.repeat([1, 2], [10, 990])
    # Copy numbers with mode 2: a duplication 4 people carry, a homozygous deletion 50 carry, and one person at 254 copies.
    duplication, deletion, outlier = np.repeat([3, 2], [4, 996]), np.repeat([0, 2], [50, 950]), np.repeat([254, 2], [1, 999])
    units = np.array([127, 127, 84, 127, 1])
    codes = np.stack([common, near_fixed, duplication, deletion, outlier]) * units[:, None]
    classes = [VariantClass.SNV, VariantClass.SNV, *[VariantClass.COPY_NUMBER] * 3]
    count = len(classes)
    table = VariantTable(
        chromosome=np.ones(count, dtype=np.int8), position=np.arange(1, count + 1), genetic_position_cm=np.zeros(count),
        ref_length=np.ones(count, dtype=np.int32), alt_length=np.ones(count, dtype=np.int32),
        variant_class=np.array([VARIANT_CLASSES.index(name) for name in classes], dtype=np.uint8), codes_per_unit=units.astype(np.uint8),
        value_origin=np.array([0, 0, -2, -2, -2]), group_first=np.arange(count, dtype=np.int64), sum_code=codes.sum(axis=1).astype(np.uint64),
        sum_code2=(codes * codes).sum(axis=1).astype(np.uint64), annotations={}, annotation_legends={},
        id_bytes=np.frombuffer(b"abcde", dtype=np.uint8), id_offsets=np.arange(count + 1, dtype=np.int64),
    )
    fewest = samples * workspace_pipeline.fewest_carriers(table, np.arange(count), samples)
    # Half the allele copies' carriers are the fewest for an ALT count; the duplication's 4 carriers stand 84 codes off
    # a mode of 168, the furthest its codes reach; the deletion's and the outlier's stand as far as theirs do.
    np.testing.assert_allclose(fewest, [15.0, 5.0, 4 * (84 / 168) ** 2, 50.0, 1.0], rtol=1e-12)
    carriers = np.array([30, 10, 4, 50, 1])
    assert np.all(fewest <= carriers * (1.0 + 1e-12))
    # Read as an allele frequency, the duplication's mean code is a common variant's.
    assert codes[2].mean() / 254 > 0.6
    # The records asked for, in their order.
    np.testing.assert_array_equal(workspace_pipeline.fewest_carriers(table, np.array([3, 0]), samples), fewest[[3, 0]] / samples)


def test_a_grouping_hides_the_levels_the_all_cell_would_give_back() -> None:
    # A level of 15 is hidden, and the next smallest with it, so the total less the shown levels is 0 or at least 21.
    assert output_tables.suppressed_levels({"eur": (1000,), "amr": (15,), "afr": (385,)}) == {"amr", "afr"}
    assert output_tables.suppressed_levels({"eur": (1000,), "amr": (0,), "afr": (385,)}) == set()
    # A disease's cases are a partition of their own: 10 cases hide a level of 100 people.
    assert output_tables.suppressed_levels({"eur": (500, 200, 300), "afr": (100, 10, 90), "sas": (400, 150, 250)}) == {"afr", "sas"}
    # One count at a time, the rule is all_of_us.reportable_partition's.
    parts = {"a": 12, "b": 30, "c": 25, "d": 400, "e": 0}
    expected = {name for name, text in all_of_us.reportable_partition("467", parts).items() if text == "suppressed"}
    assert output_tables.suppressed_levels({name: (count,) for name, count in parts.items()}) == expected == {"a", "c"}
    observed = np.ones(1000, dtype=bool)
    ancestry = np.array(["eur"] * 600 + ["afr"] * 385 + ["amr"] * 15)
    cells = workspace_pipeline.held_out_cells(observed, np.zeros(1000, dtype=np.int64), (0,), {"ancestry": ancestry})
    assert [(cell, level, held.count) for cell, level, held in cells] == [("all", "all", 1000), ("fold", "0", 1000), ("ancestry", "afr", 385), ("ancestry", "amr", 15), ("ancestry", "eur", 600)]
    targets = np.zeros(1000)
    assert workspace_pipeline._partition_hidden(cells, targets, False) == {("ancestry", "amr"): "rows", ("ancestry", "afr"): "rows"}
    # Without the small level, a disease's 5 cases among the afr group hide its cases and the other group's with them.
    ancestry[-15:] = "eur"
    targets[600:605], targets[:300] = 1.0, 1.0
    cells = workspace_pipeline.held_out_cells(observed, np.zeros(1000, dtype=np.int64), (0,), {"ancestry": ancestry})
    assert workspace_pipeline._partition_hidden(cells, targets, True) == {("ancestry", "afr"): "cases", ("ancestry", "eur"): "cases"}
    assert workspace_pipeline._partition_hidden(cells, targets, False) == {}
    assert output_tables.hidden_counts(385, True, "cases") == ("385", "suppressed") and output_tables.hidden_counts(385, True) == ("suppressed", "suppressed")


def test_export_refuses_a_table_without_a_rule_and_counts_the_shown_ones_would_give_back(tmp_path: Path) -> None:
    unknown = tmp_path / "per_person.tsv"
    unknown.write_text("trait\tvalue\nldl\t0.1\n")
    with pytest.raises(ValueError, match="no export rule"):
        check_exportable(unknown)
    table = tmp_path / "accuracy.tsv"
    header = "trait\tarm\tcell\tlevel\tn\tcases\tmetric\tvalue\n"
    rows = ["ldl\twith_sv\tall\tall\t1000\t\tr2\t0.1", "ldl\twith_sv\tancestry\teur\t600\t\tr2\t0.1", "ldl\twith_sv\tancestry\tafr\t385\t\tr2\t0.1"]
    # The all cell less the shown levels is the hidden level's 15 people.
    table.write_text(header + "\n".join([*rows, "ldl\twith_sv\tancestry\tamr\t1-20 (suppressed)\t\tr2\t"]) + "\n")
    with pytest.raises(ValueError, match="all cell less the ancestry levels"):
        check_exportable(table)
    hidden = ["ldl\twith_sv\tancestry\tafr\tsuppressed\t\tr2\t", "ldl\twith_sv\tancestry\tamr\t1-20 (suppressed)\t\tr2\t"]
    table.write_text(header + "\n".join([*rows[:2], *hidden]) + "\n")
    check_exportable(table)
    # The arms are read apart: the snv_indel rows do not count against with_sv's.
    table.write_text(header + "\n".join([*rows[:2], *hidden, *(row.replace("with_sv", "snv_indel") for row in (rows[0], rows[1], *hidden))]) + "\n")
    check_exportable(table)
    # A disease's cases: 300 in all, 290 shown in the levels, leave 10.
    cases = [
        "af\twith_sv\tall\tall\t1000\t300\tauc\t0.7", "af\twith_sv\tancestry\teur\t600\t200\tauc\t0.7",
        "af\twith_sv\tancestry\tafr\t400\t90\tauc\t0.7",
    ]
    table.write_text(header + "\n".join(cases) + "\n")
    with pytest.raises(ValueError, match="all cell less"):
        check_exportable(table)
    # A row's cases leave 1 to 20 controls, or exceed its rows.
    for count, cases_shown in ((100, 81), (100, 99), (100, 101)):
        table.write_text(header + f"af\twith_sv\tall\tall\t{count}\t{cases_shown}\tauc\t0.7\n")
        with pytest.raises(ValueError, match="control count"):
            check_exportable(table)
    table.write_text(header + "af\twith_sv\tall\tall\t100\t100\tauc\t\n")
    check_exportable(table)
    # A value beside a suppressed count, or beside a count of 0.
    for count in ("suppressed", "0"):
        table.write_text(header + f"ldl\twith_sv\tancestry\tafr\t{count}\t\tr2\t0.1\n")
        with pytest.raises(ValueError, match="suppressed cell shows a value"):
            check_exportable(table)
    # A record count's shown parts leave a rest of 1 to 20 (the bin's records with a mean of exactly 0).
    effects = tmp_path / "effects_by_class.tsv"
    columns = "\t".join(output_tables.EFFECTS_BY_CLASS.columns)
    effects.write_text(f"{columns}\nldl\twith_sv\tdeletion\t50-499\t100\t50\t35\t50\t35\t0.1\t0.1\t0.1\n")
    with pytest.raises(ValueError, match="parts of variants"):
        check_exportable(effects)
    effects.write_text(f"{columns}\nldl\twith_sv\tdeletion\t50-499\t100\tsuppressed\tsuppressed\t50\t35\t0.1\t0.1\t0.1\n")
    check_exportable(effects)


def _counts_table(path: Path, rows: list[tuple[object, ...]]) -> Path:
    """An exported table with the columns the export check reads, from rows of its cell and level (where its rows name
    one), people and cases (where it counts them)."""
    names = [("trait", "cell", "level", "n", "cases"), ("trait", "n", "cases"), ("trait", "n")]
    header = next(columns for columns in names if len(columns) == 1 + len(rows[0]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join("\t".join(map(str, line)) for line in [header, *(("t2d", *row) for row in rows)]) + "\n")
    return path


_CELLS: list[tuple[object, ...]] = [
    ("all", "all", 1368, 400), ("fold", "0", 500, 150), ("fold", "1", 428, 125), ("fold", "2", 440, 125),
    ("ancestry", "eur", 1000, 300), ("ancestry", "mid", 120, 40), ("ancestry", "sas", 200, 60),
]
"""A disease's counts as accuracy.tsv shows them: the mid and sas people of folds without a case of theirs, 8 and 40, are
left out."""


def test_export_refuses_a_table_whose_counts_beside_another_s_give_back_one_to_twenty(tmp_path: Path) -> None:
    accuracy = _counts_table(tmp_path / "accuracy.tsv", _CELLS)
    check_exportable(accuracy)

    def paired(*changed: tuple[object, ...]) -> Path:
        return _counts_table(tmp_path / "partial_r2.tsv", [next((row for row in changed if row[:2] == cell[:2]), cell) for cell in _CELLS if cell[0] != "fold"])

    check_exportable(paired(), [accuracy])
    # All 128 mid people beside the 120 the metric is read on; 5 cases, and 3 controls, more than the other table's.
    for changed in (("ancestry", "mid", 128, 40), ("ancestry", "eur", 1026, 305), ("ancestry", "eur", 1024, 321)):
        table = paired(changed)
        check_exportable(table)
        with pytest.raises(ValueError, match="two counts shown for one cell"):
            check_exportable(table, [accuracy])
    # Tables whose rows name no cell count the all cell's people.
    for name, more in (("genetic_variance.tsv", ()), ("compare.tsv", (400,))):
        check_exportable(_counts_table(tmp_path / name, [(1389, *more)]), [accuracy])
        table = _counts_table(tmp_path / name, [(1388, *more)])
        check_exportable(table)
        with pytest.raises(ValueError, match="two counts shown for one cell"):
            check_exportable(table, [accuracy])
    # Two metrics of one table.
    with pytest.raises(ValueError, match="two counts shown for one cell"):
        check_exportable(_counts_table(tmp_path / "comparison.tsv", [*_CELLS, ("ancestry", "mid", 128, 40)]))


def test_export_refuses_a_table_that_shows_a_level_another_hides_for_a_small_one(tmp_path: Path) -> None:
    hidden = ("suppressed", "suppressed")
    # 15 amr people: each table hides another level with them, and the two tables together leave the 15.
    whole, small, eur = ("all", "all", 1335, 400), ("ancestry", "amr", "1-20 (suppressed)", "suppressed"), ("ancestry", "eur", 1000, 300)
    accuracy = _counts_table(tmp_path / "accuracy.tsv", [whole, small, eur, ("ancestry", "mid", *hidden), ("ancestry", "sas", 200, 60)])
    partial = _counts_table(tmp_path / "partial_r2.tsv", [whole, small, eur, ("ancestry", "mid", 120, 40), ("ancestry", "sas", *hidden)])
    for table in (accuracy, partial):
        check_exportable(table)
    with pytest.raises(ValueError, match="all cell less the ancestry levels"):
        check_exportable(partial, [accuracy])
    # The panel's fold is not named: one of the folds shown, or the one hidden with a fold of 12.
    folds = [("all", "all", 1452, 400), ("fold", "0", 500, 150), ("fold", "1", 500, 150), ("fold", "2", *hidden), ("fold", "3", "1-20 (suppressed)", "suppressed")]
    accuracy = _counts_table(tmp_path / "accuracy.tsv", folds)
    check_exportable(_counts_table(tmp_path / "panel.tsv", [(500, 150)]), [accuracy])
    panel = _counts_table(tmp_path / "panel.tsv", [(440, 100)])
    check_exportable(panel)
    with pytest.raises(ValueError, match="all cell less the fold levels"):
        check_exportable(panel, [accuracy])
    # 5 people fewer than a fold shown: the panel's fold is that one, so the 5 follow.
    with pytest.raises(ValueError, match="two counts shown for one cell"):
        check_exportable(_counts_table(tmp_path / "panel.tsv", [(495, 150)]), [accuracy])


def test_the_export_step_checks_a_table_beside_those_it_does_not_stage(tmp_path: Path) -> None:
    listed = {"report": {"accuracy.tsv": _CELLS}, "effects": {"genetic_variance.tsv": [(1388,)]}}
    for step, tables in listed.items():
        for name, rows in tables.items():
            _counts_table(tmp_path / step / name, rows)
        (tmp_path / step / output_tables.EXPORTABLE_FILE).write_text(json.dumps(list(tables)))
    out = tmp_path / "export"
    out.mkdir()

    def export(*names: str) -> dict[str, object]:
        return workspace_pipeline._export_step(SimpleNamespace(output=lambda step: tmp_path / step, config=SimpleNamespace(export=names)), out)

    assert export("accuracy.tsv")["staged"] == ["accuracy.tsv"]
    with pytest.raises(ValueError, match="genetic_variance.tsv: two counts shown for one cell"):
        export("genetic_variance.tsv")
    assert [path.name for path in out.iterdir()] == ["accuracy.tsv"]
    with pytest.raises(ValueError, match="is not a report output"):
        export("per_person.tsv")
    # Its own step's check sees no table of the report, and so lists it.
    passed, refused = output_tables.exportable_tables([tmp_path / "effects" / "genetic_variance.tsv"])
    assert [path.name for path in passed] == ["genetic_variance.tsv"] and refused == {}


def test_the_jackknife_ratio_deletes_each_contiguous_block_in_turn() -> None:
    generator = np.random.default_rng(12)
    values = generator.gamma(2.0, size=103)
    member, reference = generator.random(103) < 0.3, generator.random(103) < 0.5
    estimate, standard_error = workspace_pipeline.jackknife_ratio(values, member, reference, 10)
    assert estimate == pytest.approx(values[member].mean() / values[reference].mean(), rel=1e-12)
    edges = np.linspace(0, 103, 11).astype(np.int64)
    deleted = []
    for block in range(10):
        kept = np.ones(103, dtype=bool)
        kept[edges[block] : edges[block + 1]] = False
        deleted.append(values[member & kept].mean() / values[reference & kept].mean())
    assert standard_error == pytest.approx(np.sqrt(9 / 10 * np.sum((np.array(deleted) - np.mean(deleted)) ** 2)), rel=1e-10)
    # More blocks than rows: a block a row.
    few = (values[:5], np.arange(5) < 3, np.ones(5, dtype=bool))
    assert workspace_pipeline.jackknife_ratio(*few, 10) == workspace_pipeline.jackknife_ratio(*few, 5)
    # A set within one block empties when it is deleted: no error is given.
    alone = np.zeros(103, dtype=bool)
    alone[:3] = True
    assert np.isnan(workspace_pipeline.jackknife_ratio(values, alone, reference, 10)[1])


def _mixture_law(classes: np.ndarray, log_scale: np.ndarray, log_density: np.ndarray, grid: np.ndarray) -> ProductMixtureDraws:
    members = classes.shape[0]
    return ProductMixtureDraws(
        class_index=classes, log_scale=log_scale, log_density=log_density, log_variance_grid=grid, shift=np.zeros((1, members)),
        omega=np.zeros((1, members)), weights=np.ones(1), key=(1, 2), draw_count=4,
    )


def test_the_prior_moments_are_those_of_the_fitted_scale_mixture() -> None:
    generator = np.random.default_rng(13)
    grid = np.linspace(-12.0, -4.0, 6)
    log_density = np.log(generator.dirichlet(np.ones(6), size=2))
    classes = np.array([0, 0, 1, 1, 1])
    log_scale = generator.normal(0.0, 0.5, 5)
    unit = generator.uniform(0.5, 2.0, 5)
    moments = workspace_pipeline.prior_moments(SimpleNamespace(posterior_draws=_mixture_law(classes, log_scale, log_density, grid)), unit)
    density = np.exp(log_density[classes])
    np.testing.assert_allclose(moments.variance, np.exp(log_scale) * (density * np.exp(grid)).sum(axis=1), rtol=1e-12)
    # beta ~ sum_k pi_k N(0, u e^t_k): E|beta| per unit, against draws of the mixture.
    member = 3
    nodes = generator.choice(6, size=400_000, p=density[member])
    draws = generator.normal(size=nodes.shape[0]) * np.sqrt(np.exp(log_scale[member] + grid[nodes]))
    assert moments.absolute_effect[member] == pytest.approx(np.abs(draws).mean() * unit[member], rel=0.01)
    assert moments.variance[member] == pytest.approx(np.mean(draws**2), rel=0.05)
    # Dense draws hold no prior.
    assert workspace_pipeline.prior_moments(SimpleNamespace(posterior_draws=np.zeros((5, 4))), unit) is None


@pytest.mark.parametrize("unknown", [30, 5])
def test_the_tables_count_a_record_of_unknown_length_as_structural(unknown: int) -> None:
    """It counts with the structural records, not the short ones; few of them are in no table's counts, nor in the
    difference of two."""
    lengths = np.r_[np.ones(300), np.linspace(60.0, 400.0, 60), np.full(unknown, np.nan)]
    lines = _summaries(["snv"] * 300 + ["insertion"] * (60 + unknown), lengths)
    counts = {(row[2], row[3]): row[4] for row in lines["effects_by_class.tsv"]}
    assert set(counts) == {("snv", workspace_pipeline.SHORT_RECORDS), ("insertion", "50-499"), ("insertion", workspace_pipeline.UNKNOWN_LENGTH)}
    if unknown == 30:
        assert counts["insertion", "50-499"] == 60 and counts["insertion", workspace_pipeline.UNKNOWN_LENGTH] == 30
    else:
        assert 60 not in counts.values() and 5 not in counts.values()


def test_the_frequency_total_is_hidden_where_few_records_are_no_copy_number() -> None:
    lengths = np.r_[np.ones(300), np.linspace(60.0, 400.0, 10), np.full(30, 5000.0)]
    lines = _summaries(["snv"] * 300 + ["deletion"] * 10 + ["copy_number"] * 30, lengths)
    enrichment, alpha = ({row[2]: row[3] for row in lines[name]} for name in ("prior_enrichment.tsv", "frequency_alpha.tsv"))
    assert enrichment == {"snv": 300, "deletion": "1-20 (suppressed)", "copy_number": "suppressed", "all_structural": 40}
    assert alpha == {"snv": 300, "deletion": "1-20 (suppressed)", "all_structural": "1-20 (suppressed)"}


def test_a_record_of_unknown_length_is_structural_with_a_bin_of_its_own() -> None:
    lengths = np.array([1.0, 49.0, 50.0, 50_000.0, np.nan])
    assert workspace_pipeline.structural_lengths(lengths).tolist() == [False, False, True, True, True]
    assert workspace_pipeline.length_bins(lengths).tolist() == ["<50", "<50", "50-499", "50000-499999", "unknown"]
    assert workspace_pipeline.length_bins(lengths[4:]).tolist() == ["unknown"]


def test_a_length_at_a_decade_s_first_base_is_in_that_decade_s_bin() -> None:
    lengths = np.array([0.0, 49.0, 50.0, 499.0, 500.0, 49_999.0, 50_000.0, 50_000_000.0])
    assert workspace_pipeline.length_bins(lengths).tolist() == [
        workspace_pipeline.SHORT_RECORDS, workspace_pipeline.SHORT_RECORDS, "50-499", "50-499", "500-4999", "5000-49999", "50000-499999", "50000000-499999999",
    ]
    assert workspace_pipeline.length_bins(lengths[:2]).tolist() == [workspace_pipeline.SHORT_RECORDS] * 2


def test_effect_summaries_give_the_prior_by_class_and_length_and_hide_what_would_count_few_records(tmp_path: Path) -> None:
    generator = np.random.default_rng(14)
    # 300 SNVs; 60 short deletions, 50 of 50-499 bp and 8 of 500-4999 bp; 30 insertions; 10 duplications.
    names = ["snv"] * 300 + ["deletion"] * 118 + ["insertion"] * 30 + ["duplication"] * 10
    lengths = np.r_[np.ones(300), np.full(60, 5.0), generator.uniform(60.0, 400.0, 50), generator.uniform(600.0, 3000.0, 8),
                    generator.uniform(60.0, 300.0, 30), np.full(10, 2000.0)]
    classes = np.array(names, dtype=object)
    bins = workspace_pipeline.length_bins(lengths)
    count = classes.shape[0]
    mean = np.abs(generator.normal(0.0, 0.01, count))
    mean[:10] *= -1.0
    unit = generator.uniform(0.5, 2.0, count)
    effects = workspace_pipeline.VariantEffects(np.arange(count, dtype=np.int64), mean, np.full(count, 0.01), np.full(count, 0.6), np.full(count, 0.4), unit)
    # The prior grows with log length, and deletions start above SNVs.
    legend = ["snv", "deletion", "insertion", "duplication"]
    class_index = np.array([legend.index(name) for name in names])
    grid = np.linspace(-12.0, -4.0, 6)
    law = _mixture_law(class_index, 0.3 * np.log(lengths) + 0.5 * (class_index == 1), np.log(generator.dirichlet(np.ones(6), size=4)), grid)
    prior = workspace_pipeline.prior_moments(SimpleNamespace(posterior_draws=law), unit)
    frequency = generator.uniform(0.01, 0.99, count)
    lines = workspace_pipeline.effect_summaries("ldl", "with_sv", classes, bins, lengths, effects, prior, frequency)

    by_class = {(line[2], line[3]): line for line in lines["effects_by_class.tsv"]}
    # The 8 long deletions are hidden, and the next smallest of the deletions' bins with them; the duplications are
    # hidden, and with them the insertions, the next smallest part of every structural record.
    assert by_class["deletion", "500-4999"][4:6] == ("1-20 (suppressed)", "") and by_class["deletion", "50-499"][4:6] == ("suppressed", "")
    assert by_class["deletion", "<50"][4] == 60 and by_class["insertion", "50-499"][4] == "suppressed"
    assert by_class["duplication", "500-4999"][4] == "1-20 (suppressed)"
    # 10 negative means hide the negative count, and the positive one with it.
    assert by_class["snv", "<50"][4:7] == (300, "suppressed", "suppressed")

    second = (mean**2 + 0.01**2) / unit**2
    # A structural class's row is its structural records (the short deletions are in its <50 bin alone).
    snv, deletion = classes == "snv", (classes == "deletion") & (lengths >= 50.0)
    enrichment = {line[2]: line for line in lines["prior_enrichment.tsv"]}
    columns = output_tables.PRIOR_ENRICHMENT.columns
    row = dict(zip(columns, enrichment["deletion"]))
    assert row["variants"] == 58 and float(enrichment["snv"][columns.index("prior_enrichment")]) == 1.0
    assert float(row["prior_enrichment"]) == pytest.approx(prior.variance[deletion].mean() / prior.variance[snv].mean(), rel=1e-5)
    assert float(row["prior_share"]) == pytest.approx(prior.variance[deletion].sum() / prior.variance.sum(), rel=1e-5)
    assert float(row["posterior_enrichment"]) == pytest.approx(second[deletion].mean() / second[snv].mean(), rel=1e-5)
    assert float(row["posterior_enrichment_standard_error"]) > 0.0
    assert float(row["posterior_enrichment_ci_low"]) < float(row["posterior_enrichment"]) < float(row["posterior_enrichment_ci_high"])
    # The heritability enrichment: the class's share of the posterior genetic variance over its share of the records.
    assert float(row["posterior_share"]) == pytest.approx(second[deletion].sum() / second.sum(), rel=1e-5)
    assert float(row["variant_share"]) == pytest.approx(58 / count, rel=1e-5)
    assert float(row["heritability_enrichment"]) == pytest.approx(second[deletion].mean() / second.mean(), rel=1e-5)
    assert float(row["posterior_share_ci_low"]) < float(row["posterior_share"]) < float(row["posterior_share_ci_high"])
    assert float(row["heritability_enrichment_ci_low"]) < float(row["heritability_enrichment"]) < float(row["heritability_enrichment_ci_high"])
    assert enrichment["insertion"][3] == "suppressed" and enrichment["duplication"][3] == "1-20 (suppressed)"
    assert enrichment["insertion"][4:] == ("",) * (len(columns) - 4) and enrichment["all_structural"][3] == 98
    by_length = {(line[2], line[3]): dict(zip(output_tables.PRIOR_BY_LENGTH.columns, line)) for line in lines["prior_by_length.tsv"]}
    short = (classes == "deletion") & (lengths < 50.0)
    assert float(by_length["deletion", "<50"]["prior_variance"]) == pytest.approx(prior.variance[short].mean(), rel=1e-5)
    assert float(by_length["deletion", "<50"]["prior_expected_absolute_effect"]) == pytest.approx(prior.absolute_effect[short].mean(), rel=1e-5)
    # A bin's posterior enrichment carries the class table's jackknife interval, from the same blocks.
    deletions = by_length["deletion", "<50"]
    assert float(deletions["posterior_enrichment"]) == pytest.approx(second[short].mean() / second[snv].mean(), rel=1e-5)
    estimate, standard_error = workspace_pipeline.jackknife_ratio(second, short, snv, workspace_pipeline.JACKKNIFE_BLOCKS)
    assert float(deletions["posterior_enrichment_standard_error"]) == pytest.approx(standard_error, rel=1e-5) and standard_error > 0.0
    assert float(deletions["posterior_enrichment_ci_low"]) < estimate < float(deletions["posterior_enrichment_ci_high"])
    assert by_length["deletion", "50-499"]["variants"] == "suppressed" and by_length["deletion", "50-499"]["prior_variance"] == ""

    # Every table passes the export check; without a prior there are no prior lines.
    assert not output_tables.write_tables(tmp_path, lines)["not_exportable"]
    without = workspace_pipeline.effect_summaries("ldl", "with_sv", classes, bins, lengths, effects, None, frequency)
    assert without["prior_by_length.tsv"] == without["prior_enrichment.tsv"] == [] and without["effects_by_class.tsv"] == lines["effects_by_class.tsv"]
    # The frequency tables' class rows are the enrichment table's, and without a prior their prior columns are blank.
    assert [line[2:4] for line in lines["frequency_alpha.tsv"]] == [line[2:4] for line in lines["prior_enrichment.tsv"]]
    assert all(line[6] == "" for line in without["effect_by_frequency.tsv"]) and any(line[6] for line in lines["effect_by_frequency.tsv"])


def test_frequency_dependence_gives_alpha_from_shown_cells_only_and_passes_the_export_check(tmp_path: Path) -> None:
    generator = np.random.default_rng(31)
    # 3,000 SNVs at minor allele frequencies 1-50%; 600 deletions of 50-499 bp at 2-50% and 12 at 0.3%, a cell of 1 to
    # 20 records; 15 copy numbers, which the frequency tables leave out, hidden as a class with the 30 insertions. Store
    # order mixes the classes.
    frequency = np.r_[generator.uniform(0.01, 0.5, 3000), generator.uniform(0.02, 0.5, 600), np.full(12, 0.003), generator.uniform(0.05, 0.5, 30),
                      np.full(15, 0.2)]
    classes = np.array(["snv"] * 3000 + ["deletion"] * 612 + ["insertion"] * 30 + ["copy_number"] * 15, dtype=object)
    lengths = np.r_[np.ones(3000), generator.uniform(60.0, 400.0, 642), np.full(15, 5000.0)]
    order = generator.permutation(frequency.shape[0])
    frequency, classes, lengths = frequency[order], classes[order], lengths[order]
    frequency[::2] = 1.0 - frequency[::2]  # the counted allele is the major one at half the records
    heterozygosity = 2.0 * frequency * (1.0 - frequency)
    # per-allele effect variance (2p(1 - p))^alpha: alpha -0.4 for SNVs, -0.7 for deletions
    true_alpha = np.where(classes == "snv", -0.4, -0.7)
    second = heterozygosity**true_alpha * np.exp(generator.normal(0.0, 0.05, frequency.shape[0]))
    prior = heterozygosity**-0.5
    lines = workspace_pipeline.frequency_dependence("ldl", "with_sv", classes, lengths, frequency, second, prior)

    by_bin = {(line[2], line[3]): dict(zip(output_tables.EFFECT_BY_FREQUENCY.columns, line)) for line in lines["effect_by_frequency.tsv"]}
    # The 12 rare deletions are hidden, and the deletions' next smallest bin with them, so the hidden cells hold 21 or more.
    assert by_bin["deletion", "0.002-0.005"]["variants"] == "1-20 (suppressed)" and by_bin["deletion", "0.002-0.005"]["heterozygosity"] == ""
    assert by_bin["deletion", "0.02-0.05"]["variants"] == "suppressed"
    assert not any(name == "copy_number" for name, _level in by_bin)
    assert all(row["heterozygosity"] == "" and not isinstance(row["variants"], int) for (name, _level), row in by_bin.items() if name == "insertion")
    snv = classes == "snv"
    top = snv & (np.minimum(frequency, 1.0 - frequency) > 0.2)
    assert by_bin["snv", "0.2-0.5"]["variants"] == int(top.sum())
    assert float(by_bin["snv", "0.2-0.5"]["posterior_second_moment_per_allele"]) == pytest.approx(second[top].mean(), rel=1e-5)
    assert float(by_bin["snv", "0.2-0.5"]["prior_variance_per_allele"]) == pytest.approx(prior[top].mean(), rel=1e-5)

    alpha = {line[2]: dict(zip(output_tables.FREQUENCY_ALPHA.columns, line)) for line in lines["frequency_alpha.tsv"]}
    # Bin means of a power law recover its exponent up to the spread within each bin.
    assert float(alpha["snv"]["posterior_alpha"]) == pytest.approx(-0.4, abs=0.05)
    assert float(alpha["deletion"]["posterior_alpha"]) == pytest.approx(-0.7, abs=0.05)
    assert float(alpha["snv"]["prior_alpha"]) == pytest.approx(-0.5, abs=0.05) and alpha["deletion"]["frequency_bins"] == 3
    difference = alpha["deletion"]
    assert float(difference["alpha_minus_snv_ci_high"]) < 0.0 and alpha["snv"]["alpha_minus_snv"] == ""
    assert float(difference["alpha_minus_snv"]) == pytest.approx(float(difference["posterior_alpha"]) - float(alpha["snv"]["posterior_alpha"]), abs=1e-5)
    assert float(difference["posterior_alpha_ci_low"]) < float(difference["posterior_alpha"]) < float(difference["posterior_alpha_ci_high"])
    # The deletions' alpha is the slope over their three shown bins' means, each weighted by its records.
    deletion = classes == "deletion"
    minor = np.minimum(frequency, 1.0 - frequency)
    shown = [deletion & (minor > low) & (minor <= high) for low, high in ((0.05, 0.1), (0.1, 0.2), (0.2, 0.5))]
    expected = workspace_pipeline.frequency_alpha(
        np.array([heterozygosity[cell].sum() for cell in shown]), np.array([second[cell].sum() for cell in shown]), np.array([float(cell.sum()) for cell in shown])
    )
    assert float(difference["posterior_alpha"]) == pytest.approx(float(expected), rel=1e-5)
    # No alpha reads a hidden cell: the hidden deletions' effects change nothing.
    hidden = deletion & (np.minimum(frequency, 1.0 - frequency) <= 0.05)
    changed = workspace_pipeline.frequency_dependence("ldl", "with_sv", classes, lengths, frequency, np.where(hidden, second * 100.0, second), prior)
    assert changed["frequency_alpha.tsv"] == lines["frequency_alpha.tsv"]
    # A hidden class shows no alpha; every structural record together leaves out the 15 copy numbers, which its count
    # would give back, so it is hidden too.
    assert alpha["insertion"]["variants"] == "suppressed" and alpha["insertion"]["posterior_alpha"] == "" and "copy_number" not in alpha
    assert alpha["all_structural"]["variants"] == "suppressed" and alpha["all_structural"]["posterior_alpha"] == ""

    assert not output_tables.write_tables(tmp_path, lines)["not_exportable"]


def _held_out_traits(generator: np.random.Generator, rows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Families (pairs among the first 400 rows, then singletons) in two folds by family, ancestry labels with 15 amr
    people in fold 0, and a quantitative trait whose with_sv score adds a part the snv_indel score misses."""
    families = np.unique(np.r_[np.arange(400) // 2, 200 + np.arange(rows - 400)], return_inverse=True)[1].astype(np.int64)
    folds = families % 2
    ancestry = np.where(np.arange(rows) % 3 == 0, "afr", "eur").astype(object)
    ancestry[np.flatnonzero(folds == 0)[:15]] = "amr"
    age, female = generator.uniform(30.0, 80.0, rows), generator.integers(0, 2, rows).astype(np.float64)
    pcs = generator.normal(size=(rows, 3))
    covariates = np.column_stack([np.ones(rows), age, age**2, age * female, female, pcs])
    small, structural = generator.normal(size=rows), generator.normal(size=rows)
    target = 0.01 * age + 0.5 * female + pcs[:, 0] + small + 0.5 * structural + 2.0 * generator.normal(size=rows)
    snv_indel = small + 0.5 * pcs[:, 0] + generator.normal(size=rows)
    scores = {"snv_indel": snv_indel, "with_sv": snv_indel + 0.5 * structural, "ldpred2_auto": small + 1.5 * generator.normal(size=rows)}
    return families, folds, ancestry.astype(str), {"target": target, "covariates": covariates, "scores": scores, "structural": 0.5 * structural}


def test_the_partial_r2_tables_resample_every_method_and_trait_on_the_same_families(tmp_path: Path) -> None:
    generator = np.random.default_rng(15)
    rows = 3000
    families, folds, ancestry, data = _held_out_traits(generator, rows)
    evaluated = folds == 0

    def trait(name: str, trait_folds: tuple[int, ...]) -> workspace_pipeline.HeldOutTrait:
        held = np.isin(folds, trait_folds)
        targets = np.where(held, data["target"], np.nan)
        scores = {method: np.where(held, score, np.nan) for method, score in data["scores"].items()}
        scores |= workspace_pipeline.stacked_scores(targets, data["covariates"], scores, np.where(held, data["structural"], np.nan), families, folds, trait_folds, 7)
        return workspace_pipeline.HeldOutTrait(name, False, data["target"], data["covariates"], scores, trait_folds)

    # "ldl_again" is ldl on the same people: a meta-analysis that knows they were resampled together counts it once.
    traits = [trait("ldl", (0,)), trait("ldl_again", (0,)), trait("crossfit", (0, 1))]
    tables, incomplete = workspace_pipeline.partial_r2_tables(traits, families, folds, list(ancestry), 7, 400, 1 << 26)
    partial, paired, meta = tables["partial_r2.tsv"], tables["paired_differences.tsv"], tables["meta_analysis.tsv"]
    assert incomplete == []
    partial_rows = {line[:4]: dict(zip(output_tables.PARTIAL_R2.columns, line, strict=True)) for line in partial}
    paired_rows = {line[:5]: dict(zip(output_tables.PAIRED_DIFFERENCES.columns, line, strict=True)) for line in paired}
    held = np.flatnonzero(evaluated)
    for method, score in data["scores"].items():
        row = partial_rows["ldl", method, "all", "all"]
        point = workspace_pipeline._partial_r2(data["target"][held], score[held], data["covariates"][held])
        assert row["n"] == str(held.shape[0]) and float(row["partial_r2"]) == pytest.approx(point, rel=1e-5)
        # The bootstrap error of a squared correlation is about its delta-method 2 r (1 - r^2) / sqrt(n).
        assert float(row["standard_error"]) == pytest.approx(2.0 * np.sqrt(point) * (1.0 - point) / np.sqrt(held.shape[0]), rel=0.3)
        assert float(row["ci_low"]) < point < float(row["ci_high"]) and row["inference"] == "conditional_on_fitted_models"
    gain = paired_rows["ldl", "with_sv", "snv_indel", "all", "all"]
    assert float(gain["estimate"]) > 0.0 and float(gain["ci_low"]) > 0.0 and float(gain["p_value"]) < 0.01 and float(gain["p_bootstrap"]) < 0.01
    estimate = float(partial_rows["ldl", "with_sv", "all", "all"]["partial_r2"]) - float(partial_rows["ldl", "snv_indel", "all", "all"]["partial_r2"])
    assert float(gain["estimate"]) == pytest.approx(estimate, rel=1e-4, abs=1e-6)
    stacks = ("ldpred2_auto+with_sv", "ldpred2_auto+structural")
    assert {(candidate, baseline) for _trait, candidate, baseline, _cell, _level in paired_rows} == {
        ("with_sv", "snv_indel"), ("with_sv", "ldpred2_auto"), ("snv_indel", "ldpred2_auto"), *((stack, "ldpred2_auto") for stack in stacks),
    }
    # LDpred2-auto gains from SV-PGS stacked onto it on the same people, and from the structural part alone.
    for stack in stacks:
        stacked = paired_rows["ldl", stack, "ldpred2_auto", "all", "all"]
        assert float(stacked["estimate"]) > 0.0 and float(stacked["ci_low"]) > 0.0 and float(stacked["p_value"]) < 0.01
    # The 15 amr people of the test fold are hidden, and with them the next smallest ancestry group.
    assert partial_rows["ldl", "with_sv", "ancestry", "amr"]["n"] == "1-20 (suppressed)" and partial_rows["ldl", "with_sv", "ancestry", "amr"]["partial_r2"] == ""
    assert partial_rows["ldl", "with_sv", "ancestry", "afr"]["n"] == "suppressed" and partial_rows["ldl", "with_sv", "ancestry", "eur"]["partial_r2"]
    # Across folds: each fold's own partial r^2 weighted by its rows, and no z or p.
    cross = partial_rows["crossfit", "with_sv", "all", "all"]
    fold_values = [
        (np.sum(folds == fold), workspace_pipeline._partial_r2(data["target"][folds == fold], data["scores"]["with_sv"][folds == fold], data["covariates"][folds == fold]))
        for fold in (0, 1)
    ]
    assert float(cross["partial_r2"]) == pytest.approx(sum(count * value for count, value in fold_values) / rows, rel=1e-5)
    assert cross["inference"] == "descriptive_cross_fit" and paired_rows["crossfit", "with_sv", "snv_indel", "all", "all"]["p_value"] == ""
    # The meta-analysis reads the two copies' covariance from the shared resamples: its error is one copy's, not 1/sqrt(2) of it.
    meta_rows = {line[:5]: dict(zip(output_tables.META_ANALYSIS.columns, line, strict=True)) for line in meta}
    fixed = meta_rows["with_sv", "snv_indel", "all", "all", "fixed"]
    assert fixed["traits"] == "ldl;ldl_again" and fixed["covariance"] == "joint_bootstrap" and fixed["positive_traits"] == 2
    assert float(fixed["estimate"]) == pytest.approx(float(gain["estimate"]), rel=1e-5)
    assert float(fixed["standard_error"]) == pytest.approx(float(gain["standard_error"]), rel=1e-4)
    assert ("with_sv", "snv_indel", "ancestry", "eur", "fixed") in meta_rows and ("with_sv", "snv_indel", "ancestry", "afr", "fixed") not in meta_rows
    # Its covariance is exported: the copies' covariance is each one's variance.
    covariance = {line[:6]: float(line[6]) for line in tables["trait_covariance.tsv"]}
    assert covariance["with_sv", "snv_indel", "all", "all", "ldl", "ldl_again"] == pytest.approx(float(gain["standard_error"]) ** 2, rel=1e-4)
    # One ancestry group shown: no test of a difference between groups.
    assert tables["heterogeneity.tsv"] == []
    # The same seed draws the same resamples.
    assert workspace_pipeline.partial_r2_tables(traits[:1], families, folds, list(ancestry), 7, 400, 1 << 26)[0]["partial_r2.tsv"] == [
        line for line in partial if line[0] == "ldl"
    ]
    assert not output_tables.write_tables(tmp_path, tables)["not_exportable"]
    # Without the amr people, the afr and eur groups are both shown, and their SV gains are tested for a difference,
    # for the trait and for the traits combined.
    grouped = np.where(ancestry == "amr", "eur", ancestry)
    tables, _incomplete = workspace_pipeline.partial_r2_tables(traits[:2], families, folds, list(grouped), 7, 400, 1 << 26)
    heterogeneity = {line[:4]: dict(zip(output_tables.HETEROGENEITY.columns, line, strict=True)) for line in tables["heterogeneity.tsv"]}
    row = heterogeneity["ldl", "with_sv", "snv_indel", "ancestry"]
    assert row["levels"] == "afr;eur" and row["degrees"] == 1 and 0.0 <= float(row["p_value"]) <= 1.0
    assert ("combined", "with_sv", "snv_indel", "ancestry") in heterogeneity
    # A baseline without a score on a held-out row the cells read is left out of that trait, never compared on fewer
    # people, and so is any stack on it; an arm without one is an error.
    partial_scores = dict(traits[0].scores)
    partial_scores["ldpred2_auto"] = np.where(np.arange(rows) == held[0], np.nan, partial_scores["ldpred2_auto"])
    lines = workspace_pipeline.partial_r2_tables([dataclasses.replace(traits[0], scores=partial_scores)], families, folds, list(ancestry), 7, 20, 1 << 26)
    assert lines[1] == ["ldl: ldpred2_auto"] and {line[1] for line in lines[0]["partial_r2.tsv"]} == {*ARMS, *stacks}
    assert {(line[1], line[2]) for line in lines[0]["paired_differences.tsv"]} == {("with_sv", "snv_indel")}
    partial_scores["with_sv"] = partial_scores["ldpred2_auto"]
    with pytest.raises(ValueError, match="with_sv genetic score is missing"):
        workspace_pipeline.partial_r2_tables([dataclasses.replace(traits[0], scores=partial_scores)], families, folds, list(ancestry), 7, 20, 1 << 26)


def test_a_group_with_too_few_cases_on_its_read_folds_shows_no_count_beside_the_accuracy_table(tmp_path: Path) -> None:
    # (group, fold): people and cases. The mid and sas people of fold 2 have one case, so no metric reads that fold for them.
    sizes = {("eur", 0): (400, 100), ("eur", 1): (300, 100), ("eur", 2): (300, 100), ("mid", 0): (60, 10), ("mid", 1): (60, 10), ("mid", 2): (8, 1),
             ("sas", 0): (100, 30), ("sas", 1): (100, 30), ("sas", 2): (15, 1)}
    ancestry = np.concatenate([[group] * people for (group, _fold), (people, _cases) in sizes.items()])
    folds = np.concatenate([[fold] * people for (_group, fold), (people, _cases) in sizes.items()]).astype(np.int64)
    targets = np.concatenate([np.arange(people) < cases for people, cases in sizes.values()]).astype(np.float64)
    # accuracy.tsv's counts of the mid group: 120 people, 20 of them cases, beside its 128 people.
    mid = workspace_pipeline._HeldOutCell(tuple(np.flatnonzero((ancestry == "mid") & (folds == fold)) for fold in range(3)))
    assert workspace_pipeline._evaluated_counts(workspace_pipeline._scored_folds(mid, targets, True), targets, True) == (120, 20) and mid.count == 128
    generator = np.random.default_rng(23)
    covariates = np.column_stack([np.ones(targets.shape[0]), generator.normal(size=targets.shape[0])])
    scores = {arm: targets + generator.normal(size=targets.shape[0]) for arm in ARMS}
    trait = workspace_pipeline.HeldOutTrait("t2d", True, targets, covariates, scores, (0, 1, 2))
    tables, _incomplete = workspace_pipeline.partial_r2_tables([trait], np.arange(targets.shape[0]), folds, ancestry.tolist(), 7, 20, 1 << 26)
    assert not output_tables.write_tables(tmp_path, tables)["not_exportable"]
    for table in (output_tables.PARTIAL_R2, output_tables.PAIRED_DIFFERENCES):
        rows = {row["level"]: row for row in (dict(zip(table.columns, line)) for line in tables[table.name])}
        assert {level: (row["n"], row["cases"]) for level, row in rows.items()} == {
            "all": ("1343", "382"), "eur": ("1000", "300"), "mid": ("suppressed", "suppressed"), "sas": ("200", "60"),
        }


def _small_cell_tables(with_sv_noise: float, seed: int, resamples: int) -> tuple[dict[str, dict[str, object]], np.ndarray, np.ndarray]:
    """partial_r2_tables on one fold of 43 people in 40 families (three pairs) with 21 covariates, the report's smallest
    shown ancestry group, whose with_sv score is the target plus ``with_sv_noise`` noise: the all cell's partial r^2 rows
    and paired difference row by method (the pair's under "pair"), each score's resampled partial r^2 as the tables draw
    it (each family a cluster of the one fold, in one chunk), and which resamples have one."""
    generator = np.random.default_rng(4)
    rows = 43
    age, female = generator.uniform(25.0, 80.0, rows), generator.integers(0, 2, rows).astype(np.float64)
    pcs = generator.normal(0.02, 0.003, (rows, 16)) * generator.uniform(0.2, 2.0, 16)
    covariates = np.column_stack([np.ones(rows), age, age**2, age * female, female, pcs])
    target = 130.0 + 0.3 * age + 20.0 * generator.normal(size=rows)
    scores = {"snv_indel": target / 20.0 + 2.0 * generator.normal(size=rows), "with_sv": target / 20.0 + with_sv_noise * generator.normal(size=rows)}
    families = np.r_[np.arange(6) // 2, 3 + np.arange(rows - 6)].astype(np.int64)
    trait = workspace_pipeline.HeldOutTrait("ldl", False, target, covariates, scores, (0,))
    tables, _incomplete = workspace_pipeline.partial_r2_tables([trait], families, np.zeros(rows, dtype=np.int64), ["mena"] * rows, seed, resamples, 1 << 26)
    rows_of = {line[1]: dict(zip(output_tables.PARTIAL_R2.columns, line)) for line in tables["partial_r2.tsv"] if line[2] == "all"}
    rows_of["pair"] = next(dict(zip(output_tables.PAIRED_DIFFERENCES.columns, line)) for line in tables["paired_differences.tsv"] if line[3] == "all")
    weights = held_out_comparison.cluster_bootstrap_counts(np.zeros(families.max() + 1, dtype=np.int64), resamples, np.random.default_rng(seed))[:, families]
    values = held_out_comparison.weighted_partial_r2(weights, covariates, target, np.vstack([scores["snv_indel"], scores["with_sv"]]))
    defined = np.array([drawn.sum() - np.linalg.matrix_rank(covariates[drawn]) >= 2 for drawn in weights > 0.0])
    return rows_of, values, defined


def test_a_partial_r2_row_counts_the_resamples_its_interval_is_read_from() -> None:
    # About 1 in 60 resamples of 43 people draws too few of them for 21 covariates and has no partial r^2: each row
    # says how many it read, and its error and interval are theirs.
    rows_of, values, defined = _small_cell_tables(1.0, 11, 2000)
    used = int(defined.sum())
    assert 0 < 2000 - used < 100 and np.all(np.isfinite(values[defined])) and np.all(np.isnan(values[~defined]))
    for index, method in enumerate(("snv_indel", "with_sv")):
        row = rows_of[method]
        assert row["resamples"] == used
        assert float(row["standard_error"]) == pytest.approx(np.std(values[defined, index], ddof=1), rel=1e-5) and float(row["standard_error"]) <= 0.5
        assert float(row["ci_low"]) == pytest.approx(np.quantile(values[defined, index], 0.025), rel=1e-5)
        assert 0.0 <= float(row["ci_low"]) < float(row["ci_high"]) <= 1.0
    pair = rows_of["pair"]
    assert pair["resamples"] == used
    assert float(pair["standard_error"]) == pytest.approx(np.std(values[defined, 1] - values[defined, 0], ddof=1), rel=1e-5)


def test_the_bootstrap_p_of_a_difference_every_resample_finds_positive_is_two_over_its_resamples_plus_one() -> None:
    # with_sv is the target up to noise a millionth of its size and snv_indel mostly noise, so every resample with a
    # partial r^2 finds the gain positive, even one whose two residual dimensions put snv_indel's near 1: the two-sided
    # tail p is at its floor, the estimate itself counted on each side.
    rows_of, values, defined = _small_cell_tables(1e-6, 12, 2000)
    assert np.all(values[defined, 1] > values[defined, 0])
    pair = rows_of["pair"]
    assert pair["resamples"] == int(defined.sum()) < 2000
    assert float(pair["p_bootstrap"]) == pytest.approx(2.0 / (pair["resamples"] + 1), rel=1e-5) and float(pair["ci_low"]) > 0.0


def test_method_pairs_and_the_stacks_scored_from_weights_fitted_on_other_families() -> None:
    assert workspace_pipeline.method_pairs(["snv_indel", "with_sv", "ldpred2_auto", "ldpred2_auto+with_sv", "prs_cs+structural"]) == [
        ("with_sv", "snv_indel"), ("with_sv", "ldpred2_auto"), ("snv_indel", "ldpred2_auto"), ("ldpred2_auto+with_sv", "ldpred2_auto"),
    ]
    generator = np.random.default_rng(21)
    rows = 600
    families, folds = np.arange(rows) // 2, (np.arange(rows) // 2) % 3
    covariates = np.column_stack([np.ones(rows), generator.normal(size=rows)])
    structural = generator.normal(size=rows)
    targets = np.where(folds == 1, generator.normal(size=rows) + structural, np.nan)
    scores = {"snv_indel": generator.normal(size=rows), "with_sv": structural + generator.normal(size=rows), "ldpred2_auto": generator.normal(size=rows)}
    stacks = workspace_pipeline.stacked_scores(targets, covariates, scores, structural, families, folds, (1,), 7)
    assert sorted(stacks) == ["ldpred2_auto+structural", "ldpred2_auto+with_sv"]
    held = folds == 1
    for name, part in (("ldpred2_auto+with_sv", scores["with_sv"]), ("ldpred2_auto+structural", structural)):
        assert np.all(np.isnan(stacks[name][~held])) and np.all(np.isfinite(stacks[name][held]))
        # Exactly the fold's cross-fitted stack (the fold's own seed), on its held-out rows alone.
        expected = held_out_comparison.cross_fitted_stack(
            targets[held], covariates[held], np.vstack([scores["ldpred2_auto"][held], part[held]]), families[held],
            workspace_pipeline.STACKING_SPLITS, np.random.default_rng([7, 1]),
        )
        np.testing.assert_allclose(stacks[name][held], expected, rtol=1e-12)
    # Without a structural part, only the whole score is stacked.


def _baseline_cohort(rows: int = 60) -> workspace_pipeline._Cohort:
    """Two traits (the second observed on the first 40 rows) cross-fitted over two folds: each trait's fold models, then
    its all-rows model."""
    folds = np.arange(rows, dtype=np.int64) % 2
    targets = np.column_stack([np.arange(rows, dtype=np.float64), np.where(np.arange(rows) < 40, 1.0, np.nan)])
    model_traits, model_folds = np.repeat(np.arange(2), 3), np.tile(np.arange(3), 2)
    observed = np.isfinite(targets)[:, model_traits]
    return workspace_pipeline._Cohort(
        research_ids=tuple(str(1000 + row) for row in range(rows)), store_columns=np.arange(rows, dtype=np.int64), covariates=np.ones((rows, 1)),
        covariate_names=("intercept",), covariate_columns=np.ones((2, 1), dtype=bool), targets=targets, folds=folds,
        families=np.arange(rows, dtype=np.int64), training=observed & (folds[:, None] != model_folds[None, :]),
        held_out=observed & (folds[:, None] == model_folds[None, :]), model_traits=model_traits, model_folds=model_folds,
        model_names=tuple(f"{trait}/{fold}" for trait in ("t0", "t1") for fold in ("fold0", "fold1", "all")), trait_names=("t0", "t1"),
        trait_types=(TraitType.QUANTITATIVE,) * 2, ancestry=("eur",) * rows, half=("A",) * rows,
    )


def test_a_baseline_s_held_out_scores_are_read_only_on_the_report_s_people_and_split(tmp_path: Path) -> None:
    cohort = _baseline_cohort()
    run = SimpleNamespace(config=SimpleNamespace(baselines=lambda: tmp_path / workspace_pipeline.BASELINE_DIRECTORY, fold_count=2))
    assert workspace_pipeline._baseline_scores(run, cohort) == ({}, {})
    (tmp_path / workspace_pipeline.BASELINE_DIRECTORY).mkdir()
    path = tmp_path / workspace_pipeline.BASELINE_DIRECTORY / "ldpred2_auto.npz"
    scores = np.linspace(-1.0, 1.0, 60)
    workspace_pipeline.write_baseline_scores(path, cohort, {"t0": scores, "t1": np.full(60, np.nan)})
    found, refused = workspace_pipeline._baseline_scores(run, cohort)
    assert list(found) == ["ldpred2_auto"] and refused == {}
    np.testing.assert_array_equal(found["ldpred2_auto"][:, 0], scores)
    assert np.all(np.isnan(found["ldpred2_auto"][:, 1]))
    # Whole models: a method that fitted t1's fold 0 model alone scores that fold's held-out people alone.
    fold_zero = np.where((np.arange(60) < 40) & (cohort.folds == 0), 0.5, np.nan)
    workspace_pipeline.write_baseline_scores(path, cohort, {"t1": fold_zero})
    found, refused = workspace_pipeline._baseline_scores(run, cohort)
    np.testing.assert_array_equal(found["ldpred2_auto"][:, 1], fold_zero)
    # Scores that are not whole models' held-out rows are not written.
    with pytest.raises(ValueError, match="whole models"):
        workspace_pipeline.write_baseline_scores(path, cohort, {"t1": np.where(np.arange(60) < 41, 0.5, np.nan)})
    # A cohort whose models trained on other rows or other people, or whose held-out people sit in other folds, leaves
    # the baseline out and says why.
    workspace_pipeline.write_baseline_scores(path, cohort, {"t0": scores})
    training = cohort.training.copy()
    training[0, 1] = False
    found, refused = workspace_pipeline._baseline_scores(run, dataclasses.replace(cohort, training=training))
    assert found == {} and "not this report's fold models trained on their rows" in refused["ldpred2_auto"]
    found, refused = workspace_pipeline._baseline_scores(run, dataclasses.replace(cohort, research_ids=tuple(str(2000 + row) for row in range(60))))
    assert found == {} and "not this report's fold models trained on their rows" in refused["ldpred2_auto"]
    folds = cohort.folds.copy()
    folds[0] = 1
    found, refused = workspace_pipeline._baseline_scores(run, dataclasses.replace(cohort, folds=folds))
    assert found == {} and "not on those models' held-out people in their folds" in refused["ldpred2_auto"]


def test_the_genetic_variance_shows_no_count_beside_a_fold_of_1_to_20_rows() -> None:
    shares = {"total_variance": 2.0, "structural_share": 0.25}
    # 80 people in four folds, which accuracy.tsv reads, and 20 in a fifth, which it leaves out where it has no case.
    small = np.r_[np.repeat(np.arange(4), 20), np.full(20, 4)]
    assert workspace_pipeline.genetic_variance_lines("t2d", small, shares) == [("t2d", "suppressed", name, "") for name in shares]
    assert workspace_pipeline.genetic_variance_lines("t2d", np.zeros(20, dtype=np.int64), shares)[0] == ("t2d", "1-20 (suppressed)", "total_variance", "")
    for folds in (np.repeat(np.arange(5), 21), np.repeat([0, 2], 30)):
        assert workspace_pipeline.genetic_variance_lines("t2d", folds, shares) == [
            ("t2d", str(folds.shape[0]), "total_variance", "2"), ("t2d", str(folds.shape[0]), "structural_share", "0.25"),
        ]


def _summaries(names: list[str], lengths: np.ndarray) -> dict[str, list[tuple]]:
    """effect_summaries over records of ``names`` and ``lengths``, every effect alike, under a prior that grows with length."""
    classes = np.array(names, dtype=object)
    legend = sorted(set(names))
    count = lengths.shape[0]
    unit = np.ones(count)
    effects = workspace_pipeline.VariantEffects(np.arange(count, dtype=np.int64), np.full(count, 0.01), np.full(count, 0.01), np.full(count, 0.5), np.full(count, 0.5), unit)
    law = _mixture_law(np.array([legend.index(name) for name in names]), 0.3 * np.nan_to_num(np.log(lengths)), np.log(np.full((len(legend), 3), 1.0 / 3.0)), np.linspace(-10.0, -6.0, 3))
    prior = workspace_pipeline.prior_moments(SimpleNamespace(posterior_draws=law), unit)
    frequency = np.linspace(0.01, 0.5, count)
    return workspace_pipeline.effect_summaries("ldl", "with_sv", classes, workspace_pipeline.length_bins(lengths), lengths, effects, prior, frequency)


def test_effect_summary_counts_are_one_tree_whose_shown_parts_never_isolate_one_to_twenty_records() -> None:
    # A class's structural part is its bins: of 108 structural deletions, the 8 long ones are hidden with the next
    # smallest bin, while the short records (SNVs, short deletions) are a partition of their own, all shown.
    lines = _summaries(["snv"] * 100 + ["deletion"] * 138, np.r_[np.ones(100), np.full(30, 10.0), np.full(100, 200.0), np.full(8, 2000.0)])
    shown = {(line[2], line[3]): line[4] for line in lines["effects_by_class.tsv"]}
    assert shown == {("snv", "<50"): 100, ("deletion", "<50"): 30, ("deletion", "50-499"): "suppressed", ("deletion", "500-4999"): "1-20 (suppressed)"}
    enrichment = {line[2]: dict(zip(output_tables.PRIOR_ENRICHMENT.columns, line)) for line in lines["prior_enrichment.tsv"]}
    assert enrichment["deletion"]["variants"] == enrichment["all_structural"]["variants"] == 108 and enrichment["deletion"]["prior_enrichment"] != ""
    assert enrichment["deletion"]["variant_share"] == f"{108 / 238:.6g}"

    # 8 short deletions beside 300 SNVs: the short partition hides both, so the SNVs' count and every value relative to
    # them is hidden, while the 100 structural deletions and their share of the genetic variance are shown.
    lines = _summaries(["snv"] * 300 + ["deletion"] * 108, np.r_[np.ones(300), np.full(8, 5.0), np.full(100, 200.0)])
    shown = {(line[2], line[3]): line[4] for line in lines["effects_by_class.tsv"]}
    assert shown == {("snv", "<50"): "suppressed", ("deletion", "<50"): "1-20 (suppressed)", ("deletion", "50-499"): 100}
    enrichment = {line[2]: dict(zip(output_tables.PRIOR_ENRICHMENT.columns, line)) for line in lines["prior_enrichment.tsv"]}
    assert enrichment["snv"]["variants"] == "suppressed" and enrichment["snv"]["prior_variance"] == ""
    deletion = enrichment["deletion"]
    assert deletion["variants"] == 100 and deletion["prior_enrichment"] == deletion["posterior_enrichment"] == ""
    assert float(deletion["posterior_share"]) > 0.0 and float(deletion["heritability_enrichment"]) > 0.0
    by_length = {(line[2], line[3]): dict(zip(output_tables.PRIOR_BY_LENGTH.columns, line)) for line in lines["prior_by_length.tsv"]}
    assert by_length["snv", "<50"]["variants"] == "suppressed" and by_length["snv", "<50"]["prior_variance"] == ""
    assert by_length["deletion", "50-499"]["prior_variance"] != "" and by_length["deletion", "50-499"]["prior_enrichment"] == ""

    # 10 SNVs: hidden alone (no other short record), so every short record is 1 to 20 and nothing relative to every
    # fitted record (shares of records and of variance, heritability enrichment) is shown.
    lines = _summaries(["snv"] * 10 + ["deletion"] * 100 + ["insertion"] * 40, np.r_[np.ones(10), np.full(100, 200.0), np.full(40, 300.0)])
    enrichment = {line[2]: dict(zip(output_tables.PRIOR_ENRICHMENT.columns, line)) for line in lines["prior_enrichment.tsv"]}
    assert enrichment["snv"]["variants"] == "1-20 (suppressed)" and enrichment["all_structural"]["variants"] == 140
    assert enrichment["all_structural"]["variant_share"] == enrichment["all_structural"]["heritability_enrichment"] == ""
    assert enrichment["deletion"]["variants"] == 100 and enrichment["deletion"]["variant_share"] == enrichment["deletion"]["heritability_enrichment"] == ""
    assert enrichment["deletion"]["prior_enrichment"] == enrichment["deletion"]["posterior_share"] == ""


@pytest.mark.parametrize("short,structural", [(300, 9), (9, 300), (100, 9), (9, 100)])
def test_no_table_gives_back_a_side_of_1_to_20_records(short: int, structural: int) -> None:
    """Every effect is alike, so a side's share of the posterior variance is its share of the records."""
    lines = _summaries(["snv"] * short + ["deletion"] * structural, np.r_[np.ones(short), np.linspace(60.0, 400.0, structural)])
    many, total = max(short, structural), short + structural
    cells = [(table, column, str(cell)) for table, rows in lines.items() for row in rows for column, cell in enumerate(row)]
    assert any(cell == str(many) for _table, _column, cell in cells)
    assert [entry for entry in cells if entry[2] in {"9", str(total), f"{9 / total:.6g}", f"{many / total:.6g}"}] == []
    relative = ("prior_share", "posterior_share", "posterior_share_ci_low", "posterior_share_ci_high", "variant_share", "heritability_enrichment")
    for line in lines["prior_enrichment.tsv"]:
        row = dict(zip(output_tables.PRIOR_ENRICHMENT.columns, line, strict=True))
        assert {row[column] for column in relative} == {""}
