"""A dress rehearsal of the biobank pipeline: simulated people in its own file formats, from genotype files to held-out scores.

    python -m benchmarks.rehearsal study --cohort <cohort/chr22> --repeats <UCSC simpleRepeat> --refseq <UCSC ncbiRefSeqCurated> --out STUDY
    python -m benchmarks.rehearsal run --study STUDY --memory-gb 40

The people are ``prior_study.cohort``'s: mosaics of the public 1000 Genomes haplotypes in a mix of ancestries. ``study`` gives them
imputed dosages, short-read SV calls, health records and made-up diseases, and writes the files that ``all_of_us.config`` names. ``run``
is the pipeline itself with its own fit; only the database is replaced, by the rows ``study`` wrote. It writes ``steps.tsv``: each
step's seconds and peak memory, and the error of one that stopped. The pipeline's report then has two more methods beside its two
arms: ridge on the same people, and the true genetic risk, the best score there can be. No file of a real study is read, and no
made-up disease is one that exists."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import gzip
import json
import os
from pathlib import Path
import pickle
import sys
import threading
import time
import traceback
from types import SimpleNamespace

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from all_of_us.config import WorkspaceConfig, workspace_bindings
from all_of_us.direct_sv import final_store
from all_of_us.held_out import write_baseline_scores
from all_of_us.people import Cohort, read_cohort
from all_of_us.pipeline import run_pipeline
from all_of_us.run import COMPLETE_FILE, Run, STEP_NAMES
from benchmarks.compare_commits import family, resident_gb
from benchmarks.prior_study.cohort import table_rows
from sv_pgs import all_of_us as phenotypes, cli
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.dosage_store import CODES_PER_DOSAGE, DosageStore

SHARE_OF_GENOME = 1 / 70
"""Chromosome 22's share of a genome's heritability (``prior_study.traits``)."""
SHARES = (0.002, 0.30)
"""The rarest and the most common disease's share of cases; the others lie evenly between them on the log scale."""
LIABILITY_HERITABILITY = (0.1, 0.6)
"""Of the whole genome, on the liability scale: the range of most common diseases (Polderman et al. 2015; Speed et al. 2017)."""
CAUSAL_SHARE = (0.001, 0.05)
"""From a few hundred causal variants a genome to many thousand (Zeng et al. 2018; O'Connor et al. 2019)."""
SV_VARIANCE = (1.0, 3.0, 10.0)
"""A causal SV's variance relative to another causal record's with the same frequency."""
ALPHA = -0.38
MEAN_R2 = {0: 0.97, 1: 0.93, 2: 0.80, 3: 0.75}
"""The imputation's mean r^2 by the cohort's class: SNV, indel, indel in a repeat, SV."""
FOUND = {"DEL": 0.75, "DUP": 0.6, "INV": 0.5, "INS": 0.35}
"""The share of SVs that short reads find at all. They miss most insertions (Chaisson et al. 2019; Ebert et al. 2021)."""
DROPPED_ALLELE, FALSE_ALLELE, NO_CALL = 0.04, 0.003, 0.03
SPARSE_RECORDS, SINGLE_DIAGNOSIS = 0.03, 0.3
"""The share of people with too few health records for any disease; and people with one diagnosis date, who are neither case nor
control, as a share of a disease's cases."""
BATCHES = 10
COMPONENTS = 16
RELATED_PAIRS = 100
SEXES = {0: (45880669, "male"), 1: (45878463, "female")}
RIDGE_SHARES = (0.003, 0.01, 0.03, 0.1, 0.2, 0.4)
STEPS = ("step", "seconds", "peak_gb", "ended")


def disease_table(count: int, people: int, stands_for: int, seed: int) -> list[dict[str, float | str]]:
    """The made-up diseases: share of cases, liability heritability on these records, share of causal records and SV_VARIANCE."""
    rng = np.random.default_rng([seed, 1])
    level = stands_for / people * SHARE_OF_GENOME
    return [
        {"name": f"made_up_disease_{index + 1:03d}", "code": f"rehearsal-{index + 1:03d}", "cases": float(share), "heritability": float(rng.uniform(*LIABILITY_HERITABILITY) * level),
         "causal": float(np.exp(rng.uniform(*np.log(CAUSAL_SHARE)))), "sv_variance": float(rng.choice(SV_VARIANCE))}
        for index, share in enumerate(np.geomspace(*SHARES, count))
    ]


def define(diseases: list[dict[str, float | str]]) -> None:
    """Add the made-up diseases to the package's definitions, as the wide screen's: cases have the diagnosis on two dates."""
    known = {definition.canonical_name for definition in phenotypes.DISEASE_DEFINITIONS}
    phenotypes.DISEASE_DEFINITIONS += tuple(
        phenotypes.DiseaseDefinition(str(row["name"]), (), f"{row['name']}: simulated, no disease that exists.", (str(row["code"]),))
        for row in diseases if row["name"] not in known
    )


def imputed(genotypes: np.ndarray, group: np.ndarray, r2: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Dosages [records, people] of ALT counts: each allele is known with probability ``r2``, and is else its ancestry group's frequency."""
    dosage = np.zeros(genotypes.shape, dtype=np.float32)
    for label in np.unique(group):
        members = np.flatnonzero(group == label)
        own = genotypes[:, members]
        frequency = (own.mean(axis=1) / 2).astype(np.float32)[:, None]
        for allele in (own >= 1, own == 2):
            dosage[:, members] += np.where(rng.random(own.shape, dtype=np.float32) < r2[:, None], allele, frequency)
    return dosage


def write_batches(root: Path, chromosome: str, records: dict[str, np.ndarray], genotypes: np.ndarray, group: np.ndarray, names: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One plain imputed VCF per batch of people (GT:DS, INFO/DR2 and INFO/CM), and each record's r^2."""
    classes = records["cls"]
    mean = np.array([MEAN_R2[int(label)] for label in classes])
    r2 = np.clip(rng.beta(20 * mean, 20 * (1 - mean)), 0.05, 0.999)
    text = np.array([f"{'0|0' if code < 64 else '0|1' if code < 191 else '1|1'}:{code / CODES_PER_DOSAGE:.3f}\t" for code in range(2 * CODES_PER_DOSAGE + 1)], dtype="S10")
    batches = np.array_split(np.arange(names.size), BATCHES)
    files = [open(root / f"{chromosome}.{index + 1:03d}.vcf", "wb") for index in range(BATCHES)]
    header = "\n".join([
        "##fileformat=VCFv4.2", '##INFO=<ID=DR2,Number=A,Type=Float,Description="Dosage R-Squared">', '##INFO=<ID=CM,Number=1,Type=Float,Description="Genetic position">',
        '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="Type">', '##INFO=<ID=SVLEN,Number=1,Type=Integer,Description="Length">',
        '##INFO=<ID=END,Number=1,Type=Integer,Description="End">', '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        '##FORMAT=<ID=DS,Number=A,Type=Float,Description="Estimated ALT dose">', f"##contig=<ID={chromosome},length=250000000>",
    ])
    for handle, members in zip(files, batches):
        handle.write((header + "\n" + "\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", *names[members]]) + "\n").encode())
    used: dict[int, int] = {}
    for start in range(0, classes.size, 1024):
        rows = np.arange(start, min(start + 1024, classes.size))
        codes = np.rint(CODES_PER_DOSAGE * imputed(genotypes[rows], group, r2[rows], rng)).astype(np.uint8)
        for row, line in zip(rows.tolist(), codes):
            position, removed, added = (int(records[name][row]) for name in ("pos", "ref_len", "alt_len"))
            used[position] = turn = used.get(position, 0) + 1
            site = f"DR2={r2[row]:.3f};CM={records['cm'][row]:.6f}"
            if classes[row] == 3:
                length = max(abs(int(records["len_change"][row])), 1)
                kind = str(records["svtype"][row]) or ("DEL" if records["len_change"][row] < 0 else "INS")
                fields = (f"sv{row}", "N", f"<{kind}>", f"{site};SVTYPE={kind};SVLEN={length};END={max(int(records['end'][row]), position)}")
            else:  # alleles of the right lengths; a second SNV at one position gets another letter
                letter = "CGT"[turn % 3]
                fields = (f"r{row}", "A" * removed, letter * added if removed == added else "A" + letter * (added - 1), site)
            front = "\t".join([chromosome, str(position), *fields[:3], ".", "PASS", fields[3], "GT:DS"]).encode()
            cells = text[line]
            for handle, members in zip(files, batches):
                handle.write(front + b"\t" + cells[members].tobytes().rstrip(b"\t") + b"\n")
    for handle in files:
        handle.close()
    return r2


def write_direct_calls(path: Path, chromosome: str, records: dict[str, np.ndarray], genotypes: np.ndarray, names: np.ndarray, rng: np.random.Generator) -> int:
    """The short-read SV call set: the SVs that are found (FOUND), with shifted ends and wrong and missing genotypes."""
    calls = []
    for row in np.flatnonzero(records["cls"] == 3).tolist():
        kind = str(records["svtype"][row]) or ("DEL" if records["len_change"][row] < 0 else "INS")
        if kind not in FOUND or rng.random() >= FOUND[kind]:
            continue
        length = max(50, round(max(abs(int(records["len_change"][row])), 1) * float(rng.normal(1.0, 0.03))))
        position = max(1, int(records["pos"][row]) + round(float(rng.normal(0.0, 10.0))))
        true = genotypes[row]
        seen = rng.binomial(true, 1 - DROPPED_ALLELE) + rng.binomial(2 - true, FALSE_ALLELE)
        cells = np.array([b"0/0", b"0/1", b"1/1", b"./."])[np.where(rng.random(true.size) < NO_CALL, 3, seen)]
        end = position + 1 if kind == "INS" else position + length
        calls.append((position, f"{chromosome}\t{position}\tcall{row}\tN\t<{kind}>\t.\tPASS\tSVTYPE={kind};SVLEN={length};END={end}\tGT\t".encode() + b"\t".join(cells.tolist())))
    header = [
        "##fileformat=VCFv4.2", f"##contig=<ID={chromosome},length=250000000>", '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="Type">',
        '##INFO=<ID=SVLEN,Number=1,Type=Integer,Description="Length">', '##INFO=<ID=END,Number=1,Type=Integer,Description="End">',
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">', "\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", *names]),
    ]
    path.write_bytes("\n".join(header).encode() + b"\n" + b"\n".join(line for _position, line in sorted(calls)) + b"\n")
    return len(calls)


def genetic_risk(disease: dict[str, float | str], records: dict[str, np.ndarray], genotypes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The true genetic liability of every person, with the disease's heritability as its variance."""
    count = records["cls"].size
    causal = np.flatnonzero(rng.random(count) < float(disease["causal"]))
    causal = causal[np.ptp(genotypes[causal], axis=1) > 0]  # a record that everybody here has alike explains nothing
    if not causal.size:
        raise ValueError(f"{disease['name']} has no causal record that differs between these people: simulate more records")
    frequency = genotypes[causal].mean(axis=1) / 2
    variance = (2 * frequency * (1 - frequency)) ** ALPHA * np.where(records["cls"][causal] == 3, float(disease["sv_variance"]), 1.0)
    risk = (rng.normal(size=causal.size) * np.sqrt(variance)) @ genotypes[causal].astype(np.float64)
    return (risk - risk.mean()) * np.sqrt(float(disease["heritability"])) / risk.std()


def health_records(disease: dict[str, float | str], risk: np.ndarray, sex: np.ndarray, age: np.ndarray, ids: np.ndarray, depth: np.ndarray, rng: np.random.Generator) -> tuple[list[dict], np.ndarray]:
    """The rows the pipeline's disease query returns, and who is a case: liability above the threshold of the disease's share."""
    liability = risk + 0.2 * (sex - 0.5) + 0.15 * (age - age.mean()) / age.std() + np.sqrt(1 - float(disease["heritability"])) * rng.normal(size=risk.size)
    case = liability > np.quantile(liability, 1 - float(disease["cases"]))
    dates = np.where(case, 3, rng.random(risk.size) < SINGLE_DIAGNOSIS * float(disease["cases"]))
    return [{
        "sample_id": person, "person_id": person, "phenotype_occurrence_count": int(count), "first_condition_date": "2020-01-01" if count else None,
        "observation_start_date": "2015-01-01", "observation_end_date": "2024-01-01", "year_of_birth": int(2024 - years),
        "age_at_first_condition": float(years) - 4 if count else None, "age_at_first_case_procedure": None, "age_at_observation_end": float(years),
        "pre_landmark_condition_dates": int(records), "condition_dates": int(records), "has_control_exclusion_code": False, "has_ambiguous_code": False,
        "case_medication_dates": 0, "has_control_exclusion_medication": False, "case_procedure_dates": 0,
        "sex_at_birth_concept_id": SEXES[int(own)][0], "sex_at_birth_name": SEXES[int(own)][1],
    } for person, count, years, records, own in zip(ids.tolist(), dates.tolist(), age.tolist(), depth.tolist(), sex.tolist())], case


def write_study(arguments: argparse.Namespace) -> None:
    root, cohort = arguments.out, arguments.cohort
    root.mkdir(parents=True)
    rng = np.random.default_rng([arguments.seed, 0])
    chromosome = cohort.name
    records, people = dict(np.load(cohort / "variants.npz")), dict(np.load(cohort / "samples.npz"))
    genotypes = np.load(cohort / "observed_truth.npy", mmap_mode="r")
    order = np.argsort(records["pos"], kind="stable")
    records = {name: values[order] for name, values in records.items()}
    genotypes = (genotypes[order] // CODES_PER_DOSAGE).astype(np.uint8)
    size, group = genotypes.shape[1], people["group"]
    ids, names = np.array([str(1_000_000 + index) for index in range(size)]), np.array([f"S{index:07d}" for index in range(size)])
    write_batches(root, chromosome, records, genotypes, group, names, rng)
    found = write_direct_calls(root / f"{chromosome}.calls.vcf", chromosome, records, genotypes, ids, rng)

    diseases = disease_table(arguments.diseases, size, arguments.stands_for, arguments.seed)
    depth = np.where(rng.random(size) < SPARSE_RECORDS, 1, 6 + rng.poisson(20, size))
    rows, truth = {}, {}
    for index, disease in enumerate(diseases):
        own = np.random.default_rng([arguments.seed, 2, index])
        truth[str(disease["name"])] = risk = genetic_risk(disease, records, genotypes, own)
        rows[str(disease["code"])], case = health_records(disease, risk, people["sex"], people["age"], ids, depth, own)
        disease["n_cases"] = int(case.sum())
    with open(root / "health_records.pickle", "wb") as handle:
        pickle.dump(rows, handle)
    np.savez(root / "truth.npz", research_ids=ids, **truth)
    (root / "diseases.json").write_text(json.dumps(diseases, indent=1))

    repeats = np.array(sorted((int(row[2]), int(row[3])) for row in table_rows(arguments.repeats, chromosome, 1)))
    furthest = np.maximum.accumulate(repeats[:, 1])
    first = np.flatnonzero(np.concatenate([[True], repeats[1:, 0] >= furthest[:-1]]))  # those that overlap are one locus
    with gzip.open(root / "repeats.bed.gz", "wt") as handle:
        handle.writelines(f"{chromosome}\t{start}\t{end}\tTR\n" for start, end in zip(repeats[first, 0], furthest[np.append(first[1:], len(repeats)) - 1]))
    with gzip.open(root / "genes.gtf.gz", "wt") as handle:
        for row in table_rows(arguments.refseq, chromosome, 2):
            exons = zip(row[9].rstrip(",").split(","), row[10].rstrip(",").split(","))
            for feature, start, end in [("gene", row[4], row[5]), ("transcript", row[4], row[5]), *(("exon", *exon) for exon in exons)]:
                handle.write(f'{chromosome}\tRefSeq\t{feature}\t{int(start) + 1}\t{end}\t.\t{row[3]}\t.\tgene_id "{row[12]}";\n')
    (root / "crosswalk.tsv").write_text("research_id\tsequencing_id\n" + "".join(f"{person}\t{name}\n" for person, name in zip(ids, names)))
    # The leading components of a genome are ancestry; the rest of those a study hands out are noise.
    components = np.column_stack([people["realized_proportions"][:, :-1] + rng.normal(scale=0.01, size=(size, 4)), rng.normal(scale=0.05, size=(size, COMPONENTS - 4))])
    labels = [str(people["group_names"][index]).split("_")[0].lower() for index in group]
    (root / "ancestry.tsv").write_text("research_id\tancestry_pred\tpca_features\n" + "".join(
        f"{person}\t{label}\t{json.dumps(row)}\n" for person, label, row in zip(ids, labels, components.round(5).tolist())))
    pairs = rng.permutation(size)[: 2 * min(RELATED_PAIRS, size // 4)].reshape(-1, 2)
    (root / "relatedness.tsv").write_text("i.s\tj.s\tkin\n" + "".join(f"{ids[first]}\t{ids[second]}\t0.25\n" for first, second in pairs))
    (root / "study.json").write_text(json.dumps({"chromosome": chromosome, "people": size, "records": int(records["cls"].size), "svs": int((records["cls"] == 3).sum()),
                                                 "direct_calls": found, "stands_for": arguments.stands_for, "seed": arguments.seed}, indent=1))
    print(json.dumps(diseases, indent=1), f"{found} direct calls", sep="\n", flush=True)


def config_of(study: Path, arguments: argparse.Namespace) -> WorkspaceConfig:
    """The run config: launcher/workspace/run_config.template.json's choices, but for the inputs, the diseases and what the arguments say."""
    facts, diseases = (json.loads((study / name).read_text()) for name in ("study.json", "diseases.json"))
    return WorkspaceConfig.from_mapping({
        "run_directory": str(study / arguments.name), "marker_directory": None, "chromosomes": [facts["chromosome"]],
        "imputed_halves": [
            {"label": label, "batches": [f"{index:03d}" for index in batches], "batch_path": str(study / "{chromosome}.{batch}.vcf")}
            for label, batches in (("A", range(1, BATCHES // 2 + 1)), ("B", range(BATCHES // 2 + 1, BATCHES + 1)))
        ],
        "truth_calls": None, "strata_directory": None, "bubble_split": None, "genetic_map": None, "tandem_repeats": str(study / "repeats.bed.gz"),
        "gene_annotation": str(study / "genes.gtf.gz"), "crosswalk": str(study / "crosswalk.tsv"), "crosswalk_columns": ["research_id", "sequencing_id"],
        "ancestry": str(study / "ancestry.tsv"), "relatedness": str(study / "relatedness.tsv"), "relatedness_columns": ["i.s", "j.s", "kin"],
        "diseases": [row["name"] for row in diseases], "traits": [], "genome_build": "GRCh38", "disease_likelihood": arguments.likelihood, "annotated_prior": True,
        "calibration_fraction": 0.1, "cross_fit": not arguments.single_split, "fold_count": 5, "seed": 1, "codec": "zstd", "export": [],
        "fit_memory_gb": {"host": arguments.memory_gb, "card": arguments.card_gb},
        "direct_sv": {"gatksv_calls": str(study / "{chromosome}.calls.vcf")},
    })


class Database:
    """Answers the pipeline's disease query with the rows ``study`` wrote for its diagnosis code."""

    project = "rehearsal"

    def __init__(self, path: Path) -> None:
        with open(path, "rb") as handle:
            self.rows = pickle.load(handle)

    def query(self, sql: str, job_config) -> SimpleNamespace:
        (code,) = next(parameter.values for parameter in job_config.query_parameters if parameter.name == "case_snomed_codes")
        return SimpleNamespace(result=lambda: [SimpleNamespace(items=row.items) for row in self.rows[code]])


def ridge_score(kernel: np.ndarray, outcome: np.ndarray, covariates: np.ndarray, training: np.ndarray, held_out: np.ndarray) -> np.ndarray:
    """The held-out people's genetic score by ridge regression on the outcome, its genetic share the likeliest of RIDGE_SHARES (REML)."""
    design, own, best = covariates[training], outcome[training], (-np.inf, np.zeros(held_out.size))
    design = design[:, np.flatnonzero(np.abs(np.diag(np.linalg.qr(design, mode="r"))) > 1e-8 * np.sqrt(training.size))]
    for share in RIDGE_SHARES:
        factor = cho_factor(share * kernel[np.ix_(training, training)] + (1 - share) * np.eye(training.size), lower=True, overwrite_a=True)
        solved = cho_solve(factor, design)
        left = cho_solve(factor, own) - solved @ np.linalg.solve(design.T @ solved, solved.T @ own)
        likelihood = -0.5 * ((training.size - design.shape[1]) * np.log(own @ left) + 2 * np.log(np.diag(factor[0])).sum() + np.linalg.slogdet(design.T @ solved)[1])
        best = max(best, (likelihood, share * kernel[np.ix_(held_out, training)] @ left), key=lambda entry: entry[0])
    return best[1]


def write_baselines(run: Run, study: Path) -> None:
    """The scores the report compares with: ridge on the same people, and the true genetic risk, the best score there can be."""
    cohort: Cohort = read_cohort(run)
    with DosageStore.open(run.config.run_directory / final_store(run)) as store:
        codes = store.read_codes(0, store.n_variants, cohort.store_columns).astype(np.float32)
    codes -= codes.mean(axis=1, keepdims=True)
    spread = codes.std(axis=1, keepdims=True)
    codes = codes[spread[:, 0] > 0] / spread[spread[:, 0] > 0]
    kernel = (codes.T @ codes).astype(np.float64) / codes.shape[0]
    del codes
    truth = np.load(study / "truth.npz")
    position = {person: index for index, person in enumerate(truth["research_ids"].tolist())}
    rows = np.array([position[person] for person in cohort.research_ids])
    ridge, best = {}, {}
    for trait, name in enumerate(cohort.trait_names):
        ridge[name], best[name] = np.full(rows.size, np.nan), np.full(rows.size, np.nan)
        for model in cohort.trait_models(trait).tolist():
            held_out = np.flatnonzero(cohort.held_out[:, model])
            if held_out.size:
                covariates = cohort.covariates[:, np.flatnonzero(cohort.covariate_columns[trait])]
                ridge[name][held_out] = ridge_score(kernel, cohort.targets[:, trait], covariates, np.flatnonzero(cohort.training[:, model]), held_out)
                best[name][held_out] = truth[name][rows[held_out]]
    run.config.baselines().mkdir(exist_ok=True)
    for name, scores in (("ridge", ridge), ("true_risk", best)):
        write_baseline_scores(run.config.baselines() / f"{name}.npz", cohort, scores)


def rehearse(arguments: argparse.Namespace) -> None:
    """The pipeline's steps one after another, and ``steps.tsv``."""
    study = arguments.study.resolve()
    os.environ.update(GOOGLE_PROJECT="rehearsal", WORKSPACE_CDR="rehearsal.rehearsal")
    define(json.loads((study / "diseases.json").read_text()))
    config = config_of(study, arguments)
    database = Database(study / "health_records.pickle")
    bindings = dataclasses.replace(workspace_bindings(), bigquery_client=lambda: database)
    budget = detect_compute_budget()
    print(budget.describe(), flush=True)
    peak, ended = [0.0], threading.Event()

    def watch() -> None:
        while not ended.wait(2.0):
            peak[0] = max(peak[0], resident_gb(family(os.getpid())))

    threading.Thread(target=watch, daemon=True).start()
    lines = []
    for step in (*STEP_NAMES[: STEP_NAMES.index("fit")], "baselines", *STEP_NAMES[STEP_NAMES.index("fit"):]):
        if (config.run_directory / step / COMPLETE_FILE).is_file():
            continue
        started, peak[0], outcome = time.perf_counter(), 0.0, "done"
        try:
            if step == "baselines":
                write_baselines(Run(config, bindings, budget, {}), study)
            else:
                run_pipeline(config, bindings, budget, through=step)
        except Exception as error:  # what stopped the step is the result
            traceback.print_exc()
            outcome = f"{type(error).__name__}: {' '.join(str(error).split())}"
        lines.append((step, round(time.perf_counter() - started, 1), round(peak[0], 2), outcome))
        print("STEP", *lines[-1], sep="\t", flush=True)
        if outcome != "done" and step != "baselines":
            break
    ended.set()
    with open(study / f"{arguments.name}.steps.tsv", "a", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerows([STEPS, *lines] if handle.tell() == 0 else lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    study = commands.add_parser("study")
    for name in ("cohort", "repeats", "refseq", "out"):
        study.add_argument(f"--{name}", type=Path, required=True)
    study.add_argument("--diseases", type=int, default=10)
    study.add_argument("--stands-for", type=int, default=100_000, help="people of the run this one stands for, which sets the heritability")
    study.add_argument("--seed", type=int, default=1)
    run = commands.add_parser("run")
    run.add_argument("--study", type=Path, required=True)
    run.add_argument("--name", default="run")
    run.add_argument("--memory-gb", type=float, required=True, help="what the fit plans with")
    run.add_argument("--card-gb", type=float, default=1.0)
    run.add_argument("--likelihood", choices=("gaussian_working", "bernoulli"), default="gaussian_working")
    run.add_argument("--single-split", action="store_true", help="one model per disease and arm, trained without one fold, instead of six")
    arguments = parser.parse_args(argv)
    {"study": write_study, "run": rehearse}[arguments.command](arguments)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli.run(main, sys.argv[1:], ("sv_pgs", "all_of_us")))  # with the log the pipeline's own command writes
