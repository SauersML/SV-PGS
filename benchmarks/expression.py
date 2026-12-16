"""Gene expression of the 1000 Genomes people as cohorts of the contest: public genotypes and outcomes, nothing simulated.

    python -m benchmarks.bench_real.fetch_mage MAGE
    python -m benchmarks.expression --mage MAGE --vcf <phased panel, one chromosome> --ped <pedigree> --repeats <UCSC simpleRepeat> \
        --refseq <UCSC ncbiRefSeqCurated> --chrom chr22 --out FOLDER
    python -m benchmarks.contest fit --cohort FOLDER/ENSG* --out RESULTS --traits 'expression_s*' --workers 16
    python -m benchmarks.contest table --cohort FOLDER/ENSG* --out RESULTS --traits 'expression_s*'

Each gene is one cohort: the records that start within 1 Mb of its transcription start, and one trait, the inverse-normal
expression of MAGE (Taylor et al. 2024) in lymphoblastoid cells, with MAGE's own covariates (sex, 5 components of
ancestry, 60 factors of expression). A gene is held out in one fifth of the people, families whole and every
superpopulation spread evenly (``bench_real/splits.py``); the genes take the five fifths in turn. Genes tested on the same
people are not independent, so the fifth takes the place of the simulated contest's seed: the interval is that of five
means, each over the genes tested on one fifth of the people. The true genetic value is unknown, so the measure is the
outcome's ``r2``.

The genes that ``bench_real/sv_screen.py`` may have set aside for a last confirmation are left out, all of them by the
rule that chooses them, without a look at the list.
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.bench_real.build_dataset import fix_library_swap, read_expression
from benchmarks.bench_real.harness import CIS_RADIUS_BP
from benchmarks.bench_real.splits import random_folds
from benchmarks.bench_real.sv_screen import confirmation_genes
from benchmarks.contest import records_of, write_cohort
from benchmarks.prior_study.cohort import annotate, read_region
from benchmarks.prior_study.traits import study_table
from sv_pgs.dosage_store import CODES_PER_DOSAGE


def main() -> None:
    from cyvcf2 import VCF

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("mage", "vcf", "ped", "repeats", "refseq", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--chrom", required=True)
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    args = parser.parse_args()

    expression, covariates, metadata = read_expression(args.mage)
    expression, covariates, dropped, note = fix_library_swap(expression, covariates, metadata)
    print(note, flush=True)
    panel = VCF(args.vcf)
    measured = set(metadata["sample_kgpID"]) - set(dropped)
    people = [sample for sample in panel.samples if sample in measured]
    if len(people) < len(measured):
        raise SystemExit(f"{len(measured) - len(people)} people with expression are not in the panel")
    pedigree = pd.read_csv(args.ped, sep=" ").rename(columns={"SampleID": "sample"}).set_index("sample").loc[people].reset_index()
    folds = [np.isin(people, fold["test"]) for fold in random_folds(pedigree)]
    design = np.vstack([covariates.loc["sex", people] == "XY", covariates.drop(index="sex")[people]]).T.astype(np.float64)
    names = ["sex", *covariates.index.drop("sex")]

    edges = np.linspace(1, dict(zip(panel.seqnames, panel.seqlens))[args.chrom] + 1, 4 * args.workers + 1).astype(np.int64)
    with ProcessPoolExecutor(args.workers) as pool:
        parts = [part for part in pool.map(read_region, [(str(args.vcf), args.chrom, int(left), int(right) - 1, people) for left, right in pairwise(edges)]) if part["pos"].size]
    variants = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    haplotypes = variants.pop("haplotypes")
    dosages = haplotypes[:, 0::2] + haplotypes[:, 1::2]
    variants = annotate(variants, args.repeats, args.refseq, args.chrom)
    records = records_of(variants, study_table(variants, dosages.mean(axis=1) / 2), int(args.chrom.removeprefix("chr")), np.ones(dosages.shape[0]), ("in_exon", "in_gene", "log_tss_distance"))

    genes = expression[(expression["chrom"] == args.chrom) & ~confirmation_genes(expression["gene_id"], [])].sort_values("start")
    for order, (_, gene) in enumerate(genes.iterrows()):
        fold = order % len(folds)
        held_out = folds[fold]
        arranged = np.concatenate([np.flatnonzero(~held_out), np.flatnonzero(held_out)])
        rows = np.flatnonzero(np.abs(variants["pos"] - (gene["start"] + 1)) <= CIS_RADIUS_BP)
        write_cohort(args.out / gene["gene_id"], lambda part, people=arranged: dosages[part][:, people] * np.uint8(CODES_PER_DOSAGE), rows, records, variants["cls"],
                     design[arranged], names, int((~held_out).sum()), {f"expression_s{fold}": gene[people].to_numpy(dtype=np.float64)[arranged]})


if __name__ == "__main__":
    main()
