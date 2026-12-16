"""Gene expression of the 1000 Genomes people as cohorts of the contest: public genotypes and outcomes, nothing simulated.

    python -m benchmarks.bench_real.fetch_mage MAGE
    python -m benchmarks.expression --mage MAGE --vcf <phased panel, one chromosome> --ped <pedigree> --repeats <UCSC simpleRepeat> \
        --refseq <UCSC ncbiRefSeqCurated> --chrom chr22 --out FOLDER
    python -m benchmarks.contest fit --cohort FOLDER/ENSG* --out RESULTS --traits 'expression_s*' --workers 16
    python -m benchmarks.contest table --cohort FOLDER/ENSG* --out RESULTS --traits 'expression_s*'

Each gene is one cohort: the records that start within 1 Mb of its transcription start, and one trait, the inverse-normal
expression of MAGE (Taylor et al. 2024) in lymphoblastoid cells, with MAGE's own covariates (sex, 5 components of
ancestry, 60 factors of expression). A gene is held out in one fifth of the people, families whole and every
superpopulation spread evenly; the genes take the five fifths in turn. Genes tested on the same
people are not independent, so the fifth takes the place of the simulated contest's seed: the interval is that of five
means, each over the genes tested on one fifth of the people. The true genetic value is unknown, so the measure is the
outcome's ``r2``. CONTEST.md says what weakens that interval.

A quarter of the genes, chosen by a hash of their names, is left out: earlier studies on these data set some of them aside
for a last confirmation.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.contest import records_of, write_cohort
from benchmarks.prior_study.cohort import annotate, read_region
from benchmarks.prior_study.traits import study_table
from sv_pgs.dosage_store import CODES_PER_DOSAGE

WINDOW = 1_000_000  # bases on either side of a transcription start: MAGE's and GTEx's own mapping window
FIFTHS = 5
MISLABELLED = {"SRR19762653": "NA11919"}  # MAGE's README, 27 March 2026: this library is HG00237's, who has another one


def set_aside(gene: str) -> bool:
    """Whether a gene is left out. The text below is no path: another one would choose other genes."""
    return int(hashlib.sha256(f"bench-real/confirm/{gene}".encode()).hexdigest(), 16) % 4 == 0


def seed_from_name(name: str) -> int:
    """A seed that is a function of the whole name, the same in every process."""
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")


def fifths(family: np.ndarray, superpopulation: np.ndarray) -> np.ndarray:
    """The fifth each person is held out in. Families stay whole, and each goes to the fifth with the fewest people of its superpopulation so far."""
    rng, held_out = np.random.default_rng(seed_from_name("bench-real/random5")), np.empty(family.size, dtype=np.int64)
    for population in np.unique(superpopulation):
        sizes = np.zeros(FIFTHS, dtype=np.int64)
        for name in rng.permutation(np.unique(family[superpopulation == population])):
            members = (family == name) & (superpopulation == population)
            held_out[members] = sizes.argmin()
            sizes[sizes.argmin()] += members.sum()
    return held_out


def measured_people(mage: Path, ped: Path, samples: list[str]) -> pd.DataFrame:
    """The pedigree of the panel's people whose expression was measured, in the panel's order, and the fifth each is ``held_out`` in."""
    libraries = pd.read_csv(mage / "sample_library_info/sample.metadata.MAGE.v1.0.txt", sep="\t").set_index("SRA_accession")["sample_kgpID"]
    if any(libraries.get(library) != person for library, person in MISLABELLED.items()):
        raise SystemExit("the mislabelled library is no longer in MAGE's set as it was")
    measured = set(libraries) - set(MISLABELLED.values())
    people = [sample for sample in samples if sample in measured]
    if len(people) < len(measured):
        raise SystemExit(f"{len(measured) - len(people)} people with expression are not in the panel")
    pedigree = pd.read_csv(ped, sep=" ").set_index("SampleID").loc[people]
    return pedigree.assign(held_out=fifths(pedigree["FamilyID"].to_numpy(str), pedigree["Superpopulation"].to_numpy(str)))


def main() -> None:
    from cyvcf2 import VCF

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("mage", "vcf", "ped", "repeats", "refseq", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--chrom", required=True)
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    args = parser.parse_args()

    quantities = args.mage / "QTL_results/eQTL_results/expression_quants"
    expression = pd.read_csv(quantities / "inverse_normal_TMM.filtered.TSS.MAGE.v1.0.bed.gz", sep="\t")
    expression = expression.rename(columns=dict(zip(expression.columns[:4], ("chrom", "start", "end", "gene_id"))))
    covariates = pd.read_csv(quantities / "eQTL_covariates.tab.gz", sep="\t", index_col=0)
    panel = VCF(args.vcf)
    pedigree = measured_people(args.mage, args.ped, panel.samples)
    people, fold_of = list(pedigree.index), pedigree["held_out"].to_numpy()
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

    genes = expression[(expression["chrom"] == args.chrom) & ~expression["gene_id"].map(set_aside)].sort_values("start")
    for order, (_, gene) in enumerate(genes.iterrows()):
        fold = order % FIFTHS
        held_out = fold_of == fold
        arranged = np.argsort(held_out, kind="stable")
        rows = np.flatnonzero(np.abs(variants["pos"] - (gene["start"] + 1)) <= WINDOW)
        write_cohort(args.out / gene["gene_id"], lambda part, people=arranged: dosages[part][:, people] * np.uint8(CODES_PER_DOSAGE), rows, records, variants["cls"],
                     design[arranged], names, int((~held_out).sum()), {f"expression_s{fold}": gene[people].to_numpy(dtype=np.float64)[arranged]})


if __name__ == "__main__":
    main()
