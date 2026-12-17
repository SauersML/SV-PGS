"""Cohorts of mosaics of the public 1000 Genomes haplotypes of chromosome 22, SVs included.

    uv run python -m benchmarks.prior_study.cohort small FOLDER

Fetches the public files to FOLDER/public (``benchmarks.fetch``), builds the cohort of that name (COHORTS) and checks its
genotypes against their sha256. The seed is fixed, so every build gives the same people. Writes to FOLDER/small:

- ``observed_truth.npy``: uint8 [records, people], the ALT count x 127.
- ``variants.npz``: position, map position, allele lengths, length change, ``cls`` (0 SNV, 1 indel, 2 repeat, 3 SV),
  SV type and gene annotations of each record.
- ``samples.npz``: ancestry group and realized proportions, sex, age, batch and the held-out people.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from benchmarks.fetch import fetch
from sv_pgs.dosage_store import CODES_PER_DOSAGE

SEED = 20260919
SUPERPOPS = ("AFR", "AMR", "EAS", "EUR", "SAS")
GROUPS = {
    "EUR": ("EUR", (0.0, 0.0, 0.0, 1.0, 0.0), 0),
    "AFR_admixed": ("AFR", (0.80, 0.02, 0.0, 0.18, 0.0), 7),
    "AMR_admixed": ("AMR", (0.08, 0.50, 0.0, 0.42, 0.0), 13),
    "EAS": ("EAS", (0.0, 0.0, 1.0, 0.0, 0.0), 0),
    "SAS": ("SAS", (0.0, 0.0, 0.0, 0.0, 1.0), 0),
}
"""Each group's superpopulation, whose share of the panel's founders is the group's weight; its mean ancestry over
SUPERPOPS; and the generations since admixture (after Bryc et al. 2015 and Baharian et al. 2016, coarsened)."""
DIRICHLET_CONCENTRATION = 20.0
EFFECTIVE_POPULATION_SIZE = 20_000.0
DONOR_FRACTION = 0.6
MINIMUM_DONOR_COUNT = 3
SV_LENGTH = 50
BATCH = 1024
CHROMOSOME = "chr22"
FILES = ("vcf", "index", "ped", "repeats", "refseq")


@dataclass(frozen=True)
class Recipe:
    people: int
    test_fraction: float
    """The share of each ancestry group that is held out."""
    sha256: str
    """Of the genotypes, ``observed_truth.npy`` without its header."""
    records: int | None = None
    """Every SV and a uniform draw of the other records, this many in all; every record without it."""
    region: tuple[int, int] | None = (25_000_000, 30_000_000)
    """Base pairs of the chromosome; all of it without one."""


COHORTS = {
    "small": Recipe(15_000, 0.33333, "cb88e176451b49003f1d08049eee06fe3227d6f46c025737e03975c2d25c593a", records=10_000),
    "wide": Recipe(120_000, 0.166667, "eaeb416ffda6ef4b9190c4f7a94015672853b469cb35b32f386b26725fbba7dd", records=10_000),
    "full": Recipe(120_000, 0.166667, "80933cf9901445dd0c83a079b8783131e094155cdb6fc7ffc0508e3e3d3d5d71"),
    "large": Recipe(120_000, 0.166667, "f250036caaa7168a612452390b142d4fbd8444ee82a6980c0533c78800ef32ad", records=100_000, region=None),
    "chromosome": Recipe(120_000, 0.166667, "3ab950dfab6f2761ec201f8cd6eb37fdd5229eebce53175c087fd39d5cf36dd8", records=40_000, region=None),
}
"""``wide`` has the records of ``small`` in more people. ``full`` has the people of ``wide`` with every record of the region, and
``large`` and ``chromosome`` records from the whole chromosome."""


def read_founders(path: Path) -> dict[str, str]:
    """The superpopulation of everyone in the pedigree without parents in it."""
    with open(path) as handle:
        column = {name: index for index, name in enumerate(handle.readline().split())}
        rows = [line.split() for line in handle]
    return {row[column["SampleID"]]: row[column["Superpopulation"]] for row in rows if row[column["FatherID"]] == row[column["MotherID"]] == "0"}


def draw_donors(founders: dict[str, str]) -> set[str]:
    rng = np.random.default_rng(SEED)
    donors: set[str] = set()
    for superpop in SUPERPOPS:
        members = sorted(sample for sample, pop in founders.items() if pop == superpop)
        donors.update(members[index] for index in rng.permutation(len(members))[: round(DONOR_FRACTION * len(members))])
    return donors


def record_fields(record) -> tuple[int, int, int, int, int, float, bool, str]:
    """A biallelic record's position, end, allele lengths, length change, map position, whether its ALT is symbolic, and its SV type."""
    alternate, length, kind = record.ALT[0], record.INFO.get("SVLEN"), str(record.INFO.get("SVTYPE") or "")
    symbolic = alternate.startswith("<")
    end = int(record.INFO.get("END") or record.POS + len(record.REF) - 1)
    change = len(alternate) - len(record.REF)
    if symbolic:
        change = int(length) if length is not None else end - record.POS
        change = -abs(change) if kind == "DEL" else change
    return record.POS, end, len(record.REF), abs(int(length)) if symbolic and length is not None else len(alternate), change, float(record.INFO.get("CM")), symbolic, kind


def read_region(task: tuple[str, str, int, int, list[str]]) -> dict[str, np.ndarray]:
    """A region's biallelic records with at least MINIMUM_DONOR_COUNT minor alleles among the ``donors``."""
    from cyvcf2 import VCF

    path, chrom, first, last, donors = task
    vcf = VCF(path, samples=donors, threads=2)
    fields: dict[str, list] = {name: [] for name in ("pos", "end", "ref_len", "alt_len", "len_change", "cm", "symbolic", "svtype", "haplotypes")}
    for record in vcf(f"{chrom}:{first}-{last}"):
        if not first <= record.POS <= last or len(record.ALT) != 1:
            continue
        haplotypes = record.genotype.array()[:, :2].astype(np.uint8).reshape(-1)
        count = int(haplotypes.sum())
        if min(count, haplotypes.size - count) < MINIMUM_DONOR_COUNT:
            continue
        for column, value in zip(fields.values(), (*record_fields(record), haplotypes)):
            column.append(value)
    vcf.close()
    haplotypes = fields.pop("haplotypes")
    return {**{name: np.array(values) for name, values in fields.items()}, "haplotypes": np.array(haplotypes, dtype=np.uint8).reshape(len(haplotypes), 2 * len(donors))}


def overlaps(starts: np.ndarray, ends: np.ndarray, first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """Whether each [first, last) meets any interval; intervals may nest, hence the running largest end."""
    order = np.argsort(starts)
    before = np.searchsorted(starts[order], last, side="left")
    return np.concatenate([[-1], np.maximum.accumulate(ends[order])])[before] > first


def table_rows(path: Path, chrom: str, column: int) -> list[list[str]]:
    with gzip.open(path, "rt") as handle:
        return [fields for fields in (line.rstrip("\n").split("\t") for line in handle) if fields[column] == chrom]


def gene_annotations(path: Path, chrom: str, first: np.ndarray, last: np.ndarray) -> dict[str, np.ndarray]:
    """Whether each span [first, last) meets a transcript and an exon, and log(1 + bases) to the nearest gene start."""
    genes = table_rows(path, chrom, 2)
    start, end = (np.array([int(gene[column]) for gene in genes]) for column in (4, 5))
    exon_start, exon_end = (np.array([int(value) for gene in genes for value in gene[column].rstrip(",").split(",")]) for column in (9, 10))
    sites = np.sort(np.where([gene[3] == "+" for gene in genes], start, end - 1))
    right = np.searchsorted(sites, first)
    after, before = sites[np.minimum(right, sites.size - 1)], sites[np.maximum(right - 1, 0)]
    distance = np.minimum(np.where(after >= first, np.maximum(after - last + 1, 0), first - after), np.abs(first - before))
    return {"in_gene": overlaps(start, end, first, last), "in_exon": overlaps(exon_start, exon_end, first, last), "log_tss_distance": np.log1p(distance)}


def annotate(records: dict[str, np.ndarray], repeats: Path, refseq: Path, chrom: str) -> dict[str, np.ndarray]:
    """``read_region``'s records with their class ``cls`` (0 SNV, 1 indel, 2 indel in a simple repeat, 3 SV), in place of
    ``symbolic``, and their gene annotations."""
    span = records["pos"] - 1, np.maximum(records["end"], records["pos"] + records["ref_len"] - 1)
    simple = np.array([[int(row[2]), int(row[3])] for row in table_rows(repeats, chrom, 1)])
    indel = np.where(overlaps(simple[:, 0], simple[:, 1], *span), 2, 1)
    records = dict(records)
    records["cls"] = np.where(records.pop("symbolic") | (np.abs(records["len_change"]) >= SV_LENGTH), 3, np.where(records["ref_len"] != records["alt_len"], indel, 0)).astype(np.int8)
    return records | gene_annotations(refseq, chrom, *span)


def draw_people(size: int, weights: np.ndarray, test_fraction: float, rng: np.random.Generator) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """The people's table, their expected ancestry proportions and their generations since admixture."""
    group = rng.choice(len(GROUPS), size=size, p=weights)
    proportions = np.zeros((size, len(SUPERPOPS)))
    for index, (_superpop, mean, generations) in enumerate(GROUPS.values()):
        members, support = np.flatnonzero(group == index), np.flatnonzero(mean)
        proportions[np.ix_(members, support)] = (
            rng.dirichlet(DIRICHLET_CONCENTRATION * np.array(mean)[support], size=members.size) if generations else np.array(mean)[support]
        )
    people = {
        "group": group, "group_names": np.array(list(GROUPS)), "sex": rng.integers(0, 2, size=size).astype(np.int8),
        "age": rng.uniform(18.0, 80.0, size=size), "batch": rng.integers(0, 2, size=size).astype(np.int8), "is_test": np.zeros(size, dtype=bool),
    }
    for index in range(len(GROUPS)):
        members = np.flatnonzero(group == index)
        people["is_test"][rng.choice(members, size=round(test_fraction * members.size), replace=False)] = True
    return people, proportions, np.array([generations for _superpop, _mean, generations in GROUPS.values()])[group]


def haplotype_path(
    cm: np.ndarray, proportions: np.ndarray, generations: float, donor_columns: list[np.ndarray], rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One haplotype's segments: first record, donor haplotype and ancestry (Li and Stephens within ancestry tracts)."""
    length = (cm[-1] - cm[0]) / 100.0
    switches = np.sort(rng.uniform(0.0, length, size=rng.poisson(generations * length))) if generations else np.zeros(0)
    edges = np.concatenate([[0.0], switches, [length]])
    starts, donors, ancestries = [], [], []
    for left, right in pairwise(edges):
        ancestry = int(rng.choice(len(SUPERPOPS), p=proportions))
        columns = donor_columns[ancestry]
        count = rng.poisson(4.0 * EFFECTIVE_POPULATION_SIZE / columns.size * (right - left))
        for start in (left, *np.sort(rng.uniform(left, right, size=count))):
            starts.append(start)
            donors.append(int(columns[rng.integers(columns.size)]))
            ancestries.append(ancestry)
    first = np.searchsorted(cm - cm[0], 100.0 * np.array(starts), side="left")
    first[0] = 0
    return first, np.array(donors), np.array(ancestries)


def donor_records(files: dict[str, Path], region: tuple[int, int] | None, workers: int) -> tuple[dict[str, np.ndarray], list[str], dict[str, str]]:
    """The annotated records of the region, or of the whole chromosome, with the donors' ``haplotypes`` [records, 2 * donors]; the
    donors; and the superpopulation of every founder."""
    from cyvcf2 import VCF

    founders = read_founders(files["ped"])
    chosen = draw_donors(founders)
    vcf = VCF(files["vcf"])
    donors = [sample for sample in vcf.samples if sample in chosen]
    if len(donors) < len(chosen):
        raise SystemExit(f"{len(chosen) - len(donors)} donors are not in the VCF")
    first, last = region or (1, dict(zip(vcf.seqnames, vcf.seqlens))[CHROMOSOME])
    edges = np.linspace(first, last + 1, 4 * workers + 1).astype(np.int64)
    regions = [(str(files["vcf"]), CHROMOSOME, int(left), int(right) - 1, donors) for left, right in pairwise(edges)]
    with ProcessPoolExecutor(workers) as pool:
        parts = [part for part in pool.map(read_region, regions) if part["pos"].size]
    records = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    return annotate(records, files["repeats"], files["refseq"], CHROMOSOME), donors, founders


def recipe_records(files: dict[str, Path], recipe: Recipe, workers: int) -> tuple[dict[str, np.ndarray], list[str], dict[str, str]]:
    """``donor_records``, thinned to the recipe's number."""
    records, donors, founders = donor_records(files, recipe.region, workers)
    if recipe.records is not None and recipe.records < records["cls"].size:
        svs, others = np.flatnonzero(records["cls"] == 3), np.flatnonzero(records["cls"] != 3)
        kept = np.sort(np.concatenate([svs, np.random.default_rng(SEED).choice(others, size=recipe.records - svs.size, replace=False)]))
        records = {name: values[kept] for name, values in records.items()}
    return records, donors, founders


def genotypes(
    haplotypes: np.ndarray, cm: np.ndarray, donors: list[str], founders: dict[str, str], proportions: np.ndarray, generations: np.ndarray, rng: np.random.Generator,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """People with these expected ancestry proportions and generations since admixture, a batch at a time: its first person, the sums over
    each one's two haplotypes [people, records] and their realized ancestry. ``haplotypes`` as in ``mosaics``."""
    ancestry = np.repeat([SUPERPOPS.index(founders[donor]) for donor in donors], 2)
    donor_columns = [np.flatnonzero(ancestry == index) for index in range(len(SUPERPOPS))]
    for start in range(0, len(proportions), BATCH):
        rows = np.zeros((min(BATCH, len(proportions) - start), cm.size), dtype=haplotypes.dtype)
        realized = np.zeros((rows.shape[0], len(SUPERPOPS)), dtype=np.float32)
        for index, row in enumerate(rows):
            for _haplotype in range(2):
                begins, columns, ancestries = haplotype_path(cm, proportions[start + index], generations[start + index], donor_columns, rng)
                for begin, stop, column in zip(begins, np.append(begins[1:], cm.size), columns):
                    row[begin:stop] += haplotypes[column, begin:stop]
                np.add.at(realized[index], ancestries, np.diff(np.append(cm[begins], cm[-1])) / 2.0)
        yield start, rows, realized


def mosaics(
    haplotypes: np.ndarray, cm: np.ndarray, donors: list[str], founders: dict[str, str], recipe: Recipe,
) -> tuple[dict[str, np.ndarray], Iterator[tuple[int, np.ndarray, np.ndarray]]]:
    """The people's table and, a batch at a time, its first person, the sums over each one's two haplotypes [people, records] and
    their realized ancestry. ``haplotypes`` [2 * donors, records] holds the donors' alleles, or any other number for each of them."""
    counts = np.array([list(founders.values()).count(superpop) for superpop, _mean, _generations in GROUPS.values()])
    people, proportions, generations = draw_people(recipe.people, counts / counts.sum(), recipe.test_fraction, np.random.default_rng(SEED))
    return people, genotypes(haplotypes, cm, donors, founders, proportions, generations, np.random.default_rng(SEED + int(CHROMOSOME.removeprefix("chr"))))


def build(name: str, folder: Path, workers: int = 8) -> Path:
    """The cohort ``name`` in ``folder``, built unless it is there."""
    out, recipe = folder / name, COHORTS[name]
    if out.exists():
        return out
    records, donors, founders = recipe_records(fetch(folder / "public", list(FILES)), recipe, workers)
    haplotypes = np.ascontiguousarray(records.pop("haplotypes").T)
    print("records:", dict(zip(("SNV", "indel", "repeat", "SV"), np.bincount(records["cls"], minlength=4).tolist())), flush=True)
    people, batches = mosaics(haplotypes, records["cm"], donors, founders, recipe)
    # In memory and written once: columns written to a memory map on a network disk are far slower than the mosaic.
    codes = np.zeros((records["cm"].size, recipe.people), dtype=np.uint8)
    realized = np.zeros((recipe.people, len(SUPERPOPS)), dtype=np.float32)
    for start, rows, ancestries in batches:
        stop = start + rows.shape[0]
        codes[:, start:stop], realized[start:stop] = rows.T * np.uint8(CODES_PER_DOSAGE), ancestries
        print(f"people {stop}/{recipe.people}", flush=True)
    if (found := hashlib.sha256(codes).hexdigest()) != recipe.sha256:
        raise SystemExit(f"these are not the genotypes of the cohort {name}: their sha256 is {found}, not {recipe.sha256}")
    partial = folder / f"{name}.partial"
    partial.mkdir(exist_ok=True)
    np.save(partial / "observed_truth.npy", codes)
    np.savez(partial / "variants.npz", **records)
    np.savez(partial / "samples.npz", realized_proportions=realized / realized.sum(axis=1, keepdims=True), **people)
    partial.replace(out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("name", choices=COHORTS)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    print(build(args.name, args.folder, args.workers))


if __name__ == "__main__":
    main()
