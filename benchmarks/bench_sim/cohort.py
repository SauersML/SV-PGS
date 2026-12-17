"""The cohort of bench_sim: mosaics of the public 1000 Genomes haplotypes, with a separate panel to impute from.

    python -m benchmarks.bench_sim.cohort --vcf <phased panel> --ped <pedigree> --repeats <UCSC simpleRepeat> --chrom chr22 --out <cohort>

People are drawn as in ``prior_study.cohort``. Here every record is kept that three donor haplotypes carry, and the
founders who are no donors become the imputation's reference. Needs cyvcf2. Writes to <cohort>/<chrom>:

- ``truth_G.npy``: uint8 [records, people], the ALT count; ``truth_hapA.npy``: that of the first haplotype.
- ``variants.npz``: each record's place, alleles, class (0 SNV, 1 indel, 2 indel in a simple repeat, 3 SV) and frequency.
- ``samples.npz``: each person's ancestry group and proportions, sex, age, batch, and whether they are held out.
- ``panel_haps.npy`` and ``panel_samples.txt``: the other founders' haplotypes and names.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np
from cyvcf2 import VCF

from benchmarks.prior_study.cohort import (
    BATCH, GROUPS, MINIMUM_DONOR_COUNT, SEED, SUPERPOPS, SV_LENGTH, draw_donors, draw_people, haplotype_path, overlaps, read_founders, table_rows,
)

TEST_FRACTION = 0.2


def read_region(task: tuple[str, str, int, int, list[str]]) -> dict[str, np.ndarray]:
    """A region's biallelic records and the haplotypes of ``samples``, who are in the file's order."""
    path, chrom, first, last, samples = task
    vcf = VCF(path, samples=samples, threads=2)
    names = ("pos", "end", "ref_len", "alt_len", "len_change", "cm", "symbolic", "svtype", "refs", "alts")
    fields: dict[str, list] = {name: [] for name in names}
    haplotypes = []
    for record in vcf(f"{chrom}:{first}-{last}"):
        if not first <= record.POS <= last or len(record.ALT) != 1:
            continue
        alternate, length, kind = record.ALT[0], record.INFO.get("SVLEN"), str(record.INFO.get("SVTYPE") or "")
        symbolic = alternate.startswith("<")
        end = int(record.INFO.get("END") or record.POS + len(record.REF) - 1)
        change = len(alternate) - len(record.REF)
        if symbolic:
            change = int(length) if length is not None else end - record.POS
            change = -abs(change) if kind == "DEL" else change
        values = (record.POS, end, len(record.REF), abs(int(length)) if symbolic and length is not None else len(alternate), change,
                  float(record.INFO.get("CM")), symbolic, kind, record.REF, alternate)
        for column, value in zip(fields.values(), values, strict=True):
            column.append(value)
        haplotypes.append(record.genotype.array()[:, :2].astype(np.uint8).reshape(-1))
    vcf.close()
    return {name: np.array(values) for name, values in fields.items()} | {"haplotypes": np.array(haplotypes, dtype=np.uint8).reshape(-1, 2 * len(samples))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("vcf", "ped", "repeats", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--chrom", required=True)
    parser.add_argument("--size", type=int, default=50_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--truth-only", action="store_true", help="leave out truth_hapA.npy, which only the Beagle arm reads, for half the memory")
    args = parser.parse_args()
    out = args.out / args.chrom
    out.mkdir(parents=True)

    founders = read_founders(args.ped)
    vcf = VCF(args.vcf)
    samples = [sample for sample in vcf.samples if sample in founders]
    if len(samples) < len(founders):
        raise SystemExit(f"{len(founders) - len(samples)} founders are not in the VCF")
    chosen = draw_donors(founders)
    is_donor = np.array([sample in chosen for sample in samples])
    (out / "panel_samples.txt").write_text("".join(f"{sample}\n" for sample in samples if sample not in chosen))

    edges = np.linspace(1, dict(zip(vcf.seqnames, vcf.seqlens))[args.chrom] + 1, 4 * args.workers + 1).astype(np.int64)
    regions = [(str(args.vcf), args.chrom, int(left), int(right) - 1, samples) for left, right in pairwise(edges)]
    with ProcessPoolExecutor(args.workers) as pool:
        parts = [part for part in pool.map(read_region, regions) if part["pos"].size]
    records = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    del parts
    haplotypes = records.pop("haplotypes")
    donors, panel = haplotypes[:, np.repeat(is_donor, 2)], haplotypes[:, np.repeat(~is_donor, 2)]
    del haplotypes
    counts = donors.sum(axis=1, dtype=np.int64)
    kept = np.minimum(counts, donors.shape[1] - counts) >= MINIMUM_DONOR_COUNT
    records = {name: values[kept] for name, values in records.items()}
    np.save(out / "panel_haps.npy", panel[kept])
    del panel
    donors = np.ascontiguousarray(donors[kept].T)

    repeats = np.array([[int(row[2]), int(row[3])] for row in table_rows(args.repeats, args.chrom, 1)])
    span = records["pos"] - 1, np.maximum(records["end"], records["pos"] + records["ref_len"] - 1)
    records["in_repeat"] = overlaps(repeats[:, 0], repeats[:, 1], *span)
    structural = records.pop("symbolic") | (np.abs(records["len_change"]) >= SV_LENGTH)
    small = np.where(records["ref_len"] == records["alt_len"], 0, np.where(records["in_repeat"], 2, 1))
    records["cls"] = np.where(structural, 3, small).astype(np.int8)
    ancestry = np.repeat([SUPERPOPS.index(founders[sample]) for sample, donor in zip(samples, is_donor) if donor], 2)
    records["superpop_af"] = np.array([donors[ancestry == index].mean(axis=0) for index in range(len(SUPERPOPS))], dtype=np.float32)
    np.savez(out / "variants.npz", donor_ac=counts[kept], donor_an=donors.shape[0], **records)
    print("records:", dict(zip(("SNV", "indel", "repeat", "SV"), np.bincount(records["cls"], minlength=4).tolist())), flush=True)

    shares = np.array([list(founders.values()).count(superpop) for superpop, _mean, _generations in GROUPS.values()])
    people, proportions, generations = draw_people(args.size, shares / shares.sum(), TEST_FRACTION, np.random.default_rng(SEED))
    donor_columns = [np.flatnonzero(ancestry == index) for index in range(len(SUPERPOPS))]
    cm, count = records["cm"], records["cm"].size
    along = cm - cm[0]
    rng = np.random.default_rng(SEED + int(args.chrom.removeprefix("chr")))
    # In memory and written once: columns written to a memory map on a network disk are far slower than the mosaic.
    truth = np.zeros((count, args.size), dtype=np.uint8)
    first_haplotypes = None if args.truth_only else np.zeros_like(truth)
    realized = np.zeros((args.size, len(SUPERPOPS)), dtype=np.float32)
    for start in range(0, args.size, BATCH):
        rows = np.zeros((2, min(BATCH, args.size - start), count), dtype=np.uint8)
        for person in range(start, start + rows.shape[1]):
            for haplotype in rows[:, person - start]:
                begins, columns, ancestries = haplotype_path(cm, proportions[person], generations[person], donor_columns, rng)
                for begin, stop, column in zip(begins, np.append(begins[1:], count), columns):
                    haplotype[begin:stop] = donors[column, begin:stop]
                np.add.at(realized[person], ancestries, np.diff(np.append(along[begins], along[-1])) / 2.0)
        truth[:, start:start + BATCH] = rows.sum(axis=0, dtype=np.uint8).T
        if first_haplotypes is not None:
            first_haplotypes[:, start:start + BATCH] = rows[0].T
        print(f"people {min(start + BATCH, args.size)}/{args.size}", flush=True)
    np.save(out / "truth_G.npy", truth)
    if first_haplotypes is not None:
        np.save(out / "truth_hapA.npy", first_haplotypes)
    np.savez(out / "samples.npz", realized_proportions=realized / realized.sum(axis=1, keepdims=True), **people)


if __name__ == "__main__":
    main()
