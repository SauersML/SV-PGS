"""What a model loses on people whose structural variants were called in another way, and how much of it a near record gives back.

    python -m benchmarks.called_twice OWN.vcf.gz OTHER.vcf.gz PANEL.vcf.gz PED --out called_twice.tsv

OWN and OTHER are two lists of SVs of the same people, PANEL has their small variants, all with an index, and PED says who is whose child. ``benchmarks.fetch`` brings the last two. For
``results/sv_losses/called_twice.tsv`` the first two were, under https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections,

    HGSVC2/release/v2.0/PanGenie_results/20201217_pangenie_merged_bi_nosnvs.vcf.gz
    1000G_2504_high_coverage/working/20210124.SV_Illumina_Integration/1KGP_3202.gatksv_svtools_novelins.freeze_V3.wAF.vcf.gz

and a run takes 7 minutes on 4 processors. The model was fitted on OWN's records and meets a person who has OTHER's.
A record of OTHER is near one of OWN if the two fit by kind, place and size, by the rules of ``sv_pairs``, and neither fits a second one.

Every SV of OWN is told from the small variants around it by ridge regression, in people who weren't in the regression, and so is its near record. ``told`` is the part of its variance that comes back like that,
``added`` what the near record tells beyond it: the squared correlation of the two remainders, times what is left. Everything is within ancestries. ``back`` is the sum of ``added`` over that of what small variants
don't tell, each SV counted by what it is worth in a score: how much of what is lost without the SVs a near record gives back.

Beside ``called_twice.tsv`` goes a second table, ``called_twice.each.tsv``, with one line for each SV of both lists. ``neighbours_told`` reads it.
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
from cyvcf2 import VCF

from all_of_us.gatksv_source import COPY_NUMBER_FILTER, GatksvSource
from all_of_us.sv_pairs import MAXIMUM_BREAKPOINT_DISTANCE, MINIMUM_RECIPROCAL_OVERLAP, MINIMUM_SIZE_RATIO
from benchmarks.prior_study.cohort import read_founders
from sv_pgs.effect_law import FREQUENCY_SLOPE
from sv_pgs.variant_typing import COMMUNITY_SV_MINIMUM_LENGTH, sequence_resolved_kind_and_length

BORDERS, BINS = (0.001, 0.01, 0.05), ("under 0.1%", "0.1 to 1%", "1 to 5%", "over 5%")
AROUND, STEP, PIECE = 250_000, 200_000, 5_000_000
"""Bases on both sides of an SV whose small variants tell it, those that are told at once, and those left out at once for the standard error."""
FOLDS, COMMON = 4, 0.01
RIDGE = np.geomspace(1e-3, 1e2, 11)
"""Of the mean diagonal of the relationship matrix; each record takes the one with the best generalised cross-validation."""
COLUMNS = ("way", "type", "frequency", "records", "near", "of them the same place and size", "r2 of a near one", "told", "told of the near ones", "back", "back se")


class Event(NamedTuple):
    """Where an SV changes the genome: from ``start`` up to ``end``, which is ``start`` for an insertion, and how many bases it takes, adds or turns."""

    kind: str
    start: int
    end: int
    size: int


def event(position: int, ref: str, alt: str, kind: str, end: int | None, length: int | None) -> Event | None:
    """None if nothing says how large it is."""
    if alt.isalpha():
        kind, size = sequence_resolved_kind_and_length(ref, alt)
        first = position + (ref[0] == alt[0])
        return Event(kind, first, first + (int(size) if kind == "DEL" else 0), int(size)) if kind in ("DEL", "INS") else None
    if kind == "INS":
        return Event(kind, position + 1, position + 1, length) if length else None
    end = end or position + (length or 0)
    return Event(kind, position + 1, end + 1, end - position) if kind in ("DEL", "DUP", "INV") and end > position else None


def near(own: list[Event], other: list[Event]) -> np.ndarray:
    """For each of ``own`` the one of ``other`` that fits it and fits no second one, -1 for none. What one list calls the copy of a piece the other may call the insertion of its bases, at either end of it."""
    (kind, start, end, size), (kinds, starts, ends, sizes) = ((np.array(column) for column in zip(*events)) for events in (own, other))
    kind, start, end, size = kind[:, None], start[:, None], end[:, None], size[:, None]
    alike = (kind == kinds) | (np.isin(kind, ("INS", "DUP")) & np.isin(kinds, ("INS", "DUP")))
    apart = np.minimum.reduce([np.abs(one - two) for one in (start, end) for two in (starts, ends)])
    shared = np.minimum(end, ends) - np.maximum(start, starts)
    fits = alike & (np.minimum(size, sizes) >= MINIMUM_SIZE_RATIO * np.maximum(size, sizes))
    fits &= np.where((kind == "INS") | (kinds == "INS"), apart <= MAXIMUM_BREAKPOINT_DISTANCE, shared >= MINIMUM_RECIPROCAL_OVERLAP * np.maximum(size, sizes))
    single = fits & (fits.sum(axis=0) == 1)
    return np.where((fits.sum(axis=1) == 1) & single.any(axis=1), single.argmax(axis=1), -1)


def structural(path: Path, chromosome: str, people: list[str]) -> tuple[list[Event], np.ndarray]:
    """The SVs of a list that a fit would take and whose size is known, and everybody's ALT alleles, NaN where nobody knows."""
    vcf = VCF(str(path), gts012=True, samples=people)
    order, events, genotypes = [vcf.samples.index(name) for name in people], [], []
    for record in vcf:  # a list cut to one chromosome has no index
        if record.CHROM != chromosome:
            continue
        if len(record.ALT) != 1 or (alt := str(record.ALT[0])).isalpha() and abs(len(alt) - len(record.REF)) < COMMUNITY_SV_MINIMUM_LENGTH:
            continue
        kind = record.INFO.get("SVTYPE") or ("DEL" if len(alt) < len(record.REF) else "INS")
        filters = tuple((record.FILTER or "PASS").split(";"))
        info = {name: value for name in ("END", "SVLEN", "SVTYPE") if (value := record.INFO.get(name)) is not None}
        if kind == "CNV" or COPY_NUMBER_FILTER in filters or GatksvSource._skip_reason(SimpleNamespace(ALT=[alt], INFO=info), kind, filters, False) is not None:
            continue
        end, length = (None if name not in info else abs(int(info[name])) for name in ("END", "SVLEN"))
        found, codes = event(record.POS, record.REF, alt, kind, end, length), record.gt_types[order].astype(np.float32)
        codes[codes == 3] = np.nan
        if found is not None and np.nanstd(codes) > 0.0:
            events.append(found)
            genotypes.append(codes)
    return events, np.array(genotypes)


def small(path: Path, region: str, people: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """The common small variants of a region."""
    vcf = VCF(str(path), gts012=True, samples=people)
    order, first, positions, genotypes = [vcf.samples.index(name) for name in people], int(region.partition(":")[2].partition("-")[0]), [], []
    for record in vcf(region):
        if record.POS < first or len(record.ALT) != 1 or not record.ALT[0].isalpha() or abs(len(record.ALT[0]) - len(record.REF)) >= COMMUNITY_SV_MINIMUM_LENGTH:
            continue
        codes = record.gt_types[order]
        if codes.max() < 3 and COMMON <= codes.mean() / 2 <= 1 - COMMON:
            positions.append(record.POS)
            genotypes.append(codes.astype(np.int8))
    return np.array(positions, dtype=np.int64), np.array(genotypes, dtype=np.int8).reshape(len(positions), len(people))


def within(genotypes: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """[people, records] as distances from the mean of the person's ancestry; who has no genotype has that mean."""
    out = np.array(genotypes.T, dtype=np.float64)
    for group in range(groups.max() + 1):
        there = groups == group
        known = np.isfinite(out[there])
        mean = np.where(known, out[there], 0.0).sum(axis=0) / np.maximum(known.sum(axis=0), 1)
        out[there] = np.where(known, out[there] - mean, 0.0)
    return out


def told(beside: np.ndarray, records: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """``records`` [people, records] told from ``beside`` [people, small variants], everybody by the others' regression."""
    beside = beside[:, np.ptp(beside, axis=0) > 0.0]
    if not beside.shape[1]:
        return np.zeros_like(records)
    beside = beside / beside.std(axis=0)
    relation, out = beside @ beside.T / beside.shape[1], np.zeros_like(records)
    for left_out in range(FOLDS):
        others, here = np.flatnonzero(fold != left_out), np.flatnonzero(fold == left_out)
        values, vectors = np.linalg.eigh(relation[np.ix_(others, others)])
        values, turned = np.maximum(values, 0.0), vectors.T @ records[others]
        ridge = RIDGE * values.mean()
        kept = ridge[:, None] / (values + ridge[:, None])
        best = np.argmin((kept**2 @ turned**2) / kept.sum(axis=1)[:, None] ** 2, axis=0)
        out[here] = relation[np.ix_(here, others)] @ vectors @ (turned / (values[:, None] + ridge[best]))
    return out


SHARED: dict[str, np.ndarray] = {}
"""The small variants, for the processes that tell SVs from them."""


def stretch(first: int, own: np.ndarray, other: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """For the SVs in a stretch, ``own``, with the near record of each in ``other``, NaN where it has none: r2 with it, the part that small variants tell, and what the near one adds."""
    from_, to = np.searchsorted(SHARED["position"], (first - AROUND, first + STEP + AROUND))
    records = np.concatenate([within(part, groups) for part in (own, other)], axis=1)
    rest = records - told(within(SHARED["genotypes"][from_:to].astype(np.float32), groups), records, np.random.default_rng(1).permutation(groups.size) % FOLDS)
    whole, left = (records**2).sum(axis=0), (rest**2).sum(axis=0)
    mine, theirs = np.arange(own.shape[0]), np.arange(own.shape[0]) + own.shape[0]

    def r2(values: np.ndarray, sums: np.ndarray) -> np.ndarray:
        return (values[:, mine] * values[:, theirs]).sum(axis=0) ** 2 / np.maximum(sums[mine] * sums[theirs], 1e-300)

    known = np.clip(1.0 - left[mine] / np.maximum(whole[mine], 1e-300), 0.0, 1.0)
    return np.column_stack([r2(records, whole), known, r2(rest, left) * (1.0 - known)])


def summary(way: str, rows: list[dict[str, object]]) -> list[dict[str, object]]:
    out = []
    for kind in ("all", *sorted({str(row["type"]) for row in rows})):
        for frequency in ("all", *BINS):
            chosen = [row for row in rows if kind in ("all", row["type"]) and frequency in ("all", row["frequency"])]
            if not chosen:
                continue
            worth, found, same, r2, known, added = (np.array([row[name] for row in chosen], dtype=np.float64) for name in ("worth", "near", "same", "r2", "told", "added"))
            piece, matched = np.array([row["piece"] for row in chosen]), max(float(worth @ found), 1e-300)
            back = [float(worth[part] @ added[part] / max(worth[part] @ (1.0 - known[part]), 1e-300)) for part in (np.ones(piece.size, dtype=bool), *(piece != one for one in np.unique(piece)))]
            pieces = len(back) - 1
            error = np.sqrt((pieces - 1) / pieces * np.sum((np.array(back[1:]) - np.mean(back[1:])) ** 2)) if pieces > 1 else np.nan
            values = matched / worth.sum(), worth @ same / matched, worth @ (found * r2) / matched, worth @ known / worth.sum(), worth @ (found * known) / matched, back[0], error
            out.append(dict(zip(COLUMNS, (way, kind, frequency, len(chosen), *(f"{value:.4f}" for value in values)), strict=True)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("own", "other", "panel", "ped"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--chromosome", default="chr22")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    given = parser.parse_args()
    founders = read_founders(given.ped)
    people = sorted(set.intersection(set(founders), *(set(VCF(str(path)).samples) for path in (given.own, given.other, given.panel))))
    groups = np.unique([founders[name] for name in people], return_inverse=True)[1]
    vcf = VCF(str(given.panel))
    edges = range(1, dict(zip(vcf.seqnames, vcf.seqlens))[given.chromosome] + 1, 2_000_000)
    print(len(people), "unrelated people", flush=True)
    with ProcessPoolExecutor(given.workers) as pool:
        lists = [pool.submit(structural, path, given.chromosome, people) for path in (given.own, given.other)]
        parts = [pool.submit(small, given.panel, f"{given.chromosome}:{edge}-{edge + 1_999_999}", people) for edge in edges]
        (own, own_genotypes), (other, other_genotypes) = (part.result() for part in lists)
        SHARED["position"], SHARED["genotypes"] = (np.concatenate(columns) for columns in zip(*(part.result() for part in parts)))
    print(len(own), "and", len(other), "SVs,", SHARED["position"].size, "common small variants", flush=True)
    place, events, codes = near(own, other), own + other, np.concatenate([own_genotypes, other_genotypes])
    partner, paired = np.full(len(events), -1), np.flatnonzero(place >= 0)
    partner[paired], partner[len(own) + place[paired]] = len(own) + place[paired], paired
    beside, number = np.where((partner >= 0)[:, None], codes[partner], np.nan), np.array([one.start for one in events]) // STEP
    results = np.zeros((len(events), 3))
    with ProcessPoolExecutor(given.workers) as pool:
        stretches = [np.flatnonzero(number == one) for one in np.unique(number)]
        jobs = [pool.submit(stretch, int(number[here[0]]) * STEP, codes[here], beside[here], groups) for here in stretches]
        for here, job in zip(stretches, jobs, strict=True):
            results[here] = job.result()
    frequency = np.nanmean(codes, axis=1) / 2
    rarer, worth = np.minimum(frequency, 1 - frequency), (2 * frequency * (1 - frequency)) ** (1.0 + FREQUENCY_SLOPE[0])
    svs: list[dict[str, object]] = [
        {
            "type": one.kind, "frequency": BINS[int(np.searchsorted(BORDERS, share, side="right"))], "worth": value, "piece": one.start // PIECE, "near": row >= 0,
            "same": row >= 0 and one[1:] == events[row][1:], "r2": r2, "told": known, "added": added,
        }
        for one, share, value, row, (r2, known, added) in zip(events, rarer, worth, partner, results, strict=True)
    ]
    rows = summary("OWN in OTHER", svs[: len(own)]) + summary("OTHER in OWN", svs[len(own) :])
    with open(given.out, "w", encoding="utf-8", newline="") as sink:
        table = csv.DictWriter(sink, COLUMNS, delimiter="\t", lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    with open(given.out.with_suffix(".each.tsv"), "w", encoding="utf-8", newline="") as sink:
        each = csv.writer(sink, delimiter="\t", lineterminator="\n")
        each.writerow(("list", "number", "kind", "start", "end", "size", "frequency", "partner", "worth", "r2", "told", "added"))
        for number_of_one, (one, share, value, row, measured) in enumerate(zip(events, rarer, worth, partner, results, strict=True)):
            numbers = (f"{value:.5g}", *(f"{part:.4f}" for part in measured))
            each.writerow(("own" if number_of_one < len(own) else "other", number_of_one, *one, f"{share:.5f}", row, *numbers))


if __name__ == "__main__":
    main()
