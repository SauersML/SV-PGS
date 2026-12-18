"""How much of a structural variant's part of the genetic variance goes to the small variants nearby, on real haplotypes?

    python -m benchmarks.sv_neighbours measure FOLDER OUT [--workers 16] [--minutes 100]
    python -m benchmarks.sv_neighbours table OUT

``measure`` asks for every structural variant (SV) of chromosome 22 among the founders of the 1000 Genomes how much of its variance, R, the best linear score of the SNVs and indels within 250 kb tells in people left out. ``table``
then says where its effect goes if it is typed with an r2 of q and very many people are fitted: the best linear prediction puts a = (1 - R) / (1 / q - R) on the SV's own record and 1 - a on that score. So of its variance
a stays on its own record and (1 - a) R goes to small variants, and the rest is lost. Typing errors are taken as independent of the neighbours, small variants as typed without error, and effects as independent, so that parts add up.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np

from benchmarks.fetch import fetch
from benchmarks.haplotype_effects import CORE, FEWEST, FOLDS, REACH, WINDOW, by_records, explained, without_means
from benchmarks.prior_study.cohort import CHROMOSOME, annotate, read_region, table_rows

SEED = 20261218
TYPED = (0.98, 0.9, 0.75)
SHARES = (0.05, 0.10, 0.35)
"""The SVs' true share of the genetic variance, assumed: two guesses, and that of the simulated studies."""


def within_repeats(starts: np.ndarray, ends: np.ndarray, first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """Whether one of the repeats [starts, ends) covers at least half of each span [first, last)."""
    return np.array([2 * (np.minimum(ends, right) - np.maximum(starts, left)).max() >= right - left for left, right in zip(first, last)], dtype=bool)


def stretch(records: dict[str, np.ndarray], first: int, groups: np.ndarray, pool: ThreadPoolExecutor) -> list[dict]:
    haplotypes, position = records["haplotypes"], records["pos"]
    structural = records["cls"] == 3
    count = haplotypes.sum(axis=1, dtype=np.int64)
    frequency = np.minimum(count, groups.size - count) / groups.size
    small = np.flatnonzero(~structural)
    small = small[np.concatenate([[True], (haplotypes[small[1:]] != haplotypes[small[:-1]]).any(axis=1)])]
    fold = np.empty(groups.size // 2, dtype=np.int64)
    fold[np.random.default_rng([SEED, first]).permutation(fold.size)] = np.arange(fold.size) % FOLDS
    fold, rows = np.repeat(fold, 2), []
    everybody = np.ones(groups.size, dtype=bool)
    for start in range(first, first + CORE, WINDOW):
        mine = np.flatnonzero(structural & (position >= start) & (position < start + WINDOW))
        near = small[(position[small] >= start - REACH) & (position[small] < start + WINDOW + REACH)]
        if not mine.size or not near.size:
            continue
        found = None
        for one in range(FOLDS):
            told = by_records(haplotypes[near], haplotypes[mine], groups, np.flatnonzero(fold != one), np.flatnonzero(fold == one), pool)
            found = np.zeros((len(told), mine.size, groups.size), dtype=np.float32) if found is None else found
            found[:, :, fold == one] = told
        truth = without_means(haplotypes[mine], groups, everybody).astype(np.float64)
        for at, record in enumerate(mine):
            told = without_means(found[:, at], groups, everybody)
            change = int(records["len_change"][record])
            rows.append({"position": int(position[record]), "svtype": str(records["svtype"][record]), "change": change, "repeat": bool(records["repeat"][record]), "frequency": float(frequency[record]), "variance": 2 * float(np.square(truth[at]).mean()),
                         "told": explained(truth[at], told, groups, fold)})
    return rows


def measure(folder: Path, out: Path, workers: int, minutes: float) -> None:
    from cyvcf2 import VCF

    began, longest = time.perf_counter(), 0.0
    files = fetch(folder / "public", ["vcf", "index", "ped", "repeats", "refseq"])
    with open(files["ped"]) as handle:
        column = {name: at for at, name in enumerate(handle.readline().split())}
        table = [line.split() for line in handle]
    population = {row[column["SampleID"]]: row[column["Population"]] for row in table if row[column["FatherID"]] == row[column["MotherID"]] == "0"}
    vcf = VCF(files["vcf"])
    founders, length = [name for name in vcf.samples if name in population], dict(zip(vcf.seqnames, vcf.seqlens))[CHROMOSOME]
    groups = np.repeat(np.unique([population[name] for name in founders], return_inverse=True)[1], 2)
    repeats = np.array([[int(row[2]), int(row[3])] for row in table_rows(files["repeats"], CHROMOSOME, 1)])
    out.mkdir(parents=True, exist_ok=True)
    # The two stretches that were measured before come first, as a check.
    order = sorted(range(16_000_000, length - CORE, CORE), key=lambda first: (first not in (18_000_000, 20_000_000), first))
    with ThreadPoolExecutor(workers) as pool, ProcessPoolExecutor(min(workers, 8)) as readers:
        for first in order:
            if (out / f"{first}.json").exists():
                continue
            started = time.perf_counter()
            if started - began + 1.2 * longest > 60 * minutes:
                break
            edges = np.linspace(max(1, first - REACH), first + CORE + REACH, 9).astype(np.int64)
            parts = [part for part in readers.map(read_region, [(str(files["vcf"]), CHROMOSOME, int(left), int(right) - 1, founders) for left, right in pairwise(edges)]) if part["pos"].size]
            records = annotate({name: np.concatenate([part[name] for part in parts]) for name in parts[0]}, files["repeats"], files["refseq"], CHROMOSOME)
            structural = np.flatnonzero(records["cls"] == 3)
            records["repeat"] = np.zeros(records["pos"].size, dtype=bool)
            records["repeat"][structural] = within_repeats(repeats[:, 0], repeats[:, 1], records["pos"][structural] - 1, np.maximum(records["end"], records["pos"] + records["ref_len"] - 1)[structural])
            count = records["haplotypes"].sum(axis=1, dtype=np.int64)
            kept = np.flatnonzero(np.minimum(count, groups.size - count) >= FEWEST)
            rows = stretch({name: values[kept] for name, values in records.items()}, first, groups, pool)
            (out / f"{first}.json").write_text(json.dumps(rows))
            longest = max(longest, time.perf_counter() - started)
            print("STRETCH", first, "records", kept.size, "SVs", len(rows), f"{time.perf_counter() - started:.0f} s", flush=True)
    table_of(out)


def kind_of(row: dict) -> str:
    if row["repeat"]:
        return "in a tandem repeat"
    if row["svtype"] == "DUP":
        return "duplication"
    if row["svtype"] == "INS":
        return "insertion"
    if row["svtype"] == "INV" or row["change"] == 0:
        return "other"
    return "deletion" if row["change"] < 0 else "insertion"


def table_of(out: Path) -> None:
    rows = [row for path in sorted(out.glob("[0-9]*.json"), key=lambda path: int(path.stem)) for row in json.loads(path.read_text())]
    with (out / "neighbours.tsv").open("w") as handle:
        print("kind", *rows[0], sep="\t", file=handle)
        for row in rows:
            print(kind_of(row), *(f"{value:.4g}" if isinstance(value, float) else value for value in row.values()), sep="\t", file=handle)
    kind, place = np.array([kind_of(row) for row in rows]), np.array([row["position"] // 1_000_000 for row in rows])
    frequency, told, weight = (np.array([row[name] for row in rows]) for name in ("frequency", "told", "variance"))
    told = np.clip(told, 0.0, 0.9999)
    bins = {"all": (0.0, 1.0), "under 1 %": (0.0, 0.01), "1 to 5 %": (0.01, 0.05), "from 5 %": (0.05, 1.0)}
    with (out / "parts.tsv").open("w") as handle:
        print("kind", "frequency", "typed_r2", "SVs", "of_the_variance", "told_average", "on_small_average", "error", "own_average", "lost_average", "on_small_median", "on_small_median_from_1_percent", *(f"of_small_at_{share}" for share in SHARES), sep="\t", file=handle)
        for name in ("all", *sorted(set(kind))):
            for label, (low, high) in bins.items():
                mine = ((kind == name) | (name == "all")) & (frequency >= low) & (frequency < high)
                if mine.sum() < 5:
                    continue
                for typed in TYPED:
                    own = (1 - told) / (1 / typed - told)
                    small = (1 - own) * told
                    mean = lambda values, chosen=mine: float(weight[chosen] @ values[chosen] / weight[chosen].sum())  # noqa: E731
                    left = np.array([mean(small, mine & (place != one)) for one in np.unique(place[mine]) if (mine & (place != one)).any()])
                    error = np.sqrt((left.size - 1) / left.size * np.square(left - left.mean()).sum()) if left.size > 1 else np.nan
                    often = mine & (frequency >= 0.01)
                    part = float(weight[mine].sum() / weight.sum())
                    # Of what small variants are given, the part that these SVs' effects make up, if all SVs hold ``share`` in truth and every unit of an SV's variance counts alike.
                    whole = mean(small, np.ones(len(rows), dtype=bool))
                    of_small = [share * part * mean(small) / (1 - share + share * whole) for share in SHARES]
                    print(name, label, typed, int(mine.sum()), *(f"{value:.4f}" for value in (part, mean(told), mean(small), error, mean(own), 1 - mean(own) - mean(small), np.median(small[mine]), np.median(small[often]) if often.any() else np.nan, *of_small)), sep="\t", file=handle)
    print((out / "parts.tsv").read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("measure")
    run.add_argument("folder", type=Path)
    run.add_argument("out", type=Path)
    run.add_argument("--workers", type=int, default=16)
    run.add_argument("--minutes", type=float, default=100.0, help="no stretch begins that would end later")
    commands.add_parser("table").add_argument("out", type=Path)
    given = parser.parse_args()
    if given.command == "measure":
        measure(given.folder, given.out, given.workers, given.minutes)
    else:
        table_of(given.out)


if __name__ == "__main__":
    main()
