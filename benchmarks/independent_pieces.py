"""How many independent pieces does the genome of real people have, and how well does a fit know a trait's variance?

    uv run --with cyvcf2 python -m benchmarks.independent_pieces --panels PANELS --people PED --out OUT.tsv [--windows 120] [--megabases 5] [--workers 16]

``PANELS`` holds the phased 1000 Genomes panel, a file and its index for each chromosome, and ``PED`` its people (``fetch.FILES``). Windows are drawn at
random over the autosomes. With x_j the standardized records less ten principal components of the people, P of them in the genome,

    pieces = P^2 / sum_{j, k} (x_j'x_k / n)^2,

the sum over pairs in one window, less what chance adds with so few people. Were the records in blocks of copies, it would be the number of blocks.
A prior of strength g spreads g times the noise evenly over the records. ``curvature`` is the second derivative of the evidence in the log variance for N
people, sum_k (w_k / (1 + w_k))^2 / 2 with w_k = g N l_k / P and l_k the eigenvalues of a window's LD; from it follows what a fit can bear
(``window_directions``). ``OUT`` has a row for each group of people and least frequency, with standard errors from leaving out one window at a time.
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

AUTOSOMES = (249, 242, 198, 190, 182, 171, 159, 145, 138, 134, 135, 133, 114, 107, 102, 90, 83, 80, 59, 64, 47, 51)
"""Megabases of chromosomes 1 to 22."""
COMPONENTS, FEWEST_COPIES = 10, 5
FREQUENCIES = (0.05, 0.01, 0.0)
"""The least frequency of the rarer allele; at 0 every record with ``FEWEST_COPIES`` of it in the group."""
CASES = ((100_000, 0.3), (100_000, 1.0), (12_000, 0.3), (12_000, 1.0))


def gram(dosages: np.ndarray, least: float) -> np.ndarray:
    """X'X [people, people] of the standardized records whose rarer allele is frequent enough."""
    people = dosages.shape[1]
    copies = dosages.sum(axis=1, dtype=np.int64)
    copies = np.minimum(copies, 2 * people - copies)
    total = np.zeros((people, people), dtype=np.float64)
    kept = np.flatnonzero(copies >= max(FEWEST_COPIES, 2 * people * least))
    for first in range(0, kept.size, 8192):
        part = dosages[kept[first : first + 8192]].astype(np.float32)
        part -= part.mean(axis=1, keepdims=True)
        spread = part.std(axis=1, keepdims=True)
        part = part[spread[:, 0] > 0] / spread[spread[:, 0] > 0]
        total += part.T @ part
    return total.astype(np.float32)


def window(panels: Path, people: list[str], groups: dict[str, list[str]], megabases: float, index: int) -> dict[tuple[str, float], np.ndarray]:
    from cyvcf2 import VCF

    rng = np.random.default_rng([3, index])
    chromosome = int(rng.choice(22, p=np.array(AUTOSOMES) / sum(AUTOSOMES))) + 1
    start = int(rng.integers(0, int((AUTOSOMES[chromosome - 1] - megabases) * 1e6)))
    panel = VCF(str(next(panels.glob(f"*chr{chromosome}.*vcf.gz"))), samples=people, gts012=True)
    dosages = []
    for variant in panel(f"chr{chromosome}:{start + 1}-{start + int(megabases * 1e6)}"):
        copies = variant.INFO.get("AC")
        if len(variant.ALT) == 1 and (not isinstance(copies, int) or copies >= FEWEST_COPIES):
            dosages.append(variant.gt_types.astype(np.int8))
    read = {name: place for place, name in enumerate(panel.samples)}
    dosages = np.array(dosages, dtype=np.int8).reshape(len(dosages), len(read))
    print(f"window {index}: chromosome {chromosome} from {start / 1e6:.1f} Mb, {len(dosages)} records", flush=True)
    return {(name, least): gram(dosages[:, [read[one] for one in members]], least) for name, members in groups.items() for least in FREQUENCIES}


def without_components(grams: list[np.ndarray], leading: np.ndarray) -> list[np.ndarray]:
    kept = []
    for each in grams:
        each = each.astype(np.float64)
        each -= leading @ (leading.T @ each)
        kept.append(each - (each @ leading) @ leading.T)
    return kept


def measured(grams: list[np.ndarray], components: int, windows_in_genome: float) -> dict[str, tuple[float, float]]:
    """``pieces`` and ``curvature`` from the windows' X'X, less the components, each with its standard error."""
    people = grams[0].shape[0]
    free = people - 1 - components
    records = np.array([np.trace(each) for each in grams]) / people
    pairs = np.array([np.sum(each**2) for each in grams]) / people**2
    # Two unrelated records have a squared correlation of 1 / free.
    pairs = pairs - records**2 / free
    values = [np.maximum(np.linalg.eigvalsh(each), 0.0) / people for each in grams]

    def of(chosen: np.ndarray) -> list[float]:
        genome = windows_in_genome * records[chosen].mean()
        found = [windows_in_genome * records[chosen].mean() ** 2 / pairs[chosen].mean()]
        for size, strength in CASES:
            scale = strength * size / genome
            each = np.array([0.5 * np.sum((scale * values[one] / (1 + scale * values[one])) ** 2) for one in chosen])
            # What chance adds to the squares, damped as the squares themselves are.
            plain = np.array([0.5 * np.sum((scale * values[one]) ** 2) for one in chosen])
            chance = 0.5 * scale**2 * records[chosen] ** 2 / free * np.divide(each, plain, out=np.ones_like(each), where=plain > 0)
            found.append(windows_in_genome * float((each - chance).mean()))
        return found

    every = np.arange(len(grams))
    whole, less = np.array(of(every)), np.array([of(np.delete(every, one)) for one in every])
    errors = np.sqrt((every.size - 1) / every.size * ((less - less.mean(axis=0)) ** 2).sum(axis=0))
    names = ["pieces", *(f"curvature, {size} people, g {strength:g}" for size, strength in CASES)]
    return {name: (float(value), float(error)) for name, value, error in zip(names, whole, errors)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--people", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--windows", type=int, default=120)
    parser.add_argument("--megabases", type=float, default=5.0)
    parser.add_argument("--workers", type=int, default=16)
    given = parser.parse_args()
    with open(given.people) as handle:
        rows = [row for row in csv.DictReader(handle, delimiter=" ") if row["FatherID"] == row["MotherID"] == "0"]
    groups = {name: [row["SampleID"] for row in rows if row["Superpopulation"] in name.split("+")] for name in ("EUR", "AFR", "EUR+AFR+EAS+SAS+AMR")}
    everybody = [row["SampleID"] for row in rows]
    with ProcessPoolExecutor(given.workers) as pool:
        found = list(pool.map(partial(window, given.panels, everybody, groups, given.megabases), range(given.windows)))
    with open(given.out, "w") as out:
        print("group", "people", "least_frequency", "measure", "value", "se", sep="\t", file=out)
        for name, members in groups.items():
            leading = np.linalg.eigh(sum(each[name, FREQUENCIES[0]].astype(np.float64) for each in found))[1][:, -COMPONENTS:]
            for least in FREQUENCIES:
                grams = without_components([each[name, least] for each in found], leading)
                for measure, (value, error) in measured(grams, COMPONENTS, sum(AUTOSOMES) / given.megabases).items():
                    print(name, len(members), least, measure, f"{value:.5g}", f"{error:.2g}", sep="\t", file=out, flush=True)


if __name__ == "__main__":
    main()
