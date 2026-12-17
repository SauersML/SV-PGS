"""How far does LD reach in simulated people, beside real ones?

    uv run --with msprime --with cyvcf2 python -m benchmarks.ld_reach --panels PANELS --people PED --maps MAPS --out OUT.tsv [--windows 100] [--workers 8]

``PANELS`` holds the phased 1000 Genomes panel, a file and its index for each chromosome, ``PED`` its people and ``MAPS`` is the zip file with
Beagle's recombination maps (``fetch.FILES``). From random windows of 2 Mb over all autosomes it takes the unrelated people of ``GROUP`` and the
variants that at least 5% of their copies carry. As many people are drawn from each simulation, in as many windows. ``SOURCES`` says which rates
each simulation has. r2 is that of two variants' allele counts, less what chance adds with so few people:
r2 - (1 - r2) / (people - 2). ``OUT`` has a row for each source and distance: the mean over windows and its standard error.
"""
from __future__ import annotations

import argparse
import csv
import zipfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from benchmarks.simulate import demography, recombination_map

GROUP = "CEU"
WINDOW = 2_000_000
EDGES = np.array([0, 5, 10, 20, 50, 100, 200, 500]) * 1_000
LEAST, MOST = 0.05, 2_500
"""The least frequency of the rarer allele, and the most variants compared in a window, drawn at random."""
FEWEST = 500
"""A window with fewer common variants lies in a gap of the reference and is left out."""
COPIES, RARE = 5, (0.01, 0.05)
AUTOSOMES = (249, 242, 198, 190, 182, 171, 159, 145, 138, 134, 135, 133, 114, 107, 102, 90, 83, 80, 59, 64, 47, 51)
"""Megabases of chromosomes 1 to 22: a window's chromosome is drawn by its length."""
SPAN = 2.35e-8 / 1.25e-8
"""The history was estimated with 2.35e-8 mutations a base and generation (Gutenkunst et al. 2009), and the simulation uses 1.25e-8. With both its
rates times this, one of its generations stands for ``SPAN`` real ones."""
SOURCES = {
    "simulation as it is": (1.0, 1.0, False), "both rates times 1.88": (SPAN, 1.0, False), "real maps": (1.0, 1.0, True), "both rates times 1.88, real maps": (SPAN, 1.0, True),
    "2.4 times the mutations": (1.0, 2.4, False), "both rates times 1.88, real maps, 1.3 times the mutations": (SPAN, 1.3, True),
}
"""What both rates are multiplied by, what the mutations are multiplied by besides, to have as many common variants as people, and whether
recombination is that of the real window instead of ``simulate.recombination_map``."""


WIDEST_GAP = 100_000
"""The most bases between two neighbouring points of the recombination map."""
Measure = Callable[[np.ndarray, np.ndarray, int], np.ndarray | None]


def place(window: int) -> tuple[int, int]:
    """The chromosome of a window and where on it the window starts."""
    rng = np.random.default_rng([1, window])
    chromosome = int(rng.choice(22, p=np.array(AUTOSOMES) / sum(AUTOSOMES))) + 1
    return chromosome, int(rng.integers(0, AUTOSOMES[chromosome - 1] * 1_000_000 - WINDOW))


def real_map(maps: Path, chromosome: int, start: int, length: int):
    """The recombination of a stretch of the genome (GRCh38), a generation of people."""
    import msprime

    with zipfile.ZipFile(maps) as files, files.open(next(name for name in files.namelist() if name.endswith(f"plink.chr{chromosome}.GRCh38.map"))) as handle:
        known = np.loadtxt(handle, usecols=(2, 3))
    inside = known[(known[:, 1] > start) & (known[:, 1] < start + length)]
    edges = np.concatenate([[start], np.unique(inside[:, 1]), [start + length]])
    morgans = np.interp(edges, known[:, 1], known[:, 0]) / 100
    return msprime.RateMap(position=edges - start, rate=np.maximum(np.diff(morgans), 0) / np.diff(edges))


def stretch(maps: Path, length: int, rng: np.random.Generator):
    """The recombination of a random stretch of the genome, drawn again where the map has a gap, as at a centromere."""
    while True:
        chromosome = int(rng.choice(22, p=np.array(AUTOSOMES) / sum(AUTOSOMES))) + 1
        rates = real_map(maps, chromosome, int(rng.integers(0, AUTOSOMES[chromosome - 1] * 1_000_000 - length)), length)
        if np.diff(rates.position).max() < WIDEST_GAP:
            return rates


def spectrum(position: np.ndarray, dosages: np.ndarray, _seed: int) -> np.ndarray | None:
    """The variants in a megabase with ``COPIES`` copies of the rarer allele or more: those below each of ``RARE``, and the rest."""
    copies = dosages.sum(axis=1, dtype=np.int64)
    copies = np.minimum(copies, 2 * dosages.shape[1] - copies)
    counts = np.bincount(np.digitize(copies[copies >= COPIES] / (2 * dosages.shape[1]), RARE), minlength=len(RARE) + 1) / (WINDOW / 1e6)
    return np.append(counts, counts[0] / counts.sum()) if counts[-1] * (WINDOW / 1e6) >= FEWEST else None


def reach(position: np.ndarray, dosages: np.ndarray, seed: int) -> np.ndarray | None:
    """The mean r2 in each class of distance, and behind it the common variants in a megabase."""
    frequency = dosages.mean(axis=1) / 2
    common = np.flatnonzero(np.minimum(frequency, 1 - frequency) >= LEAST)
    if common.size < FEWEST:
        return None
    kept = np.sort(np.random.default_rng(seed).choice(common, min(MOST, common.size), replace=False))
    values = dosages[kept].astype(np.float32)
    values -= values.mean(axis=1, keepdims=True)
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    people, pairs = values.shape[1], np.triu_indices(kept.size, 1)
    r2 = np.square(values @ values.T)[pairs].astype(np.float64)
    r2 -= (1 - r2) / (people - 2)
    where = np.digitize(np.abs(position[kept][pairs[1]] - position[kept][pairs[0]]), EDGES) - 1
    inside = where < EDGES.size - 1
    return np.append(np.bincount(where[inside], r2[inside], EDGES.size - 1) / np.bincount(where[inside], minlength=EDGES.size - 1), common.size / (WINDOW / 1e6))


def real(measure: Measure, panels: Path, people: list[str], window: int) -> np.ndarray | None:
    from cyvcf2 import VCF

    chromosome, start = place(window)
    panel = VCF(str(next(panels.glob(f"*chr{chromosome}.*vcf.gz"))), samples=people, gts012=True)
    position, dosages = [], []
    for variant in panel(f"chr{chromosome}:{start + 1}-{start + WINDOW}"):
        if variant.is_snp and len(variant.ALT) == 1 and max(variant.num_hom_ref, variant.num_hom_alt) < len(people):
            position.append(variant.POS)
            dosages.append(variant.gt_types.astype(np.int8))
    return measure(np.array(position), np.array(dosages), window) if position else None


def simulated(measure: Measure, span: float, more: float, maps: Path | None, people: int, window: int) -> np.ndarray | None:
    import msprime

    rates = recombination_map(WINDOW, np.random.default_rng([2, window])) if maps is None else real_map(maps, *place(window), WINDOW)
    rates = msprime.RateMap(position=rates.position, rate=rates.rate * span)
    trees = msprime.sim_ancestry({"CEU": people}, demography=demography(), recombination_rate=rates, random_seed=window + 1)
    trees = msprime.sim_mutations(trees, rate=1.25e-8 * span * more, model=msprime.BinaryMutationModel(), random_seed=window + 1)
    copies = trees.genotype_matrix()
    return measure(trees.sites_position, copies[:, 0::2] + copies[:, 1::2], window)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--people", type=Path, required=True)
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--windows", type=int, default=100)
    parser.add_argument("--rare", action="store_true", help="count rare and common variants in all Europeans of the panel instead of measuring LD in one group")
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()
    with open(arguments.people) as handle:
        rows = list(csv.DictReader(handle, delimiter=" "))
    unrelated = [row["SampleID"] for row in rows if row["Superpopulation" if arguments.rare else "Population"] == ("EUR" if arguments.rare else GROUP) and row["FatherID"] == row["MotherID"] == "0"]
    measure = spectrum if arguments.rare else reach
    sources: dict[str, Callable[[int], np.ndarray | None]] = {f"{len(unrelated)} real people": partial(real, measure, arguments.panels, unrelated)}
    sources |= {name: partial(simulated, measure, span, more, arguments.maps if real_maps else None, len(unrelated)) for name, (span, more, real_maps) in SOURCES.items()}
    labels = [*(f"r2, {low // 1000} to {high // 1000} kb" for low, high in zip(EDGES, EDGES[1:])), "common variants a megabase"]
    if arguments.rare:
        labels = [f"variants a megabase, {COPIES} copies to 1%", "variants a megabase, 1% to 5%", "variants a megabase, 5% and more", "share below 1%"]
    with ProcessPoolExecutor(arguments.workers) as pool, open(arguments.out, "w") as out:
        print("source", "windows", "measure", "mean", "se", sep="\t", file=out)
        windows: list[int] = list(range(arguments.windows))
        for name, source in sources.items():
            found = list(pool.map(source, windows))
            windows = [window for window, values in zip(windows, found) if values is not None]  # without the gaps of the reference, from the real people on
            found = np.array([values for values in found if values is not None])
            for label, values in zip(labels, found.T):
                values = values[np.isfinite(values)]
                print(name, values.size, label, f"{values.mean():.4g}", f"{values.std(ddof=1) / np.sqrt(values.size):.2g}", sep="\t", file=out)


if __name__ == "__main__":
    main()
