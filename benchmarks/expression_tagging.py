"""How well do the other records around a gene predict each of its SVs, in the people of ``expression.py``? Genotypes only.

    python -m benchmarks.expression_tagging --cohorts FOLDER --mage MAGE --vcf <the same panel> --ped <pedigree>

An SV's dosage beyond the covariates is predicted from every record of the gene's window that isn't an SV, in fifths of
the training people, families whole: by ridge over all of them, and by the single best one. Which of the two counts in a
fifth is decided by their errors in the other four. R2 is 1 - squared error / variance, at least 0. An SV near several
genes counts once, for the nearest, and for the first of two equally near ones. The table gives the number of SVs by frequency and R2, and the mean of 1 - R2.
Neighbouring SVs are alike, so its standard error comes from leaving out one stretch of the chromosome after the other.
``docs/when_svs_help.md`` shows the table.
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np

from benchmarks.expression import FIFTHS, measured_people
from sv_pgs.dosage_store import CODES_PER_DOSAGE

PENALTIES = np.logspace(-4, 3, 22)
STRETCH = 2_000_000
"""Base pairs left out at a time for the standard error: the width of a gene's window."""
FREQUENCIES, R2S = (0.0, 0.01, 0.05, 0.51), (0.0, 0.2, 0.5, 0.8, 1.01)


def beyond(rows: np.ndarray, design: np.ndarray) -> np.ndarray:
    """[records, people] less what the covariates predict, to unit length; zero where nothing else is in a row."""
    basis = np.linalg.qr(np.column_stack([np.ones(len(design)), design]))[0]
    left = rows - (rows @ basis) @ basis.T
    length = np.linalg.norm(left, axis=1, keepdims=True)
    return np.divide(left, length, out=np.zeros_like(left), where=length > 1e-6 * np.sqrt(len(design)))


def whole_family_folds(family: np.ndarray) -> np.ndarray:
    label = np.unique(family, return_inverse=True)[1]
    return np.random.default_rng(0).permutation(label.max() + 1)[label] % FIFTHS


def predicted_r2(targets: np.ndarray, tags: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """R2 of each target from all tags, in people it wasn't learned from. Both are [records, people] from ``beyond``."""
    kernel = tags.T @ tags * (fold.size / len(tags))
    errors = np.zeros((2, FIFTHS, len(targets)))
    for split in range(FIFTHS):
        out, own = np.flatnonzero(fold == split), np.flatnonzero(fold != split)
        values, vectors = np.linalg.eigh(kernel[np.ix_(own, own)])
        values, turned = np.maximum(values, 0.0), targets[:, own] @ vectors
        kept = PENALTIES[:, None] / (values + PENALTIES[:, None])
        penalty = PENALTIES[np.argmin(turned**2 @ (kept**2).T / kept.sum(axis=1) ** 2, axis=1)]  # generalized cross-validation
        ridge = (turned / (values + penalty[:, None])) @ vectors.T @ kernel[np.ix_(own, out)]
        inner, power = targets[:, own] @ tags[:, own].T, np.maximum(np.sum(tags[:, own] ** 2, axis=1), 1e-12)
        best = np.argmax(inner**2 / power, axis=1)
        single = (inner[np.arange(best.size), best] / power[best])[:, None] * tags[best][:, out]
        errors[:, split] = [np.sum((targets[:, out] - guess) ** 2, axis=1) for guess in (ridge, single)]
    elsewhere = errors.sum(axis=1, keepdims=True) - errors
    return np.maximum(1.0 - np.where(elsewhere[0] <= elsewhere[1], errors[0], errors[1]).sum(axis=0), 0.0)


def mean_and_error(values: np.ndarray, position: np.ndarray) -> tuple[float, float]:
    """The mean, and its jackknife standard error over stretches of the chromosome."""
    stretch = np.unique(position // STRETCH, return_inverse=True)[1]
    total, count = np.bincount(stretch, weights=values), np.bincount(stretch)
    without = (total.sum() - total) / (count.sum() - count)
    return float(values.mean()), float(np.sqrt((count.size - 1) * np.var(without)))


def gene_svs(cohort: Path, family: np.ndarray, held_out: np.ndarray) -> list[tuple]:
    """(record, distance from the gene, position, minor allele frequency, R2) of each SV that varies in the gene's training people."""
    records, people = np.load(cohort / "records.npz"), np.load(cohort / "people.npz")
    training = people["training"]
    fifth, = (int(name[-1]) for name in np.load(cohort / "traits.npz").files if name.startswith("expression_s"))
    order = np.argsort(held_out == fifth, kind="stable")  # as expression.py arranges a cohort's people
    if not np.array_equal(training, held_out[order] != fifth):
        raise SystemExit(f"{cohort} holds out other people than this pedigree gives")
    dosages = np.load(cohort / "codes.npy", mmap_mode="r")[:, training] / (2.0 * CODES_PER_DOSAGE)
    frequency = np.minimum(dosages.mean(axis=1), 1.0 - dosages.mean(axis=1))
    left = beyond(dosages, people["covariates"][training])
    varies = left.any(axis=1)
    kinds = records["class_names"].astype(str)[records["kind"]]
    structural = np.char.startswith(kinds, "sv_")
    rows = np.flatnonzero(structural & varies)
    r2 = predicted_r2(left[rows], left[~structural & varies], whole_family_folds(family[order][training]))
    position = records["position"].astype(np.int64)
    distance = np.abs(position - 0.5 * (position.min() + position.max()))
    return [((position[row], records["ref_length"][row], records["alt_length"][row], kinds[row]), distance[row], position[row], frequency[row], value) for row, value in zip(rows, r2)]


def main() -> None:
    from cyvcf2 import VCF

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("cohorts", "mage", "vcf", "ped"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    args = parser.parse_args()
    people = measured_people(args.mage, args.ped, VCF(args.vcf).samples)
    cohorts = sorted(path for path in args.cohorts.glob("ENSG*") if path.suffix[1:].isdigit())
    nearest: dict[tuple, tuple] = {}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(gene_svs, cohort, people["FamilyID"].to_numpy(str), people["held_out"].to_numpy()) for cohort in cohorts]
        for job in jobs:
            for record, *found in job.result():
                nearest[record] = min(nearest.get(record, found), found, key=lambda one: one[0])
    _, position, frequency, r2 = np.array(list(nearest.values())).T
    print(f"{r2.size} SVs near {len(cohorts)} genes\n\n| Frequency | SVs | " + " | ".join(f"R2 {low:g} to {min(high, 1.0):g}" for low, high in pairwise(R2S)) + " | mean of 1 - R2 (standard error) |")
    print("|---" * (len(R2S) + 2) + "|")
    for low, high in pairwise(FREQUENCIES):
        part = (frequency >= low) & (frequency < high)
        mean, error = mean_and_error(1.0 - r2[part], position[part])
        print(f"| {low:g} to {min(high, 0.5):g} | {part.sum()} | " + " | ".join(map(str, np.histogram(r2[part], R2S)[0])) + f" | {mean:.3f} ({error:.3f}) |")


if __name__ == "__main__":
    main()
