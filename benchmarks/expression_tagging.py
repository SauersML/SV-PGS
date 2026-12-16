"""How well do the other records around a gene predict each of its SVs, in the people of ``expression.py``? Genotypes only.

    python -m benchmarks.expression_tagging --svs svs.tsv --cohorts FOLDER --mage MAGE --vcf <the same panel> --ped <pedigree>
    python -m benchmarks.expression_tagging --svs benchmarks/results/expression/svs.tsv

An SV's dosage beyond the covariates is predicted from every record of the gene's window that isn't an SV, in fifths of
the training people, families whole: by ridge over all of them, and by the single best one. Which of the two counts in a
fifth is decided by their errors in the other four. R2 is 1 - squared error / variance, at least 0. An SV near several
genes counts once, for the nearest, and for the first of two equally near ones. The first command writes one row per SV,
and both print the table made from that file: the number of SVs by frequency and R2, and the mean of 1 - R2.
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
import pandas as pd

from benchmarks.expression import FIFTHS, measured_people
from sv_pgs.dosage_store import CODES_PER_DOSAGE

PENALTIES = np.logspace(-4, 3, 22)
STRETCH = 2_000_000
"""Base pairs left out at a time for the standard error: the width of a gene's window."""
FREQUENCIES, R2S = (0.0, 0.01, 0.05, 0.51), (0.0, 0.2, 0.5, 0.8, 1.01)


def beyond_covariates(rows: np.ndarray, design: np.ndarray) -> np.ndarray:
    """[records, people] less what the intercept and the covariates predict."""
    basis = np.linalg.qr(np.column_stack([np.ones(len(design)), design]))[0]
    return rows - (rows @ basis) @ basis.T


def to_unit_length(rows: np.ndarray) -> np.ndarray:
    """Each row at length one, or zero where only rounding is in it."""
    length = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(rows, length, out=np.zeros_like(rows), where=length > 1e-6 * np.sqrt(rows.shape[1]))


def whole_family_folds(family: np.ndarray) -> np.ndarray:
    label = np.unique(family, return_inverse=True)[1]
    return np.random.default_rng(0).permutation(label.max() + 1)[label] % FIFTHS


def predicted_r2(targets: np.ndarray, tags: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """R2 of each target from all tags, in people it wasn't learned from. Both are [records, people] beyond the covariates, of unit length."""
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


def gene_svs(cohort: Path, family: np.ndarray, held_out: np.ndarray) -> pd.DataFrame:
    """Every SV that varies in the gene's training people: its distance from the middle of the window, minor allele frequency and R2."""
    records, people = np.load(cohort / "records.npz"), np.load(cohort / "people.npz")
    training = people["training"]
    fifth, = (int(name[-1]) for name in np.load(cohort / "traits.npz").files if name.startswith("expression_s"))
    order = np.argsort(held_out == fifth, kind="stable")  # as expression.py arranges a cohort's people
    if not np.array_equal(training, held_out[order] != fifth):
        raise SystemExit(f"{cohort} holds out other people than this pedigree gives")
    dosages = np.load(cohort / "codes.npy", mmap_mode="r")[:, training] / (2.0 * CODES_PER_DOSAGE)
    frequency = np.minimum(dosages.mean(axis=1), 1.0 - dosages.mean(axis=1))
    left = to_unit_length(beyond_covariates(dosages, people["covariates"][training]))
    varies = left.any(axis=1)
    kinds = records["class_names"].astype(str)[records["kind"]]
    structural = np.char.startswith(kinds, "sv_")
    rows = np.flatnonzero(structural & varies)
    r2 = predicted_r2(left[rows], left[~structural & varies], whole_family_folds(family[order][training]))
    position = records["position"].astype(np.int64)
    distance = np.abs(position - 0.5 * (position.min() + position.max()))
    return pd.DataFrame({"position": position[rows], "kind": kinds[rows], "ref_length": records["ref_length"][rows], "alt_length": records["alt_length"][rows],
                         "gene": cohort.name, "distance": distance[rows], "frequency": frequency[rows], "r2": r2})


def table(svs: pd.DataFrame) -> str:
    """The number of SVs by frequency and R2, and the mean of 1 - R2 with its standard error."""
    lines = ["| Frequency | SVs | " + " | ".join(f"R2 {low:g} to {min(high, 1.0):g}" for low, high in pairwise(R2S)) + " | mean of 1 - R2 (standard error) |", "|---" * (len(R2S) + 2) + "|"]
    for low, high in pairwise(FREQUENCIES):
        part = svs[(svs["frequency"] >= low) & (svs["frequency"] < high)]
        mean, error = mean_and_error(1.0 - part["r2"].to_numpy(), part["position"].to_numpy())
        lines.append(f"| {low:g} to {min(high, 0.5):g} | {len(part)} | " + " | ".join(map(str, np.histogram(part["r2"], R2S)[0])) + f" | {mean:.3f} ({error:.3f}) |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--svs", type=Path, required=True)
    for name in ("cohorts", "mage", "vcf", "ped"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    if args.cohorts:
        from cyvcf2 import VCF

        people = measured_people(args.mage, args.ped, VCF(args.vcf).samples)
        cohorts = sorted(path for path in args.cohorts.glob("ENSG*") if path.suffix[1:].isdigit())
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(gene_svs, cohort, people["FamilyID"].to_numpy(str), people["held_out"].to_numpy()) for cohort in cohorts]
            found = pd.concat([job.result() for job in jobs])
        found = found.sort_values("distance", kind="stable").drop_duplicates(["position", "ref_length", "alt_length", "kind"]).sort_values(["position", "ref_length", "alt_length"])
        found.astype({"distance": int}).round({"frequency": 6, "r2": 6}).to_csv(args.svs, sep="\t", index=False)
    print(table(pd.read_csv(args.svs, sep="\t")))


if __name__ == "__main__":
    main()
