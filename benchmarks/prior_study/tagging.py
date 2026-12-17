"""How well do the other records predict each SV's genotype? What they don't predict, a score without the SV never reaches.

Two measures, each the share of the SV's variance beyond ancestry, always in people or haplotypes the weights did not see:

- ``cohort``: ridge regression on the cohort's own SNVs, indels and repeats, learned in the training people. This decides
  what a fit on the cohort can do. By ancestry, and again with weights learned in Europeans only: 1 - Var(z - x't) /
  Var(z) in each group, negative where the tags mislead.
- ``panel`` and ``panel_kept``: the same on the panel's donor haplotypes, ten-fold by person, from all of the panel's
  records and from those that the cohort kept. The panel is far smaller than a real training set, so rare SVs come out
  too low; in the cohort, whose people are mosaics of the panel's few haplotypes, they come out too high.

    python -m benchmarks.prior_study.tagging --cohort <cohort/chr22> --vcf <phased panel> --ped <pedigree> --out <tagging>

Writes ``tagging.tsv``, a line per SV, and ``tagging.npz``: ``row`` (the SVs' records), ``others``, ``weights`` and ``weights_european`` [SVs, others] per
ALT allele, ``predicted`` and ``predicted_european`` [SVs, held-out people] as dosages, and the table's columns.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy import linalg

from benchmarks.prior_study.arms import Cohort
from benchmarks.prior_study.cohort import SUPERPOPS, draw_donors, read_founders, read_region
from sv_pgs.dosage_store import CODES_PER_DOSAGE

PENALTIES = (1e-4, 1e-3, 1e-2, 1e-1)
"""Ridge penalties on standardized records, as shares of their squared length; each SV's is chosen inside the training people."""
WINDOWS = (50_000, 250_000, 10_000_000)
"""Base pairs on each side of an SV whose records may predict it, for the panel's few haplotypes."""
FOLDS = 10
SV = 3


def all_counts(cohort: Cohort) -> np.ndarray:
    """ALT alleles, uint8 [records, people], read in one go: a memory map fetches a network disk's file page by page."""
    codes = np.load(cohort.root / "observed_truth.npy")
    codes //= CODES_PER_DOSAGE
    return codes


def blocks(count: int) -> list[slice]:
    return [slice(start, min(start + 512, count)) for start in range(0, count, 512)]


def beyond(values: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    """``values`` [records, people] less their regression on the people's covariates."""
    root = np.linalg.qr(covariates)[0].astype(np.float32)
    return values - (values @ root) @ root.T


def products(counts: np.ndarray, others: np.ndarray, covariates: np.ndarray, storage: type = np.float64, nothing: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    """``counts`` times themselves and times ``others`` [rows, people], both beyond the covariates. Genotypes are 0, 1 and 2,
    which single precision adds without error up to 16 million; the covariates' part comes off in double precision. Records
    in full linkage make the first matrix singular, so its digits matter. A record that is the same in everybody, or that the
    covariates give, leaves less than ``nothing`` of itself, only rounding, whose correlations can be anything: its products are
    zero. Values that single precision doesn't hold exactly need a larger ``nothing``."""
    root, others, values = np.linalg.qr(covariates)[0], others.astype(np.float64), counts.astype(np.float32)
    whole = values @ values.T
    del values
    own = np.diag(whole).astype(np.float64)
    square = whole if storage is np.float32 else np.empty(whole.shape)
    shares, cross = [], []
    for block in blocks(len(counts)):
        part = counts[block].astype(np.float64)
        shares.append(part @ root)
        cross.append(part @ others.T)
    share = np.concatenate(shares)
    for block in blocks(len(counts)):
        square[block] = whole[block].astype(np.float64) - share[block] @ share.T
    cross = np.concatenate(cross) - share @ (others @ root).T
    constant = np.diag(square) <= nothing * own
    square[constant] = square[:, constant] = cross[constant] = 0.0
    return square, cross


def ridge(gram: np.ndarray, cross: np.ndarray, penalty: float) -> np.ndarray:
    scale = np.sqrt(np.maximum(np.diag(gram), 1e-12))
    core = gram / scale[:, None] / scale[None, :]
    core[np.diag_indices_from(core)] += penalty
    return linalg.cho_solve(linalg.cho_factor(core, lower=True, overwrite_a=True, check_finite=False), cross / scale[:, None], check_finite=False) / scale[:, None]


def weights_of(tags: np.ndarray, targets: np.ndarray, covariates: np.ndarray, near: list[np.ndarray] | None) -> np.ndarray:
    """[tags, targets]: each target's ridge weights, its penalty the best on a fifth of the people held back. ``near``: the
    tags each target may use; without it all of them, in one factorization for every target."""
    people = tags.shape[1]
    back = np.random.default_rng(1).random(people) < 0.2
    grams, crosses = [], []
    for part in (~back, back):
        gram, cross = products(tags[:, part], targets[:, part], covariates[part], np.float64 if near is None else np.float32)
        grams.append(gram)
        crosses.append(cross)
        print(f"products of {int(part.sum())} people done", flush=True)
    if near is not None:
        result = np.zeros_like(crosses[0])
        for target, usable in enumerate(near):
            parts, sides = [gram[np.ix_(usable, usable)].astype(np.float64) for gram in grams], [cross[usable, target, None] for cross in crosses]
            tried = [ridge(parts[0], sides[0], penalty) for penalty in PENALTIES]
            best = min(range(len(PENALTIES)), key=lambda index: float(np.sum(tried[index] * (parts[1] @ tried[index] - 2.0 * sides[1]))))
            result[usable, target] = ridge(parts[0] + parts[1], sides[0] + sides[1], PENALTIES[best])[:, 0]
        return result
    lost = []
    for penalty in PENALTIES:
        weights = ridge(grams[0], crosses[0], penalty)
        lost.append(np.einsum("tk,tk->k", weights, grams[1] @ weights) - 2.0 * np.einsum("tk,tk->k", weights, crosses[1]))
    best = np.argmin(lost, axis=0)
    gram, cross, result = grams[0] + grams[1], crosses[0] + crosses[1], np.empty_like(crosses[0])
    for index, penalty in enumerate(PENALTIES):
        if np.any(best == index):
            result[:, best == index] = ridge(gram, cross[:, best == index], penalty)
    return result


def explained(truth: np.ndarray, predicted: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    total = np.square(beyond(truth, covariates)).sum(axis=1)
    return 1.0 - np.divide(np.square(beyond(truth - predicted, covariates)).sum(axis=1), total, out=np.full(total.size, np.nan), where=total > 20)


def cohort_columns(cohort: Cohort, window: int | None) -> dict[str, np.ndarray]:
    rows, others = np.flatnonzero(cohort.variants["cls"] == SV), np.flatnonzero(cohort.variants["cls"] != SV)
    samples = np.load(cohort.root / "samples.npz")
    group, names = samples["group"], [str(name) for name in samples["group_names"]]
    counts, position = all_counts(cohort), cohort.variants["pos"]
    tags, targets = counts[others], counts[rows]
    del counts
    near = None if window is None else [np.flatnonzero(np.abs(position[others] - position[row]) <= window) for row in rows]
    print("genotypes read", flush=True)
    out: dict[str, np.ndarray] = {"row": rows, "others": others, "frequency": targets.mean(axis=1) / 2.0}
    held = cohort.test
    for suffix, training in (("", cohort.training), ("_european", cohort.training[group[cohort.training] == names.index("EUR")])):
        covariates = cohort.covariates[training]
        if suffix:
            covariates = covariates[:, :4]  # one group: its ancestry proportions are the noise of the covariates only
        weights = weights_of(tags[:, training], targets[:, training], covariates, near)
        coefficients = np.linalg.lstsq(covariates, (targets[:, training] - weights.T.astype(np.float32) @ tags[:, training]).T, rcond=None)[0]
        predicted = (weights.T.astype(np.float32) @ tags[:, held] + (cohort.covariates[held][:, : covariates.shape[1]] @ coefficients).T.astype(np.float32))
        out |= {f"weights{suffix}": weights.T.astype(np.float32), f"predicted{suffix}": predicted.astype(np.float32),
                f"cohort{suffix}": explained(targets[:, held], predicted, cohort.covariates[held])}
        for index, name in enumerate(names):
            part = held[group[held] == index]
            here = np.flatnonzero(group[held] == index)
            out[f"cohort{suffix}_{name}"] = explained(targets[:, part], predicted[:, here], np.ones((part.size, 1)))
            out[f"frequency_{name}"] = targets[:, part].mean(axis=1) / 2.0
    return out


def panel_columns(cohort: Cohort, vcf: Path, ped: Path, workers: int) -> dict[str, np.ndarray]:
    from cyvcf2 import VCF

    variants, founders = cohort.variants, read_founders(ped)
    chosen = draw_donors(founders)
    donors = [sample for sample in VCF(str(vcf)).samples if sample in chosen]
    first, last = int(variants["pos"].min()) - 250_000, int(variants["pos"].max()) + 250_000
    regions = [(str(vcf), "chr22", int(left), int(right) - 1, donors) for left, right in pairwise(np.linspace(first, last + 1, 4 * workers + 1).astype(np.int64))]
    with ProcessPoolExecutor(workers) as pool:
        parts = [part for part in pool.map(read_region, regions) if part["pos"].size]
    panel = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    fields = ("pos", "ref_len", "alt_len", "len_change")
    kept_keys = set(zip(*(variants[name].tolist() for name in fields)))
    keys = list(zip(*(panel[name].tolist() for name in fields)))
    structural = panel["symbolic"] | (np.abs(panel["len_change"]) >= 50)
    kept = np.array([key in kept_keys for key in keys]) & ~structural
    where = {key: index for index, key in enumerate(keys) if structural[index]}
    ancestry = np.repeat([SUPERPOPS.index(founders[donor]) for donor in donors], 2)
    covariates = np.eye(len(SUPERPOPS))[ancestry]
    values = beyond(panel["haplotypes"].astype(np.float32), covariates)
    values /= np.sqrt(np.maximum(np.square(values).sum(axis=1, keepdims=True), 1e-6))
    fold = np.repeat(np.random.default_rng(2).integers(0, FOLDS, len(donors)), 2)
    members = [np.flatnonzero(fold == index) for index in range(FOLDS)]
    rows = np.flatnonzero(variants["cls"] == SV)
    out = {name: np.full(rows.size, np.nan) for name in ("panel", "panel_kept", "best_tag", "best_tag_kept")}
    print(f"panel: {len(keys)} records of {len(donors)} donors, {int(kept.sum())} of them kept tags, {int(structural.sum())} SVs", flush=True)
    for index, row in enumerate(rows):
        target = where.get(tuple(variants[name][row].item() for name in fields))
        if target is None:
            continue
        y = values[target].astype(np.float64)
        for name, usable in (("panel", ~structural), ("panel_kept", kept)):
            near = np.abs(panel["pos"] - panel["pos"][target])
            tags = values[usable & (near <= WINDOWS[-1])]
            out["best_tag" + name[5:]][index] = np.max(np.square(tags @ values[target]))
            scores = []
            for window in WINDOWS:
                tags = values[usable & (near <= window)]
                if not len(tags):
                    continue
                kernel = (tags.T @ tags).astype(np.float64)
                kernel *= y.size / np.trace(kernel)
                for penalty in (0.01, 0.1, 1.0):
                    inverse = linalg.inv(kernel + penalty * np.eye(y.size), overwrite_a=True, check_finite=False)
                    solved = inverse @ y
                    scores.append(sum(float(np.square(np.linalg.solve(inverse[np.ix_(m, m)], solved[m])).sum()) for m in members))
            out[name][index] = 1.0 - min(scores) / float(y @ y)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("cohort", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("vcf", "ped"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--window", type=int, help="base pairs on each side whose records may predict an SV (all by default)")
    args = parser.parse_args()
    people = int((~np.load(args.cohort / "samples.npz")["is_test"]).sum())
    cohort = Cohort.open(args.cohort, "truth", people)
    columns = cohort_columns(cohort, args.window)
    columns |= {name: cohort.variants[name][columns["row"]] for name in ("pos", "len_change", "svtype")}
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "tagging.npz", **columns)
    print("cohort done", flush=True)
    if args.vcf:
        columns |= panel_columns(cohort, args.vcf, args.ped, args.workers)
        np.savez(args.out / "tagging.npz", **columns)
    shown = [name for name, values in columns.items() if np.ndim(values) == 1 and len(values) == len(columns["row"]) and name != "others"]
    lines = ["\t".join(shown)] + ["\t".join(f"{value:.4f}" if isinstance(value, np.floating) else str(value) for value in row) for row in zip(*(columns[name] for name in shown))]
    (args.out / "tagging.tsv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
