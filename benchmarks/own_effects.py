"""What would a fit gain if a variant's effect could change with a person's ancestry? A small fit of its own answers it before the package has it.

    uv run python -m benchmarks.own_effects --cohort FOLDER/mixed30000 --out RESULTS --traits 'sparse_differ_h0.05_s0' --workers 4

The model is ``benchmarks/ancestry.py``'s: variant j has the effects b_j (one shared, one for each ancestry), and a person with ancestry proportions p gets
x (b_j0 + p @ b_j[1:]) from it. All of b_j have one variance v_j, times ``ratio`` for the ancestries' own; v_j comes from a lattice whose weights are
learned, with zero in it. So a variant that acts may act differently everywhere, and one that doesn't has no effect anywhere. The posterior is a product over the
variants, exact within each (coordinate ascent on the evidence bound); weights, ``ratio`` and noise follow by their own ascent. ``shared_effects`` is the same fit without
the ancestries' own effects, so the two differ in nothing else.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatch
from pathlib import Path

import numba
import numpy as np

from benchmarks import compare_commits, contest, methods
from benchmarks.ancestry import save
from sv_pgs.dosage_store import CODES_PER_DOSAGE

NODES = 24
SETTLED = 1e-5
"""A fit ends when a sweep moves the training people's scores by less than this share of their variance."""
SWEEPS = 400


@numba.njit(nogil=True, fastmath={"reassoc", "contract"})
def sweep(design, grams, residual, means, noise, variances, weights, scales, counts, squares):
    """One pass over the variants. ``design`` [variants, effects, people]; ``grams`` [variants, effects, effects]. Adds each variant's node probabilities to
    ``counts`` and, over nodes with a variance, E b^2 / v to ``squares``. Returns the sum of trace(gram x posterior covariance), the scores' squared move and the bound's
    part of the variants."""
    variants, effects, people = design.shape
    spread, moved, bound = 0.0, 0.0, 0.0
    shift, change, new = np.empty(effects), np.empty(effects), np.empty(effects)
    precision, centre, inverse = np.empty((effects, effects)), np.empty((variances.size, effects)), np.empty((variances.size, effects, effects))
    log_weight, second = np.empty(variances.size), np.empty((effects, effects))
    for variant in range(variants):
        own = grams[variant] / noise
        for effect in range(effects):
            along = np.float32(0.0)
            row = design[variant, effect]
            for person in range(people):
                along += row[person] * residual[person]
            shift[effect] = along / noise
        shift += own @ means[variant]
        for node in range(variances.size):
            if variances[node] == 0.0:
                log_weight[node] = np.log(weights[node])
                centre[node] = 0.0
                inverse[node] = 0.0
                continue
            precision[:] = own
            determinant = 0.0
            for effect in range(effects):
                precision[effect, effect] += 1.0 / (variances[node] * scales[effect])
                determinant += np.log(variances[node] * scales[effect])
            factor = np.linalg.cholesky(precision)
            for effect in range(effects):
                determinant += 2.0 * np.log(factor[effect, effect])
            inverse[node] = np.linalg.inv(precision)
            centre[node] = inverse[node] @ shift
            log_weight[node] = np.log(weights[node]) - 0.5 * determinant + 0.5 * shift @ centre[node]
        peak = log_weight.max()
        share = np.exp(log_weight - peak)
        total = share.sum()
        share /= total
        new[:] = 0.0
        second[:] = 0.0
        for node in range(variances.size):
            counts[node] += share[node]
            if share[node] < 1e-12 or variances[node] == 0.0:
                continue
            new += share[node] * centre[node]
            for one in range(effects):
                for other in range(effects):
                    second[one, other] += share[node] * (inverse[node, one, other] + centre[node, one] * centre[node, other])
                squares[one] += share[node] * (inverse[node, one, one] + centre[node, one] ** 2) / variances[node]
        change[:] = new - means[variant]
        means[variant] = new
        whole = 0.0
        for one in range(effects):
            for other in range(effects):
                spread += grams[variant, one, other] * (second[one, other] - new[one] * new[other])
                whole += own[one, other] * second[one, other]
                moved += change[one] * grams[variant, one, other] * change[other]
        bound += peak + np.log(total) - shift @ new + 0.5 * whole
        for effect in range(effects):
            step = np.float32(change[effect])
            row = design[variant, effect]
            for person in range(people):
                residual[person] -= step * row[person]
    return spread, moved, bound


def fit(design: np.ndarray, grams: np.ndarray, outcome: np.ndarray, degrees: int, name: str) -> tuple[np.ndarray, dict]:
    """The effects' posterior means [variants, effects] and what was learned."""
    variants, effects, _people = design.shape
    typical = grams[:, 0, 0].mean()  # sum of squares of a typical variant
    total = float(outcome @ outcome) / degrees
    variances = np.concatenate([[0.0], total * degrees / typical * np.logspace(-7, -0.5, NODES - 1)])
    weights, scales, noise = np.full(NODES, 1.0 / NODES), np.full(effects, 0.2), total
    scales[0] = 1.0
    residual, means, started, bounds = outcome.astype(np.float32), np.zeros((variants, effects)), time.perf_counter(), []
    for round_ in range(SWEEPS):
        counts, squares = np.zeros(NODES), np.zeros(effects)
        spread, moved, bound = sweep(design, grams, residual, means, noise, variances, weights, scales, counts, squares)
        left = float(np.dot(residual.astype(np.float64), residual))
        bounds.append(bound - 0.5 * degrees * np.log(2 * np.pi * noise) - (left + spread) / (2 * noise))
        noise = (left + spread) / degrees
        weights = np.maximum(counts / variants, 1e-12)
        weights /= weights.sum()
        if effects > 1:  # the shared effect's scale stays 1, since the lattice carries the size
            scales[1:] = squares[1:].mean() / counts[1:].sum()
        if round_ > 20 and moved < SETTLED * max(total * degrees - left, 1e-3 * total * degrees):
            break
    learned = {"seconds": time.perf_counter() - started, "sweeps": round_ + 1, "converged": round_ + 1 < SWEEPS, "ratio": float(scales[-1]) if effects > 1 else 0.0,
               "acting": float(1 - weights[0]), "noise": float(noise), "bound": bounds[-1]}
    print(f"{name}: {json.dumps(learned)}", flush=True)
    learned["bounds"] = bounds
    return means, learned


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--traits", nargs="+", required=True, help="patterns of measured traits")
    parser.add_argument("--workers", type=int, default=1)
    arguments = parser.parse_args()
    cohort = arguments.cohort
    known, codes, traits = np.load(cohort / "people.npz"), np.load(cohort / "codes.npy", mmap_mode="r"), np.load(cohort / "traits.npz")
    training, proportions = known["training"], np.load(cohort / "populations.npz")["proportions"].astype(np.float32)
    trained, basis = int(training.sum()), methods.covariate_basis(known["covariates"][training]).astype(np.float32)
    axes = np.column_stack([np.ones(training.size, dtype=np.float32), proportions]).T
    design, centres = np.empty((codes.shape[0], len(axes), trained), dtype=np.float32), np.empty(codes.shape[0], dtype=np.float32)
    for start in range(0, codes.shape[0], 512):
        part = slice(start, start + 512)
        dosages = codes[part, :trained].astype(np.float32) / np.float32(CODES_PER_DOSAGE)
        centres[part] = dosages.mean(axis=1)
        products = (dosages - centres[part, None])[:, None, :] * axes[None, :, :trained]
        design[part] = products - (products @ basis) @ basis.T
    grams = np.einsum("vap,vbp->vab", design, design, dtype=np.float64, optimize=True)
    names = [name for name in traits.files if not name.startswith("genetic") and "_binary_" not in name and any(fnmatch(name, pattern) for pattern in arguments.traits)]
    commit = compare_commits.git("rev-parse", "HEAD")

    def one(task: tuple[str, str]) -> None:
        name, method = task
        target = arguments.out / cohort.name / name / f"{method}.json"
        if target.exists():
            return
        effects = 1 if method == "shared_effects" else len(axes)
        outcome = traits_of[name] - basis @ (basis.T @ traits_of[name])
        means, learned = fit(design[:, :effects], grams[:, :effects, :effects], outcome, trained - basis.shape[1], f"{name} {method}")
        score = np.zeros(training.size - trained)
        for start in range(0, codes.shape[0], 512):
            part = slice(start, start + 512)
            dosages = codes[part, trained:].astype(np.float32) / np.float32(CODES_PER_DOSAGE) - centres[part, None]
            score += np.einsum("vp,vp->p", dosages, means[part] @ axes[:effects, trained:])
        target.parent.mkdir(parents=True, exist_ok=True)
        save(target.with_suffix(".npz"), genetic_mean=score, effects=means)
        target.write_text(json.dumps(learned | {"commit": commit, "processor": contest.processor(), "cores": 1}))

    traits_of = {name: traits[name][:trained] for name in names}
    with ThreadPoolExecutor(arguments.workers) as pool:
        list(pool.map(one, [(name, method) for name in names for method in ("shared_effects", "own_effects")]))


if __name__ == "__main__":
    main()
