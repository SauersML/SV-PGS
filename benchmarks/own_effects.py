"""What would a fit gain if a variant's effect could change with a person's ancestry? A small fit of its own answers it before the package has it.

    uv run python -m benchmarks.own_effects --cohort FOLDER/mixed30000 --out RESULTS --traits 'sparse_differ_h0.05_s0' --workers 4

The model is ``benchmarks/ancestry.py``'s: variant j has the effects b_j (one shared, one for each ancestry), and a person with ancestry proportions p gets
x (b_j0 + p @ b_j[1:]) from it. All of b_j have one variance v_j, times ``ratio`` for the ancestries' own; v_j comes from a lattice whose weights are
learned, with zero in it. So a variant that acts may act differently everywhere, and one that doesn't has no effect anywhere. The posterior is a product over the
variants, exact within each (coordinate ascent on the evidence bound). After every sweep the weights and ``ratio`` are the best ones for the likelihoods that the sweep
left each variant, which have the same fixed points as the bound. ``shared_effects`` is the same fit without the ancestries' own effects, so the two differ in nothing else.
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
SETTLED = 0.01
"""A fit ends when the bound moved by less than this, in nats, in each of the last ``QUIET`` sweeps, and the ratio's step is at its smallest."""
QUIET = 5
SMALLEST_STEP = 1.05
"""The ratio moves by factors, from 2 down to this one."""
SWEEPS = 1000


@numba.njit(nogil=True, fastmath={"reassoc", "contract"})
def sweep(design, grams, residual, means, noise, variances, weights, scales, cavities):
    """One pass over the variants. ``design`` [variants, effects, people]; ``grams`` [variants, effects, effects]. Writes to ``cavities`` what the
    data say of each variant's effects beside the others'. Returns the sum of trace(gram x posterior covariance) and the variants' part of the bound.

    Along the eigenvectors of a variant's scaled information its effects have one prior variance v and independent likelihoods, so every node is a few divisions."""
    variants, effects, people = design.shape
    spread, bound, root, nodes = 0.0, 0.0, np.sqrt(scales), variances.size
    shift, log_weight, narrowed, centres = np.empty(effects), np.empty(nodes), np.empty((nodes, effects)), np.empty((nodes, effects))
    for variant in range(variants):
        own = grams[variant] / noise
        for effect in range(effects):
            along = np.float32(0.0)
            row = design[variant, effect]
            for person in range(people):
                along += row[person] * residual[person]
            shift[effect] = along / noise
        information, axes = np.linalg.eigh(root.reshape(-1, 1) * own * root)
        cavities[variant] = shift + own @ means[variant]
        turned = axes.T @ (root * cavities[variant])
        for node in range(nodes):
            log_weight[node] = np.log(weights[node])
            for axis in range(effects):
                narrowed[node, axis] = variances[node] / (1.0 + variances[node] * information[axis])
                centres[node, axis] = turned[axis] * narrowed[node, axis]
                log_weight[node] += 0.5 * (turned[axis] * centres[node, axis] - np.log1p(variances[node] * information[axis]))
        peak = log_weight.max()
        share = np.exp(log_weight - peak)
        total = share.sum()
        share /= total
        mean, second = np.zeros(effects), np.zeros(effects)
        for node in range(nodes):
            for axis in range(effects):
                mean[axis] += share[node] * centres[node, axis]
                second[axis] += share[node] * (narrowed[node, axis] + centres[node, axis] ** 2)
        spread += noise * (information * (second - mean**2)).sum()
        bound += peak + np.log(total) - (turned * mean).sum() + 0.5 * (information * second).sum()
        new = root * (axes @ mean)
        change = new - means[variant]
        means[variant] = new
        for effect in range(effects):
            step = np.float32(change[effect])
            row = design[variant, effect]
            for person in range(people):
                residual[person] -= step * row[person]
    return spread, bound


@numba.njit(nogil=True, fastmath={"reassoc", "contract"})
def likelihoods(grams, cavities, noise, variances, scales):
    """The log likelihood of each node's variance for each variant [variants, nodes], from what a sweep left it."""
    variants, effects = cavities.shape
    found, root = np.empty((variants, variances.size)), np.sqrt(scales)
    for variant in range(variants):
        information, axes = np.linalg.eigh(root.reshape(-1, 1) * (grams[variant] / noise) * root)
        turned = axes.T @ (root * cavities[variant])
        for node in range(variances.size):
            total = 0.0
            for axis in range(effects):
                wider = 1.0 + variances[node] * information[axis]
                total += turned[axis] ** 2 * variances[node] / wider - np.log(wider)
            found[variant, node] = 0.5 * total
    return found


def best_weights(logs: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, float]:
    """The nodes' weights with the largest total log likelihood, and that."""
    peak = logs.max(axis=1, keepdims=True)
    values = np.exp(logs - peak)
    for _ in range(2000):
        before, mixed = weights, values @ weights
        weights = weights * (values / mixed[:, None]).mean(axis=0)
        if np.abs(weights - before).max() < 1e-6:
            break
    return np.maximum(weights, 1e-12), float(np.log(values @ weights).sum() + peak.sum())


def fit(design: np.ndarray, grams: np.ndarray, outcome: np.ndarray, degrees: int, name: str) -> tuple[np.ndarray, dict]:
    """The effects' posterior means [variants, effects] and what was learned."""
    (variants, effects, _people), grams = design.shape, np.ascontiguousarray(grams)
    typical = grams[:, 0, 0].mean()  # sum of squares of a typical variant
    total = float(outcome @ outcome) / degrees
    variances = np.concatenate([[0.0], total * degrees / typical * np.logspace(-7, -0.5, NODES - 1)])
    weights, scales, noise, step = np.full(NODES, 1.0 / NODES), np.full(effects, 0.2), total, 2.0
    scales[0] = 1.0  # the shared effect's stays 1, since the lattice carries the size
    residual, means, cavities = outcome.astype(np.float32), np.zeros((variants, effects)), np.empty((variants, effects))
    started, bounds = time.perf_counter(), []
    for round_ in range(SWEEPS):
        spread, bound = sweep(design, grams, residual, means, noise, variances, weights, scales, cavities)
        left = float(np.dot(residual.astype(np.float64), residual))
        bounds.append(bound - 0.5 * degrees * np.log(2 * np.pi * noise) - (left + spread) / (2 * noise))
        settled = effects == 1 or step <= SMALLEST_STEP
        if settled and len(bounds) > QUIET and np.abs(np.diff(bounds[-QUIET - 1 :])).max() < SETTLED:
            break
        tried = []
        for factor in (1.0,) if effects == 1 else (1.0, step, 1.0 / step):
            other = np.concatenate([[1.0], scales[1:] * factor])
            tried.append((*best_weights(likelihoods(grams, cavities, noise, variances, other), weights), other))
        weights, _, scales = max(tried, key=lambda one: one[1])
        if effects > 1 and scales is tried[0][2]:
            step = max(np.sqrt(step), SMALLEST_STEP)
        weights = weights / weights.sum()
        noise = (left + spread) / degrees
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
