"""What would a fit gain if a variant's effect could change with a person's ancestry? A small fit of its own answers it before the package has it.

    uv run python -m benchmarks.own_effects --cohort FOLDER/mixed30000 --out RESULTS --traits 'sparse_differ_h0.05_s0' --workers 4

The model is ``benchmarks/ancestry.py``'s: variant j has the effects b_j (one shared, one for each ancestry), and a person with ancestry proportions p gets
x (b_j0 + p @ b_j[1:]) from it. All of b_j have one variance v_j, times ``ratio`` for the ancestries' own; v_j comes from a lattice whose weights are
learned, with zero in it. So a variant that acts may act differently everywhere, and one that doesn't has no effect anywhere. The posterior is a product over the
variants, exact within each (coordinate ascent on the evidence bound). After every sweep the weights and ``ratio`` are the best ones for the likelihoods that the sweep
left each variant, which have the same fixed points as the bound. The methods:

- ``shared_effects``: without the ancestries' own effects.
- ``own_effects``: the model above.
- ``unlinked_effects``: every product of a variant and an ancestry's proportion is a variant of its own, in a class with its own weights, so nothing says that a variant
  which acts is the one whose effects differ.
- ``own_after_shared``: ``shared_effects`` first. Then the own effects of variant j on what is left, with a variance of (what the first fit expects of v_j) times a factor
  from a lattice with learned weights.
- ``own_averaged``: ``shared_effects`` first, whose weights stay. From there the model above is solved at each of ``RATIOS``, and the solutions are averaged by exp(bound).
- ``own_normal``: ``shared_effects`` first. Its posterior mean of variant j is also the one under a normal prior of one certain variance, v_j = m_j / (h_j - w_j m_j) for the
  shift h_j and precision w_j that the data and the other variants give it. With these v_j held, the model above is a normal regression at each of ``RATIOS``: at 0 it is the
  shared fit itself, and its evidence needs no bound. The solutions are averaged by their evidence. A record whose effects cancel in the people as a whole has hardly
  any v_j, so its own effects stay hidden.
- ``own_sampled``: the model above by Gibbs sampling, with the weights and the noise drawn as well. A chain that drew the ratio too would move it slowly, for the own effects it
  has just drawn hold it. So the ratio is held at each of ``RATIOS`` in turn, and the evidence between two of them is the integral of its slope, which the chain gives.
- ``shared_sampled``: its first step alone, without own effects.

``--axes components`` puts the ancestry components among the covariates in the place of p, as a study has them that knows nobody's proportions: less their mean, and in one
unit for all in which their variances add up to 1. How they are rotated makes no difference. The results' names then end in ``_components``.
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatch
from pathlib import Path

import numba
import numpy as np

from benchmarks import compare_commits, methods
from benchmarks.ancestry import save
from benchmarks.machine import processor
from sv_pgs.dosage_store import CODES_PER_DOSAGE

NODES = 24
SETTLED = 0.01
"""A fit ends when the bound moved by less than this, in nats, in each of the last ``QUIET`` sweeps, and the ratio's step is at its smallest."""
QUIET = 5
SMALLEST_STEP = 1.05
"""The ratio moves by factors, from 2 down to this one."""
SWEEPS = 1000
METHODS = ("shared_effects", "own_effects", "unlinked_effects", "own_after_shared", "own_averaged", "own_normal", "shared_sampled", "own_sampled")
RATIOS = (0.0, 0.03, 0.1, 0.3, 1.0)
"""Of an ancestry's own effect variance to the shared one, each as likely as the others before the data. 0 is the shared fit itself."""
DIRECTIONS, PROBES = 600, 16
"""Of a normal regression's log determinant: the strongest directions, whose part is exact, and the random vectors that give the rest."""
SMALLEST_PULL = 1e-5
"""A variant whose variance times precision is below this stays out of the normal regressions."""
BURN, KEPT = 60, 60
"""Sweeps of a chain at each ratio before those that count, and those."""
SPREAD = 0.2
"""How many variants the prior of the weights counts as in every node: 5 in all, against 50 that act in the sparsest traits."""


@numba.njit(nogil=True, fastmath={"reassoc", "contract"})
def sweep(design, grams, residual, means, noise, variances, weights, scales, classes, sizes, cavities):
    """One pass over the variants. ``design`` [variants, effects, people]; ``grams`` [variants, effects, effects]. A variant's nodes have the
    variances ``sizes`` [variants] * ``variances`` and the ``weights`` [classes, nodes] of its class. Writes to ``cavities`` what the data say of each variant's effects beside the others'. Returns the sum of trace(gram x posterior covariance) and the variants' part of the bound.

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
            log_weight[node], variance = np.log(weights[classes[variant], node]), sizes[variant] * variances[node]
            for axis in range(effects):
                narrowed[node, axis] = variance / (1.0 + variance * information[axis])
                centres[node, axis] = turned[axis] * narrowed[node, axis]
                log_weight[node] += 0.5 * (turned[axis] * centres[node, axis] - np.log1p(variance * information[axis]))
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
def likelihoods(grams, cavities, noise, variances, scales, sizes):
    """The log likelihood of each node's variance for each variant [variants, nodes], from what a sweep left it."""
    variants, effects = cavities.shape
    found, root = np.empty((variants, variances.size)), np.sqrt(scales)
    for variant in range(variants):
        information, axes = np.linalg.eigh(root.reshape(-1, 1) * (grams[variant] / noise) * root)
        turned = axes.T @ (root * cavities[variant])
        for node in range(variances.size):
            total, variance = 0.0, sizes[variant] * variances[node]
            for axis in range(effects):
                wider = 1.0 + variance * information[axis]
                total += turned[axis] ** 2 * variance / wider - np.log(wider)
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


def best_prior(logs: np.ndarray, weights: np.ndarray, classes: np.ndarray) -> tuple[np.ndarray, float]:
    """``best_weights`` of every class, and their total."""
    found = [best_weights(logs[classes == number], own) for number, own in enumerate(weights)]
    return np.array([own / own.sum() for own, _ in found]), sum(value for _, value in found)


def fit(design: np.ndarray, grams: np.ndarray, outcome: np.ndarray, degrees: int, name: str, classes: np.ndarray | None = None, sizes: np.ndarray | None = None,
        linked: bool = True, start: tuple | None = None, ratio: float | None = None) -> tuple[np.ndarray, np.ndarray, dict, tuple]:
    """The effects' posterior means [variants, effects], the variance expected of each variant, and what was learned. ``linked``: a variant's
    first effect is the shared one, and the others have the learned ``ratio`` to it. Else they are all alike.
    ``start``: another fit's last returned value, whose weights then stay and from whose means and noise this one goes on, at the given ``ratio``."""
    (variants, effects, _people), grams = design.shape, np.ascontiguousarray(grams)
    classes = np.zeros(variants, dtype=np.int64) if classes is None else classes
    total, linked = float(outcome @ outcome) / degrees, linked and effects > 1
    if sizes is None:
        typical = grams[:, 0, 0].mean()  # sum of squares of a typical variant
        sizes, variances = np.ones(variants), np.concatenate([[0.0], total * degrees / typical * np.logspace(-7, -0.5, NODES - 1)])
    else:
        variances = np.concatenate([[0.0], np.logspace(-4, 1, NODES - 1)])
    weights, scales, noise, step = np.full((classes.max() + 1, NODES), 1.0 / NODES), np.full(effects, 0.2 if linked else 1.0), total, 2.0
    residual, means, cavities = outcome.astype(np.float32), np.zeros((variants, effects)), np.empty((variants, effects))
    if start is not None:
        weights, variances, noise, before, _ = start
        scales[1:], linked = ratio, False
        means[:, : before.shape[1]] = before
        residual -= predictor(design, before)
    scales[0] = 1.0  # the first effect's stays 1, since the lattice carries the size
    started, bounds = time.perf_counter(), []
    for round_ in range(SWEEPS):
        spread, bound = sweep(design, grams, residual, means, noise, variances, weights, scales, classes, sizes, cavities)
        left = float(np.dot(residual.astype(np.float64), residual))
        bounds.append(bound - 0.5 * degrees * np.log(2 * np.pi * noise) - (left + spread) / (2 * noise))
        if (not linked or step <= SMALLEST_STEP) and len(bounds) > QUIET and np.abs(np.diff(bounds[-QUIET - 1 :])).max() < SETTLED:
            break
        noise = (left + spread) / degrees
        if start is not None:
            continue
        tried = []
        for factor in (1.0, step, 1.0 / step) if linked else (1.0,):
            other = np.concatenate([[1.0], scales[1:] * factor])
            tried.append((*best_prior(likelihoods(grams, cavities, noise, variances, other, sizes), weights, classes), other))
        weights, _, scales = max(tried, key=lambda one: one[1])
        if linked and scales is tried[0][2]:
            step = max(np.sqrt(step), SMALLEST_STEP)
    logs = likelihoods(grams, cavities, noise, variances, scales, sizes) + np.log(weights[classes])
    shares = np.exp(logs - logs.max(axis=1, keepdims=True))
    expected = sizes * (shares @ variances) / shares.sum(axis=1)
    learned = {"seconds": time.perf_counter() - started, "sweeps": round_ + 1, "converged": round_ + 1 < SWEEPS, "ratio": float(scales[-1]) if linked else None,
               "acting": (1 - weights[:, 0]).tolist(), "size": (weights @ variances).tolist(), "noise": float(noise), "bound": bounds[-1]}
    print(f"{name}: {json.dumps(learned)}", flush=True)
    return means, expected, learned | {"bounds": bounds}, (weights, variances, noise, means, cavities)


@numba.njit(nogil=True, fastmath={"reassoc", "contract"})
def walk(design, grams, residual, now, noise, variances, log_weights, scales, random, means, counts):
    """One sweep of a chain: every variant's first ``scales.size`` effects ``now`` are drawn given all others, from the likelihood that ``sweep`` describes. Adds their expected values to
    ``means`` and the nodes drawn to ``counts``. Returns the expected slope of the log evidence in the log of the ratio of the own effects' variance to the shared one's."""
    (variants, _, people), effects, nodes = design.shape, scales.size, variances.size
    slope, root, shift, logs = 0.0, np.sqrt(scales), np.empty(effects), np.empty(nodes)
    narrowed, centres, drawn = np.empty((nodes, effects)), np.empty((nodes, effects)), np.empty(effects)
    for variant in range(variants):
        own = grams[variant, :effects, :effects] / noise
        for effect in range(effects):
            along = np.float32(0.0)
            row = design[variant, effect]
            for person in range(people):
                along += row[person] * residual[person]
            shift[effect] = along / noise
        information, axes = np.linalg.eigh(root.reshape(-1, 1) * own * root)
        turned = axes.T @ (root * (shift + own @ now[variant, :effects]))
        for node in range(nodes):
            logs[node] = log_weights[node]
            for axis in range(effects):
                narrowed[node, axis] = variances[node] / (1.0 + variances[node] * information[axis])
                centres[node, axis] = turned[axis] * narrowed[node, axis]
                logs[node] += 0.5 * (turned[axis] * centres[node, axis] - np.log1p(variances[node] * information[axis]))
        share = np.exp(logs - logs.max())
        share /= share.sum()
        left, chosen = random.random(), nodes - 1
        for node in range(nodes):
            left -= share[node]
            if left < 0:
                chosen = node
                break
        counts[chosen] += 1
        mean = np.zeros(effects)
        for node in range(nodes):
            for axis in range(effects):
                mean[axis] += share[node] * centres[node, axis]
            for effect in range(1, effects):
                if variances[node] > 0:
                    square = 0.0
                    for axis in range(effects):
                        square += axes[effect, axis] ** 2 * (narrowed[node, axis] + centres[node, axis] ** 2)
                    slope += 0.5 * share[node] * (square / variances[node] - 1.0)
        means[variant, :effects] += root * (axes @ mean)
        for axis in range(effects):
            drawn[axis] = centres[chosen, axis] + np.sqrt(narrowed[chosen, axis]) * random.standard_normal()
        new = root * (axes @ drawn)
        for effect in range(effects):
            step = np.float32(new[effect] - now[variant, effect])
            if step != 0:
                row = design[variant, effect]
                for person in range(people):
                    residual[person] -= step * row[person]
            now[variant, effect] = new[effect]
    return slope


def sampled(design: np.ndarray, grams: np.ndarray, outcome: np.ndarray, degrees: int, name: str, ratios: tuple[float, ...] = RATIOS, given: tuple | None = None,
            burn: int = BURN, kept: int = KEPT, seed: int = 1) -> tuple[np.ndarray, dict]:
    """The effects' posterior means at each of the ``ratios`` [ratios, variants, effects], whose first is 0, and what was learned: the evidence of each ratio beyond that of the first and the
    shares it gives them. ``given``: the nodes' variances and weights and the noise, which are then held."""
    (variants, effects, _), started, random = design.shape, time.perf_counter(), np.random.default_rng(seed)
    total = float(outcome @ outcome) / degrees
    variances, weights, noise = given or (np.concatenate([[0.0], total * degrees / grams[:, 0, 0].mean() * np.logspace(-7, -0.5, NODES - 1)]), np.full(NODES, 1.0 / NODES), total)
    now, solutions, slopes, acting = np.zeros((variants, effects)), np.zeros((len(ratios), variants, effects)), np.zeros((len(ratios), kept)), []
    for number, ratio in enumerate(ratios):
        scales = np.concatenate([[1.0], np.full(effects - 1, ratio)]) if ratio else np.ones(1)
        residual = outcome.astype(np.float32) - predictor(design, now)
        for turn in range(burn + kept):
            means, counts = np.zeros((variants, effects)), np.zeros(variances.size, dtype=np.int64)
            with np.errstate(divide="ignore"):
                slope = walk(design, grams, residual, now, noise, variances, np.log(weights), scales, random, means, counts)
            if given is None:
                noise = float(np.dot(residual.astype(np.float64), residual)) / random.chisquare(degrees)
                weights = random.dirichlet(counts + SPREAD)
            if turn >= burn:
                solutions[number] += means / kept
                slopes[number, turn - burn] = slope
        acting.append(1.0 - weights[0])
    # Near 0 the slope in the log grows as the ratio itself, so that its integral from 0 to the first ratio is the slope there.
    mean, evidence = slopes.mean(axis=1), np.zeros(len(ratios))
    evidence[1:] = mean[1:2].sum() + np.concatenate([[0.0], np.cumsum(0.5 * (mean[2:] + mean[1:-1]) * np.diff(np.log(ratios[1:])))])[: len(ratios) - 1]
    shares = np.exp(evidence - evidence.max())
    shares /= shares.sum()
    halves = slopes.reshape(len(ratios), 2, -1).mean(axis=2)
    learned = {"seconds": time.perf_counter() - started, "ratio": float(shares @ ratios), "shares": shares.tolist(), "bounds": evidence.tolist(), "slopes": mean.tolist(),
               "slopes_apart": (halves[:, 1] - halves[:, 0]).tolist(), "acting": acting, "noise": float(noise)}
    print(f"{name}: {json.dumps(learned)}", flush=True)
    return solutions, learned


def predictor(design: np.ndarray, means: np.ndarray) -> np.ndarray:
    """Every person's sum of the columns times ``means``, whose effects may be the first few only. In parts: one product over all of it would copy the design,
    once in every worker."""
    total = np.zeros(design.shape[2], dtype=np.float32)
    for start in range(0, len(design), 256):
        total += np.einsum("vep,ve->p", design[start : start + 256, : means.shape[1]], means[start : start + 256].astype(np.float32))
    return total


def normal_sizes(means: np.ndarray, cavities: np.ndarray, precisions: np.ndarray) -> np.ndarray:
    """The normal priors' variances under which each variant's posterior mean, given the others, is the one it has."""
    kept = np.divide(means, cavities, out=np.zeros_like(means), where=cavities != 0)  # the posterior variance: mean over shift
    return np.maximum(kept, 0) / np.maximum(1 - kept * precisions, np.finfo(np.float32).eps)


def conjugate_gradients(product, right: np.ndarray, tolerance: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """The solutions of a positive definite system with eigenvalues of 1 or more for the columns ``right``, and for each column z what the same steps say of z' log(matrix) z
    (Golub and Meurant's quadrature)."""
    solution, left, direction = np.zeros_like(right), right.copy(), right.copy()
    square = first = np.sum(right**2, axis=0)
    lengths, turns = [], []
    while (square > tolerance**2 * first).any():
        image = product(direction)
        lengths.append(square / np.sum(direction * image, axis=0))
        solution += lengths[-1] * direction
        left -= lengths[-1] * image
        square, before = np.sum(left**2, axis=0), square
        turns.append(square / before)
        direction = left + turns[-1] * direction
    logs = np.zeros(right.shape[1])
    if lengths:
        alpha, beta = np.array(lengths), np.array(turns)
        for column in range(right.shape[1]):
            diagonal = 1 / alpha[:, column] + np.concatenate([[0], beta[:-1, column] / alpha[:-1, column]])
            beside = np.sqrt(beta[:-1, column]) / alpha[:-1, column]
            values, vectors = np.linalg.eigh(np.diag(diagonal) + np.diag(beside, 1) + np.diag(beside, -1))
            logs[column] = first[column] * np.sum(vectors[0] ** 2 * np.log(np.maximum(values, 1)))
    return solution, logs


def normal_solutions(design: np.ndarray, sizes: np.ndarray, outcome: np.ndarray, noise: float, seed: int, directions: int = DIRECTIONS,
                     probes: int = PROBES) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """At each of ``RATIOS`` the posterior means [ratios, variants, effects] with the prior variances ``sizes`` held, 0 for one to leave out, the log evidence up to a constant, and what each probe
    says of the evidence's random part [ratios, probes]. With K the people's covariance over the noise, A = 1 + K is split into M^1/2 (M^-1/2 A M^-1/2) M^1/2, M = 1 + K's
    strongest directions as Nystroem's method finds them."""
    variants, effects, people = design.shape
    rng, chosen = np.random.default_rng(seed), np.flatnonzero(sizes)
    parts = [chosen[start : start + 64] for start in range(0, chosen.size, 64)]  # copies of the design, so small ones
    signs, sketch = rng.choice([-1.0, 1.0], (people, probes)), np.linalg.qr(rng.standard_normal((people, min(directions, people // 2))))[0]
    means, evidence, random = np.zeros((len(RATIOS), variants, effects)), np.empty(len(RATIOS)), np.empty((len(RATIOS), probes))
    for index, ratio in enumerate(RATIOS):
        used = 1 if ratio == 0 else effects
        scales = np.outer(sizes, [1.0, *[ratio] * (used - 1)]).astype(np.float32)

        def covariance(vectors: np.ndarray) -> np.ndarray:
            total, narrow = np.zeros(vectors.shape, dtype=np.float32), vectors.astype(np.float32)
            for part in parts:
                rows = design[part, :used].reshape(-1, people)
                total += rows.T @ (scales[part].reshape(-1, 1) * (rows @ narrow))
            return total.astype(np.float64) / noise

        image = covariance(sketch)
        lift = np.sqrt(people) * np.finfo(np.float32).eps * np.linalg.norm(image)
        image += lift * sketch
        within = sketch.T @ image
        basis, roots, _ = np.linalg.svd(np.linalg.solve(np.linalg.cholesky((within + within.T) / 2), image.T).T, full_matrices=False)
        strengths = np.maximum(roots**2 - lift, 0)
        shorter = 1 / np.sqrt(1 + strengths) - 1

        def scaled(vectors: np.ndarray) -> np.ndarray:
            return vectors + basis @ (shorter[:, None] * (basis.T @ vectors))

        solved, logs = conjugate_gradients(lambda vectors: scaled((moved := scaled(vectors)) + covariance(moved)), np.column_stack([scaled(outcome[:, None]), signs]))
        dual = scaled(solved[:, :1])[:, 0]
        for part in parts:
            means[index, part, :used] = scales[part] * (design[part, :used].reshape(-1, people) @ dual.astype(np.float32)).reshape(-1, used) / noise
        random[index] = -0.5 * logs[1:]
        evidence[index] = -0.5 * float(outcome @ dual) / noise - 0.5 * np.log1p(strengths).sum() + random[index].mean()
    return means, evidence, random


def fitted(method: str, design: np.ndarray, grams: np.ndarray, outcome: np.ndarray, degrees: int, name: str) -> tuple[np.ndarray, dict]:
    """The posterior means [variants, 1 + ancestries] by one of ``METHODS``; of ``own_averaged``, ``own_normal`` and ``own_sampled`` those at each of ``RATIOS``, which ``shares`` average."""
    variants, effects, people = design.shape
    if method == "own_effects":
        means, _, learned, _ = fit(design, grams, outcome, degrees, name)
        return means, learned
    if method == "unlinked_effects":
        squares = np.einsum("vaa->va", grams).reshape(-1, 1, 1)
        means, _, learned, _ = fit(design.reshape(-1, 1, people), squares, outcome, degrees, name, classes=np.tile((np.arange(effects) > 0).astype(np.int64), variants))
        return means.reshape(variants, effects), learned
    if method in ("shared_sampled", "own_sampled"):
        return sampled(design, grams, outcome, degrees, name, RATIOS[:1] if method == "shared_sampled" else RATIOS)
    shared, expected, learned, last = fit(design[:, :1], grams[:, :1, :1], outcome, degrees, name)
    means = np.concatenate([shared, np.zeros((variants, effects - 1))], axis=1)
    if method == "own_after_shared":
        left = outcome - predictor(design, shared)
        means[:, 1:], _, second, _ = fit(design[:, 1:], grams[:, 1:, 1:], left, degrees, name, sizes=expected, linked=False)
        learned = second | {"seconds": learned["seconds"] + second["seconds"], "converged": learned["converged"] and second["converged"], "shared": learned}
    if method == "own_normal":
        started, (noise, cavities), precisions = time.perf_counter(), (last[2], last[4]), grams[:, 0, 0] / last[2]
        held = normal_sizes(shared[:, 0], cavities[:, 0], precisions)
        held[held * precisions < SMALLEST_PULL] = 0
        means, evidence, random = normal_solutions(design, held, outcome, noise, 1)
        shares = np.exp(evidence - evidence.max())
        shares /= shares.sum()
        errors = (random - random[0]).std(axis=1, ddof=1) / np.sqrt(random.shape[1])
        learned = {"seconds": learned["seconds"] + time.perf_counter() - started, "converged": learned["converged"], "ratio": float(shares @ RATIOS), "shares": shares.tolist(),
                   "bound": float(evidence.max()), "bounds": evidence.tolist(), "errors": errors.tolist(), "variants": int(np.count_nonzero(held)),
                   "off_at_0": float(np.abs(means[0, :, 0] - shared[:, 0]).max() / np.abs(shared).max())}
        print(f"{name} normal: {json.dumps(learned)}", flush=True)
    if method == "own_averaged":
        solutions, runs = [means], [learned]
        for ratio in RATIOS[1:]:
            solution, _, run, last = fit(design, grams, outcome, degrees, f"{name} {ratio}", start=last, ratio=ratio)
            solutions.append(solution)
            runs.append(run)
        bounds = np.array([run["bound"] for run in runs])
        shares = np.exp(bounds - bounds.max())
        shares /= shares.sum()
        means = np.array(solutions)
        learned = {"seconds": sum(run["seconds"] for run in runs), "converged": all(run["converged"] for run in runs), "ratio": float(shares @ RATIOS), "shares": shares.tolist(),
                   "bound": float(bounds.max()), "bounds": bounds.tolist()}
    return means, learned


def ancestry_axes(cohort: Path, kind: str) -> np.ndarray:
    """What an ancestry's own effects are multiplied by [axes, people]."""
    if kind == "proportions":
        return np.load(cohort / "populations.npz")["proportions"].T
    known = np.load(cohort / "people.npz")
    components = known["covariates"][:, [str(name).startswith("pc") for name in known["covariate_names"]]]
    centred = components - components[known["training"]].mean(axis=0)
    return centred.T / np.sqrt(centred[known["training"]].var(axis=0).sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--traits", nargs="+", required=True, help="patterns of measured traits")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--axes", choices=("proportions", "components"), default="proportions")
    parser.add_argument("--workers", type=int, default=1)
    arguments = parser.parse_args()
    cohort = arguments.cohort
    known, codes, traits = np.load(cohort / "people.npz"), np.load(cohort / "codes.npy", mmap_mode="r"), np.load(cohort / "traits.npz")
    training = known["training"]
    trained, basis = int(training.sum()), methods.covariate_basis(known["covariates"][training]).astype(np.float32)
    axes = np.concatenate([np.ones((1, training.size)), ancestry_axes(cohort, arguments.axes)]).astype(np.float32)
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
        target = arguments.out / cohort.name / name / f"{method}{'_components' if arguments.axes == 'components' else ''}.json"
        if target.exists():
            return
        outcome = traits_of[name] - basis @ (basis.T @ traits_of[name])
        means, learned = fitted(method, design, grams, outcome, trained - basis.shape[1], f"{name} {method}")
        solutions, shares = means.reshape(-1, *design.shape[:2]), np.array(learned.get("shares", [1.0]))
        scores = np.zeros((len(solutions), training.size - trained))
        for start in range(0, codes.shape[0], 512):
            part = slice(start, start + 512)
            dosages = codes[part, trained:].astype(np.float32) / np.float32(CODES_PER_DOSAGE) - centres[part, None]
            for score, solution in zip(scores, solutions):
                score += np.einsum("vp,vp->p", dosages, solution[part] @ axes[:, trained:])
        target.parent.mkdir(parents=True, exist_ok=True)
        save(target.with_suffix(".npz"), genetic_mean=shares @ scores, genetic_means=scores, effects=np.einsum("s,sve->ve", shares, solutions))
        target.write_text(json.dumps(learned | {"commit": commit, "processor": processor(), "cores": 1}))

    traits_of = {name: traits[name][:trained] for name in names}
    with ThreadPoolExecutor(arguments.workers) as pool:
        list(pool.map(one, [(name, method) for name in names for method in arguments.methods]))
    print(f"peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2:.1f} GB")


if __name__ == "__main__":
    main()
