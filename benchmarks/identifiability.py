"""How well do the data say what a class of variants contributes? The engine's learned mean variance per class against the truth.

Unlinked records, so that the engine's mean field is the exact posterior and its bound the exact evidence: what is off here
is off for want of information or through the prior's penalties, not through an approximation. LD only leaves less to
learn from. Classes of 100, 1,000 and 10,000 records share one fit, as in the engine. A record's "signal" is people x its
class's mean variance over the noise: at h2 0.3 spread over 100,000 records and 100,000 people it is about 0.4, on a
genome of 10 million variants at h2 0.5 about 0.01.

The engine reports no uncertainty for its learned prior. The interval tested here is the one its own evidence implies: the
curvature of the penalized evidence at the learned penalty weights, carried to the log of a class's mean variance. It takes
those weights as known, so it can cover too little through their own uncertainty as well as through the prior's shape. Where
the evidence is flat in a direction that a class feels, the interval is infinite: it covers, says nothing, and is counted.
Beside it stands the standard error at equal effects and no penalty, sqrt(2 / records) (1 + 1 / signal).

    uv run python -m benchmarks.identifiability
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np
from scipy import linalg
from threadpoolctl import threadpool_limits

from benchmarks.block_fit import BYTES
from benchmarks.exact_prior import DRAWS, Problem
from sv_pgs.scale_mixture_ep import Cavity, _data_objective, _penalty_matrix, _restricted_prior, class_log_density, fit_hyperparameters, initial_hyperparameters

PEOPLE = 100_000
RECORDS = (10_000, 1_000, 100)
EFFECTS = {"equal": None, "lognormal": 2.0, "sparse10": 0.1, "sparse1": 0.01}  # the spread of the log variance, or the share with an effect
BLOCK = 300


def log_mean_variances(prior, values, cavity) -> tuple[np.ndarray, np.ndarray]:
    """Per class, the log of the prior's mean variance and its standard error from the penalized evidence's curvature."""
    log_density = class_log_density(prior, values.coefficients)
    log_mean = np.logaddexp.reduce(log_density + prior.log_variance_grid, axis=1)
    slopes = np.zeros((prior.class_count, prior.coefficient_map.shape[0]))
    for kind in range(prior.class_count):
        nodes = slice(kind * prior.grid_size, (kind + 1) * prior.grid_size)
        slopes[kind, nodes] = np.exp(log_density[kind] + prior.log_variance_grid - log_mean[kind]) - np.exp(log_density[kind])
    infinite = frozenset(int(position) for position in np.flatnonzero(values.log_smoothing == np.inf))
    view, _allowed = _restricted_prior(prior, infinite)
    data = _data_objective(prior, values.coefficients, cavity, BYTES).hessian
    curvature = _penalty_matrix(view, values.log_smoothing[np.isfinite(values.log_smoothing)]) - view.coefficient_map.T @ data @ view.coefficient_map
    eigenvalues, vectors = linalg.eigh(curvature)
    along = (slopes @ view.coefficient_map) @ vectors
    # A direction in which the evidence does not fall has no finite standard error; one that a class does not feel costs it nothing.
    flat = eigenvalues <= 1e-10 * eigenvalues[-1]
    variance = np.sum(along[:, ~flat] ** 2 / eigenvalues[~flat], axis=1)
    return log_mean, np.where(np.abs(along[:, flat]).max(axis=1, initial=0.0) > 1e-6, np.inf, np.sqrt(variance))


def one(job) -> dict:
    effects_kind, signal, enrichment, seed = job
    rng = np.random.default_rng([seed, int(1e4 * signal), int(10 * enrichment), list(EFFECTS).index(effects_kind)])
    kinds = np.repeat(np.arange(len(RECORDS)), RECORDS)
    kinds = rng.permutation(kinds)
    signals = signal * np.array([1.0, enrichment, enrichment])
    noise = 1.0 / (1.0 + float(signals @ RECORDS) / PEOPLE)
    truth = signals * noise / PEOPLE
    given = EFFECTS[effects_kind]
    if effects_kind == "equal":
        relative = np.ones(kinds.size)
    elif effects_kind == "lognormal":
        relative = np.exp(given * rng.normal(size=kinds.size) - 0.5 * given**2)
    else:
        relative = (rng.random(kinds.size) < given) / given
    effects = np.sqrt(truth[kinds] * relative) * rng.normal(size=kinds.size)
    score = PEOPLE * effects + np.sqrt(PEOPLE * noise) * rng.normal(size=kinds.size)
    parts = np.array_split(np.arange(kinds.size), kinds.size // BLOCK)
    started = time.time()
    with threadpool_limits(1), ThreadPoolExecutor(1) as pool:
        problem = Problem.given([PEOPLE * np.eye(part.size) for part in parts], [score[part] for part in parts], [kinds[part] for part in parts], noise, PEOPLE, pool)
        points = problem.points("bound")
        (outer,) = fit_hyperparameters(problem.prior, [initial_hyperparameters(problem.prior, 0.5 * float(truth[kinds].mean()))], points, BYTES, 0.5 / DRAWS)
        points([outer.hyperparameters])
        log_mean, error = log_mean_variances(problem.prior, outer.hyperparameters, Cavity(precision=points.squares / points.noise, shift=points.shift.copy()))
        second = points.mean**2 + points.variance
    return {
        "effects": effects_kind, "signal": signal, "enrichment": enrichment, "seed": seed, "seconds": time.time() - started, "certified": bool(outer.certified), "refusal": outer.refusal,
        "log_ratio": (log_mean - np.log(truth)).tolist(), "error": error.tolist(),
        "realized": [float(np.sum(effects[kinds == kind] ** 2) / (RECORDS[kind] * truth[kind])) for kind in range(len(RECORDS))],
        "posterior": [float(np.sum(second[kinds == kind]) / (RECORDS[kind] * truth[kind])) for kind in range(len(RECORDS))],
        "log_weights": np.round(outer.hyperparameters.log_smoothing, 1).tolist(),
    }


def table(rows: list[dict]) -> str:
    lines = ["| effects | signal | enrichment | records | learned over true mean variance: median (10% to 90%) | within a factor 2 | claimed SE of its log, median | SE at equal effects | 95% interval covers (SE) | intervals without an end, coverage of the others | posterior over realized sum of squares: median (10% to 90%) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for setting in sorted({(row["effects"], -row["signal"], row["enrichment"]) for row in rows}):
        of = [row for row in rows if (row["effects"], -row["signal"], row["enrichment"]) == setting]
        ratios, errors = np.array([row["log_ratio"] for row in of]), np.array([row["error"] for row in of])
        realized, posterior = np.array([row["realized"] for row in of]), np.array([row["posterior"] for row in of])
        for kind, records in enumerate(RECORDS):
            low, middle, high = np.exp(np.quantile(ratios[:, kind], [0.1, 0.5, 0.9]))
            inside, ended = np.abs(ratios[:, kind]) <= 1.96 * errors[:, kind], np.isfinite(errors[:, kind])
            covered = float(np.mean(inside))
            signal = -setting[1] * (setting[2] if kind else 1.0)
            some = realized[:, kind] > 0  # a small sparse class can have no effect at all
            share = np.quantile(posterior[some, kind] / realized[some, kind], [0.1, 0.5, 0.9]) if some.any() else np.full(3, np.nan)
            lines.append(f"| {setting[0]} | {signal:g} | {setting[2]:g} | {records:,} | {middle:.2f} ({low:.2f} to {high:.2f}) | {np.mean(np.abs(ratios[:, kind]) <= np.log(2.0)):.0%} | {np.median(errors[:, kind]):.2f} "
                         f"| {np.sqrt(2.0 / records) * (1.0 + 1.0 / signal):.2f} | {covered:.0%} ({np.sqrt(max(covered * (1 - covered), 1 / len(of)) / len(of)):.0%}) | {np.sum(~ended)}, {f'{np.mean(inside[ended]):.0%}' if ended.any() else 'none'} | {share[1]:.2f} ({share[0]:.2f} to {share[2]:.2f}) |")
        lines.append(f"  {len(of)} traits, {sum(not row['certified'] for row in of)} fits not certified, {np.median([row['seconds'] for row in of]):.0f} s each")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--effects", nargs="+", choices=list(EFFECTS), default=list(EFFECTS))
    parser.add_argument("--signal", type=float, nargs="+", default=[3.0, 0.3, 0.03], help="of the largest class")
    parser.add_argument("--enrichment", type=float, nargs="+", default=[1.0, 5.0], help="of the two smaller classes")
    parser.add_argument("--traits", type=int, default=100)
    parser.add_argument("--workers", type=int, default=16)
    arguments = parser.parse_args()
    # Trait by trait, so that a run that ends early holds every setting.
    jobs = [(effects, signal, enrichment, seed) for seed in range(arguments.traits) for effects in arguments.effects for signal in arguments.signal for enrichment in arguments.enrichment]
    found = []
    with ProcessPoolExecutor(arguments.workers) as pool:
        for job in as_completed([pool.submit(one, job) for job in jobs]):
            found.append(job.result())
            print("CLASSES", json.dumps(found[-1]), flush=True)
            if len(found) in (len(jobs) // 5, len(jobs)):
                print(table(found), flush=True)


if __name__ == "__main__":
    main()
