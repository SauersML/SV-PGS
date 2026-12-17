"""The learned prior fitted to effects without LD whose truth is known, so that only the search of the prior decides the score.

    python -m benchmarks.prior_study.unlinked --method NAME --commit HASH --slopes 0 1 2 --shares 0.05 0.2 1 --seeds 500 516 > rows.tsv

Each problem has 600 records. A record's effect is zero, or with probability ``share`` N(0, .01 exp(slope a)), a its annotation, uniform
on [-1, 1]. Its estimate has a precision uniform on [100, 800]. For unlinked standardized records the r2 of the score with the genetic
value of new people is exact: (b'm)^2 / (b'b m'm), b the effects and m their posterior means. Every problem is fitted twice, with one
density for all records and then, from there, with the annotation. Prints rows for a ``fits.tsv``, those of the true prior among them.
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product

import numba
import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.contest import processor
from benchmarks.summarize import FITS, table_text
from benchmarks.engine_modules import ENGINE
from sv_pgs import prior_search, scale_mixture, tilted_laws

RECORDS = 600
OWN = ("annotation_slope", "share", "evidence", "density_weight", "annotation_weight")
"""The problem's ``slope`` and ``share``, V at the fit's end, and the logarithms of its two penalty weights."""
WORKING_BYTES, TOLERANCE, LATTICE_ERROR = 1 << 26, 1.0 / 128.0, 1e-3


def problem(slope: float, share: float, seed: int) -> tuple[list[scale_mixture.ScaleMixturePrior], tilted_laws.Cavity, np.ndarray, np.ndarray]:
    """The prior without and with the annotation, what the data say of each effect, the effects, and their variances where not zero."""
    rng = np.random.default_rng(seed)
    annotation = rng.uniform(-1.0, 1.0, RECORDS)
    effect = np.where(rng.random(RECORDS) < share, 0.1 * np.exp(0.5 * slope * annotation) * rng.standard_normal(RECORDS), 0.0)
    precision = rng.uniform(100.0, 800.0, RECORDS)
    cavity = tilted_laws.Cavity(precision=precision, shift=precision * effect + np.sqrt(precision) * rng.standard_normal(RECORDS))
    offset = np.zeros(RECORDS)
    nodes, floor, top = scale_mixture.derived_lattice(cavity.precision, cavity.shift, offset, LATTICE_ERROR)
    prior = scale_mixture.scale_mixture_prior(
        class_index=np.zeros(RECORDS, np.int64), log_variance_offset=offset, annotation_design=annotation[:, None],
        annotation_groups=(scale_mixture.AnnotationGroup(columns=np.array([0]), penalty=np.eye(1)),), nodes=nodes, floor=floor, top=top,
    )
    return [scale_mixture.without_annotations(prior), prior], cavity, effect, 0.01 * np.exp(slope * annotation)


def fixed_points(prior: scale_mixture.ScaleMixturePrior, cavity: tilted_laws.Cavity, models: Sequence[scale_mixture.MixtureHyperparameters]) -> list[prior_search.FixedPoint]:
    """Without LD an effect's cavity is its own estimate, whatever the prior."""
    points = []
    for model in models:
        moments = tilted_laws.tilted_moments(prior, model, cavity, WORKING_BYTES)
        points.append(prior_search.FixedPoint(
            cavity=cavity, curvature=lambda _moves, count, _tolerance: (np.zeros((count, count)), 0.0), mean=moments.mean, evidence_offset=0.0, effective_effects=float(np.sum(cavity.precision * moments.variance)),
            precision_norm=lambda direction, variance=moments.variance: float(np.sum(np.square(direction) / variance)),
        ))
    return points


def true_means(variance: np.ndarray, share: float, cavity: tilted_laws.Cavity) -> np.ndarray:
    """The posterior means under the prior that drew the effects."""
    total = cavity.precision + 1.0 / variance
    log_odds = -0.5 * np.log(variance * total) + 0.5 * np.square(cavity.shift) / total
    return cavity.shift / total * share / (share + (1.0 - share) * np.exp(-log_odds))


def fits(task: tuple[float, float, int], method: str, commit: str) -> list[dict[str, object]]:
    slope, share, seed = task
    priors, cavity, effect, variance = problem(*task)
    common = {"scenario": f"no LD, slope {slope:g}, {share:.0%} not zero", "seed": seed, "trained": "all", "records": RECORDS, "variants": "all", "scored": "all",
              "annotation_slope": slope, "share": share}

    def scored(mean: np.ndarray) -> dict[str, float]:
        size = float(mean @ mean)
        return {"r2": float(effect @ mean) ** 2 / (float(effect @ effect) * size) if size else 0.0, "slope": float(effect @ mean) / size if size else np.nan}

    rows, start = [common | {"method": "the true prior"} | scored(true_means(variance, share, cavity))], scale_mixture.initial_hyperparameters(priors[0])
    for name, prior in zip(("one density", "annotated"), priors):
        if name == "annotated":
            start = scale_mixture.embed_hyperparameters(priors[0], prior, start)
        began = time.perf_counter()
        (fit,) = prior_search.fit_hyperparameters(prior, [start], partial(fixed_points, prior, cavity), WORKING_BYTES, TOLERANCE)
        seconds, start = time.perf_counter() - began, fit.hyperparameters
        weights = dict(zip(OWN[3:], map(float, start.log_smoothing)))
        rows.append(common | weights | scored(tilted_laws.tilted_moments(prior, start, cavity, WORKING_BYTES).mean) | {
            "method": f"{name}, {method}", "converged": "yes" if fit.certified else "no", "seconds": seconds, "cores": 1, "commit": commit,
            "python": platform.python_version(), "processor": processor(), "evidence": float(fit.step.evidence),
        })
    return rows


def one_thread() -> None:
    threadpool_limits(1)
    numba.set_num_threads(1)
    for module in ENGINE:
        if hasattr(module, "log"):
            module.log = lambda *_arguments, **_named: None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--slopes", type=float, nargs="+", required=True)
    parser.add_argument("--shares", type=float, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs=2, required=True, help="the first seed, and the one after the last")
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    tasks = list(product(arguments.slopes, arguments.shares, range(*arguments.seeds)))
    with ProcessPoolExecutor(arguments.workers, initializer=one_thread) as pool:
        rows = [row for found in pool.map(partial(fits, method=arguments.method, commit=arguments.commit), tasks) for row in found]
    sys.stdout.write(table_text((*FITS, *OWN), rows))


if __name__ == "__main__":
    main()
