"""How many of the prior's directions have a response of their own? One fit, stopped at the first complete curvature matrix.

    uv run --with msprime==1.4.5 python -m benchmarks.independent_directions WORK quantitative|yesno > matrices.txt

The trait is the cohort's own, or a yes/no one with 10 % cases, in the first 30,000 people of the cohort ``100k`` (``benchmarks.speed``). To try the command
add ``2k 2000``.

When a fit opens a closed penalty weight it asks for the response of the posterior to every direction of the prior's coefficients. The response is linear
in what a direction does to each record's mean and variance. Directions that do nearly the same to all records need one solve between them. Here the
effects of all directions are taken in units of the posterior's own spread, each direction brought to length one, and their singular vectors asked for
instead, down to a share of the largest singular value. Compared with today's way (every direction by itself) at the accuracy the fit asks for; both
are measured against every direction solved to 1e-9. Errors: largest |difference| of an entry over the root of its two diagonal entries."""
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from benchmarks import speed
from sv_pgs import scale_mixture_ep as engine
from sv_pgs import stage2_wiring
from sv_pgs.cli import main

work, kind, name, count = Path(sys.argv[1]).resolve(), sys.argv[2], *(sys.argv[3:] or ("100k", "30000"))
root, count = work / name, int(count)
work = work / f"{name}.{kind}"
work.mkdir(parents=True, exist_ok=True)
speed.cohort(name, root)
if not (work / "store").exists():
    subprocess.run([sys.executable, "-m", "benchmarks.run_commit", "store", str(root), str(work)], check=True, stdout=sys.stderr)
columns_of = engine._total_curvature_columns
GROUP = 132


def examine(prior, coefficients, cavity, posterior, working_bytes, asked, derivatives, fixed):
    size = fixed.shape[0]
    every = np.eye(size)

    def response(directions, tolerance):
        started, parts, worst = time.perf_counter(), [], 0.0
        for first in range(0, directions.shape[1], GROUP):
            some = directions[:, first:first + GROUP]
            total, reached = columns_of(prior, coefficients, cavity, posterior, working_bytes, tolerance, some, derivatives=derivatives, fixed_cavity=fixed)
            parts.append(total - fixed @ some)
            worst = max(worst, reached)
        return np.hstack(parts), time.perf_counter() - started, worst

    def through(density, scale):
        return engine._through_z(prior, derivatives.density_blocks(density, prior), scale, every)

    began = time.perf_counter()
    variance = derivatives.variance
    live = variance > 0.0
    mean_by_z = through("mean_by_density", derivatives.mean_by_log_scale)
    variance_by_z = through("second_by_density", derivatives.second_by_log_scale) - 2.0 * derivatives.mean[:, None] * mean_by_z
    mean_by_z = mean_by_z[live] / np.sqrt(variance[live])[:, None]
    variance_by_z = variance_by_z[live] / (np.sqrt(2.0) * variance[live])[:, None]
    gram = mean_by_z.T @ mean_by_z + variance_by_z.T @ variance_by_z
    del mean_by_z, variance_by_z
    length = np.sqrt(np.diag(gram))
    length[length == 0.0] = 1.0
    values, vectors = np.linalg.eigh(gram / np.outer(length, length))
    share, vectors = np.sqrt(np.maximum(values[::-1], 0.0) / values[-1]), vectors[:, ::-1]
    print(f"DIRECTIONS {size}, records {variance.shape[0]}, asked to {asked:.3g}; found in {time.perf_counter() - began:.1f} s, which the arms below leave out", flush=True)
    print("INDEPENDENT", " ".join(f"{level:.0e}:{int(np.count_nonzero(share > level))}" for level in 10.0 ** -np.arange(1, 9)), flush=True)

    truth, seconds, worst = response(every, 1e-9)
    diagonal = np.sqrt(np.maximum(np.abs(np.diag(fixed + truth)), np.finfo(float).tiny))
    print(f"TRUTH {seconds:.1f} s, reached {worst:.2g}, unlike its transpose by {np.max(np.abs(truth - truth.T) / np.outer(diagonal, diagonal)):.2g}", flush=True)

    def tell(name, got, seconds, asked_for):
        error = np.max(np.abs(got - truth) / np.outer(diagonal, diagonal))
        print(f"ARM {name}\t{asked_for} directions\t{seconds:.1f} s\tlargest error {error:.2g}\tin the norm {np.linalg.norm(got - truth, 2) / np.linalg.norm(fixed + truth, 2):.2g}", flush=True)

    def today(tolerance=asked):
        got, seconds, _worst = response(every, tolerance)
        tell(f"today, solved to {tolerance:.1e}", got, seconds, size)

    def fewer(level, tolerance=asked):
        kept = int(np.count_nonzero(share > level))
        started = time.perf_counter()
        got, _seconds, _worst = response(vectors[:, :kept] / length[:, None], tolerance)
        got = got @ (vectors[:, :kept].T * length)
        tell(f"singular values above {level:.0e}, solved to {tolerance:.1e}", got, time.perf_counter() - started, kept)

    today()
    for level in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
        fewer(level)
    for level in (1e-5, 1e-3):
        fewer(level)
    today()
    today(1e-2)
    for level in (1e-3, 1e-2):
        fewer(level, 1e-2)
    print("MEASURED", flush=True)
    os._exit(0)


def watched(prior, coefficients, cavity, posterior, working_bytes, relative_tolerance, directions, derivatives=None, fixed_cavity=None):
    if directions.shape[1] >= 100:
        engine.solve_key.set(None)  # no answer held from another group of directions
        examine(prior, coefficients, cavity, posterior, working_bytes, relative_tolerance, derivatives, fixed_cavity)
    return columns_of(prior, coefficients, cavity, posterior, working_bytes, relative_tolerance, directions, derivatives=derivatives, fixed_cavity=fixed_cavity)


engine._total_curvature_columns = watched
widest = stage2_wiring._block_cap
stage2_wiring._block_cap = lambda *given: min(8192, widest(*given))
people, traits = np.load(root / "people.npz"), np.load(root / "traits.npz")
rows = np.flatnonzero(people["training"])[:count]
covariates = people["covariates"][rows]
target = traits["quantitative"][rows]
if kind == "yesno":
    liability = traits["genetic"][rows] + 0.2 * covariates[:, 0] + 0.2 * (covariates[:, 1] - 0.5) + np.sqrt(0.95) * np.random.default_rng(7).normal(size=rows.size)
    target = (liability > np.quantile(liability, 0.9)).astype(float)
np.savez(
    work / "cohort.npz", research_ids=np.array([f"person{person}" for person in rows]), store_columns=rows, covariates=covariates,
    covariate_names=people["covariate_names"], covariate_columns=np.ones((1, covariates.shape[1]), dtype=bool), targets=target[:, None],
    training=np.ones((rows.size, 1), dtype=bool), model_names=np.array([kind]), trait_types=np.array(["binary" if kind == "yesno" else "quantitative"]),
)
code = main(["fit", str(work / "store"), str(work / "cohort.npz"), str(work / "model")])
print("THE FIT ENDED WITHOUT A COMPLETE MATRIX", code)
sys.exit(3)
