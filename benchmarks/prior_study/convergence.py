"""The ten fits that ran away, fitted again: does the search of the learned prior settle?

    uv run python -m benchmarks.prior_study.convergence FOLDER

Fetches the public files, builds the cohort ``small`` (10,000 records), draws the traits, and fits the ten cases with 5,000
people. Beside them stand, for the same traits, the exact posterior under one Gaussian (``exact_gaussian``) and the variance
where one Gaussian's evidence bound is highest (``highest_bound``, no fit). Writes FOLDER/fits.tsv in the form of
benchmarks/results/convergence/fits.tsv, prints a line per case, and ends with status 1 unless all ten converge in place.
Results are kept by commit, and only those of an engine without uncommitted changes are used again.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.prior_study import arms
from benchmarks.prior_study import cohort as cohorts
from benchmarks.prior_study.bound import best_bounds

TRAIN = 5_000
CASES = (
    ("full", "infinitesimal", 0.007, 1), ("full", "infinitesimal", 0.007, 2), ("full", "infinitesimal", 0.007, 4), ("full", "sparse", 0.007, 4),
    ("full", "sv_per_base", 0.007, 1), ("full", "annotated", 0.007, 4), ("one_density", "annotated", 0.007, 4), ("full", "structured", 0.007, 0),
    ("full", "wrong", 0.007, 3), ("full", "wrong", 0.05, 1),
)
"""Arm, scenario, heritability and seed. Chosen because they ran away at an older commit although the exact fit finds a
signal in the same data: they say whether it still happens, not how often."""
FIELDS = (
    "scenario", "heritability", "seed", "trained", "people", "records", "variants", "method", "scored", "r2", "slope", "converged", "seconds", "peak_gb", "cores",
    "commit", "tool", "python", "processor", "note", "true_variance", "learned_variance", "coverage", "last_stage_certified", "ran_away", "bound_rise",
)
"""``variance``: of the genetic values, summed over the records. ``bound_rise``: of ``highest_bound``, over no effects, in nats."""
FIT_THREADS = 4
FIT_MEMORY = 8_000_000_000


def processor_name() -> str:
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:
        return platform.processor() or platform.machine()
    return next((line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")), platform.machine())


def times_true(record: dict) -> float:
    """The learned variance over the true one; NaN where the fit gave none."""
    variance = record.get("variance")
    return variance["learned"] / variance["true"] if variance and variance["true"] else math.nan


def ran_away(record: dict) -> bool:
    """The learned genetic variance is above 1, the trait's whole variance, and the prediction is of no use: the true value's
    slope on it is beyond 10 either way, or there is none. A heavy tail alone can give a large variance beside a good
    prediction."""
    slope, variance = record.get("slope"), record.get("variance")
    return variance is not None and variance["learned"] > 1.0 and not (slope is not None and abs(slope) <= 10.0)


def ending(stages: list[str]) -> str:
    """How each stage of the empirical Bayes ended, in the fit's own words without their details."""
    return "; ".join(re.split(r",| \(| over [0-9]", stage.removeprefix("model 0: "))[0].replace("`", "") for stage in stages)


def number(value: float | None) -> str:
    return "" if value is None else f"{value:.6g}"


def fit_row(record: dict, commit: str, python: str, processor: str) -> dict:
    """A result of ``arms`` as a row of fits.tsv."""
    scenario, heritability, seed = record["scenario"].rsplit("_", 2)
    stages, variance, together = record.get("stages") or [], record.get("variance") or {}, record.get("fitted_together", 1)
    notes = [f"seconds for {together} traits together"] * (together > 1) + ["no result"] * bool(record.get("failed")) + [ending(stages)] * bool(set(stages) - {"certified"})
    return {
        "scenario": scenario, "heritability": heritability.removeprefix("h"), "seed": seed.removeprefix("s"), "trained": record.get("train_group", "all"),
        "people": record["train_count"], "records": record.get("records") or "", "variants": "all", "method": record["arm"], "scored": "all",
        "r2": "" if record.get("failed") else number(record["r2"]), "slope": number(record.get("slope")), "converged": "yes" if record["converged"] else "no",
        "seconds": f"{record['fit_seconds']:.0f}", "peak_gb": number(record.get("peak_rss_gb")), "cores": record.get("cores", ""), "commit": commit, "tool": "exact_reml.py" if record["arm"] == "exact_gaussian" else "SV-PGS",
        "python": python, "processor": processor, "note": "; ".join(notes),
        "true_variance": number(variance.get("true")), "learned_variance": number(variance.get("learned")), "coverage": number(record.get("coverage")),
        "last_stage_certified": ("yes" if stages[-1] == "certified" else "no") if stages else "", "ran_away": "" if not variance else "yes" if ran_away(record) else "no",
    }


def bound_rows(cohort: Path, names: list[str]) -> list[dict]:
    """A row for each of the traits ``names``: where one Gaussian's bound is highest."""
    people, started = arms.Cohort.open(cohort, "truth", TRAIN), time.time()
    genotypes = people.dosages(slice(None), people.training).astype(np.float64)
    total = float(genotypes.var(axis=1).sum())
    phenotypes = np.column_stack([np.load(cohort / "study" / name / "truth.npz")["phenotype"][people.training] for name in names])
    rows = []
    for name, best in zip(names, best_bounds(genotypes, people.covariates[people.training], phenotypes)):
        scenario, heritability, seed = name.rsplit("_", 2)
        rows.append({
            "scenario": scenario, "heritability": heritability.removeprefix("h"), "seed": seed.removeprefix("s"), "trained": "all", "people": TRAIN,
            "records": len(genotypes), "variants": "all", "method": "highest_bound", "scored": "all", "seconds": f"{time.time() - started:.0f}",
            "tool": "bound.py", "note": f"no fit; seconds for {len(names)} traits together", "learned_variance": number(best.variance * total), "bound_rise": number(best.rise),
        })
    return rows


def write_rows(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as handle:
        table = csv.DictWriter(handle, FIELDS, delimiter="\t", lineterminator="\n")  # a row without a field leaves it empty
        table.writeheader()
        table.writerows(rows)


def engine_commit() -> tuple[str, bool]:
    """The checkout's commit, and whether the package or the benchmarks differ from it."""
    def git(*arguments: str) -> str:
        return subprocess.run(["git", "-C", str(Path(__file__).parents[2]), *arguments], check=True, capture_output=True, text=True).stdout.strip()
    return git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--", "sv_pgs", "benchmarks", "uv.lock"))


def fit(cohort: Path, out: Path, case: tuple[str, str, float, int], again: bool) -> dict:
    """One fit in a process of its own, with the threads and the memory of the recorded ones. A fit that ends with an error
    is a result too."""
    arm, scenario, heritability, seed = case
    name, started = f"{scenario}_h{heritability}_s{seed}", time.time()
    path = out / f"{arm}_truth_all_n{TRAIN}" / name / "result.json"
    if again or not path.exists():
        environment = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMBA_NUM_THREADS": str(FIT_THREADS), "RUNQ_MEM_BYTES": str(FIT_MEMORY)}
        options = ["--train", str(TRAIN), "--scenarios", scenario, "--heritabilities", str(heritability), "--seeds", str(seed), "--out", str(out)]
        with open(out / f"{arm}-{name}.log", "w") as log:
            ended = subprocess.run([sys.executable, "-m", "benchmarks.prior_study.arms", "fit", "--cohort", str(cohort), "--arm", arm, *options], env=environment, stdout=log, stderr=log)
        if ended.returncode:
            return {"arm": arm, "scenario": name, "train_count": TRAIN, "r2": 0.0, "failed": True, "converged": False, "fit_seconds": time.time() - started, "stages": [f"error: see {log.name}"]}
    return json.loads(path.read_text()) | {"cores": FIT_THREADS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=max(len(os.sched_getaffinity(0)) // FIT_THREADS, 1), help="fits at a time, each with 4 threads and up to 3 GB")
    args = parser.parse_args()
    commit, changed = engine_commit()
    cohort, out = cohorts.build("small", args.folder), args.folder / "results" / (commit[:8] + "-changed" * changed)
    out.mkdir(parents=True, exist_ok=True)
    traits = sorted({case[1:] for case in CASES})
    if not all((cohort / "study" / f"{scenario}_h{heritability}_s{seed}" / "truth.npz").exists() for scenario, heritability, seed in traits):
        subprocess.run([sys.executable, "-m", "benchmarks.prior_study.traits", "--cohort", str(cohort), "--scenarios", *sorted({trait[0] for trait in traits})], check=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        records = list(pool.map(lambda case: fit(cohort, out, case, changed), [*CASES, *(("exact_gaussian", *trait) for trait in traits)]))
    ran = {"commit": commit + "-changed" * changed, "python": platform.python_version(), "processor": processor_name()}
    exact = {record["scenario"]: record for record in records[len(CASES):]}
    bounds = [row | ran | {"true_variance": number(exact[name]["variance"]["true"])} for name, row in zip(exact, bound_rows(cohort, list(exact)))]
    write_rows(args.folder / "fits.tsv", [fit_row(record, **ran) for record in records] + bounds)
    for record in records[:len(CASES)]:
        beside = exact[record["scenario"]]
        print(
            f"{record['arm']:12} {record['scenario']:24} {'ran away' if ran_away(record) else 'stayed'}, {'converged' if record['converged'] else 'did not converge'}: "
            f"r2 {record['r2']:.4f}, learned {times_true(record):.3g} times the true variance; exact fit: r2 {beside['r2']:.4f}, {times_true(beside):.3g} times"
        )
    away, open_ended = sum(map(ran_away, records[:len(CASES)])), sum(not record["converged"] for record in records[:len(CASES)])
    print(f"{away} of {len(CASES)} ran away, {open_ended} did not converge")
    sys.exit(int(away + open_ended > 0))


if __name__ == "__main__":
    main()
