"""Why does the learned prior predict worse than the best one in strong LD? Two comparisons on the same traits.

3,000 people, 1,800 records in strong LD, 10% of them causal with one effect variance per standardized genotype, heritability
0.2 (``shared_people`` of the tag below, design "dense").

``starts``     The package's fit from its own start, and with its first stage begun at the density where a simpler search ended:
               the same outer loop with one flexible density alone, on an exact Gram matrix, the noise learned with it.
``frequency``  The default prior before and after "every weight is tried", and before it with one prior variance per standardized
               genotype in place of one per allele.

    uv run --with msprime python benchmarks/prior_study/strong_ld.py starts OUT --seeds 9 10 13 15
    uv run --with msprime python benchmarks/prior_study/strong_ld.py frequency OUT --seeds 8 9 10 11 13 14 15 32 33

Each version of the package is unpacked into a folder of its own and each fit is a process of its own; the fits of a trait follow
each other on the same cores. ``OUT`` receives one JSON file per fit and ``fits.tsv``."""
from __future__ import annotations

import argparse
import functools
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np

SIMULATION = "experiment/prior_sweeps/930eabbb"  # the tag whose benchmarks/ draw the traits and hold the simpler search
FIRST_MEASURED = "85f23eeaf115a1fb2ce00ad91f19eb4b643ddf41"
RECENT = "a4c61bcf71aad6654dc525c105a6b95a19e1a377"
BEFORE = "ed5f4199929092cf4fe34f06887313d5469891a0"
AFTER = "627546ed0324d886202154e54551af0ed05f6321"
# Each fit's method and version, in order: the simpler search runs with the first version and leaves its density for the restarts.
FITS = {
    "starts": [("package_first", FIRST_MEASURED), ("simpler_search", FIRST_MEASURED), ("better_start_first", FIRST_MEASURED), ("package", RECENT), ("better_start", RECENT)],
    "frequency": [("full", BEFORE), ("full_all_tried", AFTER), ("per_genotype", BEFORE)],
}
TRAIT = ("dense", 0.2, 0.1)
COLUMNS = (
    "scenario heritability seed trained people records variants method scored r2 slope converged seconds peak_gb cores commit tool python processor note "
    "criterion criterion_error bound noise frequency_slope weights_at_infinity"
).split()


def measured_ends(engine, outer, frequency: dict, ends: list):
    """The package's outer loop ``outer``; at each end it notes the whole criterion V, the bound, the noise, the weights still at
    infinity and the slope of the records' learned log variance over log Var(genotype)."""

    def run(prior, starts, oracle, working_bytes, tolerance, *rest):
        fits = outer(prior, starts, oracle, working_bytes, tolerance, *rest)
        place = fits[0].hyperparameters
        end = {
            "certified": bool(fits[0].certified), "noise": float(np.asarray(oracle.noise)[0]), "bound": float(np.asarray(oracle.elbo)[0]),
            "weights at infinity": [block.name for block, weight in zip(prior.smoothing_blocks, place.log_smoothing) if weight == np.inf],
            "frequency slope": float(np.polyfit(frequency["values"], engine.log_scale(prior, place.coefficients) - prior.log_variance_offset, 1)[0]),
        }
        (point,) = oracle([place])
        if point is not None:
            correction = engine.curvature_correction(prior, place.coefficients, point.cavity, point.posterior, working_bytes, tolerance)
            state = engine._outer_state(prior, place, point, correction, working_bytes, tolerance)
            if state is not None:
                end |= {"V": float(state.value + state.offset), "V error": float(state.error)}
        oracle._solve_starts.close()  # as the package leaves them
        ends.append(end)
        return fits

    return run


def simpler_search(engine, seed: int) -> dict:
    """The outer loop on one flexible density of the standardized effects, with the exact Gram matrix."""
    from benchmarks import shared_people
    from benchmarks.block_fit import BYTES, BlockPoints
    from benchmarks.exact_prior import DRAWS

    with ThreadPoolExecutor(1) as pool:
        problem, _data = shared_people.drawn(*TRAIT, seed, pool)
        points = BlockPoints(problem.prior, problem.grams, problem.scores, problem.noise, "bound", problem.pool, problem.square, problem.degrees, learn_noise=True)
        start = engine.initial_hyperparameters(problem.prior, 0.1 * problem.people / float(np.diag(problem.grams[0]).sum()))
        (end,) = engine.fit_hyperparameters([problem.prior], [start], points, BYTES, 0.5 / DRAWS)
        points([end.hyperparameters])
        r2, slope = problem.accuracy(points.mean)
    if not np.all(np.isposinf(end.hyperparameters.log_smoothing)):
        raise SystemExit(f"seed {seed}: the simpler search ended at a finite weight, and its density has no quadratic form")
    grid = np.asarray(problem.prior.log_variance_grid)
    quadratic = np.polyfit(grid, engine.class_log_density(problem.prior, end.hyperparameters.coefficients)[0], 2)
    return {"r2": r2, "slope": slope, "certified": bool(end.certified), "noise": float(points.noise), "quadratic": quadratic.tolist()}


def start_at(engine, quadratic, data: dict, seen: dict):
    """In place of the first stage's start: the simpler search's density, carried to the package's columns at the records' median scale."""

    def start(prior, _mean_variance=None):
        rows, scales = np.asarray(seen["statistics"].active_rows), np.asarray(seen["statistics"].scales, dtype=float)
        shift = prior.log_variance_offset + 2 * np.log(data["spread"][rows] / scales)
        logs = np.polyval(quadratic, np.asarray(prior.log_variance_grid) + np.median(shift))
        logs -= logs.max()
        coefficients = np.zeros(prior.coefficient_size)
        basis = prior.coefficient_map[: prior.grid_size, : prior.pooled_size]
        coefficients[: prior.pooled_size] = np.linalg.lstsq(basis, logs - logs.mean(), rcond=None)[0]
        return engine.MixtureHyperparameters(coefficients=coefficients, log_smoothing=np.full(len(prior.smoothing_blocks), np.inf))

    return start


def fit(method: str, seed: int, commit: str, out: Path) -> None:
    """One fit in this process, with the package and the benchmark of the working directory."""
    sys.path.insert(0, os.getcwd())
    from sv_pgs import scale_mixture_ep as engine

    engine.tilted_cumulants = getattr(engine, "tilted_cumulants", None)  # ``block_fit`` imports it; these fits never call it
    from benchmarks import shared_people
    from sv_pgs import full_data_fit, stage2_wiring

    if not Path(full_data_fit.__file__).resolve().is_relative_to(Path.cwd().resolve()):
        raise SystemExit(f"the package came from {full_data_fit.__file__}")
    began = time.time()
    if method == "simpler_search":
        row = simpler_search(engine, seed)
    else:
        # A network disk keeps a file that is still mapped: its folder is left to the job's own clean-up.
        tempfile.TemporaryDirectory = functools.partial(tempfile.TemporaryDirectory, ignore_cleanup_errors=True)
        with ThreadPoolExecutor(1) as pool:
            problem, data = shared_people.drawn(*TRAIT, seed, pool)
        shared_people.drawn = lambda *_trait: (problem, data)
        frequency, seen, ends = {}, {}, []
        entry = "fit_empirical_bayes" if hasattr(stage2_wiring, "fit_empirical_bayes") else "fit_full_data"
        terms, production = stage2_wiring.standardized_terms, getattr(stage2_wiring, entry)

        def noted_terms(*arguments):
            offset, frequency["values"] = terms(*arguments)
            return np.zeros_like(offset) if method == "per_genotype" else offset, frequency["values"]

        def noted_fit(**problem_given):
            seen["statistics"] = problem_given["statistics"]
            return production(**problem_given)

        stage2_wiring.standardized_terms = noted_terms
        setattr(stage2_wiring, entry, noted_fit)
        full_data_fit._timed_hyperparameters = measured_ends(engine, full_data_fit._timed_hyperparameters, frequency, ends)
        if method.startswith("better_start"):
            quadratic = json.loads((out / f"simpler_search_s{seed}.json").read_text())["quadratic"]
            full_data_fit.initial_hyperparameters = start_at(engine, quadratic, data, seen)
        r2, slope = shared_people.by_the_package(*TRAIT, seed)["r2_slope"]
        row = {"r2": r2, "slope": slope, "certified": ends[-1]["certified"], "ends": ends}
    row |= {"method": method, "seed": seed, "commit": commit, "seconds": time.time() - began, "python": platform.python_version(), "cores": len(os.sched_getaffinity(0))}
    (out / f"{method}_s{seed}.json").write_text(json.dumps(row, default=float))


def unpacked(commit: str, folder: Path) -> Path:
    """The package at ``commit`` with the benchmark of ``SIMULATION``."""
    subprocess.run(["git", "fetch", "-q", "origin", "tag", SIMULATION], check=True)
    if subprocess.run(["git", "cat-file", "-e", commit], stderr=subprocess.DEVNULL).returncode:
        subprocess.run(["git", "fetch", "-q", "origin", commit], check=True)
    folder.mkdir()
    for source, paths in ((commit, []), (SIMULATION, ["benchmarks"])):
        packed = subprocess.run(["git", "archive", source, *paths], stdout=subprocess.PIPE, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(folder)], input=packed, check=True)
    return folder


def table_row(row: dict, processor: str) -> str:
    end = (row.get("ends") or [{"noise": row.get("noise")}])[-1]
    values = {
        "scenario": "dense_ld_10pct_causal", "heritability": TRAIT[1], "seed": row["seed"], "trained": "all", "people": 3000, "records": 1800, "variants": "all",
        "method": row["method"], "scored": "all", "r2": f"{row['r2']:.6f}", "slope": f"{row['slope']:.4f}", "converged": "yes" if row["certified"] else "no",
        "seconds": f"{row['seconds']:.1f}", "cores": row["cores"], "commit": row["commit"], "tool": "SV-PGS", "python": row["python"], "processor": processor,
        "criterion": end.get("V"), "criterion_error": end.get("V error"), "bound": end.get("bound"), "noise": end.get("noise"),
        "frequency_slope": end.get("frequency slope"), "weights_at_infinity": len(end["weights at infinity"]) if "weights at infinity" in end else None,
    }
    text = {name: f"{value:.6g}" if name in COLUMNS[20:] and isinstance(value, float) else value for name, value in values.items()}
    return "\t".join("" if text.get(name) is None else str(text[name]) for name in COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("comparison", choices=sorted(FITS))
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--at-once", type=int, default=1, help="traits fitted at the same time, each on its share of the cores")
    parser.add_argument("--one", nargs=2, metavar=("METHOD", "COMMIT"), help=argparse.SUPPRESS)
    given = parser.parse_args()
    out = given.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if given.one:
        return fit(given.one[0], given.seeds[0], given.one[1], out)
    cores = sorted(os.sched_getaffinity(0))
    share = len(cores) // given.at_once
    lanes: Queue = Queue()
    for lane in range(given.at_once):
        lanes.put(cores[lane * share : (lane + 1) * share])
    threads = {name: "1" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")} | {"NUMBA_NUM_THREADS": str(share)}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch, ThreadPoolExecutor(given.at_once) as pool:
        trees = {commit: unpacked(commit, Path(scratch) / commit[:8]) for commit in dict.fromkeys(commit for _method, commit in FITS[given.comparison])}

        def trait(seed: int) -> None:
            mine = lanes.get()
            for method, commit in FITS[given.comparison]:
                command = [sys.executable, os.path.abspath(__file__), given.comparison, str(out), "--seeds", str(seed), "--one", method, commit]
                subprocess.run(["taskset", "-c", ",".join(map(str, mine)), *command], cwd=trees[commit], env=os.environ | threads, check=True)
            lanes.put(mine)

        list(pool.map(trait, given.seeds))
    processor = next((line.split(":")[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")), "")
    rows = [json.loads((out / f"{method}_s{seed}.json").read_text()) for seed in given.seeds for method, _commit in FITS[given.comparison]]
    (out / "fits.tsv").write_text("\n".join(["\t".join(COLUMNS), *(table_row(row, processor) for row in rows)]) + "\n")
    print((out / "fits.tsv").read_text())


if __name__ == "__main__":
    main()
