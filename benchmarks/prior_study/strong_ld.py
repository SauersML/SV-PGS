"""Why does the learned prior predict worse than the best one in strong LD? Comparisons on the same traits.

3,000 people, 1,800 records in strong LD, 10% of them causal with one effect variance per standardized genotype, heritability
0.2 (``shared_people`` of the tag below, design "dense").

``starts``     The package's fit from its own start, and with its first stage begun at the density where a simpler search ended:
               the same outer loop with one flexible density alone, on an exact Gram matrix, the noise learned with it.
``frequency``  The default prior before and after "every weight is tried", and before it with one prior variance per standardized
               genotype in place of one per allele. Beside them ridge, and the exact posterior mean under the prior that drew the
               effects, which no method can be expected to beat.

``search_end`` Every weight tried and a lattice for each model, before and after a fit keeps the state its search ended at wherever V has a
               value there, in place of an earlier state with a higher bound.
``slope``      The start at one variance per allele, and with the slope of the variance over allele frequency learned first. ``--slope`` sets the
               true one, for this comparison alone; each true slope needs an ``OUT`` of its own.

    uv run --with msprime python benchmarks/prior_study/strong_ld.py starts OUT --seeds 9 10 13 15
    uv run --with msprime python benchmarks/prior_study/strong_ld.py frequency OUT --seeds 8 9 10 11 13 14 15 32 33
    uv run --with msprime python benchmarks/prior_study/strong_ld.py search_end OUT --seeds 32 33 34 35
    uv run --with msprime python benchmarks/prior_study/strong_ld.py slope OUT --slope=-0.38 --seeds 32 33 34 35

Each version of the package is unpacked into a folder of its own and each fit is a process of its own; the fits of a trait follow
each other on the same cores. ``OUT`` receives one JSON file per fit and ``fits.tsv``, whose ``earlier_state`` says yes where the
package returned not the state its search ended at but an earlier one with a higher bound; the search's V, bound and noise are
left out there."""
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
HIGHEST_BOUND = "4333d6f798e87cbb7de47832bdafea95fa8cdba4"
SEARCH_END = "02bc3f1eed605709a8db171616c2687a593068d2"
SLOPE_AT_0 = "6f76cffb432d1f7d764427530040c5d53b453c5b"
SLOPE_LEARNED = "67fa5611e8f18e00e4b3d338cee479094490176a"
# Each fit's method and version, in order: the simpler search runs with the first version and leaves its density for the restarts.
FITS = {
    "starts": [("package_first", FIRST_MEASURED), ("simpler_search", FIRST_MEASURED), ("better_start_first", FIRST_MEASURED), ("package", RECENT), ("better_start", RECENT)],
    "frequency": [("full", BEFORE), ("full_all_tried", AFTER), ("per_genotype", BEFORE), ("ridge", BEFORE), ("true_prior", BEFORE)],
    "search_end": [("highest_bound", HIGHEST_BOUND), ("search_end", SEARCH_END)],
    "slope": [("base", SLOPE_AT_0), ("learned", SLOPE_LEARNED)],
}
TRAIT = ("dense", 0.2, 0.1)
COLUMNS = (
    "scenario heritability seed trained people records variants method scored r2 slope converged seconds peak_gb cores commit tool python processor note "
    "criterion criterion_error bound noise frequency_slope weights_at_infinity earlier_state"
).split()


def own(prior):
    """The one model's prior: later versions hand over one for each model."""
    return prior[0] if isinstance(prior, (list, tuple)) else prior


def measured_ends(engine, outer, frequency: dict, ends: list):
    """The package's outer loop ``outer``; at each end it notes the whole criterion V, the bound, the noise, the weights still at
    infinity and the slope of the records' learned log variance over log Var(genotype)."""

    def run(prior, starts, oracle, working_bytes, tolerance, *rest):
        began = time.time()
        fits, prior = outer(prior, starts, oracle, working_bytes, tolerance, *rest), own(prior)
        place = fits[0].hyperparameters
        end = {
            "seconds": time.time() - began, "certified": bool(fits[0].certified), "noise": float(np.asarray(oracle.noise)[0]), "bound": float(np.asarray(oracle.elbo)[0]),
            "weights at infinity": [block.name for block, weight in zip(prior.smoothing_blocks, place.log_smoothing) if weight == np.inf],
            "frequency slope": float(np.polyfit(frequency["values"], engine.log_scale(prior, place.coefficients) - frequency["offset"], 1)[0]),
        }
        if np.isfinite(getattr(fits[0], "evidence", np.nan)):
            end |= {"V": float(fits[0].evidence), "V error": float(fits[0].evidence_error)}
        elif (point := oracle([place])[0]) is not None:
            correction = engine.curvature_correction(prior, place.coefficients, point.cavity, getattr(point, "curvature", None) or point.posterior, working_bytes, tolerance)
            state = engine._outer_state(prior, place, point, correction, working_bytes, tolerance)
            if state is not None:
                end |= {"V": float(state.value + state.offset), "V error": float(state.error)}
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
        (end,) = engine.fit_hyperparameters(problem.prior, [start], points, BYTES, 0.5 / DRAWS)
        points([end.hyperparameters])
        r2, slope = problem.accuracy(points.mean)
    if not np.all(np.isposinf(end.hyperparameters.log_smoothing)):
        raise SystemExit(f"seed {seed}: the simpler search ended at a finite weight, and its density has no quadratic form")
    grid = np.asarray(problem.prior.log_variance_grid)
    quadratic = np.polyfit(grid, engine.class_log_density(problem.prior, end.hyperparameters.coefficients)[0], 2)
    return {"r2": r2, "slope": slope, "certified": bool(end.certified), "noise": float(points.noise), "quadratic": quadratic.tolist()}


def ridge(problem) -> dict:
    """One Gaussian for every standardized effect, its variance and the noise at the maximum of the exact likelihood."""
    from scipy.optimize import minimize

    values, vectors = np.linalg.eigh(problem.grams[0])
    values, rotated = np.maximum(values, 0.0), vectors.T @ problem.scores[0]

    def deviance(logs):
        variance, noise = np.exp(logs)
        return (
            problem.degrees * np.log(noise) + np.sum(np.log1p(variance * values / noise))
            + (problem.square - np.sum(variance * rotated**2 / (noise + variance * values))) / noise
        )

    found = minimize(deviance, np.log([0.2 / values.size, 0.8]), method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-7, "maxiter": 5000})
    variance, noise = np.exp(found.x)
    r2, slope = problem.accuracy(vectors @ (variance * rotated / (noise + variance * values)))
    return {"r2": r2, "slope": slope, "certified": bool(found.success), "noise": float(noise)}


def true_prior(problem, seed: int) -> dict:
    """The posterior mean under the prior that drew the effects, by Gibbs sampling: a tenth of them N(0, v), v the mean square of those
    that are not zero, the noise known. Four chains, two from zero and two from ridge's side of the posterior (all records in)."""
    import numba

    @numba.njit
    def chain(gram, score, noise, share, variance, sweeps, burn, start, seed):
        np.random.seed(seed)
        effects, left, total = start.copy(), score - gram @ start, np.zeros(score.shape[0])
        for sweep in range(sweeps):
            for j in range(score.shape[0]):
                precision = gram[j, j] / noise + 1.0 / variance
                mean = (left[j] + gram[j, j] * effects[j]) / noise / precision
                odds = np.log(share / (1.0 - share)) - 0.5 * np.log(variance * precision) + 0.5 * mean * mean * precision
                chance = 1.0 / (1.0 + np.exp(-odds))
                drawn = mean + np.random.normal() / np.sqrt(precision) if np.random.random() < chance else 0.0
                if drawn != effects[j]:
                    left -= gram[j] * (drawn - effects[j])
                    effects[j] = drawn
                if sweep >= burn:
                    total[j] += chance * mean
        return total / (sweeps - burn)

    gram, score, effects = problem.grams[0], problem.scores[0], problem.effects
    dense = np.linalg.solve(gram + problem.noise / (0.2 / score.size) * np.eye(score.size), score)
    variance = float(np.mean(effects[effects != 0.0] ** 2))
    means = [chain(gram, score, problem.noise, TRAIT[2], variance, 24_000, 4_000, start, seed * 10 + place) for place, start in enumerate((0.0 * dense, 0.0 * dense, dense, dense))]
    r2, slope = problem.accuracy(np.mean(means, axis=0))
    return {"r2": r2, "slope": slope, "certified": True, "noise": problem.noise, "chains": [problem.accuracy(mean)[0] for mean in means]}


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


def with_slope(problem, data: dict, slope: float) -> None:
    """The same causal records, normal draws, noise and heritability, with a variance per allele proportional to [2p(1 - p)]^``slope``;
    at -1, one variance per standardized genotype, nothing changes."""
    from benchmarks.exact_blocks import standardized
    from sv_pgs.dosage_store import CODES_PER_DOSAGE

    share = data["codes"].mean(axis=1) / (2.0 * CODES_PER_DOSAGE)
    effects = problem.effects * (2.0 * share * (1.0 - share)) ** (0.5 * (1.0 + slope))
    effects *= np.sqrt(TRAIT[1] / float(effects @ (problem.tests[0] @ effects)))
    train, _spread = standardized(data["codes"], data["ancestry"])
    data["trait"] = data["trait"] + (effects - problem.effects) @ train
    problem.effects, problem.scores = effects, [train @ data["trait"]]


def fit(method: str, seed: int, commit: str, out: Path, true_slope: float) -> None:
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
    elif method in ("ridge", "true_prior"):
        with ThreadPoolExecutor(1) as pool:
            problem, _data = shared_people.drawn(*TRAIT, seed, pool)
        row = ridge(problem) if method == "ridge" else true_prior(problem, seed)
        print(f"seed {seed}: {method} r2 {row['r2']:.4f}", [f"{value:.4f}" for value in row.get("chains", [])])
    else:
        # A network disk keeps a file that is still mapped: its folder is left to the job's own clean-up.
        tempfile.TemporaryDirectory = functools.partial(tempfile.TemporaryDirectory, ignore_cleanup_errors=True)
        with ThreadPoolExecutor(1) as pool:
            problem, data = shared_people.drawn(*TRAIT, seed, pool)
        with_slope(problem, data, true_slope)
        shared_people.drawn = lambda *_trait: (problem, data)
        frequency, seen, ends, returned = {}, {}, [], {}
        entry = "fit_empirical_bayes" if hasattr(stage2_wiring, "fit_empirical_bayes") else "fit_full_data"
        terms, production, scoring = stage2_wiring.standardized_terms, getattr(stage2_wiring, entry), stage2_wiring.scoring_models

        def noted_terms(*arguments):
            offset, frequency["values"] = terms(*arguments)
            frequency["offset"] = np.zeros_like(offset) if method == "per_genotype" else offset
            return frequency["offset"], frequency["values"]

        def noted_fit(**problem_given):
            seen["statistics"] = problem_given["statistics"]
            found = production(**problem_given)
            returned["bounds"] = [*returned.get("bounds", []), float(np.asarray(getattr(found, "bound", [np.nan]))[0])]
            return found

        def noted_scoring(fit, prior, *rest, **named):
            """The fit that is scored: a search that ends uncertified can return an earlier state, one with a higher bound."""
            place, prior_given, prior = fit.hyperparameters[0], prior, own(prior)
            returned.update({
                "certified": bool(fit.certificate.outer_criterion_met[0]), "restored": bool(fit.certificate.restored_best[0]), "remaining gain": float(fit.certificate.remaining_gain[0]),
                "weights at infinity": [block.name for block, weight in zip(prior.smoothing_blocks, place.log_smoothing) if np.isposinf(weight)],
                "frequency slope": float(np.polyfit(frequency["values"], engine.log_scale(prior, place.coefficients) - frequency["offset"], 1)[0]),
            })
            return scoring(fit, prior_given, *rest, **named)

        stage2_wiring.scoring_models = noted_scoring
        stage2_wiring.standardized_terms = noted_terms
        setattr(stage2_wiring, entry, noted_fit)
        full_data_fit._timed_hyperparameters = measured_ends(engine, full_data_fit._timed_hyperparameters, frequency, ends)
        if method.startswith("better_start"):
            quadratic = json.loads((out / f"simpler_search_s{seed}.json").read_text())["quadratic"]
            start = start_at(engine, quadratic, data, seen)
            full_data_fit.fit_place = lambda prior, mean_variances, *_engine: [start(prior) for _mean_variance in mean_variances]
        r2, slope = shared_people.by_the_package(*TRAIT, seed)["r2_slope"]
        row = {"r2": r2, "slope": slope, "certified": returned["certified"], "returned": returned, "ends": ends}
        last = ends[-1]
        print(f"seed {seed}: {method} r2 {r2:.4f}, certified {returned['certified']}, earlier state {returned['restored']}; at the search's end V {last.get('V', np.nan):.4f} "
              f"bound {last['bound']:.4f}, bounds returned", " ".join(f"{value:.4f}" for value in returned["bounds"]))
    row |= {"method": method, "seed": seed, "commit": commit, "true_slope": true_slope, "seconds": time.time() - began, "python": platform.python_version(), "cores": len(os.sched_getaffinity(0))}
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
    returned = row.get("returned", {})
    # V and the bound were read where the search ended: not those of a fit that returned another state.
    end = {} if returned.get("restored") else (row.get("ends") or [{"noise": row.get("noise")}])[-1]
    values = {
        "scenario": "dense_ld_10pct_causal" + ("" if row["true_slope"] == -1.0 else f"_slope_{row['true_slope']:g}"), "heritability": TRAIT[1], "seed": row["seed"], "trained": "all", "people": 3000, "records": 1800, "variants": "all",
        "method": row["method"], "scored": "all", "r2": f"{row['r2']:.6f}", "slope": f"{row['slope']:.4f}", "converged": "yes" if row["certified"] else "no",
        "seconds": f"{row['seconds']:.1f}", "cores": row["cores"], "commit": row["commit"], "tool": {"ridge": "exact ridge", "true_prior": "Gibbs sampler"}.get(row["method"], "SV-PGS"), "python": row["python"], "processor": processor,
        "criterion": end.get("V"), "criterion_error": end.get("V error"), "bound": end.get("bound"), "noise": end.get("noise"),
        "frequency_slope": returned.get("frequency slope"), "weights_at_infinity": len(returned["weights at infinity"]) if returned else None,
        "earlier_state": None if not returned else "yes" if returned["restored"] else "no",
    }
    text = {name: f"{value:.6g}" if name in COLUMNS[20:] and isinstance(value, float) else value for name, value in values.items()}
    return "\t".join("" if text.get(name) is None else str(text[name]) for name in COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("comparison", choices=sorted(FITS))
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--at-once", type=int, default=1, help="traits fitted at the same time, each on its share of the cores")
    parser.add_argument("--slope", type=float, default=-1.0, help="the true slope of the log variance per allele over log 2p(1 - p), for the comparison slope")
    parser.add_argument("--one", nargs=2, metavar=("METHOD", "COMMIT"), help=argparse.SUPPRESS)
    given = parser.parse_args()
    if given.slope != -1.0 and given.comparison != "slope":
        parser.error("only the comparison slope sets the true slope")
    out = given.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if given.one:
        return fit(given.one[0], given.seeds[0], given.one[1], out, given.slope)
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
                command = [sys.executable, os.path.abspath(__file__), given.comparison, str(out), "--seeds", str(seed), f"--slope={given.slope}", "--one", method, commit]
                subprocess.run(["taskset", "-c", ",".join(map(str, mine)), *command], cwd=trees[commit], env=os.environ | threads, check=True)
            lanes.put(mine)

        list(pool.map(trait, given.seeds))
    processor = next((line.split(":")[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")), "")
    rows = [json.loads((out / f"{method}_s{seed}.json").read_text()) for seed in given.seeds for method, _commit in FITS[given.comparison]]
    (out / "fits.tsv").write_text("\n".join(["\t".join(COLUMNS), *(table_row(row, processor) for row in rows)]) + "\n")
    print((out / "fits.tsv").read_text())


if __name__ == "__main__":
    main()
