"""Does the search of the learned prior settle, and on something? On ten traits where it didn't, and on fresh ones.

    uv run python -m benchmarks.prior_study.convergence FOLDER
    uv run python -m benchmarks.prior_study.convergence FOLDER --people 10000 --hours 1
    uv run python -m benchmarks.prior_study.convergence FOLDER --arms exact_oracle oracle full full_near_start one_gaussian

**The ten.** Fetches the public files, builds the cohort ``small`` (10,000 records), draws the traits, and fits the ten cases with 5,000
people. Beside them stand, for the same traits, the exact posterior under one Gaussian (``exact_gaussian``) and the variance
where one Gaussian's evidence bound is highest (``highest_bound``, no fit). Writes FOLDER/fits.tsv in the form of
benchmarks/results/convergence/fits.tsv, prints a line per case, and ends with status 1 unless all ten converge and find something.

**Other arms** (``--arms``). Fits these arms of ``arms`` on the nine traits of the ten cases instead: where does a signal get
lost that the exact posterior finds?

**Fresh traits** (``--people``). FRESH in the cohort ``wide``: the same traits at every number of people, none of them looked
at before, with the exact posterior beside each. They say how often a fit converges, finds nothing, or is cut off after
``--hours``. ``--seeds`` splits them over several runs; a run over all of them collects the results that are there.
Results are kept by commit, and only those of an engine without uncommitted changes are used again.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks import summarize
from benchmarks.prior_study import arms
from benchmarks.prior_study import cohort as cohorts
from benchmarks.prior_study.bound import best_bounds

TRAIN = 5_000
CASES = (
    ("full", "infinitesimal", 0.007, 1), ("full", "infinitesimal", 0.007, 2), ("full", "infinitesimal", 0.007, 4), ("full", "sparse", 0.007, 4),
    ("full", "sv_per_base", 0.007, 1), ("full", "annotated", 0.007, 4), ("one_density", "annotated", 0.007, 4), ("full", "structured", 0.007, 0),
    ("full", "wrong", 0.007, 3), ("full", "wrong", 0.05, 1),
)
"""Arm, scenario, heritability and seed. Chosen because they found nothing at an older commit although the exact fit finds a
signal in the same data: they say whether it still happens, not how often."""
FRESH_SEEDS = (5, 6, 7)
FRESH = (*((scenario, heritability) for scenario in ("infinitesimal", "sparse", "annotated", "wrong") for heritability in (0.007, 0.05)), ("null", 0.007))
"""With each of FRESH_SEEDS 24 traits with a signal and 3 without."""
FIELDS = (
    "scenario", "heritability", "seed", "trained", "people", "records", "variants", "method", "scored", "r2", "slope", "converged", "seconds", "peak_gb", "cores",
    "commit", "tool", "python", "processor", "note", "true_variance", "learned_variance", "coverage", "last_stage_certified", "found_nothing", "bound_rise", "bound",
)
"""``learned_variance``: the learned prior's, summed over the records. A tail of the density too thin to matter to the fit can
carry nearly all of it, so it doesn't say what the fit found. ``bound_rise``: of ``highest_bound``, over no effects, in nats.
``bound``: the engine's, on the log evidence, at its last prior."""
COUNTS = ("fits", "converged", "found_nothing", "found_nothing_but_exact_did", "found_nothing_but_last_stage_certified", "cut_off", "without_a_result")
SUMMARY = ("commit", "people", "records", "traits", "method", *COUNTS)
TRAIT = ("scenario", "heritability", "seed")
TOOLS = {"exact_gaussian": "exact_reml.py", "exact_oracle": "gibbs.py"}


def processor_name() -> str:
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:
        return platform.processor() or platform.machine()
    return next((line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")), platform.machine())


def found_nothing(record: dict) -> bool:
    """The prediction is at least ten times too small, or the same for everybody: the true value's slope on it is beyond 10
    either way, or there is none."""
    slope = record.get("slope")
    return slope is None or not abs(slope) <= 10.0


def ending(stages: list[str]) -> str:
    """How each stage of the empirical Bayes ended, in the fit's own words without their details."""
    return "; ".join(re.split(r",| \(| over [0-9]", stage.removeprefix("model 0: "))[0].replace("`", "") for stage in stages)


def number(value: float | None) -> str:
    return "" if value is None or np.isnan(value) else f"{value:.6g}"


def fit_row(record: dict, commit: str, python: str, processor: str) -> dict:
    """A result of ``arms`` as a row of fits.tsv."""
    scenario, heritability, seed = record["scenario"].rsplit("_", 2)
    stages, variance, together = record.get("stages") or [], record.get("variance") or {}, record.get("fitted_together", 1)
    notes = [f"seconds for {together} traits together"] * (together > 1) + [f"sampling error {record.get('sampling_error', 0.0):.2g} of the score's variance"] * ("sampling_error" in record) + ["no result"] * bool(record.get("failed")) + [ending(stages)] * bool(set(stages) - {"certified"})
    return {
        "scenario": scenario, "heritability": heritability.removeprefix("h"), "seed": seed.removeprefix("s"), "trained": record.get("train_group", "all"),
        "people": record["train_count"], "records": record["records"], "variants": "all", "method": record["arm"], "scored": "all",
        "r2": "" if record.get("failed") else number(record["r2"]), "slope": number(record.get("slope")), "converged": "yes" if record["converged"] else "no",
        "seconds": f"{record['fit_seconds']:.0f}", "peak_gb": number(record.get("peak_rss_gb")), "cores": record.get("cores", ""), "commit": commit, "tool": TOOLS.get(record["arm"], "SV-PGS"),
        "python": python, "processor": processor, "note": "; ".join(notes),
        "true_variance": number(variance.get("true")), "learned_variance": number(variance.get("learned")), "coverage": number(record.get("coverage")),
        "last_stage_certified": ("yes" if stages[-1] == "certified" else "no") if stages else "", "found_nothing": "" if not variance else "yes" if found_nothing(record) else "no",
        "bound": f"{record['bounds'][-1]:.4f}" if record.get("bounds") else "",
    }


def tables(folder: Path) -> dict[str, str]:
    """``summary.tsv``: how the fits of each method ended, by commit, number of people and kind of trait. The exact posterior under
    one Gaussian says whether there was something to find. For ``weak_signal`` also ``traits.tsv`` (``by_trait``)."""
    kinds: dict[tuple[str, ...], Counter] = {}
    rows = summarize.read_table(folder / "fits.tsv", FIELDS)
    if not rows:
        return {}
    exact = {tuple(row[name] for name in (*TRAIT, "people", "records")) for row in rows if row["method"] == "exact_gaussian" and row["found_nothing"] == "no"}
    for row in rows:
        if row["method"] == "highest_bound":
            continue
        traits = "yes/no" if row["scenario"].startswith("binary") else "without a signal" if row["scenario"] == "null" else "with a signal"
        nothing = row["found_nothing"] == "yes"
        kinds.setdefault((row["commit"][:8], row["people"], row["records"], traits, row["method"]), Counter()).update({
            "fits": 1, "converged": row["converged"] == "yes", "found_nothing": nothing, "found_nothing_but_exact_did": nothing and tuple(row[name] for name in (*TRAIT, "people", "records")) in exact,
            "found_nothing_but_last_stage_certified": nothing and row["last_stage_certified"] == "yes", "cut_off": "cut off" in row["note"], "without_a_result": not row["learned_variance"],
        })
    found = {"summary.tsv": summarize.table_text(SUMMARY, [dict(zip(SUMMARY, kind)) | {name: int(count[name]) for name in COUNTS} for kind, count in kinds.items()])}
    return found | ({"traits.tsv": by_trait(rows)} if folder.name == "weak_signal" else {})


def by_trait(rows: list[summarize.Row]) -> str:
    """Every method's r2, a row for each trait. Then the means, and each method's lead over ``full`` with its standard error."""
    methods, traits = tuple(dict.fromkeys(row["method"] for row in rows)), {}
    for row in rows:
        traits.setdefault(tuple(row[name] for name in TRAIT), {}).update({row["method"]: float(row["r2"])} if row["r2"] else {})
    leads = {method: summarize.mean_error([found[method] - found["full"] for found in traits.values() if method in found and "full" in found]) for method in methods}
    lines = [dict(zip(TRAIT, trait)) | found for trait, found in traits.items()]
    lines.append({"scenario": "mean"} | {method: summarize.mean_error([found[method] for found in traits.values() if method in found])[0] for method in methods})
    lines += [{"scenario": name} | {method: lead[place] for method, lead in leads.items() if method != "full"} for place, name in enumerate(("lead over full", "standard error of the lead"))]
    return summarize.table_text((*TRAIT, *methods), lines)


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


def fit(cohort: Path, out: Path, case: tuple[str, str, float, int], people: int, again: bool, args: argparse.Namespace) -> dict:
    """One fit in a process of its own. A fit that is cut off or ends with an error is a result too."""
    arm, scenario, heritability, seed = case
    name, started = f"{scenario}_h{heritability}_s{seed}", time.time()
    path = out / f"{arm}_truth_all_n{people}" / name / "result.json"
    if path.exists() and not again:
        return json.loads(path.read_text()) | {"cores": args.threads}
    environment = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMBA_NUM_THREADS": str(args.threads), "RUNQ_MEM_BYTES": str(round(args.memory * 1e9))}
    options = ["--train", str(people), "--scenarios", scenario, "--heritabilities", str(heritability), "--seeds", str(seed), "--out", str(out)]
    failed = {"arm": arm, "scenario": name, "train_count": people, "records": int(np.load(cohort / "variants.npz")["pos"].size), "r2": 0.0, "failed": True, "converged": False, "cores": args.threads}
    with open(out / f"{arm}-{name}-n{people}.log", "w") as log:
        try:
            subprocess.run([sys.executable, "-m", "benchmarks.prior_study.arms", "fit", "--cohort", str(cohort), "--arm", arm, *options], env=environment, stdout=log, stderr=log, timeout=args.hours * 3600.0, check=True)
        except subprocess.TimeoutExpired:
            record = failed | {"fit_seconds": args.hours * 3600.0, "stages": [f"cut off after {args.hours:g} h"]}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record))
        except subprocess.CalledProcessError:
            return failed | {"fit_seconds": time.time() - started, "stages": [f"error: see {log.name}"]}
    return json.loads(path.read_text()) | {"cores": args.threads}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", type=Path)
    instead = parser.add_mutually_exclusive_group()
    instead.add_argument("--people", type=int, help="fit the fresh traits with this many people instead of the ten cases")
    instead.add_argument("--arms", nargs="+", choices=arms.ARMS, help="fit these arms on the nine traits of the ten cases instead")
    parser.add_argument("--seeds", type=int, nargs="+", choices=FRESH_SEEDS, default=FRESH_SEEDS, help="of the fresh traits")
    parser.add_argument("--hours", type=float, default=1.0, help="a fit is cut off after this")
    parser.add_argument("--threads", type=int, default=4, help="of a fit")
    parser.add_argument("--memory", type=float, default=8.0, help="a fit's budget in GB")
    parser.add_argument("--jobs", type=int, help="fits at a time; as many as the processors allow without it")
    args = parser.parse_args()
    commit, changed = engine_commit()
    if args.people is None:
        cases, name, people, draw = list(CASES), "small", TRAIN, []
        if args.arms:
            cases = [(arm, *trait) for arm in args.arms for trait in sorted({case[1:] for case in CASES}) if arm != "exact_gaussian"]
    else:
        cases, name, people = [("full", *trait, seed) for seed in args.seeds for trait in FRESH], "wide", args.people
        draw = ["--first", str(min(FRESH_SEEDS)), "--seeds", str(len(FRESH_SEEDS))]
    cases += [("exact_gaussian", *trait) for trait in sorted({case[1:] for case in cases})]
    cohort, out = cohorts.build(name, args.folder), args.folder / "results" / (commit[:8] + "-changed" * changed)
    out.mkdir(parents=True, exist_ok=True)
    if not all((cohort / "study" / f"{scenario}_h{heritability}_s{seed}" / "truth.npz").exists() for _arm, scenario, heritability, seed in cases):
        subprocess.run([sys.executable, "-m", "benchmarks.prior_study.traits", "--cohort", str(cohort), *draw, "--scenarios", *sorted({case[1] for case in cases})], check=True)
    with ThreadPoolExecutor(args.jobs or max(len(os.sched_getaffinity(0)) // args.threads, 1)) as pool:
        records = list(pool.map(lambda case: fit(cohort, out, case, people, changed, args), cases))
    ran = {"commit": commit + "-changed" * changed, "python": platform.python_version(), "processor": processor_name()}
    rows, learned = [fit_row(record, **ran) for record in records], [record for record in records if record["arm"] != "exact_gaussian"]
    exact = {record["scenario"]: record for record in records if record["arm"] == "exact_gaussian"}
    if args.people is None and not args.arms:
        rows += [row | ran | {"true_variance": number(exact[trait]["variance"]["true"])} for trait, row in zip(exact, bound_rows(cohort, list(exact)))]
    write_rows(args.folder / ("fits.tsv" if args.people is None else f"fits-{people}-{'-'.join(map(str, args.seeds))}.tsv"), rows)
    for record in learned:
        beside = exact[record["scenario"]]
        print(
            f"{record['arm']:12} {record['scenario']:24} {'found nothing' if found_nothing(record) else 'found something'}, {'converged' if record['converged'] else 'did not converge'}: "
            f"r2 {record['r2']:.4f}; exact fit: r2 {beside['r2']:.4f}, {'nothing' if found_nothing(beside) else 'something'}"
        )
    lost, unfinished = sum(found_nothing(record) and not found_nothing(exact[record["scenario"]]) for record in learned), sum(not record["converged"] for record in learned)
    print(f"{people} people, {len(learned)} fits: {lost} found nothing where the exact fit did, {unfinished} did not converge")
    sys.exit(int(lost + unfinished > 0))


if __name__ == "__main__":
    main()
