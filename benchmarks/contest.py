"""The contest: SV-PGS and other methods on the people and traits of ``benchmarks/prior_study``, over seeds.

    python -m benchmarks.contest prepare --source <prior_study cohort/chr22> --training 10000 --out COHORT
    python -m benchmarks.contest fit --cohort COHORT --out RESULTS --methods gmrm megaprs --traits 'sparse_h0.05_s*' --workers 8
    python -m benchmarks.contest table --cohort COHORT --out RESULTS

``prepare`` gives the simulated people, records and traits the form every method of ``benchmarks/methods.py`` reads, and
``COHORT.small`` the same without structural variants and repeats. ``benchmarks/expression.py`` does this with measured
gene expression. ``fit`` keeps each method's scores, seconds and memory, and skips what it finds in RESULTS; a method
that fails is recorded as such. ``table`` gives each method's paired difference from the first over all scenarios with
its 95% interval, and then every scenario.

The main measure, fixed before any comparison, is ``genetic_r2``: the squared correlation of the score with the true
genetic value in people no method saw, both beyond the covariates. It is the share a method reaches of what the true
effects would explain. ``CONTEST.md`` holds the rest of the plan.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatch
from itertools import product
from pathlib import Path
from queue import SimpleQueue

import numpy as np
from scipy.stats import t as student

from benchmarks import compare_commits, methods
from benchmarks.simulate import SIZES, simulate

SV_NAMES = {"deletion": "sv_deletion", "duplication": "sv_duplication", "inversion": "sv_inversion", "insertion_mei": "sv_insertion", "insertion": "sv_other_insertion"}
ANNOTATIONS = ("in_exon", "in_gene", "log_tss_distance", "noise_smooth", "noise_normal", "noise_common", "noise_rare")
STRUCTURAL = 2  # the study's classes from here on are repeats and structural variants
NOTHING_TO_FIND = "null_"  # the study's traits without a genetic value, on which accuracy has no meaning
MEASURES = ("genetic_r2", "r2", "auc", "calibration_slope", "seconds", "peak_gb")


def records_of(variants: Mapping[str, np.ndarray], table: Mapping[str, np.ndarray], chromosome: int, quality: np.ndarray) -> dict[str, np.ndarray]:
    """The study's fields of the records, by the names the methods read. A structural variant's class says that it is one."""
    names = np.where(variants["cls"] == 3, [SV_NAMES.get(name, "sv_complex") for name in table["class_names"]], table["class_names"])
    class_names, kind = np.unique(names, return_inverse=True)
    return {
        "chromosome": np.full(kind.size, chromosome), "position": variants["pos"], "centimorgans": variants["cm"], "kind": kind, "ref_length": variants["ref_len"], "alt_length": variants["alt_len"],
        "sv_length": table["sv_length"], "quality": quality, **{name: table[name] for name in ANNOTATIONS}, "class_names": class_names, "annotation_names": np.array(ANNOTATIONS),
    }


def write_cohort(folder: Path, codes_of: Callable[[np.ndarray], np.ndarray], rows: np.ndarray, records: dict[str, np.ndarray], classes: np.ndarray,
                 covariates: np.ndarray, covariate_names: list[str], training: int, traits: dict[str, np.ndarray]) -> None:
    """The records ``rows`` as ``folder``, and those that are no repeat or structural variant as ``folder``.small. The training people come first."""
    people = covariates.shape[0]
    for target, chosen in ((folder, rows), (folder.with_name(f"{folder.name}.small"), rows[classes[rows] < STRUCTURAL])):
        target.mkdir(parents=True)
        codes = np.lib.format.open_memmap(target / "codes.npy", mode="w+", dtype=np.uint8, shape=(chosen.size, people))
        for start in range(0, chosen.size, methods.CHUNK):
            codes[start : start + methods.CHUNK] = codes_of(chosen[start : start + methods.CHUNK])
        codes.flush()
        np.savez(target / "records.npz", **{name: values if name in ("class_names", "annotation_names") else values[chosen] for name, values in records.items()})
        np.savez(target / "people.npz", covariates=covariates, covariate_names=np.array(covariate_names), training=np.arange(people) < training)
        np.savez(target / "traits.npz", **traits)
        print(f"{target}: {chosen.size} records, {training} training and {people - training} test people", flush=True)


def prepare(source: Path, measurement: str, training: int, seed: int, out: Path) -> None:
    """The people are those the study trains on for the same number and seed, in an order that carries no ancestry."""
    samples, variants, table = np.load(source / "samples.npz"), np.load(source / "variants.npz"), np.load(source / "study_table.npz")
    people = np.concatenate([np.random.default_rng(seed).choice(np.flatnonzero(~samples["is_test"]), size=training, replace=False), np.flatnonzero(samples["is_test"])])
    observed = np.load(source / f"observed_{measurement}.npy", mmap_mode="r")
    quality = np.ones(observed.shape[0]) if measurement == "truth" else np.load(source / f"imputation_{measurement}.npz")["info"]
    age, components = samples["age"], np.load(source / "pcs_truth.npz")["pcs"]
    covariates = np.column_stack([samples["sex"], (age - age.mean()) / age.std(), samples["batch"], components])
    traits = {}
    for folder in sorted(folder for folder in (source / "study").iterdir() if not folder.name.startswith(NOTHING_TO_FIND)):
        with np.load(folder / "truth.npz") as truth:
            traits |= {folder.name: truth["phenotype"][people], f"genetic_{folder.name}": truth["genetic_value"][people]}
    write_cohort(out, lambda rows: np.asarray(observed[rows])[:, people], np.arange(observed.shape[0]), records_of(variants, table, 22, quality), variants["cls"],
                 covariates[people], ["sex", "age", "batch", *[f"pc{k + 1}" for k in range(components.shape[1])]], training, traits)


def fit_one(cohort: Path, name: str, trait: str, limit: float | None, commit: compare_commits.Commit | None, out: Path) -> None:
    target, cores = out / cohort.name / trait / f"{name}.json", len(os.sched_getaffinity(0))
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    result = {"commit": commit.sha if commit else compare_commits.git("rev-parse", "HEAD"), "cores": cores}
    with tempfile.TemporaryDirectory(prefix="contest.", ignore_cleanup_errors=True) as scratch:
        try:
            measured, scores = methods.svpgs(commit, trait, cohort, Path(scratch), limit) if commit else methods.run_method(name, trait, cohort, Path(scratch), cores, limit)
        except RuntimeError as error:
            result["failed"] = str(error)
        else:
            np.savez(target.with_suffix(".npz"), **scores)
            result |= {**measured, **compare_commits.evaluate(cohort, trait, scores)}
    target.write_text(json.dumps(result, indent=1))
    print(f"{cohort.name} {trait} {name}: " + (result["failed"][-600:] if "failed" in result else ", ".join(f"{key} {result[key]:.4f}" for key in MEASURES if key in result)), flush=True)


def fit(cohorts: list[Path], names: list[str], patterns: list[str], workers: int, limit: float | None, commit: str, out: Path) -> None:
    """Every method on every trait that matches a pattern, ``workers`` fits at a time, each on its own cores."""
    chosen = []
    for cohort in cohorts:
        with np.load(cohort / "traits.npz") as traits:
            chosen += [(cohort, name) for name in traits.files if not name.startswith("genetic") and any(fnmatch(name, pattern) for pattern in patterns)]
    if not chosen:
        raise SystemExit(f"no trait matches {' '.join(patterns)}")
    places: SimpleQueue[set[int]] = SimpleQueue()
    for part in np.array_split(sorted(os.sched_getaffinity(0)), workers):
        places.put(set(part.tolist()))
    with tempfile.TemporaryDirectory(prefix="svpgs.", ignore_cleanup_errors=True) as scratch:
        ours = None
        if "svpgs" in names:  # its first fits compile the kernels; their time is printed and not counted
            ours = compare_commits.Commit(commit, Path(scratch))
            simulate(SIZES["tiny"], 0, Path(scratch) / "tiny")
            for trait in ("quantitative", "binary"):
                seconds = methods.svpgs(ours, trait, Path(scratch) / "tiny", Path(scratch), limit)[0]["seconds"]
                print(f"svpgs {ours.sha}: a first fit of a tiny {trait} trait, kernels compiled, took {seconds:.0f} s", flush=True)
        with ThreadPoolExecutor(workers, initializer=lambda: os.sched_setaffinity(0, places.get())) as pool:  # Linux sets it for the thread and what it starts
            list(pool.map(lambda task: fit_one(task[0][0], task[1], task[0][1], limit, ours if task[1] == "svpgs" else None, out), product(chosen, names)))


def interval(differences: list[np.ndarray]) -> str:
    """The mean over scenarios of the mean over seeds, with its 95% interval (Welch and Satterthwaite's degrees of freedom)."""
    if not differences:
        return "-"
    means, sizes = np.array([values.mean() for values in differences]), np.array([values.size for values in differences])
    if sizes.min() < 2:
        return f"{means.mean():+.4f} (too few seeds)"
    errors = np.array([values.var(ddof=1) for values in differences]) / sizes
    half = student.ppf(0.975, errors.sum() ** 2 / np.sum(errors**2 / (sizes - 1))) * np.sqrt(errors.sum()) / means.size if errors.any() else 0.0
    return f"{means.mean():+.4f} ({means.mean() - half:+.4f} to {means.mean() + half:+.4f})"


def table(cohorts: list[Path], out: Path, names: list[str], patterns: list[str], main_measure: str) -> str:
    """First each method's difference from the first over all scenarios, then every scenario. A difference uses the seeds
    both methods have, and a mean the seeds that have the measure."""
    runs: dict[tuple[str, str, str], dict[str, dict]] = {}
    records = {"": "all", ".small": "without SVs and repeats"}
    for cohort, (ending, kind) in product(sorted({cohort.name.removesuffix(".small") for cohort in cohorts}), records.items()):
        for path in sorted(path for path in (out / f"{cohort}{ending}").glob("*/*.json") if any(fnmatch(path.parent.name, pattern) for pattern in patterns)):
            scenario, seed = path.parent.name.rsplit("_s", 1)
            runs.setdefault((kind, scenario, path.stem), {})[seed] = json.loads(path.read_text())
    scenarios, first = sorted({scenario for _, scenario, _ in runs}), names[0]

    def difference(kind: str, scenario: str, name: str) -> np.ndarray:
        own, reference = runs.get((kind, scenario, name), {}), runs.get((kind, scenario, first), {})
        return np.array([own[seed][main_measure] - reference[seed][main_measure] for seed in own if main_measure in own[seed] and main_measure in reference.get(seed, {})])

    lines = [f"| Records | Method | Scenarios | {main_measure} less {first}'s, over all scenarios |", "|---|---|---|---|"]
    for kind, name in product(records.values(), names[1:]):
        differences = [values for scenario in scenarios if (values := difference(kind, scenario, name)).size]
        lines.append(f"| {kind} | {name} | {len(differences)} of {len(scenarios)} | {interval(differences)} |")
    lines += ["", "| Scenario | Records | Method | Seeds | " + " | ".join(MEASURES) + f" | {main_measure} less {first}'s |", "|" + "---|" * (len(MEASURES) + 5)]
    for scenario, kind, name in product(scenarios, records.values(), names):
        found = runs.get((kind, scenario, name), {})
        good = [run for run in found.values() if "failed" not in run]
        cells = []
        for measure in MEASURES:
            values = [run[measure] for run in good if measure in run]
            cells.append("-" if not values else f"{np.mean(values):.4f}" + (f" ({len(values)} seeds)" if len(values) < len(good) else ""))
        failed = f" ({len(found) - len(good)} failed)" if len(good) < len(found) else ""
        values = difference(kind, scenario, name)
        lines.append(f"| {scenario} | {kind} | {name} | {len(good)}{failed} | " + " | ".join(cells if good else ["not run" if not found else "failed"] * len(MEASURES)) + f" | {interval([values]) if values.size and name != first else '-'} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    step = steps.add_parser("prepare")
    step.add_argument("--source", type=Path, required=True)
    step.add_argument("--measurement", choices=("truth", "measured"), default="truth", help="true genotypes, or repeats and structural variants measured with error")
    step.add_argument("--training", type=int, required=True)
    step.add_argument("--seed", type=int, default=0)
    step.add_argument("--out", type=Path, required=True)
    for name in ("fit", "table"):
        step = steps.add_parser(name)
        step.add_argument("--cohort", type=Path, nargs="+", required=True)
        step.add_argument("--out", type=Path, required=True)
        step.add_argument("--methods", nargs="+", default=[*methods.METHODS, *methods.rivals()])
        step.add_argument("--traits", nargs="+", default=["*"], help="names or patterns, such as '*_h0.05_s*'")
        if name == "fit":
            step.add_argument("--commit", default="HEAD", help="the commit of SV-PGS to fit with")
            step.add_argument("--limit", type=float, help="seconds after which a fit is stopped and recorded as failed")
            step.add_argument("--workers", type=int, default=1, help="fits at a time; they share the cores out evenly")
        else:
            step.add_argument("--measure", choices=MEASURES[:3], default=MEASURES[0], help="what the methods' differences are in")
    arguments = parser.parse_args()
    if arguments.step == "prepare":
        prepare(arguments.source, arguments.measurement, arguments.training, arguments.seed, arguments.out)
    elif arguments.step == "fit":
        fit(arguments.cohort, arguments.methods, arguments.traits, arguments.workers, arguments.limit, arguments.commit, arguments.out)
    else:
        print(table(arguments.cohort, arguments.out, arguments.methods, arguments.traits, arguments.measure))


if __name__ == "__main__":
    main()
