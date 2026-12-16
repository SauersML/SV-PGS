"""The contest: SV-PGS and other methods on the people and traits of ``benchmarks/prior_study``, over seeds.

    python -m benchmarks.contest prepare --source <prior_study cohort/chr22> --training 10000 --out COHORT
    python -m benchmarks.contest fit --cohort COHORT --out RESULTS --methods gmrm megaprs --traits 'sparse_h0.05_s*' --workers 8
    python -m benchmarks.contest table --cohort COHORT --out RESULTS

``prepare`` gives the simulated people, records and traits the form every method of ``benchmarks/methods.py`` reads, and
``COHORT.small`` the same without structural variants and repeats. ``fit`` keeps each method's scores, seconds and
memory, and skips what it finds in RESULTS; a method that fails is recorded as such. ``table`` gives
each scenario's mean over seeds, and each method's paired difference from the first with its 95% interval.

The main measure, fixed before any comparison, is ``genetic_r2``: the squared correlation of the score with the true
genetic value in people no method saw, both beyond the covariates. It is the share a method reaches of what the true
effects would explain. ``CONTEST.md`` holds the rest of the plan.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatch
from itertools import product
from pathlib import Path
from queue import SimpleQueue

import numpy as np
from scipy.stats import t as student

from benchmarks import compare_commits, methods

SV_NAMES = {"deletion": "sv_deletion", "duplication": "sv_duplication", "inversion": "sv_inversion", "insertion_mei": "sv_insertion", "insertion": "sv_other_insertion"}
ANNOTATIONS = ("in_exon", "in_gene", "log_tss_distance", "noise_smooth", "noise_normal", "noise_common", "noise_rare")
STRUCTURAL = 2  # the study's classes from here on are repeats and structural variants
NOTHING_TO_FIND = "null_"  # the study's traits without a genetic value, on which accuracy has no meaning
MEASURES = ("genetic_r2", "r2", "auc", "calibration_slope", "seconds", "peak_gb")


def prepare(source: Path, measurement: str, training: int, seed: int, out: Path) -> None:
    """The people are those the study trains on for the same number and seed, in an order that carries no ancestry."""
    samples, variants, table = np.load(source / "samples.npz"), np.load(source / "variants.npz"), np.load(source / "study_table.npz")
    held_out = np.flatnonzero(samples["is_test"])
    people = np.concatenate([np.random.default_rng(seed).choice(np.flatnonzero(~samples["is_test"]), size=training, replace=False), held_out])
    observed = np.load(source / f"observed_{measurement}.npy", mmap_mode="r")
    quality = np.ones(observed.shape[0]) if measurement == "truth" else np.load(source / f"imputation_{measurement}.npz")["info"]
    large = variants["cls"] == 3
    names = np.where(large, [SV_NAMES.get(name, "sv_complex") for name in table["class_names"]], table["class_names"])
    class_names, kind = np.unique(names, return_inverse=True)
    records = {
        "chromosome": np.full(large.size, 22), "position": variants["pos"], "centimorgans": variants["cm"], "kind": kind, "ref_length": variants["ref_len"], "alt_length": variants["alt_len"],
        "sv_length": table["sv_length"], "quality": quality, **{name: table[name] for name in ANNOTATIONS},
    }
    age = samples["age"]
    covariates = np.column_stack([samples["sex"], (age - age.mean()) / age.std(), samples["batch"], np.load(source / "pcs_truth.npz")["pcs"]])
    traits = {}
    for folder in sorted(folder for folder in (source / "study").iterdir() if not folder.name.startswith(NOTHING_TO_FIND)):
        with np.load(folder / "truth.npz") as truth:
            traits |= {folder.name: truth["phenotype"][people], f"genetic_{folder.name}": truth["genetic_value"][people]}
    for folder, rows in ((out, np.arange(large.size)), (out.with_name(f"{out.name}.small"), np.flatnonzero(variants["cls"] < STRUCTURAL))):
        folder.mkdir(parents=True)
        codes = np.lib.format.open_memmap(folder / "codes.npy", mode="w+", dtype=np.uint8, shape=(rows.size, people.size))
        for start in range(0, rows.size, methods.CHUNK):
            part = rows[start : start + methods.CHUNK]
            codes[start : start + part.size] = np.asarray(observed[part])[:, people]
        codes.flush()
        np.savez(folder / "records.npz", class_names=class_names, annotation_names=np.array(ANNOTATIONS), **{name: values[rows] for name, values in records.items()})
        np.savez(folder / "people.npz", covariates=covariates[people], covariate_names=np.array(["sex", "age", "batch", *[f"pc{k + 1}" for k in range(covariates.shape[1] - 3)]]), training=np.arange(people.size) < training)
        np.savez(folder / "traits.npz", **traits)
        print(f"{folder}: {rows.size} records, {training} training and {held_out.size} test people, {len(traits) // 2} traits", flush=True)


def fit_one(cohort: Path, name: str, trait: str, out: Path) -> None:
    target, cores = out / cohort.name / trait / f"{name}.json", len(os.sched_getaffinity(0))
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="contest.", ignore_cleanup_errors=True) as scratch:
        try:
            measured, scores = methods.run_method(name, trait, cohort, Path(scratch), cores)
        except RuntimeError as error:
            result = {"failed": str(error)}
        else:
            np.savez(target.with_suffix(".npz"), **scores)
            result = {**measured, **compare_commits.evaluate(cohort, trait, scores)}
    target.write_text(json.dumps({**result, "commit": compare_commits.git("rev-parse", "HEAD"), "cores": cores}, indent=1))
    print(f"{cohort.name} {trait} {name}: " + (result["failed"][-600:] if "failed" in result else ", ".join(f"{key} {result[key]:.4f}" for key in MEASURES if key in result)), flush=True)


def fit(cohort: Path, names: list[str], patterns: list[str], workers: int, out: Path) -> None:
    """Every method on every trait that matches a pattern, ``workers`` fits at a time, each on its own cores."""
    with np.load(cohort / "traits.npz") as traits:
        chosen = [name for name in traits.files if not name.startswith("genetic") and any(fnmatch(name, pattern) for pattern in patterns)]
    if not chosen:
        raise SystemExit(f"no trait of {cohort} matches {' '.join(patterns)}")
    places: SimpleQueue[set[int]] = SimpleQueue()
    for part in np.array_split(sorted(os.sched_getaffinity(0)), workers):
        places.put(set(part.tolist()))
    with ThreadPoolExecutor(workers, initializer=lambda: os.sched_setaffinity(0, places.get())) as pool:  # Linux sets it for the thread and what it starts
        list(pool.map(lambda task: fit_one(cohort, task[1], task[0], out), product(chosen, names)))


def interval(values: np.ndarray) -> str:
    """The mean with its 95% interval over seeds."""
    if values.size < 2:
        return f"{values.mean():.4f} (one seed)"
    half = student.ppf(0.975, values.size - 1) * values.std(ddof=1) / np.sqrt(values.size)
    return f"{values.mean():+.4f} ({values.mean() - half:+.4f} to {values.mean() + half:+.4f})"


def table(cohort: Path, out: Path, names: list[str]) -> str:
    """Every method on every scenario, with and without structural records. A difference uses the seeds both have."""
    lines = ["| Scenario | Records | Method | Seeds | " + " | ".join(MEASURES) + f" | genetic_r2 less {names[0]}'s |", "|" + "---|" * (len(MEASURES) + 5)]
    for folder in (cohort, cohort.with_name(f"{cohort.name}.small")):
        found: dict[str, dict[str, dict[str, dict]]] = {}
        for path in sorted((out / folder.name).glob("*/*.json")):
            scenario, seed = path.parent.name.rsplit("_s", 1)
            found.setdefault(scenario, {}).setdefault(path.stem, {})[seed] = json.loads(path.read_text())
        for scenario, by_method in found.items():
            for name in names:
                runs = by_method.get(name, {})
                good = {seed: run for seed, run in runs.items() if "failed" not in run}
                label = f"| {scenario} | {'all' if folder == cohort else 'without SVs and repeats'} | {name} | {len(good)}" + (f" ({len(runs) - len(good)} failed)" if len(good) < len(runs) else "")
                if not good:
                    lines.append(label + " | " + " | ".join(["not run"] * (len(MEASURES) + 1)) + " |")
                    continue
                means = [np.mean([run[key] for run in good.values()]) if all(key in run for run in good.values()) else None for key in MEASURES]
                first = by_method.get(names[0], {})
                shared = [seed for seed in good if "genetic_r2" in first.get(seed, {})]
                difference = interval(np.array([good[seed]["genetic_r2"] - first[seed]["genetic_r2"] for seed in shared])) if shared and name != names[0] else "-"
                lines.append(label + " | " + " | ".join("-" if mean is None else f"{mean:.4f}" for mean in means) + f" | {difference} |")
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
        step.add_argument("--cohort", type=Path, required=True)
        step.add_argument("--out", type=Path, required=True)
        step.add_argument("--methods", nargs="+", default=[*methods.METHODS, *methods.rivals()])
        if name == "fit":
            step.add_argument("--traits", nargs="+", default=["*"], help="names or patterns, such as '*_h0.05_s*'")
            step.add_argument("--workers", type=int, default=1, help="fits at a time; they share the cores out evenly")
    arguments = parser.parse_args()
    if arguments.step == "prepare":
        prepare(arguments.source, arguments.measurement, arguments.training, arguments.seed, arguments.out)
    elif arguments.step == "fit":
        fit(arguments.cohort, arguments.methods, arguments.traits, arguments.workers, arguments.out)
    else:
        print(table(arguments.cohort, arguments.out, arguments.methods))


if __name__ == "__main__":
    main()
