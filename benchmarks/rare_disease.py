"""A rare disease in few people: ten of them, and the best score anybody could make of each.

    python -m benchmarks.rare_disease prepare --cohort COHORT --people 2000 --cases 0.02 --traits 10 --seed 1 --out ILL
    python -m benchmarks.rare_disease best --cohort ILL --out RESULTS --workers 4
    python -m benchmarks.rare_disease priors --cohort ILL --out RESULTS --workers 4

``prepare`` takes a cohort of ``benchmarks/simulate.py``, keeps its first ``people`` in training and everybody held out, and gives
them diseases with causes of their own (``simulate.other_traits``), and the one the cohort's own quantitative trait makes. ``best`` puts the exact posterior mean under the prior that these
causes came from beside the scores of ``benchmarks.contest fit``, whose layout ``RESULTS`` has. It is told what no method knows: how
likely each record is to be causal, how large its effect then is, and that a case is a person whose liability passes a threshold.
``priors`` asks what SV-PGS loses where: its own solver with that same true prior given, with one variance for every effect, and
with one density learned from the data. The first against ``best`` is the price of the solver, the others against the first that of the prior.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from queue import SimpleQueue
from unittest.mock import patch

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from benchmarks import compare_commits, simulate
from benchmarks.contest import put
from benchmarks.drivers import BURN, LONGER, SWEEPS, probit_mean
from benchmarks.machine import processor
from benchmarks.prior_study import arms
from benchmarks.prior_study import traits as study
from benchmarks.prior_study.ceiling import linked

ALIKE = 0.98
"""Two chains agree where the squared correlation of their scores in the held-out people is at least this. Otherwise both run longer."""


def prepare(cohort: Path, people: int, cases: float, traits: int, seed: int, out: Path) -> None:
    out.mkdir(parents=True)
    given, heritability = np.load(cohort / "people.npz"), json.loads((cohort / "summary.json").read_text())["heritability"]
    training = np.flatnonzero(given["training"])
    if training.size < people:
        raise SystemExit(f"the cohort has {training.size} people in training")
    kept = np.r_[training[:people], np.flatnonzero(~given["training"])]
    with tempfile.TemporaryDirectory() as scratch:
        names = simulate.other_traits(cohort, Path(scratch) / "others", traits, cases, seed)
        with np.load(Path(scratch) / "others" / "traits.npz") as drawn:
            values = {f"rare_h{heritability}_s{index}": (drawn[name], drawn[f"genetic_{name}"]) for index, name in enumerate(names)}
    own = np.load(cohort / "traits.npz")
    values[f"own_h{heritability}_s0"] = simulate.with_cases(own["quantitative"], cases), own["genetic"]
    np.savez(out / "people.npz", covariates=given["covariates"][kept], covariate_names=given["covariate_names"], training=np.arange(kept.size) < people)
    np.save(out / "codes.npy", np.load(cohort / "codes.npy", mmap_mode="r")[:, kept])
    for name in ("records.npz", "summary.json"):
        shutil.copy(cohort / name, out / name)
    drawn = {name: ill[kept] for name, (ill, _) in values.items()} | {f"genetic_{name}": genetic[kept] for name, (_, genetic) in values.items()}
    known, spread = {name: liability(drawn[f"genetic_{name}"], given["covariates"][kept]) for name in values}, np.sqrt(true_prior(out)[2])
    np.savez(out / "traits.npz", **drawn, **{f"genetic_risk_{name}": risk(known[name], spread, float(drawn[name].mean())) for name in values})
    print({name: int(ill[training[:people]].sum()) for name, (ill, _) in values.items()}, f"cases among {people}, {kept.size - people} people held out", flush=True)


def liability(genetic: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    """What is known of each person's liability: genetics, age and sex by the effects that ``benchmarks/simulate.py`` gives them."""
    return genetic - genetic.mean() + 0.2 * covariates[:, 0] + 0.2 * (covariates[:, 1] - 0.5)


def risk(known: np.ndarray, spread: float, share: float) -> np.ndarray:
    """Each person's true risk: normal noise of standard deviation ``spread`` takes the liability above the threshold at which ``share`` of all are ill."""
    threshold = brentq(lambda at: norm.sf(at, known, spread).mean() - share, known.min() - 40 * spread, known.max() + 40 * spread)
    return norm.sf(threshold, known, spread)


def true_prior(cohort: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """(each record's chance of being causal, the variance of its effect per dosage if it is, the liability's variance beyond
    genetics and covariates) by the rule of ``simulate.causal_effects``. Causal records are drawn one after another by weight; the chance
    that one is among them is 1 - exp(-rate x weight) to a close approximation."""
    size, records = json.loads((cohort / "summary.json").read_text()), np.load(cohort / "records.npz")
    kind, frequency = records["kind"], records["frequency"]
    weight = simulate.causal_weight(kind, records["in_exon"])
    causal = -np.expm1(-weight * brentq(lambda rate: -np.expm1(-rate * weight).sum() - size["causal"], 0.0, kind.size / weight.min()))
    variance = simulate.EFFECT_SCALE[kind] ** 2 * (2 * frequency * (1 - frequency)) ** simulate.FREQUENCY_POWER
    spread = (np.load(cohort / "codes.npy", mmap_mode="r") / np.float32(simulate.CODES_PER_ALLELE)).var(axis=1, dtype=np.float64)
    return causal, variance * size["heritability"] / np.sum(causal * variance * spread), 1 - size["heritability"]


def best(cohort: Path, out: Path, workers: int) -> None:
    people, traits = np.load(cohort / "people.npz"), np.load(cohort / "traits.npz")
    training, held = int(people["training"].sum()), people["covariates"][~people["training"]]
    causal, variance, noise = true_prior(cohort)
    dosages = np.load(cohort / "codes.npy").astype(np.float32) / simulate.CODES_PER_ALLELE
    dosages -= dosages[:, :training].mean(axis=1, keepdims=True)
    basis = np.linalg.qr(np.column_stack([np.ones(training), people["covariates"][:training]]))[0].astype(np.float32)
    design = dosages[:, :training] - (dosages[:, :training] @ basis) @ basis.T
    gram = design @ design.T
    near, beside = linked(gram), np.column_stack([np.ones(held.shape[0]), held])

    def one(name: str) -> None:
        started, target = time.perf_counter(), out / cohort.name / name / "best.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        for times in LONGER:
            chain = partial(probit_mean, design, basis, traits[name][:training], gram, causal, variance / noise, near, times * BURN, times * SWEEPS)
            with ThreadPoolExecutor(2) as pair:
                effects = [mean.astype(np.float32) for mean in pair.map(chain, (0, 1))]
            scores = [mean @ dosages[:, training:] for mean in effects]
            alike = arms.accuracy(*scores, beside)[0]
            if alike >= ALIKE:
                break
        put(target.with_suffix(".npz"), lambda path: np.savez(path, genetic_mean=0.5 * (scores[0] + scores[1])))
        found = {"commit": compare_commits.git("rev-parse", "HEAD"), "cores": len(os.sched_getaffinity(0)), "python": platform.python_version(), "processor": processor(), "converged": alike >= ALIKE,
                 "seconds": time.perf_counter() - started, "peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, "chains_alike": alike, "sweeps": times * SWEEPS}
        put(target, lambda path: path.write_text(json.dumps(found, indent=1)))
        print(name, {key: found[key] for key in ("converged", "chains_alike", "sweeps", "seconds")}, compare_commits.evaluate(cohort, name, dict(np.load(target.with_suffix(".npz")))), flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, [name for name in traits.files if not name.startswith("genetic")]))


PRIORS = {"true_prior": "oracle", "one_variance": "one_gaussian", "one_density": "one_density"}
"""What ``priors`` fits with, and its name in ``prior_study/arms.py``."""


def study_cohort(cohort: Path, name: str, root: Path) -> arms.Cohort:
    """The disease ``name`` as a cohort of ``prior_study`` under ``root``, its true prior in the trait's folder on the log odds. That
    study knows one chromosome: the cohort's stand one after another on it, too far apart for LD."""
    people, records, drawn = (np.load(cohort / f"{part}.npz") for part in ("people", "records", "traits"))
    training, covariates, genetic, ill = people["training"], people["covariates"], drawn[f"genetic_{name}"], drawn[name]
    causal, variance, noise = true_prior(cohort)
    if simulate.CODES_PER_ALLELE != arms.CODES_PER_DOSAGE or list(people["covariate_names"][:2]) != ["age", "sex"]:
        raise SystemExit("the cohort is not one of benchmarks/simulate.py")
    unit = arms.log_odds_per_liability(liability(genetic, covariates), np.sqrt(noise), float(ill.mean()))
    shares, group = np.unique(causal, return_inverse=True)
    nodes = np.arange(study.ZERO_NODE, 5.0, -study.ZERO_NODE / 4.0)
    weights = np.zeros((shares.size, nodes.size))
    weights[:, -1], weights[:, 0] = shares, 1 - shares
    trait = root / "rare_h0_s0"
    trait.mkdir()
    np.savez(trait / "truth.npz", phenotype=ill, log_scale=np.log(variance) + 2 * np.log(unit), nodes=nodes, weights=weights, class_index=group)
    chromosome = np.unique(records["chromosome"], return_inverse=True)[1]
    apart = int(records["position"].max() + records["ref_length"].max()) + 1_000_000
    kinds = np.array([str(kind).removeprefix("sv_") for kind in records["class_names"]])
    return arms.Cohort(
        root=root, measurement="truth", codes=np.load(cohort / "codes.npy"), quality=np.ones(group.size), covariates=np.column_stack([np.ones(ill.size), covariates]),
        table={"class_names": kinds[records["kind"]], "class_index": records["kind"].astype(np.int64), "class_labels": records["class_names"]},
        variants={"pos": records["position"].astype(np.int64) + apart * chromosome, "ref_len": records["ref_length"], "alt_len": records["alt_length"],
                  "cm": records["centimorgans"] + (records["centimorgans"].max() + 100.0) * chromosome},
        training=np.flatnonzero(training), test=np.flatnonzero(~training), annotations={},
    )


def prior(cohort: Path, out: Path, trait: str, prior: str) -> None:
    started, target = time.perf_counter(), out / cohort.name / trait / f"{prior}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch, patch.object(study, "FIT_ANNOTATIONS", ()):
        (result,) = arms.fit_arm(study_cohort(cohort, trait, Path(scratch)), [Path(scratch) / "rare_h0_s0"], PRIORS[prior])
    found = {"commit": compare_commits.git("rev-parse", "HEAD"), "cores": len(os.sched_getaffinity(0)), "python": platform.python_version(), "processor": processor(),
             "converged": result["meta"]["converged"], "seconds": time.perf_counter() - started, "peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}
    if result["scores"] is None:
        found["failed"] = f"no score: {result['meta']['refusals']}"
    else:
        put(target.with_suffix(".npz"), lambda path: np.savez(path, genetic_mean=result["scores"][0][:, 0]))
    put(target, lambda path: path.write_text(json.dumps(found, indent=1)))
    print(trait, prior, found.get("failed") or compare_commits.evaluate(cohort, trait, dict(np.load(target.with_suffix(".npz")))), flush=True)


def priors(cohort: Path, out: Path, workers: int) -> None:
    """Every disease under every prior, ``workers`` at a time, each in a process and on processors of its own."""
    places: SimpleQueue[set[int]] = SimpleQueue()
    for part in np.array_split(sorted(os.sched_getaffinity(0)), workers):
        places.put(set(part.tolist()))

    def one(task: tuple[str, str]) -> int:
        return subprocess.run([sys.executable, "-m", "benchmarks.rare_disease", "prior", "--cohort", str(cohort), "--out", str(out), "--trait", task[1], "--prior", task[0]], check=False).returncode

    names = [name for name in np.load(cohort / "traits.npz").files if not name.startswith("genetic")]
    with ThreadPoolExecutor(workers, initializer=lambda: os.sched_setaffinity(0, places.get())) as pool:  # Linux sets it for the thread and what it starts
        tasks = [(prior, name) for prior in PRIORS for name in names]
        broken = [" on ".join(task) for task, code in zip(tasks, pool.map(one, tasks)) if code]
    if broken:
        raise SystemExit(f"{len(broken)} fits ended with an error: {', '.join(broken)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    for name in ("prepare", "best", "priors", "prior"):
        step = steps.add_parser(name)
        step.add_argument("--cohort", type=Path, required=True)
        step.add_argument("--out", type=Path, required=True)
        if name in ("best", "priors"):
            step.add_argument("--workers", type=int, default=1, help="traits at a time" + (", each on two threads" if name == "best" else ""))
            continue
        if name == "prior":
            step.add_argument("--trait", required=True)
            step.add_argument("--prior", choices=PRIORS, required=True)
            continue
        step.add_argument("--people", type=int, required=True)
        step.add_argument("--cases", type=float, required=True, help="the share of all people who are ill")
        step.add_argument("--traits", type=int, required=True)
        step.add_argument("--seed", type=int, required=True)
    given = vars(parser.parse_args())
    {"prepare": prepare, "best": best, "priors": priors, "prior": prior}[given.pop("step")](**given)


if __name__ == "__main__":
    main()
