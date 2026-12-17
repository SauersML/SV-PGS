"""A rare disease in few people: ten of them, and the best score anybody could make of each.

    python -m benchmarks.rare_disease prepare --cohort COHORT --people 2000 --cases 0.02 --traits 10 --seed 1 --out ILL
    python -m benchmarks.rare_disease best --cohort ILL --out RESULTS --workers 4

``prepare`` takes a cohort of ``benchmarks/simulate.py``, keeps its first ``people`` in training and everybody held out, and gives
them diseases with causes of their own (``simulate.other_traits``), and the one the cohort's own quantitative trait makes. ``best`` puts the exact posterior mean under the prior that these
causes came from beside the scores of ``benchmarks.contest fit``, whose layout ``RESULTS`` has. It is told what no method knows: how
likely each record is to be causal, how large its effect then is, and that a case is a person whose liability passes a threshold.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from benchmarks import compare_commits, simulate
from benchmarks.contest import processor, put
from benchmarks.drivers import BURN, LONGER, SWEEPS, probit_mean
from benchmarks.prior_study.arms import accuracy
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
    np.savez(out / "traits.npz", **{name: ill[kept] for name, (ill, _) in values.items()}, **{f"genetic_{name}": genetic[kept] for name, (_, genetic) in values.items()})
    np.savez(out / "people.npz", covariates=given["covariates"][kept], covariate_names=given["covariate_names"], training=np.arange(kept.size) < people)
    np.save(out / "codes.npy", np.load(cohort / "codes.npy", mmap_mode="r")[:, kept])
    for name in ("records.npz", "summary.json"):
        shutil.copy(cohort / name, out / name)
    print({name: int(ill[training[:people]].sum()) for name, (ill, _) in values.items()}, f"cases among {people}, {kept.size - people} people held out", flush=True)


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
            alike = accuracy(*scores, beside)[0]
            if alike >= ALIKE:
                break
        put(target.with_suffix(".npz"), lambda path: np.savez(path, genetic_mean=0.5 * (scores[0] + scores[1])))
        found = {"commit": compare_commits.git("rev-parse", "HEAD"), "cores": len(os.sched_getaffinity(0)), "python": platform.python_version(), "processor": processor(), "converged": alike >= ALIKE,
                 "seconds": time.perf_counter() - started, "peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, "chains_alike": alike, "sweeps": times * SWEEPS}
        put(target, lambda path: path.write_text(json.dumps(found, indent=1)))
        print(name, {key: found[key] for key in ("converged", "chains_alike", "sweeps", "seconds")}, compare_commits.evaluate(cohort, name, dict(np.load(target.with_suffix(".npz")))), flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, [name for name in traits.files if not name.startswith("genetic")]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    for name in ("prepare", "best"):
        step = steps.add_parser(name)
        step.add_argument("--cohort", type=Path, required=True)
        step.add_argument("--out", type=Path, required=True)
        if name == "best":
            step.add_argument("--workers", type=int, default=1, help="traits at a time, each on two threads")
            continue
        step.add_argument("--people", type=int, required=True)
        step.add_argument("--cases", type=float, required=True, help="the share of all people who are ill")
        step.add_argument("--traits", type=int, required=True)
        step.add_argument("--seed", type=int, required=True)
    given = vars(parser.parse_args())
    {"prepare": prepare, "best": best}[given.pop("step")](**given)


if __name__ == "__main__":
    main()
