"""The hunt: on which traits does another method beat SV-PGS?

    uv run --with msprime python -m benchmarks.hunt search FOLDER --for loss --number 0 --minutes 110 --workers 7
    uv run --with msprime python -m benchmarks.hunt confirm FOLDER --settings bets --seeds 0 12 --workers 7
    uv run python -m benchmarks.hunt fits benchmarks/results/hunt FOLDER/confirm.*.jsonl

A study is one of ``benchmarks/drivers.py`` with more ways to go wrong (``MORE``). Every trait gets the scores of the package, of ridge
regression with one variance per allele and with one per standard deviation, of LDpred2-auto (``benchmarks/methods.py``) and of the elastic
net (``benchmarks/rivals.py``). Their R and LDAK must be on the PATH.

Every trait is fitted by itself, so that one that fails costs no other. A failed fit has an r2 of 0. A fit that reaches ``--limit`` or
crashes has no score. It says nothing about accuracy, so it is counted by itself and never as a loss.

``search`` looks for the settings where the package does worst in one of ``AIMS``: it draws settings at random, then lets a Gaussian
process over all rows in FOLDER say where to look next, and one in four stays random. Several can run at once on one FOLDER, each with a
``--number`` of its own. A search over noisy results finds lucky noise, so its rows prove nothing: ``confirm`` fits settings again on
seeds that no search uses, and only those count.

``confirm --ladder`` says where the loss comes from: beside the scores it gives the best possible one, and for measured traits the one of the
exact posterior under the prior that the fit learned. ``--engines NAME=CHECKOUT ...`` fits the same studies with other versions of the package as well. One JSON line per study.
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import json
import math
import os
import pickle
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from statistics import NormalDist, fmean, median, stdev

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import ndtr

from benchmarks import drivers, failures, gibbs, profile_log
from benchmarks.summarize import read_table, table_text

KNOBS = drivers.KNOBS | {
    "records": (500, 5_000, True),
    "heritability": (0.002, 0.9, True),
    "cases": (0.005, 0.5, True),
}
"""The ranges searched, wider than the map's in heritability."""
MORE = {
    "equal": (0.0, 1.0, False),
    "huge": (0.0, 0.9, False),
    "step": (1.0, 100.0, True),
    "copies": (0.0, 1.0, False),
    "apart": (0.0, 0.8, False),
    "useless": (1, 20, True),
}
"""What the hunt adds. ``equal``: the share of the causal records whose effects all have the size that the others have on average.
``huge``: the share of the genetic variance in one common variant. ``step``: how many times larger an effect's variance is below a minor
allele frequency of ``STEP_AT`` than above, which no smooth curve over frequency follows. ``copies``: the share of the SVs that are near
copies of a neighbour (r2 about .94), as most common deletions are. ``apart``: one less the correlation of effects between populations.
``useless``: annotations that say nothing."""
PLAIN = {"equal": 0.0, "huge": 0.0, "step": 1.0, "copies": 0.0, "apart": 0.0, "useless": 1}
MIDDLE = {"people": 5_000, "records": 2_500, "heritability": 0.1, "causal": 0.1, "sv_variance": 0.2, "frequency_power": -0.4, "density": 500.0, "cases": 0.0,
          "annotation": 0.5, "sv_error": 0.1, "minority": 0.2, "traits": 2, **PLAIN}
"""The setting that the bets change."""
REAL = {"people": 8_000, "records": 5_000, "traits": 4, "sv_variance": None, "frequency_power": -0.5}
"""What the settings share that are cut-outs of a real trait's genome (``yardstick.per_piece``): SVs act like other records."""
SETTINGS: dict[str, dict[str, float | None]] = {
    "middle": {},
    "few_cases_polygenic": {"people": 8_000, "cases": 0.02, "causal": 1.0, "heritability": 0.4},
    "few_cases_sparse": {"people": 8_000, "cases": 0.02, "causal": 0.01, "heritability": 0.4},
    "all_causal": {"causal": 1.0},
    "all_causal_weak": {"causal": 1.0, "heritability": 0.02},
    "one_size": {"equal": 1.0},
    "sv_copies": {"copies": 1.0, "sv_variance": 0.6, "density": 2_000.0},
    "strong_ld_rare_large": {"density": 2_000.0, "frequency_power": -1.0, "causal": 0.5},
    "strong_ld_rare_larger": {"density": 2_000.0, "frequency_power": -0.7, "causal": 0.5},
    "strong_ld_usual": {"density": 2_000.0, "frequency_power": -0.4, "causal": 0.5},
    "strong_ld_flat": {"density": 2_000.0, "frequency_power": 0.0, "causal": 0.5},
    "step_at_frequency": {"step": 100.0},
    "one_huge": {"huge": 0.7, "causal": 1.0},
    "near_zero": {"heritability": 0.004},
    "near_one": {"heritability": 0.9, "causal": 0.3},
    "ancestries_apart": {"apart": 0.6, "minority": 0.6},
    "useless_annotations": {"useless": 20, "annotation": 0.0},
    "huge_in_weak": {"huge": 0.6, "heritability": 0.005},
    "huge_in_weak_useless": {"huge": 0.6, "heritability": 0.005, "useless": 18},
    "huge_in_weak_as_found": {"people": 5_230, "records": 3_490, "heritability": 0.00433, "causal": 0.148, "sv_variance": 0.147, "frequency_power": -0.287, "density": 227.0,
                              "annotation": 1.2, "sv_error": 0.204, "minority": 0.0843, "huge": 0.602, "step": 31.4, "apart": 0.582, "useless": 18},
    "real_disease": REAL | {"cases": 0.1, "causal": 0.00675, "heritability": 0.00858},
    "real_measured": REAL | {"causal": 0.0162, "heritability": 0.00867},
    "real_most_polygenic": REAL | {"causal": 0.0675, "heritability": 0.0236},
    "real_few_cases": REAL | {"cases": 0.02, "causal": 0.00176, "heritability": 0.0137},
    "real_strong_ld": REAL | {"density": 2_000.0, "causal": 0.00504, "heritability": 0.0027},
    "few_cases_strong": {"people": 4_200, "cases": 0.02, "causal": 0.9, "heritability": 0.8},
}
"""The places where I bet that the package loses, by what each changes in ``MIDDLE``; then what the search found."""
STEP_AT, COPY_ERROR, COPIED_FROM = 0.02, 0.03, 0.02
SEARCH_SEEDS, CONFIRM_SEEDS = 10_000_000, 1_000_000
"""The first seeds of the two. No study is in both."""
OUTSIDE = ("ldpred2", "elastic")
RIVALS = ("ridge", "ridge_per_sd", *OUTSIDE)
SWEEPS = 1_000
SILENT, FOUND = 0.01, 0.01
"""A score is silent if it varies less than this share of the true genetic value; a rival has found something from this r2 on."""
LIMIT, MOST = 1_200, int(drivers.KNOBS["people"][1]) + drivers.TEST
RANDOM_FIRST, RANDOM_SHARE, TRIED = 200, 0.25, 4_000

Knobs = Mapping[str, float | None]


def simulate(knobs: Knobs, seed: int) -> drivers.Study:
    """The study of ``drivers`` with what ``MORE`` asks for. Its traits have noise of their own, the same for every setting of a seed."""
    base = drivers.simulate({name: knobs[name] for name in drivers.KNOBS}, seed)
    draws = [np.random.default_rng([drivers.SEED, seed, 10 + stream]) for stream in range(6)]
    codes, genotypes, records = base.codes.copy(), base.genotypes.copy(), dict(base.records)
    count, people = genotypes.shape
    structural, quality, spread = records["kind"] >= drivers.SVS, records["quality"].copy(), base.spread.copy()

    sources = np.flatnonzero(~structural & (np.minimum(records["frequency"], 1 - records["frequency"]) > COPIED_FROM))
    for row in np.flatnonzero(structural & (draws[0].random(count) < knobs["copies"])):
        near = sources[np.abs(sources - row).argmin()]
        whose = np.where(draws[1].random(people) < COPY_ERROR, draws[1].permutation(people), np.arange(people))
        codes[row], genotypes[row], quality[row], spread[row] = codes[near, whose], genotypes[near, whose], quality[near], spread[near]
    frequency = genotypes.mean(axis=1) / 2
    records |= {"quality": quality, "frequency": frequency}
    names = [f"useless_{number}" for number in range(1, int(knobs["useless"]))]
    records |= {name: draws[2].normal(size=count) for name in names} | {"annotation_names": np.concatenate([records["annotation_names"], np.array(names, dtype=str)])}

    minor = np.minimum(frequency, 1 - frequency)
    variance = base.variance * np.where(minor < STEP_AT, knobs["step"], 1.0)
    variance *= (1 - knobs["huge"]) * knobs["heritability"] / np.sum(base.causal * variance * spread)
    sizes = np.divide(base.effects, np.sqrt(base.variance), out=np.zeros_like(base.effects), where=base.variance > 0)
    effects = np.where(draws[3].random(sizes.shape) < knobs["equal"], np.sign(sizes), sizes) * np.sqrt(variance)
    other = np.abs(effects) * np.sign(draws[3].standard_normal(effects.shape))
    elsewhere = (1 - knobs["apart"]) * effects + math.sqrt(1 - (1 - knobs["apart"]) ** 2) * other
    genetic = np.where(populations(knobs, seed)[:, None] == "CEU", (effects @ genotypes).T, (elsewhere @ genotypes).T)
    if knobs["huge"]:
        single = draws[4].choice(np.flatnonzero(minor > 0.1), size=effects.shape[0])
        genetic += (genotypes[single] * np.sqrt(knobs["huge"] * knobs["heritability"] / genotypes[single].var(axis=1))[:, None]).T
    genetic -= genetic.mean(axis=0)

    known = genetic + (0.2 * base.covariates[:, 0] + 0.2 * (base.covariates[:, 1] - 0.5))[:, None]
    rest, risk = math.sqrt(1 - knobs["heritability"]), None
    traits = known + rest * draws[5].standard_normal((int(KNOBS["traits"][1]), MOST))[: known.shape[1], kept(knobs)].T
    if knobs["cases"]:
        level = np.quantile(traits, 1 - knobs["cases"], axis=0)
        traits, risk = (traits > level).astype(float), ndtr((known - level) / rest)
    noise = rest**2 + float(np.sum(base.causal * variance * spread * (1 - quality)))
    return dataclasses.replace(base, codes=codes, genotypes=genotypes, records=records, traits=traits, genetic=genetic, risk=risk, effects=effects, variance=variance, spread=spread, noise=noise)


def kept(knobs: Knobs) -> np.ndarray:
    """Which of the people drawn are in the study."""
    return np.r_[: int(knobs["people"]), MOST - drivers.TEST : MOST]


def populations(knobs: Knobs, seed: int) -> np.ndarray:
    """The population of each person of the study, as ``drivers.simulate`` puts them in order."""
    small = round(knobs["minority"] * MOST / 2)
    order = np.random.default_rng([drivers.SEED, seed, 0]).permutation(MOST)
    return np.repeat(["YRI", "CEU", "CHB"], [small, MOST - 2 * small, small])[order][kept(knobs)]


def rivals(study: drivers.Study, threads: int) -> dict[str, list[dict[str, object]]]:
    """The other methods' scores of each trait."""
    training, traits = study.training, range(study.traits.shape[1])
    dosages = study.codes.astype(np.float32) / 127
    dosages -= dosages[:, :training].mean(axis=1, keepdims=True)
    covariates, found = np.column_stack([np.ones(training), study.covariates[:training]]), {}
    for name, scale in (("ridge", 1.0), ("ridge_per_sd", 1 / np.maximum(dosages[:, :training].std(axis=1, keepdims=True), 1e-3))):
        started, scaled = time.perf_counter(), (dosages * scale).astype(np.float32)
        fit = drivers.fit_exact_gaussian(scaled[:, :training], covariates, study.traits[:training], drivers.RIDGE_DRAWS, drivers.SEED)
        found[name] = [drivers.judged(study, trait, fit.effects[:, trait, 0] @ scaled[:, -drivers.TEST :]) for trait in traits]
        found[name][0]["seconds"] = time.perf_counter() - started
    return found | {method: [outside(method, study, trait, threads) for trait in traits] for method in OUTSIDE}


def outside(method: str, study: drivers.Study, trait: int, threads: int) -> dict[str, object]:
    """Another program's score of one trait. Where it gives none, everybody has the same score, and ``why`` says so."""
    from benchmarks.methods import fit_and_score

    started = time.perf_counter()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        cohort = Path(directory)
        np.save(cohort / "codes.npy", study.codes)
        np.savez(cohort / "records.npz", **study.records)
        np.savez(cohort / "people.npz", covariates=study.covariates, training=np.arange(study.traits.shape[0]) < study.training)
        np.savez(cohort / "traits.npz", trait=study.traits[:, trait])
        try:
            score = fit_and_score(method, "trait", cohort, threads)["genetic_mean"]
        except (subprocess.CalledProcessError, ValueError) as error:
            return {"r2": 0.0, "slope": math.nan, "why": str(error)[:200], "seconds": time.perf_counter() - started}
    return drivers.judged(study, trait, score) | {"seconds": time.perf_counter() - started}


def best(study: drivers.Study) -> list[dict[str, float]]:
    """The exact posterior mean under the prior that drew the effects (``drivers.references``), without the ridge regression. The sampler's
    log odds are infinite at a causal share of 1."""
    return drivers.references(dataclasses.replace(study, causal=np.minimum(study.causal, 1 - 1e-9)))["best"]


def exact_under_learned(study: drivers.Study, kept: Mapping[str, np.ndarray], trait: int) -> dict[str, float]:
    """The score of the exact posterior mean under the prior and noise that a fit learned for a measured trait: what is lost between this one
    and the fit's own is its approximation's part, what is lost before it the learned prior's."""
    law = {name: kept[f"trait{trait}_{name}"] for name in ("store_rows", "signed_scales", "class_index", "log_scale", "log_density", "log_variance_grid", "omega", "weights")}
    training, main = study.training, int(np.argmax(law["weights"]))
    columns = study.codes[law["store_rows"]].astype(np.float64) / law["signed_scales"][:, None]
    columns -= columns[:, :training].mean(axis=1, keepdims=True)
    basis = np.linalg.qr(np.column_stack([np.ones(training), study.covariates[:training]]))[0]
    design = columns[:, :training] - (columns[:, :training] @ basis) @ basis.T
    gram = design @ design.T
    noise = float(np.median(np.diag(gram) / law["omega"][main]))
    found = gibbs.sample(gram, design @ study.traits[:training, trait], noise, law["log_density"].astype(np.float64), law["class_index"], np.exp(law["log_scale"][:, None].astype(np.float64) + law["log_variance_grid"]), SWEEPS, 1, chains=2, draws=1)
    return drivers.judged(study, trait, found.mean.mean(axis=0) @ columns[:, -drivers.TEST :]) | {"noise": noise}


def alone(study: drivers.Study, trait: int) -> drivers.Study:
    """The study with one of its traits."""
    return dataclasses.replace(study, traits=study.traits[:, [trait]], genetic=study.genetic[:, [trait]], risk=None if study.risk is None else study.risk[:, [trait]], effects=study.effects[[trait]])


def engine(path: Path, limit: int, ladder: bool) -> None:
    """The package's fits of the study in the file ``path``, one for each trait, by the package in the working directory, printed as one JSON
    line. ``ladder``: with the score of the exact posterior under what each learned."""
    import sv_pgs

    if Path(sv_pgs.__file__).resolve().parents[1] != Path.cwd().resolve():
        raise SystemExit("this isn't the package of the working directory")
    with open(path, "rb") as handle:
        study = pickle.load(handle)
    print(json.dumps([fitted(alone(study, trait), path.with_name(f"kept{trait}.npz"), limit, ladder) for trait in range(study.traits.shape[1])]))


def fitted(study: drivers.Study, keep: Path, limit: int, ladder: bool) -> dict[str, object]:
    """One trait's fit. One that the package calls failed has no genetic effects: its r2 is 0, and ``refusals`` says why. One that is stopped
    at the limit or crashes has no score: ``why`` says so, and ``log`` how many rounds and sweeps it had made. Both keep the ``last`` lines of their log."""
    from sv_pgs.data import InputError

    started = time.perf_counter()
    try:
        with drivers.at_most(limit):
            found, = drivers.package(study, False, keep)
    except (Exception, drivers.Stopped) as error:
        log = gzip.decompress(keep.with_suffix(".log.gz").read_bytes()).decode()
        found = {"r2": 0.0, "slope": math.nan, "seconds": time.perf_counter() - started, "log": profile_log.row(log), "last": log.splitlines()[-30:]}
        reason = " ".join(f"{type(error).__name__}: {error}".split())[:300]
        if isinstance(error, InputError):
            return found | {"converged": "failed", "refusals": [reason]}
        print(log, file=sys.stderr)
        traceback.print_exc()
        return found | {"why": reason if isinstance(error, drivers.Stopped) else failures.told(error)}
    if ladder and study.risk is None:
        with np.load(keep) as kept:
            found["exact_under_learned"] = exact_under_learned(study, kept, 0)
    return found


def one(knobs: Knobs, seed: int, engines: Mapping[str, str], threads: int, limit: int, ladder: bool, others: Mapping[str, list] | None = None) -> dict[str, object]:
    """One study's line: its setting, every method's scores and every engine's fits. ``others`` are the other methods' scores where they are known already,
    with the genetic variances of the study that they belong to."""
    study = simulate(knobs, seed)
    if others and not np.allclose(study.genetic.var(axis=0), others["genetic_variance"], rtol=1e-4):
        raise SystemExit(f"study {seed} is not the one whose scores are stored; msprime 1.3.4 and numpy 1.26.4 made that one")
    row: dict[str, object] = {"knobs": dict(knobs), "seed": seed, "genetic_variance": study.genetic.var(axis=0).tolist(), "cases": study.traits[: study.training].sum(axis=0).tolist() if knobs["cases"] else None,
                              **({name: others[name] for name in RIVALS} if others else rivals(study, threads)), "best": best(study) if ladder and not any(knobs[name] for name in ("equal", "huge", "apart")) else None,  # else no normal prior drew the effects
                              "engines": {}}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        path = Path(directory) / "study"
        with open(path, "wb") as handle:
            pickle.dump(study, handle)
        del study
        for name, checkout in engines.items():
            ended = subprocess.run([sys.executable, "-m", "benchmarks.hunt", "engine", str(path), "--limit", str(limit), *(["--ladder"] if ladder else [])], cwd=checkout, capture_output=True, text=True)
            lines = ended.stdout.splitlines()
            row["engines"][name] = json.loads(lines[-1]) if ended.returncode == 0 and lines else [{"r2": 0.0, "slope": math.nan, "why": f"status {ended.returncode}: {' '.join(ended.stderr.splitlines()[-1:])[:300]}"}] * int(knobs["traits"])
    return row


# What the search maximizes.


def silent(score: Mapping[str, float]) -> bool:
    """Whether the score says nothing: its own spread is the r2's root over the slope, in units of the true genetic value's."""
    return not math.sqrt(score["r2"]) / abs(score["slope"] or math.nan) >= SILENT


def off_scale(score: Mapping[str, float]) -> float:
    """How far the slope is from 1, in the logarithm, at most a factor of ten; the same for a score that points the wrong way."""
    slope = score["slope"]
    return math.log(10) if math.isnan(slope) or slope <= 0 else min(abs(math.log(slope)), math.log(10))


def rival(row: Mapping, trait: int) -> dict[str, float]:
    return max((row[name][trait] for name in RIVALS if name in row), key=lambda score: score["r2"])


def scored(fit: Mapping) -> bool:
    """Whether the package gave a score before its limit."""
    return "why" not in fit


AIMS = {
    "loss": lambda fit, other: other["r2"] - fit["r2"],
    "share": lambda fit, other: (other["r2"] - fit["r2"]) / (other["r2"] + 0.02),
    "slope": lambda fit, other: off_scale(fit) - off_scale(other) if max(fit["r2"], other["r2"]) > FOUND else 0.0,
    "silent": lambda fit, other: float(silent(fit) and other["r2"] > FOUND and not silent(other)),
    "open": lambda fit, other: float(fit.get("converged") != "yes"),
    "seconds": lambda fit, other: math.log(fit.get("seconds", LIMIT)),
}
"""What is large where the package does badly, from its score of a trait and the best other one."""
CHANGE, RANDOM, ENDLESS = "change", "random", ("open", "seconds")


def aim(row: Mapping, name: str) -> float:
    """The aim's mean over a study's traits: the first engine against the best rival, or for ``CHANGE`` what r2 the last engine loses against
    the first. A fit without an end counts for ``ENDLESS`` only, and as 0 for the others."""
    first, *_, last = [*row["engines"].values()] * 2
    if name == CHANGE:
        return fmean(before["r2"] - after["r2"] if scored(before) and scored(after) else 0.0 for before, after in zip(first, last))
    return fmean(AIMS[name](fit, rival(row, trait)) if scored(fit) or name in ENDLESS else 0.0 for trait, fit in enumerate(first))


# Where to look next.


def at_random(rng: np.random.Generator) -> np.ndarray:
    return rng.random(len(KNOBS | MORE))


def setting(point: np.ndarray) -> dict[str, float | None]:
    """The knobs at a point of the unit cube. Four studies in ten have measured traits, and each of ``MORE`` is off in half of them."""
    knobs: dict[str, float | None] = {}
    for at, (name, (low, high, log)) in zip(point.tolist(), (KNOBS | MORE).items()):
        if name == "cases":
            at = (at - drivers.MEASURED) / (1 - drivers.MEASURED)
        if name in MORE:
            at = max(0.0, 2 * at - 1)
        value = low * (high / low) ** at if log else low + (high - low) * at
        knobs[name] = 0.0 if at < 0 else round(value) if name in ("people", "records", "useless") else 2 if name == "traits" else value
    return knobs


def coordinates(knobs: Knobs) -> list[float]:
    """The setting as the Gaussian process sees it: every knob from 0 to 1, and whether the trait is a yes/no trait."""
    found = [float(bool(knobs["cases"]))]
    for name, (low, high, log) in (KNOBS | MORE).items():
        value = max(float(knobs[name] or 0.0), low)
        found.append(0.5 if name == "traits" or name == "cases" and not knobs["cases"] else math.log(value / low) / math.log(high / low) if log else (value - low) / (high - low))
    return found


def nearness(first: np.ndarray, second: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """The covariance between points: ``theta`` is the log of each coordinate's length, then of the height and of the noise."""
    scale, height = np.exp(-theta[:-2]), math.exp(2 * theta[-2])
    first, second = first * scale, second * scale
    squares = np.square(first).sum(axis=1)[:, None] + np.square(second).sum(axis=1) - 2 * first @ second.T
    return height * np.exp(-0.5 * np.maximum(squares, 0))


class Surface:
    """A Gaussian process with one length per coordinate, its lengths, height and noise by maximum likelihood, searched from ``start``."""

    def __init__(self, inputs: np.ndarray, values: np.ndarray, start: np.ndarray | None = None) -> None:
        self.inputs, self.middle, self.unit = inputs, values.mean(), max(values.std(), 1e-9)
        target, (count, width) = (values - self.middle) / self.unit, inputs.shape

        def loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
            noise, smooth = math.exp(2 * theta[-1]), nearness(inputs, inputs, theta)
            factor = cholesky(smooth + (noise + 1e-6) * np.eye(count), lower=True)
            solved = cho_solve((factor, True), target)
            inner = cho_solve((factor, True), np.eye(count)) - np.outer(solved, solved)
            product, away = inner * smooth, theta[:width] - 0.5
            gaps = np.square(inputs).T @ product.sum(axis=1) - np.einsum("id,id->d", inputs, product @ inputs)  # half the sum of product x squared distance
            value = 0.5 * target @ solved + np.log(np.diagonal(factor)).sum() + 0.5 * away @ away  # a coordinate says little unless the values say otherwise
            return value, np.array([*(np.exp(-2 * theta[:width]) * gaps + away), product.sum(), noise * np.trace(inner)])

        begin = np.concatenate([np.full(width, 0.5), [0.0, -0.5]]) if start is None else start
        self.theta = minimize(loss, begin, jac=True, method="L-BFGS-B", bounds=[(-2.5, 4)] * width + [(-3, 3), (-4, 1)], options={"maxiter": 40 if start is None else 10}).x
        self.factor = cholesky(nearness(inputs, inputs, self.theta) + (math.exp(2 * self.theta[-1]) + 1e-6) * np.eye(count), lower=True)
        self.solved = cho_solve((self.factor, True), target)

    def __call__(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The mean at ``points`` and its standard error."""
        across = nearness(points, self.inputs, self.theta)
        inside = solve_triangular(self.factor, across.T, lower=True)
        variance = np.maximum(math.exp(2 * self.theta[-2]) - np.square(inside).sum(axis=0), 0)
        return self.middle + self.unit * across @ self.solved, self.unit * np.sqrt(variance)


def next_points(points: np.ndarray, surface: Surface, rng: np.random.Generator, count: int) -> list[np.ndarray]:
    """Where to look next: each the best of many by the surface's mean plus a random number of its standard errors. Half of the many
    are drawn at random, half are the best points so far with some knobs moved."""
    ranked = points[np.argsort(-surface(np.array([coordinates(setting(point)) for point in points]))[0])[:30]]
    moved = ranked[rng.integers(ranked.shape[0], size=TRIED // 2)]
    moved = np.where(rng.random(moved.shape) < 0.4, np.clip(moved + 0.15 * rng.standard_normal(moved.shape), 0, 1 - 1e-9), moved)
    tried = np.concatenate([moved, rng.random((TRIED // 2, points.shape[1]))])
    mean, error = surface(np.array([coordinates(setting(point)) for point in tried]))
    return [tried[np.argmax(mean + abs(rng.standard_normal()) * error)] if rng.random() > RANDOM_SHARE else at_random(rng) for _ in range(count)]


# The runs.


def read(path: Path) -> list[dict]:
    """The studies in a file, without a last line that another run is still writing."""
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text[: text.rfind("\n") + 1].splitlines()]


class Runner:
    """Studies side by side, each in a process and on processors of its own, their lines added to one file."""

    def __init__(self, out: Path, engines: Mapping[str, str], workers: int, threads: int, limit: int, ladder: bool = False) -> None:
        self.out, self.engines, self.workers, self.threads, self.limit, self.ladder = out, engines, workers, threads, limit, ladder
        processors, self.free = sorted(os.sched_getaffinity(0)), Queue()
        for worker in range(workers):
            self.free.put(processors[worker * threads : (worker + 1) * threads])
        self.environment = os.environ | {name: str(threads) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")}
        self.about, self.lock = {name: value for name, value in drivers.provenance().items() if name != "commit"} | {"cores": threads}, threading.Lock()

    def __call__(self, knobs: Knobs, seed: int, more: Mapping[str, object], keep: bool = True, others: Mapping[str, list] | None = None) -> None:
        mine = self.free.get()
        try:
            task = json.dumps({"knobs": knobs, "seed": seed, "engines": dict(self.engines), "threads": self.threads, "limit": self.limit, "ladder": self.ladder, "others": others})
            command = [sys.executable, "-m", "benchmarks.hunt", "one", task]
            ended = subprocess.run(command, capture_output=True, text=True, env=self.environment, preexec_fn=lambda: os.sched_setaffinity(0, mine))
        finally:
            self.free.put(mine)
        lines = ended.stdout.splitlines()
        if ended.returncode or not lines:
            print("no result:", dict(more), seed, *ended.stderr.splitlines()[-3:], flush=True)
            return
        row = json.loads(lines[-1])
        if keep:
            with self.lock, self.out.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(dict(more) | row | self.about) + "\n")
        told = {name: [round(fit["r2"], 3) for fit in row[name]] for name in RIVALS} | {name: ["no end" if not scored(fit) else "failed" if fit["converged"] == "failed" else round(fit["r2"], 3) for fit in fits] for name, fits in row["engines"].items()}
        print(*[f"{name} {value}" for name, value in more.items() if name != "point"], seed, told, f"{sum(fit.get('seconds', 0) for fits in row['engines'].values() for fit in fits):.0f} s", flush=True)

    def warm(self) -> None:
        """Every engine compiles its loops once, so that no fit's time holds that."""
        self(MIDDLE | {"people": 1_000, "records": 500}, 1, {"first": "to compile"}, keep=False)


def search(folder: Path, goal: str, number: int, minutes: float, runner: Runner) -> None:
    """Studies until the time is over. Every search on ``folder`` learns from the rows of all, unless its ``goal`` is ``RANDOM``."""
    end, rng, begun, theta = time.monotonic() + 60 * minutes, np.random.default_rng([drivers.SEED, number]), 0, None
    runner.warm()
    with ThreadPoolExecutor(runner.workers) as pool:
        waiting: list = []
        while time.monotonic() < end:
            rows = [row for path in sorted(folder.glob("search.*.jsonl")) for row in read(path)]
            if goal == RANDOM or len(rows) < RANDOM_FIRST:
                points = [at_random(rng) for _ in range(2 * runner.workers)]
            else:
                known = np.array([row["point"] for row in rows])
                surface = Surface(np.array([coordinates(row["knobs"]) for row in rows]), np.array([aim(row, goal) for row in rows]), theta)
                theta = surface.theta
                points = next_points(known, surface, rng, 2 * runner.workers)
            for point in points:
                waiting.append(pool.submit(runner, setting(point), SEARCH_SEEDS + 100_000 * number + begun, {"aim": goal, "point": point.tolist()}))
                begun += 1
            while sum(not task.done() for task in waiting) > runner.workers and time.monotonic() < end:
                time.sleep(5)
        for task in waiting:
            task.cancel()


def confirm(names: Sequence[str], seeds: range, minutes: float, runner: Runner, moved: Mapping[str, float]) -> None:
    """Every setting on every seed. A setting's name stands in ``SETTINGS``."""
    end = time.monotonic() + 60 * minutes
    runner.warm()

    def fit(task: tuple[int, str]) -> None:
        if time.monotonic() < end:
            runner(MIDDLE | SETTINGS[task[1]] | moved, CONFIRM_SEEDS + task[0], {"setting": " ".join([task[1], *[f"{name}={value:g}" for name, value in moved.items()]])})

    with ThreadPoolExecutor(runner.workers) as pool:
        list(pool.map(fit, [(seed, name) for seed in seeds for name in names]))


# The tables.


def strength(knobs: Knobs) -> float:
    """People x heritability / records, on the scale of zeros and ones for a yes/no trait (Dempster and Lerner 1950). A study of 100,000
    people and a million records has .02 at a heritability of .2, and the largest today, of height, about .5."""
    cases, factor = knobs["cases"], 1.0
    if cases:
        normal = NormalDist()
        factor = normal.pdf(normal.inv_cdf(cases)) ** 2 / (cases * (1 - cases))
    return knobs["people"] * knobs["heritability"] * factor / knobs["records"]


FITS = ("setting", "engine", "seed", "trait", *KNOBS, *MORE, "strength", *RIVALS, *(f"{name}_slope" for name in RIVALS), "best_possible", "exact_under_learned", "r2", "slope", "silent", "converged", "open_gain", "best_other", "seconds", *profile_log.ROW, "peak_gb", "cores", "python", "processor", "note")
SUMMARY = ("setting", "engine", "studies", "no_end", "strength", *RIVALS, "best_possible", "exact_under_learned", "svpgs", "rival", "loss", "se", "lost", "change", "change_se", "slope", "silent", "failed", "converged", "median_seconds")


def rows_of(study: Mapping) -> Iterable[dict[str, object]]:
    """The rows of one line of ``confirm``: one for each engine and trait."""
    shared = study["knobs"] | {name: study[name] for name in ("setting", "seed", "cores", "python", "processor")} | {"strength": strength(study["knobs"])}
    for name, fits in study["engines"].items():
        for trait, fit in enumerate(fits):
            others = {other: study[other][trait] for other in RIVALS if other in study}
            yield shared | {other: score["r2"] for other, score in others.items()} | {f"{other}_slope": score["slope"] for other, score in others.items()} | {
                "engine": name, "trait": trait, "best_possible": study["best"] and study["best"][trait]["r2"], "exact_under_learned": fit.get("exact_under_learned", {}).get("r2"), **{column: fit.get(column) for column in ("r2", "slope", "converged", "open_gain", "best_other", "seconds", "peak_gb")}, **fit.get("log", {}), "silent": "yes" if silent(fit) else "no",
                "note": "; ".join(filter(None, [fit.get("why"), *(fit["refusals"] if fit.get("converged") == "failed" else []), *(f"{other} gives no score" for other in others if "why" in others[other])])),
            } | ({} if scored(fit) else {"r2": None, "slope": None, "silent": None})


def tables(folder: Path) -> dict[str, str]:
    """``summary.tsv``: the package's loss of r2 against the rival with the highest mean in each setting, and its ``change`` against the first
    engine. A study's traits are averaged first, and the standard errors are over studies. A study in which the engine reached no end
    counts in ``no_end`` and nowhere else."""
    groups: dict[str, dict[str, dict[str, list[Mapping[str, str]]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in read_table(folder / "fits.tsv", FITS):
        groups[row["setting"]][row["engine"]][row["seed"]].append(row)
    table = []
    for name, engines in groups.items():
        scores = {of: {seed: fmean(float(row["r2"]) for row in study) for seed, study in studies.items() if all(row["r2"] for row in study)} for of, studies in engines.items()}
        first = next(iter(scores.values()))
        for of, studies in engines.items():
            own, some = scores[of], next(iter(studies.values()))[0]
            line = {"setting": name, "engine": of, "studies": len(studies), "no_end": len(studies) - len(own), "strength": float(some["strength"])}
            table.append(line)
            if not own:
                continue
            rows = [row for seed in own for row in studies[seed]]
            means = {method: [fmean(float(row[method]) for row in studies[seed]) for seed in own] for method in RIVALS if all(row[method] for row in rows)}
            rival_name = max(means, key=lambda method: fmean(means[method]))
            lost = [other - score for other, score in zip(means[rival_name], own.values())]
            change = [own[seed] - first[seed] for seed in own if seed in first] if own is not first else []
            slopes = [float(row["slope"]) for row in rows if row["slope"]]
            line |= {method: fmean(values) for method, values in means.items()} | {column: fmean(float(row[column]) for row in rows) for column in ("best_possible", "exact_under_learned") if all(row[column] for row in rows)} | {
                "svpgs": fmean(own.values()), "rival": rival_name, "loss": fmean(lost), "se": error_of(lost), "lost": sum(value > 0 for value in lost), "change": fmean(change) if change else None, "change_se": error_of(change),
                "slope": median(slopes) if slopes else None, "silent": fmean(row["silent"] == "yes" for row in rows), "failed": fmean(row["converged"] == "failed" for row in rows),
                "converged": fmean(row["converged"] == "yes" for row in rows), "median_seconds": median(float(row["seconds"]) for row in rows),
            }
    return {"summary.tsv": table_text(SUMMARY, table)} if table else {}


def error_of(values: Sequence[float]) -> float | None:
    """The standard error of the mean."""
    return stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("search", "confirm"):
        command = commands.add_parser(name)
        command.add_argument("folder", type=Path)
        command.add_argument("--engines", nargs="+", default=["main=."], metavar="NAME=CHECKOUT", help="the first is the one that the search plays against")
        command.add_argument("--number", type=int, default=0, help="of this run among those on the same folder")
        command.add_argument("--minutes", type=float, default=110, help="after which no study is begun")
        command.add_argument("--workers", type=int, default=1)
        command.add_argument("--threads", type=int, default=2, help="processors for each study")
        command.add_argument("--limit", type=int, default=LIMIT, help="seconds for each fit")
    commands.choices["search"].add_argument("--for", dest="goal", choices=[*AIMS, CHANGE, RANDOM], default="loss", help=f"{CHANGE}: where the last of two engines loses against the first; {RANDOM}: nowhere, every study is drawn at random")
    commands.choices["confirm"].add_argument("--settings", nargs="+", default=list(SETTINGS), choices=SETTINGS)
    commands.choices["confirm"].add_argument("--seeds", type=int, nargs=2, default=(0, 8), metavar=("FIRST", "END"))
    commands.choices["confirm"].add_argument("--ladder", action="store_true", help="also the best possible score, and the exact posterior under what each fit learned")
    commands.choices["confirm"].add_argument("--move", type=lambda text: (text.split("=")[0], float(text.split("=")[1])), action="append", default=[], metavar="KNOB=VALUE")
    made = commands.add_parser("fits")
    made.add_argument("folder", type=Path)
    made.add_argument("lines", type=Path, nargs="+")
    commands.add_parser("one").add_argument("task", type=json.loads)
    commands.add_parser("engine").add_argument("study", type=Path)
    commands.choices["engine"].add_argument("--limit", type=int, default=LIMIT)
    commands.choices["engine"].add_argument("--ladder", action="store_true")
    arguments = parser.parse_args()
    if arguments.command == "one":
        print(json.dumps(one(**arguments.task)))
    elif arguments.command == "engine":
        engine(arguments.study, arguments.limit, arguments.ladder)
    elif arguments.command == "fits":
        studies = sorted((study for path in arguments.lines for study in read(path)), key=lambda study: (study["setting"], study["seed"]))
        (arguments.folder / "fits.tsv").write_text(table_text(FITS, (row for study in studies for row in rows_of(study))), encoding="utf-8")
    else:
        runner = Runner(arguments.folder / f"{arguments.command}.{arguments.number}.jsonl", dict(pair.split("=", 1) for pair in arguments.engines), arguments.workers, arguments.threads, arguments.limit, getattr(arguments, "ladder", False))
        if arguments.command == "search":
            search(arguments.folder, arguments.goal, arguments.number, arguments.minutes, runner)
        else:
            confirm(arguments.settings, range(*arguments.seeds), arguments.minutes, runner, dict(arguments.move))


if __name__ == "__main__":
    main()
