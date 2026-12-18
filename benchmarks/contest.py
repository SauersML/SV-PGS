"""The contest: SV-PGS and other methods on the people and traits of ``benchmarks/prior_study``, over seeds.

    python -m benchmarks.contest prepare --source <prior_study cohort> --training 10000 --out COHORT
    python -m benchmarks.contest fit --cohort COHORT --out RESULTS --methods gmrm megaprs --traits 'sparse_h0.05_s*' --workers 8
    python -m benchmarks.contest table --cohort COHORT --out RESULTS --traits '*_s[0-4]'
    python -m benchmarks.contest rows --cohort COHORT COHORT.no_svs --out RESULTS --traits '*_s[0-4]' > fits.tsv

``prepare`` gives the simulated people, records and traits the form every method of ``benchmarks/methods.py`` reads, and
``COHORT.small`` the same without structural variants and repeats, ``COHORT.no_svs`` without the structural variants only. ``CONTEST.md`` says how the cohorts of measured
gene expression are made. ``fit`` keeps each method's scores, seconds and memory, and skips what it finds in RESULTS; a method
that fails is recorded as such, and SV-PGS's whole log stays beside its result. ``table`` computes every measure from the scores, so that all fits have the same. It gives, over all scenarios of one heritability, each method's paired difference
from the first and what structural variants and repeats add to it, with 95% intervals, and then every scenario.

The main measure, fixed before any comparison, is ``genetic_r2``: the squared correlation of the score with the true
genetic value in people no method saw, both beyond the covariates. It is the share a method reaches of what the true
effects would explain. ``CONTEST.md`` holds the rest of the plan.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatch
from functools import partial
from itertools import chain, product
from pathlib import Path
from queue import SimpleQueue

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student

from benchmarks import compare_commits, judge, methods, profile_log
from benchmarks.machine import processor
from benchmarks.prior_study.traits import CONTEST, FEW_CASES, OPEN_SEEDS

SV_NAMES = {"deletion": "sv_deletion", "duplication": "sv_duplication", "inversion": "sv_inversion", "insertion_mei": "sv_insertion", "insertion": "sv_other_insertion"}
ANNOTATIONS = ("in_exon", "in_gene", "log_tss_distance", "noise_smooth", "noise_normal", "noise_common", "noise_rare")
NOTHING_TO_FIND = "null_"  # the study's traits without a genetic value, on which accuracy has no meaning
TOOLS = {"svpgs": "SV-PGS", "ridge": "this repository", "logistic_ridge": "this repository", "gblup": "this repository", "ldpred2": "bigsnpr 1.12.21", "lasso": "bigstatsr 1.6.2", "sbayesrc": "SBayesRC 0.2.6", "sbayesrc_plain": "SBayesRC 0.2.6",
         "gmrm": "GMRM f561d2c4", "bayesr": "GMRM f561d2c4", "gvamp": "gVAMP 44117e98", "prscs": "PRS-CS fbc9ec01", "elastic": "LDAK 7.01", "megaprs": "LDAK 7.01", "megaprs_annotated": "LDAK 7.01"}
"""The program behind each method, at the version that ``r_environment.sh`` or ``rivals_environment.sh`` installs."""
COLUMNS = ("scenario", "heritability", "seed", "trained", "people", "records", "variants", "method", "scored", "r2", "slope", "converged", "seconds", "peak_gb", "cores", "commit", "tool", "python",
           "processor", "note", "tested", "trait_r2_of_all", "auc", "learned_variance", "true_variance", "cases", "log_loss", "expected_auc", "expected_log_loss", "expected_slope", "log_loss_saved", "score_size",
           "true_slope", "in_interval", "open_gain", "best_other", *profile_log.ROW)
"""Of a file with one row for each fit. ``r2`` is that of the true genetic value, ``trait_r2_of_all`` the share of the
outcome's whole variance that the score explains beyond the covariates. The
variances are those of the genetic value in the test people: what a quantitative fit of SV-PGS expects, and the true one.
``cases`` are the training people's. The expected
ones are against each person's true risk, and ``log_loss_saved`` is what the score takes off the log loss of the covariates
alone. ``score_size`` is the score's standard deviation beyond the covariates over that of the true genetic value.
``true_slope`` is a measured trait's slope of the true genetic value on the score, both beyond the covariates; ``slope`` is that of the outcome.
``in_interval`` is the share of the test people whose true genetic value, for a yes/no trait their true log odds, lies in the 90%
interval of their score, both beyond the covariates; empty where a fit gives no variances. The columns
after it are SV-PGS's own alone (``profile_log``); a fit stopped at the time limit has those that its log gives."""
MEASURES = ("genetic_r2", "r2", "auc", "calibration_slope", "seconds", "peak_gb")
"""What the table shows: four for accuracy, then the fit's own."""
RECORDS = {"": ("all", 4), ".small": ("without SVs and repeats", 2), ".no_svs": ("without SVs", 3)}
"""The cohorts of the same people: what their folder's name ends in, what the table calls them, and the study's first class that they lack."""


def records_of(variants: Mapping[str, np.ndarray], table: Mapping[str, np.ndarray], chromosome: int | np.ndarray, quality: np.ndarray,
               annotations: tuple[str, ...] = ANNOTATIONS) -> dict[str, np.ndarray]:
    """The study's fields of the records, by the names the methods read. A structural variant's class says that it is one."""
    names = np.where(variants["cls"] == 3, [SV_NAMES.get(name, "sv_complex") for name in table["class_names"]], table["class_names"])
    class_names, kind = np.unique(names, return_inverse=True)
    return {
        "chromosome": np.full(kind.size, chromosome), "position": variants["pos"], "centimorgans": variants["cm"], "kind": kind, "ref_length": variants["ref_len"], "alt_length": variants["alt_len"],
        "sv_length": table["sv_length"], "quality": quality, **{name: table[name] for name in annotations}, "class_names": class_names, "annotation_names": np.array(annotations),
    }


def write_cohort(folder: Path, codes_of: Callable[[np.ndarray], np.ndarray], rows: np.ndarray, records: dict[str, np.ndarray], classes: np.ndarray,
                 covariates: np.ndarray, covariate_names: list[str], training: int, traits: dict[str, np.ndarray], endings: Iterable[str] = RECORDS) -> None:
    """The records ``rows`` as ``folder``, and beside it a cohort for each other set of ``RECORDS`` in ``endings``. The training people come first."""
    people = covariates.shape[0]
    for target, chosen in ((folder.with_name(folder.name + ending), rows[classes[rows] < lacking]) for ending, (_, lacking) in ((ending, RECORDS[ending]) for ending in endings)):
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
            if "risk" in truth:
                traits[f"genetic_risk_{folder.name}"] = truth["risk"][people]
    write_cohort(out, lambda rows: np.asarray(observed[rows])[:, people], np.arange(observed.shape[0]), records_of(variants, table, 22, quality), variants["cls"],
                 covariates[people], ["sex", "age", "batch", *[f"pc{k + 1}" for k in range(components.shape[1])]], training, traits)


def score_on_the_log_odds(covariates: np.ndarray, scores: Mapping[str, np.ndarray]) -> np.ndarray:
    """The genetic score beyond the covariates at the size it has in the predicted log odds; zero where there is none."""
    score = judge.score_beyond(covariates, scores["genetic_mean"])
    if not score.any():
        return score
    predicted = np.log(scores["predictive_mean"]) - np.log1p(-scores["predictive_mean"])
    return score * (judge.beyond(covariates, predicted) @ score / (score @ score))


def slope_of_the_log_odds(covariates: np.ndarray, score: np.ndarray, outcome: np.ndarray) -> float:
    """The slope of the log odds of a yes/no outcome, or of the true risks, on a score, with the covariates beside it. The
    slope on the whole prediction would be mostly that of the covariates, which say more than most scores."""
    design = np.column_stack([methods.covariate_basis(covariates), score])
    return float(methods.logistic_mode(design, outcome, None, 0.0, np.zeros(design.shape[1]), np.zeros(outcome.size))[0][-1])


def in_interval(true: np.ndarray, score: np.ndarray, variance: np.ndarray) -> float:
    """The share of people whose true value lies in the interval around their score that should hold it for ``compare_commits.INTERVAL`` of them."""
    return float((np.abs(true - score) <= norm.ppf(0.5 + compare_commits.INTERVAL / 2) * np.sqrt(variance)).mean())


def expected_auc(values: np.ndarray, risk: np.ndarray) -> float:
    """The AUC of ``values`` on average over the cases that people with these true risks could have become."""
    values, place = np.unique(values, return_inverse=True)
    cases, controls = (np.bincount(place, weights, minlength=values.size) for weights in (risk, 1 - risk))
    return float(cases @ (np.cumsum(controls) - controls / 2) / (cases.sum() * controls.sum()))


def expected_log_loss(log_odds: np.ndarray, risk: np.ndarray) -> float:
    return float((np.logaddexp(0, log_odds) - risk * log_odds).mean())


def against_the_risk(risk: np.ndarray, covariates: np.ndarray, scores: Mapping[str, np.ndarray], alone: np.ndarray) -> dict[str, float]:
    """What a yes/no trait's AUC, log loss and slope would be on average over the cases that people with these true risks
    could have become; with few cases the drawn ones say little. The slope is that of the genetic score on the log odds.
    ``alone`` are the log odds from the covariates only: what the score saves is counted from there."""
    score = judge.score_beyond(covariates, scores["genetic_mean"])
    found = {"expected_auc": expected_auc(score, risk)}
    if "predictive_mean" in scores:
        predicted, true = (np.log(mean) - np.log1p(-mean) for mean in (scores["predictive_mean"], risk))
        beyond = score_on_the_log_odds(covariates, scores)
        lost = expected_log_loss(predicted, risk)
        found |= {"expected_log_loss": lost, "log_loss_saved": expected_log_loss(alone, risk) - lost, "score_size": float(beyond.std() / judge.beyond(covariates, true).std())}
        if "genetic_variance" in scores:
            found["in_interval"] = in_interval(judge.beyond(covariates, true), score, scores["genetic_variance"])
        if beyond.any():
            found["expected_slope"] = slope_of_the_log_odds(covariates, beyond, risk)
    return found


def measures(cohort: Path, result: Path) -> dict[str, float]:
    """How accurate a finished fit's scores are. These numbers are not stored."""
    trait = result.parent.name
    with np.load(result.with_suffix(".npz")) as stored, np.load(cohort / "traits.npz") as traits, np.load(cohort / "people.npz") as people:
        scores = dict(stored)
        if "predictive_mean" in scores and compare_commits.kind_of(traits[trait]) == "binary":  # a chance that was rounded to 0 or 1 has no log odds; the next number has
            scores["predictive_mean"] = np.clip(scores["predictive_mean"], np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
        found = compare_commits.evaluate(cohort, trait, scores)
        kind, outcome, genetic, covariates = compare_commits.trait_of(cohort, trait)
        if kind == "quantitative":  # the contest's ``r2`` (CONTEST.md) has always been a share of the outcome's whole variance
            found["r2"] = found.pop("trait_r2") * float(judge.beyond(covariates, outcome).var() / outcome.var())
        if kind == "binary" and found.pop("calibration_slope", None) is not None and (score := score_on_the_log_odds(covariates, scores)).any():
            found["calibration_slope"] = slope_of_the_log_odds(covariates, score, outcome)
        if (known := f"genetic_risk_{trait}") in traits:
            training = people["training"]
            alone = methods.covariates_alone(people["covariates"][training], traits[trait][training])
            found |= against_the_risk(traits[known][~training], covariates, scores, alone[0] + covariates @ alone[1:])
        if kind == "quantitative" and genetic is not None:
            score, true = judge.score_beyond(covariates, scores["genetic_mean"]), judge.beyond(covariates, genetic)
            found["score_size"] = float(score.std() / true.std())
            if score.any():
                found["true_slope"] = judge.accuracy(true, score)[1]
            if "genetic_variance" in scores:  # expected over the posterior: the scores' own variance and what each person's score leaves open
                found |= {"learned_variance": float(scores["genetic_mean"].var() + scores["genetic_variance"].mean()), "true_variance": float(genetic.var()),
                          "in_interval": in_interval(true, score, scores["genetic_variance"])}
    if result.stem in methods.WITHOUT_SCALE:
        for name in ("calibration_slope", "score_size", "true_slope"):
            found.pop(name, None)
    return found


def finished(cohort: Path, result: Path) -> dict:
    """What a fit's file says and how accurate its scores are. Older files hold numbers for accuracy too; they are dropped."""
    run = json.loads(result.read_text())
    if "failed" in run:
        return run
    with compare_commits.said(f"trait {result.parent.name} of {cohort.name}, {result.stem}"):
        return {key: value for key, value in run.items() if key not in MEASURES[:4]} | measures(cohort, result)


def put(path: Path, write: Callable[[Path], object]) -> None:
    """The file appears whole or not at all, also when two jobs fit the same trait at once."""
    with tempfile.TemporaryDirectory(prefix="partial.", dir=path.parent) as own:
        write(Path(own) / path.name)
        os.replace(Path(own) / path.name, path)


def fit_one(cohort: Path, name: str, trait: str, limit: float | None, commit: compare_commits.Commit | None, out: Path, unread: bool = False) -> None:
    target, cores = out / cohort.name / trait / f"{name}.json", len(os.sched_getaffinity(0))
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    result, found = {"commit": commit.sha if commit else compare_commits.git("rev-parse", "HEAD"), "cores": cores, "limit": limit,
                     "python": commit.python_version if commit else platform.python_version(), "processor": processor()}, {}
    with tempfile.TemporaryDirectory(prefix="contest.", ignore_cleanup_errors=True) as scratch:
        try:
            measured, scores = methods.svpgs(commit, trait, cohort, Path(scratch), limit) if commit else methods.run_method(name, trait, cohort, Path(scratch), cores, limit)
        except (RuntimeError, ValueError) as error:
            result["failed"] = str(error)
        else:
            put(target.with_suffix(".npz"), lambda path: np.savez(path, **scores))
            result, found = result | measured, {} if unread else measures(cohort, target)
        for log in Path(scratch).glob("work.*/fit.log"):
            result |= profile_log.row(log.read_text())
            put(target.with_suffix(".log"), partial(shutil.copy, log))
        for model in Path(scratch).glob("work.*/model/arrays.npz"):  # what the fit learned: without it nobody can tell afterwards whether its law or its means were off
            put(target.with_suffix(".model.npz"), partial(shutil.copy, model))
    put(target, lambda path: path.write_text(json.dumps(result, indent=1)))
    print(f"{cohort.name} {trait} {name}: " + (result["failed"][-600:] if "failed" in result else ", ".join(f"{key} {value:.4f}" for key in MEASURES if (value := {**result, **found}.get(key)) is not None)), flush=True)


def fit(cohorts: list[Path], names: list[str], patterns: list[str], workers: int, limit: float | None, commit: str, out: Path, final: bool = False, unread: bool = False) -> None:
    """Every method on every trait that matches a pattern, ``workers`` fits at a time, each on its own cores. The traits
    of the final comparison are fitted only when ``final`` says so. ``unread`` keeps the scores in their files and calculates no accuracy."""
    chosen, kinds = [], set()
    for cohort in cohorts:
        with np.load(cohort / "traits.npz") as traits:
            for name in traits.files:
                if not name.startswith("genetic") and any(fnmatch(name, pattern) for pattern in patterns):
                    kinds.add(kind := compare_commits.kind_of(traits[name]))
                    chosen += [(cohort, name, method) for method in names if kind == "binary" or method not in methods.YES_NO_ONLY]
    if not chosen:
        raise SystemExit(f"no trait matches {' '.join(patterns)}")
    if not final and (kept := {name for _, name, _ in chosen if name.rpartition("_h")[0] in (*CONTEST, *FEW_CASES) and int(name.rpartition("_s")[2]) not in OPEN_SEEDS}):
        raise SystemExit(f"{len(kept)} of these traits belong to the final comparison (CONTEST.md) and need --final")
    places: SimpleQueue[set[int]] = SimpleQueue()
    for part in np.array_split(sorted(os.sched_getaffinity(0)), workers):
        places.put(set(part.tolist()))
    with tempfile.TemporaryDirectory(prefix="svpgs.", ignore_cleanup_errors=True) as scratch:
        ours = None
        if "svpgs" in names:  # its first fits compile the kernels; their time is printed and not counted
            ours = compare_commits.Commit(commit, Path(scratch))
            ours.environment["OPENBLAS_NUM_THREADS"] = "1"  # its own threads and BLAS's together make a small fit several times slower
            # In a process of its own: a fit's measured peak starts from this process's.
            subprocess.run([sys.executable, "-m", "benchmarks.simulate", "tiny", "0", str(Path(scratch) / "tiny")], check=True, cwd=compare_commits.REPOSITORY)
            for trait in sorted(kinds):
                seconds = methods.svpgs(ours, trait, Path(scratch) / "tiny", Path(scratch), limit)[0]["seconds"]
                print(f"svpgs {ours.sha}: a first fit of a tiny {trait} trait, kernels compiled, took {seconds:.0f} s", flush=True)
        with ThreadPoolExecutor(workers, initializer=lambda: os.sched_setaffinity(0, places.get())) as pool:  # Linux sets it for the thread and what it starts
            list(pool.map(lambda task: fit_one(task[0], task[2], task[1], limit, ours if task[2] == "svpgs" else None, out, unread), chosen))
    failed = [f"{method} on {trait}" for cohort, trait, method in chosen if "failed" in json.loads((out / cohort.name / trait / f"{method}.json").read_text())]
    print(f"{len(chosen) - len(failed)} of {len(chosen)} fits have a score" + (f"; these failed, and their files say why: {', '.join(failed)}" if failed else ""), flush=True)


PROPERLY = 0.8
"""The share of the traits on which a method needs a score that differs between people (CONTEST.md)."""
SIGNAL = 0.01
"""Ridge regression has found a signal where its score's ``genetic_r2`` is at least this (CONTEST.md)."""
NOTHING = 0.01
"""A score whose ``score_size`` is below this counts as none (CONTEST.md)."""
JUDGED = {"r2": ("r2", lambda value: value), "log loss": ("log_loss_saved", lambda value: value), "slope": ("expected_slope", lambda value: -abs(value - 1))}
"""The measures SV-PGS is judged by where they are known: the column, and what is larger the better the fit (CONTEST.md)."""
MARGIN = 0.1
"""SV-PGS has passed where, besides, the interval excludes a loss of this share of the best method's ``r2``, and of what it saves in log loss (CONTEST.md)."""


def pooled(differences: list[np.ndarray]) -> tuple[float, float]:
    """The mean over scenarios of the mean over seeds, and half its 95% interval (Welch and Satterthwaite's degrees of
    freedom), which is not a number where a scenario has one seed."""
    means, sizes = np.array([values.mean() for values in differences]), np.array([values.size for values in differences])
    if sizes.min() < 2:
        return means.mean(), np.nan
    errors = np.array([values.var(ddof=1) for values in differences]) / sizes
    return means.mean(), student.ppf(0.975, errors.sum() ** 2 / np.sum(errors**2 / (sizes - 1))) * np.sqrt(errors.sum()) / means.size if errors.any() else 0.0


def interval(differences: list[np.ndarray]) -> str:
    if not differences:
        return "-"
    mean, half = pooled(differences)
    return f"{mean:+.4f} " + ("(too few seeds)" if np.isnan(half) else f"({mean - half:+.4f} to {mean + half:+.4f})")


def table(cohorts: list[Path], out: Path, names: list[str], patterns: list[str]) -> str:
    """Over all scenarios of one heritability, each method's difference from the first and what structural variants and
    repeats add to it; then every scenario.

    The scenarios of one heritability are independent draws. The same scenario at another heritability is not: it has the
    same effects up to a factor and the same noise. A seed's difference is the mean over the cohorts in which both methods
    have a result, each cohort paired with itself. The differences are in ``genetic_r2`` where the genetic value is known."""
    runs: dict[tuple[str, str, str], dict[tuple[str, Path], dict]] = {}
    fits: dict[tuple[str, str], set[tuple[str, Path]]] = {}
    folders = sorted({next(cohort.with_name(cohort.name.removesuffix(ending)) for ending in (*filter(None, RECORDS), "") if cohort.name.endswith(ending)) for cohort in cohorts})
    for cohort, (ending, (kind, _)) in product(folders, RECORDS.items()):
        for path in sorted(path for path in (out / f"{cohort.name}{ending}").glob("*/*.json") if any(fnmatch(path.parent.name, pattern) for pattern in patterns)):
            scenario, seed = path.parent.name.rsplit("_s", 1)
            runs.setdefault((kind, scenario, path.stem), {})[seed, cohort] = finished(cohort.with_name(f"{cohort.name}{ending}"), path)
            fits.setdefault((kind, scenario), set()).add((seed, cohort))
    commits = {run["commit"] for (_, _, name), found in runs.items() if name == "svpgs" for run in found.values()}
    if len(commits) > 1:
        raise SystemExit(f"these results of SV-PGS come from {len(commits)} commits: {', '.join(sorted(commits))}")
    limits = {run.get("limit") for found in runs.values() for run in found.values()}
    if len(limits) > 1:
        raise SystemExit(f"these results have {len(limits)} time limits: {', '.join(sorted(map(str, limits)))}")
    scenarios, reference = sorted({scenario for _, scenario in fits}), names[0]
    measure = MEASURES[0] if any(MEASURES[0] in run for found in runs.values() for run in found.values()) else MEASURES[1]

    def differences(scenario: str, one: tuple[str, str], another: tuple[str, str]) -> dict[str, list[float]]:
        """By seed, one for each cohort; ``one`` and ``another`` are records and a method."""
        own, other = runs.get((one[0], scenario, one[1]), {}), runs.get((another[0], scenario, another[1]), {})
        pairs: dict[str, list[float]] = {}
        for (seed, cohort), run in own.items():
            if measure in run and measure in other.get((seed, cohort), {}):
                pairs.setdefault(seed, []).append(run[measure] - other[seed, cohort][measure])
        return pairs

    def unfinished(scenario: str, one: tuple[str, str]) -> bool:
        """Whether a method (records, name) lacks a result where any method was tried."""
        own = runs.get((one[0], scenario, one[1]), {})
        return any(measure not in own.get(place, {}) for place in fits.get((one[0], scenario), ()))

    def by_seed(pairs: dict[str, list[float]]) -> np.ndarray:
        return np.array([np.mean(values) for values in pairs.values()])

    levels: dict[str, list[str]] = {}
    for scenario in scenarios:
        levels.setdefault(scenario.rpartition("_h")[2] if "_h" in scenario else "-", []).append(scenario)
    lines = [f"| Heritability | Method | Less | Scenarios | Pairs of fits | Difference in {measure}, over these scenarios |", "|" + "---|" * 6]
    everything, *others = (kind for kind, _ in RECORDS.values())
    fewer = [kind for kind in others if any(tried == kind for tried, _ in fits)]
    compared = [((kind, name), (kind, reference)) for kind, name in product((everything, *fewer), names[1:])] + [((everything, name), (kind, name)) for kind, name in product(fewer, names)]
    for (level, members), (one, another) in product(levels.items(), compared):
        found = [pairs for scenario in members if (pairs := differences(scenario, one, another))]
        expected = sum(len(fits.get((one[0], scenario), set()) | fits.get((another[0], scenario), set())) for scenario in members)
        paired = sum(len(values) for pairs in found for values in pairs.values())
        lost = sum(any(unfinished(scenario, side) for side in (one, another) if side[1] == reference) for scenario in members)
        verdict = f"{reference} unfinished in {lost} of {len(members)} scenarios, counted as lost: no claim over all. " if lost else ""
        if one[1] != reference and any(unfinished(scenario, one) for scenario in members):
            verdict += f"Only on the fits that {one[1]} finished. "
        lines.append(f"| {level} | {one[1]}, {one[0]} | {another[1]}, {another[0]} | {len(found)} of {len(members)} | {paired} of {expected} | {verdict}{interval([by_seed(pairs) for pairs in found])} |")
    lines += ["", "| Scenario | Records | Method | Fits | " + " | ".join(MEASURES) + f" | median {measure} | {measure} less {reference}'s | by seed |", "|" + "---|" * (len(MEASURES) + 7)]
    for scenario, kind, name in product(scenarios, (everything, *fewer), names):
        found = runs.get((kind, scenario, name), {})
        good = [run for run in found.values() if "failed" not in run]
        cells = []
        for column in MEASURES:
            values = [run[column] for run in good if column in run]
            cells.append(("not known" if column == MEASURES[0] else "-") if not values else f"{np.mean(values):.4f}" + (f" ({len(values)} fits)" if len(values) < len(good) else ""))
        notes = f" ({len(found) - len(good)} failed)" if len(good) < len(found) else ""
        if constant := sum(run[measure] == 0 for run in good if measure in run):
            notes += f" ({constant} without a score)"
        if name == "svpgs":
            for answer, words in ((False, "did not converge"), (None, "without a record of convergence")):
                if number := sum(run.get("converged") is answer for run in good):
                    notes += f" ({number} {words})"
        pairs = differences(scenario, (kind, name), (kind, reference)) if name != reference else {}
        known = [run[measure] for run in good if measure in run]
        cells.append(f"{np.median(known):.4f}" if known else "-")
        single = ", ".join(f"{seed}: {np.mean(values):+.4f}" for seed, values in sorted(pairs.items(), key=lambda pair: int(pair[0])))
        lines.append(f"| {scenario} | {kind} | {name} | {len(good)}{notes} | " + " | ".join(cells if good else ["not run" if not found else "failed"] * len(cells)) + f" | {interval([by_seed(pairs)]) if pairs else '-'} | {single or '-'} |")
    lines += [f"\nNot run: every method {kind}." for kind in others if kind not in fewer]
    return "\n".join(lines)


def rows(cohorts: list[Path], out: Path, names: list[str], patterns: list[str]) -> str:
    """One row for each fit and nothing averaged, as in ``results/contest/fits.tsv``. What is not known is empty."""
    def cell(value: object) -> str:
        if value is None:
            return ""
        return ("no", "yes")[value] if isinstance(value, bool) else f"{value:.6g}" if isinstance(value, float) else str(value)

    lines = ["\t".join(COLUMNS)]
    for cohort in cohorts:
        variants = next((words for ending, (words, _) in RECORDS.items() if ending and cohort.name.endswith(ending)), RECORDS[""][0])
        training, records, traits = np.load(cohort / "people.npz")["training"], np.load(cohort / "codes.npy", mmap_mode="r").shape[0], np.load(cohort / "traits.npz")
        for path in sorted((out / cohort.name).glob("*/*.json")):
            if path.stem not in names or not any(fnmatch(path.parent.name, pattern) for pattern in patterns):
                continue
            run = finished(cohort, path)
            reason = run.get("failed", "").strip()
            outcome = traits[path.parent.name][training]
            name, _, seed = path.parent.name.rpartition("_s")
            scenario, _, heritability = name.rpartition("_h") if "_h" in name else (cohort.name, "", None)  # a gene's expression has its own cohort
            row = run | {"scenario": scenario, "heritability": heritability, "seed": seed, "trained": "all", "people": int(training.sum()), "records": records, "variants": variants,
                         "method": path.stem, "scored": "all", "r2": run.get("genetic_r2"), "slope": run.get("calibration_slope"), "tested": int((~training).sum()), "trait_r2_of_all": run.get("r2"),
                         "cases": int(outcome.sum()) if compare_commits.kind_of(outcome) == "binary" else None, "log_loss": -run["log_density"] if "log_density" in run and "auc" in run else None,
                         "tool": TOOLS.get(path.stem, "this repository"), "note": None if not reason else "stopped at the time limit" if "did not finish in" in reason else f"failed: {' '.join(reason.splitlines()[-1].split())}"}
            lines.append("\t".join(cell(row.get(column)) for column in COLUMNS))
    return "\n".join(lines)


def tables(folder: Path) -> dict[str, str]:
    """From the folder's ``fits.tsv``: SV-PGS against all other methods at once, for each scenario and heritability and for
    the case shares of ``FEW_CASES`` together, by the rules of CONTEST.md; and each method's ``r2`` less SV-PGS's over the
    ten scenarios of ``CONTEST`` together, where they are all there.

    ``verdicts.tsv`` has a row for each measure in ``JUDGED``. ``difference`` is how much better the other method is,
    ``loses_at_most`` the unfavourable end of all the intervals as a share of the best method's mean. What is over all
    measures or none stands in the row of ``r2``: the verdict, how often SV-PGS has no score (``NOTHING``)
    where ridge regression found a signal, and every method's fits without a score."""
    with (folder / "fits.tsv").open(newline="") as handle:
        fits = [row for row in csv.DictReader(handle, delimiter="\t") if row["variants"] == RECORDS[""][0]]
    cells = list(dict.fromkeys((row["scenario"], row["heritability"]) for row in fits if row["method"] == "svpgs"))
    fits = [row for row in fits if (row["scenario"], row["heritability"]) in cells]
    measured = {measure: {(row["method"], row["scenario"], row["heritability"], row["seed"]): float(row[column]) for row in fits if row.get(column)} for measure, (column, _) in JUDGED.items()}
    found = measured["r2"]
    scored = {(row["method"], row["scenario"], row["heritability"], row["seed"]) for row in fits if row["r2"] and float(row["r2"]) and not float(row.get("score_size") or 1) < NOTHING}
    tried = sorted({(row["scenario"], row["heritability"], row["seed"]) for row in fits})
    names = sorted({row["method"] for row in fits} - {"svpgs"})

    def gains(measure: str, name: str, members: list[tuple[str, str]]) -> np.ndarray:
        """For each seed how much better than SV-PGS the method is, averaged over the members, where both have a value in all of them."""
        values, good = measured[measure], JUDGED[measure][1]
        pairs = [[(values.get((name, *cell, seed)), values.get(("svpgs", *cell, seed))) for cell in members] for seed in sorted({place[2] for place in tried if place[:2] in members})]
        return np.array([np.mean([good(other) - good(ours) for other, ours in pair]) for pair in pairs if None not in chain.from_iterable(pair)])

    groups = {cell: [cell] for cell in cells}
    for scenario, level in cells:
        if scenario in FEW_CASES:
            groups.setdefault((f"{FEW_CASES[scenario][0]}_binary, all case shares", level), []).append((scenario, level))
    verdicts = ["scenario\theritability\tmeasure\ttraits\tbest_other\tits_mean\tsvpgs_mean\tdifference\tlow\thigh\tsvpgs_is\tloses_at_most\tverdict\tnothing_but_ridge_found\twithout_a_score\tdid_not_run_properly"]
    for label, members in groups.items():
        places = [place for place in tried if place[:2] in members]
        ran = sorted({row["method"] for row in fits if (row["scenario"], row["heritability"]) in members})
        without = {name: count for name in ran if (count := sum((name, *place) not in scored for place in places))}
        improper = [name for name in ran if name != "svpgs" and sum(bool(found.get((name, *place))) for place in places) < PROPERLY * len(places)]
        rows, words, near = [], [], []
        for measure, values in measured.items():
            gaps = {name: pooled([better]) for name in ran if name not in ("svpgs", *improper) and (better := gains(measure, name, members)).size and np.isfinite(better).all()}
            if measure != "r2" and not gaps:
                continue
            missing = measure != "slope" and not all(np.isfinite(values.get(("svpgs", *place), np.nan)) for place in places)  # a score that is the same for everyone has no slope
            behind = missing or any(mean > half for mean, half in gaps.values())
            words.append("behind" if behind else "ahead" if gaps and all(mean < -half for mean, half in gaps.values()) else "level")
            best, most = ["", "", "", "", "", ""], ""  # nobody to compare with
            if gaps:
                name, (mean, half) = max(gaps.items(), key=lambda gap: gap[1][0])
                means = [np.mean([values[method, *place] for place in places if (method, *place) in values] or [np.nan]) for method in (name, "svpgs")]
                best = [name, *(f"{value:.4f}" for value in means), f"{mean:+.4f}", f"{mean - half:+.4f}", f"{mean + half:+.4f}"]
                if measure != "slope":
                    worst = max(mean + half for mean, half in gaps.values())
                    most = f"{worst / means[0]:.0%}" if means[0] > 0 else ""
                    near.append(worst < MARGIN * means[0])
            rows.append([*label, measure, str(len(places)), *best, words[-1], most])
        nothing = sum(("svpgs", *place) not in scored and found.get(("ridge", *place), 0.0) >= SIGNAL for place in places)
        verdict = "failed" if "behind" in words else "passed" if near and all(near) else "open"
        rows[0] += [verdict, str(nothing), " ".join(f"{name}:{count}" for name, count in without.items()), " ".join(improper)]
        verdicts += ["\t".join([*row, *[""] * (16 - len(row))]) for row in rows]
    made = {"verdicts.tsv": "\n".join(verdicts) + "\n"}
    contest = [cell for cell in cells if cell[0] in CONTEST and cell[1] == "0.05"]
    if len(contest) < len(CONTEST):
        return made
    tried = [place for place in tried if place[:2] in contest]
    lost = [f"{scenario} {seed}" for scenario, level, seed in tried if ("svpgs", scenario, level, seed) not in found]
    lines = ["method\tless\tmeasure\tscenarios\tpairs\tof\tdifference\tlow\thigh\tnote"]
    for name in names:
        differences = [values for cell in contest if (values := gains("r2", name, [cell])).size]
        if not differences:
            continue
        mean, half = pooled(differences)
        without = sum((name, *place) not in found for place in tried)
        note = "; ".join([*([f"svpgs has no score for {', '.join(lost)}"] if lost else []), *([f"{name} has no score in {without} fits"] if without else [])])
        lines.append(f"{name}\tsvpgs\tr2\t{len(differences)}\t{sum(map(len, differences))}\t{len(tried)}\t{mean:+.4f}\t{mean - half:+.4f}\t{mean + half:+.4f}\t{note}")
    return made | {"pooled.tsv": "\n".join(lines) + "\n"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    step = steps.add_parser("prepare")
    step.add_argument("--source", type=Path, required=True)
    step.add_argument("--measurement", choices=("truth", "measured"), default="truth", help="true genotypes, or repeats and structural variants measured with error")
    step.add_argument("--training", type=int, required=True)
    step.add_argument("--seed", type=int, default=0)
    step.add_argument("--out", type=Path, required=True)
    for name in ("fit", "table", "rows"):
        step = steps.add_parser(name)
        step.add_argument("--cohort", type=Path, nargs="+", required=True)
        step.add_argument("--out", type=Path, required=True)
        step.add_argument("--methods", nargs="+", default=[*methods.METHODS, *methods.rivals()])
        step.add_argument("--traits", nargs="+", required=True, help="names or patterns, such as '*_h0.05_s[0-4]'; they say which seeds count")
        if name == "fit":
            step.add_argument("--commit", default="HEAD", help="the commit of SV-PGS to fit with")
            step.add_argument("--limit", type=float, required=True, help="seconds after which a fit is stopped and recorded as failed")
            step.add_argument("--final", action="store_true", help="fit the traits of the final comparison, once, after SV-PGS's commit is fixed")
            step.add_argument("--unread", action="store_true", help="store the scores and calculate no accuracy, for traits whose results nobody may see yet")
            step.add_argument("--workers", type=int, default=1, help="fits at a time; they share the cores out evenly")
    arguments = parser.parse_args()
    if arguments.step == "prepare":
        prepare(arguments.source, arguments.measurement, arguments.training, arguments.seed, arguments.out)
    elif arguments.step == "fit":
        fit(arguments.cohort, arguments.methods, arguments.traits, arguments.workers, arguments.limit, arguments.commit, arguments.out, arguments.final, arguments.unread)
    else:
        print({"table": table, "rows": rows}[arguments.step](arguments.cohort, arguments.out, arguments.methods, arguments.traits))


if __name__ == "__main__":
    main()
