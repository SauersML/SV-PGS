"""Why does a fit hold less of a medium-strong SV than the best score does? One thing at a time is made right, on the same traits.

``arms`` makes the fits: ``one_density`` learns its prior, ``oracle`` is given the true one.
``exact`` here replaces the other half, the approximate posterior, by Gibbs sampling of the same data:

- ``exact``: under the true prior. The best score there is. Where every effect is normal it is solved, not sampled.
- ``exact_under_ARM``: under the prior that this fit of ``arms`` ended with, and with its noise.
- ``exact_together`` and ``exact_by_class``: a share of records with an effect and a variance per allele are learned with the
  effects, for all records together or for the SVs and the others apart. ``exact_by_class_and_frequency`` knows also how the
  variance falls with the frequency. What is lost here, no better posterior and no better search gives back: there are too few SVs.
- ``exact_best_one_density``: under the best prior that has one density for all records, the average of their true ones. What is
  lost here, no learning in that family gives back.
- ``exact_evidence_one_density`` and ``exact_evidence_by_class``: under the densities with the highest exact evidence, one for all
  or one for the SVs and one for the others, there with the true fall of the variance with the frequency. The two chains start the search
  from the true densities and from a flat one, so where they agree the start doesn't matter.
- ``exact_under_one_density_best_start``: under the prior of that fit among ``STARTS`` that ended with the most evidence.

A yes/no trait takes only the scores under a fit's prior, which is in log odds as the fit is. The effects are sampled with
the likelihood's quadratic at each person's log odds under the first method's posterior mean (``log_odds_products``).

    python -m benchmarks.prior_study.arms fit --cohort <cohort> --arm one_density --train 10000 --scenarios sv_10_often \
        --heritabilities 0.05 --seeds 0 1 2 --out <fits>          (and with --arm oracle)
    python -m benchmarks.prior_study.medium_svs exact --cohort <cohort> --fits <fits> --traits sv_10_often_h0.05 --seeds 0 1 2
    python -m benchmarks.prior_study.medium_svs table --cohort <cohort> --fits <fits> --tagging <tagging.npz> --commit <the fits'> \
        --beside full <folder of the default prior's fits> <commit> --beside full_all_tried <the same, repaired> <commit> \
        --out benchmarks/results/medium_svs

``table`` writes ``fits.tsv``, a row for each fit, and ``svs.tsv``, a row for each causal SV with the part of it that each score
holds: of what the other records don't predict of the SV, in the held-out people. ``shares.tsv`` is made from these two (``tables``).
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy import linalg
from scipy.special import expit

from benchmarks.gibbs import highest_evidence, sample
from benchmarks.judge import accuracy_beyond
from benchmarks.machine import processor
from benchmarks.prior_study.arms import ALL, Cohort, cases_of, truth_of
from benchmarks.prior_study.ceiling import ALL_GIVEN, CAUSAL, linked, posterior_mean, read_trait
from benchmarks.prior_study.ceiling_tables import SETTLED, read, text
from benchmarks.prior_study.sv_gain import Trait, held_out_groups, pooled_ratio
from benchmarks.prior_study.tagging import SV, all_counts, products
from benchmarks.prior_study.traits import ALPHA

UNDER = "exact_under_"
LEARNING = ("exact_together", "exact_by_class", "exact_by_class_and_frequency")
FAMILIES = {"exact_best_one_density": (False, False), "exact_evidence_one_density": (False, True), "exact_evidence_by_class": (True, True)}
"""Whether the SVs have a density of their own, and whether the densities are learned."""
STEP, REACH, NOTHING = 0.25, 6.0, -40.0
"""The lattice of ``FAMILIES`` in log variance: its spacing, how far it goes past the true effects' variances on both sides, and where no effect lies below them."""
ROUND = 10
"""Sweeps between two steps of ``highest_evidence``."""
STARTS = ("one_density", "one_density_true_start", "one_density_sparse_start")
BEST_START = "one_density_best_start"
"""Not a fit of its own: the one of ``STARTS``, the same model begun at different places, that ended with the most evidence."""
START_STRENGTH = 10.0
"""``LEARNING`` starts from effects that explain so many times what the noise leaves of one, and holds this for as likely as two effects do."""
PILOT = 300
"""Sweeps of the chain that finds where the likelihood of a yes/no trait is made a quadratic."""
SEEN = 1e-14
"""A node with less than this mass in every class is left out of the sampling."""
FITS = ("scenario", "heritability", "seed", "trained", "people", "records", "variants", "method", "scored", "r2", "slope", "converged", "seconds", "peak_gb", "cores", "commit", "tool", "python",
        "processor", "note", "chains_differ_by", "untried")
OF_AN_SV = ("scenario", "heritability", "seed", "trained", "people", "record", "people_x_h2", "r2_from_snps", "weight")
FIT, BEST = "one_density", "exact"
PARTS = {
    "the true prior instead of the learned one": ("oracle", FIT),
    "the exact posterior under the learned prior": (f"{UNDER}{FIT}", FIT),
    "the SVs' own prior given, the rest learned": ("svs_given", FIT),
    "the exact posterior, the SVs' own prior given": (f"{UNDER}svs_given", FIT),
    "the exact posterior, learning SVs and others apart": ("exact_by_class", FIT),
    "the exact posterior, learning all together": ("exact_together", FIT),
    "every weight of the default prior tried before a fit may end": ("full_all_tried", "full"),
    "the same, and the SVs in a class of their own": ("full_sv_class", "full"),
    "the SVs in a class of their own, every weight tried in both": ("full_sv_class", "full_all_tried"),
    "one density, step (a): the family can't express the true prior": (BEST, "exact_best_one_density"),
    "one density, step (b): the data can't tell which member it is": ("exact_best_one_density", "exact_evidence_one_density"),
    "one density, step (c): the bound's maximum isn't the evidence's": ("exact_evidence_one_density", f"{UNDER}{BEST_START}"),
    "one density, step (d): the search ends before the bound's maximum": (f"{UNDER}{BEST_START}", f"{UNDER}{FIT}"),
    "SVs in their own class, step (b): the data can't tell which member it is": (BEST, "exact_evidence_by_class"),
    "SVs in their own class, steps (c) and (d): the bound and the search": ("exact_evidence_by_class", f"{UNDER}full_sv_class"),
}
"""What is made right, and the two scores whose difference it is. The steps (a) to (d) add up to what the learned prior loses
under the exact posterior; the family with the SVs in their own class holds the true prior, so it has no step (a)."""
STRENGTHS = {"below 3": (0.0, 3.0), "3 to 10": (3.0, 10.0), "10 to 30": (10.0, 30.0), "3 to 30": (3.0, 30.0), "30 and above": (30.0, np.inf)}


def under(prior: dict[str, np.ndarray], gram: np.ndarray, score: np.ndarray, sweeps: int, seed: int) -> np.ndarray:
    """The posterior mean of every effect per allele under a prior that a fit of ``arms`` has kept, from one chain. ``gram`` and
    ``score`` hold the prior's records only."""
    density, classes = prior["log_density"], prior["class_index"]
    seen = np.exp(density).max(axis=0) > SEEN
    variance = np.exp(prior["log_scale"][:, None] + prior["nodes"][None, seen]) / np.square(prior["deviation"])[:, None]
    return sample(gram, score, float(prior["noise"]), density[:, seen], classes, variance, sweeps, seed, chains=1, draws=1).mean[0]


def learning(method: str, gram: np.ndarray, structural: np.ndarray, frequency: np.ndarray, noise: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where a method of ``LEARNING`` starts (each record's share and variance), and its groups."""
    varies = np.diag(gram) > 0
    level = np.where(varies, np.exp(ALPHA * np.log(2.0 * frequency * (1.0 - frequency), where=varies, out=np.zeros(frequency.size))), 0.0) if method.endswith("frequency") else varies.astype(np.float64)
    level *= START_STRENGTH * noise / np.mean((level * np.diag(gram))[varies])
    return np.full(level.size, CAUSAL), level, structural.astype(np.int64) if "by_class" in method else np.zeros(level.size, dtype=np.int64)


def best_in_family(trait: dict[str, np.ndarray], varies: np.ndarray, structural: np.ndarray, frequency: np.ndarray, by_class: bool) -> dict[str, np.ndarray]:
    """The prior, as ``under`` takes it, whose densities are the averages of the records' true ones: of all densities a class
    can have, this one gives the true effects the highest expected log density."""
    classes = structural.astype(np.int64) if by_class else np.zeros(varies.size, dtype=np.int64)
    level = ALPHA * np.log(2.0 * frequency * (1.0 - frequency)) if by_class else np.zeros(varies.size)
    place = np.log(trait["variance"]) - level
    low, high = place[varies].min(), place[varies].max()
    nodes = np.concatenate([[low + NOTHING], np.arange(low - REACH, high + REACH + STEP, STEP)])
    density = np.zeros((classes.max() + 1, nodes.size))
    for index in range(len(density)):
        members = varies & (classes == index)
        causal, position = trait["causal"][members], (place[members] - nodes[1]) / STEP
        below = position.astype(np.int64)
        density[index, 0] = np.sum(1.0 - causal)
        np.add.at(density[index], 1 + below, causal * (1.0 - position + below))
        np.add.at(density[index], 2 + below, causal * (position - below))
        density[index] /= members.sum()
    return {"log_density": np.log(np.maximum(density, 1e-300)), "class_index": classes, "log_scale": level, "nodes": nodes, "deviation": np.ones(varies.size), "rows": np.arange(varies.size)}


def log_odds_products(counts: np.ndarray, covariates: np.ndarray, cases: np.ndarray, genetic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The records' products and their score for a yes/no trait whose residual variance is 1: the quadratic of its log odds
    model's likelihood at the people's ``genetic`` parts, each person with the weight p (1 - p) of their risk there. The
    covariates' effects are free in it, and the risks are those of the best ones beside ``genetic``."""
    effects = np.zeros(covariates.shape[1])
    for _step in range(100):
        risk = expit(covariates @ effects + genetic)
        weighted = covariates * (risk * (1.0 - risk))[:, None]
        change = np.linalg.solve(weighted.T @ covariates, covariates.T @ (cases - risk))
        effects += change
        if np.abs(covariates @ change).max() < 1e-10:
            break
    else:
        raise FloatingPointError("the covariates alone have no finite effects on the cases")
    root = np.sqrt(risk * (1.0 - risk))
    # The covariates' own part needs no place in the working response: the products are taken beyond them.
    gram, score = products(counts * root.astype(np.float32), (root * genetic + (cases - risk) / root)[None], covariates * root[:, None], nothing=1e-6)
    return gram, score[:, 0]


def normal_mean(gram: np.ndarray, score: np.ndarray, noise: float, variance: np.ndarray) -> np.ndarray:
    """The posterior mean where every effect is normal with its ``variance``: no sampling is needed."""
    root = np.sqrt(variance)
    system = gram * root[:, None] * root[None, :] / noise
    system[np.diag_indices(root.size)] += 1.0
    return root * linalg.solve(system, root * score / noise, assume_a="pos", overwrite_a=True, check_finite=False)


def fit_folder(fits: Path, arm: str, people: int, name: str) -> Path | None:
    """Where a fit of this trait is, if it has kept its prior; for ``BEST_START`` only when all of ``STARTS`` have, and a fit
    that ended without a finite evidence isn't chosen."""
    folders = [fits / f"{one}_truth_all_n{people}" / name for one in (STARTS if arm == BEST_START else (arm,))]
    if not all((folder / "prior.npz").exists() for folder in folders):
        return None
    if len(folders) == 1:
        return folders[0]
    ended = {folder: json.loads((folder / "result.json").read_text())["evidence"][-1:] for folder in folders}
    finite = {folder: last[0] for folder, last in ended.items() if last and np.isfinite(last[0])}
    return max(finite, key=finite.__getitem__) if finite else None


def kept_prior(args: argparse.Namespace, method: str, name: str) -> dict[str, np.ndarray] | None:
    """The prior that a method of ``UNDER`` takes from a fit, if there is that fit."""
    folder = fit_folder(args.fits, method.removeprefix(UNDER), args.people, name)
    print(f"{method} {name}: {folder.parent.name if folder else 'no fit'}", flush=True)
    return None if folder is None else dict(np.load(folder / "prior.npz"))


Chain = tuple[np.ndarray, np.ndarray, float]
"""The posterior mean of every effect, what was learned, and the seconds."""


def judging(args: argparse.Namespace, cohort: Cohort, counts: np.ndarray) -> Callable[[str, str, list[Chain]], None]:
    """What scores a method's chains in the held-out people and writes it where the fits are."""
    held, groups = cohort.test, held_out_groups(cohort)
    held_values, held_covariates = counts[:, held].astype(np.float32), cohort.covariates[held]

    def judge(name: str, method: str, chains: list[Chain]) -> None:
        truth = truth_of(args.cohort / "study" / name)["genetic_value"][held]
        shown = [effects.astype(np.float32) @ held_values for effects, _learned, _seconds in chains]
        score = np.mean(shown, axis=0, dtype=np.float64)
        each = [accuracy_beyond(held_covariates, truth, one.astype(np.float64))[0] for one in shown]
        r2, slope = accuracy_beyond(held_covariates, truth, score)
        record = {
            "arm": method, "scenario": name, "train_count": int(cohort.training.size), "records": len(counts), "r2": r2, "slope": slope, "chains_r2": each,
            "converged": float(np.ptp(each)) < SETTLED, "fit_seconds": sum(seconds for *_rest, seconds in chains), "cores": 1, "python": platform.python_version(), "processor": processor(),
            "learned": np.mean([learned for _effects, learned, _seconds in chains], axis=0).tolist(),
            "ancestry": {group: dict(zip(("r2", "slope"), accuracy_beyond(held_covariates[people], truth[people], score[people]))) for group, people in groups.items() if group != "all"},
        }
        out = args.fits / f"{method}_truth_all_n{args.people}" / name
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "scores.npy", score)
        (out / "result.json").write_text(json.dumps(record, indent=1))
        print(json.dumps({key: record[key] for key in ("arm", "scenario", "r2", "slope", "chains_r2", "learned", "fit_seconds")}), flush=True)

    return judge


def exact_yes_no(args: argparse.Namespace, cohort: Cohort, names: list[str]) -> None:
    """The scores of yes/no traits under the priors of their fits. Each trait has its own products, so a trait is one task."""
    counts, covariates = all_counts(cohort), cohort.covariates[cohort.training]
    judge, trained = judging(args, cohort, counts), counts[:, cohort.training].astype(np.float32)

    def trait(name: str) -> None:
        cases, seed = np.load(args.cohort / "study" / name / "truth.npz")["phenotype"][cohort.training], 1000 * int(name.rsplit("_s", 1)[1])
        priors = {method: prior for method in args.methods if (prior := kept_prior(args, method, name)) is not None}
        if not priors:
            return

        def effects(prior: dict[str, np.ndarray], gram: np.ndarray, score: np.ndarray, sweeps: int, number: int) -> np.ndarray:
            rows, found = prior["rows"], np.zeros(len(gram))
            part = gram if np.array_equal(rows, np.arange(len(gram))) else gram[np.ix_(rows, rows)]
            found[rows] = under(prior, part, score[rows], sweeps, seed + number)
            return found

        pilot = effects(next(iter(priors.values())), *log_odds_products(trained, covariates, cases, np.zeros(cases.size)), PILOT, args.chains)
        gram, score = log_odds_products(trained, covariates, cases, (pilot.astype(np.float32) @ trained).astype(np.float64))
        for method, prior in priors.items():
            chains = []
            for number in range(args.chains):
                started = time.perf_counter()
                chains.append((effects(prior, gram, score, args.sweeps, number), np.zeros((0, 2)), time.perf_counter() - started))
            judge(name, method, chains)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(trait, names))


def exact(args: argparse.Namespace) -> None:
    cohort = Cohort.open(args.cohort, "truth", args.people)
    names = [f"{trait}_s{seed}" for trait in args.traits for seed in args.seeds]
    if any(cases_of(trait.rsplit("_h", 1)[0]) for trait in args.traits):
        if not all(cases_of(trait.rsplit("_h", 1)[0]) for trait in args.traits) or not all(method.startswith(UNDER) for method in args.methods):
            raise SystemExit(f"yes/no traits are sampled by themselves, and only with methods {UNDER}ARM")
        exact_yes_no(args, cohort, names)
        return
    counts = all_counts(cohort)
    phenotypes = np.array([np.load(args.cohort / "study" / name / "truth.npz")["phenotype"] for name in names])
    gram, scores = products(counts[:, cohort.training], phenotypes[:, cohort.training], cohort.covariates[cohort.training])
    judge = judging(args, cohort, counts)
    single, places, structural = gram.astype(np.float32), linked(gram), cohort.variants["cls"] == SV
    parts: dict[bytes, np.ndarray] = {}
    print(f"{cohort.training.size} people, {len(gram)} records: products done", flush=True)

    def prior_of(method: str, name: str) -> dict[str, np.ndarray] | None:
        prior = kept_prior(args, method, name)
        if prior is None:
            return None
        rows = prior["rows"]
        if rows.tobytes() not in parts:
            parts[rows.tobytes()] = gram if np.array_equal(rows, np.arange(len(gram))) else gram[np.ix_(rows, rows)]
        return prior

    def chain(name: str, method: str, prior: dict[str, np.ndarray] | None, number: int) -> Chain:
        started, score, seed = time.perf_counter(), scores[:, names.index(name)], 1000 * int(name.rsplit("_s", 1)[1]) + number
        noise = 1.0 - float(name.rsplit("_h", 1)[1].rsplit("_s", 1)[0])
        if prior is not None:
            effects, learned = np.zeros(len(gram)), np.zeros((0, 2))
            effects[prior["rows"]] = under(prior, parts[prior["rows"].tobytes()], score[prior["rows"]], args.sweeps, seed)
            return effects, learned, time.perf_counter() - started
        if method in FAMILIES:
            by_class, learns = FAMILIES[method]
            prior = best_in_family(read_trait(args.cohort / "study" / name), np.diag(gram) > 0, structural, cohort.table["frequency"], by_class) | {"noise": noise}
            if learns:
                flat = np.concatenate([[1.0 - CAUSAL], np.full(prior["nodes"].size - 1, CAUSAL / (prior["nodes"].size - 1))])
                start = 0.99 * np.exp(prior["log_density"]) + 0.01 * flat if number % 2 == 0 else np.tile(flat, (len(prior["log_density"]), 1))
                variances = np.exp(prior["log_scale"][:, None] + prior["nodes"])
                prior["log_density"] = highest_evidence(gram, score, noise, np.log(start), prior["class_index"], variances, args.sweeps // ROUND, ROUND, seed)
            density = np.exp(prior["log_density"])
            share = 1.0 - density[:, 0]
            return under(prior, gram, score, args.sweeps, seed), np.column_stack([share, density[:, 1:] @ prior["nodes"][1:] / share]), time.perf_counter() - started
        if method in LEARNING:
            causal, variance, group = learning(method, gram, structural, cohort.table["frequency"], noise)
        else:
            trait = read_trait(args.cohort / "study" / name)
            causal, variance, group = trait["causal"], trait["variance"], ALL_GIVEN
            if np.all(causal == 1.0):
                return normal_mean(gram, score, noise, variance), np.zeros((0, 2)), time.perf_counter() - started
        effects, _present, learned = posterior_mean(single, score, noise, causal, variance, *places, args.sweeps // 5, args.sweeps, seed, group)
        if learned.size:
            typical = variance[(np.diag(gram) > 0)].mean()
            learned[:, 1] += np.log(typical)
        return effects, learned, time.perf_counter() - started

    tasks = [(name, method, prior_of(method, name) if method.startswith(UNDER) else None) for method in args.methods for name in names]
    tasks = [task for task in tasks if task[2] is not None or not task[1].startswith(UNDER)]
    with ThreadPoolExecutor(args.workers) as pool:
        waiting = {pool.submit(chain, *task, number): task[:2] for task in tasks for number in range(args.chains)}
        ended: dict[tuple[str, str], list] = {}
        for future in as_completed(waiting):
            key = waiting[future]
            ended.setdefault(key, []).append(future.result())
            if len(ended[key]) == args.chains:
                judge(*key, ended.pop(key))


def measured(args: argparse.Namespace) -> tuple[list[dict], list[dict]]:
    """The rows of ``fits.tsv`` and ``svs.tsv``, from every fit under ``--fits`` and ``--beside``."""
    cohort, tagging = Cohort.open(args.cohort, "truth", args.people), np.load(args.tagging)
    predicted, fits, svs = tagging["predicted"], [], []
    found = [(path.parent, json.loads(path.read_text()), None, args.commit) for path in sorted(args.fits.glob(f"*_truth_all_n{args.people}/*/result.json"))]
    found += [(path.parent, json.loads(path.read_text()), method, commit) for method, place, commit in args.beside for path in sorted(Path(place).glob("*/result.json"))]
    for name in sorted({folder.name for folder, *_rest in found}, key=lambda name: (name.rsplit("_s", 1)[0], int(name.rsplit("_s", 1)[1]))):
        whole, seed = name.rsplit("_s", 1)
        scenario, heritability = whole.rsplit("_h", 1)
        same = {"scenario": scenario, "heritability": heritability, "seed": int(seed), "trained": "all", "people": args.people}
        trait = Trait(cohort, tagging["row"], predicted, predicted, ALL, name)
        rows = [{**same, "record": row, "people_x_h2": strength, "r2_from_snps": known, "weight": strength * (1.0 - known)}
                for scored, row, _kind, _frequency, strength, _share, known, _known_all in trait.svs if scored == ALL]
        for folder, record, method, commit in found:
            if folder.name != name:
                continue
            method, chains = method or record["arm"], record.get("chains_r2")
            fit = {**same, "records": record["records"], "variants": "all", "method": method, "seconds": record.get("fit_seconds"), "peak_gb": record.get("peak_rss_gb"), "cores": record.get("cores"),
                   "commit": commit, "python": record.get("python"), "processor": record.get("processor"), "chains_differ_by": float(np.ptp(chains)) if chains else None}
            untried = "; ".join(record.get("untried") or [])
            if record.get("failed"):
                fits.append({**fit, "scored": "all", "note": "ended without a score", "untried": untried})
                continue
            fit["converged"] = "yes" if record["converged"] else "no"
            fits.append({**fit, "scored": "all", "r2": float(record["r2"]), "slope": float(record["slope"]), "untried": untried})
            fits += [{**fit, "scored": group, "r2": float(part["r2"]), "slope": float(part["slope"])} for group, part in record["ancestry"].items()]
            for row, held in zip(rows, trait.recovered(folder)[: len(rows)]):
                row[method] = float(held)
        svs += rows
    return fits, svs


def shares(fits: list[dict[str, str]], svs: list[dict[str, str]]) -> Iterator[dict]:
    """How much of the gap between the best score and the fit each part of ``PARTS`` closes: in r2, and in what is held of the
    SVs of each strength. The parts are not added up: two of them can close the same piece. Only traits, and SVs, that have
    all the scores of a line count in it, and the gap is that of the same ones."""
    r2: dict[tuple, dict[str, float]] = {}
    for fit in fits:
        if fit["scored"] == "all" and fit["r2"]:
            r2.setdefault((fit["scenario"], fit["heritability"], fit["people"], int(fit["seed"])), {})[fit["method"]] = float(fit["r2"])
    of_svs: dict[tuple, dict[str, float]] = {}
    for sv in svs:
        of_svs[sv["scenario"], sv["heritability"], sv["people"], int(sv["seed"]), sv["record"]] = {
            name: float(value) for name, value in sv.items() if value and name not in ("scenario", "heritability", "people", "trained", "seed", "record")}
    for setting in sorted({key[:3] for key in r2}):
        groups = [("r2", "", [(key[3], 1.0, values) for key, values in r2.items() if key[:3] == setting])]
        for label, (low, high) in STRENGTHS.items():
            groups.append(("held of an SV", label, [(key[3], values["weight"], values) for key, values in of_svs.items()
                                                    if key[:3] == setting and low <= values["people_x_h2"] < high and values["weight"] > 0]))
        for measure, label, members in groups:
            for part, (first, second) in PARTS.items():
                chosen = [(seed, weight, values) for seed, weight, values in members if {first, second, FIT, BEST} <= values.keys()]
                if not chosen:
                    continue
                seed, weight = np.array([seed for seed, *_rest in chosen]), np.array([weight for _seed, weight, _values in chosen])
                value = {name: np.array([values[name] for *_rest, values in chosen]) for name in {first, second, FIT, BEST}}
                gap, closed = value[BEST] - value[FIT], value[first] - value[second]
                line = dict(zip(("scenario", "heritability", "people"), setting)) | {"measure": measure, "people_x_h2": label, "made_right": part, "seeds": np.unique(seed).size,
                                                                                    "svs": len(chosen) if label else None}
                for name, above, below in (("best", value[BEST], None), ("fit", value[FIT], None), ("gap", gap, None), ("closed", closed, None), ("share", closed, gap)):
                    line[name], line[f"{name}_se"] = pooled_ratio(weight * above, weight if below is None else weight * below, seed)
                yield line


SHARES = ("scenario", "heritability", "people", "measure", "people_x_h2", "made_right", "seeds", "svs", *(f"{name}{end}" for name in ("best", "fit", "gap", "closed", "share") for end in ("", "_se")))


def tables(folder: Path) -> dict[str, str]:
    """The folder's own table, from its ``fits.tsv`` and ``svs.tsv`` alone."""
    return {"shares.tsv": text(SHARES, list(shares(read(folder / "fits.tsv"), read(folder / "svs.tsv"))))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    sampling, table = commands.add_parser("exact"), commands.add_parser("table")
    for command in (sampling, table):
        command.add_argument("--cohort", type=Path, required=True)
        command.add_argument("--fits", type=Path, required=True)
        command.add_argument("--people", type=int, default=10_000)
    sampling.add_argument("--traits", nargs="+", required=True, help="scenario and heritability, as in the folders' names: sv_10_often_h0.05")
    sampling.add_argument("--seeds", type=int, nargs="+", required=True)
    sampling.add_argument("--methods", nargs="+", default=[BEST, f"{UNDER}{FIT}", *LEARNING])
    sampling.add_argument("--sweeps", type=int, default=4_000)
    sampling.add_argument("--chains", type=int, default=2)
    sampling.add_argument("--workers", type=int, default=8)
    table.add_argument("--tagging", type=Path, required=True)
    table.add_argument("--commit", required=True, help="of the fits under --fits")
    table.add_argument("--beside", nargs=3, action="append", default=[], metavar=("METHOD", "FOLDER", "COMMIT"), help="fits of the same traits from elsewhere, and what to call them")
    table.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "exact":
        exact(args)
        return
    fits, svs = measured(args)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "fits.tsv").write_text(text(FITS, fits))
    (args.out / "svs.tsv").write_text(text((*OF_AN_SV, *sorted({name for sv in svs for name in sv} - set(OF_AN_SV))), svs))
    for name, content in tables(args.out).items():
        (args.out / name).write_text(content)


if __name__ == "__main__":
    main()
