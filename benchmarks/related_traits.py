"""A hundred yes/no traits of the same people, some of them related: the package's own fits, and what the scores of relatives add to them.

    uv run --with msprime==1.4.5 python -m benchmarks.related_traits cohort WORK --seed 1
    uv run python -m benchmarks.related_traits fits WORK FIRST COUNT
    uv run python -m benchmarks.related_traits second WORK FIRST COUNT
    uv run python -m benchmarks.related_traits join WORK... --out fits.tsv

``cohort`` simulates people and traits, the even ones with few cases, each beside a common one: its relative, or a trait that shares nothing with it. ``fits`` fits
COUNT traits from number FIRST on, each by itself, and scores everybody. ``second``, once all are fitted, adds up the people's data of all traits for each of
them, by the relations that the finished scores show, and fits the sums (``prior_study.reported_relations``). ``join`` learns from the training people alone who is related to whom, and
adds the finished scores up with weights (``prior_study.related_diseases``). r2 and slope are about the true genetic value of new people
beyond the covariates, on the liability scale.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit

from benchmarks.compare_commits import git
from benchmarks.contest import processor
from benchmarks.prior_study.known_ways import added_associations, of_the_sum, positive
from benchmarks.prior_study.related_diseases import Pairs, combined, correlations, odds_per_liability, pairs
from benchmarks.simulate import CODES_PER_ALLELE, FREQUENCY_POWER, Size, simulate
from benchmarks.summarize import FITS, table_text

PEOPLE, TEST, RECORDS, MEGABASES = 5_000, 5_000, 20_000, 7.0
HERITABILITY = 0.4
CAUSAL = 0.01
"""How often a record has an effect on a trait."""
RARE = (50, 200, 500)
COMMON = (1_000, 2_500)
CORRELATIONS = (0.2, 0.5, 0.8)
PER_CELL = 4
UNRELATED = 14
TOGETHER = (0.3, 0.8)
"""The part of the rest of the liability that a pair has in common: it occurs together with or without shared genes."""
NORMAL_MEDIAN = 0.4549
"""The median of a standard normal value's square."""
ORDERS = 4
"""The random orders in each fit's search for other solutions. The package's own number is 64."""


@dataclass(frozen=True)
class Couple:
    """Trait 2i has ``cases`` in PEOPLE people and trait 2i + 1 is common. ``correlation`` is that of their effects."""

    cases: int
    correlation: float
    together: float


def couples() -> list[Couple]:
    related = [Couple(cases, correlation, TOGETHER[number % 2]) for number in range(PER_CELL) for correlation in CORRELATIONS for cases in RARE]
    return related + [Couple(RARE[number % len(RARE)], 0.0, TOGETHER[number % 2]) for number in range(UNRELATED)]


def cases() -> np.ndarray:
    """Every trait's number of cases in PEOPLE people."""
    pairs_ = couples()
    common = np.rint(np.geomspace(*COMMON, len(pairs_))).astype(np.int64)[np.random.default_rng(1).permutation(len(pairs_))]
    return np.column_stack([[pair.cases for pair in pairs_], common]).ravel()


def cohort(work: Path, seed: int) -> None:
    """The people with their store, every trait's genetic value and who has it."""
    from benchmarks.run_commit import store

    simulate(Size(PEOPLE, TEST, RECORDS, 1, MEGABASES, int(CAUSAL * RECORDS), HERITABILITY, early_migration=False), seed, work)
    codes, frequency = np.load(work / "codes.npy", mmap_mode="r"), np.load(work / "records.npz")["frequency"]
    rng, effects, rest = np.random.default_rng([20261217, seed]), [], []
    for pair in couples():
        # The stronger the relation, the more of the causal records are the same; there the effects are alike.
        same = 0.5 * (1.0 + pair.correlation) if pair.correlation else 0.0
        alike = pair.correlation / same if same else 0.0
        both, first, second = (rng.random(RECORDS) < CAUSAL * part for part in (same, 1.0 - same, 1.0 - same))
        value, other, common = rng.standard_normal(RECORDS), rng.standard_normal(RECORDS), rng.standard_normal(PEOPLE + TEST)
        effects += [np.where(both | first, value, 0.0), np.where(both, alike * value + np.sqrt(1.0 - alike**2) * other, 0.0) + second * rng.standard_normal(RECORDS)]
        rest += [np.sqrt(pair.together) * common + np.sqrt(1.0 - pair.together) * rng.standard_normal(PEOPLE + TEST) for _trait in range(2)]
    weights = np.column_stack(effects) * (2.0 * frequency * (1.0 - frequency))[:, None] ** (FREQUENCY_POWER / 2)
    genetic = np.zeros((PEOPLE + TEST, weights.shape[1]))
    for start in range(0, RECORDS, 1_000):
        genetic += (codes[start : start + 1_000].astype(np.float32) / CODES_PER_ALLELE).T @ weights[start : start + 1_000].astype(np.float32)
    genetic *= np.sqrt(HERITABILITY) / genetic.std(axis=0)
    liability = genetic + np.sqrt(1.0 - HERITABILITY) * np.column_stack(rest)
    labels = np.column_stack([values > np.quantile(values, 1.0 - count / PEOPLE) for values, count in zip(liability.T, cases())])
    np.savez(work / "traits_related.npz", genetic=genetic, labels=labels.astype(np.float64))
    store(work, work)


def _scored(work: Path, name: str, first: int, targets: np.ndarray, binary: bool, scale: np.ndarray) -> None:
    """``work``/NAME_FIRST.npz: everybody's genetic score [people, traits] times ``scale``, and what the fits of ``targets`` say about themselves."""
    from sv_pgs.artifact import model_subset, predict_models
    from sv_pgs.compute_budget import detect_compute_budget
    from sv_pgs.config import TraitType
    from sv_pgs.dosage_store import DosageStore
    from sv_pgs.fit_model import FitRequest, fit

    people, budget, count = np.load(work / "people.npz"), detect_compute_budget(), targets.shape[1]
    training, covariates, store, folder = people["training"], people["covariates"], DosageStore.open(work / "store"), work / f"{name}_fits_{first}_{count}"
    folder.mkdir(exist_ok=True)
    started = time.perf_counter()
    model = fit(FitRequest(
        store=store, store_columns=np.arange(training.size), covariates=covariates, covariate_names=tuple(map(str, people["covariate_names"])),
        covariate_columns=np.ones((count, covariates.shape[1]), dtype=bool), targets=np.where(training[:, None], targets, np.nan), training=np.repeat(training[:, None], count, axis=1),
        model_names=tuple(f"trait{first + number}" for number in range(count)), trait_types=(TraitType.BINARY if binary else TraitType.QUANTITATIVE,) * count,
        research_ids=tuple(f"person{row}" for row in range(training.size)), log_variance_offset=None, budget=budget, work_dir=folder, seed=1, mode_orders=ORDERS,
    ))
    seconds, fitted = time.perf_counter() - started, [name not in model.failed for name in model.model_names]
    scores = np.zeros((training.size, count))
    if any(fitted):
        scorable = model_subset(model, [name for name in model.model_names if name not in model.failed])
        scores[:, fitted] = predict_models([scorable], store, np.arange(training.size), covariates, budget).genetic
    converged = ["failed" if not has else "yes" if met else "no" for has, met in zip(fitted, model.converged)]
    about = {"seconds": seconds, "cores": len(os.sched_getaffinity(0)), "commit": git("rev-parse", "HEAD"), "python": platform.python_version(), "processor": processor()}
    np.savez(work / f"{name}_{first}.npz", scores=scores * scale, converged=np.array(converged), about=json.dumps(about))
    print(f"traits {first} to {first + count - 1}: {seconds:.0f} s, converged {converged}; " + "; ".join(model.refusals), flush=True)


def fits(work: Path, first: int, count: int) -> None:
    """The first round: every trait by itself, its score on the log odds. Fitted together they would learn from each other (``sv_pgs.related_traits``)."""
    labels = np.load(work / "traits_related.npz")["labels"]
    for trait in range(first, first + count):
        _scored(work, "scores", trait, labels[:, [trait]], True, np.ones(1))


def finished(work: Path, name: str) -> tuple[np.ndarray, np.ndarray, list[dict[str, object]]]:
    """Of the round ``name`` and all traits: the scores [people, traits], who converged, and what each fit cost."""
    parts = [np.load(path) for path in sorted(work.glob(f"{name}_[0-9]*.npz"), key=lambda path: int(path.stem.rsplit("_", 1)[1]))]
    about = [json.loads(str(part["about"])) | {"count": part["scores"].shape[1]} for part in parts for _trait in range(part["scores"].shape[1])]
    return np.concatenate([part["scores"] for part in parts], axis=1), np.concatenate([part["converged"] for part in parts]), about


def strength(codes: np.ndarray, residual: np.ndarray, reach: np.ndarray) -> float:
    """By how much a record's squared z score exceeds 1 on average, per unit of ``reach``^2 [traits], from the ``residual`` [people, traits] of the traits' labels. ``codes`` are [records, people]."""
    excess, size = np.zeros(len(reach)), residual / np.sqrt(np.square(residual).sum(axis=0))
    for start in range(0, len(codes), 1_000):
        block = codes[start : start + 1_000].astype(np.float64)
        block -= block.mean(axis=1, keepdims=True)
        excess += np.sum(np.square(block @ size) / np.maximum(np.square(block).mean(axis=1, keepdims=True), 1e-12) - 1.0, axis=0) / len(codes)
    return max(float(np.sum(reach**2 * excess) / np.sum(reach**4)), 1e-6)


def sums(labels: np.ndarray, scores: np.ndarray, design: np.ndarray, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every trait a sum over all traits of what the training people's labels leave after the covariates [people, traits], and what turns the genetic score of
    that sum into the trait's on the log odds.

    A record's association with a sum of residuals is the sum of its associations. So this is MTAG on people, with the relations that the finished ``scores`` show, and one ordinary
    quantitative fit of each sum learns its noise and the law of its effects."""
    known, slope = positive(correlations(seen(labels, scores, design))), odds_per_liability(labels.mean(axis=0))
    chance = without_covariates(labels, np.zeros(labels.shape), design)
    residual, curvature = labels - chance, np.mean(chance * (1.0 - chance), axis=0)
    errors = residual.T @ residual / len(labels)
    np.fill_diagonal(errors, curvature)
    weights, precision = added_associations(known, errors, slope, strength(codes, residual, np.sqrt(curvature) * slope))
    passed = of_the_sum(known, errors, slope, weights, precision)[2]
    return residual @ weights.T, slope * passed / precision


def second(work: Path, first: int, count: int) -> None:
    """The second round: the sums for ``count`` traits from number ``first`` on, each by itself."""
    people = np.load(work / "people.npz")
    training, labels, scores = people["training"], np.load(work / "traits_related.npz")["labels"], finished(work, "scores")[0]
    if scores.shape[1] != labels.shape[1]:
        raise SystemExit(f"{work}: the first round has {scores.shape[1]} of {labels.shape[1]} traits")
    design = np.column_stack([np.ones(training.sum()), people["covariates"][training]])
    added, scale = sums(labels[training], scores[training], design, np.load(work / "codes.npy", mmap_mode="r")[:, training])
    own = slice(first, first + count)
    size, targets = added[:, own].std(axis=0), np.zeros((training.size, count))
    targets[training] = added[:, own] / size
    _scored(work, "second", first, targets, False, size * scale[own])


def without_covariates(labels: np.ndarray, scores: np.ndarray, design: np.ndarray, rounds: int = 25) -> np.ndarray:
    """The probability of every label [people, traits] by the finished ``scores``, with the covariates' part fitted beside them."""
    effects = np.zeros((design.shape[1], labels.shape[1]))
    for _round in range(rounds):
        chance = expit(scores + design @ effects)
        slope, curvature = design.T @ (labels - chance), np.einsum("pi,pt,pj->tij", design, chance * (1.0 - chance), design)
        effects += np.linalg.solve(curvature, slope.T[:, :, None])[:, :, 0].T
    return expit(scores + design @ effects)


def seen(labels: np.ndarray, scores: np.ndarray, design: np.ndarray, corrected: bool = True) -> Pairs:
    """What the training people say about every pair of traits, from their labels and finished ``scores`` [people, traits].

    A trait's data beyond its own score are the residuals of its labels: a score of e that goes with the residuals of d knows something about d that d's own does not. The
    residuals of the two also go together because the same people have both, and e was fitted on them: ``pairs`` takes that off, unless ``corrected`` is False."""
    chance, slope = without_covariates(labels, scores, design), odds_per_liability(labels.mean(axis=0))
    residual, curvature = labels - chance, np.mean(chance * (1.0 - chance), axis=0)
    errors = residual.T @ residual / len(labels)
    # The squares are the model's, not the residuals': that is what the curvature is.
    np.fill_diagonal(errors, curvature)
    beyond = (scores - design @ np.linalg.lstsq(design, scores, rcond=None)[0]) / slope
    covariance = beyond.T @ beyond
    cross = beyond.T @ residual / slope + covariance * curvature
    errors, own = errors if corrected else np.diag(curvature), np.diag(covariance)
    # Scores of traits that share nothing also go together by chance, for there are not that many independent records. How much, the pairs
    # themselves say: what is measured has the median that noise would give it, whatever a minority of relatives does.
    alone = pairs(covariance, cross, np.zeros(len(own)), errors, slope)
    square = (np.square(alone.met) / own[:, None])[~np.eye(len(own), dtype=bool)]
    noise = np.broadcast_to(1.0 / alone.information, alone.met.shape)[~np.eye(len(own), dtype=bool)]
    low, high = 0.0, float(np.max(square)) / NORMAL_MEDIAN
    for _halving in range(60):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if np.median(square / (noise + middle)) > NORMAL_MEDIAN else (low, middle)
    return pairs(covariance, cross, high * own, errors, slope)


def join(works: Sequence[Path], commit: str) -> list[dict[str, object]]:
    rows, layout, relative = [], couples(), np.arange(2 * len(couples())) ^ 1
    for work in works:
        people, table = np.load(work / "people.npz"), np.load(work / "traits_related.npz")
        scores, converged, about = finished(work, "scores")
        if scores.shape[1] != len(relative) or not np.all(scores.std(axis=0) > 0.0):
            raise SystemExit(f"{work}: {scores.shape[1]} of {len(relative)} traits, {int(np.sum(scores.std(axis=0) == 0.0))} of them without a score")
        training, design = people["training"], np.column_stack([np.ones(people["training"].size), people["covariates"]])
        labels, slope = table["labels"], odds_per_liability(table["labels"][training].mean(axis=0))
        started = time.perf_counter()
        weights, chances = combined(seen(labels[training], scores[training], design[training]), len(relative))
        seconds = time.perf_counter() - started
        plain = combined(seen(labels[training], scores[training], design[training], corrected=False), len(relative))[0]

        def beyond(values: np.ndarray) -> np.ndarray:
            return values - design[~training] @ np.linalg.lstsq(design[~training], values, rcond=None)[0]

        truth, own = beyond(table["genetic"][~training]), beyond(scores[~training]) / slope
        # The best that two finished scores can give, by the truth: the ceiling for any weights.
        best = np.column_stack([np.linalg.lstsq(own[:, [trait, other]], truth[:, trait], rcond=None)[0] @ own[:, [trait, other]].T for trait, other in enumerate(relative)])
        arms = {"nothing": own, "relatives": own @ weights.T, "uncorrected": own @ plain.T, "best": best}
        if any(work.glob("second_[0-9]*.npz")):
            arms["data_first"] = beyond(finished(work, "second")[0][~training]) / slope
        found = chances[np.arange(len(relative)), relative]
        print(f"{work.name}: weights in {seconds:.1f} s; {chances.sum():.1f} relations expected, {found[[layout[trait // 2].correlation > 0.0 for trait in range(len(relative))]].sum():.1f} of them true; "
              f"converged {dict(zip(*map(np.ndarray.tolist, np.unique(converged, return_counts=True))))}", flush=True)
        for trait in range(len(relative)):
            pair = layout[trait // 2]
            kind = (f"{pair.cases} cases" if trait % 2 == 0 else "common") + (f", relative {pair.correlation:g}" if pair.correlation else ", no relative")
            for arm, values in arms.items():
                along, square = float(values[:, trait] @ truth[:, trait]), float(values[:, trait] @ values[:, trait])
                rows.append({
                    "scenario": kind, "heritability": HERITABILITY, "seed": f"{work.name.rsplit('_', 1)[1]}.{trait}", "trained": "all", "people": PEOPLE, "records": RECORDS, "variants": "all", "method": arm,
                    "scored": "all", "r2": along * abs(along) / (square * float(truth[:, trait] @ truth[:, trait])), "slope": along / square, "converged": converged[trait],
                    "seconds": about[trait]["seconds"] / about[trait]["count"], "cores": about[trait]["cores"], "commit": commit, "tool": about[trait]["commit"][:10], "python": about[trait]["python"],
                    "processor": about[trait]["processor"], "note": f"rest in common {pair.together:g}", "found": float(found[trait]),
                })
    return rows


def report(rows: list[dict[str, object]]) -> None:
    """Per kind of trait and arm: mean r2, its change against the trait's own fit with the standard error, and the slope of the summed traits."""
    kinds, arms = list(dict.fromkeys(row["scenario"] for row in rows)), list(dict.fromkeys(row["method"] for row in rows))
    values = {(row["scenario"], row["method"], row["seed"]): row for row in rows}
    for kind in kinds:
        seeds = [seed for scenario, arm, seed in values if scenario == kind and arm == arms[0]]
        line = []
        for arm in arms:
            r2 = np.array([values[kind, arm, seed]["r2"] for seed in seeds])
            change = r2 - np.array([values[kind, arms[0], seed]["r2"] for seed in seeds])
            slope = np.median([values[kind, arm, seed]["slope"] for seed in seeds])
            line.append(f"{arm} {r2.mean():.4f} ({slope:.2f}; {change.mean():+.4f} +- {change.std(ddof=1) / np.sqrt(len(change)) if len(change) > 1 else np.nan:.4f}, least {change.min():+.4f})")
        print(f"{kind}, {len(seeds)} traits, found {np.mean([values[kind, arms[0], seed]['found'] for seed in seeds]):.2f}: " + ", ".join(line), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    making, joining, rounds = commands.add_parser("cohort"), commands.add_parser("join"), {"fits": fits, "second": second}
    making.add_argument("work", type=Path)
    making.add_argument("--seed", type=int, required=True)
    for name in rounds:
        fitting = commands.add_parser(name)
        fitting.add_argument("work", type=Path)
        fitting.add_argument("first", type=int)
        fitting.add_argument("count", type=int)
    joining.add_argument("works", type=Path, nargs="+")
    joining.add_argument("--out", type=Path, required=True)
    given = parser.parse_args()
    if given.command == "cohort":
        cohort(given.work, given.seed)
    elif given.command in rounds:
        rounds[given.command](given.work, given.first, given.count)
    else:
        rows = join(given.works, git("rev-parse", "HEAD"))
        report(rows)
        given.out.write_text(table_text((*FITS, "found"), rows))


if __name__ == "__main__":
    main()
