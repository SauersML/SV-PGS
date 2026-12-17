"""A hundred made-up diseases, related as papers report: what do rare ones gain, and is ours better than the published ways? The page is benchmarks/results/reported_relations.

    python -m benchmarks.prior_study.reported_relations relations --scenario cautious
    python -m benchmarks.prior_study.reported_relations part --scenario cautious --cohort COHORT --parts PARTS --seeds 0
    python -m benchmarks.prior_study.reported_relations known --scenario cautious --cohort COHORT --parts PARTS --seeds 0
    python -m benchmarks.prior_study.reported_relations data_first --scenario cautious --cohort COHORT --parts PARTS --seeds 0
    python -m benchmarks.prior_study.reported_relations join --scenario cautious --parts PARTS --out fits.tsv

``relations`` prints how the diseases are related. ``part`` simulates one sixtieth of a genome and fits every disease by itself. ``known`` does what MTAG does, ``data_first`` the same with our own relations, and ``join`` compares every
way, wMT-SBLUP among them (``known_ways``). The scenarios of ``shared_effects`` can be named too: their parts are made there, and ``sums`` adds what the published ways need.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmarks.prior_study import known_ways, shared_effects
from benchmarks.prior_study.related_diseases import (
    HERITABILITY, Study, alone, combined, correlations, joined, matrices, observed, odds_per_liability, pairs_of, parts_of, posterior, report, scored)
from benchmarks.prior_study.shared_effects import CASES, SCENARIOS, TRAITS, Sources, told
from benchmarks.prior_study.shared_places import ACTIVE, COPIES, SEED, Region

RARE = 0.01
REST = 0.5
"""The rest of the liability has this part of the genetic correlation: diseases that share genes also share surroundings, though less."""


@dataclass(frozen=True)
class Relations:
    """How a hundred diseases are related. The page has the papers behind every number."""

    within: dict[str, tuple[int, float]]
    """Groups of diseases: how many, and the mean correlation of two of them. The others belong to no group."""
    general: tuple[float, float]
    """Every disease's load on what all have in common: mean and spread. The mean's square is the mean correlation between groups."""
    crossing: float
    """Ten times, eight diseases of any group meet in one more source, each with this much of its variance and either sign."""
    close: float
    """Eight pairs within groups, like two forms of one disease, have this much more in common."""


REPORTED = {
    "cautious": Relations({"mind": (12, 0.20), "cancer": (14, 0.10), "immune": (14, 0.10), "heart and metabolism": (18, 0.20), "allergy": (6, 0.50), "nerves": (10, 0.03)}, (0.17, 0.17), 0.05, 0.15),
    "generous": Relations({"mind": (12, 0.40), "cancer": (14, 0.25), "immune": (14, 0.45), "heart and metabolism": (18, 0.40), "allergy": (6, 0.75), "nerves": (10, 0.15)}, (0.28, 0.17), 0.20, 0.40),
}


def loads(name: str) -> np.ndarray:
    """How much of each source every disease has [sources, traits]. The products of two diseases' loads add up to their correlation; the last hundred sources are each disease's own."""
    given, rng = REPORTED[name], np.random.default_rng([SEED, 5])
    common = given.general[0] + given.general[1] * rng.standard_normal(TRAITS)
    rows, first = [common], 0
    for count, mean in given.within.values():
        # Diseases of a group are related unevenly: the loads differ as much as leaves the largest below .95.
        middle = np.sqrt(max(mean - given.general[0] ** 2, 0.0))
        uneven = min(1.0, 0.95 / middle - 1.0) if middle > 0.0 else 0.0
        rows.append(np.zeros(TRAITS))
        rows[-1][first:first + count] = middle * (1.0 + uneven * rng.uniform(-1.0, 1.0, count))
        first += count
    grouped = np.repeat(np.arange(len(given.within)), [count for count, _mean in given.within.values()])
    for _source in range(10):
        rows.append(np.zeros(TRAITS))
        rows[-1][rng.choice(TRAITS, 8, replace=False)] = np.sqrt(given.crossing) * rng.choice((-1.0, 1.0), 8)
    for one in rng.choice(first, 8, replace=False):
        rows.append(np.zeros(TRAITS))
        rows[-1][[one, rng.choice(np.flatnonzero((grouped == grouped[one]) & (np.arange(first) != one)))]] = np.sqrt(given.close)
    shared = np.array([row for row in rows if row.any()])
    shared *= np.sqrt(np.minimum(1.0, 0.95 / np.square(shared).sum(axis=0)))
    return np.concatenate([shared, np.diag(np.sqrt(1.0 - np.square(shared).sum(axis=0)))])


def shares(name: str) -> np.ndarray:
    """Every trait's share of cases, ten traits for each of ``shared_effects``' ten. Which made-up disease gets which is drawn, so that rare and common ones are related alike."""
    return np.repeat(CASES, TRAITS // len(CASES))[np.random.default_rng([SEED, 3]).permutation(TRAITS)] if name in REPORTED else shared_effects.SHARE


def sources(name: str) -> Sources:
    """A source is at as many records as the disease that it matters most to needs, and the others have smaller effects there."""
    given = loads(name)
    part = np.square(given).max(axis=1)
    return Sources(given / np.sqrt(part)[:, None], part)


def simulated(region: Region, name: str, seed: int) -> Study:
    if name in SCENARIOS:
        return shared_effects.simulated(region, name, seed)
    rng, known, share = np.random.default_rng([SEED, 4, list(REPORTED).index(name), seed]), sources(name), shares(name)
    effects = np.empty((COPIES, region.place.size, TRAITS))
    for copy in range(COPIES):
        shape = (region.place.size, len(known.part))
        there = rng.random(shape) < ACTIVE * np.outer(region.share, known.part)
        effects[copy] = np.where(there, rng.standard_normal(shape), 0.0) @ known.pattern
    effects *= np.sqrt(HERITABILITY * region.variance)[None, :, None]
    root = np.linalg.cholesky(REST * true_correlation(name) + (1.0 - REST) * np.eye(TRAITS))
    return observed(region, effects, share, lambda rng, people: rng.standard_normal((people, TRAITS)) @ root.T, rng)


def part(region: Region, name: str, seed: int) -> dict[str, np.ndarray]:
    study, share = simulated(region, name, seed), shares(name)
    slope = odds_per_liability(share)
    best = told(region.gram, study, share * (1.0 - share), slope, np.zeros(TRAITS, dtype=np.int64), sources(name), ACTIVE * region.share, HERITABILITY * region.variance, seed)
    return scored(region, study, {"told": best}) | matrices(region, study, alone(region, study, share, seed), study.score, study.errors, slope) | known_ways.regression_sums(region, study, slope)


def true_correlation(name: str) -> np.ndarray:
    if name in REPORTED:
        given = loads(name)
        return given.T @ given
    family, shared = shared_effects.families(name), SCENARIOS[name][0]
    return np.where(np.equal.outer(family, family), shared, 0.0) + (1.0 - shared) * np.eye(TRAITS)


def measured(name: str, parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """The genetic correlations that the published ways may use: by LD score regression with a loose and a strict threshold, and the true ones."""
    return {"": known_ways.genetic_correlations(parts, 2.0), "_strict": known_ways.genetic_correlations(parts, 4.0), "_told": known_ways.positive(true_correlation(name))}


def known(region: Region, folder: Path, name: str, study: Study, share: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """MTAG's sums for every trait, each fitted like one trait, with every kind of correlation."""
    parts, result = list(parts_of(folder, name).values()), {}
    errors, tag = np.mean([values["errors"] for values in parts], axis=0), float(np.mean([values["ld_mean"] for values in parts]))
    for kind, correlation in measured(name, parts).items():
        weights, curvature = known_ways.added_associations(correlation, errors, odds_per_liability(share), tag)
        result[f"mtag{kind}"] = posterior(region.gram, study.score.astype(np.float64) @ weights.T, np.arange(TRAITS), np.diag(curvature), HERITABILITY * np.eye(TRAITS), curvature,
                                          ACTIVE * region.share, region.variance, seed)
    return scored(region, study, result)


def data_first(region: Region, folder: Path, name: str, study: Study, share: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """The traits' data are added up with MTAG's weights before anything is shrunk, and each sum is fitted like one trait. Who is related is taken from the finished scores of the first
    round (``correlations``), or told."""
    parts, slope, result = list(parts_of(folder, name).values()), odds_per_liability(share), {}
    errors, tag = np.mean([values["errors"] for values in parts], axis=0), float(np.mean(known_ways.tagged(region)))
    for kind, correlation in (("", correlations(pairs_of(parts))), ("_told", true_correlation(name))):
        given = known_ways.positive(correlation)
        weights, curvature = known_ways.added_associations(given, errors, slope, tag)
        noise, spread, passed = known_ways.of_the_sum(given, errors, slope, weights, curvature)
        result[f"data_first{kind}"] = passed[:, None] * posterior(region.gram, study.score.astype(np.float64) @ weights.T, np.arange(TRAITS), np.diag(noise), HERITABILITY * np.diag(spread), curvature,
                                                                  ACTIVE * region.share, region.variance, seed)
    return scored(region, study, result)


def further(name: str, share: np.ndarray, parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """wMT-SBLUP's weights, ``relatives`` that may only be common or only be rare, and ``relatives`` whose weights have no learned middle."""
    seen = pairs_of(parts)
    # A trait's genetic variance over all parts, in the units of the finished scores' variance: training people x heritability.
    whole = len(parts) * HERITABILITY * PEOPLE
    weights = {f"wmt{kind}": known_ways.index_weights(correlation, np.diag(seen.covariance), whole) for kind, correlation in measured(name, parts).items()}
    return weights | {arm: combined(seen, TRAITS, asked)[0] for arm, asked in (("from_common", share >= RARE), ("from_rare", share < RARE))} | {"no_middle": combined(seen, TRAITS, middle=False)[0]}


PEOPLE = 99_999


def described(name: str) -> str:
    """How the diseases of a made-up set are related: every group, and the pairs that belong to no group together."""
    given, correlation, lines = REPORTED[name].within, true_correlation(name), []
    group = np.concatenate([np.repeat(np.arange(len(given)), [count for count, _mean in given.values()]), -1 - np.arange(TRAITS - sum(count for count, _mean in given.values()))])
    pair = np.triu(np.ones((TRAITS, TRAITS), dtype=bool), 1)
    for label, chosen in [(label, np.equal.outer(group, group) & (group == index)) for index, label in enumerate(given)] + [("between groups", ~np.equal.outer(group, group)), ("all", pair)]:
        values = correlation[chosen & pair]
        lines.append(f"{label}: {values.size} pairs, mean {values.mean():.3f}, standard deviation {values.std():.3f}, {values.min():.2f} to {values.max():.2f}, {np.mean(values < 0.0):.0%} negative, "
                     f"{np.mean(np.abs(values) > 0.1):.0%} beyond .1")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=("relations", "part", "sums", "known", "data_first", "join"))
    parser.add_argument("--scenario", choices=(*REPORTED, *SCENARIOS), required=True)
    parser.add_argument("--parts", type=Path)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--commit", default="")
    args = parser.parse_args()
    name, share = args.scenario, shares(args.scenario)
    if args.step == "relations":
        print(described(name))
        return
    if args.step == "join":
        related = np.abs(true_correlation(name)) - np.eye(TRAITS) > 0.1
        kinds = [(f"{100 * cases:.2g} %", share == cases) for cases in CASES]
        report(joined(args.parts, name, related, kinds, args.commit, lambda parts: further(name, share, parts)), args.out)
        return
    region = Region(args.cohort)
    args.parts.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        started, path = time.time(), args.parts / f"{name}_{seed}.npz"
        if args.step == "part":
            np.savez(path, **part(region, name, seed))
            print(f"{name} {seed}: {time.time() - started:.0f} s", flush=True)
            continue
        study = simulated(region, name, seed)
        if args.step == "sums":
            np.savez(path, **dict(np.load(path)) | known_ways.regression_sums(region, study, odds_per_liability(share)))
        else:
            (args.parts / args.step).mkdir(exist_ok=True)
            np.savez(args.parts / args.step / path.name, **{"known": known, "data_first": data_first}[args.step](region, args.parts, name, study, share, seed))
        print(f"{name} {args.step} {seed}: {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
