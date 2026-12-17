"""The published ways to learn from related traits, and ours, on the traits of ``shared_effects``. The page is benchmarks/results/real_relations.

    python -m benchmarks.prior_study.real_relations sums --cohort COHORT --parts PARTS --seeds 0 --scenario share_50
    python -m benchmarks.prior_study.real_relations known --cohort COHORT --parts PARTS --seeds 0 --scenario share_50
    python -m benchmarks.prior_study.real_relations data_first --cohort COHORT --parts PARTS --seeds 0 --scenario share_50
    python -m benchmarks.prior_study.real_relations join --parts PARTS --out fits.tsv --scenario share_50

``sums`` makes what the published ways need from the parts of ``shared_effects``. ``known`` does what MTAG does, ``data_first`` the same with our own relations, and ``join`` compares
every way, wMT-SBLUP among them (``known_ways``).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from benchmarks.prior_study import known_ways, shared_effects
from benchmarks.prior_study.related_diseases import (
    HERITABILITY, Study, combined, correlations, joined, odds_per_liability, pairs_of, parts_of, posterior, report, scored)
from benchmarks.prior_study.shared_effects import CASES, SCENARIOS, TRAITS, Sources
from benchmarks.prior_study.shared_places import ACTIVE, Region

FACTORS = 15
RARE = 0.01


def sources(correlation: np.ndarray) -> Sources:
    """Sources of effects that give the ``correlation`` [traits, traits]: ``FACTORS`` that several traits have, and one of each trait's own.

    Factor analysis: the own parts are what the factors leave of 1. A factor is at as many records as the trait that it matters most to needs, and the
    others have smaller effects there."""
    own = np.full(len(correlation), 0.5)
    for _round in range(2000):
        values, vectors = np.linalg.eigh(correlation - np.diag(own))
        loads = vectors[:, -FACTORS:] * np.sqrt(np.maximum(values[-FACTORS:], 0.0))
        own = np.clip(1.0 - np.square(loads).sum(axis=1), 0.02, 1.0)
    loads *= np.sqrt((1.0 - own) / np.maximum(np.square(loads).sum(axis=1), 1e-12))[:, None]
    loads = turned_to_few(loads)
    part = np.square(loads).max(axis=0)
    return Sources(np.concatenate([(loads / np.sqrt(part)).T, np.eye(len(own))]), np.concatenate([part, own]))


def turned_to_few(loads: np.ndarray, rounds: int = 500) -> np.ndarray:
    """Varimax: the same factors turned so that each matters much to few traits and little to the others."""
    turn, count = np.eye(loads.shape[1]), len(loads)
    for _round in range(rounds):
        now = loads @ turn
        left, _values, right = np.linalg.svd(loads.T @ (now**3 - now * np.square(now).sum(axis=0) / count))
        turn = left @ right
    return loads @ turn


def true_correlation(name: str) -> np.ndarray:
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
    """wMT-SBLUP's weights, and ``relatives`` that may only be common or only be rare."""
    seen = pairs_of(parts)
    # A trait's genetic variance over all parts, in the units of the finished scores' variance: training people x heritability.
    whole = len(parts) * HERITABILITY * PEOPLE
    weights = {f"wmt{kind}": known_ways.index_weights(correlation, np.diag(seen.covariance), whole) for kind, correlation in measured(name, parts).items()}
    return weights | {arm: combined(seen, TRAITS, asked)[0] for arm, asked in (("from_common", share >= RARE), ("from_rare", share < RARE))}


PEOPLE = 99_999


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=("sums", "known", "data_first", "join"))
    parser.add_argument("--scenario", choices=tuple(SCENARIOS), required=True)
    parser.add_argument("--parts", type=Path)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--commit", default="")
    args = parser.parse_args()
    name, share = args.scenario, shared_effects.SHARE
    if args.step == "join":
        related = np.abs(true_correlation(name)) - np.eye(TRAITS) > 0.1
        kinds = [(f"{100 * cases:.2g} %", share == cases) for cases in CASES]
        report(joined(args.parts, name, related, kinds, args.commit, lambda parts: further(name, share, parts)), args.out)
        return
    region = Region(args.cohort)
    args.parts.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        started, path = time.time(), args.parts / f"{name}_{seed}.npz"
        study = shared_effects.simulated(region, name, seed)
        if args.step == "sums":
            np.savez(path, **dict(np.load(path)) | known_ways.regression_sums(region, study, odds_per_liability(share)))
        else:
            (args.parts / args.step).mkdir(exist_ok=True)
            np.savez(args.parts / args.step / path.name, **{"known": known, "data_first": data_first}[args.step](region, args.parts, name, study, share, seed))
        print(f"{name} {args.step} {seed}: {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
