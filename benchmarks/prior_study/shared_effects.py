"""A hundred yes/no traits share part of their effects: what do the rare ones gain? The page is benchmarks/results/shared_effects.

    python -m benchmarks.prior_study.shared_effects part --cohort COHORT --parts OUT --seeds 0
    python -m benchmarks.prior_study.shared_effects again --cohort COHORT --parts OUT --seeds 0
    python -m benchmarks.prior_study.shared_effects join --parts OUT --out fits.tsv

``part`` simulates and fits one sixtieth of a genome. ``again`` fits it a second time with the relations that all parts show, and
``join`` adds up the finished effects of relatives. The steps are those of ``related_diseases``. Its relatives have effects of different size at the same records; here a part of a
trait's effects is the family's and the same for all its members, and the rest is the trait's own.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numba
import numpy as np

from benchmarks.prior_study.related_diseases import BURN, HERITABILITY, SWEEPS, Study, again, joined, matrices, observed, odds_per_liability, posterior, report
from benchmarks.prior_study.shared_places import ACTIVE, COPIES, SEED, Region, _move

TRAITS, FAMILY = 100, 10
CASES = np.geomspace(0.2, 0.001, FAMILY)
"""The shares of cases in every family."""
SHARE = np.repeat(CASES, TRAITS // FAMILY)
"""Trait i has the i // 10 th of them, and belongs to family i mod 10."""
SCENARIOS = {"share_0": (0.0, FAMILY), "share_25": (0.25, FAMILY), "share_50": (0.5, FAMILY), "share_90": (0.9, FAMILY), "all_50": (0.5, TRAITS)}
"""The shared part of the effects, and how many traits share it."""
COMMON = 0.3
"""The part of the rest of the liability that is the same within ten traits."""


@numba.njit(parallel=True, cache=True, fastmath={"reassoc", "contract"})
def _sample(gram, score, loading, reading, precision, often, variance, sweeps, burn, seed):
    copies, families, width, records = score.shape
    sources = loading.shape[1]
    mean = np.zeros((copies, families, sources, records))
    for task in numba.prange(copies * families):
        copy, family = task // families, task % families
        np.random.seed(seed + task)
        left, effect = score[copy, family].copy(), np.zeros((sources, records))
        shrunk, prior = np.empty((sources, records)), np.full((sources, records), -np.inf)
        for c in range(sources):
            for j in range(records):
                if often[c, j] > 0.0:
                    shrunk[c, j] = variance[j] / (1.0 + variance[j] * precision[family, c] * gram[j, j])
                    prior[c, j] = np.log(often[c, j] / (1.0 - often[c, j])) + 0.5 * np.log(shrunk[c, j] / variance[j])
        for sweep in range(sweeps + burn):
            for j in range(records):
                for c in range(sources):
                    if prior[c, j] == -np.inf:
                        continue
                    field = precision[family, c] * gram[j, j] * effect[c, j]
                    for d in range(width):
                        field += reading[family, c, d] * left[d, j]
                    value = field * shrunk[c, j]
                    odds = prior[c, j] + 0.5 * field * value
                    chance = 1.0 / (1.0 + np.exp(-odds)) if odds > -40.0 else 0.0
                    if sweep >= burn:
                        mean[copy, family, c, j] += chance * value
                    drawn = value + np.sqrt(shrunk[c, j]) * np.random.standard_normal() if np.random.random() < chance else 0.0
                    if drawn != effect[c, j]:
                        for d in range(width):
                            if loading[family, c, d] != 0.0:
                                _move(left[d], gram[j], np.float32(loading[family, c, d] * (drawn - effect[c, j])))
                        effect[c, j] = drawn
    return mean / sweeps


def told(gram: np.ndarray, study: Study, curvature: np.ndarray, slope: np.ndarray, family: np.ndarray, part: float, often: np.ndarray, variance: np.ndarray,
         seed: int, sweeps: int = SWEEPS, burn: int = BURN) -> np.ndarray:
    """The exact posterior mean of the effects [copies, traits, records] on the liability, from the data of whole families [traits].

    A family of w traits has w + 1 sources of effects: each trait's own, at a record with probability ``often`` x (1 - ``part``), and
    the shared one, with probability ``often`` x ``part``. An effect z ~ N(0, ``variance``) of a source moves the score of trait d by gram x z x
    ``loading``; ``reading`` = loading x errors^-1 turns what is left of the scores into the slope of the likelihood."""
    members = np.array([np.flatnonzero(family == label) for label in np.unique(family)])
    width = members.shape[1]
    pattern = np.concatenate([np.eye(width), np.ones((1, width))])
    loading = np.array([pattern * (curvature * slope)[own] for own in members])
    reading = np.array([np.linalg.solve(study.errors[np.ix_(own, own)], one.T).T for own, one in zip(members, loading)])
    precision = np.einsum("fcd,fcd->fc", reading, loading)
    chances = np.concatenate([np.repeat(often[None] * (1.0 - part), width, axis=0), often[None] * part])
    score = np.ascontiguousarray(np.moveaxis(study.score[:, :, members], 1, 3), dtype=np.float32)
    means = _sample(gram, score, loading, reading, precision, chances, variance, sweeps, burn, seed)
    result = np.empty((score.shape[0], len(family), gram.shape[0]))
    for f, own in enumerate(members):
        result[:, own] = means[:, f, :-1] + means[:, f, -1:]
    return result


def families(name: str) -> np.ndarray:
    return np.arange(TRAITS) % (TRAITS // SCENARIOS[name][1])


def simulated(region: Region, name: str, seed: int) -> Study:
    rng = np.random.default_rng([SEED, 2, list(SCENARIOS).index(name), seed])
    shared, shape = SCENARIOS[name][0], (COPIES, region.place.size, TRAITS)
    own, common = (np.where(rng.random(shape) < ACTIVE * region.share[None, :, None] * how, rng.standard_normal(shape), 0.0) for how in (1.0 - shared, shared))
    effects = (own + common[:, :, families(name)]) * np.sqrt(HERITABILITY * region.variance)[None, :, None]
    return observed(region, effects, SHARE, np.arange(TRAITS) % (TRAITS // FAMILY), COMMON, rng)


def part(region: Region, name: str, seed: int) -> dict[str, np.ndarray]:
    """The first round of one part of the genome."""
    study, curvature, slope, often = simulated(region, name, seed), SHARE * (1.0 - SHARE), odds_per_liability(SHARE), ACTIVE * region.share
    prior = HERITABILITY * np.diag(slope**2)
    fitted = {
        "separate": posterior(region.gram, study.score, np.arange(TRAITS), study.errors, prior, curvature, often, region.variance, seed) / slope[:, None],
        "told": told(region.gram, study, curvature, slope, families(name), SCENARIOS[name][0], often, HERITABILITY * region.variance, seed),
    }
    return matrices(region, study, SHARE, fitted, "separate")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=("part", "again", "join"))
    parser.add_argument("--parts", type=Path, required=True)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[])
    parser.add_argument("--scenarios", nargs="+", choices=tuple(SCENARIOS), default=tuple(SCENARIOS))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--commit", default="")
    args = parser.parse_args()
    if args.step != "join":
        region = Region(args.cohort)
        args.parts.mkdir(parents=True, exist_ok=True)
        for seed in args.seeds:
            for name in args.scenarios:
                started = time.time()
                if args.step == "part":
                    np.savez(args.parts / f"{name}_{seed}.npz", **part(region, name, seed))
                else:
                    again(region, args.parts, name, simulated(region, name, seed), SHARE, seed)
                print(f"{name} {seed}: {time.time() - started:.0f} s", flush=True)
        return
    rows, level = [], np.arange(TRAITS) // (TRAITS // FAMILY)
    kinds = [(f"{100 * share:.2g} %", level == i) for i, share in enumerate(CASES)]
    for name, (shared, _size) in SCENARIOS.items():
        related = np.equal.outer(families(name), families(name)) & ~np.eye(TRAITS, dtype=bool) & (shared > 0.0)
        rows += joined(args.parts, name, "separate", SHARE, related, kinds, args.commit)
    report(rows, args.out)


if __name__ == "__main__":
    main()
