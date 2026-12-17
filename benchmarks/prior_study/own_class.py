"""When does a class of variants gain from a prior of its own? Exact learning, so that nothing else is in the comparison.

A class of ``--sizes`` structural variants, drawn from the region's, differs from the other records as ``KINDS`` say. Three ways to
learn the prior see the same trait. All know how the variance falls with the frequency, and each class's effects are zero or normal:

- ``together``: one share of records with an effect, and one variance per allele, for all records.
- ``own``: a share and a variance for the class and for the others.
- ``either``: in every sweep the evidence of the effects at hand decides between the two, which were as likely before. Its
  score is so the average over both, weighted by what the data say.

``best`` is told the prior the effects were drawn with.

    python -m benchmarks.prior_study.own_class --cohort <cohort/chr22> --heritability 0.05 --first-seed 0 --seeds 12 --out rows.jsonl

With ``--traits`` it takes traits of the prior study that exist already, whose effects may follow another form than the one learned
here. All structural variants are then the class.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from math import lgamma
from pathlib import Path

import numba
import numpy as np

from benchmarks.prior_study.arms import Cohort, accuracy
from benchmarks.prior_study.ceiling import (
    ALL_GIVEN,
    CAUSAL,
    conditional_terms,
    linked,
    posterior_mean,
    processor,
    read_trait,
    sweep_once,
)
from benchmarks.prior_study.medium_svs import START_STRENGTH
from benchmarks.prior_study.tagging import SV, all_counts, products
from benchmarks.prior_study.traits import ALPHA, STUDY_SEED

KINDS = {"alike": (0.01, 1.0), "between": (0.03, 3.0), "apart": (0.1, 10.0)}
"""The share of the class with an effect, and the variance of one relative to another record's. Of the others 1% have one."""
TOGETHER, OWN, EITHER = 0, 1, 2
RULES = {"together": TOGETHER, "own": OWN, "either": EITHER}


@numba.njit(cache=True, nogil=True)
def log_evidence(members: float, effects: float, squares: float) -> float:
    """Of a class's effects, with its share and its variance integrated out: every share was as likely, and the variance had the
    weight of two effects at 1 (``ceiling._learn``). ``squares`` is the sum of the effects' squares, each over its level."""
    share = lgamma(1.0 + effects) + lgamma(1.0 + members - effects) - lgamma(2.0 + members)
    return share + lgamma(1.0 + 0.5 * effects) - 0.5 * effects * np.log(2.0 * np.pi) - (1.0 + 0.5 * effects) * np.log1p(0.5 * squares)


@numba.njit(cache=True, nogil=True)
def learned_mean(gram, score, noise, level, group, rule, starts, partners, burn, sweeps, seed):
    """The effects' posterior mean, the mean share and log variance of the two classes, and how often they had one prior."""
    np.random.seed(seed)
    records = score.size
    beta, field, mean, present = np.zeros(records), score.copy(), np.zeros(records), np.zeros(records)
    conditional, offset, causal, variance = np.zeros(records), np.full(records, -np.inf), np.full(records, CAUSAL), level.copy()
    counted, learned, shared = np.zeros((2, 3)), np.zeros((2, 2)), 0
    conditional_terms(gram, noise, causal, variance, conditional, offset)
    room = int(np.diff(starts).max())
    here, there = np.empty(room), np.empty(room)
    for sweep in range(burn + sweeps):
        sweep_once(field, gram, noise, offset, conditional, beta, starts, partners, here, there, mean, present, sweep >= burn)
        counted[:] = 0.0
        for j in range(records):
            if level[j] > 0.0:
                counted[group[j], 0] += 1.0
                if beta[j] != 0.0:
                    counted[group[j], 1] += 1.0
                    counted[group[j], 2] += beta[j] ** 2 / level[j]
        one = rule == TOGETHER
        if rule == EITHER:
            whole = counted[0] + counted[1]
            apart = log_evidence(counted[0, 0], counted[0, 1], counted[0, 2]) + log_evidence(counted[1, 0], counted[1, 1], counted[1, 2]) - log_evidence(whole[0], whole[1], whole[2])
            one = np.random.random() * (1.0 + np.exp(min(apart, 700.0))) < 1.0
        for g in range(2):
            if g == 0 or not one:
                seen = counted[0] + counted[1] if one else counted[g].copy()
                share = min(max(np.random.beta(1.0 + seen[1], 1.0 + seen[0] - seen[1]), 1e-12), 1.0 - 1e-12)
                size = (2.0 + seen[2]) / np.random.chisquare(2.0 + seen[1])
            for j in range(records):
                if group[j] == g and level[j] > 0.0:
                    causal[j], variance[j] = share, size * level[j]
            if sweep >= burn:
                learned[g, 0] += share
                learned[g, 1] += np.log(size)
        conditional_terms(gram, noise, causal, variance, conditional, offset)
        shared += int(one and sweep >= burn)
    return mean / sweeps, learned / sweeps, shared / sweeps


def drawn(kind: str, size: int, seed: int, structural: np.ndarray, spread: np.ndarray, frequency: np.ndarray, heritability: float) -> dict[str, np.ndarray]:
    """A trait and its class. A seed takes the same first variants into a small class and a larger one."""
    rng = np.random.default_rng([STUDY_SEED, 7_100, seed])
    members = np.zeros(frequency.size, dtype=np.int64)
    members[rng.permutation(np.flatnonzero(structural & (spread > 0)))[:size]] = 1
    share, ratio = KINDS[kind]
    causal, fall = np.where(members == 1, share, CAUSAL), np.exp(ALPHA * np.log(2.0 * frequency * (1.0 - frequency)))
    variance = fall * np.where(members == 1, ratio, 1.0)
    variance *= heritability / np.sum(causal * variance * spread)
    effects = np.where(rng.random(causal.size) < causal, rng.standard_normal(causal.size) * np.sqrt(variance), 0.0)
    return {"group": members, "causal": causal, "variance": variance, "effects": effects}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--heritability", type=float, required=True)
    parser.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS))
    parser.add_argument("--sizes", type=int, nargs="+", default=[11, 44, 176])
    parser.add_argument("--traits", type=Path, nargs="+", help="folders of traits that exist already, all of this heritability")
    parser.add_argument("--methods", nargs="+", choices=("best", *RULES), default=["best", *RULES])
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--people", type=int, default=10_000)
    parser.add_argument("--sweeps", type=int, default=1_500)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cohort = Cohort.open(args.cohort, "truth", args.people)
    counts, structural, frequency = all_counts(cohort), cohort.variants["cls"] == SV, cohort.table["frequency"]
    trained, held = counts[:, cohort.training], counts[:, cohort.test].astype(np.float32)
    spread, noise = trained.var(axis=1), 1.0 - args.heritability
    if args.traits:
        group = (structural & (spread > 0)).astype(np.int64)
        keys = [(int(folder.name.rsplit("_s", 1)[1]), int(group.sum()), folder.name.rsplit("_", 2)[0]) for folder in args.traits]
        traits = [{**read_trait(folder), "group": group} for folder in args.traits]
        rest = np.array([trait["rest"][cohort.training] for trait in traits])
    else:
        keys = [(seed, size, kind) for seed in range(args.first_seed, args.first_seed + args.seeds) for size in args.sizes for kind in args.kinds]
        traits = [drawn(kind, size, seed, structural, spread, frequency, args.heritability) for seed, size, kind in keys]
        rest = np.array([np.random.default_rng([STUDY_SEED, 7_101, seed]).standard_normal(args.people) for seed, _size, _kind in keys]) * np.sqrt(noise)
    effects = np.array([trait["effects"] for trait in traits], dtype=np.float32)
    own_part = effects * np.array([trait["group"] for trait in traits])
    gram, scores = products(trained, effects @ trained.astype(np.float32) + rest, cohort.covariates[cohort.training])
    single, places, true, true_part = gram.astype(np.float32), linked(gram), effects @ held, own_part @ held
    fall = np.where(np.diag(gram) > 0, np.exp(ALPHA * np.log(2.0 * frequency * (1.0 - frequency))), 0.0)
    level = fall * START_STRENGTH * noise / np.mean((fall * np.diag(gram))[fall > 0])
    covariates = cohort.covariates[cohort.test]
    print(f"{args.people} people, {len(gram)} records: products done", flush=True)

    def judged(task: tuple[int, str]) -> dict:
        (at, method), started = task, time.perf_counter()
        (seed, size, kind), trait, score, burn = keys[at], traits[at], scores[:, at], args.sweeps // 5
        means, learned, shared = [], [], []
        for number in range(args.chains):
            start = 1_000 * seed + 10 * size + number
            if method == "best":
                means.append(posterior_mean(single, score, noise, trait["causal"], trait["variance"], *places, burn, args.sweeps, start, ALL_GIVEN)[0])
                continue
            mean, prior, together = learned_mean(single, score, noise, level, trait["group"], RULES[method], *places, burn, args.sweeps, start)
            means.append(mean)
            learned.append(prior)
            shared.append(together)
        shown = [mean.astype(np.float32) @ held for mean in means]
        found = np.mean(shown, axis=0, dtype=np.float64)
        r2, slope = accuracy(true[at].astype(np.float64), found, covariates)
        # Of the class's part of the genetic value, how much the score holds: 0 without the class, 1 with a perfect score.
        part, error = (values - values.mean() for values in (true_part[at].astype(np.float64), true[at] - found))
        return {
            "kind": kind, "size": size, "seed": seed, "heritability": args.heritability, "people": args.people, "method": method, "r2": r2, "slope": slope,
            "chains_r2": [accuracy(true[at].astype(np.float64), chain.astype(np.float64), covariates)[0] for chain in shown],
            "class_part": float(part.var() / true[at].astype(np.float64).var()) if effects[at].any() else 0.0, "class_held": float(1.0 - part @ error / (part @ part)) if part.any() else None,
            "with_effect": int(np.count_nonzero(own_part[at])), "learned": np.mean(learned, axis=0).tolist() if learned else None, "together": float(np.mean(shared)) if shared else None,
            "seconds": time.perf_counter() - started, "cores": 1, "python": platform.python_version(), "processor": processor(),
        }

    with ThreadPoolExecutor(args.workers) as pool, open(args.out, "a") as out:
        for row in pool.map(judged, [(at, method) for at in range(len(keys)) for method in args.methods]):
            print(json.dumps(row), file=out, flush=True)


if __name__ == "__main__":
    main()
