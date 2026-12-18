"""Whether a yes/no trait needs correlations of its own between the records, or everybody's do wherever the two are close.

    python -m benchmarks.averages.own_correlations COHORT STORE TRAIT... [--ways own beyond:.03 carriers:1000 none] [--runs 3] [--chains 16] [--burn 3] [--kept 12]

COHORT and STORE are those of ``learn_on_genotypes``, each TRAIT a yes/no one of the cohort, whose true law is held. A trait's people have weights, so its records have correlations of their own among
them. The chains go by these only within a visit of a piece, and every visit begins from the exact residuals. ``own``: all correlations are the trait's own; ``none``: all are everybody's;
``beyond:D``: its own where that is further than D from everybody's; ``carriers:N``: its own where fewer than N people carry the rarer record of the two. The first way is what the others are held
against. Each has ``--runs`` runs of two groups of ``--chains`` with random numbers of their own.

PAIRS: of the pairs of records in a piece, by how many people carry the rarer one, the share whose own correlation is further than each number of ``FAR`` from everybody's.
RUN: what a run took and its r2. WAY: ``apart`` is the squared distance of the scores' mean in people outside the fit from that of the first way, over the score's variance, without the chains' error; ``r2`` is
that of endlessly many such chains with the genetic value beyond the covariates, and ``less`` the first way's less this one. Each error comes from leaving out one half of a group of chains after the
other."""
from __future__ import annotations

import argparse
import gc
import json
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np

from benchmarks.averages.learn_on_genotypes import Engine, columns_of, on_genotypes, opened, peak, scores_of, true_law
from benchmarks.averages.same_people import noiseless
from benchmarks.judge import beyond
from benchmarks.law_test import commit
from benchmarks.machine import processor
from benchmarks.prior_regions import SEED, Problem
from benchmarks.prior_study.arms import replaced
from sv_pgs import law_learning
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.piece_sweeps import _UNIT, _MovedTables, _Tables, _tables

GROUPS, TURNS = 2, 2
"""Groups of chains a run, as a trait's law has starts, and how often its likelihood is written anew before the reads that ``law_learning.averaged`` takes."""
FAR, CARRIERS = (0.003, 0.01, 0.03, 0.1), (100, 1_000, 10_000)


class Mixed:
    """Tables with a trait's own correlations in one of the ways, and else everybody's; ``far`` counts the pairs by the carriers of the rarer record and by ``FAR``, as the last tables had them."""

    def __init__(self, engine: Engine, way: str) -> None:
        self.way, self.people, self.source = way.partition(":"), engine.people, engine.trait.gaussian.source
        self.far: dict[int, np.ndarray] = {}

    def made(self, make: Callable[[_Tables, int], tuple[np.ndarray, ...]], own: _Tables, piece: int) -> tuple[np.ndarray, ...]:
        """What ``make`` leaves of ``piece`` for a trait: the triangle of its table or, where the piece was moved, what lies across the border in it. Everybody's own stays as it is."""
        found, *beside = make(own, piece)
        everybody = _tables(self.source, own._pieces)
        if own is everybody:
            return found, *beside
        everybody.table(piece)
        distance = np.abs(found.astype(np.int32) - everybody.kept(piece)[0])
        if isinstance(own, _MovedTables):
            left, right = (self._carriers(own._first._seen[there.piece].codes.scales[there.records]) for there in own._seen[piece].lying)
            rarer = np.minimum.outer(left, right).reshape(found.shape)
        else:
            carriers = self._carriers(own._seen[piece].codes.scales)
            rarer = np.minimum.outer(carriers, carriers)[np.tril_indices(carriers.size)]
            self.far[piece] = self._counted(distance, rarer)
        return np.where(self._keeps(distance, rarer), found, everybody.kept(piece)[0]), *beside

    def _carriers(self, scales: np.ndarray) -> np.ndarray:
        """About how many people carry records of these standard deviations."""
        return self.people * np.square(scales / CODES_PER_DOSAGE)

    def _keeps(self, distance: np.ndarray, rarer: np.ndarray) -> np.ndarray:
        """Which pairs have the trait's own correlation."""
        match self.way:
            case "own", _, _:
                return np.ones(distance.shape, dtype=bool)
            case "none", _, _:
                return np.zeros(distance.shape, dtype=bool)
            case "beyond", _, most:
                return distance > float(most) / _UNIT
            case "carriers", _, most:
                return rarer < float(most)
        raise ValueError(f"no way {''.join(self.way)}")

    def _counted(self, distance: np.ndarray, rarer: np.ndarray) -> np.ndarray:
        """[classes of carriers, pairs and those beyond each of ``FAR``]"""
        classes = np.searchsorted(CARRIERS, rarer, side="right")
        return np.stack([np.bincount(classes[distance > least / _UNIT] if least else classes, minlength=len(CARRIERS) + 1) for least in (0.0, *FAR)], axis=1)


def apart(first: np.ndarray, second: np.ndarray) -> float:
    """The squared distance of what the halves of the ``first`` way and of the ``second`` have in common [halves, people], over the variance of the first one's: two halves' errors have nothing to do
    with each other."""

    def common(scores: np.ndarray, others: np.ndarray) -> float:
        products = scores @ others.T
        return float(products.sum() - np.trace(products)) / (len(scores) * (len(scores) - 1))

    between = float(first.mean(axis=0) @ second.mean(axis=0))
    return (common(first, first) + common(second, second) - 2.0 * between) / common(first, first)


def with_error(number: Callable[[np.ndarray, np.ndarray], float], first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    """``number`` of both ways' halves, and its error."""
    count = min(len(first), len(second))
    left = np.array([number(np.delete(first, half, axis=0), np.delete(second, half, axis=0)) for half in range(count)])
    return round(number(first, second), 6), round(float(np.sqrt((count - 1) * np.square(left - left.mean()).mean())), 6)


def compared(problem: Problem, engine: Engine, given: argparse.Namespace, trait: str) -> None:
    (columns, base), slope = columns_of(problem, engine, [])[1:], float(np.load(given.cohort / "traits.npz").get(f"slope_{trait}", 1.0))
    law = true_law(given.cohort / "laws" / f"{trait}.true.npz", engine, slope)
    if law is None or engine.trait.labels is None:
        raise ValueError(f"{trait} has to be a yes/no trait whose true law has two parts")
    truth, scores = beyond(problem.covariates[problem.test], problem.genetic[problem.test]), dict[str, list[np.ndarray]]()
    print("READY", trait, json.dumps({
        "commit": commit(), "processor": processor(), "records": int(engine.rows.size), "people": engine.people, "cases": int(engine.trait.labels.sum()), "outside": int(problem.test.size), "peak_gb": peak(),
    }), flush=True)

    def run(way: str, number: int) -> None:
        began, mixed = time.perf_counter(), Mixed(engine, way)
        with replaced(_Tables, _made=partial(mixed.made, _Tables._made)), replaced(_MovedTables, required=False, _made=partial(mixed.made, _MovedTables._made)):
            starts = law_learning.Starts(engine.trait, columns, base, GROUPS, given.chains, law_learning.PASSES, given.seed + 100 * number + given.ways.index(way))
            starts.hold([law] * GROUPS)
            for _turn in range(TURNS):
                starts.turn()
                starts.read()
            own = scores_of(problem, engine, law_learning.averaged(starts, given.burn, given.kept)).reshape(2 * GROUPS, -1)
        scores.setdefault(way, []).append(own)
        if len(scores) == len(scores[way]) == 1:
            pairs = sum(mixed.far.values())
            print("PAIRS", trait, json.dumps({
                name: {"pairs a record": round(int(row[0]) / engine.rows.size, 1), **{f"beyond {least}": round(int(count) / max(int(row[0]), 1), 6) for least, count in zip(FAR, row[1:], strict=True)}}
                for name, row in zip((*(f"below {most:,} carriers" for most in CARRIERS), "more", "all"), (*pairs, pairs.sum(axis=0)), strict=True)
            }), flush=True)
        print("RUN", trait, json.dumps({"way": way, "run": number, "seconds": round(time.perf_counter() - began, 1), "r2": round(noiseless(own, truth), 5), "peak_gb": peak()}), flush=True)

    for number in range(given.runs):
        for way in given.ways:
            run(way, number)
            gc.collect()
        if number == 0:
            continue
        first = np.concatenate(scores[given.ways[0]])
        # The first way's own runs, one against the others, are what no way can be nearer than.
        print("WAY", trait, json.dumps({"way": f"{given.ways[0]}, its last run", "runs": number, "apart": with_error(apart, np.concatenate(scores[given.ways[0]][:-1]), scores[given.ways[0]][-1])}), flush=True)
        for way in given.ways[1:]:
            own = np.concatenate(scores[way])
            print("WAY", trait, json.dumps({
                "way": way, "runs": number + 1, "apart": with_error(apart, first, own), "r2": round(noiseless(own, truth), 5),
                "less": with_error(lambda one, other: noiseless(one, truth) - noiseless(other, truth), first, own),
            }), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("traits", nargs="+")
    parser.add_argument("--ways", nargs="+", default=["own", "beyond:0.03", "carriers:1000", "none"])
    for name, number in (("runs", 3), ("chains", 16), ("burn", 3), ("kept", 12), ("seed", 11)):
        parser.add_argument(f"--{name}", type=int, default=number)
    given = parser.parse_args()
    for trait in given.traits:
        with opened(given.cohort, given.store, trait) as problem:
            on_genotypes(problem, SEED, lambda engine, problem=problem, trait=trait: compared(problem, engine, given, trait))


if __name__ == "__main__":
    main()
