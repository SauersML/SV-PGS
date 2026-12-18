"""What do traits gain when they learn together what the records' annotations do, each with a distance of its own from what they do in all?

    python -m benchmarks.averages.learn_crowd COHORT OUT --crowd TRAIT TRAIT ... [--crowd TRAIT ...] [--seeds 1 2 3] [--rounds 60]
    python -m benchmarks.law_test test COHORT TABLE TRAIT=OUT/TRAIT.few.1.npz ...

Every trait samples its effects under a law of its own, as ``law_by_size`` does it, and after each round the laws of a crowd take one step together (``shared_step``). A crowd of one trait goes the same way:
that is the trait alone, and with next to no distance (``--apart 0.001 0.001``) it is what ``effect_law.Update`` learns from it. Each crowd learns from two starts on different sides of the answer, ``few`` and ``many`` records that act, which never see each other, and each start once for every seed, which
differ by the sampler's chance alone. ``law_by_size`` learns from ``few``, so that is the law to compare; the others say how far it can be trusted.

OUT gets a law for each trait, start and seed, labelled "crowd SEED" or "crowd SEED from many", and ``CROWD.START.SEED.rounds.npz`` with all that each round had. For measured traits. Neither the true laws nor the true genetic values are read."""
from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from itertools import product
from pathlib import Path

import numpy as np

from benchmarks.averages.law_by_size import Laws, started, swept
from benchmarks.averages.learn_law import Products, columns_of, each, spread_of
from benchmarks.averages.shared_step import SPREAD as APART
from benchmarks.averages.shared_step import Shared, moved, shared
from benchmarks.judge import beyond
from benchmarks.law_test import commit, write_law
from benchmarks.simulate import CODES_PER_ALLELE
from sv_pgs.annotation_design import LawColumns
from sv_pgs.effect_law import SHARES, SPREAD, TRAIT, Update, positive, said

STARTS = ("few", "many")


@dataclass
class Crowd:
    """Traits whose laws move together, from one start, each with one chain."""

    traits: Sequence[int]
    start: str
    seed: int
    chains: range
    updates: list[Update]
    first_draw: int
    """The seed of ``shared`` in the first round."""
    apart: tuple[float, float]
    rounds: list[dict[str, np.ndarray]] = field(default_factory=list)
    """What each round had: the ``numbers`` that it ran with [traits, numbers], their ``slope`` and its sampling ``error``, the diagonal of their ``information``, and ``Shared``'s ``common``, ``matters`` and ``held``."""

    def take(self, slopes: list[list[np.ndarray]]) -> None:
        """The next laws, from each trait's slopes by stretch."""
        slope, error = [], []
        for update, stretches in zip(self.updates, slopes, strict=True):
            for at, own in enumerate(stretches):
                update.last[at, :, : own.shape[1]], update.given[at, : own.shape[1]] = own, True
            whole, fresh, chance = said(update.last, update.given)
            # 0.7, 0.3 and 60 below: ``Update.take``'s.
            update.matrix = fresh if update.matrix is None else 0.7 * update.matrix + 0.3 * fresh
            slope.append(whole)
            error.append(np.sqrt(np.diag(chance)))
        numbers, matrix = np.stack([update.numbers for update in self.updates]), np.stack([positive(update.matrix) for update in self.updates])
        turn = len(self.rounds)
        found: Shared = shared(matrix, np.stack(slope), numbers, np.stack([update.centre for update in self.updates]), 60, self.first_draw + turn, self.apart)
        self.rounds.append({"numbers": numbers, "slope": np.stack(slope), "error": np.stack(error), "information": np.diagonal(matrix, axis1=1, axis2=2).copy(),
                            "common": found.common, "matters": found.matters, "held": found.held})
        for update, own in zip(self.updates, moved(numbers, found.mean, turn >= self.updates[0].rounds // 2), strict=True):
            update.numbers = own

    def late(self, name: str) -> np.ndarray:
        """The mean over the second half of the rounds so far."""
        return np.mean([one[name] for one in self.rounds[len(self.rounds) // 2 :]], axis=0)

    def unrest(self) -> tuple[float, float]:
        """What the columns' slopes and the prior still differ by in the second half of the rounds, as the largest step that would close it: in one trait's d, and in u, where all traits' slopes add up."""
        left, stiff = self.late("slope")[:, len(TRAIT) :] - self.late("held"), self.late("information")[:, len(TRAIT) :]
        return float(np.abs(left / (stiff + np.repeat(self.apart, stiff.shape[1] // 2) ** -2.0)).max()), float(np.abs(left.sum(axis=0) / stiff.sum(axis=0)).max())


def learn(products: list[Products], crowds: Sequence[Sequence[int]], columns: np.ndarray, base: np.ndarray, seeds: Sequence[int], rounds: int, sweeps: int, pool: ThreadPoolExecutor,
          apart: tuple[float, float] = APART, middle: np.ndarray | None = None, minutes: float = np.inf) -> list[Crowd]:
    """``products``: one for each trait. ``crowds``: which traits learn together. A crowd's two starts stand one after the other. ``middle`` [2 columns]: where the prior of
    the common part has its middle, 0 if not given, in the numbers' own unit; the laws begin there."""
    began, first = time.perf_counter(), products[0]
    levels, runs, chain_of = list(pool.map(Products.level, products)), [], []
    for traits, seed, start in product(crowds, seeds, STARTS):
        updates = [Update(start, levels[trait], columns.shape[1], len(first.stretches), rounds, seed) for trait in traits]
        for update in updates:
            update.numbers[len(TRAIT) :] = update.centre[len(TRAIT) :] = 0.0 if middle is None else middle
        runs.append(Crowd(traits, start, seed, range(len(chain_of), len(chain_of) + len(traits)), updates, 1_000_000 * seed + 1_000 * len(runs), apart))
        chain_of += traits
    chains, laws, everywhere = [products[trait] for trait in chain_of], Laws(len(chain_of), first), range(len(first.stretches))
    (effects, explained), pieces = started(chains), np.full((len(chain_of), len(everywhere)), runs[0].updates[0].pieces)
    own = [(chain, update) for run in runs for chain, update in zip(run.chains, run.updates, strict=True)]
    for turn in range(rounds):
        list(pool.map(lambda one: laws.put([one[0]], everywhere, each(one[1].numbers, columns, base), slice(0, len(base))), own))
        slopes, _means = swept(chains, laws, effects, explained, sweeps if turn == 0 else sweeps // 8, sweeps, 100_000_000 * (seeds[0] + 1) + 1_000_000 * turn, pool, columns, pieces)
        list(pool.map(lambda run: run.take([[slopes[chain, at] for at in everywhere] for chain in run.chains]), runs))
        lasted = (time.perf_counter() - began) / 60
        if turn == 2 and lasted * rounds / 3 > minutes:
            raise SystemExit(f"{rounds} rounds would take {lasted * rounds / 3:.0f} minutes")
        if turn < 3 or turn % 10 == 9:
            for few, many in zip(runs[::2], runs[1::2], strict=True):
                far = np.abs(few.late("numbers") - many.late("numbers"))
                print("ROUND", turn + 1, f"crowd {few.traits[0]} of {len(few.traits)}, seed {few.seed}: many less few, the traits' own {far[:, : len(TRAIT)].max():.2f}, columns {far[:, len(TRAIT) :].max():.2f}, common part",
                      f"{np.abs(few.late('common') - many.late('common')).max():.2f}; step left in a trait and in the common part, few {few.unrest()[0]:.3f} {few.unrest()[1]:.3f}, many {many.unrest()[0]:.3f} {many.unrest()[1]:.3f}",
                      f"[{lasted:.1f} min]", flush=True)
    return runs


def written(path: Path, numbers: np.ndarray, columns: np.ndarray, base: np.ndarray, products: Products, **notes) -> None:
    """The law of a trait's ``numbers`` as ``law_test`` reads it, in the trait's own unit per allele."""
    (chance, middle, width, small), diagonal = each(numbers, columns, base), np.diag(products.gram).astype(np.float64)
    scale = np.exp(small - numbers[3]) * CODES_PER_ALLELE**2 * products.people / np.maximum(diagonal, 1.0) * (diagonal > 0.0)
    write_law(path, np.column_stack([1.0 - chance, chance[:, None] * SHARES]), np.arange(chance.size), np.exp(np.concatenate([[numbers[3]], numbers[1] + width * SPREAD])), scale, "trait", numbers=numbers, commit=commit(), **notes)


def read(cohort: Path, names: Sequence[str]) -> tuple[list[Products], LawColumns, np.ndarray, np.ndarray]:
    """The products of measured traits, and the records' ``columns_of``."""
    records, person, values, scores = dict(np.load(cohort / "records.npz")), np.load(cohort / "people.npz"), np.load(cohort / "traits.npz"), np.load(cohort / "scores.npz")
    gram, training = np.load(cohort / "gram.npy"), person["training"]
    people, covariates = int(training.sum()), person["covariates"][training]
    first, products = Products.of(gram, scores[names[0]], 1.0, people, 1), []
    for name in names:
        trait = values[name][training].astype(np.float64)
        if np.isin(trait, (0.0, 1.0)).all():
            raise ValueError(f"{name} is a yes/no trait")
        products.append(replace(first, scores=scores[name].astype(np.float64), square=float(beyond(covariates, trait).var()) * people))
    return products, *columns_of(records, spread_of(gram, people), people)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("out", type=Path, help="a folder for the laws")
    parser.add_argument("--crowd", nargs="+", action="append", required=True, metavar="TRAIT", help="traits that learn together; give it once for each crowd")
    parser.add_argument("--apart", type=float, nargs=2, default=APART, metavar=("CHANCE", "VARIANCE"), help="how far a column's two numbers lie apart between the traits of a crowd")
    parser.add_argument("--middle", type=Path, help="a JSON file, {column: [chance, variance]}: the middles of the common part's prior where they aren't 0")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3], help="each start learns once with each. The first names the sampler's random numbers, for a hundred rounds; those of the next number follow")
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--sweeps", type=int, default=40)
    parser.add_argument("--minutes", type=float, default=np.inf, help="stop after three rounds if all would take longer than this")
    given = parser.parse_args()
    began, names = time.perf_counter(), [name for crowd in given.crowd for name in crowd]
    if len(set(names)) < len(names):
        parser.error("a trait stands in two crowds")
    products, design, columns, base = read(given.cohort, names)
    print("READ", len(base), "records", products[0].people, "people", len(names), "traits", f"{time.perf_counter() - began:.0f} s", flush=True)
    published = json.loads(given.middle.read_text()) if given.middle else {}
    if set(published) - set(design.names):
        parser.error(f"no such column: {sorted(set(published) - set(design.names))}")
    middle = np.array([published.get(name, (0.0, 0.0)) for name in design.names]).T.ravel()
    at = {name: place for place, name in enumerate(names)}
    with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        runs = learn(products, [[at[name] for name in crowd] for crowd in given.crowd], columns, base, given.seeds, given.rounds, given.sweeps, pool, tuple(given.apart), middle, given.minutes)
    given.out.mkdir(parents=True, exist_ok=True)
    for run in runs:
        own = [names[trait] for trait in run.traits]
        print("LEARNED", own[0], "of", len(own), run.start, run.seed, "common part, chance and variance and whether it matters:",
              {name: [round(float(value), 2) for value in three] for name, *three in zip(design.names, *run.late("common").reshape(2, -1), run.late("matters"))}, flush=True)
        np.savez(given.out / f"{own[0]}.{run.start}.{run.seed}.rounds.npz", traits=own, names=design.names, commit=commit(), **{name: np.stack([one[name] for one in run.rounds]) for name in run.rounds[0]})
        # What ``Update.found`` hands out too: the mean of the laws that the second half of the rounds ran with.
        for name, numbers in zip(own, np.mean([one["numbers"] for one in run.rounds[given.rounds // 2 :]], axis=0), strict=True):
            written(given.out / f"{name}.{run.start}.{run.seed}.npz", numbers, columns, base, products[0], learned_from=np.array(design.names), label=f"crowd {run.seed}" + (" from many" if run.start == "many" else ""))
    print(f"DONE [{time.perf_counter() - began:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
