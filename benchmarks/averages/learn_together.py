"""What one more yes/no trait costs on processors when several are learned side by side, how many share a read of the genotypes, and where they wait for each other.

    python -m benchmarks.averages.learn_together WORK [--traits 1 4 15] [--rounds 65/8] [--first 96]

WORK is a folder of ``many_traits cohort``. For each number of ``--traits`` so many of its yes/no traits, from the first on, are fitted as the package fits a measured one: each learns its law
(``law_learning.learn``) and its chains go on for its posterior (``posterior_chains.sample_further``), all side by side (``side_by_side``). All of them have the same people and covariates.

A row for each number. ``seconds`` are those of the clock, ``reading`` those with a read under way and ``between`` the others, when every trait is at work of its own or waits for one that is.
``traits a read`` is a mean over the reads by their seconds, and ``busy`` how many processors were at work. A processor draws whole chains, and in a read each trait moves pieces of its own choice:
``chains at a piece`` is how many move there on average, and ``share of a read`` how much of its pieces a trait in it moves, which says what it waits for the others' pieces. With a law that begins on
``--first`` pieces of the genome the traits go on to all of it at different times; PARTS has each one's [pieces, rounds]. LEARNING and POSTERIOR divide the seconds of a trait's two phases, added up over the
traits: beside each other they wait for the same reads, so these can be more than the clock's. CALLS says how often each part ran. SAME says whether a trait has the same law to the bit whatever was beside it. R2 is
that of each trait's score with its genetic value in the people outside the fit, beyond the covariates."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from benchmarks.averages import learn_law
from benchmarks.averages.learn_on_genotypes import Engine, columns_of, judged, on_genotypes, opened, peak
from benchmarks.law_test import commit
from benchmarks.prior_regions import SEED
from benchmarks.prior_study.arms import replaced
from sv_pgs import fit_journal, law_learning, piece_chains, piece_sweeps, posterior_chains, side_by_side, yes_no_chains
from sv_pgs.fit_model import DRAW_COUNT

PARTS = {
    "tables": (piece_sweeps, "_made"), "tables laid out": (piece_sweeps._Tables, "lay"),
    "what covariates explain": (piece_chains._Weighed, "at"), "the likelihood's terms": (yes_no_chains.YesNoChains, "_tell"), "products and residuals": (piece_chains, "handed_over"), "draws": (piece_chains._OneSet, "_drawn"),
    "the likelihood anew": (law_learning.Starts, "turn"), "laws at each record": (law_learning.Starts, "hold_at"), "steps of the laws": (law_learning, "each"),
    "log odds that it explains": (law_learning.Starts, "explained"), "chains made": (law_learning.Starts, "_chains"), "sizes of the effects": (posterior_chains, "rescaled"),
}
"""The parts of a read and of a trait's own work: each name's function, without the time of the others that it calls."""


class _Parts(threading.local):
    """A thread's seconds in each ``part`` of the present phase, and in the parts within the open one."""

    def __init__(self) -> None:
        self.seconds, self.within = dict[str, float](), 0.0


_PARTS = _Parts()


@contextlib.contextmanager
def part(name: str) -> Iterator[None]:
    """The time inside counts as ``name``, but for that of the parts within it."""
    began, outside = time.perf_counter(), _PARTS.within
    _PARTS.within = 0.0
    try:
        yield
    finally:
        seconds = time.perf_counter() - began
        _PARTS.seconds[name] = _PARTS.seconds.get(name, 0.0) + seconds - _PARTS.within
        _PARTS.within = outside + seconds


@contextlib.contextmanager
def parts_apart() -> Iterator[dict[str, float]]:
    """The seconds of the parts within, by name."""
    seconds, within = _PARTS.seconds, _PARTS.within
    _PARTS.seconds = own = dict[str, float]()
    try:
        yield own
    finally:
        _PARTS.seconds, _PARTS.within = seconds, within


@contextlib.contextmanager
def timed(calls: Counter[str]) -> Iterator[None]:
    def counted(name: str, function: Callable[..., Any]) -> Callable[..., Any]:
        def call(*arguments: Any, **options: Any) -> Any:
            calls[name] += 1
            with part(name):
                return function(*arguments, **options)

        return call

    with contextlib.ExitStack() as all_of_them:
        for name, (owner, function) in PARTS.items():
            all_of_them.enter_context(replaced(owner, required=False, **{function: counted(name, getattr(owner, function))}))
        yield


class Reads:
    """When each read began and ended, what the processors had done by then, for how many traits it was, how many pieces it moved, and how many of them each trait and each chain, added up."""

    def __init__(self) -> None:
        self.spans: list[tuple[float, ...]] = []

    def timed(self, one_read: Callable[..., list[Any]]) -> Callable[..., list[Any]]:
        def read(source: Any, asked: Any) -> list[Any]:
            began, worked = time.perf_counter(), time.process_time()
            with part("the rest of a read"):
                answers = one_read(source, asked)
            ended, all_work = time.perf_counter(), time.process_time()
            moved = [(chains.model_count, chains._moving) for work, requests in asked if work is piece_chains.one_read for chains, *_rest in requests]
            self.spans.append((
                began, ended, worked, all_work, len(moved), len(set().union(*(pieces for _chains, pieces in moved))), sum(len(pieces) for _chains, pieces in moved),
                sum(chains * len(pieces) for chains, pieces in moved),
            ))
            return answers

        return read


class Together(NamedTuple):
    """Traits fitted side by side: the ``row``, the seconds of all parts in each of the two ``phases``, how often each was called, and of each trait its laws, the parts of the genome that it learned them on and its
    effects' means."""

    row: dict[str, Any]
    phases: dict[str, Counter[str]]
    calls: Counter[str]
    laws: list[np.ndarray]
    took: list[Any]
    means: list[np.ndarray]


def together(engine: Engine, columns: Any, base: np.ndarray, count: int, given: argparse.Namespace) -> Together:
    reads, calls, phases, fitted = Reads(), Counter[str](), {"learning": Counter[str](), "posterior": Counter[str]()}, dict[int, tuple[np.ndarray, Any, np.ndarray]]()

    @contextlib.contextmanager
    def phase(name: str) -> Iterator[None]:
        began = time.perf_counter()
        with parts_apart() as own:
            yield
        phases[name].update(own | {"seconds": time.perf_counter() - began})

    def fit(number: int, seat: Any) -> None:
        with phase("learning"):
            learned = law_learning.learn(engine.trait_of(number, seat), columns, base, seed=given.seed, rounds=given.rounds[0], share=given.rounds[1], first=given.first)
        with phase("posterior"):
            numbers = np.stack([law["numbers"] for law in learned.laws])
            learned.chains.hold_at(numbers)
            posterior = posterior_chains.sample_further(learned.chains, np.zeros((engine.rows.size, DRAW_COUNT), dtype=np.float32), given.seed)
        fitted[number] = numbers, learned.laws[0]["parts"], posterior.mean

    began, worked = time.perf_counter(), time.process_time()
    with replaced((side_by_side,), one_read=reads.timed(side_by_side.one_read)), timed(calls):
        side_by_side.side_by_side(engine.trait.gaussian.source, range(count), count, fit)
    seconds, work = time.perf_counter() - began, time.process_time() - worked
    begun, ended, before, after, beside, pieces, of_traits, of_chains = np.array(reads.spans).T
    lasted = ended - begun
    reading, gaps = lasted.sum(), begun[1:] - ended[:-1]
    row = {
        "traits": count, "seconds": seconds, "seconds a trait": seconds / count, "reads": len(lasted), "traits a read": beside @ lasted / reading,
        "chains at a piece": of_chains.sum() / pieces.sum(), "share of a read": of_traits.sum() / (beside * pieces).sum(),
        "reading": reading, "between": seconds - reading, "longest between": gaps.max(), "busy while reading": (after - before).sum() / reading,
        "busy between": (work - (after - before).sum()) / (seconds - reading), "peak_gb": peak(),
    }
    return Together(row, phases, calls, *(list(own) for own in zip(*(fitted[number] for number in range(count)))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("work", type=Path)
    parser.add_argument("--traits", type=int, nargs="+", default=[1, 4, 15])
    parser.add_argument("--rounds", type=learn_law.schedule, default=(law_learning.ROUNDS, law_learning.SHARE), help="ROUNDS/SHARE")
    parser.add_argument("--first", type=int)
    parser.add_argument("--seed", type=int, default=11)
    given = parser.parse_args()

    def work(engine: Engine) -> None:
        fit_journal._CURRENT.set(None)  # that of the fit around these: a journal is one fit's, and here many write beside each other
        _design, columns, base = columns_of(problem, engine, [])
        print("READY", json.dumps({"commit": commit(), "people": engine.people, "records": int(engine.rows.size), "pieces": len(engine.stretches), "processors": len(os.sched_getaffinity(0))}), flush=True)
        seen: list[np.ndarray] = []
        for count in given.traits:
            found = together(engine, columns, base, count, given)
            print("TOGETHER", json.dumps({name: round(value, 2) for name, value in found.row.items()}), flush=True)
            for phase, parts in found.phases.items():
                print(phase.upper(), json.dumps({name: round(seconds, 1) for name, seconds in parts.most_common()}), flush=True)
            print("CALLS", json.dumps(found.calls), flush=True)
            print("PARTS", json.dumps(found.took), flush=True)
            print("SAME", json.dumps([bool(np.array_equal(one, other)) for one, other in zip(seen, found.laws)]), flush=True)
            of_traits = [judged(replace(problem, values=own, genetic=true), engine, np.stack([means, means])[None])[0]["r2"] for own, true, means in zip(labels, genetic, found.means)]
            print("R2", json.dumps(of_traits), flush=True)
            seen = max(seen, found.laws, key=len)

    with np.load(given.work / "many.npz") as many:
        labels, genetic = (many[name].T[: max(given.traits)] for name in ("labels", "genetic"))
    with opened(given.work, given.work / "store", "binary") as problem:
        on_genotypes(problem, SEED, work, labels)


if __name__ == "__main__":
    main()
