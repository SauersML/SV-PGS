"""Several traits' laws learned in the same reads of the genotypes, then two reads as the sampler makes them: the seconds in each part.

    python traits_beside.py COHORT STORE TRAIT WAY.TRAITS...

``set``: as the package does it, the chains of all traits that share a read go through a piece as one set. ``apart``: the same fits, each set of chains by itself.
``most64`` and ``most256``: sets of at most so many chains.
All traits have the same values and random numbers of their own, so a trait's bits can be compared from way to way."""
from __future__ import annotations

import contextlib
import copy
import gc
import hashlib
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from benchmarks.averages.learn_on_genotypes import Engine, columns_of, on_genotypes, opened, peak
from benchmarks.law_test import commit
from benchmarks.prior_regions import SEED
from sv_pgs import dual_solve, effect_law, law_learning, piece_chains, posterior_chains, side_by_side
from sv_pgs.law_learning import CHAINS, PASSES, ROUNDS, SHARE, STARTS, Starts, Trait
from sv_pgs.piece_chains import PieceChains, _OneSet, _Weighed
from sv_pgs.piece_sweeps import PieceSweeps

SOME_ROUNDS, SOME_READS = 2 * SHARE + 1, 2
"""The fewest rounds that ``learned`` takes, and as many of the sampler's reads as show their time."""


class Clock:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.restart()

    def restart(self) -> None:
        self.parts: dict[str, float] = {}
        self.phases: dict[str, tuple[float, float]] = {}
        self.laws: list[tuple[float, float]] = []

    def of(self, parts: tuple[str, ...]) -> float:
        return sum(self.parts.get(part, 0.0) for part in parts)

    def timed(self, part: str, function: Callable, inside: tuple[str, ...] = ()) -> Callable:
        """``function``, whose seconds count for ``part`` but for those of the parts ``inside``. A read is one thread's at a time."""

        def run(*arguments: Any, **options: Any) -> Any:
            began, before = time.perf_counter(), self.of(inside)
            try:
                return function(*arguments, **options)
            finally:
                self.parts[part] = self.parts.get(part, 0.0) + time.perf_counter() - began - (self.of(inside) - before)

        return run

    @contextlib.contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """From the first trait that enters to the last that leaves."""
        began = time.perf_counter()
        try:
            yield
        finally:
            with self.lock:
                first, _last = self.phases.get(name, (began, began))
                self.phases[name] = min(first, began), time.perf_counter()

    def law(self, function: Callable) -> Callable:
        def run(*arguments: Any, **options: Any) -> Any:
            began, worked = time.perf_counter(), time.thread_time()
            try:
                return function(*arguments, **options)
            finally:
                self.laws.append((time.perf_counter() - began, time.thread_time() - worked))

        return run


CLOCK = Clock()
IN_DRAWS = "setting up", "slopes"
IN_PIECE = *IN_DRAWS, "draws", "residuals"


@contextlib.contextmanager
def watched() -> Iterator[None]:
    round_of = law_learning._Rounds._round

    def round_(self: Any, turn: int, pool: Any) -> None:
        with CLOCK.phase("rounds" if turn else "first round"):
            round_of(self, turn, pool)

    read = dual_solve.one_read
    with (
        patch.object(PieceChains, "_genotypes", CLOCK.timed("tables", PieceChains._genotypes)), patch.object(_Weighed, "at", CLOCK.timed("setting up", _Weighed.at)),
        patch.object(Starts, "_gather", CLOCK.timed("slopes", Starts._gather)), patch.object(piece_chains, "_drawn", CLOCK.timed("draws", piece_chains._drawn, IN_DRAWS)),
        patch.object(PieceSweeps, "_move_by", CLOCK.timed("residuals", PieceSweeps._move_by)), patch.object(PieceChains, "_sweep_piece", CLOCK.timed("products", PieceChains._sweep_piece, IN_PIECE)),
        patch.object(_OneSet, "_sweep_those", CLOCK.timed("products", _OneSet._sweep_those, IN_PIECE)), patch.object(_OneSet, "__init__", CLOCK.timed("begin and end", _OneSet.__init__)),
        patch.object(PieceChains, "begin", CLOCK.timed("begin and end", PieceChains.begin)), patch.object(PieceChains, "end", CLOCK.timed("begin and end", PieceChains.end)),
        patch.object(dual_solve, "one_read", CLOCK.timed("whole reads", read)), patch.object(side_by_side, "one_read", CLOCK.timed("whole reads", read)),
        patch.object(effect_law.Update, "take", CLOCK.law(effect_law.Update.take)), patch.object(law_learning._Rounds, "_round", round_),
    ):
        yield


def in_sets(most: int, wanted: list[PieceChains]) -> list[list[PieceChains]]:
    """As ``piece_chains._alike``, for fits that all go together, in sets of at most ``most`` chains or of one fit."""
    each = max(1, most // max(chains.model_count for chains in wanted))
    return [wanted[at : at + each] for at in range(0, len(wanted), each)]


def main() -> None:
    cohort, store, name, *ways = sys.argv[1:]

    def work(engine: Engine) -> None:
        columns, base = columns_of(problem, engine, [])[1:]
        moment, source = engine.moments[0], engine.main.gaussian.source
        level = moment.mean_variance / float(np.exp(base).mean())
        print("READY", json.dumps({
            "commit": commit(), "records": engine.rows.size, "people": engine.people, "pieces": len(engine.stretches), "columns": columns.shape[1], "processors": len(os.sched_getaffinity(0)), "peak_gb": peak(),
        }), flush=True)

        def learnt(main: Any, traits: int, seed: int) -> str:
            starts = Starts(Trait.of(main, moment.noise), columns, base, traits * len(STARTS), CHAINS, PASSES, seed)
            laws, _means = law_learning.learned(starts, STARTS * traits, [level] * starts.count, columns.shape[1], SOME_ROUNDS, SHARE, seed)
            starts.hold_at([law["numbers"] for law in laws])
            learnt_with = starts.moving.effect.copy()
            with CLOCK.phase("sampling"):
                chains = starts.copied(traits * posterior_chains.CHAINS, posterior_chains.PASSES)
                for _read in range(SOME_READS):
                    chains.read(np.repeat(starts.noise, chains.model_count // starts.count))
            bits = hashlib.sha256()
            for values in (*(law["numbers"] for law in laws), starts.noise, learnt_with, chains.effect, chains.residuals()):
                bits.update(np.ascontiguousarray(values).tobytes())
            return bits.hexdigest()[:16]

        def one_way(kind: str, traits: int) -> str:
            bits: dict[int, str] = {}

            def run(trait: int, seat: Any) -> None:
                own = copy.copy(engine.main)
                own.gaussian = engine.main.gaussian.on(seat)
                bits[trait] = learnt(own, 1, SEED + trait)

            side_by_side.side_by_side(source, range(traits), traits, run)
            return f"{bits[0]} all {hashlib.sha256(''.join(bits[trait] for trait in range(traits)).encode()).hexdigest()[:16]}"

        for way in ways:
            kind, traits = way.split(".")
            gc.collect()
            CLOCK.restart()
            began, before = time.perf_counter(), os.times()
            with patch.object(piece_chains, "_alike", partial(in_sets, int(kind.removeprefix("most")) if kind != "apart" else 1)) if kind != "set" else contextlib.nullcontext():
                bits = one_way(kind, int(traits))
            wall, after = time.perf_counter() - began, os.times()
            phases = {phase: last - first for phase, (first, last) in CLOCK.phases.items()}
            # The package's own schedule from the parts of this one.
            whole = phases["first round"] + phases["rounds"] * (ROUNDS - 1) / (SOME_ROUNDS - 1) + phases["sampling"] * (posterior_chains.BURN + posterior_chains.READS) / SOME_READS
            print("WAY", json.dumps({
                "way": kind, "traits": int(traits), "seconds": round(wall, 1), "a whole fit": round(whole, 1), "a trait": round(whole / int(traits), 2), **{phase: round(value, 2) for phase, value in phases.items()},
                "parts": {part: round(value, 2) for part, value in CLOCK.parts.items()},
                "steps of the law": {"number": len(CLOCK.laws), "seconds": round(sum(own for own, _worked in CLOCK.laws), 2), "longest": round(max(own for own, _worked in CLOCK.laws), 2),
                                     "processor's": round(sum(worked for _own, worked in CLOCK.laws), 2)},
                "processors busy": round((after.user + after.system - before.user - before.system) / wall, 1), "peak_gb": peak(), "bits": bits,
            }), flush=True)

    with opened(Path(cohort), Path(store), name) as problem, watched():
        on_genotypes(problem, SEED, work)


if __name__ == "__main__":
    main()
