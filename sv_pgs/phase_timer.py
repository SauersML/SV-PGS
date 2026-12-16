"""Parseable phase timing in the progress log, which benchmarks/profile_log.py reads into a run's phase timeline.

Each major phase ends with one line in a fixed form,

    timing: <phase> <seconds> s [<name>=<value> ...]

the phase one word, the seconds its wall time, and each extra a duration, a size, a rate, a share or a count of the
run's own work (sweeps, rounds, blocks, models), never a count of people and never a value of the data. The line is
written when the phase ends, so the phase began ``seconds`` before it and the timeline needs no start lines.

Nothing here changes what a fit computes: the lines are written beside its work, and the oracle wrapper hands every
answer through unchanged.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

from sv_pgs.progress import log

GB = 1e9
"""Bytes per GB, the unit of the timing lines' sizes (as of the progress lines')."""


def _shown(value: object) -> str:
    """An extra's value in one token: a float to four significant digits, anything else as written."""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value).replace(" ", "_")


def timing(phase: str, seconds: float, **extra: object) -> None:
    """Log the line ``timing: <phase> <seconds> s`` with each extra as ``name=value``, in its keyword order."""
    log(f"timing: {phase} {seconds:.1f} s" + "".join(f" {name}={_shown(value)}" for name, value in extra.items()))


class TimedOracle:
    """An empirical Bayes oracle (``scale_mixture_ep.fit_hyperparameters``' ``fixed_points``) that times the outer loop's
    rounds by its calls: the loop asks it once per pass, every model's trial solved together, so from one call's start to
    the next is one round, the call's own wall time that round's solve, and the rest its curvature, its hyper steps and
    its trials' bookkeeping. The curvature's share is in the round's ``eb curvature:`` lines, and whether the round was a
    halving of a refused step (the line search) in its ``joint trial at fraction`` lines: benchmarks/profile_log.py
    reads both between one round's line and the next. A round's line is written at the next call; ``close`` writes the
    last and the loop's own total. The answers pass through unchanged, so the fit is the one an unwrapped oracle gives."""

    def __init__(self, oracle: Callable[[Sequence[Any]], Sequence[Any]], phase: str = "eb") -> None:
        self._oracle = oracle
        self._phase = phase
        self._opened = time.perf_counter()
        self._round_start: float | None = None
        self._solve = 0.0
        self._solves = 0.0
        self.rounds = 0

    def __call__(self, hyperparameters: Sequence[Any]) -> Sequence[Any]:
        called = time.perf_counter()
        self._close_round(called)
        self._round_start = called
        try:
            return self._oracle(hyperparameters)
        finally:
            self._solve = time.perf_counter() - called
            self._solves += self._solve

    def _close_round(self, now: float) -> None:
        if self._round_start is None:
            return
        self.rounds += 1
        seconds = now - self._round_start
        timing(f"{self._phase}_iteration", seconds, round=self.rounds, solve=self._solve, other=seconds - self._solve)
        self._round_start = None

    def close(self) -> None:
        """The last round's line and the loop's: its wall time from this wrapper's making, its rounds and their solves."""
        now = time.perf_counter()
        self._close_round(now)
        timing(self._phase, now - self._opened, rounds=self.rounds, solve=self._solves)
