"""Phase timing in the progress log, which benchmarks/profile_log.py reads into a run's timeline.

Each major phase ends with one line in a fixed form,

    timing: <phase> <seconds> s [<name>=<value> ...]

the phase one word, and each extra a duration, a size, a rate, a share or a count of the run's own work (sweeps, rounds,
blocks, models), never a count of people and never a value of the data. The phase began ``seconds`` before its line.

Nothing here changes what a fit computes."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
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


class _Parts(threading.local):
    """A thread's seconds in each ``part`` of the present round, and in the parts within the open one."""

    def __init__(self) -> None:
        self.seconds, self.within = dict[str, float](), 0.0


_PARTS = _Parts()


@contextmanager
def part(name: str) -> Iterator[None]:
    """The time inside, or in each call of a function it decorates, counts as ``name`` in the round's line, but for that of the parts within it."""
    began, outside = time.perf_counter(), _PARTS.within
    _PARTS.within = 0.0
    try:
        yield
    finally:
        seconds = time.perf_counter() - began
        _PARTS.seconds[name] = _PARTS.seconds.get(name, 0.0) + seconds - _PARTS.within
        _PARTS.within = outside + seconds


@contextmanager
def parts_apart() -> Iterator[dict[str, float]]:
    """The parts within, for the round of another process that waits for this one (``take_in``), and none of this thread's own round."""
    seconds, within = _PARTS.seconds, _PARTS.within
    _PARTS.seconds = own = dict[str, float]()
    try:
        yield own
    finally:
        _PARTS.seconds, _PARTS.within = seconds, within


def take_in(parts: dict[str, float]) -> None:
    """Counts what another process spent in ``parts`` while this thread waited for it as this thread's."""
    for name, seconds in parts.items():
        _PARTS.seconds[name] = _PARTS.seconds.get(name, 0.0) + seconds
    _PARTS.within += sum(parts.values())


class TimedOracle:
    """The empirical Bayes oracle that ``prior_search.fit_hyperparameters`` calls once per round, timed: a round lasts from one
    call's start to the next, its ``solve`` is the call itself, and ``other`` is the rest, its curvature and steps. Both are divided once more
    into every ``part`` that ran and what is ``unnamed``. A round's line is written at the next call; ``close`` writes the last one's and the whole
    loop's. The answers pass through unchanged."""

    def __init__(self, oracle: Callable[[Sequence[Any]], Sequence[Any]]) -> None:
        self._oracle = oracle
        self._opened = time.perf_counter()
        self._round_start: float | None = None
        self._solve = 0.0
        self._solves = 0.0
        self.rounds = 0

    def __call__(self, hyperparameters: Sequence[Any]) -> Sequence[Any]:
        called = time.perf_counter()
        self._close_round(called)
        self._round_start, _PARTS.seconds = called, {}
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
        parts = _PARTS.seconds
        timing("eb_iteration", seconds, round=self.rounds, solve=self._solve, other=seconds - self._solve, **parts, unnamed=seconds - sum(parts.values()))
        self._round_start = None

    def close(self) -> None:
        """The last round's line and the loop's: its wall time from this wrapper's making, its rounds and their solves."""
        now = time.perf_counter()
        self._close_round(now)
        timing("eb", now - self._opened, rounds=self.rounds, solve=self._solves)
