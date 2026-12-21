"""What a run says of itself: ``tell`` to the person who runs it, ``log`` to whoever looks into it later. Both go to stderr, with wall time since import and the process's
memory, until ``kept_in`` names a file: from then on the file has every line, and the screen only what is told.

Each major phase ends with one line in a fixed form, which benchmarks/profile_log.py reads into a run's timeline,

    timing: <phase> <seconds> s [<name>=<value> ...]

the phase one word, and each extra a duration, a size, a rate, a share or a count of the run's own work (sweeps, rounds,
blocks, models), never a count of people and never a value of the data. The phase began ``seconds`` before its line."""

from __future__ import annotations

import faulthandler
import os
import re
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from pathlib import Path
from typing import Any

# One minute without a progress line; only the log reads it.
_QUIET_SECONDS = 60.0
"""A step that runs longer than this without a progress line is named in one (``_name_long_steps``)."""
_PACKAGE = Path(__file__).resolve().parent
_FRAME = re.compile(r'^  File "(.*)", line (\S+) in (.*)$', re.MULTILINE)
_FILE = "SV_PGS_LOG"
"""The environment variable with the log's file, which the processes that a run starts have too."""
_ABOUT: ContextVar[str] = ContextVar("about", default="")
"""What stands in the head of a line for what it is about."""
_start_time: float = time.monotonic()
_last_line: float = _start_time
_watch: threading.Thread | None = None


def began() -> float:
    """When the run began, on the clock that every process of the machine reads (``time.monotonic``)."""
    return _start_time


def begin_at(moment: float) -> None:
    """This process belongs to a run that ``began`` at ``moment``."""
    global _start_time
    _start_time = moment


helpers: dict[int, Callable[[], int]] = {}
"""The processes that compute for this one (``own_process``), by their numbers, each with what says how many bytes of shared memory it has and this one
hasn't any more."""


def process_sizes(*names: str, process: int | str = "self") -> list[int]:
    """A process's sizes in bytes by their names in /proc/<process>/status."""
    with open(f"/proc/{process}/status", encoding="ascii") as status:
        sizes = dict(line.split(":", 1) for line in status)
    # Bytes in the kB of /proc/self/status (proc(5)).
    return [1024 * int(sizes[name].split()[0]) for name in names]


def process_bytes() -> int:
    """What this process and its ``helpers`` hold now: its anonymous and shared pages, their anonymous ones, and the shared ones that only they have. The
    kernel can drop a mapped file's pages, so they are left out."""
    held = sum(process_sizes("RssAnon", "RssShmem"))
    for helper, alone in list(helpers.items()):
        with suppress(FileNotFoundError, ProcessLookupError, KeyError):  # it has just ended
            held += process_sizes("RssAnon", process=helper)[0] + alone()
    return held


def mem() -> str:
    """The most memory this process has held so far, and what it holds now (``process_bytes``). The highest resident size counts a mapped file's pages
    too, and shows a peak between two lines, which a figure read when a line is printed misses."""
    if sys.platform == "darwin":
        # macOS reports the peak in bytes but lacks Linux's anonymous/shared breakdown.
        import resource

        return f"peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 20} MB"
    peak, = process_sizes("VmHWM")
    return f"peak {peak >> 20} MB | {process_bytes() >> 20} MB"


def elapsed() -> str:
    """Wall-clock time since this module was imported."""
    return spelled(time.monotonic() - _start_time)


def spelled(seconds: float) -> str:
    """A time as a person reads it."""
    # 60: seconds per minute and minutes per hour.
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m{seconds:.0f}s"
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours}h{minutes}m{seconds:.0f}s"


@contextmanager
def kept_in(file: Path) -> Iterator[None]:
    """Every line is added to ``file`` meanwhile, and the screen shows only what is told."""
    before = os.environ.get(_FILE)
    os.environ[_FILE] = str(file.absolute())
    try:
        yield
    finally:
        os.environ.pop(_FILE)
        if before is not None:
            os.environ[_FILE] = before


@contextmanager
def about(name: str) -> Iterator[None]:
    """Every line from here has ``name`` in its head meanwhile: fits side by side say the same things. A thread started inside sees it only through ``contextvars.copy_context``."""
    before = _ABOUT.set(f" | {name}")
    try:
        yield
    finally:
        _ABOUT.reset(before)


def tell(message: str) -> None:
    """Say something to the person who runs this, and note it in the log."""
    if _FILE in os.environ:
        sys.stderr.write(f"[{elapsed()}{_ABOUT.get()}] {message}\n")
        sys.stderr.flush()
    log(message)


def log(message: str) -> None:
    """Write a timestamped line. The first one starts the watch over long steps (``_name_long_steps``)."""
    global _last_line, _watch
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    # In one write, so that lines of several threads don't run into each other.
    line = f"[{timestamp} | {elapsed()}{_ABOUT.get()} | {mem()}] {message}\n"
    if _FILE in os.environ:
        with open(os.environ[_FILE], "a", encoding="utf-8") as file:
            file.write(line)
    else:
        sys.stderr.write(line)
        sys.stderr.flush()
    _last_line = time.monotonic()
    if _watch is None or not _watch.is_alive():
        _watch = threading.Thread(target=_name_long_steps, name="long-steps", daemon=True)
        _watch.start()


def _places_at_work() -> list[str]:
    """Where each other thread at work in this package is: its frames here, innermost first, and the innermost frame wherever it is.
    The interpreter writes them down itself. A frame in this thread's hands, however briefly, would keep the arrays and open files of a
    step that has ended, and the genotypes that are being read could not grow in place (``shared_codes``)."""
    package = Path(str(_PACKAGE).encode("ascii", "backslashreplace").decode())  # as the interpreter writes a name
    with tempfile.TemporaryFile() as written:
        faulthandler.dump_traceback(written)
        written.seek(0)
        threads = written.read().decode().split("\n\n")
    places = []
    for thread in threads:
        stack = [(Path(file), line, name) for file, line, name in _FRAME.findall(thread)]
        shown = [entry for entry in stack if entry[0].resolve().is_relative_to(package)]
        if thread.startswith("Current thread") or not shown or shown[0][0].name == "own_process.py":
            continue  # who waits there waits for another process, which says itself where it is
        if shown[0] is not stack[0]:
            shown.insert(0, stack[0])
        places.append(" < ".join(f"{file.name}:{line} {name}" for file, line, name in shown))
    return places


def _name_long_steps() -> None:
    """After every ``_QUIET_SECONDS`` without a progress line, log ``_places_at_work``. A process that is not in the package writes
    nothing."""
    global _last_line
    while True:
        time.sleep(max(_last_line + _QUIET_SECONDS - time.monotonic(), 0.0))
        if time.monotonic() - _last_line < _QUIET_SECONDS:
            continue
        _last_line = time.monotonic()
        for place in _places_at_work():
            log(f"still at {place}")


GB = 1e9
"""Bytes per GB, the unit of the lines' sizes."""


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
