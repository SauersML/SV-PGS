"""Timestamped progress lines on stderr, with wall time since import and the process's memory."""

from __future__ import annotations

import sys
import threading
import time
import traceback
from pathlib import Path

_QUIET_SECONDS = 60.0
"""A step that runs longer than this without a progress line is named in one (``_name_long_steps``)."""
_PACKAGE = Path(__file__).resolve().parent
_start_time: float = time.monotonic()
_last_line: float = _start_time
_watch: threading.Thread | None = None


def mem() -> str:
    """The most memory this process has held so far, and what it holds now (/proc/self/status).

    What it holds now is its anonymous and shared pages: the kernel can drop a mapped file's pages, so they are left
    out. The highest resident size counts them too, and shows a peak between two lines, which a figure read when a line
    is printed misses."""
    with open("/proc/self/status", encoding="ascii") as status:
        sizes = dict(line.split(":", 1) for line in status)
    peak, anonymous, shared = (int(sizes[name].split()[0]) for name in ("VmHWM", "RssAnon", "RssShmem"))
    return f"peak {peak // 1024} MB | {(anonymous + shared) // 1024} MB"


def elapsed() -> str:
    """Wall-clock time since this module was imported."""
    seconds = time.monotonic() - _start_time
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m{seconds:.0f}s"
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours}h{minutes}m{seconds:.0f}s"


def log(message: str) -> None:
    """Print a timestamped progress line to stderr. The first one starts the watch over long steps (``_name_long_steps``)."""
    global _last_line, _watch
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp} | {elapsed()} | {mem()}] {message}", file=sys.stderr, flush=True)
    _last_line = time.monotonic()
    if _watch is None or not _watch.is_alive():
        _watch = threading.Thread(target=_name_long_steps, name="long-steps", daemon=True)
        _watch.start()


def _places_at_work() -> list[str]:
    """Where each other thread at work in this package is: its frames here, innermost first, and the innermost frame wherever it is.
    Only text leaves this function: a frame that the sleeping watch kept would keep the arrays and open files of a step that has ended."""
    frames = sys._current_frames()
    del frames[threading.get_ident()]
    places = []
    for frame in frames.values():
        stack = traceback.extract_stack(frame)
        shown = [entry for entry in stack if Path(entry.filename).resolve().is_relative_to(_PACKAGE)]
        if not shown:
            continue
        if shown[-1] is not stack[-1]:
            shown.append(stack[-1])
        places.append(" < ".join(f"{Path(entry.filename).name}:{entry.lineno} {entry.name}" for entry in reversed(shown)))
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
