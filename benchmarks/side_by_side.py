"""Many fits side by side, each in a program of its own on processors of its own, and the file that gets a line from each."""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from typing import Any

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")
_WRITING = threading.Lock()


class Workers:
    """``count`` programs at a time, each with ``threads`` processors that no other one has."""

    def __init__(self, count: int, threads: int) -> None:
        processors = sorted(os.sched_getaffinity(0))
        if len(processors) <= (count - 1) * threads:
            raise SystemExit(f"{count} workers with {threads} processors each need {count * threads}; {len(processors)} are here")
        self.count, self._environment, self._free = count, os.environ | dict.fromkeys(THREADS, str(threads)), Queue()
        for worker in range(count):
            self._free.put(processors[worker * threads : (worker + 1) * threads])

    @contextlib.contextmanager
    def place(self) -> Iterator[dict[str, Any]]:
        """What ``subprocess`` takes to start a program on the processors of a worker that has nothing to do; waits until there is one."""
        mine = self._free.get()
        try:
            yield {"text": True, "env": self._environment, "preexec_fn": lambda: os.sched_setaffinity(0, mine)}
        finally:
            self._free.put(mine)

    def told(self, module: str, *arguments: str) -> Iterator[dict[str, Any]]:
        """Runs a module of ``benchmarks`` as a program in such a place and gives each line that it tells (``telling``), as it comes. If it ends with another status than 0, a last one
        says so: ``{"status": -9, "last": the last lines of its errors}``."""
        with self.place() as place, tempfile.TemporaryFile("w+") as errors:
            with subprocess.Popen([sys.executable, "-m", f"benchmarks.{module}", *arguments], stdout=subprocess.PIPE, stderr=errors, **place) as program:
                for text in program.stdout:
                    if text.endswith("\n"):  # else it ended in the middle of the line
                        yield json.loads(text)
            if program.returncode:
                errors.seek(0)
                yield {"status": program.returncode, "last": errors.read().splitlines()[-8:]}

    def each(self, work: Callable[[Any], object], tasks: Iterable[Any]) -> None:
        """``work`` on every task, in their order. The first error ends it, once the tasks that have begun are through."""
        with ThreadPoolExecutor(self.count) as pool:
            list(pool.map(work, tasks))


def telling() -> Callable[[object], None]:
    """What a program that ``Workers.told`` runs tells its lines with. Whatever else is printed from now on goes to the errors."""
    lines = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    return lambda line: print(json.dumps(line), file=lines, flush=True)


def add(path: Path, line: Mapping[str, object]) -> None:
    """One more line for the file ``path``, whole also when several threads write."""
    with _WRITING, path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line) + "\n")


def read(path: Path) -> list[dict]:
    """The lines of the file ``path``, without a last one that another run is still writing."""
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text[: text.rfind("\n") + 1].splitlines()]
