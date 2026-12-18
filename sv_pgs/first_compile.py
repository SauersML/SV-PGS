"""The loops of a fit, compiled before it on all processors.

Numba compiles one loop at a time in a process, and a fit asks for its loops one after the other. So a machine's first fit compiled on one processor while the
others had nothing to do. Here as many processes as there are processors compile them side by side, and the fit then finds them on disk (``compiled``), as every later one does.

``loops.json`` has a row for each loop that Python calls in a fit: the kernel, the types of its arguments, and the kinds of traits whose fits need it. The loops that take
longest stand first. What a loop calls is compiled with it and stands in no row, so the list stays right when only that changes. ``benchmarks/list_loops.py`` writes the
file from small fits. It decides nothing but when a loop is compiled: one that the list lacks is compiled when the fit comes to it, and one that is gone is passed over.
"""

from __future__ import annotations

import functools
import importlib
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Any

from numba.core import types
from numba.core.dispatcher import Dispatcher

from sv_pgs import compiled
from sv_pgs.progress import log, spelled, tell, timing

LOOPS = Path(__file__).with_name("loops.json")
_PLAIN = {str(kind): kind for kind in (*types.number_domain, types.boolean, types.none, types.npy_rng)}
_FAILED = ".failed"
"""Behind the name of a loop's file: this code can't be compiled for these arguments, so no later fit tries it ahead again."""
SAID_EVERY = 5.0
"""Seconds between two lines on the screen while loops compile. Whoever waits should see that it goes on; it changes nothing else."""


def written(kind: types.Type) -> Any:
    """A type of an argument as ``loops.json`` has it. ValueError for one that no loop has had so far."""
    if type(kind) is types.Array and kind.aligned:
        return f"{written(kind.dtype)} {kind.ndim}d {kind.layout}" + ("" if kind.mutable else " readonly")
    if isinstance(kind, types.BaseNamedTuple):
        return {f"{kind.instance_class.__module__}.{kind.instance_class.__qualname__}": list(map(written, kind.types))}
    if isinstance(kind, types.BaseTuple):
        return list(map(written, kind.types))
    if isinstance(kind, types.Omitted) and isinstance(kind.value, (bool, int, float, type(None))):
        return {"default": kind.value}
    if _PLAIN.get(str(kind)) == kind:
        return str(kind)
    raise ValueError(f"no form for {kind!r}")


def read(form: Any) -> types.Type:
    """The type that ``written`` gave this form."""
    if isinstance(form, str):
        name, *array = form.split()
        kind = _PLAIN[name]
        return types.Array(kind, int(array[0].removesuffix("d")), array[1], readonly="readonly" in array) if array else kind
    if isinstance(form, list):
        return types.BaseTuple.from_types(tuple(map(read, form)))
    (name, value), = form.items()
    if name == "default":
        return types.Omitted(value)
    module, _, kind = name.rpartition(".")
    return types.BaseTuple.from_types(tuple(map(read, value)), getattr(importlib.import_module(module), kind))


def name_of(kernel: Dispatcher) -> str:
    """Where a module of the package has the kernel: under a name, or under a number in a table of kernels (``shared_rows``)."""
    module = importlib.import_module(kernel.py_func.__module__)
    for name, value in vars(module).items():
        if value is kernel:
            return f"{module.__name__}.{name}"
        if isinstance(value, dict):
            for number, one in value.items():
                if one is kernel:
                    return f"{module.__name__}.{name}.{number}"
    raise ValueError(f"{module.__name__} has no name for {kernel.py_func.__qualname__}")


def kernel_of(name: str) -> Dispatcher:
    """The kernel that ``name_of`` gave this name. LookupError where there is none any more."""
    module, *names = name.rsplit(".", 2 if name.rpartition(".")[2].isdigit() else 1)
    try:
        found = getattr(importlib.import_module(module), names[0])
        found = found[int(names[1])] if names[1:] else found
    except (AttributeError, ModuleNotFoundError) as error:
        raise LookupError(name) from error
    if not isinstance(found, Dispatcher):
        raise LookupError(name)
    return found


def serve() -> None:
    """What each of the processes does: it compiles the loop of every line that it reads, a name and the types' forms, and answers with what went wrong. It ends with its
    input, so also when the fit is gone."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    compiled.says_what_it_compiles = False
    answers, sys.stdout = sys.stdout, sys.stderr
    for line in sys.stdin:
        name, forms = json.loads(line)
        kernel, kinds = kernel_of(name), tuple(map(read, forms))
        try:
            kernel.compile(kinds)
            wrong = ""
        except Exception as error:
            wrong = f"{type(error).__name__}: {error}"
            with suppress(OSError):  # a full disk: the next fit tries it again
                Path(compiled.file_of(kernel, kinds) + _FAILED).touch()
        print(json.dumps(wrong), file=answers, flush=True)


def _helper() -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-P", "-c", "from sv_pgs.first_compile import serve; serve()"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(path or os.getcwd() for path in sys.path), "OPENBLAS_NUM_THREADS": "1"},
    )


def _is_missing(name: str, forms: Sequence[Any]) -> bool:
    """Whether the loop is there and its compiled code isn't on disk."""
    try:
        kernel, kinds = kernel_of(name), tuple(map(read, forms))
    except (AttributeError, LookupError, ModuleNotFoundError):
        kinds = ()
    if not kinds or len(kinds) != kernel.py_func.__code__.co_argcount:
        log(f"loops.json has {name} for arguments that it no longer takes")
        return False
    file = compiled.file_of(kernel, kinds)
    return not (os.path.exists(file) or os.path.exists(file + _FAILED))


def _side_by_side(rows: Sequence[tuple[str, Sequence[Any]]], processes: int, folder: str) -> None:
    """Compiles the loops, the first ones first, and says how far it is."""
    began, left, done = time.monotonic(), iter(rows), list[str]()
    tell(f"compiling {len(rows)} loops for this processor in {processes} processes. That happens once on a machine; later runs find them in {folder}")

    def work(helper: subprocess.Popen[str]) -> None:
        assert helper.stdin is not None and helper.stdout is not None
        for row in left:
            answer = ""
            with suppress(BrokenPipeError):
                print(json.dumps(row), file=helper.stdin, flush=True)
                answer = helper.stdout.readline()
            if answer and not json.loads(answer):
                done.append(row[0])
                continue
            # The fit compiles it when it comes to it, and says then what is wrong, if anything is.
            log(f"{row[0]} was not compiled ahead: {json.loads(answer) if answer else 'its process ended'}")
            if not answer:
                return

    with ExitStack() as ended, ThreadPoolExecutor(processes) as threads:
        helpers = [_helper() for _ in range(processes)]
        for helper in helpers:
            ended.callback(helper.communicate)  # closes its pipes, also those that nobody reads any more
        try:
            running = [threads.submit(work, helper) for helper in helpers]
            while wait(running, timeout=SAID_EVERY).not_done:
                tell(f"compiled {len(done)} of {len(rows)} loops after {spelled(time.monotonic() - began)}")
            for one in running:
                one.result()
        finally:
            for helper in helpers:
                helper.kill()
    timing("first_compile", time.monotonic() - began, loops=len(rows), processes=processes, failed=len(rows) - len(done))


@functools.cache
def compile_first(kinds: frozenset[str], workers: int) -> None:
    """Has the loops that fits of traits of these ``kinds`` need compiled by up to ``workers`` processes at once, those that aren't on disk. Looks once in a process."""
    rows = [(name, forms) for name, forms, needed_by in json.loads(LOOPS.read_text()) if not kinds.isdisjoint(needed_by) and _is_missing(name, forms)]
    if rows:
        _side_by_side(rows, min(workers, len(rows)), compiled.folder_of(kernel_of(rows[0][0])))
