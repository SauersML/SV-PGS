"""The loops of a fit, compiled before it on all processors.

Numba compiles one loop at a time in a process, and a fit asks for its loops one after the other. So a machine's first fit compiled on one processor while the
others had nothing to do. Here as many processes as there are processors compile them side by side, and the fit then finds them on disk (``compiled``), as every later one does.

``loops.json`` has the loops, a row each: the kernel, the types of its arguments, and the kinds of traits whose fits need it. A loop stands after those that it calls,
and among the others the one from which the longest way leads to the end stands first. ``benchmarks/list_loops.py`` writes the file from small fits. It decides nothing but
when a loop is compiled: one that the list lacks is compiled when the fit comes to it, and one that no kernel fits any more is passed over.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import suppress
from pathlib import Path
from typing import Any

from numba.core import types
from numba.core.dispatcher import Dispatcher

from sv_pgs import compiled
from sv_pgs.artifact import code_digest
from sv_pgs.own_process import OwnProcess
from sv_pgs.progress import log, spelled, tell, timing

LOOPS = Path(__file__).with_name("loops.json")
SAID_EVERY = 5.0
"""Seconds between two lines on the screen while loops compile. Whoever waits should see that it goes on; it changes nothing else."""


def written(kind: types.Type) -> Any:
    """A type of an argument as ``loops.json`` has it. ValueError for one that no loop has had so far."""
    if isinstance(kind, types.Array) and kind.aligned and type(kind) is types.Array:
        return f"{kind.dtype} {kind.ndim}d {kind.layout}" + ("" if kind.mutable else " readonly")
    if isinstance(kind, types.BaseNamedTuple):
        return {f"{kind.instance_class.__module__}.{kind.instance_class.__qualname__}": list(map(written, kind.types))}
    if isinstance(kind, types.BaseTuple):
        return list(map(written, kind.types))
    if isinstance(kind, types.Omitted) and isinstance(kind.value, (bool, int, float, type(None))):
        return {"default": kind.value}
    if getattr(types, str(kind), None) is kind:
        return str(kind)
    raise ValueError(f"no form for {kind!r}")


def read(form: Any) -> types.Type:
    """The type that ``written`` gave this form."""
    if isinstance(form, str):
        name, *array = form.split()
        kind = getattr(types, name)
        return types.Array(kind, int(array[0].removesuffix("d")), array[1], readonly="readonly" in array) if array else kind
    if isinstance(form, list):
        return types.BaseTuple.from_types(tuple(map(read, form)))
    (name, value), = form.items()
    if name == "default":
        return types.Omitted(value)
    module, _, kind = name.rpartition(".")
    return types.BaseTuple.from_types(tuple(map(read, value)), getattr(importlib.import_module(module), kind))


def _kernel(name: str) -> Dispatcher | None:
    module, _, own = name.rpartition(".")
    with suppress(ModuleNotFoundError):
        found = getattr(importlib.import_module(module), own, None)
        return found if isinstance(found, Dispatcher) else None
    return None


def _compile(name: str, forms: Sequence[Any]) -> None:
    """Compiles the loop in this process, unless it is on disk."""
    kernel = _kernel(name)
    assert kernel is not None
    compiled.says_what_it_compiles = False
    kernel.compile(tuple(map(read, forms)))


class _Loop:
    """A row of the list for which there is a kernel."""

    def __init__(self, name: str, kernel: Dispatcher, forms: Sequence[Any]) -> None:
        self.name, self.forms, self.calls = name, forms, compiled.calls(kernel)
        self.is_kept = compiled.is_kept(kernel, tuple(map(read, forms)))


def _missing(rows: Iterable[tuple[str, Sequence[Any]]]) -> list[_Loop]:
    """The loops that aren't on disk, in the list's order. A row that belongs to another version of the package is passed over."""
    found = []
    for name, forms in rows:
        kernel = _kernel(name)
        try:
            loop = kernel and _Loop(name, kernel, forms)
        except (AttributeError, ModuleNotFoundError):  # a type of an argument is gone
            loop = None
        if loop is None:
            log(f"loops.json has {name} for arguments that it no longer takes")
        elif not loop.is_kept:
            found.append(loop)
    return found


def _side_by_side(left: list[_Loop], processes: int, folder: str) -> int:
    """Compiles the loops, each after those that it calls, and says how far it is. Gives how many it couldn't compile."""
    began, count, failed = time.monotonic(), len(left), 0
    tell(f"compiling {count} loops for this processor in {processes} processes. That happens once on a machine; later runs find them in {folder}")
    said, idle, busy = began, [OwnProcess(lambda: 1) for _ in range(processes)], dict[Future[None], tuple[_Loop, OwnProcess]]()
    helpers = tuple(idle)
    try:
        with ThreadPoolExecutor(processes) as threads:
            while busy or left and idle:
                for loop in tuple(left):
                    open_ones = {other.name for other in left} | {other.name for other, _ in busy.values()}
                    if idle and not loop.calls & open_ones:
                        left.remove(loop)
                        helper = idle.pop()
                        busy[threads.submit(helper.call, _compile, loop.name, loop.forms)] = loop, helper
                ended, _ = wait(busy, timeout=max(said + SAID_EVERY - time.monotonic(), 0.0), return_when=FIRST_COMPLETED)
                for one in ended:
                    loop, helper = busy.pop(one)
                    if (error := one.exception()) is not None:
                        # The fit compiles it when it comes to it, and says then what is wrong, if anything is.
                        failed += 1
                        log(f"{loop.name} was not compiled ahead: {type(error).__name__}: {error}")
                    if not helper.ended:
                        idle.append(helper)
                if time.monotonic() >= said + SAID_EVERY and busy:
                    said = time.monotonic()
                    tell(f"compiled {count - len(left) - len(busy)} of {count} loops after {spelled(said - began)}")
    finally:
        for helper in helpers:
            helper.close()
    timing("first_compile", time.monotonic() - began, loops=count, processes=processes, failed=failed + len(left))
    return failed + len(left)


def compile_first(kinds: Iterable[str], workers: int) -> None:
    """Has the loops that fits of traits of these ``kinds`` need compiled by up to ``workers`` processes at once; returns at once where they are on disk already."""
    rows, kinds = json.loads(LOOPS.read_text()), set(kinds)
    if not (some := next(filter(None, (_kernel(name) for name, *_ in rows)), None)):
        return
    folder = compiled.folder_of(some)
    # An empty file, named after all that the loops depend on, says that they are on disk: a look at every loop takes seconds.
    said = repr((code_digest(), LOOPS.read_bytes(), sorted(kinds), compiled.made_for(some)))
    stamp = Path(folder) / f"loops.{hashlib.sha256(said.encode()).hexdigest()}"
    if stamp.exists():
        return
    left = _missing((name, forms) for name, forms, needed_by in rows if kinds & set(needed_by))
    if left and _side_by_side(left, min(workers, len(left)), folder):
        return
    with suppress(OSError):  # the next fit looks again
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.touch()
