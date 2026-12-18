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
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from numba.core import types
from numba.core.dispatcher import Dispatcher

from sv_pgs import compiled
from sv_pgs.own_process import OwnProcess
from sv_pgs.progress import log, spelled, tell, timing

LOOPS = Path(__file__).with_name("loops.json")
_PLAIN = {str(kind): kind for kind in (*types.number_domain, types.boolean, types.none, types.npy_rng)}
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


def _compile(name: str, forms: Sequence[Any]) -> None:
    """Compiles the loop in this process, unless it is on disk."""
    compiled.says_what_it_compiles = False
    kernel_of(name).compile(tuple(map(read, forms)))


def _is_missing(name: str, forms: Sequence[Any]) -> bool:
    """Whether the loop is there and its compiled code isn't on disk."""
    try:
        return not compiled.is_kept(kernel_of(name), tuple(map(read, forms)))
    except (AttributeError, LookupError, ModuleNotFoundError):
        log(f"loops.json has {name} for arguments that it no longer takes")
        return False


def _side_by_side(rows: Sequence[tuple[str, Sequence[Any]]], processes: int, folder: str) -> None:
    """Compiles the loops, the first ones first, and says how far it is."""
    began, left, done = time.monotonic(), iter(rows), list[str]()
    tell(f"compiling {len(rows)} loops for this processor in {processes} processes. That happens once on a machine; later runs find them in {folder}")
    helpers = [OwnProcess(lambda: 1) for _ in range(processes)]

    def work(helper: OwnProcess) -> None:
        for name, forms in left:
            try:
                helper.call(_compile, name, forms)
                done.append(name)
            except Exception as error:
                # The fit compiles it when it comes to it, and says then what is wrong, if anything is.
                log(f"{name} was not compiled ahead: {type(error).__name__}: {error}")
                if helper.ended:
                    return

    with ThreadPoolExecutor(processes) as threads:
        try:
            running = [threads.submit(work, helper) for helper in helpers]
            while wait(running, timeout=SAID_EVERY).not_done:
                tell(f"compiled {len(done)} of {len(rows)} loops after {spelled(time.monotonic() - began)}")
        finally:
            for helper in helpers:
                helper.close()
    timing("first_compile", time.monotonic() - began, loops=len(rows), processes=processes, failed=len(rows) - len(done))


@functools.cache
def compile_first(kinds: frozenset[str], workers: int) -> None:
    """Has the loops that fits of traits of these ``kinds`` need compiled by up to ``workers`` processes at once, those that aren't on disk. Looks once in a process."""
    rows = [(name, forms) for name, forms, needed_by in json.loads(LOOPS.read_text()) if not kinds.isdisjoint(needed_by) and _is_missing(name, forms)]
    if rows:
        _side_by_side(rows, min(workers, len(rows)), compiled.folder_of(kernel_of(rows[0][0])))
