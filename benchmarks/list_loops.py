"""Writes sv_pgs/loops.json, the loops that a machine's first fit has compiled on all processors before it begins (``sv_pgs.first_compile``).

    python -m benchmarks.list_loops

Small fits of a measured and of a yes/no trait, each kind in a process of its own that finds nothing on disk, say which loops they need, for which types of arguments, and how
long each took. About ten minutes on four processors. Run it again when a fit's log says ``compiling sv_pgs...`` for many loops although first_compile ran before it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

RECORDS = ((180, 140), (2500, 300))
"""The records of the fits' two chromosomes: the fewest that the tests fit, and enough for a block of several pieces, whose borders have loops of their own."""


def needed(kind: str, folder: Path) -> list[tuple[str, list[Any], float]]:
    """The loops that fits of a trait of this kind had compiled in this process: name, types, and the seconds of its own."""
    import numpy as np
    from numba.core import event

    from sv_pgs import first_compile, fit_model
    from sv_pgs.config import TraitType
    from tests import stores

    found: dict[tuple[str, str], tuple[str, list[Any], float]] = {}
    open_ones: dict[int, list[list[Any]]] = defaultdict(list)

    class Watch(event.Listener):
        def on_start(self, one: event.Event) -> None:
            open_ones[threading.get_ident()].append([time.perf_counter(), 0.0])

        def on_end(self, one: event.Event) -> None:
            mine = open_ones[threading.get_ident()]
            start, within = mine.pop()
            seconds, function = time.perf_counter() - start, one.data["dispatcher"].py_func
            ours = function.__module__.startswith("sv_pgs.")
            if mine:
                # What Numba compiles of its own on the way counts for the loop that asked for it.
                mine[-1][1] += seconds if ours else within
            if ours:
                name = f"{function.__module__}.{function.__qualname__}"
                try:
                    forms = list(map(first_compile.written, one.data["args"]))
                except ValueError as error:
                    print(f"{name}: {error}", file=sys.stderr)
                    return
                found[name, json.dumps(forms)] = name, forms, seconds - within

    event.register("numba:compile", Watch())
    first_compile.LOOPS = folder / "none.json"
    first_compile.LOOPS.write_text("[]")
    for counts in RECORDS:
        store, covariate, trait, _ = stores.trait_store(folder / f"store{sum(counts)}", 5, counts=counts)
        training = np.arange(trait.size) < trait.size * 4 // 5
        if kind == "binary":
            trait = (trait > np.median(trait)).astype(float)
        fit_model.fit(stores.trait_request(store, covariate, trait, training, folder / f"work{sum(counts)}", trait_types=(TraitType(kind),)))
    return list(found.values())


def ordered(found: dict[tuple[str, str], tuple[str, list[Any], dict[str, float]]]) -> list[tuple[str, list[Any], list[str]]]:
    """The rows of the list: a loop after those that it calls, and the longest way to the end first."""
    from sv_pgs import compiled, first_compile

    kernels = {name: first_compile._kernel(name) for name, *_ in found.values()}
    calls = {name: compiled.calls(kernel) for name, kernel in kernels.items() if kernel is not None}
    rows = [(name, forms, seconds) for name, forms, seconds in found.values() if name in calls]
    # A loop's way is its own time and the longest way of a loop that calls it, so it is longer than any of theirs.
    way: dict[int, float] = {}
    for index in sorted(range(len(rows)), key=lambda index: sum(rows[index][0] in called for called in calls.values())):
        name, _, seconds = rows[index]
        way[index] = max(seconds.values()) + max((way[other] for other in way if name in calls[rows[other][0]]), default=0.0)
    return [(rows[index][0], rows[index][1], sorted(rows[index][2])) for index in sorted(way, key=lambda index: -way[index])]


def main() -> None:
    if len(sys.argv) > 1:
        kind, folder = sys.argv[1], Path(sys.argv[2])
        (folder / "found.json").write_text(json.dumps(needed(kind, folder)))
        return
    from sv_pgs.first_compile import LOOPS

    kinds = ("quantitative", "binary")
    with tempfile.TemporaryDirectory() as made, ThreadPoolExecutor() as threads:
        folders = [Path(made) / kind for kind in kinds]
        for folder in folders:
            folder.mkdir()
        list(threads.map(lambda kind, folder: subprocess.run([sys.executable, "-m", "benchmarks.list_loops", kind, str(folder)], check=True,
                                                             env=os.environ | {"NUMBA_CACHE_DIR": str(folder / "kept")}), kinds, folders))
        found: dict[tuple[str, str], tuple[str, list[Any], dict[str, float]]] = {}
        for kind, folder in zip(kinds, folders):
            for name, forms, seconds in json.loads((folder / "found.json").read_text()):
                found.setdefault((name, json.dumps(forms)), (name, forms, {}))[2][kind] = seconds
    rows = ordered(found)
    LOOPS.write_text("[\n" + ",\n".join(map(json.dumps, rows)) + "\n]\n")
    print(f"{len(rows)} loops for {len({name for name, *_ in rows})} kernels in {LOOPS}")


if __name__ == "__main__":
    main()
