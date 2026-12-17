"""count_scan.py ARGUMENTS...: with_v.py with ARGUMENTS, and one PLAN line in the log for each hyper step: what it cost to try the weights that stand at
infinity. A try is ``_release`` where the engine has it (each along its weight's range), and otherwise an ``_edge_evidence`` with a screen (the centre alone)."""
import json
import runpy
import sys
import time

from sv_pgs import scale_mixture_ep as engine

count = {"tries": 0, "places": 0, "searches_in_tries": 0, "seconds_in_tries": 0.0, "searches": 0, "search_seconds": 0.0}
inside = [False]
plans = [0]
step, once, edge, release = engine.hyper_step, engine._evidence_once, engine._edge_evidence, getattr(engine, "_release", None)
basins = getattr(engine, "_basins", None)


def searched(*arguments, **options):
    started = time.perf_counter()
    try:
        return once(*arguments, **options)
    finally:
        count["searches"] += 1
        count["search_seconds"] += time.perf_counter() - started
        count["searches_in_tries"] += inside[0]


def tried(function, *arguments, **options):
    started, inside[0] = time.perf_counter(), True
    try:
        return function(*arguments, **options)
    finally:
        inside[0] = False
        count["tries"] += 1
        count["seconds_in_tries"] += time.perf_counter() - started


def edged(*arguments, **options):
    if options.get("screen") is None:
        return edge(*arguments, **options)
    count["places"] += 1
    return tried(edge, *arguments, **options)


def placed(*arguments, **options):
    count["places"] += inside[0]
    return basins(*arguments, **options)


def planned(*arguments, **options):
    for name in count:
        count[name] = type(count[name])(0)
    started = time.perf_counter()
    try:
        return step(*arguments, **options)
    finally:
        plans[0] += 1
        print("PLAN " + json.dumps({"plan": plans[0], "seconds": round(time.perf_counter() - started, 1), "held": len(options.get("held_edges", ())), **{name: round(value, 1) for name, value in count.items()}}), flush=True)


engine.hyper_step, engine._evidence_once, engine._edge_evidence = planned, searched, edged
if release is not None:
    engine._release = lambda *arguments, **options: tried(release, *arguments, **options)
    engine._basins = placed
runpy.run_path(sys.argv[0].replace("count_scan.py", "with_v.py"), run_name="__main__")
