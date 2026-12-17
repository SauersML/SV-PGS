"""with_v.py ARGUMENTS...: benchmarks.prior_study.arms with ARGUMENTS, and one STAGE line in the log for each search of the prior: the evidence V where it
ended with V's error, what ended it, and how often it solved for a fixed point and read V. Works on main's loop and on the new one: both read V by
``_outer_state``, and both keep V as the value at the fixed cavity plus its offset."""
import json
import sys
import time

import numpy as np

from benchmarks.prior_study import arms
from sv_pgs import full_data_fit
from sv_pgs import scale_mixture_ep as engine

read, learn = engine._outer_state, full_data_fit.fit_hyperparameters
seen: dict[bytes, tuple[float, float]] = {}
last: list[tuple[float, float]] = []
reads = [0, 0.0]


def key(hyperparameters) -> bytes:
    return np.asarray(hyperparameters.coefficients).tobytes() + np.asarray(hyperparameters.log_smoothing).tobytes()


def watched_state(prior, hyperparameters, *arguments, **options):
    started = time.perf_counter()
    state = read(prior, hyperparameters, *arguments, **options)
    reads[0] += 1
    reads[1] += time.perf_counter() - started
    if state is not None:
        seen[key(hyperparameters)] = value = (float(state.value + state.offset), float(state.error))
        last[:] = [value]
    return state


def watched_search(prior, starts, oracle, *arguments, **options):
    solves = [0, 0.0]

    def counted(hyperparameters):
        started = time.perf_counter()
        points = oracle(hyperparameters)
        solves[0] += 1
        solves[1] += time.perf_counter() - started
        return points

    seen.clear()
    last.clear()
    reads[:] = [0, 0.0]
    started = time.perf_counter()
    fits = learn(prior, starts, counted, *arguments, **options)
    for model, fit in enumerate(fits):
        value = seen.get(key(fit.hyperparameters))
        level, error = value or (last[0] if last else (float("nan"), float("nan")))
        print("STAGE " + json.dumps({
            "model": model, "blocks": len(prior.smoothing_blocks), "V": level, "error": error, "read_there": value is not None, "certified": bool(fit.certified),
            "ended": fit.refusal, "remaining": float(fit.remaining_gain), "seconds": round(time.perf_counter() - started, 1), "solves": solves[0],
            "solve_seconds": round(solves[1], 1), "v_reads": reads[0], "v_seconds": round(reads[1], 1), "accepted": int(fit.iterations), "halvings": int(fit.halvings),
            "free": [block.name for block, weight in zip(prior.smoothing_blocks, fit.hyperparameters.log_smoothing) if np.isfinite(weight)],
        }), flush=True)
    return fits


engine._outer_state, full_data_fit.fit_hyperparameters = watched_state, watched_search
print("package", engine.__file__, "argv", sys.argv[1:], flush=True)
arms.main()
