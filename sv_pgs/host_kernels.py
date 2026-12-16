"""Scheduling of independent-row Numba kernels; no change to their arithmetic."""
from __future__ import annotations

import threading
import time

import numba


class _Schedules(threading.local):
    def __init__(self):
        self.choices = {}


_schedules = _Schedules()

# Numba's workqueue threading layer, its fallback where neither TBB nor GNU OpenMP is installed, is not thread-safe: two
# threads launching parallel kernels at once abort or crash the process. Every parallel launch holds this lock; each
# launch uses every worker anyway.
_LAUNCH = threading.Lock()


def launch(kernel, *arguments):
    """``kernel(*arguments)`` with no other parallel kernel running in the process."""
    with _LAUNCH:
        return kernel(*arguments)


def _one_worker(kernel, workers, arguments):
    numba.set_num_threads(1)
    try:
        return launch(kernel, *arguments)
    finally:
        numba.set_num_threads(workers)


def row_kernel(kernel, node_visits: int, *arguments):
    """``kernel(*arguments)`` on one worker or on the caller's pool, whichever ran faster for this shape of work.

    The first call of a shape warms up, then times both schedules and remembers the faster one. A shape is the kernel,
    the worker count, and the octave of ``node_visits`` and of every array extent: exact sizes would be timed again at
    nearly every call of a kernel whose step count changes. A kernel must overwrite its outputs completely, since a
    timing runs it three times. The arithmetic is the same in either schedule.
    """
    workers = numba.get_num_threads()
    if workers == 1:
        return launch(kernel, *arguments)
    shapes = tuple((tuple(int(extent).bit_length() for extent in argument.shape), argument.dtype.str) for argument in arguments if hasattr(argument, "shape"))
    key = (kernel, workers, int(node_visits).bit_length(), shapes)
    single = _schedules.choices.get(key)
    if single is None:
        launch(kernel, *arguments)  # compilation and pool initialization are not timed
        started = time.perf_counter()
        _one_worker(kernel, workers, arguments)
        single_seconds = time.perf_counter() - started
        started = time.perf_counter()
        result = launch(kernel, *arguments)
        parallel_seconds = time.perf_counter() - started
        _schedules.choices[key] = single_seconds < parallel_seconds
        return result
    return _one_worker(kernel, workers, arguments) if single else launch(kernel, *arguments)
