"""The first CUDA error's operation trail, on where ``SVPGS_GPU_GUARD`` is set (to anything but 0) before the device code
is imported.

A CUDA launch fault surfaces at a later call, often an event's or an array's destructor, with no operation named. Under
the guard each traced operation on the main thread waits for every device before and after it, so a fault surfaces at the
operation that queued it, and the first one logs the last 128 traced operations, their threads and the Python stack.
"""
from __future__ import annotations

from collections import deque
import functools
import os
import sys
import threading
import time
import traceback
from typing import Any, Callable

from sv_pgs.progress import log

# Chosen by hand: operations in a fault report: list those since the last wait that every device finished, which are the ones that can have failed.
TRAIL = 128
"""Operations in a fault's report."""
_ON = os.environ.get("SVPGS_GPU_GUARD", "0").strip() != "0"
_TRAIL: deque = deque(maxlen=TRAIL)
_LOCK = threading.Lock()
_REPORTED = False
_CUDA_ERRORS = frozenset({"CUDARuntimeError", "CUDADriverError", "CUBLASError", "CUSOLVERError", "CUSPARSEError", "CURANDError", "NVRTCError"})


def is_cuda_error(error: BaseException) -> bool:
    """Whether CUDA or one of its libraries raised ``error``: by its class's name, since CuPy may not be importable."""
    return any(kind.__name__ in _CUDA_ERRORS for kind in type(error).__mro__)


def report(where: str, error: BaseException) -> None:
    """Log the process's first CUDA error with the trail and the stack."""
    global _REPORTED
    if not is_cuda_error(error):
        return
    with _LOCK:
        if _REPORTED:
            return
        _REPORTED = True
        entries = list(_TRAIL)
    now = time.monotonic()
    log(f"gpu guard: first CUDA error, {type(error).__name__}: {error}; surfaced at {where}, thread {threading.current_thread().name}")
    log(f"gpu guard: the last {len(entries)} traced GPU operations, oldest first:")
    for moment, thread, label in entries:
        log(f"gpu guard:   -{now - moment:.3f} s [{thread}] {label}")
    log("gpu guard: the Python stack where it surfaced:\n" + "".join(traceback.format_stack()[:-1] + traceback.format_tb(error.__traceback__)))


def _wait() -> None:
    """Every device's queued work run, from the main thread: a device's own thread leaves the others' alone."""
    cupy = sys.modules.get("cupy")
    if cupy is not None and threading.current_thread() is threading.main_thread():
        for device_id in range(int(cupy.cuda.runtime.getDeviceCount())):
            cupy.cuda.Device(device_id).synchronize()


def traced(function: Callable) -> Callable:
    """``function``, recorded and waited for; the function itself where the guard is off."""
    if not _ON:
        return function

    @functools.wraps(function)
    def call(*arguments: Any, **keywords: Any) -> Any:
        label = f"{function.__qualname__}({', '.join(str(getattr(value, 'shape', value if isinstance(value, int) else type(value).__name__)) for value in arguments)})"
        with _LOCK:
            _TRAIL.append((time.monotonic(), threading.current_thread().name, label))
        try:
            _wait()
            result = function(*arguments, **keywords)
            _wait()
            return result
        except BaseException as error:
            report(label, error)
            raise

    return call


def _unraisable(arguments: Any) -> None:
    """Report a CUDA error ignored in a destructor, then as Python would."""
    if arguments.exc_value is not None:
        report(f"{arguments.err_msg or 'Exception ignored in'} {type(arguments.object).__qualname__}", arguments.exc_value)
    _PREVIOUS_UNRAISABLE(arguments)


_PREVIOUS_UNRAISABLE = sys.unraisablehook
if _ON:
    sys.unraisablehook = _unraisable
