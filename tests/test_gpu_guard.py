"""The CUDA fault report, on CPU exceptions and the device plan's NumPy stand-ins."""
import inspect
import os
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs import gpu_guard as guard
from sv_pgs.device_plan import _PeerTile, moved, ShardedDualSource, plan_blocks
from sv_pgs.dual_solve import BlockWork
from sv_pgs.memory_broker import _DeviceMeter


class CUDARuntimeError(RuntimeError):
    pass


@pytest.fixture
def traced(monkeypatch):
    messages = []
    monkeypatch.setattr(guard, "_ON", True)
    monkeypatch.setattr(guard, "_REPORTED", False)
    monkeypatch.setattr(guard, "log", messages.append)
    guard._TRAIL.clear()
    yield messages
    guard._TRAIL.clear()


def test_off_returns_the_original_function_without_a_call_wrapper(monkeypatch):
    monkeypatch.setattr(guard, "_ON", False)
    for function in (moved, _PeerTile.rmatmat, ShardedDualSource.read, _DeviceMeter.settle):
        original = inspect.unwrap(function)
        assert guard.traced(original) is original


@pytest.mark.parametrize("mode", ["0", "sync"])
def test_environment_selects_the_guard_before_device_modules_are_imported(mode):
    code = '''
from sv_pgs import gpu_guard
from sv_pgs.device_plan import moved
import os
assert hasattr(moved, '__wrapped__') == (os.environ['SVPGS_GPU_GUARD'] != '0')
'''
    subprocess.run([sys.executable, "-c", code], env={**os.environ, "SVPGS_GPU_GUARD": mode}, check=True)


def test_the_first_cuda_error_logs_only_the_last_128_operations(traced):
    @guard.traced
    def operation(value):
        return value

    @guard.traced
    def fault():
        raise CUDARuntimeError("cudaErrorLaunchFailure")

    for value in range(guard.TRAIL + 1):
        operation(np.ones(value))
    for _ in range(2):
        with pytest.raises(CUDARuntimeError, match="cudaErrorLaunchFailure"):
            fault()
    entries = [line for line in traced if line.startswith("gpu guard:   -")]
    assert len(entries) == guard.TRAIL
    assert "(2,)" in entries[0] and "fault" in entries[-1]
    assert sum("first CUDA error" in line for line in traced) == 1
    assert any("Python stack" in line for line in traced)


def test_non_cuda_errors_are_not_reported(traced):
    @guard.traced
    def fault():
        raise ValueError("host failure")

    with pytest.raises(ValueError, match="host failure"):
        fault()
    assert not traced


def test_a_read_reports_the_workers_block_before_the_main_thread_reraises(traced):
    class Shard:
        def iter_tiles(self):
            yield 0, np.ones((2, 2))

    source = ShardedDualSource([Shard()], plan_blocks((0,), [2], 2), [(0, 2)], 2, np)

    def work(start, stop, tile, shared, rows):
        raise CUDARuntimeError("worker fault")

    with pytest.raises(CUDARuntimeError, match="worker fault"):
        source.together(lambda _source, _requests: BlockWork(block=work, answers=list), None)
    assert any("work(0, 2, (2, 2)" in line and "stage2-device" in line for line in traced)
    assert sum("first CUDA error" in line for line in traced) == 1


def test_simultaneous_cuda_errors_have_one_report(traced):
    barrier = threading.Barrier(2)

    def fault():
        barrier.wait()
        guard.report("worker", CUDARuntimeError("fault"))

    workers = [threading.Thread(target=fault) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert sum("first CUDA error" in line for line in traced) == 1


def test_ignored_destructor_error_is_reported_and_forwarded(traced, monkeypatch):
    forwarded = []
    monkeypatch.setattr(guard, "_PREVIOUS_UNRAISABLE", forwarded.append)
    arguments = SimpleNamespace(exc_value=CUDARuntimeError("event destructor"), err_msg=None, object=object())
    guard._unraisable(arguments)
    assert forwarded == [arguments]
    assert any("event destructor" in line for line in traced)


def test_every_device_is_waited_for_around_a_main_thread_operation_and_by_no_worker(traced, monkeypatch):
    waited = []
    runtime = SimpleNamespace(getDeviceCount=lambda: 2)
    device = lambda device_id: SimpleNamespace(synchronize=lambda: waited.append(device_id))
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(runtime=runtime, Device=device)))
    operation = guard.traced(lambda: waited.append("operation"))
    operation()
    assert waited == [0, 1, "operation", 0, 1]
    worker = threading.Thread(target=operation)
    worker.start()
    worker.join()
    assert waited[5:] == ["operation"]
