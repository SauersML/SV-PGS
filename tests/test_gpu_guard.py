"""The CUDA fault report, on CPU exceptions and the device plan's NumPy stand-ins."""

import numpy as np
import pytest

from sv_pgs import gpu_guard as guard
from sv_pgs.device_plan import ShardedDualSource, plan_blocks
from sv_pgs.side_by_side import BlockWork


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
