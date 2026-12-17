"""A driver's progress lines: the memory they show, and where the main thread is in a silent stretch."""
from __future__ import annotations

import mmap
import re
import time

import numpy as np

from sv_pgs import progress


def _waiting_in_a_named_function(seconds: float) -> None:
    time.sleep(seconds)


def test_a_quiet_stretch_logs_the_main_thread_s_innermost_frame_and_a_line_resets_it(capsys) -> None:
    progress.log("start")
    stop = progress.sample_quiet_stacks(0.05)
    try:
        _waiting_in_a_named_function(0.4)
    finally:
        stop.set()
    lines = [line for line in capsys.readouterr().err.splitlines() if "quiet" in line]
    assert lines and all("main thread at test_progress.py:" in line and "_waiting_in_a_named_function" in line for line in lines)
    # Each report is itself a line, so a silent stretch is sampled once per period, not on every check.
    assert len(lines) <= 0.4 / 0.05


def _peak_and_held() -> tuple[int, int]:
    peak, held = re.fullmatch(r"peak (\d+) MB \| (\d+) MB", progress.mem()).groups()
    return int(peak), int(held)


def test_a_line_shows_a_peak_since_released_and_leaves_mapped_files_out_of_what_is_held(tmp_path) -> None:
    peak, held = _peak_and_held()
    # Enough to pass the process's highest size so far by at least 64 MB, whatever ran before this test. It is a mapping of
    # its own, not an array: a fit in this process has set the allocator to keep what is freed.
    block = mmap.mmap(-1, (peak - held + 64) << 20, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    np.frombuffer(block, dtype=np.uint8)[:] = 1
    block.close()
    later_peak, later_held = _peak_and_held()
    assert later_peak >= peak + 60
    assert later_held <= held + 16
    path = tmp_path / "mapped"
    path.write_bytes(bytes(64 << 20))
    mapped = np.memmap(path, dtype=np.uint8, mode="r")
    assert int(mapped.sum()) == 0
    assert _peak_and_held()[1] <= later_held + 16
