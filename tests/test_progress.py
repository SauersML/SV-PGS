"""The progress lines: the memory they show, and the step they name after a silent stretch."""
from __future__ import annotations

import mmap
import re
import subprocess
import sys
import threading

import numpy as np

from sv_pgs import progress
from sv_pgs.shared_codes import GROUP, SharedCodes


LONG_STEP = """
import sys
import time
from pathlib import Path

from sv_pgs import progress


def long_step():
    time.sleep(1.0)


progress._QUIET_SECONDS, progress._PACKAGE = 0.1, Path(sys.argv[1]).resolve()
progress.log("start")
long_step()
"""


def test_a_long_step_is_named_in_the_log_and_only_while_the_package_is_at_work(tmp_path) -> None:
    program, elsewhere = tmp_path / "step.py", tmp_path / "elsewhere"
    program.write_text(LONG_STEP)
    elsewhere.mkdir()

    def lines(package) -> list[str]:
        ran = subprocess.run([sys.executable, str(program), str(package)], capture_output=True, text=True, check=True)
        assert "start" in ran.stderr
        return [line for line in ran.stderr.splitlines() if "still at" in line]

    named = lines(tmp_path)
    assert named and all("still at step.py:" in line and "long_step" in line for line in named)
    # Each report is itself a line, so a silent stretch is named once a period.
    assert len(named) <= 1.0 / 0.1
    assert lines(elsewhere) == []


def _peak_and_held() -> tuple[int, int]:
    peak, held = re.fullmatch(r"peak (\d+) MB \| (\d+) MB", progress.mem()).groups()
    return int(peak), int(held)


ENDED_STEP = """
import sys
import time
import weakref
from pathlib import Path

from sv_pgs import progress


class Held:
    pass


def long_step():
    held = Held()
    seen.append(weakref.ref(held))
    time.sleep(0.6)


seen = []
progress._QUIET_SECONDS, progress._PACKAGE = 0.4, Path(sys.argv[1]).resolve()
progress.log("start")
long_step()
print("freed" if seen[0]() is None else "held")
"""


def test_a_long_step_named_in_the_log_keeps_nothing_once_it_has_ended(tmp_path) -> None:
    """The watch once kept the last frame it had looked at, and with it the step's arrays and open files."""
    (tmp_path / "step.py").write_text(ENDED_STEP)
    ran = subprocess.run([sys.executable, str(tmp_path / "step.py"), str(tmp_path)], capture_output=True, text=True, check=True)
    assert "still at step.py" in ran.stderr and "long_step" in ran.stderr
    assert ran.stdout.strip() == "freed"


def test_genotypes_grow_while_the_log_looks_at_the_step() -> None:
    """The genotypes held grow in place, which fails while anybody else holds one of their arrays. A look that held the step's frames for
    the moment it took ended a fit here and there."""
    tile, columns, looks, ended = np.full((GROUP, 64), 100, dtype=np.uint8), np.arange(64), [], threading.Event()
    tile[:, ::3] = 0
    codes = SharedCodes(300 * GROUP, 64)

    def look() -> None:
        while not ended.is_set():
            looks.append(progress._places_at_work())

    watch, interval = threading.Thread(target=look), sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # the two threads take turns as often as they can
    watch.start()
    try:
        for start in range(0, codes.records, GROUP):
            codes.put(start, tile.copy(), columns)
    finally:
        ended.set()
        watch.join()
        sys.setswitchinterval(interval)
    assert any("shared_codes.py" in place for places in looks for place in places)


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
