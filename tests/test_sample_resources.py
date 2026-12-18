"""The run's resource sampler (launcher/workspace/sample_resources.py) reads /proc and nvidia-smi into one line a
minute that benchmarks/profile_log.py reads back, survives a VM without nvidia-smi, and stops with its task.

/proc is a directory of the files' formats here and nvidia-smi a script that loops two GPUs' samples, so the tests
need neither a GPU nor a particular kernel.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from benchmarks import profile_log
from launcher.workspace import sample_resources as sampler

SCRIPT = Path(__file__).parents[1] / "launcher/workspace/sample_resources.py"


def _proc(root: Path, *, jiffies: tuple[int, ...], read_sectors: int, written_sectors: int, received: int, sent: int) -> Path:
    (root / "self").mkdir(parents=True, exist_ok=True)
    (root / "net").mkdir(exist_ok=True)
    (root / "stat").write_text("cpu  " + " ".join(map(str, jiffies)) + " 0 0\ncpu0 1 2 3 4 5 6 7 8 0 0\nintr 9\n")
    (root / "loadavg").write_text("3.84 2.10 1.00 4/812 4242\n")
    (root / "meminfo").write_text("MemTotal:       41943040 kB\nMemFree:         1048576 kB\nMemAvailable:   40894464 kB\n")
    (root / "self" / "mounts").write_text(
        "/dev/root / ext4 rw 0 0\n"
        "/dev/nvme9n9 /mnt/disks/run ext4 rw 0 0\n"
        "gcsfuse /mnt/disks/run/ops fuse rw 0 0\n"
        "tmpfs /mnt/disks/runs tmpfs rw 0 0\n"
    )
    (root / "diskstats").write_text(
        f" 259       0 nvme9n9 100 0 {read_sectors} 50 200 0 {written_sectors} 80 0 120 130 0 0 0 0\n"
        "   8       0 sda 1 0 999999 1 1 0 999999 1 0 1 1\n"
    )
    (root / "net" / "dev").write_text(
        "Inter-|   Receive                                                |  Transmit\n"
        " face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed\n"
        "    lo: 999999 1 0 0 0 0 0 0 999999 1 0 0 0 0 0 0\n"
        f"  ens4: {received} 10 0 0 0 0 0 0 {sent} 10 0 0 0 0 0 0\n"
    )
    return root


def test_each_counter_is_read_from_its_proc_file(tmp_path: Path) -> None:
    proc = _proc(tmp_path, jiffies=(100, 0, 50, 800, 50, 0, 0, 0), read_sectors=2048, written_sectors=4096, received=10, sent=20)
    assert sampler.cpu_jiffies(proc) == (1000, 800, 50)
    assert sampler.load_average(proc) == 3.84
    # MemTotal less MemAvailable: the page cache is not memory in use
    assert sampler.memory_bytes(proc) == ((41943040 - 40894464) * 1024, 41943040 * 1024)
    # the longest mount holding the path, not a mount whose name only begins the same
    assert sampler.disk_device(proc, "/mnt/disks/run/step/store") == "nvme9n9"
    assert sampler.disk_device(proc, "/mnt/disks/run/ops/svpgs") is None
    assert sampler.disk_bytes(proc, "nvme9n9") == (2048 * 512, 4096 * 512)
    assert sampler.disk_bytes(proc, None) is None
    # every interface but the loopback
    assert sampler.net_bytes(proc) == (10, 20)
    for missing in ("stat", "meminfo", "diskstats"):
        (proc / missing).unlink()
    assert sampler.cpu_jiffies(proc) is None and sampler.memory_bytes(proc) is None and sampler.disk_bytes(proc, "nvme9n9") is None


def test_a_line_is_each_interval_s_rates_and_reads_back_into_the_profile(tmp_path: Path) -> None:
    mib = 1 << 20
    before = sampler.Counters(10.0, (1000, 800, 50), (0, 0), (0, 0))
    after = sampler.Counters(70.0, (2000, 1500, 100), (600 * mib, 60 * mib), (6 * mib, 6 * mib))
    gpus = {0: (96.4, 31948.0, 40960.0), 1: (12.0, 512.0, 40960.0)}
    line = sampler.resource_line(gpus, before, after, (8 << 30, 40 << 30), 3.84)
    assert line == (
        "resources: gpu0 96% 31.2/40.0 GiB, gpu1 12% 0.5/40.0 GiB; cpu 25% iowait 5% load 3.8; mem 8.0/40.0 GiB; "
        "disk r 10.0 w 1.0 MiB/s; net rx 0.1 tx 0.1 MiB/s"
    )
    sample = profile_log.parse([f"[2026-10-20 09:00:00] {line}"]).samples[0]
    assert (sample.gpu, sample.cpu, sample.disk_read, sample.disk_write, sample.net_rx, sample.memory) == (
        (96.0 + 12.0) / 2, 25.0, 10.0, 1.0, 0.1, 8.0,
    )


TASK = Path(__file__).parents[1] / "launcher/workspace/run_step.sh"


def test_the_sampler_stops_with_the_task_and_never_changes_its_exit_status(tmp_path: Path) -> None:
    """The task's own sampler lines, run with a stand-in run directory: a task that succeeds, fails, or is
    terminated (the task's TERM trap exits 75) leaves no sampler behind and keeps its status."""
    script = TASK.read_text()
    lines = script[script.index(': > "$RUN/driver.log"') : script.index("# Batch cannot write to an existing disk")]
    run = tmp_path / "run"
    (run / "venv" / "bin").mkdir(parents=True)
    (run / "venv" / "bin" / "python").symlink_to(sys.executable)
    (run / "source" / "launcher" / "workspace").mkdir(parents=True)
    (run / "source" / "launcher" / "workspace" / "sample_resources.py").write_text(SCRIPT.read_text())
    for ending, status in (("exit 0", 0), ("exit 3", 3), ("(sleep 0.2; kill -TERM $$) & sleep 30 > /dev/null 2>&1 & wait $!", 75)):
        task = subprocess.run(
            ["bash", "-c", f"trap 'exit 75' TERM\nRUN={run}\n{lines}\necho $sampler > {run}/sampler.pid\nsleep 0.5\n{ending}\n"],
            capture_output=True, text=True, timeout=60,
        )
        assert task.returncode == status, task.stderr
        pid = int((run / "sampler.pid").read_text())
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            pytest.fail(f"the sampler outlived a task that ended with {ending}")
