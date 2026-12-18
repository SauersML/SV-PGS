import contextlib
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import sv_pgs.compute_budget as compute_budget
from sv_pgs.config import InputError


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_stat(level: Path, whole: str, inactive_file: int, active_file: int = 0) -> None:
    """A memory.stat with the entries of the page cache next to its neighbours. ``whole``: how the names begin of those that count the cgroups below too."""
    _write(level / "memory.stat", f"anon 4096\nfile {inactive_file + active_file}\n{whole}inactive_file {inactive_file}\n{whole}active_file {active_file}\n")


def test_available_host_ram_is_memavailable_and_never_guessed(monkeypatch: pytest.MonkeyPatch) -> None:
    """``/proc/meminfo``'s MemAvailable counts the page cache the kernel reclaims (MemFree does not). A kernel without
    it, or a host without the file, is refused: there is no hand-set fallback size."""
    def meminfo(text: str) -> None:
        monkeypatch.setattr(compute_budget, "open", lambda path, **_: io.StringIO(text), raising=False)

    meminfo("MemTotal:       263000000 kB\nMemFree:           243000 kB\nMemAvailable:   250000000 kB\n")
    assert compute_budget._detect_available_host_ram_bytes() == 250_000_000 * 1024
    meminfo("MemTotal:       263000000 kB\nMemFree:           500000 kB\n")
    with pytest.raises(RuntimeError, match="MemAvailable"):
        compute_budget._detect_available_host_ram_bytes()

    def unreadable(path: str, **_: object) -> None:
        raise OSError(path)

    monkeypatch.setattr(compute_budget, "open", unreadable, raising=False)
    with pytest.raises(OSError):
        compute_budget._detect_available_host_ram_bytes()


def test_cgroup_v1_headroom_is_limit_minus_usage(tmp_path: Path) -> None:
    proc_file = tmp_path / "proc_cgroup"
    _write(proc_file, "12:pids:/slurm/job_1\n11:memory:/slurm/uid_7/job_1\n10:freezer:/\n")
    group = tmp_path / "root" / "memory" / "slurm" / "uid_7" / "job_1"
    _write(group / "memory.limit_in_bytes", "17179869184\n")
    _write(group / "memory.usage_in_bytes", "4294967296\n")
    _write_stat(group, "total_", 0)
    headroom = compute_budget._cgroup_memory_headroom_bytes(proc_file, tmp_path / "root")
    assert headroom == 17179869184 - 4294967296


def test_cgroup_v2_unlimited_and_v1_sentinel_are_none(tmp_path: Path) -> None:
    proc_v2 = tmp_path / "proc_v2"
    _write(proc_v2, "0::/user.slice/session\n")
    group_v2 = tmp_path / "root_v2" / "user.slice" / "session"
    _write(group_v2 / "memory.max", "max\n")
    _write(group_v2 / "memory.current", "123\n")
    assert compute_budget._cgroup_memory_headroom_bytes(proc_v2, tmp_path / "root_v2") is None

    proc_v1 = tmp_path / "proc_v1"
    _write(proc_v1, "11:memory:/\n")
    group_v1 = tmp_path / "root_v1" / "memory"
    _write(group_v1 / "memory.limit_in_bytes", str(compute_budget._CGROUP_V1_UNLIMITED) + "\n")
    _write(group_v1 / "memory.usage_in_bytes", "123\n")
    assert compute_budget._cgroup_memory_headroom_bytes(proc_v1, tmp_path / "root_v1") is None


def test_cgroup_v2_limit_binds(tmp_path: Path) -> None:
    proc_file = tmp_path / "proc"
    _write(proc_file, "0::/job\n")
    _write(tmp_path / "root" / "job" / "memory.max", "1000\n")
    _write(tmp_path / "root" / "job" / "memory.current", "250\n")
    _write_stat(tmp_path / "root" / "job", "", 0)
    assert compute_budget._cgroup_memory_headroom_bytes(proc_file, tmp_path / "root") == 750


def test_cgroup_page_cache_the_kernel_reclaims_counts_as_headroom(tmp_path: Path) -> None:
    # After a pass over the store the job's charged page cache fills its limit: usage is at the
    # limit, but file pages are reclaimed before the cgroup could run out, also those of a file that was read twice, which are active.
    proc_v2 = tmp_path / "proc_v2"
    _write(proc_v2, "0::/job\n")
    _write(tmp_path / "root_v2" / "job" / "memory.max", "1000\n")
    _write(tmp_path / "root_v2" / "job" / "memory.current", "990\n")
    _write_stat(tmp_path / "root_v2" / "job", "", 100, 500)
    assert compute_budget._cgroup_memory_headroom_bytes(proc_v2, tmp_path / "root_v2") == 610

    proc_v1 = tmp_path / "proc_v1"
    _write(proc_v1, "11:memory:/slurm/job_3\n")
    job = tmp_path / "root_v1" / "memory" / "slurm" / "job_3"
    _write(job / "memory.limit_in_bytes", "4096\n")
    _write(job / "memory.usage_in_bytes", "4000\n")
    _write(job / "memory.stat", "cache 3500\ninactive_file 100\nactive_file 200\ntotal_inactive_file 1000\ntotal_active_file 2000\n")
    assert compute_budget._cgroup_memory_headroom_bytes(proc_v1, tmp_path / "root_v1") == 3096


def test_a_limited_cgroup_without_its_memory_stat_entry_raises(tmp_path: Path) -> None:
    proc_file = tmp_path / "proc"
    _write(proc_file, "0::/job\n")
    _write(tmp_path / "root" / "job" / "memory.max", "1000\n")
    _write(tmp_path / "root" / "job" / "memory.current", "250\n")
    _write(tmp_path / "root" / "job" / "memory.stat", "anon 250\ninactive_file 0\n")
    with pytest.raises(RuntimeError, match="no active_file"):
        compute_budget._cgroup_memory_headroom_bytes(proc_file, tmp_path / "root")


def test_cgroup_v1_limit_on_the_slurm_job_binds_under_unlimited_step_and_task(tmp_path: Path) -> None:
    # On a Slurm cluster the task and step cgroups report the unlimited sentinel, the job holds --mem.
    proc_file = tmp_path / "proc"
    _write(proc_file, "3:memory:/slurm/uid_7/job_42/step_batch/task_0\n2:cpuset:/slurm/uid_7/job_42\n")
    job = tmp_path / "root" / "memory" / "slurm" / "uid_7" / "job_42"
    for level, limit, usage in (
        (job / "step_batch" / "task_0", compute_budget._CGROUP_V1_UNLIMITED, 3 * 2**30),
        (job / "step_batch", compute_budget._CGROUP_V1_UNLIMITED, 3 * 2**30),
        (job, 48 * 2**30, 10 * 2**30),
        (job.parent, compute_budget._CGROUP_V1_UNLIMITED, 500 * 2**30),
    ):
        _write(level / "memory.limit_in_bytes", f"{limit}\n")
        _write(level / "memory.usage_in_bytes", f"{usage}\n")
        _write_stat(level, "total_", 0)
    headroom = compute_budget._cgroup_memory_headroom_bytes(proc_file, tmp_path / "root")
    assert headroom == 38 * 2**30


def test_cgroup_v2_tightest_ancestor_binds(tmp_path: Path) -> None:
    proc_file = tmp_path / "proc"
    _write(proc_file, "0::/machine.slice/job/step\n")
    root = tmp_path / "root"
    for level, limit, usage in (
        (root / "machine.slice" / "job" / "step", "max", "300"),
        (root / "machine.slice" / "job", "1000", "400"),
        (root / "machine.slice", "5000", "4800"),
    ):
        _write(level / "memory.max", limit + "\n")
        _write(level / "memory.current", usage + "\n")
        _write_stat(level, "", 0)
    assert compute_budget._cgroup_memory_headroom_bytes(proc_file, root) == 200


def test_the_runner_allotment_and_the_cgroup_both_cap_host_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compute_budget, "_detect_available_host_ram_bytes", lambda: 100 * 2**30)
    monkeypatch.setattr(compute_budget, "_cgroup_memory_headroom_bytes", lambda: 60 * 2**30)
    monkeypatch.setattr(compute_budget, "_address_space_headroom_bytes", lambda: None)
    # The allotment is the whole process's, and it holds 3 GB before anything is fitted.
    monkeypatch.setattr(compute_budget, "process_bytes", lambda: 3 * 2**30)
    monkeypatch.delenv(compute_budget.RUNQ_MEMORY_VARIABLE, raising=False)
    assert compute_budget.usable_host_bytes() == 60 * 2**30
    monkeypatch.setenv(compute_budget.RUNQ_MEMORY_VARIABLE, str(24 * 2**30))
    assert compute_budget.usable_host_bytes() == 21 * 2**30
    monkeypatch.setenv(compute_budget.RUNQ_MEMORY_VARIABLE, str(80 * 2**30))
    assert compute_budget.usable_host_bytes() == 60 * 2**30
    monkeypatch.setattr(compute_budget, "_cgroup_memory_headroom_bytes", lambda: None)
    assert compute_budget.usable_host_bytes() == 77 * 2**30
    monkeypatch.setenv(compute_budget.RUNQ_MEMORY_VARIABLE, str(2 * 2**30))
    assert compute_budget.usable_host_bytes() == 0
    for invalid in ("", "0", "-5", "12GB", "1.5e9"):
        monkeypatch.setenv(compute_budget.RUNQ_MEMORY_VARIABLE, invalid)
        with pytest.raises(ValueError, match="RUNQ_MEM_BYTES"):
            compute_budget.usable_host_bytes()


def test_cpu_budget_when_no_device_is_exposed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compute_budget, "_try_import_cupy", lambda: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    budget = compute_budget.detect_compute_budget()
    assert budget.device_kind == "cpu"
    assert budget.device_ids == ()
    assert budget.cpu_threads >= 1
    assert budget.host_bytes > 0
    assert budget.working_bytes == budget.host_bytes


def test_a_card_that_cannot_be_used_leaves_the_processors_unless_it_was_asked_for(monkeypatch, capsys) -> None:
    monkeypatch.setitem(sys.modules, "cupy", None)  # its import raises ModuleNotFoundError
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(compute_budget, "exposed_device_count", lambda: 1)
    compute_budget._cupy.cache_clear()
    try:
        assert compute_budget.detect_compute_budget().device_kind == "cpu"
        said = [line for line in capsys.readouterr().err.splitlines() if "graphics card" in line]
        assert len(said) == 1 and "uv sync --extra gpu" in said[0]
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        with pytest.raises(InputError, match="uv sync --extra gpu"):
            compute_budget.detect_compute_budget()
    finally:
        compute_budget._cupy.cache_clear()


def test_the_installed_cuda_libraries_are_loaded_each_after_those_it_needs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("cusolver", "cublas", "cublasLt", "nvrtc"):
        (tmp_path / "nvidia" / name / "lib").mkdir(parents=True)
        (tmp_path / "nvidia" / name / "lib" / f"lib{name}.so.12").touch()
    loaded: list[Path] = []
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setattr(compute_budget.ctypes, "CDLL", lambda path, mode: loaded.append(Path(path)))
    compute_budget._load_cuda_wheels()
    here = [path.name for path in loaded if tmp_path in path.parents]
    assert here == ["libnvrtc.so.12", "libcublasLt.so.12", "libcublas.so.12", "libcusolver.so.12"]


def _cupy_seeing(*free: int) -> SimpleNamespace:
    """A CuPy stand-in whose runtime enumerates one device for each of ``free``, its free bytes (a driver that dropped the rest)."""
    current = [0]

    @contextlib.contextmanager
    def device(device_id: int):
        before, current[0] = current[0], device_id
        yield
        current[0] = before

    runtime = SimpleNamespace(
        getDeviceCount=lambda: len(free),
        memGetInfo=lambda: (free[current[0]], 1 << 31),
        getDeviceProperties=lambda device_id: {"name": b"A40", "major": 8, "minor": 6},
    )
    cuda = SimpleNamespace(runtime=runtime, Device=device)
    pool = SimpleNamespace(free_all_blocks=lambda: None)
    return SimpleNamespace(cuda=cuda, get_default_memory_pool=lambda: pool)


@pytest.mark.parametrize("enumerated", [1, 2])
def test_the_cards_cuda_lists_are_used_and_a_missing_one_is_named(monkeypatch, capsys, enumerated: int) -> None:
    monkeypatch.setattr(compute_budget, "_try_import_cupy", lambda: _cupy_seeing(*[1 << 30] * enumerated))
    monkeypatch.setattr(compute_budget, "exposed_device_count", lambda: 2)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert compute_budget.detect_compute_budget().device_ids == tuple(range(enumerated))
    assert ("1 of 2 graphics cards" in capsys.readouterr().err) == (enumerated == 1)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with contextlib.nullcontext() if enumerated == 2 else pytest.raises(InputError, match="1 of 2 graphics cards"):
        compute_budget.detect_compute_budget()


@pytest.mark.parametrize("free, used", [((1 << 29, 1 << 30), (0, 1)), ((1 << 30, 1 << 28), (0,)), ((1 << 28, 1 << 30), ()), ((1 << 28,), ())])
def test_a_card_without_room_for_a_fit_is_left_out_and_named_with_what_it_has(monkeypatch, capsys, free: tuple[int, ...], used: tuple[int, ...]) -> None:
    monkeypatch.setattr(compute_budget, "_try_import_cupy", lambda: _cupy_seeing(*free))
    monkeypatch.setattr(compute_budget, "exposed_device_count", lambda: len(free))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    budget = compute_budget.detect_compute_budget()
    assert (budget.device_ids, budget.device_bytes) == (used, tuple(free[card] for card in used))
    assert budget.device_kind == ("cuda" if used else "cpu")
    said = [line for line in capsys.readouterr().err.splitlines() if "graphics cards can be used" in line]
    assert len(said) == (len(used) < len(free))
    if said:
        assert f"card {free.index(1 << 28)} has 268 MB of its memory free, and a fit needs 537 MB" in said[0]
        assert ("CUDA_VISIBLE_DEVICES=1 leaves it out" in said[0]) == (free == (1 << 28, 1 << 30))
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        with pytest.raises(InputError, match="has 268 MB of its memory free") as raised:
            compute_budget.detect_compute_budget()
        assert "leaves it out" not in str(raised.value)


def test_a_command_begins_again_without_a_first_card_that_has_no_room(monkeypatch, capsys) -> None:
    """Once: what it then sees was asked for."""
    monkeypatch.setattr(compute_budget, "_try_import_cupy", lambda: _cupy_seeing(1 << 28, 1 << 30, 1 << 30))
    monkeypatch.setattr(compute_budget, "exposed_device_count", lambda: 3)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # so that what the command sets goes with the test
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    monkeypatch.setattr(compute_budget.sys, "orig_argv", ["python", "sv-pgs", "fit", "store", "cohort.npz", "model"])

    class Again(Exception):
        pass

    def begun(program: str, arguments: list[str]) -> None:
        assert (program, arguments[1:]) == (compute_budget.sys.executable, ["sv-pgs", "fit", "store", "cohort.npz", "model"])
        raise Again

    monkeypatch.setattr(compute_budget.os, "execv", begun)
    with pytest.raises(Again):
        compute_budget.detect_compute_budget(command=True)
    assert compute_budget.os.environ["CUDA_VISIBLE_DEVICES"] == "1,2" and "card 0 has 268 MB of its memory free" in capsys.readouterr().err
    with pytest.raises(InputError, match="has 268 MB of its memory free"):
        compute_budget.detect_compute_budget(command=True)


def test_the_address_space_limit_caps_the_host_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # ``ulimit -v``: what RLIMIT_AS still lets the process map is its soft limit less the current VmSize.
    status = tmp_path / "status"
    _write(status, "Name:\tpython\nVmPeak:\t  900 kB\nVmSize:\t  800 kB\nVmRSS:\t  100 kB\n")
    monkeypatch.setattr(compute_budget.resource, "getrlimit", lambda _kind: (2_000 * 1024, compute_budget.resource.RLIM_INFINITY))
    assert compute_budget._address_space_headroom_bytes(status) == 1_200 * 1024
    monkeypatch.setattr(compute_budget.resource, "getrlimit", lambda _kind: (compute_budget.resource.RLIM_INFINITY,) * 2)
    assert compute_budget._address_space_headroom_bytes(status) is None
