"""What hardware this process may use: its devices, their free memory, the host memory and the CPU threads.

Every block size, batch size, prefetch depth and chunk length is derived from a ``ComputeBudget``. CUDA is used where CuPy can compute
on a device; where an NVIDIA device is there and cannot be used, one line of the log says why, and the work runs without it. A device
that ``CUDA_VISIBLE_DEVICES`` names was asked for, so there the same is an error.

Memory is measured: the host's is the kernel's MemAvailable, capped by every memory cgroup of the process and by RLIMIT_AS, and a
device's is what is free once the CUDA context and the cuBLAS and cuSOLVER workspaces exist. These are the capacities of
``memory_broker``'s ledger."""
from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
import ctypes
import importlib.util
import os
import re
import resource
import sys
import tempfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal

from sv_pgs.config import InputError
from sv_pgs.progress import process_bytes, tell

_CGROUP_V1_UNLIMITED = (2**63 - 1) // os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PAGE_SIZE")
"""What cgroup v1 reports for "no limit": PAGE_COUNTER_MAX pages (LONG_MAX / PAGE_SIZE), in bytes
(Linux mm/page_counter.c, include/linux/page_counter.h)."""


def _detect_available_host_ram_bytes() -> int:
    """The kernel's ``MemAvailable`` (``/proc/meminfo``, Linux 3.14+), in bytes."""
    with open("/proc/meminfo", encoding="utf-8") as meminfo:
        for line in meminfo:
            key, value, *unit = line.split()
            if key == "MemAvailable:":
                if unit != ["kB"]:
                    raise RuntimeError(f"/proc/meminfo reports MemAvailable in {unit}, not kB")
                # /proc/meminfo reports kB.
                return int(value) * 1024
    raise RuntimeError("/proc/meminfo has no MemAvailable line (Linux 3.14+ is required)")


_CUDA_LIBRARIES = ("cudart", "nvJitLink", "nvrtc-builtins", "nvrtc", "cublasLt", "cublas", "cusparse", "cusolver", "curand")
"""What CuPy opens by name, each after those it needs."""


def _load_cuda_wheels() -> None:
    """Load the CUDA libraries of the ``gpu`` extra's nvidia-* wheels, where they are installed: CuPy 13 looks for them on the
    system's library path only, where a machine with just the driver has none, and finds one that is loaded already."""
    wheels = importlib.util.find_spec("nvidia")
    for folder in wheels.submodule_search_locations or () if wheels is not None else ():
        for name in _CUDA_LIBRARIES:
            for library in Path(folder).glob(f"*/lib/lib{name}.so.*"):
                ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)


@cache
def _cupy() -> tuple[Any | None, str]:
    """CuPy where it can compute on every CUDA device it sees, else None and what is in the way."""
    try:
        _load_cuda_wheels()
        kernels = Path(os.environ.get("CUPY_CACHE_DIR") or Path.home() / ".cupy" / "kernel_cache")
        try:
            kernels.mkdir(parents=True, exist_ok=True)
            tempfile.TemporaryFile(dir=kernels).close()
        except OSError:  # a home folder that cannot be written: each start compiles its kernels again
            os.environ["CUPY_CACHE_IN_MEMORY"] = "1"
        import cupy

        devices = int(cupy.cuda.runtime.getDeviceCount())
        for device_id in range(devices):
            with cupy.cuda.Device(device_id):
                _initialize_device_libraries(cupy)
    except ModuleNotFoundError:
        return None, "CuPy is not installed (uv sync --extra gpu installs it)"
    except Exception as error:  # a library or the driver missing, too old or not working: each has its own class
        return None, " ".join(f"{type(error).__name__}: {error}".split())
    return (cupy, "") if devices else (None, f"CuPy {cupy.__version__} sees no device")


def _try_import_cupy() -> Any | None:
    """CuPy, or None where it cannot compute on a CUDA device."""
    return _cupy()[0]


def _cupy_device_context(cupy: Any, device_id: int) -> AbstractContextManager[Any]:
    """``device_id`` as CuPy's current device; nothing where NumPy stands in for CuPy (a layout over devices checked on the host)."""
    return cupy.cuda.Device(int(device_id)) if hasattr(cupy, "cuda") else nullcontext()


@dataclass(frozen=True, slots=True)
class ComputeBudget:
    device_kind: Literal["cpu", "cuda"]
    device_ids: tuple[int, ...]
    device_names: tuple[str, ...]
    device_bytes: tuple[int, ...]
    host_bytes: int
    cpu_threads: int

    @property
    def working_bytes(self) -> int:
        """Bytes one dense per-block job may use on the compute device."""
        if self.device_kind == "cuda":
            return min(self.device_bytes)
        return self.host_bytes

    def describe(self) -> str:
        cards = [f"graphics card {number} ({name}, {free / 1e9:.1f} GB free)" for number, name, free in zip(self.device_ids, self.device_names, self.device_bytes, strict=True)]
        return ", ".join([*cards, f"{self.cpu_threads} processor{'' if self.cpu_threads == 1 else 's'}", f"{self.host_bytes / 1e9:.1f} GB of memory free"])


def _cgroup_memory_headroom_bytes(
    proc_cgroup_file: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> int | None:
    """Bytes the process's memory cgroups (v1 or v2) still allow, None where none is limited: the smallest limit - usage over its own
    and every ancestor, since Slurm limits the job and leaves its step and task unlimited. File pages are added back, as
    in MemAvailable: the kernel reclaims them before it lets a cgroup exceed its limit. Those of a file that is read again and again are on its active list."""
    if not proc_cgroup_file.exists():
        return None
    headroom: int | None = None
    for line in proc_cgroup_file.read_text(encoding="utf-8").splitlines():
        hierarchy_id, controllers, relative_path = line.split(":", 2)
        if hierarchy_id == "0" and controllers == "":
            controller_root = cgroup_root
            limit_name, usage_name, reclaimable = "memory.max", "memory.current", ("inactive_file", "active_file")
        elif "memory" in controllers.split(","):
            controller_root = cgroup_root / "memory"
            limit_name, usage_name, reclaimable = "memory.limit_in_bytes", "memory.usage_in_bytes", ("total_inactive_file", "total_active_file")
        else:
            continue
        group = controller_root / relative_path.strip().lstrip("/")
        for level in (group, *group.parents):
            limit_file, usage_file = level / limit_name, level / usage_name
            if limit_file.exists() and usage_file.exists():
                limit_text = limit_file.read_text(encoding="utf-8").strip()
                if limit_text != "max" and int(limit_text) != _CGROUP_V1_UNLIMITED:
                    usage_bytes = int(usage_file.read_text(encoding="utf-8").strip())
                    reclaimable_bytes = _memory_stat_bytes(level / "memory.stat", reclaimable)
                    level_headroom = max(int(limit_text) - (usage_bytes - reclaimable_bytes), 0)
                    headroom = level_headroom if headroom is None else min(headroom, level_headroom)
            if level == controller_root:
                break
    return headroom


def _memory_stat_bytes(stat_file: Path, keys: tuple[str, ...]) -> int:
    """These entries of a cgroup's ``memory.stat`` together, as they are at one moment (every limited memory cgroup has the file and the keys)."""
    entries = dict(line.split() for line in stat_file.read_text(encoding="utf-8").splitlines())
    for key in keys:
        if key not in entries:
            raise RuntimeError(f"{stat_file} has no {key} entry")
    return sum(int(entries[key]) for key in keys)


RUNQ_MEMORY_VARIABLE = "RUNQ_MEM_BYTES"
"""The memory allotment of this process, in bytes, set by a task runner whose tasks share one Slurm job: the job
cgroup's headroom is every task's at once, and the allotment is this task's share of it."""


def _address_space_headroom_bytes(status_file: Path = Path("/proc/self/status")) -> int | None:
    """What RLIMIT_AS still lets the process map, its soft limit less the current ``VmSize``, or None when unlimited. The kernel
    enforces it on every mapping, whether or not its pages are touched."""
    soft, _hard = resource.getrlimit(resource.RLIMIT_AS)
    if soft == resource.RLIM_INFINITY:
        return None
    with open(status_file, encoding="ascii") as status:
        for line in status:
            if line.startswith("VmSize:"):
                key, value, unit = line.split()
                if unit != "kB":
                    raise RuntimeError(f"{status_file} reports VmSize in {unit}, not kB")
                # /proc/self/status reports VmSize in kB.
                return max(int(soft) - int(value) * 1024, 0)
    raise RuntimeError(f"{status_file} has no VmSize line")


def usable_host_bytes() -> int:
    """What this process can still take: MemAvailable, capped by every limited memory cgroup the process sits in (its own included), by the address
    space RLIMIT_AS leaves, and by the runner's per-task allotment when it sets one."""
    limits = [_detect_available_host_ram_bytes()]
    cgroup_headroom = _cgroup_memory_headroom_bytes()
    if cgroup_headroom is not None:
        limits.append(cgroup_headroom)
    address_headroom = _address_space_headroom_bytes()
    if address_headroom is not None:
        limits.append(address_headroom)
    allotment = os.environ.get(RUNQ_MEMORY_VARIABLE)
    if allotment is not None:
        if not allotment.strip().isdigit() or int(allotment) <= 0:
            raise ValueError(f"{RUNQ_MEMORY_VARIABLE} must be a positive integer byte count, not {allotment!r}")
        # All of the process is in it, also what it holds already. The other limits say what is left as they are.
        limits.append(max(int(allotment) - process_bytes(), 0))
    return min(limits)


# A third of the 645 MB outside the pool with which three fits side by side ran out of their count on an H100; it decides how many traits go side by side and
# nothing else.
LIBRARIES_BYTES = 215_000_000
"""What cuBLAS and cuSOLVER are taken to keep on a card for each thread that calls them, for as long as it lives. Three fits side by side on an H100 had 645 MB
or more outside CuPy's pool. A product and a factorization in float64 alone took 46 to 50 MB a thread on an A100 (CuPy 13.6, driver 580)."""


def _initialize_device_libraries(cupy: Any) -> None:
    """Create the cuBLAS and cuSOLVER handles and run one call of each, so their workspaces are
    allocated before free memory is measured."""
    square = cupy.eye(2, dtype=cupy.float64)
    square @ square
    cupy.linalg.cholesky(square)
    cupy.cuda.get_current_stream().synchronize()


def exposed_device_count() -> int:
    """Devices exposed to this process: those ``CUDA_VISIBLE_DEVICES`` names, by number or UUID, else the
    ``/dev/nvidia<N>`` device nodes."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        return sum(re.fullmatch(r"\d+|(GPU|MIG)-.+", entry.strip()) is not None for entry in visible.split(","))
    return sum(re.fullmatch(r"nvidia\d+", path.name) is not None for path in Path("/dev").glob("nvidia*"))


def detect_compute_budget(command: bool = False) -> ComputeBudget:
    """This process's budget as it stands: every CUDA device CuPy can compute on that has room for a fit, else the host's processors. Where only the first has
    none, a process that is nothing but a ``command``, which has done nothing yet, begins again and sees the others alone."""
    from sv_pgs.memory_broker import DEVICE_PIECE_BYTES  # it imports this module

    cupy = _try_import_cupy()
    listed = 0 if cupy is None else int(cupy.cuda.runtime.getDeviceCount())
    exposed = max(exposed_device_count(), listed)
    in_the_way = [] if listed == exposed else [_cupy()[1] if cupy is None else "CUDA does not list the others"]
    cards: list[tuple[int, str, int]] = []
    for device_id in range(listed):
        with _cupy_device_context(cupy, device_id):
            cupy.get_default_memory_pool().free_all_blocks()
            free_bytes, _total_bytes = cupy.cuda.runtime.memGetInfo()
            properties = cupy.cuda.runtime.getDeviceProperties(device_id)
        # A fit's jobs and its reads get half the card each, and no piece of a sum over the records is made smaller to fit.
        if free_bytes < 2 * DEVICE_PIECE_BYTES:
            in_the_way.append(f"card {device_id} has {free_bytes / 1e6:.0f} MB of its memory free, and a fit needs {2 * DEVICE_PIECE_BYTES / 1e6:.0f} MB")
        else:
            cards.append((device_id, properties["name"].decode("utf-8"), int(free_bytes)))
    asked_for = "CUDA_VISIBLE_DEVICES" in os.environ
    if cards and cards[0][0] != 0:
        # What a fit keeps on one card is on CuPy's current one, the first. Among cards asked for, CuPy's numbers are not the user's.
        others = ",".join(str(card[0]) for card in cards)
        if command and not asked_for:
            tell(f"{'; '.join(in_the_way)}. The command begins again without it, with CUDA_VISIBLE_DEVICES={others}")
            os.environ["CUDA_VISIBLE_DEVICES"] = others
            os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
        in_the_way.append(f"a fit cannot do without the first of its cards{'' if asked_for else f': CUDA_VISIBLE_DEVICES={others} leaves it out'}")
        cards = []
    if in_the_way:
        why = f"{len(cards)} of {exposed} graphics cards can be used: {'; '.join(in_the_way)}"
        if asked_for:
            raise InputError(f"{why}. CUDA_VISIBLE_DEVICES asks for them; with CUDA_VISIBLE_DEVICES= the work runs on the processors.")
        tell(f"{why}{'' if cards else '. The work runs on the processors'}")
    budget = ComputeBudget(
        device_kind="cuda" if cards else "cpu",
        device_ids=tuple(card[0] for card in cards),
        device_names=tuple(card[1] for card in cards),
        device_bytes=tuple(card[2] for card in cards),
        host_bytes=usable_host_bytes(),
        cpu_threads=len(os.sched_getaffinity(0)),
    )
    tell("this machine: " + budget.describe())
    return budget
