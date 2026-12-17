"""What hardware this process may use: its devices, their free memory, the host memory and the CPU threads.

Every block size, batch size, prefetch depth and chunk length is derived from a ``ComputeBudget``. CUDA is used where CuPy sees at
least one device; a node with NVIDIA devices that CuPy cannot use, or not all of them, raises rather than run on the CPU or the rest.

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
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal

from sv_pgs.progress import log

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
    """CuPy where it sees a CUDA device, else None and what is in the way."""
    try:
        _load_cuda_wheels()
        import cupy

        devices = int(cupy.cuda.runtime.getDeviceCount())
    except (ImportError, OSError, RuntimeError, AttributeError) as error:  # not installed, or without a library or driver it needs
        return None, f"{type(error).__name__}: {error}"
    return (cupy, "") if devices else (None, f"CuPy {cupy.__version__} sees no device")


def _try_import_cupy() -> Any | None:
    """CuPy, or None when it is missing or sees no CUDA device."""
    return _cupy()[0]


def _cupy_device_context(cupy: Any, device_id: int) -> AbstractContextManager[Any]:
    """``device_id`` as CuPy's current device; nothing where NumPy stands in for CuPy (a layout over devices checked on the host)."""
    return cupy.cuda.Device(int(device_id)) if hasattr(cupy, "cuda") else nullcontext()


def _nvidia_driver_diagnostic() -> str:
    """The loaded NVIDIA kernel driver and its device nodes, read from procfs and /dev."""
    device_files = ",".join(sorted(str(path) for path in Path("/dev").glob("nvidia*"))) or "<none>"
    driver_version = Path("/proc/driver/nvidia/version")
    if not driver_version.exists():
        return f"nvidia_driver=not_loaded /dev={device_files}"
    return "nvidia_driver=" + driver_version.read_text(encoding="utf-8").strip().replace("\n", " | ") + f" /dev={device_files}"


@dataclass(frozen=True, slots=True)
class ComputeBudget:
    device_kind: Literal["cpu", "cuda"]
    device_ids: tuple[int, ...]
    device_names: tuple[str, ...]
    device_bytes: tuple[int, ...]
    device_compute_capabilities: tuple[tuple[int, int], ...]
    host_bytes: int
    cpu_threads: int

    @property
    def working_bytes(self) -> int:
        """Bytes one dense per-block job may use on the compute device."""
        if self.device_kind == "cuda":
            return min(self.device_bytes)
        return self.host_bytes

    def describe(self) -> str:
        if self.device_kind == "cpu":
            return (
                f"cpu threads={self.cpu_threads} host_usable={self.host_bytes / 1e9:.1f} GB"
            )
        devices = ", ".join(
            f"{device_id}:{name} sm{major}{minor} {usable / 1e9:.1f} GB"
            for device_id, name, usable, (major, minor) in zip(
                self.device_ids,
                self.device_names,
                self.device_bytes,
                self.device_compute_capabilities,
                strict=True,
            )
        )
        return (
            f"cuda devices=[{devices}] cpu threads={self.cpu_threads} "
            f"host_usable={self.host_bytes / 1e9:.1f} GB"
        )


def _cgroup_memory_headroom_bytes(
    proc_cgroup_file: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> int | None:
    """Bytes the process's memory cgroups (v1 or v2) still allow, None where none is limited: the smallest limit - usage over its own
    and every ancestor, since Slurm limits the job and leaves its step and task unlimited. Inactive file pages are added back, as
    in MemAvailable: the kernel reclaims them before it lets a cgroup exceed its limit."""
    if not proc_cgroup_file.exists():
        return None
    headroom: int | None = None
    for line in proc_cgroup_file.read_text(encoding="utf-8").splitlines():
        hierarchy_id, controllers, relative_path = line.split(":", 2)
        if hierarchy_id == "0" and controllers == "":
            controller_root = cgroup_root
            limit_name, usage_name, reclaimable_key = "memory.max", "memory.current", "inactive_file"
        elif "memory" in controllers.split(","):
            controller_root = cgroup_root / "memory"
            limit_name, usage_name, reclaimable_key = "memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file"
        else:
            continue
        group = controller_root / relative_path.strip().lstrip("/")
        for level in (group, *group.parents):
            limit_file, usage_file = level / limit_name, level / usage_name
            if limit_file.exists() and usage_file.exists():
                limit_text = limit_file.read_text(encoding="utf-8").strip()
                if limit_text != "max" and int(limit_text) != _CGROUP_V1_UNLIMITED:
                    usage_bytes = int(usage_file.read_text(encoding="utf-8").strip())
                    reclaimable_bytes = _memory_stat_bytes(level / "memory.stat", reclaimable_key)
                    level_headroom = max(int(limit_text) - (usage_bytes - reclaimable_bytes), 0)
                    headroom = level_headroom if headroom is None else min(headroom, level_headroom)
            if level == controller_root:
                break
    return headroom


def _memory_stat_bytes(stat_file: Path, key: str) -> int:
    """One entry of a cgroup's ``memory.stat`` (every limited memory cgroup has the file and the key)."""
    for line in stat_file.read_text(encoding="utf-8").splitlines():
        name, value = line.split()
        if name == key:
            return int(value)
    raise RuntimeError(f"{stat_file} has no {key} entry")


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
                return max(int(soft) - int(value) * 1024, 0)
    raise RuntimeError(f"{status_file} has no VmSize line")


def _usable_host_bytes() -> int:
    """MemAvailable, capped by every limited memory cgroup the process sits in (its own included), by the address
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
        limits.append(int(allotment))
    return min(limits)


def _initialize_device_libraries(cupy: Any) -> None:
    """Create the cuBLAS and cuSOLVER handles and run one call of each, so their workspaces are
    allocated before free memory is measured."""
    square = cupy.eye(2, dtype=cupy.float64)
    square @ square
    cupy.linalg.cholesky(square)
    cupy.cuda.get_current_stream().synchronize()


def exposed_device_count() -> int | None:
    """Devices exposed to this process: the entries of ``CUDA_VISIBLE_DEVICES``, else the
    ``/dev/nvidia<N>`` device nodes, else None when neither says anything."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        entries = [entry for entry in visible.split(",") if entry.strip() not in ("", "-1")]
        return len(entries)
    nodes = [path for path in Path("/dev").glob("nvidia*") if re.fullmatch(r"nvidia\d+", path.name)]
    return len(nodes) if nodes else None


def check_visible_devices(budget: ComputeBudget) -> None:
    """Raise if a device is exposed to this process but the budget cannot use it."""
    exposed = exposed_device_count()
    if exposed is None:
        return
    usable = len(budget.device_ids) if budget.device_kind == "cuda" else 0
    if usable != exposed:
        raise RuntimeError(
            f"{exposed} CUDA device(s) are exposed to this process but {usable} are usable; "
            "every exposed device must work, or be hidden with CUDA_VISIBLE_DEVICES."
        )


def detect_compute_budget() -> ComputeBudget:
    cpu_threads = len(os.sched_getaffinity(0))
    host_bytes = _usable_host_bytes()
    cupy = _try_import_cupy()
    if cupy is None:
        if exposed_device_count():
            raise RuntimeError(
                "NVIDIA devices are exposed to this process but CuPy cannot use them: "
                + _cupy()[1]
                + " | "
                + _nvidia_driver_diagnostic()
            )
        budget = ComputeBudget(
            device_kind="cpu",
            device_ids=(),
            device_names=(),
            device_bytes=(),
            device_compute_capabilities=(),
            host_bytes=host_bytes,
            cpu_threads=cpu_threads,
        )
        log("  compute budget: " + budget.describe())
        return budget
    device_ids = tuple(range(int(cupy.cuda.runtime.getDeviceCount())))
    names: list[str] = []
    usable: list[int] = []
    capabilities: list[tuple[int, int]] = []
    for device_id in device_ids:
        with _cupy_device_context(cupy, device_id):
            _initialize_device_libraries(cupy)
            cupy.get_default_memory_pool().free_all_blocks()
            free_bytes, _total_bytes = cupy.cuda.runtime.memGetInfo()
            properties = cupy.cuda.runtime.getDeviceProperties(device_id)
        name = properties["name"]
        names.append(name.decode("utf-8") if isinstance(name, bytes) else str(name))
        usable.append(int(free_bytes))
        capabilities.append((int(properties["major"]), int(properties["minor"])))
    budget = ComputeBudget(
        device_kind="cuda",
        device_ids=device_ids,
        device_names=tuple(names),
        device_bytes=tuple(usable),
        device_compute_capabilities=tuple(capabilities),
        host_bytes=host_bytes,
        cpu_threads=cpu_threads,
    )
    check_visible_devices(budget)
    log("  compute budget: " + budget.describe())
    return budget
