"""One ledger of memory for a fit or a scorer: the host and each device. Every substantial allocation is charged
before it is made, so consumers that each plan against the whole ``ComputeBudget`` cannot together exceed it.

``reserve`` is a mandatory lease: it evicts idle caches, newest first, or raises a MemoryError that names every live lease. ``admit`` is
a cache's lease, from what is left, or None. A host pool holds the sum of its leases; only these two and ``Lease.resize`` raise it,
under the ledger's lock and never past the capacity. Per-block temporaries too small to charge are outside.

Not every array has a lease, and what a fit frees stays in the heap for its next allocations. So once a fit's leases have a part for the process itself
(``count_process``), the host's pool holds what the process has really taken since the scope began, where that is more than its leases. The freed blocks go back
to the kernel when a lease has no room beside them.

A device pool holds what CuPy's pool has reserved, free blocks included, plus what the device gave outside it (``_DeviceMeter``): live
bytes alone would admit what the device then refuses. ``_LedgerAllocator`` makes room before every CuPy allocation, so a device cache's
lease only records what to drop, and ``reserve`` on a device makes room and holds nothing.

``memory_scope`` makes one broker current. Threads started inside see it only through ``contextvars.copy_context``."""

from __future__ import annotations

import ctypes
import platform
import sys
import threading
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator

import numpy as np

from sv_pgs import gpu_guard
from sv_pgs.compute_budget import ComputeBudget, _try_import_cupy, usable_host_bytes
from sv_pgs.progress import process_bytes

HOST = "host"
_CUPY_ALLOCATION_ALIGNMENT = 512
"""CuPy's memory pool rounds every allocation up to a multiple of 512 bytes (``cupy.cuda.memory._round_size``), which
is what its ``used_bytes`` counts."""


def device_pool(device_id: int) -> str:
    """The pool name of CUDA device ``device_id``."""
    return f"device{int(device_id)}"


def to_host(values: Any) -> np.ndarray:
    """``values`` as a host array: a copy of a device's array, and a host array itself."""
    return np.asarray(values.get() if hasattr(values, "get") else values)


@dataclass(eq=False)
class Lease:
    """Bytes of one pool held for one purpose (``MemoryBroker``). ``cache`` leases carry the ``evict`` callback that
    drops what they hold."""

    broker: "MemoryBroker"
    pool: str
    nbytes: int
    purpose: str
    evict: Callable[[], None] | None = None
    live: bool = True
    outlives_eviction: bool = False

    @property
    def cache(self) -> bool:
        return self.evict is not None

    def release(self) -> None:
        self.broker._release(self)

    def resize(self, nbytes: int) -> None:
        """Hold ``nbytes`` from here on: more as ``MemoryBroker.reserve`` grants it, or less. Not on a metered pool."""
        with self.broker._lock:
            if nbytes > self.nbytes:
                self.broker._make_room(self.pool, nbytes - self.nbytes, self.purpose)
            self.nbytes = int(nbytes)
            self.broker._note_peak(self.pool)

    def release_with(self, owner: Any) -> None:
        """Release this lease once ``owner`` is freed. Its finalizer holds the lease weakly: a lease holds its ledger, and the ledger
        every cache by its ``evict``, which often leads back to ``owner``, so a finalizer that held the lease would keep them all for
        good. A live lease is held by its ledger."""
        weakref.finalize(owner, _release_held, weakref.ref(self))

    def keep(self, evict: Callable[[], None]) -> None:
        """A cache now holds the owner of this mandatory lease (``release_with``), and ``evict`` drops it there. The bytes are charged
        once: evicted, they stay charged until the last reader lets the owner go."""
        with self.broker._lock:
            self.evict = evict
            self.outlives_eviction = True

    def __enter__(self) -> "Lease":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


def _release_held(lease: weakref.ref[Lease]) -> None:
    held = lease()
    if held is not None:
        held.release()


class TooLittleMemory(MemoryError):
    """The machine is too small for what was asked. Its message says what is needed, what is free and what would do. It ends the whole request and not one
    model, so that the same request goes on from its finished models on a larger machine."""


@dataclass
class MemoryBroker:
    """Capacities per pool, the meters of the metered (device) pools, and the live leases (the module docstring states
    the invariant)."""

    capacities: dict[str, int]
    meters: dict[str, Callable[[], int]] = field(default_factory=dict)
    # A metered pool's O(1) upper bound on its meter. Where it already decides a question, the slow meter is not read.
    bounds: dict[str, Callable[[], int]] = field(default_factory=dict)
    # A metered pool's return of what it holds unused (a device pool's free blocks): the first answer to a request its
    # held bytes refuse, before any cache is evicted.
    settles: dict[str, Callable[[], None]] = field(default_factory=dict)
    leases: list[Lease] = field(default_factory=list)
    peaks: dict[str, int] = field(default_factory=dict)
    # What the process held when the scope began; None where that can't be read.
    began: int | None = None
    counts_process: bool = False

    def __post_init__(self) -> None:
        for pool, capacity in self.capacities.items():
            if int(capacity) < 0:
                raise ValueError(f"pool {pool} has a negative capacity {capacity}")
        self.capacities = {pool: int(capacity) for pool, capacity in self.capacities.items()}
        self.peaks = {pool: 0 for pool in self.capacities}
        self._lock = threading.RLock()

    @classmethod
    def from_budget(cls, budget: ComputeBudget) -> "MemoryBroker":
        """The host's bytes and each device's."""
        capacities = {HOST: int(budget.host_bytes)}
        for device_id, device_bytes in zip(budget.device_ids, budget.device_bytes):
            capacities[device_pool(device_id)] = int(device_bytes)
        return cls(capacities)

    # the ledger

    def held(self, pool: str) -> int:
        with self._lock:
            meter = self.meters.get(pool)
            if meter is not None:
                return int(meter())
            return max(self._leased(pool), self._taken()) if pool == HOST else self._leased(pool)

    def _leased(self, pool: str) -> int:
        return sum(lease.nbytes for lease in self.leases if lease.pool == pool)

    def _taken(self) -> int:
        """What the process has taken since the scope began, freed blocks that it keeps included; 0 while the host's pool goes by its leases alone."""
        return process_bytes() - self.began if self.counts_process and self.began is not None else 0

    def count_process(self) -> None:
        """From here on the host's pool holds no less than the process has taken."""
        self.counts_process = True

    def countable(self) -> int:
        """The most of the host that fits may plan with: its capacity, or what the process has taken and can still take where that is less, without what
        it holds that no lease names."""
        with self._lock:
            self._settle(HOST)
            taken = self._taken()
            return min(self.capacities[HOST], taken + usable_host_bytes()) - max(0, taken - self._leased(HOST))

    def remaining(self, pool: str) -> int:
        """What a new lease of ``pool`` could take without evicting anything (a metered pool's unused blocks returned
        first: they are the pool's to reuse, not the lease's)."""
        with self._lock:
            self._settle(pool)
            return self.capacities[pool] - self.held(pool)

    def reclaimable(self, pool: str) -> int:
        """What a mandatory lease of ``pool`` could take: the remainder plus every idle cache charged to it. A kept array (``Lease.keep``)
        counts as idle also while it is read, though its bytes come back only when the reader lets it go."""
        with self._lock:
            self._settle(pool)
            return self.capacities[pool] - self.held(pool) + sum(lease.nbytes for lease in self._idle(pool))

    def peak(self, pool: str) -> int:
        """The pool's largest held bytes seen at a lease or allocation; for a pool with a bound (a device's), the
        bound's largest, an upper bound on that."""
        with self._lock:
            return self.peaks[pool]

    def describe(self) -> str:
        with self._lock:
            pools = ", ".join(f"{pool} {self.held(pool) / 1e9:.3f}/{capacity / 1e9:.3f} GB" for pool, capacity in self.capacities.items())
            leases = "; ".join(
                f"{lease.purpose} {lease.nbytes / 1e9:.3f} GB on {lease.pool}{' (cache)' if lease.cache else ''}" for lease in self.leases
            )
            return f"{pools} | leases: {leases or 'none'}"

    def _idle(self, pool: str) -> list[Lease]:
        return [lease for lease in self.leases if lease.cache and lease.pool == pool]

    def _fits(self, pool: str, nbytes: int) -> bool:
        bound = self.bounds.get(pool)
        if bound is not None and int(bound()) + nbytes <= self.capacities[pool]:
            return True  # held <= bound: the request fits whatever the meter would read
        return self.held(pool) + nbytes <= self.capacities[pool]

    def _note_peak(self, pool: str, pending: int = 0) -> None:
        """The pool's peak, with ``pending`` bytes about to be allocated on a metered pool (its meter counts them only
        once they are)."""
        bound = self.bounds.get(pool)
        if bound is not None:
            self.peaks[pool] = max(self.peaks[pool], int(bound()) + pending)
        else:
            self.peaks[pool] = max(self.peaks[pool], self.held(pool) + (pending if pool in self.meters else 0))

    def _make_room(self, pool: str, nbytes: int, purpose: str) -> None:
        """Return a metered pool's unused blocks, then evict its idle caches, newest first (each eviction's blocks
        returned in turn), until ``nbytes`` more fit; MemoryError if they cannot."""
        if self._fits(pool, nbytes):
            return
        self._settle(pool)
        if self._fits(pool, nbytes):
            return
        for lease in reversed(self._idle(pool)):
            self._evict(lease)
            self._settle(pool)
            if self._fits(pool, nbytes):
                return
        raise MemoryError(f"{purpose} needs {nbytes / 1e9:.3f} GB of {pool} memory that the budget does not hold: {self.describe()}")

    def _settle(self, pool: str) -> None:
        settle = self.settles.get(pool)
        # The host's freed blocks count only where the process holds more than the leases.
        if settle is not None and (pool != HOST or self._taken() > self._leased(HOST)):
            settle()

    def _evict(self, lease: Lease) -> None:
        evict = lease.evict
        assert evict is not None
        if lease.outlives_eviction:
            lease.evict = None
        else:
            self.leases.remove(lease)
            lease.live = False
        evict()

    # the leases

    def reserve(self, pool: str, nbytes: int, purpose: str) -> Lease:
        """A mandatory lease (the module docstring): granted, evicting idle caches if it must, or MemoryError. On a
        metered pool it makes room for bytes about to be allocated and holds nothing itself."""
        size = int(nbytes)
        if size < 0:
            raise ValueError(f"{purpose}: a lease of {size} bytes")
        with self._lock:
            self._make_room(pool, size, purpose)
            metered = pool in self.meters
            lease = Lease(self, pool, 0 if metered else size, purpose, live=not metered)
            if not metered:
                self.leases.append(lease)
            self._note_peak(pool)
            return lease

    def admits(self, pool: str, nbytes: int) -> bool:
        """Whether ``nbytes`` more fit ``pool`` as it stands, nothing returned or evicted."""
        with self._lock:
            return self._fits(pool, int(nbytes))

    def make_room(self, pool: str, nbytes: int, purpose: str) -> None:
        """Room for ``nbytes`` more on ``pool`` (a metered pool's allocation), evicting idle caches if it must."""
        with self._lock:
            self._make_room(pool, int(nbytes), purpose)
            self._note_peak(pool, int(nbytes))

    def evict_idle(self, pool: str) -> int:
        """Drop every idle cache charged to ``pool``, newest first; returns how many. The allocator's answer to a device
        that refuses an allocation the ledger admitted (``_LedgerAllocator``): no cache may make a request fail."""
        with self._lock:
            idle = self._idle(pool)
            for lease in reversed(idle):
                self._evict(lease)
            self._settle(pool)
            return len(idle)

    def admit(self, pool: str, nbytes: int, purpose: str, evict: Callable[[], None], allocated: bool = False) -> Lease | None:
        """A cache lease from what the pool has left (no eviction), or None where it does not fit. ``allocated``: the
        cache's arrays already exist (a metered pool then already counts them, and admits them while it is within its
        capacity)."""
        size = int(nbytes)
        with self._lock:
            needed = 0 if allocated and pool in self.meters else size
            if size < 0:
                return None
            if not self._fits(pool, needed):
                self._settle(pool)
                if not self._fits(pool, needed):
                    return None
            lease = Lease(self, pool, size, purpose, evict=evict)
            self.leases.append(lease)
            self._note_peak(pool)
            return lease

    def _release(self, lease: Lease) -> None:
        with self._lock:
            if lease.live:
                self.leases.remove(lease)
                lease.live = False

class _LedgerAllocator:
    """CuPy's allocator inside a CUDA scope: every device allocation makes room on the ledger before the default pool
    allocates it (the module docstring's device pools)."""

    def __init__(self, broker: MemoryBroker, cupy: Any) -> None:
        self.broker = broker
        self.cupy = cupy
        self.pool = cupy.get_default_memory_pool()

    def _make_room(self, name: str, rounded: int) -> None:
        try:
            self.broker.make_room(name, rounded, "a device allocation")
        except MemoryError as error:
            raise self.cupy.cuda.memory.OutOfMemoryError(rounded, self.broker.held(name), self.broker.capacities[name]) from error

    def _reuse(self, size: int, rounded: int) -> Any:
        """The request from the pool's free blocks without growing the pool, or None: tried only where the free blocks
        hold its bytes, with the pool limited to what it reserves while it serves it (a pool that cannot then returns
        its free blocks and collects before it refuses, which is what making room does next)."""
        if int(self.pool.free_bytes()) < rounded:
            return None
        limit = int(self.pool.get_limit())
        self.pool.set_limit(size=int(self.pool.total_bytes()))
        try:
            return self.pool.malloc(size)
        except self.cupy.cuda.memory.OutOfMemoryError:
            return None
        finally:
            self.pool.set_limit(size=limit)

    def __call__(self, size: int) -> Any:
        rounded = -(-int(size) // _CUPY_ALLOCATION_ALIGNMENT) * _CUPY_ALLOCATION_ALIGNMENT
        name = device_pool(int(self.cupy.cuda.runtime.getDevice()))
        if name not in self.broker.capacities:
            return self.pool.malloc(size)
        if not self.broker.admits(name, rounded):
            # A request the pool serves from a free block leaves its reserved bytes, and so the held bytes, as they are.
            reused = self._reuse(size, rounded)
            if reused is not None:
                return reused
        self._make_room(name, rounded)
        try:
            return self.pool.malloc(size)
        except self.cupy.cuda.memory.OutOfMemoryError:
            # The device gave bytes outside the pool since they were last measured (a library's workspace, another process):
            # they are measured again, and the ledger decides against the device's own count.
            self.broker.held(name)
            self._make_room(name, rounded)
        try:
            return self.pool.malloc(size)
        except self.cupy.cuda.memory.OutOfMemoryError:
            # The device refuses what its own count admits (no contiguous range for the request): every idle cache is
            # dropped, as the contract has it before any refusal, and the device decides once more.
            if not self.broker.evict_idle(name):
                raise
            return self.pool.malloc(size)


class _DeviceMeter:
    """A device's held bytes: CuPy's reserved ones and those the device gave outside the pool since the meter was made.
    ``__call__`` measures both, ``bound`` in O(1) with the outside bytes as last measured; ``settle`` returns the pool's free blocks."""

    def __init__(self, cupy: Any, device_id: int) -> None:
        self.cupy = cupy
        self.device_id = int(device_id)
        self.pool = cupy.get_default_memory_pool()
        with self._on():
            self.free_at_start = int(cupy.cuda.runtime.memGetInfo()[0])
            self.reserved_at_start = int(self.pool.total_bytes())
        self.outside = 0

    @contextmanager
    def _on(self) -> Iterator[None]:
        if int(self.cupy.cuda.runtime.getDevice()) == self.device_id:
            yield
            return
        with self.cupy.cuda.Device(self.device_id):
            yield

    def __call__(self) -> int:
        with self._on():
            free = int(self.cupy.cuda.runtime.memGetInfo()[0])
            reserved = int(self.pool.total_bytes())
        self.outside = max(0, (self.free_at_start - free) - (reserved - self.reserved_at_start))
        return reserved + self.outside

    def bound(self) -> int:
        with self._on():
            return int(self.pool.total_bytes()) + self.outside

    @gpu_guard.traced
    def settle(self) -> None:
        """Return the pool's free blocks to the device. On the main thread, where the sharded source's reads queue
        work on every device, each device first runs what is queued (``device_plan.moved``); freeing synchronizes only
        this device."""
        with self._on():
            if threading.current_thread() is threading.main_thread() and int(self.pool.free_bytes()):
                for device_id in range(int(self.cupy.cuda.runtime.getDeviceCount())):
                    self.cupy.cuda.Device(device_id).synchronize()
            self.pool.free_all_blocks()


def meter_device(broker: MemoryBroker, cupy: Any, device_id: int) -> None:
    """Meter CUDA device ``device_id``'s pool on ``broker`` (``_DeviceMeter``)."""
    meter = _DeviceMeter(cupy, device_id)
    name = device_pool(device_id)
    broker.meters[name] = meter
    broker.bounds[name] = meter.bound
    broker.settles[name] = meter.settle


_CURRENT: ContextVar[MemoryBroker | None] = ContextVar("svpgs_memory_broker", default=None)

# glibc's mallopt parameters (malloc/malloc.h).
_M_TRIM_THRESHOLD = -1
# Glibc malloc/malloc.h: M_MMAP_MAX is mallopt parameter -4 (M_TRIM_THRESHOLD -1); the values set, 0 mmap chunks and trim (size_t)-1, are derived in the module
# docstring (Host allocator).
_M_MMAP_MAX = -4


def _glibc() -> Any | None:
    """The process's C library where it is glibc on Linux, else None."""
    if not sys.platform.startswith("linux") or platform.libc_ver()[0] != "glibc":
        return None
    libc = ctypes.CDLL(None)
    return libc if hasattr(libc, "mallopt") and hasattr(libc, "malloc_trim") else None


@contextmanager
def _retain_freed_host_memory() -> Iterator[Callable[[], None] | None]:
    """Keep the blocks a fit frees in the heap for its next allocations; yields what gives them back to the kernel, or None where it can't keep them (Linux
    with glibc can). By default glibc returns every block above 32 MB, and a fit that frees larger temporaries spends its time in page faults. Each thread
    has a heap of its own, and every heap keeps the most it has ever held: together that can be several times what the fit holds at once."""
    libc = _glibc()
    if libc is None:
        yield None
        return
    # mallopt takes an int: -1 is (size_t)-1, the largest trim threshold, which never trims.
    if libc.mallopt(_M_MMAP_MAX, 0) != 1 or libc.mallopt(_M_TRIM_THRESHOLD, -1) != 1:
        raise OSError("glibc refused mallopt(M_MMAP_MAX, 0) or mallopt(M_TRIM_THRESHOLD, -1)")
    try:
        yield lambda: libc.malloc_trim(0)
    finally:
        libc.malloc_trim(0)


@contextmanager
def memory_scope(budget: ComputeBudget) -> Iterator[MemoryBroker]:
    """Make one broker of ``budget`` current for the code inside (an enclosing scope's broker, where there is one) and,
    on CUDA, meter its devices and route CuPy's allocations through its allocator."""
    current = _CURRENT.get()
    if current is not None:
        yield current
        return
    broker = MemoryBroker.from_budget(budget)
    broker.began = process_bytes() if sys.platform.startswith("linux") else None
    cupy = _try_import_cupy() if budget.device_kind == "cuda" else None
    previous = None
    if cupy is not None:
        for device_id in budget.device_ids:
            meter_device(broker, cupy, device_id)
        previous = cupy.cuda.get_allocator() if hasattr(cupy.cuda, "get_allocator") else cupy.get_default_memory_pool().malloc
        cupy.cuda.set_allocator(_LedgerAllocator(broker, cupy))
    token = _CURRENT.set(broker)
    try:
        with _retain_freed_host_memory() as give_back:
            if give_back is not None:
                broker.settles[HOST] = give_back
            yield broker
    finally:
        _CURRENT.reset(token)
        if cupy is not None:
            cupy.cuda.set_allocator(previous)


def broker_for(budget: ComputeBudget) -> MemoryBroker:
    """The current scope's broker, or a fresh broker of ``budget`` outside every scope."""
    current = _CURRENT.get()
    return current if current is not None else MemoryBroker.from_budget(budget)


def current_broker() -> MemoryBroker | None:
    """The current scope's broker, None outside every scope (for code that is handed no budget: it charges the scope's
    ledger where there is one)."""
    return _CURRENT.get()


def begin(pool: ThreadPoolExecutor, work: Callable[..., Any], *arguments: Any) -> Future[Any]:
    """``pool.submit``, a MemoryError where the machine has no room for the stack of the thread it needs: that costs a trait its fit, as
    an array without room does, and not the call."""
    try:
        return pool.submit(work, *arguments)
    except RuntimeError as error:
        if "start new thread" not in str(error):  # Python gives this failure no class of its own
            raise
        raise MemoryError(f"no room for another thread: {error}") from error


def each(pool: ThreadPoolExecutor, work: Callable[..., Any], *arguments: Iterable[Any]) -> list[Any]:
    """What ``work`` gives for each set of ``arguments``, as ``pool.map`` does, with every thread started by ``begin``."""
    running = list[Future[Any]]()
    try:
        for own in zip(*arguments, strict=True):
            running.append(begin(pool, work, *own))
        return [one.result() for one in running]
    finally:  # after an error nobody wants the rest
        for one in running:
            one.cancel()


# Chosen by hand: 32 MB, a quarter of the least memory a fit is tested with: where a sum is cut has to be one number for all, and no number is the right one.
HOST_PIECE_BYTES = 1 << 25
# Chosen by hand: 256 MB, so that a card has thousands of records at once: where a sum is cut has to be one number for all, and no number is the right one.
DEVICE_PIECE_BYTES = 1 << 28
"""The bytes of one piece of a sum over the records. A sum's last digits depend on where it is cut, and near a tie a search on
its last digits: the memory that is free says how many pieces are held at once, never how large one is."""


def piece_rows(array_module: Any, row_bytes: int, rows: int, room: int) -> int:
    """How many of a sum's ``rows``, at ``row_bytes`` each, are one piece where ``array_module`` puts its arrays. MemoryError where
    the ``room`` is less than the largest piece takes: a smaller one would be another sum."""
    size = max(1, (HOST_PIECE_BYTES if array_module is np else DEVICE_PIECE_BYTES) // row_bytes)
    needed = min(size, rows) * row_bytes
    if needed > room:
        whose = "this machine's" if array_module is np else "the graphics card's"
        raise MemoryError(f"one piece of a sum over the records needs {needed / 1e6:.1f} MB of {whose} memory, and {room / 1e6:.1f} MB are left for it")
    return size


def grantable(array_module: Any, nbytes: int, evicting: bool = True) -> int:
    """How much of a working set of ``nbytes``, planned for the host, may be allocated at once where ``array_module`` puts
    its arrays: all of it on the host; on the current device no more than the ledger can still grant, or than is free there
    outside a ledger. With ``evicting`` the ledger's idle caches count as free, and allocating that much drops them; a pass
    that is to leave them in place asks without. 0 where nothing is left: a caller that needs one piece takes one."""
    if array_module is np:
        return int(nbytes)
    runtime = array_module.cuda.runtime
    broker, pool = current_broker(), device_pool(runtime.getDevice())
    if broker is None or pool not in broker.capacities:
        free = runtime.memGetInfo()[0] + array_module.get_default_memory_pool().free_bytes()
    elif evicting:
        free = broker.reclaimable(pool)
    else:
        free = broker.remaining(pool)
    return max(0, min(int(nbytes), int(free)))
