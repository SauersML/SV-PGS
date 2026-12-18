"""Arrays that grow at their end, in memory alone or in a nameless file on the disk of a run's folder.

Of a file the system keeps in memory what there is room for, and gives it up before anybody goes without. So what a fit reads may be larger than the machine's
memory. It costs no time as long as what comes next is there before it is asked for: threads of their own wait for the disk while the processors work
(``Disk.ahead``)."""
from __future__ import annotations

import errno
import mmap
import os
import shutil
import sys
import tempfile
import threading
from collections import deque
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from sv_pgs.memory_broker import TooLittleMemory
from sv_pgs.phase_timer import GB

_AT_ONCE = 1 << 20
"""The bytes that a thread reads at a time."""


def _nearest(folder: Path) -> Path:
    """``folder``, or the nearest one above it that is there."""
    return next(place for place in (folder.absolute(), *folder.absolute().parents) if place.exists())


def free_bytes(folder: Path) -> int:
    """What the disk of ``folder`` has room for, which needn't be there yet."""
    return shutil.disk_usage(_nearest(folder)).free


def on_memory(folder: Path, mounts: Path = Path("/proc/self/mountinfo")) -> bool:
    """Whether the files of ``folder``, which needn't be there yet, lie in memory and on no disk (Linux's tmpfs and ramfs)."""
    if not mounts.exists():
        return False
    device = os.stat(_nearest(folder)).st_dev
    for line in mounts.read_text(encoding="utf-8").splitlines():
        mount, _, kind = line.partition(" - ")
        if mount.split()[2] == f"{os.major(device)}:{os.minor(device)}":
            return kind.split()[0] in ("tmpfs", "ramfs")
    return False


class Growing:
    """An array that grows at its end, and nothing may look at it meanwhile. Linux moves its pages without a second copy."""

    def __init__(self, dtype: Any) -> None:
        self.array = np.empty(0, dtype=dtype)
        self._memory: mmap.mmap | None = None

    def takes(self, count: int) -> int:
        """The bytes of memory that nobody can take away again, of ``count`` entries."""
        return count * self.array.itemsize

    def extend(self, count: int) -> None:
        dtype, size = self.array.dtype, self.array.size + count
        if not count:
            return
        if self._memory is not None and sys.platform == "linux":
            self.array = np.empty(0, dtype=dtype)  # a view of the old size would forbid the new one
            self._memory.resize(size * dtype.itemsize)
            self.array = np.frombuffer(self._memory, dtype=dtype, count=size)
        else:
            held, self._memory = self.array, mmap.mmap(-1, size * dtype.itemsize, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            self.array = np.frombuffer(self._memory, dtype=dtype, count=size)
            self.array[: held.size] = held


class Filed(Growing):
    """One in a nameless file on ``disk``, which goes with it."""

    def __init__(self, dtype: Any, disk: Disk) -> None:
        super().__init__(dtype)
        self._disk, self._file = disk, tempfile.TemporaryFile(dir=disk.folder)

    def takes(self, count: int) -> int:
        return super().takes(count) if self._disk.is_memory else 0

    def extend(self, count: int) -> None:
        dtype, before = self.array.dtype, self.array.size
        if count:
            self._disk.make_room(self._file.fileno(), before * dtype.itemsize, count * dtype.itemsize)
            self._memory = mmap.mmap(self._file.fileno(), (before + count) * dtype.itemsize)
            self.array = np.frombuffer(self._memory, dtype=dtype, count=before + count)

    def read(self, start: int, count: int) -> None:
        """``count`` bytes from ``start`` on are in the system's memory afterwards, where ``array`` finds them."""
        os.pread(self._file.fileno(), count, start)


class Disk:
    """Where a run's ``folder`` lies (None: the system's for such files), and ``threads`` that read what comes next."""

    def __init__(self, folder: Path | None, threads: int) -> None:
        self.folder = Path(tempfile.gettempdir() if folder is None else folder)
        self.is_memory = on_memory(self.folder)
        self._pool, self._asked = ThreadPoolExecutor(threads, thread_name_prefix="reading-ahead"), deque[Future[None]]()
        self._one_at_a_time = threading.Lock()

    def make_room(self, file: int, start: int, count: int) -> None:
        """``file`` has ``count`` bytes more from ``start`` on. The disk gives them now: a mapped page that it had no room for later would end the process without a word."""
        if sys.platform != "linux":
            os.ftruncate(file, start + count)
            return
        try:
            os.posix_fallocate(file, start, count)
        except OSError as error:
            if error.errno not in (errno.ENOSPC, errno.EDQUOT):
                raise
            raise TooLittleMemory(f"the disk of {self.folder} is full: the genotypes need {count / GB:.1f} GB more there") from error

    def ahead(self, parts: Iterable[tuple[Filed, int, int]]) -> None:
        """Of each of ``parts`` the entries from the first number to the second come to memory now, beside whatever else runs. A disk that couldn't read what was asked for before is an error here."""
        with self._one_at_a_time:  # each card of several asks from a thread of its own
            while self._asked and self._asked[0].done():
                self._asked.popleft().result()
        for part, first, last in parts:
            start, stop = first * part.array.itemsize, last * part.array.itemsize
            self._asked.extend(self._pool.submit(part.read, at, min(_AT_ONCE, stop - at)) for at in range(start, stop, _AT_ONCE))
