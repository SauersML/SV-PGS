"""Arrays in memory that another process maps too, so it has them without a copy (``own_process``).

The memory has no name and lies in no folder, so nothing is left of it when the processes end, however they end. It is free again once no
process has an array in it."""
from __future__ import annotations

import math
import mmap
import os
import weakref
from typing import Any

import numpy as np
from numpy.typing import NDArray


class Memory(mmap.mmap):
    """The memory behind an open ``file``, from ``address`` on in this process."""

    file: int
    address: int


def mapped(file: int) -> Memory:
    """All of ``file``, which is closed when nothing here lies in it any more."""
    memory = Memory(file, 0)
    memory.file, memory.address = file, np.ndarray(1, np.uint8, memory).ctypes.data
    weakref.finalize(memory, os.close, file)
    return memory


def new_memory(nbytes: int) -> Memory:
    """``nbytes`` zeros, one where that is none."""
    file = os.memfd_create("sv_pgs")
    os.ftruncate(file, max(nbytes, 1))
    return mapped(file)


def shared(shape: tuple[int, ...], dtype: Any = np.float64) -> NDArray[Any]:
    """An array of zeros that another process can map. One of less than a page is this process's own: it costs less to send than to map."""
    nbytes = math.prod(shape) * np.dtype(dtype).itemsize
    return np.zeros(shape, dtype) if nbytes < mmap.PAGESIZE else np.ndarray(shape, dtype, new_memory(nbytes))


def in_shared(values: NDArray[Any]) -> NDArray[Any]:
    """A copy of ``values`` that another process can map."""
    copied = shared(values.shape, values.dtype)
    copied[...] = values
    return copied


def place_of(values: NDArray[Any]) -> tuple[Memory, int] | None:
    """The memory for several processes that ``values`` lie in, and where in it the first one is. None for an array of this process alone."""
    owner: Any = values
    while isinstance(owner, np.ndarray):
        owner = owner.base
    if isinstance(owner, memoryview):
        owner = owner.obj
    return (owner, values.ctypes.data - owner.address) if isinstance(owner, Memory) else None
