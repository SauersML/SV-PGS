"""Compiled kernels that are kept on disk, for any number of processes at once.

Numba's own cache numbers the variants of a kernel (one for each set of argument types) and keeps an index of the numbers. Processes
that save at the same moment can leave an index that names another variant's file, and then a fit ends with a TypingError. It
asks only whether the kernel's own source file changed, so a kernel keeps the older form of what it calls from another module. And a
file that a power cut left short ends every later run. Here each variant is one file, which counts only if it is whole and was
compiled from what the kernel and everything it calls are now: the text of the sources, wherever they lie. So a folder of compiled
kernels (``NUMBA_CACHE_DIR``) serves every checkout and every version of the package at once, and can be taken to another machine:
kernels for another kind of processor lie beside those of this one. A kernel runs what is in its file, so nobody else may be able to
write to the folder. Files of older versions stay until someone deletes them.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import os
import pickle
import threading
import warnings
from collections.abc import Callable, Iterator
from types import CodeType
from typing import Any

import numba
import numpy as np
from numba.core.caching import FunctionCache
from numba.core.dispatcher import Dispatcher
from numba.core.serialize import dumps


# Numba's workqueue layer, its fallback without TBB and OpenMP, crashes where two threads launch parallel kernels at once.
# Every launch holds this lock and uses every worker anyway. A read for several fits holds it from its first kernel to its last
# (``side_by_side``): another fit's long kernels between its thousands of short ones would hold it up many times over.
LAUNCH = threading.RLock()


def launch(kernel: Any, *arguments: Any) -> Any:
    """``kernel(*arguments)`` with no other parallel kernel running in the process."""
    with LAUNCH:
        return kernel(*arguments)


def compiled(**options: Any) -> Callable[[Callable[..., Any]], Any]:
    """``numba.njit(**options)``, its results kept on disk."""

    def compile_kernel(function: Callable[..., Any]) -> Any:
        kernel = numba.njit(**options)(function)
        kernel._cache = _VariantFiles(function)
        return kernel

    return compile_kernel


def _names(code: CodeType) -> Iterator[str]:
    yield from code.co_names
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            yield from _names(constant)


@functools.lru_cache(maxsize=None)
def _text(path: str, _stamp: tuple[float, int]) -> str:
    """The source file's text as a hash, read once for each state (``_stamp``) that it is found in."""
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


class _VariantFiles(FunctionCache):
    def __init__(self, function: Callable[..., Any]) -> None:
        super().__init__(function)
        self._kernel = f"{function.__module__}.{function.__qualname__}"
        self._source = _text(inspect.getfile(function), self._cache_file._source_stamp)
        if numba.config.CACHE_DIR:
            # Numba names the folder in there after the source's path, which is another one in every checkout.
            self._cache_path = os.path.join(numba.config.CACHE_DIR, function.__module__.partition(".")[0])

    def _origin(self) -> str:
        """What the kernel is compiled from: the text of its source file when it was imported and the constants it names, and the same
        for every kernel it calls."""
        found: dict[str, Any] = {}
        left = [self]
        while left:
            files = left.pop()
            constants = []
            found[files._kernel] = files._source, constants
            for name in _names(files._py_func.__code__):
                value = files._py_func.__globals__.get(name)
                if isinstance(value, Dispatcher):
                    if value._cache._kernel not in found:
                        left.append(value._cache)
                elif isinstance(value, np.ndarray):
                    constants.append((name, value.dtype.str, value.shape, value.tobytes()))
                elif isinstance(value, (int, float, str, tuple, np.generic)):
                    constants.append((name, repr(value)))
        return repr(sorted(found.items()))

    def _file(self, key: Any) -> str:
        variant = hashlib.sha256(repr((numba.__version__, key, self._origin())).encode()).hexdigest()
        return os.path.join(self._cache_path, f"{self._impl.filename_base}.{variant}.nbc")

    def _load_overload(self, sig: Any, target_context: Any) -> Any:
        try:
            with open(self._file(self._index_key(sig, target_context.codegen())), "rb") as file:
                seal, content = file.read(hashlib.sha256().digest_size), file.read()
        except FileNotFoundError:
            return None
        return self._impl.rebuild(target_context, pickle.loads(content)) if seal == hashlib.sha256(content).digest() else None

    def _save_overload(self, sig: Any, data: Any) -> None:
        if not self._impl.check_cachable(data):
            return
        content = dumps(self._impl.reduce(data))
        try:
            os.makedirs(self._cache_path, exist_ok=True)
            with self._cache_file._open_for_write(self._file(self._index_key(sig, data.codegen))) as file:
                file.write(hashlib.sha256(content).digest() + content)
        except OSError as error:
            warnings.warn(f"the compiled {self._py_func.__name__} is not kept on disk, so the next run compiles it again: {error}", stacklevel=2)
