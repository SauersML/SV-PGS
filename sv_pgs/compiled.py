"""Compiled kernels that are kept on disk, for any number of processes at once.

Numba's own cache numbers the variants of a kernel (one for each set of argument types) and keeps an index of the numbers. Processes
that save at the same moment can leave an index that names another variant's file, and then a fit ends with a TypingError. It
asks only whether the kernel's own source file changed, so a kernel keeps the older form of what it calls from another module. And a
file that a power cut left short ends every later run. Here each variant is one file, which counts only if it is whole and was
compiled from what the kernel and everything it calls are now: their own code, wherever it lies, not the rest of their files. So a
folder of compiled kernels (``NUMBA_CACHE_DIR``) serves every checkout and every version of the package at once, and can be taken to
another machine: kernels for another kind of processor lie beside those of this one. A kernel runs what is in its file, so nobody else may be able to
write to the folder. Files of older versions stay until someone deletes them. Whoever changes what is written into a file gives the files another ending.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import inspect
import os
import pickle
import sys
import textwrap
import threading
import warnings
from collections.abc import Callable, Iterable, Iterator
from types import CodeType, ModuleType
from typing import Any

import numba
import numpy as np
from numba.core.caching import FunctionCache
from numba.core.dispatcher import Dispatcher
from numba.core.serialize import dumps
from numba.core.types import BaseNamedTuple

from sv_pgs.progress import log, tell

# Numba's workqueue layer, its fallback without TBB and OpenMP, crashes where two threads launch parallel kernels at once.
# Every launch holds this lock and uses every worker anyway. A read for several fits holds it from its first kernel to its last
# (``side_by_side``): another fit's long kernels between its thousands of short ones would hold it up many times over.
LAUNCH = threading.RLock()


class _Team(threading.local):
    """The threads on which the loops of one Python thread run: over which processors they were spread, one each, and how many of them are ``left``."""

    over: tuple[int, ...] = ()
    left = 0


TEAM = _Team()


def launch(kernel: Any, *arguments: Any) -> Any:
    """``kernel(*arguments)`` with no other parallel kernel running in the process."""
    # OpenMP ends the threads that a smaller team doesn't need, but none for a loop on the calling thread alone.
    if 1 < (threads := numba.get_num_threads()) < TEAM.left:
        TEAM.left = threads
    with LAUNCH:
        return kernel(*arguments)


def compiled(**options: Any) -> Callable[[Callable[..., Any]], Any]:
    """``numba.njit(**options)``, its results kept on disk."""

    def compile_kernel(function: Callable[..., Any]) -> Any:
        kernel = numba.njit(**options)(function)
        kernel._cache = _VariantFiles(function)
        return kernel

    return compile_kernel


@functools.lru_cache(maxsize=None)
def _text(path: str, _stamp: tuple[float, int]) -> str:
    """The source file's text, read once for each state (``_stamp``) that it is found in."""
    with open(path, encoding="utf-8") as file:
        return file.read()


@functools.lru_cache(maxsize=None)
def _definition(text: str, line: int) -> tuple[str, frozenset[str]]:
    """The definition that begins at this line of a source, without comments and layout, and the names in its decorators and defaults."""
    tree = ast.parse(textwrap.dedent("".join(inspect.getblock(text.splitlines(keepends=True)[line - 1 :]))))
    (function,) = tree.body
    assert isinstance(function, ast.FunctionDef)
    settings = (*function.decorator_list, *function.args.defaults, *filter(None, function.args.kw_defaults))
    return ast.dump(tree), frozenset(node.id for setting in settings for node in ast.walk(setting) if isinstance(node, ast.Name))


def _names(code: CodeType) -> Iterator[str]:
    yield from code.co_names
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            yield from _names(constant)


def _constant(value: Any) -> str:
    """The value and its type, which the compiled code follows too; a set's members in one order in every process."""
    if isinstance(value, np.ndarray):
        return repr((value.dtype.str, value.shape, value.tobytes()))
    if isinstance(value, (tuple, frozenset, set)):
        members = list(map(_constant, value))
        return f"{type(value).__name__} {members if isinstance(value, tuple) else sorted(members)}"
    return f"{type(value).__name__} {value!r}"


def _places(kinds: Iterable[Any]) -> Iterator[tuple[str, ...]]:
    """The fields of every named tuple among the types. The compiled code counts by their order, which isn't in the name of the type."""
    for kind in kinds:
        if isinstance(kind, BaseNamedTuple):
            yield kind.fields
        yield from _places(getattr(kind, "types", ()))


says_what_it_compiles = True
"""Not in a process that compiles for another one, which speaks for it (``first_compile``)."""


@functools.cache
def _tell_that_it_compiles(folder: str) -> None:
    tell(f"compiling loops that aren't in {folder} yet, which can take minutes; later runs find them there")


def folder_of(kernel: Any) -> str:
    """Where the compiled variants of ``kernel`` lie."""
    return kernel._cache._cache_path


def file_of(kernel: Any, kinds: tuple[Any, ...]) -> str:
    """Where the variant for arguments of these types lies once it is compiled. The name follows its code, so other code has another file."""
    return kernel._cache._file(kernel._cache._index_key(kinds, kernel.targetctx.codegen()))


class _VariantFiles(FunctionCache):
    def __init__(self, function: Callable[..., Any]) -> None:
        super().__init__(function)
        self._kernel = f"{function.__module__}.{function.__qualname__}"
        self._source = _text(inspect.getfile(function), self._cache_file._source_stamp)
        if numba.config.CACHE_DIR:
            # Numba names the folder in there after the source's path, which is another one in every checkout.
            self._cache_path = os.path.join(numba.config.CACHE_DIR, function.__module__.partition(".")[0])

    def _origin(self) -> str:
        """What the kernel is compiled from: its definition when it was imported and the constants it names, and the same for every kernel it calls. What else it
        names, such as an intrinsic or a module, counts with the whole text of its file."""
        found: dict[str, Any] = {}
        left = [self]
        while left:
            files = left.pop()
            definition, settings = _definition(files._source, files._py_func.__code__.co_firstlineno)
            named: list[tuple[str, str]] = []
            found[files._kernel] = definition, named
            around = files._py_func.__globals__
            for name in sorted(around.keys() & settings.union(_names(files._py_func.__code__))):
                value = around[name]
                if isinstance(value, Dispatcher):
                    if value._cache._kernel not in found:
                        left.append(value._cache)
                elif isinstance(value, (int, float, str, tuple, frozenset, set, np.generic, np.ndarray)):
                    named.append((name, _constant(value)))
                else:
                    named.append((name, files._elsewhere(value)))
        return repr(sorted(found.items()))

    def _elsewhere(self, value: Any) -> str:
        """Numba's and NumPy's by name, since the file's name has their versions. ``compiled``, which every kernel names, by its own definition: the rest of this
        file keeps results and changes none."""
        module = value.__name__ if isinstance(value, ModuleType) else getattr(value, "__module__", None) or self._py_func.__module__
        if module.partition(".")[0] in ("numba", "numpy"):
            return getattr(value, "__name__", None) or repr(value)
        if module == self._py_func.__module__:
            return self._source
        path = getattr(sys.modules[module], "__file__", None) or ""
        if not path.endswith(".py"):
            return module
        text = _text(path, (os.path.getmtime(path), os.path.getsize(path)))
        return _definition(text, compiled.__code__.co_firstlineno)[0] if value is compiled else text

    def _file(self, key: Any) -> str:
        made_by = sys.implementation.cache_tag, numba.__version__, np.__version__
        variant = hashlib.sha256(repr((made_by, key, *_places(key[0]), self._origin())).encode()).hexdigest()
        return os.path.join(self._cache_path, f"{self._kernel}.{variant}.nbc")

    def _load_overload(self, sig: Any, target_context: Any) -> Any:
        try:
            with open(self._file(self._index_key(sig, target_context.codegen())), "rb") as file:
                seal, content = file.read(hashlib.sha256().digest_size), file.read()
        except FileNotFoundError:
            if says_what_it_compiles:
                _tell_that_it_compiles(self._cache_path)
                log(f"compiling {self._kernel}")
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
