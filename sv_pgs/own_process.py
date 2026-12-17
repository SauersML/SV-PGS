"""A part of a fit in a process of its own, which uses what the fit has as if it were there.

Python runs one thread of a process at a time. The search for a trait's prior is many thousand short kernels with Python between them, so the
searches of a group in threads wait for each other: 15 of them on 16 processors took 288 s, and 268 s with nothing locked but Python itself. In
processes they took 99 s, and one alone 57 s.

``OwnProcess.call(function, ...)`` is ``function(...)`` there. A function that has no name in a module stays where it is, and so does an object whose
class says ``stays_here``: the other side has a ``_There`` in its stead, whose calls come back. Who has called answers the other's calls until its own answer
comes. So one side works at a time, neither can wait for the other for good, and where one ends the other's wait is over.

An array of a page or more goes in memory that both map, and one that lies there already isn't copied (``shared_arrays``)."""
from __future__ import annotations

import contextlib
import gc
import io
import itertools
import mmap
import os
import pickle
import select
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
import weakref
from collections import deque
from collections.abc import Callable
from types import BuiltinFunctionType, FunctionType, MethodType, ModuleType
from typing import Any

import numba
import numpy as np

from sv_pgs import progress
from sv_pgs.phase_timer import parts_apart, take_in, timing
from sv_pgs.scale_mixture import MixtureHyperparameters
from sv_pgs.shared_arrays import Memory, mapped, new_memory, place_of

_LENGTH = struct.Struct("Q")
_MOST_FILES = 253
"""The most open files that Linux sends with a message (SCM_MAX_FD)."""


class _Ended(BaseException):
    """The other side is gone. No Exception, since it is nothing that a calculation here came to (``fit_journal``)."""


class _There:
    """What stayed on the other side of ``line``, under its ``number``: called there, and asked there for its attributes."""

    def __init__(self, line: _Line, number: int) -> None:
        self.line, self.number = line, number
        weakref.finalize(self, line.forgotten.append, number)

    def __call__(self, *arguments: Any) -> Any:
        return self.line.call(self, *arguments)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return self.line.call(getattr, self, name)


def _stays(value: Any) -> bool:
    """Whether the other process can't find ``value`` by a module and a name."""
    if isinstance(value, BuiltinFunctionType):
        return not isinstance(value.__self__, ModuleType)
    if not isinstance(value, FunctionType):
        return isinstance(value, MethodType) or getattr(type(value), "stays_here", False)
    found: Any = None if value.__module__ == "__main__" else sys.modules.get(value.__module__)
    for name in value.__qualname__.split("."):
        found = getattr(found, name, None)
    return found is not value


class _Writer(pickle.Pickler):
    """A message, and the ``memories`` its arrays lie in."""

    def __init__(self, written: io.BytesIO, line: _Line) -> None:
        super().__init__(written, pickle.HIGHEST_PROTOCOL)
        self._line = line
        self._placed: dict[int, tuple[Any, ...]] = {}
        self._new: list[tuple[int, Any, str]] = []
        self._size = 0
        self.memories: list[Memory] = []

    def persistent_id(self, value: Any) -> tuple[Any, ...] | None:
        if type(value) is np.ndarray:
            return None if value.nbytes < mmap.PAGESIZE or value.dtype.hasobject else self._array(value)
        if type(value) is _There:
            return "here", value.number
        if type(value) is MixtureHyperparameters:
            return self._line.known(value)
        return ("there", self._line.keep(value)) if _stays(value) else None

    def _array(self, value: np.ndarray) -> tuple[Any, ...]:
        """Which memory it is in, None for the message's own, from where on and how it lies there."""
        placed = self._placed.get(id(value))
        if placed is None:
            place, order, strides, index = place_of(value), "F" if value.flags.fnc else "C", None, None
            if place is None:
                start, self._size = self._size, self._size + -(-value.nbytes // mmap.PAGESIZE) * mmap.PAGESIZE
                self._new.append((start, value, order))
            else:
                memory, start = place
                strides, index = value.strides, next((at for at, held in enumerate(self.memories) if held is memory), len(self.memories))
                self.memories[index:] = self.memories[index:] or [memory]
            placed = self._placed[id(value)] = "array", index, start, value.shape, value.dtype.str, strides, order
        return placed

    def lay_down(self) -> int:
        """Copies the arrays that no other process can map yet into memory of their own, the last of ``memories``; gives its bytes."""
        if self._new:
            memory = new_memory(self._size)
            for start, value, order in self._new:
                np.ndarray(value.shape, value.dtype, memory, start, order=order)[...] = value
            self.memories.append(memory)
        return self._size


class _Reader(pickle.Unpickler):
    def __init__(self, body: bytearray, memories: list[Memory], line: _Line) -> None:
        super().__init__(io.BytesIO(body))
        self._memories, self._line = memories, line

    def persistent_load(self, place: tuple[Any, ...]) -> Any:
        kind, *said = place
        if kind == "array":
            index, start, shape, dtype, strides, order = said
            if index is None:
                self._line.laid_down.add(self._memories[-1])
            return np.ndarray(shape, dtype, self._memories[-1 if index is None else index], start, strides, order)
        return self._line.found(kind, *said)


class _Line:
    """One end of the line. ``workers`` says on how many threads the other side may compute from the next message on; None on the side that is told."""

    def __init__(self, end: socket.socket, workers: Callable[[], int] | None) -> None:
        self._end, self._workers = end, workers
        self._numbers = itertools.count(0 if workers is None else 1, 2)
        self._kept: dict[int, Any] = {}
        self._values: dict[int, MixtureHyperparameters] = {}
        self._number_of: dict[int, int] = {}
        self.forgotten: deque[int] = deque()
        """The numbers of what stayed there and nobody here has any more."""
        self.answered = True
        self.laid_down: weakref.WeakSet[Memory] = weakref.WeakSet()
        """The memories that were made for a message to here, as long as an array here lies in one. The other side has let go of them."""
        self.left_there = 0
        """The bytes of those made for the other side that it still had when it was last heard of, and of those sent since."""

    def keep(self, value: Any) -> int:
        number = next(self._numbers)
        self._kept[number] = value
        return number

    def known(self, value: MixtureHyperparameters) -> tuple[Any, ...]:
        """Its number, with what it holds the first time: hyperparameters asked for again are the same object there as well."""
        number = self._number_of.get(id(value))
        if number is not None:
            return "known", number
        number = next(self._numbers)
        self._remember(number, value)
        return "new", number, value.coefficients, value.log_smoothing

    def _remember(self, number: int, value: MixtureHyperparameters) -> None:
        self._values[number], self._number_of[id(value)] = value, number

    def found(self, kind: str, number: int, *fields: Any) -> Any:
        if kind == "there":
            return _There(self, number)
        if kind == "here":
            return self._kept[number]
        if kind == "new":
            self._remember(number, MixtureHyperparameters(*fields))
        return self._values[number]

    def clear(self) -> None:
        """Nothing that was said counts for the next call."""
        self._kept.clear()
        self._values.clear()
        self._number_of.clear()
        self.left_there = 0

    def _send(self, kind: str, content: Any, parts: dict[str, float]) -> None:
        forgotten = [self.forgotten.popleft() for _number in range(len(self.forgotten))]
        written = io.BytesIO()
        writer = _Writer(written, self)
        writer.dump((kind, content, parts, forgotten, 0 if self._workers is None else self._workers(), sum(map(len, self.laid_down))))
        self.left_there += writer.lay_down()
        body = written.getbuffer()
        try:
            socket.send_fds(self._end, [_LENGTH.pack(body.nbytes)], [memory.file for memory in writer.memories])
            self._end.sendall(body)
        except (BrokenPipeError, ConnectionResetError) as error:
            raise _Ended from error

    def _received(self) -> tuple[str, Any]:
        try:
            length, files, _flags, _address = socket.recv_fds(self._end, _LENGTH.size, _MOST_FILES, socket.MSG_WAITALL)
            memories = [mapped(file) for file in files]
            body = bytearray(_LENGTH.unpack(length)[0] if length else 0)
            left = memoryview(body)
            while left.nbytes and (size := self._end.recv_into(left)):
                left = left[size:]
        except ConnectionResetError as error:
            raise _Ended from error
        if not body or left.nbytes:
            raise _Ended
        kind, content, parts, forgotten, workers, self.left_there = _Reader(body, memories, self).load()
        for number in forgotten:
            self._kept.pop(number, None)
        if workers:
            numba.set_num_threads(min(workers, numba.config.NUMBA_NUM_THREADS))
        take_in(parts)
        return kind, content

    def answer(self) -> None:
        """Waits for the other side's call and answers it."""
        self._answer(*self._received()[1])

    def _answer(self, function: Callable[..., Any], arguments: tuple[Any, ...]) -> None:
        with parts_apart() as parts:
            try:
                kind, content = "answer", function(*arguments)
            except Exception as error:
                error.add_note(traceback.format_exc())
                kind, content = "error", error
        del function, arguments
        self._send(kind, content, parts)

    def call(self, function: Callable[..., Any], *arguments: Any) -> Any:
        """``function(*arguments)`` on the other side."""
        if self._workers is None:
            # The other side works now, and what only cycles hold here is memory that it may need.
            gc.collect()
        self.answered = False
        self._send("call", (function, arguments), {})
        del arguments
        while True:
            kind, content = self._received()
            if kind == "call":
                self._answer(*content)
                del content
                continue
            self.answered = True
            if kind == "error":
                raise content
            return content


class OwnProcess:
    """A process that computes on as many threads as ``workers`` says whenever it hears from here. It ends with this one, or by ``end``."""

    def __init__(self, workers: Callable[[], int]) -> None:
        here, there = socket.socketpair()
        with there:
            self._process = subprocess.Popen(
                [sys.executable, "-P", "-c", "from sv_pgs.own_process import serve; serve()", str(there.fileno()), repr(progress.began()), repr(time.monotonic())],
                pass_fds=(there.fileno(),),
                # The matrices that BLAS gets there are small, and its threads would be beside those of every other process.
                env={**os.environ, "PYTHONPATH": os.pathsep.join(path or os.getcwd() for path in sys.path), "OPENBLAS_NUM_THREADS": "1"},
            )
        self._end = here
        self._line = line = _Line(here, workers)
        progress.helpers[self._process.pid] = lambda: line.left_there

    @property
    def ended(self) -> bool:
        return self._process.poll() is not None or not self._line.answered

    def call(self, function: Callable[..., Any], *arguments: Any) -> Any:
        """``function(*arguments)`` there. MemoryError where the system ended the process, as it does when memory runs out."""
        try:
            return self._line.call(function, *arguments)
        except _Ended:
            code = self._process.wait()
            kind = MemoryError if code == -signal.SIGKILL else RuntimeError
            raise kind(f"a fit's own process ended with {code}") from None
        finally:
            self._line.clear()

    def end(self) -> None:
        """Ends it, whatever it is doing. Another thread's ``call`` raises then."""
        self._process.terminate()
        self._process.wait()
        progress.helpers.pop(self._process.pid, None)

    def close(self) -> None:
        self.end()
        self._end.close()


def _end_with(end: socket.socket) -> None:
    """Ends this process as soon as nobody is on the other side of the line."""
    other = select.poll()
    other.register(end, 0)
    other.poll()
    os._exit(1)


def serve() -> None:
    """What the process does: it answers its line. It says at the end of each call how long that took and what the process holds."""
    file, began, started = sys.argv[1:]
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    progress.begin_at(float(began))
    end = socket.socket(fileno=int(file))
    threading.Thread(target=_end_with, args=(end,), name="end-with-the-fit", daemon=True).start()
    line = _Line(end, None)
    import sv_pgs.full_data_fit  # noqa: F401  (a function-level import, since that module's groups use this one)

    # What is there by now stays. The searches for cycles, one before each call, pass it over.
    gc.freeze()
    timing("own_process", time.monotonic() - float(started))
    with contextlib.suppress(_Ended):
        while True:
            line.answer()
            line.clear()
            gc.collect()
            timing("own_process", time.monotonic() - float(started))
