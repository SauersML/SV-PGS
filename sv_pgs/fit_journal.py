"""What a stopped fit goes on from in the middle of a model.

What a fit does next follows from the answers of its long calculations. A ``Journal`` keeps these in their order (``once``). A fit that begins again runs the
same code, is given each answer that is there, and calculates from where they end. So no search keeps its variables here, and a fit that was stopped ends as
one that wasn't, to the bit.

Rounds that build on each other leave too much for that. There only what the last one left is here, from the ``owner`` of the calculation around them (its
``journal_running``), and the first round without an answer goes on from it (``arrived``): the learning of a law from samples (``law_learning``), and sweeps.

Calculations can lie within one another; those within go once the outer one has its answer. Arrays of the size of the records are kept apart (``Apart``), each
written once and only while the fit holds it. What nothing held any more is ``Gone`` when the fit goes on, so whatever reads such arrays has to be ``recorded``.

A search in another process has its answers here too (``carried``). What it holds of the fit's arrays, it holds here (``own_process``).

A journal is saved where the fit says it can go on from there (``pause``), and within a read of the genotypes where its owner says so (``midway``), as units (``finished``): the newest course whose
arrays are all there counts. The fit waits while what it has is copied in memory. A thread beside it writes the copy, and only then what came before goes."""
from __future__ import annotations

import contextlib
import functools
import gc
import math
import threading
import time
import weakref
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextvars import ContextVar
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from types import FunctionType
from typing import Any, ClassVar

import numpy as np

from sv_pgs.finished import Unit, discard, empty
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.progress import GB, log, timing
from sv_pgs.saved_values import Laid, Memory, decode, encode, laid, read
from sv_pgs.shared_arrays import shared

EVERY = 300.0
"""The seconds from one save of a fit to the next. A machine that goes without notice shall cost ten minutes at most, and to these five come the writing, the minute after which a folder is sent to its
mirror, and the way there."""

SHARE = 0.01
"""The most of a fit's time in which it may wait for its saves."""

_ASKED = -math.inf
"""When somebody last asked for a save at once (``save_soon``)."""

_COPY = threading.Lock()
"""Whoever saves a copy has it until that is written, so that the fits of a process hold one at a time. The others save later, or without a copy where a save has to be: all of a card's
fits finish learning in the same moment, and 15 that waited for turns took 20 s to write .2 GB."""


class OtherCourse(RuntimeError):
    """The fit asked for something else than it did before it was stopped."""


class Apart:
    """A value that is written once, by itself, for as long as the fit holds it. Unless it is ``settled``, its arrays can change after a save, which then has a copy."""

    settled: ClassVar[bool] = False


class Gone:
    """A value that nothing held any more when the fit was stopped. Its arrays are empty."""

    def __getattr__(self, name: str) -> np.ndarray:
        if name.startswith("__"):
            raise AttributeError(name)
        return np.empty(0)


@dataclass
class _Answer:
    """One long calculation: its answer as JSON, whose arrays are beside it, or None while it runs, with what is finished ``within`` it. ``told`` is what it did to
    values other than its answer (``tell``)."""

    name: str
    found: dict[str, Any] | None = None
    arrays: list[np.ndarray] = field(default_factory=list)
    told: list[Any] = field(default_factory=list)
    within: list[_Answer] = field(default_factory=list)

    def count(self) -> int:
        return 1 if self.found is not None else sum(answer.count() for answer in self.within)


class _Course:
    """What is calculated in one process: the calculation under way there, if nothing in it is recorded, and the values there that answers name by a number."""

    def __init__(self) -> None:
        self._whole: _Answer | None = None
        # Each value's weak reference by its number, and its number by its id.
        self._values: dict[int, weakref.ref] = {}
        self._numbers: dict[int, int] = {}
        self._next = 0

    def _tried(self, compute: Callable[[], Any], whole: _Answer | None) -> tuple[Any, Exception | None]:
        """The value, or what was raised in its place."""
        self._whole = whole
        try:
            return compute(), None
        except MemoryError:
            # No answer: a fit that goes on elsewhere may have the room.
            raise
        except Exception as error:
            return None, error
        finally:
            self._whole = None

    def _put(self, answer: _Answer, value: Any, error: Exception | None, owner: Any = None) -> None:
        found: dict[str, Any] = {"error": _error(error)} if error is not None else {"value": self._encode(value, answer)}
        if owner is not None:
            found["owner"] = self._encode(owner.journal_state(), answer)
        answer.found = {**found, "next": self._next}

    def _again(self, answer: _Answer, owner: Any = None) -> Any:
        """What ``answer`` holds, and what it did beside."""
        assert answer.found is not None
        for number, act, arguments in answer.told:
            getattr(self._value(number), act)(*self._decode(arguments, answer))
        self._next = answer.found["next"]
        if owner is not None:
            owner.journal_take(self._decode(answer.found["owner"], answer))
        if "error" in answer.found:
            module, name, message = answer.found["error"]
            raise getattr(import_module(module), name)(message)
        return self._decode(answer.found["value"], answer)

    def tell(self, value: Any, act: str, *arguments: Any) -> None:
        number = self._numbers.get(id(value))
        if self._whole is not None and number is not None:
            self._whole.told.append([number, act, self._encode(arguments, self._whole)])

    def _encode(self, value: Any, answer: _Answer) -> Any:
        def keep(array: np.ndarray) -> int:
            answer.arrays.append(np.array(array, order="K"))
            return len(answer.arrays) - 1

        return encode(value, keep, lambda value: {"calculation": value.__qualname__} if isinstance(value, FunctionType) else self._number(value))

    def _decode(self, value: Any, answer: _Answer) -> Any:
        return decode(value, lambda place: answer.arrays[place].copy(order="K"), self._value)

    def _number(self, value: Any) -> int | None:
        return self._numbers.get(id(value))

    def _name(self, value: Any, number: int) -> None:
        numbers, key = self._numbers, id(value)
        self._values[number] = weakref.ref(value, lambda _gone: numbers.pop(key, None))
        numbers[key] = number

    def named(self, value: Any) -> None:
        if self._whole is None:
            self._name(value, self._next)
            self._next += 1

    def _value(self, number: Any) -> Any:
        if isinstance(number, dict):
            return _calculation(number["calculation"])
        reference = self._values.get(number)
        value = None if reference is None else reference()
        return Gone() if value is None else value


class _CourseElsewhere(_Course):
    """The part of a fit that another process than its journal's does. Its answers go to the journal by ``once``, in their place among those of the
    fit's own process, and only this reads them: the values that they name are here."""

    def __init__(self, once: Callable[..., Any], pause: Callable[[], None]) -> None:
        super().__init__()
        self._once, self._pause = once, pause

    def once(self, name: str, compute: Callable[[], Any], owner: Any = None, whole: bool = False, keeps: bool = False) -> Any:
        if self._whole is not None:
            return compute()
        answer, made = _Answer(name), []

        def calculated() -> tuple[Any, ...]:
            made.append(self._tried(compute, answer if whole else None))
            self._put(answer, *made[0])
            return answer.found, answer.arrays, answer.told

        found = self._once(name, calculated, owner, whole, keeps)
        if not made:
            answer.found, answer.arrays, answer.told = found
            return self._again(answer)
        value, error = made[0]
        if error is not None:
            raise error
        return value

    def pause(self) -> None:
        if self._whole is None:
            self._pause()


AHEAD = "the first new answer since it was stopped"
"""What the log says once a fit that goes on has done something new."""


class Journal(_Course):
    """The journal in ``folder`` of the one fit that ``facts`` name, for one thread."""

    def __init__(self, folder: Path, facts: Mapping[str, str]) -> None:
        super().__init__()
        self._folder, self._facts = folder, dict(facts)
        self._here: list[_Answer] = []
        self._answers, self._place = self._here, 0
        self._owners: list[Any] = []
        self._written: set[int] = set()
        self._lasting: set[int] = set()
        # What the answer that is written down names, held until then.
        self._mentioned: dict[int, Apart] = {}
        self._saves, self._running, self._new = 0, False, False
        # When the last save began, how long the fit waited for it, and how long it took to write.
        self._saved, self._waited, self._wrote = time.monotonic(), 0.0, 0.0
        self._writer = ThreadPoolExecutor(1, thread_name_prefix="fit journal")
        self._writing: Future[None] | None = None
        self._load()
        self._left = sum(answer.count() for answer in self._answers)
        # Until this journal has an answer that the stopped fit did not have.
        self._behind = self._left > 0 or self._running
        if self._behind:
            log(f"fit journal: {folder.name} goes on after {self._left} answers")

    # answers

    def once(self, name: str, compute: Callable[[], Any], owner: Any = None, whole: bool = False, keeps: bool = False) -> Any:
        if self._whole is not None:
            return compute()
        here, place = self._here, self._place
        if place == len(here):
            here.append(_Answer(name))
        answer = here[place]
        if answer.name != name:
            raise OtherCourse(f"{self._folder.name}: {name} in place of {answer.name}")
        self._place = place + 1
        if answer.found is not None:
            self._left -= 1
            return self._again(answer, owner)
        self._here, self._place = answer.within, 0
        self._owners.append(owner)
        try:
            value, error = self._tried(compute, answer if whole else None)
        finally:
            self._here, self._place = here, place + 1
            self._owners.pop()
        self._put(answer, value, error, owner)
        answer.within, self._new = [], True
        if self._behind:
            self._behind = False
            log(f"fit journal: {self._folder.name}: {AHEAD}")
        if error is not None:
            self._mentioned.clear()
            raise error
        if keeps:
            self._lasting |= self._mentioned.keys()
            self.save(waits=True)
        self._mentioned.clear()
        return value

    # values that answers name

    def _number(self, value: Any) -> int | None:
        if isinstance(value, Apart):
            if id(value) not in self._numbers:
                self.named(value)
            self._mentioned[self._numbers[id(value)]] = value
        return super()._number(value)

    def kept(self, make: Callable[[], Any]) -> Any:
        if self._whole is None and self._left:
            self._next += 1
            return self._value(self._next - 1)
        value = make()
        self.named(value)
        return value

    def _value(self, number: Any) -> Any:
        value = super()._value(number)
        if isinstance(value, Gone) and number in self._written:
            value = read(self._unit(f"held{number}").place, shared)
            self._name(value, number)
        return value

    # the files

    def _unit(self, name: str) -> Unit:
        return Unit(self._folder / name, self._facts)

    def _courses(self) -> list[Path]:
        """Newest first."""
        return sorted(self._folder.glob("course*"), key=lambda place: int(place.name.removeprefix("course")), reverse=True)

    def _load(self) -> None:
        for place in self._courses():
            record = self._unit(place.name).record()
            if record is not None and all(self._unit(f"held{number}").record() is not None for number in record["values"]["held"]):
                self._here[:], self._lasting = read(place, np.empty)
                self._written, self._saves = set(record["values"]["held"]), int(place.name.removeprefix("course"))
                self._running = -self._saves in self._written
                break
            # The machine was taken away while this one was sent to the mirror, and the one before is whole there; or it is of another fit.
            log(f"fit journal: {self._folder.name} does not go on from {place.name}: {self._unit(place.name).changed() if record is None else 'a value that it names is not there'}")
            discard(place)
        else:
            empty(self._folder)
        for place in self._folder.glob("held*"):
            if int(place.name.removeprefix("held")) not in self._written:
                discard(place)

    def pause(self) -> None:
        if self._writing is not None and self._writing.done():
            self._writing.result()  # raises what went wrong
        if self._whole is None and self._new and self._is_time():
            self.save()

    def midway(self) -> Callable[[], None]:
        owner = next((own for own in reversed(self._owners) if own is not None), None)
        return self._save_midway if getattr(owner, "journal_midway", False) else _nothing

    def _save_midway(self) -> None:
        # An error here would be that of every fit in the read. After a save that failed the next ``pause`` has it.
        if self._is_time() and (self._writing is None or self._writing.done() and self._writing.exception() is None):
            self.save()

    def _is_time(self) -> bool:
        # Where writing takes long, every other fit of the process has its turn before this one's next.
        return self._saved < _ASKED or time.monotonic() - self._saved >= max(EVERY, self._waited / SHARE, len(_OPEN) * self._wrote)

    def save(self, waits: bool = False) -> None:
        """With ``waits`` it is saved now, whatever is being written. Without, nothing is saved while this fit's last save is written, or the copy of another's."""
        if not waits and (_COPY.locked() or self._writing is not None and not self._writing.done()):
            return
        if waits and self._writing is not None:
            self._writing.result()  # raises what went wrong
        began = time.monotonic()
        number, new, course, needed = self._taken()
        size, copied, broker = sum(own.copied_bytes for own in new.values()), True, current_broker()
        with contextlib.ExitStack() as room:
            if size:
                copied = _COPY.acquire(blocking=False)
                if not copied and not waits:
                    return
                if copied:
                    room.callback(_COPY.release)
                    # Where a copy has no room it would push tables out, which take longer to make than this to write. So the fit waits.
                    copied = broker is None or broker.admits(HOST, size)
                if broker is not None and copied:
                    room.enter_context(broker.reserve(HOST, size, "a save of a fit, until it is written"))
                if copied:
                    new = {name: own.copied() for name, own in new.items()}
            given = room.pop_all()
            try:
                self._writing = self._writer.submit(self._write, number, new, course, needed, given)
            except BaseException:
                given.close()
                raise
        if not copied:
            wait([self._writing])
        self._saves, self._running, self._new = number, False, False
        self._saved, self._waited = began, time.monotonic() - began
        timing("fit_journal", self._waited, saves=number, answers=len(self._answers), copied=f"{copied * size / GB:.3f}")

    def _taken(self) -> tuple[int, dict[int, Laid], Laid, set[int]]:
        """The fit as it is now: the save's number, what is written with it, its course, and all the numbers that this needs."""
        # What only reference cycles still hold isn't needed.
        gc.collect()
        held: dict[int, Any] = {number: value for number, reference in list(self._values.items()) if isinstance(value := reference(), Apart)}
        number = self._saves + 1
        # Under a number of its own: its memory is free again once it is taken, which that of the answers isn't.
        running = next((found for owner in reversed(self._owners) if owner is not None and (found := owner.journal_running()) is not None), None)
        if running is not None:
            held[-number] = running
        needed = held.keys() | self._lasting
        self._values = {name: reference for name, reference in self._values.items() if reference() is not None}
        new = {name: laid(held[name], settled=isinstance(held[name], Apart) and held[name].settled) for name in sorted(needed - self._written)}
        # The answers' own arrays are the journal's, and nobody changes them.
        return number, new, laid((self._answers, self._lasting)), needed

    def _write(self, save: int, new: dict[int, Laid], course: Laid, needed: set[int], room: contextlib.ExitStack) -> None:
        began, size = time.monotonic(), sum(own.nbytes for own in new.values())
        with room:
            try:
                for number, value in new.items():
                    with self._unit(f"held{number}").make() as folder:
                        value.write(folder)
                with self._unit(f"course{save}").make(held=sorted(needed)) as folder:
                    course.write(folder)
                for place in self._courses()[1:]:
                    discard(place)
                for number in self._written - needed:
                    discard(self._unit(f"held{number}").place)
                self._written = needed
            finally:
                new.clear()
        self._wrote = time.monotonic() - began
        log(f"fit journal: {self._folder.name}: save {save}, {size / GB:.3f} GB, is on the disk after {self._wrote:.1f} s")

    def close(self) -> None:
        """What is being written is on the disk afterwards."""
        self._writer.shutdown()
        if self._writing is not None and (error := self._writing.exception()) is not None:
            log(f"fit journal: {self._folder.name}: the last save could not be written: {error}")

    def arrived(self, memory: Memory | None) -> Any:
        if self._left or not self._running:
            return None
        self._running = False
        return read(self._unit(f"held{-self._saves}").place, memory)


_OPEN: weakref.WeakSet[Journal] = weakref.WeakSet()
"""The journals that are kept now."""

_CURRENT: ContextVar[Any] = ContextVar("fit_journal", default=None)


def save_soon() -> None:
    """Every fit of this process is saved where it next can be: the machine is about to be taken away. It may be too late for that, so nothing depends on it."""
    global _ASKED
    _ASKED = time.monotonic()


def _nothing() -> None:
    pass


def _error(error: Exception) -> list[str]:
    return [type(error).__module__, type(error).__qualname__, str(error)]


def _calculation(name: str) -> Callable[..., Any]:
    def gone(*_arguments: Any) -> Any:
        raise OtherCourse(f"{name} asks for what is no longer there")

    gone.__qualname__ = name
    return recorded(gone)


def once(name: str, compute: Callable[[], Any], *, owner: Any = None, whole: bool = False, keeps: bool = False) -> Any:
    """``compute()``, or its answer where the journal has it. ``owner``: what it changes, whose ``journal_state`` is kept after it and
    given to ``journal_take``. ``whole``: nothing within it is recorded. ``keeps``: the arrays that it names stay, whoever holds them."""
    journal = _CURRENT.get()
    return compute() if journal is None else journal.once(name, compute, owner, whole, keeps)


def recorded(function: Callable[..., Any]) -> Any:
    """``function``, each call of it ``once`` and whole."""

    @functools.wraps(function)
    def call(*arguments: Any, **named_arguments: Any) -> Any:
        return once(function.__qualname__, lambda: function(*arguments, **named_arguments), whole=True)

    return call


def kept(make: Callable[[], Any]) -> Any:
    """``make()``, an ``Apart`` value, or the one that was made here before the fit was stopped."""
    journal = _CURRENT.get()
    return make() if journal is None else journal.kept(make)


def named(value: Any) -> None:
    """Answers can name ``value``, which the fit makes again when it goes on."""
    if (journal := _CURRENT.get()) is not None:
        journal.named(value)


def tell(value: Any, act: str, *arguments: Any) -> None:
    """``value.act(*arguments)``, which is done again where the answer of the calculation around it is given from the journal."""
    if (journal := _CURRENT.get()) is not None:
        journal.tell(value, act, *arguments)
    getattr(value, act)(*arguments)


def pause() -> None:
    """The fit can go on from here: its journal is saved if it is time."""
    if (journal := _CURRENT.get()) is not None:
        journal.pause()


def midway() -> Callable[[], None]:
    """What a read of the genotypes may call between its blocks, in any thread while the fit waits for the read: the journal is saved there if it is time and the calculation's owner has
    ``journal_midway``, which says that its ``journal_running`` holds how far a read has come."""
    journal = _CURRENT.get()
    return journal.midway() if isinstance(journal, Journal) else _nothing


def arrived(memory: Memory | None = None) -> Any:
    """What was ``journal_running`` when the fit was stopped, given once, after the last answer; else None. ``memory`` is ``saved_values.read``'s: without it the arrays stay in their file, for
    whoever copies them into its own."""
    journal = _CURRENT.get()
    return None if journal is None else journal.arrived(memory)


@contextlib.contextmanager
def keeping(folder: Path, facts: Mapping[str, str]) -> Iterator[None]:
    """What is done here has its journal in ``folder``."""
    journal = Journal(folder, facts)
    _OPEN.add(journal)
    before = _CURRENT.set(journal)
    try:
        yield
    finally:
        _CURRENT.reset(before)
        _OPEN.discard(journal)
        journal.close()


def carried(function: Callable[..., Any], arguments: tuple[Any, ...]) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    """What another process has to call, and on what, so that ``function(*arguments)`` there has its answers in this journal (``own_process``)."""
    journal = _CURRENT.get()
    return (function, arguments) if journal is None else (_there, (journal.once, journal.pause, function, *arguments))


def _there(once: Callable[..., Any], pause: Callable[[], None], function: Callable[..., Any], *arguments: Any) -> Any:
    before = _CURRENT.set(_CourseElsewhere(once, pause))
    try:
        return function(*arguments)
    finally:
        _CURRENT.reset(before)


def branch(name: str) -> contextlib.AbstractContextManager[None]:
    """What is done here has a journal of its own, in the current one's folder: it may run beside others."""
    journal = _CURRENT.get()
    return contextlib.nullcontext() if journal is None else keeping(journal._folder / name, {**journal._facts, "branch": name})
