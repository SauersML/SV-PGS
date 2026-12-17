"""What a stopped fit goes on from in the middle of a model.

What a fit does next follows from the answers of its long calculations. A ``Journal`` keeps these in their order (``once``). A fit that begins again runs the
same code, is given each answer that is there, and calculates from where they end. So no search keeps its variables here, and a fit that was stopped ends as
one that wasn't, to the bit.

Rounds that build on each other leave too much for that. There only what the last one left is here, from the ``owner`` of the calculation around them (its
``journal_running``), and the first round without an answer goes on from it (``arrived``): the learning of a law from samples (``law_learning``), and sweeps.

Calculations can lie within one another; those within go once the outer one has its answer. Arrays of the size of the records are kept apart (``Apart``), each
written once and only while the fit holds it. What nothing held any more is ``Gone`` when the fit goes on, so whatever reads such arrays has to be ``recorded``.

A search in another process has its answers here too (``carried``). What it holds of the fit's arrays, it holds here (``own_process``).

A journal is written where the fit says it can go on from there (``pause``), as units (``units``): the newest course whose arrays are all there counts."""
from __future__ import annotations

import contextlib
import functools
import gc
import time
import weakref
from collections.abc import Callable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from types import FunctionType
from typing import Any

import numpy as np

from sv_pgs.phase_timer import timing
from sv_pgs.progress import log
from sv_pgs.saved_values import Memory, decode, encode, read, write
from sv_pgs.shared_arrays import shared
from sv_pgs.units import Unit, discard, empty

SHARE = 0.01
"""The most of a fit's time that writing its journals may take."""


class OtherCourse(RuntimeError):
    """The fit asked for something else than it did before it was stopped."""


class Apart:
    """A value that is written once, by itself, for as long as the fit holds it."""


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
        self._began, self._seconds, self._last = time.monotonic(), 0.0, 0.0
        self._load()
        self._left = sum(answer.count() for answer in self._answers)
        if self._left:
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
        if error is not None:
            self._mentioned.clear()
            raise error
        if keeps:
            self._lasting |= self._mentioned.keys()
            self.save()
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
            # The machine was taken away while this one was sent to the mirror, and the one before is whole there.
            discard(place)
        else:
            empty(self._folder)
        for place in self._folder.glob("held*"):
            if int(place.name.removeprefix("held")) not in self._written:
                discard(place)

    def pause(self) -> None:
        if self._whole is None and self._new and (self._seconds + self._last) * len(_OPEN) <= SHARE * (time.monotonic() - self._began):
            self.save()

    def save(self) -> None:
        began = time.monotonic()
        # What only reference cycles still hold isn't needed.
        gc.collect()
        held = {number: value for number, reference in list(self._values.items()) if isinstance(value := reference(), Apart)}
        self._saves += 1
        # Under a number of its own: its memory is free again once it is taken, which that of the answers isn't.
        running = next((found for owner in reversed(self._owners) if owner is not None and (found := owner.journal_running()) is not None), None)
        if running is not None:
            held[-self._saves] = running
        needed = held.keys() | self._lasting
        self._values = {number: reference for number, reference in self._values.items() if reference() is not None}
        for number in sorted(needed - self._written):
            with self._unit(f"held{number}").make() as folder:
                write(folder, held[number])
        with self._unit(f"course{self._saves}").make(held=sorted(needed)) as folder:
            write(folder, (self._answers, self._lasting))
        for place in self._courses()[1:]:
            discard(place)
        for number in self._written - needed:
            discard(self._unit(f"held{number}").place)
        self._written, self._running, self._new = set(needed), False, False
        self._last = time.monotonic() - began
        self._seconds += self._last
        timing("fit_journal", self._last, saves=self._saves, answers=len(self._answers), held=len(needed))

    def arrived(self, memory: Memory | None) -> Any:
        if self._left or not self._running:
            return None
        self._running = False
        return read(self._unit(f"held{-self._saves}").place, memory)


_OPEN: weakref.WeakSet[Journal] = weakref.WeakSet()
"""The journals that are written now. They share the time, since each fit that writes keeps those in step with it waiting."""

_CURRENT: ContextVar[Any] = ContextVar("fit_journal", default=None)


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
    """The fit can go on from here: its journal is written, unless that would take more than its ``SHARE`` of the time."""
    if (journal := _CURRENT.get()) is not None:
        journal.pause()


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
