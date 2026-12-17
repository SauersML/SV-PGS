"""Fits side by side on one genotype source, which reads the genotypes once for what all of them need next.

A fit asks its source for a product or a sweep with ``together(work, request)``. Alone, it has its answer at once. Beside others
it waits until every fit still running has asked for something; the last one to ask then answers them all in one read, each kind
of work once over all its requests. So what runs together follows from the fits, never from their timing, and a run repeats.

A fit may have jobs of its own (the orders of its mode search): they take its place among the others until the last is done. What takes much
memory a fit does in its ``turn``: the others go on, and who needs one too waits.
"""
from __future__ import annotations

import contextlib
import contextvars
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from typing import Any

from sv_pgs.dual_solve import BlockWork, DualTileSource, Work, one_read
from sv_pgs.host_kernels import one_processor_free
from sv_pgs.memory_broker import begin
from sv_pgs.phase_timer import timing


class _Stopped(BaseException):
    """The caller of ``side_by_side`` is leaving: none of its jobs has an answer to wait for."""


class _Asked:
    """One fit's request and, once ``answered``, its answer or what it raised."""

    def __init__(self, work: Work, request: Any) -> None:
        self.work, self.request = work, request
        self.answer: Any = None
        self.error: BaseException | None = None
        self.answered = False


_Place = tuple[int, ...]
"""A seat: those of ``place``'s own jobs are (*place, 0), (*place, 1), ... The first caller's is ()."""


class _Meeting:
    """Where all who are seated wait for each other."""

    def __init__(self, source: Any) -> None:
        self.source = source
        self._seated: set[_Place] = {()}
        self._asked: dict[_Place, _Asked] = {}
        self._change = threading.Condition()
        self.turn: _Place | None = None
        """Who has the turn: given in a round, and given back before its holder asks for anything else."""

    def ask(self, seat: _Place, work: Work, request: Any) -> Any:
        with self._change:
            if seat not in self._seated:
                raise _Stopped
            asked = self._asked[seat] = _Asked(work, request)
            self._answer()
            self._change.wait_for(lambda: asked.answered or seat not in self._seated)
        if asked.error is not None:
            raise asked.error
        if not asked.answered:
            raise _Stopped
        return asked.answer

    def _within(self, place: _Place) -> set[_Place]:
        return {seat for seat in self._seated if seat[: len(place)] == place}

    def divide(self, place: _Place, seats: int) -> list[_Place]:
        """The ``seats`` that ``place`` is given up for."""
        own = [(*place, seat) for seat in range(seats)]
        with self._change:
            self._seated.remove(place)
            self._seated.update(own)
        return own

    def leave(self, seat: _Place) -> None:
        """``seat`` is free; the last to leave gives the place back in the same moment, so that nobody reads without who sat there."""
        with self._change:
            if seat not in self._seated:
                return
            self._seated.remove(seat)
            if not self._within(seat[:-1]):
                self._seated.add(seat[:-1])
            self._answer()

    def stop(self, place: _Place) -> None:
        """``place`` taken back from all who sit in its stead."""
        with self._change:
            if within := self._within(place):
                self._seated = self._seated - within | {place}
                self._asked = {seat: asked for seat, asked in self._asked.items() if seat not in within}
                self._change.notify_all()

    def _answer(self) -> None:
        """Runs what was asked for, if every fit has asked."""
        if not self._asked or len(self._asked) < len(self._seated):
            return
        waiting = [self._asked[seat] for seat in sorted(self._asked)]
        self._asked = {}
        self._read([[asked for asked in waiting if asked.work is work] for work in dict.fromkeys(asked.work for asked in waiting)])
        for asked in waiting:
            asked.answered = True
        self._change.notify_all()

    def _read(self, kinds: list[list[_Asked]]) -> None:
        """The answers to ``kinds``, each the requests for one kind of work, from one read. Work that fails is done again without the
        others and in halves: a fit without an answer costs no other its own, and what is too large for the memory is done in parts
        that fit."""
        started = time.perf_counter()
        try:
            outcomes = one_read(self.source, [(asked[0].work, [own.request for own in asked]) for asked in kinds])
        except Exception as error:
            outcomes = [error] * len(kinds)
        timing("together", time.perf_counter() - started, of=len(self._seated), **{asked[0].work.__name__.strip("_"): len(asked) for asked in kinds})
        again = []
        for asked, outcome in zip(kinds, outcomes, strict=True):
            if not isinstance(outcome, Exception):
                for own, answer in zip(asked, outcome, strict=True):
                    own.answer = answer
            elif len(asked) == len(kinds) == 1:
                asked[0].error = outcome
            else:
                half = len(asked) // 2
                again += [part for part in (asked[:half], asked[half:]) if part]
        del outcomes
        for part in again:
            self._read([part])


class _Seat(DualTileSource):
    """The source as one job of a meeting sees it."""

    def __init__(self, meeting: _Meeting, seat: _Place) -> None:
        source = meeting.source
        self.meeting, self.seat, self.share = meeting, seat, source.share
        self.array_module, self.sample_count, self.variant_count, self.block_bounds = source.array_module, source.sample_count, source.variant_count, source.block_bounds

    def together(self, work: Work, request: Any) -> Any:
        return self.meeting.ask(self.seat, work, request)

    def holds_codes(self) -> bool:
        return self.meeting.source.holds_codes()

    @contextlib.contextmanager
    def turn(self) -> Iterator[None]:
        while not self.together(_turn, self):
            pass
        try:
            yield
        finally:
            self.meeting.turn = None


def _turn(_source: Any, waiting: list[_Seat]) -> BlockWork:
    """Whether each of those who wait has the turn now: the first of them, once nobody has it."""

    def answers() -> list[bool]:
        meeting = waiting[0].meeting
        if meeting.turn is None:
            meeting.turn = waiting[0].seat
        return [meeting.turn == own.seat for own in waiting]

    return BlockWork(answers=answers)


def side_by_side(source: Any, jobs: Iterable[Any], seats: int, run: Callable[[Any, Any], None]) -> None:
    """``run(job, source)`` for every one of ``jobs``, ``seats`` of them at a time. What a job raises stops them all. Where ``source`` is a
    seat among other fits, the jobs sit there in its stead. Several jobs' source is one that they ``share``, also one at a time."""
    left = deque(jobs)
    if len(left) > 1:
        source = source.shared()
    seats = min(seats, len(left))
    if seats <= 1:
        for job in left:
            run(job, source)
        return
    meeting, place = (source.meeting, source.seat) if isinstance(source, _Seat) else (_Meeting(source), ())

    def next_job(_source: Any, requests: list[None]) -> BlockWork:
        return BlockWork(answers=lambda: [left.popleft() if left else None for _request in requests])

    def sit(seat: _Place) -> None:
        own = _Seat(meeting, seat)
        try:
            with one_processor_free():
                while (job := own.together(next_job, None)) is not None:
                    run(job, own)
        finally:
            meeting.leave(seat)

    with ThreadPoolExecutor(seats, thread_name_prefix="fit") as pool:
        try:
            ended, _running = wait([begin(pool, contextvars.copy_context().run, sit, seat) for seat in meeting.divide(place, seats)], return_when=FIRST_EXCEPTION)
            for fit in ended:
                fit.result()
        except BaseException:
            meeting.stop(place)
            raise
