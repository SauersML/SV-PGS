"""Fits side by side on one genotype source, whose wide work runs together.

A fit asks its source for a product or a sweep with ``together(work, request)``. Alone, it has its answer at once. Beside others
it waits until every fit still running has asked for something; the last one to ask then runs what they asked for, each kind of
work once over all its requests. So what runs together follows from the fits, never from their timing, and a run repeats.
"""
from __future__ import annotations

import contextvars
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from typing import Any

from sv_pgs.dual_solve import DualTileSource
from sv_pgs.host_kernels import one_processor_free
from sv_pgs.memory_broker import begin
from sv_pgs.phase_timer import timing

Work = Callable[[Any, list[Any]], Sequence[Any]]
"""work(source, requests): the requests' answers in their order, each what it is alone but for rounding."""


class _Stopped(BaseException):
    """The caller of ``side_by_side`` is leaving: no fit has an answer to wait for."""


class _Asked:
    """One fit's request and, once ``answered``, its answer or what it raised."""

    def __init__(self, work: Work, request: Any) -> None:
        self.work, self.request = work, request
        self.answer: Any = None
        self.error: BaseException | None = None
        self.answered = False


class _Meeting:
    """Where the fits in ``seats`` wait for each other."""

    def __init__(self, source: Any, seats: int) -> None:
        self.source = source
        self.reading = threading.RLock()
        self._seated = set(range(seats))
        self._asked: dict[int, _Asked] = {}
        self._change = threading.Condition()
        self._stopped = False

    def ask(self, seat: int, work: Work, request: Any) -> Any:
        with self._change:
            if self._stopped:
                raise _Stopped
            asked = self._asked[seat] = _Asked(work, request)
            self._answer()
            self._change.wait_for(lambda: asked.answered or self._stopped)
        if asked.error is not None:
            raise asked.error
        if not asked.answered:
            raise _Stopped
        return asked.answer

    def leave(self, seat: int) -> None:
        with self._change:
            self._seated.discard(seat)
            self._answer()

    def stop(self) -> None:
        with self._change:
            self._stopped = True
            self._change.notify_all()

    def _answer(self) -> None:
        """Runs what was asked for, if every fit has asked."""
        if not self._asked or len(self._asked) < len(self._seated):
            return
        waiting = [self._asked[seat] for seat in sorted(self._asked)]
        self._asked = {}
        for work in dict.fromkeys(asked.work for asked in waiting):
            of_work = [asked for asked in waiting if asked.work is work]
            started = time.perf_counter()
            self._run(work, of_work)
            timing("together", time.perf_counter() - started, work=work.__name__.strip("_"), fits=len(of_work), of=len(self._seated))
        for asked in waiting:
            asked.answered = True
        self._change.notify_all()

    def _run(self, work: Work, asked: list[_Asked]) -> None:
        """Work that fails is done again in halves: a fit without an answer costs no other its own, and what is too large for the memory
        is done in parts that fit."""
        try:
            for own, answer in zip(asked, work(self.source, [own.request for own in asked]), strict=True):
                own.answer = answer
            return
        except Exception as error:
            if len(asked) == 1:
                asked[0].error = error
                return
        # Here the failed work's arrays are free: its error, which held them, is gone.
        half = len(asked) // 2
        self._run(work, asked[:half])
        self._run(work, asked[half:])


class _Seat(DualTileSource):
    """The source as one fit of a meeting sees it. Reads that nobody shares take turns."""

    def __init__(self, meeting: _Meeting, seat: int) -> None:
        source = meeting.source
        self._meeting, self._seat = meeting, seat
        self.array_module, self.sample_count, self.variant_count, self.block_bounds = source.array_module, source.sample_count, source.variant_count, source.block_bounds

    def together(self, work: Work, request: Any) -> Any:
        return self._meeting.ask(self._seat, work, request)

    def holds_codes(self) -> bool:
        return self._meeting.source.holds_codes()

    def blocks(self) -> Iterator[tuple[int, int, Any]]:
        with self._meeting.reading:
            yield from self._meeting.source.blocks()

    def map_reduce(self, work: Callable[..., None], shared: dict, rows: dict, image_shape: tuple[int, ...]) -> Any:
        with self._meeting.reading:
            return self._meeting.source.map_reduce(work, shared, rows, image_shape)


def side_by_side(source: Any, jobs: Iterable[Any], seats: int, run: Callable[[Any, Any], None]) -> None:
    """``run(job, source)`` for every one of ``jobs``, ``seats`` of them at a time. What a job raises stops them all."""
    left = deque(jobs)
    seats = min(seats, len(left))
    if seats <= 1:
        for job in left:
            run(job, source)
        return
    meeting = _Meeting(source, seats)

    def next_job(_source: Any, requests: list[None]) -> list[Any]:
        return [left.popleft() if left else None for _request in requests]

    def sit(seat: int) -> None:
        place = _Seat(meeting, seat)
        try:
            with one_processor_free():
                while (job := place.together(next_job, None)) is not None:
                    run(job, place)
        finally:
            meeting.leave(seat)

    with ThreadPoolExecutor(seats, thread_name_prefix="fit") as pool:
        try:
            ended, _running = wait([begin(pool, contextvars.copy_context().run, sit, seat) for seat in range(seats)], return_when=FIRST_EXCEPTION)
            for fit in ended:
                fit.result()
        except BaseException:
            meeting.stop()
            raise
