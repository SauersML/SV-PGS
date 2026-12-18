"""Fits side by side on one genotype source, which reads the genotypes once for what all of them need next.

A fit asks its source for a product or a sweep with ``together(work, request)``. Alone, it has its answer at once. Beside others
it waits until every fit in step with it has asked for something; one read then answers them all, each kind of work once over all
its requests. An answer is the same to the bit whichever share the read, and so is a whole fit alone or beside others.

A fit is in step but where it works for long by itself, as on its records' table. Of those ``apart`` nobody knows when they ask again. So the others wait for
them no longer than a read takes: the machine is then theirs for up to half of the time, and one that never ends holds nobody up.

Some work takes hardly longer for many fits than for one, as sampling on a card does. Who asks for it as their ``last`` waits until all in step have come so far, and it is done for all.

How many sit side by side is decided before the first begins, and can be too many: not every array has a lease. A fit that finds no room beside the others
leaves its seat for good, and is taken up again when one of them has ended. Where the process has taken more than there is, the next read is refused to the one
that sits last, and the others wait until it has left: so they don't all leave at once. Before a seat takes its next fit it asks whether there still is ``room``.
"""
from __future__ import annotations

import contextlib
import contextvars
import gc
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from typing import Any

from sv_pgs.compiled import LAUNCH
from sv_pgs.dual_solve import BlockWork, DualTileSource, Work, one_read
from sv_pgs.host_kernels import one_processor_free
from sv_pgs.memory_broker import HOST, begin, current_broker
from sv_pgs.progress import log, timing
from sv_pgs.shared_codes import HeldRecords


class _Stopped(BaseException):
    """The caller of ``side_by_side`` is leaving: none of its jobs has an answer to wait for."""


class _Asked:
    """One fit's request and, once ``answered``, its answer or what it raised. One that is its fit's ``last`` lets all others go first."""

    def __init__(self, work: Work, request: Any, last: bool) -> None:
        self.work, self.request, self.last = work, request, last
        self.answer: Any = None
        self.error: BaseException | None = None
        self.answered = False


class _Meeting:
    """Where all who are seated wait for each other."""

    def __init__(self, source: Any, seats: int) -> None:
        self.source = source
        self._seated = set(range(seats))
        self._asked: dict[int, _Asked] = {}
        self._change = threading.Condition()
        self._apart: set[int] = set()
        self._ready: float | None = None
        """Since when nobody in step has yet to ask."""
        self._read_seconds = 0.0

    def ask(self, seat: int, work: Work, request: Any, last: bool) -> Any:
        with self._change:
            if seat not in self._seated:
                raise _Stopped
            asked = self._asked[seat] = _Asked(work, request, last)
            self._changed()
            while not asked.answered and seat in self._seated:
                left = self._patience()
                if left is not None and left <= 0.0:
                    self._answer()
                else:
                    self._change.wait(left)
        if asked.error is not None:
            raise asked.error
        if not asked.answered:
            raise _Stopped
        return asked.answer

    def part(self, seat: int, apart: bool) -> None:
        """``seat`` goes ``apart`` or comes back in step."""
        with self._change:
            if seat in self._seated:
                (self._apart.add if apart else self._apart.discard)(seat)
                self._changed()

    def _changed(self) -> None:
        """Who asked, left or parted may have been the last that the others waited for."""
        # The numbers first: they say no at once nearly every time, and with many seats the sets would take long.
        if not self._asked or len(self._asked) < len(self._seated) - len(self._apart) or self._seated - self._apart - self._asked.keys():
            self._ready = None
            return
        if self._ready is None or self._all_asked():
            self._ready = self._ready or time.monotonic()
            self._change.notify_all()

    def _all_asked(self) -> bool:
        return len(self._asked) == len(self._seated)

    def _patience(self) -> float | None:
        """The seconds until those who asked are answered; None while somebody in step has yet to ask."""
        if self._ready is None:
            return None
        return 0.0 if self._all_asked() else self._ready + self._read_seconds - time.monotonic()

    def beside(self) -> int:
        """How many are seated."""
        with self._change:
            return len(self._seated)

    def leave(self, seat: int) -> None:
        with self._change:
            if seat in self._seated:
                self._seated.remove(seat)
                self._apart.discard(seat)
                self._changed()

    def stop(self) -> None:
        """Nobody is seated any more, and nobody has an answer to wait for."""
        with self._change:
            self._seated, self._apart, self._asked = set(), set(), {}
            self._change.notify_all()

    def _answer(self) -> None:
        """Runs what was asked for, or refuses it to one where the process has taken too much."""
        if (broker := current_broker()) is not None:
            try:
                broker.make_room(HOST, 0, "the next read of the genotypes")
            except MemoryError as error:
                last = self._asked.pop(max(self._asked))
                last.error, last.answered, self._ready = error, True, None
                self._change.notify_all()
                return
        last = all(asked.last for asked in self._asked.values())
        seats = [seat for seat in sorted(self._asked) if self._asked[seat].last == last]
        waiting, self._ready = [self._asked.pop(seat) for seat in seats], None
        with LAUNCH:
            started = time.monotonic()
            self._read([[asked for asked in waiting if asked.work is work] for work in dict.fromkeys(asked.work for asked in waiting)])
            if not last:
                self._read_seconds = time.monotonic() - started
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

    def __init__(self, meeting: _Meeting, seat: int) -> None:
        source = meeting.source
        self.meeting, self.seat = meeting, seat
        self.array_module, self.sample_count, self.variant_count, self.block_bounds = source.array_module, source.sample_count, source.variant_count, source.block_bounds

    def kept(self) -> dict[Any, Any]:
        return self.meeting.source.kept()

    def held_records(self) -> HeldRecords:
        return self.meeting.source.held_records()

    def together(self, work: Work, request: Any, last: bool = False) -> Any:
        return self.meeting.ask(self.seat, work, request, last)

    @contextlib.contextmanager
    def apart(self) -> Iterator[None]:
        self.meeting.part(self.seat, True)
        try:
            yield
        finally:
            self.meeting.part(self.seat, False)


@contextlib.contextmanager
def _what_is_there_stays() -> Iterator[None]:
    """Within it the searches for cycles pass over all that was there before, the libraries' own objects above all: a fit makes one at every fixed point, and no
    other thread runs meanwhile."""
    gc.collect()
    gc.freeze()
    try:
        yield
    finally:
        gc.unfreeze()


def _had_room(run: Callable[[Any, Any], None], job: Any, seat: _Seat) -> bool:
    """Runs ``job``; False where it ended because there was no memory for it beside others. What it held goes with its frames."""
    try:
        run(job, seat)
    except MemoryError as error:
        if seat.alone:
            raise
        log(f"side by side: no room for one more beside the others, so it waits until one of them has ended: {error}")
        return False
    return True


def side_by_side(source: Any, jobs: Iterable[Any], seats: int, run: Callable[[Any, Any], None], room: Callable[[int], bool] | None = None) -> None:
    """``run(job, source)`` for every one of ``jobs``, at most ``seats`` of them at a time. What a job raises stops them all, but for a MemoryError beside others: they go on,
    one fewer at a time, and it is run again later. ``room`` says whether so many have room now."""
    left = deque(jobs)
    seats = min(seats, len(left))
    if seats <= 1:
        with _what_is_there_stays():
            for job in left:
                run(job, source)
        return
    meeting = _Meeting(source, seats)

    def next_job(_source: Any, requests: list[None]) -> BlockWork:
        return BlockWork(answers=lambda: [left.popleft() if left else None for _request in requests])

    def next_for(own: _Seat) -> Any:
        """The next job, or None where there is none, or no room for one."""
        try:
            return own.together(next_job, None)
        except MemoryError:
            return None

    leaving = threading.Lock()

    def goes_on(seat: int) -> bool:
        """Whether who sits there and has ended a job may take another: where not all have room any more, it leaves. The last one stays."""
        with leaving:
            beside = meeting.beside()
            if beside == 1 or not left or room is None or room(beside):
                return True
            log(f"side by side: {beside - 1} at a time from here on: there is no room for {beside}")
            meeting.leave(seat)
            return False

    def sit(seat: int) -> None:
        own = _Seat(meeting, seat)
        try:
            with one_processor_free():
                while (job := next_for(own)) is not None:
                    own.alone = meeting.beside() == 1
                    if not _had_room(run, job, own):
                        gc.collect()  # what it held can be in cycles
                        left.appendleft(job)
                        return
                    if not goes_on(seat):
                        return
        finally:
            meeting.leave(seat)

    with _what_is_there_stays(), ThreadPoolExecutor(seats, thread_name_prefix="fit") as pool:
        try:
            ended, _running = wait([begin(pool, contextvars.copy_context().run, sit, seat) for seat in range(seats)], return_when=FIRST_EXCEPTION)
            for fit in ended:
                fit.result()
        except BaseException:
            meeting.stop()
            raise
    # Those that nobody was left to take up: the last ones may all have found no room.
    side_by_side(source, left, seats - 1, run, room)
