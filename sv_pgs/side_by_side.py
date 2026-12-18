"""One read of the genotypes for everybody who asks at the same time, and fits side by side that ask together.

A source (``DualTileSource``) has the genotypes in blocks. Whoever needs a product or a sweep says what to do with each block (``BlockWork``), and ``one_read`` does it for all
of them while each block goes by once.

A fit asks its source for a product or a sweep with ``together(work, request)``. Alone, it has its answer at once. Beside others
it waits until every fit in step with it has asked for something; one read then answers them all, each kind of work once over all
its requests. An answer is the same to the bit whichever share the read, and so is a whole fit alone or beside others.

A fit is in step but where it works for long by itself, as on its prior. Of those ``apart`` nobody knows when they ask again. So the others wait for
them no longer than a read takes: the machine is then theirs for up to half of the time, and one that never ends holds nobody up.

Some work takes hardly longer for many fits than for one, as sampling on a card does. Who asks for it as their ``last`` waits until all in step have come so far, and it is done for all.

A fit may have jobs of its own (the orders of its mode search): they take its place among the others until the last is done. What takes much
memory a fit does in its ``turn``: the others go on, and who needs one too waits until there is room for it. Nobody waits for who waits for a turn.

How many sit side by side is decided before the first begins, and can be too many: not every array has a lease. A fit that finds no room beside the others
leaves its seat for good, and is taken up again when one of them has ended. Where the process has taken more than there is, the next read is refused to the one
that sits last, and the others wait until it has left: so they don't all leave at once. Before a seat takes its next fit it asks whether there still is ``room``.

On the processors its search for a prior runs ``elsewhere``, in a process that its seat keeps for it (``own_process``): threads would take turns there.
"""
from __future__ import annotations

import contextlib
import contextvars
import gc
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, Protocol

import numba
import numpy as np

from sv_pgs.compiled import LAUNCH
from sv_pgs.fit_journal import carried
from sv_pgs.host_kernels import one_processor_free
from sv_pgs.memory_broker import HOST, begin, current_broker
from sv_pgs.own_process import OwnProcess
from sv_pgs.progress import log, timing
from sv_pgs.shared_codes import HeldRecords


class DualTile(Protocol):
    """One LD block's standardized genotype columns X_b (n x p_b): code_products.CodeBlockTile's interface.

    `sample_operand(left, relative_error)` prepares a read's sample-side operand once for every
    block (relative_error > 0); `rmatmat` takes that operand or a plain array (exact);
    `accumulate_matmat(right, image, relative_error)` adds X_b R~ into the read's image; `matmat` is
    exact. The error budget is normwise per column: ||L~_k - L_k||_2 <= relative_error ||L_k||_2.
    """

    @property
    def means(self) -> Any:
        """The mean of each record's codes, below 0 where the allele it counts is the rarer one: (p_b,)."""
        ...

    def sample_operand(self, left: Any, relative_error: float) -> Any:
        ...

    def rmatmat(self, left: Any) -> Any:
        """X_b' left for left (n, K) or its prepared operand: (p_b, K)."""
        ...

    def matmat(self, right: Any) -> Any:
        """X_b right for right (p_b, K): (n, K), exact."""
        ...

    def accumulate_matmat(self, right: Any, image: Any, relative_error: float) -> None:
        """image += X_b R~ with ||R~_k - right_k||_2 <= relative_error ||right_k||_2."""
        ...

    def weighted_column_squares(self, weights: Any) -> Any:
        """(X_b * X_b)' weights for weights (n, M): (p_b, M)."""
        ...

    def weighted_row_squares(self, weights: Any) -> Any:
        """(X_b * X_b) weights for weights (p_b,): (n,)."""
        ...

    def columns(self, local: Any) -> Any:
        """X_b[:, local] as dense float64: (n, len(local))."""
        ...

    def part(self, start: int, stop: int) -> DualTile:
        """The tile of its columns ``start`` to ``stop``."""
        ...


@dataclass(frozen=True)
class BlockWork:
    """What one kind of work does in a read of the genotypes, for the requests of one fit or of several.

    ``block(start, stop, tile, shared, rows, *images)`` runs for every block: ``shared`` are the arrays that every block uses, in which it
    may keep what it prepares once, ``rows`` the block's rows of variant-side arrays, and ``images`` arrays of n rows and these numbers of
    columns, zero at first, into which it adds. A source over several devices runs its blocks on all of them at once, each with
    its own copies and images, and sums the images in a fixed order; what is no such sum a block writes into arrays on the host. Work
    ``in_order`` has no images, and there each block, on its own device, waits for the one before.

    ``answers(*images)`` are the requests' answers, in their order, once every block has run. Work without a ``block`` needs none read for it.

    ``looks_at(number)`` says which of that block's columns it looks at, None for all: the others needn't come from the disk before they are asked for."""

    answers: Callable[..., Sequence[Any]]
    block: Callable[..., None] | None = None
    shared: Mapping[str, Any] = field(default_factory=dict)
    rows: Mapping[Any, Any] = field(default_factory=dict)
    images: tuple[int, ...] = ()
    in_order: bool = False
    looks_at: Callable[[int], np.ndarray | None] = lambda _number: None


def looking(readers: Sequence[Callable[[int], np.ndarray | None]]) -> Callable[[int], np.ndarray | None]:
    """What ``readers``, each a ``BlockWork.looks_at``, look at in a block together."""

    def looks_at(number: int) -> np.ndarray | None:
        found = [reader(number) for reader in readers]
        return None if not found or any(columns is None for columns in found) else np.concatenate(found)

    return looks_at


Work = Callable[[Any, list[Any]], BlockWork]
"""work(source, requests): what answers each of ``requests`` as it is answered alone, to the bit on the host and elsewhere but for rounding."""


class DualTileSource(Protocol):
    """The genotypes in blocks. An implementation derives from this class for ``read`` and ``together``."""

    array_module: Any
    sample_count: int
    variant_count: int
    block_bounds: list[tuple[int, int]]
    alone: bool = True
    """Whether no other fit was beside this one when it began (``side_by_side``): then what it finds no room for has none here."""

    def kept(self) -> dict[Any, Any]:
        """What its readers keep for as long as it lives, whichever fit they read for."""
        return vars(self).setdefault("_kept", {})

    def held_records(self) -> HeldRecords:
        """The genotypes behind the blocks, for work that has a place of its own for them on the cards."""
        ...

    def apart(self) -> contextlib.AbstractContextManager[None]:
        """Within it a fit may work for long between two reads, and fits beside it don't wait for it (``side_by_side``). Here nobody waits."""
        return contextlib.nullcontext()

    def in_step(self) -> contextlib.AbstractContextManager[None]:
        """The opposite within ``apart``: it reads again and again, with little between, so the others do wait for it."""
        return contextlib.nullcontext()

    def elsewhere(self, function: Callable[..., Any], *arguments: Any) -> Any:
        """``function(*arguments)``, a fit's long work by itself, which uses this source only through what the ``arguments`` do when it calls
        them. Beside others it has a process of its own (``side_by_side``). Here it runs as any call does."""
        return function(*arguments)

    def turn(self, nbytes: int = 0, on_card: bool = False) -> contextlib.AbstractContextManager[Any]:
        """Within it a fit does, ``apart``, what takes more memory than several can have at once: of fits side by side one at a time or, where
        it says how many ``nbytes`` of the host's that are, as many as have room there. ``on_card`` there are as many turns as ``side_by_side`` was told,
        also within one on the host. Here it is alone, and MemoryError says that it has none."""
        broker = current_broker()
        return contextlib.nullcontext() if broker is None or not nbytes else broker.reserve(HOST, nbytes, "what a fit holds in its turn")

    def blocks(self) -> Iterator[tuple[int, int, DualTile]]:
        """(start, stop, tile) for every block, in variant order, covering 0..p-1."""
        ...

    def read(self, works: Sequence[BlockWork]) -> list[Any]:
        """All of ``works`` in one read, each block's one after the other: each one's images, or the exception that ended it alone."""
        return run_blocks(self.array_module, self.sample_count, works, self.blocks(), self.array_module.asarray)

    def together(self, work: Work, request: Any, last: bool = False) -> Any:
        """``work``'s answer to ``request``, which other fits' requests may share (``side_by_side``): here none does. ``last``: it gains so much from being shared that it waits until no fit
        beside asks for anything else. MemoryError where the process has taken more than the ledger has: not every array has a lease, and a fit is to end here and not in the kernel's hands."""
        if (broker := current_broker()) is not None:
            broker.make_room(HOST, 0, "the next read of the genotypes")
        outcome, = one_read(self, [(work, [request])])
        if isinstance(outcome, Exception):
            raise outcome
        return outcome[0]


def _tried(function: Callable[..., Any], *arguments: Any) -> Any:
    """``function(*arguments)``, or the exception it raised, which no longer holds the arrays it was raised over."""
    try:
        return function(*arguments)
    except Exception as error:
        traceback.clear_frames(error.__traceback__)
        return error.with_traceback(error.__traceback__.tb_next)


def run_blocks(
    array_module: Any, sample_count: int, works: Sequence[BlockWork], blocks: Iterator[tuple[int, int, Any]], placed: Callable[[Any], Any],
) -> list[Any]:
    """``DualTileSource.read`` of these ``blocks`` on one device, on which ``placed`` puts an array."""

    def begun(work: BlockWork) -> tuple[dict, list[Any]]:
        return {name: placed(values) for name, values in work.shared.items()}, [array_module.zeros((sample_count, columns)) for columns in work.images]

    def step(work: BlockWork, start: int, stop: int, tile: Any, shared: dict, images: list[Any]) -> None:
        work.block(start, stop, tile, shared, {name: placed(values[start:stop]) for name, values in work.rows.items()}, *images)

    states = [_tried(begun, work) for work in works]
    with contextlib.closing(blocks):
        for start, stop, tile in blocks:
            for number, work in enumerate(works):
                if not isinstance(states[number], Exception):
                    states[number] = _tried(step, work, start, stop, tile, *states[number]) or states[number]
            if all(isinstance(state, Exception) for state in states):
                break
    return [state if isinstance(state, Exception) else state[1] for state in states]


def one_read(source: DualTileSource, asked: Sequence[tuple[Work, list[Any]]]) -> list[Any]:
    """Every (work, requests) of ``asked`` in one read of the genotypes: its answers, or the exception that ended it alone."""
    works = [_tried(work, source, requests) for work, requests in asked]
    reading = [work for work in works if isinstance(work, BlockWork) and work.block is not None]
    images = iter(source.read(reading) if reading else ())

    def answers(work: Any) -> Any:
        own = work if isinstance(work, Exception) else next(images) if work.block is not None else ()
        return own if isinstance(own, Exception) else _tried(work.answers, *own)

    return [answers(work) for work in works]


def joined(array_module: Any, columns: Sequence[Any], axis: int = 1) -> Any:
    """What several fits ask for side by side as one array; one fit's own as it is."""
    return columns[0] if len(columns) == 1 else array_module.concatenate(columns, axis=axis)


def shares(columns: Any, wanted: Sequence[Any]) -> list[Any]:
    """Each of ``wanted``'s own of the ``columns`` made for them side by side."""
    ends = np.cumsum([values.shape[1] for values in wanted]).tolist()
    return [columns[:, end - values.shape[1] : end] for values, end in zip(wanted, ends, strict=True)]


def _checked_bounds(block_bounds: list[tuple[int, int]], variant_count: int) -> list[tuple[int, int]]:
    bounds = [(int(start), int(stop)) for start, stop in block_bounds]
    if not bounds or bounds[0][0] != 0 or bounds[-1][1] != variant_count or any(
        previous[1] != following[0] or following[1] <= following[0] for previous, following in zip(bounds, bounds[1:])
    ):
        raise ValueError("blocks must cover every variant once, in order.")
    return bounds


class StreamedDualSource(DualTileSource):
    """A streamed block source (store_block_source.StoreGenotypeBlockSource) as a DualTileSource.

    Its tiles are code_products.CodeBlockTile, which already has the DualTile interface; the blocks
    must be contiguous runs of the model's variant axis, in order.
    """

    def __init__(self, source: Any) -> None:
        self.source = source
        self.array_module = source.array_module
        self.sample_count = int(source.sample_count)
        indices = [np.asarray(block, dtype=np.int64) for block in source.block_variant_indices]
        if any(not np.array_equal(block, np.arange(block[0], block[-1] + 1)) for block in indices):
            raise ValueError("every block must be a contiguous run of variants.")
        self.variant_count = int(indices[-1][-1] + 1)
        self.block_bounds = _checked_bounds([(int(block[0]), int(block[-1]) + 1) for block in indices], self.variant_count)

    def blocks(self, works: Sequence[BlockWork] = ()) -> Iterator[tuple[int, int, DualTile]]:
        for block_index, tile in self.source.iter_tiles(looking([work.looks_at for work in works])):
            start, stop = self.block_bounds[block_index]
            yield start, stop, tile

    def read(self, works: Sequence[BlockWork]) -> list[Any]:
        return run_blocks(self.array_module, self.sample_count, works, self.blocks(works), self.array_module.asarray)

    def held_records(self) -> HeldRecords:
        return self.source.held_records()


@dataclass
class PassCount:
    """Reads of the store, and the columns each carried. Several threads may note theirs."""

    records: list = field(default_factory=list)

    @property
    def passes(self) -> int:
        return len(self.records)

    def note(self, columns: int, label: str) -> None:
        self.records.append((label, columns))


class _Stopped(BaseException):
    """The caller of ``side_by_side`` is leaving: none of its jobs has an answer to wait for."""


class _Asked:
    """One fit's request and, once ``answered``, its answer or what it raised. One that is its fit's ``last`` lets all others go first."""

    def __init__(self, work: Work, request: Any, last: bool) -> None:
        self.work, self.request, self.last = work, request, last
        self.answer: Any = None
        self.error: BaseException | None = None
        self.answered = False


_Place = tuple[int, ...]
"""A seat: those of ``place``'s own jobs are (*place, 0), (*place, 1), ... The first caller's is ()."""


class _Meeting:
    """Where all who are seated wait for each other."""

    def __init__(self, source: Any, card_turns: int, process_bytes: int) -> None:
        self.source, self._card_turns, self._process_bytes = source, card_turns, process_bytes
        self._seated: set[_Place] = {()}
        self._asked: dict[_Place, _Asked] = {}
        self._change = threading.Condition()
        self._apart: set[_Place] = set()
        self._in_line: set[_Place] = set()
        """Those apart that ask for nothing before they have their turn."""
        self._ready: float | None = None
        """Since when nobody in step has yet to ask."""
        self._read_seconds = 0.0
        self._turns = threading.Condition()
        self._inside = {False: 0, True: 0}
        """Those in a turn on the host, and on the card."""
        self._processes: dict[_Place, tuple[OwnProcess, contextlib.ExitStack]] = {}
        """Each seat's, with what ends it and gives its lease back."""
        self._searching: set[_Place] = set()

    def elsewhere(self, seat: _Place, function: Callable[..., Any], arguments: tuple[Any, ...]) -> Any:
        """``function(*arguments)`` in the process of ``seat``, on its equal part of the processors among those who are there."""
        with self._change:
            if seat not in self._seated:
                raise _Stopped
            if seat not in self._processes or self._processes[seat][0].ended:
                self._end_process(seat)
                self._start_process(seat)
            process, _end = self._processes[seat]
            self._searching.add(seat)
        try:
            return process.call(function, *arguments)
        finally:
            with self._change:
                self._searching.discard(seat)

    def _start_process(self, seat: _Place) -> None:
        with contextlib.ExitStack() as held:
            if (broker := current_broker()) is not None:
                held.enter_context(broker.reserve(HOST, self._process_bytes, "the process of a search for a prior"))
            process = OwnProcess(lambda: max(1, numba.get_num_threads() // max(1, len(self._searching))))
            held.callback(process.close)
            self._processes[seat] = process, held.pop_all()

    def _end_process(self, seat: _Place) -> None:
        _process, held = self._processes.pop(seat, (None, None))
        if held is not None:
            held.close()

    @contextlib.contextmanager
    def turn(self, seat: _Place, nbytes: int, on_card: bool) -> Iterator[None]:
        """``DualTileSource.turn`` among all who are seated."""
        room = self._begun(nbytes, on_card, waits=False)
        if room is None:
            self._stands(seat, True)
            try:
                room = self._begun(nbytes, on_card, waits=True)
            finally:
                self._stands(seat, False)
        try:
            with room:
                yield
        finally:
            with self._turns:
                self._inside[on_card] -= 1
                self._turns.notify_all()

    def _begun(self, nbytes: int, on_card: bool, waits: bool) -> contextlib.AbstractContextManager[Any] | None:
        """What the turn holds that begins with this, None where it would have to wait and ``waits`` is not."""
        with self._turns:
            while (room := self._room(nbytes, on_card)) is None and waits:
                self._turns.wait()
            self._inside[on_card] += room is not None
            return room

    def _stands(self, seat: _Place, in_line: bool) -> None:
        with self._change:
            if seat in self._seated:
                (self._in_line.add if in_line else self._in_line.discard)(seat)
                self._changed()

    def _room(self, nbytes: int, on_card: bool) -> contextlib.AbstractContextManager[Any] | None:
        """What a turn with ``nbytes`` holds, or None as long as it has to wait for one that others have. Only who would be alone has caches dropped
        for it, and is refused where that is not enough. The card's turns are counted before the fits start."""
        if on_card:
            return contextlib.nullcontext() if self._inside[on_card] < self._card_turns else None
        if not self._inside[on_card]:
            return DualTileSource.turn(self.source, nbytes)
        broker = current_broker()
        if broker is None or not nbytes or broker.remaining(HOST) < nbytes:
            return None
        try:
            return DualTileSource.turn(self.source, nbytes)
        except MemoryError:  # somebody was faster
            return None

    def ask(self, seat: _Place, work: Work, request: Any, last: bool) -> Any:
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

    def part(self, seat: _Place, apart: bool) -> bool:
        """``seat`` goes ``apart`` or comes back in step: how it was before."""
        with self._change:
            before = seat in self._apart
            if seat in self._seated:
                (self._apart.add if apart else self._apart.discard)(seat)
                self._changed()
        return before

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
        return len(self._asked) == len(self._seated) - len(self._in_line)

    def _patience(self) -> float | None:
        """The seconds until those who asked are answered; None while somebody in step has yet to ask."""
        if self._ready is None:
            return None
        return 0.0 if self._all_asked() else self._ready + self._read_seconds - time.monotonic()

    def _within(self, place: _Place) -> set[_Place]:
        return {seat for seat in self._seated if seat[: len(place)] == place}

    def beside(self, place: _Place) -> int:
        """How many of ``place``'s own jobs are seated."""
        with self._change:
            return len({seat[: len(place) + 1] for seat in self._within(place)})

    def divide(self, place: _Place, seats: int) -> list[_Place]:
        """The ``seats`` that ``place`` is given up for."""
        own = [(*place, seat) for seat in range(seats)]
        with self._change:
            self._seated.remove(place)
            self._seated.update(own)
        return own

    def leave(self, seat: _Place) -> None:
        """``seat`` is free; the last to leave gives the place back in the same moment, so that nobody reads without who sat there."""
        self._end_process(seat)
        with self._change:
            if seat not in self._seated:
                return
            self._seated.remove(seat)
            self._apart.discard(seat)
            self._in_line.discard(seat)
            if not self._within(seat[:-1]):
                self._seated.add(seat[:-1])
            self._changed()

    def stop(self, place: _Place) -> None:
        """``place`` taken back from all who sit in its stead."""
        with self._change:
            if within := self._within(place):
                self._seated = self._seated - within | {place}
                self._apart -= within
                self._in_line -= within
                self._asked = {seat: asked for seat, asked in self._asked.items() if seat not in within}
                self._changed()
                self._change.notify_all()
        for seat in within:
            self._end_process(seat)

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
        if again:
            broken = next(outcome for outcome in outcomes if isinstance(outcome, Exception))
            log(f"side by side: a read for {sum(map(len, kinds))} fits broke off and is done again in {len(again)} parts: {type(broken).__name__}: {broken}")
        del outcomes
        for part in again:
            self._read([part])


class _Seat(DualTileSource):
    """The source as one job of a meeting sees it."""

    def __init__(self, meeting: _Meeting, seat: _Place) -> None:
        source = meeting.source
        self.meeting, self.seat = meeting, seat
        self.array_module, self.sample_count, self.variant_count, self.block_bounds = source.array_module, source.sample_count, source.variant_count, source.block_bounds

    def kept(self) -> dict[Any, Any]:
        return self.meeting.source.kept()

    def held_records(self) -> HeldRecords:
        return self.meeting.source.held_records()

    def together(self, work: Work, request: Any, last: bool = False) -> Any:
        return self.meeting.ask(self.seat, work, request, last)

    def elsewhere(self, function: Callable[..., Any], *arguments: Any) -> Any:
        # A card runs one kernel at a time, whoever sent it, and has no room for the library's own share of every process.
        if self.array_module is not np:
            return function(*arguments)
        return self.meeting.elsewhere(self.seat, *carried(function, arguments))

    @contextlib.contextmanager
    def apart(self, apart: bool = True) -> Iterator[None]:
        before = self.meeting.part(self.seat, apart)
        try:
            yield
        finally:
            self.meeting.part(self.seat, before)

    def in_step(self) -> contextlib.AbstractContextManager[None]:
        return self.apart(False)

    @contextlib.contextmanager
    def turn(self, nbytes: int = 0, on_card: bool = False) -> Iterator[None]:
        with self.apart(), self.meeting.turn(self.seat, nbytes, on_card):
            yield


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


def side_by_side(
    source: Any, jobs: Iterable[Any], seats: int, run: Callable[[Any, Any], None], card_turns: int = 1, room: Callable[[int], bool] | None = None,
    process_bytes: int = 0,
) -> None:
    """``run(job, source)`` for every one of ``jobs``, at most ``seats`` of them at a time, ``card_turns`` of which can have their turn on the card at once. What a
    job raises stops them all, but for a MemoryError beside others: they go on, one fewer at a time, and it is run again later. ``room`` says whether so
    many have room now, and ``process_bytes`` what the process of a seat takes by itself. Where ``source`` is a seat among other fits, the jobs sit there in its stead."""
    left = deque(jobs)
    seats = min(seats, len(left))
    if seats <= 1:
        with contextlib.nullcontext() if isinstance(source, _Seat) else _what_is_there_stays():
            for job in left:
                run(job, source)
        return
    meeting, place = (source.meeting, source.seat) if isinstance(source, _Seat) else (_Meeting(source, card_turns, process_bytes), ())

    def next_job(_source: Any, requests: list[None]) -> BlockWork:
        return BlockWork(answers=lambda: [left.popleft() if left else None for _request in requests])

    def next_for(own: _Seat) -> Any:
        """The next job, or None where there is none, or no room for one."""
        try:
            return own.together(next_job, None)
        except MemoryError:
            return None

    leaving = threading.Lock()

    def goes_on(seat: _Place) -> bool:
        """Whether who sits there and has ended a job may take another: where not all have room any more, it leaves. The last one stays."""
        with leaving:
            beside = meeting.beside(place)
            if beside == 1 or not left or room is None or room(beside):
                return True
            log(f"side by side: {beside - 1} at a time from here on: there is no room for {beside}")
            meeting.leave(seat)
            return False

    def sit(seat: _Place) -> None:
        own = _Seat(meeting, seat)
        try:
            with one_processor_free():
                while (job := next_for(own)) is not None:
                    own.alone = meeting.beside(place) == 1
                    if not _had_room(run, job, own):
                        gc.collect()  # what it held can be in cycles
                        left.appendleft(job)
                        return
                    if not goes_on(seat):
                        return
        finally:
            meeting.leave(seat)

    outermost = contextlib.nullcontext() if isinstance(source, _Seat) else _what_is_there_stays()
    with outermost, ThreadPoolExecutor(seats, thread_name_prefix="fit") as pool:
        try:
            ended, _running = wait([begin(pool, contextvars.copy_context().run, sit, seat) for seat in meeting.divide(place, seats)], return_when=FIRST_EXCEPTION)
            for fit in ended:
                fit.result()
        except BaseException:
            meeting.stop(place)
            raise
    # Those that nobody was left to take up: the last ones may all have found no room.
    side_by_side(source, left, seats - 1, run, card_turns, room, process_bytes)
