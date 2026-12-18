"""A problem's people shared among several cards. Each card holds all records for its own people and runs the same program as the others, on a thread of its own.

A product x'r is a sum over the people: every card adds up its own, and the others' parts are added before anybody goes by it. So no card works from residuals that
another one has moved since. What crosses between cards is as long as the records or the covariates, never as the people.

How the people are shared doesn't show in what is found. The sums of whole genotypes with residuals are whole numbers, which single precision adds exactly. The other sums are
made for each ``CHUNK`` of people, which no two cards ever divide, and these are added in double precision, exactly or in one order. Within a chunk cards of one kind add alike."""
from __future__ import annotations

import contextvars
import functools
import operator
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

import numpy as np

from sv_pgs.compute_budget import _cupy_device_context
from sv_pgs.cuda import kernel
from sv_pgs.packed_genotypes import GROUP

# The people of one block of threads in a move, CHUNK in cuda/genotypes.cu: 32 for each of 256 threads; it orders the terms of a sum.
CHUNK = 8_192
"""The people whose terms a sum over people takes together, as in ``cuda/genotypes.cu``."""
# A launch's threads: eight warps of 32, as everywhere; no result depends on it.
_THREADS = 256

T = TypeVar("T")


class Share:
    """Card ``number`` of ``count``, which has the ``people`` among ``everybody`` between two of the ``borders``. What it calls here, every other card calls too, in the same order.
    ``chunks`` [card] are each card's runs of ``CHUNK`` people among all.

    ``swap`` takes what this card gives each card (None: nothing) and returns what each gives it, in the cards' order. Its own stays as it is."""

    def __init__(self, number: int, borders: Sequence[int], swap: Callable[[Sequence[Any]], list[Any]] = list) -> None:
        self.number, self.count, self.swap = number, len(borders) - 1, swap
        self.people, self.everybody = range(*borders[number : number + 2]), borders[-1]
        self.chunks = [slice(start // CHUNK, -(-stop // CHUNK)) for start, stop in zip(borders[:-1], borders[1:])]

    def placed(self, cupy: Any, values: Any) -> Any:
        """This card's people of ``values`` [.][person] there in float32, in whole groups of ``GROUP`` people, 0 past the last."""
        here = values[:, self.people.start : self.people.stop]
        placed = cupy.zeros((len(here), -(-len(self.people) // GROUP) * GROUP), dtype=cupy.float32)
        placed[:, : here.shape[1]] = cupy.asarray(here)
        return placed

    def total(self, values: Any, adding: Callable[[Any, Any], Any] = operator.add) -> Any:
        """The sum of all cards' ``values``, or what else ``adding`` makes of two, the same bits on each."""
        return functools.reduce(adding, self.swap([values] * self.count))

    def total_on(self, home: int, values: Any) -> Any:
        """The sum of all cards' ``values`` on card ``home``, None on the others."""
        came = self.swap([values if number == home else None for number in range(self.count)])
        return functools.reduce(operator.add, came) if self.number == home else None

    def add_up(self, values: Any, spans: Sequence[slice]) -> None:
        """``values`` [row][place] become the sums over all cards at the places of this card's own one of the ``spans``."""
        own = values[:, spans[self.number]]
        for number, came in enumerate(self.swap([values[:, span] for span in spans])):
            if number != self.number:
                own += came

    def sum_of_chunks(self, cupy: Any, values: Any) -> Any:
        """The sum over all people of what the cards' ``values`` [chunk][...] have by their own ``chunks``."""
        return cupy.concatenate(self.swap([values] * self.count)).sum(axis=0)

    def hand_round(self, values: Any, spans: Sequence[slice]) -> None:
        """``values`` [row][place] become in each of the ``spans`` what the card has there whose own it is."""
        for number, came in enumerate(self.swap([values[:, spans[self.number]]] * self.count)):
            if number != self.number:
                values[:, spans[number]] = came


def alone(people: int) -> Share:
    """One card with all people."""
    return Share(0, [0, people])


def by_chunk(cupy: Any, one: Any, other: Any) -> Any:
    """The products [chunk][row of one][row of other] of the rows of two arrays [row][person] in float64, summed over each ``CHUNK`` of people.
    A pair's sum has the same bits whatever other rows there are."""
    people, ones, others = one.shape[1], len(one), len(other)
    out = cupy.empty((-(-people // CHUNK), ones, others))
    for chunk, start in enumerate(range(0, people, CHUNK)):
        first, second = (cupy.ascontiguousarray(rows[:, start : start + CHUNK], dtype=cupy.float64) for rows in (one, other))
        kernel("shares", "products")((-(-ones * others // _THREADS),), (_THREADS,), (first, second, np.int32(first.shape[1]), np.int32(ones), np.int32(others), out[chunk]))
    return out


class Shares:
    """``people`` on ``devices``, one of which can stand there twice, in whole chunks: on fewer where there are fewer chunks."""

    def __init__(self, cupy: Any, devices: Sequence[int], people: int) -> None:
        chunks = -(-people // CHUNK)
        self._cupy, self._devices = cupy, list(devices)[:chunks]
        count = len(self._devices)
        borders = [min(people, CHUNK * (number * chunks // count)) for number in range(count + 1)]
        self._barrier, self._given = threading.Barrier(count), [None] * count
        self.cards = [Share(number, borders, *([functools.partial(self._swap, number)] if count > 1 else [])) for number in range(count)]

    def run(self, work: Callable[[Share], T]) -> list[T]:
        """``work`` (share) on every card at once, and what each returns. Where one fails the others stop at their next exchange, and its error is raised."""

        def on_card(share: Share) -> T:
            with _cupy_device_context(self._cupy, self._devices[share.number]):
                try:
                    done = work(share)
                    self._cupy.cuda.get_current_stream().synchronize()
                    return done
                except BaseException:
                    self._barrier.abort()
                    raise

        self._barrier.reset()
        # A thread runs in a copy of this one's context, or it would have no ledger (``memory_broker``).
        with ThreadPoolExecutor(len(self.cards), thread_name_prefix="card") as threads:
            running = [threads.submit(contextvars.copy_context().run, on_card, share) for share in self.cards]
        failed = [error for one in running if (error := one.exception()) is not None]
        if failed:
            raise next((error for error in failed if not isinstance(error, threading.BrokenBarrierError)), failed[0])
        return [one.result() for one in running]

    def _swap(self, own: int, given: Sequence[Any]) -> list[Any]:
        """``Share.swap`` of card ``own``. Every copy is waited for: with one left on its way, programs on two cards fail now and then (``device_plan.moved``)."""
        cupy, stream, came = self._cupy, self._cupy.cuda.get_current_stream(), list(given)
        leaving = {number: values for number, values in enumerate(given) if number != own and values is not None}
        whole = {id(values): cupy.ascontiguousarray(values) for values in leaving.values()}  # one for all where all get the same
        self._given[own] = {number: whole[id(values)] for number, values in leaving.items()}, stream.record()
        self._barrier.wait()
        for number, (values, written) in enumerate(self._given):
            if number == own:
                continue
            theirs = values.get(own)
            came[number] = None if theirs is None else cupy.empty(theirs.shape, dtype=theirs.dtype)
            if theirs is not None and theirs.nbytes:
                stream.wait_event(written)
                came[number].data.copy_from_device_async(theirs.data, theirs.nbytes, stream)
        stream.synchronize()
        self._barrier.wait()  # nobody goes on to write over what another card still reads
        return came
