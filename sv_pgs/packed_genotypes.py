"""A fit's genotypes on one card, at 2 bits a person and a byte more for each code that is no whole genotype (``shared_codes.Places``).

The host writes them in that form, a piece of records at a time, and a piece stays on the card for as long as the ledger has room for it.
One that doesn't is written and sent again whenever it is asked for, while the card is at work on the one before."""
from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sv_pgs.cuda import kernel
from sv_pgs.memory_broker import HOST, MemoryBroker, device_pool
from sv_pgs.piece_sweeps import PIECE
from sv_pgs.shared_codes import WARP, WORD, Places, SharedCodes

GROUP = WARP * WORD
"""The people whose words a warp takes. A record's arrays end with a whole group."""

_THREADS = 256


@dataclass(eq=False)
class _Piece:
    """Records ``start`` to ``stop``, whose arrays have ``shapes``. ``room`` holds them on the card from the event ``arrived`` on, to stay or
    until its berth is needed again. ``unseen`` until ``PackedGenotypes.unpack`` has given out what was sent."""

    start: int
    stop: int
    shapes: Places
    size: int
    room: Any = None
    arrived: Any = None
    unseen: bool = False

    def leave(self) -> None:
        self.room = None

    def within(self, room: Any) -> Places:
        """The piece's arrays in the bytes ``room``."""
        at, found = 0, []
        for kind, shape in self.shapes:
            size = math.prod(shape) * np.dtype(kind).itemsize
            found.append(room[at : at + size].view(kind).reshape(shape))
            at += size
        return Places(*found)


def _piece(start: int, stop: int, groups: int, others: int) -> _Piece:
    records = stop - start
    shapes = Places((np.int64, (records + 1,)), (np.uint32, (records, groups, WARP)), (np.uint32, (records, groups)), (np.int8, (others,)))
    return _Piece(start, stop, shapes, sum(math.prod(shape) * np.dtype(kind).itemsize for kind, shape in shapes))


class PackedGenotypes:
    """The records ``records`` of ``codes`` for the current card, numbered in their order there, of all people or of these ``people``. No piece crosses one of
    ``borders``, numbers from 0 to their count. ``starts`` are the pieces' first ones and the count, ``fractions`` each record's codes that are no whole genotype,
    among all people: every card that has some of them takes a record in the same units."""

    def __init__(
        self, cupy: Any, broker: MemoryBroker, codes: SharedCodes, records: NDArray[np.int64], borders: NDArray[np.int64], people: range | None = None,
    ) -> None:
        self._cupy, self._broker, self._codes, self._records = cupy, broker, codes, records
        self._people = range(codes.people) if people is None else people
        self.fractions, self._between = codes.fractions[records], codes.fractions_among(records, self._people)
        self.starts = np.array([*(first for start, stop in zip(borders[:-1], borders[1:]) for first in range(start, stop, PIECE)), records.size], dtype=np.int64)
        spans, groups = list(zip(self.starts[:-1].tolist(), self.starts[1:].tolist())), -(-len(self._people) // GROUP)
        self._pieces = [_piece(start, stop, groups, int(self._between[start:stop].sum())) for start, stop in spans]
        self.nbytes = sum(piece.size for piece in self._pieces)
        self.device = int(cupy.cuda.runtime.getDevice())
        self._pool = device_pool(self.device)
        # Two pieces can be on their way at once: a place each in the host's page-locked memory and, where they can't stay, on the card.
        self._staged: list[NDArray[np.uint8]] = []
        self._berths: list[Any] = [None, None]
        self._guests: list[_Piece | None] = [None, None]
        self._last = 0

    @property
    def held(self) -> int:
        """The bytes that are on the card to stay."""
        return sum(piece.size for piece in self._pieces if piece.room is not None and piece not in self._guests)

    def brought(self, number: int, following: int | None = None) -> Places:
        """Piece ``number`` on the card, for what is started before the next call. ``following``, the one needed next, sets off if it isn't there."""
        piece, after = self._pieces[number], None if following is None else self._pieces[following]
        if piece.room is None:
            self._send(piece, None)
        self._cupy.cuda.get_current_stream().wait_event(piece.arrived)
        places = piece.within(piece.room)
        if after is not None and after.room is None:
            self._send(after, piece)
            beyond = self._pieces[(following + 1) % len(self._pieces)]
            if beyond.room is None:
                self._codes.ahead(self._records[beyond.start : beyond.stop])
        return places

    def unpack(self, start: int, stop: int, codes: Any) -> bool:
        """The signed codes of the records ``start`` to ``stop``, whole pieces, into ``codes`` [record][person], whose rows are whole 32-bit words.
        Whether any of them came to the card since it was last given out here."""
        first, last = np.searchsorted(self.starts, (start, stop)).tolist()
        fours, unseen = codes.view(self._cupy.uint32), False
        for number in range(first, last):
            piece, places = self._pieces[number], self.brought(number, (number + 1) % len(self._pieces))
            unseen, piece.unseen = unseen or piece.unseen, False
            kernel("codes", "unpack")((-(-places.words.size // _THREADS),), (_THREADS,), (
                places.words, places.ahead, places.first, places.others, fours[piece.start - start : piece.stop - start], np.int64(places.words.size),
                np.int32(math.prod(places.words.shape[1:])), np.int32(fours.shape[1]),
            ))
        return unseen

    def _send(self, piece: _Piece, beside: _Piece | None) -> None:
        """Write ``piece`` and set it off, to stay where the ledger has room left for it, else into a berth that ``beside`` isn't in."""
        cupy = self._cupy
        if not self._staged:
            longest = max(other.size for other in self._pieces)
            self._broker.reserve(HOST, len(self._berths) * longest, "the genotypes on their way to the card").release_with(self)
            self._staged = [np.frombuffer(cupy.cuda.alloc_pinned_memory(longest), dtype=np.uint8, count=longest) for _ in self._berths]
            self._sender, self._sent = cupy.cuda.Stream(non_blocking=True), [cupy.cuda.Event() for _ in self._berths]
        slot = self._last = next(slot for slot in (1 - self._last, self._last) if beside is None or self._guests[slot] is not beside)
        self._sent[slot].synchronize()
        places, here = piece.within(self._staged[slot]), slice(piece.start, piece.stop)
        places.first[0] = 0
        np.cumsum(self._between[here], out=places.first[1:])
        self._codes.places(self._records[here], places, self._people)
        guest = self._guests[slot]
        if guest is not None:
            guest.leave()
        self._guests[slot] = None if self._stays(piece) else piece
        if piece.room is None:
            if self._berths[slot] is None:
                self._berths[slot] = cupy.empty(self._staged[slot].size, dtype=np.uint8)
            piece.room = self._berths[slot][: piece.size]
        # What is started already may read what was there before.
        self._sender.wait_event(cupy.cuda.get_current_stream().record())
        piece.room.data.copy_from_host_async(self._staged[slot].ctypes.data, piece.size, self._sender)
        piece.arrived = self._sent[slot] = self._sender.record()
        piece.unseen = True

    def _stays(self, piece: _Piece) -> bool:
        """Whether the ledger has room for ``piece`` beside everything there. It then has it until the ledger wants the room back."""
        own = weakref.ref(piece)  # the ledger must not hold a piece that nobody else does

        def leave() -> None:
            mine = own()
            if mine is not None:
                mine.leave()

        lease = self._broker.admit(self._pool, piece.size, "a piece of the genotypes", leave)
        if lease is None:
            return False
        try:
            piece.room = self._cupy.empty(piece.size, dtype=np.uint8)
        except self._cupy.cuda.memory.OutOfMemoryError:
            lease.release()
            return False
        lease.release_with(piece)
        return True
