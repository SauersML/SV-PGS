"""A fit's genotypes on one card, at 2 bits a person and a byte more for each code that is no whole genotype (``shared_codes.Places``).

The host writes them in that form, a piece of records at a time, and a piece stays on the card for as long as the ledger has room for it.
One that doesn't is written and sent again whenever it is asked for, while the card is at work on the one before. No piece is given out before
its records' codes, added up on the card, have the sums that the host knows."""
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

# A launch's threads: eight warps of 32; no result depends on it.
_THREADS = 256


@dataclass(eq=False)
class _Piece:
    """Records ``start`` to ``stop``, whose arrays have ``shapes``. ``room`` holds them on the card from the event ``arrived`` on, to stay or
    until its berth is needed again. ``sums`` are those of the records' signed codes on the host, once the piece has been sent."""

    start: int
    stop: int
    shapes: Places
    size: int
    room: Any = None
    arrived: Any = None
    sums: NDArray[np.int64] | None = None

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
    among all people: every card that has some of them takes a record in the same units. ``sent`` counts the pieces sent so far."""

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
        # Those whose sums on the card nobody has looked at yet, by the place they were sent from.
        self._unseen: list[_Piece | None] = [None, None]
        self._last = self.sent = 0

    @property
    def held(self) -> int:
        """The bytes that are on the card to stay."""
        return sum(piece.size for piece in self._pieces if piece.room is not None and piece not in self._guests)

    def brought(self, number: int, following: int | None = None) -> Places:
        """Piece ``number`` on the card, for what is started before the next call. ``following``, the one needed next, sets off if it isn't there.
        RuntimeError where the piece isn't what the host sent."""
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
        for slot, unseen in enumerate(self._unseen):
            if unseen is piece:
                self._look(slot)
        return places

    def _look(self, slot: int) -> None:
        """Wait until what was sent from the place ``slot`` is on the card, and compare its records' sums there with the host's. Two people exchanged
        within a record leave its sum as it is. A piece that is wrong stays unseen: nothing goes on with it."""
        self._sent[slot].synchronize()
        piece = self._unseen[slot]
        if piece is None:
            return
        assert piece.sums is not None
        wrong = int(np.count_nonzero(self._sums[slot][: piece.sums.size] != piece.sums))
        if wrong:
            raise RuntimeError(
                f"{wrong} of {piece.sums.size} records did not arrive on {self._pool} as they were sent: their genotypes don't add up to the sums that "
                "the host has. The copy to the graphics card, its memory or the genotypes it was given are at fault. The same command goes on from what "
                "was saved; if this comes again, it runs on the processors with CUDA_VISIBLE_DEVICES="
            )
        self._unseen[slot] = None

    def unpack(self, start: int, stop: int, rows: NDArray[np.int32], codes: Any) -> None:
        """The signed codes of the records ``start`` to ``stop``, whole pieces, each into its row of ``codes`` [.][person] by ``rows``, where -1 leaves it out. A row is whole 32-bit words."""
        first, last = np.searchsorted(self.starts, (start, stop)).tolist()
        fours, into = codes.view(self._cupy.uint32), self._cupy.asarray(rows)
        for number in range(first, last):
            piece, places = self._pieces[number], self.brought(number, (number + 1) % len(self._pieces))
            kernel("codes", "unpack")((-(-places.words.size // _THREADS),), (_THREADS,), (
                places.words, places.ahead, places.first, places.others, into[piece.start - start :], fours, np.int64(places.words.size),
                np.int32(math.prod(places.words.shape[1:])), np.int32(fours.shape[1]),
            ))

    def _send(self, piece: _Piece, beside: _Piece | None) -> None:
        """Write ``piece`` and set it off, to stay where the ledger has room left for it, else into a berth that ``beside`` isn't in."""
        cupy, records = self._cupy, piece.stop - piece.start
        if not self._staged:
            longest, most = max(other.size for other in self._pieces), int(np.diff(self.starts).max())
            self._added = cupy.empty((len(self._berths), most), dtype=np.int64)
            self._broker.reserve(HOST, len(self._berths) * longest + self._added.nbytes, "the genotypes on their way to the card").release_with(self)
            self._staged = [np.frombuffer(cupy.cuda.alloc_pinned_memory(longest), dtype=np.uint8, count=longest) for _ in self._berths]
            self._sums = [np.frombuffer(cupy.cuda.alloc_pinned_memory(added.nbytes), dtype=np.int64, count=most) for added in self._added]
            self._sender, self._sent = cupy.cuda.Stream(non_blocking=True), [cupy.cuda.Event() for _ in self._berths]
        slot = self._last = next(slot for slot in (1 - self._last, self._last) if beside is None or self._guests[slot] is not beside)
        self._look(slot)
        places, here = piece.within(self._staged[slot]), slice(piece.start, piece.stop)
        if piece.sums is None:
            piece.sums = self._codes.sums_among(self._records[here], self._people)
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
        there, added = piece.within(piece.room), self._added[slot, :records]
        with self._sender:
            kernel("codes", "sums")((records,), (_THREADS,), (
                there.words, there.first, there.others, added, np.int64(math.prod(there.words.shape[1:])), np.int64(len(self._people)),
            ))
        added.data.copy_to_host_async(self._sums[slot].ctypes.data, added.nbytes, self._sender)
        piece.arrived = self._sent[slot] = self._sender.record()
        self._unseen[slot], self.sent = piece, self.sent + 1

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
