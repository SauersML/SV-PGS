"""A fit's genotypes on one card, in the form that the host has them in (``shared_codes.Piece``).

They go there as they stand, a group of records at a time, and a piece stays on the card for as long as the ledger has room for it. One that doesn't is sent again
whenever it is asked for, while the card is at work on the one before. No piece is given out before its bytes, added up on the card, have the sum that the host has."""
from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sv_pgs.memory_broker import HOST, MemoryBroker, device_pool
from sv_pgs.shared_codes import GROUP as RECORDS
from sv_pgs.shared_codes import WARP, WORD, Piece, SharedCodes

GROUP = WARP * WORD
"""The people whose words a warp takes. A record's arrays end with a whole group."""

_WORD = np.dtype(np.uint64)
"""What a piece's bytes are added up as. Each of its arrays begins with a whole one."""


@dataclass(eq=False)
class _Piece:
    """Group ``group`` of the host's records, whose arrays have ``shapes``. ``room`` holds them on the card from the event ``arrived`` on, to stay or until its berth is
    needed again. ``total`` is the sum of its words on the host, once the piece has been sent."""

    group: int
    shapes: Piece
    size: int
    room: Any = None
    arrived: Any = None
    total: int = 0

    def leave(self) -> None:
        self.room = None

    def within(self, room: Any) -> Piece:
        """The piece's arrays in the bytes ``room``."""
        at, found = 0, []
        for kind, shape in self.shapes:
            size = math.prod(shape) * np.dtype(kind).itemsize
            found.append(room[at : at + size].view(kind).reshape(shape))
            at += _whole(size)
        return Piece(*found)


def _whole(size: int) -> int:
    """``size`` bytes up to the end of their last word."""
    return -(-size // _WORD.itemsize) * _WORD.itemsize


def _piece(codes: SharedCodes, group: int, people: range) -> _Piece:
    """What the card has a row of people of is as long as whole groups of them."""
    width, given = -(-len(people) // GROUP) * GROUP, codes.piece(group, people)
    shapes = Piece(*((part.dtype, part.shape) for part in given))
    shapes = shapes._replace(near=(np.uint8, (len(given.near), width)), plain=(np.int8, (len(given.plain), width)))
    return _Piece(group, shapes, sum(_whole(math.prod(shape) * np.dtype(kind).itemsize) for kind, shape in shapes))


class PackedGenotypes:
    """The records ``places`` of ``codes`` for the current card, numbered in their order there, of all people or of these ``people``, whole blocks of them. ``where`` [record] are the
    number of its piece and its own within that, ``fractions`` each one's codes that are no whole genotype, among all people: every card that has some of them takes a
    record in the same units. ``sent`` counts the pieces sent so far."""

    def __init__(self, cupy: Any, broker: MemoryBroker, codes: SharedCodes, places: NDArray[np.int64], people: range | None = None) -> None:
        self._cupy, self._broker, self._codes = cupy, broker, codes
        self._people = range(codes.people) if people is None else people
        self.fractions = codes.fractions[places]
        groups, piece = np.unique(places // RECORDS, return_inverse=True)
        self.where = np.column_stack([piece, places % RECORDS])
        self._pieces = [_piece(codes, group, self._people) for group in groups.tolist()]
        self.nbytes = sum(piece.size for piece in self._pieces)
        self.device = int(cupy.cuda.runtime.getDevice())
        self._pool = device_pool(self.device)
        # Two pieces can be on their way at once: a place each in the host's page-locked memory and, where they can't stay, on the card.
        self._staged: list[NDArray[np.uint8]] = []
        self._berths: list[Any] = [None, None]
        self._guests: list[_Piece | None] = [None, None]
        # Those whose sum on the card nobody has looked at yet, by the place they were sent from.
        self._unseen: list[_Piece | None] = [None, None]
        self._last = self.sent = 0

    @property
    def held(self) -> int:
        """The bytes that are on the card to stay."""
        return sum(piece.size for piece in self._pieces if piece.room is not None and piece not in self._guests)

    def brought(self, number: int, following: int | None = None) -> Piece:
        """Piece ``number`` on the card, for what is started before the next call. ``following``, the one needed next, sets off if it isn't there.
        RuntimeError where the piece isn't what the host sent."""
        piece, after = self._pieces[number], None if following is None else self._pieces[following]
        if piece.room is None:
            self._send(piece, None)
        self._cupy.cuda.get_current_stream().wait_event(piece.arrived)
        arrays = piece.within(piece.room)
        if after is not None and after.room is None:
            self._send(after, piece)
            beyond = self._pieces[(following + 1) % len(self._pieces)]
            if beyond.room is None:
                self._codes.ahead(np.array([beyond.group * RECORDS]))
        for slot, unseen in enumerate(self._unseen):
            if unseen is piece:
                self._look(slot)
        return arrays

    def _look(self, slot: int) -> None:
        """Wait until what was sent from the place ``slot`` is on the card, and compare its sum there with the host's. Two of its words exchanged leave the sum as it is. A piece that is
        wrong stays unseen: nothing goes on with it."""
        self._sent[slot].synchronize()
        piece = self._unseen[slot]
        if piece is None:
            return
        if int(self._sums[slot]) != piece.total:
            raise RuntimeError(
                f"a piece of the genotypes did not arrive on {self._pool} as it was sent: its {piece.size:,} bytes add up to another number there than on the host. The copy to the "
                "graphics card or its memory is at fault. The same command goes on from what was saved; if this comes again, it runs on the processors with CUDA_VISIBLE_DEVICES="
            )
        self._unseen[slot] = None

    def _send(self, piece: _Piece, beside: _Piece | None) -> None:
        """Copy ``piece`` and set it off, to stay where the ledger has room left for it, else into a berth that ``beside`` isn't in."""
        cupy = self._cupy
        if not self._staged:
            longest = max(other.size for other in self._pieces)
            self._broker.reserve(HOST, len(self._berths) * (longest + _WORD.itemsize), "the genotypes on their way to the card").release_with(self)
            self._staged = [np.frombuffer(cupy.cuda.alloc_pinned_memory(longest), dtype=np.uint8, count=longest) for _ in self._berths]
            self._sums = np.frombuffer(cupy.cuda.alloc_pinned_memory(len(self._berths) * _WORD.itemsize), dtype=_WORD, count=len(self._berths))
            self._sender, self._sent = cupy.cuda.Stream(non_blocking=True), [cupy.cuda.Event() for _ in self._berths]
        slot = self._last = next(slot for slot in (1 - self._last, self._last) if beside is None or self._guests[slot] is not beside)
        self._look(slot)
        staged = self._staged[slot][: piece.size]
        for there, given in zip(piece.within(staged), self._codes.piece(piece.group, self._people), strict=True):
            there[..., : given.shape[-1]] = given
            there[..., given.shape[-1] :] = 0
        piece.total = int(staged.view(_WORD).sum())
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
        piece.room.data.copy_from_host_async(staged.ctypes.data, piece.size, self._sender)
        with self._sender:
            total = piece.room.view(_WORD).sum()
        total.data.copy_to_host_async(self._sums[slot:].ctypes.data, total.nbytes, self._sender)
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
