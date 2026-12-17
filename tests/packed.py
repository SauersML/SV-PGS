"""Codes as a card's packed genotypes, beside a ledger that has room for every piece or for none."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from sv_pgs.packed_genotypes import PackedGenotypes
from sv_pgs.shared_codes import SharedCodes


class _Ledger:
    """Room as ``memory_broker.MemoryBroker`` gives it, and the lease of it."""

    def __init__(self, stays: bool) -> None:
        self.stays = stays

    def reserve(self, *_wanted: Any) -> _Ledger:
        return self

    def admit(self, *_wanted: Any) -> _Ledger | None:
        return self if self.stays else None

    def release_with(self, _owner: Any) -> None:
        pass


def packed_genotypes(cupy: Any, codes: np.ndarray, borders: Sequence[int] = (), stays: bool = True, people: range | None = None) -> PackedGenotypes:
    """The signed ``codes`` [record][person], in pieces that end at the ``borders`` between the records, of all people or of these."""
    records = codes.shape[0]
    return PackedGenotypes(cupy, _Ledger(stays), SharedCodes.of(codes), np.arange(records), np.array([0, *borders, records]), people)
