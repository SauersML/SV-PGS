"""The runs of neighbouring members that a sweep's visiting order stays in."""
from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

PIECE = 1024
"""The members that share one table of correlations, whichever order a model visits them in. With 20,000 people, 20,000 records and eight yes/no traits, one
round over such pieces took as many passes as panels of 32 with every trait's own Grams, and ended in the same solutions."""


class Pieces:
    """The blocks' members in the order of their visits, cut into pieces of ``PIECE``: a piece's members in their own order, whichever order they are
    visited in, and each piece's ``turns``. Orders with equal ``key`` have the same pieces, so their models can share sweeps and tables."""

    def __init__(self, member_blocks: Sequence[np.ndarray]) -> None:
        visits = [np.split(members, range(PIECE, members.shape[0], PIECE)) if members.shape[0] else [] for members in member_blocks]
        own = [np.sort(run) for runs in visits for run in runs]
        self.of_block = [len(runs) for runs in visits]
        self.bounds = np.concatenate([[0], np.cumsum([run.shape[0] for run in own], dtype=np.int64)]).astype(np.int64)
        self.members = np.concatenate(own) if own else np.zeros(0, dtype=np.int64)
        self.turns = np.concatenate([np.searchsorted(sorted_run, run) for sorted_run, run in zip(own, (run for runs in visits for run in runs))] or [self.members]).astype(np.int64)
        self.key = hashlib.blake2b(b"".join(run.tobytes() + b"|" for run in own)).digest()
