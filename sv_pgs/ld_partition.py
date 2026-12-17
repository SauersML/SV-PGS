"""The LD blocks of Stage 0."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

@dataclass(frozen=True, slots=True)
class LdBlockBoundaries:
    """The LD blocks of one genotype pass, in store order: block b holds the pass's candidate rows in store rows [block_starts[b],
    block_stops[b]). ``cut_costs[chromosome]`` is C(k) over that chromosome's streamed variants, in fixed point."""

    block_cap: int
    chromosomes: tuple[str, ...]
    block_chromosomes: NDArray[np.int32]
    block_starts: NDArray[np.int64]
    block_stops: NDArray[np.int64]
    cut_costs: dict[str, NDArray[np.int64]]
    forced_cuts: int

    @property
    def block_count(self) -> int:
        return int(self.block_starts.shape[0])
