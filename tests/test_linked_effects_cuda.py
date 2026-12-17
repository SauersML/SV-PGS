"""The correlations that a card makes for ``linked_effects`` are those of the host's sweeps."""
import numpy as np
import pytest

from sv_pgs import piece_sweeps
from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.dual_solve import DualTileSource
from sv_pgs.piece_sweeps import Pieces, held_tables
from tests.test_sweep_models import sweep_problem

cupy = _try_import_cupy()
pytestmark = pytest.mark.cuda


class Source(DualTileSource):
    def __init__(self, module, problem) -> None:
        self.array_module, self.block_bounds, self._tiles = module, problem["bounds"], problem["tiles"]
        self.sample_count = problem["masks"].shape[1]

    def blocks(self):
        for (start, stop), tile in zip(self.block_bounds, self._tiles, strict=True):
            yield start, stop, tile


def test_a_card_s_tables_are_the_host_s(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(piece_sweeps, "PIECE", 50)
    found = []
    for module in (np, cupy):
        problem = sweep_problem(module, 14)
        found.append(held_tables(Source(module, problem), Pieces(problem["member_blocks"]), problem["group"]))
    assert len(found[0]) == len(found[1]) == 7
    for own, other in zip(*found, strict=True):
        assert own.shape == other.shape and np.max(np.abs(own.astype(np.int64) - other)) <= 1
