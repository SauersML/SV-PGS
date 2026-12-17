"""The genotypes a card keeps packed (``sv_pgs.packed_genotypes``) are the host's, also where only some or none of them can stay."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs import packed_genotypes
from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.memory_broker import current_broker, memory_scope
from sv_pgs.packed_codes import PackedCodes
from sv_pgs.packed_genotypes import PackedGenotypes
from tests.budgets import cuda_budget

cupy = _try_import_cupy()


def _codes(people: int) -> np.ndarray:
    """Records without a fraction, rare and common, with a few, with one at either end, with nothing else, and with every code there is."""
    rng = np.random.default_rng(people)
    codes = rng.choice(np.array([-127, 0, 127], dtype=np.int8), size=(9, people), p=[0.7, 0.2, 0.1])
    few = rng.random(people) < 0.01
    codes[1, few] = rng.integers(-126, 0, int(few.sum()))
    codes[2, [0, -1]] = -1, 126
    codes[3] = rng.integers(1, 127, people)
    codes[4] = rng.integers(-127, 128, people)
    codes[6] = -127
    codes[7] = np.where(few, 0, -127)
    codes[8] = np.where(few, 0, 5)
    return codes


@pytest.mark.cuda
@pytest.mark.parametrize("people", [1, 16, 510, 512, 513, 3_000])
@pytest.mark.parametrize("room", ["all", "two", "none"])
def test_cuda_the_codes_come_back_from_pieces_that_stay_or_go(monkeypatch: pytest.MonkeyPatch, people: int, room: str) -> None:
    monkeypatch.setattr(packed_genotypes, "PIECE", 2)
    codes, order, borders = _codes(people), np.array([8, 0, 3, 4, 1, 2, 7, 6, 5]), np.array([0, 5, 9])
    fours = -(-people // 4) * 4
    with memory_scope(cuda_budget(1 << 30, host_bytes=1 << 30)):
        broker = current_broker()
        admit, asked = broker.admit, []
        monkeypatch.setattr(broker, "admit", lambda *given: asked.append(given) or (admit(*given) if room == "all" or room == "two" and len(asked) <= 2 else None))
        packed = PackedGenotypes(cupy, broker, PackedCodes.of(codes), order, borders)
        assert packed.starts.tolist() == [0, 2, 4, 5, 7, 9]
        for read in range(3):
            for start, stop in ((0, 5), (5, 9)):
                found = cupy.full((stop - start, fours), 55, dtype=cupy.int8)
                assert packed.unpack(start, stop, found) is (read == 0 or room != "all")
                np.testing.assert_array_equal(found.get()[:, :people], codes[order[start:stop]])
            assert (packed.held == packed.nbytes) is (room == "all")
        # a caller may go back to the piece before while the next one is on its way
        first = packed.brought(1, 2)
        again = packed.brought(1, 3)
        assert np.array_equal(first.words.get(), again.words.get()) and np.array_equal(again.first.get(), np.concatenate([[0], np.cumsum(packed.fractions[2:4])]))
