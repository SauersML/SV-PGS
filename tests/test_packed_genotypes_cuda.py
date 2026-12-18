"""The genotypes a card keeps packed (``sv_pgs.packed_genotypes``) are the host's, also where only some or none of them can stay, and one that isn't
ends the fit."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs import packed_genotypes
from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.memory_broker import current_broker, memory_scope
from sv_pgs.packed_genotypes import PackedGenotypes
from sv_pgs.shared_codes import Places, SharedCodes
from tests.budgets import cuda_budget
from tests.packed import packed_genotypes as packed_of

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
        packed = PackedGenotypes(cupy, broker, SharedCodes.of(codes), order, borders)
        assert packed.starts.tolist() == [0, 2, 4, 5, 7, 9]
        for _read in range(3):
            for start, stop in ((0, 5), (5, 9)):
                found = cupy.full((stop - start, fours), 55, dtype=cupy.int8)
                packed.unpack(start, stop, np.arange(stop - start, dtype=np.int32), found)
                np.testing.assert_array_equal(found.get()[:, :people], codes[order[start:stop]])
                # only the second and the last of them, the last one first
                rows, chosen = np.full(stop - start, -1, dtype=np.int32), cupy.full((3, fours), 55, dtype=cupy.int8)
                rows[[1, -1]] = 1, 0
                packed.unpack(start, stop, rows, chosen)
                np.testing.assert_array_equal(chosen.get()[:2, :people], codes[order[[stop - 1, start + 1]]])
                assert np.all(chosen.get()[2] == 55)
            assert (packed.held == packed.nbytes) is (room == "all")
        assert (packed.sent == 5) is (room == "all")
        # a caller may go back to the piece before while the next one is on its way
        first = packed.brought(1, 2)
        again = packed.brought(1, 3)
        assert np.array_equal(first.words.get(), again.words.get()) and np.array_equal(again.first.get(), np.concatenate([[0], np.cumsum(packed.fractions[2:4])]))


@pytest.mark.cuda
@pytest.mark.parametrize("fault", ["two records exchanged", "one code off by one"])
@pytest.mark.parametrize("people", [None, range(512, 1_100)], ids=["everybody", "a card's share"])
@pytest.mark.parametrize("stays", [True, False])
def test_cuda_a_piece_that_arrives_wrong_is_never_given_out(monkeypatch: pytest.MonkeyPatch, stays: bool, people: range | None, fault: str) -> None:
    """Neither one that stays nor one that is sent again for a later read, after healthy ones, however often it is asked for."""
    monkeypatch.setattr(packed_genotypes, "PIECE", 2)
    packed = packed_of(cupy, _codes(1_100), stays=stays, people=people)
    write = packed._codes.places

    def faulty(records: np.ndarray, out: Places, among: range) -> None:
        write(records, out, among)
        if records[0] == 2 and fault == "one code off by one":
            out.others[-1] += 1 if out.others[-1] < 126 else -1
        elif records[0] == 2:
            out.words[:] = out.words[::-1].copy()

    if not stays:
        for number in range(5):
            packed.brought(number, (number + 1) % 5)
    monkeypatch.setattr(packed._codes, "places", faulty)
    packed.brought(0, 1)
    for _ in range(2):
        with pytest.raises(RuntimeError, match=f"{1 if fault == 'one code off by one' else 2} of 2 records did not arrive on "):
            packed.brought(1, 2)
