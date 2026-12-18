"""The genotypes a card has (``sv_pgs.packed_genotypes``) are the host's, also where only some or none of their pieces can stay, and one that isn't ends the fit."""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sv_pgs.card_genotypes import CardGenotypes
from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.memory_broker import current_broker, memory_scope
from sv_pgs.packed_genotypes import PackedGenotypes
from sv_pgs.shared_codes import GROUP, SharedCodes
from tests.budgets import cuda_budget

cupy = _try_import_cupy()


def _codes(people: int, records: int = 2 * GROUP + 90) -> np.ndarray:
    """Common records that share rows, rare ones either way round, with a few dosages, with nothing else, and with every code there is."""
    rng = np.random.default_rng(people)
    strands = rng.random((12, records)) < rng.uniform(0.1, 0.9, records)
    copies = sum(strands[rng.integers(0, 12, people)].astype(int) for _strand in range(2)).T
    rare, kind = rng.binomial(2, 0.01, (records, people)), rng.choice(5, records, p=[0.5, 0.15, 0.15, 0.15, 0.05])[:, None]
    codes = 127 * (np.where(kind == 1, rare, np.where(kind == 2, 2 - rare, copies)) - 1)
    codes = np.where((kind == 3) & (rng.random((records, people)) < 0.03), rng.integers(-126, 127, (records, people)), codes)
    return np.where(kind == 4, rng.integers(-127, 128, (records, people)), codes).astype(np.int8)


@pytest.mark.cuda
@pytest.mark.parametrize("people, own", [(1, range(1)), (510, range(510)), (1_025, range(1_025)), (9_000, range(9_000)), (9_000, range(8_192)), (9_000, range(8_192, 9_000))])
@pytest.mark.parametrize("room", ["all", "two", "none"])
def test_cuda_the_tile_holds_the_host_s_codes_from_pieces_that_stay_or_go(monkeypatch: pytest.MonkeyPatch, people: int, own: range, room: str) -> None:
    """Of every kind of record, turned or not, one of them twice in a block, for all people and for a card's own."""
    codes, rng = _codes(people), np.random.default_rng(1)
    chosen = np.sort(rng.permutation(len(codes))[:900])
    variants = np.concatenate([rng.permutation(900), [3, 4]])
    signs = rng.choice([-1.0, 1.0], variants.size)
    with memory_scope(cuda_budget(1 << 30, host_bytes=1 << 30)):
        broker = current_broker()
        admit, asked = broker.admit, []
        monkeypatch.setattr(broker, "admit", lambda *given: asked.append(given) or (admit(*given) if room == "all" or room == "two" and len(asked) <= 2 else None))
        packed = PackedGenotypes(cupy, broker, SharedCodes.of(codes), chosen, own)
        card = CardGenotypes(cupy, len(own), packed, codes[chosen].mean(axis=1), np.ones(900), 500, 1)
        card.arrange([[500], [402]], variants, signs)
        for _read in range(2):
            for block in card.blocks:
                card.open(block)
                here = slice(block.first, block.last)
                # x = (tile - mean) / scale, with the mean and the scale in the tile's units.
                found = (card.tile[: block.last - block.first, : len(own)].astype(np.float64) - block.means[:, None].astype(np.float64)) / block.scales[:, None]
                given = signs[here, None] * (codes[chosen[variants[here]]][:, own] - codes[chosen[variants[here]]].mean(axis=1)[:, None])
                np.testing.assert_allclose(cupy.asnumpy(found), given, atol=2e-4)
                assert not card.tile[: block.last - block.first, len(own) :].any()
        assert (packed.held == packed.nbytes) is (room == "all")
        assert (packed.sent == 3) is (room == "all")


@pytest.mark.cuda
@pytest.mark.parametrize("name", ["near", "code"])
@pytest.mark.parametrize("stays", [True, False])
def test_cuda_a_piece_that_arrives_wrong_is_never_given_out(monkeypatch: pytest.MonkeyPatch, stays: bool, name: str) -> None:
    """Neither one that stays nor one that is sent again for a later read, after healthy ones, however often it is asked for."""
    with memory_scope(cuda_budget(1 << 30, host_bytes=1 << 30)):
        broker = current_broker()
        if not stays:
            monkeypatch.setattr(broker, "admit", lambda *_given: None)
        codes = _codes(1_100)
        packed = PackedGenotypes(cupy, broker, SharedCodes.of(codes), np.arange(len(codes)))
        if not stays:
            for number in range(3):
                packed.brought(number, (number + 1) % 3)
        stay = packed._stays

        def struck(piece: Any) -> bool:
            """One bit of what is on its way changes after the host has added it up."""
            if piece.group == 1:
                getattr(piece.within(packed._staged[packed._last]), name).reshape(-1)[5] ^= 1
            return stay(piece)

        monkeypatch.setattr(packed, "_stays", struck)
        packed.brought(0, 1)
        for _ in range(2):
            with pytest.raises(RuntimeError, match="a piece of the genotypes did not arrive on "):
                packed.brought(1, 2)
