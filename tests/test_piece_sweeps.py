"""The host's sweeps over pieces (``piece_sweeps``) against the dense sweep on each model's own projected design."""
from __future__ import annotations

from typing import Any

import numba
import numpy as np
import pytest

from sv_pgs import piece_sweeps
from sv_pgs.code_products import CodeBlockTile
from sv_pgs.dual_solve import DualTileSource
from sv_pgs.memory_broker import HOST, MemoryBroker
from sv_pgs.piece_sweeps import Pieces, _Tables, half_bytes
from sv_pgs.shared_crosses import WHOLE, crosses
from tests.test_sweep_models import sweep_problem

_PIECE = 50  # blocks of 84, 54 and 108 members: pieces of 50 and shorter ones


@pytest.fixture(autouse=True)
def pieces_of_50_members(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(piece_sweeps, "PIECE", _PIECE)


class Source(DualTileSource):
    """What the tables of correlations are kept for."""


def made(seed: int, **options):
    return sweep_problem(np, seed, **options)


def test_pieces_hold_their_members_in_one_order_whatever_the_visits() -> None:
    rng = np.random.default_rng(2)
    blocks = [np.arange(120), np.arange(120, 150), np.arange(150, 150)]
    visits = [np.concatenate([rng.permutation(run) for run in np.split(members, range(_PIECE, members.size, _PIECE))]) for members in blocks]
    own, other = Pieces(blocks), Pieces(visits)
    assert own.key == other.key and own.of_block == [3, 1, 0] and own.bounds.tolist() == [0, 50, 100, 120, 150]
    np.testing.assert_array_equal(own.members, np.arange(150))
    for first, last in zip(other.bounds, other.bounds[1:]):
        np.testing.assert_array_equal(other.members[first:last][other.turns[first:last]], np.concatenate(visits)[first:last])
    assert Pieces([rng.permutation(120), *blocks[1:]]).key != own.key


def test_a_trait_s_own_people_have_one_table_however_it_is_made(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kept, or made again where there is no room for it, and from everybody's products less the missing people's."""
    problem, rng = made(14), np.random.default_rng(3)
    codes, pieces = problem["tiles"][0].host_codes, Pieces([np.arange(40), np.arange(40, 70)])
    rows, size = [np.array([*range(39), 4]), np.arange(40, 70)], half_bytes(39)  # two members are one record

    def tables_of(own: Any) -> list[np.ndarray]:
        for piece, of_piece in enumerate(rows):
            own.of(piece, codes, of_piece)
        return [own.table(piece) for piece in (0, 1, 0, 1)]

    for having in (0.95, 0.5, 0.05):
        some = np.where(rng.random(codes.samples) < having, WHOLE, 0).astype(np.int32)
        for found, kept in zip(tables_of(_Tables(pieces, some, _Tables(pieces))), tables_of(_Tables(pieces, some)), strict=True):
            np.testing.assert_array_equal(found, kept)
    shares = np.rint(WHOLE * rng.uniform(0.1, 1.0, codes.samples)).astype(np.int32)
    expected, broker = tables_of(_Tables(pieces, shares)), MemoryBroker({HOST: size})
    monkeypatch.setattr(piece_sweeps, "current_broker", lambda: broker)
    own = _Tables(pieces, shares)
    for _again in range(2):  # room for the first piece, and then somebody takes that too
        for found, table in zip(tables_of(own), expected, strict=True):
            np.testing.assert_array_equal(found, table)
        assert broker.held(HOST) == size and broker.reclaimable(HOST) == size
        with broker.reserve(HOST, size, "something that a fit can't do without"):
            np.testing.assert_array_equal(own.table(0), expected[0])
            assert broker.reclaimable(HOST) == 0
    del own
    assert broker.held(HOST) == 0


def test_the_table_has_every_record_s_correlation() -> None:
    tile = made(11, samples=2_500)["tiles"][0]
    expected = np.corrcoef(tile.host_codes.columns(np.arange(70)), rowvar=False)
    table = piece_sweeps.correlations(crosses(tile.host_codes))
    np.testing.assert_allclose(table * piece_sweeps._UNIT, expected, atol=0.5 * piece_sweeps._UNIT + 1e-7)
    half, whole = piece_sweeps._folded(table), np.empty_like(table)
    piece_sweeps._unfold(half, whole)
    np.testing.assert_array_equal(whole, table)
    assert half.nbytes == half_bytes(70)
    workers = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        np.testing.assert_array_equal(piece_sweeps.correlations(crosses(tile.host_codes)), table)
    finally:
        numba.set_num_threads(workers)


def test_copies_have_the_table_of_the_record_they_are_copies_of() -> None:
    table = np.random.default_rng(3).integers(-32767, 32768, (90, 90)).astype(np.int16)
    record = np.random.default_rng(4).integers(0, 90, 150)
    np.testing.assert_array_equal(piece_sweeps._among_members(table, record), table[np.ix_(record, record)])
    assert piece_sweeps._among_members(table, np.arange(90)) is table


def test_people_count_in_a_table_by_their_weights() -> None:
    """Some not at all, also for a record that doesn't vary among the others: it has no correlation, whatever it has over everybody."""
    generator, samples = np.random.default_rng(15), 2_500
    codes, some = generator.integers(-127, 128, (6, samples)).astype(np.int8), generator.random(samples) < 0.3
    codes[2, some], codes[4, some] = codes[1, some], 90
    rows = CodeBlockTile(codes, codes.mean(axis=1), codes.std(axis=1), np, 1 << 24).host_codes
    table, varies = piece_sweeps.correlations(crosses(rows, piece_sweeps.shares_of(some.astype(np.float64)))), np.array([0, 1, 2, 3, 5])
    expected = np.corrcoef(codes[varies][:, some].astype(np.float64))
    np.testing.assert_allclose(table[np.ix_(varies, varies)] * piece_sweeps._UNIT, expected, atol=0.5 * piece_sweeps._UNIT + 1e-7)
    assert table[1, 2] == round(1.0 / piece_sweeps._UNIT) and not table[4, varies].any() and not table[varies, 4].any()
    assert piece_sweeps.shares_of(np.full(samples, 0.3)) is None
    weights = np.where(some, 0.2, 0.002) * generator.uniform(0.5, 1.0, samples)
    covariance = np.cov(codes, aweights=weights)
    expected = covariance / np.sqrt(np.outer(np.diagonal(covariance), np.diagonal(covariance)))
    table = piece_sweeps.correlations(crosses(rows, piece_sweeps.shares_of(weights))) * piece_sweeps._UNIT
    np.testing.assert_allclose(table, expected, atol=0.01)
    np.testing.assert_array_equal(table, table.T)


def test_a_record_that_does_not_vary_has_no_correlation_whatever_its_value() -> None:
    """Its sums are exact, so what is left of its variance is rounding, and that is no correlation of one unit."""
    generator, samples = np.random.default_rng(14), 2_500
    codes = generator.integers(-127, 128, (6, samples)).astype(np.int8)
    codes[1], codes[3], codes[4] = 37, 0, -127
    codes[5] = codes[0]
    table = piece_sweeps.correlations(crosses(CodeBlockTile(codes, codes.mean(axis=1), np.ones(6), np, 1 << 24).host_codes))
    assert table[0, 5] == table[0, 0] == round(1.0 / piece_sweeps._UNIT)
    np.fill_diagonal(table, 0)
    constant = np.array([1, 3, 4])
    assert not table[constant].any() and not table[:, constant].any()


def test_exponentials_are_right_to_the_last_digits() -> None:
    values = np.concatenate([-np.geomspace(1e-300, 700.0, 5_001), [0.0, 0.3, -5_000.0, -np.inf, np.nan]])
    found = values.copy()
    piece_sweeps._exponentials(found, np.empty(values.size))
    np.testing.assert_allclose(found[:-3], np.exp(values[:-3]), rtol=1e-15)
    assert np.all((0.0 <= found[-3:-1]) & (found[-3:-1] < 1e-300)) and np.isnan(found[-1])
