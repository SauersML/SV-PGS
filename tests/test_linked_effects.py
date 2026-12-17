"""The term for linked effects against the dense determinant over all pairs of members, and against the evidence where that is known."""
from collections.abc import Iterator

import numpy as np
import pytest

from sv_pgs import linked_effects, piece_sweeps
from sv_pgs.code_products import CodeBlockTile
from sv_pgs.dual_solve import DualTileSource
from sv_pgs.linked_effects import CohortLinks, LinkedEffects
from sv_pgs.piece_sweeps import Pieces
from sv_pgs.shared_codes import SharedCodes
from sv_pgs.thin_factors import CohortDirections

EXACT = 1e-6

_COUNTED_TWICE = pytest.param(5, marks=pytest.mark.xfail(strict=False, reason="known gap: directions made of chance alone hold more of the chance links than L(R^) takes off again"))
"""Directions of records that nothing but chance links between windows."""


def _records(people: int, count: int, seed: int, linked: float = 0.9) -> np.ndarray:
    """Records in LD that falls along them."""
    generator = np.random.default_rng(seed)
    values = generator.standard_normal((people, count))
    for record in range(1, count):
        values[:, record] = linked * values[:, record - 1] + np.sqrt(1.0 - linked**2) * values[:, record]
    return values


def _codes(values: np.ndarray) -> np.ndarray:
    """The values as a store holds them, in signed codes."""
    return np.clip(np.rint(30.0 * values), -127, 127).astype(np.int8)


class Source(DualTileSource):
    array_module = np

    def __init__(self, codes: np.ndarray, blocks: list[int]) -> None:
        self.sample_count, self.variant_count = codes.shape
        self.block_bounds = [(int(stop) - width, int(stop)) for stop, width in zip(np.cumsum(blocks), blocks)]
        assert self.block_bounds[-1][1] == self.variant_count
        self._codes, self._means, self._scales = SharedCodes.of(codes.T.copy()), codes.mean(axis=0), codes.std(axis=0)

    def blocks(self) -> Iterator[tuple[int, int, CodeBlockTile]]:
        for start, stop in self.block_bounds:
            yield start, stop, CodeBlockTile.from_rows(self._codes, np.arange(start, stop), self._means[start:stop], self._scales[start:stop])


def _links(codes: np.ndarray, covariates: np.ndarray, blocks: list[int], held: int = 5, record: np.ndarray | None = None) -> CohortLinks:
    """The cohort's links, with ``held`` directions in each block, all blocks on one chromosome."""
    source, basis, record = Source(codes, blocks), np.linalg.qr(covariates)[0], np.arange(codes.shape[1]) if record is None else record
    columns = codes / codes.std(axis=0)
    columns -= basis @ (basis.T @ columns)
    parts = [columns[:, start:stop] for start, stop in source.block_bounds]
    people = [np.linalg.svd(part, full_matrices=False)[0][:, :held] for part in parts]
    joined = np.hstack(people)
    directions = CohortDirections(tuple((part.T @ own).astype(np.float32) for part, own in zip(parts, people)), ((tuple(range(len(parts))), joined.T @ joined),))
    pieces = Pieces([np.flatnonzero((record >= start) & (record < stop)) for start, stop in source.block_bounds])
    return linked_effects.cohort_links(source, pieces, record, np.sum(columns**2, axis=0), codes.shape[0] - covariates.shape[1], directions)


def _joint(codes: np.ndarray, covariates: np.ndarray, record: np.ndarray, shares: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    root = np.ones(codes.shape[0]) if weights is None else np.sqrt(weights)
    basis = np.linalg.qr(root[:, None] * covariates)[0]
    columns = root[:, None] * codes
    columns = columns - basis @ (basis.T @ columns)
    columns = columns[:, record] / np.linalg.norm(columns, axis=0)[record]
    joint = np.sqrt(shares)[:, None] * (columns.T @ columns) * np.sqrt(shares)
    joint[np.diag_indices(record.size)] = 1.0
    return joint


def _dense(codes: np.ndarray, covariates: np.ndarray, record: np.ndarray, shares: np.ndarray, weights: np.ndarray | None = None) -> float:
    sign, value = np.linalg.slogdet(_joint(codes, covariates, record, shares, weights))
    assert sign > 0.0
    return -0.5 * float(value)


def _rounding(codes: np.ndarray, covariates: np.ndarray, record: np.ndarray, shares: np.ndarray) -> float:
    """The most that correlations off by half a unit of the tables move T: tr[J^-1 dJ] / 2."""
    root = np.sqrt(shares)
    moves = np.abs(np.linalg.inv(_joint(codes, covariates, record, shares))) * root[:, None] * root
    return 0.25 * piece_sweeps._UNIT * float(np.sum(moves) - np.trace(moves))


def _term(links: CohortLinks, shares: np.ndarray, weights: np.ndarray | None = None) -> LinkedEffects:
    return linked_effects.linked_effects(links, shares, weights, EXACT)


def _covariates(people: int) -> np.ndarray:
    """The intercept alone: the sweeps' tables are of the genotypes, whatever a model adjusts for."""
    return np.ones((people, 1))


@pytest.mark.parametrize("tied", [False, True])
def test_within_one_window_it_is_the_dense_determinant(tied: bool) -> None:
    codes, covariates = _codes(_records(400, 120, 1)), _covariates(400)
    record = np.sort(np.concatenate([np.arange(120), [4, 4, 90]])) if tied else np.arange(120)
    shares = np.random.default_rng(3).uniform(0.0, 0.95, record.size)
    shares[[1, 3]] = 1.0, 1.02
    found = _term(_links(codes, covariates, [120], record=record), shares).term
    assert abs(found - _dense(codes, covariates, record, shares)) < 1e-5 + _rounding(codes, covariates, record, shares) < 0.05


def test_the_tables_are_the_sweeps_own_and_made_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(piece_sweeps, "PIECE", 50)
    codes, covariates, record = _codes(_records(300, 130, 4)), _covariates(300), np.arange(130)
    source, pieces = Source(codes, [70, 60]), Pieces([np.arange(70), np.arange(70, 130)])
    tables = piece_sweeps.held_tables(source, pieces, record)
    assert [table.shape[0] for table in tables] == [50, 20, 50, 10] and np.diff(pieces.bounds).tolist() == [50, 20, 50, 10]
    linked = _joint(codes, covariates, record, np.ones(130))
    for table, first, last in zip(tables, pieces.bounds[:-1], pieces.bounds[1:]):
        np.testing.assert_allclose(table * piece_sweeps._UNIT, linked[first:last, first:last], rtol=0, atol=0.5001 * piece_sweeps._UNIT)
    assert all(again is table or again.base is table.base for again, table in zip(piece_sweeps.held_tables(source, pieces, record), tables))
    assert len(source.kept()) == 1


def _apart(people: int, windows: int, width: int, seed: int) -> np.ndarray:
    """Windows of records in LD, each free of the others but for chance."""
    return np.hstack([_records(people, width, seed + window) for window in range(windows)])


@pytest.mark.parametrize("held", [0, _COUNTED_TWICE])
@pytest.mark.parametrize("level", [0.03, 0.3, 0.7])
def test_records_of_different_windows_are_linked_by_chance(monkeypatch: pytest.MonkeyPatch, level: float, held: int) -> None:
    monkeypatch.setattr(piece_sweeps, "PIECE", 60)
    people, count = 2_000, 1_200
    codes, covariates = _codes(_apart(people, 20, 60, 20)), _covariates(people)
    shares = level * np.random.default_rng(5).uniform(0.5, 1.4, count)
    links = _links(codes, covariates, [480, 720], held)
    assert [table.shape for table in links.tables] == [(60, 60)] * 20 and links.free == people - 3
    found = _term(links, shares).term
    exact = _dense(codes, covariates, np.arange(count), shares)
    chance = float(shares.sum()) ** 2 / (4.0 * people)
    # A quarter of a nat, and a hundredth of what chance gives alone: how the logarithm itself varies between cohorts, and the theory's next order.
    assert abs(found - exact) < 0.25 + 0.01 * chance


@pytest.mark.parametrize("held", [0, _COUNTED_TWICE])
def test_more_effects_than_people(monkeypatch: pytest.MonkeyPatch, held: int) -> None:
    monkeypatch.setattr(piece_sweeps, "PIECE", 60)
    people, count = 300, 1_800
    codes, covariates, shares = _codes(_apart(people, 30, 60, 50)), _covariates(people), np.full(1_800, 0.7)
    found = _term(_links(codes, covariates, [count], held), shares).term
    exact = _dense(codes, covariates, np.arange(count), shares)
    np.testing.assert_allclose(found, exact, rtol=0.01)


@pytest.mark.parametrize("held", [0, _COUNTED_TWICE])
def test_a_trait_s_weights_change_what_chance_gives(monkeypatch: pytest.MonkeyPatch, held: int) -> None:
    monkeypatch.setattr(piece_sweeps, "PIECE", 60)
    people, count = 3_000, 900
    codes, covariates = _codes(_apart(people, 15, 60, 80)), _covariates(people)
    weights = np.exp(1.5 * np.random.default_rng(7).standard_normal(people))
    shares = np.full(count, 0.5)
    links = _links(codes, covariates, [count], held)
    exact = _dense(codes, covariates, np.arange(count), shares, weights)
    weighted, plain = (_term(links, shares, given).term for given in (weights, None))
    assert abs(plain - exact) > 10.0
    assert abs(weighted - exact) < 0.1 * abs(plain - exact)


@pytest.mark.parametrize("count", [1, 63, 64, 65, 300])
def test_the_elimination_is_the_determinant_and_counts_what_is_negative(count: int) -> None:
    generator = np.random.default_rng(count)
    table = np.rint(np.corrcoef(_records(500, count, 3).T).reshape(count, count) / piece_sweeps._UNIT).astype(np.int16)
    for wide in (0.5, 2.5):
        square = wide * generator.uniform(0.0, 1.0, count)
        joint = np.sqrt(0.8 * square)[:, None] * (table * piece_sweeps._UNIT) * np.sqrt(0.8 * square)
        joint[np.diag_indices(count)] = 1.0 - 0.2 * square
        value, negative = linked_effects._eliminated(linked_effects._filled(table, square, 0.8))
        np.testing.assert_allclose(value, np.linalg.slogdet(joint)[1], rtol=0, atol=1e-6)
        assert negative == np.count_nonzero(np.linalg.eigvalsh(joint) < 0.0)


def test_links_without_directions_are_those_with_none_in_each_block(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(piece_sweeps, "PIECE", 60)
    codes, covariates, shares = _codes(_apart(800, 5, 60, 20)), _covariates(800), np.full(300, 0.4)
    source, pieces = Source(codes, [120, 180]), Pieces([np.arange(120), np.arange(120, 300)])
    alone = linked_effects.cohort_links(source, pieces, np.arange(300), np.ones(300), 799)
    np.testing.assert_allclose(_term(alone, shares).term, _term(_links(codes, covariates, [120, 180], 0), shares).term, rtol=1e-9)


def test_records_without_a_variance_have_no_part() -> None:
    links, shares = _links(_codes(_records(400, 120, 1)), _covariates(400), [120]), np.zeros(120)
    assert abs(_term(links, shares).term) < 1e-6
    shares[7] = 0.4
    assert abs(_term(links, shares).term) < 1e-6


@pytest.mark.parametrize("together", [0.9, 1.1])
def test_two_members_that_each_want_the_effect_alone_are_a_saddle(together: float) -> None:
    """|J| = 1 - a_1^2 a_2^2 for two members on one record; below zero the bound rises where one of them takes the effect."""
    found = _term(_links(_codes(_records(400, 5, 1)), _covariates(400), [5], record=np.array([2, 2])), np.array([1.25, together / 1.25]))
    if together < 1.0:
        assert found.negative == 0
        np.testing.assert_allclose(found.term, -0.5 * np.log(1.0 - together), rtol=0, atol=1e-5)
    else:
        assert found.negative == 1 and np.isnan(found.term)


def test_directions_along_which_the_bound_rises_are_counted() -> None:
    codes, covariates = _codes(_records(400, 60, 1, linked=0.95)), _covariates(400)
    shares = np.full(60, 0.1)
    shares[[10, 11, 40, 41]] = 1.6
    found, values = _term(_links(codes, covariates, [60]), shares), np.linalg.eigvalsh(_joint(codes, covariates, np.arange(60), shares))
    assert found.negative == np.count_nonzero(values < 0.0) == 2 and np.isnan(found.term)


def test_with_normal_effects_the_bound_and_the_term_are_the_evidence() -> None:
    people, count, noise, prior = 400, 120, 0.7, 0.01
    codes, generator = _codes(_records(people, count, 2)), np.random.default_rng(4)
    records = (codes - codes.mean(axis=0)) / codes.std(axis=0)
    outcome = records @ (np.sqrt(prior) * generator.standard_normal(count)) + np.sqrt(noise) * generator.standard_normal(people)
    omega = np.sum(records**2, axis=0) / noise
    precision = records.T @ records / noise + np.eye(count) / prior
    mean, variance = np.linalg.solve(precision, records.T @ outcome / noise), 1.0 / (omega + 1.0 / prior)
    rest = outcome - records @ mean
    divergence = 0.5 * np.sum((mean**2 + variance) / prior - 1.0 - np.log(variance / prior))
    bound = -0.5 * people * np.log(2.0 * np.pi * noise) - 0.5 * (rest @ rest / noise + omega @ variance) - divergence
    covariance = noise * np.eye(people) + prior * records @ records.T
    evidence = -0.5 * (people * np.log(2.0 * np.pi) + np.linalg.slogdet(covariance)[1] + outcome @ np.linalg.solve(covariance, outcome))
    covariates, shares = np.ones((people, 1)), variance * omega
    found = _term(_links(codes, covariates, [count]), shares).term
    assert evidence - bound > 5.0
    assert abs(bound + found - evidence) < 1e-5 + _rounding(codes, covariates, np.arange(count), shares) < 0.05


@pytest.mark.parametrize("blocks", [[240], [100, 140]])
def test_the_directions_carry_ld_from_window_to_window(monkeypatch: pytest.MonkeyPatch, blocks: list[int]) -> None:
    """Every window shares two directions of the people with all others, in one block or in two."""
    monkeypatch.setattr(piece_sweeps, "PIECE", 20)
    people, count, generator = 1_500, 240, np.random.default_rng(9)
    shared = generator.standard_normal((people, 2)) @ generator.standard_normal((2, count))
    codes, covariates = _codes(_records(people, count, 6) + 0.7 * shared), _covariates(people)
    shares = np.random.default_rng(5).uniform(0.0, 0.8, count)
    exact = _dense(codes, covariates, np.arange(count), shares)
    found, alone = (_term(_links(codes, covariates, blocks, held), shares) for held in (30, 0))
    assert abs(alone.term - exact) > 5.0
    assert abs(found.term - exact) < 0.1 * abs(alone.term - exact)


def test_a_direction_between_windows_is_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two copies of a record in different windows, each with a^2 above one: no window by itself shows the saddle."""
    monkeypatch.setattr(piece_sweeps, "PIECE", 20)
    records, covariates, shares = _records(1_500, 40, 6, linked=0.3), _covariates(1_500), np.full(40, 0.01)
    records[:, 30] = records[:, 5] + 0.05 * records[:, 30]
    shares[[5, 30]] = 1.3
    for held, negative in ((40, 1), (0, 0)):
        found = _term(_links(_codes(records), covariates, [40], held), shares)
        assert found.negative == negative and np.isnan(found.term) == bool(negative)
