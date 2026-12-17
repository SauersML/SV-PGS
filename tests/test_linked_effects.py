"""The term for linked effects against the dense determinant over all pairs of members, and against the evidence where that is known."""
from collections.abc import Iterator

import numpy as np
import pytest

from sv_pgs import linked_effects, piece_sweeps
from sv_pgs.code_products import CodeBlockTile
from sv_pgs.dual_solve import DualTileSource
from sv_pgs.linked_effects import LinkedEffects
from sv_pgs.piece_sweeps import Pieces
from sv_pgs.shared_covariates import Adjusted
from sv_pgs.shared_codes import SharedCodes

EXACT = 1e-6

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


def _term(
    codes: np.ndarray, blocks: list[int], shares: np.ndarray, weights: np.ndarray | None = None, record: np.ndarray | None = None, covariates: np.ndarray | None = None,
    people: int | None = None,
) -> LinkedEffects:
    """The term of members on the ``record`` each, for a trait of so many of the ``people`` that adjusts for the intercept and its ``covariates``."""
    source, record = Source(codes, blocks), np.arange(codes.shape[1]) if record is None else record
    pieces = Pieces([np.flatnonzero((record >= start) & (record < stop)) for start, stop in source.block_bounds])
    tables = piece_sweeps.held_tables(source, pieces, record)
    adjusted = Adjusted.alone(np.ones((codes.shape[0], 1)) if covariates is None else np.column_stack([np.ones(codes.shape[0]), covariates]))
    spanned = linked_effects.spanned_parts(source, adjusted.directions)[record]
    return linked_effects.linked_effects(tables, pieces, shares, spanned, (codes.shape[0] if people is None else people) - adjusted.own.shape[1], weights, EXACT)


def _basis(covariates: np.ndarray) -> np.ndarray:
    left, sizes, _right = np.linalg.svd(np.column_stack([np.ones(covariates.shape[0]), covariates]), full_matrices=False)
    return left[:, sizes > 1e-9 * sizes[0]]


def _joint(codes: np.ndarray, record: np.ndarray, shares: np.ndarray, weights: np.ndarray | None = None, covariates: np.ndarray | None = None) -> np.ndarray:
    weights = np.ones(codes.shape[0]) if weights is None else weights
    columns = np.sqrt(weights)[:, None] * (codes - np.average(codes, axis=0, weights=weights))
    if covariates is not None:
        basis = _basis(covariates)
        columns = columns - basis @ (basis.T @ columns)
    columns = columns[:, record] / np.linalg.norm(columns, axis=0)[record]
    joint = np.sqrt(shares)[:, None] * (columns.T @ columns) * np.sqrt(shares)
    joint[np.diag_indices(record.size)] = 1.0
    return joint


def _dense(codes: np.ndarray, record: np.ndarray, shares: np.ndarray, weights: np.ndarray | None = None, covariates: np.ndarray | None = None) -> float:
    sign, value = np.linalg.slogdet(_joint(codes, record, shares, weights, covariates))
    assert sign > 0.0
    return -0.5 * float(value)


def _rounding(codes: np.ndarray, record: np.ndarray, shares: np.ndarray) -> float:
    """The most that correlations off by half a unit of the tables move T: tr[J^-1 dJ] / 2."""
    root = np.sqrt(shares)
    moves = np.abs(np.linalg.inv(_joint(codes, record, shares))) * root[:, None] * root
    return 0.25 * piece_sweeps._UNIT * float(np.sum(moves) - np.trace(moves))


@pytest.mark.parametrize("tied", [False, True])
def test_within_one_piece_it_is_the_dense_determinant(tied: bool) -> None:
    codes = _codes(_records(400, 120, 1))
    record = np.sort(np.concatenate([np.arange(120), [4, 4, 90]])) if tied else np.arange(120)
    shares = np.random.default_rng(3).uniform(0.0, 0.95, record.size)
    shares[[1, 3]] = 1.0, 1.02
    found = _term(codes, [120], shares, record=record)
    assert abs(found.term - _dense(codes, record, shares)) < 1e-5 + _rounding(codes, record, shares) < 0.05
    np.testing.assert_allclose(found.inverse, np.diag(np.linalg.inv(_joint(codes, record, shares))), rtol=2e-3)
    assert found.negative == 0 and found.pivots.shape == (1,) and 0.0 < found.pivots[0] <= 1.0


def test_the_tables_are_the_sweeps_own_and_made_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(piece_sweeps, "PIECE", 50)
    codes, record = _codes(_records(300, 130, 4)), np.arange(130)
    source, pieces = Source(codes, [70, 60]), Pieces([np.arange(70), np.arange(70, 130)])
    calls, made_of = [], piece_sweeps.crosses
    monkeypatch.setattr(piece_sweeps, "crosses", lambda *arguments: (calls.append(1), made_of(*arguments))[1])
    table_of = piece_sweeps.held_tables(source, pieces, record)
    tables = [table_of(piece) for piece in range(4)]
    assert [table.shape[0] for table in tables] == [50, 20, 50, 10] and np.diff(pieces.bounds).tolist() == [50, 20, 50, 10]
    linked = _joint(codes, record, np.ones(130))
    for table, first, last in zip(tables, pieces.bounds[:-1], pieces.bounds[1:]):
        np.testing.assert_allclose(table * piece_sweeps._UNIT, linked[first:last, first:last], rtol=0, atol=0.5001 * piece_sweeps._UNIT)
    again = piece_sweeps.held_tables(source, pieces, record)
    for piece, table in enumerate(tables):
        np.testing.assert_array_equal(again(piece), table)
    assert len(source.kept()) == 1 and len(calls) == 4


def _ancestries(people: int, count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Records in LD whose carriers differ between ancestries, and where each person lies among these."""
    generator = np.random.default_rng(seed)
    place = generator.standard_normal((people, 2))
    return _codes(0.7 * _records(people, count, seed) + place @ generator.normal(0.0, 0.5, (2, count))), place


def test_a_trait_that_adjusts_for_ancestry_has_no_links_by_it() -> None:
    """The tables have them, for all traits. The last record is ancestry itself, and nothing of it is left."""
    codes, place = _ancestries(400, 120, 1)
    codes[:, -1] = _codes(place[:, 0])
    place[:, 0] = codes[:, -1]
    shares = np.random.default_rng(3).uniform(0.0, 0.95, 120)
    shares[-1] = 0.0
    found, exact = _term(codes, [120], shares, covariates=place), _dense(codes[:, :-1], np.arange(119), shares[:-1], covariates=place)
    assert _term(codes, [120], shares).term > exact + 1.0
    assert abs(found.term - exact) < 0.01
    np.testing.assert_allclose(found.inverse[:-1], np.diag(np.linalg.inv(_joint(codes[:, :-1], np.arange(119), shares[:-1], covariates=place))), rtol=2e-3)


@pytest.mark.parametrize("who", ["one population", "half of everybody"])
def test_a_trait_of_some_people_has_no_links_by_the_ancestry_of_all(who: str) -> None:
    """The tables are of two populations that differ more than the people of either do. The term is that of the trait's own people, wherever they are from."""
    people, count, generator = 40_000, 120, np.random.default_rng(8)
    population, within = np.arange(people) % 2, 0.3 * generator.standard_normal(people)
    place = np.column_stack([population, within])
    codes = _codes(0.7 * _records(people, count, 9) + place @ generator.normal(0.0, 0.8, (2, count)))
    own, shares = population == 1 if who == "one population" else generator.random(people) < 0.5, generator.uniform(0.0, 0.95, count)
    exact = _dense(codes[own], np.arange(count), shares, covariates=place[own])
    plain, found = _term(codes, [count], shares, people=int(own.sum())), _term(codes, [count], shares, covariates=place, people=int(own.sum()))
    assert plain.term > exact + 1.0
    assert abs(found.term - exact) < 0.1 * (plain.term - exact)


def _apart(people: int, groups: int, width: int, seed: int) -> np.ndarray:
    """Groups of records in LD, each free of the others but for chance."""
    return np.hstack([_records(people, width, seed + group) for group in range(groups)])


@pytest.mark.parametrize("level", [0.03, 0.3, 0.7])
def test_records_of_different_pieces_are_linked_by_chance(monkeypatch: pytest.MonkeyPatch, level: float) -> None:
    monkeypatch.setattr(piece_sweeps, "PIECE", 60)
    people, count = 2_000, 1_200
    codes = _codes(_apart(people, 20, 60, 20))
    shares = level * np.random.default_rng(5).uniform(0.5, 1.4, count)
    found = _term(codes, [480, 720], shares)
    exact = _dense(codes, np.arange(count), shares)
    chance = float(shares.sum()) ** 2 / (4.0 * people)
    # A quarter of a nat, and a hundredth of what chance gives alone: how the logarithm itself varies between cohorts, and the theory's next order.
    assert found.pivots.shape == (20,) and abs(found.term - exact) < 0.25 + 0.01 * chance


def test_more_effects_than_people(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(piece_sweeps, "PIECE", 60)
    people, count = 300, 1_800
    codes, shares = _codes(_apart(people, 30, 60, 50)), np.full(count, 0.7)
    np.testing.assert_allclose(_term(codes, [count], shares).term, _dense(codes, np.arange(count), shares), rtol=0.01)


def test_a_trait_s_weights_change_what_chance_gives(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(piece_sweeps, "PIECE", 60)
    people, count = 3_000, 900
    codes = _codes(_apart(people, 15, 60, 80))
    weights = np.exp(1.5 * np.random.default_rng(7).standard_normal(people))
    shares = np.full(count, 0.5)
    exact = _dense(codes, np.arange(count), shares, weights)
    weighted, plain = (_term(codes, [count], shares, given).term for given in (weights, None))
    assert abs(plain - exact) > 10.0
    assert abs(weighted - exact) < 0.1 * abs(plain - exact)


@pytest.mark.parametrize("weighted", [False, True])
def test_the_inverse_s_diagonal_is_the_term_s_slope(monkeypatch: pytest.MonkeyPatch, weighted: bool) -> None:
    """Pieces in LD and enough effects that the chance links between them move every s_P."""
    monkeypatch.setattr(piece_sweeps, "PIECE", 60)
    people, count, step, generator = 800, 600, 0.01, np.random.default_rng(12)

    def quotient(direction: np.ndarray, step: float) -> float:
        above, below = (_term(codes, [count], shares * np.exp(way * step * direction), weights).term for way in (1.0, -1.0))
        return (above - below) / (2.0 * step)

    codes, shares = _codes(_apart(people, 10, 60, 90)), generator.uniform(0.1, 1.0, count)
    weights = np.exp(generator.standard_normal(people)) if weighted else None
    slope = 0.5 * (_term(codes, [count], shares, weights).inverse - 1.0)
    for direction in generator.standard_normal((3, count)):
        # The quotients are off by a multiple of step^2, which two of them tell.
        limit = (4.0 * quotient(direction, 0.5 * step) - quotient(direction, step)) / 3.0
        assert abs(limit - slope @ direction) < 2e-3 * np.linalg.norm(slope)


@pytest.mark.parametrize("count", [1, 63, 64, 65, 300])
def test_the_elimination_gives_the_determinant_the_inverse_and_what_is_negative(count: int) -> None:
    generator = np.random.default_rng(count)
    table = np.rint(np.corrcoef(_records(500, count, 3).T).reshape(count, count) / piece_sweeps._UNIT).astype(np.int16)
    for wide in (0.5, 2.5):
        square = wide * generator.uniform(0.0, 1.0, count)
        joint = np.sqrt(0.8 * square)[:, None] * (table * piece_sweeps._UNIT) * np.sqrt(0.8 * square)
        joint[np.diag_indices(count)] = 1.0 - 0.2 * square
        value, least, negative, diagonal = linked_effects._inverted(linked_effects._filled(table, square, np.zeros((count, 0), dtype=np.float32), 0.8))
        rounding, inverse = count * np.finfo(np.float32).eps * np.linalg.cond(joint), np.linalg.inv(joint)
        np.testing.assert_allclose(value, np.linalg.slogdet(joint)[1], rtol=0, atol=rounding)
        np.testing.assert_allclose(diagonal, np.diag(inverse), rtol=0, atol=rounding * np.linalg.norm(inverse, 2))
        assert negative == np.count_nonzero(np.linalg.eigvalsh(joint) < 0.0) and (least <= 0.0) == (negative > 0)


def test_records_without_a_variance_have_no_part() -> None:
    codes, shares = _codes(_records(400, 120, 1)), np.zeros(120)
    assert abs(_term(codes, [120], shares).term) < 1e-6
    shares[7] = 0.4
    assert abs(_term(codes, [120], shares).term) < 1e-6


@pytest.mark.parametrize("together", [0.9, 1.1])
def test_two_members_that_each_want_the_effect_alone_are_a_saddle(together: float) -> None:
    """|J| = 1 - a_1^2 a_2^2 for two members on one record; below zero the bound rises where one of them takes the effect."""
    found = _term(_codes(_records(400, 5, 1)), [5], np.array([1.25, together / 1.25]), record=np.array([2, 2]))
    if together < 1.0:
        assert found.negative == 0
        np.testing.assert_allclose(found.term, -0.5 * np.log(1.0 - together), rtol=0, atol=1e-5)
    else:
        assert found.negative == 1 and np.isnan(found.term) and np.isnan(found.inverse).all() and found.pivots[0] < 0.0


def test_directions_along_which_the_bound_rises_are_counted() -> None:
    codes = _codes(_records(400, 60, 1, linked=0.95))
    shares = np.full(60, 0.1)
    shares[[10, 11, 40, 41]] = 1.6
    found, values = _term(codes, [60], shares), np.linalg.eigvalsh(_joint(codes, np.arange(60), shares))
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
    shares = variance * omega
    found = _term(codes, [count], shares).term
    assert evidence - bound > 5.0
    assert abs(bound + found - evidence) < 1e-5 + _rounding(codes, np.arange(count), shares) < 0.05


def test_a_share_that_is_not_a_number_ends_without_a_term() -> None:
    shares = np.full(120, 0.3)
    shares[7] = np.nan
    assert np.isnan(_term(_codes(_records(400, 120, 1)), [120], shares).term)
