"""The term for linked effects against the dense determinant over all pairs of members, and against the evidence where that is known."""
from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs import linked_effects
from sv_pgs.linked_effects import cohort_links
from sv_pgs.thin_factors import CohortDirections

EXACT = 1e-6


def _records(people: int, count: int, seed: int, linked: float = 0.9) -> np.ndarray:
    """Records in LD that falls along them."""
    generator = np.random.default_rng(seed)
    values = generator.standard_normal((people, count))
    for record in range(1, count):
        values[:, record] = linked * values[:, record - 1] + np.sqrt(1.0 - linked**2) * values[:, record]
    return values


def _links(records: np.ndarray, covariates: np.ndarray, blocks: list[int], held: int = 5) -> linked_effects.CohortLinks:
    """The cohort's links, with ``held`` directions in each block, all blocks on one chromosome."""
    edges = np.concatenate([[0], np.cumsum(blocks)])
    assert edges[-1] == records.shape[1]
    tiles = [(int(a), int(b), SimpleNamespace(columns=lambda local, a=a: records[:, a + np.asarray(local)])) for a, b in zip(edges[:-1], edges[1:])]
    source = SimpleNamespace(array_module=np, sample_count=records.shape[0], blocks=lambda: iter(tiles))
    basis = np.linalg.qr(covariates)[0]
    columns = records - basis @ (basis.T @ records)
    parts = [columns[:, a:b] for a, b in zip(edges[:-1], edges[1:])]
    people = [np.linalg.svd(part, full_matrices=False)[0][:, :held] for part in parts]
    joined = np.hstack(people)
    directions = CohortDirections(tuple((part.T @ own).astype(np.float32) for part, own in zip(parts, people)), ((tuple(range(len(parts))), joined.T @ joined),))
    return cohort_links(source, covariates, directions)


def _dense(records: np.ndarray, covariates: np.ndarray, record: np.ndarray, shares: np.ndarray, weights: np.ndarray | None = None) -> float:
    root = np.ones(records.shape[0]) if weights is None else np.sqrt(weights)
    basis = np.linalg.qr(root[:, None] * covariates)[0]
    columns = root[:, None] * records
    columns = columns - basis @ (basis.T @ columns)
    columns = columns[:, record] / np.linalg.norm(columns, axis=0)[record]
    linked = columns.T @ columns
    np.fill_diagonal(linked, 0.0)
    sign, value = np.linalg.slogdet(np.eye(record.size) + np.sqrt(shares)[:, None] * linked * np.sqrt(shares))
    assert sign > 0.0
    return -0.5 * float(value)


def _covariates(people: int) -> np.ndarray:
    return np.column_stack([np.ones(people), np.random.default_rng(8).standard_normal((people, 2))])


@pytest.mark.parametrize("tied", [False, True])
def test_within_one_window_it_is_the_dense_determinant(tied: bool) -> None:
    records, covariates = _records(400, 120, 1), _covariates(400)
    record = np.sort(np.concatenate([np.arange(120), [4, 4, 90]])) if tied else np.arange(120)
    shares = np.random.default_rng(3).uniform(0.0, 0.95, record.size)
    shares[[1, 3]] = 1.0, 1.02
    found = linked_effects.linked_effects(_links(records, covariates, [120]), record, shares, None, EXACT)
    np.testing.assert_allclose(found.term, _dense(records, covariates, record, shares), rtol=0, atol=1e-4)
    np.testing.assert_allclose(found.windows.sum(), found.term, rtol=0, atol=1e-9)


def _apart(people: int, windows: int, width: int, seed: int) -> np.ndarray:
    """Windows of records in LD, each free of the others but for chance."""
    return np.hstack([_records(people, width, seed + window) for window in range(windows)])


@pytest.mark.parametrize("level", [0.03, 0.3, 0.7])
def test_records_of_different_windows_are_linked_by_chance(monkeypatch: pytest.MonkeyPatch, level: float) -> None:
    monkeypatch.setattr(linked_effects, "WINDOW", 60)
    people, count = 2_000, 1_200
    records, covariates = _apart(people, 20, 60, 20), _covariates(people)
    shares = level * np.random.default_rng(5).uniform(0.5, 1.4, count)
    links = _links(records, covariates, [480, 720])
    assert [table.shape for table in links.tables] == [(60, 60)] * 20 and links.free == people - 3
    found = linked_effects.linked_effects(links, np.arange(count), shares, None, EXACT).term
    exact = _dense(records, covariates, np.arange(count), shares)
    chance = float(shares.sum()) ** 2 / (4.0 * people)
    # A quarter of a nat, and a hundredth of what chance gives alone: how the logarithm itself varies between cohorts, and the theory's next order.
    assert abs(found - exact) < 0.25 + 0.01 * chance


def test_more_effects_than_people(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(linked_effects, "WINDOW", 60)
    people, count = 300, 1_800
    records, covariates, shares = _apart(people, 30, 60, 50), _covariates(people), np.full(1_800, 0.7)
    links = _links(records, covariates, [count])
    found = linked_effects.linked_effects(links, np.arange(count), shares, None, EXACT).term
    exact = _dense(records, covariates, np.arange(count), shares)
    np.testing.assert_allclose(found, exact, rtol=0.01)


def test_a_trait_s_weights_change_what_chance_gives(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(linked_effects, "WINDOW", 60)
    people, count = 3_000, 900
    records, covariates = _apart(people, 15, 60, 80), _covariates(people)
    weights = np.exp(1.5 * np.random.default_rng(7).standard_normal(people))
    shares = np.full(count, 0.5)
    links = _links(records, covariates, [count])
    exact = _dense(records, covariates, np.arange(count), shares, weights)
    weighted, plain = (linked_effects.linked_effects(links, np.arange(count), shares, given, EXACT).term for given in (weights, None))
    assert abs(plain - exact) > 10.0
    assert abs(weighted - exact) < 0.1 * abs(plain - exact)


@pytest.mark.parametrize("count", [1, 63, 64, 65, 300])
def test_the_elimination_is_the_determinant_and_counts_what_is_negative(count: int) -> None:
    generator = np.random.default_rng(count)
    table = np.corrcoef(_records(500, count, 3).T).reshape(count, count).astype(np.float32)
    for wide in (0.5, 2.5):
        square = wide * generator.uniform(0.0, 1.0, count)
        joint = np.sqrt(0.8 * square)[:, None] * table.astype(np.float64) * np.sqrt(0.8 * square)
        joint[np.diag_indices(count)] = 1.0 - 0.2 * square
        value, negative = linked_effects._eliminated(linked_effects._filled(table, square, 0.8))
        np.testing.assert_allclose(value, np.linalg.slogdet(joint)[1], rtol=0, atol=1e-6)
        assert negative == np.count_nonzero(np.linalg.eigvalsh(joint) < 0.0)


def test_records_without_a_variance_have_no_part() -> None:
    records, covariates = _records(400, 120, 1), _covariates(400)
    links, shares = _links(records, covariates, [120]), np.zeros(120)
    assert linked_effects.linked_effects(links, np.arange(120), shares, None, EXACT).term == 0.0
    shares[7] = 0.4
    assert abs(linked_effects.linked_effects(links, np.arange(120), shares, None, EXACT).term) < 1e-6


@pytest.mark.parametrize("together", [0.9, 1.1])
def test_two_members_that_each_want_the_effect_alone_are_a_saddle(together: float) -> None:
    """|J| = 1 - a_1^2 a_2^2 for two members on one record; below zero the bound rises where one of them takes the effect."""
    records, covariates = _records(400, 5, 1), _covariates(400)
    found = linked_effects.linked_effects(_links(records, covariates, [5]), np.array([2, 2]), np.array([1.25, together / 1.25]), None, EXACT)
    if together < 1.0:
        assert found.negative == 0
        np.testing.assert_allclose(found.term, -0.5 * np.log(1.0 - together), rtol=1e-9)
    else:
        assert found.negative == 1 and np.isnan(found.term)


def test_directions_along_which_the_bound_rises_are_counted() -> None:
    records, covariates = _records(400, 60, 1, linked=0.95), _covariates(400)
    shares = np.full(60, 0.1)
    shares[[10, 11, 40, 41]] = 1.6
    found = linked_effects.linked_effects(_links(records, covariates, [60]), np.arange(60), shares, None, EXACT)
    basis = np.linalg.qr(covariates)[0]
    columns = records - basis @ (basis.T @ records)
    linked = np.corrcoef(columns.T) - np.eye(60)
    values = np.linalg.eigvalsh(np.eye(60) + np.sqrt(shares)[:, None] * linked * np.sqrt(shares))
    assert found.negative == np.count_nonzero(values < 0.0) == 2 and np.isnan(found.term)


def test_with_normal_effects_the_bound_and_the_term_are_the_evidence() -> None:
    people, count, noise, prior = 400, 120, 0.7, 0.01
    records, generator = _records(people, count, 2), np.random.default_rng(4)
    records -= records.mean(axis=0)
    outcome = records @ (np.sqrt(prior) * generator.standard_normal(count)) + np.sqrt(noise) * generator.standard_normal(people)
    omega = np.sum(records**2, axis=0) / noise
    precision = records.T @ records / noise + np.eye(count) / prior
    mean, variance = np.linalg.solve(precision, records.T @ outcome / noise), 1.0 / (omega + 1.0 / prior)
    rest = outcome - records @ mean
    divergence = 0.5 * np.sum((mean**2 + variance) / prior - 1.0 - np.log(variance / prior))
    bound = -0.5 * people * np.log(2.0 * np.pi * noise) - 0.5 * (rest @ rest / noise + omega @ variance) - divergence
    covariance = noise * np.eye(people) + prior * records @ records.T
    evidence = -0.5 * (people * np.log(2.0 * np.pi) + np.linalg.slogdet(covariance)[1] + outcome @ np.linalg.solve(covariance, outcome))
    found = linked_effects.linked_effects(_links(records, np.ones((people, 1)), [count]), np.arange(count), variance * omega, None, EXACT).term
    assert evidence - bound > 5.0
    np.testing.assert_allclose(bound + found, evidence, rtol=0, atol=1e-3)


@pytest.mark.parametrize("blocks", [[240], [100, 140]])
def test_the_directions_carry_ld_from_window_to_window(monkeypatch: pytest.MonkeyPatch, blocks: list[int]) -> None:
    """Every window shares two directions of the people with all others, in one block or in two."""
    monkeypatch.setattr(linked_effects, "WINDOW", 20)
    people, count, generator = 1_500, 240, np.random.default_rng(9)
    shared = generator.standard_normal((people, 2)) @ generator.standard_normal((2, count))
    records, covariates = _records(people, count, 6) + 0.7 * shared, _covariates(people)
    shares = np.random.default_rng(5).uniform(0.0, 0.8, count)
    exact = _dense(records, covariates, np.arange(count), shares)
    found, alone = (linked_effects.linked_effects(_links(records, covariates, blocks, held), np.arange(count), shares, None, EXACT) for held in (30, 0))
    np.testing.assert_allclose(found.windows.sum(), found.term, rtol=0, atol=1e-9)
    assert abs(alone.term - exact) > 5.0
    assert abs(found.term - exact) < 0.1 * abs(alone.term - exact)


def test_a_direction_between_windows_is_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two copies of a record in different windows, each with a^2 above one: no window by itself shows the saddle."""
    monkeypatch.setattr(linked_effects, "WINDOW", 20)
    records, covariates, shares = _records(1_500, 40, 6, linked=0.3), _covariates(1_500), np.full(40, 0.01)
    records[:, 30] = records[:, 5] + 0.05 * records[:, 30]
    shares[[5, 30]] = 1.3
    for held, negative in ((40, 1), (0, 0)):
        found = linked_effects.linked_effects(_links(records, covariates, [40], held), np.arange(40), shares, None, EXACT)
        assert found.negative == negative and np.isnan(found.term) == bool(negative)
