"""The term for linked effects against the dense determinant, and against the evidence where that is known."""
from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs import window_rounds
from sv_pgs.linked_effects import linked_effects
from sv_pgs.window_rounds import cohort_windows

PEOPLE = 400


def _records(count: int, seed: int) -> np.ndarray:
    """Records in LD that falls along them, free of the mean."""
    generator = np.random.default_rng(seed)
    values = generator.standard_normal((PEOPLE, count))
    for record in range(1, count):
        values[:, record] = 0.9 * values[:, record - 1] + 0.436 * values[:, record]
    return values - values.mean(axis=0)


def _tile(columns: np.ndarray) -> SimpleNamespace:
    count = columns.shape[1]
    return SimpleNamespace(
        codes_of=lambda local: columns[:, np.asarray(local)].T, means=np.zeros(count), scales=np.ones(count), rmatmat=lambda left: columns.T @ left,
        weighted_column_squares=lambda weights: (columns * columns).T @ weights,
    )


def _windows(records: np.ndarray, blocks: list[int]):
    edges = np.concatenate([[0], np.cumsum(blocks)])
    tiles = [(int(a), int(b), _tile(records[:, a:b])) for a, b in zip(edges[:-1], edges[1:])]
    return cohort_windows(SimpleNamespace(blocks=lambda: iter(tiles)), np.ones((PEOPLE, 1)), [0])


def _dense(records: np.ndarray, record: np.ndarray, variance: np.ndarray, noise: float, blocks: list[int]) -> tuple[float, int]:
    columns = records[:, record]
    linked = columns.T @ columns / noise
    np.fill_diagonal(linked, 0.0)
    window = np.searchsorted(np.cumsum(blocks), record, side="right")
    linked[window[:, None] != window[None]] = 0.0
    values = np.linalg.eigvalsh(np.eye(record.size) + np.sqrt(variance)[:, None] * linked * np.sqrt(variance))
    return -0.5 * float(np.log(np.abs(values)).sum()), int(np.count_nonzero(values < 0.0))


@pytest.mark.parametrize("wide", [0.3, 0.999, 1.6, 6.0], ids=["narrow", "at the data's own", "some wider", "all wider"])
@pytest.mark.parametrize("tied", [False, True])
def test_the_term_is_the_dense_determinant_s(monkeypatch: pytest.MonkeyPatch, wide: float, tied: bool) -> None:
    monkeypatch.setattr(window_rounds, "_SHARED", 1e-9)
    blocks, noise, generator = [70, 50], 0.8, np.random.default_rng(3)
    records = _records(120, 1)
    record = np.sort(np.concatenate([np.arange(120), [4, 4, 90]])) if tied else np.arange(120)
    squares = np.sum(records**2, axis=0)
    variance = generator.uniform(0.2, 1.0, record.size) * wide * noise / squares[record]
    found = linked_effects(_windows(records, blocks), record, variance, squares, noise)
    term, negative = _dense(records, record, variance, noise, blocks)
    assert found.negative == negative
    assert (negative > 0) == (wide > 1.0)
    np.testing.assert_allclose(found.term, term, rtol=1e-5, atol=1e-4)


def test_records_without_a_variance_have_no_part() -> None:
    records = _records(120, 1)
    squares, variance = np.sum(records**2, axis=0), np.zeros(120)
    windows = _windows(records, [120])
    assert linked_effects(windows, np.arange(120), variance, squares, 1.0) == (0.0, 0)
    variance[7] = 0.4 / squares[7]
    term, negative = linked_effects(windows, np.arange(120), variance, squares, 1.0)
    assert negative == 0 and abs(term) < 1e-6


def test_with_normal_effects_the_bound_and_the_term_are_the_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(window_rounds, "_SHARED", 1e-9)
    count, noise, prior = 120, 0.7, 0.01
    records, generator = _records(count, 2), np.random.default_rng(4)
    outcome = records @ (np.sqrt(prior) * generator.standard_normal(count)) + np.sqrt(noise) * generator.standard_normal(PEOPLE)
    squares = np.sum(records**2, axis=0)
    precision = records.T @ records / noise + np.eye(count) / prior
    mean, variance = np.linalg.solve(precision, records.T @ outcome / noise), 1.0 / (squares / noise + 1.0 / prior)
    rest = outcome - records @ mean
    divergence = 0.5 * np.sum((mean**2 + variance) / prior - 1.0 - np.log(variance / prior))
    bound = -0.5 * PEOPLE * np.log(2.0 * np.pi * noise) - 0.5 / noise * (rest @ rest + squares @ variance) - divergence
    covariance = noise * np.eye(PEOPLE) + prior * records @ records.T
    evidence = -0.5 * (PEOPLE * np.log(2.0 * np.pi) + np.linalg.slogdet(covariance)[1] + outcome @ np.linalg.solve(covariance, outcome))
    found = linked_effects(_windows(records, [count]), np.arange(count), variance, squares, noise)
    assert evidence - bound > 5.0 and found.negative == 0
    np.testing.assert_allclose(bound + found.term, evidence, rtol=0, atol=1e-3)
