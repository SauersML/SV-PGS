"""The two predictors of ``benchmarks.haplotype_effects``: the copying model against whole tables, and what each of them can tell and the other can't."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from benchmarks.haplotype_effects import alleles_at_repeats, by_haplotypes, by_records, copied, explained


def from_whole_tables(typed, hidden, seen, change, slot, weight, error):
    records, donors = typed.shape
    fits = np.where(typed == seen[:, None], 1 - error, error)
    ahead, back = np.empty((records, donors)), np.ones((records, donors))
    ahead[0] = fits[0] / fits[0].sum()
    for m in range(1, records):
        ahead[m] = fits[m] * ((1 - change[m]) * ahead[m - 1] + change[m] / donors)
        ahead[m] /= ahead[m].sum()
    for m in range(records - 1, 0, -1):
        after = fits[m] * back[m]
        back[m - 1] = (1 - change[m]) * after / after.mean() + change[m]
    held = ahead * back
    held /= held.sum(axis=1, keepdims=True)
    low, high = np.maximum(slot - 1, 0), np.minimum(slot, records - 1)
    return (hidden * (held[low] + weight[:, None] * (held[high] - held[low]))).sum(axis=1)


def test_copied_is_the_model():
    rng = np.random.default_rng(1)
    for records in (1, 2, 7, 30):
        typed, hidden, seen = (rng.integers(0, 2, size, dtype=np.uint8) for size in ((records, 40), (12, 40), records))
        change = np.concatenate([[0.0], rng.uniform(0.001, 0.4, records - 1)])
        slot = np.sort(rng.integers(0, records + 1, 12))
        weight = np.where((slot == 0) | (slot == records), 0.0, rng.random(12))
        dose = np.empty(12, dtype=np.float32)
        copied(typed, hidden, seen, change, np.searchsorted(slot, np.arange(records + 2)).astype(np.int64), weight, 1e-3, dose)
        np.testing.assert_allclose(dose, from_whole_tables(typed, hidden, seen, change, slot, weight, 1e-3), atol=2e-5)


def test_what_each_can_tell():
    """A variant on one of eight old haplotypes that no sum of records marks is told by the copying model alone; one that is a sum of records, by both."""
    rng = np.random.default_rng(2)
    old = np.array([[a, b, a ^ b] for a in (0, 1) for b in (0, 1)], dtype=np.uint8).T  # third row: no linear score of the first two tells it
    drawn = rng.integers(0, 4, 1_200)
    noise = rng.integers(0, 2, (6, 1_200), dtype=np.uint8)
    typed, hidden = np.vstack([old[:2, drawn], noise]), np.vstack([old[2, drawn], old[0, drawn]])
    typed_cm, hidden_cm = np.concatenate([[0.0, 1e-5], 1.0 + np.arange(6)]), np.array([0.5e-5, 0.6e-5])
    groups, fold = np.repeat(rng.integers(0, 3, 600), 2), np.repeat(np.arange(600) % 5, 2)
    linear, copying = np.zeros((11, 2, 1_200)), np.zeros((1, 2, 1_200))
    with ThreadPoolExecutor(2) as pool:
        for one in range(5):
            teach, learn = np.flatnonzero(fold != one), np.flatnonzero(fold == one)
            linear[:, :, learn] = by_records(typed, hidden, groups, teach, learn, pool)
            copying[0][:, learn] = by_haplotypes(typed, typed_cm, hidden, hidden_cm, teach, learn, 3e4, pool)
    truth = np.array([[row[groups == group].mean() for group in range(3)] for row in hidden.astype(float)])
    truth = hidden - truth[:, groups]
    assert abs(explained(truth[0], linear[:, 0], groups, fold)) < 0.03
    assert explained(truth[0], copying[:, 0], groups, fold) > 0.97
    assert explained(truth[0], np.concatenate([linear[:, 0], copying[:, 0]]), groups, fold) > 0.97
    assert explained(truth[1], linear[:, 1], groups, fold) > 0.99


def test_alleles_are_counted_by_repeat():
    """Two repeats that overlap are one place; a SNV in it isn't counted, and a record beside it isn't in it."""
    starts, ends = np.array([500, 100, 150]), np.array([520, 160, 200])
    first, last = np.array([110, 155, 199, 200, 505, 90]), np.array([111, 158, 230, 201, 506, 100])
    changes = np.array([True, True, True, True, False, True])
    assert alleles_at_repeats(starts, ends, first, last, changes).tolist() == [3, 3, 3, 0, 0, 0]
