"""benchmarks/estimated_genotypes.py: the estimates are as good as they say, and right on average."""
from __future__ import annotations

import numpy as np
import pytest

from benchmarks import estimated_genotypes as estimates


def _people(records: int, people: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    group = rng.integers(0, 2, people)
    frequency = rng.uniform(0.1, 0.9, (records, 2))[:, group]
    return (127 * (rng.random((2, records, people)) < frequency).sum(axis=0)).astype(np.uint8), group


@pytest.mark.parametrize("r2", [0.3, 0.8])
def test_a_dosage_has_its_quality_and_is_right_on_average_in_every_group(r2: float) -> None:
    codes, group = _people(6, 40_000)
    dosages = estimates.read_with_errors(codes, np.array([r2] * 5 + [1.0]), group, False)
    guesses = estimates.read_with_errors(codes, np.array([r2] * 5 + [1.0]), group, True)
    np.testing.assert_array_equal(dosages[5], codes[5])
    assert set(np.unique(guesses)) == {0, 127, 254}
    np.testing.assert_allclose(estimates.agreement(dosages, codes, group)[:5], r2, atol=0.03)
    true, found, guessed = (estimates.within(values[:5].astype(float), group) for values in (codes, dosages, guesses))
    np.testing.assert_allclose((true * found).sum(axis=1) / np.square(found).sum(axis=1), 1.0, atol=0.03)
    np.testing.assert_allclose((true * guessed).sum(axis=1) / np.square(guessed).sum(axis=1), np.sqrt(r2), atol=0.03)
    for name in (0, 1):  # and no group is pulled towards the other
        np.testing.assert_allclose(dosages[:, group == name].mean(axis=1), codes[:, group == name].mean(axis=1), atol=1.5)


def test_a_haplotype_is_imputed_from_those_it_looks_like() -> None:
    """Two families of haplotypes that switch once: between typed records everyone gets the alleles of the family copied there."""
    rng = np.random.default_rng(4)
    family, records = rng.integers(0, 2, (2, 60)).astype(np.uint8), np.arange(60)
    family[1, ::3] = 1 - family[0, ::3]
    member, switched = np.arange(40) % 2, np.arange(40) % 4 > 1
    haplotypes = np.where((records >= 30) & switched[:, None], family[1 - member], family[member])
    typed = np.arange(0, 60, 3)
    found = estimates.imputed_haplotypes(haplotypes, 0.0001 * records, typed)
    np.testing.assert_array_equal(found[:, typed], haplotypes[:, typed])
    away = np.abs(records - 28.5) > 3
    np.testing.assert_allclose(found[:, away], haplotypes[:, away], atol=0.05)
    assert found.min() >= 0.0 and found.max() <= 1.0 + 1e-6


def test_haplotypes_that_hardly_recombine_are_imputed_with_numbers() -> None:
    haplotypes = np.random.default_rng(6).integers(0, 2, (50, 900)).astype(np.uint8)
    found = estimates.imputed_haplotypes(haplotypes, 1e-7 * np.arange(900), np.arange(0, 900, 3))
    assert np.isfinite(found).all() and found.min() >= 0.0 and found.max() <= 1.0 + 1e-6


def test_the_parts_of_a_right_score_have_slopes_of_one() -> None:
    """The second part's score is twice too large."""
    rng = np.random.default_rng(5)
    parts = rng.standard_normal((5_000, 2))
    score = parts * [1.0, 2.0]
    values = np.column_stack([parts.sum(axis=1), parts, score.sum(axis=1), score, score.sum(axis=1), score])
    np.testing.assert_allclose(estimates.pooled(values.T @ values, 2, 1), [[1.0, 0.5], [1.0, 2.0]], atol=1e-9)
