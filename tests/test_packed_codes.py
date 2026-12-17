"""``packed_codes``: the codes come back exactly, in the smallest form, and the products are those of the codes themselves."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.packed_codes import PackedCodes

PEOPLE = 1_037
"""No multiple of 4 or 8, and more than one span of a kernel's people."""


def _records(rng: np.random.Generator) -> np.ndarray:
    """Codes [records, PEOPLE]: calls of all frequencies, the same as imputed dosages, copy numbers, and records without a form of
    their own: fractions alone, and one code for nearly everybody that is no whole genotype."""
    frequency = np.concatenate([[0.0005, 0.002, 0.01, 0.99], rng.uniform(0.02, 0.98, 36)])[:, None]
    calls = rng.binomial(2, frequency, (frequency.size, PEOPLE)) * 127
    imputed = np.where(rng.random(calls.shape) < 0.03, rng.integers(0, 255, calls.shape), calls)
    odd = np.stack([rng.integers(0, 255, PEOPLE), np.where(rng.random(PEOPLE) < 0.01, 40, 3), rng.integers(0, 6, PEOPLE) * 42])
    codes = np.concatenate([calls, imputed, odd]).astype(np.uint8)
    return codes[codes.max(axis=1) > codes.min(axis=1)]


@pytest.fixture(scope="module")
def packed() -> tuple[PackedCodes, np.ndarray]:
    """Some people's codes, put in three tiles of which the last comes first, and the codes themselves."""
    rng = np.random.default_rng(4)
    codes = _records(rng)
    people = np.sort(rng.permutation(PEOPLE)[:811])
    form = PackedCodes(codes.shape[0], people.size)
    for start, stop in ((50, codes.shape[0]), (0, 1), (1, 50)):
        form.put(start, codes[start:stop], people)
    return form, codes[:, people]


def test_the_codes_come_back_from_the_smallest_form(packed: tuple[PackedCodes, np.ndarray]) -> None:
    form, codes = packed
    order = np.random.default_rng(1).permutation(codes.shape[0])
    assert np.array_equal(form.codes(order), codes[order])
    assert np.array_equal(form.codes(order, 127).view(np.int8), codes[order].astype(np.int64) - 127)
    people = codes.shape[1]
    most = np.array([np.bincount(row).max() for row in codes])
    sizes = np.stack([4 * (people - most), -(-people // 4) + 4 * np.sum(codes % 127 != 0, axis=1), np.full(most.size, people)])
    assert np.array_equal(form.kind, np.array([0, 2, 8])[sizes.argmin(axis=0)])
    assert set(form.kind.tolist()) == {0, 2, 8}
    named = np.diff(form.lists)[:, 0]
    assert np.array_equal(-(-people * form.kind.astype(np.int64) // 8) + 4 * named, sizes.min(axis=0))


@pytest.mark.parametrize("columns", [1, 3, 40])
@pytest.mark.parametrize("squared", [False, True])
def test_the_products_are_those_of_the_codes(packed: tuple[PackedCodes, np.ndarray], columns: int, squared: bool) -> None:
    form, codes = packed
    rng = np.random.default_rng(columns)
    records = np.sort(rng.permutation(np.flatnonzero(codes.max(axis=1) > codes.min(axis=1)))[:60])
    signed = codes[records].astype(np.float64) - 127.0
    means, scales = signed.mean(axis=1), signed.std(axis=1)
    x = ((signed - means[:, None]) / scales[:, None]).T
    rows = form.rows(records, means, scales)
    np.testing.assert_allclose(rows.columns(np.arange(records.size)[::-3]), x[:, ::-3], rtol=0, atol=1e-12)
    factor = x * x if squared else x
    left, right, image = rng.standard_normal((x.shape[0], columns)), rng.standard_normal((x.shape[1], columns)), np.ones((x.shape[0], columns))
    np.testing.assert_allclose(rows.back(left, squared), factor.T @ left, rtol=0, atol=1e-9)
    rows.accumulate(right, image, squared)
    np.testing.assert_allclose(image, 1.0 + factor @ right, rtol=0, atol=1e-9)


def test_other_people_or_too_many_records_are_refused() -> None:
    form = PackedCodes(4, 3)
    tile = np.zeros((2, 5), dtype=np.uint8)
    for start, people in ((0, [0, 1]), (3, [0, 1, 2]), (0, [0, 1, 5])):
        with pytest.raises(ValueError, match="codes don't hold"):
            form.put(start, tile, np.array(people))
