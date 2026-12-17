"""``packed_codes``: the codes come back exactly, whole or a stretch at a time, from the smallest form, with their exact sums."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.packed_codes import GROUP, WARP, PackedCodes, Places, room, stretch

PEOPLE = 1_037
"""No multiple of 4 or 8."""


def _records(rng: np.random.Generator) -> np.ndarray:
    """Codes [records, PEOPLE]: calls of all frequencies, the same as imputed dosages, copy numbers, and records without a form of
    their own: fractions alone, one code for nearly everybody that is no whole genotype, and one code alone."""
    frequency = np.concatenate([[0.0005, 0.002, 0.01, 0.99], rng.uniform(0.02, 0.98, 36)])[:, None]
    calls = rng.binomial(2, frequency, (frequency.size, PEOPLE)) * 127
    imputed = np.where(rng.random(calls.shape) < 0.03, rng.integers(0, 255, calls.shape), calls)
    odd = np.stack([rng.integers(0, 255, PEOPLE), np.where(rng.random(PEOPLE) < 0.01, 40, 3), rng.integers(0, 6, PEOPLE) * 42, np.full(PEOPLE, 254)])
    return np.concatenate([calls, imputed, odd]).astype(np.uint8)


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
    signed = codes[order].astype(np.int64) - 127
    assert np.array_equal(form.signed(order), signed)
    wider = np.full((order.size, codes.shape[1] + 3), 9, dtype=np.int8)
    form.signed(order, wider)
    assert np.array_equal(wider[:, :-3], signed) and np.all(wider[:, -3:] == 9)
    people = codes.shape[1]
    most = np.array([np.bincount(row).max() for row in codes])
    sizes = np.stack([4 * (people - most), -(-people // 4) + 4 * np.sum(codes % 127 != 0, axis=1), np.full(most.size, people)])
    assert np.array_equal(form.kind, np.array([0, 2, 8])[sizes.argmin(axis=0)])
    assert set(form.kind.tolist()) == {0, 2, 8}
    named = np.diff(form.lists)[:, 0]
    assert np.array_equal(-(-people * form.kind.astype(np.int64) // 8) + 4 * named, sizes.min(axis=0))
    assert form.nbytes <= sizes.min(axis=0).sum() + 64 * most.size + 66 * most.size


def test_a_stretch_begins_and_ends_anywhere(packed: tuple[PackedCodes, np.ndarray]) -> None:
    form, codes = packed
    people = codes.shape[1]
    for start, stop in ((0, people), (0, 1), (3, 4), (5, 5), (6, 263), (256, 512), (801, people), (people - 1, people)):
        for record in range(codes.shape[0]):
            found = stretch(form.arrays, record, start, stop, np.empty(room(stop - start), dtype=np.int8))
            assert np.array_equal(found, codes[record, start:stop].astype(np.int64) - 127), (record, start, stop)


def test_a_card_s_form_holds_every_code(packed: tuple[PackedCodes, np.ndarray]) -> None:
    """Of records in any order and of all three kinds, the most frequent code a fraction among them. What was in the arrays before is gone."""
    form, codes = packed
    order = np.random.default_rng(3).permutation(codes.shape[0])
    signed, groups = codes[order].astype(np.int64) - 127, -(-codes.shape[1] // GROUP)
    others = signed % 127 != 0
    assert groups > 1 and set(form.kind.tolist()) == {0, 2, 8} and np.any((form.kind == 0) & (form.base % 127 != 0))
    out = Places(
        np.full(order.size + 1, 7), np.full((order.size, groups, WARP), 7, np.uint32), np.full((order.size, groups), 7, np.uint32), np.full(int(others.sum()), 7, np.int8))
    form.places(order, out)
    found = (out.words.view(np.uint8).reshape(order.size, -1, 1) >> np.arange(0, 8, 2) & 3).reshape(order.size, -1)[:, : codes.shape[1]]
    assert np.array_equal(found == 3, others) and np.array_equal(found[~others] * 127 - 127, signed[~others])
    assert np.array_equal(out.others, signed[others]) and np.array_equal(np.diff(out.first), others.sum(axis=1)) and out.first[0] == 0
    for group in range(groups):
        assert np.array_equal(out.ahead[:, group], others[:, : group * GROUP].sum(axis=1))


def test_the_sums_are_those_of_the_signed_codes(packed: tuple[PackedCodes, np.ndarray]) -> None:
    form, codes = packed
    signed = codes.astype(np.int64) - 127
    assert np.array_equal(form.sums, signed.sum(axis=1)) and np.array_equal(form.squares, (signed**2).sum(axis=1))
    assert np.array_equal(form.homozygotes, np.stack([(codes == 0).sum(axis=1), (codes == 254).sum(axis=1)], axis=1))
    assert np.array_equal(form.fractions, np.sum(codes % 127 != 0, axis=1))


def test_missing_codes_other_people_and_too_many_records_are_refused() -> None:
    form = PackedCodes(4, 3)
    tile = np.zeros((2, 5), dtype=np.uint8)
    for start, people in ((0, [0, 1]), (3, [0, 1, 2]), (0, [0, 1, 5])):
        with pytest.raises(ValueError, match="codes don't hold"):
            form.put(start, tile, np.array(people))
    tile[1, 4] = 255
    with pytest.raises(ValueError, match="record 3 has a code above 254"):
        form.put(2, tile, np.array([0, 1, 4]))
    form.put(2, tile, np.array([0, 1, 2]))  # nobody chosen has it
    with pytest.raises(ValueError, match="no row of 3 people"):
        form.signed(np.array([4]))
