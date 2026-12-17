"""A store's codes held by what people share: every code comes back, however the records were put."""
import numba
import numpy as np
import pytest

from sv_pgs.shared_codes import GROUP, WARP, WORD, Places, SharedCodes, stretch
from tests.test_shared_rows import _cohort


def _put(codes, columns, *stops):
    """The signed ``codes`` of the people ``columns``, put up to each of ``stops`` in turn."""
    start, told = 0, []
    held = SharedCodes(codes.shape[0], columns.size, told.append)
    for stop in stops:
        held.put(start, (codes[start:stop] + 127).astype(np.uint8), columns)
        start = stop
    assert told[-1] == held.nbytes and max(told) == told[-1]
    return held


def _same(one, other):
    for mine, theirs in zip((*one.arrays, one.sums, one.squares, one.fractions), (*other.arrays, other.sums, other.squares, other.fractions)):
        np.testing.assert_array_equal(mine, theirs)


@pytest.mark.parametrize("imputed", [False, True])
@pytest.mark.parametrize("exceptions", [0.0, 0.02, 0.3])
def test_every_code_comes_back_whichever_groups_are_put_together(exceptions, imputed):
    codes = _cohort(exceptions, imputed).astype(np.int64)
    everybody, some = np.arange(codes.shape[1]), np.flatnonzero(np.random.default_rng(4).random(codes.shape[1]) < 0.7)
    for columns in (everybody, some):
        whole = _put(codes, columns, len(codes))
        np.testing.assert_array_equal(whole.signed(np.arange(len(codes))), codes[:, columns])
        np.testing.assert_array_equal(whole.sums, codes[:, columns].sum(axis=1))
        np.testing.assert_array_equal(whole.squares, (codes[:, columns] ** 2).sum(axis=1))
        np.testing.assert_array_equal(whole.fractions, (codes[:, columns] % 127 != 0).sum(axis=1))
        _same(_put(codes, columns, GROUP, 2 * GROUP, len(codes)), whole)
        _same(_put(codes, columns, 2 * GROUP, len(codes)), whole)


@pytest.mark.parametrize("records, people", [(1, 1), (1, 3), (33, 1), (GROUP, 129), (GROUP + 1, 128)])
def test_records_of_any_kind_come_back(records, people):
    """Constant records of each code, whole genotypes of unrelated people, and dosages anywhere."""
    rng = np.random.default_rng(records + people)
    codes = np.where(rng.random((records, 1)) < 0.5, rng.integers(-127, 128, (records, people)), 127 * rng.integers(-1, 2, (records, people)))
    constant = rng.random(records) < 0.2
    codes[constant] = rng.integers(-127, 128, (constant.sum(), 1))
    np.testing.assert_array_equal(_put(codes, np.arange(people), records).signed(np.arange(records)), codes)


@pytest.mark.parametrize("people, longest", [(200, 32), (900, 4), (3_000, 4)])
def test_a_run_is_halved_where_a_byte_can_t_say_which_row_a_person_has(people, longest):
    """The alleles of unrelated people, all common: 200 people have 200 rows at the most, and nearly every one of more has a row over 8 records alone."""
    codes = 127 * np.random.default_rng(6).integers(-1, 2, (GROUP + 40, people))
    held = _put(codes, np.arange(people), GROUP, len(codes))
    form = held.arrays
    assert np.sum(form.slot >= 0, axis=1).max() == longest and form.near.dtype == np.uint8
    assert np.diff(form.spot, axis=1).max() <= 256 and np.diff(form.first).min() >= 1
    np.testing.assert_array_equal(form.slot.reshape(-1)[form.seat], np.arange(len(codes)))
    np.testing.assert_array_equal(form.runs, [0, *np.cumsum([np.unique(form.seat[part] // 32).size for part in (slice(GROUP), slice(GROUP, None))])])
    np.testing.assert_array_equal(held.signed(np.arange(len(codes))), codes)


def test_only_some_runs_of_a_group_are_halved():
    """Relatives' records and strangers' by turns: the runs of the first stay whole, and every record is still found."""
    rng = np.random.default_rng(7)
    rows = 127 * rng.integers(-1, 2, (GROUP, 60))
    codes = rows[:, rng.integers(0, 60, 2_000)]
    codes[64:96] = 127 * rng.integers(-1, 2, (32, 2_000))
    held = SharedCodes.of(codes.astype(np.int8))
    lengths = np.sum(held.arrays.slot >= 0, axis=1)
    np.testing.assert_array_equal(lengths, [32, 32, *[4] * 8, *[32] * 13])
    np.testing.assert_array_equal(held.signed(np.arange(GROUP)), codes)


def test_no_record_takes_more_than_its_codes_and_each_the_least_by_its_counts():
    """Lists, runs and codes as they are: of a record that few carry, of a common one, and of one with fractions for many."""
    rng, people = np.random.default_rng(8), 4_000
    rows = 127 * rng.integers(-1, 2, (GROUP, 20))
    codes = rows[:, rng.integers(0, 20, people)]
    codes[::4] = np.where(rng.random((GROUP // 4, people)) < 0.005, 0, -127)
    codes[1::4] = np.where(rng.random((GROUP // 4, people)) < 0.5, rng.integers(-127, 128, (GROUP // 4, people)), codes[1::4])
    held = SharedCodes.of(codes.astype(np.int8))
    form, kinds = held.arrays, np.arange(GROUP) % 4
    np.testing.assert_array_equal(form.line >= 0, kinds == 1)
    np.testing.assert_array_equal(form.seat >= 0, kinds > 1)
    np.testing.assert_array_equal(form.in_run, kinds > 1)
    assert not form.counts[:, :, 1::4].any() and form.plain.shape == (GROUP // 4, people)
    np.testing.assert_array_equal(held.signed(np.arange(GROUP)), codes)
    assert SharedCodes.of(codes[1::4].astype(np.int8)).nbytes < 1.1 * people * GROUP / 4


def test_the_number_of_workers_changes_nothing():
    codes, workers = _cohort(0.02, True).astype(np.int64), numba.get_num_threads()
    many = _put(codes, np.arange(codes.shape[1]), len(codes))
    try:
        numba.set_num_threads(1)
        _same(_put(codes, np.arange(codes.shape[1]), len(codes)), many)
    finally:
        numba.set_num_threads(workers)


def test_only_the_next_whole_groups_of_people_with_codes_are_put():
    tile, everybody = np.zeros((2 * GROUP, 5), np.uint8), np.arange(5)
    held = SharedCodes(2 * GROUP + 1, 5)
    for start, rows, columns in ((GROUP, GROUP, everybody), (0, GROUP - 1, everybody), (0, GROUP, everybody[:4]), (0, GROUP, everybody[::-1]), (0, GROUP, everybody + 1)):
        with pytest.raises(ValueError):
            held.put(start, tile[:rows], columns)
    tile[7, 3] = 255
    with pytest.raises(ValueError, match="record 7 has a code above 254"):
        held.put(0, tile, everybody)
    tile[7, 3] = 0
    held.put(0, tile, everybody)
    with pytest.raises(ValueError, match="only 1024 of 1025"):
        held.arrays
    held.put(2 * GROUP, tile[:1], everybody)
    assert np.all(held.signed(np.array([3, 2 * GROUP]), np.empty((2, 9), np.int8))[:, :5] == -127)


def test_any_stretch_of_people_is_read():
    codes = _cohort(0.05, True)
    held = SharedCodes.of(codes)
    for record in (0, 5, GROUP - 1, GROUP, len(codes) - 1):
        for start, stop in ((0, 1), (1000, 1100), (1023, 2049), (2048, 3000), (17, 17)):
            np.testing.assert_array_equal(stretch(held.arrays, record, start, stop, np.empty(3000, np.int8)), codes[record, start:stop])


@pytest.mark.parametrize("people, start", [(1, 0), (700, 0), (1024, 0), (2_333, 0), (2_333, 512), (2_333, 1_536)])
def test_a_card_s_form_holds_every_code(people, start):
    """Of records in any order, in runs and in none, the commonest code a fraction among them, for all people or those from ``start`` on. What was in the arrays before is gone."""
    rng = np.random.default_rng(3)
    codes = _cohort(0.02, True)[:, :people]
    codes[5:40:7], codes[6] = 13, np.where(rng.random(people) < 0.01, 127, -100)
    held, order = SharedCodes.of(codes), rng.permutation(len(codes))
    signed, side, here = codes[order, start:].astype(np.int64), WARP * WORD, range(start, people)
    others, groups = signed % 127 != 0, -(-len(here) // side)
    np.testing.assert_array_equal(held.fractions_among(order, here), others.sum(axis=1))
    out = Places(
        np.concatenate([[0], np.cumsum(others.sum(axis=1))]), np.full((order.size, groups, WARP), 7, np.uint32), np.full((order.size, groups), 7, np.uint32), np.full(int(others.sum()), 7, np.int8),
    )
    held.places(order, out, here)
    found = (out.words[..., None] >> np.arange(0, 2 * WORD, 2, dtype=np.uint32) & 3).reshape(order.size, -1).astype(np.int64)[:, : len(here)]
    np.testing.assert_array_equal(found == 3, others)
    np.testing.assert_array_equal(found[~others] * 127 - 127, signed[~others])
    np.testing.assert_array_equal(out.others, signed[others])
    for group in range(groups):
        np.testing.assert_array_equal(out.ahead[:, group], others[:, : group * side].sum(axis=1))
