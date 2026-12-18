"""A store's codes held by what people share: every code comes back, however the records were put."""
import numba
import numpy as np
import pytest

from sv_pgs.shared_codes import GROUP, PART, PEOPLE, SharedCodes, stretch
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


def test_the_number_of_workers_changes_nothing():
    codes, workers = _cohort(0.02, True).astype(np.int64), numba.get_num_threads()
    many = _put(codes, np.arange(codes.shape[1]), len(codes))
    try:
        numba.set_num_threads(1)
        _same(_put(codes, np.arange(codes.shape[1]), len(codes)), many)
    finally:
        numba.set_num_threads(workers)


def test_any_stretch_of_people_is_read():
    codes = _cohort(0.05, True)
    held = SharedCodes.of(codes)
    for record in (0, 5, GROUP - 1, GROUP, len(codes) - 1):
        for start, stop in ((0, 1), (1000, 1100), (1023, 2049), (2048, 3000), (17, 17)):
            np.testing.assert_array_equal(stretch(held.arrays, record, start, stop, np.empty(3000, np.int8)), codes[record, start:stop])


@pytest.mark.parametrize("people, start", [(1, 0), (700, 0), (1024, 0), (2_333, 0), (2_333, 1_024), (2_333, 2_048)])
def test_a_card_s_form_holds_every_code(people, start):
    """Of records in runs and in none, the commonest code a fraction among them, for all people or those from ``start`` on."""
    rng = np.random.default_rng(3)
    codes = _cohort(0.02, True)[:, :people]
    codes[5:40:7], codes[6] = 13, np.where(rng.random(people) < 0.01, 127, -100)
    held = SharedCodes.of(codes)
    here = range(start, people)
    for group, own in enumerate((slice(GROUP), slice(GROUP, len(codes)))):
        piece, made, block = held.piece(group, here), np.full((GROUP, len(here)), 99), np.arange(len(here)) // PEOPLE
        number, commonest, line = piece.alone.T
        made[number] = commonest[:, None]
        made[number[line >= 0]] = piece.plain[line[line >= 0]]
        for near, spot, records, (rows, tables, *edges) in zip(piece.near, piece.spot, piece.slot, piece.heads):
            parts = piece.split[rows + piece.rows[spot[block] + near].astype(np.int64)].astype(np.int64)
            for part, edge in enumerate(edges):
                eight = records[part * PART : (part + 1) * PART]
                made[eight[eight >= 0]] = piece.table[tables + edge + parts[:, part]][:, eight >= 0].T
        entry = np.repeat(np.arange(piece.counts.size), piece.counts.ravel())
        made[entry % GROUP, entry // GROUP * PEOPLE + piece.person] = piece.code
        np.testing.assert_array_equal(piece.begin, np.concatenate([[0], np.cumsum(piece.counts.sum(axis=1, dtype=np.int64))]))
        np.testing.assert_array_equal(made[: len(codes[own])], codes[own, start:])
