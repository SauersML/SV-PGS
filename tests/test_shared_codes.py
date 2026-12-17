"""A store's codes held by what people share: every code comes back, however the records were put."""
import numba
import numpy as np
import pytest

from sv_pgs.shared_codes import GROUP, SharedCodes
from sv_pgs.shared_rows import stretch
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


def _codes(held):
    out = np.empty((held.records, held.people), np.int8)
    for record, row in enumerate(out):
        stretch(held.form, held.seat, record, 0, held.people, row)
    return out


def _same(one, other):
    assert len(one.form) == len(other.form)
    for mine, theirs in zip((*one.form, one.seat, one.sums, one.squares), (*other.form, other.seat, other.sums, other.squares)):
        np.testing.assert_array_equal(mine, theirs)


@pytest.mark.parametrize("imputed", [False, True])
@pytest.mark.parametrize("exceptions", [0.0, 0.02, 0.3])
def test_every_code_comes_back_whichever_groups_are_put_together(exceptions, imputed):
    codes = _cohort(exceptions, imputed).astype(np.int64)
    everybody, some = np.arange(codes.shape[1]), np.flatnonzero(np.random.default_rng(4).random(codes.shape[1]) < 0.7)
    for columns in (everybody, some):
        whole = _put(codes, columns, len(codes))
        np.testing.assert_array_equal(_codes(whole), codes[:, columns])
        np.testing.assert_array_equal(whole.sums, codes[:, columns].sum(axis=1))
        np.testing.assert_array_equal(whole.squares, (codes[:, columns] ** 2).sum(axis=1))
        _same(_put(codes, columns, GROUP, 2 * GROUP, len(codes)), whole)
        _same(_put(codes, columns, 2 * GROUP, len(codes)), whole)


@pytest.mark.parametrize("records, people", [(1, 1), (1, 3), (33, 1), (GROUP, 129), (GROUP + 1, 128)])
def test_records_of_any_kind_come_back(records, people):
    """Constant records of each code, whole genotypes of unrelated people, and dosages anywhere."""
    rng = np.random.default_rng(records + people)
    codes = np.where(rng.random((records, 1)) < 0.5, rng.integers(-127, 128, (records, people)), 127 * rng.integers(-1, 2, (records, people)))
    constant = rng.random(records) < 0.2
    codes[constant] = rng.integers(-127, 128, (constant.sum(), 1))
    np.testing.assert_array_equal(_codes(_put(codes, np.arange(people), records)), codes)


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
        held.form
    held.put(2 * GROUP, tile[:1], everybody)
    assert held.form[-1] == held.size
