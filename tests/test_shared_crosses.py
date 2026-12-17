import numba
import numpy as np
import pytest

from sv_pgs.shared_crosses import crosses
from tests.test_shared_rows import VARIANTS, _both, _cohort


@pytest.mark.parametrize("people", [3_000, 700])
@pytest.mark.parametrize("chosen", [1, 40, 900, VARIANTS])
def test_the_products_of_records_are_those_of_their_codes(people: int, chosen: int) -> None:
    """Some of the records are in runs, with people between whole genotypes, some in lists alone, and some are held as their codes."""
    codes = _cohort(0.02, True)[:, :people]
    codes[::7] = _cohort(0.6, True)[::7, :people]
    _dense, rows = _both(codes, np.sort(np.random.default_rng(4).choice(VARIANTS, chosen, replace=False)))
    form = rows.packed.arrays
    assert (form.line >= 0).any() and (form.seat >= 0).any() and ((form.line < 0) & (form.seat < 0)).any()
    whole = codes[rows.place].astype(np.int64)
    np.testing.assert_array_equal(crosses(rows), whole @ whole.T)
    some = np.random.default_rng(5).random(people) < 0.3
    np.testing.assert_array_equal(crosses(rows, some), whole[:, some] @ whole[:, some].T)
    workers = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        np.testing.assert_array_equal(crosses(rows), whole @ whole.T)
    finally:
        numba.set_num_threads(workers)


@pytest.mark.parametrize("exceptions", [0.0, 0.9])
def test_records_of_one_kind_alone_have_their_products_too(exceptions: float) -> None:
    codes = _cohort(exceptions, True)
    whole = codes.astype(np.int64)
    np.testing.assert_array_equal(crosses(_both(codes)[1]), whole @ whole.T)
