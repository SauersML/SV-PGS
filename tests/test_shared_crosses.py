import numba
import numpy as np
import pytest

from sv_pgs.shared_crosses import WHOLE, WIDE, Crosses, _side, _tasks, crosses, parts_bytes, products_between, without
from sv_pgs.shared_rows import SharedRows
from tests.test_shared_rows import VARIANTS, _both, _cohort


def covariances(own: Crosses) -> np.ndarray:
    """n S W S' - s s', which ``shared_crosses.covariance`` gives entry by entry."""
    count, later = own.sums.size, own.order[:, None] > own.order
    whole = np.zeros((count, count))
    whole[np.tril_indices(count)] = own.half
    sums = np.outer(own.sums, own.lines)
    return own.count * (whole + np.tril(whole, -1).T) - np.where(later, sums.T, sums)


def of_codes(codes: np.ndarray) -> np.ndarray:
    """n S S' - s s' of the codes S [records, people]."""
    whole = codes.astype(np.int64)
    return whole.shape[1] * (whole @ whole.T) - np.outer(whole.sum(axis=1), whole.sum(axis=1))


@pytest.mark.parametrize("people", [3_000, 700])
@pytest.mark.parametrize("chosen", [1, 40, 900, VARIANTS])
def test_the_covariances_of_records_are_those_of_their_codes(people: int, chosen: int) -> None:
    """Some of the records are in runs, with people between whole genotypes, some in lists alone, and some are held as their codes. Where people count by shares of their own, the lines are
    rounded: what that adds is as small as chance makes it and the same both ways, also where nobody's share is a 254th of the largest, half of what a code can say."""
    codes = _cohort(0.02, True)[:, :people]
    codes[::7] = _cohort(0.6, True)[::7, :people]
    _dense, rows = _both(codes, np.sort(np.random.default_rng(4).choice(VARIANTS, chosen, replace=False)))
    form = rows.packed.arrays
    assert (form.line >= 0).any() and (form.seat >= 0).any() and ((form.line < 0) & (form.seat < 0)).any()
    # A fit's forecast counts no less than the parts of such a product take.
    side, threads = _side(rows), numba.get_num_threads()
    columns = int((side.alone.size + WIDE * np.arange(1, side.slices + 1)).sum())
    assert np.dtype(np.int32).itemsize * _tasks(people, threads) * WIDE * columns <= parts_bytes(chosen, people, threads)
    here, rng = codes[rows.place], np.random.default_rng(5)
    some = rng.random(people) < 0.3
    for own, shares in ((here, None), (here[:, some], np.where(some, WHOLE, 0).astype(np.int32))):
        found = crosses(rows, shares)
        assert found.count == own.shape[1]
        np.testing.assert_array_equal(covariances(found), of_codes(own))
    # Everybody's less the others' are those of the rest alone, to the bit.
    for taken in (some, ~some):
        rest, alone = without(crosses(rows), crosses(rows, np.where(taken, WHOLE, 0).astype(np.int32))), crosses(rows, np.where(taken, 0, WHOLE).astype(np.int32))
        assert rest.count == alone.count
        for name in ("half", "sums", "lines"):
            np.testing.assert_array_equal(getattr(rest, name), getattr(alone, name))
    for largest in (1.0, 1.0 / 300.0):
        shares = np.rint(WHOLE * largest * rng.uniform(0.2, 1.0, people)).astype(np.int32)
        shares[0] = WHOLE
        found, count = covariances(own := crosses(rows, shares)), own.count
        by_share, values = shares / WHOLE, here.astype(np.float64)
        assert count == by_share.sum()
        centred = values - (values @ by_share / count)[:, None]
        apart = found - count**2 * ((centred * by_share) @ centred.T / count)
        # Each person's rounding is below one code, times how far the other record's code is from its mean.
        chance = count * np.sqrt(np.square(centred).sum(axis=1))
        assert np.max(np.abs(apart) / np.maximum(np.maximum.outer(chance, chance), 1.0)) < 5.0
        np.testing.assert_array_equal(found, found.T)
        workers = numba.get_num_threads()
        try:
            numba.set_num_threads(1)
            np.testing.assert_array_equal(covariances(crosses(rows, shares)), found)
        finally:
            numba.set_num_threads(workers)


@pytest.mark.parametrize("people", [3_000, 700])
@pytest.mark.parametrize("sizes", [(1, 40), (40, 1), (500, 300), (300, 500)])
def test_two_groups_of_records_have_the_products_of_their_codes(people: int, sizes: tuple[int, int]) -> None:
    """Of all kinds on both sides, some records in both groups. With shares, each person's rounding of a line, one record's or the other's, is below one code."""
    codes, rng = _cohort(0.02, True)[:, :people], np.random.default_rng(6)
    codes[::7] = _cohort(0.6, True)[::7, :people]
    rows, others = (_both(codes, np.sort(rng.choice(VARIANTS, size, replace=False)))[1] for size in sizes)
    others = SharedRows(rows.packed, others.place, others.means, others.scales)
    left, right = (codes[own.place].astype(np.int64) for own in (rows, others))
    some = np.where(rng.random(people) < 0.3, WHOLE, 0).astype(np.int32)
    np.testing.assert_array_equal(products_between(rows, others), left @ right.T)
    np.testing.assert_array_equal(products_between(rows, others, some), left[:, some > 0] @ right[:, some > 0].T)
    shares = np.rint(WHOLE * rng.uniform(0.01, 1.0, people)).astype(np.int32)
    found = products_between(rows, others, shares)
    apart = found - left @ (right * (shares / WHOLE)).T
    sizes = np.maximum.outer(*(np.sqrt(np.square(codes).sum(axis=1)) for codes in (left, right)))
    assert np.max(np.abs(apart) / np.maximum(sizes, 1.0)) < 5.0
    workers = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        np.testing.assert_array_equal(products_between(rows, others, shares), found)
    finally:
        numba.set_num_threads(workers)


@pytest.mark.parametrize("exceptions", [0.0, 0.9])
def test_records_of_one_kind_alone_have_their_products_too(exceptions: float) -> None:
    codes = _cohort(exceptions, True)
    np.testing.assert_array_equal(covariances(crosses(_both(codes)[1])), of_codes(codes))


@pytest.mark.parametrize("turned", [False, True])
def test_records_of_few_people_who_weigh_little_go_together_only_as_their_codes_do(turned: bool) -> None:
    """In a disease of one in a hundred most people weigh far less than the largest weight. What rounding does to the commonest code, the same for all records, must not tie two of them that share nobody: a table with
    such ties has directions of less than no variance, along which chains run off. Beside the rare records in lists alone are common ones in runs; ``turned``: with 127 as the rare ones' commonest code."""
    rng = np.random.default_rng(8)
    codes = _cohort(0.0, True).astype(np.int64)
    codes[::3] = -127
    for record in range(0, VARIANTS, 3):
        codes[record, rng.choice(codes.shape[1], rng.choice([3, 4, 6, 10, 20, 40]), replace=False)] = 0
    codes = (-codes if turned else codes).astype(np.int8)
    chance = 1.0 / (1.0 + np.exp(5.2 - 1.17 * rng.standard_normal(codes.shape[1])))
    weights = chance * (1.0 - chance)
    shares = np.rint(WHOLE * weights / weights.max()).astype(np.int32)
    _dense, rows = _both(codes)
    form = rows.packed.arrays
    away = (codes != form.base[:VARIANTS, None]).sum(axis=1)
    few, common = np.flatnonzero((form.line[:VARIANTS] < 0) & (form.seat[:VARIANTS] < 0) & (away > 0) & (away <= 40)), np.flatnonzero(away > 300)
    assert few.size > 200 and (form.seat[common] >= 0).any()
    by_share, values = shares / WHOLE, codes.astype(np.float64)
    centred = values - (values @ by_share / by_share.sum())[:, None]
    exact, found = (centred * by_share) @ centred.T, covariances(own := crosses(rows, shares)) / own.count
    scaled = np.sqrt(np.outer(np.diag(exact), np.diag(exact)))
    # A product of two lists is rounded once, by half at the most.
    assert np.all(np.abs(found - exact)[np.ix_(few, few)] <= 0.5 + 1e-6)
    assert np.linalg.eigvalsh(found[np.ix_(few, few)] / scaled[np.ix_(few, few)]).min() > -0.01
    for others in (few, common):
        here = np.ix_(common, others)
        assert np.max(np.abs(found - exact)[here] / scaled[here]) < 0.02
