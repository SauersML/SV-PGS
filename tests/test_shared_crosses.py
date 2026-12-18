import numba
import numpy as np
import pytest

from sv_pgs.piece_sweeps import shares_of
from sv_pgs.shared_crosses import DIGIT, WHOLE, Crosses, crosses, products_between, without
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
        by_share, values = shares / DIGIT, here.astype(np.float64)
        assert count == shares.sum() / DIGIT
        centred = values - (values @ by_share / count)[:, None]
        apart = found - count**2 * ((centred * by_share) @ centred.T / count)
        # Each person's rounding is below one, where a code of 127 is their share, times how far the other record's code is from its mean.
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
    """Of all kinds on both sides, some records in both groups. With shares, each person's rounding of the others' line is below one code."""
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
    apart = found - left @ (right * (shares / DIGIT)).T
    assert np.max(np.abs(apart) / np.maximum(np.sqrt(np.square(left).sum(axis=1)), 1.0)[:, None]) < 5.0
    workers = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        np.testing.assert_array_equal(products_between(rows, others, shares), found)
    finally:
        numba.set_num_threads(workers)


def test_imputed_codes_at_the_weights_of_a_disease_leave_no_direction_below_none() -> None:
    """A tenth of all codes lie between whole genotypes. A line is off by less than a share's one part, by chance: with a mean share of 700 that is 1e-5 of a correlation, and over 1,300 records some 3e-4."""
    codes, rng = _cohort(0.1, True), np.random.default_rng(12)
    chance = 1.0 / (1.0 + np.exp(5.2 - 1.17 * rng.standard_normal(codes.shape[1])))
    weights = chance * (1.0 - chance)
    values = codes.astype(np.float64)
    centred = values - (values @ weights / weights.sum())[:, None]
    exact, found = (own / np.sqrt(np.outer(np.diag(own), np.diag(own))) for own in ((centred * weights) @ centred.T, covariances(crosses(_both(codes)[1], shares_of(weights)))))
    assert np.abs(found - exact).max() < 0.01
    assert np.linalg.eigvalsh(found).min() > -0.001


@pytest.mark.parametrize("exceptions", [0.0, 0.9])
def test_records_of_one_kind_alone_have_their_products_too(exceptions: float) -> None:
    codes = _cohort(exceptions, True)
    np.testing.assert_array_equal(covariances(crosses(_both(codes)[1])), of_codes(codes))


@pytest.mark.parametrize("exceptions", [0.0, 0.9])
def test_people_who_nearly_all_count_in_full_stay_within_32_bits(exceptions: float) -> None:
    """A block of them comes within two parts in a hundred of what these hold, so a worker who takes several blocks carries over between them. The products are the whole genotypes' own."""
    codes, workers = _cohort(exceptions, False), numba.get_num_threads()
    rows, whole, shares = _both(codes)[1], codes.astype(np.int64), (WHOLE - np.arange(codes.shape[1]) % 2).astype(np.int32)
    exact, sides = (whole * shares) @ whole.T, (np.arange(0, VARIANTS, 2), np.arange(1, VARIANTS, 2))
    try:
        numba.set_num_threads(1)
        own, across = crosses(rows, shares), products_between(*(SharedRows(rows.packed, rows.place[side], rows.means[side], rows.scales[side]) for side in sides), shares)
    finally:
        numba.set_num_threads(workers)
    np.testing.assert_array_equal(own.half * DIGIT, exact[np.tril_indices(VARIANTS)])
    np.testing.assert_array_equal(own.lines * DIGIT, whole @ shares)
    np.testing.assert_array_equal(across * DIGIT, exact[np.ix_(*sides)])


@pytest.mark.parametrize("turned", [False, True])
def test_records_of_few_people_who_weigh_little_go_together_only_as_their_codes_do(turned: bool) -> None:
    """In a disease of one in a hundred most people weigh far less than the largest weight. Two rare records that share nobody have no more to do with each other in the table than in truth. The
    products of whole genotypes are exact for the people's shares, so no direction has less than no variance. ``turned``: with 127 as the commonest code."""
    rng = np.random.default_rng(8)
    codes, few = _cohort(0.0, True).astype(np.int64), np.arange(0, VARIANTS, 3)
    codes[few] = -127
    for record in few:
        codes[record, rng.choice(codes.shape[1], rng.choice([3, 4, 6, 10, 20, 40]), replace=False)] = 0
    codes = (-codes if turned else codes).astype(np.int8)
    chance = 1.0 / (1.0 + np.exp(5.2 - 1.17 * rng.standard_normal(codes.shape[1])))
    weights = chance * (1.0 - chance)
    shares = shares_of(weights)
    assert shares.min() > 0

    def correlations(covariance: np.ndarray) -> np.ndarray:
        own = np.diag(covariance)
        root = np.where(own > 0.0, 1.0 / np.sqrt(np.where(own > 0.0, own, 1.0)), 0.0)
        return covariance * np.outer(root, root)

    values = codes.astype(np.float64)
    centred = values - (values @ weights / weights.sum())[:, None]
    # A record that nobody varies in has no variance at all, where these sums leave the rounding of its mean.
    centred[(codes == codes[:, :1]).all(axis=1)] = 0.0
    exact, rows = correlations((centred * weights) @ centred.T), _both(codes)[1]
    carriers = (codes[few] == 0).astype(np.int64)
    alone, among_few = carriers @ carriers.T == 0, np.ix_(few, few)
    own, whole = crosses(rows, shares), codes.astype(np.int64)
    assert np.isin(whole, [-127, 0, 127]).all()
    np.testing.assert_array_equal(own.half * DIGIT, ((whole * shares) @ whole.T)[np.tril_indices(VARIANTS)])
    np.testing.assert_array_equal(own.sums, own.lines)
    found = correlations(covariances(own))
    assert np.abs(found - exact)[among_few][alone].max() < 0.01
    # Also where they do share people, whatever these weigh.
    assert np.abs(found - exact).max() < 0.01
    assert np.linalg.eigvalsh(found[among_few]).min() > -0.001
    # A covariance is a difference of numbers of up to 1e13 here, of which 64 bits leave .001, and the least variance is above 1e7: 1e-10 an entry, 1e-7 for all of 1,300 records.
    assert np.linalg.eigvalsh(found).min() > -1e-6
    # The same across a border.
    left, right = (SharedRows(rows.packed, rows.place[own], rows.means[own], rows.scales[own]) for own in (few[::2], few[1::2]))
    np.testing.assert_array_equal(products_between(left, right, shares) * DIGIT, whole[few[::2]] @ (whole[few[1::2]] * shares).T)
