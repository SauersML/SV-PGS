
import numba
import numpy as np
import pytest

from sv_pgs import shared_rows
from sv_pgs.shared_codes import GROUP, SharedCodes
from sv_pgs.shared_rows import SharedRows, handed_over

VARIANTS, PEOPLE = 1_300, 3_000  # three groups of variants, the last one short, and three blocks of people


def _cohort(exceptions, imputed):
    """People who carry two of 40 haplotypes each, a third of the variants rare, and the share ``exceptions`` of all codes elsewhere:
    on other whole genotypes, or, where ``imputed``, up to half an allele beside their own."""
    rng = np.random.default_rng(3)
    haplotypes = rng.random((VARIANTS, 40)) < rng.uniform(0.05, 0.95, (VARIANTS, 1))
    codes = 127 * (haplotypes[:, rng.integers(0, 40, PEOPLE)].astype(np.int64) + haplotypes[:, rng.integers(0, 40, PEOPLE)]) - 127
    rare = rng.random(VARIANTS) < 1 / 3
    codes[rare] = np.where(rng.random((rare.sum(), PEOPLE)) < 0.003, 0, rng.choice([-127, 127], (rare.sum(), 1)))
    moved = rng.random(codes.shape) < exceptions
    codes[moved] = np.clip(codes[moved] + rng.integers(-63, 64, moved.sum()), -127, 127) if imputed else rng.choice([-127, 0, 127], moved.sum())
    return codes.astype(np.int8)


class _Dense:
    """The same products from the standardized genotypes themselves."""

    def __init__(self, codes, means, scales):
        self.genotypes = ((codes - means[:, None]) / scales[:, None]).T

    def back(self, left):
        return self.genotypes.T @ left

    def back_squared(self, weights):
        return (self.genotypes**2).T @ weights

    def accumulate(self, right, image):
        image += self.genotypes @ right

    def row_squares(self, weights):
        return self.genotypes**2 @ weights

    def columns(self, variants):
        return self.genotypes[:, variants]


def _both(codes, place=None):
    """The products of the records ``place`` of all that ``codes`` holds, from dense columns and from the form."""
    place = np.arange(len(codes)) if place is None else place
    means, scales = codes[place].mean(axis=1), codes[place].std(axis=1)
    scales = np.where(scales > 0, scales, 1.0)
    return _Dense(codes[place], means, scales), SharedRows(SharedCodes.of(codes), place, means, scales)


@pytest.mark.parametrize("imputed", [False, True])
@pytest.mark.parametrize("exceptions", [0.0, 0.002, 0.02, 0.05, 0.1, 0.3, 0.6])
def test_shared_rows_keep_every_code_and_multiply_as_the_codes_do(exceptions, imputed):
    codes, rng = _cohort(exceptions, imputed), np.random.default_rng(5)
    dense, shared = _both(codes)
    np.testing.assert_array_equal(shared.codes(np.arange(VARIANTS)), codes)
    some = rng.permutation(VARIANTS)[:7]
    np.testing.assert_array_equal(shared.columns(some), dense.columns(some))
    left, right = rng.standard_normal((PEOPLE, 87)), rng.standard_normal((VARIANTS, 87))
    image, other = np.ones((PEOPLE, 87)), np.ones((PEOPLE, 87))
    dense.accumulate(right, image)
    shared.accumulate(right, other)
    for expected, actual in (
        (dense.back(left), shared.back(left)), (dense.back_squared(left**2), shared.back_squared(left**2)), (image, other), (dense.row_squares(right[:, 0] ** 2), shared.row_squares(right[:, 0] ** 2)),
    ):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12 * np.abs(expected).max())


@pytest.mark.parametrize("place", [
    np.random.default_rng(7).permutation(VARIANTS)[:600],  # in another order, some of every group
    np.arange(300, 900)[np.random.default_rng(8).random(600) < 0.7],  # begins and ends within a group, with gaps
    np.arange(1_024, 1_030),  # few of the last group
])
def test_products_take_the_records_they_are_given_and_no_others(place):
    codes, rng = _cohort(0.02, True), np.random.default_rng(9)
    dense, shared = _both(codes, place)
    np.testing.assert_array_equal(shared.codes(np.arange(place.size)), codes[place])
    np.testing.assert_array_equal(shared.columns(np.arange(5)), dense.columns(np.arange(5)))
    left, right = rng.standard_normal((PEOPLE, 5)), rng.standard_normal((place.size, 5))
    image, other = np.zeros((PEOPLE, 5)), np.zeros((PEOPLE, 5))
    dense.accumulate(right, image)
    shared.accumulate(right, other)
    for expected, actual in (
        (dense.back(left), shared.back(left)), (dense.back_squared(left**2), shared.back_squared(left**2)), (image, other), (dense.row_squares(right[:, 0] ** 2), shared.row_squares(right[:, 0] ** 2)),
    ):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12 * np.abs(expected).max())


@pytest.mark.parametrize("exceptions, imputed", [(0.0, False), (0.02, True), (0.6, True)])
@pytest.mark.parametrize("columns", [1, 3, 11, 34, 70])
def test_each_column_has_a_power_of_its_own_and_the_bits_of_a_pass_alone(columns, exceptions, imputed):
    rng = np.random.default_rng(columns)
    codes = _cohort(exceptions, imputed)
    _, shared = _both(codes)
    left, chosen, powers = rng.standard_normal((PEOPLE, 5)), rng.integers(0, 5, columns), rng.integers(1, 5, columns)
    found, away = shared.back_powers(left, chosen, powers), codes.astype(np.int64) - np.round(shared.shift + shared.means).astype(np.int64)[:, None]
    for k, (column, power) in enumerate(zip(chosen, powers)):
        np.testing.assert_array_equal(found[:, k], shared.back_powers(left[:, [column]], [0], [power])[:, 0])
        raised = (away**power).astype(np.float64)
        np.testing.assert_allclose(found[:, k], raised @ left[:, column], rtol=0, atol=1e-12 * np.max(np.abs(raised) @ np.abs(left[:, column])))
    products, squares = shared.back_and_squared(left, 2)
    np.testing.assert_array_equal(products, shared.back(left))
    np.testing.assert_array_equal(squares, shared.back_squared(left[:, :2]))
    for wrong in ((np.append(chosen, 0), powers), (chosen + 5, powers), (chosen, 0 * powers), (chosen, powers + 4)):
        with pytest.raises(ValueError, match="a power from 1 to 4"):
            shared.back_powers(left, *wrong)


@pytest.mark.parametrize("exceptions, imputed", [(0.0, False), (0.02, True), (0.6, True)])
def test_sums_of_squares_keep_their_digits_for_rare_records_too(exceptions, imputed):
    """Nothing in such a sum cancels, so it is right to its own last digits, also where one person in 300 has a copy."""
    rng = np.random.default_rng(13)
    dense, shared = _both(_cohort(exceptions, imputed))
    weights, effects = rng.random((PEOPLE, 3)), rng.random(VARIANTS)
    np.testing.assert_allclose(shared.back_squared(weights), dense.back_squared(weights), rtol=3e-14, atol=0)
    np.testing.assert_allclose(shared.row_squares(effects), dense.row_squares(effects), rtol=3e-14, atol=0)


def test_people_in_several_stretches_are_added_in_one_order(monkeypatch):
    """More people than a task takes: the products are the dense ones, and neither the threads nor the columns beside one change a bit."""
    rng, workers = np.random.default_rng(12), numba.get_num_threads()
    haplotypes = rng.random((1_100, 40)) < 0.3
    codes = (127 * (haplotypes[:, rng.integers(0, 40, 17_000)].astype(np.int64) + haplotypes[:, rng.integers(0, 40, 17_000)]) - 127).astype(np.int8)
    dense, shared = _both(codes, np.arange(100, 1_050))
    left = rng.standard_normal((17_000, 70))
    found, expected = shared.back(left), dense.back(left)
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-12 * np.abs(expected).max())
    np.testing.assert_allclose(shared.back(left, left.sum(axis=0)), expected, rtol=0, atol=1e-12 * np.abs(expected).max())
    np.testing.assert_array_equal(shared.back(left[:, 65:67]), found[:, 65:67])
    right, image, two, dense_image = rng.standard_normal((950, 70)), np.zeros((17_000, 70)), np.zeros((17_000, 2)), np.zeros((17_000, 70))
    shared.accumulate(right, image)
    shared.accumulate(right[:, 65:67], two)
    dense.accumulate(right, dense_image)
    np.testing.assert_allclose(image, dense_image, rtol=0, atol=1e-12 * np.abs(dense_image).max())
    np.testing.assert_array_equal(two, image[:, 65:67])
    turns, again = SharedRows._turns, np.zeros((17_000, 70))

    def one_tile_a_turn(products, columns):  # as where the scratch has no room for more
        for part, stretches, wide, at in turns(products, columns):
            for tile in range(wide.shape[0]):
                yield part, stretches, wide[tile : tile + 1], at[tile : tile + 2] - at[tile]

    with monkeypatch.context() as patched:
        patched.setattr(SharedRows, "_turns", one_tile_a_turn)
        assert len(list(shared._turns(70))) == 2 * len({part.groups[0] for part, *_turn in turns(shared, 70)})
        shared.accumulate(right, again)
        np.testing.assert_array_equal(shared.back(left), found)
    np.testing.assert_array_equal(again, image)
    try:
        for threads in range(1, workers):
            numba.set_num_threads(threads)
            np.testing.assert_array_equal(shared.back(left), found)
    finally:
        numba.set_num_threads(workers)


def test_wide_products_go_in_turns_that_give_every_column_what_it_has_alone(monkeypatch):
    """With room for one group's sums, few groups and tiles go together: the sums keep to the room, all groups have their turn, and no bit depends on the
    columns beside one."""
    rng, columns = np.random.default_rng(14), 300
    dense, shared = _both(_cohort(0.02, True))
    room = max(PEOPLE, int(np.diff(shared._part.ahead[shared._part.start]).max()) + GROUP)
    monkeypatch.setattr(shared_rows, "_ROOM", room)
    left, right = rng.standard_normal((PEOPLE, columns)), rng.standard_normal((VARIANTS, columns))
    turns = list(shared._turns(columns))
    assert sum(part.groups.size for part, _stretches, wide, _at in turns if wide[0, 0] == 0) == shared._part.groups.size < len(turns)
    assert max(at[-1] for *_turn, at in turns) <= max(PEOPLE * columns, room * shared_rows._WIDTHS[0])
    assert len(list(shared._turns(3))) == shared._part.groups.size  # the same groups go together, whatever the number of columns
    back, image, expected, alone = shared.back(left), np.zeros((PEOPLE, columns)), np.zeros((PEOPLE, columns)), np.zeros((PEOPLE, 3))
    shared.accumulate(right, image)
    dense.accumulate(right, expected)
    shared.accumulate(right[:, 200:203], alone)
    np.testing.assert_allclose(back, dense.back(left), rtol=0, atol=1e-12 * np.abs(back).max())
    np.testing.assert_allclose(image, expected, rtol=0, atol=1e-12 * np.abs(expected).max())
    np.testing.assert_array_equal(shared.back(left[:, 200:203]), back[:, 200:203])
    np.testing.assert_array_equal(alone, image[:, 200:203])


def test_the_number_of_workers_changes_no_bit():
    codes, rng, workers = _cohort(0.02, True), np.random.default_rng(9), numba.get_num_threads()
    left, right = rng.standard_normal((PEOPLE, 23)), rng.standard_normal((VARIANTS, 23))

    def products():
        _, shared = _both(codes)
        image = np.zeros((PEOPLE, 23))
        shared.accumulate(right, image)
        single = np.zeros((PEOPLE, 23), dtype=np.float32)
        shared.accumulate(right, single)
        return shared.back(left), shared.back_squared(left**2), image, shared.row_squares(right[:, 0] ** 2), shared.back(left, kind=np.float32), single

    expected = products()
    try:
        numba.set_num_threads(1)
        for actual, value in zip(products(), expected):
            np.testing.assert_array_equal(actual, value)
    finally:
        numba.set_num_threads(workers)


@pytest.mark.parametrize("exceptions, imputed", [(0.0, False), (0.05, True), (0.6, True)])
def test_products_in_single_precision_are_those_in_double_to_its_digits(exceptions, imputed):
    rng, (_, shared) = np.random.default_rng(12), _both(_cohort(exceptions, imputed))
    left, right = rng.standard_normal((PEOPLE, 23)), rng.standard_normal((VARIANTS, 23))
    image, single = np.zeros((PEOPLE, 23)), np.zeros((PEOPLE, 23), dtype=np.float32)
    shared.accumulate(right, image)
    shared.accumulate(right, single)
    for expected, actual in ((shared.back(left), shared.back(left, kind=np.float32)), (image, single)):
        difference = np.abs(actual - expected).max() / np.abs(expected).max()
        assert 0.0 < difference < 1e-5


@pytest.mark.parametrize("kind", [np.float64, np.float32])
@pytest.mark.parametrize("others", [1, 3, 8, 15, 20, 63, 99])
def test_a_column_has_the_same_bits_alone_and_beside_others(others, kind):
    rng = np.random.default_rng(11)
    _, shared = _both(_cohort(0.05, True))
    left, right = rng.standard_normal((PEOPLE, 1 + others)), rng.standard_normal((VARIANTS, 1 + others))
    together, image = shared.back(left, kind=kind), np.zeros((PEOPLE, 1 + others), dtype=kind)
    shared.accumulate(right, image)
    for column in {0, others // 2, others}:
        alone = np.zeros((PEOPLE, 1), dtype=kind)
        shared.accumulate(right[:, [column]], alone)
        np.testing.assert_array_equal(shared.back(left[:, [column]], kind=kind)[:, 0], together[:, column])
        np.testing.assert_array_equal(alone[:, 0], image[:, column])


@pytest.mark.parametrize("exceptions, imputed", [(0.0, False), (0.05, True), (0.6, True)])
@pytest.mark.parametrize("leaves, enters", [(True, True), (True, False), (False, True)])
def test_one_pass_takes_the_steps_of_some_records_and_gives_the_products_of_others(exceptions, imputed, leaves, enters):
    """Two traits' columns, some of all that are there, each with its people's weights and with what its covariates explain. A column has the same bits alone and on one thread."""
    codes, rng = _cohort(exceptions, imputed), np.random.default_rng(21)
    order, means, scales, held = rng.permutation(VARIANTS), codes.mean(axis=1), codes.std(axis=1), SharedCodes.of(codes)
    scales[scales == 0.0] = 1.0  # some rare records are the same in everybody
    before, after = np.sort(order[:500]), np.sort(order[500:900])
    leaving, entering = (SharedRows(held, place, means[place], scales[place]) if there else None for place, there in ((before, leaves), (after, enters)))
    genotypes = ((codes - means[:, None]) / scales[:, None]).T
    people, which = rng.standard_normal((PEOPLE, 2, 4)).astype(np.float32), rng.integers(0, 2, 30)
    people[:, 1, 0] = rng.random(PEOPLE) < 0.7
    chosen, carried = np.sort(rng.permutation(30)[:23]), rng.standard_normal((PEOPLE, 30)).astype(np.float32)
    steps, along = rng.standard_normal((before.size if leaves else 0, 23)), rng.standard_normal((3, 23)).astype(np.float32)
    along *= leaves  # without steps there is nothing to take off

    wanted = carried.astype(np.float64)
    if leaves:
        wanted[:, chosen] -= people[:, which[chosen], 0] * (genotypes[:, before] @ steps)
        wanted[:, chosen] += np.einsum("nkc,ck->nk", people[:, which[chosen], 1:].astype(np.float64), along)

    def passed(columns):
        own = carried.copy()
        return own, handed_over(leaving, steps[:, columns], entering, own, chosen[columns], people, which, along[:, columns])

    moved, products = passed(np.arange(23))
    np.testing.assert_allclose(moved, wanted, atol=1e-5 * np.abs(wanted).max(), rtol=0.0)
    np.testing.assert_array_equal(moved[:, np.setdiff1d(np.arange(30), chosen)], carried[:, np.setdiff1d(np.arange(30), chosen)])
    assert products.shape == (after.size if enters else 0, 23)
    if enters:
        exact = genotypes[:, after].T @ moved[:, chosen].astype(np.float64)
        np.testing.assert_allclose(products, exact, atol=1e-5 * np.abs(exact).max(), rtol=0.0)
    for column in (0, 11, 22):
        alone, its = passed(np.array([column]))
        np.testing.assert_array_equal(alone[:, chosen[column]], moved[:, chosen[column]])
        np.testing.assert_array_equal(its[:, 0], products[:, column])
    workers = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        for actual, value in zip(passed(np.arange(23)), (moved, products)):
            np.testing.assert_array_equal(actual, value)
    finally:
        numba.set_num_threads(workers)
