"""Tied members keep their own sites: the grouped solve plus conditioning equals the dense member posterior."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.tie_members import MemberSplit, TieGroups, group_sites, member_moments


def _problem(seed: int):
    generator = np.random.default_rng(seed)
    samples, groups = 60, 5
    reduced = generator.standard_normal((samples, groups))
    # Members: group 0 alone, group 1 a copy pair, group 2 a triple with one negated copy, groups 3 and 4 alone.
    group = np.array([0, 1, 1, 2, 2, 2, 3, 4])
    sign = np.array([1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0])
    members = reduced[:, group] * sign[None, :]
    precision = generator.uniform(0.5, 4.0, group.shape[0])
    shift = generator.normal(0.0, 1.0, group.shape[0])
    target = generator.standard_normal(samples)
    return reduced, members, group, sign, precision, shift, target


def _posterior(design, precision, shift, target):
    matrix = design.T @ design + np.diag(precision)
    covariance = np.linalg.inv(matrix)
    return covariance @ (design.T @ target + shift), covariance


def _split_sites():
    """The problem's sites, and the hard ones: a flat member, nearly flat ones, and a negative one that stays proper."""
    _reduced, _members, _group, _sign, precision, shift, _target = _problem(3)
    for changes in ({}, {1: 0.0}, {3: 0.0}, {2: 1e-13}, {3: -1e-14, 1: 1e-9}, {4: -0.05}):
        sites = precision.copy()
        sites[list(changes)] = list(changes.values())
        yield sites, shift


@pytest.mark.parametrize("sites, shift", _split_sites())
def test_the_grouped_solve_and_conditioning_give_the_dense_member_posterior(sites, shift):
    reduced, members, group, sign, _precision, _shift, target = _problem(3)
    ties = TieGroups(kept=np.unique(group, return_index=True)[1], group=group, sign=sign)
    dense_mean, dense_covariance = _posterior(members, sites, shift, target)
    # Two models at once (columns): these sites, and the plain ones.
    precision, shifts = np.column_stack([sites, _problem(3)[4]]), np.column_stack([shift, shift])
    group_precision, group_shift = group_sites(ties, precision, shifts)
    solved = [_posterior(reduced, group_precision[:, model], group_shift[:, model], target) for model in range(2)]
    mean, variance = member_moments(
        ties, precision, shifts, np.column_stack([mean for mean, _covariance in solved]), np.column_stack([np.diag(covariance) for _mean, covariance in solved])
    )
    np.testing.assert_allclose(mean[:, 0], dense_mean, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(variance[:, 0], np.diag(dense_covariance), rtol=1e-10, atol=1e-12)
    split = MemberSplit(ties, sites)
    values = np.random.default_rng(4).standard_normal((group.size, 3))
    group_covariance = solved[0][1]
    products = split.conditional(values) + split.weight[:, None] * (group_covariance[group][:, group] @ (split.weight[:, None] * values))
    np.testing.assert_allclose(products, dense_covariance @ values, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(split.conditional_form(values), values.T @ split.conditional(values), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("shape", [(), (1,), (3,), (40,), (0,), (2, 5)])
def test_a_group_s_sum_adds_its_members_in_their_order(shape):
    """Bit for bit what adding one member after another gives, in either memory order."""
    generator = np.random.default_rng(len(shape))
    group, weight = generator.integers(0, 90, 400), generator.standard_normal(400)
    values = generator.standard_normal((400, *shape)) * 10.0 ** generator.integers(-9, 9, (400, *shape))
    expected = np.zeros((91, *shape))
    np.add.at(expected, group, weight.reshape((-1,) + (1,) * len(shape)) * values)
    ties = TieGroups(kept=np.zeros(91, dtype=np.int64), group=group, sign=np.ones(400))
    for order in "CF":
        np.testing.assert_array_equal(ties.sums(weight, np.array(values, order=order)), expected)


def test_sites_of_any_sign_split_and_a_group_with_no_site_is_refused():
    reduced, _members, group, sign, precision, _shift, _target = _problem(3)
    ties = TieGroups(kept=np.unique(group, return_index=True)[1], group=group, sign=sign)

    def split(changes):
        sites = precision.copy()
        sites[list(changes)] = list(changes.values())
        return MemberSplit(ties, sites), sites

    # A linear response's sites: 1 / t_g is the sum of the members' own, whatever their signs.
    for changes in ({3: -1.0, 4: -1.0}, {3: -5.0}, {4: -0.05}):
        made, sites = split(changes)
        np.testing.assert_allclose(made.group_precision[2], 1.0 / np.sum(1.0 / sites[group == 2]), rtol=1e-12)
    # Two flat members, and variances that sum to zero.
    for changes in ({3: 0.0, 4: 0.0}, {3: 1.0, 4: -1.0, 5: np.inf}):
        with pytest.raises(np.linalg.LinAlgError):
            split(changes)


@pytest.mark.parametrize("tied", [False, True])
def test_the_groups_sums_take_the_room_of_their_members_values(tied: bool) -> None:
    """Groups whose own member is their first, their last or one between, and none that is tied."""
    generator = np.random.default_rng(8)
    representative = np.arange(200)
    if tied:
        for members in ([0, 7, 9], [30, 20, 199], [198, 1, 2, 3], [100, 101]):  # the first named stands for the others
            representative[members] = members[0]
    ties = TieGroups.of_representatives(representative, np.where(generator.random(200) < 0.5, -1.0, 1.0))
    weight, values = generator.standard_normal(200), generator.standard_normal((200, 6))
    expected = ties.sums(weight, values)
    found = ties.gathered(weight, values)
    assert found.shape == (ties.group_count, 6) and np.shares_memory(found, values) and (ties.group_count < 200) is tied
    np.testing.assert_allclose(found, expected, rtol=1e-13, atol=1e-15)


def test_groups_follow_the_members_that_stand_for_them():
    ties = TieGroups.of_representatives(np.array([0, 1, 1, 3]), np.array([1.0, 1.0, -1.0, 1.0], dtype=np.float32))
    np.testing.assert_array_equal(ties.kept, [0, 1, 3])
    np.testing.assert_array_equal(ties.group, [0, 1, 1, 2])
    np.testing.assert_array_equal(ties.sign, [1.0, 1.0, -1.0, 1.0])
    assert ties.group_count == 3
    with pytest.raises(ValueError, match="represents itself"):
        TieGroups.of_representatives(np.array([0, 2, 1]), np.ones(3))


def test_the_members_form_is_the_dense_covariance_s():
    # T' Sigma T over the members from the one over the groups, as the total curvature takes it (``full_data_fit._inverse_form``).
    reduced, members, group, sign, precision, _shift, _target = _problem(9)
    ties = TieGroups(kept=np.unique(group, return_index=True)[1], group=group, sign=sign)
    split = MemberSplit(ties, precision)
    right = np.random.default_rng(11).standard_normal((group.shape[0], 3))
    grouped = ties.sums(split.weight, right)
    form = split.conditional_form(right) + grouped.T @ np.linalg.solve(reduced.T @ reduced + np.diag(split.group_precision), grouped)
    np.testing.assert_allclose(form, right.T @ np.linalg.solve(members.T @ members + np.diag(precision), right), rtol=1e-9, atol=1e-12)


def test_the_groups_of_a_genome_are_built_in_linear_numpy():
    # Stage 0's groups over millions of active variants with exact ties among them (rare variants carried by the same
    # samples tie under standardization). A Python object per group held about 530 bytes per member and took about 20 s
    # for these 2M; the arrays hold 24 bytes per member at their peak and take a fraction of one sort of the members.
    import time
    import tracemalloc

    count = 2_000_000
    generator = np.random.default_rng(5)
    representative = np.arange(count, dtype=np.int64)
    tied = np.arange(1, count, 4)
    representative[tied] = tied - 1
    sign = np.ones(count, dtype=np.float32)
    sign[tied] = generator.choice([-1.0, 1.0], size=tied.shape[0])

    def build() -> TieGroups:
        return TieGroups.of_representatives(representative, sign)

    def seconds(work) -> float:
        times = []
        for _ in range(3):
            started = time.perf_counter()
            work()
            times.append(time.perf_counter() - started)
        return min(times)

    shuffled = generator.permutation(count)
    # The stable sort: the default one uses vector instructions where the processor has them and is then five times faster.
    assert seconds(build) < seconds(lambda: np.sort(shuffled, kind="stable"))
    tracemalloc.start()
    try:
        before = len(tracemalloc.take_snapshot().traces)
        tracemalloc.reset_peak()
        ties = build()
        _current, peak = tracemalloc.get_traced_memory()
        objects = len(tracemalloc.take_snapshot().traces) - before
    finally:
        tracemalloc.stop()
    assert peak <= 32 * count and objects < 100
    assert ties.group_count == count - tied.shape[0]
    np.testing.assert_array_equal(ties.group[tied], ties.group[tied - 1])
    np.testing.assert_array_equal(ties.sign, sign)
    assert ties.kept[ties.group[tied[-1]]] == tied[-1] - 1
