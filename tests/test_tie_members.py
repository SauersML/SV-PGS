"""Tied members keep their own sites: the grouped solve plus conditioning equals the dense member posterior."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.store_block_source import TieGroups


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


def test_groups_follow_the_members_that_stand_for_them():
    ties = TieGroups.of_representatives(np.array([0, 1, 1, 3]), np.array([1.0, 1.0, -1.0, 1.0], dtype=np.float32))
    np.testing.assert_array_equal(ties.kept, [0, 1, 3])
    np.testing.assert_array_equal(ties.group, [0, 1, 1, 2])
    np.testing.assert_array_equal(ties.sign, [1.0, 1.0, -1.0, 1.0])
    assert ties.group_count == 3
    with pytest.raises(ValueError, match="represents itself"):
        TieGroups.of_representatives(np.array([0, 2, 1]), np.ones(3))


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
