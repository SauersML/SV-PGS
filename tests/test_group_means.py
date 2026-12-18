"""Groups' means drawn towards the common one: nearer the truth than the groups' own, and defined where nobody was measured."""
from __future__ import annotations

import numpy as np
import pytest

from all_of_us.store_converter import drawn_means


@pytest.mark.parametrize("differentiation", [0.0, 0.02, 0.2])
def test_drawn_means_are_nearer_the_groups_true_means_than_their_own(differentiation: float) -> None:
    """4,000 records in groups of 3,000 to 3 measured people and one of nobody, whose allele frequencies differ as F_ST says.
    The two large groups often agree by chance, which must not draw a small one to them."""
    generator = np.random.default_rng(3)
    counts, common = np.array([3_000, 400, 30, 3, 0]), generator.uniform(0.05, 0.5, 4_000)[:, None]
    frequency = np.repeat(common, counts.size, axis=1)
    if differentiation:
        spread = (1.0 - differentiation) / differentiation
        frequency = generator.beta(spread * frequency, spread * (1.0 - frequency))
    sums = generator.binomial(2 * counts, frequency)
    pooled = sums.sum(axis=1) / (2 * counts.sum())
    drawn = drawn_means(sums, np.broadcast_to(counts, sums.shape), 2.0 * pooled * (1.0 - pooled))

    def error(means: np.ndarray) -> np.ndarray:
        return np.mean((means - 2.0 * frequency) ** 2, axis=0)

    own = error(sums / np.maximum(counts, 1))
    assert np.all(error(drawn)[:4] < 1.1 * own[:4]) and error(drawn)[3] < 0.9 * own[3]
    if differentiation:  # the mean of all people is mostly the largest group's own
        assert error(drawn)[4] < error(2.0 * pooled[:, None])[4]


def test_one_measured_group_speaks_for_all_and_equal_values_stay_as_they_are() -> None:
    """Also where equal values differ by the rounding of their sums alone, which no variance explains."""
    sums = np.array([[3.0, 0.0, 0.0], [8.0, 4.0, 0.0], [0.1 + 0.1 + 0.1, 0.1, 0.0]])
    drawn = drawn_means(sums, np.array([[4, 0, 0], [4, 2, 0], [3, 1, 0]]), np.array([0.6, 0.0, 0.0]))
    np.testing.assert_allclose(drawn, [[0.75] * 3, [2.0] * 3, [0.1] * 3], rtol=1e-12)


def test_two_groups_far_apart_keep_nearly_their_own_means() -> None:
    drawn = drawn_means(np.array([[0, 2_000, 0]]), np.array([[1_000, 1_000, 0]]), np.array([1.0]))
    np.testing.assert_allclose(drawn, [[0.0, 2.0, 1.0]], atol=1e-3)
