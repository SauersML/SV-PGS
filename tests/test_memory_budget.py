"""The address-space budget helper: untouched reservations past the plan fail, the plan itself passes."""
from __future__ import annotations

import sys

import numpy as np
import pytest

from sv_pgs.code_products import CodeBlockTile
from sv_pgs.shared_codes import GROUP, PEOPLE, SharedCodes
from tests.memory_budget import run_within_budget

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/status")

_BUDGET = 64 * 1024 * 1024
_FLOAT64_BYTES = 8


def untouched_reservation(count: int) -> int:
    """Reserve ``count`` float64 values without writing them, as a preallocated work basis would."""
    return int(np.empty(count).shape[0])


def test_an_untouched_reservation_past_the_plan_fails() -> None:
    # Ten budgets of address space, never written: overcommit would admit it, the budget does not.
    count = 10 * _BUDGET // _FLOAT64_BYTES

    with pytest.raises(AssertionError, match="past its working_bytes budget"):
        run_within_budget(untouched_reservation, count, working_bytes=_BUDGET)


class _Sent(SharedCodes):
    """Shared codes that a child process gets as int8 codes and builds again."""

    def __reduce__(self):
        return SharedCodes.of, (self.signed(np.arange(self.records)),)


def tile_rmatmat(codes: SharedCodes, means: np.ndarray, scales: np.ndarray, left: np.ndarray) -> np.ndarray:
    """X_b.T @ left from a CPU CodeBlockTile over codes the caller already holds (no copy)."""
    return CodeBlockTile.from_rows(codes, np.arange(means.shape[0]), means, scales).rmatmat(left)


@pytest.mark.parametrize("columns", [2, 16])
def test_a_code_tile_product_holds_a_few_blocks_of_people(columns: int) -> None:
    # The product reads a block of people at a time. Decoding the tile, or copying its codes, would pass this budget
    # many times over.
    rng = np.random.default_rng(11)
    variants, samples = 400, 200_000
    aligned = rng.integers(-127, 128, size=(variants, samples)).astype(np.int8)
    means = aligned.mean(axis=1)
    scales = aligned.std(axis=1)
    left = np.asfortranarray(rng.standard_normal((samples, columns)))
    # The operand's C-ordered copy and its sums by parts; the result; and the only group's sums with two blocks of people.
    working_bytes = _FLOAT64_BYTES * columns * (samples + samples // GROUP + 1 + variants + GROUP + 2 * PEOPLE)
    warmup = (_Sent.of(aligned[:, :PEOPLE]), means, scales, left[:PEOPLE])

    product = run_within_budget(tile_rmatmat, _Sent.of(aligned), means, scales, left, working_bytes=working_bytes, warmup=warmup)

    # The product's accuracy is test_host_kernels' concern; here it only has to complete within the plan.
    assert product.shape == (variants, columns) and np.all(np.isfinite(product))
