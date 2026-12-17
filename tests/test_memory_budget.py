"""The address-space budget helper: untouched reservations past the plan fail, the plan itself passes."""
from __future__ import annotations

import sys

import numpy as np
import pytest

from sv_pgs.code_products import CodeBlockTile
from sv_pgs.host_kernels import _block_side
from sv_pgs.packed_codes import PackedCodes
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


class _Sent(PackedCodes):
    """Packed codes that a child process gets as int8 codes and packs again."""

    def __reduce__(self):
        return PackedCodes.of, (self.signed(np.arange(self.kind.size)),)


def tile_rmatmat(codes: PackedCodes, means: np.ndarray, scales: np.ndarray, left: np.ndarray) -> np.ndarray:
    """X_b.T @ left from a CPU CodeBlockTile over packed codes the caller already holds (no copy)."""
    return CodeBlockTile.from_rows(codes, np.arange(means.shape[0]), means, scales).rmatmat(left)


@pytest.mark.parametrize("columns", [2, 16])
def test_a_code_tile_product_holds_a_few_cache_sized_blocks(columns: int) -> None:
    # The product decodes a cache-sized block at a time. Decoding the tile, or copying its codes, would pass this budget
    # many times over.
    rng = np.random.default_rng(11)
    variants, samples = 400, 200_000
    aligned = rng.integers(-127, 128, size=(variants, samples)).astype(np.int8)
    means = aligned.mean(axis=1)
    scales = aligned.std(axis=1)
    left = np.asfortranarray(rng.standard_normal((samples, columns)))
    side = _block_side()
    # the operand's C-ordered copy; the result, its column sums and a task's running sums; its block, its carriers and a record's unpacked codes
    working_bytes = _FLOAT64_BYTES * (samples * columns + 4 * variants * columns + side * side + 2 * (side + 1)) + 2 * side
    warmup = (_Sent.of(aligned[:, :side]), means, scales, left[:side])

    product = run_within_budget(tile_rmatmat, _Sent.of(aligned), means, scales, left, working_bytes=working_bytes, warmup=warmup)

    # The product's accuracy is test_host_kernels' concern; here it only has to complete within the plan.
    assert product.shape == (variants, columns) and np.all(np.isfinite(product))
