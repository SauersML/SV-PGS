"""The address-space budget helper: untouched reservations past the plan fail, the plan itself passes."""
from __future__ import annotations

import gc
import sys

import numpy as np
import pytest

from sv_pgs import shared_rows
from sv_pgs.code_products import CodeBlockTile
from sv_pgs.memory_broker import HOST, MemoryBroker
from sv_pgs.shared_codes import PEOPLE, SharedCodes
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
def test_a_code_tile_product_holds_no_more_than_its_operand_twice(columns: int) -> None:
    # Decoding the tile, or copying its codes, would pass this budget.
    rng = np.random.default_rng(11)
    variants, samples = 400, 200_000
    aligned = rng.integers(-127, 128, size=(variants, samples)).astype(np.int8)
    means = aligned.mean(axis=1)
    scales = aligned.std(axis=1)
    left = np.asfortranarray(rng.standard_normal((samples, columns)))
    # The operand's C-ordered copy, and the sums of stretches of people, which take no more than it; its columns' sums by blocks of people; the result.
    working_bytes = _FLOAT64_BYTES * columns * (2 * samples + samples // PEOPLE + 1 + variants)
    assert working_bytes < aligned.nbytes
    warmup = (_Sent.of(aligned[:, :PEOPLE]), means, scales, left[:PEOPLE])

    product = run_within_budget(tile_rmatmat, _Sent.of(aligned), means, scales, left, working_bytes=working_bytes, warmup=warmup)

    # The product's accuracy is test_host_kernels' concern; here it only has to complete within the plan.
    assert product.shape == (variants, columns) and np.all(np.isfinite(product))


@pytest.mark.parametrize("columns", [1, 50, 100])
def test_a_product_with_people_who_share_haplotypes_takes_what_it_asks_for(monkeypatch: pytest.MonkeyPatch, columns: int) -> None:
    """Their genotypes have many different rows, whose sums take more than a narrow operand does."""
    rng, variants, samples = np.random.default_rng(12), 1_024, 50_000
    founders = (rng.random((variants, 200)) < rng.uniform(0.1, 0.5, (variants, 1))).astype(np.int8)
    codes = np.array([-127, 0, 127], dtype=np.int8)[founders[:, rng.integers(0, 200, samples)] + founders[:, rng.integers(0, 200, samples)]]
    means, scales, shared = codes.mean(axis=1), np.array([row.std() for row in codes]), _Sent.of(codes)

    def asked_for(left: np.ndarray) -> tuple[int, np.ndarray]:
        broker, own = MemoryBroker({HOST: 2**40}), _Sent.of(codes)
        with monkeypatch.context() as patched:
            patched.setattr(shared_rows, "current_broker", lambda: broker)
            product = tile_rmatmat(own, means, scales, left)
            assert broker.held(HOST) in (0, broker.peak(HOST))  # nothing, or the room that the next product finds again
            np.testing.assert_array_equal(tile_rmatmat(own, means, scales, left), product)
        peak = broker.peak(HOST)
        del own
        gc.collect()
        assert broker.held(HOST) == 0  # the room goes with the genotypes
        return peak, product

    left = rng.standard_normal((samples, columns))
    asked, expected = asked_for(left)
    widest, _product = asked_for(rng.standard_normal((samples, 64)))
    assert asked <= max(left.nbytes, widest) and (asked > left.nbytes or columns == 100)
    # Beside it the columns' sums by blocks of people, the result, and a worker's block of people twice, at most 64 columns wide.
    working_bytes = asked + _FLOAT64_BYTES * (columns * (samples // PEOPLE + 1 + variants) + 2 * PEOPLE * 64)
    warmup = (_Sent.of(codes[:, :PEOPLE]), means, scales, left[:PEOPLE])
    np.testing.assert_array_equal(run_within_budget(tile_rmatmat, shared, means, scales, left, working_bytes=working_bytes, warmup=warmup), expected)
