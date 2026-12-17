"""``gram_space`` on a CUDA device: the band's products agree with the exact ones, and its reads stay within the device ledger's budget."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.memory_broker import device_pool, memory_scope, transient_device_arrays
from tests.budgets import cuda_budget
from tests.test_gram_space import _band, _banded_design, band_product

cupy = _try_import_cupy()
pytestmark = pytest.mark.skipif(cupy is None, reason="needs a CUDA device")


class _ReservedPeak(cupy.cuda.memory_hook.MemoryHook if cupy is not None else object):
    """The pool's reserved bytes after every allocation it makes: the device's own count, beside the ledger's."""

    name = "reserved_peak"

    def __init__(self) -> None:
        self.peak = 0

    def malloc_postprocess(self, **_arguments) -> None:
        self.peak = max(self.peak, int(cupy.get_default_memory_pool().total_bytes()))


def _capped_product(generator_seed: int, device_bytes: int | None, keep: bool = True):
    """Two device reads of the band (``band_product``, the second able to read the blocks the first left cached)
    inside a scope of ``device_bytes`` beyond what the pool holds at its start (None: the device's own), its Gram blocks
    cached where ``keep``; returns (the product, the exact one, the ledger's peak, the pool's reserved peak, the pool at
    the start, the blocks the ledger did not keep)."""
    generator = np.random.default_rng(generator_seed)
    pool = cupy.get_default_memory_pool()
    pool.free_all_blocks()
    start = int(pool.total_bytes())
    free, _total = cupy.cuda.runtime.memGetInfo()
    hook = _ReservedPeak()
    with memory_scope(cuda_budget(start + (int(free) if device_bytes is None else device_bytes))) as broker, hook:
        # The Gram blocks the ledger did not keep: evicted, or refused a cache lease.
        dropped: list[str] = []
        evict, admit = broker._evict, broker.admit
        broker._evict = lambda lease: (dropped.append(lease.purpose), evict(lease))

        def counted(name, nbytes, purpose, drop, allocated=False):
            lease = admit(name, nbytes, purpose, drop, allocated)
            if lease is None:
                dropped.append(purpose)
            return lease

        broker.admit = counted
        # Blocks wide enough that the device's page rounding of each reservation (2 MiB) is small beside them.
        widths = [3000, 4000, 3500]
        design = _banded_design(generator, widths, 40)
        band = _band(design, widths, 1 << 30)
        if not keep:
            band._keep = lambda *_arguments, **_keywords: None
        right = generator.normal(size=(band.group_count, 3))
        for _read in range(2):
            solution = cupy.asnumpy(band_product(band, cupy.asarray(right), cupy))
        peak = broker.peak(device_pool(0))
        band.release()
    return solution, design.T @ (design @ right), peak, hook.peak, start, dropped.count("a cached Stage 0 Gram block")


def test_device_band_reads_under_a_budget_below_their_unconstrained_peak_complete_within_it() -> None:
    """The ledger's own mechanism caps the device below the reads' unconstrained peak, at their peak with no Gram block
    kept past its use. The reads complete, the ledger's peak and the pool's reserved bytes after every allocation stay
    within the budget, and the product is the unconstrained one's."""
    free_solution, exact, free_peak, _reserved, free_start, dropped = _capped_product(21, None)
    assert dropped == 0
    _solution, _exact, working_peak, _reserved, working_start, _dropped = _capped_product(21, None, keep=False)
    budget = working_peak - working_start
    assert budget < free_peak - free_start, "the budget binds: below the unconstrained reads' peak"
    solution, _exact, peak, reserved, start, _dropped = _capped_product(21, budget)
    assert peak <= start + budget and reserved <= start + budget
    for values in (free_solution, solution):
        np.testing.assert_allclose(values, exact, rtol=0, atol=1e-7 * float(np.max(np.abs(exact))))


def test_the_device_ledger_holds_the_fragments_its_pool_cannot_return() -> None:
    """A block freed and then split by a smaller allocation leaves a fragment the pool keeps and cannot return: the
    ledger counts it, and refuses what the live bytes alone would have admitted (chromosome 22 of 50,000 simulated people: 1.2 GB
    admitted and then refused by a 40 GB A100 with 40.9 GB reserved)."""
    pool = cupy.get_default_memory_pool()
    pool.free_all_blocks()
    start = int(pool.total_bytes())
    size = 64 << 20
    with memory_scope(cuda_budget(start + 2 * size + size // 2)) as broker:
        block = cupy.empty(size, dtype=cupy.uint8)
        del block
        small = cupy.empty(1 << 20, dtype=cupy.uint8)
        assert int(pool.total_bytes()) - int(pool.used_bytes()) >= size - (1 << 20)
        assert broker.held(device_pool(0)) >= start + size
        assert int(pool.used_bytes()) + 2 * size <= start + 2 * size + size // 2
        with pytest.raises(cupy.cuda.memory.OutOfMemoryError):
            cupy.empty(2 * size, dtype=cupy.uint8)
        del small
    pool.free_all_blocks()


def test_a_transient_device_array_is_reserved_outside_the_pool_charged_first_and_returned_when_freed() -> None:
    """``transient_device_arrays``: the array's bytes are the device's, not the pool's (so no free block of its size is
    left in the pool for a smaller array to split), the ledger counts them while it lives and admits it only within the
    budget, and freeing it returns them to the device."""
    pool = cupy.get_default_memory_pool()
    pool.free_all_blocks()
    start = int(pool.total_bytes())
    size = 64 << 20
    with memory_scope(cuda_budget(start + 2 * size)) as broker:
        free = int(cupy.cuda.runtime.memGetInfo()[0])
        with transient_device_arrays(cupy):
            block = cupy.ones(size, dtype=cupy.uint8)
        assert int(pool.total_bytes()) == start and broker.held(device_pool(0)) >= start + size
        assert free - int(cupy.cuda.runtime.memGetInfo()[0]) >= size
        del block
        assert int(cupy.cuda.runtime.memGetInfo()[0]) >= free and int(pool.total_bytes()) == start
        with pytest.raises(cupy.cuda.memory.OutOfMemoryError), transient_device_arrays(cupy):
            cupy.empty(3 * size, dtype=cupy.uint8)
