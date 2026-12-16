from __future__ import annotations

import gc
import sys

import pytest

from sv_pgs.compute_budget import _try_import_cupy


@pytest.fixture(autouse=True)
def clear_accelerator_caches():
    """Return every test's device memory to the driver, so GPU tests don't inherit each other's pools."""
    yield
    # Without a usable device CuPy can still be imported, and its pools then raise.
    cupy_module = _try_import_cupy() if "cupy" in sys.modules else None
    if cupy_module is not None:
        gc.collect()
        cupy_module.get_default_memory_pool().free_all_blocks()
        cupy_module.get_default_pinned_memory_pool().free_all_blocks()
