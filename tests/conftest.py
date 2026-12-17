from __future__ import annotations

import gc
import sys

import pytest

from sv_pgs.compute_budget import _cupy, _try_import_cupy


def pytest_collection_modifyitems(config, items):
    """Skip each ``cuda`` test that needs more cards than there are, one where it names no number. ``pytest -m cuda``, the check
    on a card, ends with an error where no card can be used: a run of skipped tests would pass."""
    needing = [(item, (*mark.args, 1)[0]) for item in items if (mark := item.get_closest_marker("cuda")) is not None]
    if not needing:
        return
    cupy_module, obstacle = _cupy()
    cards = 0 if cupy_module is None else int(cupy_module.cuda.runtime.getDeviceCount())
    if not cards and config.option.markexpr == "cuda":
        raise pytest.UsageError(f"no graphics card can be used: {obstacle}")
    for item, count in needing:
        if cards < count:
            item.add_marker(pytest.mark.skip(reason=f"needs {count} CUDA device(s), {cards} can be used"))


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
