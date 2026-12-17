"""The card's packed codes (``sv_pgs.resident_codes``) are the ones they were made from, in the bytes said beforehand."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.resident_codes import ResidentCodes, resident_bytes

cupy = _try_import_cupy()


@pytest.mark.cuda
@pytest.mark.parametrize("people", [4, 16, 508, 512, 516, 3_000])
def test_cuda_the_codes_come_back_as_they_were(people: int) -> None:
    """Records without a fraction, with a few, with one at either end, with nothing else, and with every code there is."""
    rng = np.random.default_rng(people)
    codes = rng.choice(np.array([-127, 0, 127], dtype=np.int8), size=(7, people), p=[0.7, 0.2, 0.1])
    few = rng.random(people) < 0.01
    codes[1, few] = rng.integers(-126, 0, int(few.sum()))
    codes[2, [0, -1]] = -1, 126
    codes[3] = rng.integers(1, 127, people)
    codes[4] = rng.integers(-127, 128, people)
    codes[6] = -127
    packed = ResidentCodes(cupy, cupy.asarray(codes))
    assert packed.nbytes == resident_bytes(people, np.sum(codes.astype(np.int64) % 127 != 0, axis=1))
    found = cupy.full(codes.shape, 55, dtype=cupy.int8)
    packed.unpack(found)
    np.testing.assert_array_equal(cupy.asnumpy(found), codes)
