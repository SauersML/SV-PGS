"""``band_solve`` on a CUDA device: the factor there is the host's to float32's rounding and one symmetric matrix to float64's, and
the form it gives is the dense one within the tolerance asked for, as the host's is."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.band_solve import BandFactor, inverse_form
from sv_pgs.compute_budget import _try_import_cupy
from tests.test_band_solve import BANDS, banded_problem

cupy = _try_import_cupy()
pytestmark = pytest.mark.skipif(cupy is None, reason="needs a CUDA device")


@pytest.mark.parametrize("wider", [0, 6], ids=["definite", "indefinite"])
@pytest.mark.parametrize(("samples", "share"), BANDS)
def test_the_device_s_factor_and_form_are_the_host_s(samples: int, share: float, wider: int) -> None:
    band, diagonal, omega, right, total = banded_problem(samples, share, wider)
    host, device = BandFactor(band, diagonal, omega), BandFactor(band, diagonal, omega, cupy)
    assert device.coupling == host.coupling
    vectors = np.sqrt(diagonal)[:, None] * np.random.default_rng(6).standard_normal((diagonal.size, 5))
    solved = device.solve(cupy.asarray(vectors)).get()
    # The two factors differ by float32's rounding, which a solve carries by at most the band's condition number.
    forward = np.sqrt(diagonal)[:, None] * host.solve(np.diag(np.sqrt(diagonal)))
    condition = np.linalg.cond(0.5 * (forward + forward.T))
    np.testing.assert_allclose(solved, host.solve(vectors), rtol=0.0, atol=diagonal.size * np.finfo(np.float32).eps * condition * np.max(np.abs(solved)))
    form = vectors.T @ solved
    np.testing.assert_allclose(form, form.T, rtol=0.0, atol=diagonal.size * np.finfo(np.float64).eps * condition * np.max(np.abs(form)))
    dense = right.T @ np.linalg.solve(total, right)
    for tolerance in (1e-2, 1e-6):
        form, _rank, _products = inverse_form(lambda values: cupy.asarray(total) @ values, device.solve, cupy.asarray(right), tolerance, cupy)
        assert isinstance(form, np.ndarray)
        assert np.linalg.norm(form - dense) <= tolerance * np.linalg.norm(dense)

