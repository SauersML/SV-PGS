"""A cohort's directions on a CUDA device hold what the host's do."""
import numpy as np
import pytest

from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.thin_factors import cohort_directions
from tests.oracles import DenseDualSource
from tests.test_thin_factors import _cohort

cupy = _try_import_cupy()
pytestmark = pytest.mark.cuda


def test_cuda_directions_are_the_host_s() -> None:
    bounds, made = [(0, 120), (120, 260)], []
    design, covariates = _cohort(500, bounds, 21)
    for module in (np, cupy):
        source = DenseDualSource(module.asarray(design), bounds, module)
        made.append(cohort_directions(source, module.asarray(covariates), [0, 120], 3))
        assert all(isinstance(part, np.ndarray) for part in made[-1].loadings)
    for own, other in zip(*(directions.loadings for directions in made), strict=True):
        whole = own.astype(np.float64) @ own.T
        np.testing.assert_allclose(other.astype(np.float64) @ other.T, whole, atol=1e-4 * np.linalg.norm(whole, 2))
