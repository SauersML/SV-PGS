"""A cohort's directions and a trait's strong records on a CUDA device prepare a curvature as the host's do."""
import numpy as np
import pytest

from sv_pgs.band_solve import ThinPreparation
from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.thin_factors import cohort_directions, with_strong_records
from tests.oracles import DenseDualSource
from tests.test_thin_factors import _strong_problem

cupy = _try_import_cupy()
pytestmark = pytest.mark.cuda


def test_cuda_directions_and_strong_records_prepare_as_the_host_s() -> None:
    host, covariates, total, precision, strong = _strong_problem(0.8)
    omega, prepared = np.diagonal(total) - precision, []
    for module in (np, cupy):
        source = DenseDualSource(module.asarray(host.genotypes), host.block_bounds, module)
        directions = cohort_directions(source, module.asarray(covariates), [0, 120], 3)
        loadings, middles, count = with_strong_records(directions, source, module.asarray(covariates), 1.0 / 0.8, precision, omega)
        assert count == strong.size and all(isinstance(part, np.ndarray) for parts in loadings for part in parts)
        prepared.append(ThinPreparation(loadings, middles, precision, omega).solve(np.eye(precision.size)))
    # Loadings are float32; the preparation's condition number is what their rounding grows by.
    grown = np.linalg.cond(prepared[0]) * precision.size * float(np.finfo(np.float32).eps)
    assert np.linalg.norm(prepared[1] - prepared[0]) <= grown * np.linalg.norm(prepared[0])
