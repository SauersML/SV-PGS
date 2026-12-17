"""The models' columns off their covariates on a CUDA device are the host's."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs import dual_solve
from sv_pgs.compute_budget import _try_import_cupy
from tests.budgets import cuda_budget
from tests.oracles import DenseDualSource
from tests.test_dual_solve import EPS, MODEL_COUNT, _CodeTileSource, _coded_problem, _problem, _rank_losing_problem

cupy = _try_import_cupy()
pytestmark = pytest.mark.cuda


def test_cuda_code_tiles_give_the_host_s_squares() -> None:
    _standardized, codes, means, scales, bounds, covariates, weights, *_ = _coded_problem(43)
    host, device = (
        dual_solve.column_squares(
            dual_solve.StreamedDualSource(_CodeTileSource(codes, means, scales, bounds, xp, 1 << 28)), dual_solve.DualModels(xp.asarray(weights), xp.asarray(covariates), xp),
            dual_solve.PassCount(),
        ) for xp in (np, cupy)
    )
    np.testing.assert_allclose(cupy.asnumpy(device), host, rtol=0.0, atol=codes.shape[1] * np.sqrt(EPS) * host.max())


@pytest.mark.parametrize("problem", [_problem, _rank_losing_problem])
def test_cuda_projections_match_the_host(problem) -> None:
    genotypes, bounds, covariates, weights, _variances, _prior_mean, response = problem(33)
    found = []
    for xp in (np, cupy):
        models = dual_solve.DualModels(xp.asarray(weights), xp.asarray(covariates), xp)
        squares = dual_solve.column_squares(DenseDualSource(xp.asarray(genotypes), bounds, xp), models, dual_solve.PassCount())
        found.append([cupy.asnumpy(values) for values in (squares, models.complement(xp.asarray(response), xp.arange(MODEL_COUNT)))])
    for host, device in zip(*found, strict=True):
        np.testing.assert_allclose(device, host, rtol=0.0, atol=genotypes.shape[0] * np.sqrt(EPS) * np.max(np.abs(host)))


def test_the_projection_runs_inside_a_tight_device_ledger() -> None:
    """``DualModels.complement`` on a device whose ledger leaves room for two of the array it is given: no allocation is refused, and the result is the host's."""
    from sv_pgs.memory_broker import memory_scope

    _genotypes, _bounds, covariates, weights, *_ = _problem(47)
    samples, columns = weights.shape[0], 400
    values, column_models = np.random.default_rng(48).standard_normal((samples, columns)), np.repeat(np.arange(MODEL_COUNT), columns // MODEL_COUNT)
    expected = dual_solve.DualModels(weights, covariates).complement(values, column_models)
    models = dual_solve.DualModels(cupy.asarray(weights), cupy.asarray(covariates), cupy)
    device_values, device_columns = cupy.asarray(values), cupy.asarray(column_models)
    pool = cupy.get_default_memory_pool()
    pool.free_all_blocks()
    # Every device allocation inside the scope is admitted by the ledger's allocator, which refuses any that would take
    # the device's held bytes past the capacity: the projection completing is the bound holding.
    with memory_scope(cuda_budget(int(pool.total_bytes()) + 2 * values.nbytes)):
        got = models.complement(device_values, device_columns)
    np.testing.assert_allclose(cupy.asnumpy(got), expected, rtol=1e-10, atol=1e-10 * float(np.max(np.abs(expected))))
