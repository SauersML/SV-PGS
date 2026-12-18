"""Several CUDA devices give one device's answer within its certificate."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs import dual_solve, side_by_side
from sv_pgs.covariates import DualModels
from sv_pgs.compute_budget import _cupy_device_context, _try_import_cupy
from sv_pgs.device_plan import ShardedDualSource, plan_blocks
from tests.oracles import reassociation_bound

cupy = _try_import_cupy()
pytestmark = pytest.mark.cuda(2)

WORKSPACE_BYTES = 1 << 28


class _ShardTiles:
    """One device's code tiles, built on that device, streamed in its planned order."""

    def __init__(self, codes, means, scales, bounds, blocks):
        from sv_pgs.code_products import CodeBlockTile

        self._tiles = [
            CodeBlockTile(cupy.asarray(codes[bounds[block][0] : bounds[block][1]]), means[bounds[block][0] : bounds[block][1]],
                          scales[bounds[block][0] : bounds[block][1]], cupy, WORKSPACE_BYTES)
            for block in blocks
        ]

    def iter_tiles(self):
        yield from enumerate(self._tiles)


def _sharded(codes, means, scales, bounds, device_ids):
    plan = plan_blocks(device_ids, [stop - start for start, stop in bounds], int(codes.shape[1]))
    shards = []
    for position, device_id in enumerate(device_ids):
        with _cupy_device_context(cupy, device_id):
            shards.append(_ShardTiles(codes, means, scales, bounds, plan.blocks_on(position)))
    return ShardedDualSource(shards, plan, bounds, int(codes.shape[1]), cupy)


def test_a_sharded_source_solves_like_one_device() -> None:
    from tests.test_dual_solve import EPS, MODEL_COUNT, _CodeTileSource, _coded_problem, _solve_bound

    standardized, codes, means, scales, bounds, covariates, weights, variances, prior_mean, response = _coded_problem(43)
    solutions = []
    with _cupy_device_context(cupy, 0):
        single = side_by_side.StreamedDualSource(_CodeTileSource(codes, means, scales, bounds, cupy, WORKSPACE_BYTES))
        sharded = _sharded(codes, means, scales, bounds, (0, 1))
        for source in (single, sharded):
            models = DualModels(cupy.asarray(weights), cupy.asarray(variances), cupy.asarray(covariates), cupy)
            right = dual_solve.mean_right_hand_side(models, cupy.asarray(response), cupy.asarray(standardized @ prior_mean))
            count = side_by_side.PassCount()
            bound = cupy.asarray(_solve_bound(cupy.asnumpy(right)))
            solution, norms = dual_solve.certified_block_cg(source, models, right, cupy.arange(MODEL_COUNT), bound, count, "test")
            assert bool(cupy.all(norms <= bound))
            solutions.append((cupy.asnumpy(solution), cupy.asnumpy(bound)))
    (one, one_bound), (two, _two_bound) = solutions
    assert np.all(np.linalg.norm(one - two, axis=0) <= 2.0 * one_bound * (1.0 + standardized.shape[0] * EPS))


def test_a_read_sums_every_block_within_the_reassociation_bound() -> None:
    from tests.test_dual_solve import _coded_problem

    standardized, codes, means, scales, bounds, _covariates, _weights, variances, _prior_mean, response = _coded_problem(47)

    def work(start, stop, tile, shared, rows, image):
        image += tile.matmat(rows["variances"] * tile.rmatmat(shared["left"]))

    with _cupy_device_context(cupy, 0):
        left = cupy.asarray(response)
        device_variances = cupy.asarray(variances)
        sharded = _sharded(codes, means, scales, bounds, (0, 1))
        (total,), = sharded.read([side_by_side.BlockWork(block=work, shared={"left": left}, rows={"variances": device_variances}, images=(left.shape[1],), answers=list)])
        one_device = _sharded(codes, means, scales, bounds, (0,))
        block_images = []
        for start, stop, tile in one_device.blocks():
            block_images.append(tile.matmat(device_variances[start:stop] * tile.rmatmat(left)))
        sequential = cupy.zeros_like(left)
        for image in block_images:
            sequential += image
        assert bool(cupy.all(cupy.abs(total - sequential) <= reassociation_bound(block_images, cupy)))
