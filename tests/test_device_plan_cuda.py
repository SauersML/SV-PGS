"""Several CUDA devices give one device's answer within its certificate."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs import dual_solve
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


def test_a_sharded_source_gives_the_squares_of_one_device() -> None:
    from tests.test_dual_solve import EPS, _CodeTileSource, _coded_problem

    _standardized, codes, means, scales, bounds, covariates, weights, *_ = _coded_problem(43)
    with _cupy_device_context(cupy, 0):
        single = dual_solve.StreamedDualSource(_CodeTileSource(codes, means, scales, bounds, cupy, WORKSPACE_BYTES))
        sharded = _sharded(codes, means, scales, bounds, (0, 1))
        models = dual_solve.DualModels(cupy.asarray(weights), cupy.asarray(covariates), cupy)
        one, two = (cupy.asnumpy(dual_solve.column_squares(source, models, dual_solve.PassCount())) for source in (single, sharded))
    np.testing.assert_allclose(two, one, rtol=0.0, atol=codes.shape[1] * np.sqrt(EPS) * one.max())


def test_a_read_sums_every_block_within_the_reassociation_bound() -> None:
    from tests.test_dual_solve import _coded_problem

    standardized, codes, means, scales, bounds, _covariates, _weights, variances, _prior_mean, response = _coded_problem(47)

    def work(start, stop, tile, shared, rows, image):
        image += tile.matmat(rows["variances"] * tile.rmatmat(shared["left"]))

    with _cupy_device_context(cupy, 0):
        left = cupy.asarray(response)
        device_variances = cupy.asarray(variances)
        sharded = _sharded(codes, means, scales, bounds, (0, 1))
        (total,), = sharded.read([dual_solve.BlockWork(block=work, shared={"left": left}, rows={"variances": device_variances}, images=(left.shape[1],), answers=list)])
        one_device = _sharded(codes, means, scales, bounds, (0,))
        block_images = []
        for start, stop, tile in one_device.blocks():
            block_images.append(tile.matmat(device_variances[start:stop] * tile.rmatmat(left)))
        sequential = cupy.zeros_like(left)
        for image in block_images:
            sequential += image
        assert bool(cupy.all(cupy.abs(total - sequential) <= reassociation_bound(block_images, cupy)))
