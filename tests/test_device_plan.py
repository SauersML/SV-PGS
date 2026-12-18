"""The device plan: LPT block assignment, the exposed-device check, and the reassociation bound."""
from __future__ import annotations


import numpy as np
import pytest

from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.device_plan import plan_blocks
from tests.budgets import cpu_budget
from tests.oracles import reassociation_bound


def _budget(device_ids: tuple[int, ...]) -> ComputeBudget:
    if not device_ids:
        return cpu_budget(1 << 30, 1)
    return ComputeBudget(device_kind="cuda", device_ids=device_ids, device_names=tuple("A40" for _ in device_ids),
                         device_bytes=tuple(1 << 30 for _ in device_ids),
                         host_bytes=1 << 30, cpu_threads=1)


def test_two_summation_orders_differ_within_the_reassociation_bound() -> None:
    rng = np.random.default_rng(3)
    images = [rng.standard_normal((50, 4)) * 10.0 ** rng.integers(-8, 8) for _ in range(33)]
    forward = np.zeros((50, 4))
    for image in images:
        forward += image
    by_halves = [np.zeros((50, 4)), np.zeros((50, 4))]
    for index, image in enumerate(images):
        by_halves[index % 2] += image
    assert np.all(np.abs(forward - (by_halves[0] + by_halves[1])) <= reassociation_bound(images, np))


def test_a_sharded_read_runs_every_shards_read_to_its_end() -> None:
    """A shard's read records its completion only past its last block (``StoreGenotypeBlockSource.iter_tiles``: its
    resident genotype codes serve the reads after a complete one), so ``blocks`` runs every shard's read to its end."""
    from sv_pgs.device_plan import ShardedDualSource

    class Shard:
        def __init__(self, count: int) -> None:
            self.count, self.completed = count, 0

        def iter_tiles(self):
            for index in range(self.count):
                yield index, object()
            self.completed += 1

    plan = plan_blocks((0, 1), [5, 9, 4, 3], 10)
    shards = [Shard(plan.blocks_on(position).shape[0]) for position in range(2)]
    sharded = ShardedDualSource(shards, plan, [(0, 5), (5, 14), (14, 18), (18, 21)], 10, np)
    assert len(list(sharded.blocks())) == 4 and [shard.completed for shard in shards] == [1, 1]
    shards[0].count += 1
    with pytest.raises(ValueError, match="more blocks than the plan"):
        list(sharded.blocks())


def test_stage2_shards_its_reads_over_the_devices_as_one_streamed_source_reads(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stage 2's reads are sharded over a budget's CUDA devices by LD block (``stage2_wiring.stage2_source``), on a model's
    training samples. Checked on the host: numpy stands in for CuPy and each device's shard is a host source,
    so the plan, the sample selection, the peer tiles and the
    threads of a read run as on two devices. Every block's products are the streamed source's bit for bit, a
    read summed over the devices is within the reassociation bound of the streamed one, and a mean-field fit is the
    streamed source's to its tolerance."""
    from sv_pgs import compute_budget, dual_solve, stage2_wiring, store_block_source
    from sv_pgs.device_plan import ShardedDualSource
    from sv_pgs.full_data_fit import fit_full_data
    from sv_pgs.training_codes import TrainingCodes
    from tests.stores import DRAWS, TRAINING, WORKSPACE_BYTES, trait_problem

    problem = trait_problem(tmp_path, 7, classes=lambda count: np.zeros(count, dtype=np.int64))
    store, statistics, training = problem.store, problem.statistics, np.arange(TRAINING, dtype=np.int64)
    codes, host = TrainingCodes(store, np.arange(store.n_variants), training), _budget(())
    host_source = store_block_source.StoreGenotypeBlockSource

    def host_shard(codes, block_rows, block_indices, means, scales, _device_budget, workspace_bytes):
        return host_source(codes, block_rows, block_indices, means, scales, host, workspace_bytes)

    monkeypatch.setattr(compute_budget, "_try_import_cupy", lambda: np)
    monkeypatch.setattr(store_block_source, "StoreGenotypeBlockSource", host_shard)
    streamed = stage2_wiring.stage2_source(codes, statistics, host, WORKSPACE_BYTES)
    sharded = stage2_wiring.stage2_source(codes, statistics, _budget((0, 1)), WORKSPACE_BYTES)
    assert isinstance(sharded, ShardedDualSource) and isinstance(streamed, dual_solve.StreamedDualSource)
    assert sharded.sample_count == streamed.sample_count == TRAINING and sharded.variant_count == streamed.variant_count
    assert len(set(sharded.plan.block_devices.tolist())) == 2 and sharded.block_bounds == streamed.block_bounds

    generator = np.random.default_rng(5)
    right = generator.standard_normal((sharded.variant_count, 2))
    left = generator.standard_normal((TRAINING, 2))
    images = []
    for (start, stop, single), (sharded_start, sharded_stop, peer) in zip(streamed.blocks(), sharded.blocks(), strict=True):
        assert (start, stop) == (sharded_start, sharded_stop)
        np.testing.assert_array_equal(peer.matmat(right[start:stop]), single.matmat(right[start:stop]))
        np.testing.assert_array_equal(peer.rmatmat(left), single.rmatmat(left))
        np.testing.assert_array_equal(peer.columns(np.arange(stop - start)), single.columns(np.arange(stop - start)))
        np.testing.assert_array_equal(peer.weighted_row_squares(right[start:stop, 0] ** 2), single.weighted_row_squares(right[start:stop, 0] ** 2))
        images.append(single.matmat(right[start:stop] * single.rmatmat(left)))

    def work(start, stop, tile, shared, rows, image):
        image += tile.matmat(rows["right"] * tile.rmatmat(shared["left"]))

    visited = []

    def visit(start, _stop, tile, _shared, _rows):
        visited.append((start, tile.variant_count))

    # One read carries both works: on two devices the sum over all blocks at once, and the visits in the blocks' order.
    works = [
        dual_solve.BlockWork(block=work, shared={"left": left}, rows={"right": right}, images=(2,), answers=list),
        dual_solve.BlockWork(block=visit, answers=list, in_order=True),
    ]
    ((total,), nothing), ((sequential,), _nothing) = sharded.read(works), streamed.read(works)
    assert nothing == [] and visited == 2 * [(start, stop - start) for start, stop in sharded.block_bounds]
    assert np.all(np.abs(total - sequential) <= reassociation_bound(images, np))

    # A mean-field fit on each source: the sharded one's reads differ from the streamed one's only by the order a read's
    # devices are summed in.
    means = []
    for source in (streamed, sharded):
        gaussian = dual_solve.DualGaussian(
            source=source, training=np.ones((TRAINING, 1)), targets=problem.targets[training, None], covariates=problem.covariates[training],
        )
        fit = fit_full_data(gaussian=gaussian, statistics=statistics, prior=problem.prior, draw_count=DRAWS, working_bytes=1 << 26, seed=13)
        means.append(fit.member_mean[:, 0])
    assert np.corrcoef(*means)[0, 1] > 0.999
