"""The device plan: LPT block assignment, the exposed-device check, and the reassociation bound."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs.compute_budget import ComputeBudget, check_visible_devices, exposed_device_count
from sv_pgs.device_plan import devices_for_blocks, plan_blocks
from tests.oracles import reassociation_bound


def _budget(device_ids: tuple[int, ...]) -> ComputeBudget:
    if not device_ids:
        return ComputeBudget(device_kind="cpu", device_ids=(), device_names=(), device_bytes=(),
                             device_compute_capabilities=(), host_bytes=1 << 30, cpu_threads=1)
    return ComputeBudget(device_kind="cuda", device_ids=device_ids, device_names=tuple("A40" for _ in device_ids),
                         device_bytes=tuple(1 << 30 for _ in device_ids), device_compute_capabilities=tuple((8, 6) for _ in device_ids),
                         host_bytes=1 << 30, cpu_threads=1)


def test_blocks_go_widest_first_to_the_least_loaded_device() -> None:
    plan = plan_blocks((0, 1), [5, 9, 4, 3], 10)
    # 9 -> device 0; 5 -> device 1; 4 -> device 1 (load 5 < 9); 3 -> device 0 (loads tie at 9, lower position)
    np.testing.assert_array_equal(plan.block_devices, [1, 0, 1, 0])
    assert plan.loads == ((9 + 3) * 10, (5 + 4) * 10)
    np.testing.assert_array_equal(plan.blocks_on(0), [1, 3])
    np.testing.assert_array_equal(plan.blocks_on(1), [0, 2])
    assert "2 device(s)" in plan.describe()


def test_one_device_takes_every_block_in_order() -> None:
    plan = plan_blocks((3,), [4, 4, 7], 5)
    np.testing.assert_array_equal(plan.block_devices, [0, 0, 0])
    np.testing.assert_array_equal(plan.blocks_on(0), [0, 1, 2])


def test_fewer_blocks_than_devices_are_planned_over_as_many_devices_as_blocks() -> None:
    budget = _budget((4, 5, 6))
    assert plan_blocks(budget.device_ids, [7], 5).blocks_on(1).size == 0
    for block_count, expected in ((1, (4,)), (2, (4, 5)), (3, (4, 5, 6)), (9, (4, 5, 6))):
        trimmed = devices_for_blocks(budget, block_count)
        assert trimmed.device_ids == expected and len(trimmed.device_names) == len(trimmed.device_bytes) == len(trimmed.device_compute_capabilities) == len(expected)
        plan = plan_blocks(trimmed.device_ids, [7] * block_count, 5)
        assert all(plan.blocks_on(position).size for position in range(len(expected)))


def test_the_plan_refuses_empty_devices_and_empty_blocks() -> None:
    with pytest.raises(ValueError):
        plan_blocks((), [3], 1)
    with pytest.raises(ValueError):
        plan_blocks((0,), [3, 0], 1)


@pytest.mark.parametrize(
    ("visible", "device_ids", "raises"),
    [("0,1", (0, 1), False), ("0,1", (0,), True), ("0", (), True), ("", (), False), ("-1", (), False)],
)
def test_every_exposed_device_must_be_usable(monkeypatch, visible, device_ids, raises) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    assert exposed_device_count() == len([entry for entry in visible.split(",") if entry not in ("", "-1")])
    if raises:
        with pytest.raises(RuntimeError, match="exposed"):
            check_visible_devices(_budget(device_ids))
    else:
        check_visible_devices(_budget(device_ids))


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
    resident genotype codes serve the reads after a complete one), so ``blocks`` runs every shard's read to its end, as
    ``map_reduce``'s strict zip does."""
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


def test_native_blocks_are_the_shards_own_tiles_on_their_devices() -> None:
    """``native_blocks`` hands the sweep each block's own tile with its device (the batched sweep reads the codes where
    they are), runs every shard's read to its end as ``blocks`` does, and places a one-device source's blocks on the
    current device; ``block_devices`` is the same placement without a read."""
    from sv_pgs.device_plan import ShardedDualSource, block_devices, native_blocks

    class Shard:
        def __init__(self, count: int) -> None:
            self.tiles, self.completed = [object() for _ in range(count)], 0

        def iter_tiles(self):
            yield from enumerate(self.tiles)
            self.completed += 1

    plan = plan_blocks((3, 5), [5, 9, 4, 3], 10)
    shards = [Shard(plan.blocks_on(position).shape[0]) for position in range(2)]
    bounds = [(0, 5), (5, 14), (14, 18), (18, 21)]
    sharded = ShardedDualSource(shards, plan, bounds, 10, np)
    native = list(native_blocks(sharded, np))
    devices = [plan.device_ids[int(position)] for position in plan.block_devices]
    assert [(start, stop) for start, stop, _tile, _device in native] == bounds
    assert [device for _start, _stop, _tile, device in native] == devices == block_devices(sharded, np)
    for position in range(2):
        on_device = [tile for (_start, _stop, tile, device) in native if device == plan.device_ids[position]]
        assert on_device == shards[position].tiles
    assert [shard.completed for shard in shards] == [1, 1]

    class Source:
        block_bounds = bounds

        def blocks(self):
            for start, stop in bounds:
                yield start, stop, (start, stop)

    assert [(tile, device) for _start, _stop, tile, device in native_blocks(Source(), np)] == [(bound, 0) for bound in bounds]
    assert block_devices(Source(), np) == [0] * len(bounds)


def _recording_cupy(order: list[str]):
    """A stand-in CuPy whose devices, events, streams and peer copies append to ``order`` what they queue and wait for;
    ``Array(shape, device_id)`` is an array on a device."""

    class Device:
        current = [0]

        def __init__(self, device_id: int) -> None:
            self.device_id = device_id

        def __enter__(self) -> None:
            self.previous, Device.current[0] = Device.current[0], self.device_id

        def __exit__(self, *_exc) -> None:
            Device.current[0] = self.previous

        def synchronize(self) -> None:
            order.append(f"synchronize device {self.device_id}")

    class Event:
        def record(self, stream=None) -> None:
            self.device = Device.current[0]
            order.append(f"record on device {self.device}")

        def synchronize(self) -> None:
            order.append(f"wait for the event on device {self.device}")

    class Stream:
        def __init__(self, device_id: int) -> None:
            self.device_id = device_id

        def wait_event(self, event) -> None:
            order.append(f"device {self.device_id} waits for device {event.device}")

    class Array:
        def __init__(self, shape: tuple, device_id: int) -> None:
            self.shape, self.dtype, self.nbytes = shape, np.float64, 8 * int(np.prod(shape))
            self.device = SimpleNamespace(id=device_id)

            def copy(source, _nbytes, stream) -> None:
                order.append(f"copy from device {source.device_id} on device {stream.device_id}")

            self.data = SimpleNamespace(device_id=device_id, copy_from_device_async=copy)

    cupy = SimpleNamespace(
        ascontiguousarray=lambda values: values,
        empty=lambda shape, dtype: Array(shape, Device.current[0]),
        cuda=SimpleNamespace(Device=Device, Event=Event, get_current_stream=lambda: Stream(Device.current[0])),
    )
    return cupy, Array


def test_a_peer_copy_has_run_before_moved_returns() -> None:
    """``moved`` queues the copy on the target device after the source's writes and waits for it, so no stream or
    thread can free or reuse the source while the copy reads it."""
    from sv_pgs.device_plan import moved

    order: list[str] = []
    cupy, Array = _recording_cupy(order)
    target = moved(cupy, Array((4, 2), 1), 0)
    assert target.device.id == 0 and target.shape == (4, 2)
    assert order == [
        "record on device 1", "device 0 waits for device 1", "copy from device 1 on device 0", "record on device 0",
        "wait for the event on device 0",
    ]


def test_a_sharded_read_hands_over_each_block_once_every_device_has_run_its_queued_work() -> None:
    from sv_pgs.device_plan import ShardedDualSource

    class Shard:
        def __init__(self, count: int) -> None:
            self.count = count

        def iter_tiles(self):
            for index in range(self.count):
                yield index, object()

    order: list[str] = []
    cupy, _array = _recording_cupy(order)
    plan = plan_blocks((0, 1), [5, 9, 4, 3], 10)
    bounds = [(0, 5), (5, 14), (14, 18), (18, 21)]
    sharded = ShardedDualSource([Shard(plan.blocks_on(position).shape[0]) for position in range(2)], plan, bounds, 10, cupy)
    for start, _stop, _tile in sharded.blocks():
        order.append(f"block {start}")
    assert order == [entry for start, _stop in bounds for entry in ("synchronize device 0", "synchronize device 1", f"block {start}")]


def test_stage2_shards_its_reads_over_the_devices_as_one_streamed_source_reads(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stage 2's reads are sharded over a budget's CUDA devices by LD block (``stage2_wiring.stage2_source``), on a model's
    training samples. Checked on the host: numpy stands in for CuPy and each device's shard is a host source,
    so the plan, the sample selection, the peer tiles and the
    threads of ``map_reduce`` run as on two devices. Every block's products are the streamed source's bit for bit, a
    read summed over the devices is within the reassociation bound of the streamed one, and a mean-field fit is the
    streamed source's to its tolerance."""
    from sv_pgs import compute_budget, dual_solve, stage2_wiring, store_block_source
    from sv_pgs.device_plan import ShardedDualSource
    from sv_pgs.full_data_fit import block_grams, covariate_residual_variance, fit_full_data, stage0_lattice
    from sv_pgs.genotype_statistics import DosageStoreTileSource, compute_genotype_statistics
    from sv_pgs.scale_mixture_ep import scale_mixture_prior
    from tests.test_full_data_fit import _BLOCK_CAP, _DRAWS, _SAMPLES, _TRAINING, _WORKSPACE_BYTES, _store

    store, covariate, targets, _genetic = _store(tmp_path / "store", 7)
    training = np.arange(_TRAINING, dtype=np.int64)
    covariates = np.column_stack([np.ones(_TRAINING), covariate[training]])
    host = _budget(())
    statistics = compute_genotype_statistics(
        DosageStoreTileSource(store, np.arange(store.n_variants)), training, covariates, targets[training, None], host,
        _BLOCK_CAP, tmp_path / "ld",
    )
    host_source = store_block_source.StoreGenotypeBlockSource

    def host_shard(store, block_rows, block_indices, means, scales, _device_budget, workspace_bytes, sample_indices=None, code_cache=None, codes=None):
        return host_source(store, block_rows, block_indices, means, scales, host, workspace_bytes, sample_indices, code_cache, codes)

    monkeypatch.setattr(compute_budget, "_try_import_cupy", lambda: np)
    monkeypatch.setattr(store_block_source, "StoreGenotypeBlockSource", host_shard)
    streamed = stage2_wiring.stage2_source(store, statistics, host, _WORKSPACE_BYTES, training)
    sharded = stage2_wiring.stage2_source(store, statistics, _budget((0, 1)), _WORKSPACE_BYTES, training)
    assert isinstance(sharded, ShardedDualSource) and isinstance(streamed, dual_solve.StreamedDualSource)
    assert sharded.sample_count == streamed.sample_count == _TRAINING and sharded.variant_count == streamed.variant_count
    assert len(set(sharded.plan.block_devices.tolist())) == 2 and sharded.block_bounds == streamed.block_bounds

    generator = np.random.default_rng(5)
    right = generator.standard_normal((sharded.variant_count, 2))
    left = generator.standard_normal((_TRAINING, 2))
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

    total = sharded.map_reduce(work, {"left": left}, {"right": right}, tuple(left.shape))
    sequential = streamed.map_reduce(work, {"left": left}, {"right": right}, tuple(left.shape))
    assert np.all(np.abs(total - sequential) <= reassociation_bound(images, np))

    # A mean-field fit on each source: the sharded one's reads differ from the streamed one's only by the order a read's
    # devices are summed in.
    mask = np.zeros((_SAMPLES, 1))
    mask[training, 0] = 1.0
    store_covariates = np.column_stack([np.ones(_SAMPLES), covariate])
    members = statistics.active_rows.shape[0]
    noise = float(covariate_residual_variance(targets[:, None], mask, store_covariates)[0])
    nodes, floor, top = stage0_lattice(statistics, 0, noise, np.zeros(members), 0.5 / _DRAWS)
    prior = scale_mixture_prior(
        class_index=np.zeros(members, dtype=np.int64), log_variance_offset=np.zeros(members), annotation_design=np.zeros((members, 0)),
        annotation_groups=(), nodes=nodes, floor=floor, top=top,
    )
    means = []
    for source in (streamed, sharded):
        gaussian = dual_solve.DualGaussian(
            source=source, training=np.ones((_TRAINING, 1)), targets=targets[training, None], offsets=np.zeros((_TRAINING, 1)),
            covariates=covariates, grams=block_grams(statistics), probe_count=_DRAWS, seed=11, probe_sample_indices=training,
        )
        fit = fit_full_data(gaussian=gaussian, statistics=statistics, prior=prior, draw_count=_DRAWS, working_bytes=1 << 22, seed=13)
        means.append(fit.member_mean[:, 0])
    assert np.corrcoef(*means)[0, 1] > 0.999
