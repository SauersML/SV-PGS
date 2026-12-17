"""How every visible CUDA device shares Stage 2's genotype work: each LD block lives on one device.

* :func:`plan_blocks` gives each block to one device, longest first onto the least loaded (Graham's rule: at most
  ``4/3 - 1/(3D)`` times the best makespan for ``D`` devices). A block's load is its width times the sample count.
* :class:`ShardedDualSource` is a ``dual_solve.DualTileSource`` over one tile source per device. ``blocks()`` moves operands
  and results between the home device and a block's own; ``read`` and ``fill`` work on all devices at once.

A block's integer products are the same bits on any device. ``read`` sums the devices' images in device order, so its
result is deterministic, and it differs from one device's sum by at most twice ``gamma_(B-1) * sum_b |image_b|`` over ``B``
blocks (Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., eq. 4.4; ``reassociation_bound`` in
tests/oracles.py).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextvars
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterator, Sequence

import numpy as np
from numpy.typing import NDArray

from sv_pgs import gpu_guard
from sv_pgs.compute_budget import ComputeBudget, _cupy_device_context
from sv_pgs.dual_solve import BlockWork, DualTileSource, run_blocks
from sv_pgs.progress import log
from sv_pgs.shared_codes import HeldRecords


@dataclass(frozen=True, slots=True)
class DevicePlan:
    """Which device reads each LD block: ``block_devices[b]`` is a position in ``device_ids``."""

    device_ids: tuple[int, ...]
    block_devices: NDArray[np.int64]
    loads: tuple[int, ...]

    def blocks_on(self, position: int) -> NDArray[np.int64]:
        """The blocks of one device, ascending."""
        return np.flatnonzero(self.block_devices == position).astype(np.int64)

    def describe(self) -> str:
        total = sum(self.loads)
        shares = ", ".join(
            f"device {device_id}: {int(np.sum(self.block_devices == position))} blocks, {load / total:.1%} of the work"
            for position, (device_id, load) in enumerate(zip(self.device_ids, self.loads, strict=True))
        ) if total else "no blocks"
        return f"{len(self.device_ids)} device(s): {shares}"


def plan_blocks(device_ids: Sequence[int], block_widths: Sequence[int], sample_count: int) -> DevicePlan:
    """Graham's longest-processing-time rule: blocks widest first onto the least loaded device
    (ties: the lower device position, then the lower block index)."""
    if not device_ids:
        raise ValueError("a device plan needs at least one device")
    widths = np.asarray(block_widths, dtype=np.int64)
    if widths.ndim != 1 or np.any(widths <= 0):
        raise ValueError("block widths must be positive")
    loads = [0] * len(device_ids)
    block_devices = np.empty(widths.shape[0], dtype=np.int64)
    for block in sorted(range(widths.shape[0]), key=lambda index: (-int(widths[index]), index)):
        position = min(range(len(device_ids)), key=lambda index: (loads[index], index))
        block_devices[block] = position
        loads[position] += int(widths[block]) * int(sample_count)
    return DevicePlan(tuple(int(device_id) for device_id in device_ids), block_devices, tuple(loads))


def devices_for_blocks(budget: ComputeBudget, block_count: int) -> ComputeBudget:
    """``budget`` over as many of its devices as there are blocks, the first ones: Graham's rule (``plan_blocks``) gives
    each of the first devices one block before any device a second, so with fewer blocks than devices the later ones
    would hold no block, and a shard of no block has no rows to read (chr22's HapMap3 sites are one block)."""
    count = min(len(budget.device_ids), block_count)
    return replace(
        budget, device_ids=budget.device_ids[:count], device_names=budget.device_names[:count], device_bytes=budget.device_bytes[:count],
        device_compute_capabilities=budget.device_compute_capabilities[:count],
    )


def _current_device(cupy: Any) -> int:
    """The current CUDA device, 0 on an array module with no devices (numpy standing in for CuPy)."""
    runtime = getattr(getattr(cupy, "cuda", None), "runtime", None)
    return int(runtime.getDevice()) if runtime is not None else 0


def block_devices(source: Any, cupy: Any) -> list[int]:
    """Each block's device: a sharded source's plan, else the current device for every block."""
    if isinstance(source, ShardedDualSource):
        return [int(source.plan.device_ids[int(position)]) for position in source.plan.block_devices]
    return [_current_device(cupy)] * len(source.block_bounds)


@gpu_guard.traced
def moved(cupy: Any, values: Any, device_id: int) -> Any:
    """``values``, a cupy array on any device or a numpy array, as a contiguous array on ``device_id``, copied after the work that wrote
    them on their own device and before this returns. A copy between devices is waited for, as every device is after each block of a
    sharded read and before a pool settles: with one left in flight, fits on two devices fail now and then with cudaErrorLaunchFailure."""
    if isinstance(values, np.ndarray):
        with _cupy_device_context(cupy, device_id):
            return cupy.asarray(values)
    source_device = int(values.device.id)
    if source_device == device_id:
        return values
    with _cupy_device_context(cupy, source_device):
        contiguous = cupy.ascontiguousarray(values)
        written = cupy.cuda.Event()
        written.record()
    with _cupy_device_context(cupy, device_id):
        stream = cupy.cuda.get_current_stream()
        stream.wait_event(written)
        target = cupy.empty(contiguous.shape, dtype=contiguous.dtype)
        target.data.copy_from_device_async(contiguous.data, contiguous.nbytes, stream)
        copied = cupy.cuda.Event()
        copied.record(stream)
    # the source buffer outlives the copy, whichever stream or thread frees or reuses it
    copied.synchronize()
    return target


def _synchronize_devices(cupy: Any, device_ids: Any) -> None:
    """Wait for every stream of each of ``device_ids``; nothing on an array module with no devices (numpy, which stands in
    for CuPy where the sharded source is checked on the host)."""
    device = getattr(getattr(cupy, "cuda", None), "Device", None)
    if device is None:
        return
    for device_id in device_ids:
        device(int(device_id)).synchronize()


class _PeerOperand:
    """A read's sample-side operand, prepared once per device on first use there."""

    def __init__(self, left: Any, relative_error: float) -> None:
        self.left = left
        self.relative_error = relative_error
        self.prepared: dict[int, Any] = {}


class _PeerTile:
    """A tile on ``device_id`` whose inputs and outputs live on ``home_id`` (``dual_solve.DualTile``)."""

    def __init__(self, tile: Any, device_id: int, home_id: int, cupy: Any) -> None:
        self._tile = tile
        self._device_id = device_id
        self._home_id = home_id
        self._cupy = cupy

    def _there(self, values: Any) -> Any:
        return moved(self._cupy, values, self._device_id)

    def _home(self, values: Any) -> Any:
        return moved(self._cupy, values, self._home_id)

    def _run(self, method: Callable[..., Any], *arguments: Any) -> Any:
        with _cupy_device_context(self._cupy, self._device_id):
            return self._home(method(*arguments))

    @property
    def means(self) -> Any:
        return self._home(self._tile.means)

    def sample_operand(self, left: Any, relative_error: float) -> _PeerOperand:
        return _PeerOperand(left, relative_error)

    @gpu_guard.traced
    def rmatmat(self, left: Any) -> Any:
        if not isinstance(left, _PeerOperand):
            return self._run(self._tile.rmatmat, self._there(left))
        if self._device_id not in left.prepared:
            with _cupy_device_context(self._cupy, self._device_id):
                left.prepared[self._device_id] = self._tile.sample_operand(self._there(left.left), left.relative_error)
        return self._run(self._tile.rmatmat, left.prepared[self._device_id])

    @gpu_guard.traced
    def matmat(self, right: Any) -> Any:
        return self._run(self._tile.matmat, self._there(right))

    @gpu_guard.traced
    def accumulate_matmat(self, right: Any, image: Any, relative_error: float) -> None:
        with _cupy_device_context(self._cupy, self._device_id):
            partial = self._cupy.zeros(tuple(image.shape), dtype=image.dtype)
            self._tile.accumulate_matmat(self._there(right), partial, relative_error)
        image += self._home(partial)

    @gpu_guard.traced
    def weighted_column_squares(self, weights: Any) -> Any:
        return self._run(self._tile.weighted_column_squares, self._there(weights))

    @gpu_guard.traced
    def weighted_row_squares(self, weights: Any) -> Any:
        return self._run(self._tile.weighted_row_squares, self._there(weights))

    @gpu_guard.traced
    def columns(self, local: Any) -> Any:
        return self._run(self._tile.columns, self._there(local))


class ShardedDualSource(DualTileSource):
    """A ``dual_solve.DualTileSource`` whose LD blocks are spread over several CUDA devices by a
    :class:`DevicePlan`. ``shards[position]`` (a ``store_block_source.StoreGenotypeBlockSource`` on
    that device) streams the blocks of ``plan.device_ids[position]`` in ascending order; the home device, where callers
    keep their operands, is ``plan.device_ids[0]``."""

    def __init__(self, shards: Sequence[Any], plan: DevicePlan, block_bounds: Sequence[tuple[int, int]], sample_count: int, cupy: Any) -> None:
        if len(shards) != len(plan.device_ids):
            raise ValueError("one shard per planned device")
        if len(block_bounds) != plan.block_devices.shape[0]:
            raise ValueError("one planned device per block")
        previous = 0
        for start, stop in block_bounds:
            if start != previous or stop <= start:
                raise ValueError("blocks must tile the variant axis contiguously, in order")
            previous = stop
        self._shards = list(shards)
        self.plan = plan
        self.block_bounds = [(int(start), int(stop)) for start, stop in block_bounds]
        self.variant_count = previous
        self.sample_count = int(sample_count)
        self.array_module = cupy
        self._cupy = cupy
        self.home_id = plan.device_ids[0]

    @classmethod
    def from_statistics(
        cls, codes: Any, statistics: Any, budget: ComputeBudget, workspace_bytes: int,
    ) -> ShardedDualSource:
        """One Stage 0 pass's reduced LD blocks over every device of ``budget``, each device taking its own from the fit's ``codes``
        (``training_codes.TrainingCodes``). They do so at once, so each plans with an equal share of the host's memory."""
        from sv_pgs.compute_budget import _try_import_cupy
        from sv_pgs.store_block_source import StoreGenotypeBlockSource, reduced_block_layout

        if budget.device_kind != "cuda":
            raise ValueError("a sharded source needs CUDA devices; one host source serves the CPU")
        cupy = _try_import_cupy()
        if cupy is None:
            raise RuntimeError("the compute budget names CUDA devices but CuPy cannot be imported")
        block_rows, block_indices, means, scales = reduced_block_layout(statistics)
        budget = devices_for_blocks(budget, len(block_rows))
        plan = plan_blocks(budget.device_ids, [rows.shape[0] for rows in block_rows], codes.people)
        log(f"  device plan: {plan.describe()}")
        shard_host_bytes = budget.host_bytes // len(budget.device_ids)
        shards = []
        for position, device_id in enumerate(budget.device_ids):
            blocks = plan.blocks_on(position)
            shard_budget = replace(
                budget,
                device_ids=(device_id,),
                device_names=(budget.device_names[position],),
                device_bytes=(budget.device_bytes[position],),
                device_compute_capabilities=(budget.device_compute_capabilities[position],),
                host_bytes=shard_host_bytes,
            )
            with _cupy_device_context(cupy, device_id):
                shards.append(StoreGenotypeBlockSource(
                    codes,
                    [block_rows[block] for block in blocks],
                    [block_indices[block] for block in blocks],
                    np.concatenate([means[block] for block in blocks]),
                    np.concatenate([scales[block] for block in blocks]),
                    shard_budget,
                    workspace_bytes,
                ))
        bounds = [(int(indices[0]), int(indices[-1]) + 1) for indices in block_indices]
        return cls(shards, plan, bounds, shards[0].sample_count, cupy)

    def _on_every_device(self, name: str, work: Callable[[int], Any]) -> list[Any]:
        """``work(position)`` on all devices at once, each on a thread in its device's context, with its queued work run at the end; the
        results in device order. A thread runs in a copy of this one's context: a new one has no memory scope (``memory_broker``), and
        its reads would go unbudgeted."""

        def on_device(position: int) -> Any:
            device_id = self.plan.device_ids[position]
            with _cupy_device_context(self._cupy, device_id):
                result = work(position)
                _synchronize_devices(self._cupy, (device_id,))
                return result

        with ThreadPoolExecutor(len(self._shards), thread_name_prefix=name) as pool:
            running = [pool.submit(contextvars.copy_context().run, on_device, position) for position in range(len(self._shards))]
        return [device.result() for device in running]

    def held_records(self) -> HeldRecords:
        """The records of all blocks in their order, whichever card has them."""
        shards = [shard.held_records() for shard in self._shards]
        parts, following = [], [0] * len(shards)
        for position in self.plan.block_devices.tolist():
            shard, number = shards[position], following[position]
            following[position] += 1
            here = slice(*shard.borders[number : number + 2].tolist())
            parts.append((shard.places[here], shard.means[here], shard.scales[here]))
        places, means, scales = (np.concatenate(values) for values in zip(*parts, strict=True))
        return HeldRecords(shards[0].codes, places, np.array([0, *(stop for _start, stop in self.block_bounds)]), means, scales, self.plan.device_ids, None)

    def fill(self) -> bool:
        """Every shard's genotypes read now, all devices at once (``StoreGenotypeBlockSource.fill``); whether every device keeps its own. A
        first read through ``native_blocks`` would fill one device at a time."""
        return all(self._on_every_device("stage2-fill", lambda position: self._shards[position].fill()))

    def blocks(self) -> Iterator[tuple[int, int, Any]]:
        """Every block in variant order, as a tile that takes and returns home-device arrays, each handed over once every
        device has run what was queued before it (``moved``)."""
        for start, stop, tile, device_id in self.native_blocks():
            _synchronize_devices(self._cupy, self.plan.device_ids)
            yield start, stop, _PeerTile(tile, device_id, self.home_id, self._cupy)

    def native_blocks(self) -> Iterator[tuple[int, int, Any, int]]:
        """Every block in variant order on its own device: (start, stop, tile, device_id), the tile valid until the next block is asked for.
        The caller enters the device; no device context spans a yield. For work that moves its operands to the codes once a block, such
        as a mean-field sweep (work ``in_order``), where a tile of ``blocks`` would copy every product home."""
        iterators = [iter(shard.iter_tiles()) for shard in self._shards]
        for block, (start, stop) in enumerate(self.block_bounds):
            position = int(self.plan.block_devices[block])
            device_id = self.plan.device_ids[position]
            with _cupy_device_context(self._cupy, device_id):
                _local, tile = next(iterators[position])
            yield start, stop, tile, device_id
        # Each shard's read is run past its last block, as ``read``'s strict zip runs it: only there does a store source
        # record a complete read, whose resident codes then serve the later ones.
        for position, iterator in enumerate(iterators):
            with _cupy_device_context(self._cupy, self.plan.device_ids[position]):
                if next(iterator, None) is not None:
                    raise ValueError("a shard yielded more blocks than the plan gives it")

    @gpu_guard.traced
    def read(self, works: Sequence[BlockWork]) -> list[Any]:
        """``DualTileSource.read``: all devices at once, their images summed in device order on the home device. Work ``in_order`` has a
        read of its own after it, one block and so one device at a time."""
        works = [replace(work, block=gpu_guard.traced(work.block)) for work in works]
        at_once, in_order = [work for work in works if not work.in_order], [self._where_it_lies(work) for work in works if work.in_order]
        summed, ordered = iter(self._at_once(at_once) if at_once else ()), iter(self._one_by_one(in_order) if in_order else ())
        return [next(ordered if work.in_order else summed) for work in works]

    def _at_once(self, works: Sequence[BlockWork]) -> list[Any]:
        devices = self._on_every_device("stage2-device", lambda position: self._on_device(position, works))
        with _cupy_device_context(self._cupy, self.home_id):
            return [self._summed(images) for images in zip(*devices, strict=True)]

    def _one_by_one(self, works: Sequence[BlockWork]) -> list[Any]:
        blocks = ((start, stop, (tile, device_id)) for start, stop, tile, device_id in self.native_blocks())
        return run_blocks(self._cupy, self.sample_count, works, blocks, lambda values: values)

    def _on_device(self, position: int, works: Sequence[BlockWork]) -> list[Any]:
        def blocks() -> Iterator[tuple[int, int, Any]]:
            for block, (_index, tile) in zip(self.plan.blocks_on(position), self._shards[position].iter_tiles(), strict=True):
                yield *self.block_bounds[int(block)], tile

        return run_blocks(self._cupy, self.sample_count, works, blocks(), lambda values: moved(self._cupy, values, self.plan.device_ids[position]))

    def _where_it_lies(self, work: BlockWork) -> BlockWork:
        """``work`` for blocks that come as (tile, device), run on that device."""

        def block(start: int, stop: int, placed: tuple[Any, int], *arguments: Any) -> None:
            tile, device_id = placed
            with _cupy_device_context(self._cupy, device_id):
                work.block(start, stop, tile, *arguments)

        return replace(work, block=block)

    def _summed(self, images: Sequence[Any]) -> Any:
        """One work's images of every device, or the first exception among them."""
        failed = next((own for own in images if isinstance(own, Exception)), None)
        if failed is not None:
            return failed
        total, *others = images
        for own in others:
            for image, share in zip(total, own, strict=True):
                image += moved(self._cupy, share, self.home_id)
        return total
