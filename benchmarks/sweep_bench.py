"""Seconds per mean-field sweep (``device_sweep.PanelSweeps``) on held int8 codes, synthetic, on one GPU by default:

    python -m benchmarks.sweep_bench [--samples 44000] [--members 524288] [--blocks 28] [--devices 1]

The blocks are planned over the devices as Stage 2 plans them (``device_plan.plan_blocks``), one piece per block. Three
sweeps of three models (the first builds the panel Grams; the next two are timed as the warm sweeps a solve repeats); one
with every launch made to an empty kernel with the same arguments, the host's share (the launches' submissions, the
Grams' stacking: where it is below the full sweep's time the GPU is the bottleneck); one of model 0
alone and two of nine models (three groups' models read in one pass of the codes), model 0 the same to the bit in each.

Each warm time is extrapolated per member to the All of Us whole-genome fits' 1.0e6 members [real], three models a
group [real]: a sweep's work is per panel, and every panel has the same work. The codes are uniform random int8 (no
participant data; a panel's chain does not depend on their values), 146 lattice nodes and 21 covariates [real], 44,000
samples [real: 1.7e4 to 4.4e4 per group], blocks of ~18,700 members (1.0e6 members in ~55 LD blocks [real]). At the
defaults the codes take 23 GB of one A100-40GB. Checks print PASS/FAIL with their times, a failure fails the command.
"""
from __future__ import annotations

import argparse
import time

from benchmarks.gpu_smoke import Checks, _require

# Scenario sizes belong to this benchmark, not to the inference package.
SAMPLES = 44_000
MEMBERS = 524_288
BLOCKS = 28
DEVICES = 1
MODELS = 3
WIDE_MODELS = 9
NODES = 146
COVARIATES = 21
WHOLE_GENOME_MEMBERS = 1_000_000
WORKSPACE_BYTES = 1 << 26
CODE_ROWS_PER_DRAW = 1024
GRAM_COLUMNS = 2048
MASK_FRACTIONS = (0.9, 0.8, 0.7)
EMPTY_SOURCE = 'extern "C" __global__ void empty_step() {}'


class _Shard:
    """One device's blocks as ``device_plan.ShardedDualSource`` reads a shard: its held tiles, in plan order."""

    def __init__(self, tiles):
        self.tiles = tiles

    def iter_tiles(self):
        yield from enumerate(self.tiles)

    def holds_codes(self):
        return True


def _problem(xp, device_ids, samples, members, blocks, models):
    """Codes on their devices; ``models`` models' masks, priors and starting residuals (synthetic)."""
    import numpy as np
    from sv_pgs.code_products import CodeBlockTile
    from sv_pgs.compute_budget import _cupy_device_context
    from sv_pgs.device_plan import ShardedDualSource, plan_blocks

    rng = np.random.default_rng(29)
    widths = [members // blocks + (index < members % blocks) for index in range(blocks)]
    plan = plan_blocks(device_ids, widths, samples)
    shard_tiles = [[] for _device in device_ids]
    bounds, member_blocks, devices = [], [], []
    start = 0
    for block, width in enumerate(widths):
        position = int(plan.block_devices[block])
        device = plan.device_ids[position]
        with _cupy_device_context(xp, device):
            generator = xp.random.RandomState(block)
            codes = xp.empty((width, samples), dtype=xp.int8)
            means, scales = xp.empty(width), xp.empty(width)
            for first in range(0, width, CODE_ROWS_PER_DRAW):
                last = min(first + CODE_ROWS_PER_DRAW, width)
                drawn = generator.randint(-60, 61, size=(last - first, samples), dtype=xp.int32).astype(xp.float64)
                codes[first:last] = drawn.astype(xp.int8)
                means[first:last], scales[first:last] = drawn.mean(axis=1), drawn.std(axis=1)
                del drawn
            shard_tiles[position].append(CodeBlockTile(codes, means, scales, xp, WORKSPACE_BYTES))
            del codes
        bounds.append((start, start + width))
        member_blocks.append(np.arange(start, start + width))
        devices.append(device)
        start += width
    sharded = ShardedDualSource([_Shard(tiles) for tiles in shard_tiles], plan, bounds, samples, xp)
    covariates = np.column_stack([np.ones(samples), rng.normal(size=(samples, COVARIATES - 1))])
    masks = np.stack([(rng.random(samples) < MASK_FRACTIONS[model % len(MASK_FRACTIONS)]).astype(np.float64) for model in range(models)])
    pinvs, residuals = [], []
    for model in range(models):
        masked = covariates * masks[model][:, None]
        pinv = np.linalg.pinv(masked.T @ masked)
        target = rng.normal(size=samples) * masks[model]
        residuals.append(target - masked @ (pinv @ (masked.T @ target)))
        pinvs.append(pinv)
    grid = np.linspace(np.log(1e-6), 0.0, NODES)
    log_density = rng.normal(size=(models, 1, NODES))
    log_density -= np.log(np.exp(log_density).sum(axis=2, keepdims=True))
    return dict(
        sharded=sharded, bounds=bounds, devices=devices, member_blocks=member_blocks, covariates=covariates, masks=masks, pinvs=pinvs,
        residuals=np.stack(residuals), grid=grid, log_density=log_density, log_scale=rng.normal(-2.0, 0.5, (members, models)),
        # ||x_j||^2 over a model's training rows for standardized columns; the projection's small share left out.
        squares=np.tile(masks.sum(axis=1), (members, 1)),
        noise=np.ones(models),
    )


class _Empty:
    """A kernel's launches made to an empty one with the same grid, block, shared memory and arguments (the driver reads
    a kernel's parameters from its image, so the empty kernel ignores them; CuPy packs every one)."""

    def __init__(self, cupy, kernel):
        self._empty, self._kernel = cupy.RawKernel(EMPTY_SOURCE, "empty_step"), kernel

    def __getattr__(self, name):
        return getattr(self._kernel, name)

    def __call__(self, *launch, **options):
        self._empty(*launch, **options)


def _bench(samples, members, blocks, devices):
    import cupy
    import numpy as np
    from sv_pgs.device_plan import native_blocks
    from sv_pgs.device_sweep import PANEL, CudaPanelKernels, PanelGrams, PanelSweeps, SweepLayout

    device_ids = tuple(range(min(devices, int(cupy.cuda.runtime.getDeviceCount()))))
    _require(bool(device_ids), "no CUDA GPU visible")
    cupy.cuda.Device(0).use()

    def synchronize():
        for device_id in device_ids:
            cupy.cuda.Device(device_id).synchronize()

    checks = Checks(synchronize)
    problem = checks.run(
        f"synthetic codes ({members} members x {samples} samples on {len(device_ids)} GPUs)",
        lambda: _problem(cupy, device_ids, samples, members, blocks, WIDE_MODELS),
    )
    if problem is None:
        return 1
    layout = SweepLayout(
        cupy, problem["devices"], problem["member_blocks"], problem["bounds"], np.arange(members), np.ones(members), np.zeros(members, dtype=np.int64),
        lambda width: iter(((0, width),)), problem["covariates"],
    )
    panels = sum(-(-(last - first) // PANEL) for block in layout.blocks for first, last in block.pieces)
    kernels, empty = CudaPanelKernels(cupy, NODES), CudaPanelKernels(cupy, NODES)
    empty._kernels = {name: _Empty(cupy, kernel) for name, kernel in kernels._kernels.items()}
    times, first = {}, {}

    def start(models):
        return PanelSweeps(
            cupy, kernels, layout, grams=PanelGrams(), keys=[(model, b"") for model in range(models)], masks=problem["masks"][:models],
            residuals=problem["residuals"][:models], log_density=problem["log_density"][:models], grid=problem["grid"],
            log_scale=problem["log_scale"][:, :models], squares=problem["squares"][:, :models], mean=np.zeros((members, models)),
            covariate_pinvs=[cupy.asarray(pinv) for pinv in problem["pinvs"][:models]], gram_columns=lambda width: GRAM_COLUMNS,
        )

    def sweep(run, label):
        started = time.perf_counter()
        residuals, totals = run.sweep(native_blocks(problem["sharded"], cupy), problem["noise"][:len(run._keys)])
        synchronize()
        times[label] = time.perf_counter() - started
        _require(np.all(np.isfinite(totals)), "a sweep is not finite")
        return residuals, totals

    def model_0(run, label):
        """Model 0's (residual, totals, moments) after a sweep, copied."""
        residuals, totals = sweep(run, label)
        started = time.perf_counter()
        moments = run.moments()
        times[f"{label} moments"] = time.perf_counter() - started
        return {"residual": residuals[0].copy(), "totals": totals[0].copy(), **{name: values[:, 0].copy() for name, values in moments.items()}}

    def as_first(run, label):
        for name, values in model_0(run, label).items():
            np.testing.assert_array_equal(values, first[name], err_msg=name)

    run = start(MODELS)
    checks.run(f"sweep 1 of {MODELS} models (builds the panel Grams)", lambda: first.update(model_0(run, "cold")))
    checks.run(f"sweep 2 of {MODELS} models", lambda: sweep(run, "warm 2"))
    checks.run(f"sweep 3 of {MODELS} models", lambda: sweep(run, "warm 3"))
    run._kernels = empty
    checks.run("the host's share (every launch made to an empty kernel)", lambda: sweep(run, "host"))
    checks.run(f"model 0 alone is its sweep among {MODELS}, bit for bit", lambda: as_first(start(1), "alone"))
    del run
    wide = start(WIDE_MODELS)
    checks.run(f"sweep 1 of {WIDE_MODELS} models: model 0 is its sweep among {MODELS}, bit for bit", lambda: as_first(wide, "wide cold"))
    checks.run(f"sweep 2 of {WIDE_MODELS} models", lambda: sweep(wide, "wide"))
    if checks.failures:
        return 1
    warm, scale = min(times["warm 2"], times["warm 3"]), WHOLE_GENOME_MEMBERS / members
    print(f"INFO {members} members in {panels} panels over {blocks} blocks, {samples} samples, {NODES} nodes, {COVARIATES} covariates, "
          f"{len(device_ids)} device(s) ({cupy.cuda.runtime.getDeviceProperties(0)['name'].decode()})")
    for models, label, seconds in ((MODELS, "cold", times["cold"]), (MODELS, "warm", warm), (MODELS, "host share", times["host"]), (MODELS, "moments to the host", times["cold moments"]),
                                   (WIDE_MODELS, "cold", times["wide cold"]), (WIDE_MODELS, "warm", times["wide"])):
        print(f"INFO {models} models, {label}: {seconds:.3f} s a sweep ({1e6 * seconds / panels:.1f} us a panel)")
    print(f"RESULT seconds per sweep at {WHOLE_GENOME_MEMBERS:.1e} members, {samples} samples: {warm * scale:.2f} s for {MODELS} models, "
          f"{times['wide'] * scale:.2f} s for {WIDE_MODELS}", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=int, default=SAMPLES)
    parser.add_argument("--members", type=int, default=MEMBERS)
    parser.add_argument("--blocks", type=int, default=BLOCKS)
    parser.add_argument("--devices", type=int, default=DEVICES, help="GPUs to plan the blocks over (default: 1)")
    args = parser.parse_args(argv)
    return _bench(args.samples, args.members, args.blocks, args.devices)


if __name__ == "__main__":
    raise SystemExit(main())
