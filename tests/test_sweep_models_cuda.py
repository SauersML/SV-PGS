"""The batched mean-field sweep (``device_sweep.PanelSweeps``) on CUDA devices: its kernels against the dense sweep
(``dense_sweep.sweep``) and the CPU's kernels (``CpuPanelKernels``) on the same problem, a model's sweep the same
but for rounding whichever models share it, a layout over two devices (the residuals handed between them) the one-device
sweep's, and the oracle's batched sweeps and calls on a store's held codes against the host oracle's."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.device_sweep import MOMENTS, PANEL, CudaPanelKernels
from sv_pgs.host_sweep import CpuPanelKernels
from tests.budgets import cpu_budget
from tests.dense_sweep import oracle_sweep
from tests.test_sweep_models import _NODES, assert_host_sweeps, assert_same_as_alone, batched_sweeps, sweep_problem

cupy = _try_import_cupy()
DEVICE_COUNT = 0 if cupy is None else int(cupy.cuda.runtime.getDeviceCount())
pytestmark = pytest.mark.skipif(DEVICE_COUNT == 0, reason="needs a CUDA device")

# A device's library adds up a product over the samples in an order that depends on how many models share it: residuals differed in
# their last digit (3e-16 of a value, A100). No restart and no store compares a model's bits across groups; what reads the sums is a
# solve's end, a gain of a fraction of a nat, and 1e-12 of the residuals of 100,000 samples moves that by about 1e-7 nats.
SHARED = 1e-12


def _assert_reference(outcomes, reference) -> None:
    for (residuals, totals, moments), (reference_residuals, reference_totals, reference_moments) in zip(outcomes, reference, strict=True):
        for name in MOMENTS:
            scale = 1.0 + np.max(np.abs(reference_moments[name]))
            np.testing.assert_allclose(moments[name], reference_moments[name], rtol=1e-10, atol=1e-12 * scale, err_msg=name)
        np.testing.assert_allclose(residuals, reference_residuals, rtol=1e-10, atol=1e-12 * np.max(np.abs(reference_residuals)))
        np.testing.assert_allclose(totals, reference_totals, rtol=1e-10, atol=1e-10 * np.max(np.abs(reference_totals)))


@pytest.mark.parametrize("nodes", [20, _NODES, 100])
@pytest.mark.parametrize("samples", [300, 20_000])
def test_the_cuda_sweep_is_the_dense_sweep_and_the_cpu_s(samples: int, nodes: int) -> None:
    """At 20,000 samples each ``panel_step`` block holds several warps (a share of the samples per multiprocessor), as
    at the fits' sizes; a chain's team is one, two and four warps at the three lattices."""
    with cupy.cuda.Device(0):
        problem = sweep_problem(cupy, 3, devices=(0, 0, 0), samples=samples, nodes=nodes)
        outcomes = batched_sweeps(cupy, CudaPanelKernels(cupy, nodes), problem, range(3), 3)
    assert_host_sweeps(problem, outcomes)
    _assert_reference(outcomes, batched_sweeps(np, CpuPanelKernels(), sweep_problem(np, 3, devices=(0, 0, 0), samples=samples, nodes=nodes), range(3), 3))


def test_a_model_s_cuda_sweep_is_the_same_whichever_models_share_it() -> None:
    with cupy.cuda.Device(0):
        problem, kernels = sweep_problem(cupy, 5, devices=(0, 0, 0)), CudaPanelKernels(cupy, _NODES)
        assert_same_as_alone(batched_sweeps(cupy, kernels, problem, range(3), 3), lambda model: batched_sweeps(cupy, kernels, problem, (model,), 3), SHARED)


def test_a_sweep_ends_with_a_model_for_every_block_the_device_holds() -> None:
    """More blocks of samples than the device holds at once, and as many models as blocks: were a block to wait for each
    model's chain, the waiting ones would fill the device and the rest never arrive."""
    with cupy.cuda.Device(0) as device:
        samples = int(device.attributes["MultiProcessorCount"]) * int(device.attributes["MaxThreadsPerMultiProcessor"])
        problem, kernels = sweep_problem(cupy, 7, devices=(0,), samples=samples, blocks=(PANEL,)), CudaPanelKernels(cupy, _NODES)
        models = -(-samples // kernels.threads(samples))
        alone = batched_sweeps(cupy, kernels, problem, (0,), 2)
        assert_same_as_alone(batched_sweeps(cupy, kernels, problem, (0,) * models, 2), lambda _model: alone, SHARED)


@pytest.mark.skipif(DEVICE_COUNT < 2, reason="needs two CUDA devices")
def test_a_sweep_over_two_devices_is_the_one_device_sweep() -> None:
    """Blocks on devices 0, 1 and 0: each block's launches on its own device, the residuals handed over between them.
    The members' arithmetic is the one-device sweep's to the bit (same kernels, same sample blocks, exact copies); the
    ELBO pieces are summed per device, so their totals agree to rounding."""
    with cupy.cuda.Device(0):
        one = batched_sweeps(cupy, CudaPanelKernels(cupy, _NODES), sweep_problem(cupy, 9, devices=(0, 0, 0)), range(3), 3)
        two = batched_sweeps(cupy, CudaPanelKernels(cupy, _NODES), sweep_problem(cupy, 9, devices=(0, 1, 0)), range(3), 3)
    for (residuals, totals, moments), (two_residuals, two_totals, two_moments) in zip(one, two):
        np.testing.assert_array_equal(two_residuals, residuals)
        np.testing.assert_allclose(two_totals, totals, rtol=1e-12, atol=1e-12 * np.max(np.abs(totals)))
        for name in MOMENTS:
            np.testing.assert_array_equal(two_moments[name], moments[name])


def _cuda_budget(device_count: int):
    from sv_pgs.compute_budget import detect_compute_budget

    budget = detect_compute_budget()
    return replace(
        budget, device_ids=budget.device_ids[:device_count], device_names=budget.device_names[:device_count],
        device_bytes=budget.device_bytes[:device_count], device_compute_capabilities=budget.device_compute_capabilities[:device_count],
    )


def _store_oracles(tmp_path: Path, budget):
    """test_full_data_fit's two-trait oracle over one store and Stage 0, built on the host and on ``budget``'s CUDA
    devices (``stage2_wiring.stage2_source``: streamed on one, sharded over two), all on Stage 0's people, as in a fit."""
    from sv_pgs.dual_solve import DualGaussian, StreamedDualSource
    from sv_pgs.full_data_fit import _FullDataMeanField, covariate_residual_variance, moment_starts, stage0_lattice
    from sv_pgs.genotype_statistics import DosageStoreTileSource, compute_genotype_statistics
    from sv_pgs.scale_mixture_ep import initial_hyperparameters, scale_mixture_prior
    from sv_pgs.stage2_wiring import stage2_source
    from sv_pgs.store_block_source import StoreGenotypeBlockSource
    from tests.stores import BLOCK_CAP, DRAWS, SAMPLES, TRAINING, WORKSPACE_BYTES, trait_store

    store, covariate, targets, genetic = trait_store(tmp_path / "store", 7)
    generator = np.random.default_rng(3)
    training = np.arange(TRAINING)
    traits = np.column_stack([targets, 0.6 * genetic - 0.2 * covariate + 0.8 * generator.standard_normal(SAMPLES)])[training]
    covariates = np.column_stack([np.ones(TRAINING), covariate[training]])
    statistics = compute_genotype_statistics(
        DosageStoreTileSource(store, np.arange(store.n_variants)), training, covariates, traits, cpu_budget(), BLOCK_CAP,
        tmp_path / "ld",
    )
    members = statistics.active_rows.shape[0]
    mask = np.ones((TRAINING, 2))
    noise = covariate_residual_variance(traits, mask, covariates)
    nodes, floor, top = stage0_lattice(statistics, 0, float(noise[0]), np.zeros(members), 0.5 / DRAWS)
    prior = scale_mixture_prior(
        class_index=np.zeros(members, dtype=np.int64), log_variance_offset=np.zeros(members), annotation_design=np.zeros((members, 0)),
        annotation_groups=(), nodes=nodes, floor=floor, top=top,
    )
    starts = [initial_hyperparameters(prior, moment.mean_variance) for moment in moment_starts(statistics, prior)]
    sources = {
        "host": StreamedDualSource(StoreGenotypeBlockSource.from_statistics(store, statistics, cpu_budget(), WORKSPACE_BYTES, training)),
        "cuda": stage2_source(store, statistics, budget, WORKSPACE_BYTES, training),
    }

    def oracle(kind: str) -> _FullDataMeanField:
        gaussian = DualGaussian(
            source=sources[kind], training=mask, targets=traits, covariates=covariates,
        )
        return _FullDataMeanField(gaussian, statistics, prior, DRAWS, 1 << 22, 13, noise)

    return oracle, starts


@pytest.mark.parametrize("devices", [1, 2])
def test_the_oracle_s_batched_sweeps_and_calls_on_held_codes_are_the_host_oracle_s(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, devices: int) -> None:
    from sv_pgs import full_data_fit
    from sv_pgs.memory_broker import memory_scope

    monkeypatch.setattr(full_data_fit, "card_codes", lambda *_given: None)  # in panels on one card, too
    if DEVICE_COUNT < devices:
        pytest.skip("needs two CUDA devices")
    budget = _cuda_budget(devices)
    # Inside the fit's ledger, as the fits run: the panel Grams are admitted to each device's own pool.
    with memory_scope(budget):
        _batched_sweeps_and_calls(*_store_oracles(tmp_path, budget))


def _batched_sweeps_and_calls(oracle_of, starts) -> None:
    host, device = oracle_of("host"), oracle_of("cuda")
    requests = {0: starts[0], 1: starts[1]}
    for _sweep in range(3):
        expected = {model: oracle_sweep(host, model, hyperparameters) for model, hyperparameters in requests.items()}
        swept = device._sweeps(requests)
        device._fetch_moments()
        for model in requests:
            np.testing.assert_allclose(swept[model][1:], expected[model][1:], rtol=1e-9)
            assert swept[model][0] == pytest.approx(expected[model][0], rel=1e-9, abs=1e-9 * expected[model][3])
            for name in MOMENTS:
                values = getattr(host, name)[:, model]
                np.testing.assert_allclose(getattr(device, name)[:, model], values, rtol=1e-9, atol=1e-11 * (1.0 + np.max(np.abs(values))), err_msg=name)
    assert device.passes == 3
    # Whole calls (the second adds the cold solves): the same fixed points to the smoke tolerance of a fit.
    host, device = oracle_of("host"), oracle_of("cuda")
    for _call in range(2):
        assert all(point is not None for point in host(list(starts))) and all(point is not None for point in device(list(starts)))
        np.testing.assert_allclose(device.mean, host.mean, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(device.noise, host.noise, rtol=1e-4)
