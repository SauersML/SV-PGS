"""The batched mean-field sweep (``device_sweep.PanelSweeps``) on the host, through the CPU's kernels
(``CpuPanelKernels``): each model's sweep is the dense sweep (``dense_sweep.sweep``) on its own projected design, to
rounding; a model's sweep is the same to the bit whichever models share it; and the oracle's side-by-side solves
(``full_data_fit._FullDataMeanField._solve_models``) reach, bit for bit, the states its one-model solves reach.

numpy stands in for CuPy (``compute_budget._cupy_device_context`` needs no device there), so a layout over two device
ids runs its blocks, hand-offs and per-device sums as on two GPUs; the CUDA kernels are checked against the same
dense sweep and the CPU's in test_sweep_models_cuda."""
from __future__ import annotations

import contextlib
import copy
from pathlib import Path

import numba
import numpy as np
import pytest

from sv_pgs import full_data_fit, host_sweep
from sv_pgs.code_products import CodeBlockTile
from sv_pgs.device_sweep import MOMENTS, PANEL, PanelGrams, PanelSweeps, SweepLayout
from sv_pgs.dual_solve import covariate_whitener
from sv_pgs.host_sweep import CpuPanelKernels
from tests.dense_sweep import oracle_sweep, sweep

# Three blocks of 70, 45 and 90 columns, every fifth column of each also a second (signed) tie member; pieces of 100
# members and Grams decoded 64 columns at a time, so pieces end in partial panels and Gram chunks end mid-piece.
_BLOCKS = (70, 45, 90)
_PIECE = 100
_GRAM_COLUMNS = 2 * PANEL
_SAMPLES = 300
_NODES = 37


@pytest.fixture(autouse=True)
def blocks_of_64_samples(monkeypatch: pytest.MonkeyPatch) -> None:
    """A core's cache holds more samples than these problems have."""
    monkeypatch.setattr(host_sweep, "_block_side", lambda: 64)
    assert CpuPanelKernels().threads(_SAMPLES) == 64


def sweep_problem(
    xp, seed: int, devices: tuple[int, ...] = (0, 1, 0), samples: int = _SAMPLES, blocks: tuple[int, ...] = _BLOCKS, collinear: float = 0.0,
    nodes: int = _NODES,
):
    """Codes, members and three models' metrics, priors and starting residuals; the tiles on ``xp``'s devices
    (``devices`` per block) and each model's dense projected design (host) for the reference. ``collinear`` (if not
    0) makes the second covariate the first block's first column to within that fraction of its scale."""
    rng = np.random.default_rng(seed)
    tiles, bounds, member_blocks, groups, signs, dense_columns = [], [], [], [], [], []
    start = member = 0
    for index, size in enumerate(blocks):
        codes = rng.integers(-60, 61, size=(size, samples)).astype(np.int8)
        # correlated neighbours: the within-panel Gram terms carry real weight
        codes[1::2] = np.where(rng.random((size // 2, samples)) < 0.8, codes[0::2][: size // 2], codes[1::2])
        means = codes.mean(axis=1) + rng.normal(0.0, 0.1, size)
        scales = codes.std(axis=1) * rng.uniform(0.8, 1.2, size)
        dense_columns.append((codes.T - means) / scales)
        device = devices[index]
        if xp is np:
            tiles.append(CodeBlockTile(codes, means, scales, np, 1 << 24))
        else:
            with xp.cuda.Device(device):
                tiles.append(CodeBlockTile(xp.asarray(codes), xp.asarray(means), xp.asarray(scales), xp, 1 << 24))
        block_groups = np.concatenate([np.arange(size), np.arange(0, size, 5)]) + start
        block_signs = np.concatenate([np.ones(size), np.where(rng.random(-(-size // 5)) < 0.5, -1.0, 1.0)])
        count = block_groups.shape[0]
        groups.append(block_groups)
        signs.append(block_signs)
        member_blocks.append(rng.permutation(np.arange(member, member + count)))
        bounds.append((start, start + size))
        start += size
        member += count
    group, sign = np.concatenate(groups), np.concatenate(signs)
    design = np.concatenate(dense_columns, axis=1)[:, group] * sign
    members = group.shape[0]
    classes = rng.integers(0, 2, members).astype(np.int64)
    covariates = np.column_stack([np.ones(samples), rng.normal(size=(samples, 2))])
    if collinear:
        covariates[:, 1] = dense_columns[0][:, 0] + collinear * rng.normal(size=samples)
    training = rng.random((samples, 2)) < 0.85
    # Two quantitative models' training masks and a binary model's root weights sqrt(omega) on its training rows.
    masks = np.stack([training[:, 0], training[:, 1], np.where(training[:, 0], rng.uniform(0.2, 0.5, samples), 0.0)]).astype(np.float64)
    models = masks.shape[0]
    columns, factors, regressions, projected, residuals = np.concatenate(dense_columns, axis=1), [], [], [], []
    for model in range(models):
        masked_covariates = covariates * masks[model][:, None]
        factor = covariate_whitener(np, masked_covariates)
        factors.append(factor)
        regressions.append((columns * masks[model][:, None]).T @ masked_covariates @ factor)

        def project(values, masked_covariates=masked_covariates, factor=factor, mask=masks[model]):
            masked = values * mask.reshape((-1,) + (1,) * (values.ndim - 1))
            return masked - masked_covariates @ (factor @ (factor.T @ (masked_covariates.T @ masked)))

        projected.append(project(design))
        residuals.append(project(design @ np.where(rng.random(members) < 0.1, rng.normal(0.0, 0.3, members), 0.0) + rng.normal(size=samples)))
    # Each model's own lattice.
    grid = np.linspace(np.log(1e-5), np.log(0.5), nodes) + 0.1 * np.arange(models)[:, None, None] * np.ones((1, 2, 1))
    log_density = rng.normal(size=(models, 2, nodes))
    log_density -= np.log(np.exp(log_density).sum(axis=2, keepdims=True))
    return dict(
        tiles=tiles, bounds=bounds, devices=devices, member_blocks=member_blocks, group=group, sign=sign, classes=classes,
        covariates=covariates, masks=masks, factors=factors, regressions=regressions, projected=projected, residuals=np.stack(residuals), grid=grid,
        log_density=log_density, log_scale=rng.normal(0.0, 0.3, (members, models)),
        squares=np.column_stack([np.sum(values * values, axis=0) for values in projected]), noise=np.array([0.9, 1.1, 1.0]),
    )


def _pieces(count: int):
    for first in range(0, count, _PIECE):
        yield first, min(first + _PIECE, count)


def _layout(xp, problem) -> SweepLayout:
    return SweepLayout(xp, problem["devices"], problem["member_blocks"], problem["bounds"], problem["group"], problem["sign"], problem["classes"], _pieces, problem["covariates"])


def batched_sweeps(xp, kernels, problem, models, count, grams=None):
    """``count`` batched sweeps of ``models`` (columns of the problem's model axis) from zero moments and the problem's
    residuals: each sweep's (residuals, totals, moments)."""
    columns, layout = list(models), _layout(xp, problem)
    grams = PanelGrams() if grams is None else grams

    def sweeps(mean, residuals):
        return PanelSweeps(
            xp, kernels, layout, grams=[grams] * len(columns), names=columns, masks=problem["masks"][columns], residuals=residuals,
            log_density=problem["log_density"][columns], grid=problem["grid"][columns], log_scale=problem["log_scale"][:, columns],
            squares=problem["squares"][:, columns], mean=mean, covariate_factors=[xp.asarray(problem["factors"][model]) for model in columns],
            regressions=[problem["regressions"][model] for model in columns], gram_columns=lambda: _GRAM_COLUMNS, every_panel=True,
        )

    def tiles():
        return ((start, stop, tile, device) for (start, stop), tile, device in zip(problem["bounds"], problem["tiles"], problem["devices"]))

    kept = sweeps(np.zeros((problem["group"].shape[0], len(columns))), problem["residuals"][columns])
    outcomes = []
    for _sweep in range(count):
        residuals, totals = kept.sweep(tiles(), problem["noise"][columns])
        outcomes.append((residuals, totals, kept.moments()))
    # Sweeps begun again from the host's copies are the ones that kept their moments on the devices.
    residuals, _totals, moments = outcomes[-2]
    again = sweeps(moments["mean"], residuals)
    residuals, totals = again.sweep(tiles(), problem["noise"][columns])
    np.testing.assert_array_equal(residuals, outcomes[-1][0])
    np.testing.assert_array_equal(totals, outcomes[-1][1])
    for name, values in again.moments().items():
        np.testing.assert_array_equal(values, outcomes[-1][2][name], err_msg=name)
    return outcomes


def assert_same_as_alone(together, alone_of) -> None:
    """Each model's sweeps among all of them are, bit for bit, ``alone_of(model)``'s."""
    for model in range(together[0][0].shape[0]):
        for (residuals, totals, moments), (alone_residuals, alone_totals, alone_moments) in zip(together, alone_of(model), strict=True):
            np.testing.assert_array_equal(residuals[model], alone_residuals[0])
            np.testing.assert_array_equal(totals[model], alone_totals[0])
            for name in MOMENTS:
                np.testing.assert_array_equal(moments[name][:, model], alone_moments[name][:, 0], err_msg=name)


def assert_host_sweeps(problem, outcomes) -> None:
    """The batched sweeps of all the problem's models against the dense sweep on each model's own projected design:
    the same members in the same order, so the moments, the residual and the ELBO's pieces agree to rounding."""
    order, models = np.concatenate(problem["member_blocks"]), problem["masks"].shape[0]
    host = [{name: np.zeros(order.shape[0]) for name in MOMENTS} for _model in range(models)]
    host_residuals = [problem["residuals"][model].copy() for model in range(models)]
    for residuals, totals, moments in outcomes:
        for model in range(models):
            divergence, weighted_variance, residual_square, sizes = host_reference(problem, model, order, host[model], host_residuals[model])
            for name in MOMENTS:
                expected = host[model][name]
                np.testing.assert_allclose(moments[name][order, model], expected, rtol=1e-9, atol=1e-11 * (1.0 + np.max(np.abs(expected))), err_msg=name)
            np.testing.assert_allclose(residuals[model], host_residuals[model], rtol=1e-9, atol=1e-10 * np.linalg.norm(host_residuals[model]))
            assert residuals[model] @ residuals[model] == pytest.approx(residual_square, rel=1e-9)
            assert totals[model, 0] == pytest.approx(divergence, rel=1e-9, abs=1e-9 * sizes)
            assert totals[model, 1:] == pytest.approx([weighted_variance, sizes], rel=1e-9)


def host_reference(problem, model, order, state, residual):
    """The dense sweep on the model's projected design, the members in sweep ``order``; ``state`` and
    ``residual`` in place (members in sweep order)."""
    log_node_variance = problem["log_scale"][order, model][:, None] + problem["grid"][model, problem["classes"][order]]
    return sweep(
        np.asfortranarray(problem["projected"][model][:, order]), np.ascontiguousarray(problem["squares"][order, model]), np.arange(order.shape[0]),
        problem["classes"][order], problem["log_density"][model], np.exp(log_node_variance), log_node_variance, float(problem["noise"][model]),
        state["mean"], residual, state["variance"], state["shift"], state["third"], state["fourth"], np.arange(order.shape[0], dtype=np.int64),
    )


@pytest.mark.parametrize("collinear", [0.0, 1e-6])
def test_each_model_s_batched_sweep_is_its_dense_sweep(collinear: float) -> None:
    problem, grams = sweep_problem(np, 3, collinear=collinear), PanelGrams()
    blocks = _layout(np, problem).blocks
    assert any((last - first) % PANEL for block in blocks for first, last in block.pieces)
    assert_host_sweeps(problem, batched_sweeps(np, CpuPanelKernels(), problem, range(3), 3, grams))
    # Every piece's Grams were built once per model and kept for the later sweeps.
    assert len(grams._held) == 3 * sum(len(block.pieces) for block in blocks)


def test_a_model_s_sweep_is_the_same_whichever_models_share_it() -> None:
    problem, kernels = sweep_problem(np, 5), CpuPanelKernels()
    assert_same_as_alone(batched_sweeps(np, kernels, problem, range(3), 3), lambda model: batched_sweeps(np, kernels, problem, (model,), 3))


def test_many_models_sweep_as_they_do_alone_to_rounding() -> None:
    """More models than go straight from the codes: their blocks are matrix products, whose sums run in another order."""
    problem, kernels, columns = sweep_problem(np, 5), CpuPanelKernels(), (0, 1, 2) * 3
    assert len(columns) > host_sweep._FEW
    alone = [batched_sweeps(np, kernels, problem, (model,), 3) for model in range(3)]
    for sweep, (residuals, totals, moments) in enumerate(batched_sweeps(np, kernels, problem, columns, 3)):
        for row, model in enumerate(columns):
            own_residuals, own_totals, own_moments = alone[model][sweep]
            np.testing.assert_allclose(residuals[row], own_residuals[0], rtol=1e-9, atol=1e-10 * np.linalg.norm(own_residuals[0]))
            np.testing.assert_allclose(totals[row], own_totals[0], rtol=1e-9)
            for name in MOMENTS:
                expected = own_moments[name][:, 0]
                np.testing.assert_allclose(moments[name][:, row], expected, rtol=1e-9, atol=1e-11 * (1.0 + np.max(np.abs(expected))), err_msg=name)


@pytest.mark.parametrize("columns", [(0, 1, 2), (0, 1, 2) * 3])
def test_a_sweep_is_the_same_on_any_number_of_threads(columns: tuple[int, ...]) -> None:
    problem, workers = sweep_problem(np, 6), numba.get_num_threads()
    if workers == 1:
        pytest.skip("needs more than one Numba worker")
    several = batched_sweeps(np, CpuPanelKernels(), problem, columns, 3)
    numba.set_num_threads(1)
    try:
        one = batched_sweeps(np, CpuPanelKernels(), problem, columns, 3)
    finally:
        numba.set_num_threads(workers)
    for (residuals, totals, moments), (one_residuals, one_totals, one_moments) in zip(several, one, strict=True):
        np.testing.assert_array_equal(residuals, one_residuals)
        np.testing.assert_array_equal(totals, one_totals)
        for name in MOMENTS:
            np.testing.assert_array_equal(moments[name], one_moments[name], err_msg=name)


@pytest.mark.parametrize("quantity, value", [("noise", 0.0), ("residuals", np.nan), ("residuals", np.inf)])
def test_a_model_that_is_not_finite_leaves_the_others_their_sweeps(quantity: str, value: float) -> None:
    """A division by zero or an overflow in one model's panels raises nothing: its totals tell, and the other two's sweeps are
    those they have without it."""
    problem, kernels = sweep_problem(np, 8), CpuPanelKernels()
    layout, columns = _layout(np, problem), [0, 1, 2]

    def swept():
        sweeps = PanelSweeps(
            np, kernels, layout, grams=[PanelGrams() for _model in columns], names=columns, masks=problem["masks"], residuals=problem["residuals"],
            log_density=problem["log_density"], grid=problem["grid"], log_scale=problem["log_scale"], squares=problem["squares"],
            mean=np.zeros_like(problem["squares"]), covariate_factors=problem["factors"], regressions=problem["regressions"], gram_columns=lambda: _GRAM_COLUMNS,
        )
        tiles = ((start, stop, tile, device) for (start, stop), tile, device in zip(problem["bounds"], problem["tiles"], problem["devices"]))
        return *sweeps.sweep(tiles, problem["noise"]), sweeps.moments()

    residuals, totals, moments = swept()
    assert np.isfinite(totals).all()
    problem[quantity] = problem[quantity].copy()
    problem[quantity][1 if quantity == "noise" else (1, np.flatnonzero(problem["masks"][1])[0])] = value
    broken_residuals, broken_totals, broken_moments = swept()
    assert not np.isfinite(broken_totals[1]).all()
    for model in (0, 2):
        np.testing.assert_array_equal(broken_residuals[model], residuals[model])
        np.testing.assert_array_equal(broken_totals[model], totals[model])
        for name in MOMENTS:
            np.testing.assert_array_equal(broken_moments[name][:, model], moments[name][:, model], err_msg=name)


@pytest.mark.parametrize("beyond", [False, True])
def test_panels_lead_a_model_whose_weights_keep_their_proportions(beyond: bool) -> None:
    """Panels formed at a binary model's weights are kept where no row's weight has moved against another's by more than 1 / PANEL, and formed
    anew where one has. Kept ones are off by no more than ``PanelGrams.lead`` says, and end at the weights' own fixed point."""
    problem, kernels, held, model = sweep_problem(np, 4), CpuPanelKernels(), PanelGrams(), 2
    layout, own = _layout(np, problem), problem["masks"][model]
    before = own * np.sqrt(np.random.default_rng(5).uniform(3.0, 3.0 * (1.0 + (2.0 if beyond else 0.9) / PANEL), own.shape[0]))
    columns = np.concatenate([(tile.codes_of(np.arange(stop - start)) - tile.means[:, None]) / tile.scales[:, None] for tile, (start, stop) in zip(problem["tiles"], problem["bounds"])])

    def sweeps(grams, mask, mean, residual):
        factor = covariate_whitener(np, problem["covariates"] * mask[:, None])
        basis = problem["covariates"] * mask[:, None] @ factor
        regressions = columns * mask @ basis
        squares = np.sum(np.square(columns * mask - regressions @ basis.T), axis=1)[problem["group"]]
        return PanelSweeps(
            np, kernels, layout, grams=[grams], names=[model], masks=mask[None], residuals=residual[None], log_density=problem["log_density"][[model]],
            grid=problem["grid"][[model]], log_scale=problem["log_scale"][:, [model]], squares=squares[:, None], mean=mean, covariate_factors=[factor],
            regressions=[regressions], gram_columns=lambda: _GRAM_COLUMNS,
        )

    def tiles():
        return ((start, stop, tile, device) for (start, stop), tile, device in zip(problem["bounds"], problem["tiles"], problem["devices"]))

    nothing, noise = np.zeros((problem["group"].shape[0], 1)), problem["noise"][[model]]
    sweeps(held, before, nothing, np.zeros(_SAMPLES)).sweep(tiles(), noise)
    formed = dict(held._held)
    kept = sweeps(held, own, nothing, problem["residuals"][model])
    for _sweep in range(400):
        residuals, _totals = kept.sweep(tiles(), noise)
    mean = kept.moments()["mean"]
    assert all((held._held[name] is values) != beyond for name, values in formed.items()) and np.max(np.abs(mean)) > 0.0
    fresh = PanelGrams()
    exact = sweeps(fresh, own, mean, residuals[0])
    exact.sweep(tiles(), noise)
    np.testing.assert_allclose(exact.moments()["mean"], mean, rtol=0.0, atol=1e-9 * np.max(np.abs(mean)))
    for name, values in held._held.items():
        error, size = (np.linalg.norm(matrix, 2, axis=(1, 2)) for matrix in (values - fresh._held[name], values))
        assert np.all(error <= size / PANEL)


def _oracle(tmp_path: Path):
    from tests.test_full_data_fit import _two_trait_oracle

    return _two_trait_oracle(tmp_path)


def test_the_oracle_s_batched_sweeps_are_its_dense_sweeps(tmp_path: Path) -> None:
    """``_FullDataMeanField._sweeps`` on the store's codes, read where they lie, against the dense sweeps of the oracle's
    projected columns, both models of a group in each batched pass."""
    oracle_of, starts, _statistics, _prior = _oracle(tmp_path)
    host, batched = oracle_of([0, 1]), oracle_of([0, 1])
    requests = {0: starts[0], 1: starts[1]}
    for _sweep in range(3):
        expected = {model: oracle_sweep(host, model, hyperparameters) for model, hyperparameters in requests.items()}
        swept = batched._sweeps(requests)
        batched._fetch_moments()
        for model in requests:
            divergence, weighted_variance, residual_square, sizes = swept[model]
            assert divergence == pytest.approx(expected[model][0], rel=1e-9, abs=1e-9 * expected[model][3])
            assert weighted_variance == pytest.approx(expected[model][1], rel=1e-9)
            assert residual_square == pytest.approx(expected[model][2], rel=1e-9)
            assert sizes == pytest.approx(expected[model][3], rel=1e-9)
            for name in MOMENTS:
                values = getattr(host, name)[:, model]
                np.testing.assert_allclose(getattr(batched, name)[:, model], values, rtol=1e-9, atol=1e-11 * (1.0 + np.max(np.abs(values))), err_msg=name)
            np.testing.assert_allclose(batched.residual[model], host.residual[model], rtol=1e-9, atol=1e-10 * np.linalg.norm(host.residual[model]))
    # One read of the store per batched pass, one pass per model.
    assert batched.passes == 3 and batched.model_passes.tolist() == [3, 3]


def test_a_failed_sweep_leaves_the_oracle_where_the_host_last_had_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A solve's second sweep fails on the devices: the host keeps the means and the residual of the solve's start, which
    belong together, and the store's read is closed at once, not when the error's traceback goes."""
    oracle_of, starts, _statistics, _prior = _oracle(tmp_path)
    oracle, reads = oracle_of([0, 1]), []
    blocks = full_data_fit.native_blocks
    monkeypatch.setattr(full_data_fit, "native_blocks", lambda source, xp: reads.append(blocks(source, xp)) or reads[-1])
    requests, means, residuals = {0: starts[0], 1: starts[1]}, oracle.mean.copy(), [values.copy() for values in oracle.residual]
    oracle._sweeps(requests)

    def fails(*_arguments) -> None:
        raise FloatingPointError("a launch failed")

    monkeypatch.setattr(oracle._kernels, "panel_step", fails)
    with pytest.raises(FloatingPointError, match="a launch failed"):
        oracle._sweeps(requests)
    assert len(reads) == 2 and reads[1].gi_frame is None
    oracle._fetch_moments()
    np.testing.assert_array_equal(oracle.mean, means)
    np.testing.assert_array_equal(oracle.residual, residuals)


class _Checked(CpuPanelKernels):
    """The CPU's kernels, checked as a card's are."""

    checking = PANEL


class _Faulty(_Checked):
    """Those with a ``fault`` of relative ``size`` in the launches that move the residual and project three members
    or more, so never a block's first panel: in each (``always``), or in the 12th alone, after the first sweep."""

    def __init__(self, fault: str, size: float, always: bool = False) -> None:
        self.fault, self.size, self.always, self.launches = fault, size, always, 0

    def panel_step(self, device, state, codes, residuals, applied, projected, panel_first, grams, couplings) -> None:
        later = applied[1] > 0 and projected[1] > 2
        self.launches += later
        faulty = later and (self.always or self.launches == 12)
        if faulty and self.fault == "residual":  # one training sample's residual
            residuals[0, np.flatnonzero(state.masks[0])[0]] += self.size * np.max(np.abs(residuals[0]))
        if faulty and self.fault == "gram":  # what one member's step takes from another's product
            grams = grams.copy()
            grams[panel_first // PANEL, 0, [0, 1], [1, 0]] *= 1.0 + self.size  # a Gram is symmetric, and a kernel reads one half
        if faulty and self.fault == "product":  # one member's product, not its move
            super().panel_step(device, state, codes, residuals, applied, (0, 0), panel_first, grams, couplings)
            applied, codes = (0, 0), copy.copy(codes)
            codes.scales = codes.scales.copy()
            codes.scales[device.rows[projected[0] + 1]] /= 1.0 + self.size
        super().panel_step(device, state, codes, residuals, applied, projected, panel_first, grams, couplings)
        if faulty and self.fault == "mean":  # one member's mean, not its step
            state.mean[projected[0] + 2, 0] *= 1.0 + self.size
        if faulty and self.fault == "step":  # one member's step, not its mean
            state.steps[0, 2] *= 1.0 + self.size


@pytest.mark.parametrize("fault, size", [("none", 0.0), ("residual", 1e-4), ("mean", 1e-3), ("step", 1e-3)])
def test_a_wrong_kernel_ends_the_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, size: float) -> None:
    """One launch of a whole fit moves a residual without the means, or a mean without the residual, by too little for a
    sweep to lower the ELBO: the fit raises at that solve's end, no refused trial, and so does one model's solve. Without
    a fault the same fit ends."""
    from tests.stores import DRAWS

    def outcome():
        return contextlib.nullcontext() if fault == "none" else pytest.raises(RuntimeError, match="model 0: the sweeps' residual is not that of their means")

    kernels, checked, errors_of = _Faulty(fault, size), [], PanelSweeps._shift_errors
    monkeypatch.setattr(full_data_fit, "CpuPanelKernels", lambda: kernels)
    monkeypatch.setattr(PanelSweeps, "_shift_errors", lambda self, *state: checked.append(state[-1].shape[0]) or errors_of(self, *state))
    oracle_of, starts, statistics, prior = _oracle(tmp_path)
    with outcome():
        full_data_fit.fit_full_data(
            gaussian=oracle_of([0, 1]).gaussian, statistics=statistics, prior=prior, draw_count=DRAWS, working_bytes=1 << 22, seed=13,
        )
    # Every panel's products are checked once in the fit, its other solves' and orders' in each block's first panel only.
    members = [block.shape[0] for block in oracle_of([0]).member_blocks]
    assert checked[: len(members)] == members and max(members) > PANEL
    assert fault != "none" or (len(checked) > len(members) and max(checked[len(members):]) == PANEL)
    kernels.launches = 0
    with outcome():
        assert oracle_of([0])._solve_models([0], starts, [None]) == [None]


@pytest.mark.parametrize("quantity, factor", [
    (None, 1.0), ("third", np.nan), *((name, 1.0 + 1e-6) for name in ("variance", "third", "fourth", "divergence", "weighted variance", "sizes")),
])
def test_a_wrong_moment_at_a_right_shift_ends_the_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quantity: str | None, factor: float) -> None:
    """One member's moment or ELBO piece off by 1e-6 or not a number, which no residual and no product shows: the fit's first
    sweep raises, and names the model. A later oracle of the same fit has been checked and does not look again."""
    oracle_of, starts, _statistics, _prior = _oracle(tmp_path)
    oracle, kernels, requests = oracle_of([0, 1]), _Checked(), {0: starts[0], 1: starts[1]}
    oracle._kernels, moments_of = kernels, kernels.node_moments

    def faulty(**arrays) -> None:
        moments_of(**arrays)
        if quantity in MOMENTS:
            arrays[quantity][arrays["first"] + 1, 1] *= factor
        elif quantity is not None:
            arrays["pieces"][arrays["first"] + 1, 1, ("divergence", "weighted variance", "sizes").index(quantity)] *= factor

    if quantity is None:
        oracle._sweeps(requests)
        monkeypatch.setattr(PanelSweeps, "_moment_errors", lambda _self: pytest.fail("a checked fit's moments were checked again"))
        oracle._fetch_moments()
        oracle._sweeps(requests)
        return
    monkeypatch.setattr(kernels, "node_moments", faulty)
    with pytest.raises(RuntimeError, match="model 1: the device sweep's moments are not those of its shifts"):
        oracle._sweeps(requests)


def test_nearly_collinear_covariates_leave_the_carried_residual_that_of_the_means(tmp_path: Path) -> None:
    """Two covariates within 1e-6 of each other: the sweeps' projection rounds with the covariates' condition number, not
    its square, so thirty sweeps' residual passes the check at a solve's end."""
    from tests.test_full_data_fit import _two_trait_oracle

    oracle_of, starts, _statistics, _prior = _two_trait_oracle(tmp_path, twin=1e-6)
    oracle, requests = oracle_of([0, 1]), {0: starts[0], 1: starts[1]}
    oracle._kernels = _Checked()
    for _sweep in range(30):
        oracle._sweeps(requests)
    oracle._fetch_moments()
    oracle._check_residuals([0, 1])


def test_a_residual_that_is_not_finite_beside_finite_means_ends_the_fit(tmp_path: Path) -> None:
    """A NaN a sweep's last move leaves in the residual reaches no mean: a fault. With the means NaN too it is a refusal."""
    oracle_of, starts, _statistics, _prior = _oracle(tmp_path)
    oracle = oracle_of([0])
    oracle._kernels = _Checked()
    oracle._sweeps({0: starts[0]})
    oracle._fetch_moments()
    oracle._check_residuals([0])
    oracle.residual[0][0] = np.nan
    with pytest.raises(RuntimeError, match="is not that of their means"):
        oracle._check_residuals([0])
    oracle.mean[0, 0] = np.nan
    oracle._check_residuals([0])


@pytest.mark.parametrize("fault, size", [("product", 1e-4), ("product", 1e-2), ("gram", 1e-2)])
def test_a_product_wrong_in_every_launch_ends_the_fit_at_its_first_sweep(tmp_path: Path, fault: str, size: float) -> None:
    """One member of each panel but a block's first. The sweeps would reach other means, or stop on the way to theirs, and
    their residual would be that of these means: the check at a solve's end passes it."""
    oracle_of, starts, _statistics, _prior = _oracle(tmp_path)
    oracle = oracle_of([0, 1])
    oracle._kernels, means = _Faulty(fault, size, always=True), oracle.mean.copy()
    with pytest.raises(RuntimeError, match="model 0: the device sweep's products are not those of its codes"):
        oracle._sweeps({0: starts[0], 1: starts[1]})
    np.testing.assert_array_equal(oracle.mean, means)


def test_each_model_s_own_first_sweep_checks_its_panels(tmp_path: Path) -> None:
    """A group's first sweep may hold one model only. The other's Grams, wrong beyond a block's first panel, end the fit at
    that model's own first sweep."""
    oracle_of, starts, _statistics, _prior = _oracle(tmp_path)
    oracle = oracle_of([0, 1])
    oracle._kernels = _Checked()
    oracle._sweeps({0: starts[0]})
    assert oracle.gaussian.panels_checked.tolist() == [True, False]
    oracle._kernels = _Faulty("gram", 1e-2, always=True)
    with pytest.raises(RuntimeError, match="model 1: the device sweep's products are not those of its codes"):
        oracle._sweeps({1: starts[1]})


def test_kernels_wrong_for_one_model_alone_end_a_later_solve(tmp_path: Path) -> None:
    """The fit's first sweep, of two models, is right in every panel. A later solve's sweeps of one model read a wrong Gram
    in every panel: their residual would be that of their means, and only the first panels tell."""

    class Alone(_Checked):
        def panel_step(self, device, state, codes, residuals, applied, projected, panel_first, grams, couplings) -> None:
            if residuals.shape[0] == 1 and projected[1] > 2:
                grams = grams.copy()
                grams[panel_first // PANEL, 0, [0, 1], [1, 0]] *= 1.01
            super().panel_step(device, state, codes, residuals, applied, projected, panel_first, grams, couplings)

    oracle_of, starts, _statistics, _prior = _oracle(tmp_path)
    oracle = oracle_of([0, 1])
    oracle._kernels = Alone()
    oracle._sweeps({0: starts[0], 1: starts[1]})
    assert oracle.gaussian.panels_checked.all()
    with pytest.raises(RuntimeError, match="model 1: the device sweep's products are not those of its codes"):
        oracle._sweeps({1: starts[1]})


def test_side_by_side_solves_are_each_model_s_own_solve(tmp_path: Path) -> None:
    """The group's solves run side by side, every round's sweeps one pass,
    and reach the states the one-model solves reach, bit for bit, in the same passes of each model; an oracle call,
    whose second call adds the cold solves under the carried ones' pass budgets, is the one-at-a-time call's."""
    from sv_pgs.scale_mixture_ep import MixtureHyperparameters

    oracle_of, starts, _statistics, _prior = _oracle(tmp_path)
    together, apart = oracle_of([0, 1]), oracle_of([0, 1])
    assert together._solve_models([0, 1], list(starts), [None, None]) == [None, None]
    for model in range(2):
        assert apart._solve_models([model], starts, [None]) == [None]

    def same(left, right):
        for name in MOMENTS:
            np.testing.assert_array_equal(getattr(left, name), getattr(right, name), err_msg=name)
        for model in range(2):
            np.testing.assert_array_equal(left.residual[model], right.residual[model])
        np.testing.assert_array_equal(left.noise, right.noise)
        np.testing.assert_array_equal(left.elbo, right.elbo)
        np.testing.assert_array_equal(left.model_passes, right.model_passes)

    same(together, apart)
    assert together.passes == int(np.max(together.model_passes)) < apart.passes

    # Whole calls: the second, at moved hyperparameters, solves from the carried state and from the start.
    together, apart = oracle_of([0, 1]), oracle_of([0, 1])
    solve = apart._solve_models
    apart._solve_models = lambda models, prior, budgets: [solve([model], prior, [budget])[0] for model, budget in zip(models, budgets)]
    moved = [MixtureHyperparameters(coefficients=start.coefficients * 0.9, log_smoothing=start.log_smoothing.copy()) for start in starts]
    for hyperparameters in (list(starts), moved):
        points = together(hyperparameters), apart(hyperparameters)
        assert all(point is not None for point in points[0]) and all(point is not None for point in points[1])
        same(together, apart)
    assert together.refusals == apart.refusals


@pytest.mark.parametrize("off", ["down", "up", "to and fro", "falling"])
def test_a_solve_judged_in_double_ends_whatever_its_sums_are_off_by(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, off: str) -> None:
    """Sweeps whose carried ELBO is off by a nat, as single precision's can be on a card (``wide_sweeps``), and whose state is valued in double where
    they settle. An error that stays costs a few sweeps and moves nothing. One that comes and goes ends the solve too, and so does an ELBO that falls in
    double as well: both are stated in ``mean_move``."""
    oracle_of, starts, _statistics, _prior = _oracle(tmp_path)
    plain, single = oracle_of([0]), oracle_of([0])
    assert plain._solve_models([0], starts, [None]) == [None]
    sweeps, rounds = type(single)._sweeps, []

    def carried(self, requests):
        exact = sweeps(self, requests)
        rounds.append(len(rounds))
        wrong = {"down": 1.0, "up": -1.0, "to and fro": float(len(rounds) % 2), "falling": 0.0}[off]
        falls = float(len(rounds)) if off == "falling" else 0.0
        self._exact = {model: (divergence + falls, *others) for model, (divergence, *others) in exact.items()}
        return {model: (divergence + falls + wrong, *others) for model, (divergence, *others) in exact.items()}

    monkeypatch.setattr(type(single), "_sweeps", carried)
    assert single._solve_models([0], starts, [None]) == [None] and len(rounds) <= 4 * int(plain.model_passes[0])
    tolerance = 0.5 / single.draw_count
    if off in ("to and fro", "falling"):
        assert single.mean_move[0] > 2.0 * tolerance
    else:
        assert abs(single.elbo[0] - plain.elbo[0]) <= tolerance and single.mean_move[0] <= 2.0 * tolerance
        # What the sums are off by is known from the first solve: the second takes no sweep more than the plain one.
        before = int(plain.model_passes[0]), len(rounds)
        assert plain._solve_models([0], starts, [None]) == single._solve_models([0], starts, [None]) == [None]
        assert len(rounds) - before[1] <= int(plain.model_passes[0]) - before[0]
