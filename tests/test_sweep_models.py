"""The batched mean-field sweep (``device_sweep.PanelSweeps``) on the host, through its numpy reference kernels
(``HostPanelKernels``): each model's sweep is the host sweep (``mean_field.sweep``) on its own projected design, to
rounding; a model's sweep is the same to the bit whichever models share it; and the oracle's side-by-side solves
(``full_data_fit._FullDataMeanField._solve_models``) reach, bit for bit, the states its one-model solves reach.

numpy stands in for CuPy (``compute_budget._cupy_device_context`` needs no device there), so a layout over two device
ids runs its blocks, hand-offs and per-device sums as on two GPUs; the CUDA kernels are checked against the same
reference in test_sweep_models_cuda."""
from __future__ import annotations

import contextlib
from pathlib import Path
import types

import numpy as np
import pytest

from sv_pgs.code_products import CodeBlockTile
from sv_pgs.device_sweep import MOMENTS, PANEL, PanelGrams, PanelSweeps, SweepLayout
from sv_pgs.dual_solve import covariate_whitener
from sv_pgs.mean_field import sweep as host_sweep
from tests.panel_kernels import HostPanelKernels

# Three blocks of 70, 45 and 90 columns, every fifth column of each also a second (signed) tie member; pieces of 100
# members and Grams decoded 64 columns at a time, so pieces end in partial panels and Gram chunks end mid-piece.
_BLOCKS = (70, 45, 90)
_PIECE = 100
_GRAM_COLUMNS = 2 * PANEL
_SAMPLES = 300
_NODES = 37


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
    factors, projected, residuals = [], [], []
    for model in range(models):
        masked_covariates = covariates * masks[model][:, None]
        factor = covariate_whitener(np, masked_covariates)
        factors.append(factor)

        def project(values, masked_covariates=masked_covariates, factor=factor, mask=masks[model]):
            masked = values * mask.reshape((-1,) + (1,) * (values.ndim - 1))
            return masked - masked_covariates @ (factor @ (factor.T @ (masked_covariates.T @ masked)))

        projected.append(project(design))
        residuals.append(project(design @ np.where(rng.random(members) < 0.1, rng.normal(0.0, 0.3, members), 0.0) + rng.normal(size=samples)))
    grid = np.linspace(np.log(1e-5), np.log(0.5), nodes)
    log_density = rng.normal(size=(models, 2, nodes))
    log_density -= np.log(np.exp(log_density).sum(axis=2, keepdims=True))
    return dict(
        tiles=tiles, bounds=bounds, devices=devices, member_blocks=member_blocks, group=group, sign=sign, classes=classes,
        covariates=covariates, masks=masks, factors=factors, projected=projected, residuals=np.stack(residuals), grid=grid,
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
            xp, kernels, layout, grams=grams, keys=[(model, b"") for model in columns], masks=problem["masks"][columns], residuals=residuals,
            log_density=problem["log_density"][columns], grid=problem["grid"], log_scale=problem["log_scale"][:, columns],
            squares=problem["squares"][:, columns], mean=mean, covariate_factors=[xp.asarray(problem["factors"][model]) for model in columns],
            gram_columns=lambda: _GRAM_COLUMNS,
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
    """The batched sweeps of all the problem's models against ``mean_field.sweep`` on each model's own projected design:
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
    """``mean_field.sweep`` on the model's projected design, the members in sweep ``order``; ``state`` and
    ``residual`` in place (members in sweep order)."""
    log_node_variance = problem["log_scale"][order, model][:, None] + problem["grid"][None, :]
    return host_sweep(
        np.asfortranarray(problem["projected"][model][:, order]), np.ascontiguousarray(problem["squares"][order, model]), np.arange(order.shape[0]),
        problem["classes"][order], problem["log_density"][model], np.exp(log_node_variance), log_node_variance, float(problem["noise"][model]),
        state["mean"], residual, state["variance"], state["shift"], state["third"], state["fourth"], np.arange(order.shape[0], dtype=np.int64),
    )


@pytest.mark.parametrize("collinear", [0.0, 1e-6])
def test_each_model_s_batched_sweep_is_its_host_sweep(collinear: float) -> None:
    problem, grams = sweep_problem(np, 3, collinear=collinear), PanelGrams()
    blocks = _layout(np, problem).blocks
    assert any((last - first) % PANEL for block in blocks for first, last in block.pieces)
    assert_host_sweeps(problem, batched_sweeps(np, HostPanelKernels(2 * PANEL), problem, range(3), 3, grams))
    # Every piece's Grams were built once per model and kept for the later sweeps, on its block's device.
    assert len(grams._grams) == 3 * sum(len(block.pieces) for block in blocks)
    assert {key[0] for key in grams._grams} == {"device0", "device1"}


def test_a_model_s_sweep_is_the_same_whichever_models_share_it() -> None:
    problem, kernels = sweep_problem(np, 5), HostPanelKernels(2 * PANEL)
    assert_same_as_alone(batched_sweeps(np, kernels, problem, range(3), 3), lambda model: batched_sweeps(np, kernels, problem, (model,), 3))


def _oracle(tmp_path: Path):
    from tests.test_full_data_fit import _two_trait_oracle

    return _two_trait_oracle(tmp_path)


def test_the_oracle_s_batched_sweeps_are_its_host_sweeps(tmp_path: Path) -> None:
    """``_FullDataMeanField._panel_sweeps`` on the store's codes against the oracle's host sweeps (``_sweep``: the
    projected pieces through ``mean_field.sweep``), both models of a group in each batched pass."""
    oracle_of, starts, _statistics, _prior = _oracle(tmp_path)
    host, batched = oracle_of([0, 1]), oracle_of([0, 1])
    requests = {0: starts[0], 1: starts[1]}
    kernels = HostPanelKernels(2 * PANEL)
    for _sweep in range(3):
        expected = {model: host._sweep(model, hyperparameters) for model, hyperparameters in requests.items()}
        swept = batched._panel_sweeps(requests, kernels)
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
    assert batched.passes == 3 and host.passes == 6
    np.testing.assert_array_equal(batched.model_passes, host.model_passes)


def test_a_failed_sweep_leaves_the_oracle_where_the_host_last_had_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A solve's second sweep fails on the devices: the host keeps the means and the residual of the solve's start, which
    belong together, and the store's read is closed at once, not when the error's traceback goes."""
    from sv_pgs import full_data_fit

    oracle_of, starts, _statistics, _prior = _oracle(tmp_path)
    oracle, kernels, reads = oracle_of([0, 1]), HostPanelKernels(2 * PANEL), []
    blocks = full_data_fit.native_blocks
    monkeypatch.setattr(full_data_fit, "native_blocks", lambda source, xp: reads.append(blocks(source, xp)) or reads[-1])
    requests, means, residuals = {0: starts[0], 1: starts[1]}, oracle.mean.copy(), [values.copy() for values in oracle.residual]
    oracle._panel_sweeps(requests, kernels)

    def fails(*_arguments) -> None:
        raise FloatingPointError("a launch failed")

    monkeypatch.setattr(kernels, "panel_step", fails)
    with pytest.raises(FloatingPointError, match="a launch failed"):
        oracle._panel_sweeps(requests, kernels)
    assert len(reads) == 2 and reads[1].gi_frame is None
    oracle._fetch_moments()
    np.testing.assert_array_equal(oracle.mean, means)
    np.testing.assert_array_equal(oracle.residual, residuals)


class _Faulty(HostPanelKernels):
    """The numpy kernels with a ``fault`` of relative ``size`` in model 0's part of the third launch that projects three
    members or more, or of every one (``always``)."""

    def __init__(self, fault: str, size: float, always: bool = False) -> None:
        super().__init__(2 * PANEL)
        self.fault, self.size, self.always, self.launches = fault, size, always, 0

    def panel_step(self, device, state, codes, residuals, applied, projected, panel_first, grams, couplings) -> None:
        self.launches += projected[1] > 2
        faulty = projected[1] > 2 and (self.always or self.launches == 3)
        if faulty and self.fault == "residual":  # one training sample's residual
            residuals[0, np.flatnonzero(state.masks[0])[0]] += self.size * np.max(np.abs(residuals[0]))
        if faulty and self.fault == "gram":  # what one member's step takes from another's product
            grams = grams.copy()
            grams[panel_first // PANEL, 0, 1, 0] *= 1.0 + self.size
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
    from sv_pgs.full_data_fit import _FullDataMeanField, fit_full_data
    from tests.test_full_data_fit import _DRAWS

    def outcome():
        return contextlib.nullcontext() if fault == "none" else pytest.raises(RuntimeError, match="model 0: the device sweeps' residual is not that of their means")

    kernels = _Faulty(fault, size)
    monkeypatch.setattr(_FullDataMeanField, "_sweeps", lambda self, requests: self._panel_sweeps(requests, kernels))
    monkeypatch.setattr(_FullDataMeanField, "_sweep", lambda self, model, prior: self._panel_sweeps({model: prior}, kernels)[model])
    oracle_of, starts, statistics, prior = _oracle(tmp_path)
    with outcome():
        fit_full_data(
            gaussian=oracle_of([0, 1]).gaussian, statistics=statistics, prior=prior, draw_count=_DRAWS, working_bytes=1 << 22, seed=13,
            inference="mean_field",
        )
    kernels.launches = 0
    with outcome():
        assert oracle_of([0])._solve_models([0], starts, [None]) == [None]


def test_nearly_collinear_covariates_leave_the_carried_residual_that_of_the_means(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A covariate within 1e-5 of the intercept: the sweeps' projection rounds with the covariates' condition number, not
    its square, so thirty sweeps' residual passes the check at a solve's end."""
    from tests import test_full_data_fit

    store_of = test_full_data_fit._store

    def nearly_collinear(*arguments, **keywords):
        store, covariate, targets, genetic = store_of(*arguments, **keywords)
        return store, 1.0 + 1e-5 * covariate, targets, genetic

    monkeypatch.setattr(test_full_data_fit, "_store", nearly_collinear)
    oracle_of, starts, _statistics, _prior = _oracle(tmp_path)
    oracle, kernels, requests = oracle_of([0, 1]), HostPanelKernels(2 * PANEL), {0: starts[0], 1: starts[1]}
    for _sweep in range(30):
        oracle._panel_sweeps(requests, kernels)
    oracle._fetch_moments()
    oracle._check_residuals([0, 1])


def test_a_residual_that_is_not_finite_beside_finite_means_ends_the_fit(tmp_path: Path) -> None:
    """A NaN a sweep's last move leaves in the residual reaches no mean: a fault. With the means NaN too it is a refusal."""
    oracle_of, starts, _statistics, _prior = _oracle(tmp_path)
    oracle = oracle_of([0])
    oracle._panel_sweeps({0: starts[0]}, HostPanelKernels(2 * PANEL))
    oracle._fetch_moments()
    oracle._check_residuals([0])
    oracle.residual[0][0] = np.nan
    with pytest.raises(RuntimeError, match="is not that of their means"):
        oracle._check_residuals([0])
    oracle.mean[0, 0] = np.nan
    oracle._check_residuals([0])


def test_a_wrong_gram_moves_no_fixed_point(tmp_path: Path) -> None:
    """A Gram entry a tenth too large in every launch: its error goes with the steps, which are zero at the fixed point,
    so the sweeps take another path to the same means. The check at a solve's end passes such a fault, and may."""
    oracle_of, starts, _statistics, _prior = _oracle(tmp_path)
    first, last = [], []
    for kernels in (HostPanelKernels(2 * PANEL), _Faulty("gram", 0.1, always=True)):
        oracle, means = oracle_of([0]), []
        while len(means) < 2 or np.max(np.abs(means[-1] - means[-2])) > 1e-12 * np.max(np.abs(means[-1])):
            assert len(means) < 500
            oracle._panel_sweeps({0: starts[0]}, kernels)
            oracle._fetch_moments()
            means.append(oracle.mean[:, 0].copy())
        oracle._check_residuals([0])
        first.append(means[0])
        last.append(means[-1])
    size = np.max(np.abs(last[0]))
    assert np.max(np.abs(first[1] - first[0])) > 1e-6 * size
    np.testing.assert_allclose(last[1], last[0], rtol=0.0, atol=1e-9 * size)


def test_side_by_side_solves_are_each_model_s_own_solve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On the batched route (its numpy reference), the group's solves run side by side, every round's sweeps one pass,
    and reach the states the one-model solves reach, bit for bit, in the same passes of each model; an oracle call,
    whose second call adds the cold solves under the carried ones' pass budgets, is the one-at-a-time call's."""
    from sv_pgs.full_data_fit import _FullDataMeanField, _GramMeanField
    from sv_pgs.scale_mixture_ep import MixtureHyperparameters

    kernels = HostPanelKernels(2 * PANEL)

    def batched_sweeps(self, requests):
        return self._panel_sweeps(requests, kernels)

    def one_sweep(self, model, hyperparameters):
        return self._panel_sweeps({model: hyperparameters}, kernels)[model]

    monkeypatch.setattr(_FullDataMeanField, "_sweeps", batched_sweeps)
    monkeypatch.setattr(_FullDataMeanField, "_sweep", one_sweep)
    oracle_of, starts, _statistics, _prior = _oracle(tmp_path)
    together, apart = oracle_of([0, 1]), oracle_of([0, 1])
    assert together._solve_models([0, 1], list(starts), [None, None]) == [None, None]
    for model in range(2):
        apart._solve_model(model, starts[model])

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
    apart._solve_models = types.MethodType(_GramMeanField._solve_models, apart)
    moved = [MixtureHyperparameters(coefficients=start.coefficients * 0.9, log_smoothing=start.log_smoothing.copy()) for start in starts]
    for hyperparameters in (list(starts), moved):
        points = together(hyperparameters), apart(hyperparameters)
        assert all(point is not None for point in points[0]) and all(point is not None for point in points[1])
        same(together, apart)
    assert together.refusals == apart.refusals
