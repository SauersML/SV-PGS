"""The host's sweep of many traits and orders in one start of the threads (``chain_sweep``): each lane's sweep is the dense sweep on its own
projected design, and is the same to the bit on any number of threads and whichever lanes stand beside it."""
from __future__ import annotations

import numba
import numpy as np
import pytest

from sv_pgs.chain_sweep import HostSweeps, sweep_block
from sv_pgs.device_sweep import MOMENTS, PanelGrams
from tests.test_sweep_models import _NODES, _layout, assert_host_sweeps, sweep_problem

_SAMPLES = 2300
"""Three blocks of people, the last one short."""


def _ordered(problem, seed: int):
    """The problem with its blocks' members in another order."""
    order = np.random.default_rng(seed)
    return problem | {"member_blocks": [order.permutation(members) for members in problem["member_blocks"]]}


def _begun(problem, models) -> HostSweeps:
    columns = list(models)
    own = problem["node_counts"] if "node_counts" in problem else np.full(3, problem["grid"].shape[2])
    return HostSweeps(
        _layout(np, problem), grams=[PanelGrams() for _model in columns], names=columns, masks=problem["masks"][columns], residuals=problem["residuals"][columns],
        log_density=[problem["log_density"][model, :, : own[model]] for model in columns], grid=[problem["grid"][model, :, : own[model]] for model in columns],
        log_scale=problem["log_scale"][:, columns], squares=problem["squares"][:, columns], mean=np.zeros((problem["group"].shape[0], len(columns))),
        covariate_factors=[problem["factors"][model] for model in columns], regressions=[problem["regressions"][model] for model in columns],
    )


def _outcomes(problem, lanes, count: int = 3):
    """``count`` sweeps of all of ``lanes`` (HostSweeps, the models of each) side by side: for each of them its (residuals, totals, moments) after every sweep."""
    found = [[] for _lane in lanes]
    for _sweep in range(count):
        for sweeps, models in lanes:
            sweeps.begin(problem["noise"][list(models)])
        for (start, _stop), tile in zip(problem["bounds"], problem["tiles"], strict=True):
            sweep_block([sweeps for sweeps, _models in lanes], start, tile)
        for own, (sweeps, _models) in zip(found, lanes, strict=True):
            own.append((*sweeps.end(), sweeps.moments()))
    return found


def _same(one, other, row: int = 0) -> None:
    """The first model of ``other`` has the bits of model ``row`` of ``one``."""
    for (residuals, totals, moments), (own_residuals, own_totals, own_moments) in zip(one, other, strict=True):
        np.testing.assert_array_equal(residuals[row], own_residuals[0])
        np.testing.assert_array_equal(totals[row], own_totals[0])
        for name in MOMENTS:
            np.testing.assert_array_equal(moments[name][:, row], own_moments[name][:, 0], err_msg=name)


@pytest.mark.parametrize("collinear", [0.0, 1e-6])
def test_each_lane_s_sweep_is_its_dense_sweep(collinear: float) -> None:
    problem = sweep_problem(np, 3, samples=_SAMPLES, collinear=collinear)
    orders = [problem, _ordered(problem, 1), _ordered(problem, 2)]
    for order, outcomes in zip(orders, _outcomes(problem, [(_begun(order, range(3)), range(3)) for order in orders]), strict=True):
        assert_host_sweeps(order, outcomes)


def test_a_lane_is_the_same_alone_and_beside_others_on_any_number_of_threads() -> None:
    """Traits whose lattices have their own lengths, in three orders."""
    problem, workers = sweep_problem(np, 5, samples=_SAMPLES), numba.get_num_threads()
    problem["node_counts"] = np.array([_NODES - 6, _NODES, _NODES - 13])
    orders = [_ordered(problem, seed) for seed in range(3)]
    together = _outcomes(problem, [(_begun(order, range(3)), range(3)) for order in orders])
    for threads in {1, max(1, workers - 1), workers}:
        numba.set_num_threads(threads)
        try:
            for order, own in zip(orders, together, strict=True):
                for model in range(3):
                    _same(own, _outcomes(problem, [(_begun(order, (model,)), (model,))])[0], model)
        finally:
            numba.set_num_threads(workers)


@pytest.mark.parametrize("quantity, value", [("noise", 0.0), ("residuals", np.nan), ("residuals", np.inf)])
def test_a_lane_that_is_not_finite_leaves_the_others_their_sweeps(quantity: str, value: float) -> None:
    problem = sweep_problem(np, 8, samples=_SAMPLES)
    whole, = _outcomes(problem, [(_begun(problem, range(3)), range(3))])
    problem[quantity] = problem[quantity].copy()
    problem[quantity][1 if quantity == "noise" else (1, np.flatnonzero(problem["masks"][1])[0])] = value
    broken, = _outcomes(problem, [(_begun(problem, range(3)), range(3))])
    assert not np.isfinite(broken[0][1][1]).all()
    for model in (0, 2):
        for (residuals, totals, moments), (own_residuals, own_totals, own_moments) in zip(broken, whole, strict=True):
            np.testing.assert_array_equal(residuals[model], own_residuals[model])
            np.testing.assert_array_equal(totals[model], own_totals[model])
            for name in MOMENTS:
                np.testing.assert_array_equal(moments[name][:, model], own_moments[name][:, model], err_msg=name)
