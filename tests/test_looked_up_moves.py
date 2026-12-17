"""The moves' sums from the records' table against the passes that visit every record."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs import line_integrals, prior_curvature, tilted_laws
from sv_pgs.looked_up_moves import LookedUpMoves
from sv_pgs.looked_up_records import LookedUpRecords
from tests.test_scale_mixture_ep import _WORKING_BYTES, _hyperparameters, _problem


def _by_table(monkeypatch, run):
    """``run()`` in a plan that takes the table whatever the number of its points."""
    monkeypatch.setattr(LookedUpRecords, "points", lambda table, theta: 0)
    token = tilted_laws._STEP_CACHE.set({})
    try:
        return run()
    finally:
        tilted_laws._STEP_CACHE.reset(token)


def _some_problem():
    """Annotated records, a seventh of them without information."""
    prior, cavity = _problem(variant_count=2000, seed=4)
    informed = np.arange(2000) % 7 > 0
    return prior, tilted_laws.Cavity(np.where(informed, cavity.precision, 0.0), np.where(informed, cavity.shift, 0.0)), _hyperparameters(prior, 6)


def _close(found, wanted, relative):
    np.testing.assert_allclose(found, wanted, rtol=0.0, atol=relative * np.max(np.abs(wanted)))


def test_the_fixed_point_is_the_records_own(monkeypatch):
    prior, cavity, start = _some_problem()
    center = prior.coefficient_map @ start.coefficients
    every = prior_curvature._start_at(prior, center, cavity, _WORKING_BYTES)
    ours = _by_table(monkeypatch, lambda: prior_curvature._start_at(prior, center, cavity, _WORKING_BYTES))
    assert isinstance(ours, LookedUpMoves) and not isinstance(every, LookedUpMoves)
    assert abs(ours.size - every.size) <= 1e-8 * every.size
    _close(ours.metric, every.metric, 1e-6)
    directions = np.random.default_rng(3).standard_normal((center.shape[0], 2))
    ours_first, every_first = ours.first_moves(directions), every.first_moves(directions)
    _close(np.sum(ours_first**2 * ours.table.precision[:, None], axis=0), cavity.precision @ every_first**2, 1e-7)


@pytest.mark.parametrize("share", [-0.5, 0.3])
@pytest.mark.parametrize("ratio", [-0.6, 0.0, 4.0])
def test_the_response_and_the_lines_are_those_of_every_record(monkeypatch, ratio, share):
    """From next to the fixed point to where nearly every record has left its cell."""
    prior, cavity, start = _some_problem()
    x, mapping, generator = start.coefficients, prior.coefficient_map, np.random.default_rng(8)
    center, direction = mapping @ x, generator.standard_normal(x.shape[0])
    matrix = share * mapping.T @ prior_curvature._start_at(prior, center, cavity, _WORKING_BYTES).metric @ mapping
    correction = prior_curvature.CurvatureCorrection(coefficient_map=mapping, matrix=matrix, coupling=lambda _means: ratio)
    lengths, directions = (1e-4, 0.1, 3.0), generator.standard_normal((x.shape[0], 2))
    steps = {0: np.array([-2.0, 0.0, 0.1]), 1: np.array([0.5])}

    def run():
        anchored = prior_curvature._anchored(prior, correction, center, cavity, _WORKING_BYTES)
        responses = [prior_curvature._response(anchored, x + length * direction, cavity, _WORKING_BYTES) for length in lengths]
        return responses, line_integrals._lines(anchored, start.log_smoothing, x + 0.1 * direction, directions, cavity, _WORKING_BYTES)(steps)

    (every, along), (ours, our_along) = run(), _by_table(monkeypatch, run)
    for mine, theirs in zip(ours, every, strict=True):
        assert abs(mine.value - theirs.value) <= 1e-6 * (1e-3 + abs(theirs.value))
        _close(mine.gradient, theirs.gradient, 1e-5)
        _close(mine.share_gradient, theirs.share_gradient, 1e-4)
        _close(mine.curvature, theirs.curvature, 1e-5)
        assert abs(mine.open - theirs.open) <= 1e-6 * (1e-3 + abs(theirs.open))
    for column in steps:
        np.testing.assert_allclose(our_along[column], along[column], rtol=1e-9, atol=1e-6)
