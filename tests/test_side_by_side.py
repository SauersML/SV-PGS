"""Fits side by side on one source (``side_by_side``): what they ask for runs together, and each gets its own answer."""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import full_data_fit
from sv_pgs.device_sweep import MOMENTS
from sv_pgs.full_data_fit import _times, _transposed_times
from sv_pgs.side_by_side import side_by_side
from tests.oracles import DenseDualSource


class _Counted(DenseDualSource):
    """A source that keeps the number of columns of each read."""

    def __init__(self) -> None:
        super().__init__(np.random.default_rng(1).normal(size=(40, 30)), [(0, 12), (12, 30)])
        self.reads: list[int] = []

    def map_reduce(self, work, shared, rows, image_shape):
        self.reads.append(image_shape[1] if len(image_shape) > 1 else shared["samples"].shape[1])
        return super().map_reduce(work, shared, rows, image_shape)


def _fit(steps: int, answers: dict):
    """A job that multiplies its own column back and forth, one step more for each later job."""
    def run(job: int, source) -> None:
        values = np.random.default_rng([2, job]).normal(size=(30, 1 + job % 2))
        for _step in range(steps + job):
            values = _transposed_times(source, _times(source, values)) / 40.0
        answers[job] = values

    return run


def test_what_the_fits_ask_for_runs_together_and_each_has_its_own_answer() -> None:
    source, alone, together = _Counted(), {}, {}
    side_by_side(source, range(3), 1, _fit(2, alone))
    assert source.reads == [1] * 4 + [2] * 6 + [1] * 8
    for _repeat in range(2):
        source.reads.clear()
        side_by_side(source, range(3), 3, _fit(2, together))
        assert source.reads == [4] * 4 + [3] * 2 + [1] * 2
        for job in range(3):
            np.testing.assert_allclose(together[job], alone[job], rtol=1e-12, atol=1e-12)


def test_a_free_seat_takes_the_next_job() -> None:
    source, answers = _Counted(), {}
    side_by_side(source, range(5), 2, _fit(1, answers))
    assert sorted(answers) == list(range(5)) and max(source.reads) == 3


def test_a_request_that_fails_costs_no_other_fit_its_answer() -> None:
    failed, answers = [], {}

    def halves(_source, numbers: list[int]) -> list[int]:
        if any(number % 2 for number in numbers):
            raise FloatingPointError("an odd number")
        return [number // 2 for number in numbers]

    def run(job: int, source) -> None:
        try:
            answers[job] = source.together(halves, job)
        except FloatingPointError:
            failed.append(job)

    side_by_side(_Counted(), [2, 3, 4], 3, run)
    assert answers == {2: 1, 4: 2} and failed == [3]


def test_a_job_that_raises_stops_those_that_wait() -> None:
    begun = threading.Event()

    def run(job: int, source) -> None:
        if job == 1:
            begun.wait(10.0)
            raise KeyboardInterrupt
        begun.set()
        for _step in range(1_000_000):
            _times(source, np.ones((30, 1)))

    with pytest.raises(KeyboardInterrupt):
        side_by_side(_Counted(), [0, 1], 2, run)


def test_oracles_with_lattices_of_their_own_sweep_together_as_each_does_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sv_pgs.scale_mixture_ep import extended_lattice
    from tests.test_full_data_fit import _two_trait_oracle

    oracle_of, starts, _statistics, prior = _two_trait_oracle(tmp_path)
    alone, together, sweeps = [oracle_of([0]), oracle_of([1])], [oracle_of([0]), oracle_of([1])], []
    longer, starts[1] = extended_lattice(prior, starts[1])
    alone[1].prior = together[1].prior = longer
    batched = full_data_fit.PanelSweeps
    monkeypatch.setattr(full_data_fit, "PanelSweeps", lambda *arguments, **options: sweeps.append(len(options["keys"])) or batched(*arguments, **options))
    source, totals = alone[0].gaussian.source, [[], []]

    def run(job: int, seat) -> None:
        together[job].gaussian.source = seat
        for _sweep in range(3):
            totals[job].append(together[job]._sweeps({0: starts[job]})[0])

    side_by_side(source, [0, 1], 2, run)
    assert sweeps == [2]
    for job in range(2):
        expected = [alone[job]._sweeps({0: starts[job]})[0] for _sweep in range(3)]
        np.testing.assert_allclose(totals[job], expected, rtol=1e-9)
        for oracle in (alone[job], together[job]):
            oracle._fetch_moments()
        for name in MOMENTS:
            np.testing.assert_allclose(getattr(together[job], name), getattr(alone[job], name), rtol=1e-9, atol=1e-12, err_msg=name)
        np.testing.assert_allclose(together[job].residual[0], alone[job].residual[0], rtol=1e-9, atol=1e-10)
