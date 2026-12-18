"""Fits side by side on one source (``side_by_side``): what they ask for runs together, and each gets its own answer."""
from __future__ import annotations

import contextlib
import threading
import time

import numpy as np
import pytest

from sv_pgs import dual_solve, full_data_fit, trait_data
from sv_pgs.draw_laws import SampledDraws
from sv_pgs.dual_solve import BlockWork
from sv_pgs.full_data_fit import _transposed_products, _transposed_times
from sv_pgs.memory_broker import HOST, memory_scope
from sv_pgs.side_by_side import side_by_side
from sv_pgs.store_block_source import TieGroups
from sv_pgs.trait_data import genotype_products, genotypes_times
from tests.budgets import cpu_budget
from tests.oracles import DenseDualSource
from tests.test_dual_solve import _coded_problem, _CodeTileSource


class _Counted(DenseDualSource):
    """A source that keeps the number of columns of each read."""

    def __init__(self) -> None:
        super().__init__(np.random.default_rng(1).normal(size=(40, 30)), [(0, 12), (12, 30)])
        self.reads: list[int] = []

    def read(self, works):
        self.reads.append(sum(sum(work.images) + sum(values.shape[1] for values in work.shared.values()) for work in works))
        return super().read(works)


def _fit(steps: int, answers: dict):
    """A job that multiplies its own column back and forth, one step more for each later job."""
    def run(job: int, source) -> None:
        values = np.random.default_rng([2, job]).normal(size=(30, 1 + job % 2))
        for _step in range(steps + job):
            values = _transposed_times(source, genotypes_times(source, values)) / 40.0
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


def test_nobody_waits_for_long_for_a_fit_that_works_apart() -> None:
    """Fit 0 leaves the work on its prior only when the others are done. In step it is waited for: every read is then for all three."""
    source, answers, others = _Counted(), {}, threading.Semaphore(0)

    def run(job: int, source) -> None:
        values = np.ones((30, 1))
        if job == 0:
            with source.apart():
                assert others.acquire(timeout=60) and others.acquire(timeout=60)
                with source.in_step():
                    answers[job] = genotypes_times(source, values)
            return
        for _step in range(5):
            values = _transposed_times(source, genotypes_times(source, values)) / 40.0
        answers[job] = values
        others.release()

    side_by_side(source, range(3), 3, run)
    assert sum(source.reads) == 21 and max(source.reads) == 2
    np.testing.assert_allclose(answers[1], answers[2], rtol=1e-12, atol=1e-12)


def test_one_fit_at_a_time_has_its_turn_while_the_others_go_on() -> None:
    source, alone, together, within = _Counted(), {}, {}, []

    def run(answers: dict):
        def fit(job: int, source) -> None:
            values = np.random.default_rng([3, job]).normal(size=(30, 1))
            for step in range(4 if job < 3 else 9):
                with source.turn() if job < 3 and step == 1 else contextlib.nullcontext():
                    within.append((job, step == 1))
                    values = _transposed_times(source, genotypes_times(source, values)) / 40.0
                    within.append((job, False))
            answers[job] = values

        return fit

    side_by_side(source, range(4), 1, run(alone))
    for _repeat in range(2):
        source.reads.clear()
        within.clear()
        side_by_side(source, range(4), 4, run(together))
        inside, most = set(), 0
        for job, enters in within:
            (inside.add if enters and job < 3 else inside.discard)(job)
            most = max(most, len(inside))
        assert most == 1 and sum(source.reads) == 42
        for job in range(4):
            np.testing.assert_allclose(together[job], alone[job], rtol=1e-12, atol=1e-12)


def test_as_many_have_their_turn_at_once_as_the_memory_has_room_for() -> None:
    """Six fits, each with 300 of the 1,000 bytes that are there: three at a time, and none is refused but for what there never is."""
    three, inside, most, refused = threading.Barrier(3, timeout=60.0), set(), [], []

    def fit(job: int, source) -> None:
        with source.turn(300):
            inside.add(job)
            most.append(len(inside))
            three.wait()
            genotypes_times(source, np.ones((30, 1)))
            inside.discard(job)
        try:
            with source.turn(1_001):
                raise AssertionError("there is no such room")
        except MemoryError:
            refused.append(job)

    with memory_scope(cpu_budget(1_000)) as broker:
        side_by_side(_Counted(), range(6), 6, fit)
        assert broker.held(HOST) == 0 and broker.peak(HOST) == 900
    assert max(most) == 3 and sorted(refused) == list(range(6))


def test_who_is_refused_the_turn_it_stood_in_line_for_stands_there_no_longer() -> None:
    """The second fit waits while the first has its turn, and once it is alone there is still no such room. Its next request is one that the others wait for."""
    began, stood, left = threading.Event(), [], []

    def fit(job: int, seat) -> None:
        line = seat.meeting._in_line
        if job == 0:
            with seat.turn(300):
                began.set()
                until = time.monotonic() + 60.0
                while not line and time.monotonic() < until:
                    time.sleep(0.001)
                stood.append(len(line))
            return
        assert began.wait(60.0)
        with pytest.raises(MemoryError), seat.turn(1_001):
            raise AssertionError("there is no such room")
        left.append(len(line))

    with memory_scope(cpu_budget(1_000)):
        side_by_side(_Counted(), range(2), 2, fit)
    assert stood == [1] and left == [0]


def _with_room_for(most: int, begun: list[int], beside: list[int], ended: dict[int, int]):
    """A fit that finds no room where more than ``most`` are inside after its first read; ``beside``: how many are when one ends."""
    lock, inside = threading.Lock(), set()

    def run(job: int, seat) -> None:
        with lock:
            begun.append(job)
            inside.add(job)
        for step in range(3 + job):
            genotypes_times(seat, np.ones((30, 1)))
            with lock:
                if len(inside) > most:
                    inside.discard(job)
                    raise MemoryError(f"no room for {most + 1}")
        with lock:
            beside.append(len(inside))
            inside.discard(job)
            ended[job] = step

    return run


def test_who_finds_no_room_beside_the_others_is_run_again_with_fewer_of_them() -> None:
    """Four seats on a machine that holds two fits: two give theirs up, and all six fits end."""
    begun, beside, ended = [], [], {}
    side_by_side(_Counted(), range(6), 4, _with_room_for(2, begun, beside, ended))
    assert ended == {job: 2 + job for job in range(6)} and len(begun) == 8 and max(beside) == 2


@pytest.mark.parametrize("reason, runs", [("a request", [8, 4, 2, 2, 1, 1, 4]), ("the memory", [8, 4, 2, 2, 4, 2, 2])])
def test_work_that_fails_is_done_again_in_halves(reason: str, runs: list[int]) -> None:
    """So a request that fails costs no other fit its answer, and what the memory doesn't hold at once is done in parts."""
    sizes, failed, answers = [], [], {}

    def halves(_source, numbers: list[int]) -> BlockWork:
        def block(start: int, *_arguments) -> None:
            if start:
                return
            sizes.append(len(numbers))
            if reason == "a request" and 3 in numbers:
                raise FloatingPointError("no half of 3")
            if reason == "the memory" and len(numbers) > 3:
                raise MemoryError

        return BlockWork(block=block, answers=lambda: [number / 2 for number in numbers])

    def run(job: int, source) -> None:
        try:
            answers[job] = source.together(halves, job)
        except FloatingPointError:
            failed.append(job)

    side_by_side(_Counted(), range(8), 8, run)
    assert sizes == runs and failed == ([3] if reason == "a request" else [])
    assert answers == {job: job / 2 for job in range(8) if job not in failed}


def test_a_round_is_one_read_whatever_the_fits_ask_for_and_work_that_fails_leaves_the_others_theirs() -> None:
    """Two fits multiply forth, two back and one asks for what no block can do: one read answers four, and one more tells of the
    fifth that it fails alone too."""
    source, answers = _Counted(), {}
    generator = np.random.default_rng(3)
    asked = [(genotype_products, generator.normal(size=(30, 2))), (_transposed_products, generator.normal(size=(40, 1)))] * 2

    def breaks(_source, _requests) -> BlockWork:
        def block(start: int, *_arguments) -> None:
            if start:
                raise FloatingPointError("the second block")

        return BlockWork(block=block, images=(1,), answers=list)

    def run(job: int, seat) -> None:
        try:
            answers[job] = seat.together(*([*asked, (breaks, None)][job]))
        except FloatingPointError as error:
            answers[job] = str(error)

    side_by_side(source, range(5), 5, run)
    assert source.reads == [2 + 2 + 1 + 1 + 1, 1] and answers.pop(4) == "the second block"
    for job, answer in answers.items():
        np.testing.assert_allclose(answer, source.together(*asked[job]), rtol=1e-12, atol=1e-12)


def test_a_job_that_raises_stops_those_that_wait() -> None:
    begun = threading.Event()

    def run(job: int, source) -> None:
        if job == 1:
            begun.wait(10.0)
            raise KeyboardInterrupt
        begun.set()
        for _step in range(1_000_000):
            genotypes_times(source, np.ones((30, 1)))

    with pytest.raises(KeyboardInterrupt):
        side_by_side(_Counted(), [0, 1], 2, run)


def _parts(answer) -> list[np.ndarray]:
    return [answer] if isinstance(answer, np.ndarray) else [part for own in answer for part in _parts(own)]


def test_every_read_answers_each_of_several_requests_to_the_bit_as_it_does_alone() -> None:
    _standardized, codes, means, scales, bounds, covariates, weights, variances, _prior_mean, _response = _coded_problem(5)
    source = dual_solve.StreamedDualSource(_CodeTileSource(codes, means, scales, bounds, np, 1 << 26))
    generator = np.random.default_rng(6)
    lefts = [generator.normal(size=(source.sample_count, width)) for width in (1, 3, 6)]
    rights = [generator.normal(size=(source.variant_count, width)) for width in (2, 1, 9)]
    # The second fit has one covariate less than the first.
    models = [dual_solve.DualModels(weights[:, own], variances[:, own], covariates[:, first:]) for first, own in enumerate(([0, 3], [1]))]
    widths = [own.covariates.shape[1] for own in models]
    weighted, factor = [generator.normal(size=(source.sample_count, width)) for width in widths], [generator.normal(size=(width, width)) for width in widths]
    records = source.variant_count
    ties, laws = TieGroups(np.arange(records), np.arange(records), generator.choice([-1.0, 1.0], records)), [
        SampledDraws(
            effects=generator.normal(size=(records, draws)).astype(np.float32), **{name: np.zeros(records) for name in ("mean", "variance", "positive", "prior_variance")}, key=(1, 1),
        ) for draws in (4, 7)
    ]
    wanted = {
        trait_data.genotype_products: rights,
        full_data_fit._transposed_products: lefts,
        full_data_fit._variance_sums: [(variances[:, model], weighted[model], factor[model], rights[2][:, model]) for model in range(2)],
        full_data_fit._draw_covariates: [(law, ties, rights[2][:, model], weighted[model], 1 << 20) for model, law in enumerate(laws)],
        dual_solve._operator_images: [(lefts[0], np.array([1]), models[0].variances), (lefts[1], np.zeros(3, dtype=np.int64), models[1].variances)],
        dual_solve._column_squares: [(own, None) for own in models],
    }
    for work, requests in wanted.items():
        together, = dual_solve.one_read(source, [(work, requests)])
        for request, answer in zip(requests, together, strict=True):
            alone = source.together(work, request)
            for own, expected in zip(_parts(answer), _parts(alone), strict=True):
                np.testing.assert_array_equal(own, expected, err_msg=work.__name__)
    together, alone = ([np.empty((source.variant_count, own.model_count, width)) for own, width in zip(models, widths)] for _way in range(2))
    dual_solve.one_read(source, [(dual_solve._column_squares, list(zip(models, together, strict=True)))])
    for own, regressions, expected in zip(models, together, alone, strict=True):
        source.together(dual_solve._column_squares, (own, expected))
        np.testing.assert_array_equal(regressions, expected)


def test_a_predictors_variance_sums_are_those_of_regressions_held_for_all_records() -> None:
    _standardized, codes, means, scales, bounds, covariates, weights, variances, _prior_mean, _response = _coded_problem(5)
    source = dual_solve.StreamedDualSource(_CodeTileSource(codes, means, scales, bounds, np, 1 << 26))
    models = dual_solve.DualModels(weights[:, :1], variances[:, :1], covariates)
    held = np.empty((source.variant_count, 1, covariates.shape[1]))
    source.together(dual_solve._column_squares, (models, held))
    regressions, variance, mean = held[:, 0], variances[:, 0], np.random.default_rng(7).normal(size=source.variant_count)
    request = variance, models.weights * models.covariates, models.covariate_factor[0], mean
    _squares, image, moment, fitted = source.together(full_data_fit._variance_sums, request)
    expected = np.eye(covariates.shape[1]) + (regressions.T * variance) @ regressions
    np.testing.assert_allclose(moment, expected, rtol=0.0, atol=1e-12 * np.abs(expected).max())
    for own, right in ((image, variance[:, None] * regressions), (fitted[:, None], mean[:, None])):
        expected = genotypes_times(source, right)
        np.testing.assert_allclose(own, expected, rtol=0.0, atol=1e-10 * np.abs(expected).max())
