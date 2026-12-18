"""A part of a fit in a process of its own (``own_process``)."""
from __future__ import annotations

import mmap
import os
import signal

import numba
import numpy as np
import pytest

from sv_pgs import progress
from sv_pgs.memory_broker import HOST, memory_scope
from sv_pgs.own_process import OwnProcess
from sv_pgs.scale_mixture import MixtureHyperparameters
from sv_pgs.shared_arrays import in_shared, place_of, shared
from sv_pgs.side_by_side import side_by_side
from tests.budgets import cpu_budget
from tests.oracles import DenseDualSource


@pytest.fixture(scope="module")
def process():
    own = OwnProcess(lambda: 1)
    yield own
    own.close()


def back_and_forth(ask, values):
    """What ``ask`` says about twice the values, asked with a function that stays there."""
    doubled = 2.0 * values
    return ask(doubled, lambda factor: factor * doubled), os.getpid()


def test_a_call_there_uses_what_stayed_here(process) -> None:
    heard = []

    def ask(doubled, times):
        heard.append(doubled)
        return times(3.0) + 1.0

    # In small messages arrays go with the text, in large ones in memory that both map.
    for size in (5, 5_000):
        values = np.random.default_rng(size).normal(size=(size, 2))
        answer, where = process.call(back_and_forth, ask, values)
        np.testing.assert_array_equal(heard.pop(), 2.0 * values)
        np.testing.assert_array_equal(answer, 6.0 * values + 1.0)
        assert where != os.getpid()


def write_into(values, column):
    values[:, column] = 7.0
    return values[:, ::2]


def test_an_array_in_shared_memory_is_not_copied(process) -> None:
    values = in_shared(np.random.default_rng(1).normal(size=(3_000, 3)))
    part = process.call(write_into, values, 2)
    assert np.all(values[:, 2] == 7.0) and place_of(part) is not None
    np.testing.assert_array_equal(part, values[:, ::2])
    part[0, 0] = -1.0
    assert values[0, 0] == -1.0
    assert place_of(np.zeros(3_000)) is None and place_of(shared((3_000,))[5:]) is not None


def keep_some(ask, held):
    """Keeps the first of the arrays that it is given, and lets go of the second."""
    kept = ask()
    ask()
    held()
    del kept
    held()


def test_what_only_the_process_still_has_is_counted_here(process) -> None:
    alone, counted = progress.helpers[process._process.pid], []
    process.call(keep_some, lambda: np.ones(100_000), lambda: counted.append(alone()))
    assert counted == [-(-800_000 // mmap.PAGESIZE) * mmap.PAGESIZE, 0] and alone() == 0


@pytest.mark.parametrize("order", ["C", "F"])
def test_an_array_lies_there_as_it_does_here(process, order: str) -> None:
    values = np.asarray(np.random.default_rng(2).normal(size=(60, 70)), order=order)
    for given in (values, values[::-1, 3:], values.T):
        np.testing.assert_array_equal(process.call(np.array, given), given)


def ask_again(ask, start):
    other = MixtureHyperparameters(start.coefficients + 1.0, start.log_smoothing)
    ask(start)
    ask(other)
    ask(other)
    return other


def test_hyperparameters_asked_for_again_are_the_same_object(process) -> None:
    """The sweeps go on where they are asked for the same object."""
    asked, start = [], MixtureHyperparameters(np.arange(4.0), np.array([np.inf]))
    found = process.call(ask_again, asked.append, start)
    assert asked[0] is start and asked[1] is asked[2] is found and asked[1] is not start
    np.testing.assert_array_equal(found.coefficients, start.coefficients + 1.0)


def survive(ask):
    try:
        ask()
    except FloatingPointError as error:
        return str(error)


def fail(reason: str):
    raise np.linalg.LinAlgError(reason)


def test_what_is_raised_on_one_side_is_raised_on_the_other(process) -> None:
    def refuse():
        raise FloatingPointError("no fixed point")

    assert process.call(survive, refuse) == "no fixed point"
    with pytest.raises(np.linalg.LinAlgError, match="no factor"):
        process.call(fail, "no factor")
    assert process.call(abs, -2) == 2  # and it goes on


def die(how: int):
    os.kill(os.getpid(), how)


@pytest.mark.parametrize(("how", "raised"), [(signal.SIGKILL, MemoryError), (signal.SIGTERM, RuntimeError)])
def test_the_end_of_the_process_ends_the_call(how: int, raised: type[Exception]) -> None:
    own = OwnProcess(lambda: 1)
    with pytest.raises(raised, match="a fit's own process ended"):
        own.call(die, how)
    assert own.ended
    own.close()


def end_when_asked(ask):
    def end():
        os.kill(os.getpid(), signal.SIGKILL)

    ask(end)


def test_the_end_of_the_process_is_no_error_of_what_it_was_asked() -> None:
    """A fit's journal would keep that as the calculation's answer."""
    own, heard = OwnProcess(lambda: 1), []

    def ask(end):
        try:
            end()
        except Exception as error:
            heard.append(error)

    with pytest.raises(MemoryError, match="own process ended"):
        own.call(end_when_asked, ask)
    assert own.ended and not heard
    own.close()


def test_the_process_ends_when_nobody_waits_for_it() -> None:
    own = OwnProcess(lambda: 1)
    own._end.close()
    assert own._process.wait(timeout=60) in (0, 1)


def threads_there() -> int:
    return numba.get_num_threads()


def test_it_computes_on_as_many_threads_as_it_is_told() -> None:
    told = [1]
    own = OwnProcess(lambda: told[0])
    for told[0] in {1, numba.get_num_threads()}:
        assert own.call(threads_there) == told[0]
    own.close()


def search(ask, start):
    values = start
    for _step in range(3):
        values = ask(values) / 40.0
    return values, os.getpid()


def test_searches_side_by_side_have_a_process_each_and_share_the_reads() -> None:
    from sv_pgs.full_data_fit import _times, _transposed_times

    source, alone, together = DenseDualSource(np.random.default_rng(1).normal(size=(40, 30)), [(0, 12), (12, 30)]), {}, {}

    def into(answers):
        def run(job: int, own) -> None:
            start = np.random.default_rng([2, job]).normal(size=(30, 1))
            with own.apart():
                answers[job] = own.elsewhere(search, lambda values: _transposed_times(own, _times(own, values)), start)

        return run

    side_by_side(source, range(3), 1, into(alone))
    side_by_side(source, range(3), 3, into(together))
    assert {where for _values, where in alone.values()} == {os.getpid()}
    assert len({where for _values, where in together.values()} | {os.getpid()}) == 4
    for job in range(3):
        np.testing.assert_allclose(together[job][0], alone[job][0], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("each", [300, 600])
def test_a_process_has_a_lease_while_it_runs(each: int) -> None:
    """Two run side by side, whichever begins first. Where there is no room for a second one, its search waits for the first."""
    source, held, done = DenseDualSource(np.ones((4, 3)), [(0, 3)]), [], []

    def run(job: int, own) -> None:
        with own.apart():
            own.elsewhere(survive, lambda: held.append(broker.held(HOST)))
        done.append(job)

    with memory_scope(cpu_budget(1_000)) as broker:
        side_by_side(source, range(3), 2, run, process_bytes=each)
        assert broker.held(HOST) == 0
    assert sorted(done) == [0, 1, 2] and len(held) == 3 and set(held) <= {each * count for count in (1, 2) if each * count <= 1_000}
