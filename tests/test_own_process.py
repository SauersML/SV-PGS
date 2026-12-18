"""A part of a fit in a process of its own (``own_process``)."""
from __future__ import annotations

import os
import signal

import numpy as np
import pytest

from sv_pgs.own_process import OwnProcess
from sv_pgs.side_by_side import side_by_side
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


def search(ask, start):
    values = start
    for _step in range(3):
        values = ask(values) / 40.0
    return values, os.getpid()


def test_searches_side_by_side_have_a_process_each_and_share_the_reads() -> None:
    from sv_pgs.full_data_fit import _transposed_times
    from sv_pgs.trait_data import genotypes_times

    source, alone, together = DenseDualSource(np.random.default_rng(1).normal(size=(40, 30)), [(0, 12), (12, 30)]), {}, {}

    def into(answers):
        def run(job: int, own) -> None:
            start = np.random.default_rng([2, job]).normal(size=(30, 1))
            with own.apart():
                answers[job] = own.elsewhere(search, lambda values: _transposed_times(own, genotypes_times(own, values)), start)

        return run

    side_by_side(source, range(3), 1, into(alone))
    side_by_side(source, range(3), 3, into(together))
    assert {where for _values, where in alone.values()} == {os.getpid()}
    assert len({where for _values, where in together.values()} | {os.getpid()}) == 4
    for job in range(3):
        np.testing.assert_allclose(together[job][0], alone[job][0], rtol=1e-12, atol=1e-12)
