"""Searches side by side: what they ask for is worked out in common batches, and each ends as it would alone."""
from __future__ import annotations

import contextvars
import threading

import numba
import pytest

from sv_pgs.together import ask, side_by_side


def _collatz(batches: list[list[int]]):
    """The next number of each search, whose length then depends on its start; ``batches`` keeps what was asked together."""

    def following(numbers: list[int]) -> list[int]:
        batches.append(list(numbers))
        return [number // 2 if number % 2 == 0 else 3 * number + 1 for number in numbers]

    return following


def _steps(start: int, following) -> int:
    steps = 0
    while start != 1:
        start, steps = ask(following, start), steps + 1
    return steps


def test_each_search_ends_as_it_would_alone_and_shares_every_batch():
    starts = [7, 1, 27, 8, 7]
    alone: list[list[int]] = []
    expected = [_steps(start, _collatz(alone)) for start in starts]
    batches: list[list[int]] = []
    following = _collatz(batches)
    assert side_by_side([lambda start=start: _steps(start, following) for start in starts]) == expected
    # One batch a round, with every search that still runs, in the searches' order.
    assert [len(batch) for batch in batches] == [sum(steps > turn for steps in expected) for turn in range(max(expected))]
    assert batches[0] == [7, 27, 8, 7]
    assert all(len(batch) == 1 for batch in alone)


def test_only_equal_questions_share_a_batch():
    seen: list[tuple[str, list[int]]] = []

    def doubled(numbers):
        seen.append(("doubled", list(numbers)))
        return [2 * number for number in numbers]

    def squared(numbers):
        seen.append(("squared", list(numbers)))
        return [number * number for number in numbers]

    assert side_by_side([lambda: ask(doubled, 3), lambda: ask(squared, 3), lambda: ask(doubled, 5)]) == [6, 9, 10]
    assert seen == [("doubled", [3, 5]), ("squared", [3])]


def test_a_batch_that_fails_is_worked_out_for_each_alone():
    tried: list[list[int]] = []

    def divided(numbers):
        tried.append(list(numbers))
        return [12 // number for number in numbers]

    def search(number):
        try:
            return ask(divided, number)
        except ZeroDivisionError:
            return None

    assert side_by_side([lambda: search(3), lambda: search(0), lambda: search(4)]) == [4, None, 3]
    assert tried == [[3, 0, 4], [3], [0], [4]]


def test_the_first_failure_ends_every_search_and_closes_what_it_had_open():
    closed: list[str] = []

    def same(numbers):
        return numbers

    def waiting():
        try:
            while True:
                ask(same, 1)
        finally:
            closed.append("waiting")

    def failing():
        ask(same, 1)
        raise RuntimeError("no fixed point")

    before = threading.active_count()
    with pytest.raises(RuntimeError, match="no fixed point"):
        side_by_side([waiting, failing, waiting])
    assert closed == ["waiting", "waiting"]
    assert threading.active_count() == before


def test_only_one_search_runs_at_a_time_and_in_order():
    order: list[tuple[int, int]] = []

    def search(name):
        for turn in range(3):
            order.append((turn, name))
            ask(same, name)

    def same(names):
        return names

    side_by_side([lambda name=name: search(name) for name in range(4)])
    assert order == [(turn, name) for turn in range(3) for name in range(4)]


def test_a_search_sees_its_callers_settings_and_keeps_its_own():
    setting: contextvars.ContextVar[int] = contextvars.ContextVar("setting", default=0)
    token = setting.set(5)
    workers = numba.get_num_threads()
    numba.set_num_threads(1)
    try:

        def search(own):
            seen = setting.get(), numba.get_num_threads()
            setting.set(own)
            ask(list, own)
            return seen, setting.get()

        assert side_by_side([lambda: search(6), lambda: search(7)]) == [((5, 1), 6), ((5, 1), 7)]
        assert setting.get() == 5
    finally:
        numba.set_num_threads(workers)
        setting.reset(token)


def test_a_group_inside_a_search_shares_its_own_batches():
    batches: list[list[int]] = []

    def same(numbers):
        batches.append(list(numbers))
        return numbers

    def group(first):
        return sum(side_by_side([lambda: ask(same, first), lambda: ask(same, first + 1)])) + ask(same, 100 * first)

    assert side_by_side([lambda: group(1), lambda: group(3)]) == [103, 307]
    assert batches == [[1, 2], [3, 4], [100, 300]]
