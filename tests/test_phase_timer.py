"""The phase timing lines (``progress.timing``) are in the one form benchmarks/profile_log.py reads, hand every answer
through, and never stop or change the work they time."""
from __future__ import annotations

import time

import pytest

from benchmarks import profile_log
from sv_pgs.progress import TimedOracle, part, timing


def _timing_lines(capsys) -> list[profile_log.Phase]:
    return profile_log.parse(capsys.readouterr().err.splitlines()).phases


def test_a_timing_line_reads_back_as_its_phase_seconds_and_extras(capsys) -> None:
    timing("stage0", 2581.04, blocks=55, ld_gb=150.123456, root="run/step one")
    (phase,) = _timing_lines(capsys)
    assert (phase.name, phase.seconds) == ("stage0", 2581.0)
    # floats to four significant digits, anything else one token
    assert phase.extra == {"blocks": "55", "ld_gb": "150.1", "root": "run/step_one"}


def test_the_oracle_s_rounds_and_whole_are_timed_and_its_answers_pass_through(capsys) -> None:
    answers = []

    def oracle(hyperparameters):
        time.sleep(0.02)
        answers.append(list(hyperparameters))
        return [value * 2 for value in hyperparameters]

    timed = TimedOracle(oracle)
    assert timed([1.0, 2.0]) == [2.0, 4.0]
    time.sleep(0.03)
    assert timed([3.0]) == [6.0]
    timed.close()
    assert answers == [[1.0, 2.0], [3.0]] and timed.rounds == 2
    phases = _timing_lines(capsys)
    assert [phase.name for phase in phases] == ["eb_iteration", "eb_iteration", "eb"]
    first, second, whole = phases
    assert [first.extra["round"], second.extra["round"]] == ["1", "2"] and whole.extra["rounds"] == "2"
    # a round is one call to the next: its solve the call's own time, the rest what the loop did between calls
    assert float(first.extra["solve"]) >= 0.02 and float(first.extra["other"]) >= 0.03
    assert float(whole.extra["solve"]) >= 0.04


def test_a_round_s_time_is_divided_into_its_parts_each_without_those_within_it(capsys) -> None:
    @part("inner")
    def inner():
        time.sleep(0.03)

    @part("outer")
    def outer(hyperparameters):
        time.sleep(0.02)
        inner()
        return hyperparameters

    inner()  # before the first round, so in none
    timed = TimedOracle(outer)
    timed([1.0])
    inner()
    time.sleep(0.01)
    timed([2.0])
    timed.close()
    first, second = ({name: float(value) for name, value in phase.extra.items()} for phase in _timing_lines(capsys)[:2])
    assert first["inner"] >= 0.06 and first["outer"] >= 0.02 and second["inner"] >= 0.03
    # Time counted twice would be missing here.
    assert first["unnamed"] >= 0.01 and second["unnamed"] >= 0.0
    assert first["inner"] + first["outer"] + first["unnamed"] == pytest.approx(first["solve"] + first["other"], abs=1e-3)


def test_an_oracle_s_failure_reaches_the_loop_and_the_rounds_before_it_are_still_written(capsys) -> None:
    def failing(hyperparameters):
        raise FloatingPointError("no fixed point")

    timed = TimedOracle(failing)
    with pytest.raises(FloatingPointError, match="no fixed point"):
        timed([1.0])
    timed.close()
    assert [(phase.name, phase.extra["round" if phase.name == "eb_iteration" else "rounds"]) for phase in _timing_lines(capsys)] == [
        ("eb_iteration", "1"), ("eb", "1"),
    ]
