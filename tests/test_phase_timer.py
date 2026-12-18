"""The phase timing lines (``progress.timing``) are in the one form benchmarks/profile_log.py reads, hand every answer
through, and never stop or change the work they time."""
from __future__ import annotations


from benchmarks import profile_log
from sv_pgs.progress import timing


def _timing_lines(capsys) -> list[profile_log.Phase]:
    return profile_log.parse(capsys.readouterr().err.splitlines()).phases


def test_a_timing_line_reads_back_as_its_phase_seconds_and_extras(capsys) -> None:
    timing("stage0", 2581.04, blocks=55, ld_gb=150.123456, root="run/step one")
    (phase,) = _timing_lines(capsys)
    assert (phase.name, phase.seconds) == ("stage0", 2581.0)
    # floats to four significant digits, anything else one token
    assert phase.extra == {"blocks": "55", "ld_gb": "150.1", "root": "run/step_one"}
