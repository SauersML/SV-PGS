"""The round's end-to-end gate (benchmarks/round_timeline.py): the whole pipeline on the CPU fixture logs every step and
every phase of its work, a rerun reuses every step and does no work, the fixture repeats its counts exactly, and a log
with a step or a phase missing, a phase no rule knows or a reused step that did work is flagged.

``python -m benchmarks.round_timeline --fixture DIR --baseline BASE.json`` prints the fixture's phase counts and seconds
beside an earlier run's."""
from __future__ import annotations

from pathlib import Path

import pytest

from all_of_us.run import STEP_NAMES
from benchmarks import profile_log, round_timeline
from tests.workspace import (  # noqa: F401
    BUDGET,
    _bindings,
    _Recorder,
    workspace,
)


def _fixture(directory: Path) -> tuple[round_timeline.Timeline, str]:
    log = round_timeline.run_fixture(directory)
    return round_timeline.read(log.splitlines()), log


@pytest.fixture(scope="module")
def fixture_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[round_timeline.Timeline, str, Path]:
    """The CPU fixture's two driver runs, once for the module's tests (~35 s in the VM)."""
    directory = tmp_path_factory.mktemp("round") / "first"
    timeline, log = _fixture(directory)
    return timeline, log, directory


def test_the_whole_round_on_the_cpu_fixture_logs_every_step_and_phase(fixture_run) -> None:
    """Samples to export with the production measurement model, engine, artifacts and scorer: each step has its line,
    computed the first time and reused the second with no work inside; each fitted group (two traits, two arms, one
    model each) its own Stage 0, directions, solves and empirical Bayes loop inside the fit; every
    model scored inside the score step."""
    timeline, log, directory = fixture_run
    assert round_timeline.problems(timeline) == []
    first, second = timeline.drivers()
    assert [step.name for step in first] == [step.name for step in second] == list(STEP_NAMES)
    assert {step.state for step in first} == {"computed"} and {step.state for step in second} == {"reused"}
    # A reused step pays its key and its inputs' identities (round_timeline.KEY_PHASES), nothing else.
    assert all(not step.groups and all(phase.name in round_timeline.KEY_PHASES for phase in step.inside) for step in second)
    assert {phase.name for step in second for phase in step.inside} >= {f"{name}_key" for name in STEP_NAMES}
    fit = first[STEP_NAMES.index("fit")]
    assert fit.groups == 4 and fit.resumed == 0
    names = [phase.name for phase in fit.inside]
    assert all(names.count(name) == 4 for name in round_timeline.GROUP_PHASES)
    assert names.count("eb") >= 4 and names.count("mean_field_solve") >= 4 and "tree_digest" in names
    score = first[STEP_NAMES.index("score")]
    assert sum(int(phase.extra["models"]) for phase in score.inside if phase.name == "score_batch") == 4
    assert not timeline.outside
    # The step lines carry their state into profile_log's timeline, and the gate's report reads clean.
    shown = profile_log.report(profile_log.parse(log.splitlines()))
    assert "state=computed" in shown and "state=reused" in shown
    shown = round_timeline.report(timeline)
    assert "no problem" in shown and "training rows" not in shown
    assert (directory / "progress.log").read_text(encoding="utf-8") == log


def _line(seconds: int, message: str) -> str:
    return f"[2026-10-20 10:{seconds // 60:02d}:{seconds % 60:02d} | 1.0s | 100 MB] {message}"


def _run_log(skip: tuple[str, ...] = (), extra: tuple[str, ...] = (), reused: bool = False) -> list[str]:
    """A driver run's log in the pipeline's line forms: one fitted group, its phases, a scoring batch; ``skip`` drops
    the timing lines of those phases or steps, ``extra`` adds a line before the fit's."""
    lines = []
    for at, name in enumerate(STEP_NAMES, start=1):
        if name == "fit" and not reused:
            lines += [
                _line(at, "stage2 wiring: group 1 of 1: models 0 on 300 training rows"),
                *(_line(at, f"timing: {phase} 0.5 s") for phase in ("tree_digest", "genotype_read", "stage0", "directions") if phase not in skip),
                *(_line(at, "timing: mean_field_solve 0.2 s model=0 outcome=solved sweeps=7") for _ in range(2) if "mean_field_solve" not in skip),
                *(_line(at, line) for line in ("timing: eb_iteration 0.3 s round=1", "timing: eb 0.4 s rounds=1") if "eb" not in skip),
                *(_line(at, line) for line in extra),
            ]
        if name == "score" and not reused and "score_batch" not in skip:
            lines.append(_line(at, "timing: score_batch 0.1 s models=1"))
        # Every step keys itself, a reused one too (the store's inputs with their identities).
        lines += [_line(at, f"timing: {identity} 0.1 s files=2") for identity in ("bytes_digest", "genotype_file_fingerprint") if name == "store"]
        lines.append(_line(at, f"timing: {name}_key 0.1 s"))
        if f"step_{name}" not in skip:
            lines.append(_line(at, f"timing: step_{name} {3.0 if name == 'fit' else 0.1} s state={'reused' if reused else 'computed'}"))
    return lines


def _problems(lines: list[str]) -> list[str]:
    return round_timeline.problems(round_timeline.read(lines))


def test_a_step_or_phase_missing_an_unknown_phase_and_a_reused_step_that_worked_are_flagged() -> None:
    assert _problems(_run_log()) == [] and _problems(_run_log() + _run_log(reused=True)) == []
    assert any("stage0" in problem for problem in _problems(_run_log(skip=("stage0",))))
    assert any("mean_field_solve" in problem for problem in _problems(_run_log(skip=("mean_field_solve",))))
    assert any("eb lines" in problem for problem in _problems(_run_log(skip=("eb",))))
    assert any("no scoring batch" in problem for problem in _problems(_run_log(skip=("score_batch",))))
    assert any("no line" in problem for problem in _problems(_run_log(skip=("step_cohort",))))
    assert any("KNOWN_PHASES" in problem for problem in _problems(_run_log(extra=("timing: an_unknown_phase 1.0 s",))))
    assert any("another step's phases: score_key" in problem for problem in _problems(_run_log(extra=("timing: score_key 1.0 s",))))
    # A reused step that read the store (its key matched, yet it digested or fitted) did work it should not have.
    worked = _run_log(reused=True)
    worked.insert(len(worked) - 5, _line(30, "timing: tree_digest 9.0 s"))
    assert any("reused but did work" in problem for problem in _problems(worked))
    failed = _run_log()
    failed[-1] = failed[-1].replace("state=computed", "state=failed")
    assert any("export failed" in problem for problem in _problems(failed))
    # A finishing fit finds every arm's models there and fits nothing; a fit that made an arm's request and
    # logged no group skipped its work.
    merged = [line for line in _run_log() if not any(marker in line for marker in ("stage2 wiring", "genotype_read", "stage0", "directions", "mean_field_solve", "eb"))]
    fit_at = next(index for index, line in enumerate(merged) if "step_fit " in line)
    merged.insert(fit_at, _line(30, "timing: fit_open 0.1 s load=0.1"))
    assert _problems(merged) == []
    merged.insert(fit_at + 1, _line(30, "timing: fit_request 0.1 s"))
    assert any("no group fitted or resumed" in problem for problem in _problems(merged))
    # A driver that stopped inside a step leaves its phases after the last step's line.
    assert any("after the last step" in problem for problem in _problems(_run_log() + [_line(59, "timing: stage0 1.0 s")]))
