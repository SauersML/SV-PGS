"""A run's timeline, step by step, from its progress log; and the whole pipeline on a small fixture, on the CPU.

    python3 benchmarks/round_timeline.py progress-task0.full.log [--baseline BASE.json] [--save SIGNATURE.json]
    python -m benchmarks.round_timeline --fixture DIRECTORY [--baseline BASE.json] [--save SIGNATURE.json]

It prints each step's state, seconds and phases, every phase's count, work and seconds, and what is wrong: a step missing or
failed, a phase in the wrong step or without a rule, a fitted group without one of its phases. --save keeps the counts and seconds,
and --baseline prints an earlier file's beside them. Of a line's other text nothing is printed, so no count of people.

A log has to be one driver's: what stands between two steps' lines is the second one's work. Reading one needs only the standard
library (Python 3.8 or later). --fixture needs the repository's root as the working folder, for its tests package."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

try:
    from benchmarks import profile_log
except ImportError:  # run as a script, from its own directory
    import profile_log

STEP_NAMES = ("samples", "store", "phenotypes", "cohort", "measurement", "direct_sv", "fit", "score", "report", "effects", "export")
"""``all_of_us.run.STEP_NAMES``, in order (tests/test_round_timeline.py checks they agree); the log's analysis does
not import sv_pgs."""
ARM_PARTS = ("score", "effects")
"""``all_of_us.run.ARM_PARTS``: after an arm's partial fit, the only steps its run passes, each doing its arm's part
(the report is the finishing run's)."""
STEP = "step_"
"""A step line's phase prefix: ``step_<name>``."""
STATES = ("reused", "computed", "part", "failed")
GROUP_PHASES = ("stage0", "far_field", "summary_band")
"""The phases each fitted group runs once: its Stage 0, its far field and its summary band (``stage2_wiring``)."""
LOOP_PHASES = ("mean_field_solve", "eb")
"""The phases each fitted group runs at least once: a mean-field solve and an empirical Bayes loop."""
CURVATURE_PHASES = ("curvature_form", "response_solve", "response_products")
"""An empirical Bayes curvature call's parts, inside its eb_iteration (``full_data_fit``): the band route's form, the
response's posterior solves, the factor's among them, and its genotype products."""
ENGINE_PHASES = (*GROUP_PHASES, "resident_fill", "store_read", "mean_field_solve", "residual_check", "eb_iteration", "eb", *CURVATURE_PHASES, "mode_search", "variance_average", "closing")
"""The engine's phases, which belong inside the fit step; the resident fill and the streamed store reads are the device
route's, so a CPU run has none."""
FIT_PHASES = ("fit_open", "fit_request")
"""The fit step's own set-up: opening its inputs (``timing: fit_open``) and each arm's request with its starts (``fit_request``)."""
KEY_PHASES = (*(name + "_key" for name in STEP_NAMES), "bytes_digest", "genotype_file_fingerprint")
"""A step's key (``timing: <step>_key``, ``all_of_us.pipeline._run_step``) and its inputs' identities (``all_of_us.run.each``): every
step pays them, a reused one too, so they are its key's work, not the step's."""
SCORE_PHASES = ("score_batch", "score_arm")
"""A scoring batch (its models loaded, read with the store and committed) and an arm's whole (its batches made or read
back, ``all_of_us.score._arm_scores``)."""
OTHER_PHASES = ("store_restore", "fetch", "tree_digest")
"""The job's restore (run_step.sh, before the driver's first step), a finished step brought from a mirror by the step that reads it
(``all_of_us.run.fetch_step``) and a store's digest (a fit's, a score's)."""
JOB_PHASES = ("store_restore",)
"""The phases of a job, not of its driver's steps: the restore before the driver."""
KNOWN_PHASES = frozenset((*ENGINE_PHASES, *FIT_PHASES, *KEY_PHASES, *SCORE_PHASES, *OTHER_PHASES, *JOB_PHASES, *(STEP + name for name in STEP_NAMES)))
GROUP_LINE = re.compile(r"^stage2 wiring: group \d+ of \d+: ")
RESUMED_LINE = re.compile(r"^stage2 wiring: resumed completed models ")
COUNTED_EXTRAS = {"mean_field_solve": "sweeps", "eb": "rounds", "score_batch": "models"}
"""The extra each phase's lines sum into its count of work: a solve's sweeps, a loop's rounds, a batch's models."""
FIXTURE_ROUTE = (0.0, float("inf"))
"""The fixture's pass costs (``gram_space.pass_costs``: seconds over the samples, over the summary band), so its fit
takes the full-data route over the samples on every machine: the engine picks the cheaper pass by timing one, which a
fast or a loaded machine could flip, and the fixture's counts must repeat."""


@dataclass
class Step:
    name: str
    state: str
    phase: profile_log.Phase
    inside: list = field(default_factory=list)
    groups: int = 0
    resumed: int = 0

    @property
    def unattributed(self) -> float:
        """The step's seconds no phase inside it covers (the union of their spans, clipped to the step's)."""
        clipped = [replace(phase, end=min(phase.end, self.phase.end), seconds=min(phase.end, self.phase.end) - max(phase.start, self.phase.start))
                   for phase in self.inside]
        return max(self.phase.seconds - profile_log.covered(clipped), 0.0)


@dataclass
class Timeline:
    steps: list
    phases: list
    outside: list
    """The phases after the last step line (a driver that stopped mid-step), or of a log without step lines."""
    job: list
    """The job's own phases (JOB_PHASES), which belong to no step."""

    def drivers(self) -> list:
        """The steps by driver run: a run passes the steps in STEP_NAMES' order, so a step at or before the one logged
        before it begins another (the next driver of the job, or a region's run, which begins at its fit)."""
        runs: list = []
        for step in self.steps:
            if not runs or step.name not in STEP_NAMES or runs[-1][-1].name not in STEP_NAMES or (
                STEP_NAMES.index(step.name) <= STEP_NAMES.index(runs[-1][-1].name)
            ):
                runs.append([])
            runs[-1].append(step)
        return runs


def read(lines) -> Timeline:
    """The log's steps in order, each with the phases and group lines written since the step before it."""
    lines = list(lines)
    profile = profile_log.parse(lines)
    # profile_log keeps the timing lines in the order written; the same filter here walks them alongside the group lines.
    phases = iter(profile.phases)
    steps, pending, job, groups, resumed = [], [], [], 0, 0
    for line in lines:
        stamp, message = profile_log.STAMP.search(line), profile_log.MESSAGE.match(line.rstrip("\n"))
        if stamp is None or message is None:
            continue
        text = message.group(1)
        if GROUP_LINE.match(text):
            groups += 1
        elif RESUMED_LINE.match(text):
            resumed += 1
        elif profile_log.TIMING.match(text) and not text.startswith("resources: "):
            phase = next(phases)
            if phase.name in JOB_PHASES:
                job.append(phase)
            elif not phase.name.startswith(STEP):
                pending.append(phase)
            else:
                steps.append(Step(phase.name[len(STEP):], phase.extra.get("state", "?"), phase, pending, groups, resumed))
                pending, groups, resumed = [], 0, 0
    return Timeline(steps, profile.phases, pending, job)


def problems(timeline: Timeline) -> list:
    """What the log shows to be wrong, or done without its line: work that was skipped in silence has none. Empty for a whole, clean run."""
    found = []
    for run in timeline.drivers():
        names = [step.name for step in run]
        if any(name not in STEP_NAMES for name in names):
            found.append(f"unknown steps logged: {' '.join(name for name in names if name not in STEP_NAMES)}")
            continue
        order = list(STEP_NAMES)
        if any(step.name == "fit" and step.state == "part" for step in run):
            fit = STEP_NAMES.index("fit")
            order = [*STEP_NAMES[:fit + 1], *(name for name in STEP_NAMES[fit + 1:] if name in ARM_PARTS)]
        first = order.index(names[0]) if names[0] in order else 0
        # A driver passes every step from the first (a region's run, from its fit), each with its line; an arm's run
        # passes only ARM_PARTS after its fit's part.
        if names[0] not in ("samples", "fit") or names != order[first:first + len(names)]:
            found.append(f"a driver run logged {' '.join(names)}: a step between these has no line")
    for phase in timeline.phases:
        if phase.name not in KNOWN_PHASES:
            found.append(f"phase {phase.name} has no rule in benchmarks/round_timeline.py (KNOWN_PHASES): its time is counted nowhere")
    for step in timeline.steps:
        names = [phase.name for phase in step.inside]
        work = [name for name in names if name not in KEY_PHASES]
        if step.state not in STATES:
            found.append(f"step {step.name}: no state on its line")
        if step.state == "failed":
            found.append(f"step {step.name} failed")
        if step.state == "reused" and (work or step.groups):
            found.append(f"step {step.name} was reused but did work: {' '.join(sorted(set(work)))}")
        misplaced = sorted({name for name in names if (name in (*ENGINE_PHASES, *FIT_PHASES) and step.name != "fit") or (name in SCORE_PHASES and step.name != "score")
                            or (name.endswith("_key") and name != step.name + "_key")})
        if misplaced:
            found.append(f"step {step.name} holds another step's phases: {' '.join(misplaced)}")
        if step.name == "fit" and step.state in ("computed", "part"):
            for name in GROUP_PHASES:
                if names.count(name) != step.groups:
                    found.append(f"fit: {step.groups} groups fitted, {names.count(name)} {name} lines")
            for name in LOOP_PHASES:
                if names.count(name) < step.groups:
                    found.append(f"fit: {step.groups} groups fitted, {names.count(name)} {name} lines")
            # A fit that set out to fit an arm (its request line, just before the fitter) fits or resumes a group; one
            # whose every model was on disk (a merge of the arms' runs) has no request line and fits nothing.
            if step.groups + step.resumed == 0 and step.state == "computed" and "fit_request" in names:
                found.append("fit: computed with no group fitted or resumed")
        if step.name == "score" and step.state == "computed" and "score_batch" not in names and "score_arm" not in names:
            found.append("score: computed with no scoring batch and no arm's scores")
    if timeline.outside and timeline.steps:
        found.append(f"{len(timeline.outside)} phase lines after the last step's line: a step stopped before its line")
    return found


def signature(timeline: Timeline) -> dict:
    """The log's steps and states, and per phase its lines, its counted work (``COUNTED_EXTRAS``) and its seconds."""
    phases: dict = {}
    for phase in timeline.phases:
        entry = phases.setdefault(phase.name, {"count": 0, "work": 0, "seconds": 0.0})
        entry["count"] += 1
        entry["seconds"] = round(entry["seconds"] + phase.seconds, 1)
        extra = COUNTED_EXTRAS.get(phase.name)
        if extra is not None:
            try:
                entry["work"] += int(phase.extra.get(extra, 0))
            except ValueError:
                pass
    return {
        "steps": [[step.name, step.state] for step in timeline.steps],
        "groups": sum(step.groups for step in timeline.steps),
        "resumed": sum(step.resumed for step in timeline.steps),
        "phases": phases,
    }


def counts(signature: dict) -> dict:
    """A signature without its seconds: what a deterministic fixture repeats exactly."""
    return {
        "steps": signature["steps"], "groups": signature["groups"], "resumed": signature["resumed"],
        "phases": {name: {"count": entry["count"], "work": entry["work"]} for name, entry in signature["phases"].items()},
    }


def report(timeline: Timeline, baseline: dict | None = None) -> str:
    rows = [f"{'step':<12} {'state':<9} {'start':>9} {'seconds':>9} {'unattr. s':>9}  phases inside (count, seconds)"]
    for step in timeline.steps:
        inside: dict = {}
        for phase in step.inside:
            count, seconds = inside.get(phase.name, (0, 0.0))
            inside[phase.name] = (count + 1, seconds + phase.seconds)
        shown = ", ".join(f"{name} {count} {seconds:.1f}" for name, (count, seconds) in inside.items())
        groups = f"; {step.groups} groups fitted, {step.resumed} resumed" if step.name == "fit" else ""
        rows.append(
            f"{step.name:<12} {step.state:<9} {profile_log._offset(step.phase.start):>9} {step.phase.seconds:>9.1f} {step.unattributed:>9.1f}  {shown}{groups}"
        )
    current = signature(timeline)
    rows += ["", f"{'phase':<20} {'count':>6} {'work':>7} {'seconds':>9}" + ("  baseline: count work seconds" if baseline else "")]
    names = list(current["phases"]) + [name for name in (baseline or {}).get("phases", {}) if name not in current["phases"]]
    for name in names:
        entry = current["phases"].get(name, {"count": 0, "work": 0, "seconds": 0.0})
        line = f"{name:<20} {entry['count']:>6} {entry['work']:>7} {entry['seconds']:>9.1f}"
        if baseline:
            was = baseline.get("phases", {}).get(name)
            line += "  (none)" if was is None else f"  {was['count']:>5} {was['work']:>6} {was['seconds']:>9.1f}"
        rows.append(line)
    if baseline:
        same = counts(current) == counts(baseline)
        rows += ["", "counts equal the baseline's" if same else "counts differ from the baseline's (steps, states, groups or a phase's count or work)"]
    found = problems(timeline)
    rows += ["", *(f"problem: {problem}" for problem in found)] if found else ["", "no problem: every step and phase logged"]
    return "\n".join(rows)


def run_fixture(directory: Path) -> str:
    """The pipeline from samples to export, run twice in ``directory``, the second time reusing every step; its progress log. The
    measurement model, engine and scorer are the real ones and the inputs tests/test_workspace_pipeline.py's, with one model per trait
    and arm. It repeats exactly: one thread, fixed seeds and a pinned route (``FIXTURE_ROUTE``)."""
    import dataclasses
    import os

    from sv_pgs import all_of_us, gram_space, stage2_wiring
    from all_of_us.config import WorkspaceConfig, workspace_bindings
    from all_of_us.pipeline import run_pipeline
    from tests.oracles import fit_at_exponent
    from tests.test_workspace_pipeline import (
        BUDGET,
        _FakeBigQuery,
        _omop_rows,
        _persons,
        _write_inputs,
    )

    assert stage2_wiring.pass_costs is gram_space.pass_costs
    synthetic = _write_inputs(Path(directory) / "inputs")
    client = _FakeBigQuery(*_omop_rows(_persons()))
    raw = dict(
        synthetic.raw, cross_fit=False, direct_sv={"gatksv_calls": synthetic.gatksv_pattern},
        panel={"primary_fold": 0, "weights": {name: 1.0 for name in synthetic.raw["diseases"] + synthetic.raw["traits"]}},
    )
    config = WorkspaceConfig.from_mapping(raw)
    bindings = dataclasses.replace(workspace_bindings(), bigquery_client=lambda: client)
    patched = {"GOOGLE_PROJECT": "billing-project", "WORKSPACE_CDR": "aou_workspace.cdr_dataset"}
    saved_environment = {name: os.environ.get(name) for name in patched}
    saved = (all_of_us.fit_occasion_model, stage2_wiring.pass_costs)
    log = io.StringIO()
    os.environ.update(patched)
    # The occasion model at the identity transform (as tests/test_workspace_pipeline.py's dry run), and the pinned route.
    all_of_us.fit_occasion_model = lambda occasions, working_bytes: fit_at_exponent(occasions, 1.0, min(working_bytes, 1 << 28))
    stage2_wiring.pass_costs = lambda band, source, array_module: FIXTURE_ROUTE
    try:
        with contextlib.redirect_stderr(log):
            run_pipeline(config, bindings, BUDGET)
            run_pipeline(config, bindings, BUDGET)
    finally:
        all_of_us.fit_occasion_model, stage2_wiring.pass_costs = saved
        for name, value in saved_environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    (Path(directory) / "progress.log").write_text(log.getvalue(), encoding="utf-8")
    return log.getvalue()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("log", nargs="?", type=Path, help="A progress log (progress-task<i>.full.log).")
    source.add_argument("--fixture", type=Path, help="Run the CPU fixture in this new directory and read its log.")
    parser.add_argument("--baseline", type=Path, help="An earlier --save's signature to print beside this one.")
    parser.add_argument("--save", type=Path, help="Write this log's signature here.")
    args = parser.parse_args(argv)
    if args.fixture is not None:
        args.fixture.mkdir(parents=True)
        lines = run_fixture(args.fixture).splitlines()
    else:
        with args.log.open(encoding="utf-8", errors="replace") as handle:
            lines = handle.read().splitlines()
    timeline = read(lines)
    baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline is not None else None
    print(report(timeline, baseline))
    if args.save is not None:
        args.save.write_text(json.dumps(signature(timeline), indent=2) + "\n", encoding="utf-8")
    return 1 if problems(timeline) else 0


if __name__ == "__main__":
    sys.exit(main())
