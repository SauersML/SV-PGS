"""A run's phase timeline from its progress log, with what each phase used of the GPUs, CPU, disk, network and memory.

    python3 benchmarks/profile_log.py progress-task0.full.log [--all]
    python -m benchmarks.profile_log fit.log --row [--model MODEL]

It reads the ``timing:`` lines (sv_pgs/phase_timer.py), the ``resources:`` line of each minute (launcher/workspace/
sample_resources.py) and the lines that say where a silent driver is (sv_pgs/progress.py), and prints, in offsets from the
log's start:
1. each phase's start and seconds, its GPU use (median, 95th percentile), CPU share, transfer rates and peak memory;
2. the phases that repeat: count, total, median, 95th percentile and largest seconds (--all lists each one under 1);
3. each empirical Bayes loop's seconds in solves, in the curvature and in the rest, and its rounds with a halved step;
4. the stalls: --stall-minutes without a progress line and with the GPUs under --idle-util percent, and the code there.
No count of people and no other text of the log is printed. The standard library is enough, on Python 3.8 or later.

With --row it prints one fit's columns for ``benchmarks/results/*/fits.tsv`` instead (``row``), and with its saved model whether
it converged, the gain it left open and whether another solution was better (``verdict``).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

STAMP = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
RESIDENT = re.compile(r"\| (\d+) MB\] ")
MESSAGE = re.compile(r"^.*?\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:,\d+ \S+ [A-Z]+ |[^\]]*\] )(.*)$")
TIMING = re.compile(r"^timing: (\S+) ([0-9.]+) s(.*)$")
EXTRA = re.compile(r"(\w+)=(\S+)")
QUIET = re.compile(r"^quiet \d+ s; main thread at (.*)$")
CURVATURE = re.compile(r"^eb curvature: .* nodes; ([0-9.]+) s")
TRIAL = re.compile(r"^eb outer: model \d+ joint trial at fraction ([0-9.eE+-]+) of a step")
COMPLETED = re.compile(r"^stage2 wiring: completed models ")
GPU = re.compile(r"gpu\d+ (\d+)% ([0-9.]+)/([0-9.]+) GiB")
CPU = re.compile(r"cpu (\d+)% iowait (\d+)%")
MEMORY = re.compile(r"mem ([0-9.]+)/([0-9.]+) GiB")
DISK = re.compile(r"disk r ([0-9.]+) w ([0-9.]+) MiB/s")
NET = re.compile(r"net rx ([0-9.]+) tx ([0-9.]+) MiB/s")
REPEATED = ("mean_field_solve", "residual_check", "eb_iteration", "weight_trial", "score_batch", "uploaded_read", "response_solve", "response_products")
"""Phases a run has many of: summarized after the timeline (listed in it with --all)."""
SHOWN_EXTRAS = (
    "sweeps", "per_sweep", "solve", "other", "load", "predict", "gb", "ld_gb", "genotype_pass", "blocks", "parts", "files", "columns",
    "models", "rounds", "state", "iterations", "restarts", "passes", "solves", "warm", "means", "fixed_point", "curvature", "directions", "correction", "evidence",
    "weights", "inner", "gain", "moves", "weight", "unnamed",
)
"""The timing lines' extras the report shows: durations, sizes and counts of the run's
own work, never of people, and a pipeline step's state (``all_of_us.pipeline._run_step``: reused, computed, part or failed)."""
FRAMES_SHOWN = 4
DATA = ("tree_digest", "genotype_read", "stage0", "summary_band", "resident_fill", "uploaded_read")
"""The phases that read genotypes or make their LD."""
ROW = (
    "seconds_whole", "seconds_data", "seconds_curvature", "seconds_means", "seconds_prior", "seconds_modes", "seconds_closing", "seconds_unnamed",
    "rounds", "sweeps", "products", "residual_off",
)
"""The columns ``row`` reads from a log; ``benchmarks/results/README.md`` explains them."""


@dataclass
class Phase:
    name: str
    end: float
    seconds: float
    extra: dict

    @property
    def start(self) -> float:
        return self.end - self.seconds


@dataclass
class Sample:
    """A resources line: the minute before ``at``."""

    at: float
    gpu: float | None
    cpu: float | None
    disk_read: float | None
    disk_write: float | None
    net_rx: float | None
    memory: float | None


@dataclass
class Round:
    phase: Phase
    curvature: float
    halved: bool


@dataclass
class Loop:
    phase: Phase
    rounds: list


@dataclass
class Profile:
    phases: list = field(default_factory=list)
    samples: list = field(default_factory=list)
    resident: list = field(default_factory=list)
    activity: list = field(default_factory=list)
    quiet: list = field(default_factory=list)
    loops: list = field(default_factory=list)
    rounds: list = field(default_factory=list)
    """Every loop's rounds, and those of a loop the log's end cut off."""
    searches: list = field(default_factory=list)
    """The solves of the search for other solutions, which runs after a loop has ended."""
    span: float = 0.0


def _sample(at: float, message: str) -> Sample:
    gpus = [float(match.group(1)) for match in GPU.finditer(message)]
    cpu, memory, disk, net = CPU.search(message), MEMORY.search(message), DISK.search(message), NET.search(message)
    return Sample(
        at=at,
        gpu=sum(gpus) / len(gpus) if gpus else None,
        cpu=float(cpu.group(1)) if cpu else None,
        disk_read=float(disk.group(1)) if disk else None,
        disk_write=float(disk.group(2)) if disk else None,
        net_rx=float(net.group(1)) if net else None,
        memory=float(memory.group(1)) if memory else None,
    )


def inside(phase: Phase, others) -> bool:
    """Whether the phase's middle lies in one of the others. Its ends are only known to a second."""
    middle = phase.end - phase.seconds / 2
    return any(other.start <= middle <= other.end for other in others)


def parse(lines) -> Profile:
    """The profile of a log's lines: its phases in the order their lines were written (each at its phase's end); a line
    with no timestamp (a traceback, a partly copied last line) is skipped."""
    profile = Profile()
    first = None
    spent = 0.0
    halved = False
    rounds: list = []
    after_loop = None  # the solves since a loop ended: a search's, or those of the next loop's first round
    for line in lines:
        stamp, message = STAMP.search(line), MESSAGE.match(line.rstrip("\n"))
        if stamp is None or message is None:
            continue
        clock = datetime.strptime(stamp.group(1), "%Y-%m-%d %H:%M:%S")
        first = clock if first is None else first
        at = (clock - first).total_seconds()
        profile.span = max(profile.span, at)
        text = message.group(1)
        resident = RESIDENT.search(line)
        if resident:
            profile.resident.append((at, int(resident.group(1)) / 1024))
        if text.startswith("resources: "):
            profile.samples.append(_sample(at, text))
            continue
        quiet = QUIET.match(text)
        if quiet:
            profile.quiet.append((at, quiet.group(1)))
            continue
        profile.activity.append(at)
        curvature, trial, timing = CURVATURE.match(text), TRIAL.match(text), TIMING.match(text)
        if curvature:
            spent += float(curvature.group(1))
        elif trial:
            halved = halved or float(trial.group(1)) < 1.0
        elif COMPLETED.match(text):
            profile.searches += after_loop or []
            after_loop = None
        elif timing:
            phase = Phase(timing.group(1), at, float(timing.group(2)), dict(EXTRA.findall(timing.group(3))))
            profile.phases.append(phase)
            if phase.name == "eb_iteration":
                rounds.append(Round(phase, spent, halved))
                profile.rounds.append(rounds[-1])
                spent = 0.0
                halved = False
                profile.searches += [solve for solve in after_loop or [] if not inside(solve, [phase])]
                after_loop = None
            elif phase.name == "mean_field_solve" and after_loop is not None:
                after_loop.append(phase)
            elif phase.name == "eb":
                after_loop = []
                profile.loops.append(Loop(phase, rounds))
                rounds = []
    # Offsets from the earliest moment the log shows: a phase's start precedes its line.
    origin = min([0.0] + [phase.start for phase in profile.phases])
    for phase in profile.phases:
        phase.end -= origin
    for sample in profile.samples:
        sample.at -= origin
    profile.resident = [(at - origin, value) for at, value in profile.resident]
    profile.activity = [at - origin for at in profile.activity]
    profile.quiet = [(at - origin, chain) for at, chain in profile.quiet]
    profile.span -= origin
    return profile


def covered(phases) -> float:
    """The seconds inside at least one of the phases, which may nest."""
    seconds, reach = 0.0, -math.inf
    for phase in sorted(phases, key=lambda phase: phase.start):
        if phase.end > max(reach, phase.start):
            seconds += phase.end - max(phase.start, reach)
            reach = phase.end
    return seconds


def row(text: str) -> dict:
    """A fit's log as the columns ``ROW``, empty where it doesn't say. The parts add up to the whole, the log's own length,
    which it gives in whole seconds: ``seconds_unnamed`` is what no line speaks for. The search for other solutions is its
    own line's time or, without one, that of its solves; empty where the log ends before the fit does. A fit of several
    traits has one log, so its row is that of all of them together."""
    profile = parse(text.splitlines())
    if not profile.phases:
        return dict.fromkeys(ROW, "")

    def named(*names: str) -> list:
        return [phase for phase in profile.phases if phase.name in names]

    def exact(phase: Phase) -> float:  # its own seconds have one decimal, too few for a small fit's many short solves
        return float(phase.extra["sweeps"]) * float(phase.extra["per_sweep"]) if "per_sweep" in phase.extra else phase.seconds

    def total(name: str, extra: str):
        found = [float(phase.extra[extra]) for phase in named(name) if extra in phase.extra]
        return sum(found) if found else None

    rounds = [entry.phase for entry in profile.rounds]
    searches = named("mode_search", "posterior_chains") or profile.searches
    averages = named("variance_average")
    data = covered(phase for phase in named(*DATA) if not inside(phase, [*rounds, *searches, *averages]))
    curvature = sum(entry.curvature for entry in profile.rounds)
    means = sum(float(phase.extra["solve"]) for phase in rounds)
    prior = sum(float(phase.extra["other"]) for phase in rounds) - curvature + sum(phase.seconds for phase in averages)
    modes, closing = (sum(map(exact, phases)) if phases else None for phases in (searches, named("closing")))
    unnamed = profile.span - data - curvature - means - prior - (modes or 0.0) - (closing or 0.0)
    off = [float(phase.extra["off"]) for phase in named("residual_check") if "off" in phase.extra]
    seconds = (profile.span, data, curvature, means, prior, modes, closing, max(unnamed, 0.0))
    counts = (len(rounds), total("mean_field_solve", "sweeps") or 0, total("closing", "products"))
    return dict(zip(ROW, (
        *("" if value is None else f"{value:.1f}" for value in seconds), *("" if value is None else f"{value:.0f}" for value in counts),
        f"{max(off):.2g}" if off else "",
    )))


def verdict(folder: Path, model: int = 0) -> dict:
    """``converged``, ``open_gain`` and ``best_other`` of a saved model, the last two in nats: the gain its last check still
    saw, empty where it saw none that is finite, and how far the best other solution of the search lies above the fit's own,
    empty where it found none or the posterior was sampled, over all solutions at once. ``model`` counts the traits fitted together."""
    import numpy as np

    from sv_pgs.model_acceptance import acceptance, subset_refusals, unscorable_codes

    content = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    with np.load(folder / "arrays.npz") as arrays:
        terms = {name.split("/", 1)[1]: arrays[name][[model]] for name in arrays.files if name.startswith("certificate/")}
        # A solution's weight at a place of the genome is exp(its evidence there), normalized: averaged over the records and, where the trait is averaged
        # over several priors, each with places of its own, by their shares. The fit's own comes first; a shorter mixture of traits fitted together ends
        # in zeros.
        law, weights = f"scoring/{model}/draw_law/", np.ones(1)
        if law + "weights" in arrays:
            weights, places = arrays[law + "weights"], np.atleast_2d(arrays[law + "place"])
            records = sum(share * np.bincount(own, minlength=weights.shape[1]) for share, own in zip(arrays.get(law + "shares", np.ones(1)), places))
            weights = (weights @ records / max(1, places.shape[1]))[: int(terms["mixture_components"][0])]
    alone = len(content["model_names"]) == 1
    decision = content["acceptance"] if alone else acceptance(terms, subset_refusals(content["refusals"], [model]))
    state = "failed" if unscorable_codes(decision) else "yes" if decision["accepted"] else "no"
    gain = float(terms["remaining_gain"][0])
    with np.errstate(divide="ignore"):  # a weight too small to be held is infinitely far below
        best_other = f"{np.log(weights[1:].max()) - np.log(weights[0]):.3g}" if weights.size > 1 else ""
    return {"converged": state, "open_gain": f"{gain:.3g}" if math.isfinite(gain) else "", "best_other": best_other}


def _quantile(values: list, share: float) -> float:
    """The nearest-rank quantile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def _offset(seconds: float) -> str:
    whole = int(round(seconds))
    return f"+{whole // 3600}:{whole // 60 % 60:02d}:{whole % 60:02d}"


def _number(value, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _mean(values: list):
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def _usage(profile: Profile, start: float, end: float) -> dict:
    """The resource lines and resident memory inside (start, end]."""
    inside = [sample for sample in profile.samples if start < sample.at <= end]
    gpus = [sample.gpu for sample in inside if sample.gpu is not None]
    resident = [value for at, value in profile.resident if start <= at <= end]
    return {
        "gpu_median": statistics.median(gpus) if gpus else None,
        "gpu_p95": _quantile(gpus, 0.95) if gpus else None,
        "cpu": _mean([sample.cpu for sample in inside]),
        "disk_read": _mean([sample.disk_read for sample in inside]),
        "disk_write": _mean([sample.disk_write for sample in inside]),
        "net_rx": _mean([sample.net_rx for sample in inside]),
        "resident": max(resident) if resident else None,
    }


def _extras(phase: Phase) -> str:
    shown = [(name, value) for name, value in phase.extra.items() if name in SHOWN_EXTRAS]
    return " ".join(f"{name}={value}" for name, value in shown)


def _timeline(profile: Profile, show_all: bool) -> list:
    rows = [
        f"{'phase':<20} {'start':>9} {'seconds':>9} {'gpu% med':>8} {'p95':>5} {'cpu%':>5} {'disk r':>7} {'disk w':>7} {'net rx':>7} "
        f"{'rss GiB':>8}  extras"
    ]
    # By start, an enclosing phase before the phases inside it.
    for phase in sorted(profile.phases, key=lambda phase: (phase.start, -phase.seconds)):
        if phase.name in REPEATED and not show_all:
            continue
        usage = _usage(profile, phase.start, phase.end)
        rows.append(
            f"{phase.name:<20} {_offset(phase.start):>9} {phase.seconds:>9.1f} {_number(usage['gpu_median'], 0):>8} {_number(usage['gpu_p95'], 0):>5} "
            f"{_number(usage['cpu'], 0):>5} {_number(usage['disk_read']):>7} {_number(usage['disk_write']):>7} {_number(usage['net_rx']):>7} "
            f"{_number(usage['resident']):>8}  {_extras(phase)}"
        )
    return rows


def _repeated(profile: Profile) -> list:
    rows = [f"{'phase':<20} {'count':>6} {'total s':>9} {'median s':>9} {'p95 s':>8} {'max s':>8}  extras (medians)"]
    for name in REPEATED:
        phases = [phase for phase in profile.phases if phase.name == name]
        if not phases:
            continue
        seconds = [phase.seconds for phase in phases]
        medians = []
        for extra in sorted({key for phase in phases for key in phase.extra}):
            if extra not in SHOWN_EXTRAS:
                continue
            values = []
            for phase in phases:
                try:
                    values.append(float(phase.extra[extra]))
                except (KeyError, ValueError):
                    continue
            if values:
                medians.append(f"{extra}={statistics.median(values):.4g}")
        rows.append(
            f"{name:<20} {len(phases):>6} {sum(seconds):>9.1f} {statistics.median(seconds):>9.1f} {_quantile(seconds, 0.95):>8.1f} "
            f"{max(seconds):>8.1f}  {' '.join(medians)}"
        )
    return rows


def _loops(profile: Profile) -> list:
    rows = []
    for index, loop in enumerate(profile.loops, 1):
        rounds = loop.rounds
        solve = sum(float(entry.phase.extra.get("solve", 0.0)) for entry in rounds)
        curvature = sum(entry.curvature for entry in rounds)
        other = sum(entry.phase.seconds for entry in rounds) - solve - curvature
        searched = [entry for entry in rounds if entry.halved]
        usage = _usage(profile, loop.phase.start, loop.phase.end)
        rows.append(
            f"eb loop {index}: {loop.phase.seconds:.1f} s from {_offset(loop.phase.start)}, {len(rounds)} rounds: solve {solve:.1f} s, "
            f"curvature {curvature:.1f} s, other {other:.1f} s; line search {len(searched)} rounds, "
            f"{sum(entry.phase.seconds for entry in searched):.1f} s; gpu% median {_number(usage['gpu_median'], 0)}"
        )
        if rounds:
            seconds = [entry.phase.seconds for entry in rounds]
            rows.append(f"  rounds: median {statistics.median(seconds):.1f} s, p95 {_quantile(seconds, 0.95):.1f} s, last {seconds[-1]:.1f} s")
    return rows


def _stalls(profile: Profile, stall_seconds: float, idle_util: float) -> list:
    """Each stretch over ``stall_seconds`` without a progress line and without a busy resource line, with the quiet-stack
    frames seen in it; the log's end closes the last one. A line is busy where the GPUs reach ``idle_util`` percent, and it
    covers the minute before it."""
    rows = []
    activity = sorted(set(profile.activity))
    gaps = list(zip(activity, activity[1:]))
    if activity and profile.span > activity[-1]:
        gaps.append((activity[-1], profile.span))
    for before, after in gaps:
        if after - before <= stall_seconds:
            continue
        ongoing = after > activity[-1]
        stretches, start, low = [], before, []
        for sample in (sample for sample in profile.samples if before < sample.at <= after):
            if sample.gpu is None or sample.gpu < idle_util:
                low.append(sample)
                continue
            stretches.append((start, low[-1].at if low else start, low))
            start, low = sample.at, []
        stretches.append((start, after, low))
        for start, end, low in stretches:
            if end - start <= stall_seconds:
                continue
            gpus = [sample.gpu for sample in low if sample.gpu is not None]
            frames: dict = {}
            for at, chain in profile.quiet:
                if start <= at <= end:
                    shown = " < ".join(chain.split(" < ")[:FRAMES_SHOWN])
                    frames[shown] = frames.get(shown, 0) + 1
            rows.append(
                f"stall {_offset(start)} for {end - start:.0f} s{' to the log end' if ongoing and end == after else ''}: "
                f"gpu% max {_number(max(gpus) if gpus else None, 0)}, disk r {_number(_mean([sample.disk_read for sample in low]))} MiB/s, "
                f"net rx {_number(_mean([sample.net_rx for sample in low]))} MiB/s, {len(low)} resource lines"
            )
            for chain, seen in sorted(frames.items(), key=lambda item: -item[1]):
                rows.append(f"  quiet x{seen}: {chain}")
    return rows


def report(profile: Profile, show_all: bool = False, stall_seconds: float = 600.0, idle_util: float = 20.0) -> str:
    sections = [
        f"log span {_offset(profile.span)}; {len(profile.phases)} timing lines, {len(profile.samples)} resource lines "
        "(offsets from the log's start; rates in MiB/s, the GPUs' mean utilization, the driver's resident memory)",
        "",
        *_timeline(profile, show_all),
        "",
        *_repeated(profile),
    ]
    loops = _loops(profile)
    if loops:
        sections += ["", *loops]
    stalls = _stalls(profile, stall_seconds, idle_util)
    sections += ["", *(stalls or [f"no stall: no stretch over {stall_seconds / 60:.0f} minutes without a progress line and with the GPUs under {idle_util:.0f}%"])]
    return "\n".join(sections)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", type=Path, help="A progress log (progress-task<i>.full.log) or Batch task log.")
    parser.add_argument("--all", action="store_true", help="List the repeated phases in the timeline too.")
    parser.add_argument("--stall-minutes", type=float, default=10.0, help="A stall's least length without a progress line.")
    parser.add_argument("--idle-util", type=float, default=20.0, help="The GPU utilization, in percent, below which a stall's GPUs count as idle.")
    parser.add_argument("--row", action="store_true", help="Print the fit's columns for fits.tsv, a line of names and a line of values.")
    parser.add_argument("--model", type=Path, help="With --row: the fit's saved model.")
    args = parser.parse_args(argv)
    if args.row:
        found = {**(verdict(args.model) if args.model else {}), **row(args.log.read_text(encoding="utf-8", errors="replace"))}
        print("\t".join(found), "\t".join(found.values()), sep="\n")
        return 0
    with args.log.open(encoding="utf-8", errors="replace") as lines:
        profile = parse(lines)
    if not profile.phases:
        print("This log has no timing lines: its run ended before the first phase, or an older version wrote it. No phase can be shown.")
    print(report(profile, args.all, args.stall_minutes * 60.0, args.idle_util))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
