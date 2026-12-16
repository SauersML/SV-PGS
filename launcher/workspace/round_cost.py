"""What a round's plan (launcher/workspace/round.py) will cost before any of its jobs is submitted: per arm (one fit job),
per merge (the part of a job that brings a trait's two arms to its report), per trait (both arms and the merge) and per
round. Each job's machine, provisioning model and run disk are priced at launcher/workspace/spend.py's list prices and
multiplied by its phases' minutes, and the round's wall clock is followed along the order its jobs wait on each other.
spend.py measures afterwards what the jobs did cost, against these same prices.

A job is {"name", "trait", "kind": "fit" or "merge", "machine", "model": "SPOT" or "STANDARD", "disk": {"type", "sizeGb"},
"minutes": {phase: minutes}, "after": [the jobs before it in the list that it waits for]}.

A preemption's expected cost is preemptions per hour of runtime times the job's hours times the minutes each one redoes, at
the job's rate (first order): everything before the empirical Bayes and half of that.

The projection is set against today's layout for the same traits at the same preemption rate, thing by thing, with a
fifth of today's as the target: one fit job per (trait, arm) on an a2-highgpu-2g with a 2000 GiB pd-balanced disk, then
one job per trait, on the same shape, that restores the store, finds both arms and scores them. This is how the AoU rounds
have run.
"""
from __future__ import annotations

try:
    from launcher.workspace import spend
except ImportError:  # run as a script, from its own directory
    import spend

PHASES = ("start", "restore", "store_digest", "fit_setup", "stage0", "band_fill", "eb", "score", "merge")
"""A job's phases in order, named as launcher/workspace/round.py names them: queue, boot and environment; the mirror
restore; the store's digest; the fit's set-up before Stage 0; Stage 0; the summary band, far field, moment starts and
resident fill; the empirical Bayes; scoring and effects; a merge's work toward the report."""
PRE_EB = PHASES[: PHASES.index("eb")]
TODAY = {
    "fit": {"start": 10, "restore": 17, "store_digest": 12, "fit_setup": 5.3, "stage0": 46.5, "band_fill": 55, "eb": 120},
    "merge": {"start": 10, "restore": 17, "store_digest": 12, "merge": 36},
}
"""Today's minutes by job kind [real]: per arm, boot and environment ~10 (an estimate, unmeasured), restore 17, the store's
digest 12, set-up 5.3 (key checks 4.9, store open and wiring 0.4), Stage 0 43-50 (53-73 projected in the live round), band
9-14 + moment starts 25+ + fill ~20, and EB 1-5 h (2 h here). A merge job per trait runs 1-1.5 h: its own restore and
digest, then scoring both arms."""
PREEMPTIONS_PER_HOUR = 0.05
"""An assumption, not a measurement: Google publishes no Spot preemption rate. Spot GPU VMs were preempted "often" in the
AoU rounds, and a round of 22 arms of ~4.5 h (~100 VM-hours) with ~5 restarts is 0.05 an hour of runtime. A higher rate
weighs on long jobs that redo much: at 0.2 an hour today's layout loses ~$330 a round to preemptions."""
TARGET_FRACTION = 0.2
"""The cost goal: each thing (an arm, a merge, a trait, a round) at a fifth of what today's layout costs for it."""
GPU_TYPE = {"a2-highgpu": "nvidia-tesla-a100", "a2-ultragpu": "nvidia-a100-80gb"}
ARMS = ("snv_indel", "with_sv")


def rate(job: dict) -> float:
    """The job's VM and disk price per hour (spend.usd_per_hour), refusing a machine spend.py has no price for."""
    usd, unpriced = spend.usd_per_hour(job["machine"], job["model"], [job["disk"]])
    if usd is None or unpriced:
        raise ValueError(f"{job['name']}: {'; '.join(unpriced)}")
    return usd


def gpu_count(machine: str) -> int:
    """An A2's GPUs, from its name (a2-highgpu-2g: 2); 0 for a machine without them."""
    suffix = machine.rsplit("-", 1)[-1]
    return int(suffix[:-1]) if machine.startswith("a2-") and suffix.endswith("g") and suffix[:-1].isdigit() else 0


def layout_today(traits: list[str]) -> list[dict]:
    """Today's jobs for ``traits``."""
    shape = {"machine": "a2-highgpu-2g", "model": "SPOT", "disk": {"type": "pd-balanced", "sizeGb": 2000}}
    jobs = []
    for trait in traits:
        fits = [{"name": f"{trait}-{arm}", "trait": trait, "kind": "fit", **shape, "minutes": TODAY["fit"], "after": []} for arm in ARMS]
        jobs += [*fits, {"name": f"{trait}-merge", "trait": trait, "kind": "merge", **shape, "minutes": TODAY["merge"], "after": [job["name"] for job in fits]}]
    return jobs


def project(jobs: list[dict], preemptions_per_hour: float) -> dict:
    """Each job's rate, minutes, expected preemption minutes and dollars; the dollars by phase; the dollars by thing (each
    fit job, each merge, each trait's jobs together); the total; and the wall clock, the longest chain of jobs through
    "after" (each job's own minutes with its expected preemptions)."""
    rows, by_phase, by_trait, ends = [], {}, {}, {}
    for job in jobs:
        usd_per_hour, minutes = rate(job), job["minutes"]
        own = sum(minutes.values())
        lost = preemptions_per_hour * own / 60 * (sum(minutes.get(phase, 0) for phase in PRE_EB) + minutes.get("eb", 0) / 2)
        for phase, value in [*minutes.items(), ("preemptions", lost)]:
            by_phase[phase] = by_phase.get(phase, 0.0) + usd_per_hour * value / 60
        usd = usd_per_hour * (own + lost) / 60
        by_trait[job["trait"]] = by_trait.get(job["trait"], 0.0) + usd
        ends[job["name"]] = max((ends[name] for name in job["after"]), default=0.0) + own + lost
        rows.append({"name": job["name"], "kind": job["kind"], "machine": job["machine"], "model": job["model"], "gpus": gpu_count(job["machine"]),
                     "usd_per_hour": usd_per_hour, "minutes": own, "preemption_minutes": lost, "usd": usd})
    things = {
        "arm": [row["usd"] for row in rows if row["kind"] == "fit"],
        "merge": [row["usd"] for row in rows if row["kind"] == "merge"],
        "trait": list(by_trait.values()),
    }
    return {"jobs": rows, "by_phase": {phase: by_phase[phase] for phase in (*PHASES, "preemptions") if phase in by_phase}, "things": things,
            "usd": sum(row["usd"] for row in rows), "wall_minutes": max(ends.values(), default=0.0)}


def _mean(values: list) -> float:
    return sum(values) / len(values)


def report(projection: dict, preemptions_per_hour: float, today: dict) -> str:
    """The projection as text, each thing beside today's layout for the same traits and a fifth of it (TARGET_FRACTION)."""
    lines = [f"preemptions: {preemptions_per_hour:g} per hour of a job's runtime, each redoing the job's redo minutes"]
    lines.append(" ".join((f"{'job':<24}", f"{'machine':<17}", f"{'model':<8}", f"{'$/h':>6}", f"{'min':>7}", f"{'preempt':>8}", f"{'$':>8}")))
    for row in projection["jobs"]:
        lines.append(" ".join((f"{row['name']:<24}", f"{row['machine']:<17}", f"{row['model']:<8}", f"{row['usd_per_hour']:>6.3f}",
                               f"{row['minutes']:>7.1f}", f"{row['preemption_minutes']:>8.1f}", f"{row['usd']:>8.2f}")))
    lines += ["", f"{'phase':<12} {'$':>8}"]
    lines += [f"{phase:<12} {usd:>8.2f}" for phase, usd in projection["by_phase"].items()]
    lines += ["", f"{'thing':<8} {'n':>3} {'mean $':>8} {'max $':>8} {'today $':>8} {'target $':>8} {'of today':>8}"]
    for thing, values in (*projection["things"].items(), ("round", [projection["usd"]])):
        if not values:
            continue
        cells = f"{thing:<8} {len(values):>3} {_mean(values):>8.2f} {max(values):>8.2f}"
        before = _mean(today["things"][thing] if thing != "round" else [today["usd"]])
        cells += f" {before:>8.2f} {TARGET_FRACTION * before:>8.2f} {_mean(values) / before:>8.2f}"
        lines.append(cells)
    fits = [row for row in projection["jobs"] if row["kind"] == "fit"]
    one = sum(1 for row in fits if row["gpus"] == 1)
    if 0 < one < len(fits):
        lines += ["", f"canaries: {one} of {len(fits)} arms on one GPU, the others on {sorted({row['machine'] for row in fits if row['gpus'] != 1})}; "
                  "put every arm on one GPU once the canaries' Stage 0, fill and host memory lines are read"]
    lines += ["", f"projected round: ${projection['usd']:.2f} over {len(projection['jobs'])} jobs, "
              f"{projection['wall_minutes']:.0f} min from the first job's start to the last job's end"]
    verdict = "within" if projection["usd"] <= TARGET_FRACTION * today["usd"] else "OVER"
    lines.append(f"{verdict} a fifth of today's ${today['usd']:.2f} for the same traits (${TARGET_FRACTION * today['usd']:.2f})")
    lines.append(f"VM and disk time only, at spend.py's list prices ({spend.PRICES_SOURCE}); not storage or Spot price changes")
    return "\n".join(lines)
