"""Which steps a job will keep and which it will run, and the most it can cost, said by submit.sh before the job is
reserved or submitted; and a yes asked of a person where a finished fit would have to be run again.

A step is kept where the run's mirror (or a base's, for a step before the fit) holds it finished by the version the
staged source writes (workspace_pipeline.STEP_VERSIONS) and every step it reads is kept. A changed config or input file
also makes a step again, and so can what a store of version 1 holds (_first_store_stands), which only the job can see,
once it has restored the run onto its disk: it then stops before it converts a finished store or repeats a finished fit
(workspace_pipeline._stop_before_repeating). The list says of which steps the records leave that open. Submitted again
with REFIT=1, the question is asked whatever this list says of the fit, and the yes lets the job repeat it.

It reads submit.sh's variables, prints the list on stderr and, after a yes, 1 on stdout. It changes nothing.
"""
from __future__ import annotations

import json
import os
import sys

try:
    from launcher.workspace import budget_guard
    from launcher.workspace import round as planner
except ImportError:  # run as a script, from its own directory
    import budget_guard
    import round as planner


def steps_of(cloud, run: str, base: str, source: str) -> tuple:
    """Each finished step's holder; for each step in order why the job runs it, or None where it is kept; and why a kept step
    is only taken on trust (``round.on_trust``), where it is. With fit_regions in the run's config the fit and the steps
    after it are each region's own, as regions/<region>/<step>."""
    text = cloud.read(f"{source}/source/sv_pgs/workspace_pipeline.py")
    if text is None:
        raise planner.RoundError(f"svpgs/{source}/source is not staged")
    wanted, config = planner.step_versions(text), json.loads(cloud.read(f"{run}/run_config.json") or "{}")
    regions = [f"{planner.REGIONS}/{region['name']}/" for region in config.get("fit_regions") or ()]
    within = f"{planner.REGIONS}/*/" if regions else ""
    held = {}
    for named in filter(None, (base, run)):
        held.update(planner.holders(cloud, named, planner.PREPARED)[0])
    held.update(dict.fromkeys(cloud.completed(run, within), run))
    finished_as = planner.records(cloud, held)
    same = {name: planner.same_versions(name.rpartition("/")[2], record, wanted, config) for name, record in finished_as.items()}
    trust = {name: reason for name, record in finished_as.items() if (reason := planner.on_trust(name.rpartition("/")[2], record, wanted))}
    begun = {path.removeprefix(f"{run}/run/").partition("fit.partial/")[0] for path in cloud.matching(f"{run}/run/{within}fit.partial/models/*/*/model.json")}
    why = {}
    for region in regions or [""]:
        names = {step: step if step in planner.PREPARED else region + step for step in planner.STEPS}
        finished = {step: same[name] for step, name in names.items() if name in held}
        _kept, made = planner.reusable(set(finished), finished, planner.STEPS)
        if "fit" not in finished and region in begun:
            made["fit"] += "; goes on from the models saved so far, or stops if they are of another version, config or input"
        why.update({name: made.get(step) for step, name in names.items()})
    return held, why, trust


def main() -> None:
    job = os.environ
    run, steps = job["RUN_ID"], planner.STEPS[: planner.STEPS.index(job["THROUGH"]) + 1]
    budget_guard.read()  # a ledger that cannot be read is named before a person is asked anything
    held, why, trust = steps_of(planner.Gcloud(job["OPS_BUCKET"], False), run, job.get("BASE_RUN", ""), job.get("STAGED_SOURCE") or run)
    shown = [name for name in why if name.rpartition("/")[2] in steps]
    for name in shown:
        kept = f"kept if the job finds it unchanged, finished in {held[name]}: {trust[name]}" if name in trust else f"kept, finished in {held.get(name)}"
        print(f"  {name:<{max(map(len, shown))}}  " + (f"runs: {why[name]}" if why[name] else kept), file=sys.stderr)
    again = [name for name in why if why[name] and name in held]
    if "store" in again:
        sys.exit(f"svpgs/{held['store']}/run/store is finished, and this source writes another version: the job would stop at it. Submit the source it was made by, or "
                 "a run without that store to convert it again.")
    rate = budget_guard.hourly(job["MACHINE_TYPE"], job["PROVISIONING_MODEL"], [{"type": job["RUN_DISK_TYPE"], "sizeGb": job["RUN_DISK_GB"]}])
    most = budget_guard.most_usd(rate, int(job["MAX_RUN_HOURS"]), int(job["MAX_RETRIES"]), int(job["TASK_COUNT"]))
    print(f"This job can cost at most ${most:.2f}.", file=sys.stderr)
    # A step made again before the fit also ends the finished fit that read it, in a job that goes no further than that step.
    fits = [name for name in again if name.rpartition("/")[2] == "fit"]
    if job.get("REFIT") != "1" and not (fits and any(why[name] for name in shown if name in {*planner.PREPARED, *fits})):
        return
    print(f"A finished fit of {run} would have to be run again, and every step after it.", file=sys.stderr)
    if not sys.stdin.isatty():
        sys.exit("Only a person at a terminal says yes to that; nothing is submitted.")
    print("Type yes to go on: ", end="", file=sys.stderr, flush=True)
    if sys.stdin.readline().strip() != "yes":
        sys.exit("Nothing is submitted.")
    print(1)


if __name__ == "__main__":
    try:
        main()
    except (planner.RoundError, budget_guard.BudgetError, budget_guard.GcloudError) as error:
        sys.exit(f"run_steps: {error}")
