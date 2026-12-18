"""The study's money ledger: what every job of every run has cost or can still cost, against a cap a person typed.

    python3 launcher/workspace/budget_guard.py show                 # spent, reserved and left
    python3 launcher/workspace/budget_guard.py cap                  # type the cap (first, what the study has cost so far)
    python3 launcher/workspace/budget_guard.py settle --job NAME    # type what a job cost that Batch no longer shows

With ``--run RUN`` each is about that run's own ledger, for a small run: its jobs with OWN_CAP=1 are held by its cap alone.

``submit``, which submit.py calls, is the only way this repository starts a job. An ended job counts at what its VMs cost, any other, also one that Batch
does not show, at the most it can (``most``). A ledger that is absent or cannot be read stops everything: nothing is taken as zero.
The provider enforces none of this; what jobs don't cover (storage, queries, late bills) is paid from NON_JOB_USD of the study's cap.
PROJECT_ID, REGION and OPS_BUCKET come from the environment."""
from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import uuid

try:
    from launcher.workspace import spend
except ImportError:  # run as a script, from its own directory
    import spend

LEDGER = "_ledger.json"
NON_JOB_USD = 750
OWN_CAP_USD = 50
"""The most that a run's own cap can be. It keeps nothing back for storage and queries, so a run that may cost more counts in the study's ledger."""
STARTUP_HOURS = 1
"""An allowance for each attempt's VM before its task runs: its maxRunDuration does not count that time."""
ENDED = ("SUCCEEDED", "FAILED", "CANCELLED")
ABSENT = re.compile(r"matched no objects|gs://\S+ not found: 404|Could not fetch resource:")
"""What gcloud prints where an object, a listing's prefix or a Batch job is not there. A failed login can name a 404 of its
own ("metadata service. Status: 404 Response: Not Found"), and taken for an absent job it would free the job's reservation."""
PRECONDITION = re.compile(r"HTTPError 412|Precondition Failed")
"""What gcloud prints where the object is not at the generation the write named."""


class BudgetError(ValueError):
    """Why no job may be started."""


class GcloudError(RuntimeError):
    """A gcloud command that failed, with what it said."""


def gcloud(*arguments: str) -> str:
    done = subprocess.run(["gcloud", *arguments], capture_output=True, text=True, check=False)
    if done.returncode:
        raise GcloudError(done.stderr.strip()[-500:] or f"gcloud {' '.join(arguments[:3])} exited {done.returncode}")
    return done.stdout


def _in_region() -> list:
    return [f"--project={os.environ['PROJECT_ID']}", f"--location={os.environ['REGION']}"]


def ledger_of(run: str) -> str:
    """The object under svpgs/ that holds ``run``'s own ledger, or the study's where ``run`` is empty."""
    return f"{run}/{LEDGER}" if run else LEDGER


def _url(run: str) -> str:
    return f"gs://{os.environ['OPS_BUCKET']}/svpgs/{ledger_of(run)}"


def amount(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise BudgetError(f"{value!r} is not an amount of dollars")
    return float(value)


def most_usd(hourly_usd: float, hours: float, retries: int, tasks: int = 1) -> float:
    """Every attempt of every task running to its cap of ``hours``, each on a VM of its own."""
    return hourly_usd * tasks * (retries + 1) * (hours + STARTUP_HOURS)


def hourly(machine: str, model: str, disks: list) -> float:
    """A VM's price an hour with its disks (spend.usd_per_hour), never one that leaves something out."""
    rate, unpriced = spend.usd_per_hour(machine, model, disks)
    if unpriced:
        raise BudgetError(f"spend.py has {'; '.join(unpriced)}")
    return rate


@contextlib.contextmanager
def _named(job: dict):
    """A spec or a record in Batch that a cost cannot be read from is a BudgetError that names the job."""
    try:
        yield
    except (AttributeError, LookupError, TypeError, ValueError) as error:
        raise BudgetError(f"what {job.get('name', 'this job')} costs is unknown ({error!r}): once it has ended, type it with budget_guard.py settle") from None


def most(job: dict) -> float:
    """The most a job can cost, from its spec or its record in Batch."""
    with _named(job):
        (group,), (instance,) = job["taskGroups"], job["allocationPolicy"]["instances"]
        if "policy" not in instance:
            raise BudgetError("it names an instance template, not a machine")
        task = group["taskSpec"]
        return most_usd(hourly(*spend.shape_of(job)), float(task["maxRunDuration"].rstrip("s")) / 3600, int(task.get("maxRetryCount", 0)), int(group.get("taskCount", 1)))


def cost(job: dict, tasks: list):
    """What an ended job's VMs cost, or None where Batch's record of its tasks is not whole."""
    with _named(job):
        if len(tasks) != int(job["taskGroups"][0].get("taskCount", 1)) or not all(task.get("status", {}).get("statusEvents") for task in tasks):
            return None
        now = datetime.datetime.now(datetime.timezone.utc)
        return hourly(*spend.shape_of(job)) * max(spend.task_hours(tasks, now), spend.job_hours(job, now)[0])


def so_far(job: dict) -> float:
    """What a job's VMs have cost by the hours Batch reports it RUNNING, at most: each task is counted for all of them."""
    with _named(job):
        hours, _note = spend.job_hours(job, datetime.datetime.now(datetime.timezone.utc))
        return hourly(*spend.shape_of(job)) * int(job["taskGroups"][0].get("taskCount", 1)) * hours


def read(run: str = "") -> tuple:
    """The generation of the study's ledger, or of ``run``'s own, and the ledger. The generation is read first: a write in between makes ours fail."""
    try:
        generation = int(json.loads(gcloud("storage", "objects", "describe", _url(run), "--format=json"))["generation"])
        ledger = json.loads(gcloud("storage", "cat", _url(run)))
        if ledger.get("run", "") != run:
            raise ValueError(f"it is the ledger of {ledger.get('run') or 'the study'}")
        for value in (ledger["cap_usd"], ledger["before_usd"], ledger["opened_at"], *(entry.get("cost_usd", entry["most_usd"]) for entry in ledger["jobs"].values())):
            amount(value)
    except (GcloudError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise BudgetError(f"{'the run' if run else 'the study'}'s ledger {_url(run)} was not read, so what it has spent is unknown and nothing is started "
                          f"(budget_guard.py cap{run and f' --run {run}'} opens one where there is none): {error}") from error
    return generation, ledger


def write(ledger: dict, generation: int) -> bool:
    """The ledger over ``generation`` of it (0: where there is none); False where another launcher wrote first."""
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / LEDGER
        path.write_text(json.dumps(ledger, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        try:
            gcloud("storage", "cp", str(path), _url(ledger.get("run", "")), f"--if-generation-match={generation}")
        except GcloudError as error:
            if PRECONDITION.search(str(error)):
                return False
            raise
    return True


def update(change, run: str = "") -> dict:
    """``change`` applied to the study's ledger, or to ``run``'s own, read again each time another launcher wrote it first."""
    while True:
        generation, ledger = read(run)
        change(ledger)
        if write(ledger, generation):
            return ledger


def jobs() -> list:
    """Every job that Batch lists."""
    return json.loads(gcloud("batch", "jobs", "list", *_in_region(), "--format=json") or "[]")


def bring_up_to_date(ledger: dict) -> None:
    """Every job Batch lists that the ledger lacks entered at the most it can cost, and every ended one at what it cost: a run's own
    ledger takes the run's, the study's takes all. A job that had ended before the ledger was opened is in ``before_usd``."""
    for job in jobs():
        if "run" in ledger and spend.run_of(job)[0] != ledger["run"]:
            continue
        name, ended = job["name"].rsplit("/", 1)[-1], job.get("status", {}).get("state") in ENDED
        if name not in ledger["jobs"]:
            if ended and spend.moment(job["createTime"]).timestamp() < ledger["opened_at"]:
                continue
            ledger["jobs"][name] = {"most_usd": most(job)}
        entry = ledger["jobs"][name]
        if ended and "cost_usd" not in entry:
            known = cost(job, json.loads(gcloud("batch", "tasks", "list", f"--job={name}", *_in_region(), "--format=json") or "[]"))
            if known is not None:
                entry["cost_usd"] = known


def left(ledger: dict) -> tuple:
    """(dollars left for new jobs, the ledger in one line)."""
    entries = ledger["jobs"].values()
    spent = ledger["before_usd"] + math.fsum(entry["cost_usd"] for entry in entries if "cost_usd" in entry)
    open_jobs = [entry["most_usd"] for entry in entries if "cost_usd" not in entry]
    kept, whose, beside = (0, f"{ledger['run']}'s own", "; storage and queries come on top") if "run" in ledger else (NON_JOB_USD, "the study's", "")
    remaining = ledger["cap_usd"] - kept - spent - math.fsum(open_jobs)
    return remaining, (f"${spent:.2f} spent, ${math.fsum(open_jobs):.2f} reserved for {len(open_jobs)} jobs not known to have ended, "
                       + (f"${kept} kept for storage and queries, " if kept else "") + f"${remaining:.2f} left of {whose} ${ledger['cap_usd']:.2f}{beside}")


def within(costs: list, cap_usd: float) -> bool:
    """Whether jobs that cost so much, or can at most, stay within a cap. Their sum is rounded once, so their order changes nothing."""
    return math.fsum(costs) <= cap_usd


def submit(name: str, spec: Path, upload, shared: str, cap_usd: float, run: str = "") -> None:
    """The job reserved in the study's ledger, or in ``run``'s own, ``upload``'s file copied to its URL, and the job submitted, unless the jobs of ``shared``,
    its round, can cost more than ``cap_usd`` with it. The reservation is taken back only where the submission failed and Batch says it has no such job."""
    entry = {"most_usd": most(json.loads(spec.read_text(encoding="utf-8"))), "reserved_at": time.time(), "id": uuid.uuid4().hex, "round": shared}

    def reserve(ledger: dict) -> None:
        bring_up_to_date(ledger)
        # Ours already: the write that gcloud reported as refused was its own, sent twice.
        if ledger["jobs"].setdefault(name, entry) != entry:
            raise BudgetError(f"{name} is already in the ledger: a job's name is used once")
        remaining, shown = left(ledger)
        if remaining < 0:
            raise BudgetError(f"{name} can cost ${entry['most_usd']:.2f}, ${-remaining:.2f} more than is left, so it is not started. With it: {shown}. "
                              f"Only the study's owner raises the cap (budget_guard.py cap{run and f' --run {run}'})")
        costs = [job.get("cost_usd", job["most_usd"]) for job in ledger["jobs"].values() if job.get("round") == shared]
        if not within(costs, cap_usd):
            raise BudgetError(f"{name} can cost ${entry['most_usd']:.2f}, ${math.fsum(costs) - cap_usd:.2f} more than is left of the ${cap_usd:.2f} for {shared} (spend_cap_usd), "
                              "so it is not started. A job that goes on counts at the most it can cost, and one that has ended at what it did")

    def release(ledger: dict) -> None:
        if ledger["jobs"].get(name) == entry:
            del ledger["jobs"][name]

    print(f"{name} can cost at most ${entry['most_usd']:.2f}; with it, {left(update(reserve, run))[1]}", flush=True)
    try:
        if upload:
            gcloud("storage", "cp", *upload)
        gcloud("batch", "jobs", "submit", name, *_in_region(), f"--config={spec}")
    except GcloudError as error:
        try:
            gcloud("batch", "jobs", "describe", name, *_in_region())
        except GcloudError as shown:
            if ABSENT.search(str(shown)):
                update(release, run)
                raise BudgetError(f"{name} was not submitted, and its reservation is taken back: {error}") from None
        raise BudgetError(f"submitting {name} failed and Batch may have it: its reservation stays ({error})") from None


def typed(question: str) -> float:
    """An amount typed by a person: no option, script or agent gives one."""
    if not sys.stdin.isatty():
        raise BudgetError("an amount in the ledger is typed by a person at a terminal")
    return amount(float(input(question)))


def set_cap(run: str) -> dict:
    """The study's cap, or ``run``'s own, typed by a person. A ledger is opened where there is none: every job of a run counts in the run's own."""
    try:
        generation, ledger = read(run)
    except BudgetError as error:
        if not (isinstance(error.__cause__, GcloudError) and ABSENT.search(str(error.__cause__))):
            raise
        generation, ledger = 0, {"run": run, "opened_at": 0, "jobs": {}, "before_usd": 0} if run else {"opened_at": time.time(), "jobs": {}, "before_usd": typed(
            "What the study has cost so far, in dollars (Cloud Billing's total, and what spend.py shows for the days it still lacks): ")}
    asked = (f"The most that the jobs of {run} may cost together, in dollars, up to {OWN_CAP_USD}; storage and queries come on top" if run else
             f"The most the whole study may cost, in dollars, ${NON_JOB_USD} of it kept for storage and queries")
    ledger["cap_usd"] = typed(f"{asked} (now {ledger.get('cap_usd', 'not set')}): ")
    if run and ledger["cap_usd"] > OWN_CAP_USD:
        raise BudgetError(f"a run's own cap is at most ${OWN_CAP_USD}: one that may cost more counts in the study's ledger, without OWN_CAP")
    bring_up_to_date(ledger)
    if not write(ledger, generation):
        raise BudgetError("another launcher changed the ledger meanwhile: type the cap again")
    return ledger


def settle(name: str, run: str) -> dict:
    """What a job that is over cost, typed by a person: one whose cost Batch's record does not give, or no longer."""
    name = name.rsplit("/", 1)[-1]
    try:
        state = json.loads(gcloud("batch", "jobs", "describe", name, *_in_region(), "--format=json"))["status"]["state"]
    except GcloudError as error:
        if not ABSENT.search(str(error)):
            raise
    else:
        if state not in ENDED:
            raise BudgetError(f"{name} is {state} in Batch: what it cost is known once it has ended")
    usd = typed(f"What {name} cost, in dollars: ")

    def change(ledger: dict) -> None:
        ledger["jobs"][name] = {"most_usd": usd, **ledger["jobs"].get(name, {}), "cost_usd": usd}

    return update(change, run)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("show", "cap", "settle"))
    parser.add_argument("--job", help="settle: the job's name in Batch.")
    parser.add_argument("--run", default="", help="A run's RUN_ID: its own ledger, not the study's.")
    args = parser.parse_args()
    try:
        if args.action == "show":
            _generation, ledger = read(args.run)
            bring_up_to_date(ledger)
        else:
            ledger = set_cap(args.run) if args.action == "cap" else settle(args.job, args.run)
        print(left(ledger)[1])
    except (ValueError, KeyError, GcloudError) as error:
        sys.exit(f"budget_guard: {error}")


if __name__ == "__main__":
    main()
