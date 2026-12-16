"""The study's one money ledger: what every job of every run has cost or can still cost, against a cap a person typed.

    python3 launcher/workspace/budget_guard.py show                 # spent, reserved and left
    python3 launcher/workspace/budget_guard.py cap                  # type the cap (first, what the study has cost so far)
    python3 launcher/workspace/budget_guard.py settle --job NAME    # type what a job cost that Batch no longer shows
    python3 launcher/workspace/budget_guard.py submit --job NAME --spec job.json [--upload FILE gs://...]

LEDGER, one object under svpgs/ in the ops bucket, holds the cap, what the study had cost when the ledger was opened,
and every Batch job since: an ended job at what its VMs cost (spend.py's prices x the times Batch reports), any other at
the most it can cost (``most``). ``submit`` is the only way this repository starts a job. It adds the jobs of REGION that
the ledger lacks, however they were started, refuses a job that could take the study over its cap, and writes the
reservation only over the ledger it read, so two launchers never count on the same dollars. A ledger that is absent or
cannot be read stops it: nothing is taken as zero.

A job Batch does not show stays at the most it can cost: its launcher stopped before it submitted the job, or the job
was deleted after it ran, and nothing here can tell which. A person who knows types its cost (``settle``).

This is not a billing cap the provider enforces. Storage, queries, the launch machine and bills that come late are paid
from NON_JOB_USD of the cap. PROJECT_ID, REGION and OPS_BUCKET come from the environment.
"""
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


def _url() -> str:
    return f"gs://{os.environ['OPS_BUCKET']}/svpgs/{LEDGER}"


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


def read() -> tuple:
    """The ledger's generation and the ledger. The generation is read first: a write in between makes ours fail."""
    try:
        generation = int(json.loads(gcloud("storage", "objects", "describe", _url(), "--format=json"))["generation"])
        ledger = json.loads(gcloud("storage", "cat", _url()))
        for value in (ledger["cap_usd"], ledger["before_usd"], ledger["opened_at"], *(entry.get("cost_usd", entry["most_usd"]) for entry in ledger["jobs"].values())):
            amount(value)
    except (GcloudError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise BudgetError(f"the study's ledger {_url()} was not read, so what it has spent is unknown and nothing is started "
                          f"(budget_guard.py cap opens one where there is none): {error}") from error
    return generation, ledger


def write(ledger: dict, generation: int) -> bool:
    """The ledger over ``generation`` of it (0: where there is none); False where another launcher wrote first."""
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / LEDGER
        path.write_text(json.dumps(ledger, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        try:
            gcloud("storage", "cp", str(path), _url(), f"--if-generation-match={generation}")
        except GcloudError as error:
            if PRECONDITION.search(str(error)):
                return False
            raise
    return True


def update(change) -> dict:
    """``change`` applied to the ledger, read again each time another launcher wrote it first."""
    while True:
        generation, ledger = read()
        change(ledger)
        if write(ledger, generation):
            return ledger


def bring_up_to_date(ledger: dict) -> None:
    """Every job Batch lists that the ledger lacks entered at the most it can cost, and every ended one at what it cost.
    A job that had ended before the ledger was opened is in ``before_usd``."""
    for job in json.loads(gcloud("batch", "jobs", "list", *_in_region(), "--format=json") or "[]"):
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
    remaining = ledger["cap_usd"] - NON_JOB_USD - spent - math.fsum(open_jobs)
    return remaining, (f"${spent:.2f} spent, ${math.fsum(open_jobs):.2f} reserved for {len(open_jobs)} jobs not known to have ended, "
                       f"${NON_JOB_USD} kept for storage and queries, ${remaining:.2f} left of the study's ${ledger['cap_usd']:.2f}")


def submit(name: str, spec: Path, upload) -> None:
    """The job reserved in the ledger, ``upload``'s file copied to its URL, and the job submitted. The reservation is
    taken back only where the submission failed and Batch says it has no such job."""
    entry = {"most_usd": most(json.loads(spec.read_text(encoding="utf-8"))), "reserved_at": time.time(), "id": uuid.uuid4().hex}

    def reserve(ledger: dict) -> None:
        bring_up_to_date(ledger)
        # Ours already: the write that gcloud reported as refused was its own, sent twice.
        if ledger["jobs"].setdefault(name, entry) != entry:
            raise BudgetError(f"{name} is already in the study's ledger: a job's name is used once")
        remaining, shown = left(ledger)
        if remaining < 0:
            raise BudgetError(f"{name} can cost ${entry['most_usd']:.2f}, ${-remaining:.2f} more than is left, so it is not started. With it: {shown}. "
                              "Only the study's owner raises the cap (budget_guard.py cap)")

    def release(ledger: dict) -> None:
        if ledger["jobs"].get(name) == entry:
            del ledger["jobs"][name]

    print(f"{name} can cost at most ${entry['most_usd']:.2f}; with it, {left(update(reserve))[1]}", flush=True)
    try:
        if upload:
            gcloud("storage", "cp", *upload)
        gcloud("batch", "jobs", "submit", name, *_in_region(), f"--config={spec}")
    except GcloudError as error:
        try:
            gcloud("batch", "jobs", "describe", name, *_in_region())
        except GcloudError as shown:
            if ABSENT.search(str(shown)):
                update(release)
                raise BudgetError(f"{name} was not submitted, and its reservation is taken back: {error}") from None
        raise BudgetError(f"submitting {name} failed and Batch may have it: its reservation stays ({error})") from None


def typed(question: str) -> float:
    """An amount typed by a person: no option, script or agent gives one."""
    if not sys.stdin.isatty():
        raise BudgetError("an amount in the ledger is typed by a person at a terminal")
    return amount(float(input(question)))


def set_cap() -> dict:
    try:
        generation, ledger = read()
    except BudgetError as error:
        if not (isinstance(error.__cause__, GcloudError) and ABSENT.search(str(error.__cause__))):
            raise
        generation, ledger = 0, {"opened_at": time.time(), "jobs": {}, "before_usd": typed(
            "What the study has cost so far, in dollars (Cloud Billing's total, and what spend.py shows for the days it still lacks): ")}
    ledger["cap_usd"] = typed(f"The most the whole study may cost, in dollars, ${NON_JOB_USD} of it kept for storage and queries (now {ledger.get('cap_usd', 'not set')}): ")
    bring_up_to_date(ledger)
    if not write(ledger, generation):
        raise BudgetError("another launcher changed the ledger meanwhile: type the cap again")
    return ledger


def settle(name: str) -> dict:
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

    return update(change)


def render(template, output, variables):
    """Expand only the named deployment placeholders, preserving the task's shell variables."""
    content = template.read_text()
    for name in variables:
        if name not in os.environ:
            raise ValueError(f"missing deployment variable {name}")
        value = os.environ[name]
        # Values are embedded in shell double quotes or JSON: refuse shell syntax, quotes and controls.
        if not re.fullmatch(r"[a-zA-Z0-9_./:@+ -]*", value):
            raise ValueError(f"unsafe deployment variable {name}")
        content = content.replace("${" + name + "}", value)
    output.write_text(content)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("show", "cap", "settle", "submit", "render"))
    parser.add_argument("--job", help="The job's name in Batch.")
    parser.add_argument("--spec", type=Path, help="submit: the job's JSON.")
    parser.add_argument("--upload", nargs=2, metavar=("FILE", "URL"), help="submit: a file copied once the job is reserved.")
    parser.add_argument("--template", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--variables", nargs="+")
    args = parser.parse_args()
    try:
        if args.action == "render":
            render(args.template, args.output, args.variables)
        elif args.action == "submit":
            submit(args.job, args.spec, args.upload)
        else:
            if args.action == "show":
                _generation, ledger = read()
                bring_up_to_date(ledger)
            else:
                ledger = set_cap() if args.action == "cap" else settle(args.job)
            print(left(ledger)[1])
    except (ValueError, KeyError, GcloudError) as error:
        sys.exit(f"budget_guard: {error}")


if __name__ == "__main__":
    main()
