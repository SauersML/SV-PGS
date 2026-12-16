"""The study's one money ledger (launcher/workspace/budget_guard.py) and the jobs submit.sh builds, against a fake gcloud
over local files, never a cloud account."""
import json
import os
import pty
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

import pytest

from launcher.workspace import budget_guard as guard

LAUNCHER = Path(__file__).parents[1] / "launcher/workspace"
LEDGER = f"gs://workspace/svpgs/{guard.LEDGER}"
HOURLY = 2.20401 + 0.10 * 2000 / 730
"""An a2-highgpu-1g on Spot with 2000 GB of pd-balanced, the fake cloud's job: spend.py's prices, added by hand."""


def test_render_preserves_runtime_variables_and_refuses_shell_injection(tmp_path, monkeypatch):
    template = tmp_path / "in"
    output = tmp_path / "out"
    template.write_text('${RUN_ID}: $RUN ${status} $(date) $!')
    monkeypatch.setenv("RUN_ID", "study-1")
    guard.render(template, output, ["RUN_ID"])
    assert output.read_text() == 'study-1: $RUN ${status} $(date) $!'
    monkeypatch.setenv("RUN_ID", "$(cat /private)")
    with pytest.raises(ValueError, match="unsafe"):
        guard.render(template, output, ["RUN_ID"])


def _fake_cloud(tmp_path, cap_usd=3000, before_usd=0):
    """A local fake gcloud (objects with generations, Batch jobs and tasks; one command at a time, as each is atomic),
    the study's ledger opened with ``cap_usd``, and the launcher's environment pointing at them."""
    executable = tmp_path / "gcloud"
    executable.write_text(f"#!{sys.executable}\n" + '''
import fcntl, fnmatch, json, os, signal, sys, time
from pathlib import Path
root = Path(os.environ["FAKE_CLOUD"])
lock = (root / "lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX)
def held(name):
    path = root / name
    return json.loads(path.read_text()) if path.exists() else {}
objects, generations, jobs = held("objects.json"), held("generations.json"), held("jobs.json")
args = sys.argv[1:]
option = {value.split("=", 1)[0]: value.split("=", 1)[1] for value in args if value.startswith("--") and "=" in value}
no_login = os.environ.get("FAKE_NO_LOGIN")
if no_login and no_login in " ".join(args):
    sys.exit("ERROR: (gcloud) There was a problem refreshing your current auth tokens: ('Failed to retrieve http://metadata.google.internal/token from the Google Compute Engine metadata service. Status: 404 Response: Not Found')")
if args[:2] == ["storage", "cp"]:
    source, target = args[2:4]
    if "--if-generation-match" in option and int(option["--if-generation-match"]) != generations.get(target, int(target in objects)):
        sys.exit("ERROR: (gcloud.storage.cp) HTTPError 412: At least one of the pre-conditions you specified did not hold.")
    objects[target] = Path(source).read_text()
    generations[target] = generations.get(target, 1) + 1
    (root / "objects.json").write_text(json.dumps(objects))
    (root / "generations.json").write_text(json.dumps(generations))
elif args[:3] == ["storage", "objects", "describe"]:
    if args[3] not in objects:
        sys.exit(f"ERROR: (gcloud.storage.objects.describe) {args[3]} not found: 404.")
    print(json.dumps({"generation": str(generations.get(args[3], 1))}))
elif args[:2] == ["storage", "cat"]:
    if not set(args[2:]) <= set(objects):
        sys.exit(f"ERROR: (gcloud.storage.cat) The following URLs matched no objects or files: {args[2:]}")
    print("".join(objects[name] for name in args[2:]))
elif args[:2] == ["storage", "ls"]:
    # As gcloud's, a * is part of one name: it matches no slash.
    alike = lambda name: name.count("/") == args[-1].count("/") and fnmatch.fnmatchcase(name, args[-1])
    listed = [name for name in objects if alike(name) or name.startswith(args[-1].rstrip("/") + "/")]
    if not listed:
        sys.exit("ERROR: (gcloud.storage.ls) One or more URLs matched no objects.")
    print("\\n".join(f"{len(objects[name])}  2026-12-01T00:00:00Z  {name}" if "-l" in args else name for name in listed))
elif args[:3] == ["batch", "jobs", "list"]:
    print(json.dumps(list(jobs.values())))
elif args[:3] == ["batch", "jobs", "describe"]:
    if args[3] not in jobs:
        sys.exit(f"ERROR: (gcloud.batch.jobs.describe) Could not fetch resource: Resource 'jobs/{args[3]}' was not found.")
    print(json.dumps(jobs[args[3]]))
elif args[:3] == ["batch", "tasks", "list"]:
    print(json.dumps(held("tasks.json").get(option["--job"], [])))
elif args[:3] == ["batch", "jobs", "submit"]:
    if os.environ.get("FAKE_SUBMIT") == "dies":
        os.kill(os.getppid(), signal.SIGKILL)
        sys.exit(1)
    if os.environ.get("FAKE_SUBMIT") == "refused":
        sys.exit("ERROR: (gcloud.batch.jobs.submit) PERMISSION_DENIED")
    spec = json.loads(Path(option["--config"]).read_text())
    created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    jobs[args[3]] = {**spec, "name": f"projects/p/locations/r/jobs/{args[3]}", "createTime": created, "status": {"state": "QUEUED"}}
    (root / "jobs.json").write_text(json.dumps(jobs))
    with (root / "submitted.jsonl").open("a") as output:
        output.write(json.dumps(spec) + "\\n")
    if os.environ.get("FAKE_SUBMIT") == "unanswered":
        sys.exit("ERROR: (gcloud.batch.jobs.submit) DEADLINE_EXCEEDED")
else:
    raise RuntimeError(args)
''')
    executable.chmod(0o755)
    ledger = {"cap_usd": cap_usd, "before_usd": before_usd, "opened_at": time.time() - 86400, "jobs": {}}
    source = (LAUNCHER.parents[1] / "all_of_us/run.py").read_text(encoding="utf-8")
    # Each run's staged source, as far as submit.sh reads it: the versions of what the steps write.
    versions = re.search(r"^STEP_VERSIONS = \{.*?^\}\n", source, re.M | re.S)[0]
    staged = {f"gs://workspace/svpgs/{run}/source/all_of_us/run.py": versions for run in ("study", "other", "next", "one", "two", "dead", "alive", "unlisted", "_rounds/r7")}
    (tmp_path / "objects.json").write_text(json.dumps({LEDGER: json.dumps(ledger), **staged}))
    # The launcher calls python3: the one that runs the test, not a system's old one.
    environment = dict(os.environ, PATH=os.pathsep.join([str(tmp_path), os.path.dirname(sys.executable), os.environ["PATH"]]), FAKE_CLOUD=str(tmp_path))
    environment.update(
        PROJECT_ID="test-project", REGION="us-central1", OPS_BUCKET="workspace",
        RUN_ID="study", RUN_DISK_GB="2000", THROUGH="fit", BUDGET_SLOT="pilot",
        WORKSPACE_CDR="cdr", GOOGLE_PROJECT="test-project", UV_EXTRAS="--extra gpu", CDR_STORAGE_PATH="gs://cdr-bucket/v8",
        IMPUTED_BUCKET="imputed-bucket", PANEL_BUCKET="panel-bucket",
        MACHINE_TYPE="a2-highgpu-1g", PROVISIONING_MODEL="SPOT", GPU_TYPE="nvidia-tesla-a100",
        GPU_COUNT="1", NETWORK="network", SUBNETWORK="subnetwork", SERVICE_ACCOUNT="account@example.test",
        MAX_RETRIES="0", MAX_RUN_HOURS="8",
    )
    return LAUNCHER / "submit.sh", environment


def _ledger(root: Path) -> dict:
    return json.loads(json.loads((root / "objects.json").read_text())[LEDGER])


def _run(command: list, environment: dict, answers=None) -> subprocess.CompletedProcess:
    """``command``, with ``answers`` typed at a terminal where given."""
    if answers is None:
        return subprocess.run(command, env=environment, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    person, terminal = pty.openpty()
    try:
        os.write(person, "".join(f"{answer}\n" for answer in answers).encode())
        return subprocess.run(command, env=environment, stdin=terminal, capture_output=True, text=True)
    finally:
        os.close(person)
        os.close(terminal)


def _submit(environment: dict, answers=None, **changes: str) -> subprocess.CompletedProcess:
    return _run(["bash", str(LAUNCHER / "submit.sh"), "fit"], {**environment, **changes}, answers)


def _guard(environment: dict, *arguments: str, answers=None) -> subprocess.CompletedProcess:
    return _run([sys.executable, str(LAUNCHER / "budget_guard.py"), *arguments], environment, answers)


def _end(root: Path, name: str, state: str, *attempts: tuple) -> None:
    """The job ``name`` ended, its one task on a VM from hour ``first`` to hour ``last`` in each attempt, with its exit."""
    jobs = json.loads((root / "jobs.json").read_text())
    jobs[name]["status"] = {"state": state}
    (root / "jobs.json").write_text(json.dumps(jobs))
    events = []
    for first, last, code in attempts:
        for hour, shown, execution in ((first, "ASSIGNED", {}), (last, "SUCCEEDED" if code == 0 else "FAILED", {"taskExecution": {"exitCode": code}})):
            events.append({"eventTime": f"2026-12-01T{hour:02d}:00:00Z", "taskState": shown, **execution})
    (root / "tasks.json").write_text(json.dumps({name: [{"status": {"state": state, "statusEvents": events}}]}))


def _job(machine="a2-highgpu-1g", tasks=1, retries=0, duration="28800s"):
    return {
        "name": "projects/p/locations/r/jobs/other", "createTime": "2026-12-01T00:00:00Z", "status": {"state": "RUNNING"},
        "taskGroups": [{"taskCount": str(tasks), "taskSpec": {"maxRetryCount": retries, "maxRunDuration": duration}}],
        "allocationPolicy": {"instances": [{"policy": {
            "machineType": machine, "provisioningModel": "SPOT", "disks": [{"newDisk": {"type": "pd-balanced", "sizeGb": "2000"}}]}}]},
    }


def test_the_most_a_job_can_cost_is_every_attempt_of_every_task_to_its_time_cap():
    assert guard.most(_job()) == pytest.approx(9 * HOURLY)
    assert guard.most(_job(tasks=22, retries=3)) == pytest.approx(22 * 4 * 9 * HOURLY)
    template = _job()
    template["allocationPolicy"]["instances"] = [{"instanceTemplate": "any-machine"}]
    for unknown in (_job(machine="g2-standard-24"), _job(duration=None), template):
        with pytest.raises(guard.BudgetError, match="unknown"):
            guard.most(unknown)


def test_a_job_whose_cost_cannot_be_read_is_named_with_what_to_do():
    unread = {**_job(), "name": "projects/p/locations/r/jobs/svpgs-study-pilot"}
    del unread["createTime"]
    ended = [{"status": {"statusEvents": [{"eventTime": "no time", "taskState": "RUNNING"}]}}]
    for price in (guard.so_far, lambda job: guard.cost(job, ended), lambda job: guard.most({**job, "taskGroups": []}), lambda job: guard.so_far({**job, "createTime": "2026-12-01T00:00:00Z", "taskGroups": []})):
        with pytest.raises(guard.BudgetError, match="svpgs-study-pilot costs is unknown .* once it has ended, type it with budget_guard.py settle"):
            price(unread)


def test_an_ended_job_counts_at_what_its_vms_ran_and_every_other_at_the_most_it_can_cost(tmp_path):
    _launcher, environment = _fake_cloud(tmp_path, before_usd=400)
    # Three runs: one that died halfway (preempted after 2 hours, then failed after 3 more), one going on, and one that
    # ended but whose tasks Batch does not list: it is not taken as free.
    for run in ("dead", "alive", "unlisted"):
        assert _submit(environment, RUN_ID=run, MAX_RETRIES="1").returncode == 0
    _end(tmp_path, "svpgs-unlisted-pilot", "SUCCEEDED")
    _end(tmp_path, "svpgs-dead-pilot", "FAILED", (0, 2, 50001), (3, 6, 1))
    jobs = json.loads((tmp_path / "jobs.json").read_text())
    # A job started without the launcher counts too; one that had ended before the ledger was opened is in the 400.
    jobs["other"] = {**_job(), "createTime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    jobs["old"] = {**_job(), "name": "projects/p/locations/r/jobs/old", "createTime": "2026-10-01T00:00:00Z", "status": {"state": "SUCCEEDED"}}
    (tmp_path / "jobs.json").write_text(json.dumps(jobs))
    shown = _guard(environment, "show")
    assert shown.returncode == 0, shown.stderr
    spent, reserved = 400 + 5 * HOURLY, 2 * 18 * HOURLY + 9 * HOURLY
    assert shown.stdout == (f"${spent:.2f} spent, ${reserved:.2f} reserved for 3 jobs not known to have ended, $750 kept for storage and queries, "
                            f"${3000 - 750 - spent - reserved:.2f} left of the study's $3000.00\n")
    # The next submission says the same with its own reservation, and writes what the dead run cost.
    last = _submit(environment, RUN_ID="next")
    assert last.returncode == 0 and f"${spent:.2f} spent, ${reserved + 9 * HOURLY:.2f} reserved for 4 jobs" in last.stdout
    assert _ledger(tmp_path)["jobs"]["svpgs-dead-pilot"]["cost_usd"] == pytest.approx(5 * HOURLY)
    assert set(_ledger(tmp_path)["jobs"]) == {"svpgs-dead-pilot", "svpgs-alive-pilot", "svpgs-unlisted-pilot", "svpgs-next-pilot", "other"}


def test_two_runs_started_at_once_never_count_on_the_same_dollars(tmp_path):
    """Room for one job: of two launchers running at once, one submits and the other is told what is missing."""
    _launcher, environment = _fake_cloud(tmp_path, cap_usd=750 + 10 * HOURLY)
    started = [subprocess.Popen(["bash", str(LAUNCHER / "submit.sh"), "fit"], env={**environment, "RUN_ID": run}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
               for run in ("one", "two")]
    ended = [(process.communicate()[1], process.returncode) for process in started]
    (refused,) = [stderr for stderr, status in ended if status != 0]
    assert f"${8 * HOURLY:.2f} more than is left, so it is not started" in refused and "Only the study's owner raises the cap" in refused
    assert len((tmp_path / "submitted.jsonl").read_text().splitlines()) == 1 and len(_ledger(tmp_path)["jobs"]) == 1


def test_a_launcher_that_reads_before_another_writes_counts_again(tmp_path, monkeypatch):
    """The order two launchers at once may take by chance: the second reserves between the first's read and its write."""
    _launcher, environment = _fake_cloud(tmp_path, cap_usd=750 + 10 * HOURLY)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(_job()))
    gcloud, others = guard.gcloud, [{"RUN_ID": "two"}]

    def interleaved(*arguments):
        if arguments[:2] == ("storage", "cp") and others:
            assert _submit(environment, **others.pop()).returncode == 0
        return gcloud(*arguments)

    monkeypatch.setattr(guard, "gcloud", interleaved)
    with pytest.raises(guard.BudgetError, match="more than is left"):
        guard.submit("svpgs-one-pilot", spec, None)
    assert not others and set(_ledger(tmp_path)["jobs"]) == {"svpgs-two-pilot"}


def test_a_launcher_that_died_halfway_leaves_its_reservation_until_a_person_types_the_cost(tmp_path):
    _launcher, environment = _fake_cloud(tmp_path, cap_usd=750 + 10 * HOURLY)
    assert _submit(environment, FAKE_SUBMIT="dies").returncode != 0
    assert not (tmp_path / "submitted.jsonl").exists() and _ledger(tmp_path)["jobs"]["svpgs-study-pilot"]["most_usd"] == pytest.approx(9 * HOURLY)
    # Batch shows no such job, which does not say that it cost nothing: neither it nor another run starts on its dollars.
    again = _submit(environment)
    assert again.returncode != 0 and "a job's name is used once" in again.stderr
    other = _submit(environment, RUN_ID="other")
    assert other.returncode != 0 and "more than is left" in other.stderr
    (tmp_path / "jobs.json").write_text(json.dumps({"svpgs-study-pilot": {"status": {"state": "RUNNING"}}}))
    running = _guard(environment, "settle", "--job", "svpgs-study-pilot", answers=["0"])
    assert running.returncode != 0 and "is RUNNING in Batch" in running.stderr
    (tmp_path / "jobs.json").unlink()
    settled = _guard(environment, "settle", "--job", "projects/p/locations/r/jobs/svpgs-study-pilot", answers=["0"])
    assert settled.returncode == 0, settled.stderr
    assert _submit(environment, RUN_ID="other").returncode == 0


def test_a_failed_submission_gives_its_dollars_back_unless_batch_has_the_job(tmp_path):
    _launcher, environment = _fake_cloud(tmp_path)
    refused = _submit(environment, FAKE_SUBMIT="refused")
    assert refused.returncode != 0 and "PERMISSION_DENIED" in refused.stderr and "taken back" in refused.stderr
    assert _ledger(tmp_path)["jobs"] == {}
    unanswered = _submit(environment, FAKE_SUBMIT="unanswered")
    assert unanswered.returncode != 0 and "Batch may have it: its reservation stays" in unanswered.stderr
    assert set(_ledger(tmp_path)["jobs"]) == {"svpgs-study-pilot"}
    # The login fails while Batch is asked for the job: that is no answer, though its error names a 404.
    unknown = _submit(environment, BUDGET_SLOT="train-1", FAKE_SUBMIT="unanswered", FAKE_NO_LOGIN="jobs describe")
    assert unknown.returncode != 0 and "Batch may have it: its reservation stays" in unknown.stderr
    assert set(_ledger(tmp_path)["jobs"]) == {"svpgs-study-pilot", "svpgs-study-train-1"}


def test_no_script_starts_a_job_past_the_ledger():
    root = LAUNCHER.parents[1]
    scripts = [path for folder in ("launcher", "benchmarks", "all_of_us", "sv_pgs") for path in (root / folder).rglob("*") if path.suffix in (".sh", ".py", ".template")]
    assert len(scripts) > 100
    assert [path.name for path in scripts if re.search(r"batch\W+jobs\W+submit", path.read_text(encoding="utf-8"))] == ["budget_guard.py"]


def test_nothing_starts_while_the_ledger_cannot_be_read(tmp_path):
    _launcher, environment = _fake_cloud(tmp_path)
    opened = json.loads((tmp_path / "objects.json").read_text())[LEDGER]
    for objects, changes in (
        ({}, {}), ({LEDGER: "{}"}, {}), ({LEDGER: opened[:40]}, {}), ({LEDGER: opened.replace("3000", "NaN")}, {}), ({LEDGER: opened.replace("3000", "-1")}, {}),
        ({LEDGER: opened.replace('"jobs": {}', '"jobs": {"a": {}}')}, {}), ({LEDGER: opened}, {"FAKE_NO_LOGIN": "storage"}),
    ):
        (tmp_path / "objects.json").write_text(json.dumps(objects))
        stopped = _submit(environment, **changes)
        assert stopped.returncode != 0 and "what it has spent is unknown and nothing is started" in stopped.stderr, stopped.stderr
        assert not (tmp_path / "submitted.jsonl").exists()


def test_only_a_person_at_a_terminal_opens_the_ledger_or_raises_the_cap(tmp_path):
    _launcher, environment = _fake_cloud(tmp_path)
    objects = json.loads((tmp_path / "objects.json").read_text())
    del objects[LEDGER]
    unopened = json.dumps(objects)
    (tmp_path / "objects.json").write_text(unopened)
    # No option gives an amount, and a script's input is not a terminal.
    refused = _guard(environment, "cap")
    assert refused.returncode != 0 and "typed by a person" in refused.stderr and (tmp_path / "objects.json").read_text() == unopened
    # A job that is running when the ledger is opened is counted; what the study cost before is what the person says.
    (tmp_path / "jobs.json").write_text(json.dumps({"other": _job()}))
    opened = _guard(environment, "cap", answers=["1200.5", "2000"])
    assert opened.returncode == 0, opened.stderr
    assert f"$1200.50 spent, ${9 * HOURLY:.2f} reserved for 1 jobs" in opened.stdout and "left of the study's $2000.00" in opened.stdout
    refused = _submit(environment, MAX_RETRIES="3")
    assert refused.returncode != 0 and "more than is left" in refused.stderr
    assert _guard(environment, "cap").returncode != 0 and _ledger(tmp_path)["cap_usd"] == 2000
    for wrong in ("nan", "-5", "much"):
        assert _guard(environment, "cap", answers=[wrong]).returncode != 0 and _ledger(tmp_path)["cap_usd"] == 2000
    raised = _guard(environment, "cap", answers=["3000"])
    assert raised.returncode == 0 and _ledger(tmp_path)["before_usd"] == 1200.5 and _ledger(tmp_path)["cap_usd"] == 3000
    assert _submit(environment, MAX_RETRIES="3").returncode == 0


def test_submit_script_reserves_once_and_preserves_task_shell(tmp_path):
    """Exercise the real shell/CLI integration against a local fake gcloud, never a cloud account."""
    launcher, environment = _fake_cloud(tmp_path)
    first = subprocess.run(["bash", str(launcher), "fit"], env=environment, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    second = subprocess.run(["bash", str(launcher), "fit"], env=environment, capture_output=True, text=True)
    assert second.returncode != 0 and "a job's name is used once" in second.stderr
    submitted = (tmp_path / "submitted.jsonl").read_text().splitlines()
    assert len(submitted) == 1
    spec = json.loads(submitted[0])
    script = json.loads((tmp_path / "objects.json").read_text())["gs://workspace/svpgs/study/launcher/pilot/run_step.sh"]
    assert "$RUN/venv/bin/all-of-us" in script and "${status}" in script and "${RUN_ID}" not in script
    # The sync with the GPU extras runs on every start, outside the one-time staging copy, and a GPU the job cannot
    # reach stops it before the pipeline starts.
    staging_end = script.index("\n  fi\n", script.index('if [ ! -f "$RUN/tools/staged" ]'))
    assert script.index("sync --project") > staging_end and "sync --project" in script and "--extra gpu" in script
    assert script.index("exit-no-gpu") < script.index("workspace-run")
    # Batch cannot write to an existing disk: the job's disk is new, and the run is restored from the workspace bucket
    # before the driver and pushed back after it.
    assert script.index("mirror restore") < script.index("workspace-run") < script.rindex("mirror push")
    assert '--mirror "gs://workspace/svpgs/study/run"' in script
    # Input files on the bucket mounts are keyed by their objects' generations, not a pass over their bytes.
    assert (
        """SVPGS_GCS_MOUNTS='{"/mnt/disks/ops": "gs://workspace", "/mnt/disks/cdr": "gs://cdr-bucket/v8", """
        """"/mnt/disks/imputed": "gs://imputed-bucket", "/mnt/disks/panel": "gs://panel-bucket"}'"""
    ) in script
    task = spec["taskGroups"][0]["taskSpec"]
    assert task["runnables"][0]["script"]["text"] == "bash /mnt/disks/ops/svpgs/study/launcher/pilot/run_step.sh"
    assert spec["logsPolicy"]["logsPath"] == "/mnt/disks/ops/svpgs/study/launcher/pilot/batch.log"
    (disk,) = spec["allocationPolicy"]["instances"][0]["policy"]["disks"]
    assert disk == {"deviceName": "run", "newDisk": {"type": "pd-balanced", "sizeGb": 2000}}
    # Any zone of the region with capacity takes the job.
    assert spec["allocationPolicy"]["location"] == {"allowedLocations": ["regions/us-central1"]}
    ops = next(volume for volume in task["volumes"] if volume["mountPath"] == "/mnt/disks/ops")
    assert ops["mountOptions"] == ["--implicit-dirs"]
    # Batch takes one lifecycle policy: a task whose VM went away is retried up to maxRetryCount, any other exit fails it
    # (test_a_task_is_retried_only_when_its_vm_went_away).
    assert task["lifecyclePolicies"] == [{"action": "RETRY_TASK", "actionCondition": {"exitCodes": [50001, 50003, 50006, 75]}}]


def test_a_store_fan_out_gives_each_task_its_chromosome_and_the_fit_job_has_one_task(tmp_path):
    launcher, environment = _fake_cloud(tmp_path)
    environment.update(THROUGH="store", BUDGET_SLOT="train-1", TASK_COUNT="22", MAX_RETRIES="1", UV_EXTRAS="")
    submitted = subprocess.run(["bash", str(launcher), "store"], env=environment, capture_output=True, text=True)
    assert submitted.returncode == 0, submitted.stderr
    spec = json.loads((tmp_path / "submitted.jsonl").read_text().splitlines()[-1])
    group = spec["taskGroups"][0]
    assert group["taskCount"] == 22 and group["parallelism"] == 22 and group["taskCountPerNode"] == 1
    assert _ledger(tmp_path)["jobs"]["svpgs-study-train-1"]["most_usd"] == pytest.approx(22 * 2 * 9 * HOURLY)
    script = json.loads((tmp_path / "objects.json").read_text())["gs://workspace/svpgs/study/launcher/train-1/run_step.sh"]
    assert 'shard=(--store-shard "$index")' in script and '--through "store" ${shard[@]+"${shard[@]}"}' in script
    assert '_task_${tag}$1' in script and 'if [ "22" != 1 ] || [ "${#shards[@]}" != 0 ]' in script and "shards=()" in script
    environment.update(THROUGH="report", BUDGET_SLOT="train-2", UV_EXTRAS="--extra gpu")
    refused = subprocess.run(["bash", str(launcher), "fit"], env=environment, capture_output=True, text=True)
    assert refused.returncode != 0 and "TASK_COUNT" in refused.stderr
    # A rerun of the chromosomes a fan-out did not finish names their indices, one per task.
    environment.update(THROUGH="store", BUDGET_SLOT="train-3", UV_EXTRAS="", TASK_COUNT="2", STORE_SHARDS="1 16 3")
    refused = subprocess.run(["bash", str(launcher), "store"], env=environment, capture_output=True, text=True)
    assert refused.returncode != 0 and "STORE_SHARDS" in refused.stderr
    environment["STORE_SHARDS"] = "1 16"
    rerun = subprocess.run(["bash", str(launcher), "store"], env=environment, capture_output=True, text=True)
    assert rerun.returncode == 0, rerun.stderr
    script = json.loads((tmp_path / "objects.json").read_text())["gs://workspace/svpgs/study/launcher/train-3/run_step.sh"]
    assert 'shards=(1 16)' in script and 'index="${shards[$BATCH_TASK_INDEX]:-$BATCH_TASK_INDEX}"' in script
    for task, expected in ((0, "1"), (1, "16")):
        chosen = subprocess.run(
            ["bash", "-c", 'shards=(1 16); BATCH_TASK_INDEX=%d; echo "${shards[$BATCH_TASK_INDEX]:-$BATCH_TASK_INDEX}"' % task],
            capture_output=True, text=True,
        )
        assert chosen.stdout.strip() == expected


def test_a_fit_job_given_its_arms_passes_them_to_the_driver(tmp_path):
    launcher, environment = _fake_cloud(tmp_path)
    environment.update(THROUGH="report", BUDGET_SLOT="train-2", UV_EXTRAS="--extra gpu", FIT_ARMS="with_sv")
    submitted = subprocess.run(["bash", str(launcher), "fit"], env=environment, capture_output=True, text=True)
    assert submitted.returncode == 0, submitted.stderr
    script = json.loads((tmp_path / "objects.json").read_text())["gs://workspace/svpgs/study/launcher/train-2/run_step.sh"]
    assert "for arm in with_sv; do" in script and '${shard[@]+"${shard[@]}"} ${fit_arm[@]+"${fit_arm[@]}"}' in script
    arms = subprocess.run(["bash", "-c", 'fit_arm=(); for arm in snv_indel with_sv; do fit_arm+=(--fit-arm "$arm"); done; echo "${fit_arm[@]}"'], capture_output=True, text=True)
    assert arms.stdout.split() == ["--fit-arm", "snv_indel", "--fit-arm", "with_sv"]
    for refused_arms in ("with_sv snv", "all"):
        environment["FIT_ARMS"] = refused_arms
        refused = subprocess.run(["bash", str(launcher), "fit"], env=environment, capture_output=True, text=True)
        assert refused.returncode != 0 and "FIT_ARMS" in refused.stderr


def test_a_job_given_an_after_script_runs_it_once_its_driver_has_finished(tmp_path):
    launcher, environment = _fake_cloud(tmp_path)
    environment.update(THROUGH="report", BUDGET_SLOT="train-2", UV_EXTRAS="--extra gpu", AFTER_SCRIPT="benchmarks/bench_real/aou_ldpred2.sh")
    submitted = subprocess.run(["bash", str(launcher), "fit"], env=environment, capture_output=True, text=True)
    assert submitted.returncode == 0, submitted.stderr
    script = json.loads((tmp_path / "objects.json").read_text())["gs://workspace/svpgs/study/launcher/train-2/run_step.sh"]
    assert '[ -n "benchmarks/bench_real/aou_ldpred2.sh" ]' in script and 'bash "$RUN/source/benchmarks/bench_real/aou_ldpred2.sh"' in script
    assert script.index('bash "$RUN/source/benchmarks') < script.index('mirror push || { mark "exit-push"')
    for refused_script in ("../escape.sh", "/abs/path.sh", "benchmarks/run.py"):
        environment["AFTER_SCRIPT"] = refused_script
        refused = subprocess.run(["bash", str(launcher), "fit"], env=environment, capture_output=True, text=True)
        assert refused.returncode != 0 and "AFTER_SCRIPT" in refused.stderr


@pytest.mark.skipif(shutil.which("flock") is None, reason="run_step.sh runs on Linux")
def test_a_job_given_a_base_run_names_its_mirror_in_every_restore_and_push(tmp_path):
    """BASE_RUN is another run of the ops bucket, whose mirror carries this run's steps before the fit (run-mirror
    --base); without it the mirror commands are as before."""
    launcher, environment = _fake_cloud(tmp_path)
    environment.update(THROUGH="report", UV_EXTRAS="--extra gpu")
    for refused_base in ("study", "Base", "../other"):
        environment["BASE_RUN"] = refused_base
        refused = subprocess.run(["bash", str(launcher), "fit"], env=environment, capture_output=True, text=True)
        assert refused.returncode != 0 and "BASE_RUN" in refused.stderr
    calls = {}
    for base, slot in (("aou-base", "pilot"), ("", "train-1")):
        environment.update(BASE_RUN=base, BUDGET_SLOT=slot)
        submitted = subprocess.run(["bash", str(launcher), "fit"], env=environment, capture_output=True, text=True)
        assert submitted.returncode == 0, submitted.stderr
        script = json.loads((tmp_path / "objects.json").read_text())[f"gs://workspace/svpgs/study/launcher/{slot}/run_step.sh"]
        # The script's mirror command, run with sv-pgs stubbed.
        mirror = script[script.index("base=()"):script.index('mirror restore ${finishing')]
        run = tmp_path / slot
        (run / "venv/bin").mkdir(parents=True)
        (run / "venv/bin/all-of-us").write_text('#!/bin/bash\necho "$*" >> "$(dirname "$0")/calls"\n')
        (run / "venv/bin/all-of-us").chmod(0o755)
        subprocess.run(["bash", "-c", f"RUN={run}; OPS=/ops\n{mirror}\nmirror restore && mirror push"], check=True)
        calls[base] = (run / "venv/bin/calls").read_text().splitlines()
    mirrored = "--config /ops/run_config.json --mirror gs://workspace/svpgs/study/run"
    assert calls["aou-base"] == [f"run-mirror {action} {mirrored} --base gs://workspace/svpgs/aou-base/run" for action in ("restore", "push")]
    assert calls[""] == [f"run-mirror {action} {mirrored}" for action in ("restore", "push")]


def test_each_attempt_stops_at_its_cap_in_whole_hours(tmp_path):
    launcher, environment = _fake_cloud(tmp_path)
    assert subprocess.run(["bash", str(launcher), "fit"], env=environment, capture_output=True).returncode == 0
    spec = json.loads((tmp_path / "submitted.jsonl").read_text().splitlines()[-1])
    assert spec["taskGroups"][0]["taskSpec"]["maxRunDuration"] == "28800s"
    for wrong in ("2.5", ""):
        refused = _submit(environment, MAX_RUN_HOURS=wrong, BUDGET_SLOT="train-3")
        assert refused.returncode != 0 and "MAX_RUN_HOURS" in refused.stderr


def test_submit_refuses_a_disk_size_that_is_not_a_whole_number_of_gb(tmp_path):
    launcher, environment = _fake_cloud(tmp_path)
    environment["RUN_DISK_GB"] = "2T"
    refused = subprocess.run(["bash", str(launcher), "fit"], env=environment, capture_output=True, text=True)
    assert refused.returncode != 0 and "RUN_DISK_GB" in refused.stderr and not (tmp_path / "submitted.jsonl").exists()


@pytest.mark.parametrize("job, slot", [("store", "prepare"), ("fit", "pilot")])
def test_a_job_s_run_disk_can_be_local_ssd_in_whole_devices(tmp_path, job, slot):
    """pd-balanced unless RUN_DISK_TYPE names another type; local SSD comes in 375 GB devices, so its size is a multiple."""
    launcher, environment = _fake_cloud(tmp_path)
    environment.update(BUDGET_SLOT=slot, RUN_DISK_TYPE="local-ssd", RUN_DISK_GB="2000")
    refused = subprocess.run(["bash", str(launcher), job], env=environment, capture_output=True, text=True)
    assert refused.returncode != 0 and "multiple of 375" in refused.stderr and not (tmp_path / "submitted.jsonl").exists()
    environment.update(RUN_DISK_TYPE="hyperdisk-extreme")
    refused = subprocess.run(["bash", str(launcher), job], env=environment, capture_output=True, text=True)
    assert refused.returncode != 0 and "RUN_DISK_TYPE" in refused.stderr and not (tmp_path / "submitted.jsonl").exists()
    environment.update(RUN_DISK_TYPE="local-ssd", RUN_DISK_GB="1500")
    submitted = subprocess.run(["bash", str(launcher), job], env=environment, capture_output=True, text=True)
    assert submitted.returncode == 0, submitted.stderr
    spec = json.loads((tmp_path / "submitted.jsonl").read_text().splitlines()[-1])
    (disk,) = spec["allocationPolicy"]["instances"][0]["policy"]["disks"]
    assert disk == {"deviceName": "run", "newDisk": {"type": "local-ssd", "sizeGb": 1500}}
    run = next(volume for volume in spec["taskGroups"][0]["taskSpec"]["volumes"] if volume.get("deviceName") == "run")
    assert run["mountPath"] == "/mnt/disks/run"


def _retried(policies, exit_code):
    """Batch's rule for a failed task (projects.locations.jobs, LifecyclePolicy.action): with RETRY_TASK it retries a task
    whose exit code is listed and fails every other; with FAIL_TASK the reverse. It takes one policy; without one it
    would retry every non-zero exit."""
    (policy,) = policies
    listed = exit_code in policy["actionCondition"]["exitCodes"]
    return listed if policy["action"] == "RETRY_TASK" else not listed


@pytest.mark.parametrize("job, slot", [("store", "prepare"), ("fit", "pilot")])
def test_a_task_is_retried_only_when_its_vm_went_away(tmp_path, job, slot):
    """A preemption (50001), a VM rebooted or recreated under the task (50003, 50006: host maintenance on a GPU VM) and the
    task script's own SIGTERM exit are retried; the task's failures, a VM that stopped reporting or answering, and an
    attempt over its runtime are not, however many retries the job has."""
    launcher, environment = _fake_cloud(tmp_path)
    environment.update(BUDGET_SLOT=slot, MAX_RETRIES="3")
    submitted = subprocess.run(["bash", str(launcher), job], env=environment, capture_output=True, text=True)
    assert submitted.returncode == 0, submitted.stderr
    spec = json.loads((tmp_path / "submitted.jsonl").read_text().splitlines()[-1])
    task = spec["taskGroups"][0]["taskSpec"]
    assert task["maxRetryCount"] == 3
    policies = task["lifecyclePolicies"]
    assert len(policies) == 1
    script = json.loads((tmp_path / "objects.json").read_text())[f"gs://workspace/svpgs/study/launcher/{slot}/run_step.sh"]
    (terminated,) = re.findall(r"trap 'mark \"terminated\"; exit (\d+)' TERM", script)
    for exit_code in (50001, 50003, 50006, int(terminated)):
        assert _retried(policies, exit_code), exit_code
    # The script's own failures (install, GPU check, restore, push: exit 1), the driver's status passed through (an
    # argument error's 2, 128 + a signal: abort, OOM kill, segfault), Batch's generic failure, and the VM-level codes a
    # task can cause itself or that end an attempt at its cap.
    own = {int(code) for code in re.findall(r"exit (\d+)", script)} - {int(terminated)}
    assert own == {1}
    # A run whose pushes kept failing ends with status 3 (the pusher gave up): never retried on the VM.
    assert 'mark "exit-push-stuck"\n    status=3' in script
    for exit_code in (*own, 2, 3, 134, 137, 139, 143, 50000, 50002, 50004, 50005):
        assert not _retried(policies, exit_code), exit_code


def _whole_config(run_directory: Path, **changes) -> dict:
    """The template's run config, filled, which the task itself reads twice: for the fit's memory and for a completed run."""
    from tests.test_workspace_pipeline import _filled

    return dict(json.loads(_filled((LAUNCHER / "run_config.template.json").read_text())), run_directory=str(run_directory), **changes)


def _task_environment(**more) -> dict:
    """A linked interpreter does not find this one's packages by itself."""
    return dict(os.environ, BATCH_TASK_INDEX="0", PYTHONPATH=os.pathsep.join(sys.path), **more)


_UV = """#!/bin/bash
# uv sync, as far as run_step.sh sees it: the venv with its interpreter and the sv-pgs script, which logs its calls.
mkdir -p "$UV_PROJECT_ENVIRONMENT/bin" "$UV_PROJECT_ENVIRONMENT/lib/python3.12/site-packages"
echo "uv $*" >> "$UV_PROJECT_ENVIRONMENT/../uv-calls"
ln -sfn "{python}" "$UV_PROJECT_ENVIRONMENT/bin/python"
printf '#!/bin/bash\\necho "$*" >> "$(dirname "$0")/../../all-of-us-calls"\\n' > "$UV_PROJECT_ENVIRONMENT/bin/all-of-us"
chmod +x "$UV_PROJECT_ENVIRONMENT/bin/all-of-us"
echo "VALUE = 1" > "$UV_PROJECT_ENVIRONMENT/lib/python3.12/site-packages/module.py"
"""


@pytest.mark.skipif(shutil.which("flock") is None or shutil.which("pkill") is None, reason="run_step.sh runs on Linux")
def test_a_shared_runtime_is_built_and_published_once_then_unpacked_instead_of_synced(tmp_path):
    """The rendered task script, run twice on new run disks against one ops directory, with uv and sv-pgs stubbed: the
    first job extracts env.tar, syncs and publishes its environment; the second unpacks that one and never syncs."""
    launcher, environment = _fake_cloud(tmp_path)
    environment.update(UV_EXTRAS="", SHARED_RUNTIME="yes")
    refused = subprocess.run(["bash", str(launcher), "fit"], env=environment, capture_output=True, text=True)
    assert refused.returncode != 0 and "SHARED_RUNTIME" in refused.stderr
    environment["SHARED_RUNTIME"] = "1"
    submitted = subprocess.run(["bash", str(launcher), "fit"], env=environment, capture_output=True, text=True)
    assert submitted.returncode == 0, submitted.stderr
    script = json.loads((tmp_path / "objects.json").read_text())["gs://workspace/svpgs/study/launcher/pilot/run_step.sh"]
    assert 'if [ "1" = 1 ]; then' in script
    ops = tmp_path / "ops/svpgs/study"
    (ops / "source/launcher/workspace").mkdir(parents=True)
    shutil.copy(Path(__file__).parents[1] / "launcher/workspace/runtime_pack.py", ops / "source/launcher/workspace")
    (ops / "source/uv.lock").write_text("version = 1\n")
    (ops / "source/pyproject.toml").write_text("[project]\nname = 'sv-pgs'\n")
    (ops / "run_config.json").write_text(json.dumps(_whole_config(tmp_path / "pipeline")))
    staged = tmp_path / "staged"
    (staged / "bin").mkdir(parents=True)
    (staged / "bin/uv").write_text(_UV.format(python=sys.executable))
    (staged / "python/cpython-3.12-linux/bin").mkdir(parents=True)
    (staged / "python/cpython-3.12-linux/bin/python3.12").write_text("#!/bin/sh\n")
    with tarfile.open(ops / "env.tar", "w") as archive:
        for part in ("bin", "python"):
            archive.add(staged / part, arcname=part)
    runtime = tmp_path / "ops/svpgs/_runtime"
    for job in ("first", "second"):
        # Each job's run disk is new and mounted.
        run = tmp_path / job
        run.mkdir()
        task = tmp_path / f"{job}-launcher/run_step.sh"
        task.parent.mkdir(parents=True)
        task.write_text(script.replace("OPS=/mnt/disks/ops/svpgs/study\n", f"OPS={ops}\n").replace("RUN=/mnt/disks/run\n", f"RUN={run}\n"))
        ran = subprocess.run(["bash", str(task)], env=_task_environment(), capture_output=True, text=True, timeout=120)
        assert ran.returncode == 0, ran.stderr
        calls = (run / "all-of-us-calls").read_text().splitlines()
        assert calls[0].startswith("run-mirror restore") and calls[1].startswith("workspace-run") and calls[-1].startswith("run-mirror push")
        markers = {path.name.split("_task_", 1)[1] for path in (ops / "markers").iterdir()}
        assert {"started", "env-ready", "restored", "exit-0"} <= markers
        published = sorted(runtime.glob("*/*/COMPLETE"))
        assert len(published) == 1 and published[0].read_text() == "8\n"
        if job == "first":
            assert (run / "uv-calls").read_text().startswith("uv sync --project") and (run / "tools/staged").exists()
        else:
            # The second job's environment is the first one's, unpacked: no env.tar, no sync.
            assert not (run / "uv-calls").exists(), ran.stderr
            assert not (run / "tools/staged").exists() and not (run / "uv-cache").exists()
            assert os.readlink(run / "venv/bin/python") == sys.executable
            assert (run / "venv/lib/python3.12/site-packages/module.py").read_text() == "VALUE = 1\n"


_UV_ADOPTING = """#!/bin/bash
# uv sync, as far as run_step.sh sees it: the venv with its interpreter and an sv-pgs that logs its calls and answers
# run-mirror adopt with ADOPTED ("adopted" or "waiting"). Where EDIT_TASK names the task script, its driver rewrites it
# in place, a line longer near its top, as a patch of a running job's script in the bucket would.
mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"
# A wrapper, not a link: the interpreter finds its own environment (its packages) from its own path.
printf '#!/bin/sh\\nexec PYTHON "$@"\\n' > "$UV_PROJECT_ENVIRONMENT/bin/python"
chmod +x "$UV_PROJECT_ENVIRONMENT/bin/python"
cat > "$UV_PROJECT_ENVIRONMENT/bin/all-of-us" <<'STUB'
#!/bin/bash
echo "$*" >> "$(dirname "$0")/../../all-of-us-calls"
[ "$1 $2" != "run-mirror adopt" ] || printf 'partner\\t%s\\n' "$ADOPTED"
if [ "$1" = workspace-run ] && [ -n "${EDIT_TASK:-}" ]; then
  "$(dirname "$0")/python" -c 'import sys; text = open(sys.argv[1]).read(); handle = open(sys.argv[1], "r+"); handle.write(text.replace("set -uo pipefail\\n", "set -uo pipefail\\nexport SVPGS_GPU_GUARD=sync\\n", 1)); handle.close()' "$EDIT_TASK"
fi
STUB
chmod +x "$UV_PROJECT_ENVIRONMENT/bin/all-of-us"
"""


def _ran_task(tmp_path: Path, script: str, name: str, adopted: str, edit: bool = False, finished: bool = False, **changes) -> tuple[list[str], set[str], int]:
    """The rendered task script run once on a new run disk against its own ops directory, with uv and sv-pgs stubbed:
    sv-pgs's calls, the task's markers and its exit status. ``edit``: its driver rewrites the script as it runs;
    ``finished``: the mirror holds a finished fit; ``changes``: to the run config."""
    ops = tmp_path / name / "ops"
    (ops / "source").mkdir(parents=True)
    (ops / "source/uv.lock").write_text("version = 1\n")
    (ops / "source/pyproject.toml").write_text("[project]\nname = 'sv-pgs'\n")
    (ops / "run_config.json").write_text(json.dumps(_whole_config(tmp_path / name / "pipeline", **changes)))
    if finished:
        (ops / "run/fit").mkdir(parents=True)
        (ops / "run/fit/_COMPLETE.json").write_text("{}")
    staged = tmp_path / name / "staged"
    (staged / "bin").mkdir(parents=True)
    (staged / "bin/uv").write_text(_UV_ADOPTING.replace("PYTHON", sys.executable))
    (staged / "python/cpython-3.12-linux/bin").mkdir(parents=True)
    (staged / "python/cpython-3.12-linux/bin/python3.12").write_text("#!/bin/sh\n")
    with tarfile.open(ops / "env.tar", "w") as archive:
        for part in ("bin", "python"):
            archive.add(staged / part, arcname=part)
    run = tmp_path / name / "run"
    run.mkdir()
    task = tmp_path / name / "launcher/run_step.sh"
    task.parent.mkdir(parents=True)
    task.write_text(script.replace("OPS=/mnt/disks/ops/svpgs/study\n", f"OPS={ops}\n").replace("RUN=/mnt/disks/run\n", f"RUN={run}\n"))
    edited = {"EDIT_TASK": str(task)} if edit else {}
    ran = subprocess.run(["bash", str(task)], env=_task_environment(ADOPTED=adopted, **edited), capture_output=True, text=True, timeout=120)
    markers = {path.name.split("_task_", 1)[1] for path in (ops / "markers").iterdir()}
    calls = run / "all-of-us-calls"
    return calls.read_text().splitlines() if calls.exists() else [], markers, ran.returncode


@pytest.mark.skipif(shutil.which("flock") is None or shutil.which("pkill") is None, reason="run_step.sh runs on Linux")
def test_a_fit_with_more_memory_than_the_machine_has_ends_before_its_run_is_restored(tmp_path):
    launcher, environment = _fake_cloud(tmp_path)
    environment.update(UV_EXTRAS="")
    scripts = {}
    for slot, changes in (("pilot", {}), ("train-1", {"THROUGH": "cohort"})):
        submitted = subprocess.run(["bash", str(launcher), "fit"], env={**environment, "BUDGET_SLOT": slot, **changes}, capture_output=True, text=True)
        assert submitted.returncode == 0, submitted.stderr
        scripts[slot] = json.loads((tmp_path / "objects.json").read_text())[f"gs://workspace/svpgs/study/launcher/{slot}/run_step.sh"]
    more = {"fit_memory_gb": {"host": 1e6, "card": 1}}
    calls, markers, status = _ran_task(tmp_path, scripts["pilot"], "small", "", **more)
    assert (calls, status) == ([], 1) and "exit-memory" in markers and not {"exit-check", "restored"} & markers
    # A config that names no memory is not a machine with too little of it.
    calls, markers, status = _ran_task(tmp_path, scripts["pilot"], "unset", "", fit_memory_gb=None)
    assert (calls, status) == ([], 1) and "exit-check" in markers and not {"exit-memory", "restored"} & markers
    # A finished fit is kept whatever the machine has, and a job that ends before the fit needs none of it.
    for name, slot, finished in (("kept", "pilot", True), ("before", "train-1", False)):
        calls, markers, status = _ran_task(tmp_path, scripts[slot], name, "", finished=finished, **more)
        assert calls[0].startswith("run-mirror restore") and status == 0 and "exit-0" in markers, name
    # Asked to fit again, the finished one saves nothing.
    again = scripts["pilot"].replace('/run" "fit" ""', '/run" "fit" "1"')
    assert again != scripts["pilot"]
    assert _ran_task(tmp_path, again, "again", "", finished=True, **more)[::2] == ([], 1)


@pytest.mark.skipif(shutil.which("flock") is None or shutil.which("pkill") is None, reason="run_step.sh runs on Linux")
def test_an_arm_job_given_its_partner_finishes_the_run_from_both_arms_parts_or_leaves_it_to_the_partner(tmp_path):
    """PARTNER_RUN names the run fitting the other arm: an arm job pushes its parts, adopts the partner's and finishes the
    run with no store (workspace-run --finish), or leaves it to the partner when its parts are not mirrored yet. A merge
    job (submit.sh merge, CPUs) restores only what finishing reads, and fails where the partner's parts are missing."""
    launcher, environment = _fake_cloud(tmp_path)
    environment.update(THROUGH="report", UV_EXTRAS="", FIT_ARMS="with_sv", BUDGET_SLOT="train-1")
    for refused in ({"PARTNER_RUN": "study"}, {"PARTNER_RUN": "Other"}, {"PARTNER_RUN": "partner", "FIT_ARMS": ""}):
        refusing = subprocess.run(["bash", str(launcher), "fit"], env={**environment, **refused}, capture_output=True, text=True)
        assert refusing.returncode != 0 and "PARTNER_RUN" in refusing.stderr
    refusing = subprocess.run(["bash", str(launcher), "merge"], env={**environment, "FIT_ARMS": ""}, capture_output=True, text=True)
    assert refusing.returncode != 0 and "PARTNER_RUN" in refusing.stderr
    environment["PARTNER_RUN"] = "partner"
    submitted = subprocess.run(["bash", str(launcher), "fit"], env=environment, capture_output=True, text=True)
    assert submitted.returncode == 0, submitted.stderr
    objects = json.loads((tmp_path / "objects.json").read_text())
    arm_script = objects["gs://workspace/svpgs/study/launcher/train-1/run_step.sh"]
    environment.update(FIT_ARMS="", BUDGET_SLOT="evaluate")
    submitted = subprocess.run(["bash", str(launcher), "merge"], env=environment, capture_output=True, text=True)
    assert submitted.returncode == 0, submitted.stderr
    spec = json.loads((tmp_path / "submitted.jsonl").read_text().splitlines()[-1])
    assert spec["taskGroups"][0]["taskCount"] == 1 and "accelerators" not in json.dumps(spec)
    merge_script = json.loads((tmp_path / "objects.json").read_text())["gs://workspace/svpgs/study/launcher/evaluate/run_step.sh"]
    mirrored = "--config {ops}/run_config.json --mirror gs://workspace/svpgs/study/run"
    partner = "--partner gs://workspace/svpgs/partner/run"

    calls, markers, status = _ran_task(tmp_path, arm_script, "adopting", "adopted")
    # The arm job's mirror calls name its arm until it finishes the run, which holds every arm.
    arm = "--fit-arm with_sv"
    expected = [
        f"run-mirror restore {mirrored} {arm}", f"workspace-run --config {{ops}}/run_config.json --through report {arm}", f"run-mirror push {mirrored} {arm}",
        f"run-mirror adopt {mirrored} {arm} {partner}", "workspace-run --config {ops}/run_config.json --through report --finish", f"run-mirror push {mirrored}",
    ]
    assert calls == [call.format(ops=tmp_path / "adopting" / "ops") for call in expected]
    assert status == 0 and {"merge-started", "exit-0"} <= markers
    # The script rewritten in place while its driver runs, a line longer near its top: the task runs as it was read,
    # through its final push and exit marker.
    calls, markers, status = _ran_task(tmp_path, arm_script, "edited", "adopted", edit=True)
    assert "SVPGS_GPU_GUARD=sync" in (tmp_path / "edited/launcher/run_step.sh").read_text()
    assert calls == [call.format(ops=tmp_path / "edited" / "ops") for call in expected]
    assert status == 0 and {"merge-started", "exit-0"} <= markers
    calls, markers, status = _ran_task(tmp_path, arm_script, "deferring", "waiting")
    assert calls == [call.format(ops=tmp_path / "deferring" / "ops") for call in [*expected[:4], expected[2]]]
    assert status == 0 and {"merge-deferred", "exit-0"} <= markers and "merge-started" not in markers

    calls, markers, status = _ran_task(tmp_path, merge_script, "merging", "adopted")
    expected = [f"run-mirror restore {mirrored} --finishing", f"run-mirror adopt {mirrored} {partner}", expected[4], expected[5]]
    assert calls == [call.format(ops=tmp_path / "merging" / "ops") for call in expected]
    assert status == 0 and {"merge-started", "exit-0"} <= markers
    calls, markers, status = _ran_task(tmp_path, merge_script, "waiting", "waiting")
    assert calls == [call.format(ops=tmp_path / "waiting" / "ops") for call in (expected[0], expected[1], expected[3])]
    assert status == 1 and {"merge-waiting", "exit-1"} <= markers


_UV_PUSHING = """#!/bin/bash
# uv sync, as far as run_step.sh sees it: an sv-pgs whose first PUSH_FAILS pushes fail and whose driver runs
# DRIVE_SECONDS, each call logged.
mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"
ln -sfn "PYTHON" "$UV_PROJECT_ENVIRONMENT/bin/python"
cat > "$UV_PROJECT_ENVIRONMENT/bin/all-of-us" <<'STUB'
#!/bin/bash
run="$(dirname "$0")/../.."
echo "$1 $2" >> "$run/all-of-us-calls"
case "$1 $2" in
  "run-mirror push") count=$(( $(cat "$run/pushes" 2>/dev/null || echo 0) + 1 )); echo "$count" > "$run/pushes"; [ "$count" -gt "$PUSH_FAILS" ] ;;
  "workspace-run "*) exec sleep "$DRIVE_SECONDS" ;;
esac
STUB
chmod +x "$UV_PROJECT_ENVIRONMENT/bin/all-of-us"
"""


@pytest.mark.skipif(shutil.which("flock") is None or shutil.which("pkill") is None, reason="run_step.sh runs on Linux")
@pytest.mark.parametrize("failures, drive, status", [(100, 120, 3), (2, 6, 0)])
def test_failed_pushes_back_off_and_a_run_whose_pushes_keep_failing_stops(tmp_path, failures, drive, status):
    """The rendered fit task with the pusher's minute at 1 s and its give-up at 4 failures over 2 s. Pushes that keep
    failing are marked at the 1st, 2nd and 4th failure, not each one; then the pusher gives up, the driver is stopped long
    before its end, and the job fails with status 3, which Batch does not retry. Two failures then a push that goes
    through are marked as recovered, and the job ends as its driver does."""
    launcher, environment = _fake_cloud(tmp_path)
    environment.update(UV_EXTRAS="", BUDGET_SLOT="train-1", THROUGH="report")
    submitted = subprocess.run(["bash", str(launcher), "fit"], env=environment, capture_output=True, text=True)
    assert submitted.returncode == 0, submitted.stderr
    script = json.loads((tmp_path / "objects.json").read_text())["gs://workspace/svpgs/study/launcher/train-1/run_step.sh"]
    for constant, value in (("PUSH_EVERY=60", "PUSH_EVERY=1"), ("PUSH_BACKOFF_CAP=900", "PUSH_BACKOFF_CAP=1"), ("PUSH_GIVE_UP_SECONDS=2400", "PUSH_GIVE_UP_SECONDS=2")):
        assert script.count(constant) == 1
        script = script.replace(constant, value)
    ops, run = tmp_path / "ops", tmp_path / "run"
    (ops / "source").mkdir(parents=True)
    (ops / "source/uv.lock").write_text("version = 1\n")
    (ops / "source/pyproject.toml").write_text("[project]\nname = 'sv-pgs'\n")
    (ops / "run_config.json").write_text(json.dumps(_whole_config(tmp_path / "pipeline")))
    staged = tmp_path / "staged"
    (staged / "bin").mkdir(parents=True)
    (staged / "bin/uv").write_text(_UV_PUSHING.replace("PYTHON", sys.executable))
    (staged / "python/cpython-3.12-linux/bin").mkdir(parents=True)
    (staged / "python/cpython-3.12-linux/bin/python3.12").write_text("#!/bin/sh\n")
    with tarfile.open(ops / "env.tar", "w") as archive:
        for part in ("bin", "python"):
            archive.add(staged / part, arcname=part)
    run.mkdir()
    task = tmp_path / "launcher/run_step.sh"
    task.parent.mkdir(parents=True)
    task.write_text(script.replace("OPS=/mnt/disks/ops/svpgs/study\n", f"OPS={ops}\n").replace("RUN=/mnt/disks/run\n", f"RUN={run}\n"))
    started = time.monotonic()
    ran = subprocess.run(
        ["bash", str(task)], env=_task_environment(PUSH_FAILS=str(failures), DRIVE_SECONDS=str(drive)),
        capture_output=True, text=True, timeout=240,
    )
    took = time.monotonic() - started
    markers = {path.name.split("_task_", 1)[1] for path in (ops / "markers").iterdir()}
    assert ran.returncode == status, ran.stderr
    if status:
        assert {"push-failed-1", "push-failed-2", "push-failed-4", "push-stuck", "exit-push-stuck", "exit-3"} <= markers
        assert "push-failed-3" not in markers and not any(marker.startswith("push-recovered") for marker in markers)
        # The driver was stopped well before its 120 s, and the last push was tried once more. The time includes the task's own
        # start of Python, which imports the pipeline.
        assert took < 90
        assert (run / "all-of-us-calls").read_text().splitlines()[-1] == "run-mirror push"
    else:
        assert {"push-failed-1", "push-failed-2", "push-recovered-2", "exit-0"} <= markers
        assert not {"push-stuck", "exit-push-stuck", "exit-push"} & markers


@pytest.mark.parametrize("job, slot, through", [("store", "prepare", "direct_sv"), ("fit", "pilot", "fit")])
def test_both_jobs_mount_the_workspace_cdr_read_only(tmp_path, job, slot, through):
    """The store job reads the GATK-SV call set there; the fit job hashes it to key the direct_sv step it skips."""
    launcher, environment = _fake_cloud(tmp_path)
    environment.update(THROUGH=through, BUDGET_SLOT=slot)
    environment.pop("CDR_STORAGE_PATH", None)
    refused = subprocess.run(["bash", str(launcher), job], env=environment, capture_output=True, text=True)
    assert refused.returncode != 0 and "CDR_STORAGE_PATH" in refused.stderr
    environment["CDR_STORAGE_PATH"] = "gs://fc-aou-datasets-controlled/v8/"
    submitted = subprocess.run(["bash", str(launcher), job], env=environment, capture_output=True, text=True)
    assert submitted.returncode == 0, submitted.stderr
    spec = json.loads((tmp_path / "submitted.jsonl").read_text().splitlines()[-1])
    volumes = {volume["mountPath"]: volume for volume in spec["taskGroups"][0]["taskSpec"]["volumes"]}
    cdr = volumes["/mnt/disks/cdr"]
    assert cdr["gcs"]["remotePath"] == "fc-aou-datasets-controlled/v8"
    assert "-o ro" in cdr["mountOptions"] and "--billing-project=test-project" in cdr["mountOptions"]
    # The imputed batches with their strata sidecar, and the panel's bubble.split sites, are mounted read-only too.
    assert volumes["/mnt/disks/imputed"]["gcs"]["remotePath"] == "imputed-bucket" and "-o ro" in volumes["/mnt/disks/imputed"]["mountOptions"]
    assert volumes["/mnt/disks/panel"]["gcs"]["remotePath"] == "panel-bucket" and "-o ro" in volumes["/mnt/disks/panel"]["mountOptions"]
    # Either job takes the provisioning model it is given: a store's partial work is not mirrored, so it can run STANDARD.
    assert spec["allocationPolicy"]["instances"][0]["policy"]["provisioningModel"] == "SPOT"
    environment.update(PROVISIONING_MODEL="STANDARD", BUDGET_SLOT="train-1")
    standard = subprocess.run(["bash", str(launcher), job], env=environment, capture_output=True, text=True)
    assert standard.returncode == 0, standard.stderr
    spec = json.loads((tmp_path / "submitted.jsonl").read_text().splitlines()[-1])
    assert spec["allocationPolicy"]["instances"][0]["policy"]["provisioningModel"] == "STANDARD"


def test_staging_refuses_a_run_config_with_a_placeholder_or_a_missing_key(tmp_path: Path) -> None:
    stage = Path(__file__).parents[1] / "launcher/workspace/stage.sh"
    template = (Path(__file__).parents[1] / "launcher/workspace/run_config.template.json").read_text()
    environment = {**os.environ, "OPS_BUCKET": "bucket", "RUN_ID": "run"}
    unfilled = tmp_path / "unfilled.json"
    unfilled.write_text(template)
    result = subprocess.run(["bash", str(stage), str(unfilled)], capture_output=True, text=True, env=environment)
    assert result.returncode != 0 and "placeholders" in result.stderr and "${FOLD_SEED}" in result.stderr
    filled = json.loads(re.sub(r"\$\{[A-Z_0-9]+\}", "0", template))
    del filled["crosswalk"]
    partial = tmp_path / "partial.json"
    partial.write_text(json.dumps(filled))
    result = subprocess.run(["bash", str(stage), str(partial)], capture_output=True, text=True, env=environment)
    assert result.returncode != 0 and "lacks the template's keys ['crosswalk']" in result.stderr
