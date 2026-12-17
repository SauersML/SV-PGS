"""The study's one money ledger (launcher/workspace/budget_guard.py) and the jobs submit.py builds, against a fake gcloud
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

from launcher.workspace import budget_guard as guard, cloud, submit
from tests.fake_gcloud import install, put, stored

LAUNCHER = Path(__file__).parents[1] / "launcher/workspace"
LEDGER = f"gs://workspace/svpgs/{guard.LEDGER}"
HOURLY = 2.20401 + 0.10 * 2000 / 730
"""An a2-highgpu-1g on Spot with 2000 GB of pd-balanced, the fake cloud's job: spend.py's prices, added by hand."""


def test_a_setting_that_is_not_of_its_form_stops_the_job_and_every_other_reaches_the_task_as_it_is(tmp_path):
    environment = _fake_cloud(tmp_path)
    environment.update(AFTER_SCRIPT="benchmarks/after.sh", FIT_ARMS="with_sv", STAGED_SOURCE="_rounds/r7", BASE_RUN="aou-base")
    settings = submit.settings_of("fit", environment)
    for name in submit.SETTINGS:
        for wrong in ("$(cat /private)", "a\nb", "'; id; '", '"', "`id`"):
            with pytest.raises(cloud.RoundError, match=f"^{name} is "):
                submit.settings_of("fit", {**environment, name: wrong})
    shown = submit.task_script("fit", settings).split("# The task of a Batch job")[0] + f"\nfor name in {' '.join(submit.TASK)}; do echo \"$name=${{!name}}\"; done"
    said = subprocess.run(["bash", "-uc", shown], capture_output=True, text=True, check=True).stdout.splitlines()
    assert said == [f"{name}={settings[name]}" for name in submit.TASK]


def _fake_cloud(tmp_path, cap_usd=3000, before_usd=0):
    """The fake gcloud (tests/fake_gcloud.py), the study's ledger opened with ``cap_usd``, and the launcher's environment
    pointing at them."""
    install(tmp_path)
    ledger = {"cap_usd": cap_usd, "before_usd": before_usd, "opened_at": time.time() - 86400, "jobs": {}}
    source = (LAUNCHER.parents[1] / "all_of_us/run.py").read_text(encoding="utf-8")
    # Each run's staged source, as far as submit.py reads it: the versions of what the steps write.
    versions = re.search(r"^STEP_VERSIONS = \{.*?^\}\n", source, re.M | re.S)[0]
    for run in ("study", "other", "next", "one", "two", "dead", "alive", "unlisted", "_rounds/r7"):
        put(tmp_path, f"gs://workspace/svpgs/{run}/source/all_of_us/run.py", versions)
    put(tmp_path, LEDGER, json.dumps(ledger))
    # The launcher calls python3: the one that runs the test, not a system's old one.
    environment = dict(os.environ, PATH=os.pathsep.join([str(tmp_path), os.path.dirname(sys.executable), os.environ["PATH"]]), FAKE_CLOUD=str(tmp_path))
    environment.update(
        PROJECT_ID="test-project", REGION="us-central1", OPS_BUCKET="workspace",
        RUN_ID="study", RUN_DISK_GB="2000", THROUGH="fit", BUDGET_SLOT="pilot",
        WORKSPACE_CDR="cdr", GOOGLE_PROJECT="test-project", CDR_STORAGE_PATH="gs://cdr-bucket/v8",
        IMPUTED_BUCKET="imputed-bucket", PANEL_BUCKET="panel-bucket",
        MACHINE_TYPE="a2-highgpu-1g", PROVISIONING_MODEL="SPOT", GPU_TYPE="nvidia-tesla-a100",
        GPU_COUNT="1", NETWORK="network", SUBNETWORK="subnetwork", SERVICE_ACCOUNT="account@example.test",
        MAX_RETRIES="0", MAX_RUN_HOURS="8",
    )
    return environment


def _ledger(root: Path) -> dict:
    return json.loads(stored(root, LEDGER).read_text())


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


def _submit(environment: dict, answers=None, job="fit", **changes: str) -> subprocess.CompletedProcess:
    return _run([sys.executable, str(LAUNCHER / "submit.py"), job], {**environment, **changes}, answers)


def _refused(environment: dict, because: str, **changes: str) -> None:
    ran = _submit(environment, **changes)
    assert ran.returncode != 0 and because in ran.stderr, ran.stderr


def _submitted(environment: dict, **changes: str) -> tuple[dict, str]:
    """The job Batch was given, and its task script."""
    ran = _submit(environment, **changes)
    assert ran.returncode == 0, ran.stderr
    root, slot = Path(environment["FAKE_CLOUD"]), {**environment, **changes}["BUDGET_SLOT"]
    _end(root, f"svpgs-study-{slot}", "FAILED")  # so that the run's next job may start
    script = stored(root, f"gs://workspace/svpgs/study/launcher/{slot}/run_step.sh").read_text()
    return json.loads((root / "submitted.jsonl").read_text().splitlines()[-1]), script


def _guard(environment: dict, *arguments: str, answers=None) -> subprocess.CompletedProcess:
    return _run([sys.executable, str(LAUNCHER / "budget_guard.py"), *arguments], environment, answers)


def _end(root: Path, name: str, state: str, *attempts: tuple) -> None:
    """The job ``name`` ended, its one task on a VM from hour ``first`` to hour ``last`` in each attempt, with its exit; Batch
    lists no task where there is no attempt."""
    record = root / "jobs" / name
    record.write_text(json.dumps({**json.loads(record.read_text()), "status": {"state": state}}))
    events = []
    for first, last, code in attempts:
        for hour, shown, execution in ((first, "ASSIGNED", {}), (last, "SUCCEEDED" if code == 0 else "FAILED", {"taskExecution": {"exitCode": code}})):
            events.append({"eventTime": f"2026-12-01T{hour:02d}:00:00Z", "taskState": shown, **execution})
    if events:
        record.with_name(f"{name}.tasks").write_text(json.dumps([{"status": {"state": state, "statusEvents": events}}]))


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
    environment = _fake_cloud(tmp_path, before_usd=400)
    # Three runs: one that died halfway (preempted after 2 hours, then failed after 3 more), one going on, and one that
    # ended but whose tasks Batch does not list: it is not taken as free.
    for run in ("dead", "alive", "unlisted"):
        assert _submit(environment, RUN_ID=run, MAX_RETRIES="1").returncode == 0
    _end(tmp_path, "svpgs-unlisted-pilot", "SUCCEEDED")
    _end(tmp_path, "svpgs-dead-pilot", "FAILED", (0, 2, 50001), (3, 6, 1))
    # A job started without the launcher counts too; one that had ended before the ledger was opened is in the 400.
    (tmp_path / "jobs/other").write_text(json.dumps({**_job(), "createTime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
    (tmp_path / "jobs/old").write_text(json.dumps(
        {**_job(), "name": "projects/p/locations/r/jobs/old", "createTime": "2026-10-01T00:00:00Z", "status": {"state": "SUCCEEDED"}}))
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
    environment = _fake_cloud(tmp_path, cap_usd=750 + 10 * HOURLY)
    started = [subprocess.Popen([sys.executable, str(LAUNCHER / "submit.py"), "fit"], env={**environment, "RUN_ID": run}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
               for run in ("one", "two")]
    ended = [(process.communicate()[1], process.returncode) for process in started]
    (refused,) = [stderr for stderr, status in ended if status != 0]
    assert f"${8 * HOURLY:.2f} more than is left, so it is not started" in refused and "Only the study's owner raises the cap" in refused
    assert len((tmp_path / "submitted.jsonl").read_text().splitlines()) == 1 and len(_ledger(tmp_path)["jobs"]) == 1


def test_a_launcher_that_reads_before_another_writes_counts_again(tmp_path, monkeypatch):
    """The order two launchers at once may take by chance: the second reserves between the first's read and its write."""
    environment = _fake_cloud(tmp_path, cap_usd=750 + 10 * HOURLY)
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
    environment = _fake_cloud(tmp_path, cap_usd=750 + 10 * HOURLY)
    assert _submit(environment, FAKE_SUBMIT="dies").returncode != 0
    assert not (tmp_path / "submitted.jsonl").exists() and _ledger(tmp_path)["jobs"]["svpgs-study-pilot"]["most_usd"] == pytest.approx(9 * HOURLY)
    # Batch shows no such job, which does not say that it cost nothing: neither it nor another run starts on its dollars.
    _refused(environment, "a job's name is used once")
    _refused(environment, "more than is left", RUN_ID="other")
    (tmp_path / "jobs").mkdir()
    (tmp_path / "jobs/svpgs-study-pilot").write_text("RUNNING")
    running = _guard(environment, "settle", "--job", "svpgs-study-pilot", answers=["0"])
    assert running.returncode != 0 and "is RUNNING in Batch" in running.stderr
    (tmp_path / "jobs/svpgs-study-pilot").unlink()
    settled = _guard(environment, "settle", "--job", "projects/p/locations/r/jobs/svpgs-study-pilot", answers=["0"])
    assert settled.returncode == 0, settled.stderr
    assert _submit(environment, RUN_ID="other").returncode == 0


def test_a_failed_submission_gives_its_dollars_back_unless_batch_has_the_job(tmp_path):
    environment = _fake_cloud(tmp_path)
    refused = _submit(environment, FAKE_SUBMIT="refused")
    assert refused.returncode != 0 and "PERMISSION_DENIED" in refused.stderr and "taken back" in refused.stderr
    assert _ledger(tmp_path)["jobs"] == {}
    _refused(environment, "Batch may have it: its reservation stays", FAKE_SUBMIT="unanswered")
    assert set(_ledger(tmp_path)["jobs"]) == {"svpgs-study-pilot"}
    # The login fails while Batch is asked for the job: that is no answer, though its error names a 404.
    _refused(environment, "Batch may have it: its reservation stays", RUN_ID="other", FAKE_SUBMIT="unanswered", FAKE_NO_LOGIN="jobs describe")
    assert set(_ledger(tmp_path)["jobs"]) == {"svpgs-study-pilot", "svpgs-other-pilot"}


def test_no_script_starts_a_job_past_the_ledger():
    root = LAUNCHER.parents[1]
    scripts = [path for folder in ("launcher", "benchmarks", "all_of_us", "sv_pgs") for path in (root / folder).rglob("*") if path.suffix in (".sh", ".py", ".template")]
    assert len(scripts) > 100
    assert [path.name for path in scripts if re.search(r"batch\W+jobs\W+submit", path.read_text(encoding="utf-8"))] == ["budget_guard.py"]


def test_nothing_starts_while_the_ledger_cannot_be_read(tmp_path):
    environment = _fake_cloud(tmp_path)
    opened = stored(tmp_path, LEDGER).read_text()
    stored(tmp_path, LEDGER).unlink()
    for ledger, changes in (
        (None, {}), ("{}", {}), (opened[:40], {}), (opened.replace("3000", "NaN"), {}), (opened.replace("3000", "-1"), {}),
        (opened.replace('"jobs": {}', '"jobs": {"a": {}}'), {}), (opened, {"FAKE_NO_LOGIN": "storage"}),
    ):
        if ledger is not None:
            put(tmp_path, LEDGER, ledger)
        _refused(environment, "what it has spent is unknown and nothing is started", **changes)
        assert not (tmp_path / "submitted.jsonl").exists()


def test_only_a_person_at_a_terminal_opens_the_ledger_or_raises_the_cap(tmp_path):
    environment = _fake_cloud(tmp_path)
    stored(tmp_path, LEDGER).unlink()
    # No option gives an amount, and a script's input is not a terminal.
    refused = _guard(environment, "cap")
    assert refused.returncode != 0 and "typed by a person" in refused.stderr and not stored(tmp_path, LEDGER).exists()
    # A job that is running when the ledger is opened is counted; what the study cost before is what the person says.
    (tmp_path / "jobs").mkdir()
    (tmp_path / "jobs/other").write_text(json.dumps(_job()))
    opened = _guard(environment, "cap", answers=["1200.5", "2000"])
    assert opened.returncode == 0, opened.stderr
    assert f"$1200.50 spent, ${9 * HOURLY:.2f} reserved for 1 jobs" in opened.stdout and "left of the study's $2000.00" in opened.stdout
    _refused(environment, "more than is left", MAX_RETRIES="3")
    assert _guard(environment, "cap").returncode != 0 and _ledger(tmp_path)["cap_usd"] == 2000
    for wrong in ("nan", "-5", "much"):
        assert _guard(environment, "cap", answers=[wrong]).returncode != 0 and _ledger(tmp_path)["cap_usd"] == 2000
    raised = _guard(environment, "cap", answers=["3000"])
    assert raised.returncode == 0 and _ledger(tmp_path)["before_usd"] == 1200.5 and _ledger(tmp_path)["cap_usd"] == 3000
    assert _submit(environment, MAX_RETRIES="3").returncode == 0


def test_submit_script_reserves_once_and_preserves_task_shell(tmp_path):
    """Exercise the real shell/CLI integration against a local fake gcloud, never a cloud account."""
    environment = _fake_cloud(tmp_path)
    spec, script = _submitted(environment)
    _refused(environment, "a job's name is used once")
    assert len((tmp_path / "submitted.jsonl").read_text().splitlines()) == 1
    assert "$RUN/venv/bin/all-of-us" in script and script.startswith("RUN_ID=study\n") and "\nUV_EXTRAS='--extra gpu'\n" in script
    # The sync with the GPU extras runs on every start, outside the one-time staging copy, and a GPU the job cannot
    # reach stops it before the pipeline starts.
    staging_end = script.index("\n  fi\n", script.index('if [ ! -f "$RUN/tools/staged" ]'))
    assert script.index("sync --project") > staging_end and "--python 3.12 $UV_EXTRAS" in script
    assert script.index("exit-no-gpu") < script.index("workspace-run")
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
    environment = _fake_cloud(tmp_path)
    environment.update(THROUGH="store", BUDGET_SLOT="train-1", TASK_COUNT="22", MAX_RETRIES="1")
    spec, script = _submitted(environment, job="store")
    group = spec["taskGroups"][0]
    assert group["taskCount"] == 22 and group["parallelism"] == 22 and group["taskCountPerNode"] == 1
    assert _ledger(tmp_path)["jobs"]["svpgs-study-train-1"]["most_usd"] == pytest.approx(22 * 2 * 9 * HOURLY)
    assert {"TASK_COUNT=22", "STORE_SHARDS=''", "THROUGH=store", "UV_EXTRAS=''"} <= set(script.splitlines())
    environment.update(THROUGH="report", BUDGET_SLOT="train-2")
    _refused(environment, "TASK_COUNT")
    _refused(environment, "THROUGH is a step before the fit", job="store")
    _refused(environment, "THROUGH is the fit or a step after it", TASK_COUNT="1", THROUGH="cohort")
    _refused(environment, "converts single chromosomes", job="store", THROUGH="direct_sv")
    # A rerun of the chromosomes a fan-out did not finish names their indices, one per task.
    environment.update(THROUGH="store", BUDGET_SLOT="train-3", TASK_COUNT="1", STORE_SHARDS="1 chr16")
    _refused(environment, "STORE_SHARDS", job="store")
    environment["STORE_SHARDS"] = "1 16"
    spec, script = _submitted(environment, job="store")
    assert spec["taskGroups"][0]["taskCount"] == 2
    chosen = script[script.index("shard=()\n"):script.index("# An arm's job keeps its markers")] + 'echo "${shard[*]-} $tag"'
    for shards, tasks, task, expected in (("1 16", 2, 0, "--store-shard 1 1-"), ("1 16", 2, 1, "--store-shard 16 16-"), ("7", 1, 0, "--store-shard 7 7-"), ("", 22, 5, "--store-shard 5 5-"), ("", 1, 0, " ")):
        ran = subprocess.run(["bash", "-c", chosen], env={**os.environ, "STORE_SHARDS": shards, "TASK_COUNT": str(tasks), "BATCH_TASK_INDEX": str(task)}, capture_output=True, text=True)
        assert ran.stdout == f"{expected}\n", ran.stderr


def test_a_fit_job_s_arms_are_two_that_there_are(tmp_path):
    environment = _fake_cloud(tmp_path)
    for refused_arms in ("with_sv snv", "all"):
        _refused(environment, "FIT_ARMS", FIT_ARMS=refused_arms)
    _refused(environment, "FIT_ARMS", job="store", FIT_ARMS="with_sv", THROUGH="store")


def test_jobs_of_different_diseases_run_side_by_side(tmp_path):
    environment = {**_fake_cloud(tmp_path), "THROUGH": "export"}
    put(tmp_path, "gs://workspace/svpgs/study/run_config.json", json.dumps({"diseases": ["gout", "gallstones", "asthma"], "traits": [], "disease_likelihood": "bernoulli"}))
    for slot, first, arms in (("one", "gout", ""), ("two", "gallstones asthma", "with_sv"), ("three", "asthma", "snv_indel")):
        submitted = _submit(environment, BUDGET_SLOT=slot, FIT_FIRST=first, FIT_ARMS=arms)
        assert submitted.returncode == 0, submitted.stderr
    for changes in ({"FIT_FIRST": "gallstones", "FIT_ARMS": "with_sv"}, {"FIT_FIRST": "gout"}, {"FIT_ARMS": "with_sv"}, {}):
        _refused(environment, "has not ended", BUDGET_SLOT="more", **changes)


def test_the_job_after_the_first_disease_says_what_the_others_would_cost(tmp_path):
    environment = {**_fake_cloud(tmp_path), "THROUGH": "export"}
    put(tmp_path, "gs://workspace/svpgs/study/run_config.json", json.dumps({
        "diseases": ["gout", {"name": "gallstones"}], "traits": ["ldl_cholesterol"], "disease_likelihood": "bernoulli",
    }))
    first = _submit(environment, BUDGET_SLOT="first", FIT_FIRST="gout")
    assert first.returncode == 0 and "no hours measured at this size yet with disease_likelihood bernoulli. This job measures them." in first.stdout, first.stderr
    record = tmp_path / "jobs/svpgs-study-first"
    record.write_text(json.dumps({**json.loads(record.read_text()), "status": {"state": "SUCCEEDED", "runDuration": "7200s"}}))
    for arms, others in (("with_sv", 1), ("", 2)):
        said = _submit(environment, BUDGET_SLOT=f"rest-{others}", FIT_ARMS=arms).stdout
        assert f"gout: 2.0 h and ${2 * HOURLY:.2f} so far in this run, with disease_likelihood bernoulli." in said
        assert f"2 others take {2.0 * others:.1f} h and ${2 * others * HOURLY:.2f} on such a machine" in said
        _end(tmp_path, f"svpgs-study-rest-{others}", "SUCCEEDED")
    # What the first disease took with one likelihood is no price for the other.
    config = stored(tmp_path, "gs://workspace/svpgs/study/run_config.json")
    config.write_text(json.dumps({**json.loads(config.read_text()), "disease_likelihood": "gaussian_working"}))
    said = _submit(environment, BUDGET_SLOT="other").stdout
    assert "no hours measured at this size yet with disease_likelihood gaussian_working. A job with FIT_FIRST" in said and "so far in this run" not in said


def test_a_job_needs_a_named_likelihood_unless_its_run_was_begun_without_one(tmp_path):
    environment = {**_fake_cloud(tmp_path), "THROUGH": "export"}
    put(tmp_path, "gs://workspace/svpgs/study/run_config.json", json.dumps({"diseases": ["gout"], "traits": []}))
    _refused(environment, "has to name disease_likelihood")
    put(tmp_path, "gs://workspace/svpgs/study/run/samples/_KEY", "a-key")
    submitted = _submit(environment)
    assert submitted.returncode == 0 and "It fits diseases with disease_likelihood gaussian_working." in submitted.stdout, submitted.stderr


def test_the_study_s_cap_covers_both_jobs_of_a_run(tmp_path):
    """Each arm's job is reserved in full while the other runs, so the second is refused where the two together are too much."""
    most = 9 * HOURLY
    for cap, fits in ((guard.NON_JOB_USD + 2 * most - 1, False), (guard.NON_JOB_USD + 2 * most + 1, True)):
        cloud = tmp_path / str(fits)
        cloud.mkdir()
        environment = {**_fake_cloud(cloud, cap_usd=cap), "THROUGH": "report"}
        _submitted(environment, FIT_ARMS="snv_indel", BUDGET_SLOT="train-1")
        second = {"FIT_ARMS": "with_sv", "BUDGET_SLOT": "train-2"}
        if fits:
            _submitted(environment, **second)
        else:
            _refused(environment, "more than is left", **second)
        assert sorted(_ledger(cloud)["jobs"]) == [f"svpgs-study-train-{number}" for number in range(1, 3 if fits else 2)]


def test_a_run_s_second_job_starts_only_beside_the_other_arm_s_or_other_chromosomes_of_the_same_source(tmp_path):
    environment = {**_fake_cloud(tmp_path), "THROUGH": "report"}

    def started(job="fit", **changes) -> bool:
        ran = _submit(environment, job=job, **changes)
        assert ran.returncode == 0 or "has not ended: wait for it or delete it first" in ran.stderr, ran.stderr
        return ran.returncode == 0

    assert started(FIT_ARMS="snv_indel", BUDGET_SLOT="train-1")
    assert not started(BUDGET_SLOT="train-2") and not started(FIT_ARMS="snv_indel", BUDGET_SLOT="train-2")
    assert not started(FIT_ARMS="with_sv", STAGED_SOURCE="_rounds/r7", BUDGET_SLOT="train-2")
    assert not started("store", THROUGH="store", STORE_SHARDS="3", BUDGET_SLOT="train-2")
    assert started(RUN_ID="other") and started(FIT_ARMS="with_sv", BUDGET_SLOT="train-2")
    _end(tmp_path, "svpgs-study-train-1", "FAILED")
    assert not started(BUDGET_SLOT="train-3") and started(FIT_ARMS="snv_indel", BUDGET_SLOT="train-3")
    for name in ("svpgs-study-train-2", "svpgs-study-train-3"):
        _end(tmp_path, name, "SUCCEEDED")
    assert started("store", THROUGH="store", TASK_COUNT="2", BUDGET_SLOT="store-1")
    assert not started("store", THROUGH="store", STORE_SHARDS="1", BUDGET_SLOT="store-2") and started("store", THROUGH="store", STORE_SHARDS="2 3", BUDGET_SLOT="store-2")
    # A job whose script does not say what it makes, such as one of an older launcher.
    for name in ("svpgs-study-store-1", "svpgs-study-store-2"):
        _end(tmp_path, name, "SUCCEEDED")
    assert started(FIT_ARMS="snv_indel", BUDGET_SLOT="train-4")
    put(tmp_path, "gs://workspace/svpgs/study/launcher/train-4/run_step.sh", "#!/bin/bash\nfor arm in snv_indel; do\n")
    assert not started(FIT_ARMS="with_sv", BUDGET_SLOT="train-5")


@pytest.mark.parametrize("cards, sums, starts", [((0, 1), {}, True), ((0,), {}, False), ((), {}, False), ((0, 1), {1: 3.0}, False), (None, {}, False)])
def test_a_fit_job_starts_only_with_all_the_cards_it_pays_for(tmp_path, cards, sums, starts):
    """``cards`` are those its driver would use (None: finding them fails), ``sums`` what a card makes of 1 + 1 where that is wrong."""
    script = _submitted({**_fake_cloud(tmp_path), "GPU_COUNT": "2"})[1]
    check = script[script.index('case "$UV_EXTRAS" in\n'):script.index("# The markers' times split")]
    stubs, python = tmp_path / "stubs", tmp_path / "venv/bin/python"
    (stubs / "sv_pgs").mkdir(parents=True)
    (stubs / "sv_pgs/__init__.py").write_text("")
    (stubs / "sv_pgs/compute_budget.py").write_text(f"from types import SimpleNamespace\ndetect_compute_budget = lambda: SimpleNamespace(device_ids=tuple({cards}))\n")
    (stubs / "cupy.py").write_text(
        "from types import SimpleNamespace\nused = []\n"
        "cuda = SimpleNamespace(Device=lambda card: SimpleNamespace(use=lambda: used.append(card)))\n"
        f"eye = lambda size: SimpleNamespace(sum=lambda: {sums}.get(used[-1], 2.0))\n"
    )
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/bash\nPYTHONPATH={stubs} exec {sys.executable} "$@"\n')
    python.chmod(0o755)
    ran = subprocess.run(["bash", "-c", f'mark() {{ echo "$1"; }}\n{check}\nmark ready'], env={**os.environ, "RUN": str(tmp_path), "UV_EXTRAS": "--extra gpu", "GPU_COUNT": "2"},
                         cwd=stubs, capture_output=True, text=True)
    assert ran.stdout.split() == (["ready"] if starts else ["exit-no-gpu"]), ran.stderr


def test_a_fit_on_a_machine_without_gpus_asks_for_none_and_one_with_gpus_names_them(tmp_path):
    environment = {**_fake_cloud(tmp_path), "MACHINE_TYPE": "c3d-highmem-60", "GPU_TYPE": ""}
    spec, script = _submitted(environment)
    (instance,) = spec["allocationPolicy"]["instances"]
    assert instance["policy"]["machineType"] == "c3d-highmem-60" and "accelerators" not in instance["policy"] and "installGpuDrivers" not in instance
    assert "\nUV_EXTRAS=''\n" in script
    a100 = {"MACHINE_TYPE": "a2-highgpu-1g", "GPU_TYPE": "nvidia-tesla-a100"}
    for changes in ({"GPU_TYPE": "nvidia-tesla-a100"}, {"MACHINE_TYPE": "a2-highgpu-1g"}, {**a100, "GPU_COUNT": "0"}):
        _refused(environment, "GPU_TYPE is the type of a fit job's GPUs", BUDGET_SLOT="next", **changes)
    _refused(environment, "c3d-highmem-60 takes no local-ssd", BUDGET_SLOT="next", RUN_DISK_TYPE="local-ssd", RUN_DISK_GB="1500")
    (instance,) = _submitted(environment, BUDGET_SLOT="next", **a100)[0]["allocationPolicy"]["instances"]
    assert instance["policy"]["accelerators"] == [{"type": "nvidia-tesla-a100", "count": 1}] and instance["installGpuDrivers"] is True


def test_an_after_script_is_one_of_the_source_tree(tmp_path):
    environment = _fake_cloud(tmp_path)
    for refused_script in ("../escape.sh", "/abs/path.sh", "benchmarks/run.py"):
        _refused(environment, "AFTER_SCRIPT", AFTER_SCRIPT=refused_script)


@pytest.mark.skipif(shutil.which("flock") is None or shutil.which("pkill") is None, reason="run_step.sh runs on Linux")
def test_a_job_given_a_base_run_names_its_mirror_to_its_driver_and_pushes(tmp_path):
    """BASE_RUN is another run of the ops bucket, whose mirror carries this run's steps before the fit."""
    environment = _fake_cloud(tmp_path)
    environment.update(THROUGH="report")
    for refused_base in ("study", "Base", "../other"):
        _refused(environment, "BASE_RUN", BASE_RUN=refused_base)
    for base, slot in (("aou-base", "pilot"), ("", "train-1")):
        calls, _markers, status = _ran_task(tmp_path, _submitted(environment, BASE_RUN=base, BUDGET_SLOT=slot)[1], slot, "0")
        mirrored = f"--config {tmp_path / slot}/ops/run_config.json --mirror gs://workspace/svpgs/study/run" + (f" --base gs://workspace/svpgs/{base}/run" if base else "")
        assert status == 0 and calls == [f"workspace-run {mirrored} --through report", f"push {mirrored}"]


def test_each_attempt_stops_at_its_cap_in_whole_hours(tmp_path):
    environment = _fake_cloud(tmp_path)
    spec, _script = _submitted(environment)
    assert spec["taskGroups"][0]["taskSpec"]["maxRunDuration"] == "28800s"
    for wrong in ("2.5", ""):
        _refused(environment, "MAX_RUN_HOURS", MAX_RUN_HOURS=wrong, BUDGET_SLOT="train-3")


def test_submit_refuses_a_disk_size_that_is_not_a_whole_number_of_gb(tmp_path):
    environment = _fake_cloud(tmp_path)
    environment["RUN_DISK_GB"] = "2T"
    _refused(environment, "RUN_DISK_GB")
    assert not (tmp_path / "submitted.jsonl").exists()


@pytest.mark.parametrize("job, slot", [("store", "prepare"), ("fit", "pilot")])
def test_a_job_s_run_disk_can_be_local_ssd_in_whole_devices(tmp_path, job, slot):
    """pd-balanced unless RUN_DISK_TYPE names another type; local SSD comes in 375 GB devices, so its size is a multiple."""
    environment = _fake_cloud(tmp_path)
    environment.update(BUDGET_SLOT=slot, THROUGH={"store": "direct_sv", "fit": "fit"}[job], RUN_DISK_TYPE="local-ssd", RUN_DISK_GB="2000")
    _refused(environment, "multiple of 375", job=job)
    assert not (tmp_path / "submitted.jsonl").exists()
    environment.update(RUN_DISK_TYPE="hyperdisk-extreme")
    _refused(environment, "RUN_DISK_TYPE", job=job)
    assert not (tmp_path / "submitted.jsonl").exists()
    environment.update(RUN_DISK_TYPE="local-ssd", RUN_DISK_GB="1500")
    spec, _script = _submitted(environment, job=job)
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
    environment = _fake_cloud(tmp_path)
    environment.update(BUDGET_SLOT=slot, THROUGH={"store": "direct_sv", "fit": "fit"}[job], MAX_RETRIES="3")
    spec, script = _submitted(environment, job=job)
    task = spec["taskGroups"][0]["taskSpec"]
    assert task["maxRetryCount"] == 3
    policies = task["lifecyclePolicies"]
    assert len(policies) == 1
    (terminated,) = re.findall(r"trap 'mark \"terminated\"; exit (\d+)' TERM", script)
    for exit_code in (50001, 50003, 50006, int(terminated)):
        assert _retried(policies, exit_code), exit_code
    # The script's own failures (install, GPU check, push: exit 1), the driver's status passed through (an
    # argument error's 2, 128 + a signal: abort, OOM kill, segfault), Batch's generic failure, and the VM-level codes a
    # task can cause itself or that end an attempt at its cap.
    own = {int(code) for code in re.findall(r"exit (\d+)", script)} - {int(terminated)}
    assert own == {1}
    # A run whose pushes kept failing ends with status 3 (the pusher gave up): never retried on the VM.
    assert 'mark "exit-push-stuck"\n    status=3' in script
    for exit_code in (*own, 2, 3, 134, 137, 139, 143, 50000, 50002, 50004, 50005):
        assert not _retried(policies, exit_code), exit_code


_UV = """#!/bin/bash
# uv sync, as far as run_step.sh sees it: the venv with its interpreter and the sv-pgs script, which logs its calls.
mkdir -p "$UV_PROJECT_ENVIRONMENT/bin" "$UV_PROJECT_ENVIRONMENT/lib/python3.12/site-packages"
echo "uv $*" >> "$UV_PROJECT_ENVIRONMENT/../uv-calls"
ln -sfn "PYTHON" "$UV_PROJECT_ENVIRONMENT/bin/python"
printf '#!/bin/bash\\necho "$*" >> "$(dirname "$0")/../../all-of-us-calls"\\n' > "$UV_PROJECT_ENVIRONMENT/bin/all-of-us"
chmod +x "$UV_PROJECT_ENVIRONMENT/bin/all-of-us"
echo "VALUE = 1" > "$UV_PROJECT_ENVIRONMENT/lib/python3.12/site-packages/module.py"
"""


def _staged(folder: Path, staging: Path, uv: str) -> None:
    """What stage.sh leaves in ``staging``: the source, and env.tar, made in ``folder``, with ``uv`` for uv."""
    (staging / "source/launcher/workspace").mkdir(parents=True)
    (staging / "source/uv.lock").write_text("version = 1\n")
    (staging / "source/pyproject.toml").write_text("[project]\nname = 'sv-pgs'\n")
    for name, text in (("bin/uv", uv.replace("PYTHON", sys.executable)), ("python/cpython-3.12-linux/bin/python3.12", "#!/bin/sh\n")):
        (folder / "staged" / name).parent.mkdir(parents=True)
        (folder / "staged" / name).write_text(text)
    with tarfile.open(staging / "env.tar", "w") as archive:
        for part in ("bin", "python"):
            archive.add(folder / "staged" / part, arcname=part)


def _task_run(script: str, ops: Path, run: Path, edit: bool = False, **environment: str) -> tuple[subprocess.CompletedProcess, set[str]]:
    """The task script run on the new disk ``run`` against ``ops``, without the GPU's packages, and the markers it left there. ``edit``: its
    driver rewrites the script as it runs."""
    run.mkdir(parents=True)
    task = run.parent / f"{run.name}-launcher/run_step.sh"
    task.parent.mkdir()
    for line, changed in (("OPS=/mnt/disks/ops/svpgs/${RUN_ID}\n", f"OPS={ops}\n"), ("RUN=/mnt/disks/run\n", f"RUN={run}\n"), ("UV_EXTRAS='--extra gpu'\n", "UV_EXTRAS=''\n")):
        assert line in script or changed in script
        script = script.replace(line, changed)
    task.write_text(script)
    if edit:
        environment["EDIT_TASK"] = str(task)
    # A linked interpreter does not find this one's packages by itself.
    ran = subprocess.run(["bash", str(task)], env=dict(os.environ, BATCH_TASK_INDEX="0", PYTHONPATH=os.pathsep.join(sys.path), **environment),
                         capture_output=True, text=True, timeout=240)
    return ran, {path.name.split("_task_", 1)[1] for path in (ops / "markers").rglob("*_task_*")}


@pytest.mark.skipif(shutil.which("flock") is None or shutil.which("pkill") is None, reason="run_step.sh runs on Linux")
def test_a_shared_runtime_is_built_and_published_once_then_unpacked_instead_of_synced(tmp_path):
    """The task script, run twice on new run disks against one ops directory, with uv and sv-pgs stubbed: the
    first job extracts env.tar, syncs and publishes its environment; the second unpacks that one and never syncs."""
    environment = _fake_cloud(tmp_path)
    environment.update(SHARED_RUNTIME="yes")
    _refused(environment, "SHARED_RUNTIME")
    environment["SHARED_RUNTIME"] = "1"
    _spec, script = _submitted(environment)
    ops = tmp_path / "ops/svpgs/study"
    _staged(tmp_path, ops, _UV)
    shutil.copy(LAUNCHER / "runtime_pack.py", ops / "source/launcher/workspace")
    runtime = tmp_path / "ops/svpgs/_runtime"
    for job in ("first", "second"):
        run = tmp_path / job
        ran, markers = _task_run(script, ops, run)
        assert ran.returncode == 0, ran.stderr
        calls = (run / "all-of-us-calls").read_text().splitlines()
        assert calls[0].startswith("workspace-run") and calls[-1].startswith("push")
        assert {"started", "env-ready", "exit-0"} <= markers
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


_UV_DRIVING = """#!/bin/bash
# uv sync, as far as run_step.sh sees it: the venv with its interpreter and an all-of-us that logs its calls. Its drivers end with
# the statuses that DRIVES lists, one after another, and its first PUSH_FAILS pushes fail. Where EDIT_TASK names the task script,
# its driver rewrites it in place, a line longer near its top, as a patch of a running job's script in the bucket would.
mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"
ln -sfn "PYTHON" "$UV_PROJECT_ENVIRONMENT/bin/python"
cat > "$UV_PROJECT_ENVIRONMENT/bin/all-of-us" <<'STUB'
#!/bin/bash
run="$(dirname "$0")/../.."
echo "$*" >> "$run/all-of-us-calls"
count=$(grep -c "^$1 " "$run/all-of-us-calls")
if [ "$1" = push ]; then [ "$count" -gt "${PUSH_FAILS:-0}" ]; exit; fi
if [ -n "${EDIT_TASK:-}" ]; then
  "$(dirname "$0")/python" -c 'import sys; text = open(sys.argv[1]).read(); handle = open(sys.argv[1], "r+"); handle.write(text.replace("set -uo pipefail\\n", "set -uo pipefail\\nexport SVPGS_GPU_GUARD=sync\\n", 1)); handle.close()' "$EDIT_TASK"
fi
statuses=($DRIVES)
exit "${statuses[$((count - 1))]}"
STUB
chmod +x "$UV_PROJECT_ENVIRONMENT/bin/all-of-us"
"""


def _ran_task(tmp_path: Path, script: str, name: str, drives: str, edit: bool = False, push_fails: int = 0) -> tuple[list[str], set[str], int]:
    """The task script run once on a new run disk against its own ops directory, with uv and all-of-us stubbed
    (_UV_DRIVING): all-of-us's calls, the task's markers and its exit status."""
    folder = tmp_path / name
    ops, run = folder / "ops", folder / "run"
    _staged(folder, ops, _UV_DRIVING)
    (ops / "source/after.sh").write_text('echo "after $RUN $OPS $MIRROR" >> "$RUN/all-of-us-calls"\n')
    ran, markers = _task_run(script, ops, run, edit, DRIVES=drives, PUSH_FAILS=str(push_fails))
    return (run / "all-of-us-calls").read_text().splitlines(), markers, ran.returncode


@pytest.mark.skipif(shutil.which("flock") is None or shutil.which("pkill") is None, reason="run_step.sh runs on Linux")
def test_an_arm_s_job_sends_its_part_and_then_looks_once_whether_the_run_is_its_to_finish(tmp_path):
    """The driver's status 4 says that this job made its part. An arm's job then pushes and drives once more. It ends well where the
    rest is the other arm's, without its AFTER_SCRIPT, and fails where its own part could not be sent, or its driver failed."""
    environment = _fake_cloud(tmp_path)
    environment.update(THROUGH="report", AFTER_SCRIPT="after.sh")
    script = _submitted(environment, FIT_ARMS="with_sv", BUDGET_SLOT="train-2")[1]
    for name, drives, push_fails, shown, status, marked in (
        ("later", "4 0", 0, "drive push drive after push", 0, {"after-done", "exit-0"}),
        ("earlier", "4 4", 0, "drive push drive push", 0, {"after-deferred", "exit-0"}),
        ("alone", "0", 0, "drive after push", 0, {"after-done", "exit-0"}),
        ("failed", "1", 0, "drive push", 1, {"exit-1"}),
        ("failed-to-finish", "4 1", 0, "drive push drive push", 1, {"exit-1"}),
        ("not-sent", "4 0", 1, "drive push push", 1, {"exit-push", "exit-1"}),
        # The script rewritten in place while its driver runs: the task runs as it was read, through its last push and marker.
        ("edited", "4 0", 0, "drive push drive after push", 0, {"after-done", "exit-0"}),
    ):
        calls, markers, code = _ran_task(tmp_path, script, name, drives, edit=name == "edited", push_fails=push_fails)
        ops, run = tmp_path / name / "ops", tmp_path / name / "run"
        mirrored = f"--config {ops}/run_config.json --mirror gs://workspace/svpgs/study/run --fit-arm with_sv"
        said = {"drive": f"workspace-run {mirrored} --through report", "push": f"push {mirrored}", "after": f"after {run} {ops} gs://workspace/svpgs/study/run"}
        assert calls == [said[word] for word in shown.split()], name
        assert code == status and marked <= markers and ("after-done" in markers) == ("after" in shown), name
        # The run's two jobs mark apart.
        assert [path.name for path in (ops / "markers").iterdir()] == ["with_sv"]
    assert "SVPGS_GPU_GUARD=sync" in (tmp_path / "edited/run-launcher/run_step.sh").read_text()
    # A job of the first disease ends with it, and leaves the look at the other arm to the job of the rest.
    put(tmp_path, "gs://workspace/svpgs/study/run_config.json", json.dumps({"diseases": ["gout", {"name": "gallstones"}], "traits": [], "disease_likelihood": "bernoulli"}))
    _refused(environment, "FIT_FIRST names asthma, none of the diseases", FIT_ARMS="with_sv", BUDGET_SLOT="first", FIT_FIRST="gout asthma")
    _refused(environment, "FIT_FIRST are a fit job's", job="store", BUDGET_SLOT="first", THROUGH="store", FIT_FIRST="gout")
    script = _submitted(environment, FIT_ARMS="with_sv", BUDGET_SLOT="first", FIT_FIRST="gout gallstones")[1]
    calls, markers, code = _ran_task(tmp_path, script, "first", "4")
    assert [call.split()[0] for call in calls] == ["workspace-run", "push"] and calls[0].endswith("--through report --fit-first gout --fit-first gallstones")
    assert code == 0 and {"after-deferred", "exit-0"} <= markers
    # A store shard's job ends with its part.
    script =_submitted(environment, job="store", BUDGET_SLOT="store-1", THROUGH="store", STORE_SHARDS="3", AFTER_SCRIPT="", TASK_COUNT="1")[1]
    calls, markers, code = _ran_task(tmp_path, script, "shard", "4")
    assert [call.split()[0] for call in calls] == ["workspace-run", "push"] and calls[0].endswith("--store-shard 3") and code == 0 and "3-exit-0" in markers


_UV_PUSHING = """#!/bin/bash
# uv sync, as far as run_step.sh sees it: an sv-pgs whose first PUSH_FAILS pushes fail and whose driver runs
# DRIVE_SECONDS, each call logged.
mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"
ln -sfn "PYTHON" "$UV_PROJECT_ENVIRONMENT/bin/python"
cat > "$UV_PROJECT_ENVIRONMENT/bin/all-of-us" <<'STUB'
#!/bin/bash
run="$(dirname "$0")/../.."
echo "$1" >> "$run/all-of-us-calls"
case "$1" in
  push) count=$(( $(cat "$run/pushes" 2>/dev/null || echo 0) + 1 )); echo "$count" > "$run/pushes"; [ "$count" -gt "$PUSH_FAILS" ] ;;
  workspace-run) exec sleep "$DRIVE_SECONDS" ;;
esac
STUB
chmod +x "$UV_PROJECT_ENVIRONMENT/bin/all-of-us"
"""


@pytest.mark.skipif(shutil.which("flock") is None or shutil.which("pkill") is None, reason="run_step.sh runs on Linux")
@pytest.mark.parametrize("failures, drive, status", [(100, 120, 3), (2, 6, 0)])
def test_failed_pushes_back_off_and_a_run_whose_pushes_keep_failing_stops(tmp_path, failures, drive, status):
    """The fit task with the pusher's minute at 1 s and its give-up at 4 failures over 2 s. Pushes that keep
    failing are marked at the 1st, 2nd and 4th failure, not each one; then the pusher gives up, the driver is stopped long
    before its end, and the job fails with status 3, which Batch does not retry. Two failures then a push that goes
    through are marked as recovered, and the job ends as its driver does."""
    environment = _fake_cloud(tmp_path)
    environment.update(BUDGET_SLOT="train-1", THROUGH="report")
    _spec, script = _submitted(environment)
    for constant, value in (("PUSH_EVERY=60", "PUSH_EVERY=1"), ("PUSH_BACKOFF_CAP=900", "PUSH_BACKOFF_CAP=1"), ("PUSH_GIVE_UP_SECONDS=2400", "PUSH_GIVE_UP_SECONDS=2")):
        assert script.count(constant) == 1
        script = script.replace(constant, value)
    ops, run = tmp_path / "ops", tmp_path / "run"
    _staged(tmp_path, ops, _UV_PUSHING)
    started = time.monotonic()
    ran, markers = _task_run(script, ops, run, PUSH_FAILS=str(failures), DRIVE_SECONDS=str(drive))
    took = time.monotonic() - started
    assert ran.returncode == status, ran.stderr
    if status:
        assert {"push-failed-1", "push-failed-2", "push-failed-4", "push-stuck", "exit-push-stuck", "exit-3"} <= markers
        assert "push-failed-3" not in markers and not any(marker.startswith("push-recovered") for marker in markers)
        # The driver was stopped well before its 120 s, and the last push was tried once more. The time includes the task's own
        # start of Python, which imports the pipeline.
        assert took < 90
        assert (run / "all-of-us-calls").read_text().splitlines()[-1] == "push"
    else:
        assert {"push-failed-1", "push-failed-2", "push-recovered-2", "exit-0"} <= markers
        assert not {"push-stuck", "exit-push-stuck", "exit-push"} & markers


@pytest.mark.parametrize("job, slot, through", [("store", "prepare", "direct_sv"), ("fit", "pilot", "fit")])
def test_both_jobs_mount_the_workspace_cdr_read_only(tmp_path, job, slot, through):
    """The store job reads the GATK-SV call set there; the fit job hashes it to key the direct_sv step it skips."""
    environment = _fake_cloud(tmp_path)
    environment.update(THROUGH=through, BUDGET_SLOT=slot)
    environment.pop("CDR_STORAGE_PATH", None)
    _refused(environment, "CDR_STORAGE_PATH", job=job)
    environment["CDR_STORAGE_PATH"] = "gs://fc-aou-datasets-controlled/v8/"
    spec, _script = _submitted(environment, job=job)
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
    spec, _script = _submitted(environment, job=job)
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
