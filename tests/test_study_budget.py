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

from all_of_us.query_cost import QUERY_CAP_USD
from launcher.workspace import budget_guard as guard, cloud, submit
from tests.fake_gcloud import install, put, stored

LAUNCHER = Path(__file__).parents[1] / "launcher/workspace"
LEDGER = f"gs://workspace/svpgs/{guard.LEDGER}"
HOURLY = 2.20401 + 0.10 * 2000 / 730
"""An a2-highgpu-1g on Spot with 2000 GB of pd-balanced, the fake cloud's job: spend.py's prices, added by hand."""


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
        put(tmp_path, f"gs://workspace/svpgs/{run}/run_config.json", json.dumps({"disease_likelihood": "bernoulli"}))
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
        MAX_RETRIES="0", MAX_RUN_HOURS="8", SVPGS_FOLLOW_STATE=str(tmp_path / "follow"),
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


def test_the_ledger_starts_no_job_of_a_round_past_the_round_s_own_cap(tmp_path):
    """The next job of a round has room only once the one before it has ended and its cost is known, whoever submits it."""
    environment = {**_fake_cloud(tmp_path), "SPEND_ROUND": "r7", "SPEND_CAP_USD": f"{12 * HOURLY:.2f}"}
    assert _submit(environment, RUN_ID="one").returncode == 0
    _refused(environment, f"more than is left of the ${12 * HOURLY:.2f} for r7 (spend_cap_usd)", RUN_ID="two")
    assert set(_ledger(tmp_path)["jobs"]) == {"svpgs-one-pilot"}
    # A job of another round is not counted.
    assert _submit(environment, RUN_ID="other", SPEND_ROUND="r8").returncode == 0
    _end(tmp_path, "svpgs-one-pilot", "SUCCEEDED", (0, 2, 0))
    assert _submit(environment, RUN_ID="two").returncode == 0


def test_a_small_run_with_a_cap_of_its_own_needs_no_room_in_the_study_s_and_stops_at_its_own(tmp_path):
    """The study's cap leaves nothing: only jobs with OWN_CAP start, each run's in its own ledger, and never past what a person typed."""
    environment = _fake_cloud(tmp_path, cap_usd=100)
    own = f"gs://workspace/svpgs/study/{guard.LEDGER}"
    _refused(environment, "more than is left")
    _refused(environment, "cap --run study opens one", OWN_CAP="1")
    assert _guard(environment, "cap", "--run", "study").returncode != 0 and not stored(tmp_path, own).exists()
    over = _guard(environment, "cap", "--run", "study", answers=["51"])
    assert over.returncode != 0 and "at most $50" in over.stderr and not stored(tmp_path, own).exists()
    opened = _guard(environment, "cap", "--run", "study", answers=[f"{10 * HOURLY:.2f}"])
    assert opened.returncode == 0 and "left of study's own" in opened.stdout and "storage and queries come on top" in opened.stdout, opened.stderr
    assert _submit(environment, OWN_CAP="1").returncode == 0
    ledger = json.loads(stored(tmp_path, own).read_text())
    assert ledger["jobs"]["svpgs-study-pilot"]["most_usd"] == pytest.approx(9 * HOURLY) and _ledger(tmp_path)["jobs"] == {}
    # It has ended after two hours: 8 of the 10 hours' money are left, less than the 9 that a second job could take.
    _end(tmp_path, "svpgs-study-pilot", "SUCCEEDED", (0, 2, 0))
    _refused(environment, "more than is left", OWN_CAP="1", BUDGET_SLOT="second")
    assert _submit(environment, OWN_CAP="1", BUDGET_SLOT="second", MAX_RUN_HOURS="7").returncode == 0
    # Another run's jobs aren't this ledger's, and this run's own cap isn't another's.
    _refused(environment, "cap --run other opens one", OWN_CAP="1", RUN_ID="other")
    _refused(environment, "more than is left", RUN_ID="other")
    # The study's ledger counts the small run's jobs as any other.
    assert _guard(environment, "cap", answers=["3000"]).returncode == 0
    assert {name: "cost_usd" in entry for name, entry in _ledger(tmp_path)["jobs"].items()} == {"svpgs-study-pilot": True, "svpgs-study-second": False}
    assert _submit(environment, RUN_ID="other").returncode == 0 and "svpgs-other-pilot" not in json.loads(stored(tmp_path, own).read_text())["jobs"]
    # A copy of the study's ledger in the run's place is not the run's.
    put(tmp_path, own, stored(tmp_path, LEDGER).read_text())
    _refused(environment, "it is the ledger of the study", OWN_CAP="1", BUDGET_SLOT="third")


def test_no_job_starts_that_would_make_a_measured_trait_from_raw_measurements(tmp_path):
    """They aren't released yet. A table of one's own is, and so are the steps that don't read them, and values that are finished."""
    config, record = "gs://workspace/svpgs/study/run_config.json", "gs://workspace/svpgs/study/run/phenotypes/_COMPLETE.json"
    environment = {**_fake_cloud(tmp_path), "GPU_TYPE": "", "MACHINE_TYPE": "c3d-highmem-30"}
    own = {"name": "my_ldl", "table": "/mnt/disks/ops/svpgs/tables/my_ldl.tsv"}

    def with_traits(*traits):
        put(tmp_path, config, json.dumps({"chromosomes": ["chr19"], "diseases": [], "traits": traits, "disease_likelihood": "bernoulli"}))

    put(tmp_path, "gs://workspace/svpgs/tables/my_ldl.tsv", "")

    with_traits("ldl_cholesterol", own)
    for job, through in (("store", "direct_sv"), ("fit", "export")):
        _refused(environment, "ldl_cholesterol: values from raw measurements aren't released yet", job=job, THROUGH=through)
    assert _submit(environment, job="store", BUDGET_SLOT="store-1", THROUGH="store").returncode == 0
    _end(tmp_path, "svpgs-study-store-1", "SUCCEEDED", (0, 1, 0))
    with_traits(own)
    assert _submit(environment, job="store", BUDGET_SLOT="own", THROUGH="direct_sv").returncode == 0
    _end(tmp_path, "svpgs-study-own", "SUCCEEDED", (0, 1, 0))
    with_traits("ldl_cholesterol")
    versions = cloud.step_versions(stored(tmp_path, "gs://workspace/svpgs/study/source/all_of_us/run.py").read_text())
    put(tmp_path, record, json.dumps({"key": "k", "versions": {"phenotypes of traits": versions["phenotypes of traits"]}}))
    assert _submit(environment, job="store", BUDGET_SLOT="kept", THROUGH="direct_sv").returncode == 0


def test_a_job_that_asks_the_database_says_the_most_its_queries_cost(tmp_path):
    environment = {**_fake_cloud(tmp_path), "THROUGH": "direct_sv", "GPU_TYPE": "", "MACHINE_TYPE": "c3d-highmem-30"}
    for run in ("study", "other"):
        put(tmp_path, f"gs://workspace/svpgs/{run}/run_config.json", json.dumps({"diseases": ["gout"], "traits": [], "disease_likelihood": "bernoulli"}))
    said = _submit(environment, job="store")
    assert said.returncode == 0 and "at most $10 (QUERY_CAP_USD)" in said.stdout, said.stderr
    assert float(submit.JOB["QUERY_CAP_USD"][1]) == QUERY_CAP_USD
    other = _submit(environment, job="store", RUN_ID="other", QUERY_CAP_USD="2.5")
    assert "at most $2.5 (QUERY_CAP_USD)" in other.stdout, other.stderr
    assert "\nQUERY_CAP_USD=2.5\n" in stored(tmp_path, "gs://workspace/svpgs/other/launcher/pilot/run_step.sh").read_text()


def test_a_run_of_tables_of_ones_own_is_told_of_no_queries_and_no_diseases(tmp_path):
    environment = {**_fake_cloud(tmp_path), "THROUGH": "export", "GPU_TYPE": "", "MACHINE_TYPE": "c3d-highmem-30"}
    config = {"chromosomes": ["chr19"], "diseases": [], "traits": [{"name": "my_ldl", "table": "/mnt/disks/ops/svpgs/tables/my_ldl.tsv"}], "disease_likelihood": "bernoulli"}
    put(tmp_path, "gs://workspace/svpgs/study/run_config.json", json.dumps(config))
    put(tmp_path, "gs://workspace/svpgs/tables/my_ldl.tsv", "")
    said = _submit(environment)
    assert said.returncode == 0 and "It asks the database nothing" in said.stdout, said.stderr
    assert "QUERY_CAP_USD" not in said.stdout and "disease_likelihood" not in said.stdout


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


def test_each_attempt_stops_at_its_cap_in_whole_hours(tmp_path):
    environment = _fake_cloud(tmp_path)
    spec, _script = _submitted(environment)
    assert spec["taskGroups"][0]["taskSpec"]["maxRunDuration"] == "28800s"
    for wrong in ("2.5", ""):
        _refused(environment, "MAX_RUN_HOURS", MAX_RUN_HOURS=wrong, BUDGET_SLOT="train-3")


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
    (terminated,) = re.findall(r"trap notice TERM\n", script) and re.findall(r"^notice\(\) \{.*?exit (\d+)\n\}", script, re.M | re.S)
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
def test_the_notice_before_a_machine_goes_saves_and_sends_what_it_can(tmp_path):
    """The driver works and a push hangs when the machine's end is announced: the driver is asked for a save, which is sent all the same, and the task
    ends in time with the status that Batch starts it again for. A push may go before the save, with what is there."""
    environment = _fake_cloud(tmp_path)
    environment.update(THROUGH="report")
    script = _submitted(environment, FIT_ARMS="with_sv", BUDGET_SLOT="train-2")[1]
    ops, run = tmp_path / "noticed/ops", tmp_path / "noticed/run"
    _staged(tmp_path / "noticed", ops, _UV_DRIVING)
    for line, quick in (("NOTICE_SECONDS=25\n", "NOTICE_SECONDS=4\n"), ("PUSH_EVERY=60\n", "PUSH_EVERY=1\n")):
        assert line in script
        script = script.replace(line, quick)
    began = time.monotonic()
    ran, markers = _task_run(script, ops, run, DRIVES="0", NOTICE="1")
    calls = (run / "all-of-us-calls").read_text().splitlines()
    assert ran.returncode == 75 and "terminated" in markers and not any(marker.startswith("exit-") for marker in markers)
    assert [call.split()[0] for call in calls[:2]] == ["workspace-run", "push"] and time.monotonic() - began < 60, calls
    assert any(call.startswith("push ") and call.endswith(" --ending") for call in calls[calls.index("saved") + 1 :]), calls


_UV_DRIVING = """#!/bin/bash
# uv sync, as far as run_step.sh sees it: the venv with its interpreter and an all-of-us that logs its calls. Its drivers end with
# the statuses that DRIVES lists, one after another, and its first PUSH_FAILS pushes fail. With NOTICE its first push hangs, and its driver
# then tells the task that its machine goes, works on, and saves when it is asked for it. Where EDIT_TASK names the task script,
# its driver rewrites it in place, a line longer near its top, as a patch of a running job's script in the bucket would.
mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"
ln -sfn "PYTHON" "$UV_PROJECT_ENVIRONMENT/bin/python"
cat > "$UV_PROJECT_ENVIRONMENT/bin/all-of-us" <<'STUB'
#!/bin/bash
run="$(dirname "$0")/../.."
echo "$*" >> "$run/all-of-us-calls"
count=$(grep -c "^$1 " "$run/all-of-us-calls")
if [ "$1" = push ] && [ -n "${NOTICE:-}" ] && [ "$count" = 1 ]; then exec sleep 100; fi
if [ "$1" = push ]; then [ "$count" -gt "${PUSH_FAILS:-0}" ]; exit; fi
if [ -n "${NOTICE:-}" ]; then
  trap 'echo saved >> "$run/all-of-us-calls"' USR2
  until grep -q "^push " "$run/all-of-us-calls"; do sleep 0.1; done
  kill -TERM "$PPID"
  for _ in $(seq 1 100); do sleep 0.1; done
fi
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
