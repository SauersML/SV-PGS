"""Budget validation and duplicate submission protection, with no cloud calls."""
import copy
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from launcher.workspace import budget_guard as guard


@pytest.fixture
def plan():
    return json.loads((Path(__file__).parents[1] / "launcher/workspace/study_budget.template.json").read_text())


def job(seconds, retries=0):
    return {
        "taskGroups": [{"taskCount": 1, "taskSpec": {"maxRetryCount": retries, "maxRunDuration": f"{seconds}s"}}],
        "allocationPolicy": {"instances": [{"policy": {"machineType": "a2-highgpu-1g", "provisioningModel": "SPOT"}}]},
    }


def test_all_attempts_plus_startup_fit_inside_each_slot(plan):
    for rate in (0.1, 2.4, 5.07, 29.0):
        for retries in (0, 1, 5):
            if plan["slots"]["train-1"] / (rate * (retries + 1)) <= 1:
                continue
            seconds = guard.duration_seconds(plan, "train-1", rate, retries)
            assert (seconds / 3600 + 1) * rate * (retries + 1) <= plan["slots"]["train-1"]
            assert seconds * (retries + 1) <= 14 * 24 * 3600
    assert sum(plan["slots"].values()) + plan["non_task_reserve_usd"] == 3000


@pytest.mark.parametrize("rate", [0, -1, float("nan"), float("inf"), True])
def test_invalid_quotes_cannot_launch(plan, rate):
    with pytest.raises(ValueError):
        guard.duration_seconds(plan, "train-1", rate, 0)


def test_over_budget_plans_and_unbounded_jobs_are_refused(plan):
    excessive = copy.deepcopy(plan)
    excessive["slots"]["train-1"] += 1
    with pytest.raises(ValueError, match="exceed"):
        guard.validate_plan(excessive)
    excessive["total_usd"] = 3001
    with pytest.raises(ValueError, match="3,000"):
        guard.validate_plan(excessive)
    with pytest.raises(ValueError, match="timeout"):
        guard.validate_job(job(999999), 3600, 0)
    multiplied = job(3600)
    multiplied["taskGroups"][0]["taskCount"] = 2
    with pytest.raises(ValueError, match="one VM each"):
        guard.validate_job(multiplied, 3600, 0)


def test_a_fan_out_reserves_every_task_s_vm(plan):
    """A store job of 22 chromosome tasks, each on its own VM: every attempt of every task fits inside the slot, and
    the job must run exactly the reserved tasks, one per VM."""
    seconds = guard.duration_seconds(plan, "train-1", 2.5, 1, 22)
    assert (seconds / 3600 + 1) * 2.5 * 22 * 2 <= plan["slots"]["train-1"] < (seconds / 3600 + 1.01) * 2.5 * 22 * 2
    fan_out = job(seconds, 1)
    fan_out["taskGroups"][0].update(taskCount=22, parallelism=22)
    # Batch packs tasks without taskCountPerNode, so a fan-out must name one per VM.
    with pytest.raises(ValueError, match="one task per VM"):
        guard.validate_job(fan_out, seconds, 1, 22)
    fan_out["taskGroups"][0]["taskCountPerNode"] = 1
    guard.validate_job(fan_out, seconds, 1, 22)
    with pytest.raises(ValueError, match="one VM each"):
        guard.validate_job(fan_out, seconds, 1)
    for change in ({"parallelism": 11}, {"taskCountPerNode": 2}):
        changed = copy.deepcopy(fan_out)
        changed["taskGroups"][0].update(change)
        with pytest.raises(ValueError, match="multiply"):
            guard.validate_job(changed, seconds, 1, 22)
    with pytest.raises(ValueError, match="tasks"):
        guard.duration_seconds(plan, "train-1", 2.5, 1, 0)


class Storage:
    def __init__(self):
        self.objects = {}
        self.lock = threading.Lock()

    def __call__(self, arguments, **kwargs):
        with self.lock:
            assert arguments[:2] == ["gcloud", "storage"]
            if arguments[2] == "cat":
                result = subprocess.CompletedProcess(arguments, 0, self.objects[arguments[3]], b"")
            else:
                assert arguments[-1] == "--if-generation-match=0"
                source, target = arguments[3:5]
                exists = target in self.objects
                if not exists:
                    self.objects[target] = Path(source).read_bytes()
                result = subprocess.CompletedProcess(arguments, int(exists), b"", b"")
            if kwargs.get("check") and result.returncode:
                raise subprocess.CalledProcessError(result.returncode, arguments)
            return result


def test_two_launchers_cannot_spend_the_same_slot(plan):
    storage = Storage()
    seconds = guard.duration_seconds(plan, "pilot", 2.4, 0)
    def launch():
        try:
            guard.reserve(plan, "pilot", job(seconds), 2.4, 0, "gs://workspace/study/budget", run=storage)
            return "reserved"
        except RuntimeError:
            return "refused"
    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(lambda _: launch(), range(2))) == ["refused", "reserved"]
    assert len(storage.objects) == 2


def test_a_new_slot_cannot_reset_the_study_envelope(plan):
    storage = Storage()
    seconds = guard.duration_seconds(plan, "pilot", 2.4, 0)
    guard.reserve(plan, "pilot", job(seconds), 2.4, 0, "gs://workspace/study/budget", run=storage)
    changed = copy.deepcopy(plan)
    changed["slots"]["another-pilot"] = changed["slots"].pop("pilot")
    with pytest.raises(ValueError, match="cannot be reset"):
        guard.reserve(changed, "another-pilot", job(seconds), 2.4, 0, "gs://workspace/study/budget", run=storage)
    assert len(storage.objects) == 2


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


def _fake_cloud(tmp_path):
    """A local fake gcloud (storage cp/cat with generation preconditions, batch submit), never a cloud account, and the
    launcher's environment pointing at it."""
    executable = tmp_path / "gcloud"
    executable.write_text(f"#!{sys.executable}\n" + '''
import json, os, sys
from pathlib import Path
root = Path(os.environ["FAKE_CLOUD"])
database = root / "objects.json"
objects = json.loads(database.read_text()) if database.exists() else {}
args = sys.argv[1:]
if args[:2] == ["storage", "cp"]:
    source, target = args[2:4]
    if "--if-generation-match=0" in args and target in objects:
        sys.exit(1)
    objects[target] = Path(source).read_text()
    database.write_text(json.dumps(objects))
elif args[:2] == ["storage", "cat"]:
    print(objects[args[2]])
elif args[:3] == ["batch", "jobs", "submit"]:
    spec = next(value.split("=", 1)[1] for value in args if value.startswith("--config="))
    with (root / "submitted.jsonl").open("a") as output:
        output.write(json.dumps(json.loads(Path(spec).read_text())) + "\\n")
else:
    raise RuntimeError(args)
''')
    executable.chmod(0o755)
    launcher = Path(__file__).parents[1] / "launcher/workspace/submit.sh"
    environment = dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"], FAKE_CLOUD=str(tmp_path))
    environment.update(
        PROJECT_ID="test-project", REGION="us-central1", OPS_BUCKET="workspace",
        RUN_ID="study", RUN_DISK_GB="2000", HOURLY_USD="2.4", THROUGH="fit", BUDGET_SLOT="pilot",
        WORKSPACE_CDR="cdr", GOOGLE_PROJECT="test-project", UV_EXTRAS="--extra gpu", CDR_STORAGE_PATH="gs://cdr-bucket/v8",
        IMPUTED_BUCKET="imputed-bucket", PANEL_BUCKET="panel-bucket",
        MACHINE_TYPE="a2-highgpu-1g", PROVISIONING_MODEL="SPOT", GPU_TYPE="nvidia-tesla-a100",
        GPU_COUNT="1", NETWORK="network", SUBNETWORK="subnetwork", SERVICE_ACCOUNT="account@example.test",
        MAX_RETRIES="0", STUDY_BUDGET=str(launcher.with_name("study_budget.template.json")),
    )
    return launcher, environment


def test_submit_script_reserves_once_and_preserves_task_shell(tmp_path):
    """Exercise the real shell/CLI integration against a local fake gcloud, never a cloud account."""
    launcher, environment = _fake_cloud(tmp_path)
    first = subprocess.run(["bash", str(launcher), "fit"], env=environment, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    second = subprocess.run(["bash", str(launcher), "fit"], env=environment, capture_output=True, text=True)
    assert second.returncode != 0 and "already used" in second.stderr
    submitted = (tmp_path / "submitted.jsonl").read_text().splitlines()
    assert len(submitted) == 1
    spec = json.loads(submitted[0])
    guard.validate_job(spec, 146400, 0)
    script = json.loads((tmp_path / "objects.json").read_text())["gs://workspace/svpgs/study/launcher/pilot/run_step.sh"]
    assert "$RUN/venv/bin/sv-pgs" in script and "${status}" in script and "${RUN_ID}" not in script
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
    environment.update(THROUGH="store", BUDGET_SLOT="train-1", TASK_COUNT="22", HOURLY_USD="2.5", MAX_RETRIES="1", UV_EXTRAS="")
    submitted = subprocess.run(["bash", str(launcher), "store"], env=environment, capture_output=True, text=True)
    assert submitted.returncode == 0, submitted.stderr
    spec = json.loads((tmp_path / "submitted.jsonl").read_text().splitlines()[-1])
    group = spec["taskGroups"][0]
    assert group["taskCount"] == 22 and group["parallelism"] == 22 and group["taskCountPerNode"] == 1
    guard.validate_job(spec, guard.duration_seconds(json.loads(Path(environment["STUDY_BUDGET"]).read_text()), "train-1", 2.5, 1, 22), 1, 22)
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
        (run / "venv/bin/sv-pgs").write_text('#!/bin/bash\necho "$*" >> "$(dirname "$0")/calls"\n')
        (run / "venv/bin/sv-pgs").chmod(0o755)
        subprocess.run(["bash", "-c", f"RUN={run}; OPS=/ops\n{mirror}\nmirror restore && mirror push"], check=True)
        calls[base] = (run / "venv/bin/calls").read_text().splitlines()
    mirrored = "--config /ops/run_config.json --mirror gs://workspace/svpgs/study/run"
    assert calls["aou-base"] == [f"run-mirror {action} {mirrored} --base gs://workspace/svpgs/aou-base/run" for action in ("restore", "push")]
    assert calls[""] == [f"run-mirror {action} {mirrored}" for action in ("restore", "push")]


def test_an_attempt_s_cap_shortens_its_run_and_its_reservation_records_it(tmp_path, plan):
    """MAX_RUN_HOURS: a stuck attempt ends at its cap, not at the end of what its slot pays for."""
    assert guard.duration_seconds(plan, "train-1", 4.4, 3, cap_seconds=8 * 3600) == 8 * 3600
    assert guard.duration_seconds(plan, "train-1", 4.4, 3, cap_seconds=10**7) == guard.duration_seconds(plan, "train-1", 4.4, 3)
    with pytest.raises(ValueError, match="cap"):
        guard.duration_seconds(plan, "train-1", 4.4, 3, cap_seconds=0)
    launcher, environment = _fake_cloud(tmp_path)
    environment.update(MAX_RUN_HOURS="8", BUDGET_SLOT="train-1", MAX_RETRIES="3")
    submitted = subprocess.run(["bash", str(launcher), "fit"], env=environment, capture_output=True, text=True)
    assert submitted.returncode == 0, submitted.stderr
    spec = json.loads((tmp_path / "submitted.jsonl").read_text().splitlines()[-1])
    assert spec["taskGroups"][0]["taskSpec"]["maxRunDuration"] == "28800s"
    record = json.loads(json.loads((tmp_path / "objects.json").read_text())["gs://workspace/svpgs/study/budget/slots/train-1.json"])
    assert record["max_run_seconds"] == 28800
    refused = subprocess.run(["bash", str(launcher), "fit"], env={**environment, "MAX_RUN_HOURS": "2.5", "BUDGET_SLOT": "train-3"}, capture_output=True, text=True)
    assert refused.returncode == 2 and "MAX_RUN_HOURS" in refused.stderr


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


_UV = """#!/bin/bash
# uv sync, as far as run_step.sh sees it: the venv with its interpreter and the sv-pgs script, which logs its calls.
mkdir -p "$UV_PROJECT_ENVIRONMENT/bin" "$UV_PROJECT_ENVIRONMENT/lib/python3.12/site-packages"
echo "uv $*" >> "$UV_PROJECT_ENVIRONMENT/../uv-calls"
ln -sfn "{python}" "$UV_PROJECT_ENVIRONMENT/bin/python"
printf '#!/bin/bash\\necho "$*" >> "$(dirname "$0")/../../sv-pgs-calls"\\n' > "$UV_PROJECT_ENVIRONMENT/bin/sv-pgs"
chmod +x "$UV_PROJECT_ENVIRONMENT/bin/sv-pgs"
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
    (ops / "run_config.json").write_text(json.dumps({"run_directory": str(tmp_path / "pipeline")}))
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
        ran = subprocess.run(["bash", str(task)], env=dict(os.environ, BATCH_TASK_INDEX="0"), capture_output=True, text=True, timeout=120)
        assert ran.returncode == 0, ran.stderr
        calls = (run / "sv-pgs-calls").read_text().splitlines()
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
cat > "$UV_PROJECT_ENVIRONMENT/bin/sv-pgs" <<'STUB'
#!/bin/bash
echo "$*" >> "$(dirname "$0")/../../sv-pgs-calls"
[ "$1 $2" != "run-mirror adopt" ] || printf 'partner\\t%s\\n' "$ADOPTED"
if [ "$1" = workspace-run ] && [ -n "${EDIT_TASK:-}" ]; then
  "$(dirname "$0")/python" -c 'import sys; text = open(sys.argv[1]).read(); handle = open(sys.argv[1], "r+"); handle.write(text.replace("set -uo pipefail\\n", "set -uo pipefail\\nexport SVPGS_GPU_GUARD=sync\\n", 1)); handle.close()' "$EDIT_TASK"
fi
STUB
chmod +x "$UV_PROJECT_ENVIRONMENT/bin/sv-pgs"
"""


def _ran_task(tmp_path: Path, script: str, name: str, adopted: str, edit: bool = False) -> tuple[list[str], set[str], int]:
    """The rendered task script run once on a new run disk against its own ops directory, with uv and sv-pgs stubbed:
    sv-pgs's calls, the task's markers and its exit status. ``edit``: its driver rewrites the script as it runs."""
    ops = tmp_path / name / "ops"
    (ops / "source").mkdir(parents=True)
    (ops / "source/uv.lock").write_text("version = 1\n")
    (ops / "source/pyproject.toml").write_text("[project]\nname = 'sv-pgs'\n")
    # A whole run config, so the task's check of the completed run reads it (its run is not completed).
    from tests.test_workspace_pipeline import _filled

    config = json.loads(_filled((Path(__file__).parents[1] / "launcher/workspace/run_config.template.json").read_text()))
    (ops / "run_config.json").write_text(json.dumps(dict(config, run_directory=str(tmp_path / name / "pipeline"))))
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
    ran = subprocess.run(["bash", str(task)], env=dict(os.environ, BATCH_TASK_INDEX="0", ADOPTED=adopted, **edited), capture_output=True, text=True, timeout=120)
    markers = {path.name.split("_task_", 1)[1] for path in (ops / "markers").iterdir()}
    return (run / "sv-pgs-calls").read_text().splitlines(), markers, ran.returncode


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
cat > "$UV_PROJECT_ENVIRONMENT/bin/sv-pgs" <<'STUB'
#!/bin/bash
run="$(dirname "$0")/../.."
echo "$1 $2" >> "$run/sv-pgs-calls"
case "$1 $2" in
  "run-mirror push") count=$(( $(cat "$run/pushes" 2>/dev/null || echo 0) + 1 )); echo "$count" > "$run/pushes"; [ "$count" -gt "$PUSH_FAILS" ] ;;
  "workspace-run "*) exec sleep "$DRIVE_SECONDS" ;;
esac
STUB
chmod +x "$UV_PROJECT_ENVIRONMENT/bin/sv-pgs"
"""


@pytest.mark.skipif(shutil.which("flock") is None or shutil.which("pkill") is None, reason="run_step.sh runs on Linux")
@pytest.mark.parametrize("failures, drive, status", [(100, 60, 3), (2, 6, 0)])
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
    (ops / "run_config.json").write_text(json.dumps({"run_directory": str(tmp_path / "pipeline")}))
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
        ["bash", str(task)], env=dict(os.environ, BATCH_TASK_INDEX="0", PUSH_FAILS=str(failures), DRIVE_SECONDS=str(drive)),
        capture_output=True, text=True, timeout=120,
    )
    took = time.monotonic() - started
    markers = {path.name.split("_task_", 1)[1] for path in (ops / "markers").iterdir()}
    assert ran.returncode == status, ran.stderr
    if status:
        assert {"push-failed-1", "push-failed-2", "push-failed-4", "push-stuck", "exit-push-stuck", "exit-3"} <= markers
        assert "push-failed-3" not in markers and not any(marker.startswith("push-recovered") for marker in markers)
        # The driver was stopped well before its 60 s, and the last push was tried once more.
        assert took < 40
        assert (run / "sv-pgs-calls").read_text().splitlines()[-1] == "run-mirror push"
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
