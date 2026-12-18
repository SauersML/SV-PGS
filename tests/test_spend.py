"""The Batch spend estimate (launcher/workspace/spend.py), with no cloud calls: it lists jobs and their tasks, nothing else."""
import datetime
import re

from launcher.workspace import spend

NOW = datetime.datetime(2026, 10, 20, 20, 0, tzinfo=datetime.timezone.utc)


def _stamp(moment: datetime.datetime) -> str:
    return moment.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _job(name, machine, model, disk_gb, state, *, tasks=1, run_seconds=None, script=None, events=(), environment=None):
    """A job as `gcloud batch jobs list --format=json` shows it: int64 fields as strings, the status's instances."""
    task_spec = {"runnables": [{"script": {"text": script or f"bash /mnt/disks/ops/svpgs/{name}/run_step.sh"}}]}
    if environment:
        task_spec["environment"] = {"variables": environment}
    status = {"state": state, "statusEvents": list(events), "taskGroups": {"group0": {"counts": {state: str(tasks)}, "instances": [{"machineType": machine, "provisioningModel": model}]}}}
    if run_seconds is not None:
        status["runDuration"] = f"{run_seconds}s"
    return {
        "name": f"projects/workspace-project/locations/us-central1/jobs/{name}",
        "createTime": _stamp(NOW - datetime.timedelta(hours=6)),
        "taskGroups": [{"taskCount": str(tasks), "taskSpec": task_spec}],
        "allocationPolicy": {"instances": [{"policy": {
            "machineType": machine, "provisioningModel": model,
            "disks": [{"deviceName": "run", "newDisk": {"type": "pd-balanced", "sizeGb": str(disk_gb)}}],
        }}]},
        "status": status,
    }


def _changed(before, after, moment):
    return {"type": "STATUS_CHANGED", "description": f"Job state is set from {before} to {after} for job projects/p/locations/us-central1/jobs/j.", "eventTime": _stamp(moment)}


def _task_event(state, moment, exit_code=None):
    event = {"type": "STATUS_CHANGED", "description": f"Task state is updated to {state}.", "eventTime": _stamp(moment), "taskState": state}
    if exit_code is not None:
        event["taskExecution"] = {"exitCode": exit_code}
    return event


def _rate(machine, model, disk_gb):
    column = 1 if model == "SPOT" else 0
    return spend.MACHINE_USD_PER_HOUR[machine][column] + spend.DISK_USD_PER_GIB_MONTH["pd-balanced"][column] * disk_gb / spend.HOURS_PER_MONTH


def _study_jobs():
    launched = "bash /mnt/disks/ops/svpgs/{run}/launcher/{slot}/run_step.sh"
    return [
        # A fit arm, preempted once and retried, then finished.
        _job("svpgs-aou-wa1-train-6", "a2-highgpu-2g", "SPOT", 2000, "SUCCEEDED", run_seconds=7200, script=launched.format(run="aou-wa1", slot="train-6"),
             events=[_changed("SCHEDULED", "RUNNING", NOW - datetime.timedelta(hours=4)), _task_event("FAILED", NOW - datetime.timedelta(hours=3), 50001)]),
        # A measurement job running on STANDARD for an hour and a half.
        _job("svpgs-aou-wa2-train-1", "n2d-highmem-96", "STANDARD", 1000, "RUNNING", script=launched.format(run="aou-wa2", slot="train-1"),
             events=[_changed("QUEUED", "SCHEDULED", NOW - datetime.timedelta(hours=3)), _changed("SCHEDULED", "RUNNING", NOW - datetime.timedelta(hours=1.5))]),
        # A store fan-out of 22 chromosome tasks.
        _job("svpgs-aou-wa1-train-5", "n2d-standard-128", "SPOT", 500, "SUCCEEDED", tasks=22, run_seconds=3600, script=launched.format(run="aou-wa1", slot="train-5")),
        # A job still waiting for capacity, and one on a machine without a price.
        _job("svpgs-aou-wa3-train-6", "a2-highgpu-2g", "SPOT", 2000, "QUEUED", script=launched.format(run="aou-wa3", slot="train-6")),
        _job("svpgs-aou-wa3-train-2", "g2-standard-24", "SPOT", 2000, "FAILED", run_seconds=600, script=launched.format(run="aou-wa3", slot="train-2")),
        # The GPU smoke job reads a run's staged source through its OPS variable.
        _job("svpgs-gsmoke-c66695d", "a2-highgpu-2g", "STANDARD", 100, "FAILED", run_seconds=1260, script='bash "$OPS/source/benchmarks/gpu_smoke.sh" task',
             environment={"OPS": "/mnt/disks/ops/svpgs/aou-smoke", "RUN": "/mnt/disks/run", "JOB": "svpgs-gsmoke-c66695d"}),
    ]


def test_each_job_is_priced_by_its_shape_and_time_and_each_run_is_totalled() -> None:
    text = spend.report(_study_jobs(), NOW)
    rows = {line.split()[1]: line for line in text.splitlines()[1:7]}
    fit = rows["svpgs-aou-wa1-train-6"].split()
    assert fit[:9] == ["aou-wa1", "svpgs-aou-wa1-train-6", "train-6", "SUCCEEDED", "a2-highgpu-2g", "SPOT", "1", "2.00", f"{_rate('a2-highgpu-2g', 'SPOT', 2000):.2f}"]
    assert fit[9] == f"{2 * _rate('a2-highgpu-2g', 'SPOT', 2000):.2f}" and "1 preempted" in rows["svpgs-aou-wa1-train-6"]
    measuring = rows["svpgs-aou-wa2-train-1"]
    assert measuring.split()[7] == "1.50" and measuring.split()[9] == f"{1.5 * _rate('n2d-highmem-96', 'STANDARD', 1000):.2f}"
    assert "RUNNING on 1 VM(s)" in measuring
    fan_out = rows["svpgs-aou-wa1-train-5"]
    assert fan_out.split()[6:8] == ["22", "22.00"] and "at most: 22 tasks x the job's time" in fan_out
    assert rows["svpgs-aou-wa3-train-6"].split()[7] == "0.00" and rows["svpgs-aou-wa3-train-2"].split()[8:10] == ["?", "?"]
    smoke = rows["svpgs-gsmoke-c66695d"].split()
    assert smoke[0] == "aou-smoke" and smoke[2] == "-" and smoke[9] == f"{0.35 * _rate('a2-highgpu-2g', 'STANDARD', 100):.2f}"
    totals = {line.split()[0]: line.split()[1:] for line in text.split("\n\n")[1].splitlines()[1:]}
    wa1 = 2 * _rate("a2-highgpu-2g", "SPOT", 2000) + 22 * _rate("n2d-standard-128", "SPOT", 500)
    assert totals["aou-wa1"] == ["2", f"{wa1:.2f}"] and totals["aou-wa3"] == ["2", "0.00"]
    total = wa1 + 1.5 * _rate("n2d-highmem-96", "STANDARD", 1000) + 0.35 * _rate("a2-highgpu-2g", "STANDARD", 100)
    assert totals["all"] == ["runs", "6", f"{total:.2f}"]
    assert f"running now: 1 job(s), ${_rate('n2d-highmem-96', 'STANDARD', 1000):.2f} per hour" in text
    assert f"estimated Batch spend ${total:.2f}" in text
    assert "unpriced, not in the total: svpgs-aou-wa3-train-2" in text
    # Durations only: no clock time of any zone.
    assert not re.search(r"\d\d:\d\d", text)


def test_every_attempt_of_a_job_whose_machines_were_taken_away_counts() -> None:
    """Three hours, the machine taken away, an hour in the queue, and running again for half an hour; then the same job once it has ended."""
    def hours(*parts):
        return NOW - datetime.timedelta(hours=sum(parts))

    events = [_changed("SCHEDULED", "RUNNING", hours(4.5)), _task_event("FAILED", hours(1.5), 50001), _changed("RUNNING", "QUEUED", hours(1.5)), _changed("SCHEDULED", "RUNNING", hours(0.5))]
    assert spend.job_hours(_job("j", "c3d-highmem-30", "SPOT", 2000, "RUNNING", events=events), NOW) == (3.5, "")
    # Batch's own sum counts where it is more, and what it left out of it never lowers the cost.
    assert spend.job_hours(_job("j", "c3d-highmem-30", "SPOT", 2000, "RUNNING", run_seconds=4 * 3600, events=events), NOW)[0] == 4.0
    ended = [*events, _changed("RUNNING", "FAILED", hours(0.25))]
    assert spend.job_hours(_job("j", "c3d-highmem-30", "SPOT", 2000, "FAILED", run_seconds=900, events=ended), NOW)[0] == 3.25
