"""The round launcher (launcher/workspace/round.py) on fixture specs, against a fixture git repository and a fake
gcloud over a local directory, never a cloud account: the plan of an 11-trait round and the most
it can cost, which steps each run takes from its base and why the others are its job's, each arm's warm or cold start
and why, that a dry run changes nothing, that --execute stages once and checks it, copies a step's record last and submits each job with the round's
settings, the shapes (one GPU by default, canaries), the finish by the later arm's job and its CPU merge (--follow), and a job built from a round's staging that checks its copy of the
source."""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

import pytest

from launcher.workspace import budget_guard
from launcher.workspace import round as planner
from sv_pgs import workspace_pipeline
from tests.test_study_budget import _UV, _fake_cloud

LAUNCHER = Path(__file__).resolve().parents[1] / "launcher/workspace"
TRAITS = [("ldl_cholesterol", "l"), ("egfr_ckd_epi_2021", "e"), ("hypertension", "h"), ("asthma", "a"), ("type2_diabetes", "t"),
          ("gout", "g"), ("copd", "o"), ("coronary_artery_disease", "c"), ("hypothyroidism", "y"), ("psoriasis", "s"), ("cataract", "k")]
BUCKET = "ops-bucket"

FAKE_GCLOUD = r'''
import json, os, shutil, sys, time
from pathlib import Path
root = Path(os.environ["FAKE_GCS"])
args = sys.argv[1:]
with (root / "calls.log").open("a") as log:
    log.write(" ".join(args) + "\n")
def local(url):
    return root / "gcs" / url[len("gs://"):] if url.startswith("gs://") else Path(url)
def files(path):
    return sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else []
def show(path):
    return "gs://" + path.relative_to(root / "gcs").as_posix()
def absent(what="The following URLs matched no objects or files"):
    sys.exit(f"ERROR: (gcloud.{'.'.join(args[:2])}) {what}")
# Each object's generation, as Cloud Storage keeps it: one written outside this gcloud is at generation 1.
generations = root / "generations.json"
def generation(path):
    return json.loads(generations.read_text()).get(str(path), 1) if generations.is_file() and path.is_file() else (1 if path.is_file() else 0)
def written(path):
    known = json.loads(generations.read_text()) if generations.is_file() else {}
    known[str(path)] = max(known.values(), default=1) + 1
    generations.write_text(json.dumps(known))
def matches(path):
    wanted = [value.split("=", 1)[1] for value in args if value.startswith("--if-generation-match=")]
    if wanted and int(wanted[0]) != generation(path):
        sys.exit("ERROR: (gcloud.storage) HTTPError 412: At least one of the pre-conditions you specified did not hold.")
if os.environ.get("FAKE_GCLOUD_DOWN"):
    sys.exit("ERROR: (gcloud) There was a problem refreshing your current auth tokens: ('Failed to retrieve http://metadata.google.internal/token from the Google Compute Engine metadata service. Status: 404 Response: Not Found')")
if args[:2] == ["storage", "cat"]:
    paths = [local(url) for url in args if url.startswith("gs://")]
    if not all(path.is_file() for path in paths):
        absent()
    if "-r" in args:
        first, last = args[args.index("-r") + 1].split("-")
        sys.stdout.buffer.write(paths[0].read_bytes()[int(first):int(last) + 1])
    else:
        sys.stdout.write("".join(path.read_text() for path in paths))
elif args[:3] == ["storage", "objects", "describe"]:
    path = local(args[3])
    if not path.is_file():
        absent(f"{args[3]} not found: 404.")
    print(json.dumps({"name": args[3], "generation": str(generation(path)), "size": path.stat().st_size}))
elif args[:2] == ["storage", "ls"]:
    url = args[-1]
    path = local(url)
    if "-l" in args:
        listed = files(path) if url.endswith("/") and "-r" in args else [path] if path.is_file() else []
        if not listed:
            absent("One or more URLs matched no objects.")
        for item in listed:
            written = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(item.stat().st_mtime))
            print(f"{item.stat().st_size:>10}  {written}  {show(item)}")
        print(f"TOTAL: {len(listed)} objects")
    elif "*" in url:
        matched = sorted(item for item in (root / "gcs").glob(url[len("gs://"):]) if item.is_file())
        if not matched:
            absent("One or more URLs matched no objects.")
        for item in matched:
            print(show(item))
    else:
        if not path.is_dir() or not any(path.iterdir()):
            absent("One or more URLs matched no objects.")
        for item in sorted(path.iterdir()):
            print(show(item) + ("/" if item.is_dir() else ""))
elif args[:2] == ["storage", "cp"] and "-r" in args:
    # A directory into a destination ending in "/" lands under its own name, as gcloud storage cp -r does.
    source, target = [value for value in args[2:] if not value.startswith("-")]
    assert target.endswith("/"), target
    into = local(target.rstrip("/")) / local(source).name
    if not files(local(source)):
        sys.exit(1)
    for item in files(local(source)):
        (into / item.relative_to(local(source))).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item, into / item.relative_to(local(source)))
elif args[:2] == ["storage", "cp"]:
    source, target = [local(value) for value in args[2:] if not value.startswith("-")]
    if not source.is_file():
        absent()
    matches(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    written(target)
    if os.environ.get("FAKE_GCLOUD_TWICE"):
        # The write arrived, was sent again, and the second was refused.
        matches(target)
elif args[:3] == ["batch", "jobs", "describe"]:
    # A job's file holds its state, of a job that ran an hour, or its whole record as JSON.
    state = root / "jobs" / args[3]
    if not state.is_file():
        absent(f"Could not fetch resource: Resource 'jobs/{args[3]}' was not found.")
    text = state.read_text().strip()
    record = json.loads(text) if text.startswith("{") else {
        "status": {"state": text, "runDuration": "3600s"}, "createTime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "taskGroups": [{"taskCount": "1"}],
        "allocationPolicy": {"instances": [{"policy": {"machineType": "a2-highgpu-1g", "provisioningModel": "SPOT"}}]},
    }
    print(json.dumps(record) if "--format=json" in args else record["status"]["state"])
elif args[:3] == ["batch", "jobs", "list"]:
    print("[]")
elif args[:3] == ["batch", "tasks", "list"]:
    tasks = root / "jobs" / (next(value.split("=", 1)[1] for value in args if value.startswith("--job=")) + ".tasks")
    print(tasks.read_text() if tasks.is_file() else "[]")
else:
    sys.exit(f"unexpected gcloud {args}")
'''
FAKE_SUBMIT = """#!/bin/bash
python3 -c 'import json, os, sys; print(json.dumps({name: os.environ.get(name, "") for name in sys.argv[1:]}))' \
  RUN_ID BUDGET_SLOT THROUGH STAGED_SOURCE BASE_RUN FIT_ARMS PARTNER_RUN MACHINE_TYPE GPU_TYPE GPU_COUNT PROVISIONING_MODEL \
  MAX_RETRIES RUN_DISK_TYPE RUN_DISK_GB SHARED_RUNTIME UV_EXTRAS MAX_RUN_HOURS PROJECT_ID >> "$FAKE_GCS/submitted.jsonl"
echo "$1" >> "$FAKE_GCS/commands.log"
"""
VERSIONS = {"samples": 1, "store": 2, "phenotypes of diseases": 1, "phenotypes of traits": 4, "cohort": 3, "measurement": 1, "direct_sv": 1, "fit": 1}
"""The versions of what each step writes by the commit's source."""


def _repository(root: Path) -> tuple[Path, str]:
    """A git repository standing in for the study's: the files round.py reads of a commit."""
    files = {
        "sv_pgs/artifact.py": 'MODEL_FORMAT = "svpgs-model v3"\n',
        "sv_pgs/workspace_pipeline.py": f"STEP_VERSIONS = {{\n    {str(VERSIONS)[1:-1]},\n}}\n",
        "launcher/workspace/submit.sh": "exit 1\n",
        "uv.lock": "version = 1\n",
        "pyproject.toml": "[project]\nname = 'sv-pgs'\n",
    }
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    identity = ["-c", "user.name=fixture", "-c", "user.email=fixture@example.test"]
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), *identity, "commit", "-q", "-m", "fixture"], check=True)
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    return root, commit


def _spec(commit: str, count: int = 11, **changes) -> dict:
    spec = {
        "round": "r7", "source_commit": commit,
        "traits": [{"name": name, "code": code, "base_run": f"aou-w{code}5"} for name, code in TRAITS[:count]],
        "machine_type": "a2-highgpu-2g", "gpu_type": "nvidia-tesla-a100", "gpu_count": 2,
        "spend_cap_usd": 100,
    }
    spec.update(changes)
    return spec


def _ledger(fake: Path, jobs=(), cap_usd: float = 3000) -> None:
    """The study's ledger, with an entry reserved for each (name, dollars, seconds ago) of ``jobs``."""
    path = fake / "gcs" / BUCKET / "svpgs" / budget_guard.LEDGER
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"cap_usd": cap_usd, "before_usd": 0, "opened_at": 0, "jobs": {
        name: {"most_usd": usd, "reserved_at": time.time() - ago} for name, usd, ago in jobs}}))


def _bucket(tmp_path: Path, repository: Path, codes: str, **versions) -> Path:
    """The ops bucket's base runs, one per trait code: each run's config, its staged source (the repository's tree) and
    env.tar, and every step before the fit completed in its mirror, its record naming the commit's versions but for
    ``versions`` (None: finished before steps had versions)."""
    runs = tmp_path / "fake/gcs" / BUCKET / "svpgs"
    _ledger(tmp_path / "fake")
    for code in codes:
        run = runs / f"aou-w{code}5"
        name = next(name for name, letter in TRAITS if letter == code)
        config = {"marker_directory": f"/mnt/disks/ops/svpgs/aou-w{code}5/markers", "diseases": [name], "traits": [], "seed": 7,
                  "chromosomes": ["chr1"], "panel": {"primary_fold": 0, "weights": {name: 1.0}}}
        run.mkdir(parents=True)
        (run / "run_config.json").write_text(json.dumps(config))
        subprocess.run(["git", "-C", str(repository), "archive", "-o", str(run / "source.tar"), "HEAD"], check=True)
        (run / "source").mkdir()
        with tarfile.open(run / "source.tar") as archive:
            archive.extractall(run / "source")
        (run / "source.tar").unlink()
        (run / "env.tar").write_bytes(b"environment" * 100)
        for step in planner.PREPARED:
            (run / "run" / step / "part").mkdir(parents=True)
            (run / "run" / step / "part/data.bin").write_bytes(step.encode() * 10)
            (run / "run" / step / planner.COMPLETE).write_text(json.dumps({
                "key": f"{step}-key", **({} if versions.get(step, 0) is None else {"versions": {"phenotypes of diseases" if step == "phenotypes" else step: versions.get(step, VERSIONS.get(step, 1))}}),
            }))
    return tmp_path / "fake"


@pytest.fixture
def cloud(tmp_path, monkeypatch):
    """The fake gcloud on PATH and the workspace's settings in the environment."""
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "gcloud").write_text(f"#!{sys.executable}\n{FAKE_GCLOUD}")
    (tools / "gcloud").chmod(0o755)
    (tools / "submit.sh").write_text(FAKE_SUBMIT)
    (tmp_path / "fake").mkdir()
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_GCS", str(tmp_path / "fake"))
    for name in planner.WORKSPACE_ENVIRONMENT:
        monkeypatch.setenv(name, BUCKET if name == "OPS_BUCKET" else "x")
    return tools


def _calls(fake: Path) -> list[str]:
    return (fake / "calls.log").read_text().splitlines() if (fake / "calls.log").exists() else []


def test_round_py_runs_on_the_workspace_python_and_knows_the_pipeline_s_steps() -> None:
    """Standard library and Python 3.8 syntax (the workspace app's python3), and the steps, arms and upstream links of
    the pipeline it plans."""
    source = (LAUNCHER / "round.py").read_text(encoding="utf-8")
    ast.parse(source, feature_version=(3, 8))
    imported = {alias.name.split(".")[0] for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module.split(".")[0] for node in ast.walk(ast.parse(source)) if isinstance(node, ast.ImportFrom) and node.module}
    assert imported <= set(sys.stdlib_module_names) | {"launcher", "budget_guard", "spend", "__future__"}
    assert planner.ARMS == workspace_pipeline.ARMS
    upstream = {step.name: step.upstream for step in workspace_pipeline._STEPS}
    assert {step: tuple(upstream[step]) for step in planner.STEPS} == planner.UPSTREAM and planner.STEPS == workspace_pipeline.STEP_NAMES
    assert planner.PREPARED == workspace_pipeline.STEP_NAMES[:workspace_pipeline.STEP_NAMES.index("fit")]
    assert set(planner.CONFIG_OVERRIDES) <= {field.name for field in dataclasses.fields(workspace_pipeline.WorkspaceConfig)}
    assert {"BASE_RUN", "STAGED_SOURCE", "SHARED_RUNTIME", "RUN_DISK_TYPE", "FIT_ARMS", "PARTNER_RUN"} <= {
        word for line in (LAUNCHER / "submit.sh").read_text().splitlines() for word in line.split() if word.isupper()
    }


def test_a_spec_takes_the_round_s_defaults_and_refuses_what_would_move_a_key_or_misplace_a_job(tmp_path) -> None:
    spec = planner.read_spec(_spec("abc1234"))
    assert (spec["max_retries"], spec["run_disk_type"], spec["run_disk_gb"], spec["provisioning_model"]) == (1, "local-ssd", 1500, "SPOT")
    assert spec["arms"] == list(planner.ARMS) and spec["env_from"] == "aou-wl5"
    assert planner.read_spec(_spec("abc1234", provisioning_model="STANDARD"))["max_retries"] == 0
    # The fit's shape: one A100 where the spec names none of it, a named A2's GPUs from its
    # name; canaries by a trait's code or name.
    unshaped = {key: value for key, value in _spec("abc1234").items() if key not in planner.SHAPE_KEYS}
    assert {key: planner.read_spec(unshaped)[key] for key in planner.SHAPE_KEYS} == planner.ONE_GPU
    named = planner.read_spec(dict(unshaped, machine_type="a2-ultragpu-1g"))
    assert (named["gpu_count"], named["gpu_type"]) == (1, "nvidia-a100-80gb")
    assert planner.read_spec(dict(unshaped, canaries=["ldl_cholesterol:snv_indel", "l:with_sv"]))["canaries"] == ["l:snv_indel", "l:with_sv"]
    # Warm starts by default, each trait from its base run unless it names its own warm_from runs; none where the spec
    # turns them off or names warm_start_models itself. The spec's own trait entries are left as they were.
    raw = _spec("abc1234", count=2)
    raw["traits"][1]["warm_from"] = ["aou-we6", "aou-we5"]
    spec = planner.read_spec(raw)
    assert spec["warm_start"] is True and [trait["warm_from"] for trait in spec["traits"]] == [["aou-wl5"], ["aou-we6", "aou-we5"]]
    assert "warm_from" not in raw["traits"][0]
    assert planner.warm_patterns(spec["traits"][1]) == [f"/mnt/disks/ops/svpgs/{run}/run/fit*/models/{{arm}}/{{trait}}" for run in ("aou-we6", "aou-we5")]
    assert all(trait["warm_from"] == [] for trait in planner.read_spec(_spec("abc1234", warm_start=False))["traits"])
    assert all(trait["warm_from"] == [] for trait in planner.read_spec(_spec("abc1234", config={"warm_start_models": ["/x/{arm}/{trait}"]}))["traits"])
    for changes, message in (
        ({"warm_start": False}, "warm_start is false"), ({"config": {"warm_start_models": []}}, "config sets warm_start_models"),
        ({"warm_start": True, "warm_from_value": ["aou-wl1", "aou-wl1"]}, "each once"), ({"warm_start": True, "warm_from_value": ["Bad"]}, "warm_from"),
    ):
        raw = _spec("abc1234", count=1, **{key: value for key, value in changes.items() if key != "warm_from_value"})
        raw["traits"][0]["warm_from"] = changes.get("warm_from_value", ["aou-wl1"])
        with pytest.raises(planner.RoundError, match=message):
            planner.read_spec(raw)
    with pytest.raises(planner.RoundError, match="true .* or false"):
        planner.read_spec(_spec("abc1234", warm_start="yes"))
    for changes, message in (
        ({"config": {"seed": 3}}, "moves a reused step's key"), ({"run_disk_gb": 1000}, "multiple of 375"),
        ({"traits": [{"name": "asthma", "code": "a", "base_run": "x", "run_disk_gb": 1000}]}, "aou-r7-a1's local-ssd run_disk_gb"),
        ({"traits": [{"name": "asthma", "code": "a"}]}, "base_run"), ({"traits": []}, "traits is a list"), ({"wanted": 1}, "unknown keys"), ({"arms": ["with_sv", "with_sv"]}, "arms"),
        ({"traits": [{"name": "asthma", "code": "a", "base_run": "x"}, {"name": "gout", "code": "a", "base_run": "y"}]}, "code is its own"),
        ({"canaries": ["af:snv_indel"]}, "a canary is TRAIT:ARM"), ({"canaries": ["l:snv_indel", "ldl_cholesterol:snv_indel"]}, "once"),
        ({"through": "fit"}, "report or export"), ({"spend_cap_usd": None}, "spend_cap_usd is the round's cost"),
    ):
        with pytest.raises(planner.RoundError, match=message):
            planner.read_spec(_spec("abc1234", **changes))


def test_the_eleven_trait_round_and_the_most_it_can_cost(tmp_path, capsys) -> None:
    """Offline (no bucket read): 22 runs and jobs and a finish per trait, every job with the round's settings."""
    repository, commit = _repository(tmp_path / "repo")
    (tmp_path / "round.json").write_text(json.dumps(_spec(commit)))
    plan = planner.build(planner.read_spec(_spec(commit)), None, repository)
    assert len(plan.runs) == len(plan.jobs) == 22 and len(plan.finishes) == 11
    for entry, (run_id, trait, arm) in zip(plan.jobs, planner.runs_of(planner.read_spec(_spec(commit)))):
        assert entry["environment"]["RUN_ID"] == run_id == f"aou-r7-{trait['code']}{planner.ARM_DIGITS[arm]}"
        assert {key: entry["environment"][key] for key in ("SHARED_RUNTIME", "RUN_DISK_TYPE", "RUN_DISK_GB", "MAX_RETRIES", "PROVISIONING_MODEL",
                                                           "STAGED_SOURCE", "FIT_ARMS", "BUDGET_SLOT", "MAX_RUN_HOURS")} == {
            "SHARED_RUNTIME": "1", "RUN_DISK_TYPE": "local-ssd", "RUN_DISK_GB": "1500", "MAX_RETRIES": "1", "PROVISIONING_MODEL": "SPOT",
            "STAGED_SOURCE": "_rounds/r7", "FIT_ARMS": arm, "BUDGET_SLOT": "train-1", "MAX_RUN_HOURS": "8"}
    assert planner.main([str(tmp_path / "round.json"), "--offline", "--repository", str(repository)]) == 0
    shown = capsys.readouterr().out
    assert "offline: the bucket was not read" in shown and "dry run: nothing was changed" in shown and "svpgs-aou-r7-l1-train-1" in shown
    # 2 attempts x (8 h + 1 h to start) of 22 a2-highgpu-2g on Spot ($4.40802/h) with 1500 GiB of local SSD ($0.0433 per
    # GiB and 730 h), and of 11 n2d-standard-16 on Spot ($0.327008/h) with 200 GB of pd-balanced ($0.10).
    most = 2 * 9 * (22 * (4.40802 + 0.0433 * 1500 / 730) + 11 * (0.327008 + 0.10 * 200 / 730))
    assert f"can cost at most ${most:.2f}, each taking 2 attempts of 8 h and 1 h to start" in shown
    assert "once the round has cost $100.00 (spend_cap_usd)" in shown


def test_a_trait_with_its_own_shape_gets_its_own_machine_and_price(tmp_path) -> None:
    repository, commit = _repository(tmp_path / "repo")
    # Codes too big for one A100-40.
    traits = _spec(commit)["traits"]
    traits[0].update(machine_type="a2-ultragpu-1g", gpu_type="nvidia-a100-80gb", gpu_count=1, run_disk_type="pd-balanced", run_disk_gb=500)
    plan = planner.build(planner.read_spec(_spec(commit, traits=traits)), None, repository)
    assert plan.jobs[0]["environment"]["MACHINE_TYPE"] == "a2-ultragpu-1g" and plan.jobs[0]["rate"] == pytest.approx(3.038823 + 0.1 * 500 / 730)
    assert plan.jobs[2]["environment"]["MACHINE_TYPE"] == "a2-highgpu-2g"


def test_two_canaries_on_one_gpu_the_other_arms_on_two(tmp_path) -> None:
    """One A100 is the round's shape, but no arm has run there: the canaries take it, every other arm the live rounds'
    a2-highgpu-2g, and the plan says so; with no canaries every arm is on one GPU, with a warning."""
    repository, commit = _repository(tmp_path / "repo")
    unshaped = {key: value for key, value in _spec(commit).items() if key not in planner.SHAPE_KEYS}
    plan = planner.build(planner.read_spec(dict(unshaped, canaries=["l:snv_indel", "l:with_sv"])), None, repository)
    shapes = [(entry["environment"]["MACHINE_TYPE"], entry["environment"]["GPU_COUNT"]) for entry in plan.jobs]
    assert shapes[:2] == [("a2-highgpu-1g", "1")] * 2 and set(shapes[2:]) == {("a2-highgpu-2g", "2")}
    shown = planner.render(plan)
    assert "canaries: 2 of 22 arms on a2-highgpu-1g (l:snv_indel, l:with_sv), the others on a2-highgpu-2g" in shown
    assert "jobs: a2-highgpu-2g x2" in shown and shown.count("shape: a2-highgpu-1g x1") == 2
    plan = planner.build(planner.read_spec(unshaped), None, repository)
    assert {entry["environment"]["MACHINE_TYPE"] for entry in plan.jobs} == {"a2-highgpu-1g"}
    assert any(state == "warn" and "name two canaries first" in text for state, text in plan.checks)


def test_the_later_arm_finishes_the_run_and_a_cpu_merge_is_the_fallback(tmp_path, cloud) -> None:
    """Each arm's job scores its own arm and names the other's run, the later finishes the run on its VM, and --follow
    submits a CPU merge job only where both jobs have ended, neither run holds the report and each holds its arm's
    handoff."""
    repository, commit = _repository(tmp_path / "repo")
    plan = planner.build(planner.read_spec(_spec(commit)), None, repository)
    assert [entry["environment"]["PARTNER_RUN"] for entry in plan.jobs[:2]] == ["aou-r7-l2", "aou-r7-l1"]
    fallback = plan.finishes[0]
    assert fallback["command"] == "merge" and fallback["environment"]["MACHINE_TYPE"] == "n2d-standard-16" and fallback["environment"]["PARTNER_RUN"] == "aou-r7-l2"
    assert "GPU_TYPE" not in fallback["environment"] and fallback["environment"]["UV_EXTRAS"] == ""
    # --follow against the fake bucket and jobs.
    fake = _bucket(tmp_path, repository, "l")
    plan = planner.build(planner.read_spec(_spec(commit, count=1)), planner.Gcloud(BUCKET, True), repository)
    (fake / "jobs").mkdir()
    (fake / "jobs/svpgs-aou-r7-l1-train-1").write_text("SUCCEEDED")
    (fake / "jobs/svpgs-aou-r7-l2-train-1").write_text("RUNNING")
    assert planner.follow(plan, planner.Gcloud(BUCKET, True), cloud, "p", "r")[0][1]["svpgs-aou-r7-l2-train-1"] == "RUNNING"
    (fake / "jobs/svpgs-aou-r7-l2-train-1").write_text("FAILED")
    svpgs = fake / "gcs" / BUCKET / "svpgs"
    (svpgs / "aou-r7-l1/run/effects.partial/batches/a1").mkdir(parents=True)
    (svpgs / "aou-r7-l1/run/effects.partial/batches/a1/handoff.json").write_text("{}")
    # aou-r7-l2's job failed without its arm's parts: the merge cannot run, and the follower says so and stops waiting.
    follower = planner.Follower(plan, planner.Gcloud(BUCKET, True), cloud, "p", "r")
    assert planner.follow(plan, planner.Gcloud(BUCKET, True), cloud, "p", "r", follower) == []
    assert "aou-r7-l2 no handoff" in follower.ended["svpgs-aou-r7-l1-train-2"][1]
    (svpgs / "aou-r7-l2/run/effects.partial/batches/b2").mkdir(parents=True)
    (svpgs / "aou-r7-l2/run/effects.partial/batches/b2/handoff.json").write_text("{}")
    (svpgs / "aou-r7-l2/run/report").mkdir(parents=True)
    (svpgs / "aou-r7-l2/run/report/_COMPLETE.json").write_text("{}")
    assert planner.follow(plan, planner.Gcloud(BUCKET, True), cloud, "p", "r") == [] and not (fake / "submitted.jsonl").exists()
    (svpgs / "aou-r7-l2/run/report/_COMPLETE.json").unlink()
    assert planner.follow(plan, planner.Gcloud(BUCKET, False), cloud, "p", "r")[0][1]["svpgs-aou-r7-l1-train-1"].endswith("--execute submits it")
    assert planner.follow(plan, planner.Gcloud(BUCKET, True), cloud, "p", "r") == []
    (submitted,) = [json.loads(line) for line in (fake / "submitted.jsonl").read_text().splitlines()]
    assert (submitted["RUN_ID"], submitted["PARTNER_RUN"], submitted["MACHINE_TYPE"]) == ("aou-r7-l1", "aou-r7-l2", "n2d-standard-16")
    assert (fake / "commands.log").read_text().split() == ["merge"]
    # The follower recorded the merge it submitted: while Batch does not show it yet, nothing is submitted again.
    chain = svpgs / "_rounds/r7/follow/chains/svpgs-aou-r7-l1-train-2.json"
    assert [job["name"] for job in json.loads(chain.read_text())["jobs"]] == ["svpgs-aou-r7-l1-train-2"]
    assert planner.follow(plan, planner.Gcloud(BUCKET, True), cloud, "p", "r") == []
    assert len((fake / "submitted.jsonl").read_text().splitlines()) == 1
    chain.unlink()
    # The run that got further is the merge's RUN_ID: aou-r7-l2 adopted l1's parts and pushed both
    # arms' handoffs before its finish failed, so the merge finishes in it, not in l1.
    (svpgs / "aou-r7-l2/run/effects.partial/batches/c3").mkdir(parents=True)
    (svpgs / "aou-r7-l2/run/effects.partial/batches/c3/handoff.json").write_text("{}")
    assert planner.follow(plan, planner.Gcloud(BUCKET, True), cloud, "p", "r") == []
    submitted = json.loads((fake / "submitted.jsonl").read_text().splitlines()[-1])
    assert (submitted["RUN_ID"], submitted["PARTNER_RUN"], submitted["BUDGET_SLOT"]) == ("aou-r7-l2", "aou-r7-l1", "train-2")
    # Once a merge job of either run exists, nothing more is submitted.
    (fake / "jobs/svpgs-aou-r7-l2-train-2").write_text("RUNNING")
    assert planner.follow(plan, planner.Gcloud(BUCKET, True), cloud, "p", "r") == []
    assert len((fake / "submitted.jsonl").read_text().splitlines()) == 2


def test_a_round_the_study_cannot_pay_for_is_refused_before_anything_changes(tmp_path, cloud) -> None:
    repository, commit = _repository(tmp_path / "repo")
    fake = _bucket(tmp_path, repository, "l")
    fits = 2 * 2 * 9 * (4.40802 + 0.0433 * 1500 / 730)
    merge = 2 * 9 * (0.327008 + 0.10 * 200 / 730)
    # Another run's jobs hold the rest: one dollar too little, then one dollar over.
    for other, missing in ((2250 - fits - merge + 1, True), (2250 - fits - merge - 1, False)):
        _ledger(fake, [("svpgs-aou-r6-l1-train-1", other, 0)])
        plan = planner.build(planner.read_spec(_spec(commit, count=1)), planner.Gcloud(BUCKET, True), repository)
        ((state, text),) = [check for check in plan.checks if check[1].startswith("the study's money")]
        assert state == ("FAIL" if missing else "ok") and f"${other:.2f} reserved for 1 jobs" in text and f"can cost at most ${fits + merge:.2f}" in text
        if missing:
            # Half of it, one attempt a job in place of two, is well within what is left.
            assert text.endswith("What fits: every trait at 1 attempt(s) a job (max_retries 0)")
            with pytest.raises(planner.RoundError, match="more than is left"):
                planner.execute(plan, planner.Gcloud(BUCKET, True), cloud)
            assert not (fake / "submitted.jsonl").exists() and not (fake / "gcs" / BUCKET / "svpgs/_rounds").exists()
    # The round's own jobs, once in the ledger, are not counted twice (--follow plans the round again).
    _ledger(fake, [("svpgs-aou-r7-l1-train-1", fits / 2, 0), ("svpgs-aou-r7-l2-train-1", fits / 2, 0)])
    plan = planner.build(planner.read_spec(_spec(commit, count=1)), planner.Gcloud(BUCKET, True), repository)
    assert any(f"not yet in the ledger can cost at most ${merge:.2f}" in text for _state, text in plan.checks)
    (fake / "gcs" / BUCKET / "svpgs" / budget_guard.LEDGER).unlink()
    with pytest.raises(budget_guard.BudgetError, match="nothing is started"):
        planner.build(planner.read_spec(_spec(commit, count=1)), planner.Gcloud(BUCKET, True), repository)


def test_a_round_that_costs_too_much_is_told_what_fits() -> None:
    # $1,100 at 4 attempts a job: 6 traits are $600, 2 attempts $550 and 3 attempts $825.
    assert planner.fitting([100.0] * 11, 600, 3) == "What fits: the first 6 of its 11 traits or every trait at 2 attempt(s) a job (max_retries 1)"
    # A first trait already reserved costs nothing more; the second alone is over.
    assert planner.fitting([0.0, 700.0], 600, 0) == "What fits: the first 1 of its 2 traits"
    assert planner.fitting([300.0, 200.0], 90, 1) == "Its cheapest trait alone, at one attempt a job, can cost $100.00"


def test_a_dry_run_takes_every_step_from_the_base_and_changes_nothing(tmp_path, cloud, capsys) -> None:
    repository, commit = _repository(tmp_path / "repo")
    fake = _bucket(tmp_path, repository, "le")
    (tmp_path / "round.json").write_text(json.dumps(_spec(commit, count=2)))
    assert planner.main([str(tmp_path / "round.json"), "--repository", str(repository)]) == 0
    shown = capsys.readouterr().out
    assert "[FAIL]" not in shown and "--execute stages, writes and submits" in shown
    assert shown.count("kept: samples store phenotypes cohort measurement direct_sv; remade: -") == 4 and "BASE_RUN=aou-wl5" in shown
    calls = _calls(fake)
    # Reads only: nothing copied, nothing submitted.
    assert calls and not [call for call in calls if call.startswith(("batch jobs submit", "storage cp"))]
    assert not (fake / "submitted.jsonl").exists()
    plan = planner.build(planner.read_spec(_spec(commit, count=2)), planner.Gcloud(BUCKET, False), repository)
    config = plan.runs[0]["config"]
    assert config["marker_directory"] == "/mnt/disks/ops/svpgs/aou-r7-l1/markers"
    assert config["diseases"] == ["ldl_cholesterol"] and config["seed"] == 7
    # The base runs hold no saved model: every arm starts cold, and the plan says so.
    assert config["warm_start_models"] == ["/mnt/disks/ops/svpgs/aou-wl5/run/fit*/models/{arm}/{trait}"]
    assert ("warn", "warm starts: 0 of 4 arms start from an earlier model, 4 cold (each named under its run)") in plan.checks
    with pytest.raises(RuntimeError, match="outside --execute"):
        planner.Gcloud(BUCKET, False).copy("a", "b")


def _arrays(path: Path, scale: float, count: int = 100_000) -> None:
    """A saved model's arrays.npz as artifact.save_model writes it, its coefficients of mean |b| ``scale``."""
    signs = np.where(np.arange(count) % 2 == 0, 1.0, -1.0)
    np.savez(path, **{"noise_variance": np.ones(count), "scoring/0/store_rows": np.arange(count), "scoring/0/coefficients": scale * signs,
                      "scoring/0/alpha": np.zeros(count)})


def test_each_arm_starts_from_its_own_earlier_model_and_the_plan_names_each_start(tmp_path, cloud) -> None:
    """warm_start_models by default: a run's config names its trait's warm_from runs' saved models, the same patterns
    for both arms so their fit keys agree, and the plan reads the bucket for each arm's start: warm from a mean-field
    model on the store the run keeps, cold where its runs hold none (and why), and a trait whose two arms would start
    unlike fails the plan (the study's rule: both cold, or each from its own arm)."""
    repository, commit = _repository(tmp_path / "repo")
    fake = _bucket(tmp_path, repository, "le")
    svpgs = fake / "gcs" / BUCKET / "svpgs"
    # A live pair before its merge: aou-wl5 holds with_sv's model in its fit partial and aou-wl1 snv_indel's, on a copy
    # of the same store.
    shutil.copytree(svpgs / "aou-wl5/run/store", svpgs / "aou-wl1/run/store")

    def save(run: str, directory: str, arm: str, laws=("product_mixture",), accepted: bool = True, model_format: str = "svpgs-model v3",
             scale: float = 1e-3) -> Path:
        folder = svpgs / run / "run" / directory / "models" / arm / "ldl_cholesterol"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "model.json").write_text(json.dumps({"format": model_format, "draw_laws": list(laws), "acceptance": {"accepted": accepted}, "provenance": {}}))
        _arrays(folder / "arrays.npz", scale)
        return folder

    save("aou-wl5", "fit.partial", "with_sv")
    save("aou-wl1", "fit.partial", "snv_indel", accepted=False)
    raw = _spec(commit, count=2)
    raw["traits"][0]["warm_from"] = ["aou-wl5", "aou-wl1"]
    raw["traits"][1]["warm_from"] = []

    def plan_of():
        return planner.build(planner.read_spec(raw), planner.Gcloud(BUCKET, False), repository)

    plan = plan_of()
    patterns = [f"/mnt/disks/ops/svpgs/{run}/run/fit*/models/{{arm}}/{{trait}}" for run in ("aou-wl5", "aou-wl1")]
    assert [run["config"].get("warm_start_models") for run in plan.runs] == [patterns, patterns, None, None]
    assert plan.runs[0]["start"] == ("warm", "svpgs/aou-wl1/run/fit.partial/models/snv_indel/ldl_cholesterol (a fit not accepted)")
    assert plan.runs[1]["start"] == ("warm", "svpgs/aou-wl5/run/fit.partial/models/with_sv/ldl_cholesterol (an accepted fit)")
    assert plan.runs[3]["start"] == ("cold", "no warm_from run named")
    assert not [text for state, text in plan.checks if state == "FAIL"]
    assert ("warn", "warm starts: 2 of 4 arms start from an earlier model, 2 cold (each named under its run)") in plan.checks
    shown = planner.render(plan)
    assert "warm snv_indel ldl_cholesterol: svpgs/aou-wl1/run/fit.partial/models/snv_indel/ldl_cholesterol (a fit not accepted)" in shown
    assert "cold with_sv egfr_ckd_epi_2021: no warm_from run named" in shown
    # One arm's model on another store, or not a mean-field model: that arm is cold, and the trait's arms would start
    # unlike, which fails the plan.
    (svpgs / "aou-wl1/run/store" / planner.COMPLETE).write_text(json.dumps({"key": "another-store"}))
    plan = plan_of()
    assert plan.runs[0]["start"] == ("cold", "no saved model in aou-wl5; aou-wl1's store is not the one this run keeps")
    assert [text for state, text in plan.checks if state == "FAIL"] == [
        "warm starts: each trait's arms start alike, but not ldl_cholesterol: name the run holding the cold arm's model in its warm_from, or [] for both cold"]
    (svpgs / "aou-wl1/run/store" / planner.COMPLETE).write_text(json.dumps({"key": "store-key"}))
    save("aou-wl1", "fit.partial", "snv_indel", laws=("gaussian",))
    assert plan_of().runs[0]["start"][1].endswith("aou-wl1/run/fit.partial/models/snv_indel/ldl_cholesterol holds no mean-field model")
    save("aou-wl1", "fit.partial", "snv_indel", model_format="svpgs-model v2")
    assert plan_of().runs[0]["start"][1].endswith("ldl_cholesterol is a 'svpgs-model v2' model, not 'svpgs-model v3'")
    # After the merge both arms' models are in one run's completed fit: each arm finds two, and the job ranks them.
    save("aou-wl1", "fit.partial", "snv_indel")
    save("aou-wl5", "fit", "snv_indel")
    assert plan_of().runs[0]["start"] == (
        "warm", "svpgs/aou-wl5/run/fit/models/snv_indel/ldl_cholesterol (an accepted fit; 2 models, the job takes the best)")
    # A seed whose coefficients collapsed to the null (as aou-ws6's, mean |b| 2.8e-21) is refused, though the arm has
    # another: the job would rank it among its seeds, and a fit started from it stays at the null. Its coefficients
    # are read by byte ranges, a few reads of a small part of the archive.
    folder = save("aou-wl1", "fit.partial", "snv_indel", scale=1e-20)
    calls = fake / "calls.log"
    calls.write_text("")
    plan = plan_of()
    why = ("svpgs/aou-wl1/run/fit.partial/models/snv_indel/ldl_cholesterol is a collapsed null model (mean |b| 1.0e-20, under 1e-12): "
           "the job would rank it among its seeds")
    assert plan.runs[0]["start"] == ("refused", why)
    assert [text for state, text in plan.checks if state == "FAIL"] == [
        f"warm starts: no seed is a collapsed null model (mean |b| under 1e-12), but {plan.runs[0]['run_id']} snv_indel ldl_cholesterol: {why}. "
        "Drop that run from the trait's warm_from, or set warm_start false"]
    ranges = [line.split() for line in calls.read_text().splitlines() if line.startswith("storage cat -r") and "aou-wl1" in line]
    fetched = sum(int(last) - int(first) + 1 for first, last in (line[3].split("-") for line in ranges))
    assert len(ranges) <= 3 and fetched < (folder / "arrays.npz").stat().st_size / 2
    assert planner.effect_scale(planner.Gcloud(BUCKET, False), "aou-wl1/run/fit.partial/models/snv_indel/ldl_cholesterol") == pytest.approx(1e-20)
    (folder / "arrays.npz").write_bytes(b"a")
    assert plan_of().runs[0]["start"][0] == "refused"
    save("aou-wl1", "fit.partial", "snv_indel", scale=np.nan)
    assert plan_of().runs[0]["start"][0] == "refused"
    save("aou-wl1", "fit.partial", "snv_indel")
    # Offline the patterns are named and the starts unchecked.
    plan = planner.build(planner.read_spec(raw), None, repository)
    assert "start unchecked (the bucket was not read): warm_start_models " + " ".join(patterns) in planner.render(plan)


def test_a_step_of_another_version_and_the_steps_reading_it_are_the_job_s_to_make(tmp_path, cloud, monkeypatch) -> None:
    """A base whose cohort is of another version; one whose steps were finished before versions, taken as version 1, which this
    commit's store and cohort are not: the plan says so, and fails on the store; and one whose popped store of version 1 the
    job has to look at, where a plain one of version 1 fails the plan."""
    repository, commit = _repository(tmp_path / "repo")
    assert planner.step_versions(Path(workspace_pipeline.__file__).read_text(encoding="utf-8")) == workspace_pipeline.STEP_VERSIONS

    def planned(where: str, strata: str | None = None, **versions):
        base = _bucket(tmp_path / where, repository, "l", **versions) / "gcs" / BUCKET / "svpgs/aou-wl5/run_config.json"
        base.write_text(json.dumps({**json.loads(base.read_text()), "strata_directory": strata}))
        monkeypatch.setenv("FAKE_GCS", str(tmp_path / where / "fake"))
        plan = planner.build(planner.read_spec(_spec(commit, count=1)), planner.Gcloud(BUCKET, False), repository)
        return plan.runs[0], {state: [text for found, text in plan.checks if found == state] for state in ("FAIL", "warn")}

    run, checks = planned("raised", cohort=2)
    assert run["reuse"] == ["samples", "store", "phenotypes"] and not checks["FAIL"]
    assert run["made"] == {"cohort": "finished by another version of the code", "measurement": "reads cohort, made again", "direct_sv": "reads cohort, measurement, made again"}
    run, checks = planned("older", **dict.fromkeys(planner.PREPARED))
    assert run["reuse"] == ["samples", "phenotypes"] and any("before steps had versions" in text for text in checks["warn"])
    assert any("would convert the store again (finished by another version of the code)" in text for text in checks["FAIL"])
    run, checks = planned("popped", strata="/strata", store=1)
    assert "store" in run["reuse"] and not checks["FAIL"]
    assert any("store (of version 1, kept where version 2 writes the same)" in text for text in checks["warn"])
    run, checks = planned("plain", store=1)
    assert "store" not in run["reuse"] and any("would convert the store again" in text for text in checks["FAIL"])


def test_a_popped_store_of_version_1_counts_as_version_2() -> None:
    """The job sees whether it is the same; one of plain batches or with truth calls of version 1 never is."""
    wanted, popped = {"store": 2, "store of truth_calls": 2}, {"strata_directory": "/strata"}
    for record in ({}, {"versions": {"store": 1}}, {"versions": {"store": 2}}):
        assert planner.same_versions("store", record, wanted, popped)
        assert planner.same_versions("store", record, wanted, {}) == (record == {"versions": {"store": 2}})
        assert not planner.same_versions("store", record, wanted, {**popped, "truth_calls": "/truth"})
    assert not planner.same_versions("store", {}, {**wanted, "store": 3}, popped)
    assert planner.on_trust("store", {"versions": {"store": 2}}, wanted) is None
    assert planner.on_trust("store", {"versions": {"store": 1}}, wanted) == "of version 1, kept where version 2 writes the same"
    assert planner.on_trust("store", {}, wanted) == "finished before steps had versions, kept where version 2 writes the same"
    assert planner.on_trust("samples", {}, {"samples": 1}) == "finished before steps had versions and taken as version 1"


def test_a_base_that_carries_its_steps_through_its_own_base_is_followed(tmp_path, cloud) -> None:
    """A base made by a round (its source the round's staging, named by its STAGED_SOURCE object) that holds only its
    samples and carries the rest through its own base (.bases): every step is found where a job's restore finds it."""
    repository, commit = _repository(tmp_path / "repo")
    fake = _bucket(tmp_path, repository, "l")
    runs = fake / "gcs" / BUCKET / "svpgs"
    shutil.move(runs / "aou-wl5", runs / "aou-wl4")
    shutil.copytree(runs / "aou-wl4/run/samples", runs / "aou-wl5/run/samples")
    (runs / "aou-wl5/run/.bases" / BUCKET / "svpgs/aou-wl4").mkdir(parents=True)
    (runs / "aou-wl5/run/.bases" / BUCKET / "svpgs/aou-wl4/run").write_text("")
    shutil.copy(runs / "aou-wl4/run_config.json", runs / "aou-wl5/run_config.json")
    (runs / "aou-wl5/STAGED_SOURCE").write_text("_rounds/r6\n")
    shutil.copytree(runs / "aou-wl4/source", runs / "_rounds/r6/source")
    (runs / "_rounds/r6/env.tar").write_bytes(b"the round's environment")
    # The earlier round's mode seeds are its own; what else the fit takes from the base's config, the plan says.
    config = dict(json.loads((runs / "aou-wl5/run_config.json").read_text()), mode_seed_models=["/r6/{arm}/{trait}"], mode_orders=8)
    (runs / "aou-wl5/run_config.json").write_text(json.dumps(config))
    plan = planner.build(planner.read_spec(_spec(commit, count=1)), planner.Gcloud(BUCKET, True), repository)
    assert [text for state, text in plan.checks if state == "FAIL"] == []
    assert "mode_seed_models" not in plan.runs[0]["config"] and plan.runs[0]["config"]["mode_orders"] == 8
    assert "ldl_cholesterol's fits take from aou-wl5's config, as the spec's names none: mode_orders 8" in plan.notes
    planner.stage(plan, planner.Gcloud(BUCKET, True))
    assert (runs / "_rounds/r7/env.tar").read_bytes() == b"the round's environment"
    run = plan.runs[0]
    assert run["reuse"] == list(planner.PREPARED)
    assert plan.jobs[0]["environment"]["BASE_RUN"] == "aou-wl5"


def test_execute_stages_once_writes_each_run_and_submits_every_job(tmp_path, cloud) -> None:
    repository, commit = _repository(tmp_path / "repo")
    fake = _bucket(tmp_path, repository, "le")
    plan = planner.build(planner.read_spec(_spec(commit, count=2)), planner.Gcloud(BUCKET, True), repository)
    planner.execute(plan, planner.Gcloud(BUCKET, True), cloud)
    svpgs = fake / "gcs" / BUCKET / "svpgs"
    staged = svpgs / "_rounds/r7"
    assert planner.tree_files(staged / "source") == plan.files and (staged / "env.tar").read_bytes() == (svpgs / "aou-wl5/env.tar").read_bytes()
    lines = (staged / "source.sha256").read_text().splitlines()
    assert sorted(line.split("  ", 1)[1] for line in lines) == sorted(plan.files)
    assert all(hashlib.sha256((staged / "source" / name).read_bytes()).hexdigest() == digest for digest, name in (line.split("  ", 1) for line in lines))
    for run_id in ("aou-r7-l1", "aou-r7-l2", "aou-r7-e1", "aou-r7-e2"):
        assert json.loads((svpgs / run_id / "run_config.json").read_text())["marker_directory"] == f"/mnt/disks/ops/svpgs/{run_id}/markers"
        assert (svpgs / run_id / "STAGED_SOURCE").read_text() == "_rounds/r7\n" and not (svpgs / run_id / "run").exists()
    submitted = [json.loads(line) for line in (fake / "submitted.jsonl").read_text().splitlines()]
    assert [entry["RUN_ID"] for entry in submitted] == ["aou-r7-l1", "aou-r7-l2", "aou-r7-e1", "aou-r7-e2"]
    assert {entry["BASE_RUN"] for entry in submitted[:2]} == {"aou-wl5"} and submitted[1]["FIT_ARMS"] == "with_sv"
    assert json.loads((staged / "round.json").read_text())["jobs"] == [f"svpgs-{entry['RUN_ID']}-train-1" for entry in submitted]
    # A second round of the same name is another tree: refused before anything is written.
    (tmp_path / "repo/sv_pgs/artifact.py").write_text('MODEL_FORMAT = "svpgs-model v3"\nNEXT = 1\n')
    subprocess.run(["git", "-C", str(tmp_path / "repo"), "-c", "user.name=f", "-c", "user.email=f@e.t", "commit", "-qam", "next"], check=True)
    other = subprocess.run(["git", "-C", str(tmp_path / "repo"), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    with pytest.raises(planner.RoundError, match="another tree"):
        planner.stage(planner.build(planner.read_spec(_spec(other, count=1)), None, repository), planner.Gcloud(BUCKET, True))


@pytest.mark.skipif(shutil.which("flock") is None or shutil.which("sha256sum") is None, reason="run_step.sh runs on Linux")
def test_a_job_builds_from_the_round_s_staging_and_stops_on_a_source_that_is_not_the_staged_one(tmp_path) -> None:
    """The rendered task script with STAGED_SOURCE, uv and sv-pgs stubbed as in test_study_budget: the run has no source
    of its own, the job copies and checks the round's, and a staged file changed since is refused before anything runs."""
    launcher, environment = _fake_cloud(tmp_path)
    environment.update(UV_EXTRAS="", STAGED_SOURCE="_rounds/r7/../x")
    refused = subprocess.run(["bash", str(launcher), "fit"], env=environment, capture_output=True, text=True, check=False)
    assert refused.returncode == 2 and "STAGED_SOURCE" in refused.stderr
    environment["STAGED_SOURCE"] = "_rounds/r7"
    submitted = subprocess.run(["bash", str(launcher), "fit"], env=environment, capture_output=True, text=True, check=False)
    assert submitted.returncode == 0, submitted.stderr
    script = json.loads((tmp_path / "objects.json").read_text())["gs://workspace/svpgs/study/launcher/pilot/run_step.sh"]
    ops = tmp_path / "ops/svpgs/study"
    ops.mkdir(parents=True)
    (ops / "run_config.json").write_text(json.dumps({"run_directory": str(tmp_path / "pipeline")}))
    staging = tmp_path / "ops/svpgs/_rounds/r7"
    (staging / "source/launcher/workspace").mkdir(parents=True)
    (staging / "source/uv.lock").write_text("version = 1\n")
    (staging / "source/pyproject.toml").write_text("[project]\nname = 'sv-pgs'\n")
    (staging / "source.sha256").write_text(planner.manifest(planner.tree_files(staging / "source")))
    tools = tmp_path / "tools"
    (tools / "bin").mkdir(parents=True)
    (tools / "bin/uv").write_text(_UV.format(python=sys.executable))
    (tools / "python/cpython-3.12-linux/bin").mkdir(parents=True)
    (tools / "python/cpython-3.12-linux/bin/python3.12").write_text("#!/bin/sh\n")
    with tarfile.open(staging / "env.tar", "w") as archive:
        for part in ("bin", "python"):
            archive.add(tools / part, arcname=part)
    for job, changed in (("first", False), ("second", True)):
        if changed:
            (staging / "source/uv.lock").write_text("version = 2\n")
        run = tmp_path / job
        run.mkdir()
        task = tmp_path / f"{job}-launcher/run_step.sh"
        task.parent.mkdir(parents=True)
        task.write_text(script.replace("OPS=/mnt/disks/ops/svpgs/study\n", f"OPS={ops}\n").replace("RUN=/mnt/disks/run\n", f"RUN={run}\n"))
        ran = subprocess.run(["bash", str(task)], env=dict(os.environ, BATCH_TASK_INDEX="0"), capture_output=True, text=True, timeout=120, check=False)
        markers = sorted(path.name.split("_task_", 1)[1] for path in (ops / "markers").iterdir())
        if changed:
            assert ran.returncode == 1 and "exit-source" in markers and not (run / "sv-pgs-calls").exists()
        else:
            assert ran.returncode == 0, ran.stderr
            assert (run / "source/uv.lock").read_text() == "version = 1\n" and not (ops / "source").exists()
            assert (run / "sv-pgs-calls").read_text().splitlines()[1].startswith("workspace-run")
        shutil.rmtree(ops / "markers")


def test_all_steps_records_are_read_by_one_call_and_one_that_is_gone_is_not_taken_as_an_old_step_s(tmp_path, cloud) -> None:
    fake = _bucket(tmp_path, _repository(tmp_path / "repo")[0], "l")
    gcloud = planner.Gcloud(BUCKET, True)
    held, _elsewhere = planner.holders(gcloud, "aou-wl5", planner.PREPARED)
    before = len(_calls(fake))
    assert {step: record["key"] for step, record in planner.records(gcloud, held).items()} == {step: f"{step}-key" for step in planner.PREPARED}
    assert len(_calls(fake)) == before + 1
    (fake / "gcs" / BUCKET / "svpgs/aou-wl5/run/store" / planner.COMPLETE).unlink()
    with pytest.raises(planner.Unavailable, match="0 of the .* store"):
        planner.records(gcloud, held)
