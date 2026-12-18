"""The round launcher (launcher/workspace/round.py) on fixture specs, against a fixture git repository and a fake
gcloud over a local directory, never a cloud account: the plan of an 11-trait round and the most
it can cost, which steps each run takes from its base and why the others are its job's, that a dry run changes nothing, that --execute stages once and checks it, copies a step's record last and submits each job with the round's
settings, the shapes (one GPU by default, canaries), and a job built from a round's staging that checks its copy of the source."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path


import pytest

from all_of_us import run as study_run
from all_of_us.config import WorkspaceConfig
from all_of_us.run import STEP_VERSIONS
from launcher.workspace import budget_guard, round as planner
from launcher.workspace.cloud import COMPLETE, step_versions
from launcher.workspace.submit import WORKSPACE
from tests.fake_gcloud import install
from tests.test_study_budget import _UV, _fake_cloud, _refused, _staged, _submitted, _task_run

LAUNCHER = Path(__file__).resolve().parents[1] / "launcher/workspace"
TRAITS = [("ldl_cholesterol", "l"), ("egfr_ckd_epi_2021", "e"), ("hypertension", "h"), ("asthma", "a"), ("type2_diabetes", "t"),
          ("gout", "g"), ("copd", "o"), ("coronary_artery_disease", "c"), ("hypothyroidism", "y"), ("psoriasis", "s"), ("cataract", "k")]
BUCKET = "ops-bucket"

FAKE_SUBMIT = """import json, os, sys
names = '''RUN_ID BUDGET_SLOT THROUGH STAGED_SOURCE BASE_RUN FIT_ARMS MACHINE_TYPE GPU_TYPE GPU_COUNT PROVISIONING_MODEL
  MAX_RETRIES RUN_DISK_TYPE RUN_DISK_GB SHARED_RUNTIME MAX_RUN_HOURS PROJECT_ID TASK_COUNT STORE_SHARDS'''.split()
for file, line in (("submitted.jsonl", json.dumps({name: os.environ.get(name, "") for name in names})), ("commands.log", sys.argv[1])):
    with open(os.environ["FAKE_CLOUD"] + "/" + file, "a") as log:
        log.write(line + "\\n")
"""
VERSIONS = {"samples": 1, "store": 2, "phenotypes of diseases": 1, "phenotypes of traits": 4, "cohort": 3, "measurement": 1, "direct_sv": 1, "fit": 1}
"""The versions of what each step writes by the commit's source."""


def _repository(root: Path) -> tuple[Path, str]:
    """A git repository standing in for the study's: the files round.py reads of a commit."""
    files = {
        "all_of_us/run.py": f"STEP_VERSIONS = {{\n    {str(VERSIONS)[1:-1]},\n}}\n",
        "all_of_us/config.py": "class WorkspaceConfig:\n    " + "\n    ".join(
            f"{field.name}: object" for field in dataclasses.fields(WorkspaceConfig)) + "\n",
        "launcher/workspace/submit.py": "raise SystemExit(1)\n",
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
        "spend_cap_usd": 1000,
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
    ``versions`` (None: it names none)."""
    runs = tmp_path / "fake/gcs" / BUCKET / "svpgs"
    _ledger(tmp_path / "fake")
    for code in codes:
        run = runs / f"aou-w{code}5"
        name = next(name for name, letter in TRAITS if letter == code)
        config = {"marker_directory": f"/mnt/disks/ops/svpgs/aou-w{code}5/markers", "diseases": [name], "traits": [], "seed": 7,
                  "chromosomes": ["chr1"], "panel": {"primary_fold": 0, "weights": {name: 1.0}}, "fit_memory_gb": {"host": 28, "card": 13},
                  "disease_likelihood": "gaussian_working"}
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
            (run / "run" / step / COMPLETE).write_text(json.dumps({
                "key": f"{step}-key", **({} if versions.get(step, 0) is None else {"versions": {"phenotypes of diseases" if step == "phenotypes" else step: versions.get(step, VERSIONS.get(step, 1))}}),
            }))
    return tmp_path / "fake"


@pytest.fixture
def cloud(tmp_path, monkeypatch):
    """The fake gcloud on PATH and the workspace's settings in the environment."""
    tools = tmp_path / "tools"
    tools.mkdir()
    install(tools)
    (tools / "submit.py").write_text(FAKE_SUBMIT)
    (tmp_path / "fake").mkdir()
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_CLOUD", str(tmp_path / "fake"))
    for name in WORKSPACE:
        monkeypatch.setenv(name, BUCKET if name == "OPS_BUCKET" else "x")
    return tools


def _calls(fake: Path) -> list[str]:
    return (fake / "calls.log").read_text().splitlines() if (fake / "calls.log").exists() else []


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
    named = planner.read_spec(dict(unshaped, machine_type="n2d-highmem-64"))
    assert (named["gpu_count"], named["gpu_type"], named["run_disk_type"]) == (0, "", "local-ssd")
    named = planner.read_spec(dict(unshaped, machine_type="c3d-highmem-60"))
    assert (named["gpu_count"], named["gpu_type"], named["run_disk_type"]) == (0, "", "pd-balanced")
    assert planner.read_spec(dict(unshaped, canaries=["ldl_cholesterol:snv_indel", "l:with_sv"]))["canaries"] == ["l:snv_indel", "l:with_sv"]
    for changes, message in (
        ({"config": {"seed": 3}}, "moves a reused step's key"), ({"run_disk_gb": 1000}, "multiple of 375"),
        ({"machine_type": "c3d-highmem-60", "gpu_type": "", "gpu_count": 0, "run_disk_type": "local-ssd"}, "c3d-highmem-60 takes no local-ssd"),
        ({"machine_type": "n2d-highmem-64"}, "those of its machine_type"), ({"gpu_type": "", "gpu_count": 0}, "those of its machine_type"),
        ({"traits": [{"name": "asthma", "code": "a", "base_run": "x", "run_disk_gb": 1000}]}, "aou-r7-a's run_disk_type and run_disk_gb: .* multiple of 375"),
        ({"traits": [{"name": "asthma", "code": "a"}]}, "base_run"), ({"traits": []}, "traits is a list"), ({"wanted": 1}, "unknown keys"), ({"arms": ["with_sv", "with_sv"]}, "arms"),
        ({"traits": [{"name": "asthma", "code": "a", "base_run": "x"}, {"name": "gout", "code": "a", "base_run": "y"}]}, "code is its own"),
        ({"canaries": ["af:snv_indel"]}, "a canary is TRAIT:ARM"), ({"canaries": ["l:snv_indel", "ldl_cholesterol:snv_indel"]}, "once"),
        ({"through": "fit"}, "report or export"), ({"through": "direct_sv"}, "submit.py store"), ({"spend_cap_usd": None}, "spend_cap_usd is the most in dollars"),
    ):
        with pytest.raises(planner.RoundError, match=message):
            planner.read_spec(_spec("abc1234", **changes))


def test_a_round_the_study_cannot_pay_for_is_refused_before_anything_changes(tmp_path, cloud) -> None:
    repository, commit = _repository(tmp_path / "repo")
    fake = _bucket(tmp_path, repository, "l")
    fits = 2 * 2 * 9 * (4.40802 + 0.0433 * 1500 / 730)
    # Another run's jobs hold the rest: one dollar too little, then one dollar over.
    for other, missing in ((2250 - fits + 1, True), (2250 - fits - 1, False)):
        _ledger(fake, [("svpgs-aou-r6-l1-train-1", other, 0)])
        plan = planner.build(planner.read_spec(_spec(commit, count=1)), planner.Gcloud(BUCKET, True), repository)
        ((state, text),) = [check for check in plan.checks if check[1].startswith("the study's money")]
        assert state == ("FAIL" if missing else "ok") and f"${other:.2f} reserved for 1 jobs" in text and f"can cost at most ${fits:.2f}" in text
        if missing:
            # Half of it, one attempt a job in place of two, is well within what is left.
            assert text.endswith("What fits: every trait at 1 attempt(s) a job (max_retries 0)")
            with pytest.raises(planner.RoundError, match="more than is left"):
                planner.execute(plan, planner.Gcloud(BUCKET, True), cloud)
            assert not (fake / "submitted.jsonl").exists() and not (fake / "gcs" / BUCKET / "svpgs/_rounds").exists()
    # The round's own jobs, once in the ledger, are not counted twice (--follow plans the round again).
    _ledger(fake, [("svpgs-aou-r7-l-train-1", fits / 2, 0)])
    plan = planner.build(planner.read_spec(_spec(commit, count=1)), planner.Gcloud(BUCKET, True), repository)
    assert any(f"not yet in the ledger can cost at most ${fits / 2:.2f}" in text for _state, text in plan.checks)
    (fake / "gcs" / BUCKET / "svpgs" / budget_guard.LEDGER).unlink()
    with pytest.raises(budget_guard.BudgetError, match="nothing is started"):
        planner.build(planner.read_spec(_spec(commit, count=1)), planner.Gcloud(BUCKET, True), repository)


def test_a_round_starts_only_the_jobs_its_cap_pays_for_side_by_side(tmp_path, cloud, capsys) -> None:
    repository, commit = _repository(tmp_path / "repo")
    fake = _bucket(tmp_path, repository, "l")
    each = 2 * 9 * (4.40802 + 0.0433 * 1500 / 730)

    def planned(cap: float) -> tuple:
        plan = planner.build(planner.read_spec(_spec(commit, count=1, spend_cap_usd=cap)), planner.Gcloud(BUCKET, True), repository)
        ((state, text),) = [check for check in plan.checks if check[1].startswith("the round's money")]
        return plan, state, text

    _plan, state, text = planned(round(2 * each + 0.01, 2))
    assert state == "ok" and "is enough for all 2 jobs side by side" in text
    plan, state, text = planned(round(each - 1, 2))
    assert state == "FAIL" and "one job alone can cost" in text and text.endswith("$1.00 more")
    with pytest.raises(planner.RoundError):
        planner.execute(plan, planner.Gcloud(BUCKET, True), cloud)
    assert not (fake / "submitted.jsonl").exists()
    plan, state, text = planned(round(2 * each - 1, 2))
    assert state == "ok" and "they run one after the other" in text
    capsys.readouterr()
    planner.execute(plan, planner.Gcloud(BUCKET, True), cloud)
    assert [json.loads(line)["BUDGET_SLOT"] for line in (fake / "submitted.jsonl").read_text().splitlines()] == ["train-1"]
    assert "Only --follow submits those that wait: svpgs-aou-r7-l-train-2" in capsys.readouterr().out


def test_a_dry_run_takes_every_step_from_the_base_and_changes_nothing(tmp_path, cloud, capsys) -> None:
    repository, commit = _repository(tmp_path / "repo")
    fake = _bucket(tmp_path, repository, "le")
    (tmp_path / "round.json").write_text(json.dumps(_spec(commit, count=2)))
    assert planner.main([str(tmp_path / "round.json"), "--repository", str(repository)]) == 0
    shown = capsys.readouterr().out
    assert "[FAIL]" not in shown and "--execute stages, writes and submits" in shown
    assert shown.count("kept: samples store phenotypes cohort measurement direct_sv; remade: -") == 2 and "BASE_RUN=aou-wl5" in shown
    calls = _calls(fake)
    # Reads only: nothing copied, nothing submitted.
    assert calls and not [call for call in calls if call.startswith(("batch jobs submit", "storage cp"))]
    assert not (fake / "submitted.jsonl").exists()
    plan = planner.build(planner.read_spec(_spec(commit, count=2)), planner.Gcloud(BUCKET, False), repository)
    config = plan.runs[0]["config"]
    assert config["marker_directory"] == "/mnt/disks/ops/svpgs/aou-r7-l/markers"
    assert config["diseases"] == ["ldl_cholesterol"] and config["seed"] == 7
    with pytest.raises(RuntimeError, match="outside --execute"):
        planner.Gcloud(BUCKET, False).copy("a", "b")


def test_a_step_of_another_version_and_the_steps_reading_it_are_the_job_s_to_make(tmp_path, cloud, monkeypatch) -> None:
    """A base whose cohort is of another version, and two whose store the job would convert again, which fails the plan: one of
    another version, and one whose records name none."""
    repository, commit = _repository(tmp_path / "repo")
    assert step_versions(Path(study_run.__file__).read_text(encoding="utf-8")) == STEP_VERSIONS

    def planned(where: str, **versions):
        _bucket(tmp_path / where, repository, "l", **versions)
        monkeypatch.setenv("FAKE_CLOUD", str(tmp_path / where / "fake"))
        plan = planner.build(planner.read_spec(_spec(commit, count=1)), planner.Gcloud(BUCKET, False), repository)
        return plan.runs[0], [text for found, text in plan.checks if found == "FAIL"]

    run, failed = planned("raised", cohort=2)
    assert run["reuse"] == ["samples", "store", "phenotypes"] and not failed
    assert run["made"] == {"cohort": "finished by another version of the code", "measurement": "reads cohort, made again", "direct_sv": "reads cohort, measurement, made again"}
    for where, versions, kept, why in (("store", {"store": 1}, ["samples", "phenotypes", "cohort"], " by another version of the code)"),
                                       ("unnamed", dict.fromkeys(planner.PREPARED), [], ", but its record names no version; restamp_steps.py")):
        run, failed = planned(where, **versions)
        assert run["reuse"] == kept and any(f"would convert the store again (finished{why}" in text for text in failed)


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
    for run_id in ("aou-r7-l", "aou-r7-e"):
        assert json.loads((svpgs / run_id / "run_config.json").read_text())["marker_directory"] == f"/mnt/disks/ops/svpgs/{run_id}/markers"
        assert (svpgs / run_id / "STAGED_SOURCE").read_text() == "_rounds/r7\n" and not (svpgs / run_id / "run").exists()
    submitted = [json.loads(line) for line in (fake / "submitted.jsonl").read_text().splitlines()]
    assert [entry["RUN_ID"] for entry in submitted] == ["aou-r7-l", "aou-r7-l", "aou-r7-e", "aou-r7-e"]
    assert {entry["BASE_RUN"] for entry in submitted[:2]} == {"aou-wl5"} and submitted[1]["FIT_ARMS"] == "with_sv"
    assert json.loads((staged / "round.json").read_text())["jobs"] == [f"svpgs-{entry['RUN_ID']}-{entry['BUDGET_SLOT']}" for entry in submitted]
    assert (fake / "commands.log").read_text().split() == ["fit"] * 4
    # A second round of the same name is another tree: refused before anything is written.
    with (tmp_path / "repo/all_of_us/run.py").open("a") as handle:
        handle.write("NEXT = 1\n")
    subprocess.run(["git", "-C", str(tmp_path / "repo"), "-c", "user.name=f", "-c", "user.email=f@e.t", "commit", "-qam", "next"], check=True)
    other = subprocess.run(["git", "-C", str(tmp_path / "repo"), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    with pytest.raises(planner.RoundError, match="another tree"):
        planner.stage(planner.build(planner.read_spec(_spec(other, count=1)), None, repository), planner.Gcloud(BUCKET, True))


@pytest.mark.skipif(shutil.which("flock") is None or shutil.which("sha256sum") is None, reason="run_step.sh runs on Linux")
def test_a_job_builds_from_the_round_s_staging_and_stops_on_a_source_that_is_not_the_staged_one(tmp_path) -> None:
    """The task script with STAGED_SOURCE, uv and sv-pgs stubbed as in test_study_budget: the run has no source
    of its own, the job copies and checks the round's, and a staged file changed since is refused before anything runs."""
    environment = _fake_cloud(tmp_path)
    _refused(environment, "STAGED_SOURCE", STAGED_SOURCE="_rounds/r7/../x")
    _spec, script = _submitted(environment, STAGED_SOURCE="_rounds/r7")
    ops, staging = tmp_path / "ops/svpgs/study", tmp_path / "ops/svpgs/_rounds/r7"
    ops.mkdir(parents=True)
    _staged(tmp_path, staging, _UV)
    (staging / "source.sha256").write_text(planner.manifest(planner.tree_files(staging / "source")))
    for job, changed in (("first", False), ("second", True)):
        if changed:
            (staging / "source/uv.lock").write_text("version = 2\n")
        run = tmp_path / job
        ran, markers = _task_run(script, ops, run)
        if changed:
            assert ran.returncode == 1 and "exit-source" in markers and not (run / "all-of-us-calls").exists()
        else:
            assert ran.returncode == 0, ran.stderr
            assert (run / "source/uv.lock").read_text() == "version = 1\n" and not (ops / "source").exists()
            assert (run / "all-of-us-calls").read_text().splitlines()[0].startswith("workspace-run")
        shutil.rmtree(ops / "markers")
