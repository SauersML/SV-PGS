"""What submit.sh says of a run's steps before it starts a job (launcher/workspace/run_steps.py), and its question before a
finished fit is run again, against tests/test_study_budget.py's fake gcloud."""
import json
import os
import pty
import subprocess
from pathlib import Path

import pytest

from launcher.workspace import round as planner
from tests.test_study_budget import HOURLY, LAUNCHER, _fake_cloud, _ledger


@pytest.fixture
def cloud(tmp_path):
    return tmp_path, _fake_cloud(tmp_path)[1]


def _finish(root: Path, run: str, steps, **versions) -> None:
    """``steps`` finished in ``run``'s mirror by this source's versions but for ``versions``."""
    objects = json.loads((root / "objects.json").read_text())
    source = next(text for name, text in objects.items() if name.endswith("workspace_pipeline.py"))
    current = {**planner.step_versions(source), **versions}
    for step in steps:
        name = step.rpartition("/")[2]
        record = {"key": f"{step}-key", "versions": {name: current[name]} if name in current else {}}
        objects[f"gs://workspace/svpgs/{run}/run/{step}/_COMPLETE.json"] = json.dumps(record)
    (root / "objects.json").write_text(json.dumps(objects))


def _submit(environment: dict, answer=None, **changes) -> tuple:
    """(whether the job was submitted, what submit.sh printed), with ``answer`` typed at a terminal where given."""
    command = ["bash", str(LAUNCHER / "submit.sh"), "fit"]
    root = Path(environment["FAKE_CLOUD"])
    before = (root / "submitted.jsonl").read_text() if (root / "submitted.jsonl").exists() else ""
    person, terminal = pty.openpty()
    try:
        os.write(person, f"{answer}\n".encode())
        done = subprocess.run(command, env={**environment, "THROUGH": "report", **changes}, stdin=subprocess.DEVNULL if answer is None else terminal, capture_output=True, text=True)
    finally:
        os.close(person)
        os.close(terminal)
    submitted = (root / "submitted.jsonl").exists() and (root / "submitted.jsonl").read_text() != before
    assert submitted == (done.returncode == 0), done.stderr
    return submitted, done.stdout + done.stderr


def _shown(text: str) -> dict:
    return {line.split()[0]: line.split(maxsplit=1)[1] for line in text.splitlines() if line.startswith("  ") and line.split()[0] in planner.STEPS}


def _region_fits(text: str) -> dict:
    return {line.split("/")[1]: line.split(maxsplit=1)[1] for line in text.splitlines() if line.startswith("  regions/") and line.split()[0].endswith("/fit")}


def test_a_job_lists_the_steps_it_keeps_and_runs_and_asks_nothing_while_no_finished_fit_is_repeated(cloud):
    root, environment = cloud
    # The steps before the fit are its base's; nothing of its own is finished.
    _finish(root, "base", planner.PREPARED)
    submitted, text = _submit(environment, BASE_RUN="base")
    assert f"can cost at most ${9 * HOURLY:.2f}" in text
    assert submitted and _shown(text) == {**{step: "kept, finished in base" for step in planner.PREPARED}, **dict.fromkeys(("fit", "score", "report"), "runs: not finished")}
    # Models a stopped fit left: only the job can see whether they are of this version, so the list says what it will do.
    objects = json.loads((root / "objects.json").read_text())
    objects["gs://workspace/svpgs/study/run/fit.partial/models/with_sv/gout/model.json"] = "{}"
    (root / "objects.json").write_text(json.dumps(objects))
    submitted, text = _submit(environment, BASE_RUN="base", BUDGET_SLOT="train-2")
    assert submitted and "goes on from the models saved so far, or stops" in _shown(text)["fit"]
    # A fit finished by this version is kept; the score's version was raised, so it and the report run.
    _finish(root, "study", ("fit", "score", "report"), score=0)
    submitted, text = _submit(environment, BASE_RUN="base", BUDGET_SLOT="train-1")
    assert submitted and _shown(text)["fit"] == "kept, finished in study"
    assert _shown(text)["score"] == "runs: finished by another version of the code" and _shown(text)["report"] == "runs: reads score, made again"


def test_a_finished_fit_is_run_again_only_after_a_person_types_yes(cloud):
    root, environment = cloud
    _finish(root, "study", (*planner.PREPARED, "fit"), fit=1)
    for answer in (None, "", "y", "no"):
        submitted, text = _submit(environment, answer)
        assert not submitted and "A finished fit of study would have to be run again" in text and f"can cost at most ${9 * HOURLY:.2f}" in text
        assert _ledger(root)["jobs"] == {}
    submitted, text = _submit(environment, "yes")
    script = json.loads((root / "objects.json").read_text())["gs://workspace/svpgs/study/launcher/pilot/run_step.sh"]
    assert submitted and '[ "1" != 1 ] || refit=(--refit)' in script
    # A fit this list would keep, whose config changed: the job stops at it, and REFIT=1 asks here.
    _finish(root, "study", ("fit",))
    for answer in (None, "no"):
        submitted, text = _submit(environment, answer, REFIT="1", BUDGET_SLOT="train-1")
        assert not submitted and _shown(text)["fit"] == "kept, finished in study"
    assert _submit(environment, "yes", REFIT="1", BUDGET_SLOT="train-1")[0]


def test_a_region_s_finished_fit_is_run_again_only_after_a_person_types_yes(cloud):
    root, environment = cloud
    objects = json.loads((root / "objects.json").read_text())
    objects["gs://workspace/svpgs/study/run_config.json"] = json.dumps({"fit_regions": [{"name": "apoe"}, {"name": "hla"}, {"name": "lpa"}]})
    objects["gs://workspace/svpgs/study/run/regions/hla/fit.partial/models/with_sv/gout/model.json"] = "{}"
    (root / "objects.json").write_text(json.dumps(objects))
    _finish(root, "study", (*planner.PREPARED, "regions/apoe/fit"))
    submitted, text = _submit(environment, THROUGH="fit")
    assert submitted and _region_fits(text) == {
        "apoe": "kept, finished in study", "lpa": "runs: not finished",
        "hla": "runs: not finished; goes on from the models saved so far, or stops if they are of another version, config or input",
    }
    # Another version of the fit, or of a step before it, would repeat that region's.
    for changes in ({"fit": 1}, {"cohort": 0}):
        _finish(root, "study", ("cohort", "regions/apoe/fit"), **changes)
        for answer in (None, "no"):
            submitted, text = _submit(environment, answer, THROUGH="fit", BUDGET_SLOT="train-1")
            assert not submitted and _region_fits(text)["apoe"].startswith("runs: ") and "A finished fit of study would have to be run again" in text
    assert _submit(environment, "yes", THROUGH="fit", BUDGET_SLOT="train-1")[0]


def test_a_finished_store_of_another_version_stops_the_job_before_it_starts(cloud):
    root, environment = cloud
    _finish(root, "study", planner.PREPARED, store=0)
    submitted, text = _submit(environment, "yes")
    assert not submitted and "svpgs/study/run/store is finished, and this source writes another version" in text and _ledger(root)["jobs"] == {}


def test_a_popped_store_of_version_1_is_left_to_the_job_and_a_plain_one_stops_it_here(cloud):
    root, environment = cloud
    _finish(root, "study", planner.PREPARED, store=1)
    submitted, text = _submit(environment)
    assert not submitted and "svpgs/study/run/store is finished, and this source writes another version" in text
    objects = json.loads((root / "objects.json").read_text())
    objects["gs://workspace/svpgs/study/run_config.json"] = json.dumps({"strata_directory": "/strata"})
    (root / "objects.json").write_text(json.dumps(objects))
    submitted, text = _submit(environment)
    assert submitted and _shown(text)["store"] == "kept if the job finds it unchanged, finished in study: of version 1, kept where version 2 writes the same"
    assert _shown(text)["samples"] == "kept, finished in study"
    # Finished before steps had versions, the case of the runs made before the version table.
    objects = json.loads((root / "objects.json").read_text())
    objects["gs://workspace/svpgs/study/run/store/_COMPLETE.json"] = json.dumps({"key": "store-key"})
    (root / "objects.json").write_text(json.dumps(objects))
    submitted, text = _submit(environment, BUDGET_SLOT="train-2")
    assert submitted and _shown(text)["store"].endswith("finished in study: finished before steps had versions, kept where version 2 writes the same")
    # With truth calls it is another version's, whatever it holds.
    objects = json.loads((root / "objects.json").read_text())
    objects["gs://workspace/svpgs/study/run_config.json"] = json.dumps({"strata_directory": "/strata", "truth_calls": "/truth"})
    (root / "objects.json").write_text(json.dumps(objects))
    submitted, text = _submit(environment, BUDGET_SLOT="train-1")
    assert not submitted and "svpgs/study/run/store is finished, and this source writes another version" in text


def test_a_source_that_is_not_staged_starts_no_job(cloud):
    _root, environment = cloud
    submitted, text = _submit(environment, STAGED_SOURCE="_rounds/r2")
    assert not submitted and "svpgs/_rounds/r2/source is not staged" in text
