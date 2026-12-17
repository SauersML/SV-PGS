"""What submit.py says of a run's steps before it starts a job, and its question before a finished fit is run again, against
tests/fake_gcloud.py."""
import json
from pathlib import Path

import pytest

from launcher.workspace.cloud import PREPARED, STEPS, step_versions
from tests import test_study_budget as study_budget
from tests.fake_gcloud import put, stored
from tests.test_study_budget import HOURLY, _fake_cloud, _ledger


@pytest.fixture
def cloud(tmp_path):
    environment = _fake_cloud(tmp_path)
    put(tmp_path, "gs://workspace/svpgs/study/run_config.json", json.dumps({"diseases": ["gout"], "disease_likelihood": "bernoulli"}))
    return tmp_path, environment


def _finish(root: Path, run: str, steps, **versions) -> None:
    """``steps`` finished in ``run``'s mirror by this source's versions but for ``versions``."""
    current = {**step_versions(stored(root, "gs://workspace/svpgs/study/source/all_of_us/run.py").read_text()), **versions}
    for step in steps:
        name = step.rpartition("/")[2]
        record = {"key": f"{step}-key", "versions": {part: current[part] for part in current if part in (name, f"{name} of diseases")}}
        put(root, f"gs://workspace/svpgs/{run}/run/{step}/_COMPLETE.json", json.dumps(record))


def _submit(environment: dict, answer=None, **changes) -> tuple:
    """(whether the job was submitted, what submit.py printed), with ``answer`` typed at a terminal where given."""
    root = Path(environment["FAKE_CLOUD"])
    before = (root / "submitted.jsonl").read_text() if (root / "submitted.jsonl").exists() else ""
    done = study_budget._submit({**environment, "THROUGH": "report"}, None if answer is None else [answer], **changes)
    submitted = (root / "submitted.jsonl").exists() and (root / "submitted.jsonl").read_text() != before
    assert submitted == (done.returncode == 0), done.stderr
    if submitted:
        study_budget._end(root, f"svpgs-study-{ {**environment, **changes}['BUDGET_SLOT'] }", "FAILED")  # so that the run's next job may start
    return submitted, done.stdout + done.stderr


def _shown(text: str) -> dict:
    return {line.split()[0]: line.split(maxsplit=1)[1] for line in text.splitlines() if line.startswith("  ") and line.split()[0] in STEPS}


def _region_fits(text: str) -> dict:
    return {line.split("/")[1]: line.split(maxsplit=1)[1] for line in text.splitlines() if line.startswith("  regions/") and line.split()[0].endswith("/fit")}


def test_a_job_lists_the_steps_it_keeps_and_runs_and_asks_nothing_while_no_finished_fit_is_repeated(cloud):
    root, environment = cloud
    # The steps before the fit are its base's; nothing of its own is finished.
    _finish(root, "base", PREPARED)
    submitted, text = _submit(environment, BASE_RUN="base")
    assert f"can cost at most ${9 * HOURLY:.2f}" in text
    assert submitted and _shown(text) == {**{step: "kept, finished in base" for step in PREPARED}, **dict.fromkeys(("fit", "score", "report"), "runs: not finished")}
    # A begun fit whose steps before it are all kept: only the job can see whether it is of this version, so the list says what it will do.
    put(root, "gs://workspace/svpgs/study/run/fit/_KEY", "a-key")
    submitted, text = _submit(environment, BASE_RUN="base", BUDGET_SLOT="train-2")
    assert submitted and "goes on from what it has saved, or stops" in _shown(text)["fit"]
    # A fit finished by this version is kept; the score's version was raised, so it and the report run.
    _finish(root, "study", ("fit", "score", "report"), score=0)
    submitted, text = _submit(environment, BASE_RUN="base", BUDGET_SLOT="train-1")
    assert submitted and _shown(text)["fit"] == "kept, finished in study"
    assert _shown(text)["score"] == "runs: finished by another version of the code" and _shown(text)["report"] == "runs: reads score, made again"


def test_a_finished_fit_is_run_again_only_after_a_person_types_yes(cloud):
    root, environment = cloud
    _finish(root, "study", (*PREPARED, "fit"), fit=1)
    for answer in (None, "", "y", "no"):
        submitted, text = _submit(environment, answer)
        assert not submitted and "A fit of study would have to be run again" in text and f"can cost at most ${9 * HOURLY:.2f}" in text
        assert _ledger(root)["jobs"] == {}
    submitted, text = _submit(environment, "yes")
    script = stored(root, "gs://workspace/svpgs/study/launcher/pilot/run_step.sh").read_text()
    assert submitted and "\nREFIT=1\n" in script
    # A fit this list would keep, whose config changed: the job stops at it, and REFIT=1 asks here.
    _finish(root, "study", ("fit",))
    for answer in (None, "no"):
        submitted, text = _submit(environment, answer, REFIT="1", BUDGET_SLOT="train-1")
        assert not submitted and _shown(text)["fit"] == "kept, finished in study"
    assert _submit(environment, "yes", REFIT="1", BUDGET_SLOT="train-1")[0]


def test_a_region_s_finished_fit_is_run_again_only_after_a_person_types_yes(cloud):
    root, environment = cloud
    put(root, "gs://workspace/svpgs/study/run_config.json", json.dumps({"diseases": ["gout"], "disease_likelihood": "bernoulli", "fit_regions": [{"name": "apoe"}, {"name": "hla"}, {"name": "lpa"}]}))
    put(root, "gs://workspace/svpgs/study/run/regions/hla/fit/_KEY", "a-key")
    _finish(root, "study", (*PREPARED, "regions/apoe/fit"))
    submitted, text = _submit(environment, THROUGH="fit")
    assert submitted and _region_fits(text) == {
        "apoe": "kept, finished in study", "lpa": "runs: not finished",
        "hla": "runs: not finished; goes on from what it has saved, or stops if that is of another version, config or input",
    }
    # Another version of the fit, or of a step before it, would repeat that region's.
    for changes in ({"fit": 1}, {"cohort": 0}):
        _finish(root, "study", ("cohort", "regions/apoe/fit"), **changes)
        for answer in (None, "no"):
            submitted, text = _submit(environment, answer, THROUGH="fit", BUDGET_SLOT="train-1")
            assert not submitted and _region_fits(text)["apoe"].startswith("runs: ") and "A fit of study would have to be run again" in text
    assert _submit(environment, "yes", THROUGH="fit", BUDGET_SLOT="train-1")[0]


@pytest.mark.parametrize("begun", ["fit", "fit.partial"])
@pytest.mark.parametrize("staged_by", ["a round", "stage.sh"])
def test_a_begun_fit_that_would_start_again_does_so_only_after_a_person_types_yes(cloud, begun, staged_by):
    """It has saved no model yet, and the traits' tables it was made from are of another version."""
    root, environment = cloud
    _finish(root, "study", PREPARED, **{"phenotypes of diseases": 1})
    put(root, f"gs://workspace/svpgs/study/run/{begun}/_KEY", "a-key")
    named = "with the commit that stage.sh staged then, which the bucket does not name"
    if staged_by == "a round":
        put(root, "gs://workspace/svpgs/study/STAGED_SOURCE", "_rounds/r6\n")
        put(root, "gs://workspace/svpgs/_rounds/r6/round.json", json.dumps({"spec": {"source_commit": "0123abc"}}))
        named = "with commit 0123abc"
    # A job that goes no further than the cohort sets the fit aside too.
    for changes in ({}, {"job": "store", "THROUGH": "cohort"}):
        for answer in (None, "no"):
            submitted, text = _submit(environment, answer, **changes)
            assert not submitted and f"study has begun fit {named}. Only that one can finish it." in text and _ledger(root)["jobs"] == {}
    assert _shown(_submit(environment, "no")[1])["fit"] == "runs: not finished; begun, and would start again"
    submitted, _text = _submit(environment, "yes")
    assert submitted and "\nREFIT=1\n" in stored(root, "gs://workspace/svpgs/study/launcher/pilot/run_step.sh").read_text()


def test_a_run_whose_base_has_begun_a_fit_says_so_and_starts(cloud):
    """Its own fit is another: the base's stays as it is, to be finished by the source it was begun with."""
    root, environment = cloud
    _finish(root, "base", PREPARED)
    put(root, "gs://workspace/svpgs/base/run/fit/_KEY", "a-key")
    submitted, text = _submit(environment, BASE_RUN="base")
    assert submitted and "The fit begun in base is not finished there, and a run based on it fits anew." in text
    _finish(root, "base", ("fit",))
    submitted, text = _submit(environment, BASE_RUN="base", BUDGET_SLOT="train-1")
    assert submitted and "fit begun in base" not in text


@pytest.mark.parametrize("record, why", [
    ({"key": "k", "versions": {"store": 0}}, "(finished by another version of the code)"), ({"key": "k"}, "(finished, but its record names no version; restamp_steps.py"),
])
def test_a_finished_store_of_another_version_or_none_stops_the_job_before_it_starts(cloud, record, why):
    root, environment = cloud
    _finish(root, "study", PREPARED)
    put(root, "gs://workspace/svpgs/study/run/store/_COMPLETE.json", json.dumps(record))
    submitted, text = _submit(environment, "yes")
    assert not submitted and f"svpgs/study/run/store is not kept {why}" in text and _ledger(root)["jobs"] == {}


def test_a_source_that_is_not_staged_starts_no_job(cloud):
    _root, environment = cloud
    submitted, text = _submit(environment, STAGED_SOURCE="_rounds/r2")
    assert not submitted and "svpgs/_rounds/r2/source is not staged" in text
