"""What submit.py says of a run's steps before it starts a job, and its question before a finished fit is run again, against
tests/fake_gcloud.py."""
import json
from pathlib import Path

import pytest

from launcher.workspace.cloud import PREPARED, STEPS, step_versions
from launcher.workspace.submit import STRATA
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


def test_every_file_that_the_config_names_and_that_is_not_there_is_named_before_anything_is_paid(cloud):
    root, environment = cloud
    config = {
        "chromosomes": ["chr19", "chr20"], "disease_likelihood": "bernoulli", "run_directory": "/mnt/disks/run/svpgs", "marker_directory": "/mnt/disks/ops/markers",
        "imputed_halves": [{"label": half, "batches": batches, "batch_path": f"/mnt/disks/imputed/{half}/{{chromosome}}/{{batch}}.bcf"} for half, batches in (("A", ["1", "2"]), ("B", ["7"]))],
        "strata_directory": "/mnt/disks/imputed/strata", "bubble_split": "/mnt/disks/panel/{chromosome}.bcf", "truth_calls": None, "crosswalk": "/mnt/disks/ops/copy/crosswalk.tsv",
        "direct_sv": {"gatksv_calls": "/mnt/disks/cdr/sv/{chromosome}.vcf.gz"}, "traits": [{"name": "mine", "table": "/home/me/mine.tsv"}],
    }
    put(root, "gs://workspace/svpgs/study/run_config.json", json.dumps(config))
    there = [f"imputed-bucket/A/{chromosome}/{batch}.bcf" for chromosome in config["chromosomes"] for batch in "12"]
    there += [f"imputed-bucket/B/{chromosome}/7.bcf" for chromosome in config["chromosomes"]]
    there += [f"imputed-bucket/strata/{name.format(chromosome=chromosome)}" for chromosome in config["chromosomes"] for name in STRATA]
    there += [f"{place}/{chromosome}{end}" for chromosome in config["chromosomes"] for place, end in (("panel-bucket", ".bcf"), ("cdr-bucket/v8/sv", ".vcf.gz"))]
    there += ["workspace/copy/crosswalk.tsv"]
    lacking = {"imputed-bucket/A/chr20/2.bcf", "imputed-bucket/strata/_done/chr19.json", "cdr-bucket/v8/sv/chr20.vcf.gz"}
    for name in set(there) - lacking:
        put(root, f"gs://{name}", "")
    submitted, text = _submit(environment)
    assert not submitted and "4 files that this job reads are not where study's run config names them" in text and "/home/me/mine.tsv (the job sees only /mnt/disks/ops" in text
    assert all(f"gs://{name}" in text for name in lacking) and not any(f"gs://{name};" in text for name in set(there) - lacking) and _ledger(root)["jobs"] == {}
    assert "storage ls --billing-project=test-project gs://cdr-bucket/v8/sv/" in (root / "calls.log").read_text().splitlines()
    for name in lacking:
        put(root, f"gs://{name}", "")
    put(root, "gs://workspace/svpgs/study/run_config.json", json.dumps({**config, "traits": []}))
    # A folder that this person can't list stops nothing: the job's account may see it.
    submitted, text = _submit(environment, FAKE_NO_LOGIN="--billing-project")
    assert submitted and "gs://cdr-bucket/v8/sv couldn't be listed, so its 2 files weren't looked for" in text
    assert _submit(environment, BUDGET_SLOT="again")[0]


def test_a_run_whose_staging_broke_off_has_no_config_and_starts_nothing(cloud):
    root, environment = cloud
    stored(root, "gs://workspace/svpgs/study/run_config.json").unlink()
    submitted, text = _submit(environment)
    assert not submitted and "run_config.json is not there. stage.sh sends it last" in text


def _shown(text: str) -> dict:
    return {line.split()[0]: line.split(maxsplit=1)[1] for line in text.splitlines() if line.startswith("  ") and line.split()[0] in STEPS}


def _region_fits(text: str) -> dict:
    return {line.split("/")[1]: line.split(maxsplit=1)[1] for line in text.splitlines() if line.startswith("  regions/") and line.split()[0].endswith("/fit")}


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


@pytest.mark.parametrize("record, why", [
    ({"key": "k", "versions": {"store": 0}}, "(finished by another version of the code)"), ({"key": "k"}, "(finished, but its record names no version; restamp_steps.py"),
])
def test_a_finished_store_of_another_version_or_none_stops_the_job_before_it_starts(cloud, record, why):
    root, environment = cloud
    _finish(root, "study", PREPARED)
    put(root, "gs://workspace/svpgs/study/run/store/_COMPLETE.json", json.dumps(record))
    submitted, text = _submit(environment, "yes")
    assert not submitted and f"svpgs/study/run/store is not kept {why}" in text and _ledger(root)["jobs"] == {}
