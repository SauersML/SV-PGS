"""The keys of the pipeline's steps (``all_of_us.run.step_key``): a finished step keeps its key until its version is
raised, its inputs change or a step it reads is made again, and is made again on each of these."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from all_of_us import direct_sv, pipeline, samples, store as store_step
from all_of_us.config import WorkspaceConfig
from all_of_us.pipeline import _STEPS, run_pipeline
from all_of_us.run import COMPLETE_FILE, KEY_FILE, STEP_NAMES, STEP_VERSIONS, step_key, step_versions
from tests.workspace import BUDGET, _bindings, _Recorder, before_the_fit, fitting  # noqa: F401  (fixtures)

TRUTH: dict[str, object] = {"truth_calls": "/truth/{chromosome}.vcf.gz"}
"""What a config changes to have truth calls."""


def _config(monkeypatch: pytest.MonkeyPatch, lists: str, **changes) -> WorkspaceConfig:
    """A whole-genome run's config for the trait ``lists`` it names, its input files' digests replaced by their names."""
    for name in ("bytes_digest", "genotype_file_fingerprint"):
        for module in (direct_sv, pipeline, samples, store_step):
            monkeypatch.setattr(module, name, lambda path: Path(path).name, raising=False)
    monkeypatch.setattr(store_step, "_store_sample_layout", lambda config: "layout")
    monkeypatch.setenv("WORKSPACE_CDR", "aou_workspace.cdr_dataset")
    return WorkspaceConfig.from_mapping({
        "run_directory": "/run", "marker_directory": "/markers", "chromosomes": ["chr21", "chr22"],
        "imputed_halves": [{"label": "A", "batches": ["001", "002"], "batch_path": "/a/{chromosome}.{batch}.bcf"}],
        "truth_calls": None, "strata_directory": "/strata",
        "bubble_split": "/bubbles/{chromosome}.vcf.gz", "genetic_map": "/maps/{chromosome}.map", "tandem_repeats": "/repeats.bed.gz",
        "gene_annotation": "/genes.gtf.gz", "crosswalk": "/crosswalk.tsv", "crosswalk_columns": ["research_id", "sequencing_id"],
        "ancestry": "/ancestry.tsv", "relatedness": "/relatedness.tsv", "relatedness_columns": ["i.s", "j.s", "kin"],
        "diseases": ["type2_diabetes"] if "diseases" in lists else [], "traits": ["ldl_cholesterol"] if "traits" in lists else [],
        "fold_count": 5, "seed": 7, "codec": "zstd", "export": ["accuracy.tsv"],
        "direct_sv": {"gatksv_calls": "/gatksv/{chromosome}.vcf.gz"}, "disease_likelihood": "bernoulli",
        **changes,
    })


BEFORE_FIT = STEP_NAMES[:STEP_NAMES.index("fit")]


def _finish(config: WorkspaceConfig, client) -> dict[str, bytes]:
    """The run's steps before the fit finished, and each one's record."""
    run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through=BEFORE_FIT[-1])
    return {name: (config.run_directory / name / COMPLETE_FILE).read_bytes() for name in BEFORE_FIT}


def _set_aside(config: WorkspaceConfig) -> set[str]:
    return {path.name.partition(".superseded-")[0] for path in config.run_directory.glob("*.superseded-*")}


def _raise(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setitem(STEP_VERSIONS, name, STEP_VERSIONS[name] + 1)


def _keys(config: WorkspaceConfig) -> dict[str, str]:
    keys: dict[str, str] = {}
    for step in _STEPS:
        keys[step.name] = step_key(step, config, keys)
    return keys


def test_a_raised_version_moves_the_step_s_key_and_those_of_the_steps_that_read_it(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(monkeypatch, "diseases and traits")
    before = _keys(config)
    for raised in STEP_NAMES:
        moved = {raised}
        for step in _STEPS:
            if moved & set(step.upstream):
                moved.add(step.name)
        with monkeypatch.context() as patch:
            _raise(patch, "phenotypes of traits" if raised == "phenotypes" else raised)
            after = _keys(config)
        assert {name for name in STEP_NAMES if after[name] != before[name]} == moved


@pytest.mark.parametrize("step, key, changes, untouched", [
    ("phenotypes", "diseases", {}, "store"), ("store", "truth_calls", TRUTH, "phenotypes"),
])
def test_a_change_to_what_a_step_makes_of_one_key_moves_only_the_runs_that_set_it(
    monkeypatch: pytest.MonkeyPatch, step: str, key: str, changes: dict, untouched: str,
) -> None:
    having, lacking = _config(monkeypatch, "diseases", **changes), _config(monkeypatch, "traits")
    before = _keys(having), _keys(lacking)
    _raise(monkeypatch, f"{step} of {key}")
    after = _keys(having), _keys(lacking)
    assert after[1] == before[1] and after[0][step] != before[0][step] and after[0][untouched] == before[0][untouched]


@pytest.mark.parametrize("changes, conditions", [({}, ()), (TRUTH, ("truth_calls",))])
def test_a_store_s_record_names_the_version_of_each_condition_its_run_meets(monkeypatch: pytest.MonkeyPatch, changes: dict, conditions: tuple[str, ...]) -> None:
    store = next(step for step in _STEPS if step.name == "store")
    versions = step_versions(store, _config(monkeypatch, "diseases", **changes))
    assert tuple(versions) == ("store", *(f"store of {condition}" for condition in conditions))


def test_a_raised_version_makes_the_step_and_those_that_read_it_again(fitting, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """On a finished run: the steps before the raised one stand untouched; it and the steps that read it are made again,
    their earlier outputs set aside, and the next run finds them finished. A store is never converted over a finished
    one: the run stops before anything moves."""
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    first = _finish(config, client)
    _raise(monkeypatch, "cohort")
    second = _finish(config, client)
    assert {name for name in BEFORE_FIT if first[name] != second[name]} == _set_aside(config) == {"cohort", "measurement", "direct_sv"}
    assert json.loads(second["cohort"])["versions"] == {"cohort": STEP_VERSIONS["cohort"]}
    assert _finish(config, client) == second
    _raise(monkeypatch, "store")
    with pytest.raises(RuntimeError, match="store holds a finished store.*the store step.*move it away"):
        _finish(config, client)
    assert {name: (config.run_directory / name / COMPLETE_FILE).read_bytes() for name in BEFORE_FIT} == second


def test_a_finished_step_counts_under_the_key_in_its_record(fitting) -> None:  # noqa: F811
    """A store that a person checked and gave today's key in its record is kept, whatever key it was begun under."""
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    first = _finish(config, client)
    (config.run_directory / "store" / KEY_FILE).write_text("of other code")
    assert _finish(config, client) == first and _set_aside(config) == set()


def test_a_store_filled_by_the_older_rule_is_kept_and_the_run_says_so(fitting, caplog: pytest.LogCaptureFixture) -> None:  # noqa: F811
    """A store that older code finished, whose record names no rule, and one that it only began."""
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    store = config.run_directory / "store"
    line = "missing calls were filled by the older rule"
    with caplog.at_level("INFO", logger="all_of_us.pipeline"):
        first = _finish(config, client)
        assert line not in caplog.text
        record = json.loads(first["store"])
        assert record["summary"].pop("no_call_fill") == [store_step.NO_CALL_FILL]
        (store / COMPLETE_FILE).write_text(json.dumps(record))
        assert _finish(config, client) == {**first, "store": json.dumps(record).encode()} and caplog.text.count(line) == 1

        (store / COMPLETE_FILE).unlink()
        facts = json.loads((store / "chromosomes/chr21.json").read_text())
        del facts["no_call_fill"]
        (store / "chromosomes/chr21.json").write_text(json.dumps(facts))
        finished = _finish(config, client)
        assert {**finished, "store": first["store"]} == first and caplog.text.count(line) == 2
    assert "its ancestry group's own mean" in json.loads(finished["store"])["summary"]["no_call_fill"] and _set_aside(config) == set()


def test_a_store_whose_record_names_no_version_stops_the_run_and_stays(fitting) -> None:  # noqa: F811
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    first = _finish(config, client)
    record = config.run_directory / "store" / COMPLETE_FILE
    old = json.dumps({**{name: value for name, value in json.loads(first["store"]).items() if name != "versions"}, "key": "of other code"})
    record.write_text(old)
    with pytest.raises(RuntimeError, match="store holds a finished store.*takes days to convert"):
        _finish(config, client)
    assert record.read_text() == old and _set_aside(config) == set()
