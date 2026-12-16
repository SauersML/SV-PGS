"""The keys of the pipeline's steps (``workspace_pipeline.step_key``, ``step_codes``): a finished step keeps its key until its version is
raised, its inputs change or a step it reads is made again, and is made again on each of these."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sv_pgs import restart_store, workspace_pipeline
from sv_pgs.config import VariantClass
from sv_pgs.workspace_pipeline import COMPLETE_FILE, STEP_NAMES, WorkspaceConfig, run_pipeline
from tests import test_workspace_pipeline as made_up
from tests.test_workspace_pipeline import BUDGET, _bindings, _Recorder, before_the_fit, fitting, workspace  # noqa: F401  (fixtures)

RECORDED, *LATER = json.loads((Path(__file__).parent / "data" / "step_keys.json").read_text(encoding="utf-8"))
"""The keys of each step before the fit at version 1 by the run's trait lists, from the driver that keyed a step by its source, for
``_config``'s run with every input file named by its file name; ``LATER``, those of later sources that write the same."""


TRUTH: dict[str, object] = {"truth_calls": "/truth/{chromosome}.vcf.gz"}
"""What a config changes to have truth calls."""


def _config(monkeypatch: pytest.MonkeyPatch, lists: str, **changes) -> WorkspaceConfig:
    """A whole-genome run's config for one of RECORDED's trait lists, its input files' digests replaced by their names."""
    for name in ("_file_digest", "genotype_file_fingerprint"):
        monkeypatch.setattr(workspace_pipeline, name, lambda path: Path(path).name)
    monkeypatch.setattr(workspace_pipeline, "_store_sample_layout", lambda config: "layout")
    monkeypatch.setenv("WORKSPACE_CDR", "aou_workspace.cdr_dataset")
    return WorkspaceConfig.from_mapping({
        "run_directory": "/run", "marker_directory": "/markers", "chromosomes": ["chr21", "chr22"],
        "imputed_halves": [{"label": "A", "batches": ["001", "002"], "batch_path": "/a/{chromosome}.{batch}.bcf"}],
        "truth_calls": None, "imputation_reference_ids": None, "strata_directory": "/strata",
        "bubble_split": "/bubbles/{chromosome}.vcf.gz", "genetic_map": "/maps/{chromosome}.map", "tandem_repeats": "/repeats.bed.gz",
        "gene_annotation": "/genes.gtf.gz", "crosswalk": "/crosswalk.tsv", "crosswalk_columns": ["research_id", "sequencing_id"],
        "ancestry": "/ancestry.tsv", "relatedness": "/relatedness.tsv", "relatedness_columns": ["i.s", "j.s", "kin"],
        "diseases": ["type2_diabetes"] if "diseases" in lists else [], "traits": ["ldl_cholesterol"] if "traits" in lists else [],
        "fold_count": 5, "seed": 7, "codec": "zstd", "export": ["accuracy.tsv"],
        "direct_sv": {"gatksv_calls": "/gatksv/{chromosome}.vcf.gz"},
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
    monkeypatch.setitem(workspace_pipeline.STEP_VERSIONS, name, workspace_pipeline.STEP_VERSIONS[name] + 1)


def _keys(config: WorkspaceConfig) -> dict[str, str]:
    keys: dict[str, str] = {}
    for step in workspace_pipeline._STEPS:
        keys[step.name] = workspace_pipeline.step_key(step, step.inputs(config), keys, workspace_pipeline.step_codes(step, config)[0])
    return keys


@pytest.mark.parametrize("lists", RECORDED)
def test_a_step_finished_before_versions_keeps_its_key(monkeypatch: pytest.MonkeyPatch, lists: str) -> None:
    """Every step still at version 1, as is every step it reads, has the key its source gave it: a run finished then
    makes none of them again. A raised version leaves this test, with the steps that read it."""
    config = _config(monkeypatch, lists)
    keys = _keys(config)
    kept: list[str] = []
    for step in workspace_pipeline._STEPS:
        if set(workspace_pipeline.step_versions(step, config).values()) == {1} and set(step.upstream) <= set(kept):
            kept.append(step.name)
    assert {name: keys[name] for name in kept} == {name: RECORDED[lists][name] for name in kept}


@pytest.mark.parametrize("lists", RECORDED)
@pytest.mark.parametrize("source", range(len(LATER)))
def test_a_step_finished_by_a_later_source_before_versions_is_kept(monkeypatch: pytest.MonkeyPatch, lists: str, source: int) -> None:
    """Each key such a source gave a step still at version 1 is one the runner takes for that step, read from the keys
    themselves: what ``step_codes`` accepts is not asked of ``step_codes``."""
    config, recorded = _config(monkeypatch, lists), LATER[source][lists]
    kept: list[str] = []
    for step in workspace_pipeline._STEPS:
        if set(workspace_pipeline.step_versions(step, config).values()) == {1} and set(step.upstream) <= set(kept):
            inputs = step.inputs(config)
            assert recorded[step.name] in {workspace_pipeline.step_key(step, inputs, recorded, code) for code in workspace_pipeline.step_codes(step, config)}, step.name
            kept.append(step.name)
    assert kept


def test_a_raised_version_moves_the_step_s_key_and_those_of_the_steps_that_read_it(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(monkeypatch, "diseases and traits")
    before = _keys(config)
    for raised in STEP_NAMES:
        moved = {raised}
        for step in workspace_pipeline._STEPS:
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
    store = next(step for step in workspace_pipeline._STEPS if step.name == "store")
    versions = workspace_pipeline.step_versions(store, _config(monkeypatch, "diseases", **changes))
    assert tuple(versions) == ("store", *(f"store of {condition}" for condition in conditions))


def test_the_digests_of_version_1_go_when_a_version_is_raised() -> None:
    """But for those of a step of version 2 that asks whether what version 1 finished stands."""
    checked = {step.name for step in workspace_pipeline._STEPS if step.first_stands is not None}
    assert all(workspace_pipeline.STEP_VERSIONS[name] == 2 and name in workspace_pipeline.FIRST_VERSIONS for name in checked)
    before_fit = {name: version for name, version in workspace_pipeline.STEP_VERSIONS.items() if name.partition(" of ")[0] in BEFORE_FIT}
    for versions, first in ((before_fit, workspace_pipeline.FIRST_VERSIONS), (restart_store.UNIT_VERSIONS, restart_store.FIRST_VERSIONS)):
        assert {name for label in first for name in label.split(" and ")} - checked == {name for name, version in versions.items() if version == 1}
    assert workspace_pipeline.STEP_VERSIONS["fit"] > 1 and tuple(dict.fromkeys(name.partition(" of ")[0] for name in workspace_pipeline.STEP_VERSIONS)) == STEP_NAMES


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
    assert json.loads(second["cohort"])["versions"] == {"cohort": workspace_pipeline.STEP_VERSIONS["cohort"]}
    assert _finish(config, client) == second
    _raise(monkeypatch, "store")
    with pytest.raises(RuntimeError, match="store holds a finished store.*the store step.*move it away.*FIRST_VERSIONS"):
        _finish(config, client)
    assert {name: (config.run_directory / name / COMPLETE_FILE).read_bytes() for name in BEFORE_FIT} == second


def test_steps_finished_under_an_earlier_digest_are_kept_where_it_is_one_of_version_1_s(workspace) -> None:  # noqa: F811
    """A run whose steps before the fit were each finished by an earlier source, every record keyed by that source's
    digests and by its upstream records' keys: all are kept as they are, and a step made after them reads them as any
    other run's. A record of a digest that is none of version 1's is made again. A raised step has no earlier digest and
    keeps its own."""
    synthetic, client = workspace
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "diseases": [], "truth_calls": None, "imputation_reference_ids": None})
    current = _finish(config, client)
    steps = [step for step in workspace_pipeline._STEPS if step.name in BEFORE_FIT]
    raised = {step.name for step in steps if set(workspace_pipeline.step_versions(step, config).values()) != {1}}
    assert raised < set(BEFORE_FIT)

    def rewrite(code_of) -> dict[str, bytes]:
        keys: dict[str, str] = {}
        for step in steps:
            path = config.run_directory / step.name / COMPLETE_FILE
            keys[step.name] = workspace_pipeline.step_key(step, step.inputs(config), keys, code_of(step))
            path.write_text(json.dumps({**json.loads(path.read_text()), "key": keys[step.name]}))
        return {step.name: (config.run_directory / step.name / COMPLETE_FILE).read_bytes() for step in steps}

    for position in (1, -1):
        written = rewrite(lambda step: workspace_pipeline.step_codes(step, config)[0 if step.name in raised else position])
        assert {name for name in BEFORE_FIT if json.loads(written[name])["key"] == json.loads(current[name])["key"]} <= raised
        assert _finish(config, client) == written and not _set_aside(config)
    (config.run_directory / "direct_sv").rename(config.run_directory / "moved")
    assert json.loads(_finish(config, client)["direct_sv"])["key"] == json.loads(current["direct_sv"])["key"]
    rewrite(lambda step: "another source" if step.name == "cohort" else workspace_pipeline.step_codes(step, config)[-1])
    remade = _finish(config, client)
    assert _set_aside(config) == {"cohort", "measurement", "direct_sv"}
    assert all(json.loads(remade[name])["key"] == json.loads(current[name])["key"] for name in ("cohort", "measurement", "direct_sv"))


@pytest.mark.parametrize("ref, alt, sv_length, stands", [("AC", "GT", None, True), ("CAG", "CTG", None, False), ("CAG", "CTG", 0, False)])
def test_a_popped_store_of_version_1_is_kept_where_version_2_writes_the_same(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, ref: str, alt: str, sv_length: int | None, stands: bool,
) -> None:
    """Version 1 typed an SNV that REF and ALT write with the same bases around it as a complex event. A store without one is
    kept with every step after it; one that holds it stops the run before anything moves, and the log says why."""
    monkeypatch.setattr(made_up, "RECORDS", (*made_up.RECORDS, (7000, ref, alt, 1, 1, sv_length)))
    synthetic, client = made_up.make_workspace(tmp_path, monkeypatch)
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "truth_calls": None, "imputation_reference_ids": None})
    typed = workspace_pipeline.variant_class_and_length

    def first_typed(**record) -> tuple[VariantClass, float]:
        variant_class, length = typed(**record)
        return (VariantClass.OTHER_COMPLEX_SV if variant_class == VariantClass.SNV and len(record["ref"]) > 1 else variant_class), length

    with monkeypatch.context() as patch:
        patch.setitem(workspace_pipeline.STEP_VERSIONS, "store", 1)
        patch.setattr(workspace_pipeline, "variant_class_and_length", first_typed)
        finished = _finish(config, client)
    assert json.loads(finished["store"])["versions"] == {"store": 1}

    def check(remade: set[str]) -> None:
        written = {name: (config.run_directory / name / COMPLETE_FILE).read_bytes() for name in BEFORE_FIT}
        if stands:
            assert {name for name, record in _finish(config, client).items() if record != written[name]} == remade == _set_aside(config)
        else:
            with pytest.raises(RuntimeError, match="store holds a finished store"):
                _finish(config, client)
            assert "it has to be converted again" in caplog.text
            assert {name: (config.run_directory / name / COMPLETE_FILE).read_bytes() for name in BEFORE_FIT} == written and not _set_aside(config)

    check(remade=set())
    # As a source from before steps had versions finished it: no versions in its record, and its key by another of the digests.
    # The steps that read it here were made after the first, so where it is kept they are made again.
    store = next(step for step in workspace_pipeline._STEPS if step.name == "store")
    record = {name: value for name, value in json.loads(finished["store"]).items() if name != "versions"}
    record["key"] = workspace_pipeline.step_key(store, store.inputs(config), {}, workspace_pipeline.FIRST_VERSIONS["store"][-1])
    assert record["key"] != json.loads(finished["store"])["key"]
    (config.run_directory / "store" / COMPLETE_FILE).write_text(json.dumps(record))
    check(remade={"measurement", "direct_sv"})


def test_a_plain_store_of_version_1_is_not_kept_and_a_finishing_run_reads_no_store(monkeypatch: pytest.MonkeyPatch) -> None:
    plain = _config(monkeypatch, "diseases", strata_directory=None, bubble_split=None)
    for config, finish in ((plain, False), (_config(monkeypatch, "diseases"), True)):
        assert workspace_pipeline._first_store_stands(SimpleNamespace(config=config, finish=finish), Path("/run/store")) == finish
