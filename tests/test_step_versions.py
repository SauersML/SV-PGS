"""The keys of the pipeline's steps (``workspace_pipeline.step_key``, ``step_codes``): a finished step keeps its key until its version is
raised, its inputs change or a step it reads is made again, and is made again on each of these."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from sv_pgs import restart_store, workspace_pipeline
from sv_pgs.workspace_pipeline import COMPLETE_FILE, STEP_NAMES, WorkspaceConfig, run_pipeline
from tests.test_workspace_pipeline import BUDGET, _bindings, _Recorder, before_the_fit, fitting, workspace  # noqa: F401  (fixtures)

RECORDED, *LATER = json.loads((Path(__file__).parent / "data" / "step_keys.json").read_text(encoding="utf-8"))
"""The keys of each step at version 1 by the run's trait lists, from the driver that keyed a step by its source, for
``_config``'s run with every input file named by its file name; ``LATER``, those of later sources that write the same."""


def _config(monkeypatch: pytest.MonkeyPatch, lists: str) -> WorkspaceConfig:
    """A whole-genome run's config for one of RECORDED's trait lists, its input files' digests replaced by their names."""
    for name in ("_file_digest", "genotype_file_fingerprint"):
        monkeypatch.setattr(workspace_pipeline, name, lambda path: Path(path).name)
    monkeypatch.setattr(workspace_pipeline, "_store_sample_layout", lambda config: "layout")
    monkeypatch.setenv("WORKSPACE_CDR", "aou_workspace.cdr_dataset")
    return WorkspaceConfig.from_mapping({
        "run_directory": "/run", "marker_directory": "/markers", "chromosomes": ["chr21", "chr22"],
        "imputed_halves": [{"label": "A", "batches": ["001", "002"], "batch_path": "/a/{chromosome}.{batch}.bcf"}],
        "truth_calls": "/truth/{chromosome}.vcf.gz", "imputation_reference_ids": "/reference_ids.tsv", "strata_directory": "/strata",
        "bubble_split": "/bubbles/{chromosome}.vcf.gz", "genetic_map": "/maps/{chromosome}.map", "tandem_repeats": "/repeats.bed.gz",
        "gene_annotation": "/genes.gtf.gz", "crosswalk": "/crosswalk.tsv", "crosswalk_columns": ["research_id", "sequencing_id"],
        "ancestry": "/ancestry.tsv", "relatedness": "/relatedness.tsv", "relatedness_columns": ["i.s", "j.s", "kin"],
        "diseases": ["type2_diabetes"] if "diseases" in lists else [], "traits": ["ldl_cholesterol"] if "traits" in lists else [],
        "fold_count": 5, "seed": 7, "codec": "zstd", "export": ["accuracy.tsv"],
        "direct_sv": {"gatksv_calls": "/gatksv/{chromosome}.vcf.gz", "read_depth_cnv_calls": None, "ctyper_copy_numbers": None,
                      "cn_estimator_copy_numbers": None, "truth_copy_numbers": None},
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


def test_a_change_to_one_list_s_phenotypes_moves_only_the_runs_that_have_it(monkeypatch: pytest.MonkeyPatch) -> None:
    diseases, traits = _config(monkeypatch, "diseases"), _config(monkeypatch, "traits")
    before = _keys(diseases), _keys(traits)
    _raise(monkeypatch, "phenotypes of diseases")
    after = _keys(diseases), _keys(traits)
    assert after[1] == before[1] and after[0]["phenotypes"] != before[0]["phenotypes"] and after[0]["store"] == before[0]["store"]


def test_the_digests_of_version_1_go_when_a_version_is_raised() -> None:
    for versions, first in (
        (workspace_pipeline.STEP_VERSIONS, workspace_pipeline.FIRST_VERSIONS), (restart_store.UNIT_VERSIONS, restart_store.FIRST_VERSIONS),
    ):
        assert {name for label in first for name in label.split(" and ")} == {name for name, version in versions.items() if version == 1}
    assert tuple(dict.fromkeys(name.partition(" of ")[0] for name in workspace_pipeline.STEP_VERSIONS)) == STEP_NAMES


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
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "diseases": []})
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
