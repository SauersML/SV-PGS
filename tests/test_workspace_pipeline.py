"""The in-workspace pipeline on a made-up workspace (tests/workspace.py): whole runs, what a later one repeats, and what stops one."""
from __future__ import annotations

import dataclasses
import inspect
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from all_of_us import cli, measurement_model, output_tables
from all_of_us.config import ARMS, BASELINE_DIRECTORY, REGIONS_DIRECTORY, WorkspaceBindings, WorkspaceConfig
from all_of_us.direct_sv import final_store
from all_of_us.fit import fit_budget, region_records, structural_records
from all_of_us.held_out import write_baseline_scores
from all_of_us.mirror import push
from all_of_us.output_tables import check_exportable, read_table
from all_of_us.people import read_cohort
from all_of_us.phenotypes import prepare_sample_table, write_own_table
from all_of_us.trait_definitions import disease_named, trait_named
from all_of_us.trait_queries import phenotype_fingerprint
from all_of_us.pipeline import _STEPS, _stop_before_repeating, run_pipeline
from all_of_us.report import OF_DISEASES
from all_of_us.run import COMPLETE_FILE, KEY_FILE, RESTART_DIRECTORY, Run, STEP_NAMES, STEP_VERSIONS, TABLES, read_config, step_versions
from all_of_us.traits import phenotype_inputs, phenotypes_step
from benchmarks import profile_log
from benchmarks.bench_real import aou_rivals
from launcher.workspace.cloud import same_versions
from sv_pgs import artifact, fit_model
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import DosageStore, HalfSamples, VARIANT_CLASS_LEGEND, encode_dosage_milli
from sv_pgs.finished import RECORD, Unit, facts, read_record
from sv_pgs.fit_model import FitRequest
from sv_pgs.memory_broker import TooLittleMemory
from tests.directory_remote import DirectoryRemote
from tests.oracles import without_background
from tests.workspace import (  # noqa: F401 (fixtures)
    BUDGET,
    CHROMOSOMES,
    RECORDS,
    TRUTH,
    UNKNOWN_CODE,
    _Fitted,
    _Recorder,
    _artifact_bindings,
    _assert_finished_outputs,
    _assert_postfit_outputs,
    _bindings,
    _completed_at,
    _fail,
    _finished_outputs,
    _load_model,
    _persons,
    _predict,
    _reported_info,
    _research_of,
    _save_model,
    _sequencing_names,
    before_the_fit,
    fitting,
    workspace,
)


def test_the_production_bindings_hand_the_fit_step_s_request_to_the_real_fitter() -> None:
    """No stand-in: the modules the run imports are the real ones, and ``fit`` takes the ``FitRequest`` the fit step
    builds, so the step's call cannot drift from the fitter's input."""
    from all_of_us.config import workspace_bindings

    bindings = workspace_bindings()
    assert bindings.fit is fit_model.fit and bindings.save_model is artifact.save_model
    assert bindings.load_model is artifact.load_model and bindings.predict is artifact.predict_models
    assert bindings.load_measurement_model == measurement_model.MeasurementModel.load
    (parameter,) = inspect.signature(fit_model.fit).parameters.values()
    assert parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD and parameter.default is inspect.Parameter.empty
    # The request the fit step builds is the fitter's own class, not a copy of its fields.
    assert FitRequest is fit_model.FitRequest is FitRequest


def test_a_run_with_the_package_s_own_fit_does_nothing_the_second_time_but_look_at_its_inputs(workspace, capsys) -> None:
    """The one run here with the real measurement model, fit and scorer. Started again it reuses every step, and a reused step takes no time for
    anything but its key and what its input files are: at full size, genotypes that are read for nothing cost hours."""
    from all_of_us.config import workspace_bindings

    synthetic, client = workspace
    config = WorkspaceConfig.from_mapping(synthetic.raw | {
        "cross_fit": False, "direct_sv": {"gatksv_calls": synthetic.gatksv_pattern},
        "panel": {"primary_fold": 0, "weights": {name: 1.0 for name in synthetic.raw["diseases"] + synthetic.raw["traits"]}},
    })
    logs = []
    for _start in range(2):
        run_pipeline(config, dataclasses.replace(workspace_bindings(), bigquery_client=lambda: client), BUDGET)
        logs.append(capsys.readouterr().err.splitlines())
    first, second = (profile_log.parse(log).phases for log in logs)
    for phases, state in ((first, "computed"), (second, "reused")):
        assert [(phase.name, phase.extra["state"]) for phase in phases if phase.name.startswith("step_")] == [(f"step_{step}", state) for step in STEP_NAMES]
    assert sum("] stage2 wiring: group " in line for line in logs[0]) == 4  # two traits, each with and without SVs
    assert sum(int(phase.extra["models"]) for phase in first if phase.name == "score_batch") == 4
    looks = {f"{step}_key" for step in STEP_NAMES} | {"bytes_digest", "genotype_file_fingerprint"}
    assert {phase.name for phase in second if not phase.name.startswith("step_")} <= looks


def test_a_dry_run_builds_every_step_from_synthetic_inputs(workspace) -> None:
    synthetic, client = workspace
    recorder = _Recorder()
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    summaries = run_pipeline(config, _bindings(recorder, client), BUDGET)
    run = config.run_directory
    assert tuple(summaries) == STEP_NAMES and all((run / step / "_COMPLETE.json").is_file() for step in STEP_NAMES)
    assert {path.name.split("_", 1)[1] for path in config.marker_directory.iterdir()} >= {f"{step}_completed" for step in STEP_NAMES}

    # Cohort rows: each truth row wins over its imputed row; 5010, which duplicates 7003's genome, is dropped.
    rows = {row.split("\t")[0]: row.split("\t") for row in (run / "samples" / "rows.tsv").read_text().splitlines()[1:]}
    assert {person for person, row in rows.items() if row[1] == "long_read"} == set(TRUTH)
    assert "5010" not in rows and rows["5020"][5] == rows["5021"][5]
    # Second-degree relatives form one family; a pair below the KING second-degree bound does not.
    assert rows["5020"][6] == rows["5021"][6] and rows["5030"][6] != rows["5031"][6]

    # The store: typed half manifests, background-corrected imputed codes, long-read hard calls.
    with DosageStore.open(run / "store" / "store") as store:
        halves = store.half_samples()
        assert [half.namespace for half in halves] == ["dragen_sample", "dragen_sample", "research_id"]
        assert halves[2] == HalfSamples("research_id", TRUTH)
        names = [name for batch in _sequencing_names()[0] for name in batch]
        stored = store.read_codes(0, len(RECORDS), np.arange(len(names)))
        milli = np.rint(np.column_stack([synthetic.dosages[("chr21", _research_of(name))] for name in names]) * 1000).astype(np.uint16)
        kept = np.array([min(10, record[4]) for record in RECORDS])
        carrying = np.array([1, 2, 2, 1, 1, 8, 1, 1, 1])
        np.testing.assert_array_equal(stored, encode_dosage_milli(without_background(milli, kept, carrying)))
        truth_codes = store.read_codes(0, len(RECORDS), np.arange(store.n_samples - len(TRUTH), store.n_samples))
        called = np.column_stack([synthetic.genotypes[("chr21", person)] for person in TRUTH]) * 127
        # 7002's no-call at the first record is filled with its group's measured mean; every call is its ALT count.
        assert truth_codes[0, 1] != 255
        np.testing.assert_array_equal(np.delete(truth_codes[0], 1), np.delete(called[0], 1))
        np.testing.assert_array_equal(truth_codes[1:], called[1:])
        table = store.variant_table
        classes = [VARIANT_CLASS_LEGEND[code] for code in table.variant_class[: len(RECORDS)]]
        assert classes == ["snv", "deletion", "insertion", "deletion", "insertion", "deletion", "str_vntr_repeat", "snv", "insertion"]
        assert table.group_first[: len(RECORDS)].tolist() == [0, 1, 1, 3, 3, 3, 6, 7, 8]
        assert table.annotations["n_paths_total"][: len(RECORDS)].tolist() == [record[4] for record in RECORDS]
        assert table.annotations["in_gene"][: len(RECORDS)].tolist() == [0, 1, 1, 1, 1, 1, 0, 0, 0]
        assert table.annotations["in_exon"][: len(RECORDS)].tolist() == [0, 1, 1, 0, 0, 0, 0, 0, 0]
    assert summaries["store"]["background_zeroed"] > 0 and summaries["store"]["no_calls"] == 1
    # The reported r^2 the measurement model reads is the batches' INFO/INFO, not a dosage-variance ratio.
    np.testing.assert_allclose(np.load(run / "store" / "reported" / "chr21.npy"), [_reported_info(record) for record in range(len(RECORDS))])

    # direct_sv is null here: the step adds no row, and the fit reads the store and the measurement step's model.
    assert summaries["direct_sv"]["direct_rows"] == 0 and summaries["direct_sv"]["store"] == "store/store"
    assert summaries["direct_sv"]["measurement_model"] == "measurement/measurement_model.npz" and "direct_sv is null" in summaries["direct_sv"]["gatksv_calls"]

    # The fit saw, per arm and trait, the trait's fold training sets and its all-rows set, with no held-out row, no
    # intercept column, and the trait's own covariates only.
    cohort = np.load(run / "cohort" / "cohort.npz")
    design = json.loads((run / "cohort" / "cohort.json").read_text())
    traits = ["atrial_fibrillation", "total_bilirubin"]
    assert design["model_names"] == [f"{trait}/{fold}" for trait in traits for fold in ("fold0", "fold1", "all")]
    # One fit per arm holds every trait's models, so the models that share training rows share the store's passes.
    assert [call.model_names for call in recorder.fit_calls] == [tuple(design["model_names"])] * len(ARMS)
    names = design["covariate_names"]
    structure = {"intercept", "pipeline_half=B", "genotype_source=long_read", "PC1", "PC2", "PC3"}
    own = {
        "atrial_fibrillation": {
            "atrial_fibrillation:age_at_observation_end", "atrial_fibrillation:age_at_observation_end_squared",
            "atrial_fibrillation:age_at_observation_end_x_female", "atrial_fibrillation:log1p_pre_landmark_condition_dates",
            "atrial_fibrillation:sex_at_birth_concept_id=45880669",
        },
        "total_bilirubin": {
            "total_bilirubin:age_at_measurement", "total_bilirubin:age_at_measurement_squared",
            "total_bilirubin:age_at_measurement_x_female", "total_bilirubin:sex_at_birth_concept_id=45880669",
        },
    }
    assert set(names) == structure | own["atrial_fibrillation"] | own["total_bilirubin"]
    assert summaries["cohort"]["covariates"] == {trait: [name for name in names if name in structure | columns] for trait, columns in own.items()}
    saved = measurement_model.MeasurementModel.load(run / "measurement" / "measurement_model.npz")
    with DosageStore.open(run / "store" / "store") as store:
        structural = np.asarray(store.variant_table.annotations["sv_length"]) >= 50
    # The SNV/indel arm leaves out exactly the structural records (the 52 bp insertion), through a -inf offset.
    assert structural.sum() == len(CHROMOSOMES)
    fit_rows = cohort["training"].any(axis=1)
    for arm, call in zip(ARMS, recorder.fit_calls):
        assert call.covariates.shape[1] == len(call.covariate_names) == len(names) - 1
        assert len(call.research_ids) == len(call.store_columns) == fit_rows.sum()
        # A disease is fitted with the likelihood that the config names, a measured trait always as one.
        assert call.trait_types == (TraitType.BINARY,) * 3 + (TraitType.QUANTITATIVE,) * 3
        folds = cohort["folds"][fit_rows]
        for model, model_name in enumerate(call.model_names):
            trait, fold = model_name.split("/")
            observed = np.isfinite(cohort["targets"][fit_rows, traits.index(trait)])
            used = {name for name, used in zip(names[1:], call.covariate_columns[model]) if used}
            assert used == (structure | own[trait]) - {"intercept"}
            # The fit learns who is held out, never their target. The people of a fold are, also where the trait has no value for them.
            elsewhere = ~call.training[:, model]
            # A fold model holds its fold out; the all-rows model trains on every row that observes its trait.
            held = folds == int(fold.removeprefix("fold")) if fold != "all" else np.zeros_like(observed)
            np.testing.assert_array_equal(call.training[:, model], observed & ~held)
            np.testing.assert_array_equal(call.targets[elsewhere, model], np.where(held, 0.0, np.nan)[elsewhere])
        expected = np.where(structural, -np.inf, saved.log_reliability) if arm == "snv_indel" else saved.log_reliability
        np.testing.assert_array_equal(call.log_variance_offset, expected)
    # Both arms' fits have the run's seed and the same models in the same order: each group's probes and draws are
    # common random numbers across the arms.
    assert [call.seed for call in recorder.fit_calls] == [config.seed] * len(ARMS)
    # A trait's own columns are 0 on the rows it does not observe.
    bilirubin_age = cohort["covariates"][:, names.index("total_bilirubin:age_at_measurement")]
    assert np.all(bilirubin_age[~np.isfinite(cohort["targets"][:, 1])] == 0.0) and np.all(bilirubin_age[np.isfinite(cohort["targets"][:, 1])] > 0.0)
    families = cohort["families"]
    assert np.array_equal(np.unique(families), np.arange(families.max() + 1)) and len(set(families.tolist())) == len(families) - 1
    # 5049 is genotyped but in no table: a cohort row with no target and no fit row.
    untabled = list(cohort["research_ids"]).index("5049")
    assert np.all(np.isnan(cohort["targets"][untabled])) and not fit_rows[untabled] and "7099" in cohort["research_ids"]
    assert all(read_record(run / "fit" / "models" / arm / trait)["values"]["outer_criterion_met"] == [True] * 3 for arm in ARMS for trait in traits)

    # Scores: in both arms every observed target has its own fold's held-out prediction, and the arms differ.
    predictions = np.load(run / "score" / "predictions.npz")
    assert tuple(predictions["arms"]) == ARMS and predictions["linear_predictor"].shape == (len(ARMS), len(cohort["research_ids"]), 6)
    for name in ("held_out_linear_predictor", "held_out_genetic"):
        assert all(np.array_equal(np.isfinite(predictions[name][arm]), np.isfinite(cohort["targets"])) for arm in range(len(ARMS)))
    assert not np.allclose(predictions["genetic_mean"][0], predictions["genetic_mean"][1])

    # Effects: each trait's all-rows model in both arms, record by record, and summaries by class and length.
    for arm in ARMS:
        for trait in traits:
            effects = pd.read_csv(run / "effects" / f"{trait}.{arm}.tsv.gz", sep="\t")
            assert (effects["length"] >= 50).any() == (arm == "with_sv")
            assert np.all((effects["probability_positive"] >= 0.0) & (effects["probability_positive"] <= 1.0))
            np.testing.assert_allclose(effects["effect_own"] + effects["effect_through_genes"], effects["effect"], rtol=1e-4, atol=1e-4 * effects["effect"].abs().max())
            assert np.all((effects["effect_through_genes"] == 0.0) | effects["genes"].notna())
    by_class = pd.read_csv(run / "effects" / "effects_by_class.tsv", sep="\t")
    assert set(by_class["length_bin"]) == {"<50", "50-499"} and set(by_class["arm"]) == set(ARMS)
    assert by_class[by_class["length_bin"] == "50-499"]["arm"].eq("with_sv").all()
    # The structural records' share of each with_sv score's variance over the trait's observed rows is the split of
    # beta' Sigma beta, Sigma the covariance of the standardized genotypes the all-rows model scores, LD terms included.
    variance = pd.read_csv(run / "effects" / "genetic_variance.tsv", sep="\t")
    assert list(variance.columns) == list(output_tables.GENETIC_VARIANCE.columns)
    # What the carriers of the largest structural effects gain is read on the same held-out people as the accuracy.
    carriers = read_table(run / "effects" / "sv_carriers.tsv")
    counted = {row["trait"]: row["n"] for row in read_table(run / "report" / "accuracy.tsv") if row["cell"] == "all" and row["metric"] == "pgs_partial_r2"}
    assert {row["trait"]: row["n"] for row in carriers if row["cell"] == "all"} == counted and set(counted) == set(traits)
    with DosageStore.open(run / "store" / "store") as store:
        for trait_index, trait in enumerate(traits):
            observed = np.isfinite(cohort["targets"][:, trait_index])
            fitted = _load_model(run / "fit" / "models" / "with_sv" / trait)
            scoring = fitted.scoring[fitted.model_names.index(f"{trait}/all")]
            signed = store.read_codes(0, store.n_variants, cohort["store_columns"][observed]).astype(np.float64) - 127.0
            standardized = (signed[scoring.store_rows] - scoring.signed_means[:, None]) / scoring.signed_scales[:, None]
            covariance = np.cov(standardized, bias=True)
            in_part = structural[scoring.store_rows]
            assert in_part.any() and not in_part.all()
            whole = scoring.coefficients
            part, rest = np.where(in_part, whole, 0.0), np.where(in_part, 0.0, whole)
            expected = {
                "total_variance": whole @ covariance @ whole, "structural_variance": part @ covariance @ part,
                "small_variance": rest @ covariance @ rest, "covariance_term": 2.0 * part @ covariance @ rest,
                "structural_share": part @ covariance @ whole / (whole @ covariance @ whole),
            }
            rows = variance[variance["trait"] == trait].set_index("quantity")
            assert rows["n"].tolist() == [int(observed.sum())] * len(expected)
            np.testing.assert_allclose(rows.loc[list(expected), "value"], list(expected.values()), rtol=1e-5, atol=1e-5 * expected["total_variance"])

    # The report suppresses cells of 1-20 people; export stages the approved files and nothing is sent.
    report = [line.split("\t") for line in (run / "report" / "accuracy.tsv").read_text().splitlines()]
    assert report[0] == list(output_tables.ACCURACY.columns)
    long_read = [line for line in report if line[2:4] == ["half", "long_read"]]
    assert long_read and all(line[4] == "1-20 (suppressed)" and line[7] == "" for line in long_read)
    assert any(line[2] == "fold" and line[7] for line in report[1:])
    assert {line[1] for line in report[1:]} == set(ARMS)
    comparison = [line.split("\t") for line in (run / "report" / "comparison.tsv").read_text().splitlines()]
    assert comparison[0] == list(output_tables.COMPARISON.columns)
    assert any(line[0] == "total_bilirubin" and line[7] == "delta_pgs_partial_r2" and line[8] for line in comparison[1:])
    for name in synthetic.raw["export"]:
        source = run / ("report" if name in ("accuracy.tsv", "comparison.tsv") else "effects") / name
        assert (run / "export" / name).read_text() == source.read_text()


def test_a_rerun_skips_completed_steps_and_resumes_after_a_failure(fitting) -> None:
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    with pytest.raises(RuntimeError, match="preempted"):
        run_pipeline(config, _bindings(_Recorder(fits_before_failing=1), client), BUDGET)
    run = config.run_directory
    assert (run / "fit").is_dir() and any(path.name.endswith("_fit_failed-RuntimeError") for path in config.marker_directory.iterdir())
    # The first arm's fit finished before the preemption and every trait of it was saved; the rerun fits the other arm.
    assert all(read_record(run / "fit" / "models" / ARMS[0] / trait) is not None for trait in ("atrial_fibrillation", "total_bilirubin"))
    assert not (run / "fit" / "models" / ARMS[1]).exists()
    finished = {step: _completed_at(run, step) for step in STEP_NAMES[:5]}
    recorder = _Recorder()
    run_pipeline(config, _bindings(recorder, client), BUDGET)
    assert {step: _completed_at(run, step) for step in STEP_NAMES[:5]} == finished
    assert len(recorder.fit_calls) == len(ARMS) - 1 and (run / "export" / "_COMPLETE.json").is_file()

    # A changed phenotype set re-runs the steps that read it and keeps the store.
    fewer = WorkspaceConfig.from_mapping({**synthetic.raw, "traits": []})
    # The finished fit reads them, so the run stops at the first of them, before it moves or makes anything.
    before = sorted(path.name for path in run.iterdir())
    with pytest.raises(RuntimeError, match="holds a finished fit.*the phenotypes step's input files or its config.*--refit"):
        run_pipeline(fewer, _bindings(_Recorder(), client), BUDGET)
    assert sorted(path.name for path in run.iterdir()) == before
    run_pipeline(fewer, _bindings(_Recorder(), client), BUDGET, refit=True)
    assert _completed_at(run, "store") == finished["store"] and _completed_at(run, "samples") == finished["samples"]
    assert json.loads((run / "cohort" / "cohort.json").read_text())["trait_names"] == ["atrial_fibrillation"]
    assert any(path.name.startswith("phenotypes.superseded-") for path in run.iterdir())


def test_what_a_changed_step_would_repeat_is_every_finished_store_or_fit_that_reads_it(tmp_path) -> None:
    steps = {step.name: step for step in _STEPS}

    def stopped(name: str, refit: bool = False) -> str:
        config = SimpleNamespace(run_directory=tmp_path, truth_calls=None, called_genotypes=None, diseases=("gout",), traits=(), fit_regions=None, model_folds=lambda: (0,))
        run = Run(config, None, BUDGET, {}, repeats=frozenset({"fit"} if refit else ()))
        try:
            _stop_before_repeating(run, steps[name])
        except RuntimeError as error:
            return re.search(" holds an? (?:un)?finished ([a-z]+)", str(error))[1]
        return ""

    assert not any(map(stopped, STEP_NAMES))
    # A finished store of this version is repeated only by its own step, which reads no other. One of another version, or of none, is lost
    # in any case, and the run stops before it changes the samples it was made from.
    (tmp_path / "store").mkdir()
    for versions, stops in ((None, {"samples": "store", "store": "store"}), ({"store": STEP_VERSIONS["store"]}, {"store": "store"})):
        (tmp_path / "store/_COMPLETE.json").write_text(json.dumps({} if versions is None else {"versions": versions}))
        assert {name: stopped(name) for name in STEP_NAMES if stopped(name)} == stops
    assert stopped("store", refit=True) == "store"
    # A region's fit with one saved model is repeated by every step up to it, unless a person says so.
    (tmp_path / "regions/apoe/fit/models/snv_indel/gout").mkdir(parents=True)
    (tmp_path / "regions/apoe/fit/models/snv_indel/gout" / RECORD).write_text("{}")
    assert [name for name in STEP_NAMES if stopped(name) == "fit"] == ["samples", "phenotypes", "cohort", "measurement", "direct_sv", "fit"]
    assert not any(stopped(name, refit=True) for name in STEP_NAMES if name != "store")


FIT_VERSION = STEP_VERSIONS["fit"]


@pytest.mark.parametrize("record, held, why", [
    ({"versions": {"fit": 0}}, "fit holds a finished fit (of version 0)", f"the fit step there is of version 0, and this code writes version {FIT_VERSION}. "),
    ({"versions": {"fit": FIT_VERSION}}, f"fit holds a finished fit (of version {FIT_VERSION})", "the fit step's input files or its config are not those "),
    ({}, "fit holds a finished fit (finished before steps had versions)", f"and this code writes version {FIT_VERSION}, or its input files or config have changed. "),
    (None, "fit holds an unfinished fit with 3 saved models", "the fit step begun there is of another version, config or input. "),
])
def test_the_stop_at_an_older_fit_says_which_why_and_what_a_refit_costs(workspace, tmp_path, record, held, why) -> None:
    synthetic, _client = workspace
    run_directory = tmp_path / "older"
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "run_directory": str(run_directory)})
    if record is None:
        for model in ("with_sv/atrial_fibrillation", "with_sv/total_bilirubin", "snv_indel/total_bilirubin"):
            (run_directory / "fit/models" / model).mkdir(parents=True)
            (run_directory / "fit/models" / model / RECORD).write_text("{}")
    else:
        (run_directory / "fit").mkdir(parents=True)
        (run_directory / "fit" / COMPLETE_FILE).write_text(json.dumps(record))
    run = Run(config, None, BUDGET, {})
    step = next(step for step in _STEPS if step.name == "fit")
    with pytest.raises(RuntimeError) as stop:
        _stop_before_repeating(run, step)
    assert held in str(stop.value) and why in str(stop.value)
    # Two arms of the two traits, each on both folds and on all rows.
    assert "fits 2 arms of 2 traits again, 12 models" in str(stop.value) and "nothing here is changed" in str(stop.value)


def test_an_uncertified_fit_is_scored_and_reported_and_named(fitting) -> None:
    """A model that misses certification must not withhold its trait: held-out accuracy measures it whatever its
    convergence, so the trait is scored and in every table, and uncertified.tsv names it with its arm and codes."""
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    recorder = _Recorder()
    fit = recorder.fit

    def uncertified(request: FitRequest) -> _Fitted:
        fitted = fit(request)
        if len(recorder.fit_calls) == 1:
            fitted.certificate["outer_criterion_met"][0] = False
        return fitted

    recorder.fit = uncertified
    run_pipeline(config, _bindings(recorder, client), BUDGET)
    run = config.run_directory
    arms = json.loads((run / "fit" / "_COMPLETE.json").read_text())["summary"]["arms"]
    assert len(arms[ARMS[0]]["uncertified"]) == 1 and arms[ARMS[1]]["uncertified"] == []
    cohort = json.loads((run / "cohort" / "cohort.json").read_text())
    flagged = cohort["trait_names"][0]
    score = json.loads((run / "score" / "_COMPLETE.json").read_text())["summary"]
    assert score["quarantined"] == {} and list(score["uncertified"]) == [flagged]
    assert "outer_criterion_met" in score["uncertified"][flagged][0]
    predictions = np.load(run / "score" / "predictions.npz")
    assert np.any(np.isfinite(predictions["held_out_genetic"][:, :, 0])) and np.any(np.isfinite(predictions["held_out_genetic"][:, :, 1]))
    for table in ("accuracy.tsv", "comparison.tsv"):
        traits = {line.split("\t")[0] for line in (run / "report" / table).read_text().splitlines()[1:]}
        assert flagged in traits and cohort["trait_names"][1] in traits
    named = [line.split("\t") for line in (run / "report" / "uncertified.tsv").read_text().splitlines()]
    assert named[0] == list(output_tables.UNCERTIFIED.columns) and [line[0] for line in named[1:]] == [flagged]
    assert (run / "report" / "quarantined.tsv").read_text().splitlines() == ["\t".join(output_tables.QUARANTINED.columns)]
    assert list((run / "effects").glob(f"{flagged}.*.tsv.gz"))
    assert (run / "export" / "_COMPLETE.json").is_file()


def test_each_arm_can_be_fitted_by_its_own_run(fitting) -> None:
    """A run given fit_arms fits only those and leaves the fit step to the run that finds every arm's parts there."""
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    models = config.run_directory / "fit" / "models"
    first = _Recorder()
    summaries = run_pipeline(config, _bindings(first, client), BUDGET, through="fit", fit_arms=("with_sv",))
    assert "fit" not in summaries and len(first.fit_calls) == 1
    assert (models / "with_sv").is_dir() and not (models / "snv_indel").exists()
    assert any(path.name.endswith("_fit_part-done") for path in (config.marker_directory / "with_sv").iterdir())
    second = _Recorder()
    summaries = run_pipeline(config, _bindings(second, client), BUDGET, through="fit", fit_arms=("snv_indel",))
    assert "fit" in summaries and len(second.fit_calls) == 1
    # The snv_indel arm leaves every structural record out; the with_sv arm fitted some.
    assert np.isinf(second.fit_calls[0].log_variance_offset).sum() > np.isinf(first.fit_calls[0].log_variance_offset).sum()
    assert set(summaries["fit"]["arms"]) == set(ARMS)
    with pytest.raises(ValueError, match="fit_arms"):
        run_pipeline(config, _bindings(_Recorder(), client), BUDGET, fit_arms=("all",))


def test_both_arms_plan_with_the_same_memory_on_any_machine(fitting) -> None:
    """A fit plans with the config's memory and not with what its machine has free, its record names it, and another
    number is another fit. Without one, or with less free than it names, no fit starts, and none counts as begun."""
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    first, second = _Recorder(), _Recorder()
    larger = dataclasses.replace(BUDGET, host_bytes=1 << 34)
    for lacking, error, message in (
        (dataclasses.replace(config, fit_memory_gb=None), ValueError, "sets no fit_memory_gb"),
        (dataclasses.replace(config, fit_memory_gb=(5.0, 0.5)), MemoryError, "more than is free here"),
        (dataclasses.replace(config, fit_memory_gb=(0.5, 0.5)), TooLittleMemory, r"people and [\d,]+ records need \d+\.\d GB of memory .*and 0\.5 GB are free"),
    ):
        with pytest.raises(error, match=message):
            run_pipeline(lacking, _bindings(first, client), BUDGET, through="fit", fit_arms=("with_sv",))
        assert not first.fit_calls and not (config.run_directory / "fit").exists()
    run_pipeline(config, _bindings(first, client), BUDGET, through="fit", fit_arms=("with_sv",))
    summaries = run_pipeline(config, _bindings(second, client), larger, through="fit", fit_arms=("snv_indel",))
    (one,), (other,) = first.fit_calls, second.fit_calls
    assert one.budget == other.budget and one.budget.host_bytes == 3 * 10**9
    assert json.loads((config.run_directory / "fit" / COMPLETE_FILE).read_text())["summary"]["memory_gb"] == [3.0, 0.5] == summaries["fit"]["memory_gb"]
    two_cards = dataclasses.replace(larger, device_kind="cuda", device_ids=(0, 1), device_names=("a", "b"), device_bytes=(39 * 10**9, 40 * 10**9))
    assert fit_budget(config, two_cards).device_bytes == (500_000_000, 500_000_000)
    step = next(step for step in _STEPS if step.name == "fit")
    # A run that goes on on another machine keeps its finished models.
    assert step.inputs(config) == step.inputs(dataclasses.replace(config, fit_memory_gb=(2.0, 0.4)))


OWN = {"name": "tension_headache", "snomed_codes": ["398057008"]}
"""A disease the package does not define, as a run config defines it."""


def test_a_run_config_defines_a_disease_the_package_has_not(workspace, tmp_path) -> None:
    """It is a disease of the wide screen under its own name everywhere; those the config only names keep their part of the step's key."""
    synthetic, client = workspace

    def inputs(*diseases) -> list:
        return phenotype_inputs(WorkspaceConfig.from_mapping({**synthetic.raw, "run_directory": str(tmp_path / "run"), "diseases": list(diseases)}))["diseases"]

    named = ("atrial_fibrillation", phenotype_fingerprint(disease_named("atrial_fibrillation")))
    assert inputs("atrial_fibrillation") == [named]
    first, own = inputs("atrial_fibrillation", OWN)
    assert first == named and own[0] == "tension_headache"
    others = [inputs({**OWN, **change})[0][1] for change in ({"snomed_codes": ["398057008", "37796009"]}, {"sex": "female"})]
    assert len({own[1], *others}) == 3 and inputs({**OWN, "sex": None}) == [own]

    config = WorkspaceConfig.from_mapping({**synthetic.raw, "run_directory": str(tmp_path / "run"), "diseases": ["atrial_fibrillation", OWN]})
    assert config.diseases == ("atrial_fibrillation", "tension_headache")
    made = tmp_path / "phenotypes"
    made.mkdir()
    run = SimpleNamespace(config=config, bindings=SimpleNamespace(bigquery_client=lambda: client), mirror=None)
    assert phenotypes_step(run, made)["diseases"] == ["atrial_fibrillation", "tension_headache"]
    assert (made / "tension_headache.tsv").read_bytes() == (made / "atrial_fibrillation.tsv").read_bytes()
    assert json.loads((made / "tension_headache.tsv.metadata.json").read_text())["definition"]["case_snomed_codes"] == OWN["snomed_codes"]

    unknown = dataclasses.replace(
        WorkspaceConfig.from_mapping({**synthetic.raw, "diseases": [{**OWN, "snomed_codes": [UNKNOWN_CODE, "398057008"]}, "atrial_fibrillation"]}),
        run_directory=tmp_path / "other",
    )
    (again := tmp_path / "again").mkdir()
    with pytest.raises(ValueError, match=f"^1 of the run config's .*tension_headache: .* with the code {UNKNOWN_CODE}$"):
        phenotypes_step(SimpleNamespace(config=unknown, bindings=run.bindings, mirror=None), again)
    assert (again / "atrial_fibrillation.tsv").exists() and not (again / "tension_headache.tsv").exists()


def _own_table(path: Path, rows: list[tuple], columns: str = "research_id value age sex") -> dict[str, str]:
    """A run config's entry for a trait with a table of the user's own, which holds ``rows``."""
    path.write_text("\n".join("\t".join(map(str, row)) for row in [columns.split(), *rows]) + "\n")
    return {"name": "my_ldl", "table": str(path)}


def test_a_trait_can_come_from_a_table_of_ones_own_and_changes_no_other(workspace, tmp_path) -> None:
    """Its people, values, ages and sexes reach the cohort as they are, and nobody asks the health records for it. The other traits' tables and their
    part of the step's key are those of a run without it."""
    synthetic, client = workspace
    persons = _persons()
    rows = [(person, 100 + place / 4, 40 + place % 30, ("female", "male")[place % 2]) for place, person in enumerate(persons[5:])]
    entry = _own_table(tmp_path / "my_ldl.tsv", rows)

    def started(name: str, traits: list, asked) -> tuple[WorkspaceConfig, Path]:
        config = WorkspaceConfig.from_mapping({**synthetic.raw, "run_directory": str(tmp_path / name), "diseases": [], "traits": traits, "panel": None})
        run_pipeline(config, dataclasses.replace(_bindings(_Recorder(), client), bigquery_client=asked), BUDGET, through="cohort")
        return config, tmp_path / name

    plain, without = started("without", ["total_bilirubin"], lambda: client)
    both, beside = started("beside", ["total_bilirubin", entry], lambda: client)
    alone, own = started("own", [entry], lambda: pytest.fail("the health records were asked"))
    assert both.traits == ("total_bilirubin", "my_ldl") and alone.traits == ("my_ldl",)
    assert phenotype_inputs(plain)["traits"] == [("total_bilirubin", phenotype_fingerprint(trait_named("total_bilirubin")))] == phenotype_inputs(both)["traits"][:1]
    for file in ("total_bilirubin.tsv", "total_bilirubin.tsv.sql", "total_bilirubin.tsv.metadata.json"):
        assert (beside / "phenotypes" / file).read_bytes() == (without / "phenotypes" / file).read_bytes()
    assert (beside / "phenotypes/my_ldl.tsv").read_bytes() == (own / "phenotypes/my_ldl.tsv").read_bytes()

    cohort = read_cohort(SimpleNamespace(output=lambda step: own / step, config=alone))
    values, given = dict(zip(cohort.research_ids, cohort.targets[:, 0].tolist())), {person: value for person, value, _age, _sex in rows}
    assert all(values[person] == given[person] if person in given else np.isnan(values[person]) for person in values) and np.isfinite(cohort.targets).any()

    # A new version of the traits from the health records makes nothing again for a run with only its own table.
    versions = {name: step_versions(_STEPS[STEP_NAMES.index("phenotypes")], one) for name, one in (("plain", plain), ("both", both), ("alone", alone))}
    assert {name: set(held) for name, held in versions.items()} == {
        "plain": {"phenotypes of traits"}, "both": {"phenotypes of traits", "phenotypes of trait_tables"}, "alone": {"phenotypes of trait_tables"},
    }
    for config, held in ((plain, versions["plain"]), (both, versions["both"]), (alone, versions["alone"])):
        raw = {"diseases": [], "traits": [{"name": name, "table": "/t.tsv"} if name in config.trait_tables else name for name in config.traits]}
        assert same_versions("phenotypes", {"versions": held}, STEP_VERSIONS, raw)

    # The table's content is in the key, and its path isn't.
    moved = _own_table(tmp_path / "moved.tsv", rows)
    other = _own_table(tmp_path / "other.tsv", [(persons[0], 1.0, 50, "male"), *rows])
    keys = [phenotype_inputs(WorkspaceConfig.from_mapping({**synthetic.raw, "diseases": [], "traits": [one], "panel": None}))["traits"] for one in (entry, moved, other)]
    assert keys[0] == keys[1] != keys[2]


@pytest.mark.parametrize("rows, columns, said", [
    ([("1", 2.5, 40, "male")], "person value age sex", "lacks the columns ['research_id']"),
    ([("1", 2.5, 40, "male"), ("2", "", 40, "male"), ("3", "NA", 40, "")], "research_id value age sex", "a value that is no number in line 3, 4."),
    ([("1", 2.5, 40, "male"), *(("", 2.5, 40, "male") for _line in range(12))], "research_id value age sex", "no research ID in line 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 and others"),
    ([("1", "inf", 40, "male")], "research_id value age sex", "a value that is no number in line 2"),
    ([("1", 2.5, 40, "male"), ("2", -9, 40, "male"), ("3", -9, 40, "")], "research_id value age sex", "(a measured one is -9.0), in line 3, 4."),
    ([("1", 2.5, 1980, "male"), ("", 2.5, 40, "male")], "research_id value age sex", "an age that isn't one in years in line 2; no research ID in line 3."),
    ([("1", 2.5, 40, "45880669"), ("2", 2.5, 40, "")], "research_id value age sex", "nobody whose sex is female or male"),
    ([("1", 2.5, 40, "male"), ("1", 2.7, 41, "male")], "research_id value age sex", "a person who has a line above in line 3."),
    ([("1", 2.5, 40, "male"), ("2", 2.5, 40, '"male'), ("3", 2.5, 40, "male")], "research_id value age sex", "quotation mark"),
])
def test_a_table_of_ones_own_that_is_wrong_is_told_by_its_line_alone(workspace, tmp_path, rows, columns, said) -> None:
    synthetic, _client = workspace
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "diseases": [], "traits": [_own_table(tmp_path / "own.tsv", rows, columns)], "panel": None})
    (made := tmp_path / "made").mkdir()
    with pytest.raises(ValueError, match=re.escape(said)) as raised:
        phenotypes_step(SimpleNamespace(config=dataclasses.replace(config, run_directory=tmp_path / "run"), bindings=None, mirror=None), made)
    assert "2.5" not in str(raised.value) and not (made / "my_ldl.tsv").exists()
    # The run stops at its start, before the store, and the command that checks a table says the same.
    stopped = dataclasses.replace(config, run_directory=tmp_path / "stopped")
    with pytest.raises(ValueError, match=re.escape(said)):
        run_pipeline(stopped, None, BUDGET, through="samples")
    assert not any((tmp_path / "stopped").iterdir())
    with pytest.raises(SystemExit, match=re.escape(said)):
        cli.main(["table", str(tmp_path / "own.tsv")])


def test_a_table_of_ones_own_keeps_people_whose_sex_is_not_recorded(tmp_path, capsys) -> None:
    rows = [("1", 2.5, 40, "male"), ("2", 1.5, 50, "Female"), ("3", 0.5, 60, ""), ("4", 0.25, 70, "Prefer not to say")]
    write_own_table(Path(_own_table(tmp_path / "own.tsv", rows)["table"]), tmp_path / "made.tsv")
    made = read_table(tmp_path / "made.tsv")
    assert [(row["sex_at_birth_concept_id"], float(row["age_at_measurement_x_female"])) for row in made] == [("male", 0), ("female", 50), ("", 0), ("", 0)]
    assert cli.main(["table", str(tmp_path / "own.tsv")]) == 0 and capsys.readouterr().out.endswith("own.tsv is right: 1-20 (suppressed) people, 1-20 (suppressed) of them without a recorded sex\n")


@pytest.mark.parametrize("values", [(-9, -3.5, 2.5), ("-9.0", 1.5, 2.5)])
def test_a_measured_minus_nine_in_a_table_of_ones_own_is_a_value(tmp_path, values) -> None:
    """Beside other values below 0, or written as -9.0."""
    rows = [(place, value, 40, "male") for place, value in enumerate(values)]
    write_own_table(Path(_own_table(tmp_path / "own.tsv", rows)["table"]), tmp_path / "made.tsv")
    assert [float(row["target"]) for row in read_table(tmp_path / "made.tsv")] == [float(value) for value in values]


def test_a_run_with_only_tables_of_ones_own_asks_the_database_nothing(workspace, tmp_path, capsys) -> None:
    synthetic, _client = workspace
    raw = {**synthetic.raw, "diseases": [], "traits": [_own_table(tmp_path / "own.tsv", [("1", 2.5, 40, "male")])], "panel": None}
    (tmp_path / "config.json").write_text(json.dumps(raw))
    assert cli.main(["queries", "--config", str(tmp_path / "config.json")]) == 0 and "no database queries" in capsys.readouterr().out


@pytest.mark.parametrize("entry, said", [
    ({"name": "ldl_cholesterol", "table": "/t.tsv"}, "is ldl_cholesterol already"), ({"name": "asthma", "table": "/t.tsv"}, "is asthma already"),
    ({"name": "My LDL", "table": "/t.tsv"}, "{name, table}"), ({"name": "my_ldl"}, "{name, table}"), ({"name": "my_ldl", "table": "/t.tsv", "sex": "male"}, "{name, table}"),
])
def test_an_own_trait_that_the_config_names_wrongly_is_refused_before_any_step(workspace, entry, said) -> None:
    synthetic, _client = workspace
    with pytest.raises(ValueError, match=re.escape(said)):
        WorkspaceConfig.from_mapping({**synthetic.raw, "traits": [entry], "panel": None})


def test_queries_that_cost_more_than_they_may_are_not_run(workspace, tmp_path, monkeypatch) -> None:
    synthetic, client = workspace
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "run_directory": str(tmp_path / "run"), "diseases": ["atrial_fibrillation", OWN], "traits": [], "panel": None})
    run = SimpleNamespace(config=config, bindings=SimpleNamespace(bigquery_client=lambda: client), mirror=None)
    monkeypatch.setattr(client, "asked", [])
    monkeypatch.setattr(client, "bytes_read", 1 << 40)
    (tmp_path / "over").mkdir()
    # The codes of the disease that the config defines, and one query for each: three TiB.
    with pytest.raises(ValueError, match=r"can cost \$18.75, more than the \$10.00 they may, so none was run.*QUERY_CAP_USD to 19 "):
        phenotypes_step(run, tmp_path / "over")
    assert len(client.asked) == 3 and all(job.dry_run and job.maximum_bytes_billed is None for _sql, job in client.asked)
    assert not list((tmp_path / "over").iterdir())
    monkeypatch.setenv("QUERY_CAP_USD", "18.75")
    monkeypatch.setattr(client, "asked", [])
    (tmp_path / "made").mkdir()
    phenotypes_step(run, tmp_path / "made")
    # Each query carries what the finished ones have left.
    assert [(bool(job.dry_run), job.maximum_bytes_billed) for _sql, job in client.asked] == [(True, None)] * 3 + [(False, left << 40) for left in (3, 2, 1)]


def test_a_start_after_one_trait_failed_makes_no_finished_table_again(workspace, tmp_path, monkeypatch) -> None:
    """The failed trait leaves the config, which gives the step another key. The tables that were finished come from the disk or, on a
    new one, from the mirror; the step then holds, byte for byte, what one start without the trait makes, and nothing is kept."""
    synthetic, client = workspace
    asked = []

    def prepared(definition, table, client):
        asked.append(definition.canonical_name)
        if definition.canonical_name == "ldl_cholesterol":
            raise ValueError("no fit")
        prepare_sample_table(definition, table, client)

    monkeypatch.setattr("all_of_us.traits.prepare_sample_table", prepared)

    def start(folder: Path, names: list[str], mirror: DirectoryRemote | None = None) -> Path:
        config = WorkspaceConfig.from_mapping({**synthetic.raw, "run_directory": str(folder), "marker_directory": None, "traits": names, "panel": None})
        run_pipeline(config, _bindings(_Recorder(), client), BUDGET, mirror=mirror, through="phenotypes")
        return folder / "phenotypes"

    mirror, first = DirectoryRemote(tmp_path / "mirror"), tmp_path / "first"
    with pytest.raises(ValueError, match="The other tables are kept. ldl_cholesterol: no fit$"):
        start(first, ["ldl_cholesterol", "total_bilirubin"], mirror)
    assert sorted(asked) == ["atrial_fibrillation", "ldl_cholesterol", "total_bilirubin"]
    push(first, mirror)
    asked.clear()
    shutil.copytree(tmp_path / "mirror", tmp_path / "mirror of the new disk")
    made, kept = [], f"{RESTART_DIRECTORY}/{TABLES}"
    for second, its_mirror in ((first, mirror), (tmp_path / "new disk", DirectoryRemote(tmp_path / "mirror of the new disk"))):
        made.append(start(second, ["total_bilirubin"], its_mirror))
        assert asked == [], second.name
        push(second, its_mirror)
        assert not list((second / kept).iterdir()) and not its_mirror.objects(f"{kept}/"), second.name

    whole = start(tmp_path / "whole", ["total_bilirubin"])
    assert sorted(asked) == ["atrial_fibrillation", "total_bilirubin"]
    held = {path.name for path in whole.iterdir()}
    assert len(held) == 8
    for folder in made:
        assert held == {path.name for path in folder.iterdir()}, folder
        assert all((folder / name).read_bytes() == (whole / name).read_bytes() for name in held - {COMPLETE_FILE}), folder
    # Each table as it is made, by itself, with nothing kept in between.
    for definition in (disease_named("atrial_fibrillation"), trait_named("total_bilirubin")):
        prepare_sample_table(definition, tmp_path / "alone" / f"{definition.canonical_name}.tsv", client)
    alone = {path.name: path.read_bytes() for path in (tmp_path / "alone").iterdir()}
    assert alone == {name: (whole / name).read_bytes() for name in held - {COMPLETE_FILE, KEY_FILE}} and len(alone) == 6


@pytest.mark.parametrize("entry, said", [
    ({**OWN, "name": "asthma"}, "is asthma already"),
    ({**OWN, "name": "afib"}, "is atrial_fibrillation already"),
    ({**OWN, "name": "ldl_cholesterol"}, "is ldl_cholesterol already"),
    ({**OWN, "name": "Tension headache"}, "a name of a-z"),
    ({**OWN, "name": "../headache"}, "a name of a-z"),
    ({**OWN, "snomed_codes": []}, "a list of codes"),
    ({**OWN, "snomed_codes": "398057008"}, "a list of codes"),
    ({**OWN, "snomed_codes": [398057008]}, "as text"),
    ({**OWN, "snomed_codes": ["G44.2"]}, "as text"),
    ({**OWN, "sex": "women"}, "'female' or 'male'"),
    ({**OWN, "icd_codes": ["G44.2"]}, "{name, snomed_codes, sex}"),
    ({"name": "tension_headache"}, "{name, snomed_codes, sex}"),
])
def test_a_disease_the_config_defines_wrongly_is_refused_before_any_step(workspace, entry, said) -> None:
    synthetic, _client = workspace
    with pytest.raises(ValueError, match=re.escape(said)):
        WorkspaceConfig.from_mapping({**synthetic.raw, "diseases": [entry]})
    with pytest.raises(ValueError, match="each once"):
        WorkspaceConfig.from_mapping({**synthetic.raw, "diseases": [OWN, OWN]})


def test_frozen_probability_calibration_uses_only_reserved_development_families(fitting):
    from all_of_us.probability_calibration import FrozenCalibration
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping({**synthetic.raw, 'calibration_fraction': .3, 'annotated_prior': False})
    recorder = _Recorder()
    run_pipeline(config, _bindings(recorder, client), BUDGET, through='score')
    assert all(not call.annotated_prior for call in recorder.fit_calls)
    cohort = np.load(config.run_directory / 'cohort' / 'cohort.npz')
    predictions = np.load(config.run_directory / 'score' / 'predictions.npz')
    records = json.loads((config.run_directory / 'score' / 'calibrators.json').read_text())
    names = json.loads((config.run_directory / 'cohort' / 'cohort.json').read_text())['model_names']
    assert records
    assert not np.any(cohort['calibration'] & (cohort['training'] | cohort['held_out']))
    for entry in records:
        model = names.index(entry['model'])
        arm = ARMS.index(entry['arm'])
        rows = cohort['calibration'][:, model]
        trait = cohort['model_traits'][model]
        assert not set(cohort['families'][rows]) & set(cohort['families'][cohort['training'][:, model]])
        frozen = FrozenCalibration.fit(predictions['linear_predictor'][arm, rows, model], cohort['targets'][rows, trait])
        np.testing.assert_allclose([entry['intercept'], entry['slope']], [frozen.intercept, frozen.slope])
        np.testing.assert_allclose(predictions['calibrated_logits'][arm, :, model], frozen.logits(predictions['linear_predictor'][arm, :, model]))


def test_a_model_whose_reserved_family_holds_one_class_has_no_probabilities_and_the_run_goes_on(fitting):
    synthetic, client = fitting
    # A fraction this small reserves one family for each disease model.
    config = WorkspaceConfig.from_mapping({**synthetic.raw, 'calibration_fraction': .001})
    summaries = run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through='report')
    cohort = np.load(config.run_directory / 'cohort' / 'cohort.npz')
    names = json.loads((config.run_directory / 'cohort' / 'cohort.json').read_text())['model_names']
    one_class = {
        name for model, name in enumerate(names)
        if cohort['calibration'][:, model].any() and np.unique(cohort['targets'][cohort['calibration'][:, model], cohort['model_traits'][model]]).size == 1
    }
    uncalibrated = summaries['score']['uncalibrated']
    assert one_class and one_class <= set(uncalibrated)
    logits = np.load(config.run_directory / 'score' / 'predictions.npz')['calibrated_logits']
    calibrated = {(entry['arm'], entry['model']) for entry in json.loads((config.run_directory / 'score' / 'calibrators.json').read_text())}
    for arm_index, arm in enumerate(ARMS):
        for model, name in enumerate(names):
            assert np.isfinite(logits[arm_index, :, model]).all() == ((arm, name) in calibrated)
            assert not ((arm, name) in calibrated and arm in uncalibrated.get(name, []))


def test_a_single_split_fits_one_model_per_trait_and_reports_its_test_fold_alone(fitting) -> None:
    """cross_fit false: each trait's one model trains on every fold but the test fold (fold 0 without a panel), is
    scored on that fold alone, and is the model the effects step reads; the report's cells hold the test fold only."""
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "cross_fit": False, "panel": None})
    assert config.model_folds() == (0,)
    run_pipeline(config, _bindings(_Recorder(), client), BUDGET)
    run = config.run_directory
    cohort = np.load(run / "cohort" / "cohort.npz")
    design = json.loads((run / "cohort" / "cohort.json").read_text())
    traits = len(design["trait_names"])
    assert cohort["model_traits"].tolist() == list(range(traits)) and cohort["model_folds"].tolist() == [0] * traits
    assert design["model_names"] == [f"{name}/fold0" for name in design["trait_names"]]
    observed = np.isfinite(cohort["targets"])
    np.testing.assert_array_equal(cohort["held_out"], observed & (cohort["folds"] == 0)[:, None])
    assert not np.any(cohort["training"] & (cohort["folds"] == 0)[:, None])
    rows = read_table(run / "report" / "accuracy.tsv")
    assert {row["level"] for row in rows if row["cell"] == "fold"} == {"0"}
    assert all(row["value"] != "nan" for row in rows if row["cell"] == "all" and row["value"])
    # A baseline's held-out scores placed in the run make the report again with the baseline beside both arms, on the
    # same people and covariates; nothing upstream is redone, and every table the report lists passes the export check.
    loaded = read_cohort(Run(config, _bindings(_Recorder(), client), BUDGET, {}))
    genetic = np.load(run / "score" / "predictions.npz")["held_out_genetic"]
    noise = np.random.default_rng(3).normal(size=genetic.shape[1])
    (run / BASELINE_DIRECTORY).mkdir()
    write_baseline_scores(
        run / BASELINE_DIRECTORY / "ldpred2_auto.npz", loaded,
        {name: genetic[0, :, trait] + noise for trait, name in enumerate(loaded.trait_names)},
    )
    scored = _completed_at(run, "score")
    recorder = _Recorder()
    summaries = run_pipeline(config, _bindings(recorder, client), BUDGET)
    assert not recorder.fit_calls and _completed_at(run, "score") == scored and summaries["report"]["baselines"] == ["ldpred2_auto"]
    assert summaries["report"]["baselines_refused"] == {} and summaries["report"]["baselines_incomplete"] == [] and summaries["report"]["diseases"] == OF_DISEASES
    accuracy = read_table(run / "report" / "accuracy.tsv")
    methods = {*ARMS, "ldpred2_auto", "ldpred2_auto+with_sv", "ldpred2_auto+structural"}
    assert {row["method"] for row in accuracy} == methods
    assert {(row["candidate"], row["baseline"]) for row in read_table(run / "report" / "comparison.tsv")} == {
        ("with_sv", "snv_indel"), *((method, "ldpred2_auto") for method in methods - {"ldpred2_auto"}),
    }
    # The stacks' weights are cross-fitted within the test fold: each stack is finite wherever the baseline is read.
    shown = [row for row in accuracy if row["cell"] == "all" and row["metric"] == "pgs_partial_r2" and row["value"]]
    assert shown and all({row["method"] for row in shown if row["trait"] == trait} == methods for trait in {row["trait"] for row in shown})
    assert summaries["report"]["files"] == [
        "variants.tsv", "accuracy.tsv", "comparison.tsv", "quarantined.tsv", "uncertified.tsv", "across_traits.tsv", "trait_covariance.tsv", "heterogeneity.tsv",
    ]
    # Every variant of the store is counted once, and without limits the fit reads them all.
    counted = {row["kind"]: row for row in read_table(run / "report" / "variants.tsv")}
    assert set(counted) == {"small", "gene_breaking", "structural"} and all(row["in_the_store"] == row["in_the_fit"] and row["minimum_r2"] == "0.0" for row in counted.values())
    for name in summaries["report"]["files"]:
        check_exportable(run / "report" / name)
    # The cross-fitting default keeps its cohort key, so its runs are not redone.
    assert WorkspaceConfig.from_mapping(synthetic.raw).cross_fit and WorkspaceConfig.from_mapping(synthetic.raw).model_folds() == (0, 1, 2)


def _drawn_ldpred2(monkeypatch: pytest.MonkeyPatch, bindings: WorkspaceBindings) -> list[np.ndarray]:
    """LDpred2 on ``bindings``, each fit's effects drawn; the list holds the records every fit read."""
    monkeypatch.setattr(aou_rivals, "workspace_bindings", lambda: bindings)
    monkeypatch.setattr(aou_rivals, "detect_compute_budget", lambda: BUDGET)
    read: list[np.ndarray] = []

    def fold_effects(train, tuning, wanted, cores):
        read.append(train.records.copy())
        rows = np.arange(train.records.size)
        return train.codes(rows).astype(np.float64).mean(axis=1) / 127.0, {"ldpred2": (["auto"], np.random.default_rng(3).normal(size=(rows.size, 1)))}

    monkeypatch.setattr(aou_rivals, "fold_effects", fold_effects)
    # A synthetic disease's held-out cases can be too few to show, which would leave LDpred2 unfitted: fit it anyway here.
    monkeypatch.setattr(aou_rivals, "values_shown", lambda count, cases: count > 0)
    return read


def test_a_regional_alzheimers_run_fits_its_window_suppresses_its_few_cases_and_compares_ldpred2_on_its_people(
    fitting, monkeypatch, tmp_path: Path
) -> None:
    """The APOE run's shape: one disease with few cases (Alzheimer's: cases by their codes, controls 65 and over), a
    single split, both arms fitted on one window's records alone, every report table exportable, then LDpred2 on exactly
    the snv_indel arm's records and the arms compared with it on the same held-out people."""
    synthetic, client = fitting
    region = (22, 1500, 6500)
    raw = {
        **synthetic.raw, "diseases": ["alzheimers_disease"], "traits": [], "cross_fit": False,
        "panel": {"primary_fold": 0, "weights": {"alzheimers_disease": 1.0}}, "fit_region": dict(zip(("chromosome", "start", "end"), region)),
        "export": ["accuracy.tsv", "comparison.tsv", "panel.tsv", "effects_by_class.tsv", "genetic_variance.tsv"],
    }
    config_path = tmp_path / "run_config.json"
    config_path.write_text(json.dumps(raw))
    config = read_config(config_path)
    recorder = _Recorder()
    # Saved models with their provenance, so the driver's handoff check recomputes the window's arm offsets.
    bindings = _artifact_bindings(recorder, client)
    run_pipeline(config, bindings, BUDGET)
    run = config.run_directory
    assert json.loads((run / "cohort" / "cohort.json").read_text())["model_names"] == ["alzheimers_disease/fold0"]
    # Each arm fits the window's records alone: snv_indel its short ones, with_sv those and its structural ones.
    snv_indel, with_sv = recorder.fit_calls
    table = snv_indel.store.variant_table
    inside, structural = region_records(table, region), structural_records(table)
    short_fitted, all_fitted = np.isfinite(snv_indel.log_variance_offset), np.isfinite(with_sv.log_variance_offset)
    assert short_fitted.any() and not np.any(short_fitted & ~inside) and not np.any(short_fitted & structural)
    assert not np.any(all_fitted & ~inside) and np.any(all_fitted & structural)
    np.testing.assert_array_equal(all_fitted & ~structural, short_fitted)
    # Every count of 1 to 20 is suppressed in every staged table (the export step refuses any other).
    assert sorted(path.name for path in (run / "export").glob("*.tsv")) == sorted(raw["export"])
    for name in raw["export"]:
        check_exportable(run / "export" / name)

    # LDpred2 reads exactly the snv_indel arm's records and scores exactly the model's held-out people.
    read = _drawn_ldpred2(monkeypatch, bindings)
    scores_path = tmp_path / "ldpred2_held_out.npz"
    assert aou_rivals.main(["--config", str(config_path), "--out", str(tmp_path)]) == 0
    [records] = read
    np.testing.assert_array_equal(records, np.flatnonzero(short_fitted))
    cohort = np.load(run / "cohort" / "cohort.npz")
    with np.load(scores_path) as saved:
        assert saved["research_ids"].tolist() == cohort["research_ids"].tolist() and saved["trait_names"].tolist() == ["alzheimers_disease"]
        # One region, unnamed: the run's own window.
        assert saved["regions"].tolist() == [""] and saved["variants"].tolist() == [records.shape[0]]
        np.testing.assert_array_equal(np.isfinite(saved["held_out_score"][0, :, 0]), cohort["held_out"][:, 0] & np.isfinite(cohort["targets"][:, 0]))
    [line] = (tmp_path / "ldpred2.jsonl").read_text().splitlines()
    assert json.loads(line)["variants"] == records.shape[0]
    # Its scores are in the run, so the report is made again with it, and nothing before the report.
    assert run_pipeline(config, bindings, BUDGET)["report"]["baselines"] == ["ldpred2_auto"] and len(recorder.fit_calls) == len(ARMS)
    rows = [row for row in read_table(run / "export" / "comparison.tsv") if row["baseline"] == "ldpred2_auto" and row["candidate"] in ARMS]
    assert {(row["candidate"], row["metric"]) for row in rows} == {(arm, metric) for arm in ARMS for metric in ("delta_pgs_auc", "delta_pgs_partial_r2")}
    # The synthetic disease's few held-out cases and controls are never shown, nor any value read on them.
    check_exportable(run / "export" / "comparison.tsv")
    assert all(row["estimate"] == "" for row in rows)


def test_a_run_of_regions_fits_each_window_on_the_shared_steps_mirrors_each_once_and_compares_each_with_ldpred2(
    fitting, monkeypatch, tmp_path: Path
) -> None:
    """Two named windows on one store: the steps before the fit made once, each region's fit and later steps in its own
    directory on its window alone; the mirror carries each region's own steps and the shared ones once, and a run on a
    fresh disk fits nothing again; LDpred2 runs region by region, and each region's report compares its arms with it."""
    synthetic, client = fitting
    windows = {"left": (21, 1, 4500), "right": (22, 2500, 9500)}
    raw = {**synthetic.raw, "fit_regions": [{"name": name, **dict(zip(("chromosome", "start", "end"), window))} for name, window in windows.items()]}
    config_path = tmp_path / "run_config.json"
    config_path.write_text(json.dumps(raw))
    config = read_config(config_path)
    recorder = _Recorder()
    bindings = _artifact_bindings(recorder, client)
    summaries = run_pipeline(config, bindings, BUDGET)
    run, shared = config.run_directory, STEP_NAMES[:STEP_NAMES.index("fit")]
    own = STEP_NAMES[STEP_NAMES.index("fit"):]
    assert list(summaries) == [*shared, *(f"{REGIONS_DIRECTORY}/{name}/{step}" for name in windows for step in own)]
    assert not any((run / step).exists() for step in own)
    keys = {}
    for name in windows:
        region = run / REGIONS_DIRECTORY / name
        assert all((region / step).is_symlink() and (region / step).resolve() == (run / step).resolve() for step in shared)
        assert all((region / step / COMPLETE_FILE).is_file() and not (region / step).is_symlink() for step in own)
        keys[name] = json.loads((region / "fit" / COMPLETE_FILE).read_text())["key"]
        for table in raw["export"]:
            check_exportable(region / "export" / table)
    assert keys["left"] != keys["right"]
    # Each region's two arms fit its window alone, the regions in the config's order.
    assert len(recorder.fit_calls) == len(ARMS) * len(windows)
    for position, window in enumerate(windows.values()):
        calls = recorder.fit_calls[len(ARMS) * position:len(ARMS) * (position + 1)]
        inside = region_records(calls[0].store.variant_table, window)
        assert all(np.isfinite(call.log_variance_offset).any() and not np.any(np.isfinite(call.log_variance_offset) & ~inside) for call in calls)

    mirror = DirectoryRemote(tmp_path / "mirror")
    push(run, mirror)
    held = mirror.objects("")
    for name in windows:
        prefix = f"{REGIONS_DIRECTORY}/{name}/"
        assert all(f"{prefix}{step}/{COMPLETE_FILE}" in held for step in own)
        assert not any(entry.startswith(f"{prefix}{step}") for entry in held for step in shared)
    assert all(f"{step}/{COMPLETE_FILE}" in held for step in shared)
    resumed = _Recorder(fits_before_failing=0)
    fresh = dataclasses.replace(config, run_directory=tmp_path / "fresh")
    assert run_pipeline(fresh, _artifact_bindings(resumed, client), BUDGET, mirror=mirror) == summaries and not resumed.fit_calls

    # LDpred2 region by region, each on its region's snv_indel records.
    read = _drawn_ldpred2(monkeypatch, bindings)
    scores_path, ldpred2_path = tmp_path / "ldpred2_held_out.npz", tmp_path / "ldpred2.jsonl"
    assert aou_rivals.main(["--config", str(config_path), "--out", str(tmp_path)]) == 0
    short = [np.flatnonzero(np.isfinite(recorder.fit_calls[len(ARMS) * position].log_variance_offset)) for position in range(len(windows))]
    assert read and all(any(np.array_equal(records, region) for region in short) for records in read)
    lines = [json.loads(line) for line in ldpred2_path.read_text().splitlines()]
    traits = [*config.diseases, *config.traits]
    assert [(line["region"], line["trait"]) for line in lines] == [(name, trait) for name in windows for trait in traits]
    assert [line["variants"] for line in lines] == [region.shape[0] for region in short for _trait in traits]
    with np.load(scores_path) as saved:
        assert saved["regions"].tolist() == list(windows) and saved["held_out_score"].shape[0] == len(windows)
    # The saved scores make the same baselines with no fit, and another cohort's are refused.
    monkeypatch.setattr(aou_rivals, "fold_effects", lambda *arguments: pytest.fail("refitted"))
    rebuilt = tmp_path / "rebuilt"
    assert aou_rivals.main(["--config", str(config_path), "--from-scores", "--out", str(tmp_path), "--baselines", str(rebuilt)]) == 0
    for name, region in config.region_runs():
        made_path = rebuilt / REGIONS_DIRECTORY / name / "ldpred2_auto.npz"
        with np.load(region.baselines() / "ldpred2_auto.npz") as fitted, np.load(made_path) as made:
            assert fitted.files == made.files and all(np.array_equal(fitted[key], made[key]) for key in fitted.files)
    with np.load(scores_path) as saved:
        (tmp_path / "other").mkdir()
        np.savez(tmp_path / "other" / scores_path.name, **{**{key: saved[key] for key in saved.files}, "trait_names": saved["trait_names"][::-1]})
    with pytest.raises(ValueError, match="another run's"):
        aou_rivals.main(["--config", str(config_path), "--from-scores", "--out", str(tmp_path / "other"), "--baselines", str(rebuilt)])
    # Each region's report compares its arms with LDpred2 fitted on its window; no arm is fitted again.
    compared = run_pipeline(config, bindings, BUDGET)
    assert len(recorder.fit_calls) == len(ARMS) * len(windows)
    for name in windows:
        assert compared[f"{REGIONS_DIRECTORY}/{name}/report"]["baselines"] == ["ldpred2_auto"]
        table = run / REGIONS_DIRECTORY / name / "report" / "comparison.tsv"
        assert "ldpred2_auto" in {row["baseline"] for row in read_table(table)}
        check_exportable(table)


@pytest.mark.parametrize("likelihood,cross_fit,flagged", [
    ("gaussian_working", True, "uncertified"),
    ("bernoulli", False, "uncertified"),
    ("gaussian_working", False, "quarantined"),
])
def test_two_arms_fitted_apart_reach_the_report_with_a_flagged_one_and_a_reordered_fold_axis(fitting, likelihood, cross_fit, flagged, caplog) -> None:
    """Real artifact loading and prediction take two arms fitted one after the other through effects and report, including a
    reordered saved fold axis, a binary and a quantitative trait, and an uncertified or refused arm."""
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "disease_likelihood": likelihood, "cross_fit": cross_fit,
                                           "calibration_fraction": 0.25 if likelihood == "bernoulli" else 0.0})
    trait = config.traits[0]
    first, second = _Recorder(), _Recorder()

    def save_reordered(folder: Path, model: artifact.FittedModel) -> None:
        artifact.save_model(folder, artifact.model_subset(model, tuple(reversed(model.model_names))) if trait in folder.name else model)

    assert "fit" not in run_pipeline(config, _artifact_bindings(first, client), BUDGET, fit_arms=(ARMS[0],))
    resumed = _artifact_bindings(second, client, flagged=flagged)
    summaries = run_pipeline(config, dataclasses.replace(resumed, save_model=save_reordered), BUDGET, fit_arms=(ARMS[1],))
    assert len(first.fit_calls) == len(second.fit_calls) == 1 and set(summaries) == set(STEP_NAMES)
    assert all((config.run_directory / step / COMPLETE_FILE).is_file() for step in ("fit", "score", "effects", "report", "export"))
    disease = config.diseases[0]
    assert summaries["score"][flagged][disease]
    assert disease not in summaries["score"]["quarantined" if flagged == "uncertified" else "uncertified"]
    failed = [line for line in caplog.messages if f"{disease} FAILED in the {ARMS[1]} arm" in line and line.endswith(": synthetic refusal")]
    assert bool(failed) == (flagged == "quarantined")
    cohort = read_cohort(Run(config, resumed, BUDGET, {}))
    run = Run(config, resumed, BUDGET, {})
    with final_store(run) as store:
        signed = store.read_codes(0, store.n_variants, cohort.store_columns).astype(np.float64) - 127.0
    with np.load(config.run_directory / "score" / "predictions.npz") as scores:
        for arm_index, arm in enumerate(ARMS):
            for name in cohort.trait_names:
                if name == disease and flagged == "quarantined":
                    continue
                model = artifact.load_model(config.run_directory / "fit" / "models" / arm / name)
                for model_name, scoring in zip(model.model_names, model.scoring):
                    column = cohort.model_names.index(model_name)
                    expected = ((signed[scoring.store_rows] - scoring.signed_means[:, None]) / scoring.signed_scales[:, None]).T @ scoring.coefficients
                    np.testing.assert_allclose(scores["genetic_mean"][arm_index, :, column], expected, rtol=1e-12, atol=1e-12)
        for trait_index, name in enumerate(cohort.trait_names):
            for model in cohort.trait_models(trait_index):
                held = cohort.held_out[:, model]
                if name == disease and flagged == "quarantined":
                    assert np.all(np.isnan(scores["genetic_mean"][:, :, model]))
                else:
                    np.testing.assert_array_equal(scores["held_out_genetic"][:, held, trait_index], scores["genetic_mean"][:, held, model])
            assert set(cohort.evaluated_folds(trait_index, config.fold_count)) == (set(range(config.fold_count)) if cross_fit else {0})
    accuracy = read_table(config.run_directory / "report" / "accuracy.tsv")
    assert any(row["trait"] == trait and row["metric"] == "pgs_partial_r2" and row["value"] for row in accuracy)
    assert (disease in {row["trait"] for row in accuracy}) == (flagged == "uncertified")
    assert (config.run_directory / "effects" / f"{trait}.{ARMS[1]}.tsv.gz").is_file()
    assert bool(list((config.run_directory / "effects").glob(f"{disease}.*.tsv.gz"))) == (flagged == "uncertified")
    for path in (config.run_directory / "effects").glob("*.tsv"):
        assert flagged == "uncertified" or disease not in {row.get("trait") for row in read_table(path)}, path.name


def test_records_carry_the_arms_offsets_and_a_disagreement_stops_the_fit(fitting) -> None:
    """The arms' expected record offsets travel in their models' records, read once from the store by each arm's run. The run that
    finishes the fit compares them, the other arm's with its own store's, before it fits anything."""
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    bindings = _artifact_bindings(_Recorder(), client)
    run_pipeline(config, bindings, BUDGET, through="fit", fit_arms=(ARMS[0],))
    records = sorted((config.run_directory / "fit" / "models" / ARMS[0]).glob(f"*/{RECORD}"))
    contents = [json.loads(record.read_text()) for record in records]
    (offsets, *others) = [content["values"]["offset_digests"] for content in contents]
    assert others and all(other == offsets for other in others) and set(offsets) == set(ARMS) and offsets[ARMS[0]] != offsets[ARMS[1]]

    def now_with(record: Path, content: dict, digests: dict) -> None:
        record.write_text(json.dumps({**content, "values": {**content["values"], "offset_digests": digests}}))

    bindings = dataclasses.replace(bindings, fit=_fail)
    now_with(records[0], contents[0], dict.fromkeys(ARMS, "another store"))
    with pytest.raises(ValueError, match="disagree on the arms' record offsets"):
        run_pipeline(config, bindings, BUDGET, through="fit")
    # Alike in every record, they are compared with the store's.
    for record, content in zip(records, contents):
        now_with(record, content, {**offsets, ARMS[1]: "another store"})
    with pytest.raises(ValueError, match="fitted on another store"):
        run_pipeline(config, bindings, BUDGET, through="fit")


def test_a_fit_stopped_between_two_models_keeps_the_first_and_saves_only_the_second(fitting) -> None:
    """The arm's fit leaves what it finished in its restart folder, which is emptied once every trait's models are saved."""
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    recorder, saved = _Recorder(), []

    def fit(request: FitRequest) -> _Fitted:
        with Unit(request.restart_dir / "models" / "0", facts({"model": 0})).make() as folder:
            (folder / "model").write_bytes(b"finished")
        return recorder.fit(request)

    def save(folder: Path, model: _Fitted) -> None:
        if saved:
            raise RuntimeError("preempted")
        saved.append(model)
        _save_model(folder, model)

    bindings = dataclasses.replace(_bindings(recorder, client), fit=fit)
    models, restart = config.run_directory / "fit" / "models" / ARMS[0], config.run_directory / RESTART_DIRECTORY / ARMS[0]
    with pytest.raises(RuntimeError, match="preempted"):
        run_pipeline(config, dataclasses.replace(bindings, save_model=save), BUDGET, through="fit", fit_arms=(ARMS[0],))
    (first,) = models.iterdir()
    build = read_record(first)["build"]
    assert list(restart.iterdir())
    run_pipeline(config, bindings, BUDGET, through="fit", fit_arms=(ARMS[0],))
    assert read_record(first)["build"] == build and all(read_record(models / trait) is not None for trait in (*config.diseases, *config.traits))
    assert not list(restart.iterdir())


def test_a_model_of_other_names_or_covariates_is_never_scored(fitting) -> None:
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    bindings = _bindings(_Recorder(), client)
    run_pipeline(config, bindings, BUDGET, through="fit")
    folder = config.run_directory / "fit" / "models" / ARMS[0] / config.diseases[0]
    model, record = _load_model(folder), read_record(folder)
    for message, changed in {
        "does not hold its trait's models": {"model_names": tuple("other/" + name for name in model.model_names)},
        "different covariate names or order": {"covariate_names": tuple(reversed(model.covariate_names))},
    }.items():
        with Unit(folder, record["facts"]).make(**record["values"]) as again:
            _save_model(again, dataclasses.replace(model, **changed))
        with pytest.raises(ValueError, match=message):
            run_pipeline(config, bindings, BUDGET, through="score")
    assert not (config.run_directory / "score" / COMPLETE_FILE).exists()


@pytest.mark.parametrize("all_traits", [False, True])
def test_nonfinite_predictions_quarantine_both_arms_and_finish_the_remaining_tables(fitting, all_traits) -> None:
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    bindings = _bindings(_Recorder(), client)
    calls = []

    def predict(models, store, sample_indices, covariates, budget):
        calls.append(tuple(name for model in models for name in model.model_names))
        prediction = _predict(models, store, sample_indices, covariates, budget)
        for index, name in enumerate(calls[-1]):
            if all_traits or name.startswith(config.diseases[0] + "/"):
                prediction.linear_predictor[:, index] = np.nan
        return prediction

    summary = run_pipeline(config, dataclasses.replace(bindings, predict=predict), BUDGET)
    expected = set((*config.diseases, *config.traits) if all_traits else config.diseases)
    assert set(summary["score"]["quarantined"]) == expected and not summary["score"]["uncertified"]
    assert len(calls) > 1 and (config.run_directory / "report" / COMPLETE_FILE).is_file()
    rows = read_table(config.run_directory / "report" / "accuracy.tsv")
    assert not ({row["trait"] for row in rows} & expected)
    with np.load(config.run_directory / "score" / "predictions.npz") as scores:
        assert np.all(np.isnan(scores["held_out_genetic"][:, :, 0]))
        if not all_traits:
            assert np.any(np.isfinite(scores["held_out_genetic"][:, :, 1]))


def test_one_arm_s_models_are_never_taken_for_the_other_s(fitting) -> None:
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    run_pipeline(config, _artifact_bindings(_Recorder(), client), BUDGET, through="fit", fit_arms=(ARMS[0],))
    models = config.run_directory / "fit" / "models"
    shutil.copytree(models / ARMS[0], models / ARMS[1])
    with pytest.raises(RuntimeError, match="preempted"):
        run_pipeline(config, _artifact_bindings(_Recorder(fits_before_failing=0), client), BUDGET, through="fit")
