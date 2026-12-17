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

from all_of_us import pipeline, report
from all_of_us import measurement_model, output_tables
from all_of_us.config import ARMS, BASELINE_DIRECTORY, PanelInputs, REGIONS_DIRECTORY, WorkspaceBindings, WorkspaceConfig
from all_of_us.direct_sv import final_store
from all_of_us.fit import fit_budget, fit_filtered, region_records, structural_records
from all_of_us.held_out import evaluation_cells, write_baseline_scores
from all_of_us.mirror import push
from all_of_us.output_tables import check_exportable, read_table
from all_of_us.people import Cohort, development_calibration, read_cohort
from all_of_us.phenotypes import disease_named, phenotype_fingerprint, prepare_sample_table, trait_named
from all_of_us.pipeline import _STEPS, _stop_before_repeating, memory_report, run_pipeline
from all_of_us.run import COMPLETE_FILE, KEY_FILE, RESTART_DIRECTORY, Run, STEP_NAMES, STEP_VERSIONS, TABLES, read_config
from all_of_us.score import _array_bytes, _prediction_budget, score_batches
from all_of_us.traits import phenotype_inputs, phenotypes_step
from benchmarks.bench_real import aou_compare, aou_rivals
from sv_pgs import artifact, fit_model
from sv_pgs.config import TraitType, VariantClass
from sv_pgs.dosage_store import DosageStore, HalfSamples, VARIANT_CLASSES, VARIANT_CLASS_LEGEND, VariantTable, encode_dosage_milli
from sv_pgs.fit_model import FitRequest
from sv_pgs.memory_broker import TooLittleMemory
from sv_pgs.units import RECORD, Unit, facts, read_record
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
    by_class = pd.read_csv(run / "effects" / "effects_by_class.tsv", sep="\t")
    assert set(by_class["length_bin"]) == {"<50", "50-499"} and set(by_class["arm"]) == set(ARMS)
    assert by_class[by_class["length_bin"] == "50-499"]["arm"].eq("with_sv").all()
    # The structural records' share of each with_sv score's variance over the trait's observed rows is the split of
    # beta' Sigma beta, Sigma the covariance of the standardized genotypes the all-rows model scores, LD terms included.
    variance = pd.read_csv(run / "effects" / "genetic_variance.tsv", sep="\t")
    assert list(variance.columns) == list(output_tables.GENETIC_VARIANCE.columns)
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
    assert any(line[0] == "total_bilirubin" and line[5] == "delta_pgs_partial_r2" and line[6] for line in comparison[1:])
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


def test_the_cost_of_a_refit_counts_every_region(workspace, tmp_path) -> None:
    """A stop before the fit names all regions' models; one at a region's own fit names its own and says that others may follow."""
    synthetic, _client = workspace
    regions = [{"name": name, "chromosome": 21, "start": 1, "end": 1_000_000} for name in ("apoe", "lpa")]
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "run_directory": str(tmp_path / "older"), "fit_regions": regions})
    (_apoe, region), _lpa = config.region_runs()
    (region.run_directory / "fit").mkdir(parents=True)
    (region.run_directory / "fit" / COMPLETE_FILE).write_text(json.dumps({"versions": {"fit": 0}}))
    steps = {step.name: step for step in _STEPS}
    for whose, name, cost in ((config, "cohort", "again in each of 2 regions, 24 models, hours on a GPU. "),
                              (region, "fit", "again, 12 models, hours on a GPU, and as many in each other region ")):
        with pytest.raises(RuntimeError, match=re.escape("regions/apoe/fit holds a finished fit (of version 0)")) as stop:
            _stop_before_repeating(Run(whose, None, BUDGET, {}), steps[name])
        assert cost in str(stop.value)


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
    two_cards = dataclasses.replace(larger, device_kind="cuda", device_ids=(0, 1), device_names=("a", "b"), device_bytes=(39 * 10**9, 40 * 10**9),
                                    device_compute_capabilities=((8, 0), (8, 0)))
    assert fit_budget(config, two_cards).device_bytes == (500_000_000, 500_000_000)
    step = next(step for step in _STEPS if step.name == "fit")
    assert step.inputs(config) != step.inputs(dataclasses.replace(config, fit_memory_gb=(3.0, 0.4)))


def test_the_memory_of_a_run_is_counted_from_its_finished_steps_and_nothing_is_made(fitting) -> None:
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    bindings = _bindings(_Recorder(), client)
    record = config.run_directory / "direct_sv" / COMPLETE_FILE
    finished = record.read_bytes()
    record.unlink()
    assert memory_report(config, bindings, BUDGET).startswith("the direct_sv step isn't finished in ")
    record.write_bytes(finished)
    before = sorted(config.run_directory.rglob("*"))
    said = memory_report(config, bindings, BUDGET).splitlines()
    assert sorted(config.run_directory.rglob("*")) == before
    sizes = [re.match(rf"{arm}: [\d,]+ people, ([\d,]+) records, \d+ traits, \d+ orders each", line) for arm in ARMS for line in said if line.startswith(f"{arm}: ")]
    with_sv, without = (int(size[1].replace(",", "")) for size in sizes)
    assert with_sv > without and said[-1] == "fit_memory_gb lets a fit take 3 GB"
    # The job before the fit's can ask on its own small machine, and before anybody has chosen fit_memory_gb.
    small = memory_report(dataclasses.replace(config, fit_memory_gb=None), bindings, dataclasses.replace(BUDGET, host_bytes=10**8)).splitlines()
    needs = [[line for line in lines if re.search(r": \d+\.\d GB$", line)] for lines in (said, small)]
    assert needs[0] == needs[1] != [] and small[-1] == "no fit_memory_gb is set"


def test_a_marker_that_cannot_be_written_does_not_stop_the_run(workspace, monkeypatch) -> None:
    """Markers are status signals: on the bucket mount, fan-out tasks touching one name in one second raised Stale file
    handle, which must not end the step."""
    synthetic, client = workspace
    config = WorkspaceConfig.from_mapping(synthetic.raw)

    def stale(self, *arguments, **keywords):
        raise OSError(116, "Stale file handle")

    monkeypatch.setattr(Path, "touch", stale)
    summaries = run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="samples")
    assert list(summaries) == ["samples"] and (config.run_directory / "samples" / COMPLETE_FILE).is_file()


def test_the_config_names_every_key_and_canonical_phenotypes(workspace) -> None:
    synthetic, _client = workspace
    with pytest.raises(ValueError, match="every key is required"):
        WorkspaceConfig.from_mapping({key: value for key, value in synthetic.raw.items() if key != "truth_calls"})
    # A missing key for a public download says which file to point it at.
    for lacking, file in (("gene_annotation", "gencode.v38.basic.annotation.gtf.gz"), ("tandem_repeats", "GRCh38_AllTandemRepeatsandHomopolymers_slop5.bed.gz")):
        with pytest.raises(ValueError, match=re.escape(file)):
            WorkspaceConfig.from_mapping({key: value for key, value in synthetic.raw.items() if key != lacking})
    with pytest.raises(ValueError, match=r"unknown keys \['no_such_key'\]"):
        WorkspaceConfig.from_mapping({**synthetic.raw, "no_such_key": None})
    with pytest.raises(ValueError, match="canonical name"):
        WorkspaceConfig.from_mapping({**synthetic.raw, "diseases": ["afib"]})


def test_a_new_run_names_its_likelihood_and_one_begun_without_it_goes_on(workspace, tmp_path) -> None:
    synthetic, _client = workspace
    path, run_directory, mirror = tmp_path / "run_config.json", tmp_path / "run", DirectoryRemote(tmp_path / "mirror")
    raw = {**synthetic.raw, "run_directory": str(run_directory)}
    del raw["disease_likelihood"]
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="disease_likelihood is bernoulli, which .* or gaussian_working, which .* known so far are for gaussian_working"):
        read_config(path, mirror)
    mirror.write("samples/_KEY", b"a-key")
    assert read_config(path, mirror).disease_likelihood == "gaussian_working"
    with pytest.raises(ValueError, match="disease_likelihood is bernoulli"):
        read_config(path)
    (run_directory / "regions/hla/fit").mkdir(parents=True)
    (run_directory / "regions/hla/fit/_KEY").write_text("a-key")
    assert read_config(path).disease_likelihood == "gaussian_working"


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


@pytest.mark.parametrize("new_disk", [False, True])
def test_a_start_after_one_trait_failed_makes_no_finished_table_again(workspace, tmp_path, monkeypatch, new_disk: bool) -> None:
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
    second = tmp_path / "second" if new_disk else first
    made = start(second, ["total_bilirubin"], mirror)
    assert asked == []
    push(second, mirror)
    kept = f"{RESTART_DIRECTORY}/{TABLES}"
    assert not list((second / kept).iterdir()) and not mirror.objects(f"{kept}/")

    whole = start(tmp_path / "whole", ["total_bilirubin"])
    assert sorted(asked) == ["atrial_fibrillation", "total_bilirubin"]
    held = {path.name for path in whole.iterdir()}
    assert held == {path.name for path in made.iterdir()} and len(held) == 8
    assert all((made / name).read_bytes() == (whole / name).read_bytes() for name in held - {COMPLETE_FILE})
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


def test_scoring_holds_at_most_a_quarter_of_the_host_in_saved_models_per_store_read() -> None:
    # A quarter of 80 bytes is 20: two 10-byte models share a read; a model past the quarter is read alone.
    assert score_batches([10, 10, 10], 80) == [range(0, 2), range(2, 3)]
    assert score_batches([30, 5, 5], 80) == [range(0, 1), range(1, 3)]
    assert score_batches([], 80) == []
    with pytest.raises(MemoryError, match="before it is loaded"):
        score_batches([5], 1)


def test_the_simpler_prior_reaches_every_fit_call(fitting):
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping({**synthetic.raw, 'annotated_prior': False})
    recorder = _Recorder()
    run_pipeline(config, _bindings(recorder, client), BUDGET, through='fit')
    assert recorder.fit_calls and all(not call.annotated_prior for call in recorder.fit_calls)


def test_mode_orders_make_every_fit_s_mode_search_the_seeded_one_and_key_the_fit(fitting):
    """``mode_orders`` makes every fit's mode search the seeded one (``full_data_fit._mode_mixture``), alike in both
    arms, and ``mode_seed_models`` (which needs it) names the saved models that start it; both are in the fit step's
    key and no earlier step's, and a run without them keeps its fit key. A pattern that finds no saved model leaves
    each model's mode seeds empty, so its search is the main fixed point, the ridge start and the orders
    (``test_warm_seeds`` searches from real ones)."""
    synthetic, client = fitting
    pattern = "/nowhere/{arm}/{trait}"
    for wrong, match in (
        ({"mode_orders": -1}, "mode_orders"), ({"mode_orders": True}, "mode_orders"), ({"mode_orders": 65}, "mode_orders"),
        ({"mode_seed_models": [pattern]}, "mode_seed_models needs mode_orders"), ({"mode_seed_models": pattern, "mode_orders": 0}, "mode_seed_models"),
    ):
        with pytest.raises(ValueError, match=match):
            WorkspaceConfig.from_mapping({**synthetic.raw, **wrong})
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    assert config.mode_seed_models == () and config.mode_orders is None
    steps = {step.name: step for step in _STEPS}
    assert all(not isinstance(value, tuple) or value[:1] != ("mode_search",) for value in steps["fit"].inputs(config))
    short = WorkspaceConfig.from_mapping({**synthetic.raw, "mode_orders": 0})
    seeded = WorkspaceConfig.from_mapping({**synthetic.raw, "mode_orders": 2, "mode_seed_models": [pattern]})
    assert seeded.mode_seed_models == (pattern,) and seeded.mode_orders == 2
    recorder = _Recorder()
    run_pipeline(seeded, _bindings(recorder, client), BUDGET, through="fit")
    assert recorder.fit_calls and all(
        call.mode_orders == 2 and call.mode_seeds == ((),) * len(call.model_names) for call in recorder.fit_calls
    )
    keys = [steps["fit"].inputs(entry) for entry in (config, short, seeded)]
    assert len({repr(key) for key in keys}) == 3
    assert all(steps[name].inputs(seeded) == steps[name].inputs(config) for name in STEP_NAMES[:STEP_NAMES.index("fit")])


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


def test_the_diseases_of_a_fold_reserve_the_same_families_and_are_fitted_together() -> None:
    from sv_pgs.stage2_wiring import model_groups

    generator = np.random.default_rng(5)
    rows, fold_count, diseases = 240, 2, 3
    families = generator.integers(0, 80, size=rows)
    folds = families % fold_count
    # The third disease observes fewer people than the other two.
    observed = np.ones((rows, diseases), dtype=bool)
    observed[families < 10, 2] = False
    model_traits = np.repeat(np.arange(diseases), fold_count + 1)
    model_folds = np.tile(np.arange(fold_count + 1), diseases)
    training = observed[:, model_traits] & (folds[:, None] != model_folds[None, :])
    calibration = development_calibration(training, model_traits, model_folds, diseases, families, 0.2, 7)
    assert np.all(calibration.any(axis=0)) and not np.any(calibration & ~training)
    for fold in range(fold_count + 1):
        for disease in range(1, diseases):
            both, model = observed[:, disease], disease * (fold_count + 1) + fold
            np.testing.assert_array_equal(calibration[both, fold], calibration[both, model])
    expected = [[0, 3, 6], [1, 4, 7], [2, 5, 8]]
    for trait_type in (TraitType.QUANTITATIVE, TraitType.BINARY):
        groups = model_groups(
            np.where(observed, 0.0, np.nan)[:, model_traits], training & ~calibration, (trait_type,) * model_traits.shape[0],
        )
        assert [group.tolist() for group in groups] == expected


@pytest.mark.parametrize("likelihood", ["bernoulli", "gaussian_working"])
def test_the_diseases_of_a_fold_are_one_group_and_its_measured_traits_another(likelihood: str) -> None:
    from all_of_us.fit import _fit_problem
    from all_of_us.people import _model_rows
    from sv_pgs.stage2_wiring import model_groups

    generator = np.random.default_rng(11)
    rows, fold_count = 400, 2
    families = generator.integers(0, 130, size=rows)
    targets = np.column_stack([generator.integers(0, 2, size=(rows, 2)), generator.normal(size=(rows, 2))]).astype(np.float64)
    targets[generator.random(targets.shape) < np.array([0.0, 0.2, 0.1, 0.3])] = np.nan
    model_traits, model_folds = np.repeat(np.arange(4), fold_count + 1), np.tile(np.arange(fold_count + 1), 4)
    config = SimpleNamespace(diseases=("d0", "d1"), calibration_fraction=0.2, seed=7, disease_likelihood=likelihood)
    folds = families % fold_count
    cohort = Cohort(
        research_ids=tuple(str(1000 + row) for row in range(rows)), store_columns=np.arange(rows, dtype=np.int64), covariates=np.ones((rows, 1)),
        covariate_names=("intercept",), covariate_columns=np.ones((4, 1), dtype=bool), targets=targets, folds=folds, families=families,
        model_traits=model_traits, model_folds=model_folds, model_names=tuple(map(str, range(model_traits.size))),
        trait_names=("d0", "d1", "m0", "m1"), trait_types=(TraitType.BINARY,) * 2 + (TraitType.QUANTITATIVE,) * 2,
        ancestry=("eur",) * rows, half=("A",) * rows, **_model_rows(config, targets, folds, families, model_traits, model_folds),
    )
    problem = _fit_problem(config, cohort)
    np.testing.assert_array_equal(problem["training"], cohort.training[cohort.fit_rows])
    # Nobody whom a model holds out or reserves is only without a target for it.
    unseen = (cohort.held_out | cohort.calibration)[cohort.fit_rows]
    assert np.all(problem["targets"][unseen] == 0.0) and np.any(cohort.calibration)
    groups = model_groups(problem["targets"], problem["training"], problem["trait_types"])
    assert [group.tolist() for group in groups] == [[0, 3], [1, 4], [2, 5], [6, 9], [7, 10], [8, 11]]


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
    assert summaries["report"]["baselines_refused"] == {} and summaries["report"]["baselines_incomplete"] == []
    partial = pd.read_csv(run / "report" / "partial_r2.tsv", sep="\t", dtype=str, keep_default_na=False)
    stacks = {"ldpred2_auto+with_sv", "ldpred2_auto+structural"}
    assert set(partial["method"]) == {*ARMS, "ldpred2_auto", *stacks} and set(partial["cell"]) == {"all", "ancestry"}
    paired = pd.read_csv(run / "report" / "paired_differences.tsv", sep="\t", dtype=str, keep_default_na=False)
    assert set(zip(paired["candidate"], paired["baseline"])) == {
        ("with_sv", "snv_indel"), ("with_sv", "ldpred2_auto"), ("snv_indel", "ldpred2_auto"), *((stack, "ldpred2_auto") for stack in stacks),
    }
    # The stacks' weights are cross-fitted within the test fold: each stack is finite wherever the baseline is read.
    shown = partial[(partial["cell"] == "all") & (partial["partial_r2"] != "")]
    assert set(shown.groupby("trait")["method"].apply(frozenset)) <= {frozenset({*ARMS, "ldpred2_auto", *stacks})}
    assert summaries["report"]["files"] == [
        "accuracy.tsv", "comparison.tsv", "quarantined.tsv", "uncertified.tsv", "partial_r2.tsv", "paired_differences.tsv", "meta_analysis.tsv",
        "trait_covariance.tsv", "heterogeneity.tsv",
    ]
    for name in summaries["report"]["files"]:
        check_exportable(run / "report" / name)
    # The cross-fitting default keeps its cohort key, so its runs are not redone.
    assert WorkspaceConfig.from_mapping(synthetic.raw).cross_fit and WorkspaceConfig.from_mapping(synthetic.raw).model_folds() == (0, 1, 2)


def test_a_fit_region_keeps_the_records_in_its_window_of_every_class(workspace, caplog) -> None:
    # (chromosome, POS, ID, REF length, ALT length, SVLEN, class): a substitution, a short deletion and a structural
    # deletion inside chr5:100-200 (its ends included), a substitution before it, after it and at its position on chr2.
    records = (
        (5, 100, "a", 1, 1, 0.0, VariantClass.SNV), (5, 150, "b", 3, 1, 2.0, VariantClass.DELETION), (5, 200, "c", 1, 1, 0.0, VariantClass.DELETION),
        (5, 160, "d", 900, 1, 899.0, VariantClass.DELETION), (5, 99, "e", 1, 1, 0.0, VariantClass.SNV), (5, 201, "f", 1, 1, 0.0, VariantClass.SNV),
        (2, 150, "g", 1, 1, 0.0, VariantClass.SNV),
    )
    chromosome, position, ids, ref_length, alt_length, sv_length, classes = zip(*records)
    count = len(records)
    table = VariantTable(
        chromosome=np.array(chromosome, dtype=np.int8), position=np.array(position, dtype=np.int64), genetic_position_cm=np.zeros(count),
        ref_length=np.array(ref_length, dtype=np.int32), alt_length=np.array(alt_length, dtype=np.int32),
        variant_class=np.array([VARIANT_CLASSES.index(name) for name in classes], dtype=np.uint8), codes_per_unit=np.full(count, 254, dtype=np.uint8),
        value_origin=np.zeros(count, dtype=np.int64), group_first=np.arange(count, dtype=np.int64), sum_code=np.full(count, 254 * 40, dtype=np.uint64),
        sum_code2=np.zeros(count, dtype=np.uint64), annotations={"sv_length": np.array(sv_length)}, annotation_legends={},
        id_bytes=np.frombuffer("".join(ids).encode(), dtype=np.uint8), id_offsets=np.arange(count + 1, dtype=np.int64),
    )
    log_reliability = np.log(np.linspace(0.9, 0.6, count))
    with caplog.at_level("INFO", logger="all_of_us.fit"):
        kept = fit_filtered(table, 100, log_reliability, 0.0, 0.0, None, (5, 100, 200))
    assert np.isfinite(kept).tolist() == [True, True, True, True, False, False, False]
    np.testing.assert_array_equal(kept[:4], log_reliability[:4])
    # The window's records by class, short and structural apart: the snv_indel arm fits the short ones.
    assert "the fit region chr5:100-200 keeps 2 deletion short, 1 deletion structural, 1 snv short" in caplog.text
    # The floors still apply inside the window.
    assert np.isfinite(fit_filtered(table, 100, log_reliability, 0.0, 0.82, None, (5, 100, 200))).tolist() == [True, True, False, False, False, False, False]
    with pytest.raises(ValueError, match="holds no record"):
        fit_filtered(table, 100, log_reliability, 0.0, 0.0, None, (5, 300, 400))
    synthetic, _client = workspace
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "fit_region": {"chromosome": 22, "start": 1500, "end": 6500}})
    assert config.fit_region == (22, 1500, 6500) and WorkspaceConfig.from_mapping(synthetic.raw).fit_region is None
    # The region is part of the fit step's key, and of no earlier step's.
    steps = {step.name: step for step in _STEPS}
    unbounded = WorkspaceConfig.from_mapping(synthetic.raw)
    assert steps["fit"].inputs(config) != steps["fit"].inputs(unbounded)
    assert all(steps[name].inputs(config) == steps[name].inputs(unbounded) for name in ("cohort", "measurement", "direct_sv"))
    for region in (
        {"chromosome": 19, "start": 1, "end": 2}, {"chromosome": 22, "start": 7, "end": 6}, {"chromosome": 22, "start": 0, "end": 6},
        {"chromosome": 22, "start": 1.0, "end": 6}, {"chromosome": True, "start": 1, "end": 6}, {"chromosome": 22, "start": 1}, [22, 1, 6],
        {"chromosome": "chr22", "start": 1, "end": 6},
    ):
        with pytest.raises(ValueError, match="fit_region"):
            WorkspaceConfig.from_mapping({**synthetic.raw, "fit_region": region})


def _drawn_ldpred2(monkeypatch: pytest.MonkeyPatch, bindings: WorkspaceBindings) -> list[np.ndarray]:
    """LDpred2 and the comparison on ``bindings``, each fit's effects drawn; the list holds the records every fit read."""
    for module in (aou_rivals, aou_compare):
        monkeypatch.setattr(module, "workspace_bindings", lambda: bindings)
        monkeypatch.setattr(module, "detect_compute_budget", lambda: BUDGET)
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
    the snv_indel arm's records and the arms and LDpred2 compared on the same held-out people."""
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
    compared = tmp_path / "compare.tsv"
    assert aou_compare.main(["--config", str(config_path), "--scores", str(scores_path), "--out", str(compared)]) == 0
    rows = read_table(compared)
    assert {row["region"] for row in rows} == {""} and [(row["score"], row["metric"]) for row in rows] == [
        (score, metric) for metric in ("pgs_partial_r2", "pgs_auc") for score in ("snv_indel", "with_sv", "ldpred2", "with_sv - snv_indel", "snv_indel - ldpred2", "with_sv - ldpred2")
    ]
    # The synthetic disease's few held-out cases and controls are never shown, nor any value read on them.
    check_exportable(compared)
    assert all(row["estimate"] == "" for row in rows)


def test_fit_regions_name_windows_each_fitted_as_a_run_of_its_own_on_the_runs_shared_steps(workspace) -> None:
    synthetic, _client = workspace
    regions = [{"name": "apoe", "chromosome": 22, "start": 1500, "end": 6500}, {"name": "lpa_kiv2", "chromosome": 21, "start": 1, "end": 9000}]
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "fit_regions": regions})
    assert config.fit_regions == (("apoe", (22, 1500, 6500)), ("lpa_kiv2", (21, 1, 9000))) and config.fit_region is None
    runs = dict(config.region_runs())
    assert list(runs) == ["apoe", "lpa_kiv2"] and WorkspaceConfig.from_mapping(synthetic.raw).region_runs() == ()
    apoe = runs["apoe"]
    assert apoe.run_directory == config.run_directory / REGIONS_DIRECTORY / "apoe"
    assert apoe.marker_directory == config.marker_directory / REGIONS_DIRECTORY / "apoe"
    assert apoe.fit_region == (22, 1500, 6500) and apoe.fit_regions is None
    # A region's window keys its fit alone (the steps before it are the run's, which a region never makes again).
    steps = {step.name: step for step in _STEPS}
    assert all(steps[name].inputs(apoe) == steps[name].inputs(config) for name in ("cohort", "measurement", "direct_sv"))
    assert steps["fit"].inputs(apoe) != steps["fit"].inputs(runs["lpa_kiv2"])
    window = {key: value for key, value in regions[0].items() if key != "name"}
    for bad, match in (
        ([], "non-empty list"), (regions[0], "non-empty list"), (["apoe"], "non-empty list"), ([regions[0], regions[0]], "distinct name"),
        ([{**regions[0], "name": "APOE"}], "distinct name"), ([{**regions[0], "name": "a-b"}], "distinct name"),
        ([{**regions[0], "name": ""}], "distinct name"), ([window], "distinct name"), ([{**regions[0], "chromosome": 19}], r"fit_regions\[0\]"),
        ([regions[0], {**regions[1], "start": 0}], r"fit_regions\[1\]"), ([{**regions[0], "strand": "+"}], r"fit_regions\[0\]"),
    ):
        with pytest.raises(ValueError, match=match):
            WorkspaceConfig.from_mapping({**synthetic.raw, "fit_regions": bad})
    with pytest.raises(ValueError, match="never both"):
        WorkspaceConfig.from_mapping({**synthetic.raw, "fit_regions": regions, "fit_region": window})


def test_a_run_of_regions_fits_each_window_on_the_shared_steps_mirrors_each_once_and_compares_each_with_ldpred2(
    fitting, monkeypatch, tmp_path: Path
) -> None:
    """Two named windows on one store: the steps before the fit made once, each region's fit and later steps in its own
    directory on its window alone; the mirror carries each region's own steps and the shared ones once, and a run on a
    fresh disk fits nothing again; LDpred2 and the comparison run region by region."""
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

    # LDpred2 region by region, each on its region's snv_indel records, then the comparison of each region's arms with it.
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
    compared = tmp_path / "compare.tsv"
    assert aou_compare.main(["--config", str(config_path), "--scores", str(scores_path), "--out", str(compared)]) == 0
    rows = read_table(compared)
    assert list(dict.fromkeys(row["region"] for row in rows)) == list(windows)
    check_exportable(compared)
    # On a disk that holds none of the run, from its mirror.
    config_path.write_text(json.dumps({**raw, "run_directory": str(tmp_path / "new-disk")}))
    monkeypatch.setattr(aou_compare, "mirrors", lambda url: (DirectoryRemote(Path(url)), []))
    from_mirror = tmp_path / "from_mirror.tsv"
    assert aou_compare.main(["--config", str(config_path), "--mirror", str(tmp_path / "mirror"), "--scores", str(scores_path), "--out", str(from_mirror)]) == 0
    assert from_mirror.read_bytes() == compared.read_bytes()


@pytest.mark.parametrize("likelihood,cross_fit,flagged", [
    ("gaussian_working", True, "uncertified"),
    ("bernoulli", False, "uncertified"),
    ("gaussian_working", False, "quarantined"),
])
def test_two_arms_fitted_apart_reach_the_report_with_a_flagged_one_and_a_reordered_fold_axis(fitting, likelihood, cross_fit, flagged) -> None:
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
    cohort = read_cohort(Run(config, resumed, BUDGET, {}))
    run = Run(config, resumed, BUDGET, {})
    with DosageStore.open(final_store(run)) as store:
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


def test_the_report_precedes_effects_with_the_same_keys_and_outputs(fitting, monkeypatch) -> None:
    """The held-out report uses no effects file. Moving it before effects keeps every step's key and public output,
    and a run through report leaves effects and export for the next invocation."""
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    bindings = _bindings(_Recorder(), client)
    steps = {step.name: step for step in _STEPS}
    assert steps["report"].upstream == ("cohort", "score")
    assert steps["export"].upstream == ("report", "effects")
    before = [step for step in _STEPS if step.name not in ("effects", "report", "export")]
    with monkeypatch.context() as patched:
        patched.setattr(pipeline, "_STEPS", (*before, steps["effects"], steps["report"], steps["export"]))
        run_pipeline(config, bindings, BUDGET)
    run = config.run_directory
    expected = _finished_outputs(run)
    keys = {step: json.loads((run / step / COMPLETE_FILE).read_text())["key"] for step in STEP_NAMES}
    for step in ("report", "effects", "export"):
        shutil.rmtree(run / step)
    summaries = run_pipeline(config, bindings, BUDGET, through="report")
    assert tuple(summaries)[-1] == "report"
    assert not (run / "effects").exists() and not (run / "export").exists()
    _assert_postfit_outputs(run / "report", expected["report"])
    summaries = run_pipeline(config, bindings, BUDGET)
    assert tuple(summaries) == STEP_NAMES
    assert list(summaries).index("report") < list(summaries).index("effects") < list(summaries).index("export")
    assert {step: json.loads((run / step / COMPLETE_FILE).read_text())["key"] for step in STEP_NAMES} == keys
    _assert_finished_outputs(run, expected)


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


def test_an_arm_that_lacks_a_model_and_has_nothing_to_go_on_from_is_not_fitted_again(fitting, tmp_path: Path) -> None:
    """One arm's models with each damage in turn: the run stops before it fits anything and names the trait. Undamaged, it goes on to
    the other arm's fit."""
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="fit", fit_arms=(ARMS[0],))
    models = config.run_directory / "fit" / "models" / ARMS[0]
    folder = models / config.diseases[0]
    record = read_record(folder)
    shutil.copytree(models, tmp_path / "whole")

    def go_on(damage) -> None:
        shutil.rmtree(models)
        shutil.copytree(tmp_path / "whole", models)
        damage()
        run_pipeline(config, _bindings(_Recorder(fits_before_failing=0), client), BUDGET, through="fit")

    for damage in (
        lambda: shutil.rmtree(folder),
        lambda: (folder / RECORD).write_text(json.dumps({**record, "facts": {**record["facts"], "fit": "another fit"}})),
        lambda: (folder / "model.pickle").write_bytes(b"cut"),
    ):
        with pytest.raises(ValueError, match=f"holds 1 of the {ARMS[0]} arm's 2 models, .*{config.diseases[0]}"):
            go_on(damage)
    with pytest.raises(RuntimeError, match="preempted"):
        go_on(lambda: None)
    assert not (config.run_directory / "fit" / COMPLETE_FILE).exists()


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


def test_empty_held_out_folds_keep_named_report_rows_and_do_not_enter_the_panel(fitting) -> None:
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    bindings = _bindings(_Recorder(), client)
    run_pipeline(config, bindings, BUDGET, through="score")
    run = Run(config, bindings, BUDGET, {})
    cohort = read_cohort(run)
    cohort.held_out[:] = False
    # These are report inputs alone: no retraining, and no changes to a keyed cohort on disk.
    from unittest.mock import patch
    directory = config.run_directory / "empty-report"
    directory.mkdir()
    panel = PanelInputs(0, tuple((name, 1.0) for name in cohort.trait_names))
    run.config = dataclasses.replace(config, panel=panel)
    with patch.object(report, "read_cohort", return_value=cohort):
        summary = report.report_step(run, directory)
    assert summary["panel"]["left_out"] == list(cohort.trait_names)
    rows = read_table(directory / "accuracy.tsv")
    assert rows and all(row["n"] == "0" and row["metric"] and not row["value"] for row in rows)
    assert all(cell.count == 0 for _, _, cell in evaluation_cells(cohort, 0, config.fold_count))


def test_prediction_workspace_excludes_loaded_models_shared_arrays_and_results() -> None:
    values = np.zeros(128, dtype=np.float64)
    assert _array_bytes([values, values[::2], {"again": values}]) == values.nbytes
    cohort = SimpleNamespace(store_columns=np.arange(50), covariates=np.zeros((50, 3)))
    model = SimpleNamespace(scoring=[SimpleNamespace(store_rows=np.arange(100), draw_count=64)])
    budget = _prediction_budget(BUDGET, cohort, [model], {"output": values})
    assert 0 < budget.host_bytes < BUDGET.host_bytes // 2
    with pytest.raises(MemoryError, match="no host memory"):
        _prediction_budget(dataclasses.replace(BUDGET, host_bytes=values.nbytes), cohort, [model], {"output": values})


def test_one_arm_s_models_are_never_taken_for_the_other_s(fitting) -> None:
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    run_pipeline(config, _artifact_bindings(_Recorder(), client), BUDGET, through="fit", fit_arms=(ARMS[0],))
    models = config.run_directory / "fit" / "models"
    shutil.copytree(models / ARMS[0], models / ARMS[1])
    with pytest.raises(RuntimeError, match="preempted"):
        run_pipeline(config, _artifact_bindings(_Recorder(fits_before_failing=0), client), BUDGET, through="fit")


def test_an_entirely_unscorable_fit_finishes_with_only_quarantine_rows(fitting) -> None:
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    recorder = _Recorder()
    bindings = _bindings(recorder, client)

    def fit(request):
        model = recorder.fit(request)
        model.refusals = tuple(f"model {index}: the fit failed: synthetic refusal" for index in range(len(model.model_names)))
        return model

    def unexpected_prediction(*args, **kwargs):
        pytest.fail("no quarantined trait is passed to prediction")

    summary = run_pipeline(config, dataclasses.replace(bindings, fit=fit, predict=unexpected_prediction), BUDGET)
    assert set(summary["score"]["quarantined"]) == set((*config.diseases, *config.traits))
    assert summary["score"]["prediction_batches"] == 0 and summary["score"]["models"] == 0
    assert summary["effects"]["variant_tables"].startswith("0 ")
    assert (config.run_directory / "report" / "accuracy.tsv").read_text().splitlines() == ["\t".join(output_tables.ACCURACY.columns)]
    assert (config.run_directory / "export" / COMPLETE_FILE).is_file()
