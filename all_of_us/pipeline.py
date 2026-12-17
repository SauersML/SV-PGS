"""The pipeline that runs inside the All of Us workspace: imputed batches to held-out scores, one step after another (``_STEPS``).

A step writes into ``<run>/<step>.partial`` and is complete once that directory, holding COMPLETE_FILE with the step's key, is
renamed to ``<run>/<step>``. The key is a digest of the config and files the step reads, the keys of the steps before it and its
version (STEP_VERSIONS).

Before it makes a step, a run looks for one with that key: on this disk, in the run's mirror in the workspace bucket, and in the
mirrors of the runs it is based on (``Run.find``). It brings a finished step to this disk only when something reads its files, and
goes on from what a stopped run finished of a step. A step under another key is moved aside as ``<step>.superseded-<key>`` and
leaves the mirror, but the run stops first where that would repeat a finished step that no run makes again unasked
(``Step.if_finished``).

Every output is derived from participants and stays in the workspace: nothing is sent anywhere, and moving a staged file out is a
person's action. Progress shows only as empty marker files named by step and event."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from pathlib import Path
import shutil
import time
from typing import Any, Mapping, Sequence

from all_of_us.bucket import Remote
from all_of_us.config import ARMS, REGIONS_DIRECTORY, WorkspaceBindings, WorkspaceConfig
from all_of_us.direct_sv import direct_sv_inputs, direct_sv_step
from all_of_us.effects import CONFIDENCE_LEVEL, JACKKNIFE_BLOCKS, effects_step
from all_of_us.fit import fit_budget, fit_step
from all_of_us.measurement import measurement_step
from all_of_us.mirror import fetch_units
from all_of_us.people import cohort_step
from all_of_us.report import report_inputs, report_step
from all_of_us.run import (
    ARM_PARTS,
    CARRIED,
    COMPLETE_FILE,
    Disk,
    KEY_FILE,
    PARTIAL,
    Run,
    STEP_NAMES,
    Step,
    StepPart,
    set_aside,
    step_key,
    step_versions,
    utc,
    write_json,
    write_marker,
)
from all_of_us.samples import samples_inputs, samples_step
from all_of_us.score import score_step
from all_of_us.store import store_inputs, store_step
from all_of_us.traits import phenotype_inputs, phenotypes_step
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.content_identity import bytes_digest
from sv_pgs.output_tables import EXPORTABLE_FILE, exportable_tables
from sv_pgs.phase_timer import timing
from sv_pgs.units import sync

LOGGER = logging.getLogger(__name__)


def _steps_read(name: str) -> set[str]:
    """Every step that ``name`` reads, directly or through another."""
    (step,) = [step for step in _STEPS if step.name == name]
    return set(step.upstream).union(*map(_steps_read, step.upstream))


def _finished_as(versions: Mapping[str, int] | None) -> str:
    """The ``versions`` of a finished step's record, in words."""
    return "finished before steps had versions" if versions is None else f"of version {' and '.join(map(str, sorted(set(versions.values()))))}"


def _why_again(run: Run, step: Step) -> str:
    """Why ``step``, of which there is something under another key, has to be made again."""
    records = [record for place in run.places(step.name) if (record := place.read(f"{step.name}/{COMPLETE_FILE}")) is not None]
    if not records:
        return f"the {step.name} step begun there is of another version, config or input"
    before, now = json.loads(records[0]).get("versions"), step_versions(step, run.config)
    if before is not None and all(before.get(name, number) == number for name, number in now.items()):
        return f"the {step.name} step's input files or its config are not those it was made from"
    either = ", or its input files or config have changed" if before is None else ""
    return f"the {step.name} step there is {_finished_as(before)}, and this code writes {_finished_as(now).removeprefix('of ')}{either}"


def _refit_cost(config: WorkspaceConfig) -> str:
    """What a person can do about a fit that would be made again. A region's own run (``region_runs``) knows only its region."""
    traits, regions = len(config.diseases) + len(config.traits), config.fit_regions or ()
    others = ", and as many in each other region whose fit is not of this version, config and input" if config.run_directory.parent.name == REGIONS_DIRECTORY else ""
    return (
        "It must not be compared with a fit of this run. --refit (launcher/workspace/submit.sh: REFIT=1) sets it aside and fits "
        f"{len(ARMS)} arms of {traits} traits again{f' in each of {len(regions)} regions' if regions else ''}, "
        f"{len(ARMS) * traits * len(config.model_folds()) * max(len(regions), 1)} models, hours on a GPU{others}. Without it nothing here is changed."
    )


def _stop_before_repeating(run: Run, step: Step) -> None:
    """Called before ``step``, of which there is something under another key, is made: stops the run where a finished step with
    ``Step.if_finished``, of the run or of one of its regions, is ``step`` or reads it, so that it would be made again. A fit is
    finished from its first saved model."""
    for kept in _STEPS:
        if kept.if_finished is None or kept.name in run.repeats or step.name not in {kept.name, *_steps_read(kept.name)}:
            continue
        for place in run.places(kept.name):
            regions = sorted({name.split("/")[1] for name in place.sizes(f"{REGIONS_DIRECTORY}/")})
            for held in (place, *(place.within(f"{REGIONS_DIRECTORY}/{region}/") for region in regions)):
                here, record = f"{held.url.rstrip('/')}/{kept.name}", held.read(f"{kept.name}/{COMPLETE_FILE}")
                models = held.sizes(f"{kept.name}{PARTIAL}/models/") if record is None else {}
                if record is not None:
                    found = f"{here} holds a finished {kept.name} ({_finished_as(json.loads(record).get('versions'))})"
                elif models:
                    saved = len({"/".join(name.split("/")[:4]).removesuffix(".json") for name in models})
                    found = f"{here}{PARTIAL} holds an unfinished {kept.name} with {saved} saved models (one an arm and trait)"
                else:
                    continue
                raise RuntimeError(f"{found}, which this run would make again: {_why_again(run, step)}. {kept.if_finished(run.config)}")


def _give_up_others(run: Run, step: Step, key: str) -> None:
    """Make way for ``step`` under ``key``: what is there of it under another key is set aside on this disk and removed from the
    mirror, unless that would repeat finished work (``_stop_before_repeating``). Only the driver removes it: a push that finds
    another key in the mirror refuses to write there."""
    others = []
    for place in run.places(step.name):
        record, begun = place.read(f"{step.name}/{COMPLETE_FILE}"), place.read(f"{step.name}{PARTIAL}/{KEY_FILE}")
        if record is not None and json.loads(record)["key"] != key:
            others.append((place, step.name, json.loads(record)["key"]))
        if begun is not None and begun.decode() != key and place not in run.bases:
            others.append((place, f"{step.name}{PARTIAL}", begun.decode()))
    if others:
        _stop_before_repeating(run, step)
    for place, name, other in others:
        if isinstance(place, Disk):
            set_aside(place.root / name, other)
        elif place is run.mirror:
            # Its record or key first: cut off here, what is left of it is not taken for a step.
            place.delete(sorted(place.sizes(f"{name}/"), key=lambda entry: entry not in (f"{name}/{COMPLETE_FILE}", f"{name}/{KEY_FILE}")))


def _run_step(run: Run, step: Step) -> dict[str, Any]:
    """Run ``step`` unless its key's output is complete. Whichever way it ends, one line ``timing: step_<name> <seconds> s
    state=<reused|computed|part|failed>`` (``phase_timer``) says so, its seconds from before its key: a step reused costs
    its key's input digests, and a step made again where a copy of it was meant to be reused shows as computed. So a
    run's progress log names each step it passed, and benchmarks/round_timeline.py checks that no step went unlogged."""
    # Every run keys every step, a completed one too, so a resumed run's start pays each step's input identities
    # (``each``): ``timing: <step>_key`` gives what each one cost.
    started = time.perf_counter()
    for name in step.key_reads:
        run.output(name)
    key = step_key(step, run.config, run.keys)
    timing(f"{step.name}_key", time.perf_counter() - started)
    root = run.config.run_directory
    final, partial = root / step.name, root / f"{step.name}{PARTIAL}"
    if final.exists() and not (final / COMPLETE_FILE).is_file():
        raise RuntimeError(f"{final} exists without {COMPLETE_FILE}, so this driver did not write it; move it away first.")
    found = run.find(step.name, key)
    if found is not None:
        # A finished fit was checked when its partial was finalized (below); checking it again here would load
        # every saved model on each later pass, which a resumed score or effects step must not do.
        if final.exists() and not isinstance(found.place, Disk):
            set_aside(final, json.loads((final / COMPLETE_FILE).read_text(encoding="utf-8"))["key"])
        run.keys[step.name] = key
        write_marker(run.config, step.name, "skipped")
        timing(f"step_{step.name}", time.perf_counter() - started, state="reused")
        return dict(json.loads(found.record)["summary"])
    if run.finish and step.name in CARRIED:
        raise ValueError(f"{step.name} is not complete here under this run's key, and a finishing run makes no step before the fit.")
    if run.finish and step.name in ("fit", *ARM_PARTS) and (partial / KEY_FILE).is_file() and (partial / KEY_FILE).read_text(encoding="utf-8") != key:
        raise ValueError(
            f"the {step.name} parts here are keyed {(partial / KEY_FILE).read_text(encoding='utf-8')[:16]}, not {key[:16]}: the arms' runs "
            "ran other code or config than this finishing run, which makes none of them."
        )
    _give_up_others(run, step, key)
    if partial.exists() and not (partial / KEY_FILE).is_file():
        set_aside(partial, "unkeyed")
    partial.mkdir(parents=True, exist_ok=True)
    (partial / KEY_FILE).write_text(key, encoding="utf-8")
    write_marker(run.config, step.name, "started")
    try:
        if run.mirror is not None:
            fetch_units(run.mirror, partial, key)
        summary = step.body(run, partial)
    except StepPart:
        # The steps after this one key their parts by it (ARM_PARTS), as they would key their whole steps.
        run.keys[step.name] = key
        run.parts.add(step.name)
        write_marker(run.config, step.name, "part-done")
        timing(f"step_{step.name}", time.perf_counter() - started, state="part")
        raise
    except BaseException as error:
        write_marker(run.config, step.name, f"failed-{type(error).__name__}")
        timing(f"step_{step.name}", time.perf_counter() - started, state="failed")
        raise
    sync(partial)
    write_json(partial / COMPLETE_FILE, {"key": key, "versions": step_versions(step, run.config), "summary": summary, "finished": utc()})
    os.rename(partial, final)
    run.keys[step.name] = key
    write_marker(run.config, step.name, "completed")
    timing(f"step_{step.name}", time.perf_counter() - started, state="computed")
    return summary


EXPORT_SOURCES = ("report", "effects")
"""The steps whose files the export step may stage, each listing its own in its EXPORTABLE_FILE."""


def _export_step(run: Run, directory: Path) -> dict[str, Any]:
    """The report and effects summaries the config names, staged in ``<run>/export``, and nothing else. Every table the
    two steps list is checked beside those before it, in EXPORT_SOURCES' order, whether or not this config stages it: they
    may leave the workspace at different times and are read together all the same."""
    passed, refused = exportable_tables([
        run.output(step) / name for step in EXPORT_SOURCES for name in json.loads((run.output(step) / EXPORTABLE_FILE).read_text(encoding="utf-8"))
    ])
    exportable = {path.name: path for path in passed}
    for name in run.config.export:
        if name in refused:
            raise ValueError(refused[name])
        if name not in exportable:
            raise ValueError(f"{name!r} is not a report output; only {sorted(exportable)} can be staged.")
        shutil.copy2(exportable[name], directory / name)
    return {"staged": list(run.config.export), "sent": "nothing: moving a staged file out of the workspace is the user's action"}


_STEPS = (
    Step("samples", (), samples_inputs, samples_step),
    # The store reads only the samples step's half manifests and groups (``_store_sample_layout``), so it follows samples
    # directly and is keyed by them, not by phenotypes, cohort or the folds.
    Step("store", (), store_inputs, store_step, key_reads=("samples",), if_finished=lambda config: "A store takes days to convert. To convert it again, move it away."),
    Step("phenotypes", (), phenotype_inputs, phenotypes_step, definitions=True),
    Step(
        "cohort", ("samples", "phenotypes"),
        lambda config: config.calibration_fraction if config.cross_fit else (config.calibration_fraction, config.model_folds()),
        cohort_step,
    ),
    Step("measurement", ("samples", "cohort", "store"), lambda config: None, measurement_step),
    Step("direct_sv", ("samples", "cohort", "store", "measurement"), direct_sv_inputs, direct_sv_step),
    # What a config leaves unset adds nothing to the fit's key, so a new option moves no finished fit's.
    Step("fit", ("cohort", "measurement", "direct_sv"), lambda config: (
        config.seed, config.disease_likelihood, config.annotated_prior, config.fit_minimum_minor_allele_frequency, config.fit_minimum_r2,
        None if config.fit_variant_sites is None else bytes_digest(Path(config.fit_variant_sites)), config.fit_region,
        *(() if config.mode_orders is None else (("mode_search", config.mode_seed_models, config.mode_orders),)),
        *(() if config.fit_memory_gb is None else (("fit_memory_gb", config.fit_memory_gb),)),
    ), fit_step, if_finished=_refit_cost),
    Step("score", ("cohort", "fit"), lambda config: None, score_step),
    # The report reads no effects, so the held-out comparison is there before the per-record tables are written.
    Step("report", ("cohort", "score"), report_inputs, report_step),
    Step(
        "effects", ("cohort", "fit", "score"), lambda config: {
            "jackknife_blocks": JACKKNIFE_BLOCKS, "confidence": CONFIDENCE_LEVEL,
            "locus_panel": None if config.locus_panel is None else bytes_digest(Path(config.locus_panel)),
        },
        effects_step,
    ),
    Step("export", ("report", "effects"), lambda config: config.export, _export_step),
)


def _steps(run: Run, steps: Sequence[Step], through: str | None, label: str) -> dict[str, dict[str, Any]]:
    """Run ``steps`` in order for ``run``, through ``through`` when given. A step stopped after its part (StepPart) ends the
    run there, except that after a partial fit the steps of ARM_PARTS do their own parts, skipping the report even
    when it is ``through`` so each arm leaves its effects and handoff. The run's opened store is closed at the end,
    however it ends."""
    summaries = {}
    try:
        for step in steps:
            if run.parts and step.name not in ARM_PARTS:
                if "fit" not in run.parts:
                    break
                continue
            try:
                summaries[step.name] = _run_step(run, step)
            except StepPart as part:
                LOGGER.info("workspace pipeline: %s%s stopped after its part: %s", label, step.name, part)
            if step.name == through:
                break
    finally:
        if run.store is not None:
            run.store.close()
            run.store = None
    return summaries


def run_pipeline(
    config: WorkspaceConfig,
    bindings: WorkspaceBindings,
    budget: ComputeBudget,
    *,
    through: str | None = None,
    # Convert only the config's chromosome at this index, and stop there unless the store is then whole.
    store_shard: int | None = None,
    # Fit only these of ARMS. Unless every arm is then here, score and summarize them (ARM_PARTS) and stop there.
    fit_arms: Sequence[str] | None = None,
    # Finish from the parts of the runs that fitted the arms (``mirror.adopt``), making no step before the fit, fitting nothing
    # and reading no store: it needs only what FINISH_INPUTS names and the other steps' records.
    finish: bool = False,
    # Set a finished fit aside and fit again, where the run would stop (``_stop_before_repeating``).
    refit: bool = False,
    # This run's copy in the workspace bucket, and those of the runs it is based on, each looked through for finished steps.
    mirror: Remote | None = None,
    bases: Sequence[Remote] = (),
) -> dict[str, dict[str, Any]]:
    """Run every step in order, through ``through`` when given, going on from what is finished here or in a mirror.

    With ``fit_regions`` the steps before the fit are made once, and each region's fit and later steps in its own directory
    (``_region_steps``), their summaries named REGIONS_DIRECTORY/<name>/<step>. No step's key names
    the other arguments, so runs that split the work make parts of the same steps."""
    if through is not None and through not in STEP_NAMES:
        raise ValueError(f"through must be one of {STEP_NAMES}.")
    if store_shard is not None and not 0 <= store_shard < len(config.chromosomes):
        raise ValueError(f"store_shard indexes the config's {len(config.chromosomes)} chromosomes; got {store_shard}.")
    config.run_directory.mkdir(parents=True, exist_ok=True)
    if fit_arms is not None and (not fit_arms or not set(fit_arms) <= set(ARMS)):
        raise ValueError(f"fit_arms names some of {ARMS}; got {fit_arms}.")
    if finish and (store_shard is not None or fit_arms is not None):
        raise ValueError("a finishing run neither converts a store shard nor fits an arm.")
    run = Run(
        config, bindings, budget, {}, None if store_shard is None else (config.chromosomes[store_shard],), None if fit_arms is None else tuple(fit_arms),
        finish=finish, repeats=frozenset({"fit"} if refit else ()), mirror=mirror, bases=tuple(bases),
    )
    if config.fit_regions is None:
        return _steps(run, _STEPS, through, "")
    summaries = _steps(run, [step for step in _STEPS if step.name in CARRIED], through, "")
    if run.parts or through in CARRIED:
        return summaries
    for name, region in config.region_runs():
        summaries.update({f"{REGIONS_DIRECTORY}/{name}/{done}": summary for done, summary in _region_steps(run, region, through).items()})
    return summaries


def _region_steps(shared: Run, config: WorkspaceConfig, through: str | None) -> dict[str, dict[str, Any]]:
    """One region's fit and the steps after it (``WorkspaceConfig.region_runs``) in its own run directory. The shared run's
    steps before the fit are linked there under their own keys, so no region makes them again. Where the fit stopped after its
    part (``fit_arms``), the region's later steps stop at theirs (ARM_PARTS)."""
    config.run_directory.mkdir(parents=True, exist_ok=True)
    later = [step for step in _STEPS if step.name not in CARRIED]
    for name in CARRIED:
        link = config.run_directory / name
        if link.exists() and not link.is_symlink():
            raise RuntimeError(f"{link} is not the shared run's {name}; move it away first.")
        if not link.is_symlink():
            link.symlink_to(os.path.relpath(shared.config.run_directory / name, config.run_directory), target_is_directory=True)
    run = Run(
        config, shared.bindings, shared.budget, dict(shared.keys), None, shared.fit_arms, finish=shared.finish, repeats=shared.repeats,
        mirror=None if shared.mirror is None else shared.mirror.within(f"{REGIONS_DIRECTORY}/{config.run_directory.name}/"), shared=shared,
    )
    return _steps(run, later, through, f"region {config.run_directory.name}: ")


def completed_through(config: WorkspaceConfig, through: str) -> bool:
    """Whether the run holds ``through`` completed (launcher/workspace runs its AFTER_SCRIPT only then): in every
    region's run directory when the run fits regions and ``through`` is the fit or a later step, else in its own."""
    if through not in STEP_NAMES:
        raise ValueError(f"through must be one of {STEP_NAMES}.")
    regional = config.fit_regions is not None and STEP_NAMES.index(through) >= STEP_NAMES.index("fit")
    return all((run.run_directory / through / COMPLETE_FILE).is_file() for run in ([region for _name, region in config.region_runs()] if regional else [config]))


def check_fit_memory(config: WorkspaceConfig, mirrored: Path, through: str, refit: bool, budget: ComputeBudget) -> None:
    """Raises what ``fit_budget`` would in a job that makes the fit, before the job restores its run from ``mirrored``. A finished
    fit needs no memory."""
    held = dataclasses.replace(config, run_directory=mirrored)
    if STEP_NAMES.index(through) >= STEP_NAMES.index("fit") and (refit or not completed_through(held, "fit")):
        fit_budget(config, budget)
