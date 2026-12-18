"""The pipeline that runs inside the All of Us workspace: imputed batches to held-out scores, one step after another (``_STEPS``).

A step is made in ``<run>/<step>``, which holds the step's key from its start (KEY_FILE) and is complete once it holds COMPLETE_FILE,
written last. The key is a digest of the config and files the step reads, the keys of the steps before it and its version
(STEP_VERSIONS).

Before it makes a step, a run looks for one with that key: on this disk, in the run's mirror in the workspace bucket, and in the
mirrors of the runs it is based on (``Run.find``). It brings a finished step to this disk only when something reads its files, and
goes on from what a stopped run finished of a step. A step under another key is set aside as ``<step>.superseded-<key>``, on this
disk and in the mirror, but the run stops first where that would repeat a finished step that no run makes again unasked
(``Step.if_finished``).

The two arms can be fitted by two jobs of one run at once, each on its own machine. Each makes its arm's part of the fit, the scores
and the effects, and the job that ends last finishes the run from both (``_arms_now``).

Every output is derived from participants and stays in the workspace: nothing is sent anywhere, and moving a staged file out is a
person's action. Progress shows only as empty marker files named by step and event."""

from __future__ import annotations

from dataclasses import replace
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
from all_of_us.effects import arm_done, effects_step
from all_of_us.fit import fit_memory, fit_ready, fit_step
from all_of_us.measurement import measurement_step
from all_of_us.mirror import fetch_units, supersede
from all_of_us.output_tables import EXPORTABLE_FILE, exportable_tables
from all_of_us.people import cohort_step
from all_of_us.phenotypes import own_table_in_words
from all_of_us.report import report_inputs, report_step
from all_of_us.run import (
    ARM_PARTS,
    CARRIED,
    COMPLETE_FILE,
    Disk,
    FINISHERS,
    KEY_FILE,
    Run,
    STEP_NAMES,
    Step,
    json_digest,
    key_at,
    set_aside,
    step_key,
    step_versions,
    utc,
    write_json,
    write_marker,
)
from all_of_us.samples import samples_inputs, samples_step
from all_of_us.score import score_step
from all_of_us.store import NO_CALL_FILL, store_inputs, store_step
from all_of_us.traits import phenotype_inputs, phenotypes_step
from sv_pgs import known_genes
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.finished import RECORD, bytes_digest, sync
from sv_pgs.progress import timing

LOGGER = logging.getLogger(__name__)
# The exit status by which a job tells run_step.sh that it made its part; 0 to 3 have other meanings.
PART = 4
"""The exit status of a job that made its part of a step, a store shard's or an arm's, where another job makes the rest
(launcher/workspace/run_step.sh)."""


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
        "It must not be compared with a fit of this run. An unfinished one goes on only with the commit, config and input it was begun with. "
        "--refit (launcher/workspace/submit.py: REFIT=1) sets it aside and fits "
        f"{len(ARMS)} arms of {traits} traits again{f' in each of {len(regions)} regions' if regions else ''}, "
        f"{len(ARMS) * traits * len(config.model_folds()) * max(len(regions), 1)} models, hours on a GPU{others}. Without it nothing here is changed."
    )


def _stop_before_repeating(run: Run, step: Step) -> None:
    """Called before ``step``, of which there is something under another key, is made: stops the run where a finished step with
    ``Step.if_finished``, of the run or of one of its regions, is ``step`` or reads it, so that it would be made again. A fit counts
    from its start: its hours are a person's to give up. Of a step in its ``key_reads`` a finished one need not mind that it is made
    again, for only what it reads there is in its key. Where none of this version is finished, all there are are lost all the same, and
    the run stops before it changes that step too."""
    for kept in _STEPS:
        reads, places = step.name in {kept.name, *_steps_read(kept.name)}, run.places(kept.name)
        if kept.if_finished is None or kept.name in run.repeats or not (reads or step.name in kept.key_reads):
            continue
        records = [record for place in places if (record := place.read(f"{kept.name}/{COMPLETE_FILE}")) is not None]
        if not reads and any(json.loads(record).get("versions") == step_versions(kept, run.config) for record in records):
            continue
        for place in places:
            regions = sorted({name.split("/")[1] for name in place.objects(f"{REGIONS_DIRECTORY}/")})
            for held in (place, *(place.within(f"{REGIONS_DIRECTORY}/{region}/") for region in regions)):
                here, record = f"{held.url.rstrip('/')}/{kept.name}", held.read(f"{kept.name}/{COMPLETE_FILE}")
                if record is not None:
                    found = f"{here} holds a finished {kept.name} ({_finished_as(json.loads(record).get('versions'))})"
                elif kept.name == "fit" and (begun := held.objects("fit/")):
                    models = sum(name.endswith(f"/{RECORD}") for name in begun)
                    found = f"{here} holds an unfinished fit with {models} saved models (one an arm and trait)"
                else:
                    continue
                raise RuntimeError(f"{found}, which this run would make again: {_why_again(run, step if reads else kept)}. {kept.if_finished(run.config)}")


def _in_the_way(run: Run, step: Step, key: str) -> list[tuple[Disk | Remote, str]]:
    """What is there of ``step`` under another key than ``key``: where, and that key. The run stops where making the step would repeat finished
    work (``_stop_before_repeating``), before it has asked or written anything else for it."""
    others = [(place, held) for place in run.places(step.name) if (held := key_at(place, step.name)) not in (None, key)]
    if others:
        _stop_before_repeating(run, step)
    return others


def _give_up_others(run: Run, step: Step, others: Sequence[tuple[Disk | Remote, str]]) -> None:
    """Make way for ``step``: the ``others`` that are ``_in_the_way`` are set aside, on this disk and in the mirror. Only the driver does this: a
    push that finds another key in the mirror refuses to write there."""
    for place, held in others:
        if isinstance(place, Disk):
            set_aside(place.root / step.name, held)
        elif place is run.mirror and key_at(place, step.name) == held:
            supersede(place, step.name, held)


def _run_step(run: Run, step: Step) -> dict[str, Any] | None:
    """``_made``'s summary of ``step``. Whichever way it ends, one line ``timing: step_<name> <seconds> s
    state=<reused|computed|part|failed>`` (``sv_pgs.progress``) says so, its seconds from before its key: a step reused costs
    its key's input digests, and a step made again where a copy of it was meant to be reused shows as computed. So a
    run's progress log names each step it passed."""
    started = time.perf_counter()
    try:
        state, summary = _made(run, step)
    except BaseException as error:
        write_marker(run.config, step.name, f"failed-{type(error).__name__}")
        timing(f"step_{step.name}", time.perf_counter() - started, state="failed")
        raise
    write_marker(run.config, step.name, {"reused": "skipped", "part": "part-done", "computed": "completed"}[state])
    timing(f"step_{step.name}", time.perf_counter() - started, state=state)
    return summary


def _made(run: Run, step: Step) -> tuple[str, dict[str, Any] | None]:
    """How ``step`` came about, and its summary: "reused", finished wherever it lies; "computed"; or, without a summary, "part", where
    this run makes only a part of it."""
    # Every run keys every step, a completed one too, so a resumed run's start pays each step's input identities
    # (``each``): ``timing: <step>_key`` gives what each one cost.
    started = time.perf_counter()
    for name in step.key_reads:
        run.output(name)
    key = run.keys[step.name] = step_key(step, run.config, run.keys)
    timing(f"{step.name}_key", time.perf_counter() - started)
    disk, place = Disk(run.config.run_directory), run.config.run_directory / step.name
    found = run.find(step.name, key)
    if found is not None:
        if place.exists() and not isinstance(found.place, Disk):
            set_aside(place, key_at(disk, step.name) or "unkeyed")
        return "reused", dict(json.loads(found.record)["summary"])
    if key_at(disk, step.name) is None and place.exists() and any(place.iterdir()):
        raise RuntimeError(f"{place} exists without {KEY_FILE}, so this driver did not write it; move it away first.")
    others = _in_the_way(run, step, key)
    if step.ready is not None and all(key_at(held, step.name) != key for held in run.places(step.name)):
        step.ready(run)
    _give_up_others(run, step, others)
    place.mkdir(parents=True, exist_ok=True)
    (place / KEY_FILE).write_text(key, encoding="utf-8")
    write_marker(run.config, step.name, "started")
    if run.mirror is not None:
        fetch_units(run.mirror, place, key, run.arms, run.store_chromosomes if step.name == "store" else None)
    summary = step.body(run, place)
    if summary is None:
        return "part", None
    sync(place)
    write_json(place / COMPLETE_FILE, {"key": key, "versions": step_versions(step, run.config), "summary": summary, "finished": utc()})
    return "computed", summary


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
    Step("phenotypes", (), phenotype_inputs, phenotypes_step),
    Step(
        "cohort", ("samples", "phenotypes"),
        lambda config: config.calibration_fraction if config.cross_fit else (config.calibration_fraction, config.model_folds()),
        cohort_step,
    ),
    Step("measurement", ("samples", "cohort", "store"), lambda config: None, measurement_step),
    Step("direct_sv", ("samples", "cohort", "store", "measurement"), direct_sv_inputs, direct_sv_step),
    # What a config leaves unset adds nothing to the fit's key, so a new option moves no finished fit's.
    Step("fit", ("cohort", "measurement", "direct_sv"), lambda config: (
        config.seed, config.disease_likelihood, config.annotated_prior, config.fit_floors(),
        None if config.fit_variant_sites is None else bytes_digest(Path(config.fit_variant_sites)), config.fit_region,
        *(() if config.mode_orders is None else (("mode_search", config.mode_orders),)),
        bytes_digest(known_genes.FILE),  # the package's table of genes, which the fit reads and no config names
    ), fit_step, if_finished=_refit_cost, ready=fit_ready),
    Step("score", ("cohort", "fit"), lambda config: None, score_step),
    # The report reads no effects, so the held-out comparison is there before the per-record tables are written.
    Step("report", ("cohort", "score"), report_inputs, report_step),
    Step(
        "effects", ("cohort", "fit", "score"), lambda config: None if config.locus_panel is None else bytes_digest(Path(config.locus_panel)), effects_step,
    ),
    Step("export", ("report", "effects"), lambda config: config.export, _export_step),
)


def _steps(run: Run, steps: Sequence[Step], through: str | None, place: str = "") -> dict[str, dict[str, Any]]:
    """Run ``steps`` in order, through ``through`` when given, and return the summaries of the finished ones, each named after
    ``place``. A store shard's run ends at the store, of which it makes only a part. The run is closed at the end (``Run.close``),
    however it ends."""
    summaries = {}
    try:
        for step in steps:
            summary = _run_step(run, step)
            if summary is not None:
                summaries[place + step.name] = summary
                if step.name == "store" and summary["no_calls"] and summary.get("no_call_fill") != [NO_CALL_FILL]:
                    LOGGER.info("workspace pipeline: the store's missing calls were filled by the older rule, each with its ancestry group's own mean")
            elif step.name in CARRIED:
                break
            if step.name == through:
                break
    finally:
        run.close()
    return summaries


def _arms_now(run: Run, runs: Sequence[Run], last: str) -> tuple[str, ...]:
    """The arms that this driver, which was given some of them, makes now in ``runs``, the run or its regions: its own, as long as another
    arm's parts are not all made; every one, which finishes the run, once they are; and none where its own are made and the rest is
    another job's, which it names in the log and in a marker and never waits for. A run that is finished through ``last`` leaves nothing
    to anyone.

    Each job sends its parts to the mirror and only then looks here, so the later of two always sees the other's. Two that look at
    once see both arms' and claim the finish: the first gets it. A job that is started again finds its own claim and goes on."""
    keys, made = zip(*map(_arms_made, runs))
    if all(each.find(last, held[last]) is not None for each, held in zip(runs, keys)):
        return ARMS
    others = [arm for arm in ARMS if arm not in run.arms and not all(arm in each for each in made)]
    mine = "+".join(run.arms)
    if not others:
        finisher = mine if run.mirror is None else run.mirror.claim(f"{FINISHERS}/{json_digest([held['effects'] for held in keys])[:16]}", mine.encode()).decode()
        if finisher == mine:
            LOGGER.info("workspace pipeline: every arm's parts are made or this job's to make; it finishes the run")
            return ARMS
        others = [finisher]
    if not all(set(run.arms) <= each for each in made):
        return run.arms
    for arm in others:
        LOGGER.info("workspace pipeline: %s's parts are all in the mirror; the rest is left to the job of %s. If that job has died, start it again", mine, arm)
        write_marker(run.config, "fit", f"left-to-{arm}")
    return ()


def _arms_made(run: Run) -> tuple[dict[str, str], set[str]]:
    """The key of each of ``run``'s steps, and the arms whose parts are all made under it (``arm_done``), in the mirror where there is
    one: the finished step has taken every arm's in."""
    keys = dict(run.keys)
    for step in _STEPS:
        if step.name not in CARRIED:
            keys[step.name] = step_key(step, run.config, keys)
    key, place = keys["effects"], run.mirror or Disk(run.config.run_directory)
    record = place.read(f"effects/{COMPLETE_FILE}")
    if record is not None and json.loads(record)["key"] == key:
        return keys, set(ARMS)
    units = {arm: arm_done(Path("effects"), key, arm) for arm in ARMS}
    records = {arm: place.read(f"{unit.place.as_posix()}/{RECORD}") for arm, unit in units.items()}
    return keys, {arm for arm, raw in records.items() if raw is not None and json.loads(raw)["facts"] == units[arm].facts}


def run_pipeline(
    config: WorkspaceConfig,
    bindings: WorkspaceBindings,
    budget: ComputeBudget,
    *,
    through: str | None = None,
    # Convert only the config's chromosome at this index, and stop there unless the store is then whole.
    store_shard: int | None = None,
    # Make only these of ARMS, and finish the run if the others' parts are then there (``_arms_now``).
    fit_arms: Sequence[str] | None = None,
    # Make only these diseases' and traits' models, and end with the fit step.
    fit_first: Sequence[str] = (),
    # Set a finished fit aside and fit again, where the run would stop (``_stop_before_repeating``).
    refit: bool = False,
    # This run's copy in the workspace bucket, and those of the runs it is based on, each looked through for finished steps.
    mirror: Remote | None = None,
    bases: Sequence[Remote] = (),
) -> dict[str, dict[str, Any]]:
    """Run every step in order, through ``through`` when given, going on from what is finished here or in a mirror. The result holds
    the summary of every finished step, and none of a step of which only a part was made.

    With ``fit_regions`` the steps before the fit are made once, and each region's fit and later steps in its own directory
    (``region_run``), their summaries named REGIONS_DIRECTORY/<name>/<step>. No step's key names
    the other arguments, so jobs that split the work make parts of the same steps."""
    if through is not None and through not in STEP_NAMES:
        raise ValueError(f"through must be one of {STEP_NAMES}.")
    if store_shard is not None and not 0 <= store_shard < len(config.chromosomes):
        raise ValueError(f"store_shard indexes the config's {len(config.chromosomes)} chromosomes; got {store_shard}.")
    config.run_directory.mkdir(parents=True, exist_ok=True)
    if fit_arms is not None and (not fit_arms or not set(fit_arms) <= set(ARMS)):
        raise ValueError(f"fit_arms names some of {ARMS}; got {fit_arms}.")
    if unknown := sorted(set(fit_first) - {*config.diseases, *config.traits}):
        raise ValueError(f"fit_first names some of the config's diseases and traits; {unknown} are none of them.")
    for name, table in config.trait_tables.items():  # what is wrong with one stops the run here, before the store is paid for
        LOGGER.info("workspace pipeline: %s's own table: %s", name, own_table_in_words(table))
    if fit_arms is not None and config.marker_directory is not None:
        # The run's two jobs mark apart, so what each did, and which one failed, is read from its own directory.
        config = replace(config, marker_directory=config.marker_directory / "+".join(arm for arm in ARMS if arm in fit_arms))
    run = Run(
        config, bindings, budget, {}, None if store_shard is None else (config.chromosomes[store_shard],),
        arms=tuple(arm for arm in ARMS if fit_arms is None or arm in fit_arms), first_traits=tuple(fit_first), repeats=frozenset({"fit"} if refit else ()),
        mirror=mirror, bases=tuple(bases),
    )
    before, later = ([step for step in _STEPS if (step.name in CARRIED) == shared] for shared in (True, False))
    if fit_first:
        later = [step for step in later if step.name == "fit"]
    summaries = _steps(run, before, through)
    if through in CARRIED or len(summaries) < len(before):
        return summaries
    runs = {"": run} if config.fit_regions is None else {
        f"{REGIONS_DIRECTORY}/{name}/": region_run(run, region) for name, region in config.region_runs()
    }
    if run.arms != ARMS:
        arms = _arms_now(run, list(runs.values()), through or STEP_NAMES[-1])
        if arms != ARMS:
            later, through = [step for step in later if arms and step.name in ARM_PARTS], None
        for each in runs.values():
            each.arms = arms
    for place, each in runs.items():
        summaries.update(_steps(each, later, through, place))
    return summaries


def memory_report(config: WorkspaceConfig, bindings: WorkspaceBindings, budget: ComputeBudget) -> str:
    """How much memory the fits of ``config`` take, counted from the steps before the fit in its run directory (``fit_memory``). Nothing is made."""
    run = Run(config, bindings, budget, {})
    for step in CARRIED:
        if run.record(step) is None:
            return f"the {step} step isn't finished in {config.run_directory}, and the fits' memory is counted from what it makes"
    if config.fit_regions is None:
        return fit_memory(run)
    # Every region reads the shared steps, so none needs a directory of its own here.
    regions = [(name, replace(config, fit_region=region.fit_region, fit_regions=None)) for name, region in config.region_runs()]
    return "\n".join(f"{name}: {fit_memory(Run(region, bindings, budget, {}))}" for name, region in regions)


def region_run(shared: Run, config: WorkspaceConfig) -> Run:
    """The run of one region's fit and the steps after it (``WorkspaceConfig.region_runs``) in its own directory. The shared run's
    steps before the fit are linked there under their own keys, so no region makes them again."""
    config.run_directory.mkdir(parents=True, exist_ok=True)
    for name in CARRIED:
        link = config.run_directory / name
        if link.exists() and not link.is_symlink():
            raise RuntimeError(f"{link} is not the shared run's {name}; move it away first.")
        if not link.is_symlink():
            link.symlink_to(os.path.relpath(shared.config.run_directory / name, config.run_directory), target_is_directory=True)
    return Run(
        config, shared.bindings, shared.budget, dict(shared.keys), arms=shared.arms, first_traits=shared.first_traits, repeats=shared.repeats,
        mirror=None if shared.mirror is None else shared.mirror.within(f"{REGIONS_DIRECTORY}/{config.run_directory.name}/"), shared=shared,
    )
