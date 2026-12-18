"""The gain over all traits (``across_traits``) of several finished runs together, such as a round's, which has one run for each trait. It reads
their cohorts and scores as the report does and starts no fit."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Sequence

import numpy as np

from all_of_us import mirror
from all_of_us.across_traits import EVERYBODY, MAIN, Tested, UNREAD, across_traits
from all_of_us.bucket import Remote
from all_of_us.config import ARMS, WorkspaceConfig, workspace_bindings
from all_of_us.held_out import method_pairs
from all_of_us.output_tables import ACROSS_TRAITS, read_table, write_tables
from all_of_us.report import RunReading, read_run, run_tests
from all_of_us.run import CARRIED, COMPLETE_FILE, Run, STEP_VERSIONS, fetch_step, read_config
from sv_pgs.compute_budget import detect_compute_budget

LOGGER = logging.getLogger(__name__)
CONFIG, MIRROR = "run_config.json", "run"
"""What a run's folder in the ops bucket holds: its config, and its mirror (launcher/workspace/run_step.sh)."""
NOT_FINISHED = "not finished"
"""Why a trait doesn't count whose run has no report yet, or isn't there."""


class RunsApart(ValueError):
    """Runs that don't belong in one number for all traits, and why."""


def _finished(step: str, places: Sequence[Remote]) -> tuple[Remote, bytes] | None:
    """The first of ``places`` that holds the finished ``step``, and its record there."""
    for place in places:
        if (record := place.read(f"{step}/{COMPLETE_FILE}")) is not None:
            return place, record
    return None


def _opened(folder: str, place: Path, left_out_people: Path | None) -> tuple[Run | None, tuple[str, ...]]:
    """The run in ``folder``, what the report reads of it and its report brought to ``place``, and its traits. No run where one of these steps isn't
    finished; where there is no config either, the folder's name stands for its traits. Nothing is written to a mirror."""
    name = folder.rpartition("/")[2]
    written = mirror.GcsRemote(folder).read(CONFIG)
    if written is None:
        LOGGER.warning("main number: there is no run at %s", folder)
        return None, (name,)
    (place / CONFIG).write_bytes(written)
    remote, bases = mirror.mirrors(f"{folder}/{MIRROR}")
    config = read_config(place / CONFIG, remote)
    traits = (*config.diseases, *config.traits)
    found = {step: _finished(step, (remote, *bases) if step in CARRIED else (remote,)) for step in ("cohort", "score", "report")}
    if unfinished := [step for step, held in found.items() if held is None]:
        LOGGER.warning("main number: %s has not finished %s", name, ", ".join(unfinished))
        return None, traits
    for step, held in found.items():
        assert held is not None
        if step == "report" and (made := json.loads(held[1])["versions"]["report"]) != STEP_VERSIONS["report"]:
            raise RunsApart(
                f"{name}'s report has version {made} of the main number, and this program makes version {STEP_VERSIONS['report']}: read the runs with the "
                "commit that made all their reports."
            )
        fetch_step(held[0], step, held[1], place)
    config = dataclasses.replace(
        config, run_directory=place, marker_directory=None, baseline_directory=None, left_out_people=left_out_people or config.left_out_people,
    )
    return Run(config, workspace_bindings(), detect_compute_budget(), {}), traits


def _require_together(first: tuple[str, WorkspaceConfig, RunReading], name: str, config: WorkspaceConfig, read: RunReading) -> None:
    """Refuse a run whose traits can't be added to those of the ``first``: the error of a sum needs the same people in the same families, and the main
    number the same fold and the same people left out."""
    beside, first_config, one = first
    if (one.cohort.research_ids, one.cohort.ancestry) != (read.cohort.research_ids, read.cohort.ancestry) or not np.array_equal(one.cohort.families, read.cohort.families):
        why = "has other people or families"
    elif first_config.test_fold() != config.test_fold():
        why = f"tests fold {config.test_fold()} and not fold {first_config.test_fold()}"
    elif not np.array_equal(one.cohort.folds, read.cohort.folds):
        why = "has its people in other folds"
    elif not np.array_equal(one.readings[0].main, read.readings[0].main):
        why = "leaves other people out of the main number"
    else:
        return
    raise RunsApart(f"{name} doesn't belong together with {beside}: it {why}.")


def _require_as_reported(name: str, report: Path, tested: Sequence[Tested]) -> None:
    """Refuse a run whose own report has other numbers than its scores give here, as with another list of people."""
    own = {(row["candidate"], row["baseline"], row["cell"], row["level"], row["trait"], row["people"]): row for row in read_table(report / ACROSS_TRAITS.name)}
    shown = MAIN if any(one.people == MAIN for one in tested) else EVERYBODY
    for one in tested:
        if one.people != shown or not np.isfinite(one.gain.estimate):
            continue
        reported = own.get((*one.pair, *one.cell, one.trait, one.people), {}).get("baseline_r2") or math.nan
        # A table writes six digits, and another machine's last bits can move the last of them.
        if not math.isclose(one.baseline.estimate, float(reported), rel_tol=1e-5):
            raise RunsApart(
                f"{name}'s own report has other numbers for {one.trait} than its scores give here: name the list of people that its report left out "
                "(--left-out-people), or make its report again with this list in its config."
            )


def main_number(folders: Sequence[str], directory: Path, left_out_people: Path | None = None) -> dict[str, Any]:
    """Write the tables of ``across_traits`` for the traits of all the runs in ``folders`` (each gs://<ops bucket>/svpgs/<run>) into ``directory``: what one
    run's report has for the same scores, of the two arms alone. A trait whose run isn't finished is named and counted among those left out.
    ``left_out_people`` is where the list of the runs' config lies on this machine, if it is elsewhere. Runs that don't belong together are refused
    (RunsApart)."""
    first: tuple[str, WorkspaceConfig, RunReading] | None = None
    run_of: dict[str, str] = {}
    unfinished: list[str] = []
    tested: list[Tested] = []
    few_apart: set[tuple[str, str]] = set()
    for folder in (folder.rstrip("/") for folder in folders):
        name = folder.rpartition("/")[2]
        with TemporaryDirectory() as place:
            run, traits = _opened(folder, Path(place), left_out_people)
            for trait in traits:
                if trait in run_of:
                    raise RunsApart(f"{trait} is in {run_of[trait]} and in {name}, and a trait counts once.")
                run_of[trait] = name
            if run is None:
                unfinished += traits
                continue
            read = read_run(run)
            first = first or (name, run.config, read)
            _require_together(first, name, run.config, read)
            more, few = run_tests(run, read)
            _require_as_reported(name, Path(place) / "report", more)
        tested += more
        few_apart.update(few)
    (arms,) = method_pairs(ARMS)
    cells = dict.fromkeys(one.cell for one in tested) or [("all", "all")]
    groups = dict.fromkeys(one.people for one in tested) or [EVERYBODY]
    tested += [
        Tested(arms, cell, trait, people, math.nan, UNREAD, UNREAD, (NOT_FINISHED,)) for cell in cells for people in groups for trait in unfinished
    ]
    fold, people = (0, "no main number: none of the runs is finished") if first is None else (first[1].test_fold(), first[2].people)
    directory.mkdir(parents=True, exist_ok=True)
    tables = across_traits(tested, fold, people, few_apart)
    main = dict(zip(ACROSS_TRAITS.columns, tables[ACROSS_TRAITS.name][0]))
    return {**write_tables(directory, tables), "main_number": main, "main_number_people": people, "not_finished": unfinished}
