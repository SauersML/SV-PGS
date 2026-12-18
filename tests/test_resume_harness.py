"""A preemption costs time, never a different result.

Every step of the workspace pipeline is stopped part way through, at a call inside its own work, and started again, on
the same disk or on a new one restored from the run mirror (as each Batch job is). Its outputs are then those of the
uninterrupted run, byte for byte: gzip's tables by their bytes, not their wall-clock header, NPZ archives by their
arrays, and the step's completion record by its key and summary, not its time. The steps after it read those files and
that key, so they are not run again.

Each case also counts the calls the restart makes again, which states what each step keeps when it stops: the store and
direct_sv steps keep each chromosome they finished, the fit each arm, score and effects each batch; the other steps
start again.
"""
from __future__ import annotations

import dataclasses
import gzip
import importlib
import json
import shutil
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from all_of_us import score as score_step
from all_of_us.config import WorkspaceConfig
from all_of_us.mirror import push
from all_of_us.pipeline import run_pipeline
from all_of_us.run import AWAY, COMPLETE_FILE, KEY_FILE, STEP_NAMES
from sv_pgs.finished import RECORD
from tests.directory_remote import DirectoryRemote
from tests.workspace import BUDGET, _Recorder, _bindings, make_workspace

BOOKKEEPING = ("batches",)
"""The score and effects steps' batches (``sv_pgs.finished``): restart state whose records carry a fresh
generation each time they are written, not an output; the step's outputs are assembled from them and compared."""


class _Preempted(RuntimeError):
    pass


def _outputs(run: Path, steps: Sequence[str]) -> dict[str, object]:
    """Every file of these steps: its bytes, a gzip table's content, an NPZ's arrays, a completion record's key and
    summary, a saved model's record without the id of its making."""
    found: dict[str, object] = {}
    for step in steps:
        for path in sorted((run / step).rglob("*")):
            relative = path.relative_to(run)
            if not path.is_file() or relative.parts[1] in BOOKKEEPING:
                continue
            if path == run / step / COMPLETE_FILE:
                record = json.loads(path.read_text(encoding="utf-8"))
                found[relative.as_posix()] = (record["key"], json.dumps(record["summary"], sort_keys=True))
            elif path.name == RECORD:
                record = json.loads(path.read_text(encoding="utf-8"))
                found[relative.as_posix()] = json.dumps({name: value for name, value in record.items() if name != "build"}, sort_keys=True)
            elif path.suffix == ".npz":
                with np.load(path, allow_pickle=False) as arrays:
                    found[relative.as_posix()] = {name: arrays[name] for name in arrays.files}
            elif path.suffix == ".gz":
                found[relative.as_posix()] = gzip.decompress(path.read_bytes())
            else:
                found[relative.as_posix()] = path.read_bytes()
    return found


def _assert_same(actual: dict[str, object], expected: dict[str, object]) -> None:
    assert sorted(actual) == sorted(expected)
    for name, value in expected.items():
        if isinstance(value, dict):
            assert sorted(actual[name]) == sorted(value), name
            for array, values in value.items():
                np.testing.assert_array_equal(actual[name][array], values, err_msg=f"{name}:{array}")
        else:
            assert actual[name] == value, name


# (step, where it stops: a function its module calls or a binding, the calls that finish before it stops, whether
# the step keeps them: the restart makes again only the calls it does not keep)
STOPS = [
    ("samples", "kinship_folds", 0, False),
    ("store", "_convert_chromosome", 1, True),
    ("phenotypes", "prepare_sample_table", 1, True),
    ("cohort", "development_calibration", 0, False),
    ("measurement", "_group_code_moments", 1, True),
    ("direct_sv", "_direct_chromosome", 1, True),
    ("fit", "bindings.fit", 1, True),
    ("score", "bindings.predict", 1, True),
    ("report", "_gain", 1, False),
    ("effects", "variant_effects", 1, True),
    ("export", "exportable_tables", 0, False),
]
MODULES = {"phenotypes": "traits", "cohort": "people", "export": "pipeline"}
"""The steps whose module has another name."""


class _Calls:
    """The calls made of each function a case stops at, which raises instead of making the one it is to stop at."""

    def __init__(self) -> None:
        self.made: Counter[str] = Counter()
        self.stop: tuple[str, int] | None = None

    def counted(self, where: str, original):
        def call(*args, **kwargs):
            if self.stop == (where, self.made[where]):
                raise _Preempted(f"preempted after {self.made[where]} calls of {where}")
            self.made[where] += 1
            return original(*args, **kwargs)

        return call


@pytest.fixture(scope="module")
def whole(tmp_path_factory: pytest.TempPathFactory):
    """The uninterrupted run, taken one step at a time: each step's calls of its stop's function, and every output."""
    directory = tmp_path_factory.mktemp("resume")
    calls = _Calls()
    with pytest.MonkeyPatch.context() as patch:
        synthetic, client = make_workspace(directory, patch)
        # Several score batches, as the whole-genome workload's memory makes, so the score step has batches to keep.
        patch.setattr(score_step, "score_batches", lambda model_bytes, host_bytes: [range(model, model + 1) for model in range(len(model_bytes))])
        bindings = _bindings(_Recorder(), client)
        bindings = dataclasses.replace(bindings, load_model=calls.counted("bindings.load_model", bindings.load_model))
        for step, where, _finished, _kept in STOPS:
            if where.startswith("bindings."):
                name = where.removeprefix("bindings.")
                bindings = dataclasses.replace(bindings, **{name: calls.counted(where, getattr(bindings, name))})
            else:
                module = importlib.import_module(f"all_of_us.{MODULES.get(step, step)}")
                patch.setattr(module, where, calls.counted(where, getattr(module, where)))
        # With a GATK-SV call set, so the direct_sv step has chromosomes to merge and with_sv fits its rows.
        config = WorkspaceConfig.from_mapping({
            **synthetic.raw, "calibration_fraction": .3, "annotated_prior": False,
            "direct_sv": {"gatksv_calls": synthetic.gatksv_pattern},
        })
        run = config.run_directory

        def through(step: str, mirror: DirectoryRemote | None = None) -> None:
            calls.made.clear()
            run_pipeline(config, bindings, BUDGET, through=step, mirror=mirror)

        totals = {}
        for step, where, _finished, _kept in STOPS:
            through(step)
            totals[step] = calls.made[where]
        kept_run = directory / "whole"
        shutil.copytree(run, kept_run)

        def before(step: str) -> None:
            """The run as it was when ``step`` began."""
            later = STEP_NAMES[STEP_NAMES.index(step):]
            shutil.rmtree(run)
            shutil.copytree(kept_run, run, ignore=lambda directory, names: later if Path(directory) == kept_run else ())

        yield SimpleNamespace(run=run, whole_run=kept_run, calls=calls, through=through, before=before, totals=totals, outputs=_outputs(run, STEP_NAMES))


@pytest.mark.parametrize("mirrored", [True, False], ids=["new-disk", "same-disk"])
@pytest.mark.parametrize("step,where,finished,kept", STOPS, ids=[stop[0] for stop in STOPS])
def test_a_step_stopped_part_way_and_started_again_makes_an_uninterrupted_run_s_outputs(whole, tmp_path, step, where, finished, kept, mirrored) -> None:
    run, calls, total = whole.run, whole.calls, whole.totals[step]
    assert total > finished, f"{where} is called {total} times in {step}"
    whole.before(step)
    calls.stop = where, finished
    with pytest.raises(_Preempted):
        whole.through(step)
    calls.stop = None
    assert calls.made[where] == finished and not (run / step / COMPLETE_FILE).exists()
    remote = None
    if mirrored:
        remote = DirectoryRemote(tmp_path / "mirror")
        push(run, remote)
        shutil.rmtree(run)
    whole.through(step, remote)
    assert calls.made[where] == (total - finished if kept else total)
    assert step == "fit" or not calls.made["bindings.fit"]
    # On a new disk, the steps before it are there only where it read them.
    through_step = [name for name in STEP_NAMES[: STEP_NAMES.index(step) + 1] if (run / name).exists()]
    assert step in through_step and (mirrored or len(through_step) == STEP_NAMES.index(step) + 1)
    # Of a store that the step reads by chromosome, the codes of those that it had finished stay on the mirror.
    away = {f"{name}/{file}" for name in through_step if (run / name / AWAY).exists() for file in json.loads((run / name / AWAY).read_text())}
    assert bool(away) == (mirrored and step in ("measurement", "direct_sv"))
    found = {name: value for name, value in _outputs(run, through_step).items() if not name.endswith(AWAY)}
    _assert_same(found, {name: value for name, value in whole.outputs.items() if name.split("/")[0] in through_step and name not in away})


@pytest.mark.parametrize("step,where,payload", [("score", "bindings.predict", "predictions.npz"), ("effects", "variant_effects", "*.tsv.gz")])
def test_an_interrupted_assembly_opens_no_model_and_a_damaged_batch_alone_is_made_again(whole, step, where, payload) -> None:
    """The step stopped after its last batch, its own tables half written; then the same with one batch's file cut
    short, under its record."""
    directory = whole.run / step
    expected = {name: value for name, value in whole.outputs.items() if name.split("/")[0] == step}
    for damaged in (False, True):
        whole.before(step)
        shutil.copytree(whole.whole_run / step, directory)
        (directory / COMPLETE_FILE).unlink()
        for path in directory.iterdir():
            if path.is_file() and path.name != KEY_FILE:
                path.write_bytes(b"interrupted assembly")
        if damaged:
            batch = next(path for record in sorted(directory.glob(f"batches/*/*/{RECORD}")) for path in sorted(record.parent.glob(payload)))
            batch.write_bytes(batch.read_bytes()[:-1])
        whole.through(step)
        assert whole.calls.made[where] == damaged and bool(whole.calls.made["bindings.load_model"]) == damaged
        _assert_same(_outputs(whole.run, (step,)), expected)
