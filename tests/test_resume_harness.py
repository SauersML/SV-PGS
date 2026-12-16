"""A preemption costs time, never a different result.

Every step of the workspace pipeline is stopped part way through, at a call inside its own work, and started again, on
the same disk or on a new one restored from the run mirror (as each Batch job is). Its outputs are then those of the
uninterrupted run, byte for byte: gzip's tables by their bytes, not their wall-clock header, NPZ archives by their
arrays, and the step's completion record by its key and summary, not its time. The steps after it read those files and
that key, so they are not run again.

Each case also counts the calls the restart makes again, which states what each step keeps when it stops: the store and
direct_sv steps keep each chromosome they finished, the fit each arm, score and effects each batch; the other steps
start again. Within a batch of the score step, its one read of the store is kept as far as it went.
"""
from __future__ import annotations

import dataclasses
import gzip
import json
import shutil
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs import fast_scoring, postfit_checkpoint, workspace_pipeline
from sv_pgs.run_mirror import push, restore
from sv_pgs.workspace_pipeline import COMPLETE_FILE, KEY_FILE, STEP_NAMES, WorkspaceConfig, run_pipeline
from tests.directory_remote import DirectoryRemote
from tests.test_workspace_pipeline import BUDGET, DIRECT_SV_NULL, _bindings, _Recorder, _single_model_batches, _StoreBlocks, make_workspace

BOOKKEEPING = ("batches",)
"""The score and effects steps' committed batches (``postfit_checkpoint``): restart state whose records carry a fresh
generation each time they are written, not an output; the step's outputs are assembled from them and compared."""
HANDOFF = ("fit_key", "model_files")
"""What the mirror adds to a fit step's model record as it pushes it (``run_mirror._push_partial``): the key the model
was fitted under and its files' sizes, so an arm handed to another run carries them. The models themselves, and every
other field of the record, are compared byte for byte."""


class _Preempted(RuntimeError):
    pass


def _outputs(run: Path, steps: Sequence[str]) -> dict[str, object]:
    """Every file of these steps: its bytes, a gzip table's content, an NPZ's arrays, a completion record's key and
    summary."""
    found: dict[str, object] = {}
    for step in steps:
        for path in sorted((run / step).rglob("*")):
            relative = path.relative_to(run)
            if not path.is_file() or relative.parts[1] in BOOKKEEPING:
                continue
            if path.name == COMPLETE_FILE:
                record = json.loads(path.read_text(encoding="utf-8"))
                found[relative.as_posix()] = (record["key"], json.dumps(record["summary"], sort_keys=True))
            elif relative.match("fit/models/*/*.json"):
                record = json.loads(path.read_text(encoding="utf-8"))
                found[relative.as_posix()] = json.dumps({name: value for name, value in record.items() if name not in HANDOFF}, sort_keys=True)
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


# (step, where it stops: a workspace_pipeline function or a binding, the calls that finish before it stops, whether
# the step keeps them: the restart makes again only the calls it does not keep)
STOPS = [
    ("samples", "_calibration_pairs", 0, False),
    ("store", "_convert_chromosome", 1, True),
    ("phenotypes", "prepare_all_of_us_measurement_sample_table", 0, False),
    ("cohort", "development_calibration", 0, False),
    ("measurement", "assemble_half", 1, False),
    ("direct_sv", "_direct_chromosome", 1, True),
    ("fit", "bindings.fit", 1, True),
    ("score", "bindings.predict", 1, True),
    ("report", "_paired", 1, False),
    ("effects", "variant_effects", 1, True),
    ("export", "check_exportable", 1, False),
]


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
        patch.setattr(workspace_pipeline, "score_batches", _single_model_batches)
        bindings = _bindings(_Recorder(), client)
        bindings = dataclasses.replace(bindings, load_model=calls.counted("bindings.load_model", bindings.load_model))
        for _step, where, _finished, _kept in STOPS:
            if where.startswith("bindings."):
                name = where.removeprefix("bindings.")
                bindings = dataclasses.replace(bindings, **{name: calls.counted(where, getattr(bindings, name))})
            else:
                patch.setattr(workspace_pipeline, where, calls.counted(where, getattr(workspace_pipeline, where)))
        # With a GATK-SV call set, so the direct_sv step has chromosomes to merge and with_sv fits its rows.
        config = WorkspaceConfig.from_mapping({
            **synthetic.raw, "calibration_fraction": .3, "annotated_prior": False,
            "direct_sv": {**DIRECT_SV_NULL, "gatksv_calls": synthetic.gatksv_pattern},
        })
        run = config.run_directory

        def through(step: str) -> None:
            calls.made.clear()
            run_pipeline(config, bindings, BUDGET, through=step)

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


def _on_a_new_disk(run: Path, mirror: Path) -> None:
    remote = DirectoryRemote(mirror)
    push(run, remote)
    shutil.rmtree(run)
    restore(run, remote)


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
    if mirrored:
        _on_a_new_disk(run, tmp_path / "mirror")
    whole.through(step)
    assert calls.made[where] == (total - finished if kept else total)
    assert step == "fit" or not calls.made["bindings.fit"]
    through_step = STEP_NAMES[: STEP_NAMES.index(step) + 1]
    _assert_same(_outputs(run, through_step), {name: value for name, value in whole.outputs.items() if name.split("/")[0] in through_step})


@pytest.mark.parametrize("step,where,payload", [("score", "bindings.predict", "predictions.npz"), ("effects", "variant_effects", "*.tsv.gz")])
def test_an_interrupted_assembly_opens_no_model_and_a_damaged_batch_alone_is_made_again(whole, step, where, payload) -> None:
    """The step stopped after its last batch, its own tables half written; then the same with one batch's file damaged at
    its size, under its completion record."""
    partial = whole.run / f"{step}.partial"
    expected = {name: value for name, value in whole.outputs.items() if name.split("/")[0] == step}
    for damaged in (False, True):
        whole.before(step)
        shutil.copytree(whole.whole_run / step, partial)
        (partial / COMPLETE_FILE).unlink()
        for path in partial.iterdir():
            if path.is_file() and path.name != KEY_FILE:
                path.write_bytes(b"interrupted assembly")
        if damaged:
            batch = next(path for record in sorted(partial.glob("batches/*/complete.json")) for path in sorted(record.parent.glob(payload)))
            batch.write_bytes(bytes([batch.read_bytes()[0] ^ 1]) + batch.read_bytes()[1:])
        whole.through(step)
        assert whole.calls.made[where] == damaged and bool(whole.calls.made["bindings.load_model"]) == damaged
        _assert_same(_outputs(whole.run, (step,)), expected)


def test_a_score_read_stopped_part_way_goes_on_from_its_mirrored_kept_read(whole, monkeypatch, tmp_path) -> None:
    """A batch's read of the store, the score step's longest piece of work, starts again where the kept read ends, and the
    completed step keeps no kept read."""
    # Reads of a few rows, so the synthetic store's read has blocks to stop between.
    batches, blocks = fast_scoring._batches, _StoreBlocks.iter_code_blocks
    monkeypatch.setattr(fast_scoring, "_batches", lambda *args: [(batch, min(rows, 2)) for batch, rows in batches(*args)])
    read: list[tuple[int, int]] = []
    stop = None

    def reading(self, variant_ranges, buffers):
        for start, stop_row, codes in blocks(self, variant_ranges, buffers):
            if len(read) == stop:
                raise _Preempted("preempted read")
            read.append((start, stop_row))
            yield start, stop_row, codes

    monkeypatch.setattr(_StoreBlocks, "iter_code_blocks", reading)
    whole.before("score")
    whole.through("score")
    expected, every = _outputs(whole.run, ("score",)), list(read)
    assert len(every) > 6
    whole.before("score")
    monkeypatch.setenv(postfit_checkpoint.READ_SECONDS, "0")
    read.clear()
    stop = 5
    with pytest.raises(_Preempted):
        whole.through("score")
    assert list((whole.run / "score.partial" / "batches").glob(f"*{postfit_checkpoint.READS}*/complete.json"))
    _on_a_new_disk(whole.run, tmp_path / "mirror")
    read.clear()
    stop = None
    whole.through("score")
    assert read == every[5:]
    _assert_same(_outputs(whole.run, ("score",)), expected)
    assert not [path for path in (whole.run / "score" / "batches").iterdir() if postfit_checkpoint.READS in path.name]
