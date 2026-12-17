"""A finished step is found wherever it lies (``Run.find``): on this disk, in the run's mirror, in that of a run it is based on. One that
is cut short or of another key is not. All on the synthetic workspace, its mirrors in local directories."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from all_of_us import pipeline
from all_of_us.config import ARMS, WorkspaceConfig
from all_of_us.mirror import PushIncomplete, fetch_restart, fetch_units, push
from all_of_us.pipeline import run_pipeline
from all_of_us.run import BASES, CARRIED, COMPLETE_FILE, KEY_FILE, STEP_NAMES, Finished, Run, fetch_step
from sv_pgs.units import RECORD, Unit, facts
from tests.directory_remote import DirectoryRemote
from tests.test_workspace_pipeline import BUDGET, _Recorder, _bindings, make_workspace


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory):
    """A finished run, on its disk and in its mirror."""
    directory = tmp_path_factory.mktemp("finished")
    with pytest.MonkeyPatch.context() as patch:
        synthetic, client = make_workspace(directory, patch)
        config = WorkspaceConfig.from_mapping({**synthetic.raw, "marker_directory": None})
        summaries = run_pipeline(config, _bindings(_Recorder(), client), BUDGET)
        push(config.run_directory, DirectoryRemote(directory / "mirror"))
        yield SimpleNamespace(config=config, client=client, summaries=summaries, disk=config.run_directory, mirror=directory / "mirror")


class _Made(Exception):
    """A step's body was called."""


@pytest.fixture
def first_made(finished, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The first step that a run makes, or None where it finds all of them; its disk is ``tmp_path``/run."""

    def stop(step: str):
        def body(_run, _directory):
            raise _Made(step)

        return body

    monkeypatch.setattr(pipeline, "_STEPS", tuple(dataclasses.replace(step, body=stop(step.name)) for step in pipeline._STEPS))
    config = dataclasses.replace(finished.config, run_directory=tmp_path / "run")

    def made(**places) -> str | None:
        try:
            assert run_pipeline(config, _bindings(_Recorder(), finished.client), BUDGET, **places) == finished.summaries
        except _Made as step:
            return str(step)
        return None

    return made


def _lying(finished, tmp_path: Path, where: str) -> tuple[Path, dict[str, object]]:
    """The finished run copied to ``where`` it lies, and what a new run on ``tmp_path``/run is given to find it."""
    own = DirectoryRemote(tmp_path / "own")
    if where == "disk":
        shutil.copytree(finished.disk, tmp_path / "run", symlinks=True)
        return tmp_path / "run", {}
    if where == "disk, beside a mirror":
        shutil.copytree(finished.disk, tmp_path / "run", symlinks=True)
        return tmp_path / "run", {"mirror": own}
    held = tmp_path / ("own" if where == "mirror" else "base")
    shutil.copytree(finished.mirror, held)
    return held, {"mirror": own} if where == "mirror" else {"mirror": own, "bases": [DirectoryRemote(tmp_path / "empty"), DirectoryRemote(held)]}


@pytest.mark.parametrize("where", ["disk", "disk, beside a mirror", "mirror", "base"])
def test_a_finished_step_is_found_wherever_it_lies(finished, first_made, tmp_path: Path, where: str) -> None:
    held, places = _lying(finished, tmp_path, where)
    # Of a run it is based on, a run takes the steps before the fit: the fit is that run's own result.
    assert first_made(**places) == ("fit" if where == "base" else None)
    disk = {path.name for path in (tmp_path / "run").iterdir()}
    if where.startswith("disk"):
        assert disk == set(STEP_NAMES)
        return
    # Only what was read came here: the samples step's files, which the store's key reads.
    assert disk == ({"samples", "fit.partial"} if where == "base" else {"samples"})
    assert bool(list((tmp_path / "own" / BASES).rglob("base"))) == (where == "base")
    if where == "base":
        # Half of the steps in this run's own mirror, and the others where they were.
        shutil.rmtree(tmp_path / "run")
        for step in STEP_NAMES[::2]:
            shutil.copytree(finished.mirror / step, tmp_path / "own" / step)
        shutil.rmtree(tmp_path / "own" / "fit.partial", ignore_errors=True)
        assert first_made(**places) == "score"


@pytest.mark.parametrize("where", ["disk", "mirror", "base"])
def test_a_step_that_is_cut_short_is_not_finished(finished, first_made, tmp_path: Path, where: str) -> None:
    held, places = _lying(finished, tmp_path, where)
    for step in CARRIED if where == "base" else STEP_NAMES:
        record = held / step / COMPLETE_FILE
        content = record.read_bytes()
        record.unlink()
        if where == "disk":
            # The driver renames a step into place with its record, so it did not leave this one.
            with pytest.raises(RuntimeError, match=f"{step} exists without {COMPLETE_FILE}"):
                first_made(**places)
        else:
            assert first_made(**places) == step
            shutil.rmtree(tmp_path / "run")
        record.write_bytes(content)
    if where != "disk":
        # Nor is what a stopped driver was still bringing here.
        (tmp_path / "run").mkdir()
        shutil.copytree(finished.disk / "cohort", tmp_path / "run" / "cohort.restoring")
        (held / "cohort" / COMPLETE_FILE).unlink()
        assert first_made(**places) == "cohort"


@pytest.mark.parametrize("where", ["disk", "mirror", "base"])
def test_a_step_of_another_key_is_not_this_run_s_and_a_finished_store_or_fit_is_never_made_again_in_silence(
    finished, first_made, tmp_path: Path, where: str,
) -> None:
    held, places = _lying(finished, tmp_path, where)
    before_or_fit = STEP_NAMES[: STEP_NAMES.index("fit") + 1]
    for step in CARRIED if where == "base" else STEP_NAMES:
        record = held / step / COMPLETE_FILE
        content = record.read_bytes()
        record.write_text(json.dumps({**json.loads(content), "key": "of other inputs"}))
        # The base's fit is not this run's, so only its store would be repeated.
        stops = step == "store" or (where != "base" and step in before_or_fit)
        if stops:
            everything = {path: path.read_bytes() for path in held.rglob("*") if path.is_file()}
            with pytest.raises(RuntimeError, match=f"holds a finished {'store' if step == 'store' else 'fit'} .*, which this run would make again"):
                first_made(**places)
            assert {path: path.read_bytes() for path in held.rglob("*") if path.is_file()} == everything
        if step == "store":
            record.write_bytes(content)
            continue
        assert first_made(**places, refit=stops) == step
        if where == "disk":
            assert (held / f"{step}.superseded-of other inputs" / COMPLETE_FILE).is_file()
            shutil.rmtree(held / f"{step}.partial")
            shutil.rmtree(held / f"{step}.superseded-of other inputs")
        else:
            # What this run makes again leaves its own mirror, and never that of the run it is based on.
            assert (held / step).exists() == (where == "base")
            shutil.rmtree(tmp_path / "run")
        shutil.rmtree(held / step, ignore_errors=True)
        shutil.copytree((finished.disk if where == "disk" else finished.mirror) / step, held / step)


def test_an_unfinished_fit_of_another_key_in_the_mirror_stops_the_run_too(finished, first_made, tmp_path: Path) -> None:
    held, places = _lying(finished, tmp_path, "mirror")
    (held / "fit").rename(held / "fit.partial")
    (held / "fit.partial" / COMPLETE_FILE).unlink()
    (held / "fit.partial" / KEY_FILE).write_text("of other inputs")
    saved = len(ARMS) * len(finished.config.diseases + finished.config.traits)
    with pytest.raises(RuntimeError, match=f"own/fit.partial holds an unfinished fit with {saved} saved models"):
        first_made(**places)
    assert (held / "fit.partial" / KEY_FILE).read_text() == "of other inputs"
    assert first_made(**places, refit=True) == "fit" and not (held / "fit.partial").exists()


def test_what_a_step_reads_comes_here_and_the_run_ends_as_on_one_disk(finished, tmp_path: Path) -> None:
    """A run whose mirror holds the steps through the fit makes the others on a new disk, bit for bit."""
    mirror = tmp_path / "own"
    shutil.copytree(finished.mirror, mirror, ignore=lambda folder, names: STEP_NAMES[STEP_NAMES.index("score"):] if Path(folder) == finished.mirror else ())
    config = dataclasses.replace(finished.config, run_directory=tmp_path / "run")
    bindings = _bindings(_Recorder(fits_before_failing=0), finished.client)
    assert run_pipeline(config, bindings, BUDGET, mirror=DirectoryRemote(mirror)) == finished.summaries
    assert {step for step in STEP_NAMES if not (config.run_directory / step).exists()} == {"phenotypes", "measurement"}
    for table in sorted((finished.disk / "export").iterdir()):
        assert table.name == COMPLETE_FILE or (config.run_directory / "export" / table.name).read_bytes() == table.read_bytes()


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def test_a_step_that_changes_while_it_is_brought_here_is_not_taken(tmp_path: Path) -> None:
    mirror = tmp_path / "mirror"
    record = '{"key": "a", "summary": {}}'
    _write(mirror / "cohort" / "table.tsv", "rows")
    _write(mirror / "cohort" / COMPLETE_FILE, record)

    class Changing(DirectoryRemote):
        def download(self, name: str, path: Path) -> str | None:
            self.write(f"cohort/{COMPLETE_FILE}", b'{"key": "b", "summary": {}}')
            return super().download(name, path)

    (tmp_path / "run").mkdir()
    with pytest.raises(RuntimeError, match="cohort changed at"):
        fetch_step(Changing(mirror), "cohort", record.encode(), tmp_path / "run")
    assert not (tmp_path / "run" / "cohort").exists()
    run = Run(SimpleNamespace(run_directory=tmp_path / "run"), None, BUDGET, {}, mirror=DirectoryRemote(mirror))
    assert run.find("cohort", "a") is None and isinstance(run.find("cohort", "b"), Finished)
    assert run.summary("cohort") == {} and not (tmp_path / "run" / "cohort").exists()
    assert (run.file("cohort/table.tsv")).read_text() == "rows" and run.elsewhere == {}


def _model(partial: Path, arm: str, content: str) -> None:
    _write(partial / "models" / arm / "gout" / "model.npz", content)
    _write(partial / "models" / arm / "gout.json", json.dumps({"fit_key": "fitkey"}))


def test_what_two_jobs_finished_of_a_step_meets_on_the_disk_of_either(tmp_path: Path) -> None:
    mirror = DirectoryRemote(tmp_path / "mirror")
    for arm in ARMS:
        _write(tmp_path / arm / "fit.partial" / KEY_FILE, "fitkey")
        _model(tmp_path / arm / "fit.partial", arm, arm)
        push(tmp_path / arm, mirror, arms=[arm])
    # A model whose push was cut off before its record, and one of another key, stay behind.
    _write(tmp_path / "mirror" / "fit.partial" / "models" / ARMS[0] / "asthma" / "model.npz", "cut off")
    partial = tmp_path / ARMS[0] / "fit.partial"
    fetch_units(mirror, partial, "another key")
    assert not (partial / "models" / ARMS[1]).exists()
    fetch_units(mirror, partial, "fitkey")
    assert {path.relative_to(partial / "models").as_posix() for path in (partial / "models").rglob("*") if path.is_file()} == {
        f"{arm}/{name}" for arm in ARMS for name in ("gout.json", "gout/model.npz")
    }
    assert (partial / "models" / ARMS[1] / "gout" / "model.npz").read_text() == ARMS[1]
    assert not list((tmp_path / ARMS[0]).glob("*.restoring"))


def test_a_job_of_other_code_or_config_writes_nothing_into_a_run_that_another_makes(tmp_path: Path) -> None:
    """Two jobs of one run under two keys: the second to push is refused, and neither removes what the other finished."""
    mirror = DirectoryRemote(tmp_path / "mirror")
    for job, key in (("first", "fitkey"), ("second", "another key")):
        _write(tmp_path / job / "fit.partial" / KEY_FILE, key)
    _model(tmp_path / "first" / "fit.partial", ARMS[0], "the first job's")
    push(tmp_path / "first", mirror)
    held = {name: mirror.read(name) for name in mirror.sizes("")}
    with pytest.raises(PushIncomplete, match="another job makes this run"):
        push(tmp_path / "second", mirror)
    (tmp_path / "second" / "fit.partial").rename(tmp_path / "second" / "fit")
    _write(tmp_path / "second" / "fit" / COMPLETE_FILE, '{"key": "another key"}')
    with pytest.raises(PushIncomplete, match="another job makes this run"):
        push(tmp_path / "second", mirror)
    assert {name: mirror.read(name) for name in mirror.sizes("")} == held


def test_a_stopped_fit_s_restart_units_come_only_for_the_arm_that_goes_on(tmp_path: Path) -> None:
    mirror = DirectoryRemote(tmp_path / "mirror")
    for arm in ARMS:
        with Unit(tmp_path / "first" / "restart" / arm / "model0" / "stage0", facts({"arm": arm})).make() as folder:
            _write(folder / "gram.f32", arm)
    push(tmp_path / "first", mirror)
    (tmp_path / "second").mkdir()
    fetch_restart(mirror, tmp_path / "second", ARMS[1])
    assert [path.name for path in (tmp_path / "second" / "restart").iterdir()] == [ARMS[1]]
    assert (tmp_path / "second" / "restart" / ARMS[1] / "model0" / "stage0" / RECORD).is_file()
