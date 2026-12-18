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
from all_of_us.bucket import DownloadFailed
from all_of_us.config import ARMS, WorkspaceConfig
from all_of_us.mirror import PushIncomplete, fetch_restart, fetch_units, push
from all_of_us.pipeline import run_pipeline
from all_of_us.run import BASES, BATCHES, CARRIED, COMPLETE_FILE, KEY_FILE, RESTART_DIRECTORY, STEP_NAMES, Finished, Run, fetch_step
from sv_pgs.finished import RECORD, Unit, facts
from tests.directory_remote import DirectoryRemote
from tests.workspace import BUDGET, _Recorder, _bindings, make_workspace


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory):
    """A finished run, on its disk and in its mirror."""
    directory = tmp_path_factory.mktemp("finished")
    with pytest.MonkeyPatch.context() as patch:
        synthetic, client = make_workspace(directory, patch)
        config = WorkspaceConfig.from_mapping({**synthetic.raw, "marker_directory": None})
        # As the records hold them, from which a later run reads them.
        summaries = json.loads(json.dumps(run_pipeline(config, _bindings(_Recorder(), client), BUDGET)))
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
        assert disk == {*STEP_NAMES, RESTART_DIRECTORY}
        return
    # Only what was read came here: the samples step's files, which the store's key reads, and before a fit what its memory is counted from.
    assert disk == ({"samples", "cohort", "store", "measurement", "fit"} if where == "base" else {"samples"})
    assert bool(list((tmp_path / "own" / BASES).rglob("base"))) == (where == "base")
    if where == "base":
        # Half of the steps in this run's own mirror, and the others where they were.
        shutil.rmtree(tmp_path / "run")
        for step in STEP_NAMES[::2]:
            shutil.copytree(finished.mirror / step, tmp_path / "own" / step)
        assert first_made(**places) == "score"


@pytest.mark.parametrize("where", ["disk", "mirror", "base"])
def test_a_step_that_is_cut_short_is_not_finished(finished, first_made, tmp_path: Path, where: str) -> None:
    held, places = _lying(finished, tmp_path, where)
    for step in CARRIED if where == "base" else STEP_NAMES:
        record = held / step / COMPLETE_FILE
        content = record.read_bytes()
        record.unlink()
        assert first_made(**places) == step
        if where != "disk":
            shutil.rmtree(tmp_path / "run")
        record.write_bytes(content)
    if where == "disk":
        # The driver begins a step with its key, so it did not leave this one.
        for name in (COMPLETE_FILE, KEY_FILE):
            (held / "cohort" / name).unlink()
        with pytest.raises(RuntimeError, match=f"cohort exists without {KEY_FILE}"):
            first_made(**places)
    else:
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
            shutil.rmtree(held / f"{step}.superseded-of other inputs")
        else:
            # What this run makes again is set aside in its own mirror, and stays as it is in that of the run it is based on.
            assert (held / step).exists() == (where == "base")
            if where == "mirror":
                aside = held / f"{step}.superseded-of other inputs"
                assert json.loads((aside / COMPLETE_FILE).read_text())["key"] == "of other inputs"
                assert {path.relative_to(aside) for path in aside.rglob("*")} == {path.relative_to(finished.mirror / step) for path in (finished.mirror / step).rglob("*")}
                shutil.rmtree(aside)
            shutil.rmtree(tmp_path / "run")
        shutil.rmtree(held / step, ignore_errors=True)
        shutil.copytree((finished.disk if where == "disk" else finished.mirror) / step, held / step)


@pytest.mark.parametrize("where", ["disk", "mirror", "base"])
def test_nothing_changes_beside_a_finished_store_of_another_version(finished, first_made, tmp_path: Path, where: str) -> None:
    """The samples step comes before the store and takes minutes. It is made again when its inputs change, and the store stays if it is
    of the same people. A store of another version stays only if a person shows that nothing in it would change, for which they need
    the samples it was made from."""
    held, places = _lying(finished, tmp_path, where)
    samples, store = (held / step / COMPLETE_FILE for step in ("samples", "store"))
    record = store.read_bytes()
    samples.write_text(json.dumps({**json.loads(samples.read_bytes()), "key": "of other code"}))
    store.write_text(json.dumps({name: value for name, value in json.loads(record).items() if name != "versions"}))
    everything = {path: path.read_bytes() for path in held.rglob("*") if path.is_file()}
    with pytest.raises(RuntimeError, match=r"holds a finished store \(finished before steps had versions\)"):
        first_made(**places)
    assert {path: path.read_bytes() for path in held.rglob("*") if path.is_file()} == everything
    if where == "base":
        # One of this version in another place is one to keep.
        shutil.copytree(finished.mirror / "store", tmp_path / "third" / "store")
        assert first_made(**{**places, "bases": [*places["bases"], DirectoryRemote(tmp_path / "third")]}) == "samples"
        return
    # Of this version it stays while the samples are made again. The fit was made from the others, so a person has to say so.
    store.write_bytes(record)
    assert first_made(**places, refit=True) == "samples" and store.read_bytes() == record


@pytest.mark.parametrize("where", ["disk", "mirror", "base"])
def test_the_key_of_a_finished_step_is_its_record_s(finished, first_made, tmp_path: Path, where: str) -> None:
    """A person who checked that a new version changes nothing in a finished step gives its record the new key. The step then stays, with
    the file it was begun under as it was, and a push leaves its copy alone."""
    held, places = _lying(finished, tmp_path, where)
    for step in STEP_NAMES:
        (held / step / KEY_FILE).write_text("an older version's")
    assert first_made(**places) == ("fit" if where == "base" else None)
    if where == "disk":
        copy = DirectoryRemote(tmp_path / "own")
        for _time in range(2):
            push(held, copy)
            assert {name.split("/")[0] for name in copy.objects("") if name.endswith(f"/{COMPLETE_FILE}") and name.count("/") == 1} == set(STEP_NAMES)
            shutil.rmtree(tmp_path / "own" / "store" / "store", ignore_errors=True)
        assert first_made(mirror=copy) is None


@pytest.mark.parametrize("saved", [0, len(ARMS) * 2])
def test_a_begun_fit_of_another_key_in_the_mirror_stops_the_run_too(finished, first_made, tmp_path: Path, saved: int) -> None:
    held, places = _lying(finished, tmp_path, "mirror")
    if saved:
        (held / "fit" / COMPLETE_FILE).unlink()
    else:
        shutil.rmtree(held / "fit")
        (held / "fit").mkdir()
    (held / "fit" / KEY_FILE).write_text("of other inputs")
    with pytest.raises(RuntimeError, match=f"own/fit holds an unfinished fit with {saved} saved models"):
        first_made(**places)
    assert (held / "fit" / KEY_FILE).read_text() == "of other inputs"
    assert first_made(**places, refit=True) == "fit" and not (held / "fit").exists()


def test_what_a_step_reads_comes_here_and_the_run_ends_as_on_one_disk(finished, tmp_path: Path) -> None:
    """A run whose mirror holds the steps through the fit makes the others on a new disk, bit for bit."""
    mirror = tmp_path / "own"
    shutil.copytree(finished.mirror, mirror, ignore=lambda folder, names: STEP_NAMES[STEP_NAMES.index("score"):] if Path(folder) == finished.mirror else ())
    config = dataclasses.replace(finished.config, run_directory=tmp_path / "run")
    bindings = _bindings(_Recorder(fits_before_failing=0), finished.client)
    assert json.loads(json.dumps(run_pipeline(config, bindings, BUDGET, mirror=DirectoryRemote(mirror)))) == finished.summaries
    assert {step for step in STEP_NAMES if not (config.run_directory / step).exists()} == {"phenotypes", "measurement", "direct_sv"}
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
        def download_range(self, name: str, *place) -> bool:
            self.write(f"cohort/{COMPLETE_FILE}", b'{"key": "b", "summary": {}}')
            return super().download_range(name, *place)

    (tmp_path / "run").mkdir()
    with pytest.raises(DownloadFailed, match="cohort changed at"):
        fetch_step(Changing(mirror), "cohort", record.encode(), tmp_path / "run")
    assert not (tmp_path / "run" / "cohort").exists()
    run = Run(SimpleNamespace(run_directory=tmp_path / "run"), None, BUDGET, {}, mirror=DirectoryRemote(mirror))
    assert run.find("cohort", "a") is None and isinstance(run.find("cohort", "b"), Finished)
    assert run.summary("cohort") == {} and not (tmp_path / "run" / "cohort").exists()
    assert (run.file("cohort/table.tsv")).read_text() == "rows" and run.elsewhere == {}


def test_a_finished_step_comes_without_the_batches_it_was_made_from(tmp_path: Path) -> None:
    """The push that sends its record removes them only after that."""
    mirror, record = DirectoryRemote(tmp_path / "mirror"), b'{"key": "a", "summary": {}}'
    for name, content in (("table.tsv", b"rows"), (COMPLETE_FILE, record), (f"{BATCHES}/one/rows.npy", b"part")):
        mirror.write(f"cohort/{name}", content)

    class Removing(DirectoryRemote):
        def download_range(self, name: str, *place) -> bool:
            self.delete([f"cohort/{BATCHES}/one/rows.npy"])
            return super().download_range(name, *place)

    (tmp_path / "run").mkdir()
    fetch_step(Removing(tmp_path / "mirror"), "cohort", record, tmp_path / "run")
    assert {path.name for path in (tmp_path / "run" / "cohort").iterdir()} == {"table.tsv", COMPLETE_FILE}


def _model(fit: Path, arm: str, content: str) -> None:
    with Unit(fit / "models" / arm / "gout", facts({"arm": arm})).make() as folder:
        _write(folder / "model.npz", content)


def test_what_two_jobs_finished_of_a_step_meets_on_the_disk_of_either(tmp_path: Path) -> None:
    mirror = DirectoryRemote(tmp_path / "mirror")
    for arm in ARMS:
        _write(tmp_path / arm / "fit" / KEY_FILE, "fitkey")
        _model(tmp_path / arm / "fit", arm, arm)
        push(tmp_path / arm, mirror, arms=[arm])
    # A model whose push was cut off before its record, and one of another key, stay behind.
    _write(tmp_path / "mirror" / "fit" / "models" / ARMS[0] / "asthma" / "model.npz", "cut off")
    fit = tmp_path / ARMS[0] / "fit"
    fetch_units(mirror, fit, "another key", ARMS)
    assert not (fit / "models" / ARMS[1]).exists()
    fetch_units(mirror, fit, "fitkey", [ARMS[0]])
    assert not (fit / "models" / ARMS[1]).exists()
    fetch_units(mirror, fit, "fitkey", ARMS)
    assert {path.relative_to(fit / "models").as_posix() for path in (fit / "models").rglob("*") if path.is_file()} == {
        f"{arm}/gout/{name}" for arm in ARMS for name in (RECORD, "model.npz")
    }
    assert (fit / "models" / ARMS[1] / "gout" / "model.npz").read_text() == ARMS[1]


def test_a_chromosome_that_another_job_converted_comes_with_its_record_last(tmp_path: Path) -> None:
    mirror = DirectoryRemote(tmp_path / "mirror")
    for chromosome in ("chr1", "chr10"):
        store = tmp_path / chromosome / "store"
        _write(store / KEY_FILE, "storekey")
        _write(store / "store" / "variants" / chromosome / "values", chromosome)
        _write(store / "fill" / f"{chromosome}.npy", chromosome)
        _write(store / "chromosomes" / f"{chromosome}.json", "{}")
        push(tmp_path / chromosome, mirror)
    store = tmp_path / "chr1" / "store"

    class Cut(DirectoryRemote):
        def download_range(self, name: str, *place) -> bool:
            if name.endswith("chr10.npy"):
                raise ConnectionError("cut off")
            return super().download_range(name, *place)

    with pytest.raises(DownloadFailed, match="cut off"):
        fetch_units(Cut(tmp_path / "mirror"), store, "storekey", ARMS)
    assert not (store / "chromosomes" / "chr10.json").exists()
    fetch_units(mirror, store, "storekey", ARMS)
    assert {path.relative_to(store).as_posix() for path in store.rglob("*") if path.is_file()} == {KEY_FILE} | {
        f"{folder}/{chromosome}{end}" for chromosome in ("chr1", "chr10")
        for folder, end in (("store/variants", "/values"), ("fill", ".npy"), ("chromosomes", ".json"))
    }


def test_a_job_of_other_code_or_config_writes_nothing_into_a_run_that_another_makes(tmp_path: Path) -> None:
    """Two jobs of one run under two keys: the second to push is refused, and neither removes what the other finished."""
    mirror = DirectoryRemote(tmp_path / "mirror")
    for job, key in (("first", "fitkey"), ("second", "another key")):
        _write(tmp_path / job / "fit" / KEY_FILE, key)
    _model(tmp_path / "first" / "fit", ARMS[0], "the first job's")
    push(tmp_path / "first", mirror)
    held = {name: mirror.read(name) for name in mirror.objects("")}
    with pytest.raises(PushIncomplete, match="another job makes this run"):
        push(tmp_path / "second", mirror)
    _write(tmp_path / "second" / "fit" / COMPLETE_FILE, '{"key": "another key"}')
    with pytest.raises(PushIncomplete, match="another job makes this run"):
        push(tmp_path / "second", mirror)
    assert {name: mirror.read(name) for name in mirror.objects("")} == held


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
