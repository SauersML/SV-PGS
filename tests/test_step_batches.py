"""The score and effects steps' batches (``all_of_us.score.batch_unit``) reach the run mirror whole or not at all."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from all_of_us.config import ARMS
from all_of_us.mirror import PushIncomplete, push
from all_of_us.run import COMPLETE_FILE, KEY_FILE
from all_of_us.score import batch_unit
from sv_pgs.finished import RECORD, Unit
from tests.directory_remote import DirectoryRemote, bring


def _of(directory: Path, key: str = "step", models: tuple[int, ...] = (0, 1)) -> Unit:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / KEY_FILE).write_text(key)
    return batch_unit(directory, key, ARMS[0], models=list(models))


def _commit(batch: Unit, values: bytes = b"whole values") -> None:
    with batch.make() as folder:
        (folder / "values").write_bytes(values)
        (folder / "summary.json").write_text('{"rows": []}')


def test_a_batch_is_of_its_step_and_its_ordered_models(tmp_path: Path) -> None:
    directory = tmp_path / "score"
    batch = _of(directory)
    _commit(batch)
    for other in (_of(directory, key="changed code or upstream"), _of(directory, models=(1, 0)), _of(directory, models=(0,))):
        assert other.record() is None
        _commit(other)
    assert batch.record() is not None


@pytest.mark.parametrize("step", ["score", "effects"])
def test_only_whole_batches_are_mirrored_and_completion_drops_the_batch_copies(tmp_path: Path, step: str) -> None:
    run, remote = tmp_path / "run", DirectoryRemote(tmp_path / "mirror")
    directory = run / step
    batch = _of(directory)
    with pytest.raises(RuntimeError, match="preempted"):
        with batch.make() as folder:
            (folder / "values").write_bytes(b"half")
            push(run, remote)
            assert not any("/batches/" in name for name in remote.objects(""))
            raise RuntimeError("preempted")
    _commit(batch)
    push(run, remote)
    restored = tmp_path / "restored"
    bring(restored, remote)
    assert _of(restored / step).record() == batch.record()
    # The step's own files are all that a completed step keeps.
    (directory / "output").write_bytes(b"assembled")
    (directory / COMPLETE_FILE).write_text('{"key": "step"}')
    push(run, remote)
    assert not remote.objects(f"{step}/batches/")
    bring(tmp_path / "completed", remote)
    assert (tmp_path / "completed" / step / "output").read_bytes() == b"assembled"


class _InterruptedUpload(DirectoryRemote):
    def upload(self, path: Path, name: str) -> None:
        if name.endswith("/values"):
            raise ConnectionError("preempted upload")
        super().upload(path, name)


@pytest.mark.parametrize("replacement", [False, True])
def test_an_interrupted_upload_never_leaves_a_record(tmp_path: Path, replacement: bool) -> None:
    run, mirror = tmp_path / "run", tmp_path / "mirror"
    batch = _of(run / "effects")
    _commit(batch)
    if replacement:
        push(run, DirectoryRemote(mirror))
        _commit(batch, b"other values")
    with pytest.raises(PushIncomplete, match="preempted upload") as failed:
        push(run, _InterruptedUpload(mirror))
    assert [(name, type(error)) for name, error in failed.value.failures] == [(f"effects/batches/{ARMS[0]}/{batch.place.name}", ConnectionError)]
    restored = tmp_path / "restored"
    bring(restored, DirectoryRemote(mirror))
    assert _of(restored / "effects").record() is None
    push(run, DirectoryRemote(mirror))
    shutil.rmtree(restored)
    bring(restored, DirectoryRemote(mirror))
    assert _of(restored / "effects").record() == batch.record()


def test_a_batch_replaced_during_its_upload_is_never_mirrored_mixed(tmp_path: Path) -> None:
    run, mirror = tmp_path / "run", tmp_path / "mirror"
    batch = _of(run / "score")
    _commit(batch)

    class ReplacingRemote(DirectoryRemote):
        def upload(self, path: Path, name: str) -> None:
            super().upload(path, name)
            if name.endswith("/values"):
                _commit(batch)

    # push leaves the replaced batch for the next time.
    push(run, ReplacingRemote(mirror))
    assert not [name for name in DirectoryRemote(mirror).objects("") if name.endswith(RECORD)]
    push(run, DirectoryRemote(mirror))
    bring(tmp_path / "restored", DirectoryRemote(mirror))
    assert _of(tmp_path / "restored" / "score").record() == batch.record()


def test_a_new_step_key_replaces_every_mirrored_batch_of_the_previous_step(tmp_path: Path) -> None:
    run, remote = tmp_path / "run", DirectoryRemote(tmp_path / "mirror")
    directory = run / "effects"
    _commit(_of(directory))
    push(run, remote)
    # The driver takes the step of another key away before it begins its own (``pipeline._give_up_others``).
    shutil.rmtree(directory)
    remote.delete(list(remote.objects("effects/")))
    current = _of(directory, key="new inputs")
    _commit(current)
    push(run, remote)
    bring(tmp_path / "restored", remote)
    assert [path.name for path in (tmp_path / "restored" / "effects" / "batches" / ARMS[0]).iterdir()] == [current.place.name]
