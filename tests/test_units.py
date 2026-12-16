"""A unit (``sv_pgs.units``) is whole or not there wherever the process that makes it stops, and is never taken for one of other facts."""
from __future__ import annotations

import errno
import gc
import itertools
import json
import os
import shutil
import weakref
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import units
from sv_pgs.units import RECORD, CodeCache, Unit, clean, discard, empty, facts, remove_tree


def _make(unit: Unit, content: str) -> None:
    with unit.make(content=content) as folder:
        (folder / "ld").mkdir()
        (folder / "ld" / "gram.f32").write_bytes(content.encode() * 4)
        (folder / "statistics.npz").write_bytes(content.encode())


def _dies_before(change: int, work: Callable[[], None]) -> bool:
    """Whether ``work``, run in a process of its own that is killed before it opens a file to write or changes a folder for the
    ``change``-th time, is killed: no exception, so nothing is cleaned up."""
    child = os.fork()
    if child == 0:
        seen = 0

        def watch(event: str, arguments: tuple) -> None:
            nonlocal seen
            if event in ("os.mkdir", "os.rename", "os.remove", "os.rmdir") or event == "open" and arguments[2] & (os.O_WRONLY | os.O_RDWR):
                seen += 1
                if seen == change:
                    os._exit(1)

        try:
            import sys

            sys.addaudithook(watch)
            work()
            os._exit(0)
        except BaseException:  # noqa: BLE001 - this process must not run the tests on
            os._exit(2)
    status = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
    assert status in (0, 1)
    return status == 1


def test_a_stop_between_any_two_writes_leaves_the_old_unit_the_new_one_or_none(tmp_path: Path) -> None:
    place = tmp_path / "group" / "stage0"
    old, new = Unit(place, facts({"inputs": "old"})), Unit(place, facts({"inputs": "new"}))
    left = []
    for change in itertools.count(1):
        _make(old, "old")
        died = _dies_before(change, lambda: _make(new, "new"))
        there = [record["values"]["content"] for unit in (old, new) if (record := unit.record()) is not None]
        left.append(there)
        assert len(there) <= 1
        clean(place.parent)
        assert [path.name for path in place.parent.iterdir()] == ["stage0"] * len(there)
        for content in there:
            assert (place / "ld" / "gram.f32").read_bytes() == content.encode() * 4 and (place / "statistics.npz").read_bytes() == content.encode()
        _make(new, "new")
        assert new.record() is not None and old.record() is None
        if not died:
            break
    # The place is empty at one stop alone, between the old unit's rename and the new one's: what is slow comes before and after.
    assert left[0] == ["old"] and left[-1] == ["new"] and left.count([]) == 1 and left == sorted(left, key=[["old"], [], ["new"]].index)


def test_a_unit_gets_its_record_once_its_files_are_on_the_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A file written through a memory map has its full size from the start, so the sizes in the record cannot tell that a power cut
    took its bytes."""
    order, sync, replace = [], os.fsync, os.replace
    names: dict[int, str] = {}

    def synced(descriptor: int) -> None:
        sync(descriptor)
        order.append(names.get(os.fstat(descriptor).st_ino, "other"))

    def renamed(source: Path, target: Path) -> None:
        order.append(f"record {Path(target).name}")
        replace(source, target)

    monkeypatch.setattr(os, "fsync", synced)
    monkeypatch.setattr(os, "replace", renamed)
    with Unit(tmp_path / "band", facts({"inputs": "one"})).make() as folder:
        np.lib.format.open_memmap(folder / "band.npy", mode="w+", dtype=np.float32, shape=(1000,))[:] = 1.0
        names[(folder / "band.npy").stat().st_ino] = "band.npy"
    assert order.count(f"record {RECORD}") == 1 and "band.npy" in order[:order.index(f"record {RECORD}")]


def test_a_failure_while_a_unit_is_made_leaves_its_place_as_it_was(tmp_path: Path) -> None:
    old, new = Unit(tmp_path / "band", facts({"inputs": "old"})), Unit(tmp_path / "band", facts({"inputs": "new"}))
    for before in ([], ["band"]):
        with pytest.raises(OSError, match="disk full"):
            with new.make() as folder:
                (folder / "within.f32").write_bytes(b"half")
                raise OSError("disk full")
        assert [path.name for path in tmp_path.iterdir()] == before
        _make(old, "old")
    assert old.record() is not None


@pytest.mark.parametrize("damage", ["missing", "truncated", "without its record"])
def test_a_damaged_unit_is_not_there_and_is_made_again(tmp_path: Path, damage: str) -> None:
    unit = Unit(tmp_path / "stage0", facts({"inputs": 1}))
    _make(unit, "first")
    build = unit.build
    file = unit.place / (RECORD if damage == "without its record" else "ld/gram.f32")
    if damage == "truncated":
        file.write_bytes(b"short")
    else:
        file.unlink()
    assert unit.record() is None
    with pytest.raises(FileNotFoundError, match="no whole unit"):
        unit.build
    _make(unit, "again")
    assert unit.build != build and (unit.place / "ld" / "gram.f32").read_bytes() == b"again" * 4


def test_a_unit_of_other_facts_is_not_the_one_asked_for_and_says_which_changed(tmp_path: Path) -> None:
    parts = {"store": "contents", "targets": np.arange(4.0), "samples": 4, "version": 1}
    unit = Unit(tmp_path / "stage0", facts(parts))
    assert unit.changed() == "no whole one is there"
    _make(unit, "values")
    for change in ({"targets": np.arange(4.0) + 1.0}, {"targets": np.arange(4)}, {"targets": np.arange(4.0)[:, None]}, {"samples": "4"}):
        other = Unit(unit.place, facts({**parts, **change}))
        assert other.record() is None and other.changed() == f"changed: {next(iter(change))}"
    fewer = {name: value for name, value in parts.items() if name != "store"}
    assert Unit(unit.place, facts({**fewer, "version": 2})).changed() == "changed: store, version"
    assert Unit(unit.place, facts(parts)).record() == json.loads((unit.place / RECORD).read_text())


def test_an_emptied_folder_stays_and_work_under_way_is_removed(tmp_path: Path) -> None:
    arm = tmp_path / "restart" / "with_sv"
    _make(Unit(arm / "models" / "0", {}), "model")
    (arm / "model1" / ".band.0123").mkdir(parents=True)
    (arm / "model1" / ".band.0123" / "within.f32").write_bytes(b"half")
    clean(arm)
    assert sorted(path.relative_to(arm).as_posix() for path in arm.rglob("*") if path.is_dir()) == ["model1", "models", "models/0", "models/0/ld"]
    empty(arm)
    assert arm.is_dir() and not list(arm.iterdir())
    empty(tmp_path / "no such arm")
    clean(tmp_path / "no such arm")


def test_a_block_s_codes_are_found_by_the_store_the_rows_the_samples_and_their_padding(tmp_path: Path) -> None:
    rows, samples = [np.arange(3), np.arange(3, 5)], np.arange(4)
    cache = CodeCache(tmp_path / "codes", "store")
    first, second = cache.names(rows, samples, 8)
    codes = np.arange(24, dtype=np.int8).reshape(3, 8)
    cache.save(first, codes)
    file = cache.file(first)
    assert file is not None and np.array_equal(np.load(file), codes) and cache.file(second) is None
    for other in (CodeCache(cache.folder, "another store").names(rows, samples, 8), cache.names(rows, samples[::-1], 8), cache.names(rows, samples, 16)):
        assert cache.file(other[0]) is None
    discard(file.parent)
    assert cache.file(first) is None


def test_a_directory_is_removed_after_the_cycles_that_map_its_files_are_collected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "model0"
    folder.mkdir()
    mapped = np.memmap(folder / "gram.bin", dtype=np.float64, mode="w+", shape=(16,))
    mapping = weakref.ref(mapped)
    cycle = [mapped]
    cycle.append(cycle)
    remove = shutil.rmtree

    def nfs_remove(directory, **keywords):
        # On NFS an open mapping leaves a .nfs file and makes the final rmdir fail.
        assert mapping() is None, "LD file is still mapped when scratch is removed"
        remove(directory, **keywords)

    monkeypatch.setattr(units.shutil, "rmtree", nfs_remove)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del mapped, cycle
        assert mapping() is not None
        remove_tree(folder)
    finally:
        if was_enabled:
            gc.enable()
    assert not folder.exists()


def test_a_directory_that_cannot_be_removed_is_named_and_the_rest_of_it_goes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    unit = tmp_path / "unit"
    (unit / "ld").mkdir(parents=True)
    (unit / "ld" / "gram.f32").write_bytes(b"gram")
    (unit / "statistics.npz").write_bytes(b"statistics")
    rmdir = os.rmdir

    def nfs_rmdir(path, **keywords):
        if Path(path).name == "ld":
            raise OSError(errno.ENOTEMPTY, os.strerror(errno.ENOTEMPTY))
        rmdir(path, **keywords)

    monkeypatch.setattr(os, "rmdir", nfs_rmdir)
    remove_tree(unit)
    assert f"still there: {unit / 'ld'}" in capsys.readouterr().err
    assert [path.name for path in unit.rglob("*")] == ["ld"]
