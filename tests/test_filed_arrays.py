"""Arrays in a nameless file (``sv_pgs.filed_arrays``), and genotypes in them: the same codes as in memory, and what is read ahead is what a product needs."""
from __future__ import annotations

import contextlib
import errno
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import filed_arrays
from sv_pgs.filed_arrays import Disk, Filed, on_memory
from sv_pgs.memory_broker import TooLittleMemory
from sv_pgs.piece_sweeps import PieceSweeps
from sv_pgs.shared_codes import GROUP, SharedCodes
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from tests.test_shared_rows import _cohort

CODES = ("_near", "_split", "_rows", "_table", "_person", "_code", "_plain")


def _filled(codes: np.ndarray, disk: Disk | None) -> SharedCodes:
    """The signed ``codes``, put a group at a time."""
    held = SharedCodes(*codes.shape, disk=disk)
    for start in range(0, codes.shape[0], GROUP):
        held.put(start, (codes[start : start + GROUP] + 127).astype(np.uint8), np.arange(codes.shape[1]))
    return held


def _mixed() -> np.ndarray:
    """Three groups and a bit: records in runs, in lists, and one group in which every other record is held as its codes."""
    codes = np.tile(_cohort(0.02, True).astype(np.int64), (2, 1))[: 3 * GROUP + 40]
    codes[GROUP : 2 * GROUP : 2] = np.random.default_rng(1).integers(-127, 128, (GROUP // 2, codes.shape[1]))
    return codes


def test_an_array_in_a_file_grows_and_keeps_what_it_has(tmp_path: Path) -> None:
    disk = Disk(tmp_path, 2)
    held, expected = Filed(np.uint16, disk), np.arange(100_000, dtype=np.uint16)
    held.extend(0)
    assert held.array.size == 0
    for start, stop in ((0, 3), (3, 5_000), (5_000, 100_000)):
        held.extend(stop - start)
        held.array[start:stop] = expected[start:stop]
    np.testing.assert_array_equal(held.array, expected)
    assert all(path.name.startswith(".nfs") for path in tmp_path.iterdir())  # what a network disk calls a file that is open and has no name
    assert held.takes(10) == (20 if disk.is_memory else 0)


def test_genotypes_in_a_file_are_those_in_memory(tmp_path: Path) -> None:
    codes = _mixed()
    filed, memory = _filled(codes, Disk(tmp_path, 2)), _filled(codes, None)
    for mine, theirs in zip(filed.arrays, memory.arrays, strict=True):
        np.testing.assert_array_equal(mine, theirs)
    assert filed.held == memory.held and sum(filed.held) == filed.nbytes
    np.testing.assert_array_equal(filed.signed(np.arange(codes.shape[0])), codes)


@pytest.mark.parametrize("first, last", [(0, 1), (1, 2), (1, 3), (2, 4), (0, 4)])
def test_what_is_read_ahead_for_some_groups_are_all_of_their_codes_and_no_others(first: int, last: int) -> None:
    """The codes of these groups alone are the same, since none needs another one."""
    codes = _mixed()
    held, alone = _filled(codes, None), _filled(codes[first * GROUP : last * GROUP], None)
    assert all(getattr(held, name).array.size for name in CODES)
    found = {id(part): part.array[start:stop] for part, start, stop in held._codes_of(first, last)}
    for name in CODES:
        expected = getattr(alone, name).array
        np.testing.assert_array_equal(found.get(id(getattr(held, name)), expected[:0]), expected)


def test_records_are_read_ahead_by_their_groups(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(filed_arrays, "on_memory", lambda _folder: False)
    held, asked = _filled(_mixed(), Disk(tmp_path, 2)), []
    monkeypatch.setattr(held, "_codes_of", lambda *groups: (asked.append(groups), iter(()))[1])
    held.ahead(np.array([GROUP - 1, 0, 3 * GROUP + 1, 2 * GROUP]))
    assert asked == [(0, 1), (2, 4)]
    held.ahead(np.zeros(0, dtype=np.int64))
    assert len(asked) == 2


def test_a_read_brings_every_byte_and_one_that_fails_is_an_error_at_the_next(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(filed_arrays, "_AT_ONCE", 1_000)
    disk, read = Disk(tmp_path, 1), []
    held = Filed(np.uint16, disk)
    held.extend(5_000)
    monkeypatch.setattr(held, "read", lambda start, count: read.append((start, count)))
    disk.ahead([(held, 100, 1_350)])
    disk._pool.submit(int).result()  # the only thread has done what came before
    assert read == [(200, 1_000), (1_200, 1_000), (2_200, 500)]

    def broken(_start: int, _count: int) -> None:
        raise OSError(errno.EIO, "a sector is gone")

    monkeypatch.setattr(held, "read", broken)
    disk.ahead([(held, 0, 10)])
    disk._pool.submit(int).result()
    with pytest.raises(OSError, match="a sector is gone"):
        disk.ahead([])


def test_of_two_threads_that_see_a_read_finished_one_takes_it(tmp_path: Path) -> None:
    disk, both = Disk(tmp_path, 1), threading.Barrier(2)

    class Finished:
        def done(self) -> bool:
            with contextlib.suppress(threading.BrokenBarrierError):
                both.wait(0.5)  # for the other thread, which only comes here if nothing keeps it out
            return True

        def result(self) -> None:
            return None

    disk._asked.append(Finished())
    with ThreadPoolExecutor(2) as cards:
        for asking in [cards.submit(disk.ahead, []) for _card in range(2)]:
            asking.result()
    assert not disk._asked


@pytest.mark.skipif(sys.platform != "linux", reason="the disk gives the room at once on Linux alone")
def test_a_full_disk_is_refused_where_the_array_grows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def full(*_arguments: int) -> None:
        raise OSError(errno.ENOSPC, "no space left")

    monkeypatch.setattr(os, "posix_fallocate", full)
    with pytest.raises(TooLittleMemory, match=r"is full: the genotypes need 0\.0 GB more there"):
        Filed(np.int8, Disk(tmp_path, 1)).extend(10)


@pytest.mark.parametrize("kind, expected", [("tmpfs", True), ("ramfs", True), ("ext4", False)])
def test_a_folder_that_is_memory_is_told_from_a_disk(tmp_path: Path, kind: str, expected: bool) -> None:
    device, mounts = os.stat(tmp_path).st_dev, tmp_path / "mountinfo"
    mounts.write_text(f"21 1 0:0 / /elsewhere rw - tmpfs none rw\n22 1 {os.major(device)}:{os.minor(device)} / / rw shared:1 - {kind} source rw\n", encoding="utf-8")
    assert on_memory(tmp_path / "not" / "there yet", mounts) == expected
    assert not on_memory(tmp_path, tmp_path / "no such file")


def test_the_blocks_after_the_one_at_work_are_on_their_way() -> None:
    """At least as many columns as the widest block has, and of a block whose reader looks at few of its columns only these."""
    source, asked = object.__new__(StoreGenotypeBlockSource), []
    widths = (100, 10, 10, 60, 100, 5)
    source._offsets = np.concatenate([[0], np.cumsum(widths)])
    source._positions = [np.arange(start, stop) for start, stop in zip(source._offsets[:-1], source._offsets[1:])]
    source._codes = type("Codes", (), {"ahead": staticmethod(asked.append)})
    on_their_way = [len(asked) for _block in source._coming(lambda _number: None)]
    assert on_their_way == [5, 5, 5, 5, 6, 6]
    np.testing.assert_array_equal(np.concatenate(asked), np.arange(sum(widths)))
    asked.clear()
    assert len(list(source._coming(lambda number: np.array([number])))) == len(widths)
    np.testing.assert_array_equal(np.concatenate(asked), source._offsets[:-1] + np.arange(len(widths)))


def test_a_read_that_moves_some_pieces_looks_at_their_columns_alone() -> None:
    sweeps = object.__new__(PieceSweeps)
    sweeps._pieces = type("Pieces", (), {"of_block": [2, 1, 2], "bounds": np.array([0, 3, 5, 9, 10, 12])})
    sweeps._source = type("Source", (), {"block_bounds": [(0, 5), (5, 9), (9, 12)]})
    sweeps._rows = np.array([0, 2, 4, 1, 3, 5, 6, 7, 8, 9, 10, 11])
    sweeps._moving = frozenset([1, 4])
    assert [sweeps.looks_at(number).tolist() for number in range(3)] == [[1, 3], [], [1, 2]]
    sweeps._moving = frozenset(range(5))
    assert sweeps.looks_at(0) is None
