"""Arrays in NumPy's files (``shared_codes.Filed``), and genotypes in them: the same codes as in memory, and what is read ahead is what a product needs."""
from __future__ import annotations

import contextlib
import errno
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import shared_codes
from sv_pgs.memory_broker import TooLittleMemory
from sv_pgs.shared_codes import GROUP, Disk, Filed, SharedCodes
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


def test_genotypes_in_a_file_are_those_in_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shared_codes, "_AT_ONCE", 1_000)  # so several threads write each array
    codes = _mixed()
    filed, memory = _filled(codes, Disk(tmp_path, 2)), _filled(codes, None)
    for mine, theirs in zip(filed.arrays, memory.arrays, strict=True):
        np.testing.assert_array_equal(mine, theirs)
    assert filed.held == memory.held and sum(filed.held) == filed.nbytes
    np.testing.assert_array_equal(filed.signed(np.arange(codes.shape[0])), codes)
    for name in CODES:
        np.testing.assert_array_equal(np.load(tmp_path / f"{name}.npy"), getattr(memory, name).array)


def test_what_somebody_still_holds_of_a_piece_doesn_t_keep_the_genotypes_from_growing(monkeypatch: pytest.MonkeyPatch) -> None:
    """An exception that the compiler caught holds what the kernel was called with, until the garbage collector runs."""
    codes, held = _mixed(), []
    for name in ("_tally", "_write_plain", "_write_lists", "_share"):
        kernel = getattr(shared_codes, name)
        monkeypatch.setattr(shared_codes, name, lambda *given, kernel=kernel: held.append(given) or kernel(*given))
    np.testing.assert_array_equal(_filled(codes, None).signed(np.arange(codes.shape[0])), codes)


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


def test_a_read_brings_every_byte_and_one_that_fails_is_an_error_at_the_next(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shared_codes, "_AT_ONCE", 1_000)
    disk, read = Disk(tmp_path, 1), []
    held = Filed(np.uint16, disk, "held")
    held.has(np.zeros(5_000, np.uint16))
    monkeypatch.setattr(held, "read", lambda start, count: read.append((start, count)))
    disk.ahead([(held, 100, 1_350)])
    disk.pool.submit(int).result()  # the only thread has done what came before
    assert read == [(200, 1_000), (1_200, 1_000), (2_200, 500)]

    def broken(_start: int, _count: int) -> None:
        raise OSError(errno.EIO, "a sector is gone")

    monkeypatch.setattr(held, "read", broken)
    disk.ahead([(held, 0, 10)])
    disk.pool.submit(int).result()
    with pytest.raises(OSError, match="a sector is gone"):
        disk.ahead([])
    monkeypatch.setattr(held, "settle", lambda: broken(0, 0))
    disk.settle([held])
    disk.pool.submit(int).result()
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


def test_a_full_disk_is_refused_where_the_array_grows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def full(*_arguments: int) -> None:
        raise OSError(errno.ENOSPC, "no space left")

    monkeypatch.setattr(os, "pwrite", full)
    held = Filed(np.int8, Disk(tmp_path, 1), "full")
    held.has(np.zeros(10, dtype=np.int8))
    with pytest.raises(TooLittleMemory, match=r"is full: the genotypes need 0\.0 GB more there"):
        held.wait()
