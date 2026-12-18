"""The compiled kernels on disk (sv_pgs/compiled.py): many processes at once, changed sources and damaged files."""
from __future__ import annotations

import ast
import importlib
import itertools
import os
import sys
from collections import namedtuple
from pathlib import Path

import numba
import numba.core.caching
import pytest
from numba.core.dispatcher import Dispatcher

from sv_pgs.compiled import compiled
from tests.sources import SOURCES


CALLER = """
from called import CONSTANT, inner
from sv_pgs.compiled import compiled

@compiled(nogil=True)
def outer(value):
    return inner(value) + CONSTANT
"""
CALLED = """
from sv_pgs.compiled import compiled

CONSTANT = {constant}

@compiled(nogil=True)
def inner(value):
    return {factor} * value
"""


@pytest.fixture
def modules(tmp_path, monkeypatch):
    """Writes both modules into a folder where they aren't there yet, imports them as a new process does and returns the calling kernel.
    What is compiled is kept in a folder of this test alone: files are found by the sources' text, which other tests share."""
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(numba.config, "CACHE_DIR", str(tmp_path / "kept"))

    def start(constant: int, factor: int, folder: Path = tmp_path) -> Dispatcher:
        folder.mkdir(exist_ok=True)
        monkeypatch.syspath_prepend(str(folder))
        for name, source in (("caller.py", CALLER), ("called.py", CALLED.format(constant=constant, factor=factor))):
            if not (folder / name).exists() or (folder / name).read_text() != source:
                (folder / name).write_text(source)
        for name in ("caller", "called"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()
        return importlib.import_module("caller").outer

    yield start
    for name in ("caller", "called"):
        sys.modules.pop(name, None)


def _files(kernel: Dispatcher) -> list[Path]:
    return sorted(Path(kernel._cache.cache_path).glob("*.nbc"))


@pytest.mark.parametrize("named", [True, False])
def test_a_later_process_loads_what_an_earlier_one_compiled(modules, monkeypatch, named):
    if not named:  # then the files lie beside the sources
        monkeypatch.setattr(numba.config, "CACHE_DIR", "")
    assert modules(1, 10)(2) == 21
    again = modules(1, 10)
    assert again(2) == 21
    assert sum(again.stats.cache_hits.values()) == 1 and not sum(again.stats.cache_misses.values())


def test_a_kernel_is_compiled_anew_when_what_it_calls_changes(modules):
    assert modules(1, 10)(2) == 21
    assert modules(1, 100)(2) == 201  # the called kernel, in a file that is not the caller's
    assert modules(5, 100)(2) == 205  # a constant from there


def test_a_kernel_is_kept_through_changes_elsewhere_in_its_file_and_compiled_anew_when_a_helper_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(numba.config, "CACHE_DIR", str(tmp_path / "kept"))
    monkeypatch.syspath_prepend(str(tmp_path))
    helper = "from numba.core import types\nfrom numba.core.typing import signature\nfrom numba.extending import intrinsic\n\n@intrinsic\ndef number(_context):\n    return signature(types.int64), lambda context, *_: context.get_constant(types.int64, {})\n"
    kernel = "from helper import number\nfrom sv_pgs.compiled import compiled\n{}\nFAST = {{'contract', 'nsz'}}\n@compiled(nogil=True, fastmath=FAST)\ndef outer(value):\n    return number() * value{}\n"

    def misses(expected, inside="", before="", number=10):
        for name, text in (("helper", helper.format(number)), ("user", kernel.format(before, inside))):
            (tmp_path / f"{name}.py").write_text(text)
            sys.modules.pop(name, None)
        importlib.invalidate_caches()
        outer = importlib.import_module("user").outer
        assert outer(2) == expected
        return sum(outer.stats.cache_misses.values())

    try:
        assert misses(20) == 1
        assert not misses(20, "  # said better", "\n\ndef unrelated():\n    return 1\n")
        assert misses(21, " + 1") == 1
        assert misses(200, number=100) == 1, "an intrinsic from another file"
    finally:
        for name in ("helper", "user"):
            sys.modules.pop(name, None)


def _first(pair):
    return pair.first


def test_a_named_tuple_with_its_fields_in_another_order_has_a_kernel_of_its_own(tmp_path, monkeypatch):
    monkeypatch.setattr(numba.config, "CACHE_DIR", str(tmp_path))
    for names in (("first", "second"), ("second", "first")):
        assert compiled(nogil=True)(_first)(namedtuple("Pair", names)(first=1, second=2)) == 1


def test_checkouts_share_a_folder_and_each_version_finds_its_own(modules, tmp_path):
    first = modules(1, 10, tmp_path / "one")
    assert first(2) == 21 and sum(first.stats.cache_misses.values()) == 1
    os.utime(tmp_path / "one" / "caller.py", (1, 1))
    for folder in ("one", "two"):  # the same text at another time, then in another place
        same = modules(1, 10, tmp_path / folder)
        assert same(2) == 21 and not sum(same.stats.cache_misses.values())
    # Another text of the same length is another version, and the first one's files stay.
    changed = modules(1, 90, tmp_path / "two")
    assert changed(2) == 181 and sum(changed.stats.cache_misses.values()) == 1
    back = modules(1, 10, tmp_path / "one")
    assert back(2) == 21 and not sum(back.stats.cache_misses.values())


@pytest.mark.parametrize("damage", [lambda content: b"", lambda content: content[:-100], lambda content: content[:100] + bytes(len(content) - 100)])
def test_a_damaged_file_is_compiled_anew(modules, damage):
    first = modules(1, 10)
    assert first(2) == 21
    for path in _files(first):
        path.write_bytes(damage(path.read_bytes()))
    again = modules(1, 10)
    assert again(2) == 21 and sum(again.stats.cache_misses.values()) == 1
    last = modules(1, 10)
    assert last(2) == 21 and sum(last.stats.cache_hits.values()) == 1


def test_processes_that_save_at_the_same_moment_leave_each_variant_its_own(modules, monkeypatch):
    """Two processes compile a variant each and neither sees the other's files. Whatever the order in which their files arrive, a
    third process computes both."""
    arrivals: list[list[tuple[str, str]]] = []
    with monkeypatch.context() as patch:
        patch.setattr(numba.core.caching.os, "replace", lambda source, target: arrivals[-1].append((source, target)))
        for value in (2, 2.5):
            arrivals.append([])
            assert modules(1, 10)(value) == 10 * value + 1
    contents = [[(Path(source).read_bytes(), target) for source, target in process] for process in arrivals]
    assert all(contents)
    steps = sum(map(len, contents))
    for firsts in itertools.combinations(range(steps), len(contents[0])):
        for _written, target in itertools.chain(*contents):
            Path(target).unlink(missing_ok=True)
        turns = [iter(content) for content in contents]
        for step in range(steps):
            written, target = next(turns[0 if step in firsts else 1])
            Path(target).write_bytes(written)
        third = modules(1, 10)
        assert third(2) == 21 and third(2.5) == 26.0
        assert not sum(third.stats.cache_misses.values())


def test_a_full_disk_ends_no_run(modules, monkeypatch):
    def full(self, path):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(numba.core.caching.IndexDataCacheFile, "_open_for_write", full)
    with pytest.warns(UserWarning, match="outer is not kept on disk"):
        assert modules(1, 10)(2) == 21


def test_no_parallel_kernel_writes_to_an_array_that_it_finds_in_a_tuple():
    """Numba leaves such a line out without a word where nothing in the loop reads the array again, and the array keeps what was in the memory before."""
    found = []
    for path in SOURCES:
        for kernel in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(kernel, ast.FunctionDef) and any("parallel=True" in ast.unparse(own) for own in kernel.decorator_list):
                for place in ast.walk(kernel):
                    if isinstance(place, ast.Subscript) and isinstance(place.ctx, ast.Store) and isinstance(place.value, ast.Attribute):
                        found.append(f"{path.name}, {kernel.name}: {ast.unparse(place)}")
    assert not found


def test_every_kernel_of_the_package_is_kept_this_way():
    for path in SOURCES:
        assert path.name == "compiled.py" or "numba.njit" not in path.read_text(), f"{path}: use sv_pgs.compiled.compiled"
