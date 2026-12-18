"""The loops that are compiled before a fit: the list says what it means, and the processes leave each loop where the fit looks for it."""
import json
import sys
from pathlib import Path

import numba
import numpy as np
import pytest
from numba.core import types

from sv_pgs import compiled, first_compile

MODULE = """
from sv_pgs.compiled import compiled

@compiled(nogil=True)
def inner(values, factor):
    return values.sum() * factor

@compiled(nogil=True)
def outer(values, factor=2.0):
    return inner(values, factor) + 1.0

TABLE = {7: outer}
del outer
"""


def test_a_type_is_read_as_it_was_written():
    for kind in (
        types.int64, types.uint8, types.boolean, types.none, types.Array(types.float64, 2, "F", readonly=True), types.Array(types.uint8, 1, "A"), types.npy_rng, types.Omitted(None),
        types.Omitted(1.5), types.Tuple((types.int64, types.Array(types.float32, 3, "C"))), types.UniTuple(types.float64, 4), numba.typeof(sys.version_info[:2]),
    ):
        assert first_compile.read(json.loads(json.dumps(first_compile.written(kind)))) == kind


def test_every_loop_of_the_list_is_there_and_takes_these_arguments():
    rows = json.loads(first_compile.LOOPS.read_text())
    assert all(any(kind in kinds for _name, _forms, kinds in rows) for kind in ("quantitative", "binary")), "a kind of trait has no loops in the list"
    for name, forms, kinds in rows:
        kernel = first_compile.kernel_of(name)
        assert first_compile.name_of(kernel) == name
        assert len(forms) == kernel.py_func.__code__.co_argcount, name
        assert all(first_compile.written(first_compile.read(form)) == form for form in forms), name
        assert set(kinds) <= {"quantitative", "binary"}


@pytest.fixture
def listed(tmp_path, monkeypatch):
    """A list of two loops of a module of its own, and the folder where they are kept."""
    (tmp_path / "loops_of_a_test.py").write_text(MODULE)
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "kept"))
    monkeypatch.setattr(numba.config, "CACHE_DIR", str(tmp_path / "kept"))
    array = "float64 1d C"
    rows = [["loops_of_a_test.inner", [array, "float64"], ["quantitative"]], ["loops_of_a_test.TABLE.7", [array, {"default": 2.0}], ["quantitative"]],
            ["loops_of_a_test.gone", [array], ["quantitative"]], ["loops_of_a_test.TABLE.7", ["uint8 2d C", "float64"], ["binary"]]]
    (tmp_path / "loops.json").write_text(json.dumps(rows))
    monkeypatch.setattr(first_compile, "LOOPS", tmp_path / "loops.json")
    first_compile.compile_first.cache_clear()
    yield tmp_path / "kept" / "loops_of_a_test"
    first_compile.compile_first.cache_clear()
    sys.modules.pop("loops_of_a_test", None)


def test_the_fit_finds_the_loops_that_other_processes_compiled(listed, monkeypatch, capfd):
    first_compile.compile_first(frozenset({"quantitative"}), 2)
    assert sorted(path.name.split(".")[1] for path in listed.glob("*.nbc")) == ["inner", "outer"]
    said = capfd.readouterr().err
    assert "compiling 2 loops for this processor in 2 processes" in said and "failed=0" in said and "loops.json has loops_of_a_test.gone" in said
    monkeypatch.setattr(first_compile, "_side_by_side", lambda *_: pytest.fail("they are on disk"))
    first_compile.compile_first.cache_clear()
    first_compile.compile_first(frozenset({"quantitative"}), 2)
    outer = first_compile.kernel_of("loops_of_a_test.TABLE.7")
    monkeypatch.setattr(outer._compiler, "compile", lambda *_: pytest.fail("it is on disk"))
    assert outer(np.arange(4.0)) == 13.0


def test_a_loop_that_cannot_be_compiled_is_left_to_the_fit(listed, monkeypatch, capfd):
    first_compile.compile_first(frozenset({"binary", "quantitative"}), 2)
    first = capfd.readouterr().err
    assert "failed=0" in first and len(list(listed.glob("*.nbc"))) == 4
    rows = json.loads(first_compile.LOOPS.read_text())
    first_compile.compile_first.cache_clear()
    first_compile.LOOPS.write_text(json.dumps([*rows, ["loops_of_a_test.TABLE.7", ["none", "float64"], ["quantitative"]]]))
    first_compile.compile_first(frozenset({"quantitative"}), 2)
    assert "loops_of_a_test.TABLE.7 was not compiled ahead" in capfd.readouterr().err
    assert not Path(compiled.file_of(first_compile.kernel_of("loops_of_a_test.TABLE.7"), (types.none, types.float64))).exists()
    monkeypatch.setattr(first_compile, "_side_by_side", lambda *_: pytest.fail("the same code can't be compiled now either"))
    first_compile.compile_first.cache_clear()
    first_compile.compile_first(frozenset({"quantitative"}), 2)


def test_a_process_that_ends_leaves_its_loops_to_the_others_or_the_fit(listed, monkeypatch, capfd):
    begin, begun = first_compile._helper, []

    def helper():
        begun.append(begin())
        if len(begun) == 1:
            begun[0].kill()
        return begun[-1]

    monkeypatch.setattr(first_compile, "_helper", helper)
    first_compile.compile_first(frozenset({"quantitative"}), 2)
    assert "its process ended" in capfd.readouterr().err and all(one.poll() is not None for one in begun)
    assert first_compile.kernel_of("loops_of_a_test.TABLE.7")(np.arange(4.0)) == 13.0
