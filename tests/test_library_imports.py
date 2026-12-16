"""The library imports nothing of the study."""
from __future__ import annotations

import ast

from tests.sources import ROOT


def _imported(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        yield from [node.module or ""] if isinstance(node, ast.ImportFrom) else [alias.name for alias in node.names] if isinstance(node, ast.Import) else []


def test_no_module_of_the_library_imports_the_study() -> None:
    library, study = sorted((ROOT / "sv_pgs").rglob("*.py")), sorted((ROOT / "all_of_us").rglob("*.py"))
    assert library and any(name.partition(".")[0] == "sv_pgs" for path in study for name in _imported(path))
    assert [(path.name, name) for path in library for name in _imported(path) if name.partition(".")[0] == "all_of_us"] == []
