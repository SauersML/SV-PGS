"""A test's own function or value in place of one of the engine's."""
from __future__ import annotations

import pytest

from benchmarks.engine_modules import ENGINE


def patch_engine(monkeypatch: pytest.MonkeyPatch, name: str, value: object) -> None:
    """``value`` as ``name`` in the module that defines it and in every other that imports it."""
    modules = [module for module in ENGINE if hasattr(module, name)]
    assert modules, f"no module of the engine has {name}"
    for module in modules:
        monkeypatch.setattr(module, name, value)
