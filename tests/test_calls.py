"""Every call gives a function what it asks for, also where only a run on a card would reach it."""
from __future__ import annotations

import subprocess
import sys
import venv
from pathlib import Path

from tests.sources import PACKAGES, ROOT

# Each ends a run where it is reached. Arguments too many aren't among them: behind a starred one ty counts more than there are.
FAULTS = ("missing-argument", "unknown-argument", "unresolved-reference")


def _found(bare: Path, folder: Path, *places: str) -> str:
    """What ty finds in ``places``, by an environment without packages: by its types a compiled intrinsic of numba takes another number of arguments than where it is called."""
    venv.create(bare)
    asked = ["--python", str(bare), "--ignore", "all", *(part for fault in FAULTS for part in ("--error", fault)), "--output-format", "concise"]
    told = subprocess.run([sys.executable, "-m", "ty", "check", *asked, *places], cwd=folder, capture_output=True, text=True)
    assert told.returncode in (0, 1), told.stderr
    return told.stdout if told.returncode else ""


def test_every_call_gives_what_the_function_asks_for(tmp_path: Path) -> None:
    found = _found(tmp_path / "bare", ROOT, *PACKAGES, "tests")
    assert not found, found


def test_a_call_that_does_not_is_found(tmp_path: Path) -> None:
    (tmp_path / "calls.py").write_text("def tables(genotypes, traits):\n    return genotypes, traits\n\n\ntables(1)\ntables(1, traits=2, width=3)\ntables(1, others)\n")
    found = _found(tmp_path / "bare", tmp_path, "calls.py")
    assert all(fault in found for fault in FAULTS), found
