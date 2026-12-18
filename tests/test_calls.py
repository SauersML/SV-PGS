"""Every call gives a function what it asks for, also where only a run on a card would reach it."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from tests.sources import PACKAGES, ROOT

# Each ends a run where it is reached. Arguments too many aren't among them: behind a starred one ty counts more than there are.
FAULTS = ("missing-argument", "unknown-argument", "unresolved-reference")


def _found(folder: Path, *places: str) -> str:
    asked = [part for fault in FAULTS for part in ("--error", fault)]
    told = subprocess.run([sys.executable, "-m", "ty", "check", "--ignore", "all", *asked, "--output-format", "concise", *places], cwd=folder, capture_output=True, text=True)
    assert told.returncode in (0, 1), told.stderr
    return told.stdout if told.returncode else ""


def test_every_call_gives_what_the_function_asks_for() -> None:
    found = _found(ROOT, *PACKAGES, "tests")
    assert not found, found


def test_a_call_that_does_not_is_found(tmp_path: Path) -> None:
    (tmp_path / "calls.py").write_text("def tables(genotypes, traits):\n    return genotypes, traits\n\n\ntables(1)\ntables(1, traits=2, width=3)\ntables(1, others)\n")
    found = _found(tmp_path, "calls.py")
    assert all(fault in found for fault in FAULTS), found
