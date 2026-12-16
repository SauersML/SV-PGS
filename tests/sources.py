"""The source files a run imports: every package at the top of the repository but the benchmarks and these tests."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = sorted(path.parent.name for path in ROOT.glob("*/__init__.py") if path.parent.name not in ("benchmarks", "tests"))
SOURCES = sorted(path for package in PACKAGES for path in (ROOT / package).rglob("*.py"))
