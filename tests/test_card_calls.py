"""What runs only on a card calls what there is, with the arguments it takes. No other test reaches these lines without a card."""
from __future__ import annotations

import pytest
from mypy import api

from tests.sources import ROOT

# Each of these ends a run where it is reached: an argument, a name or an attribute that isn't there. What comes after a starred argument goes by name, or mypy counts too many.
ENDS_A_RUN = ("[call-arg]", "[name-defined]", "[attr-defined]")


def test_code_for_cards_calls_what_there_is(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    files = [str(path.relative_to(ROOT)) for pattern in ("sv_pgs/card_*.py", "tests/test_*_cuda.py", "benchmarks/card_*.py") for path in sorted(ROOT.glob(pattern))]
    # Only this repository's own code is read: CuPy isn't there without a card, and NumPy's types take minutes.
    options = ["--config-file=", f"--cache-dir={tmp_path}", "--no-site-packages", "--ignore-missing-imports", "--check-untyped-defs", "--follow-imports=silent", "--no-strict-optional"]
    said, failed, _end = api.run([*options, *files])
    assert files and not failed, failed
    found = [line for line in said.splitlines() if line.endswith(ENDS_A_RUN)]
    assert not found, "\n".join(found)
