"""The index of the benchmarks' numbers finds what a page rests on, and says what is missing."""
from __future__ import annotations

from collections import defaultdict

import pytest

from benchmarks import index


def _history(children: dict[str, list[str]], files: dict[str, set[str]]) -> index.History:
    """A made-up history: the commits, what follows each, and the files of each; HEAD has those of ""."""
    history = object.__new__(index.History)
    history.children = defaultdict(list, children)
    history.day = {commit: "2026-12-17" for commit in files if commit}
    history.files = files[""]
    history.holds = lambda commit, file: any(known.startswith(commit) and file in held for known, held in files.items() if known)  # type: ignore[method-assign]
    return history


def test_whole_numbers_in_short() -> None:
    assert index.spread(["3", "0", "1", "2", "20", "", "x"]) == "0 to 3, 20"
    assert index.spread(str(2 * number) for number in range(9)) == "9 from 0 to 16"


def test_what_follows_a_commit_goes_through_merges() -> None:
    first, left, right, merge = ("a" * 39 + digit for digit in "1234")
    history = _history({first: [left, right], left: [merge], right: [merge]}, {name: set() for name in ("", first, left, right, merge)})
    assert history.since(first) - history.since(left) == {first, right}


@pytest.mark.parametrize(("page", "shown", "problems"), [
    ("# Q?\n\n    python -m benchmarks.speed --out OUT\n", ["`speed.py`"], []),
    ("# Q?\n\nWith 1234567a:\n\n    python -m benchmarks.gone\n", ["`gone.py` at 1234567a"], []),
    ("# Q?\n\n    python -m benchmarks.never\n", [], ["`never.py` is in no commit that the page names"]),
    ("# Q?\n\nBy `benchmarks/speed.py`.\n", ["`speed.py`"], ["has no command"]),
])
def test_a_script_is_on_main_or_at_a_commit_of_its_page(page: str, shown: list[str], problems: list[str]) -> None:
    history = _history({}, {"": {"benchmarks/speed.py"}, "1234567a" + "0" * 32: {"benchmarks/gone.py"}})
    assert index.scripts_of("some", page, history) == (shown, problems)


def test_a_number_rests_on_its_own_section_or_on_the_whole_page() -> None:
    text = "# T\n\nr2 is 0.3.\n\n## A\n\nIt takes 3 minutes.\n\nNothing here.\n\n- **Where:** [`gain`](../benchmarks/results/gain)\n"
    lost, found = index.quotes_of("docs/a.md", text)
    assert (lost.section, lost.sources, lost.without) == ("T", [], ["r2 is 0.3."])
    assert (found.section, found.numbers, found.sources, found.without) == ("A", 1, ["gain"], [])
    whole = text + "\n## Again\n\nEvery fit behind this page is in [`all`](../benchmarks/results/all).\n"
    assert next(index.quotes_of("docs/a.md", whole)).sources == ["all"]
