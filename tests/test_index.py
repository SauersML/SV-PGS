"""The index of the benchmarks' numbers finds what a page rests on, and says what is missing."""
from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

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


def test_runs_of_whole_numbers_are_told_by_their_ends() -> None:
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
    assert index.scripts_of("some", page, [], history) == (shown, problems)


def test_a_recipe_is_a_command_and_says_where_its_script_is() -> None:
    history = _history({}, {"": set(), "1234567a" + "0" * 32: {"benchmarks/gone.py"}})
    steps = [{"commit": "1234567a", "run": "python -m benchmarks.gone --out $OUT"}]
    assert index.scripts_of("some", "# Q?\n", steps, history) == (["`gone.py` at 1234567a"], [])


def test_a_number_rests_on_its_own_section_or_on_the_whole_page() -> None:
    text = "# T\n\nr2 is 0.3.\n\n## A\n\nIt takes 3 minutes.\n\nNothing here.\n\n- **Where:** [`gain`](../benchmarks/results/gain)\n"
    lost, found = index.quotes_of("docs/a.md", text)
    assert (lost.section, lost.sources, lost.without) == ("T", [], ["r2 is 0.3."])
    assert (found.section, found.numbers, found.sources, found.without) == ("A", 1, ["gain"], [])
    whole = text + "\n## Again\n\nEvery fit behind this page is in [`all`](../benchmarks/results/all).\n"
    assert [quote.sources for quote in index.quotes_of("docs/a.md", whole)] == [["all"], ["gain", "all"]]


def test_what_stands_behind_code_still_counts() -> None:
    text = "# T\n\n    python -m benchmarks.speed 3 minutes\n\nIt takes 4 minutes.\n\n- One entry\n    and its second line, 5 minutes.\n"
    (found,) = index.quotes_of("docs/a.md", text)
    assert found.without == ["It takes 4 minutes.", "- One entry and its second line, 5 minutes."]


def test_a_page_says_once_which_version_it_is_about() -> None:
    result = index.Result("gain", [], ["1234567a", "7654321b"], "2026-12-16", False, True, "", "", "", [])
    line = index.version_of(result)
    assert "1234567a (2026-12-16), the newest of 2 versions" in line and index.SAMPLED in line
    assert index.SAMPLED not in index.version_of(result._replace(sampled=True)) and not index.version_of(result._replace(package=False))
    page = "# T\n\n**Answer.** Yes.\n"
    marked = index.with_version(page, line)
    assert line in marked and index.with_version(marked, line) == marked and index.with_version(marked, "") == page
    results = [result._replace(name="new", sampled=True), result, result._replace(name="unnamed")]
    assert index.version_of_page(iter(["gain", "new"]), results).startswith("*1 of the 2 results")


def test_where_a_departed_folder_stands_is_no_version() -> None:
    answered = "| Question | Answer | Name | Version |\n|---|---|---|---|\n| Q? | No | old_way | 1234567a |\n"
    page = "Made with 7654321b, see `old_way` at 6337da87, and `ridge` at 89abcdef."
    assert index.without_departed(page, answered) == "Made with 7654321b, see , and `ridge` at 89abcdef."


def test_a_commit_of_digits_alone_counts_where_it_stands_as_code() -> None:
    assert index.COMMIT.findall("`00588216` and a4c4258a, but not 20261217 or 12345") == ["00588216", "a4c4258a"]


def test_a_command_in_a_sentence_counts_with_its_commit_alone() -> None:
    assert index.COMMAND_AT.search("`python -m benchmarks.few --seed 3` at 07a8ce9a, seed 3")
    assert not index.COMMAND_AT.search("`python -m benchmarks.summarize few` makes the tables")


def test_a_section_can_rest_on_its_own_commands_or_on_another_page() -> None:
    page = "## Try it\n\n```bash\nsv-pgs fit store people.tsv result\n```\n\nIt explains 31.8%.\n\n## When\n\nFrom 0.03% on ([why](docs/when.md)).\n\n## Else\n\nIt took 5 minutes.\n"
    commands, other, nothing = index.quotes_of("README.md", page)
    assert (commands.elsewhere, commands.without) == (["its own commands"], [])
    assert (other.elsewhere, other.without) == (["[when.md](../docs/when.md)"], [])
    assert (nothing.elsewhere, len(nothing.without)) == ([], 1)


def test_versions_of_rows_that_left_the_folder_still_count() -> None:
    page = "`git show 5864bba9:benchmarks/results/gain/sampled.tsv` has the rows of `1d8f0355`; the script is in the tag `experiment/gain/3f6868fb`."
    assert index.of_rows_elsewhere("gain", page) == {"1d8f0355"}
    assert index.of_rows_elsewhere("loss", page) == set()


def test_a_commit_that_is_only_checked_out_says_where_the_scripts_stand() -> None:
    fits, scripts = "The fits are by `a4c4258a` and `00588216`.\n\n", "    git checkout e4737871\n    python -m benchmarks.gain\n"
    assert index.versions_named(fits + scripts) == {"a4c4258a", "00588216"}
    assert index.versions_named(scripts) == {"e4737871"}
    assert index.versions_named(fits + scripts + "By e4737871 it is .3.") == {"a4c4258a", "00588216", "e4737871"}
    assert index.versions_named("`a4c4258a`\n    git checkout e00102c6 -- sv_pgs\n") == {"a4c4258a", "e00102c6"}
    linked = "[{0}](https://github.com/{1}/commit/{0}7534cff71bf829e2b9c6fb97bf58cf61)"
    assert index.versions_named("`a4c4258a` beside GMRM " + linked.format("f561d2c4", "medical-genomics-group/gmrm")) == {"a4c4258a"}
    assert index.versions_named(linked.format("a4c4258a", "SauersML/SV-PGS")) == {"a4c4258a"}
    held = SimpleNamespace(files=set(), holds=lambda commit, file: file == "benchmarks/gain.py")
    assert index.scripts_of("gain", fits + scripts, (), held) == (["`gain.py` at e4737871"], [])


def test_a_fault_of_the_fits_concerns_only_versions_that_fitted_such_traits() -> None:
    faults = [(SimpleNamespace(told_by="yes/no", what="runs away"), {"A", "B"}), (SimpleNamespace(told_by="measured", what="too wide"), {"A"})]
    known, page = {"0000000a": "A", "0000000b": "B"}, "Of measured and yes/no traits."
    assert index.faults_told(page, list(known), known, faults) == ["0000000a, 0000000b: runs away", "0000000a: too wide"]
    assert index.faults_told(page + " At 0000000a no yes/no trait is fitted.", list(known), known, faults) == ["0000000b: runs away", "0000000a: too wide"]
    assert index.faults_told("Nothing here is a fit. " + page, list(known), known, faults) == []
    assert len(index.faults_told("Nothing here comes from the package's fit. " + page, list(known), known, faults)) == 2


def test_tags_that_were_never_fetched_are_named() -> None:
    here = SimpleNamespace(full=lambda tag: "abc" if tag == "experiment/gain/3f6868fb" else None)
    assert index.tags_missing(["At `experiment/gain/3f6868fb` and `experiment/gain/6eeda0b6`.", "`experiment/gain/6eeda0b6`"], here) == ["experiment/gain/6eeda0b6"]
    assert index.tags_missing(["It stands at a tag: `git fetch origin tag first-run-2`."], here) == ["first-run-2"]


def test_the_commit_of_another_tools_rows_is_no_version() -> None:
    ours, ridge = {"method": "svpgs", "commit": "0c139f4c"}, {"method": "ridge", "commit": "d4a9190a"}
    assert index.versions_fitted([ours, ridge], "By `d4a9190a`.") == {"0c139f4c"}
    assert index.versions_fitted([ours, ridge], "| version | r2 |\n|---|---|\n| `b85dbb88`, one start | .052 |\n") == {"0c139f4c", "b85dbb88"}
    assert index.versions_fitted([ours], "Measured with c0a5a5bd: 100,000 people.\n\n| traits | seconds |\n|---|---|\n| 1 | 159 |\n") == {"0c139f4c", "c0a5a5bd"}
    assert index.versions_fitted([ridge], "") == {"d4a9190a"}
    assert index.versions_fitted([{"r2": ".3"}], "| `b85dbb88` | .052 |\n") == set()
