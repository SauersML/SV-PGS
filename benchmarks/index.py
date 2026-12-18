"""Where every number on a page comes from, and whether it can be made again: writes ``benchmarks/INDEX.md``.

    python -m benchmarks.index

It reads the pages, the results' folders and git's history, and runs nothing. Nothing in the index is written by hand, so what a page doesn't
say stands there as missing. It needs all commits and the experiments' tags:
``git fetch origin 'refs/tags/experiment/*:refs/tags/experiment/*'``.
"""
from __future__ import annotations

import csv
import re
import subprocess
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import NamedTuple

REPOSITORY = Path(__file__).resolve().parents[1]
RESULTS = REPOSITORY / "benchmarks" / "results"
PAGES = ("README.md", "docs/what_drives_accuracy.md", "docs/when_svs_help.md", "docs/model.md", "docs/formats.md", "docs/biobank.md",
         "benchmarks/README.md", "benchmarks/CONTEST.md", "benchmarks/prior_study/README.md")
"""The pages that quote numbers. A result's own page is part of its folder and has its row in the first table."""


class Fault(NamedTuple):
    first: str
    """The commit that brought it."""
    repaired: str
    what: str
    told_by: str
    """What a result's page says if the fault can have reached it."""


FAULTS = (
    Fault("8e8ae72e", "b08edabc", "the learned law of a measured trait ran away, so its r2, intervals and laws don't count", "measured|quantitative"),
    Fault("5ab2e913", "7bc9897f", "a measured trait's learned law had too much variance where covariates explain a record", "measured|quantitative"),
    Fault("5ab2e913", "20647f7d", "a law learned outside the package took its scale from everybody, not from the people of the fit", "learn_law|learn_on_genotypes|law_by_size"),
    Fault("e2464d1d", "190c860a", "the yes/no sampler went on past the end of an effect's likelihood", r"averages[./]yes_no|yes/no.*sampl|sampl.*yes/no"),
    Fault("d5dec3e5", "86eab340", "the penalty weights were judged by another evidence, so compare these fits only with each other", "penalty weight|evidence"),
)
SAMPLED = "d0c49a9b"
"""From this commit on, 17 December 2026, a measured trait's effects are sampled. A fit from before it says nothing about how the package does now."""
COMMIT = re.compile(r"\b(?=[a-f]*\d)(?=\d*[a-f])[0-9a-f]{8,40}\b")
MODULE = re.compile(r"python3? (?:-\S+ )*-m (benchmarks[\w.]*)|\b(benchmarks/[\w/]+\.(?:py|sh|R))\b|\buv run (?:--\S+ \S+ )*python (benchmarks/[\w/]+\.py)")
TIME = re.compile(r"\b(?:\d[\d,.]*(?: to | or |-))?\d[\d,.]* (?:seconds|minutes|hours|days|core hours)\b|\b(?:an|one|two|three|four|five|half an) (?:hours?|minutes?|days?)\b")
SEVERAL_LINES = re.compile(r"```.*?```|^(?: {4}\S.*\n)+", re.DOTALL | re.MULTILINE)
MEASURED = re.compile(r"r2|r\^2|AUC|±|standard error|interval|seconds|minutes|hours|\bGB\b|faster|slower|percent|%|times (?:as|the|more|less)|better by|worse by")
LINK = re.compile(r"\]\((?:[^)]*/)?results/(\w+)")
DATA = (
    ("yeast", "public yeast crosses or strains"), ("evolve", "made up"), ("MAGE", "public 1000 Genomes genotypes and MAGE expression"),
    ("1000 Genomes", "traits made up on public 1000 Genomes haplotypes"), ("prior_study", "traits made up on public 1000 Genomes haplotypes"),
    ("simulated", "made up"), ("made up", "made up"), ("drivers", "made up"),
)
"""The first of these words on a result's page says what its data are."""


def git(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], cwd=REPOSITORY, capture_output=True, text=True, check=True).stdout


class History:
    """What git knows without fetching a file: commits, which of them follow another one, and the names of their files."""

    def __init__(self) -> None:
        self.children: dict[str, list[str]] = defaultdict(list)
        self.day: dict[str, str] = {}
        for line in git("log", "--all", "--format=%H %cs %P").splitlines():
            commit, day, *parents = line.split()
            self.day[commit] = day
            for parent in parents:
                self.children[parent].append(commit)
        self.files = set(git("ls-files").splitlines())
        self.faults = [(fault, self.since(fault.first) - self.since(fault.repaired)) for fault in FAULTS]
        self.sampled = self.since(SAMPLED)

    def full(self, commit: str) -> str | None:
        return next((known for known in self.day if known.startswith(commit)), None)

    def since(self, commit: str) -> set[str]:
        """The commit and all that contain it."""
        found: set[str] = set()
        waiting = [self.full(commit)]
        while waiting:
            if (one := waiting.pop()) and one not in found:
                found.add(one)
                waiting += self.children[one]
        return found

    def holds(self, commit: str, file: str) -> bool:
        return bool((known := self.full(commit)) and git("ls-tree", known, file))


class Result(NamedTuple):
    name: str
    title: str
    scripts: list[str]
    commits: str
    newest: str
    sampled: bool
    """Whether any of its fits is from when measured traits were sampled, as the package does now."""
    seeds: str
    data: str
    time: str
    problems: list[str]


def rows_of(folder: Path) -> Iterator[dict[str, str]]:
    for path in sorted(folder.glob("*.tsv")):
        if path.name != "summary.tsv":
            with path.open(encoding="utf-8", newline="") as handle:
                yield from csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)


def spread(values: Iterable[str]) -> str:
    """Whole numbers in short: 0 to 9, 20."""
    numbers = sorted({int(value) for value in values if value.isdigit()})
    runs: list[list[int]] = []
    for number in numbers:
        if runs and number == runs[-1][-1] + 1:
            runs[-1].append(number)
        else:
            runs.append([number])
    parts = [str(run[0]) if len(run) == 1 else f"{run[0]} to {run[-1]}" for run in runs]
    return ", ".join(parts) if len(parts) <= 4 else f"{len(numbers)} from {numbers[0]} to {numbers[-1]}"


def scripts_of(name: str, page: str, history: History) -> tuple[list[str], list[str]]:
    """The scripts a result names, or that name it, each with where it is; and what is missing."""
    named = dict.fromkeys(next(filter(None, found)) for found in MODULE.findall(page))
    files = list(dict.fromkeys(module if "/" in module else module.replace(".", "/") + ".py" for module in named))
    if not files:
        files = [path for path in sorted(history.files) if path.startswith("benchmarks/") and path.endswith(".py") and path != "benchmarks/index.py"
                 and re.search(rf"results/{name}\b", (REPOSITORY / path).read_text(encoding="utf-8"))]
    helpers = {"benchmarks/summarize.py", "benchmarks/simulate.py", "benchmarks/fetch.py"}
    files = [file for file in files if file not in helpers] or files
    commits = list(dict.fromkeys(COMMIT.findall(page)))
    shown, problems = [], []
    for file in files:
        short = file.removeprefix("benchmarks/")
        if file in history.files:
            shown.append(f"`{short}`")
        elif holder := next((commit for commit in commits if history.holds(commit, file)), None):
            shown.append(f"`{short}` at {holder[:8]}")
        else:
            problems.append(f"`{short}` is in no commit that the page names")
    if not files:
        problems.append("names no script")
    elif not any("python" in block for block in SEVERAL_LINES.findall(page)) and "**Again" not in page:
        problems.append("has no command")
    return shown, problems


def read_result(folder: Path, history: History) -> Result:
    page = (folder / "README.md").read_text(encoding="utf-8")
    rows = list(rows_of(folder))
    title = page.splitlines()[0].removeprefix("# ").strip()
    scripts, problems = scripts_of(folder.name, page, history)
    commits = list(dict.fromkeys(word[:8] for row in rows for key in ("commit", "version") for word in (row.get(key) or "").split() if COMMIT.fullmatch(word)))
    commits = commits or list(dict.fromkeys(word[:8] for word in COMMIT.findall(page)))
    known = {commit: history.full(commit) for commit in commits}
    if not commits:
        problems.append("names no commit")
    if lost := [commit for commit, whole in known.items() if not whole]:
        problems.append(f"git doesn't have {', '.join(lost)}")
    for fault, affected in history.faults:
        if re.search(fault.told_by, page) and (hit := [commit for commit, whole in known.items() if whole in affected]):
            problems.append(f"{', '.join(hit)}: {fault.what}")
    if "**Answer" not in page:
        problems.append("no answer yet")
    text = page.lower()
    data = next((kind for word, kind in DATA if word.lower() in text), "")
    if not data:
        problems.append("doesn't say what the data are")
    seconds = [float(row["seconds"]) for row in rows if re.fullmatch(r"[\d.]+", row.get("seconds") or "")]
    said = TIME.findall(page[max(page.rfind("\n## "), 0):])
    time = f"{sum(seconds) / 3600:.3g} h in {len(seconds)} fits" if seconds else f"the page says {said[0]}" if said else ""
    if not time:
        problems.append("doesn't say how long it takes")
    seeds = spread(row.get("seed") or "" for row in rows)
    newest = max((history.day[whole] for whole in known.values() if whole), default="")
    return Result(folder.name, title, scripts, ", ".join(commits[:3]) + (f" and {len(commits) - 3} more" if len(commits) > 3 else ""), newest,
                  any(whole in history.sampled for whole in known.values()), seeds, data, time, problems)


class Quote(NamedTuple):
    page: str
    section: str
    numbers: int
    """Paragraphs, list entries and tables with a measured number."""
    sources: list[str]
    without: list[str]
    """The first words of each that names no result, neither itself nor its section or page."""


def blocks(section: str) -> Iterator[str]:
    """Paragraphs, list entries and whole tables."""
    for part in re.split(r"\n\s*\n", section):
        yield from [part] if part.lstrip().startswith("|") else re.split(r"\n(?=\s*(?:[-*]|\d+\.) )", part)


def quotes_of(page: str, text: str) -> Iterator[Quote]:
    text = re.sub(r"<!-- results -->.*?<!-- /results -->", "", text, flags=re.DOTALL)
    text = SEVERAL_LINES.sub("", text)
    whole = re.search(r"Every fit behind this page is in .*?" + LINK.pattern, text)
    for section in re.split(r"\n(?=#{1,4} )", text):
        head = section.splitlines()[0].lstrip("# ") if section.startswith("#") else ""
        near = LINK.findall(section) or ([whole[1]] if whole else [])
        numbered = [block for block in blocks(section) if re.search(r"\d", block) and MEASURED.search(block)]
        without = [] if near else [" ".join(re.sub(r"[|*`<>#]", " ", block).split()[:9]) for block in numbered]
        if numbered:
            yield Quote(page, head, len(numbered), list(dict.fromkeys(near)), without)


def table(columns: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = [columns, ["---"] * len(columns), *rows]
    return "".join("| " + " | ".join(cell.replace("|", "\\|") for cell in line) + " |\n" for line in lines)


def index(results: Sequence[Result], quotes: Sequence[Quote]) -> str:
    problems = {result.name: result.problems for result in results}
    clean = sum(not result.problems for result in results)
    lost = sum(len(quote.without) for quote in quotes)
    numbers = sum(quote.numbers for quote in quotes)

    def standing(quote: Quote) -> str:
        parts = [f"{name}: {len(problems[name])} open" if problems.get(name) else name if name in problems else f"{name}: no such folder" for name in quote.sources]
        return "; ".join([*parts, *(f"no source: “{words} …”" for words in quote.without)])

    return f"""# Where the numbers come from

Made by `python -m benchmarks.index` from the pages, the results' folders and git's history. Don't edit it. **Nothing here was run again for it:** a
row without a problem has all it takes to be made again, and nobody has checked by this that the same numbers come out.

- **{clean} of {len(results)} results** have a script, a command, commits that git has, data, a time and an answer, and no known fault.
- **{sum(one.sampled for one in results)} of {len(results)}** name a commit from {SAMPLED} on, since when a measured trait's effects are sampled. What the others say of measured traits is about
  a fit that the package no longer has.
- **{lost} of {numbers} paragraphs and tables** with measured numbers on the other pages name no result. In a plan, such as `CONTEST.md`, most of these are limits and sizes and
  not measurements.

## Results

`Script` is on main, or at the commit behind it. `Commits` are those of the fits, or those that the page names if its tables have none, and `Newest` is the day of the latest. `Time` is the sum over
the fits that stored theirs, each on the cores it had.

{table(("Result", "Script", "Commits", "Newest", "Seeds", "Data", "Time", "Problems"),
       ([f"[{one.name}](results/{one.name})", ", ".join(one.scripts), one.commits, one.newest, one.seeds, one.data, one.time, "; ".join(one.problems)] for one in results))}
## Numbers on other pages

One row for each section with measured numbers: the results it links to, and how many problems each has above.

{table(("Page", "Section", "With numbers", "Rests on"), ([f"[{quote.page}](../{quote.page})", quote.section, str(quote.numbers), standing(quote)] for quote in quotes))}"""


def main() -> None:
    history = History()
    results = [read_result(path.parent, history) for path in sorted(RESULTS.glob("*/README.md"))]
    quotes = [quote for page in PAGES for quote in quotes_of(page, (REPOSITORY / page).read_text(encoding="utf-8"))]
    (REPOSITORY / "benchmarks" / "INDEX.md").write_text(index(results, quotes), encoding="utf-8")


if __name__ == "__main__":
    main()
