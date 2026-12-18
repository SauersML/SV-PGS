"""Where every number on a page comes from, and whether it can be made again: writes ``benchmarks/INDEX.md``, and at the top of each result's page and
of the pages in ``ACCURACY`` which version of the package it is about.

    python -m benchmarks.index

It reads the pages, the results' folders and git's history, and runs nothing. Nothing in the index is written by hand, so what a page doesn't
say stands there as missing. It needs all commits and the experiments' tags:
``git fetch origin 'refs/tags/experiment/*:refs/tags/experiment/*'``.
"""
from __future__ import annotations

import csv
import re
import subprocess
import tomllib
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

REPOSITORY = Path(__file__).resolve().parents[1]
RESULTS = REPOSITORY / "benchmarks" / "results"
PAGES = ("README.md", "docs/what_drives_accuracy.md", "docs/when_svs_help.md", "docs/model.md", "docs/files.md", "docs/running.md", "docs/formats.md", "docs/biobank.md",
         "benchmarks/README.md", "benchmarks/CONTEST.md", "benchmarks/prior_study/README.md")
"""The pages that quote numbers. A result's own page is part of its folder and has its row in the first table."""

ACCURACY = ("docs/what_drives_accuracy.md", "docs/when_svs_help.md")
"""Those that say how good the package's scores are."""


class Fault(NamedTuple):
    first: str
    """The commit that brought it, or several with a space between them if it came on more than one way."""
    repaired: str
    """Empty while it isn't repaired."""
    what: str
    told_by: str
    """What a result's page says if the fault can have reached it."""


FAULTS = (
    Fault("8e8ae72e", "b08edabc", "the learned law of a measured trait ran away, so its r2, intervals and laws don't count", "measured|quantitative"),
    Fault("5ab2e913", "7bc9897f", "a measured trait's learned law had too much variance where covariates explain a record", "measured|quantitative"),
    Fault("5ab2e913", "20647f7d", "a law learned outside the package took its scale from everybody, not from the people of the fit", "learn_law|learn_on_genotypes|law_by_size"),
    Fault("e2464d1d", "", "the benchmarks' own yes/no chain shifts linked records wrongly, not repaired yet, so what was learned with it doesn't count", r"averages[./]yes_no|yes/no.*sampl|sampl.*yes/no"),
    Fault("d5dec3e5", "86eab340", "the penalty weights were judged by another evidence, so compare these fits only with each other", "penalty weight|evidence"),
    Fault("2c1194be", "9657e357", "structural variants without their own strength, as the stores have no `sv_length`; repaired in 9657e357", r"(?:correctness|rare_disease|harmless)\.py|one of \[`correctness`\]"),
    Fault("8397cc59", "", "a sampled yes/no fit can run away, as its likelihood is written about no effects, not repaired yet, so those numbers don't count", "yes/no|disease|with .{0,20}cases"),
    Fault("42cd095f 8974abaf", "967ab1c5", "fits on processors took the tables of the wrong pieces, so their numbers don't count", r"\bfits?\b"),
    Fault("bff366a7", "92fcca73", "fits with more than about 16,000 records began from a wrong guess of the genetic variance", r"\b(?:1[6-9]|[2-9]\d|\d{3}),\d{3} records|million"),
)
SAMPLED = "d0c49a9b"
"""From this commit on, 17 December 2026, a measured trait's effects are sampled. A fit from before it says nothing about how the package does now."""
VERSION = re.compile(r"<!-- version -->\n.*?<!-- /version -->\n\n", re.DOTALL)
COMMIT = re.compile(r"(?<!/commit/)\b(?=[a-f]*\d)(?=\d*[a-f])[0-9a-f]{8,40}\b(?!\]\(https://github\.com/(?!SauersML/SV-PGS/))|(?<=`)\d{8}(?=`)")
"""In a text: one with digits alone has to stand as code, or it could be any number."""
MODULE = re.compile(r"python3? (?:-\S+ )*-m (benchmarks[\w.]*)|\b(benchmarks/[\w/]+\.(?:py|sh|R))\b|\buv run (?:--\S+ \S+ )*python (benchmarks/[\w/]+\.py)")
NO_FIT, NOT_OF_THE_PACKAGE = "othing here is a fit", "othing here comes from the package's fit"
"""What a page says that counts or bounds without any fit, so that a fault of the fits doesn't concern it; and one whose fits are the benchmarks' own, which can have such faults."""
MEASURED_ALONE = re.compile("[Aa]t ([0-9a-f]{8}) no yes/no trait is fitted")
TIME = re.compile(r"\b(?:\d[\d,.]*(?: to | or |-))?\d[\d,.]* (?:seconds|minutes|hours|days|core hours)\b|\b(?:an|one|two|three|four|five|half an) (?:hours?|minutes?|days?)\b")
SEVERAL_LINES = re.compile(r"```.*?```|(?:(?<=\n\n)|(?<=^))(?: {4}[^\n]*\n)+", re.DOTALL)
"""Code: between two fences, or indented after an empty line."""
OTHER_TOOLS = re.compile(r"(?:logistic_)?ridge|(?:gblup|ldpred2|megaprs|sbayesrc|lasso|elastic|bayesr|gmrm|gvamp|mtag)")
"""How the names of methods begin that aren't SV-PGS. The commit of their rows is that of the script, and says nothing about the package."""
TABLE_ROW = re.compile(r"^(?:\| `|Measured with `?)([0-9a-f]{8,40})\b", re.MULTILINE)
"""A row of a table on a page that begins with a commit, or the sentence above a table that says what it was measured with: a version that the page has numbers of, though not each fit."""
CHECKOUT = re.compile(r"git checkout ([0-9a-f]{8,40})\b(?! --)")
"""Where a page's scripts stand. With ``-- sv_pgs`` behind it the line brings that version's package, and then it is one that made a number."""
COMMAND_AT = re.compile(r"`[^`\n]*\bpython3? -m benchmarks[^`\n]*` at `?[0-9a-f]{8,40}\b")
"""A command within a sentence, with its commit."""
MEASURED = re.compile(r"r2|r\^2|AUC|±|standard error|interval|seconds|minutes|hours|\bGB\b|faster|slower|percent|%|times (?:as|the|more|less)|better by|worse by")
LINK = re.compile(r"\]\((?:[^)]*/)?results/(\w+)")
PAGE = re.compile(r"\]\(((?:\.\./)?docs/\w+\.md)")
"""A page of the documentation, whose own numbers this index follows further."""
FIT = re.compile(r"\bsv-pgs fit\b")
"""In a section's own commands: its numbers are what they print."""
DATA = (
    ("yeast", "public yeast crosses or strains"), ("evolve", "made up"), ("MAGE", "public 1000 Genomes genotypes and MAGE expression"),
    ("1000 Genomes", "traits made up on public 1000 Genomes haplotypes"), ("prior_study", "traits made up on public 1000 Genomes haplotypes"),
    ("simulated", "made up"), ("made up", "made up"), ("drivers", "made up"),
)
"""The first of these words on a result's page says what its data are."""


def git(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], cwd=REPOSITORY, capture_output=True, text=True, check=True).stdout


class History:
    """What everybody's clone has: the commits of this history and of the tags, which of them follow another one, and the names of their files. Other branches don't count."""

    def __init__(self) -> None:
        self.children: dict[str, list[str]] = defaultdict(list)
        self.day: dict[str, str] = {}
        """Every commit's day, the newest commit first."""
        for line in git("log", "HEAD", "--tags", "--date-order", "--format=%H %cs %P").splitlines():
            commit, day, *parents = line.split()
            self.day[commit] = day
            for parent in parents:
                self.children[parent].append(commit)
        self.files = set(git("ls-files").splitlines())
        self.faults = [(fault, set().union(*map(self.since, fault.first.split())) - (self.since(fault.repaired) if fault.repaired else set())) for fault in FAULTS]
        self.sampled = self.since(SAMPLED)

    def full(self, commit: str) -> str | None:
        if "/" in commit or "-" in commit:  # a tag
            return subprocess.run(["git", "rev-parse", "-q", "--verify", f"{commit}^{{commit}}"], cwd=REPOSITORY, capture_output=True, text=True, check=False).stdout.strip() or None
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


PLAN, UNREAD = "no answer yet, no fits here, and no version named", "no answer yet and no fits here, but the page names versions: read it, it can hold numbers"


class Result(NamedTuple):
    name: str
    scripts: list[str]
    commits: list[str]
    """Those of the fits, or those that the page names if its tables have none; the newest that git has comes first."""
    newest: str
    sampled: bool
    """Whether any of its fits is from when measured traits were sampled, as the package does now."""
    package: bool
    """Whether it has an answer about the package's fits."""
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


def scripts_of(name: str, page: str, steps: Sequence[Mapping[str, str]], history: History) -> tuple[list[str], list[str]]:
    """The scripts that a result's recipe or page names, or that name it, each with where it is; and what is missing."""
    named = dict.fromkeys(next(filter(None, found)) for found in MODULE.findall("\n".join([page, *(step["run"] for step in steps)])))
    files = list(dict.fromkeys(module if "/" in module else module.replace(".", "/") + ".py" for module in named))
    if not files:
        files = [path for path in sorted(history.files) if path.startswith("benchmarks/") and path.endswith(".py") and path != "benchmarks/index.py"
                 and re.search(rf"results/{name}\b", (REPOSITORY / path).read_text(encoding="utf-8"))]
    helpers = {"benchmarks/summarize.py", "benchmarks/simulate.py", "benchmarks/fetch.py"}
    files = [file for file in files if file not in helpers] or files
    commits = list(dict.fromkeys([*CHECKOUT.findall(page), *COMMIT.findall(page), *(step["commit"] for step in steps if "commit" in step)]))
    shown, problems = [], []
    for file in files:
        short = file.removeprefix("benchmarks/")
        if file in history.files:
            shown.append(f"`{short}`")
        elif holder := next((commit for commit in commits if history.holds(commit, file)), None):
            shown.append(f"`{short}` at {holder if '/' in holder else holder[:8]}")
        else:
            problems.append(f"`{short}` is in no commit that the page names")
    if not files:
        problems.append("names no script")
    elif not steps and not any("python" in block for block in SEVERAL_LINES.findall(page)) and not COMMAND_AT.search(page) and "**Again" not in page:
        problems.append("has no command")
    return shown, problems


def without_departed(page: str, answered: str) -> str:
    """The page without its references to folders that ``ANSWERED.md`` lists: the commit in them says where such a folder stands, and not what made a number here."""
    names = re.findall(r"\| (\w+) \| [^|\n]+ \|$", answered, re.MULTILINE)
    return re.sub(rf"`(?:{'|'.join(names)})` at [0-9a-f]{{8,40}}\b", "", page) if names else page


def of_rows_elsewhere(name: str, page: str) -> set[str]:
    """The versions a page names if rows that its numbers come from have left the folder and stand at an older commit. That commit, and those in tags, say where something stands."""
    if not re.search(rf"git show [0-9a-f]{{8,40}}:benchmarks/results/{name}/\w+\.tsv", page):
        return set()
    return {word[:8] for word in COMMIT.findall(re.sub(r"git show [0-9a-f]{8,40}:|experiment/[\w/]+", "", page))}


def versions_fitted(rows: Iterable[Mapping[str, str]], page: str) -> set[str]:
    """The versions of SV-PGS in a folder's rows and in the tables of its page; those of other tools' rows only where there are no others. Without rows none."""
    by_tool: dict[bool, set[str]] = {False: set(), True: set()}
    for row in rows:
        by_tool[bool(OTHER_TOOLS.match(row.get("method") or ""))] |= {
            word[:8] for key in ("commit", "version") for word in (row.get(key) or "").split() if re.fullmatch("[0-9a-f]{8,40}", word)}
    own = by_tool[False] | ({commit[:8] for commit in TABLE_ROW.findall(page)} if any(by_tool.values()) else set())
    return own or by_tool[True]


def versions_named(page: str) -> set[str]:
    """The versions of a page without a table of fits: all commits it names, without those it only checks out for their scripts, unless it names no others."""
    return {word[:8] for word in COMMIT.findall(CHECKOUT.sub("", page)) or COMMIT.findall(page)}


def faults_told(page: str, commits: Sequence[str], known: Mapping[str, str | None], faults: Iterable[tuple[Fault, set[str]]]) -> list[str]:
    """The faults of the package that concern what ``page`` says of its versions: none where it has no fit, and none of yes/no fits for a version that made none."""
    if NO_FIT in page:
        return []
    measured, told = set(MEASURED_ALONE.findall(page)), []
    for fault, affected in faults:
        hit = [commit for commit in commits if known[commit] in affected and not ("yes/no" in fault.told_by and commit in measured)]
        if hit and re.search(fault.told_by, page):
            told.append(f"{', '.join(hit)}: {fault.what}")
    return told


def read_result(folder: Path, history: History) -> Result:
    page = VERSION.sub("", (folder / "README.md").read_text(encoding="utf-8"))
    page = without_departed(page, (REPOSITORY / "benchmarks" / "ANSWERED.md").read_text(encoding="utf-8"))
    rows = list(rows_of(folder))
    recipe = tomllib.loads((folder / "run.toml").read_text(encoding="utf-8")) if (folder / "run.toml").exists() else {}
    scripts, problems = scripts_of(folder.name, page, recipe.get("step", ()), history)
    fitted = versions_fitted(rows, page)
    known = {commit: history.full(commit) for commit in (fitted | of_rows_elsewhere(folder.name, page) if fitted else versions_named(page))}
    age = {commit: number for number, commit in enumerate(history.day)}
    commits = sorted(known, key=lambda commit: (age.get(known[commit] or "", len(age)), commit))
    if not commits:
        problems.append("names no commit")
    if lost := [commit for commit in commits if not known[commit]]:
        problems.append(f"git doesn't have {', '.join(lost)}")
    problems += faults_told(page, commits, known, history.faults)
    answered = bool(re.search(r"\*\*Answer[.:]\*\*(?!\s+Not known yet)", page))
    if not answered:
        problems.append("no answer yet")
    text = page.lower()
    data = recipe.get("data") or next((kind for word, kind in DATA if word.lower() in text), "")
    if not data:
        problems.append("doesn't say what the data are")
    seconds = [float(row["seconds"]) for row in rows if re.fullmatch(r"[\d.]+", row.get("seconds") or "")]
    said = TIME.findall(page[max(page.rfind("\n## "), 0):])
    time = f"{sum(seconds) / 3600:.3g} h in {len(seconds)} fits" if seconds else f"the page says {said[0]}" if said else ""
    if "hours" in recipe:
        time = f"{recipe['hours']:g} h on {recipe['cores']} cores"
    if not time:
        problems.append("doesn't say how long it takes")
    if not answered and not fitted:  # what a plan lacks isn't missing yet
        problems = [UNREAD if commits else PLAN]
    return Result(folder.name, scripts, commits, history.day[known[commits[0]]] if commits and known[commits[0]] else "",
                  any(whole in history.sampled for whole in known.values()), NO_FIT not in page and NOT_OF_THE_PACKAGE not in page and (bool(fitted) or answered and bool(re.search("SV-PGS|the package", page))),
                  spread(row.get("seed") or "" for row in rows), data, time, problems)


def version_of(result: Result) -> str:
    """What the top of a result's page says about the version it is about; nothing where it isn't about the package."""
    if not result.package:
        return ""
    if not result.newest:
        return "*This page doesn't say with which version of the package its numbers were made.*"
    made = f"*Made with {result.commits[0]} ({result.newest})" + (f", the newest of {len(result.commits)} versions here." if len(result.commits) > 1 else ".")
    return made + ("*" if result.sampled else f" Since {SAMPLED} (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*")


def version_of_page(sources: Iterable[str], results: Iterable[Result]) -> str:
    named = set(sources)
    about = [result for result in results if result.name in named and result.package]
    old = sum(not result.sampled for result in about)
    which = f"{old} of the {len(about)}" if old < len(about) else "All"
    return (f"*{which} results behind this page were made before {SAMPLED} (2026-12-17). Since then measured traits are fitted in another way, "
            "so the page says how the package did, and not how it does now.*") if old else ""


def with_version(page: str, line: str) -> str:
    title, rest = VERSION.sub("", page).split("\n\n", 1)
    return f"{title}\n\n" + (f"<!-- version -->\n{line}\n<!-- /version -->\n\n" if line else "") + rest


class Quote(NamedTuple):
    page: str
    section: str
    numbers: int
    """Paragraphs, list entries and tables with a measured number."""
    sources: list[str]
    """Results."""
    elsewhere: list[str]
    """Other pages, or the section's own commands."""
    without: list[str]
    """The first words of each that names no result, neither itself nor its section or page."""


def blocks(section: str) -> Iterator[str]:
    """Paragraphs, list entries and whole tables."""
    for part in re.split(r"\n\s*\n", section):
        yield from [part] if part.lstrip().startswith("|") else re.split(r"\n(?=\s*(?:[-*]|\d+\.) )", part)


def quotes_of(page: str, text: str) -> Iterator[Quote]:
    text = re.sub(r"<!-- results -->.*?<!-- /results -->", "", text, flags=re.DOTALL)
    text = SEVERAL_LINES.sub(lambda code: "<!-- its own commands -->" if FIT.search(code[0]) else "", VERSION.sub("", text))
    whole = re.search(r"Every fit behind this page is in .*?" + LINK.pattern, text)
    for section in re.split(r"\n(?=#{1,4} )", text):
        head = section.splitlines()[0].lstrip("# ") if section.startswith("#") else ""
        near = LINK.findall(section) + ([whole[1]] if whole else [])
        numbered = [block for block in blocks(section) if re.search(r"\d", re.sub(r"`[^`]*`", "", block)) and MEASURED.search(block)]
        elsewhere = [f"[{Path(target).name}]({target if target.startswith('../') else '../' + target})" for target in dict.fromkeys(PAGE.findall(section))]
        elsewhere += ["its own commands"] if "<!-- its own commands -->" in section else []
        without = [] if near or elsewhere else [" ".join(re.sub(r"[|*`<>#]", " ", block).split()[:9]) for block in numbered]
        if numbered:
            yield Quote(page, head, len(numbered), list(dict.fromkeys(near)), elsewhere, without)


def table(columns: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = [columns, ["---"] * len(columns), *rows]
    return "".join("| " + " | ".join(cell.replace("|", "\\|") for cell in line) + " |\n" for line in lines)


def index(results: Sequence[Result], quotes: Sequence[Quote]) -> str:
    problems = {result.name: result.problems for result in results}
    clean = sum(not result.problems for result in results)
    package = [result for result in results if result.package]
    lost = sum(len(quote.without) for quote in quotes)
    numbers = sum(quote.numbers for quote in quotes)

    def standing(quote: Quote) -> str:
        parts = [f"{name}: {len(problems[name])} open" if problems.get(name) else name if name in problems else f"{name}: no such folder" for name in quote.sources]
        return "; ".join([*parts, *quote.elsewhere, *(f"no source: “{words} …”" for words in quote.without)])

    return f"""# Where the numbers come from

Made by `python -m benchmarks.index` from the pages, the results' folders and git's history. Don't edit it. **Nothing here was run again for it:** a
row without a problem has all it takes to be made again, and nobody has checked by this that the same numbers come out.

- **{clean} of {len(results)} results** have a script, a command, commits that git has, data, a time and an answer, and no known fault.
- **{sum(one.problems == [PLAN] for one in results)} have no answer, no fits and name no version.** {sum(one.problems == [UNREAD] for one in results)} more have no answer and no fits here, but name versions, so numbers may stand
  on the page. This table can't tell a plan from a result that nobody has summed up: read the page before it goes.
- **{sum(not one.sampled for one in package)} of the {len(package)} about the package's fits** name no commit since {SAMPLED} (2026-12-17). Measured traits are fitted in another way since then, so these results say
  how the package did on them, and not how it does now.
- **{lost} of {numbers} paragraphs and tables** with measured numbers on the other pages name no result. In a plan, such as `CONTEST.md`, most of these are limits and sizes and
  not measurements.

## Results

`Script` is on main, or at the commit behind it. `Commits` are those of the fits, or those that the page names if its tables have none, the newest first. `Time` is the sum over
the fits that stored theirs, each on the cores it had.

{table(("Result", "Script", "Commits", "Newest", "Seeds", "Data", "Time", "Problems"),
       ([f"[{one.name}](results/{one.name})", ", ".join(one.scripts), ", ".join(one.commits[:3]) + (f" and {len(one.commits) - 3} more" if len(one.commits) > 3 else ""), one.newest, one.seeds, one.data, one.time, "; ".join(one.problems)] for one in results))}
## Numbers on other pages

One row for each section with measured numbers: the results it links to, and how many problems each has above.

{table(("Page", "Section", "With numbers", "Rests on"), ([f"[{quote.page}](../{quote.page})", quote.section, str(quote.numbers), standing(quote)] for quote in quotes))}"""


def tags_missing(pages: Iterable[str], history: History) -> list[str]:
    """The tags that ``pages`` name and this copy of the repository hasn't fetched. What stands at one of them the index can't say."""
    return sorted(tag for tag in {found for page in pages for found in re.findall(r"experiment/\w+/[0-9a-f]{8}|(?<=origin tag )[a-z0-9-]+(?=[`\s])", page)} if not history.full(tag))


def main() -> None:
    history = History()
    if missing := tags_missing((path.read_text(encoding="utf-8") for path in RESULTS.glob("*/README.md")), history):
        raise SystemExit("The index would lack what stands at tags that aren't here. Fetch them first:\n  git fetch origin " + " ".join(f"tag {tag}" for tag in missing))
    results = [read_result(path.parent, history) for path in sorted(RESULTS.glob("*/README.md"))]
    quotes = [quote for page in PAGES for quote in quotes_of(page, (REPOSITORY / page).read_text(encoding="utf-8"))]
    lines = {RESULTS / result.name / "README.md": version_of(result) for result in results}
    lines |= {REPOSITORY / page: version_of_page((name for quote in quotes if quote.page == page for name in quote.sources), results) for page in ACCURACY}
    for path, line in lines.items():
        path.write_text(with_version(path.read_text(encoding="utf-8"), line), encoding="utf-8")
    (REPOSITORY / "benchmarks" / "INDEX.md").write_text(index(results, quotes), encoding="utf-8")


if __name__ == "__main__":
    main()
