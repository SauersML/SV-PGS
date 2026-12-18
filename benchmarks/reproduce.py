"""Make a result in ``benchmarks/results`` again, and compare it with what stands there.

    python -m benchmarks.reproduce                          the results that have a recipe, with their data, time and machine
    python -m benchmarks.reproduce NAME                     all of it, by the version that made it
    python -m benchmarks.reproduce NAME --now               by this checkout: is the answer still the same?
    python -m benchmarks.reproduce --quick [NAME ...]       small versions of the most important ones, a few minutes on four processors
    python -m benchmarks.reproduce NAME --dry               only the commands

A recipe is ``results/NAME/run.toml``:

    data = "made up"          # or what ``benchmarks.fetch`` brings; then --data names its folder
    cores = 12
    memory_gb = 28
    hours = 0.4
    within = 0.01             # how far a number may be off, as a share of it where it is above 1; 0.01 if it isn't given

    [[step]]
    commit = "1234abcd"       # a commit or tag that is checked out for it; without one the step runs here
    with = ["msprime==1.4.5"] # packages beside the locked ones
    each = {people = [1000, 2000]}   # once for every combination
    run = "python -m benchmarks.some --people {people} --out $OUT/{people}.tsv"

    [[quick]]                 # steps like those above, for --quick
    [[expect]]                # what they must give: one number of a table in $OUT
    table = "fits.tsv"
    row = {method = "ridge"}  # the mean over all rows that have this
    column = "r2"
    value = 0.41
    within = 0.02

The steps of a result share the folder ``$OUT``, which is empty at the start; ``$DATA`` is the folder of public files. A table in ``$OUT`` is compared
with the one of the same name beside the recipe: row by row, every number but times, memory and counts of the machine.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import itertools
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from statistics import fmean

REPOSITORY = Path(__file__).resolve().parents[1]
RESULTS = REPOSITORY / "benchmarks" / "results"
WITHIN = 0.01
MACHINE = re.compile(r"seconds|minutes|hours|_gb$|^cores$|^threads$|^processor$|^python$|^tool$|^commits?$|^version$|^note$|^why$")
"""Columns that say how and where a row was made, and not what came out."""
ENDINGS = "converged", "ended", "outcome"
"""Columns in words that say what came out."""

Row = dict[str, str]


def recipes() -> dict[str, dict]:
    return {path.parent.name: tomllib.loads(path.read_text(encoding="utf-8")) for path in sorted(RESULTS.glob("*/run.toml"))}


def commands(step: Mapping) -> Iterator[str]:
    """The step's line for every combination in ``each``."""
    each = {name: values if isinstance(values, list) else [values] for name, values in step.get("each", {}).items()}
    for values in itertools.product(*each.values()):
        line = step["run"]
        for name, value in zip(each, values):
            line = line.replace(f"{{{name}}}", str(value))
        yield line


@contextlib.contextmanager
def checkout(commit: str | None) -> Iterator[Path]:
    """This checkout, or one of ``commit`` that is gone afterwards."""
    if commit is None:
        yield REPOSITORY
        return
    git = ["git", "-C", str(REPOSITORY)]
    if subprocess.run([*git, "rev-parse", "--verify", "-q", f"{commit}^{{commit}}"], capture_output=True).returncode:
        reference = f"refs/tags/{commit}:refs/tags/{commit}" if "/" in commit else commit
        subprocess.run([*git, "fetch", "-q", "origin", reference], check=True)
    with tempfile.TemporaryDirectory(prefix="sv-pgs-") as folder:
        tree = Path(folder) / "tree"
        subprocess.run([*git, "worktree", "add", "-q", "--detach", str(tree), commit], check=True)
        try:
            yield tree
        finally:
            subprocess.run([*git, "worktree", "remove", "--force", str(tree)], check=True)


def run(steps: Sequence[Mapping], out: Path, data: Path | None, now: bool, dry: bool) -> None:
    for step in steps:
        commit = None if now else step.get("commit")
        extra = [word for package in step.get("with", ()) for word in ("--with", package)]
        if dry:
            print(f"# {'here' if commit is None else commit}" + "".join(f", {package}" for package in step.get("with", ())), *commands(step), sep="\n")
            continue
        with checkout(commit) as tree:
            for line in commands(step):
                print(f"$ {line}", flush=True)
                environment = os.environ | {"OUT": str(out), "DATA": str(data or "")}
                environment.pop("VIRTUAL_ENV", None)
                if tree != REPOSITORY:  # another version has packages of its own
                    environment.pop("UV_PROJECT_ENVIRONMENT", None)
                subprocess.run(["uv", "run", "-q", *extra, "bash", "-euo", "pipefail", "-c", line], cwd=tree, env=environment, check=True)


def read(path: Path) -> list[Row]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))


def number(cell: str | None) -> float | None:
    try:
        return float(cell or "")
    except ValueError:
        return None


def off(old: float, new: float) -> float:
    """The difference, as a share of the old number where that is above 1."""
    return abs(new - old) / max(1.0, abs(old))


def compared(old: Sequence[Row], new: Sequence[Row], within: float) -> tuple[bool, str]:
    """Whether every old row is there again with the same numbers, and what differs. A row is known by its words and its whole numbers."""
    columns = [name for name in (old[0] if old else {}) if new and name in new[0] and not MACHINE.search(name)]
    measured = [name for name in columns if any("." in row[name] or "e-" in row[name] for row in (*old, *new) if number(row[name]) is not None)]
    keys = [name for name in columns if name not in measured and name not in ENDINGS]
    found = {tuple(row[name] for name in keys): row for row in new}
    if len(found) < len(new) or len({tuple(row[name] for name in keys) for row in old}) < len(old):
        return False, "its rows can't be told apart by their words and whole numbers"
    worst: dict[str, float] = {}
    missing, ended = 0, 0
    for row in old:
        again = found.get(tuple(row[name] for name in keys))
        if again is None:
            missing += 1
            continue
        ended += any(row[name] != again[name] for name in ENDINGS if name in columns)
        for name in measured:
            before, after = number(row[name]), number(again[name])
            if before is not None or after is not None:
                worst[name] = max(worst.get(name, 0.0), math.inf if before is None or after is None else off(before, after))
    parts = [f"{len(old) - missing} of {len(old)} rows are there again"] + [f"{name} is off by up to {value:.2g}" for name, value in worst.items() if value > within]
    parts += [f"{ended} ended in another way"] if ended else []
    return not missing and not ended and all(value <= within for value in worst.values()), "; ".join(parts)


def expected(expect: Mapping, out: Path) -> tuple[bool, str]:
    if not (out / expect["table"]).exists():
        return False, f"the steps made no {expect['table']}"
    rows = [row for row in read(out / expect["table"]) if all(row.get(name) == str(value) for name, value in expect.get("row", {}).items())]
    values = [value for row in rows if (value := number(row[expect["column"]])) is not None]
    what = f"{expect['column']} of {', '.join(map(str, expect.get('row', {}).values())) or 'all rows'}"
    if not values:
        return False, f"{what}: no number"
    mean = fmean(values)
    return abs(mean - expect["value"]) <= expect["within"], f"{what}: {mean:.4g}, expected {expect['value']} ± {expect['within']}"


def make(name: str, recipe: Mapping, quick: bool, data: Path | None, now: bool, dry: bool, work: Path) -> bool:
    print(f"\n## {name}", flush=True)
    out = work / name
    out.mkdir(parents=True)
    started = time.monotonic()
    try:
        run(recipe["quick"] if quick else recipe["step"], out, data, now or quick, dry)
    except subprocess.CalledProcessError as error:
        print(f"FAILED: a command ended with {error.returncode}", flush=True)
        return False
    if dry:
        return True
    print(f"made in {(time.monotonic() - started) / 60:.1f} minutes")
    if quick:
        answers = [expected(expect, out) for expect in recipe["expect"]]
    else:
        answers = [compared(read(path), read(out / path.name), recipe.get("within", WITHIN)) for path in sorted((RESULTS / name).glob("*.tsv")) if (out / path.name).exists()]
        answers = answers or [(False, f"the steps made no table that {name} has")]
    for good, text in answers:
        print(f"{'same' if good else 'DIFFERENT'}: {text}", flush=True)
    return all(good for good, _text in answers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", metavar="NAME")
    parser.add_argument("--quick", action="store_true", help="small versions, all that have one unless named")
    parser.add_argument("--now", action="store_true", help="every step by this checkout, whatever version made the result")
    parser.add_argument("--dry", action="store_true", help="print the commands and run nothing")
    parser.add_argument("--data", type=Path, help="the folder that benchmarks.fetch filled")
    parser.add_argument("--work", type=Path, help="an empty folder that keeps what the steps make; without it nothing stays")
    given = parser.parse_args()
    known = recipes()
    if unknown := [name for name in given.names if name not in known]:
        parser.error(f"no recipe for {', '.join(unknown)}; without a name the command lists those there are")
    if not given.names and not given.quick:
        for name, recipe in known.items():
            print(f"{name:28} {recipe['hours']:>6} h  {recipe['cores']:>3} cores  {recipe['memory_gb']:>4} GB  {'quick' if 'quick' in recipe else '':6} {recipe['data']}")
        return
    names = given.names or [name for name, recipe in known.items() if "quick" in recipe]
    if lacking := [name for name in names if given.quick and "quick" not in known[name]]:
        parser.error(f"no small version of {', '.join(lacking)}")
    if needing := [name for name in names if not given.quick and not given.dry and given.data is None and known[name]["data"] != "made up"]:
        parser.error(f"{', '.join(needing)} needs public files: python -m benchmarks.fetch FOLDER, and then --data FOLDER")
    with tempfile.TemporaryDirectory(prefix="sv-pgs-") as nothing:
        good = [make(name, known[name], given.quick, given.data and given.data.resolve(), given.now, given.dry, (given.work or Path(nothing)).resolve()) for name in names]
    if not given.dry:
        print(f"\n{sum(good)} of {len(good)} came out the same")
    sys.exit(not all(good))


if __name__ == "__main__":
    main()
