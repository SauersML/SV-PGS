"""Makes every ``summary.tsv`` in ``benchmarks/results``, the overview in ``benchmarks/README.md`` and the tables in
``docs/when_svs_help.md`` from the fits' rows.

    python -m benchmarks.summarize [FOLDER ...]

It prints the files it changed. Named folders are made alone, with the overview, which is quicker and needs only what their
tables need. ``benchmarks/results/README.md`` says what an experiment's folder holds.
"""
from __future__ import annotations

import csv
import math
import re
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from importlib import import_module
from pathlib import Path
from statistics import fmean, median, stdev

REPOSITORY = Path(__file__).resolve().parents[1]
CELL = ("scenario", "heritability", "trained", "people", "scored")
"""What two fits must share to be compared; a pair of them shares the seed as well."""
MEASURES = ("r2", "slope", "seconds", "peak_gb")
FITS = ("scenario", "heritability", "seed", "trained", "people", "records", "variants", "method", "scored", "r2", "slope", "converged",
        "seconds", "peak_gb", "cores", "commit", "tool", "python", "processor", "note")
COMPARE = ("first", "second", "measure", "per")
PREDICTED = (*CELL, "measure", "what", "predicted", "commit")
SUMMARY = (*CELL, "fits", "measure", "what", "seeds", "mean", "se", "predicted", "median_seconds", "converged", "left_out", "why", "commits")
REPEATED = ", repeated"
UNSETTLED = "no", "failed"
OWN_TABLES = {
    "ancestry": "benchmarks.ancestry", "ceilings": "benchmarks.prior_study.ceiling_tables", "contest": "benchmarks.contest",
    "correctness": "benchmarks.correctness", "drivers": "benchmarks.drivers_map",
    "few_cases": "benchmarks.few_cases", "gene_columns": "benchmarks.prior_study.gene_gain", "gene_sharing": "benchmarks.prior_study.gene_gain",
    "learned_laws": "benchmarks.learned_laws",
    "limits": "benchmarks.limits",
    "one_strong_record": "benchmarks.one_strong_record",
    "shared_class": "benchmarks.prior_study.shared_class_tables", "speed_100k": "benchmarks.speed", "sv_copies": "benchmarks.prior_study.ceiling_tables", "sv_gain": "benchmarks.prior_study.sv_gain",
    "sv_gain_all_records": "benchmarks.prior_study.sv_gain", "sv_losses": "benchmarks.sv_losses",
    "yardstick": "benchmarks.yardstick", "yeast_crosses": "benchmarks.yeast_crosses", "yeast_strains": "benchmarks.yeast_strains",
}
"""Folder -> the module whose ``tables(folder)`` returns the name and text of each further table made there. If it returns a
``summary.tsv``, that one stands instead of ``summary_rows``."""
FINISHED = {"expression", "own_class", "sv_grid"}
"""Folders whose tables were made by a script that has left. They stay as they are, and the page names the commit that has the script."""
OLDER = "nothing here says how the package does"
"""What ``index`` writes under the title of a page whose fits are all from before the package fitted as it does now."""
EUROPEANS = "Trained on Europeans, 10% of the SVs causal, scored in "
GAIN_CASES = {
    "1% of the SVs causal": ("sv_10", "0.05", "all", "10000", "all"),
    "10% of the SVs causal": ("sv_10_often", "0.05", "all", "10000", "all"),
    "10% of the SVs causal, 30,000 people": ("sv_10_often", "0.05", "all", "30000", "all"),
    "1% of the SVs causal, 99,999 people, signals as weak as in a real trait": ("sv_10", "0.0008", "all", "99999", "all"),
    f"{EUROPEANS}Europeans": ("sv_10_often", "0.05", "EUR", "10000", "EUR"),
    f"{EUROPEANS}East Asians": ("sv_10_often", "0.05", "EUR", "10000", "EAS"),
    f"{EUROPEANS}South Asians": ("sv_10_often", "0.05", "EUR", "10000", "SAS"),
    f"{EUROPEANS}admixed Americans": ("sv_10_often", "0.05", "EUR", "10000", "AMR_admixed"),
    f"{EUROPEANS}admixed Africans": ("sv_10_often", "0.05", "EUR", "10000", "AFR_admixed"),
}
"""The rows of the first table in ``docs/when_svs_help.md``: the ``CELL`` of each case."""
GENOME = 10_000 / 0.5
"""People x variance per causal record, times this: the people a study of the whole genome needs to know as much about each
causal variant, of a trait with 10,000 of them and heritability 0.5."""

Row = dict[str, str]


def read_table(path: Path, columns: Sequence[str]) -> list[Row]:
    """The rows of a tab-separated file that has at least ``columns``; no rows where there is no file."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        rows = list(reader)
    if missing := set(columns) - set(reader.fieldnames or ()):
        raise ValueError(f"{path} lacks the columns {', '.join(sorted(missing))}")
    if broken := [number for number, row in enumerate(rows, 2) if None in row or None in row.values()]:
        raise ValueError(f"{path}: line {broken[0]} has another number of fields than the header")
    return rows


def table_text(columns: Sequence[str], rows: Iterable[Mapping[str, object]]) -> str:
    """The rows as a tab-separated file, numbers with five digits, and empty where a value is unknown."""
    def cell(value: object) -> str:
        if value is None or isinstance(value, float) and math.isnan(value):
            return ""
        return f"{value:.5g}" if isinstance(value, float) else str(value)

    return "".join("\t".join(values) + "\n" for values in (columns, *([cell(row.get(name)) for name in columns] for row in rows)))


def mean_error(values: Sequence[float]) -> tuple[float, float]:
    """The mean and its standard error; not a number where there are too few values."""
    return fmean(values) if values else math.nan, stdev(values) / math.sqrt(len(values)) if len(values) > 1 else math.nan


def pooled_ratio(above: Sequence[float], below: Sequence[float]) -> tuple[float, float]:
    """Sum over sum with its jackknife error; not a number where ``below`` adds up to 0."""
    def ratio(left_out: int | None = None) -> float:
        kept = [index for index in range(len(above)) if index != left_out]
        total = math.fsum(below[index] for index in kept)
        return math.fsum(above[index] for index in kept) / total if total else math.nan

    others = [ratio(index) for index in range(len(above))]
    error = math.sqrt((len(others) - 1) * fmean((other - fmean(others)) ** 2 for other in others)) if len(others) > 1 else math.nan
    return ratio(), error


def value_of(row: Row | None, measure: str, converged: bool) -> float | str:
    """A fit's number, or why it has none."""
    if row is None:
        return "not run"
    if not row[measure]:
        return row["note"] or "not measured"
    return "not converged" if converged and row["converged"] in UNSETTLED else float(row[measure])


def read_fits(folder: Path, own_columns: Iterable[str] = ()) -> dict[tuple[str, ...], dict[str, dict[str, Row]]]:
    """Cell -> method -> seed -> the fit's row. The same method on other variants, or repeated, is a method of its own."""
    found: dict[tuple[str, ...], dict[str, dict[str, Row]]] = {}
    for name, suffix in (("fits.tsv", ""), ("repeated.tsv", REPEATED)):
        for row in read_table(folder / name, (*FITS, *own_columns)):
            method = row["method"] + (f", {row['variants']}" if row["variants"] not in ("all", "") else "") + suffix
            seeds = found.setdefault(tuple(row[column] for column in CELL), {}).setdefault(method, {})
            if row["seed"] in seeds or row["converged"] not in ("yes", *UNSETTLED, ""):
                raise ValueError(f"{folder.name}/{name}: a fit stands there twice, or its `converged` isn't yes, no, failed or empty: {row}")
            seeds[row["seed"]] = row
    return found


def summary_rows(folder: Path) -> Iterator[dict[str, object]]:
    """Every method's means and every comparison's paired differences, over all fits with a number, and over the converged
    ones where some did not converge. A repeated fit has only its differences from the first one, in what that one measured.
    A prediction that nothing measures yet has a row without a mean."""
    compare = read_table(folder / "compare.tsv", COMPARE)
    fits = read_fits(folder, {row[name] for row in compare for name in ("measure", "per")} - {""})
    predicted = {tuple(row[name] for name in (*CELL, "measure", "what")): row["predicted"] for row in read_table(folder / "predicted.tsv", PREDICTED)}
    every_row = [row for methods in fits.values() for seeds in methods.values() for row in seeds.values()]
    measures = [name for name in dict.fromkeys((*MEASURES, *(row["measure"] for row in compare))) if any(row[name] for row in every_row)]
    for cell, methods in fits.items():
        repeats = [(name, first, measure, "") for name in methods if name.endswith(REPEATED) and (first := name.removesuffix(REPEATED)) in methods
                   for measure in ("r2", "seconds") if any(row[measure] for row in methods[first].values())]
        compared = {name for name, *_ in repeats}
        questions = [(name, "", measure, "") for name in methods if name not in compared for measure in measures]
        questions += [question for question in (*(tuple(row[name] for name in COMPARE) for row in compare), *repeats) if {question[0], question[1]} <= set(methods)]
        for converged in (False, True):
            for first, second, measure, per in questions:
                sides = [methods[name] for name in (first, second) if name]
                if converged and not any(row["converged"] in UNSETTLED for side in sides for row in side.values()):
                    continue
                numbers, weights, reasons, commits, counted = [], [], Counter(), {}, []
                tried = sides[:1] if first == second + REPEATED else sides
                for seed in dict.fromkeys(seed for side in tried for seed in side):
                    values = [value_of(side.get(seed), measure, converged) for side in sides]
                    if lost := [f"{name}: {value}" if second else value for name, value in zip((first, second), values) if isinstance(value, str)]:
                        reasons[" and ".join(lost)] += 1
                        continue
                    numbers.append(values[0] - values[1] if second else values[0])
                    commits |= dict.fromkeys(side[seed]["commit"][:8] for side in sides)
                    weights.append(float(sides[0][seed][per]) if per else 1.0)
                    counted.append(sides[0][seed])
                what = f"{first} - {second}" if second else first
                seconds, verdicts = ([row[name] for row in counted if row[name] and not second] for name in ("seconds", "converged"))
                line = {
                    **dict(zip(CELL, cell)), "fits": "converged" if converged else "all", "what": what, "seeds": len(numbers),
                    "median_seconds": median(map(float, seconds)) if seconds else None, "converged": fmean(answer == "yes" for answer in verdicts) if verdicts else None,
                    "left_out": reasons.total(), "why": "; ".join(f"{count} {reason}" for reason, count in reasons.items()), "commits": " ".join(filter(None, commits)),
                }
                for label, (mean, error) in ((measure, mean_error(numbers)), *([(f"{measure} per {per}", pooled_ratio(numbers, weights))] if per else [])):
                    known = None if converged else predicted.pop((*cell, label, what), None)
                    yield line | {"measure": label, "mean": mean, "se": error, "predicted": known}
    for (*cell, measure, what), value in predicted.items():
        yield dict(zip(CELL, cell)) | {"fits": "all", "measure": measure, "what": what, "seeds": 0, "predicted": value, "why": "not measured"}


def gain_table(folder: Path) -> str:
    """What SVs add in each of ``GAIN_CASES`` that has fits, on the traits that a method was fitted to with and without them."""
    fits = read_fits(folder, ("sv_share", "strength_per_causal"))
    lines = ["| Case | Like a genome with | Traits | Share of the genetic variance in SVs | $r^2$ without SVs | Gain (standard error) | Gain per share (standard error) | Gain with the package's default prior |",
             "|---|---|---|---|---|---|---|---|"]
    for case, cell in GAIN_CASES.items():
        gains = {}
        for method in ("one_density", "full"):
            more, less = (fits.get(cell, {}).get(name, {}) for name in (method, f"{method}, without SVs"))
            pairs = [(more[seed], less[seed]) for seed in more if seed in less and more[seed]["r2"] and less[seed]["r2"]]
            gains[method] = pairs, [float(one["r2"]) - float(other["r2"]) for one, other in pairs]
        (pairs, differences), (full_pairs, full_differences) = gains.values()
        if not pairs:
            continue
        shares = [float(one["sv_share"]) for one, _other in pairs]
        people = float(f"{GENOME * fmean(float(one['strength_per_causal']) for one, _other in pairs):.2g}")
        unsettled = sum(row["converged"] == "no" for pair in full_pairs for row in pair)
        full = "{:+.3f} ({:.3f})".format(*mean_error(full_differences)) + f", {unsettled} of {2 * len(full_pairs)} fits not converged" if full_pairs else "not fitted"
        lines.append(f"| {case} | {people:,.0f} people | {len(pairs)} | {fmean(shares):.2f} | {fmean(float(other['r2']) for _one, other in pairs):.3f} | "
                     "{:+.3f} ({:.3f}) | {:+.2f} ({:.2f}) | ".format(*mean_error(differences), *pooled_ratio(differences, shares)) + f"{full} |")
    return "\n".join(lines) + "\n"


def overview(folders: Sequence[Path]) -> str:
    """A row for each experiment: its README's title, the paragraph that begins with **Answer.**, and its folder. What was found with an older way of fitting stands apart, and so does what has no answer."""
    parts: dict[str, list[str]] = {name: [] for name in ("What holds today", "What older versions did", "Not answered yet")}
    for folder in folders:
        page = (folder / "README.md").read_text(encoding="utf-8")
        title, answers = re.match(r"# (.+)", page), re.findall(r"^\*\*Answer[.:]\*\*(.+?)(?:\n\n|\Z)", page, re.MULTILINE | re.DOTALL)
        if not title or len(answers) > 1:
            raise ValueError(f"{folder.name}/README.md needs its question as the title and at most one paragraph that begins with **Answer.**")
        answer = " ".join(answers[0].split()) if answers else "Not known yet."
        part = "Not answered yet" if answer.startswith("Not known yet") else "What older versions did" if OLDER in page else "What holds today"
        parts[part].append(f"| {title[1].strip()} | {answer} | [`{folder.name}`](results/{folder.name}) |")
    return "\n".join(f"### {name}\n\n| Question | Answer | Folder |\n|---|---|---|\n" + "\n".join(rows) + "\n" for name, rows in parts.items() if rows)


def filled(page: str, mark: str, table: str) -> str:
    """The page's text with ``table`` between ``<!-- mark -->`` and ``<!-- /mark -->``."""
    before, rest = page.split(f"<!-- {mark} -->\n")
    return f"{before}<!-- {mark} -->\n{table}<!-- /{mark} -->\n" + rest.split(f"<!-- /{mark} -->\n")[1]


def made_files(repository: Path, *names: str) -> dict[Path, str]:
    """Every file this script makes, with its text, or only the overview and what comes from the folders ``names``."""
    folders = sorted(path.parent for path in (repository / "benchmarks" / "results").glob("*/README.md"))
    if unknown := set(names) - {folder.name for folder in folders}:
        raise ValueError(f"no folder with a README.md in benchmarks/results: {', '.join(sorted(unknown))}")
    chosen = [folder for folder in folders if folder.name not in FINISHED and (not names or folder.name in names)]
    made = {}
    for folder in chosen:
        own = import_module(OWN_TABLES[folder.name]).tables(folder) if folder.name in OWN_TABLES else {}
        if "summary.tsv" not in own and (folder / "fits.tsv").exists():
            own["summary.tsv"] = table_text(SUMMARY, summary_rows(folder))
        made |= {folder / name: text for name, text in own.items()}
    page, gain = repository / "benchmarks" / "README.md", repository / "docs" / "when_svs_help.md"
    for folder in chosen:
        if folder.name == "sv_gain" and (folder / "fits.tsv").exists():
            text = filled(gain.read_text(encoding="utf-8"), "sv_gain", gain_table(folder))
            made[gain] = filled(text, "sv_gain strength", import_module(OWN_TABLES["sv_gain"]).strength_table(folder))
    return made | {page: filled(page.read_text(encoding="utf-8"), "results", overview(folders))}


def main() -> None:
    for path, text in made_files(REPOSITORY, *sys.argv[1:]).items():
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")
            print(path.relative_to(REPOSITORY))


if __name__ == "__main__":
    main()
