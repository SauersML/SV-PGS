"""The tables of ``results/contest_sizes``: SV-PGS against the other tools at three numbers of people, and the bar its README sets.

A fit that failed counts as 0 in ``r2`` and in the log loss saved, and as endless in time and memory, for every tool. A seed has
the same effects and noise in the measured trait and its yes/no traits, so over several kinds of trait the unit is the seed.
"""
import argparse
import csv
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from scipy.stats import t as student

LIKE_OURS = "bayesr"
"""The tool whose time and memory SV-PGS must not exceed, where it was run."""
RIDGES = "ridge", "logistic_ridge"
SIGNAL = 0.01
"""A ridge has found a signal where its ``r2`` is at least this."""
STRONG = 0.05
"""The slope counts where SV-PGS's mean ``r2`` is at least this."""
SLOPES = 0.9, 1.1
LEVEL = 0.05
MEANS = "slope", "expected_slope", "log_loss_saved", "score_size", "true_slope", "in_interval", "seconds", "peak_gb"
NOTHING = 0.01
"""A score with less than this share of the true genetic values' spread counts as empty (CONTEST.md), and has no slope."""
NAMED, AFTERWARDS = "named beforehand", "best run per trait, picked afterwards"
"""Two rows beside the tools: for each kind of trait the one tool that ``named.tsv`` fixed before any of these fits was read, and for
each single trait whichever tool came out best, which favours the tools. The bar uses neither."""


def value(row: dict[str, str], column: str, lost: float) -> float:
    return float(row[column]) if row.get(column) else lost


def empty(row: dict[str, str]) -> bool:
    return bool(row["r2"]) and (float(row["r2"]) == 0 or value(row, "score_size", 1.0) < NOTHING)


def slopes(rows: Iterable[dict[str, str]], kind: str) -> list[float]:
    column = "expected_slope" if "_binary_" in kind else "slope"
    return [float(row[column]) for row in rows if row["r2"] and not empty(row) and row.get(column)]


def one_of_several(fits: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    """The fits, with several runs of one method on one trait as one row: a tool that depends on chance is run more than once, and the mean over its runs counts. A run that failed
    has an ``r2`` of 0 in it, and only a fit that failed in every run is a failed one."""
    runs = defaultdict(list)
    for row in fits:
        runs[row["people"], row["heritability"], row["scenario"], row["seed"], row["method"], row["commit"]].append(row)
    together = []
    for same in runs.values():
        ended = [row for row in same if row["r2"]]
        if len(same) > 1 and ended:
            means = {column: repr(float(np.mean([float(row[column]) for row in ended if row.get(column)]))) for column in MEANS if any(row.get(column) for row in ended)}
            same = [ended[0] | means | {"r2": repr(sum(float(row["r2"]) for row in ended) / len(same))}]
        together.append(same[0])
    return together


def interval(gaps: np.ndarray, level: float) -> tuple[float, float]:
    """Where the mean of these differences lies, but for a chance of ``level``."""
    half = student.ppf(1 - level / 2, gaps.size - 1) * gaps.std(ddof=1) / np.sqrt(gaps.size) if gaps.size > 1 else np.inf
    return float(gaps.mean() - half), float(gaps.mean() + half)


def text(header: str, rows: Iterable[list]) -> str:
    return "\n".join([header.replace(" ", "\t"), *("\t".join(map(str, row)) for row in rows)]) + "\n"


def tables(folder: Path) -> dict[str, str]:
    """``summary.tsv``: every method on every kind of trait; ``true_slope`` is against the true genetic value, for yes/no traits the true risk, and
    ``slope``, the bar's, against a measured trait's outcome; ``in_interval`` is the mean over the ``intervals`` fits that give one (``contest.COLUMNS``). ``gaps.tsv``: each version of SV-PGS less each other tool, by kind and over
    all; ``low`` and ``high`` hold for all tools and kinds together, over all kinds for one tool, and for ``NAMED`` and ``AFTERWARDS`` one by one. ``bar.tsv``: the five conditions, one by one."""
    with (folder / "fits.tsv").open(newline="") as handle:
        fits = one_of_several(csv.DictReader(handle, delimiter="\t"))
    for row in fits:
        row["method"] = f"svpgs {row['commit'][:8]}" if row["method"] == "svpgs" else row["method"]
    with (folder / "named.tsv").open(newline="") as handle:
        named = {(row["scenario"], row["heritability"]): row["method"] for row in csv.DictReader(handle, delimiter="\t")}
    summary, gaps, bar = [], [], []
    for people, heritability in sorted({(int(row["people"]), row["heritability"]) for row in fits}, key=lambda cell: (cell[0], -float(cell[1]))):
        here = [row for row in fits if (int(row["people"]), row["heritability"]) == (people, heritability)]
        kinds, seeds = sorted({row["scenario"] for row in here}), sorted({row["seed"] for row in here}, key=int)
        found = {(row["method"], row["scenario"], row["seed"]): row for row in here}
        names = sorted({row["method"] for row in here})
        for kind in kinds:
            for name in names:
                rows = [found[name, kind, seed] for seed in seeds if (name, kind, seed) in found]
                if not rows:
                    continue
                scored = [row for row in rows if row["r2"]]
                r2 = np.array([value(row, "r2", 0.0) for row in rows])
                steepness = slopes(rows, kind)
                known = "expected_slope" if "_binary_" in kind else "true_slope"
                true = [float(row[known]) for row in scored if not empty(row) and row.get(known)]
                inside = [float(row["in_interval"]) for row in rows if row.get("in_interval")]
                saved = [value(row, "log_loss_saved", 0.0) for row in rows] if any(row.get("log_loss_saved") for row in rows) else []
                summary.append([people, heritability, kind, name, len(rows), len(rows) - len(scored), sum(map(empty, scored)),
                                sum(row["converged"] == "yes" for row in scored) if name.startswith("svpgs") else "", f"{r2.mean():.4f}",
                                f"{np.mean(steepness):.3f}" if steepness else "", f"{np.mean(true):.3f}" if true else "", f"{np.mean(inside):.3f}" if inside else "", len(inside), f"{np.mean(saved):.6f}" if saved else "",
                                *(f"{np.median([value(row, column, np.inf) for row in rows]):.{digits}f}" for column, digits in (("seconds", 0), ("peak_gb", 1)))])
        others = [name for name in names if not name.startswith("svpgs")]
        for ours in (name for name in names if name.startswith("svpgs")):
            pairs = {(name, kind): np.array([value(found[ours, kind, seed], "r2", 0.0) - value(found[name, kind, seed], "r2", 0.0) for seed in seeds
                                             if (ours, kind, seed) in found and (name, kind, seed) in found]) for name in others for kind in kinds}
            pairs = {pair: differences for pair, differences in pairs.items() if differences.size}
            tools = {(kind, seed): {name: value(found[name, kind, seed], "r2", 0.0) for name in others if (name, kind, seed) in found} for kind in kinds for seed in seeds}
            picked = {NAMED: {place: r2.get(named[place[0], heritability]) for place, r2 in tools.items()}, AFTERWARDS: {place: max(r2.values(), default=None) for place, r2 in tools.items()}}
            for label, chosen in picked.items():
                less = {place: value(found[ours, *place], "r2", 0.0) - other for place, other in chosen.items() if other is not None and (ours, *place) in found}
                groups = {kind: np.array([less[kind, seed] for seed in seeds if (kind, seed) in less]) for kind in kinds}
                groups[f"all {len(kinds)}"] = np.array([np.mean([less[kind, seed] for kind in kinds]) for seed in seeds if all((kind, seed) in less for kind in kinds)])
                for kind, differences in groups.items():
                    if differences.size:
                        low, high = interval(differences, LEVEL)
                        gaps.append([people, heritability, kind, ours, label, differences.size, f"{differences.mean():+.4f}", f"{low:+.4f}", f"{high:+.4f}"])
            ahead, sure, higher = [], [], []
            for name in others:
                members = [kind for kind in kinds if (name, kind) in pairs]
                whole = [seed for seed in seeds if all((method, kind, seed) in found for method in (ours, name) for kind in members)]
                if members and whole:
                    over_all = np.array([np.mean([value(found[ours, kind, seed], "r2", 0.0) - value(found[name, kind, seed], "r2", 0.0) for kind in members]) for seed in whole])
                    low, high = interval(over_all, LEVEL)
                    ahead.append((name, low))
                    gaps.append([people, heritability, f"all {len(members)}", ours, name, len(whole), f"{over_all.mean():+.4f}", f"{low:+.4f}", f"{high:+.4f}"])
                for kind in members:
                    low, high = interval(pairs[name, kind], LEVEL / len(pairs))
                    mean = pairs[name, kind].mean()
                    if high < 0:
                        sure.append(f"{kind}: {name}")
                    if mean < 0:
                        higher.append(f"{kind}: {name} {-mean:+.4f}")
                    gaps.append([people, heritability, kind, ours, name, pairs[name, kind].size, f"{mean:+.4f}", f"{low:+.4f}", f"{high:+.4f}"])
            mine = {kind: [found[ours, kind, seed] for seed in seeds if (ours, kind, seed) in found] for kind in kinds}
            strong = {kind: np.mean(steepness) for kind, rows in mine.items() if rows and np.mean([value(row, "r2", 0.0) for row in rows]) >= STRONG and (steepness := slopes(rows, kind))}
            wrong = [f"{kind}: {slope:.2f}" for kind, slope in strong.items() if not SLOPES[0] <= slope <= SLOPES[1]]
            lost = [f"{kind} {row['seed']}" for kind, rows in mine.items() for row in rows if not row["r2"]]
            blank = [f"{kind} {row['seed']}" for kind, rows in mine.items() for row in rows if empty(row)
                     and any(value(found.get((ridge, kind, row["seed"]), {}), "r2", 0.0) >= SIGNAL for ridge in RIDGES)]
            alone = sum(empty(row) and any((other := found.get((ridge, kind, row["seed"]))) and other["r2"] and not empty(other) for ridge in RIDGES) for kind, rows in mine.items() for row in rows)
            spent = {name: [np.median([value(row, column, np.inf) for row in here if row["method"] == name] or [np.nan]) for column in ("seconds", "peak_gb")] for name in (ours, LIKE_OURS)}
            complete = all((name, kind, seed) in found for name in (ours, *others) for kind in kinds for seed in seeds if name != "logistic_ridge" or "_binary_" in kind)
            behind = [name for name, low in ahead if not low > 0]
            for condition, met, words in (
                ("1 most accurate", bool(ahead) and not behind, f"not surely ahead of {', '.join(behind)}" if behind else ""),
                ("2 nowhere surely behind", not sure, "; ".join(sure) or (f"another mean is higher: {'; '.join(higher)}" if higher else "")),
                ("3 right size", bool(strong) and not wrong, "; ".join(wrong) or f"{len(strong)} kinds with enough r2"),
                ("4 every fit ends", not lost and not blank, "; ".join([*([f"lost: {', '.join(lost)}"] if lost else []), *([f"empty: {', '.join(blank)}"] if blank else []), *([f"{alone} empty where a ridge's score isn't"] if alone else [])])),
                ("5 fast enough", all(own <= other for own, other in zip(spent[ours], spent[LIKE_OURS], strict=True)),
                 " against ".join(f"{seconds:.0f} s and {gigabytes:.1f} GB" for seconds, gigabytes in spent.values())),
            )[: 5 if LIKE_OURS in names else 4]:
                bar.append([people, heritability, ours, condition, ("met" if met else "missed") if complete else "not all fits are there", words])
    return {"summary.tsv": text("people heritability scenario method fits lost empty converged r2 slope true_slope in_interval intervals log_loss_saved median_seconds median_peak_gb", summary),
            "gaps.tsv": text("people heritability scenario svpgs other pairs svpgs_less_other low high", gaps),
            "bar.tsv": text("people heritability svpgs condition verdict why", bar)}


def main() -> None:
    """The tables of the fits whose rows ``benchmarks.contest rows`` printed into one file or several."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("rows", type=Path, nargs="+")
    parser.add_argument("--named", type=Path, required=True, help="named.tsv: the tool that was named beforehand for each kind of trait")
    parser.add_argument("--version", required=True, help="the version of SV-PGS, eight digits, that gaps.tsv and bar.tsv are about")
    parser.add_argument("--out", required=True, help="how the tables' paths begin, such as FOLDER/measured_")
    arguments = parser.parse_args()
    files = [file.read_text(encoding="utf-8").splitlines() for file in arguments.rows]
    header = files[0][0]
    if any(lines[0] != header for lines in files):
        parser.error("the files have different columns")
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        fits = [header, *(line for lines in files for line in lines if line != header)]
        (folder / "fits.tsv").write_text("\n".join(fits) + "\n", encoding="utf-8")
        shutil.copy(arguments.named, folder / "named.tsv")
        written = tables(folder)
    for name, table in written.items():
        first, *rows = table.splitlines()
        kept = rows if name == "summary.tsv" else [row for row in rows if f"svpgs {arguments.version}" in row.split("\t")]
        Path(f"{arguments.out}{name}").write_text("\n".join([first, *kept]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
