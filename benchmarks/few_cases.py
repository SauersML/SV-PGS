"""The table of ``results/few_cases``: with 1,000 or 100 cases among 100,000 people, how much of the best possible score SV-PGS reaches, and whether it is ahead of ridge regression.

The studies are those of ``drivers``, with the people, the records and the share of cases held; ``drivers_map fits`` writes them as ``moved.tsv``. `python -m benchmarks.summarize few_cases` makes ``summary.tsv``.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

from benchmarks.drivers_map import APART, ENOUGH, EXPECTED, FITS
from benchmarks.summarize import Row, mean_error, read_table, table_text

SUMMARY = (
    "cases", "studies_with", "studies", "no_score", "compared", "best", "package", "ridge", "without_svs", "less_than_best", "less_than_best_se", "ahead_of_ridge", "ahead_of_ridge_se",
    "svs_add", "svs_add_se", "log_loss_saved", "log_loss_saved_se", "worse_than_covariates", "found_nothing", "settled", "median_seconds",
)
"""``best`` to ``without_svs``: the mean expected r2 of each score. The next three are paired by study. ``log_loss_saved``: what the predicted risks take off the log loss of the
covariates alone, against the true risks; ``worse_than_covariates`` counts the studies in which that is below 0. ``no_score``: the package's fit failed or was stopped. Everything after
``compared`` is over the studies in which all four scores are there."""


def tables(folder: Path) -> dict[str, str]:
    """``summary.tsv``: a row for each share of cases, over all studies and over those in which the best possible score finds something."""
    groups: dict[tuple[float, str], list[Row]] = defaultdict(list)
    for row in read_table(folder / "moved.tsv", FITS):
        if not row["best_apart"] or float(row["best_apart"]) > APART:
            label = "no sure best score"
        else:
            label = f"a best r2 of {ENOUGH} or more" if float(row["best_expected"]) >= ENOUGH else "less to find"
            groups[float(row["cases"]), "all with a sure best score"].append(row)
        groups[float(row["cases"]), label].append(row)
    lines = [summary(cases, label, rows) for (cases, label), rows in sorted(groups.items(), reverse=True)]
    return {"summary.tsv": table_text(SUMMARY, lines)} if lines else {}


def summary(cases: float, label: str, rows: list[Row]) -> dict[str, object]:
    fitted = [row for row in rows if all(row[column] for column in EXPECTED.values())]
    line: dict[str, object] = {"cases": cases, "studies_with": label, "studies": len(rows), "no_score": sum(not row["expected"] for row in rows), "compared": len(fitted)}
    if not fitted:
        return line
    score = {name: [float(row[column]) for row in fitted] for name, column in EXPECTED.items()}
    saved = [float(row["log_loss_saved"]) for row in fitted]
    pairs = {"less_than_best": ("best", "package"), "ahead_of_ridge": ("package", "ridge"), "svs_add": ("package", "without_svs")}
    differences = {name: [one - other for one, other in zip(score[first], score[second])] for name, (first, second) in pairs.items()} | {"log_loss_saved": saved}
    for name, values in differences.items():
        line[name], line[f"{name}_se"] = mean_error(values)
    return line | {name: fmean(values) for name, values in score.items()} | {
        "worse_than_covariates": sum(value < 0 for value in saved), "found_nothing": sum(row["found_nothing"] == "yes" for row in fitted),
        "settled": sum(row["converged"] == "yes" for row in fitted), "median_seconds": median(float(row["seconds"]) for row in fitted),
    }
