"""``verdict.tsv`` of benchmarks/results/own_class, from its ``fits.tsv`` and ``predicted.tsv``; `python -m benchmarks.summarize` calls it.

The page is judged on fresh seeds, and ``summary.tsv`` knows only all of them. A row here is a paired difference in r2 with its standard
error, over all traits and over those whose chains agree in both fits, and whether the mean lies in the range that was written down before.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from benchmarks.summarize import CELL, COMPARE, mean_error, read_fits, read_table, table_text

FRESH = range(12, 24)
"""Of the traits drawn here. Those from elsewhere (``sv_...``, ``share_...``) had no fit of this experiment before, so all their seeds count."""
ENDS = ("begun_near", "begun_far")
"""The mean r2 of the chains that begin with the class like the others, and of those that begin with 30% of it having an effect."""
COLUMNS = ("scenario", "heritability", "what", "seeds", "mean", "se", "settled_seeds", "settled_mean", "settled_se", "low", "high", "as_expected")


def verdicts(folder: Path) -> Iterator[dict[str, object]]:
    pairs = [(row["first"], row["second"]) for row in read_table(folder / "compare.tsv", COMPARE)]
    expected = {(row["scenario"], row["heritability"], row["what"]): row for row in read_table(folder / "predicted.tsv", ("low", "high"))}
    for cell, methods in read_fits(folder, ENDS).items():
        scenario, heritability = cell[CELL.index("scenario")], cell[CELL.index("heritability")]
        counted = {method: {seed: row for seed, row in fits.items() if scenario.startswith(("sv_", "share_")) or int(seed) in FRESH} for method, fits in methods.items()}
        found = {f"{first} - {second}": [(float(row["r2"]) - float(counted[second][seed]["r2"]), row["converged"] == counted[second][seed]["converged"] == "yes")
                                         for seed, row in counted.get(first, {}).items() if seed in counted.get(second, {})] for first, second in pairs}
        found |= {f"{method}, begun far - near": [(float(row["begun_far"]) - float(row["begun_near"]), row["converged"] == "yes") for row in fits.values()]
                  for method, fits in counted.items() if any(row["begun_far"] for row in fits.values())}
        for what, differences in found.items():
            if not differences:
                continue
            (mean, error), settled = mean_error([value for value, _agree in differences]), [value for value, agree in differences if agree]
            line = dict(zip(COLUMNS, (scenario, heritability, what, len(differences), mean, error, len(settled), *mean_error(settled))))
            if known := expected.get((scenario, heritability, what)):
                line |= {"low": known["low"], "high": known["high"], "as_expected": "yes" if float(known["low"]) <= mean <= float(known["high"]) else "no"}
            yield line


def tables(folder: Path) -> dict[str, str]:
    return {"verdict.tsv": table_text(COLUMNS, verdicts(folder))}
