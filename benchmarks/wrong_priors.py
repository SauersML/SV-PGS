"""Of the twenty data sets where the search for a prior preferred a wrong one: ``cures.tsv``, the share of the lost r2 that each method won back.

The fits run from the tags that ``results/wrong_priors`` names. A measured trait has no such search any more: the law of its effects is learned from samples."""
from __future__ import annotations

import itertools
import statistics
from pathlib import Path

from benchmarks.summarize import FITS, read_table, table_text

RUNAWAY = (1, 4, 15, 24, 32, 44, 49, 67, 75, 76)
"""The draws of ``correctness`` in which the fit learned 1.5 to 117,000 times the true prior variance."""
ORDINARY = (0, 2, 3, 5, 6, 7, 8, 9, 10, 11)
"""The first ten others."""
BASE, BEST = "main", "main, true_prior"
"""The methods between whose r2 a cure is placed."""


def tables(folder: Path) -> dict[str, str]:
    """``cures.tsv``: for each method and group of draws, the r2 that is missing to the true prior, the share of ``BASE``'s loss won back, and the
    learned variance. Only draws that the method, ``BASE`` and ``BEST`` all scored."""
    r2: dict[str, dict[int, float]] = {}
    learned: dict[str, dict[int, float]] = {}
    for row in read_table(folder / "fits.tsv", (*FITS, "people_variance", "learned_variance")):
        if row["r2"] and row["people_variance"]:
            r2.setdefault(row["method"], {})[int(row["seed"])] = float(row["r2"])
            learned.setdefault(row["method"], {})[int(row["seed"])] = float(row["learned_variance"])
    rows = []
    for (group, draws), method in itertools.product((("runaway", RUNAWAY), ("ordinary", ORDINARY)), r2):
        both = [seed for seed in draws if all(seed in r2.get(name, {}) for name in (method, BASE, BEST))]
        if not both:
            continue
        lost, base = (sum(r2[BEST][seed] - r2[name][seed] for seed in both) for name in (method, BASE))
        sizes = [learned[method][seed] for seed in both]
        rows.append({"group": group, "method": method, "draws": len(both), "r2_lost": lost / len(both), "won_back": 1.0 - lost / base, "learned_median": statistics.median(sizes),
                     "within_twofold": sum(0.5 <= size <= 2.0 for size in sizes)})
    return {"cures.tsv": table_text(("group", "method", "draws", "r2_lost", "won_back", "learned_median", "within_twofold"), rows)}
