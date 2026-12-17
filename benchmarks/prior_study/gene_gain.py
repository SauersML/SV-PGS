"""What a score gains if variants that break the same gene share a part of their effect, from the fits of ``arms`` on cohorts of ``genes``.

    python -m benchmarks.prior_study.gene_gain --results <arms' --out> "second genes=<arms' --out>" --out benchmarks/results/gene_sharing

A name before the folder goes behind the scenario's, for fits on another draw of genes. Written is what came out of each fit:

- ``fits.tsv``: a row per fit, scored in all held-out people. ``variants`` is ``arms``' ``--measurement``: ``all`` for ``truth``, both
  the variants and the genes' records, and ``own effects only`` or ``genes only`` for one of the two. ``weights`` and the two columns
  after it are ``sv_gain``'s: how much of the learned prior the search ever tried. ``r2`` is against the whole true
  genetic value, ``part_r2`` that of the part of the score that these variants give, against theirs. The other columns are about who
  carries such a variant (``carriers``), and who carries only ones that nobody in training did (``unseen``), in all and in each ancestry
  group; ``genes.carriers`` says what each number is. How far and in which direction the score moves people stands there for all of them only.

``tables`` makes from them, beside the summary:

- ``carriers.tsv``: how the part of the score that these variants give does in the carriers and in the unseen, ``kept``: the share of
  their true variance it explains, with their squares added up over the traits, and a jackknife error over them. ``more_than_own``
  and ``more_than_genes`` are what it keeps beyond the fits with one of the two, on the same traits. In standard deviations of the
  trait, ``true_size`` is how far these variants really move a person, and ``moved`` how far the score does (root mean squares).
  ``right`` is how often in the right direction, and ``right_by_size`` the same with each person weighted by how far.
- ``sets.tsv``: each difference between two scores on the first set of genes and on the second, for the cases that were fitted on both.
  If they ``agree`` within two standard errors, ``together`` is their mean with its error over the traits. If not, its error is half
  their distance: then the draw of the genes decides, and more traits wouldn't help.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from itertools import product
from pathlib import Path

import numpy as np

from benchmarks.prior_study.arms import ALL
from benchmarks.prior_study.genes import BREAKING
from benchmarks.prior_study.sv_gain import WEIGHTS, Rows, pooled_ratio, read, table, weight_counts
from benchmarks.summarize import CELL, FITS, SUMMARY, summary_rows

VARIANTS = {"truth": "all", "own": "own effects only", "genes": "genes only"}
WHO = "carriers", "unseen"
STILL = 1e-9
"""A score that moves people by less than this, in standard deviations of the trait, doesn't move them: it has no direction."""
SQUARES = "people", "true_squares", "error_squares"
MOVES = "with an effect", "moved", "right", "right_by_size"
CARRIERS_COLUMNS = (
    *CELL, "who", "method", "variants", "traits", "people_scored", "kept", "se", "predicted", "more_than_own", "more_than_own_se", "more_than_genes", "more_than_genes_se",
    "true_size", "moved", "right", "right_by_size",
)

SECOND = "second genes"
SETS_COLUMNS = (*CELL, "measure", "what", "first", "first_se", "second", "second_se", "agree", "together", "together_se")


def fit_row(record: dict, name: str) -> dict[str, object]:
    """A fit's row of ``fits.tsv``."""
    case, seed = record["scenario"].rsplit("_s", 1)
    scenario, heritability = case.rsplit("_h", 1)
    row = {
        "scenario": f"{scenario}, {name}" if name else scenario, "heritability": heritability, "seed": int(seed), "trained": record["train_group"], "people": record["train_count"],
        "records": record["records"], "variants": VARIANTS[record["measurement"]], "method": record["arm"], "scored": ALL, "converged": "yes" if record["converged"] else "no",
        "seconds": float(record["fit_seconds"]), "peak_gb": float(record["peak_rss_gb"]), "cores": record["cores"], "commit": record["commit"][:8],
        "python": record.get("python"), "processor": record.get("processor"), "note": None,
        **dict(zip(WEIGHTS, weight_counts(record))),
    }
    if record.get("failed"):
        return row | {"note": "ended without a score"}
    row |= {"r2": record["r2"], "slope": record["slope"], "part_r2": record["class"][BREAKING]["r2"]}
    for who in WHO:
        for group in (ALL, *record["ancestry"]):
            row |= {f"{who} {group} {number}": record["genes"][f"{who} {group}"][number] for number in (*SQUARES, *(MOVES if group == ALL else ()))}
    return row


def carrier_rows(fits: Rows, predicted: Rows) -> Iterator[list]:
    known = {tuple(row[name] for name in (*CELL, "measure", "what")): float(row["predicted"]) for row in predicted}
    groups = [column.split(" ")[1] for column in fits[0] if column.startswith(WHO[0]) and column.endswith(SQUARES[0])] if fits else []
    cells: dict[tuple, dict[str, dict[int, dict[str, str]]]] = {}
    for row in fits:
        if row["r2"]:
            cells.setdefault((*(row[name] for name in CELL if name != "scored"), row["method"]), {}).setdefault(row["variants"], {})[int(row["seed"])] = row
    for (*cell, method), variants in cells.items():
        for group, who, name in product(groups, WHO, variants):
            def column(number: str, seeds: np.ndarray, of: str = name) -> np.ndarray:
                return np.array([float(variants[of][seed].get(f"{who} {group} {number}") or "nan") for seed in seeds])

            def more_than(other: str) -> tuple[float, float]:
                both = np.array(sorted(set(variants[name]) & set(variants.get(other, ()))))
                if other == name or not both.size:
                    return float("nan"), float("nan")
                return pooled_ratio(column("error_squares", both, other) - column("error_squares", both), column("true_squares", both), both)

            seeds = np.array(sorted(variants[name]))
            people, true, error = (column(number, seeds) for number in SQUARES)
            if not true.sum() > 0.0:
                continue
            affected, moved, right, by_size = (column(number, seeds) for number in MOVES)
            moves = moved > STILL  # nowhere in an ancestry group, where it isn't written down
            kept, spread = pooled_ratio(true - error, true, seeds)
            yield [
                *cell, group, who, method, name, seeds.size, float(people.mean()), kept, spread,
                known.get((*cell, group, f"{who} kept", method if name == "all" else f"{method}, {name}")),
                *more_than(VARIANTS["own"]), *more_than(VARIANTS["genes"]), float(np.sqrt(true.sum() / people.sum())),
                float(np.sqrt((np.square(moved) * people).sum() / people.sum())),
                *((float(np.nansum((right * affected)[moves]) / affected[moves].sum()), float(np.nanmean(by_size[moves]))) if moves.any() else (None, None)),
            ]


def sets_rows(summary: list[dict[str, object]], carriers: list[list]) -> Iterator[list]:
    gains = {(*(row[name] for name in CELL), row["measure"], row["what"]): (row.get("mean"), row.get("se")) for row in summary if row["fits"] == "all" and " - " in row["what"]}
    for row in (dict(zip(CARRIERS_COLUMNS, values)) for values in carriers):
        for less, gain in (("own", "more_than_own"), ("genes", "more_than_genes")) if row["variants"] == "all" else ():
            gains[*(row[name] for name in CELL), f"{row['who']} kept", f"{row['method']} - {row['method']}, {VARIANTS[less]}"] = row[gain], row[f"{gain}_se"]
    for (scenario, *cell), first in gains.items():
        case, *name = scenario.split(", ")
        second = gains.get((", ".join((case, SECOND, *name)), *cell), (None, None))
        if None in (*first, *second) or not np.isfinite([*first, *second]).all():
            continue
        apart, error = abs(first[0] - second[0]), float(np.hypot(first[1], second[1]))
        agree = apart <= 2.0 * error
        yield [scenario, *cell, *first, *second, "yes" if agree else "no", (first[0] + second[0]) / 2.0, (error if agree else apart) / 2.0]


def tables(folder: Path) -> dict[str, str]:
    """What this experiment has beside its fits. What was predicted for the carriers stands in their table, not in the summary."""
    if not (folder / "fits.tsv").exists():
        return {}
    predicted = read(folder / "predicted.tsv") if (folder / "predicted.tsv").exists() else []
    elsewhere = {f"{who} kept" for who in WHO}
    summary = [row for row in summary_rows(folder) if row["measure"] not in elsewhere]
    carriers = list(carrier_rows(read(folder / "fits.tsv"), predicted))
    sets = list(sets_rows(summary, carriers))
    return {
        "summary.tsv": table(SUMMARY, ([row.get(name) for name in SUMMARY] for row in summary)),
        "carriers.tsv": table(CARRIERS_COLUMNS, carriers), **({"sets.tsv": table(SETS_COLUMNS, sets)} if sets else {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", nargs="+", required=True, help="the folders of the fits, as FOLDER or NAME=FOLDER")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for name, folder in ((name, Path(folder)) for name, _sign, folder in (given.rpartition("=") for given in args.results)):
        rows += [fit_row(json.loads(path.read_text()), name) for path in sorted(folder.glob("*/*/result.json"))]
    columns = dict.fromkeys((*FITS, *(column for row in rows for column in row)))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "fits.tsv").write_text(table(columns, ([row.get(column) for column in columns] for row in rows)))
    for name, text in tables(args.out).items():
        (args.out / name).write_text(text)


if __name__ == "__main__":
    main()
