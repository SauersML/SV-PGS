"""A small fixed test of one fault: SV-PGS returns nothing where ridge regression finds something.

    uv run python -m benchmarks.silent --cohort COHORT --out OUT --commit COMMIT --workers 8

Fits SV-PGS at that commit to the 42 traits of ``results/silent/stored.tsv`` and prints each one beside ridge regression and
beside the version in which the fault was counted. On 21 of them that version refused the fit or returned an empty score. The
other 21 are its neighbours that had a score, so that a repair which only makes noise larger is seen. What is done in OUT is
skipped. ``results/silent/README.md`` says how the traits were chosen, how the cohort is made and what counts as passed.
"""
import argparse
import csv
import io
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from benchmarks import contest, sizes

FOLDER = Path(__file__).parent / "results/silent"
SILENT, BESIDE = "silent", "beside"
SHARE_OF_RIDGE = 0.9
"""What the silent traits' mean ``r2`` must reach of ridge regression's."""
ALLOWED_LOSS = 0.005
"""How far the mean ``r2`` of the traits beside them may fall below the version before."""


def yes_no(row: dict[str, str]) -> bool:
    return "_binary_" in row["scenario"]


def nothing(row: dict[str, str]) -> bool:
    return not row["r2"] or sizes.empty(row)


def slope(row: dict[str, str]) -> str:
    return row["expected_slope" if yes_no(row) else "slope"]


def worse_than_none(row: dict[str, str]) -> bool:
    """Whether people are predicted worse with this score than without one. For a measured trait that is a slope below a half."""
    if nothing(row):
        return False
    return float(row["log_loss_saved"]) < 0 if yes_no(row) else float(slope(row)) < 0.5


def place(row: dict[str, str]) -> tuple[str, str, str]:
    return row["scenario"], row["heritability"], row["seed"]


def short(stored: list[dict[str, str]]) -> list[dict[str, str]]:
    """Of the silent traits those on which ridge regression has a score, and of the ones beside them as many of each kind, the lowest seeds first."""
    ridge = [row for row in stored if row["method"] == "ridge"]
    counted = [row for row in ridge if row["group"] == SILENT and not nothing(row)]
    needed, kept = Counter(row["scenario"] for row in counted), set(map(place, counted))
    for row in sorted((row for row in ridge if row["group"] == BESIDE), key=lambda row: int(row["seed"])):
        if needed[row["scenario"]] > 0:
            needed[row["scenario"]] -= 1
            kept.add(place(row))
    return [row for row in stored if place(row) in kept]


def table(stored: Iterable[dict[str, str]], fits: Iterable[dict[str, str]]) -> tuple[str, bool]:
    """Every trait and the four conditions; and whether all of them are met."""
    before, ridge = ({place(row): row for row in stored if row["method"] == name} for name in ("svpgs", "ridge"))
    now = {place(row): row for row in fits if place(row) in before}
    if missing := sorted(before.keys() - now.keys()):
        raise ValueError(f"no fit of {', '.join('_'.join(one) for one in missing)}")
    shown = lambda text: f"{float(text):.4f}" if text else "-"
    lines, met = ["group\tscenario\theritability\tseed\tridge\tbefore\tnow\tslope\tended"], []
    for key, row in before.items():
        lines.append("\t".join([row["group"], *key, shown(ridge[key]["r2"]), shown(row["r2"]), shown(now[key]["r2"]), shown(slope(now[key])),
                                "no fit" if not now[key]["r2"] else "nothing" if nothing(now[key]) else "a score"]))
    for group in (SILENT, BESIDE):
        keys = [key for key, row in before.items() if row["group"] == group]
        mean = {name: np.array([sizes.value(found[key], "r2", 0.0) for key in keys]) for name, found in (("ridge", ridge), ("before", before), ("now", now))}
        harm, allowed = (sum(worse_than_none(found[key]) for key in keys) for found in (now, ridge))
        both = [key for key in keys if not nothing(ridge[key])]
        left, neither = sum(nothing(now[key]) for key in both), [key for key in keys if nothing(ridge[key])]
        accurate = mean["now"].mean() >= SHARE_OF_RIDGE * mean["ridge"].mean() if group == SILENT else mean["now"].mean() >= mean["before"].mean() - ALLOWED_LOSS
        met += [left == 0, bool(accurate), harm <= allowed]
        lines += [f"{group}: {left} of {len(both)} without a score where ridge has one, before {sum(nothing(before[key]) for key in both)}",
                  f"{group}: {sum(nothing(now[key]) for key in neither)} of {len(neither)} without a score where ridge has none either, before {sum(nothing(before[key]) for key in neither)}",
                  f"{group}: mean r2 {mean['now'].mean():.4f}, before {mean['before'].mean():.4f}, ridge {mean['ridge'].mean():.4f}{'' if accurate else ', too low'}",
                  f"{group}: {harm} scores worse than none, before {sum(worse_than_none(before[key]) for key in keys)}, ridge {allowed}"]
    return "\n".join([*lines, "passed" if all(met) else "not passed"]), all(met)


def read(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text), delimiter="\t"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--workers", type=int, default=1, help="fits at a time; they share the cores out evenly")
    parser.add_argument("--limit", type=float, default=1200.0, help="seconds after which a fit is stopped and counts as no fit")
    parser.add_argument("--short", action="store_true", help="only the 8 silent traits that count, and 8 beside them")
    args = parser.parse_args()
    stored = read((FOLDER / "stored.tsv").read_text())
    stored = short(stored) if args.short else stored
    names = [f"{scenario}_h{heritability}_s{seed}" for scenario, heritability, seed in dict.fromkeys(map(place, stored))]
    contest.fit([args.cohort], ["svpgs"], names, args.workers, args.limit, args.commit, args.out)
    text, passed = table(stored, read(contest.rows([args.cohort], args.out, ["svpgs"], names)))
    print(text)
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
