"""How often the intervals of ``type_findings`` hold the truth, and how far its numbers move with more rounds of learning.

    python -m benchmarks.averages.type_coverage FOUND.tsv...

The first table has a line for each way of learning, group of records and quantity: over all traits, how often the 90 % and the 95 % interval hold the truth, how often the truth lies above and below the
90 % one, the sum of the means and of the medians over that of the truths, and by how many of its own standard deviations the truths' sum exceeds the means'. Only this line says whether intervals are right:
a right posterior is so on average over what a prior gives, and no longer among traits picked by their truth. ``acting:`` and ``nothing:`` before a group's name are such picks, for a look: the traits in which
some of its records act, where even right intervals lie too low, and those in which none does. A variance or a share counts as held when the interval comes within ``SLACK`` of the whole genetic variance, because no draw is exactly 0.

The second table compares each shorter schedule with the longest from the same start: the largest and the mean move of a quantity's mean over the traits, in standard deviations of its draws, and the same of
the two chains of the longest one, which is what chance alone does."""
from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

SLACK = 0.001
OF_THE_WHOLE = ("share", "share_with_others", "variance", "apart", "genetic_variance")
"""The quantities that are a part of the genetic variance or of the trait's."""


def rows_of(files: Iterable[Path]) -> list[dict[str, str]]:
    found = []
    for path in files:
        with path.open(encoding="utf-8", newline="") as file:
            found += csv.DictReader(file, delimiter="\t")
    return found


def way_of(row: dict[str, str]) -> str:
    """How the law came about: a start with its rounds. The package gives a trait as many as it needs."""
    return f"{row['start']} {row['rounds']}/{row['share']}" if int(row["rounds"]) and not row["start"].startswith("package") else row["start"]


def coverage(rows: list[dict[str, str]]) -> list[tuple]:
    """(way, group, quantity, traits, held at 90 %, at 95 %, truth above, truth below, means / truths, medians / truths, the truths' excess in standard deviations)."""
    whole = {row["trait"]: float(row["truth"]) for row in rows if (row["type"], row["quantity"]) == ("all", "genetic_variance")}
    found = defaultdict(list)
    for row in rows:
        truth, mean, spread, *points = (float(row[name]) for name in ("truth", "mean", "sd", "at_0.025", "at_0.05", "at_0.5", "at_0.95", "at_0.975"))
        if all(map(math.isfinite, (truth, mean, *points))):
            slack = SLACK * (1.0 if row["quantity"].startswith("share") else whole[row["trait"]]) if row["quantity"] in OF_THE_WHOLE else 0.0
            low, under, middle, over, high = points
            for group in (row["type"], f"{'acting' if int(float(row['acting'])) else 'nothing'}: {row['type']}"):
                found[way_of(row), group, row["quantity"]].append(
                    (under - slack <= truth <= over + slack, low - slack <= truth <= high + slack, truth > over + slack, truth < under - slack, mean, middle, truth, spread * spread))
    table = []
    for key, traits in found.items():
        *shares, means, medians, truths, variance = (sum(column) for column in zip(*traits))
        table.append((*key, len(traits), *(share / len(traits) for share in shares), *(total / truths if truths else math.nan for total in (means, medians)), (truths - means) / math.sqrt(variance) if variance else math.nan))
    return table


def moves(rows: list[dict[str, str]]) -> list[tuple]:
    """(start, rounds, group, quantity, traits, largest move, mean move, largest of the longest one's two chains) against the longest schedule from the same start."""
    of = defaultdict(dict)
    for row in rows:
        of[row["trait"], row["start"], row["type"], row["quantity"]][int(row["rounds"]), int(row["share"])] = row
    found = defaultdict(list)
    for (_trait, start, group, quantity), schedules in of.items():
        longest = max(schedules, key=lambda schedule: schedule[0] / schedule[1])
        last = schedules[longest]
        for schedule in schedules.keys() - {longest}:
            one = schedules[schedule]
            spread = math.sqrt(0.5 * (float(one["sd"]) ** 2 + float(last["sd"]) ** 2))
            if math.isfinite(spread) and spread > 0:
                found[start, f"{schedule[0]}/{schedule[1]}", group, quantity].append(
                    (abs(float(one["mean"]) - float(last["mean"])) / spread, abs(float(last["mean_1"]) - float(last["mean_2"])) / spread))
    return [(*key, len(traits), max(move for move, _ in traits), sum(move for move, _ in traits) / len(traits), max(chance for _, chance in traits)) for key, traits in found.items()]


def main() -> None:
    rows = rows_of(map(Path, sys.argv[1:]))
    for names, table in (
        (("way", "type", "quantity", "traits", "held_90", "held_95", "above", "below", "means", "medians", "excess"), coverage(rows)),
        (("start", "rounds", "type", "quantity", "traits", "largest_move", "mean_move", "largest_between_chains"), moves(rows)),
    ):
        if table:
            print(*names, sep="\t")
            for line in sorted(table):
                print(*(f"{value:.3g}" if isinstance(value, float) else value for value in line), sep="\t")
            print()


if __name__ == "__main__":
    main()
