"""Does the law arrive too late with the added records? judge_learner.py added.tsv learner.tsv

The rise is the mean variance of the draws with the 3,000 added records less that without them, trait known in everybody, on the cohorts of ``added.tsv``. The rule, written
before each of the three runs: a change of the learner explains the rise if at least half of it goes, by more than two paired errors.

``long``: three times the rounds, with and without the records. ``quarter``: a quarter of the genome's stretches moves in a round instead of an eighth; only with the records, since 5,000
records are four stretches and there it is the same. ``damped``: another step at the same number of rounds, beside today's fits made again."""
import csv
import statistics
import sys

added, learner = ([row for row in csv.DictReader(open(path), delimiter="\t")] for path in sys.argv[1:3])


def cells(rows):
    return {(row["law"], row["records"], row["people"], int(row["seed"])): row for row in rows}


first, later = cells(added), cells(learner)
seeds = sorted({key[3] for key in first})


def values(table, law, kind, people, name):
    return [float(table[law, kind, people, seed][name]) for seed in seeds]


def said(found):
    return f"{statistics.fmean(found):+.4f} ({statistics.stdev(found) / len(found) ** 0.5:.4f})"


ARMS = {  # today's fits with and without the records, and the changed ones
    "long": ((first, "own", "imputed"), (first, "own", "ordinary"), (later, "long", "imputed"), (later, "long", "ordinary")),
    "quarter": ((first, "own", "imputed"), (first, "own", "ordinary"), (later, "quarter", "imputed"), (first, "own", "ordinary")),
    "damped": ((later, "own", "imputed"), (later, "own", "ordinary"), (later, "damped", "imputed"), (later, "damped", "ordinary")),
}
for arm, (old_with, old_without, new_with, new_without) in ARMS.items():
    for people in ("all", "a third", "one sex"):
        for name in ("variance", "squared_error", "r2", "in_range", "acting_first", "acting_last"):
            before, after = ([a - b for a, b in zip(values(*one, people, name), values(*other, people, name))] for one, other in ((old_with, old_without), (new_with, new_without)))
            change = [b - a for a, b in zip(before, after)]
            print(f"{arm:8s} {people:8s} {name:14s} rise today {said(before)}, changed {said(after)}, paired {said(change)}")
            if name == "variance" and people == "all":
                gone = -statistics.fmean(change)
                passed = gone >= 0.5 * statistics.fmean(before) and gone > 2 * statistics.stdev(change) / len(change) ** 0.5
                print(f"{arm}: {'EXPLAINS THE RISE' if passed else 'does not explain it'}")
        for title, one in (("with", new_with), ("without", new_without)):
            print(f"{arm:8s} {people:8s} variance over squared error {title}: {sum(values(*one, people, 'variance')) / sum(values(*one, people, 'squared_error')):.3f}, inside {statistics.fmean(values(*one, people, 'in_range')):.4f}")
print("not settled:", sum(row["settled"] == "0" for row in learner), "of", len(learner))
