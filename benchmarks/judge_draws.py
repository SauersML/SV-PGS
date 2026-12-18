"""The rule for sixty fresh cohorts under the true law, written before any of their rows: judge_draws.py PART.TSV...

R is the summed variance of the draws over the summed squared error, all three groups together, its standard error by leaving out one cohort at a time. The package's
own prior on the effects' overall size may move R by up to 2%, which was said before the first twelve cohorts were read. So:

- R + 2 errors below .98: the draws are too narrow, a fault of the draws.
- R - 2 errors above 1.02: they are too wide.
- Otherwise rule 1 is closed without a fault, and .98 less 2 errors is what would have been seen.

The first twelve cohorts don't count here, since they gave the question. Each group and the share inside the 90% range stand beside it and decide nothing."""
import csv
import math
import statistics
import sys

rows = [row for path in sys.argv[1:] for row in csv.DictReader(open(path), delimiter="\t") if row["law"] == "true" and row["records"] == "ordinary"]
cell = {(row["people"], int(row["seed"])): {name: float(row[name]) for name in ("variance", "squared_error", "in_range", "r2")} for row in rows}
seeds, PEOPLE = sorted({key[1] for key in cell}), ("all", "a third", "one sex")
assert len(cell) == len(seeds) * len(PEOPLE), "some rows are missing"


def ratio(groups, among):
    return sum(cell[people, seed]["variance"] for people in groups for seed in among) / sum(cell[people, seed]["squared_error"] for people in groups for seed in among)


def jackknife(groups):
    left = [ratio(groups, [seed for seed in seeds if seed != out]) for out in seeds]
    middle = statistics.fmean(left)
    return ratio(groups, seeds), math.sqrt((len(seeds) - 1) / len(seeds) * sum((one - middle) ** 2 for one in left))


value, error = jackknife(PEOPLE)
verdict = "THE DRAWS ARE TOO NARROW" if value + 2 * error < 0.98 else "THE DRAWS ARE TOO WIDE" if value - 2 * error > 1.02 else f"no fault seen; an R below {0.98 - 2 * error:.3f} would have been"
print(f"{len(seeds)} cohorts, {seeds[0]} to {seeds[-1]}: R {value:.4f} ({error:.4f}): {verdict}")
for people in PEOPLE:
    value, error = jackknife([people])
    inside = [cell[people, seed]["in_range"] for seed in seeds]
    print(f"  {people:8s} R {value:.3f} ({error:.3f})   inside the 90% range {statistics.fmean(inside):.4f} ({statistics.stdev(inside) / math.sqrt(len(inside)):.4f})   r2 {statistics.fmean(cell[people, seed]['r2'] for seed in seeds):.4f}")
