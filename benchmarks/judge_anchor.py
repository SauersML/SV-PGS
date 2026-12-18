"""The rule for the arm ``weighted``, on fresh cohorts, written before any of their rows: judge_anchor.py PART.TSV...

Trait known in everybody; the ``rise`` is the mean variance of the draws with the 3,000 added records less that without them.

- Cause found: the rise under ``weighted`` is half of the one under ``own`` or less, and lower by more than two paired errors.
- Not the cause: it stays above three quarters of it.
- Otherwise, or if ``own`` itself has no rise by two errors here: undecided.

It lands only if the cause is found and it is no worse than ``own`` on ordinary records, by R's distance from 1 and by r2: the mean over the three groups not worse by
more than 2 errors, none of the six single comparisons by more than 3.2."""
import csv
import math
import statistics
import sys

rows = [row for path in sys.argv[1:] for row in csv.DictReader(open(path), delimiter="\t")]
NUMBERS = ("variance", "squared_error", "r2", "in_range", "settled", "acting_first", "acting_last")
cell = {(row["records"], row["people"], row["law"], int(row["seed"])): {name: float(row[name]) for name in NUMBERS} for row in rows}
seeds, KINDS, PEOPLE, LAWS = sorted({key[3] for key in cell}), ("ordinary", "imputed"), ("all", "a third", "one sex"), ("own", "weighted")
assert len(cell) == len(seeds) * len(KINDS) * len(PEOPLE) * len(LAWS), "some rows are missing"


def paired(values):
    return statistics.fmean(values), statistics.stdev(values) / math.sqrt(len(values))


def jackknife(number):
    left = [number([seed for seed in seeds if seed != out]) for out in seeds]
    middle = statistics.fmean(left)
    return number(seeds), math.sqrt((len(seeds) - 1) / len(seeds) * sum((one - middle) ** 2 for one in left))


def ratio(kind, people, law, among):
    variance, error = (sum(cell[kind, people, law, seed][name] for seed in among) for name in ("variance", "squared_error"))
    return variance / error


def rises(people, law, name="variance"):
    return [cell["imputed", people, law, seed][name] - cell["ordinary", people, law, seed][name] for seed in seeds]


print(f"{len(seeds)} cohorts, {seeds[0]} to {seeds[-1]}; not settled: {sum(one['settled'] == 0 for one in cell.values())} of {len(cell)}")
(own, own_error), (new, new_error) = paired(rises("all", "own")), paired(rises("all", "weighted"))
fall, fall_error = paired([before - after for before, after in zip(rises("all", "own"), rises("all", "weighted"))])
if own <= 2 * own_error:
    verdict = "UNDECIDED: no rise to explain here"
elif new <= own / 2 and fall > 2 * fall_error:
    verdict = "CAUSE FOUND"
elif new > 0.75 * own:
    verdict = "NOT THE CAUSE"
else:
    verdict = "UNDECIDED"
print(f"rise under own {own:+.4f} ({own_error:.4f}), under weighted {new:+.4f} ({new_error:.4f}), {new / own:.0%} of it; lower by {fall:+.4f} ({fall_error:.4f}): {verdict}")
for people in PEOPLE:
    print(f"  {people}: rise own {paired(rises(people, 'own'))[0]:+.4f} ({paired(rises(people, 'own'))[1]:.4f}), weighted {paired(rises(people, 'weighted'))[0]:+.4f} ({paired(rises(people, 'weighted'))[1]:.4f});"
          f" of the squared error own {paired(rises(people, 'own', 'squared_error'))[0]:+.4f}, weighted {paired(rises(people, 'weighted', 'squared_error'))[0]:+.4f}")


def farther(groups, among):
    return statistics.fmean(abs(ratio("ordinary", people, "weighted", among) - 1.0) - abs(ratio("ordinary", people, "own", among) - 1.0) for people in groups)


print("weighted against own on ordinary records: how much farther R lies from 1, and the change of r2")
worse = False
for name, groups, bar in (("mean of the three", PEOPLE, 2.0), *((people, (people,), 3.2) for people in PEOPLE)):
    (far, far_error), (r2, r2_error) = jackknife(lambda among: farther(groups, among)), paired([statistics.fmean(cell["ordinary", people, "weighted", seed]["r2"] - cell["ordinary", people, "own", seed]["r2"] for people in groups) for seed in seeds])
    bad = far > bar * far_error or r2 < -bar * r2_error
    worse |= bad
    print(f"  {name:18s} R {far:+.4f} ({far_error:.4f})   r2 {r2:+.4f} ({r2_error:.4f}) {'WORSE' if bad else ''}")
print(f"  {'WORSE, so it does not land' if worse else 'no worse by the rule'}")

print("\nEach cell: R, share inside the 90% range, r2, and how many ordinary records each start's law expects to act (60 were expected when the effects were drawn)")
for kind in KINDS:
    for people in PEOPLE:
        for law in LAWS:
            value, error = jackknife(lambda among: ratio(kind, people, law, among))
            mean = {name: statistics.fmean(cell[kind, people, law, seed][name] for seed in seeds) for name in NUMBERS}
            print(f"  {kind:8s} {people:8s} {law:8s} {value:.3f} ({error:.3f})  {mean['in_range']:.3f}  {mean['r2']:.4f}  {mean['acting_first']:.1f}, {mean['acting_last']:.1f}")
